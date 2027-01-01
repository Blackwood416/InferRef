param(
    [string]$Python = "",
    [string]$BuildDirectory = "cpp/build-sycl-icx",
    [string]$EvidenceDirectory = ".scratch/xpu-sycl-gate",
    [switch]$CleanEvidenceDirectory,
    [string]$ExpectedDeviceNameRegex = ""
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "xpu_powershell_helpers.ps1")
$Repository = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $Python) {
    $Python = Join-Path $Repository ".venv/Scripts/python.exe"
}
$Python = (Resolve-Path $Python).Path
$BuildDirectory = [IO.Path]::GetFullPath((Join-Path $Repository $BuildDirectory))
$EvidenceDirectory = [IO.Path]::GetFullPath((Join-Path $Repository $EvidenceDirectory))
$Relative = [IO.Path]::GetRelativePath($Repository, $EvidenceDirectory)
if (
    $Relative -eq "." -or
    $Relative -eq ".." -or
    $Relative.StartsWith("..\") -or
    $Relative.StartsWith("../") -or
    [IO.Path]::IsPathRooted($Relative)
) {
    throw "Evidence directory must be a subdirectory of the repository, got relative path '$Relative'"
}
# Recursive cleanup is only allowed under the two well-known evidence roots, so
# a typo like -EvidenceDirectory . or C:\work\InferRef-old can never target the
# repository itself or a sibling checkout.
$Safe = $false
foreach ($Root in @("xpu-sycl-evidence", ".scratch")) {
    if ($Relative -eq $Root -or $Relative.StartsWith("$Root\") -or $Relative.StartsWith("$Root/")) {
        $Safe = $true
        break
    }
}
if (-not $Safe) {
    throw "Evidence directory must live under xpu-sycl-evidence or .scratch, got relative path '$Relative'"
}
if (Test-Path -LiteralPath $EvidenceDirectory) {
    if (-not $CleanEvidenceDirectory) {
        throw "Evidence directory already exists; pass -CleanEvidenceDirectory to reset it or use a fresh run-specific directory"
    }
    Remove-Item -LiteralPath $EvidenceDirectory -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $EvidenceDirectory | Out-Null

$VsWhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio/Installer/vswhere.exe"
if (-not (Test-Path -LiteralPath $VsWhere -PathType Leaf)) {
    throw "vswhere.exe was not found"
}
$VsRootOutput = Invoke-NativeCommand `
    -FilePath $VsWhere `
    -ArgumentList @("-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath") `
    -Description "vswhere.exe Visual Studio lookup" `
    -CaptureOutput
$VsRoot = (($VsRootOutput | ForEach-Object { "$_" }) -join "`n").Trim()
if ([string]::IsNullOrWhiteSpace($VsRoot)) {
    throw "vswhere.exe did not return a Visual Studio installation path"
}
$VsDevCmd = Join-Path $VsRoot "Common7/Tools/VsDevCmd.bat"
$OneApiSetVars = Join-Path ${env:ProgramFiles(x86)} "Intel/oneAPI/setvars.bat"
if (-not (Test-Path -LiteralPath $VsDevCmd -PathType Leaf) -or -not (Test-Path -LiteralPath $OneApiSetVars -PathType Leaf)) {
    throw "Visual Studio C++ or oneAPI setvars.bat was not found"
}

# Import the toolchain environment into this PowerShell process as well as the
# build subprocess, so the native engine can resolve the SYCL runtime DLLs.
$EnvironmentCommand = "call `"$VsDevCmd`" -arch=amd64 >nul && call `"$OneApiSetVars`" intel64 --force >nul && set"
$EnvironmentLines = Invoke-NativeCommand `
    -FilePath "cmd.exe" `
    -ArgumentList @("/d", "/s", "/c", $EnvironmentCommand) `
    -Description "SYCL toolchain environment import" `
    -CaptureOutput
foreach ($Line in $EnvironmentLines) {
    if ($Line -match '^([^=]+)=(.*)$') {
        Set-Item -Path "Env:$($Matches[1])" -Value $Matches[2]
    }
}
$env:ONEAPI_DEVICE_SELECTOR = "level_zero:gpu"
$SuiteRuns = Join-Path $EvidenceDirectory "suite-runs"
$Engine = Join-Path $BuildDirectory "inferref_sycl_engine.exe"
$AdapterTemplate = Join-Path $Repository "examples/sycl_engine/inferref_sycl.adapter.json"
$Adapter = Join-Path $EvidenceDirectory "effective-sycl.adapter.json"
$AdapterDocument = Get-Content -LiteralPath $AdapterTemplate -Raw | ConvertFrom-Json
$AdapterDocument.command[0] = $Engine
$AdapterDocument | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $Adapter -Encoding utf8
$Suite = Join-Path $Repository "corpus/xpu-v0.1/suite.json"
$BuildCommand = @(
    "call `"$VsDevCmd`" -arch=amd64",
    "call `"$OneApiSetVars`" intel64 --force",
    "cmake -S `"$Repository/cpp`" -B `"$BuildDirectory`" -G Ninja -DINFERREF_BUILD_SYCL=ON -DCMAKE_CXX_COMPILER=icx-cl.exe -DCMAKE_BUILD_TYPE=Release",
    "cmake --build `"$BuildDirectory`" --target inferref_sycl_engine inferref_compare",
    "`"$Python`" -m inferref.cli.main suite run `"$Suite`" --adapter `"$Adapter`" --runs-dir `"$SuiteRuns`" --json > `"$EvidenceDirectory/suite-run.json`"",
    "`"$Python`" -m inferref.cli.main suite report `"$EvidenceDirectory/suite-run.json`" --output `"$EvidenceDirectory/report.html`""
) -join " && "
Invoke-NativeCommand `
    -FilePath "cmd.exe" `
    -ArgumentList @("/d", "/s", "/c", $BuildCommand) `
    -Description "SYCL build or positive suite gate"

$Comparator = Join-Path $BuildDirectory "inferref_compare.exe"
$SuiteReport = Get-Content -LiteralPath (Join-Path $EvidenceDirectory "suite-run.json") -Raw | ConvertFrom-Json
$DeviceEvidence = @()
foreach ($CaseResult in $SuiteReport.cases) {
    $Run = $CaseResult.results[0].run
    $Device = Get-Content -LiteralPath (Join-Path $Run.output "inferref-sycl-device.json") -Raw | ConvertFrom-Json
    if ($Device.device_type -ne "gpu" -or $Device.backend -ne "ext_oneapi_level_zero" -or $Device.vendor -notmatch "Intel") {
        throw "case $($CaseResult.id) did not execute on an Intel Level Zero GPU"
    }
    if ($ExpectedDeviceNameRegex -and $Device.name -notmatch $ExpectedDeviceNameRegex) {
        throw "case $($CaseResult.id) device name '$($Device.name)' does not match required pattern '$ExpectedDeviceNameRegex'"
    }
    $DeviceEvidence += [PSCustomObject]@{ case = $CaseResult.id; device = $Device }
    $Manifest = Get-Content -LiteralPath (Join-Path $Run.testcase "testcase.json") -Raw | ConvertFrom-Json
    foreach ($Output in $Manifest.outputs) {
        Invoke-NativeCommand `
            -FilePath $Comparator `
            -ArgumentList @(
                (Join-Path $Run.testcase $Output.payload),
                (Join-Path $Run.output "$($Output.name).irtensor")
            ) `
            -Description "C++ comparator positive check for $($CaseResult.id)/$($Output.name)" `
            -CaptureOutput | Out-Null
    }
}
$DeviceEvidence | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $EvidenceDirectory "device-evidence.json") -Encoding utf8
$NegativeCases = @(
    @{ Name = "rmsnorm"; Case = "rmsnorm-float32"; Output = "y" },
    @{ Name = "rope"; Case = "rope-dim4"; Output = "q_embed" },
    @{ Name = "kv-cache"; Case = "kv-index"; Output = "cache_out" }
)
foreach ($Item in $NegativeCases) {
    $CaseDirectory = Join-Path $Repository "corpus/xpu-v0.1/cases/$($Item.Case)"
    $NegativeOutput = Join-Path $EvidenceDirectory "negative-$($Item.Name)"
    New-Item -ItemType Directory -Force -Path $NegativeOutput | Out-Null
    Invoke-NativeCommand `
        -FilePath $Engine `
        -ArgumentList @("--testcase", $CaseDirectory, "--output", $NegativeOutput, "--inject-error") `
        -Description "$($Item.Name) negative engine run" `
        -ExpectedExitCode 0 `
        -CombinedOutputPath (Join-Path $NegativeOutput "engine.log")
    Invoke-NativeCommand `
        -FilePath $Comparator `
        -ArgumentList @(
            (Join-Path $CaseDirectory "reference/$($Item.Output).irtensor"),
            (Join-Path $NegativeOutput "$($Item.Output).irtensor")
        ) `
        -Description "$($Item.Name) C++ negative comparison" `
        -ExpectedExitCode 1 `
        -CombinedOutputPath (Join-Path $NegativeOutput "cpp-compare.txt")
    $PythonCompareJson = Join-Path $NegativeOutput "python-compare.json"
    $PythonCompareStderr = Join-Path $NegativeOutput "python-compare.stderr.log"
    Invoke-NativeCommand `
        -FilePath $Python `
        -ArgumentList @("-m", "inferref.cli.main", "compare", $CaseDirectory, $NegativeOutput, "--json") `
        -Description "$($Item.Name) Python negative comparison" `
        -ExpectedExitCode 1 `
        -StdoutPath $PythonCompareJson `
        -StderrPath $PythonCompareStderr
    $PythonCompareResult = Get-Content -LiteralPath $PythonCompareJson -Raw | ConvertFrom-Json
    if ($null -eq $PythonCompareResult -or $PythonCompareResult.status -ne "fail") {
        throw "$($Item.Name) Python negative comparison JSON status was '$($PythonCompareResult.status)', expected 'fail'"
    }
}

# The executable is native: its dependency table must not contain Python or PyTorch.
$DependencyLines = Invoke-NativeCommand `
    -FilePath "dumpbin" `
    -ArgumentList @("/dependents", $Engine) `
    -Description "dumpbin /dependents check" `
    -CaptureOutput
$Dependencies = (($DependencyLines | ForEach-Object { "$_" }) -join "`n").Trim()
if ([string]::IsNullOrWhiteSpace($Dependencies)) {
    throw "dumpbin /dependents returned empty dependency output for '$Engine'"
}
if ($Dependencies -match "(?i)(python|torch)") { throw "native SYCL engine unexpectedly depends on Python/PyTorch" }
$Dependencies | Set-Content -LiteralPath (Join-Path $EvidenceDirectory "native-dependencies.txt") -Encoding utf8
Write-Host "SYCL gate PASS: $($SuiteReport.counts.pass) positive cells and 3 injected-error cases"
