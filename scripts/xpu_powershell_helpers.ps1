# Shared native-command helpers for Windows XPU CI and runner provisioning.
# Compatible with both Windows PowerShell 5.1 and PowerShell 7+.

function Assert-NativeExitCode {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Description,

        [int]$ExpectedExitCode = 0,

        [int]$ActualExitCode = $LASTEXITCODE
    )

    if ($ActualExitCode -ne $ExpectedExitCode) {
        throw "$Description failed: expected exit code $ExpectedExitCode, got $ActualExitCode"
    }
}

function Invoke-NativeCommand {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FilePath,

        [string[]]$ArgumentList = @(),

        [string]$Description = "",

        [int]$ExpectedExitCode = 0,

        [switch]$CaptureOutput,

        [string]$StdoutPath = "",

        [string]$StderrPath = "",

        [string]$CombinedOutputPath = ""
    )

    if ([string]::IsNullOrWhiteSpace($Description)) {
        $Description = $FilePath
    }

    if (-not [string]::IsNullOrWhiteSpace($CombinedOutputPath)) {
        if ($CaptureOutput -or -not [string]::IsNullOrWhiteSpace($StdoutPath) -or -not [string]::IsNullOrWhiteSpace($StderrPath)) {
            throw "Invoke-NativeCommand cannot combine -CombinedOutputPath with -CaptureOutput, -StdoutPath, or -StderrPath"
        }
        if ($CombinedOutputPath -match '\.json$') {
            throw "Invoke-NativeCommand refuses to merge stderr into JSON output file '$CombinedOutputPath'"
        }
    }

    if ($CaptureOutput -and -not [string]::IsNullOrWhiteSpace($StdoutPath)) {
        throw "Invoke-NativeCommand cannot combine -CaptureOutput with -StdoutPath"
    }

    Get-Command -Name $FilePath -ErrorAction Stop | Out-Null

    $previousErrorAction = $ErrorActionPreference
    $hasNativePref = Test-Path -Path Variable:PSNativeCommandUseErrorActionPreference
    $previousNativePref = $false
    if ($hasNativePref) {
        $previousNativePref = [bool]$PSNativeCommandUseErrorActionPreference
    }

    $output = $null
    $exitCode = 0
    try {
        # Prevent Windows PowerShell 5.1 NativeCommandError and PowerShell 7.4+
        # PSNativeCommandUseErrorActionPreference from masking explicit
        # ExpectedExitCode validation (including expected non-zero exits).
        $ErrorActionPreference = "Continue"
        if ($hasNativePref) {
            $PSNativeCommandUseErrorActionPreference = $false
        }
        $global:LASTEXITCODE = 0

        if (-not [string]::IsNullOrWhiteSpace($CombinedOutputPath)) {
            & $FilePath @ArgumentList *> $CombinedOutputPath
        }
        elseif ($CaptureOutput) {
            if (-not [string]::IsNullOrWhiteSpace($StderrPath)) {
                $output = & $FilePath @ArgumentList 2> $StderrPath
            }
            else {
                $output = & $FilePath @ArgumentList
            }
        }
        elseif (-not [string]::IsNullOrWhiteSpace($StdoutPath) -and -not [string]::IsNullOrWhiteSpace($StderrPath)) {
            & $FilePath @ArgumentList > $StdoutPath 2> $StderrPath
        }
        elseif (-not [string]::IsNullOrWhiteSpace($StdoutPath)) {
            & $FilePath @ArgumentList > $StdoutPath
        }
        elseif (-not [string]::IsNullOrWhiteSpace($StderrPath)) {
            & $FilePath @ArgumentList 2> $StderrPath
        }
        else {
            & $FilePath @ArgumentList
        }

        $exitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousErrorAction
        if ($hasNativePref) {
            $PSNativeCommandUseErrorActionPreference = $previousNativePref
        }
    }

    Assert-NativeExitCode -Description $Description -ExpectedExitCode $ExpectedExitCode -ActualExitCode $exitCode

    if ($CaptureOutput) {
        return $output
    }
}
