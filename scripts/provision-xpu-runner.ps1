[CmdletBinding()]
param(
    [string]$Root = '',
    [string]$PythonVersion = '3.13.11'
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'xpu_powershell_helpers.ps1')

if ([string]::IsNullOrWhiteSpace($Root)) {
    if (-not [string]::IsNullOrWhiteSpace($env:INFERREF_RUNNER_ROOT)) {
        $Root = $env:INFERREF_RUNNER_ROOT
    }
    elseif (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $Root = Join-Path $env:LOCALAPPDATA 'InferRefRunner'
    }
    elseif (-not [string]::IsNullOrWhiteSpace($HOME)) {
        $Root = Join-Path $HOME 'InferRefRunner'
    }
}

if ([string]::IsNullOrWhiteSpace($Root)) {
    throw 'Unable to determine a runner root directory. Pass -Root <path> or set INFERREF_RUNNER_ROOT.'
}

$Root = $Root.Trim()
$environment = Join-Path $Root 'xpu-env'
New-Item -ItemType Directory -Force -Path $Root | Out-Null

Invoke-NativeCommand `
    -FilePath 'uv' `
    -ArgumentList @('python', 'install', $PythonVersion) `
    -Description "uv python install $PythonVersion"
Invoke-NativeCommand `
    -FilePath 'uv' `
    -ArgumentList @('venv', '--python', $PythonVersion, $environment) `
    -Description "uv venv creation at '$environment'"
$python = Join-Path $environment 'Scripts\python.exe'
Invoke-NativeCommand `
    -FilePath 'uv' `
    -ArgumentList @(
        'pip', 'install', '--python', $python,
        '--index-url', 'https://download.pytorch.org/whl/xpu',
        'torch==2.13.0+xpu'
    ) `
    -Description 'uv pip install torch XPU'
Invoke-NativeCommand `
    -FilePath 'uv' `
    -ArgumentList @(
        'pip', 'install', '--python', $python,
        'numpy==2.5.1',
        'pytest>=7,<10',
        'transformers==5.14.1'
    ) `
    -Description 'uv pip install runner dependencies'

$xpuProbe = @'
import torch
print(f"torch={torch.__version__}")
print(f"xpu_available={torch.xpu.is_available()}")
print(f"xpu_devices={torch.xpu.device_count()}")
if not torch.xpu.is_available():
    raise SystemExit("XPU is not available in the provisioned environment")
x = torch.arange(8, device="xpu")
torch.xpu.synchronize()
print(x.cpu())
'@
Invoke-NativeCommand `
    -FilePath $python `
    -ArgumentList @('-c', $xpuProbe) `
    -Description 'Python XPU verification probe'

Write-Host "XPU Python: $python"
Write-Host 'Set repository variable INFERREF_XPU_PYTHON to this path.'
