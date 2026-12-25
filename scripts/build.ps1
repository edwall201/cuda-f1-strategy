# Configures, builds and tests the project with MSVC + Ninja.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\build.ps1 [-Config Release] [-CpuOnly] [-Clean] [-NoTest]
#        [-CudaArch 86]   the oldest GPU that it has to run on: 75 for the RTX 20 series, 86 for the 30, 89 for the 40,
#                         and 120 for the 50, from CUDA 12.8 on
#        [-Portable]      programs that find their data next to them, in build-portable: for scripts\package.ps1

param(
    [ValidateSet('Release', 'RelWithDebInfo', 'Debug')]
    [string]$Config = 'Release',
    [switch]$CpuOnly,
    [switch]$Clean,
    [switch]$NoTest,
    [string]$CudaArch = '86',
    [switch]$Portable
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root $(if ($Portable) { 'build-portable' } else { 'build' })

# Load the MSVC environment unless this is already a Developer PowerShell.
if (-not (Get-Command cl -ErrorAction SilentlyContinue)) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $vs = $null
    if (Test-Path $vswhere) {
        $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    }
    if (-not $vs) {
        throw 'MSVC not found. Install Visual Studio Build Tools with "Desktop development with C++".'
    }
    # VsDevCmd calls vswhere by name, so it has to be on PATH.
    $env:PATH = (Split-Path -Parent $vswhere) + ';' + $env:PATH
    Import-Module (Join-Path $vs 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
}

# A terminal opened before the CUDA install will not have nvcc on PATH yet.
if (-not $CpuOnly -and -not (Get-Command nvcc -ErrorAction SilentlyContinue)) {
    $cudaPath = [Environment]::GetEnvironmentVariable('CUDA_PATH', 'Machine')
    if ($cudaPath -and (Test-Path (Join-Path $cudaPath 'bin\nvcc.exe'))) {
        $env:CUDA_PATH = $cudaPath
        $env:PATH = (Join-Path $cudaPath 'bin') + ';' + $env:PATH
    } else {
        throw 'nvcc not found. Install the CUDA Toolkit, or build with -CpuOnly.'
    }
}

if ($Clean -and (Test-Path $build)) {
    Remove-Item -Recurse -Force $build
}

$options = @("-DCMAKE_BUILD_TYPE=$Config", "-DF1_PORTABLE=$(if ($Portable) { 'ON' } else { 'OFF' })")
if ($CpuOnly) {
    $options += '-DF1_ENABLE_CUDA=OFF'
} else {
    $options += '-DF1_ENABLE_CUDA=ON', "-DCMAKE_CUDA_ARCHITECTURES=$CudaArch"
}
cmake -S $root -B $build -G Ninja @options
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

cmake --build $build
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (-not $NoTest) {
    ctest --test-dir $build --output-on-failure --parallel 4
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host ''
Write-Host "Built $build\f1_strategy.exe."
