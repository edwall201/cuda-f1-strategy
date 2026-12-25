# Reports which of the tools this project needs are installed.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\check_env.ps1

$allFound = $true

function Write-Check([string]$Name, [string]$Detail, [string]$Hint) {
    if ($Detail) {
        Write-Host ("[ok]      {0,-16} {1}" -f $Name, $Detail) -ForegroundColor Green
    } else {
        Write-Host ("[missing] {0,-16} {1}" -f $Name, $Hint) -ForegroundColor Yellow
        $script:allFound = $false
    }
}

# GPU and driver
$gpu = $null
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $gpu = (& nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader | Select-Object -First 1)
    $m = (& nvidia-smi) | Select-String 'CUDA (?:UMD )?Version:\s*([\d.]+)' | Select-Object -First 1
    if ($m) { $gpu = "$gpu  (driver supports CUDA <= $($m.Matches[0].Groups[1].Value))" }
}
Write-Check 'NVIDIA driver' $gpu 'nvidia-smi not found: install the NVIDIA GPU driver'

# CUDA toolkit
$nvcc = (Get-Command nvcc -ErrorAction SilentlyContinue).Source
if (-not $nvcc) {
    # Fall back to the machine-wide value in case this terminal predates the install.
    $cudaPath = [Environment]::GetEnvironmentVariable('CUDA_PATH', 'Machine')
    if ($cudaPath -and (Test-Path "$cudaPath\bin\nvcc.exe")) { $nvcc = "$cudaPath\bin\nvcc.exe" }
}
$nvccDetail = $null
if ($nvcc) {
    $v = (& $nvcc --version) | Select-String 'release ([\d.]+)' | Select-Object -First 1
    $nvccDetail = if ($v) { "CUDA $($v.Matches[0].Groups[1].Value)  ($nvcc)" } else { $nvcc }
}
Write-Check 'CUDA toolkit' $nvccDetail 'nvcc not found: install the CUDA Toolkit (after Visual Studio)'

# MSVC, plus the CMake and Ninja that ship with it
$vs = $null
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (Test-Path $vswhere) {
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
}
$vsDetail = $null
if ($vs) {
    $vsName = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property displayName
    $vsDetail = "$vsName  ($vs)"
}
Write-Check 'MSVC' $vsDetail 'install Visual Studio Build Tools with "Desktop development with C++"'

$cmake = (Get-Command cmake -ErrorAction SilentlyContinue).Source
if (-not $cmake -and $vs) {
    $candidate = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
    if (Test-Path $candidate) { $cmake = $candidate }
}
Write-Check 'CMake' $cmake 'not found: add "C++ CMake tools for Windows" in the Visual Studio installer'

$ninja = (Get-Command ninja -ErrorAction SilentlyContinue).Source
if (-not $ninja -and $vs) {
    $candidate = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe'
    if (Test-Path $candidate) { $ninja = $candidate }
}
Write-Check 'Ninja' $ninja 'not found: comes with "C++ CMake tools for Windows"'

# Nsight Compute (installed with the CUDA toolkit)
$ncu = (Get-Command ncu -ErrorAction SilentlyContinue).Source
if (-not $ncu) {
    $ncu = Get-ChildItem 'C:\Program Files\NVIDIA Corporation\Nsight Compute*\ncu.bat' -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
}
Write-Check 'Nsight Compute' $ncu 'ncu not found: installed with the CUDA toolkit'

Write-Host ''
if ($allFound) {
    Write-Host 'Everything is in place. Build with: scripts\build.ps1'
    Write-Host 'Profiling needs GPU counter access: NVIDIA Control Panel > Developer > Manage GPU Performance Counters > Allow access to all users.'
} else {
    Write-Host 'Install the missing tools, open a new terminal and run this script again.'
    Write-Host 'If nvcc rejects your MSVC version, install a newer CUDA toolkit (update the GPU driver first if needed).'
    exit 1
}
