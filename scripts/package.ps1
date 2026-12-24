# Packs the programs for another Windows computer, which then needs no compiler, no CUDA toolkit and no Python: unpack
# dist\cuda-f1-strategy.zip there and open start.cmd. Without an NVIDIA GPU the engines for the CPU do the work.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\package.ps1 [-CpuOnly] [-CudaArch "75;86"] [-AllRaces] [-NoTest]
#        -CudaArch   the GPUs it has code for: 75 for the RTX 20 series, 86 for the 30 and later ones
#        -AllRaces   with races\laps, for a computer of your own: that data is not ours to redistribute

param(
    [switch]$CpuOnly,
    [string]$CudaArch = '75;86',
    [switch]$AllRaces,
    [switch]$NoTest
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$package = Join-Path $root 'dist\cuda-f1-strategy'
$programs = 'f1_server.exe', 'f1_strategy.exe', 'f1_bench.exe'

& (Join-Path $PSScriptRoot 'build.ps1') -Portable -CpuOnly:$CpuOnly -CudaArch $CudaArch -NoTest:$NoTest
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (Test-Path $package) {
    Remove-Item -Recurse -Force $package
}
New-Item -ItemType Directory -Force "$package\races", "$package\web", "$package\licenses" | Out-Null
$programs | ForEach-Object { Copy-Item "$root\build-portable\$_" $package }
Copy-Item "$PSScriptRoot\package\*" $package
Copy-Item "$root\web\index.html" "$package\web"
Copy-Item "$root\races\2024_spain.txt" "$package\races"
Copy-Item "$root\third_party\httplib\LICENSE" "$package\licenses\cpp-httplib.txt"
if ($AllRaces) {
    Copy-Item -Recurse "$root\races\laps" "$package\races"
}

# What the programs load, and what that loads, is either a runtime library of Visual C++, which goes next to them, or a
# part of Windows.
$todo = [System.Collections.Generic.Queue[string]]$programs
while ($todo.Count) {
    $file = $todo.Dequeue()
    $names = dumpbin /nologo /dependents "$package\$file" | Select-String '^\s+(\S+\.dll)$' | ForEach-Object { $_.Matches[0].Groups[1].Value }
    foreach ($dll in $names) {
        if (Test-Path "$package\$dll") { continue }
        $runtime = Get-ChildItem "$env:VCToolsRedistDir\x64\*\$dll" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($runtime) {
            Copy-Item $runtime.FullName $package
            $todo.Enqueue($dll)
        } elseif ($dll -match '^(msvcp|vcruntime|concrt|vcomp)') {
            # This computer has it, or nothing would run here. The next one may not.
            throw "$file needs $dll, but the Build Tools were installed without the files to pass on (VC\Redist)."
        } elseif ($dll -notlike 'api-ms-win-*' -and -not (Test-Path "$env:WINDIR\System32\$dll")) {
            throw "$file needs $dll, which is neither part of Windows nor of Visual C++."
        }
    }
}

# Nobody has to know where this computer keeps the source code.
foreach ($program in $programs) {
    $text = [IO.File]::ReadAllText("$package\$program", [Text.Encoding]::GetEncoding(28591))
    if ($text.Replace('/', '\').IndexOf($root, [StringComparison]::OrdinalIgnoreCase) -ge 0) {
        throw "$program has the path $root in it."
    }
}

Push-Location $env:TEMP  # so that it finds only what is in the package
& "$package\f1_strategy.exe" --lap 17 --car NOR --races 2^16
Pop-Location
if ($LASTEXITCODE -ne 0) { throw 'The packed program does not work.' }

Compress-Archive -Force $package "$package.zip"
Write-Host ''
Write-Host ('Packed {0}.zip, {1:N1} MB.' -f $package, ((Get-Item "$package.zip").Length / 1MB))
