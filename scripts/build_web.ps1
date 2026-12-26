# Builds the page without a server, with the simulator in the browser, into build-web\site. Any web server can hand it out,
# such as scripts\serve_web.py.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\build_web.ps1 [-Emsdk C:\emsdk] [-AllRaces]
#        -Emsdk      where Emscripten is, unless EMSDK says it. To get it:
#                      git clone https://github.com/emscripten-core/emsdk C:\emsdk
#                      C:\emsdk\emsdk.bat install 7.0.5
#                      C:\emsdk\emsdk.bat activate 7.0.5
#        -AllRaces   with races\laps, for a computer of your own: that data is not ours to redistribute

param(
    [string]$Emsdk = $env:EMSDK,
    [switch]$AllRaces
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root 'build-web'

$toolchain = if ($Emsdk) { Join-Path $Emsdk 'upstream\emscripten\cmake\Modules\Platform\Emscripten.cmake' }
if (-not $toolchain -or -not (Test-Path $toolchain)) {
    throw 'Emscripten not found. The first lines of this script say how to get it, and -Emsdk where it is.'
}

# CMake and Ninja come with the Visual Studio Build Tools, too.
if (-not (Get-Command cmake, ninja -ErrorAction SilentlyContinue | Select-Object -Skip 1)) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $vs = if (Test-Path $vswhere) { & $vswhere -latest -products * -property installationPath }
    $tools = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake"
    $env:PATH = "$tools\CMake\bin;$tools\Ninja;$env:PATH"
}

$races = if ($AllRaces) { 'ON' } else { 'OFF' }
cmake -S $root -B $build -G Ninja "-DCMAKE_TOOLCHAIN_FILE=$toolchain" -DCMAKE_BUILD_TYPE=Release "-DF1_ALL_RACES=$races"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
cmake --build $build --target site
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ''
Write-Host "Built $build\site. A browser does not run it from the folder, but from a web server, such as this one:"
Write-Host '    python scripts\serve_web.py'
