# Times every engine on the default question and writes results\speed.csv: several processes, in each of which the engines
# take turns. Slow engines get fewer races. Leave the computer alone while it runs, about 5 minutes.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\time_engines.ps1 [-Processes 3] [-Rounds 15]

param(
    [int]$Processes = 3,
    [int]$Rounds = 15
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$bench = Join-Path $root 'build\f1_bench.exe'
$csv = Join-Path $root 'results\speed.csv'
if (-not (Test-Path $bench)) { throw 'Build first: scripts\build.ps1' }

# Another program that works at the same time would be measured too.
$load = (Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average
if ($load -gt 15) { Write-Warning "The CPU is $load% busy already." }

if (Test-Path $csv) { Remove-Item $csv }
$engines = 'cpu_ref@512,cpu_omp@4096,cpu_avx2,cpu_avx512,gpu_v0,gpu_v1,gpu_v2,gpu_v3,gpu_warp,gpu_v4,gpu_v5'
for ($i = 1; $i -le $Processes; $i++) {
    Write-Host "Process $i of $Processes"
    & $bench --engines $engines --races '2^16' --rounds $Rounds --csv $csv
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
