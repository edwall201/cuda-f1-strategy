# Times every engine on the default question and writes results\speed.csv: several processes, in each of which the engines
# take turns. Then measures what the GPU can do at most, for the roofline: results\ceilings.csv. Leave the computer alone
# while it runs, about 5 minutes.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\time_engines.ps1 [-Processes 3] [-Rounds 15]

param(
    [int]$Processes = 3,
    [int]$Rounds = 15
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$bench = Join-Path $root 'build\f1_bench.exe'
$ceilings = Join-Path $root 'build\f1_ceilings.exe'  # not in a build without CUDA
$csv = Join-Path $root 'results\speed.csv'
$limits = Join-Path $root 'results\ceilings.csv'
if (-not (Test-Path $bench)) { throw 'Build first: scripts\build.ps1' }

# Another program that works at the same time would be measured too.
$load = (Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average
if ($load -gt 15) { Write-Warning "The CPU is $load% busy already." }

foreach ($old in $csv, $limits) { if (Test-Path $old) { Remove-Item $old } }
for ($i = 1; $i -le $Processes; $i++) {
    Write-Host "Process $i of $Processes"
    & $bench --rounds $Rounds --csv $csv
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    if (Test-Path $ceilings) {
        & $ceilings --csv $limits
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}
