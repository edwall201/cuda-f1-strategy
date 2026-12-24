# Profiles a launch of each engine with Nsight Compute, saves the reports under profiles\ (not tracked), and writes the
# metrics that matter to results\ncu.csv, one line per engine. gpu_v6 needs three launches for all the plans.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\profile.ps1 -Engines gpu_v0,gpu_v1 [-Races 2^16] [-ExportOnly]
#
# ncu locks the clock of the GPU at its base value and runs the kernel several times. So compare its times only with each
# other, and take the speed from f1_bench. With 2^16 races, a launch is as large as in the runs of time_engines.ps1.
#
# Needs access to the GPU's counters: NVIDIA Control Panel > Desktop > Enable Developer Settings, then Developer > Manage
# GPU Performance Counters > Allow access to all users. Or run it from an elevated terminal.

param(
    [Parameter(Mandatory = $true)][string]$Engines,
    [string]$Races = '2^16',
    [string]$BenchArgs = '',
    [string]$Kernel = 'race_kernel',
    [int]$Skip = 0,
    [switch]$ExportOnly
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'ncu_env.ps1')
$ncu = Find-Ncu
$profiles = Join-Path $root 'profiles'
New-Item -ItemType Directory -Force $profiles | Out-Null

# How many launches of the kernel simulate the 48 plans of the default question, where it is not one.
$launches = @{ gpu_v6 = 3 }

# Column, metric (in base units), divisor, decimals, and what to do with several launches ('mean': weighted by their cycles).
$metrics = @(
    @('duration_ms',            'gpu__time_duration.sum',                                                       1e6, 3, 'sum'),
    @('sm_mcycles',             'sm__cycles_elapsed.avg',                                                       1e6, 3, 'sum'),
    @('registers',              'launch__registers_per_thread',                                                 1,   0, 'max'),
    @('shared_bytes',           'launch__shared_mem_per_block',                                                 1,   0, 'max'),
    @('block_size',             'launch__block_size',                                                           1,   0, 'max'),
    @('threads',                'launch__thread_count',                                                         1,   0, 'sum'),
    @('occupancy_pct',          'sm__maximum_warps_per_active_cycle_pct',                                       1,   1, 'mean'),
    @('warp_instructions_m',    'smsp__inst_executed.sum',                                                      1e6, 2, 'sum'),
    @('active_threads',         'smsp__thread_inst_executed_per_inst_executed.ratio',                           1,   2, 'mean'),
    @('issue_active_pct',       'smsp__issue_active.avg.pct_of_peak_sustained_active',                          1,   1, 'mean'),
    @('alu_pct',                'sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active',                  1,   1, 'mean'),
    @('fma_pct',                'sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active',                  1,   1, 'mean'),
    @('lsu_pct',                'sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active',                  1,   1, 'mean'),
    @('local_loads_m',          'smsp__sass_inst_executed_op_local_ld.sum',                                     1e6, 2, 'sum'),
    @('local_stores_m',         'smsp__sass_inst_executed_op_local_st.sum',                                     1e6, 2, 'sum'),
    @('shared_loads_m',         'smsp__sass_inst_executed_op_shared_ld.sum',                                    1e6, 2, 'sum'),
    @('shared_stores_m',        'smsp__sass_inst_executed_op_shared_st.sum',                                    1e6, 2, 'sum'),
    @('l1_hit_pct',             'l1tex__t_sector_hit_rate.pct',                                                 1,   1, 'mean'),
    @('dram_read_gb',           'dram__bytes_read.sum',                                                         1e9, 3, 'sum'),
    # For the roofline: instructions counted for each lane that takes part, and what passes through each memory.
    @('lane_instructions_m',    'smsp__thread_inst_executed_pred_on.sum',                                       1e6, 1, 'sum'),
    @('l2_gb',                  'lts__t_bytes.sum',                                                             1e9, 3, 'sum'),
    @('dram_gb',                'dram__bytes.sum',                                                              1e9, 3, 'sum'),
    @('branches_uniform_pct',   'smsp__sass_average_branch_targets_threads_uniform.pct',                        1,   1, 'mean'),
    # Warps that wait, per warp that issues an instruction, by reason.
    @('wait_constants',         'smsp__average_warps_issue_stalled_imc_miss_per_issue_active.ratio',            1,   2, 'mean'),
    @('wait_global_or_local',   'smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio',     1,   2, 'mean'),
    @('wait_shared',            'smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio',    1,   2, 'mean'),
    @('wait_memory_queue',      'smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio',         1,   2, 'mean'),
    @('wait_shared_queue',      'smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio',        1,   2, 'mean'),
    @('wait_arithmetic',        'smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio',  1,   2, 'mean'),
    @('wait_fixed',             'smsp__average_warps_issue_stalled_wait_per_issue_active.ratio',                1,   2, 'mean'),
    @('wait_dispatch',          'smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio',      1,   2, 'mean'),
    @('wait_branch',            'smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio',    1,   2, 'mean'),
    @('wait_instructions',      'smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio',      1,   2, 'mean'),
    @('wait_barrier',           'smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio',             1,   2, 'mean'),
    @('ready_not_selected',     'smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio',        1,   2, 'mean')
)

$names = ($metrics | ForEach-Object { $_[1] }) -join ','

$rows = @()
foreach ($engine in $Engines -split ',') {
    $report = Join-Path $profiles $engine
    if (-not $ExportOnly) {
        $start = Get-Date
        $extra = @($BenchArgs -split '\s+' | Where-Object { $_ })
        # --import-source keeps the sources in the report, so that its line numbers stay right after an edit.
        $count = if ($launches[$engine]) { $launches[$engine] } else { 1 }
        & $ncu --set full --metrics $names --import-source yes --kernel-name "regex:$Kernel" --launch-skip $Skip --launch-count $count `
            --force-overwrite -o $report (Join-Path $root 'build\f1_bench.exe') --engines $engine --races $Races --rounds 1 `
            --warmup 0 @extra | Out-Null
        $written = Get-Item "$report.ncu-rep" -ErrorAction SilentlyContinue
        if ($LASTEXITCODE -ne 0 -or -not $written -or $written.LastWriteTime -lt $start) {
            throw "ncu wrote no report for $engine."
        }
    }
    $csv = & $ncu --import "$report.ncu-rep" --csv --page raw --print-units base --metrics $names
    $header = ($csv | Select-String -Pattern '^"ID"' | Select-Object -First 1).LineNumber
    $table = $csv[($header - 1)..($csv.Count - 1)] | ConvertFrom-Csv
    $parts = @($table | Where-Object { $_.ID })
    $cycles = @($parts | ForEach-Object { [double]($_.'sm__cycles_elapsed.avg' -replace ',', '') })
    $row = [ordered]@{ engine = $engine }
    foreach ($m in $metrics) {
        $values = @($parts | ForEach-Object { $_.($m[1]) } | Where-Object { $_ } | ForEach-Object { [double]($_ -replace ',', '') })
        if ($values.Count -ne $parts.Count) { $row[$m[0]] = ''; continue }
        $value = switch ($m[4]) {
            'sum' { ($values | Measure-Object -Sum).Sum }
            'max' { ($values | Measure-Object -Maximum).Maximum }
            'mean' {
                $weighted = 0.0
                for ($i = 0; $i -lt $values.Count; $i++) { $weighted += $values[$i] * $cycles[$i] }
                $weighted / ($cycles | Measure-Object -Sum).Sum
            }
        }
        $row[$m[0]] = [math]::Round($value / $m[2], $m[3])
    }
    $rows += [pscustomobject]$row
}

$out = Join-Path $root 'results\ncu.csv'
if (Test-Path $out) {
    $done = $rows.engine
    $rows = @(Import-Csv $out | Where-Object { $_.engine -notin $done }) + $rows
}
$rows | Sort-Object { [int](($_.engine -replace '\D', '') + '0') }, engine | Export-Csv -NoTypeInformation -Encoding ASCII $out
$rows | Where-Object { $_.engine -in ($Engines -split ',') } | Format-List
