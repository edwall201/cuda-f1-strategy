# Dot-sourced by profile.ps1 and profile_all.ps1: finds ncu.exe and prepares its environment.

function Find-Ncu {
    # Use ncu.exe itself, not the ncu.bat wrapper that the installer puts on PATH: a batch file
    # runs through cmd, which treats ^ | & < > as special characters (--races 2^24 would reach
    # f1_bench as 224, and a kernel regex with | would start a pipe).
    $ncu = (Get-Command ncu -ErrorAction SilentlyContinue).Source
    if ($ncu -like '*.bat') {
        $ncu = Join-Path (Split-Path $ncu) 'target\windows-desktop-win7-x64\ncu.exe'
    }
    if (-not $ncu -or -not (Test-Path $ncu)) {
        $ncu = Get-ChildItem 'C:\Program Files\NVIDIA Corporation\Nsight Compute*\target\windows-desktop-win7-x64\ncu.exe' -ErrorAction SilentlyContinue |
            Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
    }
    if (-not $ncu) {
        throw 'ncu.exe not found. It is installed with the CUDA toolkit (Nsight Compute).'
    }
    return $ncu
}

# On startup ncu copies its section and rule files into the Documents folder. Nsight Compute
# 2024.2.1 crashed doing that (in ucrtbase.dll) on a machine whose Documents folder is a
# OneDrive folder with a non-ASCII name. With this set, ncu reads them from its install folder.
$env:NV_COMPUTE_PROFILER_DISABLE_STOCK_FILE_DEPLOYMENT = '1'
