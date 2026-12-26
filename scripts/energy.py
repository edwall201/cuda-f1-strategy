"""How much energy does a race take? Reads what the GPU and the CPU draw while f1_bench runs one engine after the other.

Usage: python scripts/energy.py [gpu_v6 cpu_avx512 ...]

All engines take 10 minutes. Leave the computer alone while it runs. Writes results/energy.csv and prints a table.

The GPU says how much power its board draws (NVML; it has a counter for the energy, too, but that counts too much if it is
read often). The CPU counts the energy of the whole chip, which Windows has among its performance counters. The memory of
the computer is not in either of them. Only for Windows, and needs only the standard library.
"""
import csv
import ctypes
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "build" / "f1_bench.exe"
SECONDS = 11  # for each engine
TURNS = 3
SETTLED = 0.4, 0.9  # the part of a run that counts: the clocks have settled, and f1_bench is not done yet


class Raw(ctypes.Structure):
    _fields_ = [("status", wintypes.DWORD), ("time", wintypes.FILETIME), ("value", ctypes.c_longlong),
                ("base", ctypes.c_longlong), ("count", wintypes.DWORD)]


class Meters:
    def __init__(self):
        self.nvml, self.gpu = ctypes.CDLL("nvml.dll"), ctypes.c_void_p()
        self.nvml.nvmlInit_v2()
        self.nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.gpu))
        self.pdh, self.query, self.counter = ctypes.WinDLL("pdh.dll"), ctypes.c_void_p(), ctypes.c_void_p()
        self.pdh.PdhOpenQueryW(None, None, ctypes.byref(self.query))
        name = "\\Energy Meter(RAPL_Package0_PKG)\\Energy"
        if self.pdh.PdhAddEnglishCounterW(self.query, name, None, ctypes.byref(self.counter)) != 0:
            sys.exit(f"This computer has no counter {name}")

    def gpu_watts(self):
        milliwatts = ctypes.c_uint()
        self.nvml.nvmlDeviceGetPowerUsage(self.gpu, ctypes.byref(milliwatts))
        return milliwatts.value / 1000

    def cpu_joules(self):
        raw = Raw()
        self.pdh.PdhCollectQueryData(self.query)
        self.pdh.PdhGetRawCounterValue(self.counter, None, ctypes.byref(raw))
        return raw.value * 3600e-12  # it counts in 1e-12 Wh


def bench(engine, rounds):
    """Milliseconds per round, and races per round."""
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "times.csv"
        subprocess.run([BENCH, "--engines", engine, "--rounds", str(rounds), "--csv", file], check=True,
                       stdout=subprocess.DEVNULL)
        with open(file, encoding="ascii") as f:
            rows = list(csv.DictReader(f))
    return statistics.median(float(row["ms"]) for row in rows), int(rows[0]["plans"]) * int(rows[0]["races_per_plan"])


def measure(engine, meters):
    """Races per second, and the watts of the GPU and of the CPU."""
    ms, _ = bench(engine, 2)
    samples, done = [], threading.Event()

    def watch():
        while not done.wait(0.1):
            samples.append((time.perf_counter(), meters.gpu_watts(), meters.cpu_joules()))

    watcher = threading.Thread(target=watch)
    start = time.perf_counter()
    watcher.start()
    ms, races = bench(engine, max(5, round(1000 * SECONDS / ms)))
    end = time.perf_counter()
    done.set()
    watcher.join()
    first, last = (start + part * (end - start) for part in SETTLED)
    samples = [sample for sample in samples if first <= sample[0] <= last]
    cpu = (samples[-1][2] - samples[0][2]) / (samples[-1][0] - samples[0][0])
    return 1000 * races / ms, statistics.mean(gpu for _, gpu, _ in samples), cpu


def main():
    with open(ROOT / "results" / "speed.csv", encoding="ascii") as f:
        engines = sys.argv[1:] or list(dict.fromkeys(row["engine"] for row in csv.DictReader(f)))
    meters, rows = Meters(), []
    for turn in range(TURNS):
        for engine in engines:
            speed, gpu, cpu = measure(engine, meters)
            rows.append((engine, speed, gpu, cpu))
            print(f"{turn + 1}/{TURNS} {engine}: {speed / 1e6:.3f} M races/s, GPU {gpu:.1f} W, CPU {cpu:.1f} W", flush=True)
    if not sys.argv[1:]:
        with open(ROOT / "results" / "energy.csv", "w", encoding="ascii", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["engine", "races_per_second", "gpu_watts", "cpu_watts"])
            writer.writerows([engine, round(speed), f"{gpu:.1f}", f"{cpu:.1f}"] for engine, speed, gpu, cpu in rows)

    # An engine of the CPU does not need the GPU. But one of the GPU needs a CPU that feeds it.
    print("\n| Engine | GPU | CPU | Energy per race |\n|---|---:|---:|---:|")
    for engine in engines:
        speed, gpu, cpu = (statistics.median(row[k] for row in rows if row[0] == engine) for k in (1, 2, 3))
        gpu *= engine.startswith("gpu")
        print(f"| `{engine}` | {f'{gpu:.0f} W' if gpu else ''} | {cpu:.0f} W | {(gpu + cpu) / speed * 1e6:.3g} uJ |")


if __name__ == "__main__":
    main()
