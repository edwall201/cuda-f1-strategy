# Pit now, or later? An F1 strategy simulator in CUDA

[![CI](https://github.com/edwall201/cuda-f1-strategy/actions/workflows/ci.yml/badge.svg)](https://github.com/edwall201/cuda-f1-strategy/actions/workflows/ci.yml)

This program simulates the rest of a Grand Prix, up to a million times for every lap on which a driver could change tyres,
and shows which lap gives the best chance to win. Safety cars, retirements, slow pit stops, overtaking and the stops of the
other teams are random. The numbers behind them are fitted to the timing data of real races.

On the GPU of a laptop (RTX 3070) it simulates **87 million races per second**, fast enough to redraw the whole curve
while a slider moves. That is about 10 times as fast as a CPU version with the same design, AVX-512 and all 8 threads, and
about 280 times as fast as plain C++ on the same threads.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/page_dark.jpg">
  <img src="docs/page_light.jpg" width="900" alt="The page: Norris after lap 17 of the 2024 Spanish Grand Prix, the chance to win for a stop on each lap to come, and the finishing positions for the chosen lap.">
</picture>

**The question in the picture.** Spain 2024: Verstappen comes in at the end of lap 17, and Norris is 0.8 s behind. Should
Norris follow on the next lap? That wins 49.8% of the simulated races, and waiting until lap 26 wins 51.0%. The difference
of 1.2 percentage points is known to ±0.1, because both plans meet the same safety cars and the same luck. In the real race
Norris stopped on lap 23 and finished second, 2.2 s behind.

[Run it](#run-it) · [Speed](#speed) · [How it is checked](#how-it-is-checked) · [What it leaves out](#what-it-leaves-out) ·
[The model](docs/model.md) · [Optimization log](docs/optimization_log.md)

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/speed_dark.svg">
  <img src="docs/speed_light.svg" width="760" alt="Million races per second: cpu_omp 0.31, cpu_avx2 3.9, cpu_avx512 8.1, gpu_v0 1.6, gpu_v1 6.0, gpu_v2 12.4, gpu_v3 21.4, gpu_v4 71.2, gpu_v5 86.5.">
</picture>

A race is one simulation of 20 cars over 49 laps under one plan. All engines simulate exactly the same races. They took
turns in 3 processes with 15 rounds each ([`results/speed.csv`](results/speed.csv)).

- **Cars affect each other**, so the running order changes on every lap. The first version kept the cars in an array and
  spent its time waiting for memory. v1 to v3 shrink the cars, then move the order into registers and the tables into
  shared memory.
- **The largest change in design is v4.** The lanes of a warp no longer run different races, but the same race under
  different plans. They meet the same safety cars and retirements at the same time, so they rarely need different branches,
  and they share the random numbers.
- **The obvious mapping loses.** `gpu_warp`, with one lane per car, keeps more lanes busy and issues more instructions per
  cycle than v5. It is still 11 times slower, because it needs 11 times as many instructions.
- **v5 runs into the power limit** of the laptop. From there on only less work helps, not fewer idle cycles.

The [optimization log](docs/optimization_log.md) has the measurements of each step, and the experiments that did not pay.

## How it is checked

**Equal, not close.** Every time is a whole number of milliseconds, like the official timing, and every random number
depends only on the race, the lap and the car that it is for. So a race has one correct result. Each engine has to
reproduce the races of a [reference](src/cpu/cpu_ref.cpp) that is written to be read: 3.3 million races in 16 scenarios,
with the same places and the same times to the millisecond.

**Mistakes on purpose.** 88 of them, one at a time, in the fastest GPU version, the CPU versions, the choice of the later
stops and the server. The tests noticed 81. Three do not change any result, one only makes the chosen plans look slightly
better, and three led to new tests.

**Forecasts of real races.** 56 dry races from 2024 to 2026, forecast from 25, 50 and 75% of the distance with what was
known then. No constant was tuned on them. The score is the mean error in places, and less for a forecast that spreads its
chances well:

| Positions stay as they are | As usual for cars in that position | Simulation |
|---:|---:|---:|
| 2.00 | 1.49 | **1.14** |

**The decision itself** has no true answer to compare with, because nobody knows what would have happened. The closest
thing are pairs of cars that ran close together and stopped some laps apart: what was the earlier stop worth? These are
the 999 pairs from 2024 on, without another 153 in which one car lost more than 8 s:

| Stopped earlier by | Pairs | Expected | In reality |
|---|---:|---:|---:|
| 1 lap | 353 | 1.15 s | 1.13 ± 0.16 s |
| 2 laps | 150 | 2.18 s | 1.97 ± 0.31 s |
| 3–4 laps | 184 | 3.59 s | 3.83 ± 0.31 s |
| 5–8 laps | 312 | 5.47 s | 6.01 ± 0.35 s |

## What it leaves out

Rain, red flags, lapped cars, damage, team orders, time penalties and special tyre rules. Simulated races have about a
third more passes than real ones, and the chances to win are a little too cautious.
[The model](docs/model.md#the-honest-footnotes) has the details.

## Run it

You need an NVIDIA GPU, the CUDA Toolkit 12 and the Visual Studio Build Tools with "Desktop development with C++".
`scripts\check_env.ps1` says what is missing. The build is for the RTX 30 series and later; for the RTX 20 series add
`-CudaArch 75`.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build.ps1    # builds and tests; -CpuOnly without a GPU
build\f1_server.exe                                           # the page: open http://127.0.0.1:8017
```

On the page you can drag the lap of the stop, change the driver, the tyres and their wear, send out a safety car, and
switch between all the engines: the answer stays the same, only the waiting changes. The server listens on this computer
only.

How many stops follow the next one depends on the traffic and on what counts: a win, the podium, the top 10 or the mean
place. So for each lap the programs first try no, one and two more stops in a short simulation, and keep
[what is best](docs/model.md#the-plans-that-are-compared).

The controls are glass, in the style of Apple's Liquid Glass. They blur what is behind them and, in Chrome and Edge, bend it
at the rim as real glass would. *Tinted*, in the corner of the page, makes them nearly opaque.

```powershell
build\f1_strategy.exe --lap 17 --car NOR          # the same question on the command line
build\f1_strategy.exe --lap 17 --car NOR --sc     # and if a safety car comes out now?
build\f1_bench.exe                                # times every engine, half a minute
```

On Linux it builds with CMake and GCC. CI runs the CPU engines there and compiles the kernels, but the GPU engines have
only been run on Windows.

### Other races

The repository has one moment of one race. Every dry race without a red flag since 2023, lap by lap, can be made from public
timing data. The download is about 60 MB and stays out of git.

```powershell
python -m venv .venv
.venv\Scripts\pip install -r calibrate\requirements.txt
.venv\Scripts\python calibrate\fetch.py           # downloads the timing data
.venv\Scripts\python calibrate\fit.py             # writes races\laps\*.txt, which the programs then find
.venv\Scripts\python calibrate\validate.py        # repeats the comparison with the real races
```

## Where things are

| File | What it is |
|---|---|
| [`src/cpu/cpu_ref.cpp`](src/cpu/cpu_ref.cpp) | the rules of a race, written to be read |
| [`src/cpu/simd_race.h`](src/cpu/simd_race.h) | the same for vectors of 8 (AVX2) and 16 plans (AVX-512) |
| [`src/gpu/`](src/gpu) | the GPU versions, one file each (v3 is an option of v2) |
| [`src/planner.cpp`](src/planner.cpp), [`src/choice.cpp`](src/choice.cpp) | the fastest stops alone on the track, and how many of them are best in traffic |
| [`src/live_page.cpp`](src/live_page.cpp), [`web/index.html`](web/index.html) | the server and the page |
| [`calibrate/`](calibrate) | downloads the data, fits the parameters, checks the forecasts |
| [`tests/`](tests) | rules with known answers, engine against engine, the fit on races that the simulator made up |

## Data and credits

Timing data: [OpenF1](https://openf1.org) and [Jolpica](https://github.com/jolpica/jolpica-f1) (CC BY-NC-SA 4.0). The race
file in this repository holds fitted parameters and the result, not the data itself. The web server is
[cpp-httplib](https://github.com/yhirose/cpp-httplib) (MIT). For a more detailed race simulator in Python, see
[TUMFTM/race-simulation](https://github.com/TUMFTM/race-simulation).

This project is unofficial and not associated in any way with the Formula 1 companies. F1, FORMULA ONE, FORMULA 1, GRAND
PRIX and related marks are trade marks of Formula One Licensing B.V.
