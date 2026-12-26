# Pit now, or later? An F1 strategy simulator in CUDA

[![CI](https://github.com/edwall201/cuda-f1-strategy/actions/workflows/ci.yml/badge.svg)](https://github.com/edwall201/cuda-f1-strategy/actions/workflows/ci.yml)

This program simulates the rest of a Grand Prix, up to a million times for every lap on which a driver could change tyres,
and shows which lap and which tyres give the best chance to win. Safety cars, retirements, slow pit stops, overtaking and the
stops of the other teams are random. The numbers behind them are fitted to the timing data of real races.

On the GPU of a laptop (RTX 3070) it simulates **122 million races per second**, fast enough to redraw the whole curve
while a slider moves. That is 11 to 13 times as fast as a CPU version with the same design, AVX-512 and all 8 threads, and
about 400 times as fast as plain C++ on the same threads.

<!-- No space in the first "prefers-color-scheme:dark", or GitHub's own dark theme shows everyone the still picture. -->

<picture>
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme:dark)" srcset="docs/page_dark.jpg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/page_light.jpg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/page_dark.webp">
  <img src="docs/page_light.webp" width="900" alt="The page: Norris after lap 17 of the 2024 Spanish Grand Prix, the advice and for which tyre wear it holds, the chance to win for a stop on each lap to come, and the finishing positions for the chosen lap.">
</picture>

*The page at its true speed. The tyre wear is dragged up and back, then a safety car comes out. Every new curve is simulated
at that moment.*

**The question in the picture.** Spain 2024: Verstappen comes in at the end of lap 17, and Norris is 0.8 s behind. Should
Norris follow on the next lap? That wins 48.4% of the simulated races. Staying out until lap 28 wins 56.2%, because one set
of hard tyres may then last to the end. The difference of 7.7 percentage points is known to ±0.1, because both plans meet
the same safety cars and the same luck.

How fast the tyres will wear is known much less well. So the page simulates 20 more cases of that, and warns: the advice
holds in only 6 of them, and in 10 an earlier stop is clearly better. The race went like those 10: the hards wore nearly one
and a half times as fast as expected, and every car stopped at least twice. For that wear, the program says lap 25, for
mediums, and once more on lap 47. Norris stopped on laps 23, for mediums, and 47, and finished second, 2.2 s behind.

**And if Verstappen's team knows all this, too?** So far, it does what teams usually do. But both teams can do what is best
for them, and answer each other. So the page also simulates every lap of the one against every lap of the other, and
[plays that through](docs/model.md#two-cars-that-answer-each-other) from the last lap back to the first. Norris stops around
lap 30 then, and Verstappen, on new mediums, around lap 44. Norris wins 51%, and no longer 56%.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/duel_dark.jpg">
  <img src="docs/duel_light.jpg" width="900" alt="Each lap of Norris from left to right against each lap of Verstappen from bottom to top. The darker the cell, the better for Norris. Black dots show the best lap of Norris for each lap of Verstappen, white ones the best lap of Verstappen for each lap of Norris. They meet near lap 30 and lap 44, where a ring shows how it ends.">
</picture>

[Run it](#run-it) · [Speed](#speed) · [How it is checked](#how-it-is-checked) · [What it leaves out](#what-it-leaves-out) ·
[The model](docs/model.md) · [Optimization log](docs/optimization_log.md)

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/speed_dark.svg">
  <img src="docs/speed_light.svg" width="760" alt="Million races per second: cpu_omp 0.29, cpu_avx2 5.2, cpu_avx512 9.2, gpu_v0 1.8, gpu_v1 6.5, gpu_v2 11.5, gpu_v3 20.2, gpu_v4 66.5, gpu_v5 84.3, gpu_v6 121.9.">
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
  cycle than v5. It is still 18 times slower, because it needs 18 times as many instructions.
- **The power limit of the laptop decides.** Every version draws the 85 W that the GPU may have, even v0, which mostly waits
  for memory. So only a version whose races take less energy is faster. [They cost](docs/optimization_log.md#what-a-race-costs)
  56 µJ with v0, 0.9 with v6, and 4.8 with AVX-512 on the CPU.
- **v6 leaves work out.** Until the car stops, a race goes the same way under every plan that stops later. So v6 simulates
  those laps only once: it saves the race where the plans part, and goes on from there. Every race still ends as in the
  other versions.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/plans_dark.svg">
  <img src="docs/plans_light.svg" width="760" alt="A row for each of the 48 plans. Under the 16 plans of the first group all laps from 18 to 66 are simulated. The groups with stops on laps 33 to 48 and 49 to 64 start on laps 33 and 49, from the row of the plan that stops on lap 65.">
</picture>

**How close is that to the limits of the GPU?** The line in this roofline is the most that the GPU can do, measured with
[loops that do nothing else](apps/f1_ceilings.cu). On the left the DRAM sets the limit, on the right the instructions.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/roofline_dark.svg">
  <img src="docs/roofline_light.svg" width="760" alt="Roofline: instructions per second over instructions per byte of DRAM traffic. gpu_v0 and gpu_v1 stand under the slope of the DRAM, at 73% and 55% of it. The others stand under the flat part: gpu_v2 at 13%, gpu_v3 at 21%, gpu_v6 at 53%, gpu_v5 at 60%, gpu_v4 at 61%, gpu_warp at 67%.">
</picture>

v0 uses almost three quarters of what the DRAM can deliver, and v1 more than half. The others hardly need it. What counts for
them is how many instructions the GPU gets to run: 13% of the limit in v2, 61% in v4. v5 stands no higher, and v6 lower. They
are faster because a race takes fewer instructions: 57,000 in v4, 44,000 in v5, 27,000 in v6. That is what a roofline does not
show.
`gpu_warp` stands highest of all, and is slower than v1.

The [optimization log](docs/optimization_log.md) has the measurements of each step, and the experiments that did not pay.

## How it is checked

**Equal, not close.** Every time is a whole number of milliseconds, like the official timing, and every random number
depends only on the race, the lap and the car that it is for. So a race has one correct result. Each engine has to
reproduce the races of a [reference](src/cpu/cpu_ref.cpp) that is written to be read, with the same places and the same times
to the millisecond: 3.6 million races in 24 scenarios, and 100 situations [made up by chance](tests/test_random.cpp), with
values up to the limits of what is allowed.

**Mistakes on purpose.** 1,106 of them, one at a time, in the engines, the choice of the plans, the server, the page and the
fits. The tests noticed 974. Fifteen do not change any result, five only cost time, one makes the chosen plans look slightly
better, and 111 led to better tests.

**Forecasts of real races.** 56 dry races from 2024 to 2026, forecast from 25, 50 and 75% of the distance with what was
known then. The constants of the model come from 2023, and those of the tyre wear from 2023 and 2024. The score is the mean
error in places, and less for a forecast that spreads its chances well:

| Positions stay as they are | As usual for cars in that position | Simulation |
|---:|---:|---:|
| 2.00 | 1.49 | **1.12** |

Most of what is left is luck. With the paces, the stops and the tyre wear of the rest of the race known beforehand, the error
would still be 0.94, and [0.58](docs/model.md#how-much-better-could-they-be) if it was also known who retires.

**Where does the car come out?** The page also names the places in which the car would be one lap after its stop. In the same
56 races, cars stopped 928 times in the ten laps after one of the forecasts. The middle place was off by 1.2 places, and the
usual answer, as on television, by 2.6: the gaps of now and the usual loss. Where no safety car had come out in between, the
real place was among those that the program names in 95% of the cases, and
[otherwise](docs/model.md#where-does-the-car-come-out) in 45%.

**For which tyres?** A car has seven sets of tyres for the race, and about half of them are used. The program follows each set
through the weekend and only offers what is [left](docs/model.md#the-sets-that-are-left). At the 1,695 stops in these races,
the teams took the tyres that it had for the best ones in 72.3% of the cases. Without that, it was 63.1%.

**The decision itself** has no true answer to compare with, because nobody knows what would have happened. The closest
thing are pairs of cars that ran close together and stopped some laps apart: what was the earlier stop worth? These are
the 1001 pairs from 2024 on, without another 151 in which one car lost more than 8 s:

| Stopped earlier by | Pairs | Expected | In reality |
|---|---:|---:|---:|
| 1 lap | 352 | 1.08 s | 1.14 ± 0.16 s |
| 2 laps | 150 | 2.04 s | 1.97 ± 0.31 s |
| 3–4 laps | 185 | 3.61 s | 3.78 ± 0.32 s |
| 5–8 laps | 314 | 5.33 s | 5.65 ± 0.35 s |

And one more stop? 523 times, one of two cars within 8 s of each other stopped once more until the finish than the other, on a
track that stayed green. That cost it 18.8 ± 0.9 s (median). The simulator, given the same stops, expected 17.5 s. But in the
57 cases where it expected a gain, there [was none](docs/model.md#and-the-decision-itself).

**Does the advice hold?** The wear of the tyres in the rest of a race is an estimate, and typically off by a quarter to a
third in the first half of the race. For each lap there are 20 cases of it that are all as likely. The advice holds in a
case if it costs less than one percentage point there against the best stop. If the 20 cases are honest, it has to hold as
often for the wear that the race showed in the end. For 672 pieces of advice in the same 56 races, it did:

| Holds in | Advice | Of the cases | For the real wear |
|---|---:|---:|---:|
| fewer than 15 of the 20 cases | 283 | 45% | 46 ± 4% |
| 15 to 18 | 123 | 82% | 80 ± 5% |
| 19 or 20 | 266 | 99% | 96 ± 2% |

## What it leaves out

Rain, red flags, lapped cars, damage, team orders and time penalties. Simulated races have about a fifth more passes than real
ones, and the chances to win are a little too cautious. [The model](docs/model.md#the-honest-footnotes) has the details.

## Run it

You need an NVIDIA GPU, the CUDA Toolkit 12 or 13 and the Visual Studio Build Tools with "Desktop development with C++".
`scripts\check_env.ps1` says what is missing. The build is for the RTX 30 series and later; for the RTX 20 series add
`-CudaArch 75`.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build.ps1    # builds and tests; -CpuOnly without a GPU
build\f1_server.exe                                           # the page: open http://127.0.0.1:8017
```

On the page you can drag the lap of the stop, change the driver, the tyres and their wear, send out a safety car, and switch
between all the engines: the answer stays the same, only the waiting changes. Below the advice, 20 dots show [whether it
depends on the tyre wear](docs/model.md#how-sure-is-the-advice). Without a GPU they take a few seconds. The card on the
right says where the car comes out after the stop, behind whom if that is clear enough, and what the same stop would give on
other tyres. A broken ring means that the tyres are not new, and a faded one that there are none left. In the running order,
a click on the tyres of a rival asks [what if it had just pitted](docs/model.md#what-if-a-car-had-just-pitted). The card with
all the pairs of laps is about the closest rival, or the one that you choose there. The server listens on this computer only.

Which tyres to change to, and how many more stops should follow, depends on the lap, on the traffic and on what counts: a win,
the podium, the top 10 or the mean place. So the programs first try all of that in a short simulation, and keep
[what is best for each lap](docs/model.md#the-plans-that-are-compared). You can also ask for one compound.

The controls are glass, in the style of Apple's Liquid Glass. They blur what is behind them and, in Chrome and Edge, bend it
at the rim as real glass would. *Tinted*, in the corner of the page, makes them nearly opaque.

```powershell
build\f1_strategy.exe --lap 17 --car NOR          # the same question on the command line
build\f1_strategy.exe --lap 17 --car NOR --sc     # and if a safety car comes out now?
build\f1_strategy.exe --lap 17 --car NOR --pitted LEC,PIA   # or if these two had just pitted?
build\f1_strategy.exe --lap 17 --car NOR --wear   # does the advice hold for other tyre wear?
build\f1_strategy.exe --lap 17 --car NOR --against VER      # and if Verstappen's team answers that?
build\f1_bench.exe                                # times every engine, half a minute
```

`scripts\package.ps1` packs the programs, the page and the race in Spain into a zip of 4 MB for another Windows computer. It
needs no compiler, CUDA toolkit or Python there, and without an NVIDIA GPU the CPU does the work.

If there is Node, `npm ci --prefix tests\browser` adds a test of the page in Edge.

### On Linux or a Mac

```bash
cmake -S . -B build -DF1_ENABLE_CUDA=OFF          # on a Mac, first: brew install cmake libomp
cmake --build build --parallel 8
build/f1_server --open                            # the page
```

On Linux with an NVIDIA GPU and the CUDA Toolkit, leave out `-DF1_ENABLE_CUDA=OFF`. The GPU engines pass the same tests under
WSL 2, and are as fast there as on Windows. Macs and other computers with 64-bit ARM have an engine of their own, `cpu_neon`:
on GitHub's Macs, with three cores of an M1, it simulates about 2.3 million races per second, nine times as many as `cpu_omp`.

CI tests the CPU engines on Windows, Linux and macOS, and the page in Edge, in Firefox and in the engine of Safari. It has no
GPU, so it only compiles the CUDA kernels, with CUDA 12.5 and 13.5.

### In the browser alone

The page can also do without the server. Then the simulator runs in the browser: as WebAssembly on the threads of the CPU, and
through WebGPU on nearly any GPU, not only on those of NVIDIA. It simulates the same races, so the answers are the same. The
build takes Python and the CMake of the Build Tools, but no CUDA.

```powershell
git clone https://github.com/emscripten-core/emsdk C:\emsdk     # the compiler for WebAssembly, about 2 GB
C:\emsdk\emsdk.bat install 7.0.5
C:\emsdk\emsdk.bat activate 7.0.5
powershell -ExecutionPolicy Bypass -File scripts\build_web.ps1 -Emsdk C:\emsdk
python scripts\serve_web.py                                   # then open http://127.0.0.1:8018
```

The folder `build-web\site` has less than 1 MB, with the race of this repository, and any web server can hand it out. In Edge
on the laptop from above, `gpu_web` simulates 65 million races per second on the RTX 3070, half as many as v6,
[whose design it has](docs/optimization_log.md#in-the-browser-gpu_web-and-cpu_wasm). On the GPU inside the Intel CPU it is 8.9
million, and `cpu_wasm` reaches 2.3 million on 8 threads. Of two GPUs, Windows gives a browser the slower one, unless its
graphics settings say otherwise.

### Other races

The repository has one moment of one race. Every dry race without a red flag since 2023, lap by lap, can be made from public
timing data. The download is about 140 MB and stays out of git.

```powershell
python -m venv .venv
.venv\Scripts\pip install -r calibrate\requirements.txt
.venv\Scripts\python calibrate\fetch.py           # downloads the timing data
.venv\Scripts\python calibrate\fit.py             # writes races\laps\*.txt, which the programs then find
.venv\Scripts\python calibrate\validate.py --advice --hindsight   # the comparisons with the real races, best with a GPU
build\f1_strategy.exe --race 2025_qatar --car PIA --lap 6 --sc      # the decision described below
build\f1_strategy.exe --race 2025_qatar --car PIA --whole-race      # what was possible after each lap
```

In Qatar 2025, no set of tyres was allowed more than 25 laps, and a safety car came out on lap 7 of 57. Nearly everybody
stopped at once, but neither the leader, Piastri, nor Norris in third place. With what was known after lap 6, Piastri wins
72% of the simulated races with a stop on lap 7, and 42% with one on lap 24, which was his. For Norris it is 62%, and 39% on
lap 25. They finished second and fourth.

For these races the page has one more card: the chance that was left after each lap, with the best plan and with a stop on
the next lap. It also says how good the stops of the team were, by what the simulator expected a lap before. A click goes to
that lap.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/race_dark.jpg">
  <img src="docs/race_light.jpg" width="900" alt="The race of Piastri in Qatar 2025. The chance to win with the best plan is 63% after lap 6. When the safety car comes out it falls to 25%, and to 16% a lap later. It rises to 35% after lap 17, is 22% after the stop on lap 24, and falls to nothing. A dashed line below it shows the chance with a stop on the next lap.">
</picture>

## Where things are

| File | What it is |
|---|---|
| [`src/cpu/cpu_ref.cpp`](src/cpu/cpu_ref.cpp) | the rules of a race, written to be read |
| [`src/cpu/simd_race.h`](src/cpu/simd_race.h) | the same for vectors of 8 (AVX2, NEON) and 16 plans (AVX-512) |
| [`src/gpu/`](src/gpu) | the GPU versions, one file each (v3 is an option of v2) |
| [`src/planner.cpp`](src/planner.cpp), [`src/choice.cpp`](src/choice.cpp) | the fastest stops alone on the track, and how many of them are best in traffic |
| [`src/duel.cpp`](src/duel.cpp) | two cars that answer each other's stops |
| [`src/answers.cpp`](src/answers.cpp), [`src/live_page.cpp`](src/live_page.cpp), [`web/index.html`](web/index.html) | what the page can ask, the server, the page |
| [`web/gpu.js`](web/gpu.js), [`web/worker.js`](web/worker.js), [`src/browser/`](src/browser) | the kernels in WGSL, and the page without a server |
| [`calibrate/`](calibrate) | downloads the data, fits the parameters, checks the forecasts |
| [`tests/`](tests) | rules with known answers, engine against engine, the fit on races that the simulator made up, the page in a browser |

## Data and credits

Timing data: [OpenF1](https://openf1.org) and [Jolpica](https://github.com/jolpica/jolpica-f1) (CC BY-NC-SA 4.0). The race
file in this repository holds fitted parameters and the result, not the data itself. The web server is
[cpp-httplib](https://github.com/yhirose/cpp-httplib) (MIT). For a more detailed race simulator in Python, see
[TUMFTM/race-simulation](https://github.com/TUMFTM/race-simulation).

This project is unofficial and not associated in any way with the Formula 1 companies. F1, FORMULA ONE, FORMULA 1, GRAND
PRIX and related marks are trade marks of Formula One Licensing B.V.
