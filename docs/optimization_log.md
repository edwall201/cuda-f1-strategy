# Optimization log

One section per version: what changed, what was expected, what the measurements showed. Experiments that did not pay are
listed too.

## Setup

- GPU: RTX 3070 Laptop GPU, 40 SMs, sm_86, 8 GB, driver 621.47, CUDA 12.5. Profiles: Nsight Compute 2024.2.1
  (`scripts/profile.ps1`, one row per version in `results/ncu.csv`)
- CPU: Intel Core i7-11370H, 4 cores / 8 threads, MSVC 19.44 with OpenMP
- Default query: Spain 2024 after lap 17, 20 cars, 49 laps to go, 48 plans for Norris (stop at the end of each lap)
- A "race" is one race under one plan. "ms to 0.1 pp" is the time until the difference between the win probabilities of
  two plans is known to +-0.1 percentage points
- Timing: `scripts/time_engines.ps1` for the summary. All engines take turns for 15 rounds, in 3 processes; a number is the
  middle one of the 3 medians (`results/speed.csv`). The numbers in the sections are older: medians of 5 rounds, taken when
  the version was written, with the rules and the race file of that time. The rules of today have more to do on every lap
  ([dirty air](#dirty-air-a-rule-for-every-car-on-every-lap)). The clock of a laptop GPU depends on its recent load, too, so
  compare numbers only within a section

## Summary

| Version | M races/s | ms to 0.1 pp | What it changes |
|---|---:|---:|---|
| `cpu_ref` | 0.071 | 172,386 | the rules as written, one thread |
| `cpu_omp` | 0.29 | 41,349 | the reference on 8 threads |
| `cpu_avx2` | 3.6 | 3,387 | the design of v5 on 8 threads, vectors of 8 plans |
| `cpu_avx512` | 7.2 | 1,704 | the same with 16 plans |
| `gpu_v0` | 1.6 | 7,567 | the reference line by line, one thread per race |
| `gpu_v1` | 5.9 | 2,066 | a car in 16 bytes, one pass per lap |
| `gpu_v2` | 12.0 | 1,019 | the running order in registers |
| `gpu_v3` | 20.3 | 601 | tables in shared memory |
| `gpu_warp` | 4.6 | 2,629 | comparison: a warp runs one race, its lanes the cars |
| `gpu_v4` | 67.3 | 181 | a warp runs one race, its lanes the plans |
| `gpu_v5` | 82.7 | 148 | less arithmetic, less shared memory |

`cpu_omp` is scalar code written to be read, so the ratio to it says little about GPU against CPU. `cpu_avx512` has the
design of v5 and uses the whole CPU. Against that, v5 is 11.6 times as fast in these runs, and 10.1 times when each of them
starts on a cool computer (8.4 and 84.7 M races/s): the CPU slows down when the laptop is warm.

v0 and v1 were faster on the day they were written (2.0 and 7.5 M races/s). They move so much data that they reach the 85 W
limit too, and on a warm laptop (70 C) their clock falls to about 1,360 MHz.

**Correctness.** Every engine must reproduce the races of `cpu_ref` to the millisecond: `test_exact` compares all tallies
and a hash of all final times in 18 scenarios, then with other block and launch sizes. All versions pass.

---

## v0: one thread per race

**Change:** direct port of the reference: an array of 72-byte structs, a sort per lap, if/else.

**Result:** 2.0 M races/s. The cars live in local memory and do not fit L1 (hit rate 56%): for every instruction issued,
48.6 warps are waiting for memory. An instruction is issued in 11.4% of the cycles, for 20.5 of 32 lanes.

## v1: small cars, one pass

**Change:** a car in four words, of which a lap needs two. One pass over the field keeps the running order, so only cars
that stopped have to be sorted.

**Result:** 3.7x. The L1 hit rate stays at 54%, and only 17.9 lanes are active.

**Experiment, fewer warps per SM so that the cars fit L1:** no gain. The better hit rate and the lost parallelism cancel.

| Warps per SM | 48 | 32 | 24 | 16 | 12 | 10 | 8 | 6 | 4 |
|---|---|---|---|---|---|---|---|---|---|
| M races/s | 7.6 | 7.5 | 7.3 | 6.8 | 6.6 | 7.1 | 7.8 | 6.5 | 5.0 |

**Bug found by `test_exact`:** the lap of a retirement can be above 255 and was cut to a byte. 12 of 14 scenarios failed.

## v2: the running order in registers

**Change:** the pass is unrolled, so every index into the running order is a constant and the order stays in registers. The
state of the cars moves to shared memory.

**Result:** 1.7x. 46% of the samples are now at table lookups in constant memory, which is slow when each lane reads
another entry.

## v3: tables in shared memory

**Change:** the tables of lap times, passes and pit stops move to shared memory.

**Result:** 1.7x. Issue rate 51%. But only 14.4 lanes are active: each lane runs another race, so each does something else.

## gpu_warp: the obvious mapping, as a comparison

**Change:** a warp runs one race and each lane is one car. The queue is a prefix maximum over the lanes.

**Result:** 7.8 M races/s, a tenth of v5 in the same run. 26.6 lanes are active and the issue rate is 70%, so the usual
numbers look good. But it takes 404 warp instructions per race and lap where v5 takes 36.8: talking between lanes costs
more than the work that they share out. With the rules of today it is 664 against 38.0. The time that a car loses in dirty air
depends on where the queue ahead of it ends, so the maximum has to be repeated until nothing changes.

## v4: a warp runs one race, its lanes are plans

**Hypothesis:** the plans are compared on the same races, with the same luck. Lanes that run the same race under different
plans meet the same safety cars, retirements and stops at the same time, and can share the random numbers.

**Result:** 3.3x, the largest step after v1. 27.4 lanes are active, the issue rate is 70.9%, and nothing is left in local
memory. 1,495 warp instructions per lap; 9.5% of the samples wait at the barrier at the end of a race.

**Bug found by a review, not by a test:** the lanes of a warp share the luck of a lap, but nothing made them wait for each
other before the next lap overwrote it. The results were right only because the compiler happened to bring the lanes
together in time. A `__syncwarp()` per lap makes it certain, here and in v5. It costs 0.9% in v4 and nothing in v5.

## v5: less arithmetic, less shared memory

The scarce unit is the integer pipe (compare, min, max, select, logic, shift: 64 lanes per clock and SM), busy 64% of the
time in v4.

1. **Keys that are never split.** Times, the end of the queue and the gaps are all keys of time and car. 1,260 instructions
   per lap, but no gain: the compiler computed the rare path for every car.
2. **One voted branch per place** around everything rare. 1,221 instructions per lap, 75 M races/s: still no gain. Each
   block needed more shared memory, so 15 warps per SM were left of 18, and the issue rate fell to 58%.
3. **Less memory.** What is drawn once per race is stored once per block, and what matters only at a stop moves to local
   memory: 12.2 KB per block, 18 warps again. **83-85 M races/s**, 11-15% more than v4.

**Correctness:** 20 deliberate mistakes in this kernel. The tests noticed 17. Two of the others do not change any result.
The third showed a gap in the tests, a car that leaves the pits ahead of several others, which has its own scenario now.

## Roofline: how close each version is to the limits

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="roofline_dark.svg">
  <img src="roofline_light.svg" width="760" alt="Roofline of the GPU engines. The table below has the numbers.">
</picture>

The line is the most that this GPU can do, measured with loops that do nothing else (`f1_ceilings`): on the left the
bandwidth of the DRAM, on the right the instructions. There is no floating-point arithmetic in a race to count. So a dot
counts all instructions, one for each lane that takes part, like the
[instruction roofline](https://escholarship.org/uc/item/7q73n52w) of Ding and Williams. This is how much of each limit the
versions use:

| Version | Instructions per race | Instructions | Loads and stores | L2 | DRAM |
|---|---:|---:|---:|---:|---:|
| `gpu_v0` | 150,067 | 4% | 18% | 24% | **67%** |
| `gpu_v1` | 104,709 | 10% | 22% | 25% | **63%** |
| `gpu_v2` | 67,650 | 13% | 9% | 7% | 7% |
| `gpu_v3` | 67,606 | 22% | 22% | 12% | 12% |
| `gpu_v4` | 56,974 | **60%** | 24% | 1% | 0% |
| `gpu_v5` | 46,515 | **60%** | 28% | 4% | 0% |
| `gpu_warp` | 897,301 | **65%** | 60% | 2% | 2% |
| The limit | | 6.36e12/s | every cycle | 1,378 GB/s | 384 GB/s |

- **v0 and v1** wait for the DRAM.
- **v2** is far from every limit. For each warp that issues an instruction, 8.6 wait for a table in constant memory, and then
  only 15 of 32 lanes take part. v3 takes care of the first, v4 of the second.
- **v5** stands no higher than v4. It is faster because a race takes 18% fewer instructions, and that is what a roofline does
  not show. `gpu_warp` is the extreme case: the highest dot of all, and slower than v1.
- **Above v5** 40% are left, but they are not simply there to be had. v5 issues an instruction in 65% of the cycles, for 25
  of 32 lanes. That is half of the slots, but at a higher clock than the loop has: to stay within 85 W, the GPU runs the
  adds and multiply-adds at 1,230-1,305 MHz, and v5 at 1,470-1,515 MHz.

**How it was measured:** Nsight Compute counted what one launch of each engine executes and moves, with launches as large as
in the timed runs (`results/ncu.csv`). Times the speed in the summary, that makes a dot. Each loop ran for 3 s in 3 processes
(`results/ceilings.csv`). The first second does not count, because the clock falls until the GPU keeps to its 85 W. The loops
do what they should: the first one issues an instruction in 99.4% of the cycles, the others move as many bytes as they say
to within 0.2%, and the L1 cache answers none of their loads. `scripts/plot_roofline.py` prints the table.

## Where it stops: the power limit

During v5 the GPU sits at its 85 W limit, at 1,470-1,515 MHz of 2,100 and 61-64 C, without thermal throttling. The speed is
set by the energy per race, so filling idle cycles brings almost nothing. That fits what was tried on top of v5:

| Experiment | M races/s | Why it did not pay |
|---|---:|---|
| Warps that fetch their own work, results counted by a second kernel | 72-74 | 97 registers leave 15 warps per SM |
| Loads started one place ahead | 84.4 | +1.7% |
| One Philox run for several laps | 84.3 | fewer instructions (1,126 per lap), but 98 registers and 15 warps |
| Old key of the car ahead recomputed instead of kept | 82-83 | the compiler kept both copies |
| Common case in a block of its own | 85.5 | +2.4%, not worth a second copy of the pass |
| Run-time zero to break up duplicate copies | 80.8 | 118 registers |
| Own work, shared Philox runs and more in one rewrite | 50 | a `goto` out of the unrolled pass moved the running order to local memory |

Rejected on paper: simulating the laps before the first stop only once. A safety car can bring a stop forward by up to 15
laps (22 today), so 2,104 of 2,352 lane-laps remain, at most 1.12x before the cost of saving and loading the state.

## Dirty air: a rule for every car on every lap

**Why:** the model got a new rule. A car that arrives less than 4 s behind another loses time on that lap
([docs/model.md](model.md#a-lap)). That is work at every place of the running order, in the one part of v5 that has no
branch. All engines got the rule. This is what it took to make it cheap in v5, in warp instructions per place of the pass,
with all speeds measured in turns:

| Step | Instructions | M races/s | |
|---|---:|---:|---|
| Before the rule | 25.5 | 84.1 | |
| Written down plainly | 34 | 78.0 | -7.2% |
| Two instructions written in PTX | 29 | 81.2 | One `lop3` puts the time of one key together with the car of another. The compiler took two for that, and worked out twice where the data of a car is |
| How close, in ms and not in 1/256 ms | 28 | 82.4 | Then the lost time is one multiply-add. To make that possible, the bits of a car are taken out of its luck, once per lap instead of at every place |
| One mask less | 28 | 82.6 | -1.9%. A mistake on purpose there changed no result, so nothing needed it |

Two more ideas did not pay. The set of the cars that stop, in shared memory instead of a register, saves one more
instruction but no time. And if the lanes already meet again inside the rare branch, the kernel is 9% slower.

**Correctness:** 46 deliberate mistakes in the GPU versions, the CPU versions and the reading of the race file. The tests
noticed 43. Two of the others do not change any result, and the third led to a better test.

## cpu_avx2 and cpu_avx512: v5 on the CPU

**Why:** a GPU looks good against slow CPU code. These engines have the design of v5: a vector runs one race under 8 or 16
plans, its lanes share the luck, a key holds time and car, and one pass over the field keeps the order.

**Result:** 8.0 M races/s with AVX-512 at the first try, 23x `cpu_omp`. Then, on 8 threads:

| Change | AVX2 | AVX-512 | |
|---|---:|---:|---|
| First version | 3.86 | 8.04 | |
| Rare path inlined, instead of a function that copies the state of the queue | 4.28 | 9.11 | +13% |
| Retirements looked for at every place, not once per lap | 4.13 | 8.85 | no gain, kept for the next step |
| List of the cars that retire made once per race, not per vector | 4.39 | 9.57 | +5% |
| Delay of a stop looked up only at a stop | 4.20 | 9.31 | no gain, taken back |
| Table lookups by shuffles instead of a gather (AVX2 only) | 4.54 | - | +3% |

**Threads:** 2.25, 4.04, 6.14 and 8.94 M races/s on 1, 2, 4 and 8 (AVX-512; 4 cores).

**Where the time goes** (VTune, one thread): 37% in the common case of the pass, 7% in its branch for overtaking, 12% at
places where a car may stop or retire, 10% each in sorting after stops and in drawing the luck. A vector meets 938 places
per race; 85 of them take the rare path.

**Correctness:** 26 deliberate mistakes. The tests noticed 25. The last one let a car react to a rival's stop without a
stop of its own to bring forward, which no scenario had made possible. There is one now.
