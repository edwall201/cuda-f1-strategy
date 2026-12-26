# Optimization log

One section per version: what changed, what was expected, what the measurements showed. Experiments that did not pay are
listed too.

## Setup

- GPU: RTX 3070 Laptop GPU, 40 SMs, sm_86, 8 GB, driver 621.47, CUDA 12.5. Profiles: Nsight Compute 2024.2.1
  (`scripts/profile.ps1`, one row per version in `results/ncu.csv`)
- Built with CUDA 13.5 instead, every engine is as fast, within 2%
- CPU: Intel Core i7-11370H, 4 cores / 8 threads, MSVC 19.44 with OpenMP
- Default query: Spain 2024 after lap 17, 20 cars, 49 laps to go, 48 plans for Norris (stop at the end of each lap)
- A "race" is one race under one plan. "ms to 0.1 pp" is the time until the difference between the win probabilities of
  two plans is known to +-0.1 percentage points, and "µJ per race" the energy that [the GPU and the CPU
  take](#what-a-race-costs)
- Timing: `scripts/time_engines.ps1` for the summary. All engines take turns for 15 rounds, in 3 processes; a number is the
  middle one of the 3 medians (`results/speed.csv`). The numbers in the sections are older: medians of 5 rounds, taken when
  the version was written, with the rules and the race file of that time. The rules of today have more to do on every lap
  ([dirty air](#dirty-air-a-rule-for-every-car-on-every-lap)). The clock of a laptop GPU depends on its recent load, too, so
  compare numbers only within a section

## Summary

| Version | M races/s | ms to 0.1 pp | µJ per race | What it changes |
|---|---:|---:|---:|---|
| `cpu_ref` | 0.072 | 165,770 | 268 | the rules as written, one thread |
| `cpu_omp` | 0.29 | 40,887 | 155 | the reference on 8 threads |
| `cpu_avx2` | 5.2 | 2,319 | 9.1 | the design of v6 on 8 threads, vectors of 8 plans |
| `cpu_avx512` | 9.2 | 1,300 | 4.8 | the same with 16 plans |
| `gpu_v0` | 1.8 | 6,743 | 55.8 | the reference line by line, one thread per race |
| `gpu_v1` | 6.5 | 1,841 | 15.3 | a car in 16 bytes, one pass per lap |
| `gpu_v2` | 11.5 | 1,047 | 8.8 | the running order in registers |
| `gpu_v3` | 20.2 | 595 | 5.2 | tables in shared memory |
| `gpu_warp` | 4.6 | 2,610 | 22.4 | comparison: a warp runs one race, its lanes the cars |
| `gpu_v4` | 66.5 | 181 | 1.48 | a warp runs one race, its lanes the plans |
| `gpu_v5` | 84.3 | 142 | 1.24 | less arithmetic, less shared memory |
| `gpu_v6` | 121.9 | 99 | 0.93 | the laps before a stop only once |

In a browser, `gpu_web` has the design of v6 and reaches 65 M races/s on the same GPU, and `cpu_wasm` 2.3 on 8 threads:
[see below](#in-the-browser-gpu_web-and-cpu_wasm).

`cpu_omp` is scalar code written to be read, so the ratio to it says little about GPU against CPU. `cpu_avx512` has the
design of v6 and uses the whole CPU. Against that, v6 is 13.2 times as fast in these runs, and 11.4 times when each of them
starts on a cool computer (10.7 and 122 M races/s): the CPU slows down when the laptop is warm.

v0 and v1 were faster on the day they were written (2.0 and 7.5 M races/s). They move so much data that they reach the 85 W
limit too, and on a warm laptop (70 C) their clock falls to about 1,360 MHz.

**Correctness.** Every engine must reproduce the races of `cpu_ref` to the millisecond: `test_exact` compares all tallies
and a hash of all final times in 24 scenarios, then with other block and launch sizes. `test_random` does the same for
situations that it makes up, with values up to the limits of what is allowed. All versions pass.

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
more than the work that they share out. With the rules of today it is 674 against 36.7. The time that a car loses in dirty air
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

## v6: the laps before a stop only once

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="plans_dark.svg">
  <img src="plans_light.svg" width="760" alt="A row for each of the 48 plans. Under the 16 plans of the first group all laps from 18 to 66 are simulated. The groups with stops on laps 33 to 48 and 49 to 64 start on laps 33 and 49, from the row of the plan that stops on lap 65.">
</picture>

**Idea:** until the car stops, a race goes the same way under every plan that stops later. So those laps need to be simulated
only once. The race is saved where the plans part, and goes on from there.

**Why not earlier:** this log rejected the idea on paper. A safety car can bring a stop forward by up to 22 laps, and if
every race parted that early, 2,104 of the 2,352 laps (48 plans, 49 laps each) would remain, at most 1.12x. But only 22% of
the stops are brought forward at all. Counted race by race, 1,764 laps remain (1.33x), and 1,685 (1.40x) if the two races of
a warp start on the same lap.

**Change:** the plans are sorted by their first stop and cut into groups of 16, so a warp runs two races. The first group
runs them from the start. In it is also the plan that stops last. Under that one the race is saved for the other groups, in
280 bytes, just before the first of their plans can stop. Then the races are sorted by that lap, and each group goes on in a
launch of its own.

**Expected:** at most 1.40x, less what it costs to save the races, to sort them, and to draw the luck for two races per warp.
**Result:** 1.48x (122 against 82 M races/s), because the laps got cheaper as well. In warp instructions for 32,768 races,
and M races/s in turns with v5:

| Step | Instructions | M races/s | |
|---|---:|---:|---|
| v5 | 2,931 M | 82-85 | |
| Groups, and at most 96 registers | 2,301 M | 107 | With `__launch_bounds__` the compiler stays within 96 registers, and spills none. So an SM holds 20 warps, not 18 |
| Races sorted by the lap on which they go on | 2,295 M | 111 | So the four warps of a block end at about the same time |
| Each race saved on its own lap | 2,213 M | 115 | Before, the two races of a warp were saved together, on the lap of the earlier one |
| No register moves in the common case | 2,069 M | 118-121 | The compiler moved two values at every place, only because the rare branch gives them others |
| A plain `if` instead of a vote | 1,961 M | 124-126 | 3 instructions per place to branch, not 5. A `__syncwarp()` after the saving keeps the warp together |
| A quick look first, in laps that are not green | 1,914 M | | One comparison shows that a car will not stop early |
| Small loops unrolled by 4 | 1,904 M | 127-129 | |
| The later stops of a plan in one word | 1,872 M | 126-129 | |

**What counts is the warp instruction,** not how many lanes take part in it. If 30 of the 32 lanes of v5 sleep through the
laps, the same warps get done only 24% faster, still at 85 W. So nearly every step in this table saves an instruction for the
whole warp, and 22.8 active lanes instead of 25.0 hardly hurt.

What did not pay:

| Experiment | |
|---|---|
| The rare cases without branches | 2,562 M instructions. Only 8 of the 20 places in a lap have one, but every place then pays |
| The pass ends at the first car that is out | 1,899 M. There are few such cars, and the two races of a warp have different ones |
| At most 88 registers | the version for 22 cars has to spill |
| All small loops unrolled | the first group spills 272 bytes per lane |
| Races with safety cars on the same laps in one warp | not built: 3-4% at most. Two equal races per warp, which is the best case, save 16% in the first group |
| No more laps for a race in which the car is out before the plans part | not built: 1.6% of the laps |
| Only the cars for which the plan makes a difference, all others from a race that is stored | not built: 45% of the places in the running order differ, but in 82% of them at least one of the 32 lanes does |

**Where there is less to share, there is less to gain:** 1.8x after lap 10, 1.5x after lap 17, 1.2x after lap 42, and nothing
after lap 58, where the whole question takes 1.3 ms. And three launches cost more than one: a question with 256 races per
plan takes 0.7 ms instead of 0.3. From 4,096 on, v6 is ahead.

**Memory that stays:** each run asked the driver for memory, up to 18 MB for the saved races, and gave it back at the end.
The timer on the GPU, from which all speeds here come, does not see that, but it was a third of a small run. Now all GPU
engines take their memory from [CUDA's pool](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html),
which keeps up to 64 MB for the next run. Whole calls of v6 with 48 plans, in ms (median of 150, before and after in turns):

| Races per plan | 256 | 1,024 | 4,096 | 16,384 | 65,536 |
|---|---:|---:|---:|---:|---:|
| Memory from the driver | 1.03 | 1.21 | 2.64 | 8.33 | 29.3 |
| From the pool | 0.71 | 0.86 | 2.05 | 7.06 | 27.2 |

The choice of the plans, which is three such runs, takes 8.5 ms instead of 10.3.

**Correctness:** only two scenarios of `test_exact` had more than 16 plans, so it got five more, with a plan for every lap to
come. Then 68 deliberate mistakes in v6 and in the CPU versions. The tests noticed 63. Three of the others do not change any
result, and one only costs time. The last one showed that no scenario had a group in which no plan ever stops. One has now.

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
| `gpu_v0` | 149,075 | 4% | 20% | 27% | **73%** |
| `gpu_v1` | 103,334 | 11% | 22% | 24% | **55%** |
| `gpu_v2` | 68,172 | 13% | 9% | 7% | 8% |
| `gpu_v3` | 65,324 | 21% | 22% | 12% | 12% |
| `gpu_v4` | 57,134 | **61%** | 24% | 1% | 0% |
| `gpu_v5` | 44,020 | **60%** | 29% | 4% | 1% |
| `gpu_v6` | 27,187 | **53%** | 36% | 7% | 5% |
| `gpu_warp` | 905,901 | **67%** | 60% | 1% | 2% |
| The limit | | 6.21e12/s | every cycle | 1,346 GB/s | 383 GB/s |

- **v0 and v1** wait for the DRAM.
- **v2** is far from every limit. For each warp that issues an instruction, 9.7 wait for a table in constant memory, and then
  only 15 of 32 lanes take part. v3 takes care of the first, v4 of the second.
- **v5** stands no higher than v4. It is faster because a race takes 23% fewer instructions, and that is what a roofline does
  not show. `gpu_warp` is the extreme case: the highest dot of all, and slower than v1.
- **v6** even stands lower, because fewer lanes take part in an instruction: 22.8 of 32, 24.5 in v5. But a race takes another
  38% fewer of them. The 5% of the DRAM are mostly local memory that the L2 cache writes back. Only 18 of the 270 MB for
  32,768 races are saved races.
- **Above v5** 40% are left, but they are not simply there to be had. v5 issues an instruction in 64% of the cycles, for 24.5
  of 32 lanes. That is half of the slots, but at a higher clock than the loop has: to stay within 85 W, the GPU runs the adds
  and multiply-adds at about 1,200 MHz, and v5 at 1,470-1,515 MHz.

**How it was measured:** Nsight Compute counted what one launch of each engine executes and moves, or three for v6, with
launches as large as in the timed runs (`results/ncu.csv`). Times the speed in the summary, that makes a dot. Each loop ran
for 3 s in 3 processes (`results/ceilings.csv`). The first second does not count, because the clock falls until the GPU keeps
to its 85 W. The loops do what they should: the first one issues an instruction in 99.4% of the cycles, the others move as
many bytes as they say to within 0.2%, and the L1 cache answers none of their loads. `scripts/plot_roofline.py` prints the
table.

## The power limit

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

That left one way: less to do. [v6](#v6-the-laps-before-a-stop-only-once) leaves out laps, and then every instruction that it
can. It runs at the same 85 W.

## What a race costs

**Every GPU version draws the full 85 W,** and not only the last ones. Even v0 does, which issues an instruction in one of eight
cycles: data from the DRAM costs energy, too. So a version is faster if, and only if, a race costs less. From v0 to v6, the
energy of a race fell from 56 to 0.93 µJ, to a sixtieth, like its time.

**Against the CPU,** v6 is 12 times as fast as `cpu_avx512` here, but a race takes a fifth of the energy, not a twelfth. For the
GPU and the CPU that feeds it draw 107 W together, and the CPU alone 45 W.

**In the browser,** a race costs 1.5 µJ with `gpu_web` on the RTX 3070, and 22 with `cpu_wasm`. On the GPU inside the Intel
CPU it is 2.9 µJ. So that one is as fast as `cpu_avx512` on the same chip, but needs nearly 40% less energy.

**How it was measured:** `scripts/energy.py` runs each engine for 11 s, three times in turn (`results/energy.csv`). Meanwhile it
reads what the board of the GPU draws, from NVML, and what the whole CPU does, from the counters of the CPU. The memory of the
computer is in neither of them. NVML has a counter for the energy as well, but that one is not to be trusted: read ten times per
second, it counted 174 W for an idle GPU that drew 14.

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

## The sets of tyres: a rule for a stop

**Why:** in the first model, every stop brought new tyres. But practice and qualifying use up most of them, and cars often go
on with used ones. Now a stop brings the best set of its compound that the car has left, or the next best one if the old tyres
were that set ([docs/model.md](model.md#the-sets-that-are-left)).

**How:** nothing new has to be kept for a car. A stop knows the compound of the old tyres and the lap on which they came on.
If it is the same compound, and they came on after the start of the simulation, the best set is gone. What the new set costs on
each lap goes into the pace of the car, as the offset of the compound did before. So the rule is one more look-up per stop, by
car, compound and whether the best set is gone. The tyres for a stop that a safety car brings forward are looked up by car as
well now, because the best ones are no longer the same for all.

**Result:** in turns with the engines before the rule, on the same races, in M races/s:

| | v0 | v1 | v2 | v3 | warp | v4 | v5 | v6 | AVX2 | AVX-512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Before | 1.67 | 6.02 | 12.2 | 20.5 | 4.75 | 68.4 | 83.4 | 122.7 | 5.30 | 9.54 |
| With the rule | 1.77 | 6.54 | 11.6 | 19.9 | 4.69 | 67.2 | 84.6 | 120.7 | 5.22 | 9.29 |
| | +6% | +9% | -5% | -3% | -1% | -2% | +1% | -1.6% | -2% | -3% |

v1 got faster by accident. It needs 48 registers now and not 40, so an SM holds 1,280 threads instead of 1,536. With fewer of
them, the L1 cache answers 62% of the loads and not 53%, and the DRAM moves 20% less. In v0 it moves 2% less, with as many
registers as before. v2 waits longer for its tables, which are still in constant memory: 9.7 warps for each one that issues an
instruction, before 8.6. And v5 takes 4% fewer instructions, only because the compiler found another way.

One table in shared memory with offset and wear of every set, so that a stop in v6 takes one look-up and not three, was no
faster (+0.5%, less than the runs differ). Stops are too rare for that.

**CUDA 13** did not compile it at first. The whole race stands in constant memory, and nvcc does not
[allow](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-support.html) types with initializers
there. CUDA 12 lets them pass, and CUDA 13.5 only up to some size, which the race now exceeds. So the engines keep it there
as plain bytes, and read it as before.

**The planner** used to make one table of the best ways on for the whole field. Now it takes one for each car that has other
tyres left, so usually one for each of the 20. This took 4.5 ms instead of 0.16 for each situation on the page, and a question
there has 21 of them. Two changes brought it down to 1.2 ms. The best tyres to change to on a lap do not depend on when the
old ones came on, so they are worked out once per lap. And the costs of the stints of each length go into a table. So that no
plan takes a set twice, the best way on after the second stop also depends on the compound of the first one. That did not
make it slower: where the best way on does without the set that is gone, it is the one that is known for the first stop.

**Correctness:** 126 deliberate mistakes in the engines, the planner, the choice of the plans, the server, the page and the
reading of the data. The tests noticed 102. The other 24 led to better tests.

## Two cars that answer each other: every race counts for both

**Why:** the page also simulates [every plan of one car against every plan of its rival](model.md#two-cars-that-answer-each-other).
In Spain after lap 17, that is 2,352 pairs. Both cars have to keep to their plans to the lap. So far only the car in focus did
that, and the kernels compared every car with it.

**How:** a word in the race has a bit for each car that keeps to its plan, with that of the car in focus. So a test of this bit
takes the place of the comparison. The first try was a `bool` for each car, next to its other data. That cost v6 1.7%.

And at first, each pair was simulated twice, once for each car. But if both keep to their plans, it is the same race, to the
millisecond. So a question can name a second car now, and the engines count its places too. That takes one comparison more for
each place at the finish.

**Result:** in turns with the engines before, for the usual question about one car, in M races/s:

| | v0 | v1 | v2 | v3 | warp | v4 | v5 | v6 | AVX2 | AVX-512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Before | 1.78 | 6.61 | 11.65 | 20.61 | 4.69 | 67.4 | 85.6 | 123.0 | 5.10 | 9.10 |
| Now | 1.69 | 6.65 | 11.62 | 20.16 | 4.69 | 67.1 | 84.6 | 122.9 | 4.98 | 8.98 |

So v0 is 5% slower, the others 2.4% at most, and the default engine not at all. In return, each pair of laps takes one race
instead of two: 32,768 races for each of the 2,352 pairs take 649 ms instead of 1,324, and the first picture, from 256 races
each, 24 instead of 56. The page now takes 65,536 races for each pair, in as much time as half of them took.

**Correctness:** 106 deliberate mistakes in the engines, the game between the two cars, the server, the command line and the
page. The tests noticed 95. The other 11 led to better tests.

## cpu_avx2, cpu_avx512 and cpu_neon: the same design on the CPU

**Why:** a GPU looks good against slow CPU code. These engines were built like v5, and later got the idea of v6: a vector
runs one race under 8 or 16 plans, its lanes share the luck, a key holds time and car, and one pass over the field keeps the
order.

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

**The laps before a stop only once,** as in v6: 1.41x for AVX2 (4.0 to 5.6 M races/s) and 1.27x for AVX-512 (8.0 to 10.1). A
vector still runs a single race, so nothing has to be sorted. With 8 lanes the groups are smaller, and share more.

**On ARM,** `cpu_neon` is the same code with a third vector type. `f1_bench` on two kinds of GitHub's computers, in M races/s:

| | `cpu_ref` | `cpu_omp` | `cpu_neon` |
|---|---:|---:|---:|
| Apple M1, 3 cores, macOS | 0.097 | 0.25 (0.19 - 0.29) | 2.29 (1.62 - 2.80) |
| Neoverse N2, 4 cores, Linux | 0.104 | 0.42 (0.32 - 0.42) | 2.42 (2.42 - 2.49) |

These are the medians and extremes of ten runs on the M1, whose speed changes a lot from run to run, and six on the N2.

A register holds only 4 plans there. Two of them taken as one vector of 8 are 24% faster than a single one on the M1, which can
start four vector instructions in a cycle, and 5% on the N2, which can start two. On the CPU of this log, two registers per
vector cost AVX2 10% and AVX-512 12%, with GCC. Of four other ways to look a value up in a table, none was faster on both
computers.

## In the browser: gpu_web and cpu_wasm

**Why:** the page needs a program next to it. But a browser has all that it takes to be this program: WebAssembly for the CPU,
and WebGPU for the GPU of nearly any vendor. The planner, the choice of the tyres and the engines are the same C++ files there.
Only the kernels had to be written again.

**cpu_wasm** is the code of `cpu_avx2` with a fourth vector type: WebAssembly has vectors of 128 bits, so 4 plans at once. A
page may only share memory with its workers if the web server sends certain headers, and GitHub Pages, for one, does not. So
every worker has a copy of the program, and gets a question as a message of 12 kB. Whoever is done gets another part of the
races, and the parts become smaller.

**gpu_web** is v6 in WGSL, the language of WebGPU. Some things are missing there:

- WGSL has no templates. JavaScript writes the unrolled loops, for 20 and for 22 cars, and the browser compiles them in 0.7 to
  1.5 s. Until then, `cpu_wasm` does the work.
- There is no upper half of a product. Philox needs 14 of them, built here from products of 16 bits.
- The browser checks every index into an array, and a page cannot switch that off. It costs 5% on the RTX 3070.
- Nothing else is drawn on the screen while a kernel runs, so none may take long. A batch goes through four of them, which
  hand on buffers: one draws all the luck, one runs the first 16 plans and saves the races, one runs the other plans from
  there, one counts. The luck takes a tenth of the time.

**Result:** 65 M races/s on the RTX 3070, 53% of v6, and 8.9 on the GPU inside the CPU, which v6 cannot use at all. Edge on
Windows, 48 plans, one thing changed at a time:

| Change | RTX 3070 | Intel, gen 12 |
|---|---:|---:|
| Conditions with `&` and `\|` instead of `&&` and `\|\|`, which become branches | +6% | |
| Groups of 8 plans instead of 16 | -17% | -12% |
| Groups of 32 plans | -15% | -15% |
| Workgroups of 32 threads instead of 64 | -12% | +5% |
| Workgroups of 128 threads | -2% | -10% |
| The state of a car in registers, next to its key, instead of the memory of the workgroup | -12% | -18% |
| The luck of a lap in the memory of the workgroup, as in v6, which takes a barrier per lap | -10% | -16% |
| Batches of 6 ms instead of 12 | | -18% |
| Batches of 25 ms | | -5% |

For `cpu_wasm`, two registers per vector are 3.5% slower than one, although that pays on a CPU with ARM.

**Correctness:** `test_exact` and `test_random` run in the browser, too: on the RTX 3070, on the Intel GPU, and in CI on a GPU
that Chrome makes of software. But nobody can try all the GPUs and drivers that there are. So before the page trusts a GPU, it
has to simulate 256 races that the CPU simulates, too. If one of them ends differently, or if the GPU is lost, the CPU goes on,
and the answers stay the same.

Of 144 deliberate mistakes in the kernels, the workers and the page, the tests noticed 128. Four do not change any result, and
12 led to better tests. And 930 questions made up by chance, about all races, got the same answers from the browser as from
`f1_server`, word by word. The first ones did not: the list of the races had cut São Paulo after the S.
