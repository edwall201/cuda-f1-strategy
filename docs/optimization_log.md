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
- Timing: median of 5 rounds in one process. The versions were measured as they were written, not all in the same run, and
  the clock of a laptop GPU depends on its recent load. The final interleaved timing (3 processes x 15 rounds) is still
  to be done, so read differences of a few percent with care

## Summary

| Version | M races/s | ms to 0.1 pp | What it changes |
|---|---:|---:|---|
| `cpu_omp` | 0.32 | 37,603 | the reference on 8 threads |
| `gpu_v0` | 2.0 | 5,900 | the reference line by line, one thread per race |
| `gpu_v1` | 7.4-7.7 | 1,628 | a car in 16 bytes, one pass per lap |
| `gpu_v2` | 13.0 | 923 | the running order in registers |
| `gpu_v3` | 22.5 | 534 | tables in shared memory |
| `gpu_warp` | 7.8 | 1,548 | comparison: a warp runs one race, its lanes the cars |
| `gpu_v4` | 72-76 | 160 | a warp runs one race, its lanes the plans |
| `gpu_v5` | 83-85 | 143-145 | less arithmetic, less shared memory |

`cpu_omp` is scalar code written to be read. It is not a fair measure of what the CPU can do, so the ratio to it says
little about GPU against CPU. A vectorized CPU engine is planned for that.

**Correctness.** Every engine must reproduce the races of `cpu_ref` to the millisecond: `test_exact` compares all tallies
and a hash of all final times in 15 scenarios, then with other block and launch sizes. All versions pass.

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
more than the work that they share out.

## v4: a warp runs one race, its lanes are plans

**Hypothesis:** the plans are compared on the same races, with the same luck. Lanes that run the same race under different
plans meet the same safety cars, retirements and stops at the same time, and can share the random numbers.

**Result:** 3.3x, the largest step after v1. 27.4 lanes are active, the issue rate is 70.9%, and nothing is left in local
memory. 1,495 warp instructions per lap; 9.5% of the samples wait at the barrier at the end of a race.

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
laps, so 2,104 of 2,352 lane-laps remain, at most 1.12x before the cost of saving and loading the state.
