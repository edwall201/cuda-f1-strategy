# The model

What a simulated race is made of, where its numbers come from, and how good its forecasts are.
[`src/cpu/cpu_ref.cpp`](../src/cpu/cpu_ref.cpp) is the definition of the rules in code. Every other engine has to
reproduce its races to the millisecond.

## Whole milliseconds

Every time is an integer number of milliseconds, like the official timing. Every random quantity is read from a table of
256 integers with a random byte. Nothing is ever rounded, so a race has one correct result, and "the GPU version is
right" means *equal*, not *close*.

Times are relative to a reference car that laps at the pace of the fastest car on new tyres of the fastest compound. Fuel
and track evolution are the same for everybody, so they cancel out.

The random bytes come from Philox4x32-7. Its counter is (race, lap, group of cars) and its key is the seed, so a byte
depends only on where it is used. When two pit stop plans are compared, race number *r* has the same safety cars,
retirements, lap times and rival plans under both. Most of the luck cancels in the difference: for two adjacent stop
laps, the variance of the difference in finishing position is about 1% of what independent races would give.

## Before the first lap

Drawn once per race:

| | |
|---|---|
| Pace of the day | each car's pace plus a normal error, as uncertain as the fit is |
| Retirement | on a lap drawn evenly from the next laps, up to the span of this car; if that is after the finish, none. The further back a car runs, the shorter its span |
| Safety car, VSC | the same with their own spans; a retirement can also bring one out. A table gives the length |
| One that is already out | lasts as long as one of those that lasted at least as long as this one has |
| Number of stops | one draw for all cars: what makes one team stop once more does it to the others too |
| Laps of the stops | each planned stop moves by a random number of laps, on its own |

The car in focus follows the plan that is being tested instead.

## A lap

1. **Alone.** Each car's time without traffic: the previous time + a random deviation + its pace + the tyres
   (offset of the compound + wear × laps done). Under the VSC and behind the safety car, pace and tyres do not count.
2. **Stops.** A car comes in when its plan says so. Under the VSC it takes a stop that is planned within 3 laps, behind
   the safety car within 6. When a safety car comes out, a car also stops if its tyres are older than a random limit.
   That is what teams did. The car in focus does what pays instead: it takes stops that are planned within 10 laps under
   the VSC, and within 22 behind the safety car. Tyres that have done less than 5 laps stay on. A stop costs the loss of
   this pit lane, which is smaller under the VSC and behind the safety car, plus a random delay.
3. **Safety car.** From its second lap on, every car closes up by 17 s per lap until it is in the queue.
4. **Traffic.** From first to last, each car either keeps its own time or stays 0.7 s behind the car ahead. It passes when
   its own pace would take it across the line first, *and* its lap is faster than that of the other car by more than a
   random amount between 0 and *T*. The passed car then has to follow. So the chance to pass is (difference between the
   laps) / *T*, one car per lap, and nobody passes under the VSC or behind the safety car.
5. **Dirty air.** A car that does not pass, but would arrive less than 4 s behind the car ahead, loses 0.15 s for every
   second that it would be closer than that. So a car that would be 1 s behind arrives 0.45 s later.
6. **Reactions.** When the car within 4 s behind stops, the car ahead brings its next stop forward by up to 5 laps.

After the last lap, the order of the times is the result.

## Where the numbers come from

[`calibrate/fetch.py`](../calibrate/fetch.py) downloads timing data from [OpenF1](https://openf1.org) and results from
[Jolpica](https://github.com/jolpica/jolpica-f1): 93 races from 2023 to 2026, and the practice sessions before them. The
summed lap times agree with the official race times to the millisecond, except for time penalties of 5 to 30 s and 77 ms in
one race. 73 of the races stayed dry without a red flag; only those are used.

[`calibrate/fit.py`](../calibrate/fit.py) writes the state after each lap and the parameters from what was known then:
the races before, and this race up to that lap. (Erasing everything later from the data changes none of 438 states.)

| Parameter | How it is found | Typical value |
|---|---|---|
| Pace, tyre offset and wear | Bayesian robust regression of the lap times on car, compound, tyre age and lap. In traffic, a lap says only that the car is not slower than that. The prior comes from the races before, the starting grid and recent form, and for the wear also from practice, see below | wear 0.05 (hard) to 0.08 s per lap (soft) |
| Deviation of a lap | quantiles of the residuals in clear air, right tail included | median 0.28 s |
| Pit loss and delays | lap times around each stop, last two races here and today | 18–31 s |
| *T*, how hard passing is | maximum likelihood over every lap that a car spent within 2 s of another, for this circuit, starting from the last 20 races | 1.6 s (Las Vegas) to 26 s (Monaco); usually 2.6 s |
| Retirements | counted in all earlier dry races, and shared out by position | the leader once in 1,300 laps, the last of 20 cars once in 240 |
| Safety cars, VSCs | counted in all earlier dry races | one per 120 laps, 130 laps |
| Number and laps of the stops | dynamic programming over the fitted tyres, see below | |

### The wear of the tyres

When to stop depends mostly on how much slower the tyres get with every lap, and early in a race there is little to go by.
The estimate has four parts:

1. **Earlier races** give the usual wear of each compound, and how much more or less the tyres wore on this circuit. A
   rough or hot track is hard on all compounds, so they are expected to differ from the usual together, by ±35%, and each
   on its own by only ±0.015 s per lap. What the softs show then also says something about the hards.
2. **Practice.** In a long run, a car does at least 6 laps in a row at a steady pace. The rise of its lap times, without
   the effect of the fuel, is one more observation of each compound that was tried. 65 of the 73 races have enough of
   them. In practice the times rise faster than in the race, by 0.04 s per lap on average: on Sunday, drivers save their
   tyres. This difference is learned from the races before, and one weekend is ±0.055 s per lap from it.
3. **The race so far.** All cars get slower and faster together, to save tyres or because the wind turns. This common part
   is a random walk with steps of 0.15 s from lap to lap, which is estimated along with everything else. Otherwise it
   would look like wear.
4. **The laps to come** may be different from those so far, by ±0.015 s per lap. So the estimate goes back a little towards
   what was expected before the race. The paces of the cars move with it, so that they still agree with the laps so far.

How much each part is worth, by the error of the wear in the rest of the race. The truth is what the laps after that show,
if only cars that were on the same lap are compared (all 73 races, in ms per lap):

| Known until | before the race | 25% of the distance | 50% | 75% |
|---|---:|---:|---:|---:|
| **all four** | **28** | **23** | **21** | **24** |
| without practice | 31 | 25 | 21 | 24 |
| without the random walk: each lap on its own | 28 | 27 | 23 | 23 |
| the plain way: no practice, each lap and each compound on its own, and the wear so far goes on | 32 | 29 | 22 | 23 |

So the four parts help in the first half of a race. After that the race says enough by itself. They also make it clearer
how wrong the estimate may be: in the plain way the errors are 1.4 to 1.5 times as large as it claims, with all four parts
1.05 to 1.3 times. Practice needs its three sessions, though. On the 19 sprint weekends, which have only one, it does not
help.

The weather does not help either. The temperature of the track and of the air and the humidity, in the race itself or
against practice or the earlier races on the circuit, say nothing about what the estimate gets wrong: for each degree that
the track was warmer than in practice, the tyres wore 0.0 ± 0.7% more than expected (54 races from 2024 on).

### How sure is the advice?

The wear is still only an estimate. So each lap in a race file has 20 cases of it that are all as likely, for the three
compounds together: some with more wear and some with less, and with the compounds closer together or further apart. Large
errors are more common than in a normal distribution, so the cases are quantiles of Student's *t* with 5 degrees of
freedom.

The page and `f1_strategy --wear` look for the best stop again in each case, with any tyres and any number of later stops, and
with rivals who know about the wear, too. The advice names a lap and a compound. It *holds* in a case if that stop costs less
than one percentage point there against the best one, or 0.1 places. The page calls 19 or 20 of 20 "holds for any likely tyre
wear" and warns when it is fewer than 15.

For this, the chances of all the laps do not have to be known, only what is best. So a plan that falls behind gets no more
races. The first 1,024 are for every third lap, as [below](#the-plans-that-are-compared), and the laps in between join with the
ways on that are left there. Then come 4,096 more, 16,384 more and, if the cost is close to one point, another 49,152. After
each round at most eight plans stay, and none that is more than two standard errors behind. The same goes for the plans with
the stop of the advice, and for those with other tyres on that lap. A case takes a quarter of a million races in this way, and
not 2.7 million. In 80 situations with 20 cases each, the verdict was wrong 12 times, against 10 times with all the races, and
only where the cost was within half a point of the limit.

Two simpler ideas did not work. With one factor for all compounds, the advice claimed to hold in 93% of the cases, and held
in 75%. And the lap that is best on average over the 20 cases is no better than the one for the expected wear: against the
wear of the whole race it costs 0.07 ± 0.08 points more.

### Rivals

For each number of stops from 0 to 3, a planner finds the fastest plan for a car alone on the track. How likely a team is
to choose *k* stops falls with the extra time of that plan. Teams stop less often than the planner would, as if a stop
cost 9 s more at half distance (−10 s at the start, +28 s at the end), and 11 s of extra time make a plan *e* times less
likely.

### The plans that are compared

They differ in the lap of the next stop. What comes with it is up to the simulator: the tyres, and no, one or two more stops
after it. For each of these nine ways on, the planner finds the later stops that are the fastest alone on the track. Which
way is best for a lap depends on the traffic, and on the goal: the chance to win, to be on the podium or in the top 10, or
the mean place. So they are tried:

1. Every way in 1,024 races, for every third lap. If it is more than two percentage points behind the best one both before and
   after some lap, it is dropped for that lap. If the goal was left open, these races settle it as well: the first of a win,
   the podium and the top 10 that some plan reaches in 3% of them, or else the mean place.
2. All others in 4,096 races, for every lap. For each lap the best way is chosen. But a change from one lap to the next has
   to gain a quarter of a point, and so have other tyres than the planner's. Otherwise chance would decide between ways that
   are about as good.
3. Around each change, both ways in 16,384 more races, and then the choice again.

None of these are races of the result, because a plan looks better than it is in the races that chose it.

To see what this is worth, every way was simulated 32,768 times in 2,860 situations: 73 races after 15, 30, 50 and 70% of the
distance, as they were and with a safety car now, for five cars each. So much is lost against the best way for the same lap,
in percentage points, or in tenths of a place where the place is the goal:

| The tyres | The number of later stops | Lost on average | More than one point | At most |
|---|---|---:|---:|---:|
| of the planner, for any lap | of the planner | 0.57 | 9.1% | 48 |
| of the planner, for any lap | tried | 0.40 | 6.8% | 41 |
| tried | tried | **0.02** | **0.01%** | **1.5** |

The planner can be so far off because it names one compound for the next stop, whenever that is, and because a car that is
alone on the track loses no place by a stop.

### Constants

These come from the 2023 season (17 races), except for those of the tyre wear in the last four rows, which also use 2024.
Their *values* do not use any later race. The *form* of some rules, such as the one about tyre age, was chosen after
looking at all seasons.

| Constant | Value | Evidence |
|---|---|---|
| Stop under VSC, safety car | 0.59 and 0.69 of a green one | 2024 to 2026: 0.59–0.63 and 0.64–0.69 |
| Closing up behind the safety car | 17 s per lap | measured 17.6 s; gaps grow by 8 s on its first lap |
| Stop when the safety car comes out, by tyre age | limits from 4 to 25 laps | 0% of the cars with tyres under 6 laps, 43% at 6–9, 61% at 9–13, 80% at 13–20, all beyond 20. This predicts better (log loss 0.54) than stops planned within some laps (0.77) |
| Window under the VSC | 3 laps | log loss 0.39, against 0.45 for 2 laps and 0.48 for 4 |
| Windows of the car in focus | 10 laps under the VSC, 22 behind the safety car | in 339 situations of 2023, this wins 0.17 ± 0.02 percentage points more than 3 and 15 laps, on average |
| Retirement by position | the last car 5.5 times as often as the leader | the most likely ratio is 5.6 for 2023, and 6.0 for 2024 to 2026 |
| Following distance | 0.7 s | median gap of a faster car that does not get past |
| Dirty air | from 4 s behind on, 0.15 s for every second closer | see below |
| Covering a stop | within 4 s, up to 5 laps | the car ahead is 3 to 6 times as likely to stop on the next laps |
| Pace over the rest of the race | ±0.4 σ on top of the fit | forecast score for 0 / 0.4 / 0.84: 1.1048 / 1.1035 / 1.1051 |
| Wear above or below the usual | ±35% for all compounds, ±0.015 s per lap for each | error of all tyres together before the race, at 25 and at 50%: 38, 31 and 27%; with each compound on its own 39, 34 and 29% |
| Practice against the race | +0.050 s per lap ± 0.055 | 38, 31 and 27%; without practice 44, 36 and 25% |
| Common part of the lap times | steps of 0.15 s, and 0.05 s for one lap | error per compound at 25 and at 50%: 23 and 21 ms per lap; with each lap on its own 27 and 23 |
| Wear in the laps to come | ±0.015 s from that so far | error at 50 and at 75%: 27 and 40%, where 30 and 26% are claimed; if the wear so far goes on, 32 and 43%, where 25 and 13% are claimed |

Passing went through three forms. A threshold on how far ahead the car would have been at the line predicted the 562
passes of 2023 poorly (−log L 1310 with one factor per race): cars of equal pace in a train almost never pass each other,
however close they are. A car that is a second faster per lap gets by about half of the time, and nearly always once it
would also be a second ahead at the line. Two conditions, being ahead at the line and being faster over the lap, brought
1198 with five parameters, and the linear chance above 1185 with one.

Without dirty air, fast cars closed up too quickly. Take cars that should be 0.4 s per lap faster than the one ahead. From 4
to 8 s behind, they did gain 0.39 s per lap in 2023, but from 1 to 4 s behind only 0.2 s. With the rule, simulated cars gain
0.46 and 0.21 s. They also spend as much time close to another car as real ones: 19% of the laps within a second of it, where
it was 29% before. The rule looks at the gap at the end of the lap. With the gap at its start, the forecasts were worse.

Some other ideas looked good in 2023 and did not last, or made no difference: leaders who drive 0.1 s per lap slower than they
could (0.07 ± 0.02 s in 2023, 0.00 ± 0.02 s later), the form of the last three laps, a pace that is less certain at the back
of the field, tyres that wear faster with age, and cars that are hard to pass for a whole race.

### Why a table of 256 values

Before the rules were fixed, a small kernel compared ways to turn a random byte into a lap time deviation, in ns per 1000
race-laps, of which Philox alone takes 42:

| | |
|---|---:|
| 256-entry table in shared memory | 49 |
| count of random bits | 53 |
| integer triangle distribution | 56 |
| integer cubic | 60 |
| table in global memory | 61 |
| cubic in float | 63 |
| texture | 101 |
| table in constant memory | 544 |

The table is the cheapest and the only one that can hold any distribution, such as the long right tail of real lap times.

## How good are the forecasts?

[`calibrate/validate.py`](../calibrate/validate.py) takes real races at 25, 50 and 75% of the distance, simulates the rest
with what was known then, and scores the chances of every finishing position. The score is the CRPS in places: the mean
error of a forecast that names one position, and less for one that spreads its chances well.

56 races from 2024 to 2026, 3,190 forecasts:

| From | Positions stay | As usual in 2023 | **Simulation** | Better than "as usual" in |
|---|---:|---:|---:|---|
| 25% of the distance | 2.690 | 1.946 | **1.443** | 50 of 56 races |
| 50% | 2.028 | 1.509 | **1.122** | 49 of 56 |
| 75% | 1.226 | 0.983 | **0.772** | 47 of 56 |
| all | 1.995 | 1.488 | **1.119** | 49 of 56, by 0.369 ± 0.034 |

"As usual in 2023" is the distribution of what happened to cars in the same position at the same stage.

The chances mean what they say. For a place in the top 10:

| Chance given | Forecasts | Mean chance | Happened |
|---|---:|---:|---:|
| 0–2% | 715 | 0.4% | 0.7% ± 0.3% |
| 5–10% | 152 | 7.4% | 7.2% ± 2.1% |
| 20–35% | 181 | 26.5% | 26.5% ± 3.3% |
| 50–65% | 129 | 57.5% | 60.5% ± 4.3% |
| 80–90% | 126 | 85.2% | 93.7% ± 2.2% |
| 95–100% | 1069 | 97.5% | 95.6% ± 0.6% |

For wins it is a little too cautious: cars that were given 5 to 20% (10% on average) won 4% ± 2% of the time, and all 43 that
were given 90% or more won.

### How much better could they be?

`validate.py --hindsight` repeats the same forecasts, but with some of the unknowns as they turned out to be:

| Known beforehand | Error | Less by |
|---|---:|---:|
| nothing | 1.119 | |
| who retires | 0.789 | 0.330 ± 0.067 |
| how fast each car is in the rest of the race | 1.017 | 0.102 ± 0.011 |
| on which laps it stops, and for which tyres | 1.082 | 0.036 ± 0.012 |
| how fast the tyres are and how much they wear | 1.092 | 0.026 ± 0.007 |
| the last three | 0.936 | 0.183 ± 0.024 |
| all four | 0.574 | 0.545 ± 0.062 |

So half of the error would still be there: the luck of single laps, passes that fail, slow stops, when a safety car comes
out, and whatever the model has wrong. Nearly a third is about who retires. Better estimates of the paces, the stops and the
tyres could take away 16% at the very most, and really less, because a part of these is luck as well. The wear of the tyres
counts the least here. It matters for the advice, because it says when to stop.

### Where does the car come out?

The page and `f1_strategy` also say where the car comes out after a stop: its place one lap later, when all that it has lost
shows in the times, and the car that is most often ahead of it then. They name the places without the best and the worst
tenth of the races. Only the races count in which the car does stop on that lap, not those in which a safety car brought the
stop forward. 2,048 races of the reference engine are enough for this. As in v6, the laps before the stop are simulated only
once for all laps on which it could be.

In the same 56 races, cars stopped 928 times in the ten laps after one of the three moments. Where did they come out? The
usual answer, as on television, adds the usual loss to the gaps of now:

| Stops | Number | Error in places, by the gaps | Simulation | Among the places that it names |
|---|---:|---:|---:|---:|
| 1 to 3 laps after the forecast | 279 | 1.23 | **0.74** | 94% |
| 4 to 6 laps | 300 | 2.82 | **1.39** | 80% |
| 7 to 10 laps | 349 | 3.61 | **1.45** | 83% |
| all | 928 | 2.64 | **1.22** | 85% |
| *a safety car or VSC has come out since* | 181 | 5.03 | **2.59** | 49% |
| *the others* | 747 | 2.06 | **0.88** | 94% |

It claims 91%, because whole places hold a little more than the middle 80% of the races. What nobody knows beforehand is when
a safety car comes out. A fifth of these stops were made because one just had, and those cars came out 2.3 places further
ahead than expected. For the others the claim is right. So is the one about the car ahead: it was the one that the simulation
had there most often in 43% of the cases, and 40% were claimed.

### And the decision itself?

"What if the car had stopped earlier?" has no true answer to compare with. The closest thing in the data: two cars that run
within a few seconds of each other stop some laps apart, and the gap between them changes by what the earlier stop was
worth. 1001 such pairs from 2024 on (another 151, in which one car lost more than 8 s, say nothing about when to stop):

| Stopped earlier by | Pairs | Gain expected | Gain in reality |
|---|---:|---:|---:|
| 1 lap | 352 | 1.08 s | 1.14 ± 0.16 s |
| 2 laps | 150 | 2.04 s | 1.97 ± 0.31 s |
| 3–4 laps | 185 | 3.61 s | 3.78 ± 0.32 s |
| 5–8 laps | 314 | 5.33 s | 5.65 ± 0.35 s |

What can be checked as well is the wear, and what the program says about its own advice. The wear in the rest of a race
follows from the laps that came after, if only cars that were on the same lap are compared. Over all compounds, relative to
the expected wear:

| Known until | Typical error | Claimed | Within that | Within twice that |
|---|---:|---:|---:|---:|
| before the race | 37% | 45% | 72% | 96% |
| 25% of the distance | 32% | 41% | 68% | 96% |
| 50% | 26% | 33% | 73% | 90% |
| 75% | 41% | 24% | 67% | 81% |
| *if the claim is right* | | | *64%* | *90%* |

Late in the race the claim is too small, but by then the advice is mostly not to stop again, and hardly depends on the
wear. For the cars in places 1, 3, 6 and 10 of the same 56 races, the advice held for the real wear as often as the 20
cases said:

| Holds in | Advice | Of the cases | For the real wear |
|---|---:|---:|---:|
| fewer than 15 of the 20 cases | 313 | 44% | 42 ± 4% |
| 15 to 18 | 117 | 81% | 79 ± 5% |
| 19 or 20 | 242 | 99% | 97 ± 2% |
| all | 672 | 70% | 68 ± 3% |

This is only about the wear. Whether the rest of the model is right, the tables above have to say.

And the tyres? For the 1,695 stops in these races, here are the best ones one lap before, and those that the team took. If a
safety car or VSC came out on the lap of the stop, the program knows that, as the team did:

| Stops | Number | As the planner's | As the simulation's | Where these two differ: planner | Simulation |
|---|---:|---:|---:|---:|---:|
| a safety car or VSC has just come out | 233 | 57.9% | **64.4%** | 7 | **22** |
| one is out already | 27 | 74.1% | 74.1% | 0 | 0 |
| on a green track | 1435 | 63.2% | 63.6% | 38 | 43 |
| all | 1695 | 62.7% | **63.8%** | 45 | **65** |

On a green track the two are about as good a guess. When a safety car has just come out, many cars come in at once and the
traffic decides, and there the teams side with the simulation. Neither can come close to 100%: a team also knows which sets it
has left, and what its drivers say about them.

### The honest footnotes

- The later seasons were scored four times: 1.138 before a review of the code, 1.136 after it, 1.134 with the new estimate
  of the wear, and 1.119 with dirty air and with retirements by position. In between, bugs were fixed, the rule for passing
  was changed on the evidence of 2023, and the constants of the wear were chosen by how well they predict the wear in 2023
  and 2024. No constant was chosen by the scores above, but some *forms* were chosen after looking at all seasons: that of
  the dirty air, that of the wear and that of the 20 cases. So the test is a little less strict for those.
- The better estimate of the wear hardly changes the forecasts of the final places, and it can still be far off. In China
  2025, the hards were expected to lose 0.08 s per lap, with and without practice. They lost 0.04 s, and one stop was
  enough for each of the first ten.
- Simulated races have more passes than real ones: 1.22 ± 0.12 times as many in 2023, from lap 8 on. About 40% of the
  extra ones are between cars whose laps differ by less than half a second, and about half between cars that are more than a
  second apart, which meet more often in the simulation.
- Cars on new tyres pass more easily than the rule says, which only knows how much faster they are. On the first lap after
  the out-lap, 44% of those within 2 s of the next car got past it, and the rule says 27%. On tyres that have done 15 laps or
  more it is 5% and 6%. So a stop into traffic costs a little less than in the simulation. A rule with a bonus for new tyres
  describes the passes better, but the final places only by 0.002 ± 0.001. If that one were right, the advice of the present
  rule would lose 0.1 percentage points on average, and more than one point in 2 of 196 situations.
- Forecasts are for a race that stays dry and is not stopped. Rain and red flags are not in the model.
- Special tyre rules are not in the model either: two mandatory stops in Monaco 2025, and limits on the laps per set in
  Qatar 2023 and 2025.
- Not modelled: lapped cars, damage, team orders, time penalties, tyres that suddenly give up. Tyres do not wear under the
  VSC or behind the safety car.
