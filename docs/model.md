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

The car in focus follows the plan that is being tested instead, and so does its rival in a
[duel](#two-cars-that-answer-each-other).

## A lap

1. **Alone.** Each car's time without traffic: the previous time + a random deviation + its pace + the tyres
   (offset of the compound + what the set lacks against a new one + wear × laps done). Under the VSC and behind the safety
   car, pace and tyres do not count.
2. **Stops.** A car comes in when its plan says so. Under the VSC it takes a stop that is planned within 3 laps, behind
   the safety car within 6. When a safety car comes out, a car also stops if its tyres are older than a random limit.
   That is what teams did. The car in focus and its rival do what pays instead: they take stops that are planned within 10
   laps under the VSC, and within 22 behind the safety car. Tyres that have done less than 5 laps stay on. A stop costs the
   loss of this pit lane, which is smaller under the VSC and behind the safety car, plus a random delay. It brings the best
   set of its compound that the car has [left](#the-sets-that-are-left), or the next best one if the stop before took that.
3. **Safety car.** From its second lap on, every car closes up by 17 s per lap until it is in the queue.
4. **Traffic.** From first to last, each car either keeps its own time or stays 0.7 s behind the car ahead. It passes when
   its own pace would take it across the line first, *and* its lap is faster than that of the other car by more than a
   random amount between 0 and *T*. The passed car then has to follow. So the chance to pass is (difference between the
   laps) / *T*, one car per lap, and nobody passes under the VSC or behind the safety car.
5. **Dirty air.** A car that does not pass, but would arrive less than 4 s behind the car ahead, loses 0.15 s for every
   second that it would be closer than that. So a car that would be 1 s behind arrives 0.45 s later.
6. **Reactions.** When the car within 4 s behind stops, the car ahead brings its next stop forward by up to 5 laps. The car
   in focus and its rival keep to their plans.

After the last lap, the order of the times is the result.

## Where the numbers come from

[`calibrate/fetch.py`](../calibrate/fetch.py) downloads timing data from [OpenF1](https://openf1.org) and results from
[Jolpica](https://github.com/jolpica/jolpica-f1): 93 races from 2023 to 2026, the practice sessions before them, and what
tyres the cars used in qualifying and in the sprints. The summed lap times agree with the official race times to the
millisecond, except for time penalties of 5 to 30 s and 77 ms in one race. 73 of the races stayed dry without a red flag;
only those are used.

[`calibrate/fit.py`](../calibrate/fit.py) writes the state after each lap and the parameters from what was known then:
the races before, and this race up to that lap. (Erasing everything later from the data changes none of 438 states.)

| Parameter | How it is found | Typical value |
|---|---|---|
| Pace, tyre offset and wear | Bayesian robust regression of the lap times on car, compound, tyre age and lap. In traffic, a lap says only that the car is not slower than that. The prior comes from the races before, the starting grid and recent form, and for the wear also from practice, see below | wear 0.05 (hard) to 0.08 s per lap (soft) |
| Sets of tyres that a car has left | followed through all sessions of the weekend, see below | after the first lap, a new set of hards for 85% of the cars, of mediums for 52% and of softs for 53% |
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

The page judges each lap of a whole race in the same way, for the expected wear: what the best plan is worth, a stop on the
next lap, and the one that the team made there.

Two simpler ideas did not work. With one factor for all compounds, the advice claimed to hold in 93% of the cases, and held
in 75%. And the lap that is best on average over the 20 cases is no better than the one for the expected wear: against the
wear of the whole race it costs 0.07 ± 0.08 points more.

### The sets that are left

A car gets 13 sets of tyres for a weekend: 8 of softs, 3 of mediums and 2 of hards. With a sprint it is 12 (6, 4 and 2), and
in Hungary and Monza in 2023, where another rule was tried, 11 (4, 4 and 3). The data has the compound of every stint, its
laps, and how old its tyres were at the start, so each set can be followed from one stint to the next. In sprints, this table
is sometimes wrong: in Qatar 2025, nine cars that never came in are down for new hards from the second lap on. So there, a
stint only ends where the laps and the pit lane show a stop.

Only seven of them are left for the race. The
[regulations](https://www.fia.com/sites/default/files/fia_2024_formula_1_sporting_regulations_-_issue_4_-_2024-02-13.pdf)
(article 30.5) want the others back: two sets after each practice, or with a sprint one after practice and four until the
race. They leave open which ones, but a set of mediums and one of hards has to stay. Nor does the data say which ones went
back. So the program takes the used sets with the most laps, and a set of softs before one of the others that has done up to
four laps more. That had returned 20 of the 841 used sets that came on in the races after all. At 2,994 stops, the tyres
that came on were new or used as all this says in 93% of the cases. "Always new" would be right in 81%.

The best set of a compound is the one that has done the fewest laps. Each of these makes it slower by 0.6 of what a lap in
the race does. That is what the lap times say if cars on used tyres are compared with those on new ones in the same race:
0.63 ± 0.12. (For the tyres that are on the car already, all laps count in full. With 0.6 for those before the race, the
error of the final places was larger by 0.002.)

A plan only has tyres that the car still has, and it takes no set twice. After about a third of all laps, a car had no hards
left, and as often no mediums.

This is what it changes, for the races from 2024 on:

| | Always new tyres | The sets that are left |
|---|---:|---:|
| the tyres that the teams took at 1,695 stops were the best ones in the simulation | 63.1% | **72.3%** |
| the planner has the right tyres for the next stop of a car, if it is told how many stops there will be | 65.5% | **74.2%** |
| the chance that it gives to the number of stops that a car then made (geometric mean) | 64.9% | **65.9%** |
| error of the final places | 1.114 | 1.118 |

So the advice gets better, but the forecasts of the final places do not. See the [footnotes](#the-honest-footnotes).

### Rules of a single race

In Qatar, a set of tyres may only do so many laps, with those before the race:
[18 in 2023](https://www.fia.com/news/fia-statement-treatment-tyres-2023-fia-formula-1-qatar-grand-prix),
[25 in 2025](https://www.autosport.com/f1/news/how-pirelli-tyre-limit-will-work-at-f1-qatar-gp/10780075/) and
[27 in 2026](https://www.formula1.com/en/latest/article/explained-why-theres-a-27-lap-limit-on-tyres-for-the-qatar-grand-prix.4oeu38BqJh1h7llxUeILBe).
In Monaco 2025, every car [had to stop
twice](https://www.motorsport.com/f1/news/monaco-scraps-mandatory-two-stop-rule-for-2026-/10801049/). All of that was
announced before the start, so it is in the race files, and every plan keeps to it: those that are compared, their later
stops, and those of the rivals. The next stop cannot be later than the tyres on the car may stay on, and so the curve on the
page ends there.

In other races, a rival stops some laps before or after its plan says, and earlier if the car behind stops. In these four it
does neither, because that could break the rules. That also makes the forecasts better, by 0.008 to 0.018 places in each of
them. Nor does a rival leave out a stop in the last laps there if the rules ask for it.

### Rivals

For each number of stops from 0 to 3, a planner finds the fastest plan for a car alone on the track, on the tyres that it
has left. In a plan, a lap costs a second more on tyres that have done more laps than 95% of the sets in real races. That
includes the laps before the race. How likely a team is to choose *k* stops falls with the extra time of that plan. Teams
stop less often than the planner would, as if a stop cost 9 s more at half distance (−10 s at the start, +28 s at the end),
and 11 s of extra time make a plan *e* times less likely.

### The plans that are compared

They differ in the lap of the next stop. What comes with it is up to the simulator: the tyres, and no, one or two more stops
after it. For each of these nine ways on, the planner finds the later stops that are the fastest alone on the track. (There
are fewer if the car has no set of some compound left.) Which way is best for a lap depends on the traffic, and on the goal:
the chance to win, to be on the podium or in the top 10, or the mean place. So they are tried:

1. Every way in 1,024 races, for every third lap. If it is more than two percentage points behind the best one both before and
   after some lap, it is dropped for that lap. If the goal was left open, these races settle it as well: the first of a win,
   the podium and the top 10 that some plan reaches in 3% of them, or else the mean place.
2. All others in 4,096 races, for every lap. For each lap the best way is chosen. But a change from one lap to the next has
   to gain a quarter of a point, and so have other tyres than the planner's. Otherwise chance would decide between ways that
   are about as good.
3. Around each change, both ways in 16,384 more races, and then the choice again.

None of these are races of the result, because a plan looks better than it is in the races that chose it.

To see what this is worth, every way was simulated 32,768 times in 2,844 situations: 73 races after 15, 30, 50 and 70% of the
distance, as they were and with a safety car now, for five cars each. So much is lost against the best way for the same lap,
in percentage points, or in tenths of a place where the place is the goal:

| The tyres | The number of later stops | Lost on average | More than one point | At most |
|---|---|---:|---:|---:|
| of the planner, for any lap | of the planner | 0.72 | 10.6% | 50 |
| of the planner, for any lap | tried | 0.56 | 8.5% | 44 |
| tried | tried | **0.01** | **0.01%** | **1.5** |

The planner can be so far off because it names one compound for the next stop, whenever that is, and because a car that is
alone on the track loses no place by a stop.

### Two cars that answer each other

So far, every rival does what teams usually do. But the one that matters most can do what is best for it, and it sees what the
car does. On new tyres, the one that stops first gains time on the other. The one that stops last has the better tyres at the
end. So the best lap for one of them depends on the lap of the other.

The page and `f1_strategy --against` take one rival, by default the car whose mean place at the end is the closest, and
simulate every plan of the car against every plan of the rival. In Spain after lap 17, that is 48 against 49. Both follow
their plans to the lap, and all others do what they usually do. The same races show what both can expect, each for its own
goal. Then [`play()`](../src/duel.cpp) goes from the last lap back to the first one. On each lap the car that is ahead decides
first whether to come in, because it gets to the pit lane first, and the one behind has seen that when it decides. A car comes
in unless waiting is better for it. Once one of them has stopped, the other one takes the lap that is the best then. In 400
small games made up by chance, this ends like a [search](../tests/test_duel.cpp) through all decisions.

After 15 to 55% of the distance of the 73 races, one car was less than 3 s behind another 1,928 times, and both still had a
choice. In 844 of these situations, both could still win. This is what they could expect:

| Chance to win | The car ahead | The car behind |
|---|---:|---:|
| with its best plan, if the other one does what it usually does | 26.1% | 20.7% |
| if both answer each other | 23.6% | 15.3% |
| if it keeps to the best plan above, and the other one answers that | 22.3% | 13.9% |

It cost the car ahead more than one point to keep to that plan in 36% of the cases, and more than three in 13%.

Real teams do watch each other, so this should come closer to what they do. In 1,012 of the situations, both cars stopped
before a safety car came out, and the programs did not tell one of them to stay out. The first of the two stops came 4.7 laps
earlier than by the advice for each of them alone, and 2.1 laps earlier than by this game. The mean error is 6.35 ± 0.16
laps with the advice, and 4.96 ± 0.14 with the game. Which of the two comes in first, neither knows well: they are right in
63% and 65% of the cases.

The laps are less certain than those of the advice, because a small change on one lap can change the whole game. With 65,536
races for each pair of laps, as on the page with a GPU, both were within one lap of the answer from 131,072 other races in 82%
of 80 situations, and within three laps in 94%. The chances were off by 0.17 points on average. That is why the page says
"around lap 30".

Each car has one plan for each lap here, the one that is best against the usual rivals. With all others that come within
eight points of it, 130 plans for each car on average, the game ended on the same laps in 95% of 128 situations.

### Constants

These come from the 2023 season (17 races), except for those of the tyres in the last five rows, which also use 2024.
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
| A lap that a set has done before the race | 0.6 of one in the race | lap times: 0.58 ± 0.15; from 2024 to 2026, 0.59 ± 0.15 |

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
| 25% of the distance | 2.690 | 1.946 | **1.444** | 50 of 56 races |
| 50% | 2.028 | 1.509 | **1.122** | 46 of 56 |
| 75% | 1.226 | 0.983 | **0.770** | 47 of 56 |
| all | 1.995 | 1.488 | **1.118** | 50 of 56, by 0.369 ± 0.033 |

"As usual in 2023" is the distribution of what happened to cars in the same position at the same stage.

The chances mean what they say. For a place in the top 10:

| Chance given | Forecasts | Mean chance | Happened |
|---|---:|---:|---:|
| 0–2% | 708 | 0.4% | 1.0% ± 0.4% |
| 5–10% | 160 | 7.3% | 6.9% ± 2.0% |
| 20–35% | 176 | 26.4% | 27.3% ± 3.4% |
| 50–65% | 125 | 57.9% | 60.8% ± 4.4% |
| 80–90% | 130 | 85.4% | 92.3% ± 2.3% |
| 95–100% | 1070 | 97.5% | 95.5% ± 0.6% |

For wins it is a little too cautious: cars that were given 5 to 20% (10.5% on average) won 4% ± 2% of the time, and all 43
that were given 90% or more won.

### How much better could they be?

`validate.py --hindsight` repeats the same forecasts, but with some of the unknowns as they turned out to be:

| Known beforehand | Error | Less by |
|---|---:|---:|
| nothing | 1.118 | |
| who retires | 0.786 | 0.333 ± 0.067 |
| how fast each car is in the rest of the race | 1.016 | 0.102 ± 0.011 |
| on which laps it stops, and for which tyres | 1.091 | 0.027 ± 0.012 |
| how fast the tyres are and how much they wear | 1.093 | 0.026 ± 0.008 |
| the last three | 0.938 | 0.180 ± 0.025 |
| all four | 0.579 | 0.539 ± 0.061 |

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
| 1 to 3 laps after the forecast | 279 | 1.23 | **0.72** | 94% |
| 4 to 6 laps | 300 | 2.82 | **1.25** | 82% |
| 7 to 10 laps | 349 | 3.61 | **1.44** | 81% |
| all | 928 | 2.64 | **1.16** | 86% |
| *a safety car or VSC has come out since* | 181 | 5.03 | **2.67** | 45% |
| *the others* | 747 | 2.06 | **0.80** | 95% |

It claims 91%, because whole places hold a little more than the middle 80% of the races. What nobody knows beforehand is when
a safety car comes out. A fifth of these stops were made because one just had, and those cars came out 2.4 places further
ahead than expected. For the others the claim is right. So is the one about the car ahead: it was the one that the simulation
had there most often in 44% of the cases, and 42% were claimed.

### What if a car had just pitted?

The page and `f1_strategy --pitted` can put any car into the pits at the end of the current lap. It loses the time of the
fastest stop and half of the usual delays, gets the tyres that the planner finds best for it, and has one set less from then
on. Everybody's stops are planned anew, as after a real one.

Every real stop shows how good that is. One lap before it, put the car into the pits, and compare that with the timing a lap
later. At the 1,898 stops on a green track in all 73 races, the car's place among those that had stayed out was the right one
in 82% of the cases. Its gap to them was off by less than 0.9 s in half of them, and the tyres were right in 68%.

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

And the number of stops? 523 times, one of two cars that were within 8 s of each other stopped once more until the finish than
the other, on a track that stayed green. If every car stops in the simulation as it did in the race, what does the car with
the additional stop gain on the other one until the finish? The medians:

| Gain expected | Pairs | Expected | In reality | Ahead at the finish: claimed | In reality |
|---|---:|---:|---:|---:|---:|
| less than −20 s | 225 | −31.9 s | −32.2 ± 1.3 s | 2% | 1 ± 1% |
| −20 to −10 s | 120 | −14.7 s | −16.2 ± 1.6 s | 8% | 8 ± 3% |
| −10 to 0 s | 121 | −5.8 s | −5.2 ± 1.6 s | 30% | 29 ± 4% |
| 0 s or more | 57 | 6.4 s | −1.5 ± 3.7 s | 71% | 51 ± 7% |
| all | 523 | −17.5 s | −18.8 ± 0.9 s | 17% | 15 ± 2% |

So the price of one more stop is right. But where the simulation expected a gain, there was none. If estimates are wrong, that
is where it shows: in the cases that look the most promising. It can still be chance: in 2023, the 32 pairs of this kind
gained 9.1 ± 4.2 s, with 5.0 s expected. For all 741 pairs since 2023 in which less than 20 s were expected either way, the
real difference was 0.94 ± 0.11 times the expected one, and 0.9 ± 1.3 s worse for the additional stop.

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
| fewer than 15 of the 20 cases | 283 | 45% | 46 ± 4% |
| 15 to 18 | 123 | 82% | 80 ± 5% |
| 19 or 20 | 266 | 99% | 96 ± 2% |
| all | 672 | 73% | 72 ± 3% |

This is only about the wear. Whether the rest of the model is right, the tables above have to say.

And the tyres? For the 1,695 stops in these races, here are the best ones one lap before, and those that the team took. If a
safety car or VSC came out on the lap of the stop, the program knows that, as the team did:

| Stops | Number | As the planner's | As the simulation's | Where these two differ: planner | Simulation |
|---|---:|---:|---:|---:|---:|
| a safety car or VSC has just come out | 233 | 68.2% | 71.7% | 8 | 16 |
| one is out already | 27 | 74.1% | 74.1% | 0 | 0 |
| on a green track | 1435 | 73.2% | 72.4% | 56 | 45 |
| all | 1695 | 72.5% | 72.3% | 64 | 61 |

The two are about as good a guess. When a safety car has just come out, many cars come in at once and the traffic decides.
There the teams side rather with the simulation, but 16 against 8 can still be chance. Neither can come close to 100%: a team
also knows what its drivers say about the tyres.

### The honest footnotes

- The later seasons were scored six times: 1.138 before a review of the code, 1.136 after it, 1.134 with the new estimate of
  the wear, 1.119 with dirty air and with retirements by position, 1.122 with the sets of tyres, and 1.118 with the rules of
  single races. In between, bugs were fixed, the rule for passing was changed on the evidence of 2023, and the constants of
  the wear were chosen by how well they predict the wear in 2023 and 2024. No constant was chosen by the scores above, but
  some *forms* were chosen after looking at all seasons: that of the dirty air, that of the wear, that of the 20 cases and
  that of the used tyres. So the test is a little less strict for those.
- The sets of tyres do not make the forecasts of the final places any better, and one reason is not understood. Cars that start
  the race on used tyres finish 0.4 ± 0.1 places better than forecast, against those on new ones, and as much if each driver is
  only compared with their own races of the same season. As if used tyres were better, and not worse. The lap times say
  otherwise.
- In the simulated races, only the stop before counts for which sets are left. The plans are made for that: a compound comes
  twice in a row, or both of its sets are alike. But a stop that a safety car brings forward can bring a set for the second
  time, if there was another compound in between.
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
- Tyres lose the same time with every lap here. Real ones seem to lose a little more while they are young: a loss that
  grows with the age to the power of 0.8 describes the lap times of the 73 races slightly better, and the final places by
  0.003 ± 0.002. Both can be chance. If that curve were right, the advice of the straight line would lose 0.1 percentage
  points on average, and more than one point in 9 of 384 situations.
- Forecasts are for a race that stays dry and is not stopped. Rain and red flags are not in the model.
- Where the laps per set are limited, the plans keep to it, but not what a safety car makes of them. A stop that it brings
  forward leaves the later ones where they were, so the tyres in between can do more laps than they may. In Qatar 2025 and
  2026, that happens to at most 8% of the simulated cars. And in Qatar 2023, the laps out of the pits and back into them did
  not count. Here they do, so a used set comes off up to two laps too early.
- Not modelled: lapped cars, damage, team orders, time penalties, tyres that suddenly give up, and a car that has to wait
  because the other one of its team is still at the pit stop. 47 of 2,129 stops came less than 6 s after that car, all but 3
  under a VSC or a safety car, and took 2 s longer than others (median). Tyres do not wear under the VSC or behind the
  safety car.
