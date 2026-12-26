"""How good are the forecasts? Simulates real races from 25%, 50% and 75% of the distance on, with what was known then, and
compares the chances of every finishing position with what happened.

    python calibrate/validate.py                 the dry races of 2024 and later
    python calibrate/validate.py --years 2023 2023 --set DRIFT=1.0
    python calibrate/validate.py --advice        also the last two tables below: some minutes more
    python calibrate/validate.py --hindsight     also what the forecasts would gain if they knew more: some minutes more

Two baselines: every car keeps its position; and what happened in 2023 to cars that were in the same position at the
same stage. The score is the continuous ranked probability score in places: the mean error of a forecast that names
one position, and less for one that spreads its chances well.

The other tables are about the decision itself. When two cars that run close together stop some laps apart, the gap
between them changes by what the earlier stop was worth: here is how much the model expected, and how much it was. The same
for a car that stopped once more until the finish than one close to it, as the simulation expects it if every car does what
it did. All of that depends on how fast the tyres will wear: how far off was that, and how far off did the model say that it
might be?

With --advice: which tyres would the advice have been for, on the lap of each real stop, and which did the team take? And
the advice comes with the number of cases of the tyre wear in which it holds: did it hold as often for the real wear?

Before that, a smaller question: where does a car come out after its stop? The usual answer, as on television, is to add
the usual loss to the gaps of now.

How much better could the forecasts be? --hindsight repeats them with some of the unknowns as they turned out to be.
"""

import argparse
import concurrent.futures
import dataclasses
import os
import pathlib
import subprocess
import tempfile

import fit  # first: it limits the threads of numpy

import numpy as np

import history
import model
import race_data as rd

SHARES = (0.25, 0.50, 0.75)
UNKNOWNS = ("who retires", "the paces", "the stops", "the tyres")
ROOT = pathlib.Path(__file__).resolve().parent.parent
FORECAST = ROOT / "build" / ("f1_forecast.exe" if os.name == "nt" else "f1_forecast")


def finishing_order(r):
    """Position of each car from 0, as they crossed the line: by laps completed, then by time. Time penalties, which
    the stewards add later, do not count."""
    last = np.array([r.time[c, r.completed[c]] for c in range(len(r.codes))])
    order = np.lexsort((last, r.retired, -r.completed))
    place = np.empty(len(order), int)
    place[order] = np.arange(len(order))
    return place


def _override(constants):
    for name, value in constants.items():
        setattr(next(m for m in (fit, model, history) if hasattr(m, name)), name, value)
    if constants:  # the summaries of the earlier races may depend on them, and those for daily use should stay
        history.SUMMARIES = history.SUMMARIES.with_name("summaries_set.json")


def workers(constants):
    return concurrent.futures.ProcessPoolExecutor(6, initializer=_override, initargs=(constants,))


def names_of(years):
    return [s["name"] for s in history.load_summaries() if s["dry"] and years[0] <= s["year"] <= years[1]]


def outcomes(name):
    """One dict per car still running at each stage: race, share, lap, code, its position now and at the finish."""
    r = rd.load(name)
    finish = finishing_order(r)
    rows = []
    for share in SHARES:
        lap = round(share * r.laps)
        rows += [dict(race=name, share=share, lap=lap, code=r.codes[c], field=len(r.codes), now=now, finish=int(finish[c]))
                 for now, c in enumerate(r.order(lap))]
    return rows


def real_wear(r, prior, sd, since=0):
    """The fit to the laps after `since` that expects next to nothing of the wear, and only compares cars that were on
    the same lap."""
    return model.fit_laps(r, dataclasses.replace(prior, wear_cov=sd**2 * np.eye(3), field_step=1.0), since=since)


def with_hindsight(r, past, lap, prior, known):
    """The part of the race file about this lap, but with the UNKNOWNS in `known` as they turned out to be."""
    ahead, exactly = model.fit_laps(r, prior, lap).ahead, 1e-4
    expected = dataclasses.replace(prior, field_step=1.0, pace=ahead.pace, pace_sd=np.full(len(r.codes), exactly),
                                   wear=ahead.wear, wear_cov=exactly**2 * np.eye(3),
                                   offset=ahead.offset, offset_sd=np.full(3, exactly))
    if "the paces" in known:
        expected.pace_sd = np.hypot(ahead.pace_se, fit.DRIFT * ahead.sigma)
    if "the tyres" in known:
        expected.wear_cov, expected.offset_sd = ahead.wear_cov, np.maximum(ahead.offset_se, exactly)
    rest = model.fit_laps(r, expected, since=lap)
    offset = rest.offset - rest.offset.min()

    lines = []
    for line in fit.after_lap(r, past, lap, prior):
        item, *values = line.split() or [""]
        if item == "tyre" and "the tyres" in known:
            c = fit.NAMES.index(values[0])
            values[1:3] = fit._ms(offset[c]), np.clip(fit._ms(rest.wear[c]), 1, 255)
        running = item == "car" and values[1] != "out"
        if running:
            c = r.codes.index(values[0])
            if "the paces" in known:
                values[5:7] = fit._ms(rest.pace[c]), fit._ms(rest.pace_se[c])
            if "who retires" in known:  # though not when: at once
                values[7] = int(r.retired[c])
        lines.append(" ".join([item, *map(str, values)]))
        if item == "lap" and "who retires" in known:
            lines.append("per_retirement 0 0")  # no safety car for that
        if item == "lap" and "the stops" in known:
            lines += ["plan_shift 0:1", "cover 0 0"]  # on these laps, and no others
        if running and "the stops" in known:
            stops = [(x, r.compound[c, x + 1]) for x in np.flatnonzero(r.pits[c]) if lap < x < r.completed[c]]
            if len(stops) <= 3 and all(tyre <= rd.HARD for _, tyre in stops):
                lines.append(" ".join([f"stops {values[0]}", *(f"{x} {fit.NAMES[tyre]}" for x, tyre in stops)]))
    return lines


def _write(job):
    name, folder, known = job
    r = rd.load(name)
    past = history.History(history.load_summaries(), r.date)
    prior = past.lap_time_prior(r)
    lines = fit.header(r, past)
    for share in SHARES:
        lap = round(share * r.laps)
        lines += with_hindsight(r, past, lap, prior, known) if known else fit.after_lap(r, past, lap, prior)
    # As one more case, the wear that the whole race showed. If hardly anyone used a compound, that stays near the prior.
    real = dict(zip(fit.NAMES, real_wear(r, prior, 0.06).wear))
    for k, line in enumerate(lines):
        if line.startswith("wear_cases "):
            lines[k] += f" {round(1000 * np.clip(real[line.split()[1]], 0.001, 0.255))}"
    path = pathlib.Path(folder) / f"{name}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return outcomes(name)


def _write_stops(job):
    """A race file with the state one lap before every real stop. But if a safety car or VSC came out just then, the team knew
    it. Returns the phase on the lap of the stop, and whether that was new, by the lap of the state."""
    name, folder = job
    r = rd.load(name)
    past = history.History(history.load_summaries(), r.date)
    prior = past.lap_time_prior(r)
    lines, phases = fit.header(r, past), {}
    for stop in map(int, np.flatnonzero(r.pits.any(axis=0))):
        if not 2 <= stop < r.laps:
            continue
        before, phase = r.leader_phase[[stop - 1, stop]]
        state = fit.after_lap(r, past, stop - 1, prior)
        if phase != before:
            state = [f"phase {fit.PHASES[phase]} 0" if line.startswith("phase ") else line for line in state]
        lines += state
        phases[stop - 1] = phase, phase != before
    (pathlib.Path(folder) / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return phases


def report_tyres(names, constants):
    with tempfile.TemporaryDirectory() as folder:
        with workers(constants) as pool:
            phases = dict(zip(names, pool.map(_write_stops, [(n, folder) for n in names], chunksize=2)))
        paths = [str(pathlib.Path(folder) / f"{n}.txt") for n in names]
        out = subprocess.run([str(FORECAST), "--tyres", *paths], capture_output=True, text=True, check=True)
    stops = []
    for line in out.stdout.splitlines():
        path, lap, _, *tyres = line.split(",")
        stops.append((*phases[pathlib.Path(path).stem][int(lap)], *tyres))
    phase, new, real, alone, best = (np.array(v) for v in zip(*stops))
    neutral = np.isin(phase, (rd.SC, rd.VSC))
    print(f"\nThe tyres that the teams took at {len(stops)} stops: how often were they those of the fastest plan for a car alone on "
          "the track, and how often the best ones in the simulation? And where these two differ, which were right?\n"
          "   stops                              number   alone   simulation   they differ   alone   simulation")
    for label, k in (("a safety car or VSC has just come out", neutral & new), ("one is out already", neutral & ~new),
                     ("on a green track", ~neutral), ("all", phase == phase)):
        d = k & (alone != best)
        print(f"   {label:36} {k.sum():4} {(alone == real)[k].mean():7.1%} {(best == real)[k].mean():12.1%} {d.sum():13} "
              f"{(alone == real)[d].sum():7} {(best == real)[d].sum():12}")


def cases(years, constants, races, advice=False, known=()):
    """The outcomes together with the chances that the simulation gave to every finishing position, with hindsight of what
    is `known`. One dict per stop in the 10 laps after each stage: where the car came out, and what was expected. And if
    asked for, one tuple per piece of advice: (race, in which share of the cases it holds, whether it does for the real
    wear)."""
    names = names_of(years)
    with tempfile.TemporaryDirectory() as folder:
        with workers(constants) as pool:
            rows = [row for part in pool.map(_write, [(n, folder, known) for n in names], chunksize=2) for row in part]
        paths = [str(pathlib.Path(folder) / f"{n}.txt") for n in names]

        def forecast(*options):
            out = subprocess.run([str(FORECAST), *options, *paths], capture_output=True, text=True, check=True)
            return [line.split(",") for line in out.stdout.splitlines()]

        chances = {(pathlib.Path(path).stem, int(lap), code): np.array(numbers, float)
                   for path, lap, code, *numbers in forecast("--races", str(races))}
        claims = [(path, np.mean([int(v) for v in held]), int(real)) for path, _, _, _, *held, real
                  in (forecast("--advice", "--races", "16384") if advice else [])]
        stops = [dict(race=pathlib.Path(path).stem, laps=int(stop) - int(lap), stop=int(stop), code=code, by_gaps=int(by_gaps),
                      ahead=ahead, share=float(share), chances=np.array(numbers, float))
                 for path, lap, code, stop, by_gaps, ahead, share, *numbers in ([] if known else forecast("--rejoin"))]
    for row in rows:
        row["chances"] = chances[row["race"], row["lap"], row["code"]]
    return rows, claims, came_out(stops)


def came_out(stops):
    """The stops of which the car did come out, with its place from 0 one lap later and the next car ahead, and whether a
    safety car or VSC had come out since the forecast."""
    loaded = {name: rd.load(name) for name in {x["race"] for x in stops}}
    for x in stops:
        r = loaded[x["race"]]
        order = [r.codes[c] for c in r.order(x["stop"] + 1)]
        x["place"] = order.index(x["code"]) if x["code"] in order else None
        x["really_ahead"] = order[x["place"] - 1] if x["place"] else "nobody"
        then, now = r.phase[r.codes.index(x["code"]), [x["stop"], x["stop"] - x["laps"]]]
        x["surprise"] = then != rd.GREEN and now == rd.GREEN
    return [x for x in stops if x["place"] is not None]


def crps(chances, finish):
    return float(((np.cumsum(chances) - (np.arange(len(chances)) >= finish)) ** 2).sum())


def usual_outcome(train, now, field):
    """Chances of each finishing position for a car in this position, from the (position then, position at the finish)
    of earlier cars at the same stage. The nearer their position was, the more they count."""
    then, finish = train
    weight = np.exp(-0.5 * (then - now) ** 2.0)
    chances = np.bincount(np.clip(now + finish - then, 0, field - 1), weight, field) + 0.02 / field
    return chances / chances.sum()


def neighbours(name):
    """Pairs of cars within 5 s of which one stopped 1 to 8 laps before the other, with nothing else going on:
    [(laps apart, expected gain in s of the one that stopped first, actual gain)]. The expectation comes from the fit to
    the laps before the first of the stops."""
    r = rd.load(name)
    past = history.History(history.load_summaries(), r.date)
    prior = past.lap_time_prior(r)
    pairs = []
    stops = [(int(lap), int(c)) for c, lap in zip(*np.nonzero(r.pits)) if lap >= 6]
    for x, a in stops:
        fit_before = None
        for y, b in stops:
            end = y + 1  # both are back on track
            if a == b or not 1 <= y - x <= 8 or end > r.laps or np.isnan(r.time[[a, b], end]).any():
                continue
            if (r.lane[a, x + 1:end + 1].any() or r.lane[b, x - 1:y].any() or r.lane[b, end]
                    or (r.phase[[a, b], x - 2:end + 1] != rd.GREEN).any()
                    or (r.compound[[a, b], x:end + 1] > rd.HARD).any()):
                continue
            before = (r.time[b, x - 1] - r.time[a, x - 1]) / 1000
            if abs(before) > 5:
                continue
            fit_before = fit_before or model.fit_laps(r, prior, x - 1).ahead
            cost = [sum(fit_before.pace[c] + fit_before.tyre(r.compound[c, lap], r.age[c, lap])
                        for lap in range(x, end + 1)) for c in (a, b)]
            after = (r.time[b, end] - r.time[a, end]) / 1000
            pairs.append((y - x, cost[1] - cost[0], after - before))
    return pairs


def report_neighbours(names, constants):
    with workers(constants) as pool:
        pairs = np.array([pair for part in pool.map(neighbours, names, chunksize=2) for pair in part])
    # A slow stop says nothing about when to stop.
    normal = np.abs(pairs[:, 2] - pairs[:, 1]) < 8
    print(f"\nWhat it is worth to stop before a neighbour, in s (medians), without {(~normal).sum()} of {len(pairs)} pairs in "
          "which a car lost more than 8 s\n   laps earlier   pairs   expected   happened")
    pairs = pairs[normal]
    for first, last in ((1, 1), (2, 2), (3, 4), (5, 8)):
        k = pairs[(pairs[:, 0] >= first) & (pairs[:, 0] <= last)]
        se = 1.25 * k[:, 2].std() / np.sqrt(len(k))
        label = str(first) if first == last else f"{first} to {last}"
        print(f"   {label:>12} {len(k):7} {np.median(k[:, 1]):10.2f} {np.median(k[:, 2]):10.2f} +- {se:.2f}")


def _write_pairs(job):
    """Pairs of cars within 8 s of which one, a, stopped once more until the finish than the other, b, on a track that stayed
    green. Writes a race file with the state one lap before that stop, in which every car stops as it did, and nothing else
    happens. Returns [(race, lap, a, b, by how much a was behind b then, and at the finish)], in s."""
    name, folder = job
    r = rd.load(name)
    past = history.History(history.load_summaries(), r.date)
    prior = past.lap_time_prior(r)
    lines, pairs = fit.header(r, past), []
    for stop in map(int, np.flatnonzero(r.pits.any(axis=0))):
        lap = stop - 1
        if lap < 5 or (r.leader_phase[lap:] != rd.GREEN).any():
            continue
        state = with_hindsight(r, past, lap, prior, ("the stops",)) + ["spans 0 0 0"]
        stops = {code: len(tyres) // 2 for item, code, *tyres in (line.split() for line in state if line.startswith("stops "))}
        number = np.array([stops.get(code, -9) if not out else -9 for code, out in zip(r.codes, r.retired)])
        before = len(pairs)
        for a in np.flatnonzero(r.pits[:, stop] & (number > 0)):
            end = np.minimum(r.completed, r.completed[a])  # the last lap of both
            behind = (r.time[a, lap] - r.time[:, lap]) / 1000
            others = np.flatnonzero((number == number[a] - 1) & (np.abs(behind) <= 8) & (end >= r.laps - 1))
            if len(others):
                b = min(others, key=lambda c: abs(behind[c]))
                pairs.append((name, lap, r.codes[a], r.codes[b], behind[b], (r.time[a, end[b]] - r.time[b, end[b]]) / 1000))
        if len(pairs) > before:
            lines += state
    if pairs:
        (pathlib.Path(folder) / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return pairs


def report_once_more(names, constants):
    with tempfile.TemporaryDirectory() as folder:
        with workers(constants) as pool:
            pairs = [pair for part in pool.map(_write_pairs, [(n, folder) for n in names], chunksize=2) for pair in part]
        paths = [str(pathlib.Path(folder) / f"{name}.txt") for name in dict.fromkeys(pair[0] for pair in pairs)]
        out = subprocess.run([str(FORECAST), "--times", "--races", "200", *paths], capture_output=True, text=True, check=True)
    times = {}
    for line in out.stdout.splitlines():
        path, lap, code, *finish = line.split(",")
        times[pathlib.Path(path).stem, int(lap), code] = np.array(finish, float) / 1000
    rows = []
    for name, lap, a, b, behind, at_the_end in pairs:
        simulated = times[name, lap, a] - times[name, lap, b]
        rows.append((behind - simulated.mean(), behind - at_the_end, (simulated < 0).mean(), at_the_end < 0))
    expected, happened, claimed, ahead = np.array(rows, float).T
    print("\nWhat it is worth to stop once more until the finish than a car within 8 s, in s (medians)\n"
          "   expected        pairs   expected   happened            ahead at the finish: claimed   happened")
    for label, part in (("less than -20", expected < -20), ("-20 to -10", (expected >= -20) & (expected < -10)),
                        ("-10 to 0", (expected >= -10) & (expected < 0)), ("0 or more", expected >= 0), ("all", expected > -999)):
        n, off = part.sum(), happened[part] - expected[part]
        p = ahead[part].mean()
        print(f"   {label:13} {n:7} {np.median(expected[part]):10.1f} {np.median(happened[part]):10.1f} +- {1.25 * off.std() / np.sqrt(n):.1f} "
              f"{claimed[part].mean():27.1%} {p:10.1%} +- {np.sqrt(max(p * (1 - p), 0.25 / n) / n):.1%}")


def wear_errors(name):
    """One tuple per stage, from before the race on: (share of the distance, how much more the tyres wore from there on
    than expected, the sd that the model gave to that, the standard error of what they did), relative to the expected
    wear."""
    r = rd.load(name)
    prior = history.History(history.load_summaries(), r.date).lap_time_prior(r)
    rows = []
    for share in (0.0, *SHARES):
        lap = round(share * r.laps)
        ahead, real = model.fit_laps(r, prior, lap).ahead, real_wear(r, prior, 0.3, lap)
        known = np.linalg.inv(real.wear_cov)
        weight = ahead.wear @ known / (ahead.wear @ known @ ahead.wear)  # each compound by how much we learn about it
        sd, noise = (np.sqrt(weight @ cov @ weight) for cov in (ahead.wear_cov, real.wear_cov))
        rows.append((share, weight @ real.wear - 1, sd, noise))
    return rows


def report_rejoin(stops):
    print(f"\nWhere cars came out: their place one lap after {len(stops)} stops. The error in places: with the gaps at the time "
          "of the forecast and the usual loss, and of the simulation's middle place. How often the real place was among those that "
          "it names, without the best and the worst tenth of the races. And the car that it has most often ahead\n"
          "   stops                                   number   by the gaps   simulation    CRPS   among them   claimed   "
          "car ahead   claimed")
    for label, part in (*((f"{first} to {last} laps after the forecast", [x for x in stops if first <= x["laps"] <= last])
                          for first, last in ((1, 3), (4, 6), (7, 10))), ("all", stops),
                        ("a safety car or VSC has come out since", [x for x in stops if x["surprise"]]),
                        ("the others", [x for x in stops if not x["surprise"]])):
        place = np.array([x["place"] for x in part])
        before = [np.concatenate([[0], np.cumsum(x["chances"])]) for x in part]  # each place, from 0
        middle, first, last = (np.array([np.flatnonzero(v[:-1] < share).max() for v in before]) for share in (0.5, 0.1 + 1e-9, 0.9))
        claimed = np.mean([v[b + 1] - v[a] for v, a, b in zip(before, first, last)])
        print(f"   {label:38} {len(part):7} {np.abs([x['by_gaps'] - x['place'] for x in part]).mean():13.2f} "
              f"{np.abs(middle - place).mean():12.2f} {np.mean([crps(x['chances'], x['place']) for x in part]):7.2f} "
              f"{((first <= place) & (place <= last)).mean():12.0%} {claimed:9.0%} "
              f"{np.mean([x['ahead'] == x['really_ahead'] for x in part]):11.0%} {np.mean([x['share'] for x in part]):9.0%}")


def report_wear(names, constants):
    with workers(constants) as pool:
        rows = np.array([row for part in pool.map(wear_errors, names, chunksize=2) for row in part])
    print("\nThe wear in the rest of the race against the expected one. If the claimed uncertainty is right, 64% are "
          "within one sd of it, and 90% within two\n   known until   races   mean error   typical error   claimed   "
          "within 1 sd   within 2 sd")
    for share in (0.0, *SHARES):
        _, error, sd, noise = rows[(rows[:, 0] == share) & (rows[:, 3] < 0.3)].T
        z = np.abs(error) / np.hypot(sd, noise)
        print(f"   {share:11.0%} {len(z):7} {error.mean():+12.1%} {np.sqrt((error**2 - noise**2).mean()):15.1%} "
              f"{np.sqrt((sd**2).mean()):9.1%} {(z < 1).mean():13.0%} {(z < 2).mean():13.0%}")


def report_claims(claims):
    print("\nThe advice for the cars in places 1, 3, 6 and 10: does it hold as often as it claims?"
          "\n   holds in             advice   of the cases   for the real wear")
    races, held, real = (np.array(v) for v in zip(*claims))
    for label, k in (("less than 75%", held < 0.75), ("75 to 90%", (held >= 0.75) & (held <= 0.9)),
                     ("more than 90%", held > 0.9), ("all", held >= 0)):
        if k.any():
            p = real[k].mean()
            by_race = [(real[k & (races == n)] - p).sum() for n in np.unique(races[k])]  # one race has the same tyres
            print(f"   {label:18} {k.sum():8} {held[k].mean():14.0%} {p:14.0%} +- {np.linalg.norm(by_race) / k.sum():.0%}")


def report_hindsight(rows, years, constants, races):
    print("\nIf the forecasts had known how these turned out:                error in places   less by")
    plain = np.array([crps(x["chances"], x["finish"]) for x in rows])
    for known in (*((thing,) for thing in UNKNOWNS), UNKNOWNS[1:], UNKNOWNS):
        better = np.array([crps(x["chances"], x["finish"]) for x in cases(years, constants, races, known=known)[0]])
        by_race = [(plain - better)[[x["race"] == n for x in rows]].mean() for n in sorted({x["race"] for x in rows})]
        print(f"   {', '.join(known):57} {better.mean():15.3f}   {(plain - better).mean():.3f} +- "
              f"{np.std(by_race, ddof=1) / np.sqrt(len(by_race)):.3f}", flush=True)


def report(rows, train):
    earlier = {share: np.array([(t["now"], t["finish"]) for t in train if t["share"] == share]).T for share in SHARES}
    print(f"{len({x['race'] for x in rows})} races, {len(rows)} forecasts")
    print("\nerror in places (CRPS)            positions stay   as usual in 2023   simulation   races won against the latter")
    for share in (*SHARES, None):
        part = [x for x in rows if share in (None, x["share"])]
        simulated = np.array([crps(x["chances"], x["finish"]) for x in part])
        stay = np.array([abs(x["finish"] - x["now"]) for x in part], float)
        usual = np.array([crps(usual_outcome(earlier[x["share"]], x["now"], x["field"]), x["finish"]) for x in part])
        races = sorted({x["race"] for x in part})
        gain = np.array([np.mean((usual - simulated)[[x["race"] == n for x in part]]) for n in races])
        label = f"from {share:.0%} of the distance" if share else "all"
        print(f"{label:33} {stay.mean():10.3f} {usual.mean():18.3f} {simulated.mean():14.3f}      "
              f"{(gain > 0).sum()} of {len(races)}, by {gain.mean():.3f} +- {gain.std(ddof=1) / np.sqrt(len(gain)):.3f}")

    def table(title, events):
        chance, happened = np.array(events, float).T
        print(f"\n{title}\n   chance given      forecasts   mean chance   happened")
        for a, b in zip((0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95), (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 1.01)):
            k = (chance >= a) & (chance < b)
            if k.any():
                p, n = happened[k].mean(), k.sum()
                print(f"   {a:4.0%} to {min(b, 1):4.0%} {n:14} {chance[k].mean():12.1%} {p:11.1%} +- {np.sqrt(max(p * (1 - p), 0.25 / n) / n):.1%}")
        print(f"   Brier score {np.mean((chance - happened) ** 2):.4f}, of the base rate {happened.mean() * (1 - happened.mean()):.4f}")

    table("Win", [(x["chances"][0], x["finish"] == 0) for x in rows])
    table("Podium", [(x["chances"][:3].sum(), x["finish"] < 3) for x in rows])
    table("Points (top 10)", [(x["chances"][:10].sum(), x["finish"] < 10) for x in rows])
    level = np.array([x["chances"][:x["finish"]].sum() + 0.5 * x["chances"][x["finish"]] for x in rows])
    print("\nWhere the result falls in the forecast distribution, tenths (all 10% if the spread is right):")
    print("   " + " ".join(f"{v:.1%}" for v in np.histogram(level, np.linspace(0, 1, 11))[0] / len(level)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", nargs=2, type=int, default=(2024, 2100))
    parser.add_argument("--races", type=int, default=10000, help="simulated races per forecast")
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE",
                        help="other values for constants of fit.py, model.py or history.py")
    parser.add_argument("--advice", action="store_true", help="also compare the advice with the teams' and with its claims, best with a GPU")
    parser.add_argument("--hindsight", action="store_true", help="also repeat the forecasts, knowing how the unknowns turned out")
    args = parser.parse_args()
    constants = {name: eval(value) for name, value in (item.split("=", 1) for item in args.set)}  # noqa: S307
    _override(constants)
    rows, claims, stops = cases(args.years, constants, args.races, args.advice)
    report(rows, [row for name in names_of((2023, 2023)) for row in outcomes(name)])
    report_rejoin(stops)
    report_neighbours(names_of(args.years), constants)
    report_once_more(names_of(args.years), constants)
    report_wear(names_of(args.years), constants)
    if claims:
        report_tyres(names_of(args.years), constants)
        report_claims(claims)
    if args.hindsight:
        report_hindsight(rows, args.years, constants, args.races)


if __name__ == "__main__":
    main()
