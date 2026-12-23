"""How good are the forecasts? Simulates real races from 25%, 50% and 75% of the distance on, with what was known then, and
compares the chances of every finishing position with what happened.

    python calibrate/validate.py                 the dry races of 2024 and later, which no constant was tuned on
    python calibrate/validate.py --years 2023 2023 --set DRIFT=1.0

Two baselines: every car keeps its position; and what happened in 2023 to cars that were in the same position at the
same stage. The score is the continuous ranked probability score in places: the mean error of a forecast that names
one position, and less for one that spreads its chances well.

The last table is about the decision itself. When two cars that run close together stop some laps apart, the gap
between them changes by what the earlier stop was worth: here is how much the model expected, and how much it was.
"""

import argparse
import concurrent.futures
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
        setattr(fit, name, value)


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


def _write(job):
    name, folder = job
    r = rd.load(name)
    past = history.History(history.load_summaries(), r.date)
    prior = past.lap_time_prior(r)
    lines = fit.header(r, past)
    for share in SHARES:
        lines += fit.after_lap(r, past, round(share * r.laps), prior)
    path = pathlib.Path(folder) / f"{name}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return outcomes(name)


def cases(years, constants=None, races=10000):
    """The outcomes together with the chances that the simulation gave to every finishing position."""
    names = names_of(years)
    with tempfile.TemporaryDirectory() as folder:
        with concurrent.futures.ProcessPoolExecutor(6, initializer=_override, initargs=(constants or {},)) as pool:
            rows = [row for part in pool.map(_write, [(n, folder) for n in names], chunksize=2) for row in part]
        paths = [str(pathlib.Path(folder) / f"{n}.txt") for n in names]
        out = subprocess.run([str(FORECAST), "--races", str(races), *paths], capture_output=True, text=True, check=True)
    chances = {}
    for line in out.stdout.splitlines():
        path, lap, code, *numbers = line.split(",")
        chances[pathlib.Path(path).stem, int(lap), code] = np.array(numbers, float)
    for row in rows:
        row["chances"] = chances[row["race"], row["lap"], row["code"]]
    return rows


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
            fit_before = fit_before or model.fit_laps(r, prior, x - 1)
            cost = [sum(fit_before.pace[c] + fit_before.tyre(r.compound[c, lap], r.age[c, lap])
                        for lap in range(x, end + 1)) for c in (a, b)]
            after = (r.time[b, end] - r.time[a, end]) / 1000
            pairs.append((y - x, cost[1] - cost[0], after - before))
    return pairs


def report_neighbours(names):
    with concurrent.futures.ProcessPoolExecutor(6) as pool:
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
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="constants of fit.py")
    args = parser.parse_args()
    constants = {name: eval(value) for name, value in (item.split("=", 1) for item in args.set)}  # noqa: S307
    report(cases(args.years, constants, args.races), [row for name in names_of((2023, 2023)) for row in outcomes(name)])
    report_neighbours(names_of(args.years))


if __name__ == "__main__":
    main()
