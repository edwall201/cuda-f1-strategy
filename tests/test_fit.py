"""Tests of the calibration: fits simulated races, whose parameters are known, and checks that a fit does not look ahead.

    python tests/test_fit.py build/f1_forecast

The simulator plays a race with parameters made up here, this script turns it into timing data like that of a real race,
and calibrate/ has to find the parameters again.
"""

import contextlib
import copy
import dataclasses
import datetime
import io
import json
import pathlib
import re
import subprocess
import sys
import tempfile
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "calibrate"))

import fit  # noqa: E402  first: it limits the threads of numpy

import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

import fetch  # noqa: E402
import history  # noqa: E402
import model  # noqa: E402
import race_data as rd  # noqa: E402
import validate  # noqa: E402

CARS, LAPS = 20, 60
SIGMA = 0.32  # s
OFFSET, WEAR = np.array([-0.40, 0.0, 0.30]), np.array([0.110, 0.070, 0.040])  # s: soft, medium, hard
PIT_LOSS = 21.0
BASE, TREND = 88.0, -0.055  # s, s per lap: the simulator has no use for them, but a stopwatch sees them

failures = 0


def expect(ok, text):
    global failures
    failures += not ok
    print(f"  [{'PASS' if ok else 'FAIL'}] {text}")


def make_race(simulator, folder, number, spacing, certain=model.PASS_CERTAIN):
    """A race that starts with this many seconds between the cars, in which it takes a lap that is up to `certain` seconds
    faster to pass: as race_data.load() would return it, and the true pace of the cars."""
    rng = np.random.default_rng(number)
    pace = np.round(np.sort(rng.normal(0.0, 0.35, CARS) + np.linspace(0.0, 0.9, CARS)) - 0.2, 3)
    compounds = [fit.NAMES[k] for k in rng.integers(0, 3, CARS)]
    levels = np.linspace(0, 1, 41)
    noise = SIGMA * norm.ppf(np.clip(levels, 0.002, 0.998))
    lines = ["race made_up", "date 2024-01-01", f"laps {LAPS}",
             "lap_noise " + " ".join(f"{p:.3f}:{1000 * v:.0f}" for p, v in zip(levels, noise)),
             f"pass 0:0 1:{1000 * certain:.0f}",
             "plan_shift 0:1", "sc_laps 4:1", "vsc_laps 2:1", "pit_delay 0:0 0.9:0 1:9000",
             f"pit_loss {1000 * PIT_LOSS:.0f} 12000 14000", f"follow_gap {1000 * model.FOLLOW_GAP:.0f} 700 450",
             "sc_catch 17000", "stop_cost 21000", "lap 1", "phase green 0"]
    lines += [f"tyre {name} {1000 * (o - OFFSET.min()):.0f} {1000 * w:.0f} 60" for name, o, w in zip(fit.NAMES, OFFSET, WEAR)]
    gaps = 1000 * spacing * np.arange(CARS)
    lines += [f"car C{c:02} {gaps[c]:.0f} {compounds[c]} 1 1 {1000 * pace[c]:.0f} 0" for c in range(CARS)]
    for c in range(CARS):
        first, second = rng.integers(12, 24), rng.integers(34, 46)
        a, b = rng.permutation([k for k in fit.NAMES if k != compounds[c]])
        lines.append(f"stops C{c:02} {first} {a} {second} {b}")
    path = pathlib.Path(folder) / f"made_up_{number}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = subprocess.run([simulator, "--replay", str(number), str(path)], capture_output=True, text=True, check=True).stdout

    shape = (CARS, LAPS + 1)
    time, age = np.full(shape, np.nan), np.full(shape, -1)
    compound, pits = np.full(shape, rd.UNKNOWN), np.zeros(shape, dtype=bool)
    clock = np.cumsum(np.concatenate([[0.0, BASE + 6.0], BASE + TREND * (np.arange(2, LAPS + 1) - LAPS / 2)])) * 1000
    time[:, 0], time[:, 1] = 0.0, clock[1] + gaps
    compound[:, 1], age[:, 1] = [fit.NAMES.index(k) for k in compounds], 0
    for line in out.splitlines():
        lap, _, code, ms, name, stopped = line.split(",")
        c, lap = int(code[1:]), int(lap)
        time[c, lap] = clock[lap] + int(ms)
        compound[c, lap], pits[c, lap] = fit.NAMES.index(name), stopped == "1"
        age[c, lap] = 0 if pits[c, lap - 1] else age[c, lap - 1] + 1
    left = []
    for c in range(CARS):  # in practice each car has used a set of softs and one of mediums
        before = [dict(session_key=1, compound=name, tyre_age_at_start=0, lap_start=1, lap_end=n)
                  for name, n in (("SOFT", 3), ("MEDIUM", 10 + c))]
        left.append(rd.sets_left(rd.sets_before(before, (4, 2, 1), {}), compound[c], age[c], pits[c]))
    return rd.Race(
        name=f"made_up_{number}", title="Made up", date=f"2024-01-{number + 1:02}", circuit="Nowhere", year=2024, laps=LAPS,
        codes=[f"C{c:02}" for c in range(CARS)], teams=[f"T{c // 2}" for c in range(CARS)], grid=np.arange(1, CARS + 1),
        finish=np.argsort(np.argsort(time[:, LAPS])) + 1, completed=np.full(CARS, LAPS), retired=np.zeros(CARS, bool),
        official_ms=time[:, LAPS], time=time, compound=compound, age=age, lane=pits.copy(), pits=pits, left=np.array(left),
        phase=np.zeros(shape, int), leader_phase=np.zeros(LAPS + 1, int), neutral=[], practice=[]), pace


def without_future(r, lap):
    """The race as it was known at the end of the lap: everything later is erased."""
    q = copy.deepcopy(r)
    in_lane = r.pits[:, lap]  # its new tyres can be seen
    q.time[:, lap + 1:] = np.nan
    q.compound[:, lap + 2:], q.age[:, lap + 2:] = rd.UNKNOWN, -1
    q.compound[~in_lane, lap + 1], q.age[~in_lane, lap + 1] = rd.UNKNOWN, -1
    q.lane[:, lap + 1:] = q.pits[:, lap + 1:] = False
    q.left[:, lap + 1:] = rd.NO_SET
    q.phase[:, lap + 1:] = q.leader_phase[lap + 1:] = rd.GREEN
    q.retired, q.completed = r.retired & (r.completed < lap), np.minimum(r.completed, lap)
    q.finish, q.official_ms, q.neutral = np.zeros_like(r.finish), np.zeros_like(r.official_ms), []
    return q


def test_tyres():
    print("Which tyres on which lap, in cases like those in the data")

    def run(flags, stints, entries=()):
        lane = np.zeros(61, bool)
        lane[list(flags)] = True
        table = [dict(lap_start=a, lap_end=0, compound=c, tyre_age_at_start=age) for a, c, age in stints]
        compound, age, pits = rd.tyres(table, lane, entries, 60)
        return np.flatnonzero(lane).tolist(), np.flatnonzero(pits).tolist(), compound, age

    _, pits, compound, age = run([12], [(1, "MEDIUM", 0), (12, "HARD", 0)])
    expect(pits == [12] and compound[12] == rd.MEDIUM and compound[13] == rd.HARD and age[13] == 0, "a stint that is a lap off")
    _, pits, compound, age = run([26], [(1, "MEDIUM", 0), (33, "HARD", 0)])
    expect(pits == [26] and compound[27] == rd.HARD and age[60] == 33, "or many")
    lane, pits, compound, _ = run([], [(1, "MEDIUM", 0), (24, "HARD", 0)], [22])
    expect(lane == pits == [22] and compound[23] == rd.HARD, "a stop that only the pit table has")
    lane, pits, _, _ = run([25], [(1, "MEDIUM", 0), (25, "HARD", 0)], [18])
    expect(lane == pits == [25], "a wrong entry in the pit table")
    lane, pits, _, age = run([35, 36, 37], [(1, "MEDIUM", 0), (36, "HARD", 0), (37, "HARD", 1), (38, "HARD", 2)])
    expect(lane == [35, 36, 37] and pits == [35] and age[60] == 24, "a stop, and then two laps behind the safety car through the pit lane")
    lane, pits, compound, _ = run([43, 52, 58], [(1, "HARD", 0), (43, "MEDIUM", 0), (58, "HARD", 0)])
    expect(lane == [43, 52, 58] and pits == [43, 58] and compound[58] == rd.MEDIUM, "a penalty between two stops")
    _, pits, _, age = run([17], [(1, "MEDIUM", 0), (18, "HARD", 0), (19, "HARD", 0)])
    expect(pits == [17] and age[19] == 1, "a stint that the table has split in two")
    _, pits, compound, age = run([30], [(1, "SOFT", 3), (31, "SOFT", 0)])
    expect(pits == [30] and age[30] == 32 and age[31] == 0, "new tyres of the same compound")


def test_sets(races):
    print("Which sets of tyres are left")

    def stints(session, *rows):
        return [dict(session_key=session, compound=c, tyre_age_at_start=age, lap_start=5, lap_end=4 + n) for c, age, n in rows]

    rows = ("SOFT", 0, 4), ("MEDIUM", 0, 15), ("SOFT", 0, 3), ("SOFT", 4, 2), ("HARD", 0, 9)
    before = rd.sets_before(stints(1, *rows), (3, 2, 2), {})
    expect(before == [[0, 3, 6], [0, 15], [0, 9]], f"used before the race, one of them twice: {before}")
    rows = ("SOFT", 5, 2), ("SOFT", 0, 1), ("SOFT", 0, 1), ("INTERMEDIATE", 0, 9), ("HARD", None, 7)
    before = rd.sets_before(stints(1, *rows), (2, 1, 1), {})
    expect(before == [[7, 1, 1], [0], [0]],
           f"a set with a lap that is missing, more sets than there are, tyres for the wet: {before}")

    first = stints(1, ("SOFT", 0, 5), ("MEDIUM", 0, 8), ("HARD", 0, 12))
    before = rd.sets_before(first, (3, 3, 2), {1: 2})
    expect(before == [[0, 0], [0, 0, 8], [0]], f"after practice the sets with the most laps go back, rather softs: {before}")
    second = stints(2, ("HARD", 0, 20), ("MEDIUM", 8, 3), ("SOFT", 0, 2))
    before = rd.sets_before(first + second, (3, 3, 2), {1: 2, 2: 2})
    expect(before == [[0], [0, 0], [20]], f"but not the last set of hards: {before}")
    before = rd.sets_before(first + second, (5, 3, 2), {1: 2})
    expect(before == [[0, 0, 0, 2], [0, 0], [20]], f"and before the race all but seven: {before}")
    before = rd.sets_before(first, (1, 5, 3), {1: 5})
    expect(before == [[], [0] * 4, [0, 0]], f"the last softs as well, but no new sets: {before}")

    def left(before, *rows):  # the stints of the race: compound, laps before it, laps in it
        compound, age, pits = [rd.UNKNOWN], [-1], [False]
        for k, done, n in rows:
            pits[-1] = len(pits) > 1
            compound, age, pits = compound + [k] * n, age + list(range(done, done + n)), pits + [False] * n
        return rd.sets_left(before, np.array(compound), np.array(age), np.array(pits)).tolist()

    none = rd.NO_SET
    after = left([[0, 3, 3, 6], [0, 15], [0]], (rd.SOFT, 3, 10), (rd.HARD, 0, 10), (rd.SOFT, 0, 10))
    expect(after[0] == after[9] == [[0, 3], [0, 15], [0, none]], f"after the start, without the tyres on the car: {after[0]}")
    expect(after[10] == after[19] == [[0, 3], [0, 15], [none, none]], f"after a stop, from the lap on which it is: {after[10]}")
    expect(after[20] == after[30] == [[3, 6], [0, 15], [none, none]], f"and after the next one: {after[20]}")
    after = left([[0, 4, 9], [0], [2]], (rd.SOFT, 5, 10), (rd.HARD, 0, 10), (rd.WET, 0, 10))
    expect(after[0][0] == [0, 9] and after[30] == [[0, 9], [0, none], [2, none]],
           f"laps that are off by one: that set; new tyres that there are not, or for the wet: none of these {after[30]}")

    r, past = races[0][0], history.History([], "2024-01-01")
    for lap, when in (1, "after the first lap"), (LAPS - 1, "when all have used a new set of each"):
        lines = [line for line in fit.after_lap(r, past, lap) if line.startswith("sets ")]
        taken = [set(r.compound[c, 1:lap + 1]) for c in range(CARS)]
        mediums = [f"{10 + c} {none}" if rd.MEDIUM in taken[c] else f"0 {10 + c}" for c in range(CARS)]
        hards = [f"{none} {none}" if rd.HARD in taken[c] else f"0 {none}" for c in range(CARS)]
        expect(lines == [f"sets C{c:02} 0 0 {mediums[c]} {hards[c]}" for c in range(CARS)],
               f"in the race file, {when}: {lines[-1]}")
    expect(any(line.startswith("used_tyres ") for line in fit.header(r, past)), "and what laps before the race cost")


def test_sprint():
    print("The tyres of a sprint")

    def cars(stints, out_laps, entries, done=19):
        rows = [dict(compound=k, tyre_age_at_start=age, lap_start=first, lap_end=last) for k, age, first, last in stints]
        laps = [dict(lap_number=lap, is_pit_out_lap=lap in out_laps) for lap in range(1, done + 1)]
        return [tuple(s.values()) for s in rd.driven(rows, laps, entries)]

    table = [("MEDIUM", 6, 1, 1), ("HARD", 0, 2, 19)]
    expect(cars(table, [], []) == [("MEDIUM", 6, 1, 19)], "without a stop there are no other tyres, whatever the table says")
    expect(cars(table, [1, 13], []) == cars(table, [], [12]) == cars(table, [13], [12]) ==
           [("MEDIUM", 6, 1, 12), ("HARD", 0, 13, 19)], "the lap of a stop, from the laps or from the pit lane")
    table = [("SOFT", 3, 1, 4), ("SOFT", 7, 5, 11), ("MEDIUM", 0, 12, 19)]
    expect(cars(table, [5, 13], [4]) == [("SOFT", 3, 1, 12), ("MEDIUM", 0, 13, 19)], "a pass through the pit lane is not a stop")
    expect(cars(table, [5, 13], [], 0) == table and rd.driven([], [1], []) == [], "nothing to compare with")
    expect(cars([("SOFT", 3, None, 4), *table[1:]], [13], []) == [("SOFT", 7, 1, 12), ("MEDIUM", 0, 13, 19)],
           "a stint without its first lap is left out")


def test_special_rules(r):
    print("Rules of single races")
    past, rules = history.History([], "2024-01-01"), ("most_laps ", "least_stops ")

    def lines(lap):
        return [line for line in fit.header(r, past) + fit.after_lap(r, past, lap) if line.startswith(rules)]

    def strict():
        head = fit.header(r, past)
        return "plan_shift 0:1" in head, "cover 4000 0" in head

    expect(not lines(5) and strict() == (False, False), "most races have none, and rivals do not stop on the very lap of the plan")
    rd.MOST_LAPS[r.name] = 25
    limited = strict()
    rd.LEAST_STOPS[r.name] = rd.MOST_LAPS.pop(r.name) - 23
    expect(limited == strict() == (True, True), "but where a race has rules of its own, they do")
    rd.MOST_LAPS[r.name] = 25
    c = 3
    first, second = np.flatnonzero(r.pits[c])[:2]
    for lap, left in (5, 2), (first - 1, 2), (first, 1), (second - 1, 1):
        expect(lines(lap)[0].startswith("most_laps 25 ") and f"least_stops C{c:02} {left}" in lines(lap),
               f"after lap {lap}, a car that stops on laps {first} and {second} has to stop {left} times")
    expect(len(lines(LAPS - 1)) == 1, "after both stops there is nothing left to do")
    del rd.MOST_LAPS[r.name], rd.LEAST_STOPS[r.name]


def test_plans(simulator, race):
    print("The plans that f1_forecast prints")
    past = history.History([], race.date)
    text = "\n".join(fit.header(race, past) + fit.after_lap(race, past, 20)) + "\n"
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "race.txt"
        plans = []
        for sets in ("0 0 0 0 0 0", "0 99 99 99 99 99"):
            path.write_text(re.sub(r"(sets C00) .*", rf"\1 {sets}", text), encoding="utf-8")
            out = subprocess.run([simulator, "--plans", str(path)], capture_output=True, text=True, check=True).stdout
            plans.append([line.split(",")[2:] for line in out.splitlines() if ",C00," in line])
    most = [max(int(stops) for _, stops, *_ in some) for some in plans]
    expect(most == [3, 1] and all(int(cost) < 1e8 for some in plans for _, _, cost, *_ in some),
           f"up to {most[0]} stops with new sets of all tyres, and {most[1]} with one set of softs")


def test_times(simulator, race):
    print("The times at the finish that f1_forecast prints")
    past = history.History([], race.date)
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "race.txt"
        path.write_text("\n".join(fit.header(race, past) + fit.after_lap(race, past, 20)) + "\n", encoding="utf-8")

        def ask(*options):
            out = subprocess.run([simulator, *options, str(path)], capture_output=True, text=True, check=True).stdout
            return [line.split(",") for line in out.splitlines()]

        times = {code: finish for _, _, code, *finish in ask("--times", "--races", "3")}
        last = {code: ms for lap, _, code, ms, *_ in ask("--replay", "2") if int(lap) == LAPS}
    expect(sorted(times) == race.codes and all(len(finish) == 3 for finish in times.values()), "one for each car and race")
    expect({code: finish[2] for code, finish in times.items() if finish[2] != "nan"} == last,
           f"those of the last lap, for the {len(last)} cars that finish the third race")


def test_hindsight(race):
    print("What the simulation is told with hindsight")
    past, lap = history.History([], race.date), 20
    prior = past.lap_time_prior(race)
    plain = [" ".join(line.split()) for line in fit.after_lap(race, past, lap)]
    race = copy.deepcopy(race)
    race.retired[3] = True

    def new(*known):  # what is not in the file as it is without hindsight, and in which places
        lines = validate.with_hindsight(race, past, lap, prior, known)
        same = [line for line in lines if not line.startswith(("stops", "plan_shift", "cover", "per_retirement"))]
        places = {(a.split()[0], n) for a, b in zip(plain, same) for n, (x, y) in enumerate(zip(a.split(), b.split())) if x != y}
        return places, [line for line in lines if line not in same], [line.split() for line in lines]

    places, extra, _ = new()
    expect(places == set() and extra == [], "nothing, if nothing is known")
    places, extra, lines = new("who retires")
    expect(places == {("car", 8)} and extra == ["per_retirement 0 0"], "who retires, and that no safety car comes for that")
    retires = [line[8] for line in lines if line and line[0] == "car"]
    expect(retires == ["1" if c == 3 else "0" for c in range(CARS)], "the right one")
    places, extra, lines = new("the paces")
    expect(places <= {("car", 6), ("car", 7)} and ("car", 6) in places and extra == [], "how fast the cars are")
    places, extra, lines = new("the tyres")
    offset, wear = np.array([line[2:4] for line in lines if line and line[0] == "tyre"], int).T
    expect(places <= {("tyre", 2), ("tyre", 3)} and ("tyre", 3) in places and extra == [] and offset[0] == 0
           and np.abs(wear - 1000 * WEAR).max() < 15, f"how good the tyres are, here {wear} ms slower with each lap")
    places, extra, _ = new("the stops")
    expect(places == set() and extra[:2] == ["plan_shift 0:1", "cover 0 0"]
           and [line.split()[1] for line in extra[2:]] == race.codes, "when each car stops, and that it does so on that lap")


def test_once_more(race):
    print("Cars that stop once more than one close to them")

    def find(r):
        with (tempfile.TemporaryDirectory() as folder, mock.patch.object(rd, "load", lambda name: r),
              mock.patch.object(history, "load_summaries", lambda: [])):
            pairs = validate._write_pairs((r.name, folder))
            path = pathlib.Path(folder) / f"{r.name}.txt"
            return pairs, path.read_text(encoding="utf-8").splitlines() if path.exists() else None

    expected = []
    for lap in range(5, LAPS - 1):
        to_come = race.pits[:, lap + 1:].sum(axis=1)
        for a in np.flatnonzero(race.pits[:, lap + 1]):
            behind = (race.time[a] - race.time) / 1000
            others = [b for b in np.argsort(np.abs(behind[:, lap])) if to_come[b] == to_come[a] - 1 and abs(behind[b, lap]) <= 8]
            if others:
                b = others[0]
                expected.append((race.name, lap, race.codes[a], race.codes[b], behind[b, lap], behind[b, LAPS]))
    pairs, lines = find(race)
    expect(len(pairs) > 5 and pairs == expected, f"{len(pairs)} pairs, each with the car that is closest one lap before the stop")
    laps, stops = [], []
    for item, *values in (line.split() or [""] for line in lines):
        if item == "lap":
            laps.append(int(values[0]))
        elif item == "stops":
            stops.append((laps[-1], values))

    def real(c, lap):
        return [word for x in np.flatnonzero(race.pits[c]) if x > lap for word in (str(x), fit.NAMES[race.compound[c, x + 1]])]

    expect(laps == sorted({pair[1] for pair in pairs})
           and stops == [(lap, [code, *real(c, lap)]) for lap in laps for c, code in enumerate(race.codes)],
           "in the file, every car stops as it did")
    expect(all(lines.count(line) == len(laps) for line in ("plan_shift 0:1", "cover 0 0", "spans 0 0 0")),
           "on these laps, whatever the others do, and nothing else happens")

    late, last = copy.deepcopy(race), max(laps)
    late.leader_phase[last] = rd.SC
    expect(find(late) == ([], None), "but only on a track that stays green")
    car = race.codes.index(pairs[0][3])
    out, far, early = (copy.deepcopy(race) for _ in range(3))
    out.retired[car], far.completed[car], early.pits[car, 4] = True, LAPS - 2, True
    expect(all(race.codes[car] not in {code for pair in find(r)[0] for code in pair[2:4]} for r in (out, far)),
           "and only if both finish, at most a lap down")
    expect([pair[1:4] for pair in find(early)[0]] == [pair[1:4] for pair in pairs], "and not in the first laps")


def test_download():
    print("What is downloaded, and what is kept")

    class Host:
        def __init__(self, nothing):
            self.nothing, self.asked = nothing, []

        def get(self, url):
            self.asked.append(url)
            if self.nothing in url:
                return []
            row = {"session_key": 1, "number_of_laps": 1, "lap_duration": 90.0}
            return {"MRData": {"RaceTable": {"Races": [1]}}} if "jolpi" in url else [row]

    def ask(before, nothing="nowhere", sprint=None):
        host, race = Host(nothing), {"session_key": 9, "before": before, "practice": [1], "sprint": sprint, "year": 2024, "round": 3}
        said = io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            cache = pathlib.Path(folder)
            with mock.patch.multiple(fetch, CACHE=cache, HOSTS={fetch.OPENF1: host, fetch.JOLPICA: host}):
                try:
                    with contextlib.redirect_stdout(said):
                        fetch.download("made_up", race)
                except RuntimeError:
                    pass
            kept = {p.stem for p in (cache / "made_up").iterdir()}
        return [url.split("/")[-1] for url in host.asked], kept, said.getvalue()

    asked, kept, said = ask([1, 5, 7])
    expect("stints?session_key=1" in asked and "stints?session_key=5&session_key=7" in asked and "race" in kept and not said
           and not any("sprint" in table for table in kept), "the stints of practice and qualifying")
    asked, kept, _ = ask([1, 5, 7], "pit?", 5)
    expect({"laps?session_key=5", "pit?session_key=5"} <= set(asked) and {"sprint_laps", "sprint_pit", "race"} <= kept,
           "the laps and the stops of a sprint, if there were any")
    asked, kept, _ = ask([1])
    expect("stints?" not in asked and "race" in kept and "qualifying_stints" not in kept, "a weekend without qualifying")
    asked, kept, _ = ask([1, 5, 7], "stints?session_key=9")
    expect("laps" in kept and not {"stints", "race"} & kept, "an empty answer for the race is not kept, so it is asked for again")
    asked, kept, said = ask([1, 5, 7], "stints?session_key=5")
    expect({"qualifying_stints", "race"} <= kept and not said, "but one for qualifying is")
    asked, kept, said = ask([1, 5, 7], "stints?session_key=1")
    expect({"practice_stints", "race"} <= kept and "does not have the tyres" in said, "and one for practice, with a word about it")


def test_load():
    print("A race from the files that are downloaded")
    numbers, ends = (1, 44), np.array([96 + 90.0 * np.arange(8), 97.5 + 90.5 * np.arange(8)])  # s: the end of each lap
    ends[1, 4:] += 20.0

    def when(seconds):
        return (datetime.datetime(2024, 1, 1, 14, tzinfo=datetime.timezone.utc) + datetime.timedelta(seconds=seconds)).isoformat()

    def stint(session, number, first, last, compound, age):
        return dict(session_key=session, driver_number=number, stint_number=first, compound=compound, tyre_age_at_start=age,
                    lap_start=first, lap_end=last)

    def jolpica(race):
        return {"MRData": {"RaceTable": {"Races": [race]}}}

    laps = [dict(driver_number=number, lap_number=lap, is_pit_out_lap=(number, lap) == (44, 5), date_start=when(began),
                 lap_duration=None if (number, lap) == (1, 3) else end - began)
            for number, own in zip(numbers, ends)
            for lap, (began, end) in enumerate(zip([0.9, *own.tolist()], own.tolist()), 1)]
    tables = dict(
        laps=laps, pit=[dict(driver_number=44, lap_number=4)],
        stints=[stint(9, 1, 1, 8, "HARD", 0), stint(9, 44, 1, 4, "MEDIUM", 3), stint(9, 44, 5, 8, "SOFT", 0)],
        drivers=[dict(driver_number=k, name_acronym=code, team_name="T") for k, code in zip(numbers, ("AAA", "BBB"))],
        session_result=[dict(driver_number=k, position=c + 1, number_of_laps=8, dns=False, dnf=False, dsq=False,
                             duration=float(ends[c, 7])) for c, k in enumerate(numbers)],
        race_control=[dict(date=when(t), category="SafetyCar", message=f"VSC {what}", flag=None)
                      for t, what in ((200, "DEPLOYED"), (270, "ENDING"))],
        jolpica_results=jolpica({"Results": [dict(number=str(k), grid=str(2 - c), Driver={"driverId": k})
                                             for c, k in enumerate(numbers)]}),
        jolpica_lap1=jolpica({"Laps": [{"Timings": [dict(driverId=1, time="1:36.000"), dict(driverId=44, time="1:37.500")]}]}),
        practice_laps=[],
        practice_stints=[stint(7, 44, 1, 10, "SOFT", 0), stint(7, 44, 11, 20, "SOFT", 0), stint(6, 44, 24, 24, "HARD", 12),
                         stint(6, 44, 1, 3, "HARD", 9), stint(6, 44, 4, 13, "SOFT", 0), stint(6, 44, 14, 23, "SOFT", 0),
                         stint(5, 1, 1, 9, "MEDIUM", 0), stint(5, 44, 1, 10, "SOFT", 0), stint(5, 44, 11, 20, "SOFT", 0),
                         stint(5, 44, 21, 29, "HARD", 0)],
        qualifying_stints=[stint(8, 44, 1, 3, "MEDIUM", 0), stint(8, 44, 4, 5, "SOFT", 0)],
        sprint_laps=[dict(driver_number=k, lap_number=lap, is_pit_out_lap=k == 1 and lap == 11) for k in numbers
                     for lap in range(1, 21)], sprint_pit=[dict(driver_number=1, lap_number=10)])

    def load(name, sprint=None):
        meta = dict(title="Made up", date="2024-01-01", circuit="Nowhere", year=2024, sprint=sprint, before=[5, 6, 7, 8],
                    practice=[5] if sprint else [5, 6, 7])
        with tempfile.TemporaryDirectory() as cache, mock.patch.object(rd, "CACHE", pathlib.Path(cache)), \
                mock.patch.object(rd, "sets_before", wraps=rd.sets_before) as before:
            (pathlib.Path(cache) / name).mkdir()
            for table, data in (tables | {"race": meta}).items():
                (pathlib.Path(cache) / name / f"{table}.json").write_text(json.dumps(data), encoding="utf-8")
            return rd.load(name), before.call_args.args[1:], before.call_args.args[0]

    r, normal, _ = load("made_up")
    expect(np.allclose(r.time[:, 1:], 1000 * ends, atol=1) and r.grid.tolist() == [2, 1],
           "the official time of lap 1, and a lap without a time")
    expect(np.argwhere(r.pits).tolist() == [[1, 4]] and r.compound[1, 1:].tolist() == [rd.MEDIUM] * 4 + [rd.SOFT] * 4
           and r.age[1, 1:].tolist() == [3, 4, 5, 6, 0, 1, 2, 3], "a stop")
    expect(r.leader_phase.tolist() == [0, 0, 0, rd.VSC, 0, 0, 0, 0, 0], f"a virtual safety car: {r.leader_phase}")
    expect(r.left[1, [1, 5]].tolist() == [[[0, 2], [0, 0], [0, 13]], [[2, rd.NO_SET], [0, 0], [0, 13]]],
           f"the sets that are left before the stop and after it: {r.left[1, [1, 5]].tolist()}")
    _, with_sprint, stints = load("made_up", 7)
    expect(normal == ((8, 3, 2), {5: 2, 6: 2, 7: 2}) and with_sprint == ((6, 4, 2), {5: 1})
           and load("2023_italy")[1] == ((4, 4, 3), {5: 1, 6: 1, 7: 2}), "how many there are, and go back after each practice")
    expect([(s["session_key"], s["lap_start"], s["lap_end"]) for s in stints] ==
           [(5, 1, 10), (5, 11, 20), (5, 21, 29), (6, 1, 3), (6, 4, 13), (6, 14, 23), (6, 24, 24), (7, 1, 20), (8, 1, 3), (8, 4, 5)],
           f"what a car has used before the race, in order, without the stop in the sprint that it did not make: {len(stints)} sets")
    try:
        load("made_up", True)
        refused = ""
    except RuntimeError as error:
        refused = str(error)
    expect("run it again" in refused, f"an older download that does not say which session was the sprint: {refused}")


def test_long_runs():
    print("The long runs in practice")

    def run(times, compound="MEDIUM", age=0, session=1, first=1):
        """A stint of these lap times; None: the lap out of the pits."""
        car = dict(session_key=session, driver_number=4)
        laps = [dict(car, lap_number=first + i, lap_duration=t or 110.0, is_pit_out_lap=t is None)
                for i, t in enumerate(times)]
        return laps, dict(car, lap_start=first, lap_end=first + len(times) - 1, compound=compound, tyre_age_at_start=age)

    def found(*stints):
        runs = rd.long_runs([lap for laps, _ in stints for lap in laps], [stint for _, stint in stints])
        return [(compound, list(age), list(time)) for compound, age, time in runs]

    steady = [90.0, 90.2, 90.1, 90.4, 90.3, 90.6]
    laps, stint = run([None, *steady], age=2)
    expect(found((laps, stint)) == [(rd.MEDIUM, [3, 4, 5, 6, 7, 8], steady)], "with the age of the tyres")
    laps[0]["lap_duration"] = 90.0
    expect(found((laps, stint)) == [(rd.MEDIUM, [3, 4, 5, 6, 7, 8], steady)], "never with the lap out of the pits")
    expect(found(run([None, 84.0, 99.0, 84.2, 101.0, *steady])) == [(rd.MEDIUM, [5, 6, 7, 8, 9, 10], steady)],
           "after laps for the starting grid")
    expect(found(run([None, *steady[:4], 84.0, *steady])) == [(rd.MEDIUM, [6, 7, 8, 9, 10, 11], steady)],
           "the longest row, if a fast lap comes in between")
    expect(found(run([None, *steady[:5]]), run([None, *steady[:3], 96.0, *steady[:5]], first=20)) == [],
           "nothing that is too short, or that traffic has cut")
    expect(found(run([None, *steady[:3], None, *steady[3:]])) == [], "nor two short runs with a stop in the garage in between")
    expect(found(run([None, *steady], compound="INTERMEDIATE")) == [], "nothing on tyres for a wet track")
    expect(len(found(run([None, *steady]), run([None, *steady], "SOFT", session=2))) == 2,
           "two sessions with the same lap numbers")

    rng = np.random.default_rng(5)
    true = {rd.SOFT: 0.16, rd.MEDIUM: 0.09}
    errors = []
    for _ in range(40):
        runs = []
        for k in range(12):
            compound, age = k % 2, np.arange(rng.integers(0, 4), rng.integers(9, 16))
            time = 90 + rng.normal(0, 0.8) + true[compound] * age + rng.normal(0, 0.15, len(age))
            runs.append((compound, age, time + 1.5 * (rng.random(len(age)) < 0.06)))
        slope, se = model.practice_slopes(runs)
        errors += [(slope[c] - true[c], se[c]) for c in true]
    expect(np.isnan(slope[rd.HARD]) and np.isnan(se[rd.HARD]), "no slope for a compound that nobody used")
    error, se = np.array(errors).T
    rms = np.sqrt((error**2).mean())
    expect(abs(error.mean()) < 0.004 and rms < 0.010,
           f"slopes with slow laps in between: off by {rms:.4f} s per lap (rms), {error.mean():+.4f} on average")
    expect(0.3 < rms / np.sqrt((se**2).mean()) < 1.1, "and a standard error that is not too small")  # it allows for more
    expect(np.isnan(model.practice_slopes([])).all(), "no practice at all")


def test_tyre_prior(races):
    print("What to expect of the tyres")
    r = copy.deepcopy(races[0][0])
    past = history.History([], "2024-01-01")
    fuel = model.TREND * 90.0 / LAPS

    def practice(compound, wear):  # twelve long runs without any noise
        age = np.arange(12)
        return [(compound, age, 90.0 + 0.1 * k + (wear + history.PRACTICE_EXCESS + fuel) * age) for k in range(12)]

    usual, cov, _, _ = past.tyres(r)
    r.practice = practice(rd.MEDIUM, model.WEAR[rd.MEDIUM])
    same, less, _, _ = past.tyres(r)
    certain = np.diag(less) / np.diag(cov)
    expect(np.abs(same - usual).max() < 0.001 and certain.argmin() == rd.MEDIUM and certain.max() < 0.95,
           "practice as expected: the same wear, but more certain, also for the other compounds: variances "
           f"{np.round(certain, 2)} times the usual")
    r.practice = practice(rd.MEDIUM, 2 * model.WEAR[rd.MEDIUM])
    more = past.tyres(r)[0] / usual
    expect(more.min() > 1.1 and more[rd.MEDIUM] < 1.6,
           f"mediums that wear twice as fast in practice: all wear more, {np.round(more, 2)} times the usual")

    summaries = [model.summarize(q) for q, _ in races]
    for s in summaries:  # as if practice had shown 30 ms more than it does usually
        s["practice"] = [[w + s["trend"] + history.PRACTICE_EXCESS + 0.030 for w in s["wear"]], [0.02] * 3]
    learned = history.History(summaries, "2025-01-01").practice_excess
    expect(0.020 < learned - history.PRACTICE_EXCESS < 0.030,
           f"the difference between practice and race is learned: {learned:.3f} s per lap")


def test_wear_ahead(races):
    print("The wear in the laps to come")
    prior = model.Prior(pace=np.full(CARS, 0.3), pace_sd=np.full(CARS, 0.8), wear=2 * WEAR)
    fits = [model.fit_laps(r, prior, 35) for r, _ in races]
    between = all(((f.wear <= f.ahead.wear + 1e-6) & (f.ahead.wear <= 2 * WEAR + 1e-6)).all() for f in fits)
    expect(between, "is between that of the laps so far and that expected before the race")
    expect(all((np.diag(f.ahead.wear_cov) > np.diag(f.wear_cov)).all() for f in fits), "and less certain than the first of these")
    off, moved = [], []
    with mock.patch.object(model, "WEAR_CHANGE", 1e-6):
        for f, (r, _) in zip(fits, races):  # what a fit says that knows this wear for certain
            told = model.fit_laps(r, dataclasses.replace(prior, wear=f.ahead.wear, wear_cov=1e-12 * np.eye(3)), 35)
            off.append(np.abs(told.offset - f.ahead.offset).max())
            moved.append(np.abs(told.offset - f.offset).max())
    expect(max(off) < 0.1 * min(moved),
           f"the offsets move with it, or they would not fit the laps so far: by {min(moved):.3f} s or more, off by {max(off):.3f}")

    together = 0.35**2 * np.outer(WEAR, WEAR) + 0.015**2 * np.eye(3)
    f = model.fit_laps(races[0][0], dataclasses.replace(prior, wear=WEAR, wear_cov=together), 10).ahead
    cases, sd = fit.wear_cases(f), np.sqrt(np.diag(f.wear_cov))
    expect(cases.shape == (20, 3) and (cases > 0).all() and np.abs(cases.mean(axis=0) - f.wear).max() < 0.002,
           "20 cases around it")
    expect(np.corrcoef(np.arange(20), cases.sum(axis=1).argsort().argsort())[0, 1] > 0.9, "from less to more, on the whole")
    # The variance of Student's distribution is 1.67, and that of 20 quantiles a little less.
    off = np.abs(np.cov(cases.T, bias=True) - 1.4 * f.wear_cov) / np.outer(sd, sd)
    expect(off.max() < 0.25, f"as far from it, and as often together, as its uncertainty says: off by up to {off.max():.2f}")
    r = races[0][0]
    words = [line.split() for line in fit.after_lap(r, history.History([], "2024-01-01"), 35, prior)]
    wear = {w[1]: int(w[3]) for w in words if w[:1] == ["tyre"]}
    expect(all(abs(wear[name] - 1000 * v) <= 1 for name, v in zip(fit.NAMES, fits[0].ahead.wear))
           and all(abs(wear[name] - 1000 * v) > 2 for name, v in zip(fit.NAMES, fits[0].wear)),
           f"the file has the wear to come: {wear}")
    mean = {w[1]: np.mean([int(v) for v in w[2:]]) for w in words if w[:1] == ["wear_cases"]}
    expect(set(mean) == set(fit.NAMES) and all(abs(mean[name] - wear[name]) < 2 for name in mean),
           "and the cases around it, for the right compounds")


def test_wear_of_the_field(races):
    print("The wear when all cars get slower and faster together")
    prior = model.Prior(pace=np.full(CARS, 0.3), pace_sd=np.full(CARS, 0.8), wear=WEAR)
    changes = []
    for r, _ in races:
        q = copy.deepcopy(r)
        q.time = q.time + np.cumsum(1000 * 0.8 * np.sin(np.arange(LAPS + 1) / 4.0))  # they all save tyres at the same time
        changes.append(np.abs(model.fit_laps(q, prior).wear - model.fit_laps(r, prior).wear).max())
    expect(max(changes) < 0.006, f"by 0.8 s each way: this changes it by {1000 * max(changes):.1f} ms per lap at most")
    f = model.fit_laps(races[0][0], prior, since=30)
    expect(np.isnan(f.residual[:, :31]).all() and (~np.isnan(f.residual[:, 31:])).any(axis=0).all(),
           "a fit to the laps after the 30th")


def test_summaries():
    print("Summaries that are kept")
    made, practice = [], set()
    stubs = dict(names=lambda: ["a", "b"], load=lambda name: name, has_practice=lambda name: name in practice)
    with (tempfile.TemporaryDirectory() as folder, mock.patch.multiple(rd, **stubs),
          mock.patch.object(history, "SUMMARIES", pathlib.Path(folder) / "summaries.json"),
          mock.patch.object(model, "summarize", lambda name: made.append(name) or {"name": name, "dry": False})):
        first, again = history.load_summaries(), history.load_summaries()
        expect(made == ["a", "b"] and first == again, "are made once")
        practice.add("b")
        history.load_summaries()
        history.load_summaries()
        expect(made == ["a", "b", "b"], "and again for a race whose practice sessions came later")
        with mock.patch.object(model, "TRAFFIC", 1.5):
            history.load_summaries()
        expect(made[3:] == ["a", "b"], "or with another value of a constant")


def test_set():
    print("Constants from the command line of validate.py")
    file = history.SUMMARIES
    with (mock.patch.object(model, "FIELD_STEP", model.FIELD_STEP), mock.patch.object(model, "WEAR", model.WEAR),
          mock.patch.object(history, "SUMMARIES", file)):
        validate._override({"FIELD_STEP": 0.5, "WEAR": 2 * model.WEAR})
        prior = model.Prior(pace=np.zeros(CARS), pace_sd=np.ones(CARS))
        expect(prior.field_step == 0.5 and (prior.wear == model.WEAR).all(), "count in the prior")
        expect(history.SUMMARIES != file, "and get their own summaries")


def test_lap_times(races):
    print("Lap times")
    prior = model.Prior(pace=np.full(CARS, 0.3), pace_sd=np.full(CARS, 0.8))
    fits = [model.fit_laps(r, prior) for r, _ in races]
    error = np.array([(f.pace - f.pace.mean()) - (pace - pace.mean()) for f, (_, pace) in zip(fits, races)])
    z = error / np.array([f.pace_se for f in fits])
    expect(np.sqrt((error**2).mean()) < 0.10, f"pace of the cars: off by {np.sqrt((error**2).mean()):.3f} s per lap (rms)")
    expect(np.sqrt((z**2).mean()) < 1.3, f"within its uncertainty: rms of error / standard error {np.sqrt((z**2).mean()):.2f}")
    wear, offset = np.mean([f.wear for f in fits], axis=0), np.mean([f.offset for f in fits], axis=0)
    expect(np.abs(wear - WEAR).max() < 0.010, f"wear {np.round(wear, 3)} s per lap (true {WEAR})")
    expect(np.abs(offset - OFFSET).max() < 0.10, f"offsets {np.round(offset, 2)} s (true {OFFSET})")
    sigma = np.mean([f.sigma for f in fits])
    expect(abs(sigma - SIGMA) < 0.03, f"spread of a lap {sigma:.3f} s (true {SIGMA:.3f})")
    trend = np.mean([f.trend for f in fits])
    expect(abs(trend - TREND) < 0.015, f"trend {trend:.3f} s per lap (true {TREND})")

    losses = [loss for (r, _), f in zip(races, fits) for loss, _ in model.stop_losses(r, f)]
    expect(len(losses) == 2 * CARS * len(races), f"all {len(losses)} stops found")
    # A little more than the truth, because the measured loss includes the time behind other cars.
    expect(-0.1 < np.median(losses) - PIT_LOSS < 0.4, f"loss of the median stop {np.median(losses):.2f} s (true {PIT_LOSS})")


def test_passing(races_by_difficulty):
    print("Passing")
    for true, races in races_by_difficulty.items():
        past = history.History([model.summarize(r) for r, _ in races], "2025-01-01")
        found = past.passing("Nowhere", [])
        passes = sum(passed for s in past.dry for *_, passed in s["tries"])
        expect(abs(np.log(found / true)) < 0.2, f"certain for a lap that is {found:.2f} s faster (true {true}), from {passes} passes")
    expect(history.History([], "2023-01-01").passing("Nowhere", []) == model.PASS_CERTAIN, "without any history: as usual")


def test_retirements(races):
    print("Retirements")
    races = [copy.deepcopy(r) for r, _ in races]
    for r in races:
        for lap, place in ((21, -1), (41, 5)):  # the car in this place gives up on that lap
            car = r.order(lap - 1)[place]
            r.time[car, lap:], r.completed[car], r.retired[car] = np.nan, lap - 1, True
    past = history.History([model.summarize(r) for r in races], "2025-01-01")
    spans = past.retire_spans(CARS)
    expected = sum((1 / spans[:len(r.order(lap))]).sum() for r in races for lap in range(1, LAPS))
    expect(abs(expected - 2 * len(races)) < 1, f"as many are expected as there were: {expected:.1f} of {2 * len(races)}")

    nothing = history.History([], "2023-01-01")
    spans, r, lap = nothing.retire_spans(CARS), races[0], 30
    expect(spans[0] == 1400, "without any history: as usual")
    lines = [line.split() for line in fit.after_lap(r, nothing, lap) if line.startswith("car ")]
    given = {line[1]: int(line[-1]) for line in lines if line[2] != "out"}
    by_place = [given[r.codes[c]] for c in r.order(lap)]
    expect(by_place == [round(v) for v in spans[:CARS - 1]] and by_place == sorted(by_place, reverse=True),
           f"the leader once in {by_place[0]} laps, the last of the 19 cars that are left once in {by_place[-1]}")


def test_no_look_ahead(races):
    print("What is known after a lap")
    past = history.History([], "2024-01-01")
    r = copy.deepcopy(races[0][0])
    # A car that gives up on lap 31, and slow laps at the end, which must not change what counts as a slow lap before.
    r.time[4, 31:], r.lane[4, 31:], r.pits[4, 31:], r.completed[4], r.retired[4] = np.nan, False, False, 30, True
    r.time[:, 40:] += 6000.0 * np.arange(LAPS - 39)
    for lap in (1, 5, 30, 31, 45, LAPS - 1):
        prior = past.lap_time_prior(r)
        now, then = fit.after_lap(r, past, lap, prior), fit.after_lap(without_future(r, lap), past, lap, prior)
        changed = [(a, b) for a, b in zip(now, then) if a != b]
        expect(len(now) == len(then) and not changed, f"lap {lap}: the same without the later laps {changed[:1] or ''}")
    running = [line for line in fit.after_lap(r, past, 30) if line.startswith("car C04")]
    expect(not running[0].endswith("out"), "a car that will give up on the next lap is still in the race")


def main():
    simulator = str(pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "build" / "f1_forecast.exe").resolve())
    with tempfile.TemporaryDirectory() as folder:
        spread = [make_race(simulator, folder, number, 4.0) for number in range(8)]
        close = {certain: [make_race(simulator, folder, number, 0.7, certain) for number in range(8, 18)]
                 for certain in (1.2, 2.5, 8.0)}
    test_tyres()
    test_sets(spread)
    test_sprint()
    test_special_rules(spread[0][0])
    test_plans(simulator, spread[0][0])
    test_times(simulator, spread[0][0])
    test_hindsight(spread[0][0])
    test_once_more(spread[0][0])
    test_download()
    test_load()
    test_long_runs()
    test_tyre_prior(spread)
    test_wear_ahead(spread)
    test_wear_of_the_field(spread)
    test_summaries()
    test_set()
    test_lap_times(spread)
    test_passing(close)
    test_retirements(spread)
    test_no_look_ahead(close[2.5])
    print(f"\n{'FAILED' if failures else 'OK'} ({failures} failure{'' if failures == 1 else 's'})")
    sys.exit(failures > 0)


if __name__ == "__main__":
    main()
