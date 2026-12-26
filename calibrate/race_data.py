"""One race as tables with a row per car and a column per lap, built from the files that fetch.py downloaded."""

import dataclasses
import datetime
import itertools
import json
import pathlib

import numpy as np

CACHE = pathlib.Path(__file__).resolve().parent / "cache"

SOFT, MEDIUM, HARD, WET, UNKNOWN = 0, 1, 2, 3, 4
COMPOUNDS = {"SOFT": SOFT, "MEDIUM": MEDIUM, "HARD": HARD, "INTERMEDIATE": WET, "WET": WET}
GREEN, VSC, SC, RED = 0, 1, 2, 3

LONG_RUN, STEADY = 6, 0.015  # laps, and how far they may be from the median of the run

# How many sets of softs, mediums and hards each car has for a weekend, for one with a sprint, and where fewer were tried.
SETS, SPRINT_SETS, OTHER_SETS = (8, 3, 2), (6, 4, 2), {"2023_hungary": (4, 4, 3), "2023_italy": (4, 4, 3)}
RETURNED = {13: (2, 2, 2), 12: (1,), 11: (1, 1, 2)}  # how many go back after each practice, by how many there are
KEPT = 7  # sets for the race: all others go back before it
SOFTS_FIRST = 4  # teams rather return a used set of softs than one of the others that has done up to this many laps more
NO_SET = 99

# Rules of single races, announced before the start: how many laps a set of tyres may do, with those before the race (in 2023,
# two of these did not count, which is ignored here), and how often each car has to stop.
MOST_LAPS = {"2023_qatar": 18, "2025_qatar": 25, "2026_qatar": 27}
LEAST_STOPS = {"2025_monaco": 2}


@dataclasses.dataclass
class Race:
    name: str
    title: str
    date: str
    circuit: str
    year: int
    laps: int                # race distance
    codes: list              # per car, in finishing order: "VER"
    teams: list
    grid: np.ndarray         # starting position; 0 for a start from the pit lane
    finish: np.ndarray       # position in the results
    completed: np.ndarray    # laps completed
    retired: np.ndarray      # stopped before the end; a car that was disqualified afterwards did not
    official_ms: np.ndarray  # race time for the cars on the lead lap, otherwise 0
    # [car][lap], lap 0 being the start. NaN where the car did not complete the lap.
    time: np.ndarray         # ms from the start to the end of the lap
    compound: np.ndarray     # the tyres of the lap
    age: np.ndarray          # laps those tyres had done before it
    lane: np.ndarray         # the car went into the pit lane at the end of the lap
    pits: np.ndarray         # and came out on other tyres
    left: np.ndarray         # [car][lap][compound][2] laps on the best two sets that it then has left; 0: new, or NO_SET
    phase: np.ndarray        # GREEN, VSC, SC or RED when the car reached the end of the lap
    # [lap]
    leader_phase: np.ndarray  # the phase when the leader reached the end of the lap
    neutral: list             # (phase, first ms, last ms) of each safety car, VSC and red flag period
    practice: list            # (compound, [laps on the tyres], [lap time in s]) of the long runs before the race

    @property
    def lap_ms(self):
        """[car][lap] lap time; column 0 is unused."""
        out = np.full_like(self.time, np.nan)
        out[:, 1:] = np.diff(self.time, axis=1)
        return out

    @property
    def stint(self):
        """[car][lap] how many stops the car had made before the lap."""
        out = np.zeros_like(self.pits, dtype=int)
        out[:, 1:] = np.cumsum(self.pits, axis=1)[:, :-1]
        return out

    @property
    def wet(self):
        return bool((self.compound == WET).any())

    @property
    def red_flag(self):
        return any(p == RED for p, _, _ in self.neutral)

    def order(self, lap):
        """Indices of the cars that completed the lap, first to last."""
        t = self.time[:, lap]
        cars = np.flatnonzero(~np.isnan(t))
        return cars[np.argsort(t[cars], kind="stable")]


def _load(folder, name):
    return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))


def _seconds(date):
    return datetime.datetime.fromisoformat(date).timestamp()


def _lap_time_ms(text):
    seconds = 0.0
    for part in text.split(":"):
        seconds = 60 * seconds + float(part)
    return round(1000 * seconds)


def _neutral_periods(messages, start, leader_time):
    """Safety car, VSC and red flag periods in ms of race time, from the race control messages."""
    periods = []
    active = {}

    def end_of_lap(ms):
        later = leader_time[leader_time >= ms]
        return later[0] if len(later) else np.inf

    for m in sorted(messages, key=lambda m: m["date"]):
        ms = 1000 * (_seconds(m["date"]) - start)
        if ms < 0:
            continue
        text = (m["message"] or "").upper()
        if m["category"] == "SafetyCar" or "SAFETY CAR" in text:
            if "VIRTUAL" in text or "VSC" in text:
                if "DEPLOYED" in text:
                    active.setdefault(VSC, ms)
                elif "ENDING" in text and VSC in active:
                    periods.append((VSC, active.pop(VSC), ms + 12000))  # it ends 10 to 15 s after the message
            elif "DEPLOYED" in text:
                active.setdefault(SC, ms)
                if VSC in active:  # upgraded from a VSC
                    periods.append((VSC, active.pop(VSC), ms))
            elif "IN THIS LAP" in text and SC in active:
                periods.append((SC, active.pop(SC), end_of_lap(ms)))
        elif m["flag"] == "RED":
            active.setdefault(RED, ms)
            for phase in (SC, VSC):
                if phase in active:
                    periods.append((phase, active.pop(phase), ms))
        elif RED in active and (m["flag"] == "GREEN" or "RESUME" in text or "RESTART" in text):
            periods.append((RED, active.pop(RED), ms))
        elif m["flag"] == "CHEQUERED":
            break
    for phase, first in active.items():
        periods.append((phase, first, np.inf))
    return sorted(periods, key=lambda p: p[1])


def match(stops, stints):
    """Pairs the laps of the stops with the first laps of the stints that they began, both in order: [(stop, stint)], by
    index. The stints can be many laps off, but their order is right. So as many as possible are paired, in the way that
    fits best."""
    count = min(len(stops), len(stints))
    options = itertools.product(itertools.combinations(range(len(stops)), count),
                                itertools.combinations(range(len(stints)), count))
    return list(zip(*min(options, key=lambda o: sum(abs(stints[k] - 1 - stops[i]) for i, k in zip(*o)))))


def _goes_on(before, stint):
    """Whether a stint is on the tyres of the one before. The table starts a new one with each pass through the pit lane:
    behind the safety car, for a penalty, or for repairs."""
    return (stint["compound"] == before["compound"] and (stint["tyre_age_at_start"] or 0) > 0 and
            stint["tyre_age_at_start"] == (before["tyre_age_at_start"] or 0) + stint["lap_start"] - before["lap_start"])


def tyres(stints, lane, entries, done):
    """[lap] compound, age and new tyres for one car that completed `done` laps, from its stints, the laps on which it
    went into the pit lane and, for those that `lane` misses, the entries in the pit table. `lane` is completed."""
    compound, age, pits = np.full(len(lane), UNKNOWN), np.full(len(lane), -1), np.zeros(len(lane), dtype=bool)
    stints = [s for s in stints if s["lap_start"] is not None and s["lap_end"] is not None and s["lap_start"] <= done + 1]
    stints = stints[:1] + [s for before, s in zip(stints, stints[1:]) if not _goes_on(before, s)]
    if len(stints) - 1 > lane.sum():
        for lap in entries:
            if 1 <= lap < done and not lane[lap - 1:lap + 2].any():
                lane[lap] = True
    stops = np.flatnonzero(lane)
    first_lap = {k + 1: stops[i] + 1 for i, k in match(stops, [s["lap_start"] for s in stints[1:]])}
    for k, s in enumerate(stints):
        first = first_lap.get(k, max(1, s["lap_start"]))
        if k in first_lap:
            pits[first - 1] = True
        elif k > 0 and s["compound"] == stints[k - 1]["compound"]:
            continue  # no stop and the same tyres: the table has split a stint in two
        # Up to the end of the race: the next stint overwrites its part.
        laps = np.arange(first, len(lane))
        compound[laps] = COMPOUNDS.get(s["compound"], UNKNOWN)
        age[laps] = (s["tyre_age_at_start"] or 0) + laps - first
    return compound, age, pits


def driven(stints, laps, entries):
    """The stints of one car in a sprint, by the stops that it made. The table of the stints can be wrong about their laps,
    and even about the tyres: in Qatar 2025, it has new hards from lap 2 on for nine cars, which did not stop."""
    stints = [s for s in stints if s["lap_start"] is not None]
    if not stints or not laps:  # nothing to compare
        return stints
    stints = stints[:1] + [s for before, s in zip(stints, stints[1:]) if not _goes_on(before, s)]
    stops = sorted({l["lap_number"] - 1 for l in laps if l["is_pit_out_lap"] and l["lap_number"] > 1} | set(entries))
    changes = [(stops[i] + 1, stints[k + 1]) for i, k in match(stops, [s["lap_start"] for s in stints[1:]])]
    first, own = [1] + [lap for lap, _ in changes], stints[:1] + [s for _, s in changes]
    last = [lap - 1 for lap in first[1:]] + [max(l["lap_number"] for l in laps)]
    return [s | {"lap_start": a, "lap_end": b} for s, a, b in zip(own, first, last)]


def sets_before(stints, sets, returned):
    """By compound, the laps that each set has done that a car keeps for the race, from its stints in the earlier sessions,
    in order. A set that comes on again starts with the laps that it had done. `returned`: after which sessions the car has
    to return sets, and how many. The rules leave open which ones, but for the last set of mediums and that of hards, which it
    has to keep. So these are the used ones with the most laps, and softs before the others."""
    laps = [[0] * n for n in sets]

    def give_back(n):
        for _ in range(n):
            used = [(done + SOFTS_FIRST * (k == SOFT), k, done) for k in range(3) for done in laps[k]
                    if done > 0 and (k == SOFT or len(laps[k]) > 1)]
            if used:
                _, k, done = max(used)
                laps[k].remove(done)

    for session, own in itertools.groupby(stints, key=lambda s: s["session_key"]):
        for s in own:
            k, age = COMPOUNDS.get(s["compound"], UNKNOWN), s["tyre_age_at_start"]
            if k > HARD or None in (age, s["lap_start"], s["lap_end"]):
                continue
            for before in (age, 0):  # 0: laps are missing in the data, so it is taken for another set
                if before in laps[k]:
                    laps[k].remove(before)
                    break
            laps[k].append(age + max(0, s["lap_end"] - s["lap_start"] + 1))
        give_back(returned.get(session, 0))
    give_back(sum(map(len, laps)) - KEPT)
    return laps


def sets_left(laps, compound, age, pits):
    """[lap][compound][2] what a car has left after each lap of the race, see Race.left. `laps` are those of
    sets_before()."""
    laps, left = [list(done) for done in laps], np.full((len(compound), 3, 2), NO_SET)
    for lap in range(len(compound)):
        if lap + 1 < len(compound) and (lap == 0 or pits[lap]) and compound[lap + 1] <= HARD:
            mine, a = laps[compound[lap + 1]], age[lap + 1]
            if a in mine:
                mine.remove(a)
            elif a > 0 and mine:  # the table is off by a lap or two
                mine.remove(min(mine, key=lambda done: abs(done - a)))
        left[lap] = [sorted(done + [NO_SET, NO_SET])[:2] for done in laps]
    return left


def has_practice(name):
    return all((CACHE / name / f"practice_{table}.json").exists() for table in ("laps", "stints"))


def long_runs(laps, stints):
    """What the cars did in practice to try the tyres for the race: in each stint the longest row of laps at a steady
    pace, if it is long enough. Laps in traffic, at full speed for the starting grid, or without a time break a row."""
    times = {(l["session_key"], l["driver_number"], l["lap_number"]): l["lap_duration"] for l in laps
             if l["lap_duration"] is not None and not l["is_pit_out_lap"]}
    runs = []
    for s in stints:
        if COMPOUNDS.get(s["compound"], WET) > HARD or s["lap_start"] is None or s["lap_end"] is None:
            continue
        car = s["session_key"], s["driver_number"]
        timed = [n for n in range(s["lap_start"], s["lap_end"] + 1) if (*car, n) in times]
        if len(timed) < LONG_RUN:
            continue
        time = np.array([times[(*car, n)] for n in timed])
        steady = np.abs(time / np.median(time) - 1) < STEADY
        rows = [list(row) for (same, _), row in itertools.groupby(range(len(timed)), key=lambda i: (steady[i], timed[i] - i))
                if same]
        row = max(rows, key=len, default=[])
        if len(row) >= LONG_RUN:
            age = (s["tyre_age_at_start"] or 0) + np.array(timed) - s["lap_start"]
            runs.append((COMPOUNDS[s["compound"]], age[row], time[row]))
    return runs


def load(name):
    folder = CACHE / name
    meta = _load(folder, "race")
    lap_table = _load(folder, "laps")
    results = [r for r in _load(folder, "session_result") if not r["dns"]]
    for r in results:
        if r["number_of_laps"] is None:  # as for some of the disqualified cars
            r["number_of_laps"] = max((l["lap_number"] for l in lap_table if l["driver_number"] == r["driver_number"]
                                       and l["lap_duration"] is not None), default=0)
    results = [r for r in results if r["number_of_laps"] > 0]
    results.sort(key=lambda r: r["position"] or 100 - (r["number_of_laps"] or 0) / 100)
    numbers = [r["driver_number"] for r in results]
    row = {number: i for i, number in enumerate(numbers)}
    drivers = {d["driver_number"]: d for d in _load(folder, "drivers")}
    jolpica = _load(folder, "jolpica_results")["MRData"]["RaceTable"]["Races"][0]["Results"]
    by_number = {int(r["number"]): r for r in jolpica}
    lap1 = _load(folder, "jolpica_lap1")["MRData"]["RaceTable"]["Races"]
    lap1 = {t["driverId"]: _lap_time_ms(t["time"]) for t in lap1[0]["Laps"][0]["Timings"]} if lap1 else {}

    n = len(numbers)
    total = max(r["number_of_laps"] for r in results)
    duration = np.full((n, total + 2), np.nan)
    began = np.full((n, total + 2), np.nan)
    lane = np.zeros((n, total + 1), dtype=bool)
    for l in lap_table:
        if l["driver_number"] in row and l["lap_number"] <= total:
            c = row[l["driver_number"]]
            if l["lap_duration"] is not None:
                duration[c, l["lap_number"]] = round(1000 * l["lap_duration"])
            if l["date_start"] is not None:
                began[c, l["lap_number"]] = _seconds(l["date_start"])
            if l["is_pit_out_lap"] and l["lap_number"] >= 2:
                lane[c, l["lap_number"] - 1] = True

    # The official time of lap 1 runs from the start signal; OpenF1's starts when the car moves.
    row_of_driver = {by_number[k]["Driver"]["driverId"]: c for k, c in row.items() if k in by_number}
    for driver, ms in lap1.items():
        if driver in row_of_driver:
            duration[row_of_driver[driver], 1] = ms
    for page in sorted(folder.glob("jolpica_laps_*.json")):  # laps that OpenF1 does not have
        for part in _load(folder, page.stem)["MRData"]["RaceTable"]["Races"]:
            for lap in part["Laps"]:
                for t in lap["Timings"]:
                    c, l = row_of_driver.get(t["driverId"]), int(lap["number"])
                    if c is not None and l <= total and np.isnan(duration[c, l]):
                        duration[c, l] = _lap_time_ms(t["time"])

    time = np.full((n, total + 1), np.nan)
    time[:, 0] = 0.0
    for c, r in enumerate(results):
        laps = np.arange(1, r["number_of_laps"] + 1)
        time[c, laps] = np.cumsum(duration[c, laps])
    # The start on OpenF1's clock, which also places a lap without a time: it ends when the next one begins. That is
    # good to a few ms.
    start = np.nanmedian(began[:, 2:total + 1] - time[:, 1:total] / 1000)
    for c, r in enumerate(results):
        for lap in range(1, r["number_of_laps"] + 1):
            if np.isnan(time[c, lap]):
                d = duration[c, lap]
                time[c, lap] = 1000 * (began[c, lap + 1] - start) if np.isnan(d) else time[c, lap - 1] + d
        if np.isnan(time[c, r["number_of_laps"]]) and isinstance(r["duration"], (int, float)):
            time[c, r["number_of_laps"]] = 1000 * r["duration"]

    leader_time = np.nanmin(np.where(np.isnan(time), np.inf, time), axis=0)
    neutral = _neutral_periods(_load(folder, "race_control"), start, leader_time[1:])
    # Some red flags are missing from the messages, but nothing else makes the leader's lap take this long.
    leader_lap = np.diff(leader_time)
    for lap in np.flatnonzero(leader_lap > 5 * np.median(leader_lap)):
        if not any(p == RED for p, _, _ in neutral):
            neutral.append((RED, leader_time[lap], leader_time[lap + 1]))

    def phase_at(ms):
        found = [p for p, first, last in neutral if first <= ms <= last]
        return max(found, default=GREEN)

    stints = sorted(_load(folder, "stints"), key=lambda s: s["stint_number"])
    entries = [(p["driver_number"], p["lap_number"]) for p in _load(folder, "pit") if p["lap_number"] is not None]
    compound, age, pits = (np.array(rows) for rows in zip(*(
        tyres([s for s in stints if s["driver_number"] == k], lane[c], [lap for number, lap in entries if number == k],
              results[c]["number_of_laps"]) for c, k in enumerate(numbers))))
    practice = long_runs(_load(folder, "practice_laps"), _load(folder, "practice_stints")) if has_practice(name) else []
    if meta.get("sprint", True) is True:
        raise RuntimeError(f"{name} comes from an older fetch.py: run it again to get what is missing")
    sets = OTHER_SETS.get(name, SPRINT_SETS if meta["sprint"] else SETS)
    earlier = [s for table in ("practice", "qualifying") if (folder / f"{table}_stints.json").exists()
               for s in _load(folder, f"{table}_stints")]
    earlier.sort(key=lambda s: (meta["before"].index(s["session_key"]), s["stint_number"]))
    sprint_laps, sprint_pit = (_load(folder, f"sprint_{t}") if meta["sprint"] else [] for t in ("laps", "pit"))
    returned = dict(zip(meta["practice"], RETURNED[sum(sets)]))

    def used(number):  # its stints before the race, session by session
        for session in meta["before"]:
            own = [s for s in earlier if (s["session_key"], s["driver_number"]) == (session, number)]
            yield from own if session != meta["sprint"] else driven(
                own, [l for l in sprint_laps if l["driver_number"] == number],
                [p["lap_number"] for p in sprint_pit if p["driver_number"] == number and p["lap_number"] is not None])

    left = np.array([sets_left(sets_before(list(used(k)), sets, returned), compound[c], age[c], pits[c])
                     for c, k in enumerate(numbers)])

    return Race(
        name=name, title=meta["title"], date=meta["date"], circuit=meta["circuit"], year=meta["year"], laps=total,
        codes=[drivers[k]["name_acronym"] for k in numbers],
        teams=[drivers[k]["team_name"] for k in numbers],
        grid=np.array([int(by_number.get(k, {}).get("grid", 0)) for k in numbers]),
        finish=np.array([r["position"] or i + 1 for i, r in enumerate(results)]),
        completed=np.array([r["number_of_laps"] for r in results]),
        retired=np.array([bool(r["dnf"] or r["dsq"] and r["number_of_laps"] < 0.9 * total) for r in results]),
        official_ms=np.array([round(1000 * r["duration"]) if isinstance(r["duration"], (int, float)) else 0
                              for r in results]),
        time=time, compound=compound, age=age, lane=lane, pits=pits, left=left,
        phase=np.array([[phase_at(t) if not np.isnan(t) else GREEN for t in car] for car in time]),
        leader_phase=np.array([phase_at(t) for t in leader_time]),
        neutral=neutral, practice=practice)


def names():
    """The downloaded races, oldest first."""
    found = [(json.loads(f.read_text(encoding="utf-8"))["date"], f.parent.name) for f in CACHE.glob("*/race.json")]
    return [name for _, name in sorted(found)]


if __name__ == "__main__":  # a check of every downloaded race
    # Passes: through the pit lane without a change of tyres. Changes: of tyres without a stop.
    print(f"{'race':26} cars laps  holes  largest error  stops  passes  changes  tyres?  neutral periods (first to last lap)")
    for name in names():
        r = load(name)
        done = np.arange(r.laps + 1)[None, :] <= r.completed[:, None]
        holes = int((done & np.isnan(r.time)).sum())
        timed = (r.official_ms > 0) & (r.completed == r.laps)
        error = np.abs(r.time[timed, r.laps] - r.official_ms[timed])
        unknown = int((done[:, 1:] & (r.compound[:, 1:] == UNKNOWN)).sum())
        other = (r.compound[:, 2:] != r.compound[:, 1:-1]) | (r.age[:, 2:] != r.age[:, 1:-1] + 1)
        changes = int((done[:, 2:] & other & ~r.pits[:, 1:-1]).sum())
        leader = np.nanmin(np.where(np.isnan(r.time), np.inf, r.time), axis=0)
        periods = " ".join(
            f"{'- VSC SC RED'.split()[p]}{np.searchsorted(leader, a)}-{np.searchsorted(leader, min(b, leader[-1]))}"
            for p, a, b in r.neutral)
        flags = ("wet " if r.wet else "") + periods
        print(f"{name:26} {len(r.codes):4} {r.laps:4} {holes:6} {np.nanmax(error, initial=0):14.0f} "
              f"{int(r.pits.sum()):6} {int((r.lane & ~r.pits).sum()):7} {changes:8} {unknown:7}  {flags}")
