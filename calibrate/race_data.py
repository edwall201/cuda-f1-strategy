"""One race as tables with a row per car and a column per lap, built from the files that fetch.py downloaded."""

import dataclasses
import datetime
import json
import pathlib

import numpy as np

CACHE = pathlib.Path(__file__).resolve().parent / "cache"

SOFT, MEDIUM, HARD, WET, UNKNOWN = 0, 1, 2, 3, 4
COMPOUNDS = {"SOFT": SOFT, "MEDIUM": MEDIUM, "HARD": HARD, "INTERMEDIATE": WET, "WET": WET}
GREEN, VSC, SC, RED = 0, 1, 2, 3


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
    retired: np.ndarray      # did not finish
    official_ms: np.ndarray  # race time for the cars on the lead lap, otherwise 0
    # [car][lap], lap 0 being the start. NaN where the car did not complete the lap.
    time: np.ndarray         # ms from the start to the end of the lap
    compound: np.ndarray     # the tyres of the lap
    age: np.ndarray          # laps those tyres had done before it
    pits: np.ndarray         # the car came in at the end of the lap
    phase: np.ndarray        # GREEN, VSC, SC or RED when the car reached the end of the lap
    lane_ms: np.ndarray      # time in the pit lane, NaN when unknown
    # [lap]
    leader_phase: np.ndarray  # the phase when the leader reached the end of the lap
    neutral: list             # (phase, first ms, last ms) of each safety car, VSC and red flag period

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


def load(name):
    folder = CACHE / name
    meta = _load(folder, "race")
    results = [r for r in _load(folder, "session_result") if not r["dns"] and (r["number_of_laps"] or 0) > 0]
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
    # The out-lap flags agree with the pit table, which is empty for the first races of 2023.
    pits = np.zeros((n, total + 1), dtype=bool)
    for l in _load(folder, "laps"):
        if l["driver_number"] in row and l["lap_number"] <= total:
            c = row[l["driver_number"]]
            if l["lap_duration"] is not None:
                duration[c, l["lap_number"]] = round(1000 * l["lap_duration"])
            if l["date_start"] is not None:
                began[c, l["lap_number"]] = _seconds(l["date_start"])
            if l["is_pit_out_lap"] and l["lap_number"] >= 2:
                pits[c, l["lap_number"] - 1] = True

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

    compound = np.full((n, total + 1), UNKNOWN)
    age = np.full((n, total + 1), -1)
    for s in sorted(_load(folder, "stints"), key=lambda s: s["stint_number"]):
        if s["driver_number"] not in row or s["lap_start"] is None or s["lap_end"] is None:
            continue
        c = row[s["driver_number"]]
        first = max(1, s["lap_start"])
        if first >= 2 and not pits[c, first - 1]:  # in some races the stints are a lap off
            near = [lap for lap in (first, first - 2) if 1 <= lap <= total and pits[c, lap]]
            first = near[0] + 1 if near else first
        # Up to the end of the race: the next stint overwrites its part.
        laps = np.arange(first, total + 1)
        compound[c, laps] = COMPOUNDS.get(s["compound"], UNKNOWN)
        age[c, laps] = (s["tyre_age_at_start"] or 0) + laps - first
    lane = np.full((n, total + 1), np.nan)
    for p in _load(folder, "pit"):
        if p["driver_number"] in row and p["lap_number"] is not None and 1 <= p["lap_number"] <= total:
            if p["pit_duration"] is not None:
                lane[row[p["driver_number"]], p["lap_number"]] = 1000 * p["pit_duration"]

    return Race(
        name=name, title=meta["title"], date=meta["date"], circuit=meta["circuit"], year=meta["year"], laps=total,
        codes=[drivers[k]["name_acronym"] for k in numbers],
        teams=[drivers[k]["team_name"] for k in numbers],
        grid=np.array([int(by_number.get(k, {}).get("grid", 0)) for k in numbers]),
        finish=np.array([r["position"] or i + 1 for i, r in enumerate(results)]),
        completed=np.array([r["number_of_laps"] for r in results]),
        retired=np.array([bool(r["dnf"] or r["dsq"]) for r in results]),
        official_ms=np.array([round(1000 * r["duration"]) if isinstance(r["duration"], (int, float)) else 0
                              for r in results]),
        time=time, compound=compound, age=age, pits=pits,
        phase=np.array([[phase_at(t) if not np.isnan(t) else GREEN for t in car] for car in time]),
        lane_ms=lane,
        leader_phase=np.array([phase_at(t) for t in leader_time]),
        neutral=neutral)


def names():
    """The downloaded races, oldest first."""
    found = [(json.loads(f.read_text(encoding="utf-8"))["date"], f.parent.name) for f in CACHE.glob("*/race.json")]
    return [name for _, name in sorted(found)]


if __name__ == "__main__":  # a check of every downloaded race
    print(f"{'race':26} cars laps  holes  largest error  stops  tyres?  neutral periods (first to last lap)")
    for name in names():
        r = load(name)
        done = np.arange(r.laps + 1)[None, :] <= r.completed[:, None]
        holes = int((done & np.isnan(r.time)).sum())
        timed = (r.official_ms > 0) & (r.completed == r.laps)
        error = np.abs(r.time[timed, r.laps] - r.official_ms[timed])
        unknown = int((done[:, 1:] & (r.compound[:, 1:] == UNKNOWN)).sum())
        leader = np.nanmin(np.where(np.isnan(r.time), np.inf, r.time), axis=0)
        periods = " ".join(
            f"{'- VSC SC RED'.split()[p]}{np.searchsorted(leader, a)}-{np.searchsorted(leader, min(b, leader[-1]))}"
            for p, a, b in r.neutral)
        flags = ("wet " if r.wet else "") + periods
        print(f"{name:26} {len(r.codes):4} {r.laps:4} {holes:6} {np.nanmax(error, initial=0):14.0f} "
              f"{int(r.pits.sum()):6} {unknown:7}  {flags}")
