"""Tests of the calibration: fits simulated races, whose parameters are known, and checks that a fit does not look ahead.

    python tests/test_fit.py build/f1_forecast

The simulator plays a race with parameters made up here, this script turns it into timing data like that of a real race,
and calibrate/ has to find the parameters again.
"""

import copy
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "calibrate"))

import fit  # noqa: E402  first: it limits the threads of numpy

import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

import history  # noqa: E402
import model  # noqa: E402
import race_data as rd  # noqa: E402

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
    return rd.Race(
        name=f"made_up_{number}", title="Made up", date=f"2024-01-{number + 1:02}", circuit="Nowhere", year=2024, laps=LAPS,
        codes=[f"C{c:02}" for c in range(CARS)], teams=[f"T{c // 2}" for c in range(CARS)], grid=np.arange(1, CARS + 1),
        finish=np.argsort(np.argsort(time[:, LAPS])) + 1, completed=np.full(CARS, LAPS), retired=np.zeros(CARS, bool),
        official_ms=time[:, LAPS], time=time, compound=compound, age=age, lane=pits.copy(), pits=pits,
        phase=np.zeros(shape, int), leader_phase=np.zeros(LAPS + 1, int), neutral=[]), pace


def without_future(r, lap):
    """The race as it was known at the end of the lap: everything later is erased."""
    q = copy.deepcopy(r)
    in_lane = r.pits[:, lap]  # its new tyres can be seen
    q.time[:, lap + 1:] = np.nan
    q.compound[:, lap + 2:], q.age[:, lap + 2:] = rd.UNKNOWN, -1
    q.compound[~in_lane, lap + 1], q.age[~in_lane, lap + 1] = rd.UNKNOWN, -1
    q.lane[:, lap + 1:] = q.pits[:, lap + 1:] = False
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
    test_lap_times(spread)
    test_passing(close)
    test_no_look_ahead(close[2.5])
    print(f"\n{'FAILED' if failures else 'OK'} ({failures} failure{'' if failures == 1 else 's'})")
    sys.exit(failures > 0)


if __name__ == "__main__":
    main()
