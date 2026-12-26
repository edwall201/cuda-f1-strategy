"""Writes the parameters of races for the simulator: one file per race, with the state after each lap.

    python calibrate/fit.py                          every downloaded dry race without a red flag
    python calibrate/fit.py 2024_spain               only this race
    python calibrate/fit.py 2024_spain --lap 17 --out races/2024_spain.txt

What the file says about a lap comes from the races before this one, the practice sessions, and this race up to that lap.
"""

import argparse
import concurrent.futures
import os
import pathlib

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")  # many small problems: threads would only compete for the cores

import numpy as np
from scipy.stats import norm, t

import history
import model
import race_data as rd

LAPS_DIR = pathlib.Path(__file__).resolve().parent.parent / "races" / "laps"

NAMES = ["SOFT", "MEDIUM", "HARD"]
PHASES = {rd.GREEN: "green", rd.VSC: "vsc", rd.SC: "sc"}

# Constants from the 2023 season; docs/model.md says how each was found.
DRIFT = 0.4  # sigmas; how far the pace of a car over the rest of the race may be from its pace so far, beyond the fit
VSC_LOSS, SC_LOSS = 0.59, 0.69  # of a stop, relative to one under green
SC_CATCH = 17.0  # s per lap, by a car that closes up to the queue behind the safety car
STOP_CHOICE = (9.0, 38.0, 11.0)  # s; what teams count on top of a stop at half distance, the rise from start to finish,
#                                  and the extra time of a plan that makes it e times less likely
PLAN_SHIFT = (1.0, 5.0)  # laps; mean and sd of the difference between the stops made and planned
STOP_WINDOW = (0, 3, 6)  # laps
FOCUS_WINDOW = (0, 10, 22)  # the same for the car whose plans are compared
SC_AGE = {0.0: 4, 0.03: 4, 0.15: 6, 0.45: 8, 0.60: 12, 0.70: 18, 0.90: 25, 0.901: 100, 1.0: 100}  # laps, by chance
COVER = (4000, 5)  # ms, laps
WAKE = (4000, 0.15)  # ms behind another car, and the time that every ms closer costs
USED_TYRES = 0.6  # what a lap that tyres did before the race costs, against one in it
CASES = 20  # of the tyre wear, for each lap


def _ms(seconds):
    return int(round(1000 * float(seconds)))


def _quantiles(values):
    """level:value for a table, from the values at model.LEVELS."""
    levels = np.concatenate([[0.0], model.LEVELS[1:-1], [1.0]])
    return " ".join(f"{level:g}:{_ms(v)}" for level, v in zip(levels, values))


def _weights(pairs):
    return " ".join(f"{value}:{weight:g}" for value, weight in pairs)


def _pass_line(certain):
    """Any difference between 0 and `certain`, in s, is equally likely to be the one that it takes to pass."""
    if certain <= 30:
        return f"pass 0:0 1:{_ms(certain)}"
    return f"pass 0:0 {30 / certain:.4f}:30000 1:30000"  # the table ends at 32.767 s


def raced(r):
    """What the cars did in the end. It is there to be compared with, and nothing in the simulator depends on it."""
    lines = ["# What happened, for comparison: place, or out, and the stops, with the laps that the tyres had done before."]
    for c, code in enumerate(r.codes):
        stops = []
        for lap in np.flatnonzero(r.pits[c]):
            if lap < r.completed[c]:
                compound, laps_done = r.compound[c, lap + 1], r.age[c, lap + 1]
                tyres = NAMES[compound] if compound < len(NAMES) else "UNKNOWN"
                stops.append(f"{lap} {tyres}" + (f":{laps_done}" if laps_done > 0 else ""))
        lines.append(" ".join([f"raced {code} {'out' if r.retired[c] else r.finish[c]}", *stops]))
    return lines


def header(r, past):
    events, delays = past.events(), past.stop_delays
    # Teams do not stop on the very lap of the plan, and react to the car behind. But where a race has rules of its own, the
    # other plans could break them, and the forecasts are better without that.
    strict = r.name in rd.MOST_LAPS or r.name in rd.LEAST_STOPS
    shifts = [(0, 1)] if strict else [
        (n, round(norm.pdf((n - PLAN_SHIFT[0]) / PLAN_SHIFT[1]), 4)) for n in range(-14, 17)]
    lines = [
        "# Made by calibrate/fit.py from public timing data (OpenF1, Jolpica). Unofficial, not associated with Formula 1.",
        f"race {r.name}", f"title {r.title}", f"date {r.date[:10]}", f"laps {r.laps}", "", *raced(r), "",
        "# Times in ms. Tables are given as level:value (quantiles) or as value:weight.",
        f"pit_delay {_quantiles(np.minimum(delays - delays[0], 32.0))}  # on top of the fastest stop",
        f"plan_shift {_weights(shifts)}",
        f"sc_laps {_weights(events['sc_laps'])}",
        f"vsc_laps {_weights(events['vsc_laps'])}",
        f"spans {events['retire_span']} {events['sc_span']} {events['vsc_span']}  # laps: retirement (of an average car), "
        "safety car, VSC",
        f"per_retirement {events['sc_per_retirement']} {events['vsc_per_retirement']}  # of 256: safety car, VSC",
        f"follow_gap {_ms(model.FOLLOW_GAP)} {_ms(model.FOLLOW_GAP)} 450  # green, VSC, safety car",
        f"wake {WAKE[0]} {round(256 * WAKE[1])}  # how far it reaches; of 256, what every ms closer costs",
        f"stop_window {' '.join(map(str, STOP_WINDOW))}",
        f"focus_window {' '.join(map(str, FOCUS_WINDOW))}",
        "sc_age " + " ".join(f"{chance:g}:{age}" for chance, age in SC_AGE.items()),
        f"stop_choice {' '.join(str(_ms(v)) for v in STOP_CHOICE)}  # at half distance, rise over the race, spread",
        f"sc_catch {_ms(SC_CATCH)}",
        f"cover {COVER[0]} {0 if strict else COVER[1]}",
        f"used_tyres {round(256 * USED_TYRES)}  # of 256: what a lap before the race makes tyres slower, against one in it"]
    if r.name in rd.MOST_LAPS:
        lines.append(f"most_laps {rd.MOST_LAPS[r.name]}  # a rule of this race: what a set of tyres may do")
    return lines


def wear_cases(fit):
    """[case][compound] Versions of the wear that are all as likely, in s per lap, from about the least to the most.

    The errors of the estimates were distributed as Student's t with 5 degrees of freedom: large ones are more common
    than in a normal distribution. Here are its quantiles along three axes: the first is for all compounds together, the
    others are for differences between them, in orders that spread the cases evenly."""
    n = np.arange(CASES)
    along = t.ppf((np.array([n, (3 * n + 4) % CASES, (7 * n + 3) % CASES]) + 0.5) / CASES, 5)
    axes = np.array([[1, 1, 1], [1, -1, 0], [1, 1, -2]]) / np.sqrt([[3], [2], [6]])
    variances, directions = np.linalg.eigh(fit.wear_cov)
    root = directions * np.sqrt(np.maximum(variances, 0)) @ directions.T
    return np.clip(fit.wear + (root @ axes.T @ along).T, 0.001, 0.255)


def after_lap(r, past, lap, prior=None):
    """The part of the file about one lap, from the laps up to it."""
    prior = prior or past.lap_time_prior(r)
    fit = model.fit_laps(r, prior, lap)
    losses = model.stop_losses(r, fit, lap)
    green, after_line = past.pit_loss(r.circuit, losses)
    loss = [green, green * VSC_LOSS, green * SC_LOSS]

    phase, count = r.leader_phase[lap], 0
    if phase in (rd.VSC, rd.SC):
        while count < lap and r.leader_phase[lap - count] == phase:
            count += 1
    ahead = fit.ahead
    offset = ahead.offset - ahead.offset.min()
    lines = ["", f"lap {lap}", f"phase {PHASES[phase]} {count}",
             f"lap_noise {_quantiles(fit.sigma * past.noise())}",
             _pass_line(past.passing(r.circuit, model.passing_tries(r, fit, lap))),
             f"pit_loss {' '.join(str(_ms(v + past.stop_delays[0])) for v in loss)}  # green, VSC, safety car",
             f"stop_cost {_ms(green)}"]
    for c, life in enumerate(past.tyre_life()):
        lines.append(f"tyre {NAMES[c]} {_ms(offset[c])} {max(1, _ms(ahead.wear[c]))} {round(life * r.laps)}")
    lines.append("# The wear may be different. These cases are all as likely; the n-th numbers belong together.")
    lines += [f"wear_cases {name} {' '.join(str(_ms(v)) for v in wear)}"
              for name, wear in zip(NAMES, wear_cases(ahead).T)]

    leader = np.nanmin(r.time[:, lap])
    retire_span = dict(zip(r.order(lap), past.retire_spans(len(r.codes))))
    lines.append("# car, gap, tyres and their laps, compounds used, pace, its uncertainty, retires once in this many laps")
    lines.append(f"# sets: the laps on the best two sets that it has left, of softs, mediums and hards; {rd.NO_SET}: none")
    for c in np.argsort([g or 99 for g in r.grid], kind="stable"):  # in order of the starting grid
        if np.isnan(r.time[c, lap]):
            lines.append(f"car {r.codes[c]} out")
            continue
        gap, compound, age = (r.time[c, lap] - leader) / 1000, r.compound[c, lap], r.age[c, lap] + 1
        if r.pits[c, lap]:  # it is in the pit lane, with a part of the loss still to come
            gap += after_line * loss[phase]
            compound, age = r.compound[c, lap + 1], r.age[c, lap + 1]
        used = set(r.compound[c, 1:lap + 1]) | {compound}
        sd = np.hypot(fit.pace_se[c], DRIFT * fit.sigma)
        lines.append(f"car {r.codes[c]} {_ms(gap)} {NAMES[compound]} {age} {len(used)} {_ms(ahead.pace[c])} {_ms(sd)} "
                     f"{round(retire_span[c])}")
        lines.append(f"sets {r.codes[c]} {' '.join(map(str, r.left[c, lap].ravel()))}")
        least_stops = rd.LEAST_STOPS.get(r.name, 0) - r.pits[c, :lap + 1].sum()
        if least_stops > 0:
            lines.append(f"least_stops {r.codes[c]} {least_stops}")
    return lines


def write(name, laps=None, out=None):
    r = rd.load(name)
    past = history.History(history.load_summaries(), r.date)
    prior = past.lap_time_prior(r)
    lines = header(r, past)
    for lap in laps or range(1, r.laps):
        lines += after_lap(r, past, lap, prior)
    out = pathlib.Path(out) if out else LAPS_DIR / f"{name}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("races", nargs="*")
    parser.add_argument("--lap", type=int, help="only this lap")
    parser.add_argument("--out", help="the file to write, for a single race")
    args = parser.parse_args()
    dry = {s["name"]: s["dry"] for s in history.load_summaries()}
    names = args.races or [name for name in dry if dry[name]]
    for name in names:
        if name not in dry:
            parser.error(f"{name} has not been downloaded: run fetch.py")
        if not dry[name]:
            parser.error(f"{name} was wet or had a red flag, which the simulator does not know")
    if args.out and len(names) != 1:
        parser.error("--out needs a single race")
    laps = [args.lap] if args.lap else None
    if len(names) == 1:
        write(names[0], laps, args.out)
        return
    with concurrent.futures.ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
        for done in pool.map(write, names, [laps] * len(names)):
            print(done, flush=True)


if __name__ == "__main__":
    main()
