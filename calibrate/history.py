"""What the races before a given one say about it: the tyres, the pit lane and the passing on this circuit, the form of
the drivers, and how often things go wrong."""

import functools
import hashlib
import json
import pathlib

import numpy as np
from scipy import optimize

import model
import race_data as rd

SUMMARIES = rd.CACHE / "summaries.json"

# What stands in for history before there is much of it. These are the values of 2023, the season that the constants of
# the calibration come from; the later seasons are for validation. Only those of the tyre wear below also use 2024.
GREEN_LOSS = 23.0  # s
AFTER_LINE = 0.75  # share of the loss that comes after the line at the end of the in-lap
NOISE = np.array([-4.2, -2.6, -1.5, -1.1, -0.57, 0.07, 0.80, 1.8, 2.8, 5.1, 6.8, 11.0])  # at model.LEVELS, in sigmas
DELAYS = np.array([-3.5, -2.8, -1.8, -1.5, -0.8, 0.0, 1.3, 4.5, 8.5, 15.0, 22.0, 32.0])  # at model.LEVELS, in s
LIFE = (0.45, 0.55, 0.70)  # share of the race distance that 95% of the stints stay below

# A rough track, or a hot one, wears all compounds more. So the wear of the three is above or below what is usual
# together, by this share (sd), and each on its own by this many s per lap.
TRACK_WEAR, OWN_WEAR = 0.35, 0.015
# In the long runs of practice the lap times rise faster than in a race, where the drivers save the tyres: by how much,
# in s per lap, and how far one weekend is from that.
PRACTICE_EXCESS, PRACTICE_NOISE = 0.050, 0.055

PASS_ANYWAY = 0.002  # chance per lap, because the car ahead makes a mistake; the simulator has slow laps for that


def load_summaries():
    """model.summarize() of every downloaded race, oldest first. They are kept in a file for as long as the code and the
    constants that make them stay the same, and until practice sessions are there that were not before. Call this before
    starting worker processes, or each of them will make the file."""
    names = rd.names()
    constants = repr({name: value for name, value in vars(model).items() if name.isupper()}).encode()
    code = hashlib.sha256(b"".join(pathlib.Path(m.__file__).read_bytes() for m in (model, rd)) + constants).hexdigest()
    known = {}
    if SUMMARIES.exists():
        kept = json.loads(SUMMARIES.read_text(encoding="utf-8"))
        if isinstance(kept, dict) and kept["code"] == code:
            known = {s["name"]: s for s in kept["races"] if s["with_practice"] == rd.has_practice(s["name"])}
    if any(n not in known for n in names):
        known.update({n: model.summarize(rd.load(n)) | {"with_practice": rd.has_practice(n)}
                      for n in names if n not in known})
        partial = SUMMARIES.with_suffix(".partial")
        partial.write_text(json.dumps({"code": code, "races": [known[n] for n in names]}, default=float), encoding="utf-8")
        partial.replace(SUMMARIES)
    summaries = [known[n] for n in names]
    _add_pace_rows(summaries)
    return summaries


def _place(start, field):
    """Starting position from -0.5 (pole) to 0.5; 0 stands for a start from the pit lane."""
    return ((start or field) - 0.5) / field - 0.5


def _form(races, code, team):
    """The driver's pace in the latest of these races, relative to the median car; a newcomer gets the team's."""
    for match in (lambda c, v: c == code, lambda c, v: v[3] == team):
        values = []
        for s in reversed(races):
            values += [v[0] for c, v in s["pace"].items() if match(c, v)]
            if len(values) >= 5:
                break
        if values:
            w = 0.85 ** np.arange(len(values))
            return float((w * values).sum() / w.sum())
    return None


def _add_pace_rows(summaries):
    """To each dry race (pace, 1, starting place, form) of its drivers, to learn how well the last two predict pace."""
    dry = [s for s in summaries if s["dry"]]
    for k, s in enumerate(dry):
        before = [t for t in dry[:k] if t["year"] == s["year"]]
        s["pace_rows"] = [(pace, 1.0, _place(start, len(s["pace"])), _form(before, code, team))
                          for code, (pace, se, start, team) in s["pace"].items() if se < 0.25 and pace < 2.5]


def _pass_certain(tries, usual, sd):
    """The difference between two laps, in s, with which a pass is certain, by these tries (model.passing_tries), if its
    logarithm is normally distributed around that of `usual` before we look at them."""
    if not tries:
        return usual
    faster, lead, passed = np.array(tries, dtype=float).T
    passed = passed > 0

    def loss(v):
        p = np.minimum(model.pass_chance(faster, lead, usual * np.exp(v)) + PASS_ANYWAY, 0.999)
        return 0.5 * (v / sd) ** 2 - np.log(p[passed]).sum() - np.log(1 - p[~passed]).sum()

    return usual * float(np.exp(optimize.minimize_scalar(loss, bounds=(-2.0, 4.0), method="bounded").x))


class History:
    def __init__(self, summaries, date):
        self.all = [s for s in summaries if s["date"] < date]
        self.dry = [s for s in self.all if s["dry"]]
        self.season = [s for s in self.dry if s["year"] == int(date[:4])]

    def at(self, circuit):
        return [s for s in self.dry if s["circuit"] == circuit]

    def _circuit_effect(self, circuit, value):
        """Mean of value(s) over the races here, shrunk towards 0."""
        shifts = [value(s) for s in self.at(circuit)]
        return sum(shifts) / (len(shifts) + 1.0)

    # Lap times

    @functools.cached_property
    def practice_excess(self):
        """How much faster the lap times rose in practice than in the race, in s per lap."""
        found = [slope - s["trend"] - s["wear"][c] for s in self.dry for c, (slope, se) in enumerate(zip(*s["practice"]))
                 if se < 0.06 and s["tyre_laps"][c] >= 100]
        return (5 * PRACTICE_EXCESS + float(np.clip(found, -0.1, 0.2).sum())) / (5 + len(found))

    def tyres(self, r):
        """What to expect of the tyres: mean and covariance of the wear, and mean and sd of the offset, by compound."""
        wear, offset = np.zeros(3), np.zeros(3)
        for c in range(3):
            used = [s for s in self.dry if s["tyre_laps"][c] >= 100]
            wear[c] = (3 * model.WEAR[c] + sum(s["wear"][c] for s in used)) / (3 + len(used))
            offset[c] = (3 * model.OFFSET[c] + sum(s["offset"][c] for s in used)) / (3 + len(used))

        def rough(s):  # how much more the tyres wore in that race than usual: 0.2 is 20% more
            weight = np.array(s["tyre_laps"], float) * wear
            return float((weight * (np.array(s["wear"]) - wear)).sum() / (weight * wear).sum())

        here = wear * max(0.1, 1.0 + self._circuit_effect(r.circuit, rough))
        cov = TRACK_WEAR**2 * np.outer(wear, wear) + OWN_WEAR**2 * np.eye(3)
        slope, se = model.practice_slopes(r.practice)
        fuel = self.trend(r.circuit)[0] * np.mean([time.mean() for _, _, time in r.practice] or [0.0]) / r.laps
        for c in np.flatnonzero(se < 0.08):  # one more observation of the wear, and through it of the track
            gain = cov[c] / (cov[c, c] + se[c]**2 + PRACTICE_NOISE**2)
            here = here + gain * (slope[c] - fuel - self.practice_excess - here[c])
            cov = cov - np.outer(gain, cov[c])
        offset[rd.MEDIUM] = 0.0
        return np.maximum(here, 0.005), cov, offset, np.full(3, 0.18)

    def trend(self, circuit):
        def ratio(s):
            return s["trend"] * s["laps"] / s["base"]

        mean = (3 * model.TREND + sum(ratio(s) for s in self.dry)) / (3 + len(self.dry))
        return mean + self._circuit_effect(circuit, lambda s: ratio(s) - mean), 0.008

    def sigma(self, circuit):
        mean = (3 * model.SIGMA + sum(s["sigma"] for s in self.dry)) / (3 + len(self.dry))
        return mean + self._circuit_effect(circuit, lambda s: s["sigma"] - mean)

    def noise(self):
        """How laps in clear air spread around their expectation, in sigmas, at model.LEVELS."""
        laps = [2000] + [s["clear_laps"] for s in self.dry]
        return np.average([NOISE] + [s["noise"] for s in self.dry], axis=0, weights=laps)

    def pace(self, codes, teams, grid):
        """Expected pace relative to the median car, and its uncertainty, from the starting grid and recent form."""
        def regress(rows, default):
            if len(rows) < 100:
                return np.array(default), 0.45
            a = np.array(rows)
            b = np.linalg.lstsq(a[:, 1:], a[:, 0], rcond=None)[0]
            return b, float(np.std(a[:, 0] - a[:, 1:] @ b))

        rows = [row for s in self.dry for row in s["pace_rows"]]
        b_form, sd_form = regress([row for row in rows if row[3] is not None], [0.05, 0.5, 0.6])
        b_grid, sd_grid = regress([row[:3] for row in rows], [0.05, 1.6])
        mean, sd = np.zeros(len(codes)), np.zeros(len(codes))
        for i, (code, team, start) in enumerate(zip(codes, teams, grid)):
            place = _place(start, len(codes))
            form = _form(self.season, code, team)
            if form is None:
                mean[i], sd[i] = b_grid @ [1.0, place], sd_grid
            else:
                mean[i], sd[i] = b_form @ [1.0, place, form], sd_form
        return mean, sd

    def lap_time_prior(self, r):
        wear, wear_cov, offset, offset_sd = self.tyres(r)
        trend, trend_sd = self.trend(r.circuit)
        pace, pace_sd = self.pace(r.codes, r.teams, r.grid)
        return model.Prior(pace=pace, pace_sd=pace_sd, wear=wear, wear_cov=wear_cov, offset=offset, offset_sd=offset_sd,
                           trend=trend, trend_sd=trend_sd, sigma=self.sigma(r.circuit))

    # Stops

    def pit_loss(self, circuit, today):
        """Median loss of a stop under green, in s, and the share of it that comes after the line, from the last two
        races here and the stops of today, which count double."""
        races = [s["losses"] for s in self.dry]
        typical = [np.median([loss for loss, _ in stops]) for stops in races if len(stops) >= 8]
        stops = [stop for s in self.at(circuit)[-2:] for stop in s["losses"]] + 2 * list(today)
        if len(stops) < 12:
            loss = float(np.mean(typical)) if len(typical) >= 5 else GREEN_LOSS
            stops = stops + 3 * [(loss, AFTER_LINE * loss)]
        loss, after = np.median(np.array(stops), axis=0)
        return float(loss), float(np.clip(after / loss, 0.0, 1.0))

    @functools.cached_property
    def stop_delays(self):
        """How the losses of the stops spread around the median of their race, in s, at model.LEVELS."""
        delays = []
        for s in self.dry:
            if len(s["losses"]) >= 8:
                losses = np.array(s["losses"])[:, 0]
                delays += list(losses - np.median(losses))
        found = np.quantile(delays, model.LEVELS) if delays else DELAYS
        return (100 * DELAYS + len(delays) * found) / (100 + len(delays))

    def tyre_life(self):
        """By compound, the share of the race distance that 95% of the stints stay below."""
        out = []
        for c in range(3):
            shares = [n / s["laps"] for s in self.dry for k, n in s["stints"] if k == c]
            found = np.quantile(shares, 0.95) if shares else LIFE[c]
            out.append(float((30 * LIFE[c] + len(shares) * found) / (30 + len(shares))))
        return out

    # Traffic

    @functools.cached_property
    def _usual_pass(self):
        return _pass_certain([t for s in self.dry[-20:] for t in s["tries"]], model.PASS_CERTAIN, 0.3)

    def passing(self, circuit, today):
        """How much faster a car's lap must be than that of the next car to pass it for sure, in s. The last 20 races tell
        what is usual; the races here, and the tries of today, how much this circuit differs."""
        return _pass_certain([t for s in self.at(circuit) for t in s["tries"]] + list(today), self._usual_pass, 0.5)

    # Events

    def retire_spans(self, field):
        """For the leader, the second, ... of a field: a car in this position retires once in how many laps?"""
        retirements = 2 + sum(s["retirements"] for s in self.dry)
        # How many laps in the lead have the same risk as all the laps that the cars did?
        laps = sum(np.cumsum(model.retire_risk(s["field"]))[np.array(s["running"]) - 1].sum() for s in self.dry)
        return (2 * 1400 + laps) / retirements / model.retire_risk(field)

    def events(self):
        """Laps per event, what retirements bring out, and how long that lasts. As everything here, this is about races
        that stay dry and are not stopped: over all races there is a safety car every 100 laps instead of every 120."""
        races = self.dry
        car_laps = 2 * 650 + sum(s["car_laps"] for s in races)
        retirements = 2 + sum(s["retirements"] for s in races)
        laps = sum(s["laps"] for s in races)
        starts = np.array([s["starts"] for s in races]).reshape(-1, 2).sum(axis=0)  # VSC, safety car
        caused = np.array([s["brought_out"] for s in races]).reshape(-1, 2).sum(axis=0)
        others = starts - caused
        lasted = {rd.VSC: {1: 2, 2: 2, 3: 1}, rd.SC: {3: 2, 4: 2, 5: 1, 6: 1}}
        for s in races:
            for phase, first, count in s["neutral"]:
                if first + count <= s["laps"]:  # not cut short by the finish
                    lasted[phase][count] = lasted[phase].get(count, 0) + 1
        return {
            "retire_span": round(car_laps / retirements),
            "vsc_span": round((3 * 400 + laps) / (3 + others[0])),
            "sc_span": round((3 * 200 + laps) / (3 + others[1])),
            "vsc_per_retirement": round(256 * (2 + caused[0]) / (20 + retirements)),
            "sc_per_retirement": round(256 * (4 + caused[1]) / (20 + retirements)),
            "vsc_laps": sorted(lasted[rd.VSC].items()), "sc_laps": sorted(lasted[rd.SC].items())}
