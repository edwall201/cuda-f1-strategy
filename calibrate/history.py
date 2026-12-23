"""What the races before a given one say about it: the tyres, the pit lane and the passing on this circuit, the form of
the drivers, and how often things go wrong."""

import json

import numpy as np
from scipy import optimize
from scipy.stats import norm

import model
import race_data as rd

SUMMARIES = rd.CACHE / "summaries.json"

# What stands in for history before there is much of it. These are the values of 2023, the season that every constant
# of the calibration comes from; the later seasons are for validation.
GREEN_LOSS = 23.0  # s
AFTER_LINE = 0.75  # share of the loss that comes after the line at the end of the in-lap
NOISE = np.array([-4.2, -2.6, -1.5, -1.1, -0.57, 0.07, 0.80, 1.8, 2.8, 5.1, 6.8, 11.0])  # at model.LEVELS, in sigmas
DELAYS = np.array([-3.5, -2.8, -1.8, -1.5, -0.8, 0.0, 1.3, 4.5, 8.5, 15.0, 22.0, 32.0])  # at model.LEVELS, in s
LIFE = (0.45, 0.55, 0.70)  # share of the race distance that 95% of the stints stay below

PASS_KNOTS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 9.0])  # s
PASS_WEIGHTS = np.array([0.08, 0.01, 0.10, 0.45, 0.14, 0.01, 0.01, 0.10, 0.10])[1:] / 0.92
PASS_NOISE = 0.53  # s; sd of the difference between the laps of two cars


def load_summaries(rebuild=False):
    """model.summarize() of every downloaded race, oldest first, kept in a file."""
    names = rd.names()
    known = {}
    if SUMMARIES.exists() and not rebuild:
        known = {s["name"]: s for s in json.loads(SUMMARIES.read_text(encoding="utf-8"))}
    if any(n not in known for n in names):
        known.update({n: model.summarize(rd.load(n)) for n in names if n not in known})
        SUMMARIES.write_text(json.dumps([known[n] for n in names], default=float), encoding="utf-8")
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


def _pass_basis():
    """[bin of the overlap][piece of the threshold] chance that the overlap, plus the noise of the two laps, exceeds a
    threshold drawn evenly from the piece."""
    x = 0.5 * (model.PASS_BINS[1:] + model.PASS_BINS[:-1])[:, None]
    a, b = PASS_KNOTS[:-1], PASS_KNOTS[1:]

    def g(z):
        return z * norm.cdf(z) + norm.pdf(z)

    return np.clip(PASS_NOISE / (b - a) * (g((x - a) / PASS_NOISE) - g((x - b) / PASS_NOISE)), 1e-9, 1 - 1e-9)


PASS_BASIS = _pass_basis()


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

    def tyres(self, circuit):
        """Prior means and sds of wear and offset by compound."""
        wear, offset = np.zeros(3), np.zeros(3)
        for c in range(3):
            used = [s for s in self.dry if s["tyre_laps"][c] >= 100]
            wear[c] = (3 * model.WEAR[c] + sum(s["wear"][c] for s in used)) / (3 + len(used))
            offset[c] = (3 * model.OFFSET[c] + sum(s["offset"][c] for s in used)) / (3 + len(used))

        def shift(s):  # a rough track wears all compounds more
            laps = np.array(s["tyre_laps"], float)
            return float((laps * (np.array(s["wear"]) - wear)).sum() / laps.sum())

        shift_here = self._circuit_effect(circuit, shift)
        sd = 0.020 if self.at(circuit) else 0.026
        offset[rd.MEDIUM] = 0.0
        return np.maximum(wear + shift_here, 0.005), np.full(3, sd), offset, np.full(3, 0.18)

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
        wear, wear_sd, offset, offset_sd = self.tyres(r.circuit)
        trend, trend_sd = self.trend(r.circuit)
        pace, pace_sd = self.pace(r.codes, r.teams, r.grid)
        return model.Prior(pace=pace, pace_sd=pace_sd, wear=wear, wear_sd=wear_sd, offset=offset, offset_sd=offset_sd,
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

    def stop_delays(self):
        """How the losses of the stops spread around the median of their race, in s, at model.LEVELS."""
        delays = [loss - np.median([x for x, _ in s["losses"]])
                  for s in self.dry if len(s["losses"]) >= 8 for loss, _ in s["losses"]]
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

    def passing(self, circuit, today):
        """The distribution of the overlap that it takes to pass, as [(chance, s)]. Its shape is that of all races; how
        often a big enough overlap leads to a pass depends on the circuit. The chances may end below 1: on some laps
        nothing is enough."""
        tries = sum((np.array(s["tries"]) for s in self.dry), np.zeros(len(PASS_BASIS)))
        passes = sum((np.array(s["passes"]) for s in self.dry), np.zeros(len(PASS_BASIS)))
        # Start from 2023, as good as two races, and look for the maximum of the likelihood by EM.
        prior = PASS_BASIS @ PASS_WEIGHTS
        tries, passes = tries + 1000 / len(prior), passes + 1000 / len(prior) * prior
        weights = PASS_WEIGHTS.copy()
        for _ in range(300):
            p = PASS_BASIS @ weights
            weights *= ((passes / p) @ PASS_BASIS + ((tries - passes) / (1 - p)) @ (1 - PASS_BASIS)) / tries.sum()

        here = [(np.array(s["tries"]), np.array(s["passes"])) for s in self.at(circuit)] + [today]
        n, k = sum(t for t, _ in here), sum(p for _, p in here)
        p = PASS_BASIS @ weights

        def loss(v):  # with a log-normal prior for the factor of the circuit
            q = np.clip(np.exp(v) * p, 1e-9, 1 - 1e-9)
            return -(k * np.log(q) + (n - k) * np.log(1 - q)).sum() + 0.5 * (v / 0.5) ** 2

        factor = np.exp(optimize.minimize_scalar(loss, bounds=(-3.0, 0.7), method="bounded").x)
        out = [(0.0, PASS_KNOTS[0])]
        for weight, first, last in zip(weights, PASS_KNOTS, PASS_KNOTS[1:]):
            if weight < 0.002:  # EM never quite reaches 0
                continue
            if first > out[-1][1]:
                out.append((out[-1][0], first))
            out.append((min(1.0, out[-1][0] + factor * weight), last))
        return out

    # Events

    def events(self):
        """Laps per event, what retirements bring out, and how long that lasts."""
        races = self.all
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
