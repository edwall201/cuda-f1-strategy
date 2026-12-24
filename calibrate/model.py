"""The statistics behind the race files: a regression for lap times, and what one race says about everything else.

Nothing here looks ahead: with `upto`, only the laps up to that one count.
"""

import dataclasses
import math

import numpy as np
from scipy.special import ndtr

import race_data as rd

FOLLOW_GAP = 0.7  # s; the median gap across the line of a car that is stuck behind another
TRAFFIC = 2.0     # s; closer than this to the car ahead, a lap says only that the car's own pace is not slower
REPAIR = 90.0     # s; a stop that costs more is a repair, which puts the car out of the race

# Where the regression starts from when there is no history, in seconds: soft, medium, hard.
WEAR = np.array([0.095, 0.070, 0.050])
OFFSET = np.array([-0.25, 0.0, 0.20])
TREND = -0.033  # change of the lap time per lap, times laps / lap time: fuel burns off and the track gets faster
SIGMA = 0.28

# The whole field gets faster and slower together, to save tyres or because the wind turns. That is a random walk, with
# steps of this many seconds from lap to lap, and a little that lasts for one lap only.
FIELD_STEP, FIELD_LAP = 0.15, 0.05
WEAR_CHANGE = 0.015  # s per lap; how far the wear of a compound in the laps to come is from that in the laps so far

RETIRE_RISE = 1.7  # the last of the field retires e^1.7 = 5.5 times as often as the leader, the others in between

# Levels of the quantiles that describe a distribution. The first and the last stand for the outermost of the 256 cells
# of a table.
LEVELS = np.array([0.002, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.98, 0.99, 0.998])

# When its own pace takes a car across the line ahead of the next one, the chance to pass it grows with the difference
# between their laps, up to this one, from which on it is certain. This is the average circuit of 2023.
PASS_CERTAIN = 2.6  # s
PASS_NOISE = 0.45  # s; how far the difference between two laps is from the expected one


@dataclasses.dataclass
class Prior:
    pace: np.ndarray  # by car, s per lap
    pace_sd: np.ndarray
    # Without history: the constants, as they are when the prior is made. validate.py --set can change them.
    wear: np.ndarray = dataclasses.field(default_factory=lambda: WEAR.copy())
    wear_cov: np.ndarray = dataclasses.field(default_factory=lambda: 0.030**2 * np.eye(3))
    offset: np.ndarray = dataclasses.field(default_factory=lambda: OFFSET.copy())
    offset_sd: np.ndarray = dataclasses.field(default_factory=lambda: np.full(3, 0.20))
    trend: float = dataclasses.field(default_factory=lambda: TREND)
    trend_sd: float = 0.012
    sigma: float = dataclasses.field(default_factory=lambda: SIGMA)
    field_step: float = dataclasses.field(default_factory=lambda: FIELD_STEP)  # 1 s: compares only cars on the same lap


@dataclasses.dataclass
class Fit:
    base: float  # s: the lap time in mid-race, on new mediums, of a car of pace 0
    trend: float  # s per lap
    pace: np.ndarray  # by car
    pace_se: np.ndarray  # of the difference from the average car
    offset: np.ndarray  # by compound; 0 for the medium
    offset_se: np.ndarray
    wear: np.ndarray  # by compound, s per lap of age
    wear_cov: np.ndarray
    sigma: float  # robust sd of a lap in clear air
    residual: np.ndarray  # [car][lap] in clear air, NaN elsewhere
    laps: int
    ahead: "Fit" = None  # what to expect of the laps to come

    def tyre(self, compound, age):
        return self.offset[compound] + self.wear[compound] * age

    def expected(self, car, lap, compound, age):
        return self.base + self.trend * (lap - self.laps / 2) + self.pace[car] + self.tyre(compound, age)


def retire_risk(field):
    """By position, how many times as often as the leader a car retires."""
    return np.exp(RETIRE_RISE * np.linspace(0.0, 1.0, field))


def racing_laps(r, upto=None):
    """[car][lap] green laps on dry tyres, neither into nor out of the pit lane; and the gap to the car ahead, the
    smaller of those at the start and at the end of the lap, in s. Laps after `upto` do not count."""
    n, columns = r.time.shape
    if upto is not None:
        columns = min(columns, upto + 1)
    lap_ms = r.lap_ms
    ok = np.zeros(r.time.shape, dtype=bool)
    gap = np.full(r.time.shape, np.inf)
    for lap in range(3, columns):  # the first two are the start
        for l in (lap - 1, lap):
            o = r.order(l)
            gap[o[1:], lap] = np.minimum(gap[o[1:], lap], np.diff(r.time[o, l]) / 1000)
        ok[:, lap] = ((r.phase[:, lap] == rd.GREEN) & (r.phase[:, lap - 1] == rd.GREEN) & ~r.lane[:, lap]
                      & ~r.lane[:, lap - 1] & (r.compound[:, lap] <= rd.HARD) & ~np.isnan(lap_ms[:, lap]))
    if ok.any():
        ok &= lap_ms < 1.07 * np.median(lap_ms[ok])
    return ok, gap


def fit_laps(r, prior, upto=None, since=0):
    """Bayesian linear regression of lap times on the car, the tyres and their age, the lap, and an effect that all
    cars share on each lap. Outliers count less (Huber). In traffic a lap counts only when the car was faster than
    expected. Laps up to `since` do not count."""
    ok, gap = racing_laps(r, upto)
    ok[:, :since + 1] = False
    n, columns = r.time.shape
    car, lap = np.nonzero(ok)
    y = r.lap_ms[car, lap] / 1000
    traffic = gap[car, lap] < TRAFFIC
    compound, age = r.compound[car, lap], r.age[car, lap]
    # Before there is a lap to go by, the level does not matter: only differences between cars enter the simulation.
    base = float(np.median(y)) if len(y) else 90.0

    size = 2 + n + 6 + columns
    pace, offset, wear, common = 2, 2 + n, 5 + n, 8 + n
    mean, sd = np.zeros(size), np.zeros(size)
    mean[0], sd[0] = base, 50.0
    mean[1], sd[1] = prior.trend * base / r.laps, prior.trend_sd * base / r.laps
    mean[pace:offset], sd[pace:offset] = prior.pace, prior.pace_sd
    mean[offset:wear], sd[offset:wear] = prior.offset, prior.offset_sd
    mean[offset + rd.MEDIUM], sd[offset + rd.MEDIUM] = 0.0, 1e-4
    mean[wear:common] = prior.wear
    so_far = prior.wear_cov + WEAR_CHANGE**2 * np.eye(3)

    rows = np.arange(len(y))
    x = np.zeros((len(y), size))
    x[:, 0] = 1.0
    x[:, 1] = lap - r.laps / 2
    x[rows, pace + car] = 1.0
    x[rows, offset + compound] = 1.0
    x[rows, wear + compound] = age
    x[rows, common + lap] = 1.0

    precision = np.zeros((size, size))
    precision[:wear, :wear] = np.diag(1 / sd[:wear]**2)
    precision[wear:common, wear:common] = np.linalg.inv(so_far)
    walk = prior.field_step**2 * np.minimum.outer(np.arange(columns), np.arange(columns))
    precision[common:, common:] = np.linalg.inv(walk + FIELD_LAP**2 * np.eye(columns))
    b, sigma = mean.copy(), prior.sigma
    for _ in range(40):
        e = y - x @ b
        weight = np.minimum(1.0, 1.5 * sigma / np.maximum(1e-9, np.abs(e)))
        weight[traffic & (e > 0)] = 0.0
        # Deviations persist over a few laps (correlation 0.5 from one lap to the next, 0.35 over two), so a lap is
        # worth about a third of an independent one.
        weight /= 3.0 * sigma**2
        information = (x * weight[:, None]).T @ x + precision
        new = np.linalg.solve(information, (x * weight[:, None]).T @ y + precision @ mean)
        done = np.abs(new - b).max() < 1e-5
        b = new
        clear = np.abs((y - x @ b)[~traffic])
        today = float(np.clip(1.4826 * np.median(clear), 0.12, 0.70)) if len(clear) else prior.sigma
        sigma = (100 * prior.sigma + len(clear) * today) / (100 + len(clear))
        if done:
            break
    covariance = np.linalg.inv(information)
    own = covariance[pace:offset, pace:offset]
    residual = np.full(r.time.shape, np.nan)
    residual[car[~traffic], lap[~traffic]] = (y - x @ b)[~traffic]
    fit = Fit(base=b[0], trend=b[1], pace=b[pace:offset],
              pace_se=np.sqrt(np.maximum(np.diag(own) - 2 * own.mean(axis=1) + own.mean(), 0)),
              offset=b[offset:wear], offset_se=np.sqrt(np.diag(covariance)[offset:wear]),
              wear=b[wear:common], wear_cov=covariance[wear:common, wear:common],
              sigma=sigma, residual=residual, laps=r.laps)
    # The wear in the laps to come will be a little closer to what was expected before the race. The paces of the cars and
    # of new tyres then move with it, or they would no longer agree with the laps so far.
    gain = prior.wear_cov @ np.linalg.inv(so_far)
    change = prior.wear + gain @ (fit.wear - prior.wear) - fit.wear
    b = b + covariance[:, wear:common] @ np.linalg.solve(fit.wear_cov, change)
    fit.ahead = dataclasses.replace(
        fit, base=b[0], trend=b[1], pace=b[pace:offset], offset=b[offset:wear], wear=b[wear:common],
        wear_cov=prior.wear_cov - gain @ (prior.wear_cov - fit.wear_cov @ gain.T))
    return fit


def practice_slopes(runs):
    """How much the lap times of these long runs rise with each lap on the tyres, by compound, and the standard errors.
    Both are NaN for a compound without a run. The fuel that burns off is still in it."""
    slope, se = np.full(3, np.nan), np.full(3, np.nan)
    if not runs:
        return slope, se
    used = sorted({compound for compound, _, _ in runs})
    y = np.concatenate([time for _, _, time in runs])
    x = np.zeros((len(y), len(runs) + len(used)))  # a level for each run, and a slope for each compound
    first = 0
    for k, (compound, age, time) in enumerate(runs):
        rows = slice(first, first + len(time))
        x[rows, k] = 1.0
        x[rows, len(runs) + used.index(compound)] = age - age.mean()
        first += len(time)
    weight = np.ones(len(y))
    for _ in range(25):
        information = (x * weight[:, None]).T @ x
        b = np.linalg.solve(information, (x * weight[:, None]).T @ y)
        e = np.abs(y - x @ b)
        sigma = max(0.1, 1.4826 * np.median(e))
        weight = np.minimum(1.0, 1.5 * sigma / np.maximum(1e-9, e))
    error = sigma * np.sqrt(3.0 * np.diag(np.linalg.inv(information)))  # 3: as in fit_laps
    slope[used], se[used] = b[len(runs):], error[len(runs):]
    return slope, se


def stop_losses(r, fit, upto=None):
    """Time lost by each stop under green, in s, and the part of it that falls after the line at the end of the in-lap:
    [(loss, after)]."""
    lap_ms = r.lap_ms
    out = []
    last = min(r.laps, upto if upto is not None else r.laps)
    for car, lap in zip(*np.nonzero(r.pits)):
        if (lap < 3 or lap + 1 > last or np.isnan(lap_ms[car, lap + 1]) or r.compound[car, lap + 1] > rd.HARD
                or r.lane[car, [lap - 1, lap + 1]].any() or (r.phase[car, lap - 1:lap + 2] != rd.GREEN).any()):
            continue
        extra = [lap_ms[car, l] / 1000 - fit.expected(car, l, r.compound[car, l], r.age[car, l]) for l in (lap, lap + 1)]
        if sum(extra) < REPAIR:
            out.append((sum(extra), extra[1]))
    return out


def pass_chance(faster, lead, certain):
    """The chance to pass the next car within a lap, for a car whose own lap is expected to be this much faster and to
    take it across the line with this lead, both in s, where a lap that is `certain` faster is always enough."""
    def surplus(faster):  # the mean of the positive part, over the laps that take the car across the line first
        z = np.minimum(faster, lead) / PASS_NOISE
        return faster * ndtr(z) + PASS_NOISE * np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)

    return (surplus(faster) - surplus(faster - certain)) / certain


def passing_tries(r, fit, upto=None):
    """[(how much faster its lap was expected to be, its expected lead, whether it passed)] for every lap that a car
    started within TRAFFIC of the next one. The next car may be held up as well. So this follows the queue from the
    front, as the simulator does, with the expected times."""
    tries = []
    for lap in range(3, min(r.laps, upto if upto is not None else r.laps) + 1):
        if r.leader_phase[lap] != rd.GREEN or r.leader_phase[lap - 1] != rd.GREEN:
            continue
        queue = [c for c in r.order(lap - 1) if not np.isnan(r.time[c, lap]) and not r.lane[c, lap - 1:lap + 1].any()
                 and r.compound[c, lap] <= rd.HARD]
        own = fit.pace[queue] + fit.tyre(r.compound[queue, lap], r.age[queue, lap])
        start, own, end = (r.time[queue, lap - 1] / 1000).tolist(), own.tolist(), r.time[queue, lap].tolist()
        second, last = -math.inf, -math.inf  # when the last two cars of the queue so far arrive
        for k in range(len(queue)):
            alone = start[k] + own[k]
            faster, lead = own[k - 1] - own[k], last - alone
            if k > 0 and start[k] - start[k - 1] <= TRAFFIC:
                tries.append((round(faster, 3), round(lead, 3), end[k] < end[k - 1]))
            behind, between = max(alone, last + FOLLOW_GAP), max(alone, second + FOLLOW_GAP)
            if lead < -4 * PASS_NOISE:
                second, last = last, behind
            else:  # the mean of what happens when this car stays behind and when it passes
                p = pass_chance(faster, lead, PASS_CERTAIN)
                second, last = (1 - p) * last + p * between, (1 - p) * behind + p * max(last, between + FOLLOW_GAP)
    return tries


def neutral_runs(r):
    """[(phase, first lap, laps)] of the safety car and VSC periods, by the phase in which the leader ended each lap."""
    runs, lap = [], 1
    while lap <= r.laps:
        phase, first = r.leader_phase[lap], lap
        while lap <= r.laps and r.leader_phase[lap] == phase:
            lap += 1
        if phase in (rd.VSC, rd.SC):
            runs.append((int(phase), first, lap - first))
    return runs


def summarize(r):
    """What later races learn from this one."""
    runs = neutral_runs(r)
    # Retirements after lap 1, and what they brought out: a period that starts on that lap or the next.
    out_laps = [int(r.completed[c]) + 1 for c in range(len(r.codes)) if r.retired[c] and r.completed[c] < r.laps]
    starts = [[first for p, first, _ in runs if p == phase] for phase in (rd.VSC, rd.SC)]
    s = {"name": r.name, "date": r.date, "circuit": r.circuit, "year": r.year, "laps": r.laps,
         "dry": not r.wet and not r.red_flag, "neutral": runs, "car_laps": int(r.completed.sum()),
         "field": len(r.codes), "running": [len(r.order(lap)) for lap in range(1, r.laps)],
         "retirements": len(out_laps), "starts": [len(v) for v in starts],
         "brought_out": [sum(any(0 <= first - lap <= 1 for lap in out_laps) for first in v) for v in starts]}
    if not s["dry"]:
        return s
    n = len(r.codes)
    fit = fit_laps(r, Prior(pace=np.full(n, 0.8), pace_sd=np.full(n, 0.8)))
    reference = np.median(fit.pace)
    residual = fit.residual[~np.isnan(fit.residual)] / fit.sigma
    s.update(
        base=fit.base, trend=fit.trend, sigma=fit.sigma, wear=fit.wear.tolist(), offset=fit.offset.tolist(),
        noise=np.quantile(residual, LEVELS).tolist(), clear_laps=len(residual),
        tyre_laps=[int(((r.compound == c) & ~np.isnan(r.time)).sum()) for c in range(3)],
        pace={code: [fit.pace[c] - reference, fit.pace_se[c], int(r.grid[c]) or n, r.teams[c]]
              for c, code in enumerate(r.codes)},
        practice=[v.tolist() for v in practice_slopes(r.practice)],
        losses=stop_losses(r, fit),
        tries=passing_tries(r, fit),
        stints=stint_lengths(r))
    return s


def stint_lengths(r):
    """[(compound, laps on the tyres)] at each stop and at the finish."""
    ends = list(zip(*np.nonzero(r.pits))) + [(c, r.completed[c]) for c in range(len(r.codes)) if not r.retired[c]]
    return [(int(r.compound[c, lap]), int(r.age[c, lap]) + 1) for c, lap in ends if r.compound[c, lap] <= rd.HARD]
