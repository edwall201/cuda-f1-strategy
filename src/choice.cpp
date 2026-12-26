#include "f1/choice.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>
#include <set>

#include "f1/stats.h"

namespace f1 {
namespace {

// What can follow a stop: a compound, and so many later stops.
constexpr std::size_t kWays = kCompounds * kMaxStops;

constexpr std::size_t way(int compound, int later) {
    return static_cast<std::size_t>(compound * kMaxStops + later);
}

// First, every way on is tried in a few races for a stop on the next lap, on every third one after it, and on the last one.
// The ways that come close to the best one there get more races, for the laps in between too.
constexpr int kFirstRaces = 1024;
constexpr std::size_t kStep = 3;
constexpr double kClose = 0.02;
constexpr int kRaces = 4096;
// Where the choice changes from one lap to the next, two ways are about as good. So these two get more races for some laps
// before and after the change.
constexpr int kMoreRaces = 4 * kRaces;
constexpr std::size_t kLapsAround = 4;
// What a change from one lap to the next has to gain, and other tyres than those of the planner: a quarter of a percentage
// point. Without that, chance would decide lap by lap between ways that are equally good.
constexpr double kDoubt = 0.0025;
// To judge a single stop, it is enough to know the best plan. After each round, at most this many plans stay in the race for
// that, and none that is more than two standard errors behind.
constexpr std::size_t kRivals = 8;
// The first of these races. No question reaches so far: the races that chose a plan would make it look better than it is.
constexpr long long kFirstRace = 1LL << 41;

const char* const kNames[] = {"win", "podium", "top10", "place", "auto"};

// A plan, and how its races went.
struct Trial {
    Plan plan;
    Tally tally;
    long long races = 0;
};

// Adds the next races for some of the trials.
void run(std::vector<Trial>& trials, const std::set<int>& which, Query& q, int races) {
    q.plans.clear();
    for (const int k : which) {
        q.plans.push_back(trials[static_cast<std::size_t>(k)].plan);
    }
    q.races = races;
    // All engines agree on every race, so the fastest does this for the others too.
    const std::vector<Tally> tallies = engines().back().run(q).plans;
    std::size_t next = 0;
    for (const int k : which) {
        trials[static_cast<std::size_t>(k)].tally.add(tallies[next++]);
        trials[static_cast<std::size_t>(k)].races += races;
    }
    q.first_race += races;
}

Estimate estimate(const Tally& tally, long long races, Goal goal) {
    const int places[] = {1, 3, 10};
    if (goal != kPlace) {
        return chance_of_top(tally, races, places[goal]);
    }
    const Estimate place = mean_position(tally, races);
    return {-place.value, place.std_error};
}

// The score as a chance. A place is worth ten percentage points where it is the goal. Elsewhere it is worth half a point,
// which decides between plans with nearly the same chance.
double value(const Trial& t, Goal goal) {
    const double place = score(t.tally, t.races, kPlace);
    return goal == kPlace ? 0.1 * place : score(t.tally, t.races, goal) + 0.005 * place;
}

// The first goal that some trial reaches in 3% of its races.
Goal within_reach(const std::vector<Trial>& trials) {
    for (const Goal goal : {kWin, kPodium, kTopTen}) {
        if (std::any_of(trials.begin(), trials.end(),
                        [&](const Trial& t) { return t.races > 0 && score(t.tally, t.races, goal) >= 0.03; })) {
            return goal;
        }
    }
    return kPlace;
}

// The ways on after a stop at the end of one lap.
struct Lap {
    std::array<int, kWays> trial;  // -1: there is no such way, or it is not worth a closer look
    std::array<double, kWays> sum;  // of the values from this lap to the last one, when the laps after it do their best
};

// Every way on after a stop on each lap to come.
struct Ways {
    std::vector<Trial> trials;
    std::vector<Lap> laps;
    int stay_out = -1;  // the trial without a stop, if that is allowed
};

Ways all_ways(const Snapshot& s, const Planner& planner, int car, int compound) {
    const bool changed = s.two_compounds[static_cast<std::size_t>(car)];
    const Car& now = s.race.cars[car];
    Ways ways;
    for (int stop = s.race.lap + 1; stop < s.race.laps && planner.may_stay_on(now.age, stop); ++stop) {
        Lap lap = {};
        lap.trial.fill(-1);
        const std::size_t before = ways.trials.size();
        for (int tyres = 0; tyres < kCompounds; ++tyres) {
            const bool two = changed || tyres != now.compound;
            const bool asked = compound == kBestTyres || compound == tyres;
            for (int later = 0; later < kMaxStops && asked; ++later) {
                const Planner::Choice rest = planner.after_stop(later, stop, tyres, two);
                if (rest.cost < Planner::kNotAllowed) {  // legal, and the car has the tyres for all of its stops
                    Trial trial;
                    trial.plan.stops[0] = {stop, tyres};
                    std::copy_n(rest.plan.stops, later, trial.plan.stops + 1);
                    lap.trial[way(tyres, later)] = static_cast<int>(ways.trials.size());
                    ways.trials.push_back(trial);
                }
            }
        }
        if (ways.trials.size() > before) {
            ways.laps.push_back(lap);
        }
    }
    // If it is asked for tyres that the car does not have, there is no answer, not even to stay out.
    const bool may_stay_out = planner.with_stops(0, s.race.lap, now.compound, now.age, changed).cost < Planner::kNotAllowed;
    if (may_stay_out && (compound == kBestTyres || s.has_set(car, compound))) {
        ways.stay_out = static_cast<int>(ways.trials.size());
        ways.trials.emplace_back();
    }
    return ways;
}

// The nearest laps for which every way is tried first: this one or one before it, and one after it.
std::array<std::size_t, 2> tried_around(std::size_t lap, std::size_t laps) {
    const std::size_t before = lap - lap % kStep;
    return {before, std::min(before + kStep, laps - 1)};
}

std::set<int> first_trials(const std::vector<Lap>& laps) {
    std::set<int> which;
    for (std::size_t i = 0; i < laps.size(); ++i) {
        for (const std::size_t lap : tried_around(i, laps.size())) {
            which.insert(laps[lap].trial.begin(), laps[lap].trial.end());
        }
    }
    which.erase(-1);
    return which;
}

// Drops the ways that are far from the best one on the laps before and after, where all have been tried. If there is no such
// way on one of these laps, nobody knows yet. One always stays: mostly, the best one on the lap after is possible on every lap
// before. But with a limit on the laps per set it may not be. So if all would go, they stay.
void drop_the_worst(std::vector<Lap>& laps, const std::vector<Trial>& trials, Goal goal) {
    const std::vector<Lap> all = laps;
    const auto far_off = [&](std::size_t lap, std::size_t w) {
        double best = -std::numeric_limits<double>::infinity();
        for (const int k : all[lap].trial) {
            best = k < 0 ? best : std::max(best, value(trials[static_cast<std::size_t>(k)], goal));
        }
        const int mine = all[lap].trial[w];
        return mine >= 0 && value(trials[static_cast<std::size_t>(mine)], goal) < best - kClose;
    };
    for (std::size_t i = 0; i < laps.size(); ++i) {
        const auto [before, after] = tried_around(i, laps.size());
        std::array<int, kWays> left = laps[i].trial;
        for (std::size_t w = 0; w < kWays; ++w) {
            left[w] = far_off(before, w) && far_off(after, w) ? -1 : left[w];
        }
        if (*std::max_element(left.begin(), left.end()) >= 0) {
            laps[i].trial = left;
        }
    }
}

double sum_after(const Lap& lap, std::size_t w, std::size_t previous) {
    return lap.sum[w] - (w == previous ? 0.0 : kDoubt);
}

std::size_t best_after(const Lap& lap, std::size_t previous) {
    std::size_t best = 0;
    for (std::size_t w = 1; w < kWays; ++w) {
        if (sum_after(lap, w, previous) > sum_after(lap, best, previous)) {
            best = w;
        }
    }
    return best;
}

// The best way for each lap. `usual` are the tyres of the planner.
std::vector<std::size_t> best_ways(std::vector<Lap>& laps, const std::vector<Trial>& trials, Goal goal, int usual) {
    for (std::size_t i = laps.size(); i-- > 0;) {
        for (std::size_t w = 0; w < kWays; ++w) {
            double& sum = laps[i].sum[w];
            if (laps[i].trial[w] < 0) {
                sum = -std::numeric_limits<double>::infinity();
                continue;
            }
            const Trial& t = trials[static_cast<std::size_t>(laps[i].trial[w])];
            sum = value(t, goal) + (t.plan.stops[0].compound == usual ? kDoubt : 0.0);
            if (i + 1 < laps.size()) {
                sum += sum_after(laps[i + 1], best_after(laps[i + 1], w), w);
            }
        }
    }
    std::vector<std::size_t> ways;
    for (const Lap& lap : laps) {
        ways.push_back(best_after(lap, ways.empty() ? kWays : ways.back()));
    }
    return ways;
}

// The trials of both ways on the laps around each change.
std::set<int> close_calls(const std::vector<Lap>& laps, const std::vector<std::size_t>& ways) {
    std::set<int> which;
    for (std::size_t i = 1; i < laps.size(); ++i) {
        if (ways[i] == ways[i - 1]) {
            continue;
        }
        for (std::size_t k = i - std::min(i, kLapsAround); k < std::min(i + kLapsAround, laps.size()); ++k) {
            which.insert({laps[k].trial[ways[i - 1]], laps[k].trial[ways[i]]});
        }
    }
    which.erase(-1);
    return which;
}

// These trials, and the same ways for the laps in between, for which no way has been tried yet.
std::set<int> with_laps_between(const std::vector<Lap>& laps, const std::set<int>& trials) {
    std::set<int> which = trials;
    for (std::size_t i = 0; i < laps.size(); ++i) {
        for (const std::size_t lap : tried_around(i, laps.size())) {
            for (std::size_t w = 0; w < kWays; ++w) {
                if (trials.count(laps[lap].trial[w]) != 0) {
                    which.insert(laps[i].trial[w]);
                }
            }
        }
    }
    which.erase(-1);
    return which;
}

// Those of the trials that count and may still turn out to be the best one. The one that is the best so far comes first.
template <typename Counts>
std::vector<int> rivals(const std::vector<Trial>& trials, const std::set<int>& which, Goal goal, Counts counts) {
    std::vector<int> best;
    std::copy_if(which.begin(), which.end(), std::back_inserter(best), counts);
    const auto now = [&](int k) {
        const Trial& t = trials[static_cast<std::size_t>(k)];
        return estimate(t.tally, t.races, goal);
    };
    std::stable_sort(best.begin(), best.end(), [&](int a, int b) { return now(a).value > now(b).value; });
    const auto far_behind = std::find_if(best.begin(), best.end(), [&](int k) {
        return now(k).value < now(best[0]).value - 2.0 * now(best[0]).std_error;
    });
    best.resize(std::min(static_cast<std::size_t>(far_behind - best.begin()), kRivals));
    return best;
}

// What a stop may cost and still be as good as the best one: a percentage point, or a tenth of a place.
double as_good(Goal goal) {
    return goal == kPlace ? 0.1 : 0.01;
}

}  // namespace

const char* to_string(Goal goal) {
    return kNames[goal];
}

int parse_goal(const std::string& name) {
    const auto it = std::find(std::begin(kNames), std::end(kNames), name);
    return it == std::end(kNames) ? -1 : static_cast<int>(it - std::begin(kNames));
}

double score(const Tally& tally, long long races, Goal goal) {
    return estimate(tally, races, goal).value;
}

Candidates choose_plans(const Snapshot& s, int car, int compound, Goal goal) {
    const Planner planner = s.planner(car);
    auto [trials, laps, stay_out] = all_ways(s, planner, car, compound);
    if (trials.empty()) {
        return {goal, {}};
    }
    Query q;
    q.race = s.race;
    q.focus = car;
    q.first_race = kFirstRace;
    std::set<int> which = first_trials(laps);
    which.insert(stay_out);
    which.erase(-1);
    run(trials, which, q, kFirstRaces);
    // This settles the goal: a way that is dropped for the podium, say, would be missing if the win counted later.
    goal = goal == kWithinReach ? within_reach(trials) : goal;
    drop_the_worst(laps, trials, goal);

    which = {stay_out};
    for (const Lap& lap : laps) {
        which.insert(lap.trial.begin(), lap.trial.end());
    }
    which.erase(-1);
    run(trials, which, q, kRaces);
    const int usual = next_compound(s, planner, car);
    std::vector<std::size_t> ways = best_ways(laps, trials, goal, usual);
    which = close_calls(laps, ways);
    if (!which.empty()) {
        run(trials, which, q, kMoreRaces);
        ways = best_ways(laps, trials, goal, usual);
    }

    Candidates chosen = {goal, {}};
    for (std::size_t i = 0; i < laps.size(); ++i) {
        chosen.plans.push_back(trials[static_cast<std::size_t>(laps[i].trial[ways[i]])].plan);
    }
    if (stay_out >= 0) {
        chosen.plans.push_back({});
    }
    return chosen;
}

std::size_t advised(const std::vector<Tally>& plans, long long races, Goal goal) {
    std::vector<double> scores;
    for (const Tally& t : plans) {
        scores.push_back(score(t, races, goal));
    }
    const auto best = std::max_element(scores.begin(), scores.end());
    auto first = best;
    while (first != scores.begin() && *best - *(first - 1) < (goal == kPlace ? 0.05 : 0.005)) {
        --first;
    }
    return static_cast<std::size_t>((first == scores.begin() ? first : best) - scores.begin());
}

Judgement judge(const Snapshot& s, int car, int compound, Goal goal, const Stop& stop) {
    Ways ways = all_ways(s, s.planner(car), car, compound);
    std::vector<Trial>& trials = ways.trials;
    const auto plan = [&](int k) -> const Plan& { return trials[static_cast<std::size_t>(k)].plan; };
    const auto any = [](int) { return true; };
    const auto on_its_lap = [&](int k) { return plan(k).stops[0].lap == stop.lap; };
    const auto with_it = [&](int k) {
        const bool any_tyres = stop.lap == kNoStop || stop.compound == kBestTyres;
        return on_its_lap(k) && (any_tyres || plan(k).stops[0].compound == stop.compound);
    };

    std::set<int> which = first_trials(ways.laps);
    which.insert(ways.stay_out);
    which.erase(-1);
    for (int k = 0; k < static_cast<int>(trials.size()); ++k) {
        if (on_its_lap(k)) {
            which.insert(k);
        }
    }
    if (which.empty()) {
        return {};
    }

    Query q;
    q.race = s.race;
    q.focus = car;
    q.first_race = kFirstRace;
    std::array<std::vector<int>, 3> best;  // of all, of those on this lap, and of those with this stop
    const auto round = [&](int races) {
        run(trials, which, q, races);
        best = {rivals(trials, which, goal, any), rivals(trials, which, goal, on_its_lap), rivals(trials, which, goal, with_it)};
        which.clear();
        for (const std::vector<int>& those : best) {
            which.insert(those.begin(), those.end());
        }
    };
    const auto now = [&](std::size_t i) {
        const Trial& t = trials[static_cast<std::size_t>(best[i][0])];
        return estimate(t.tally, t.races, goal);
    };
    const auto value = [&](std::size_t i) {
        return best[i].empty() ? std::nullopt : std::optional<double>(now(i).value);
    };
    round(kFirstRaces);
    which = with_laps_between(ways.laps, which);
    round(kRaces);
    round(kMoreRaces);
    if (value(2) && std::fabs(*value(0) - *value(2) - as_good(goal)) < 2.0 * now(0).std_error) {
        round(3 * kMoreRaces);  // it is close
    }
    const std::size_t winner = value(2) == value(0) ? 2 : 0;
    return {plan(best[winner][0]), value(0), value(1), value(2)};
}

std::vector<bool> holds(const Snapshot& s, int car, int compound, Goal goal, const Stop& stop) {
    std::vector<bool> out;
    for (const auto& wears : s.wear_cases) {
        Snapshot other = s;
        std::copy(wears.begin(), wears.end(), other.race.tyre_wear_ms);
        prepare(other);
        const Judgement j = judge(other, car, compound, goal, stop);
        out.push_back(j.stop && *j.best - *j.stop < as_good(goal));
    }
    return out;
}

}  // namespace f1
