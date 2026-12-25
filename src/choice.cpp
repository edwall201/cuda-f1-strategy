#include "f1/choice.h"

#include <algorithm>
#include <array>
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
// way on one of these laps, nobody knows yet. One always stays: the best one on the lap after is possible on every lap before.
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
        for (std::size_t w = 0; w < kWays; ++w) {
            if (far_off(before, w) && far_off(after, w)) {
                laps[i].trial[w] = -1;
            }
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

}  // namespace

const char* to_string(Goal goal) {
    return kNames[goal];
}

int parse_goal(const std::string& name) {
    const auto it = std::find(std::begin(kNames), std::end(kNames), name);
    return it == std::end(kNames) ? -1 : static_cast<int>(it - std::begin(kNames));
}

double score(const Tally& tally, long long races, Goal goal) {
    const int places[] = {1, 3, 10};
    return goal == kPlace ? -mean_position(tally, races).value : chance_of_top(tally, races, places[goal]).value;
}

Candidates choose_plans(const Snapshot& s, int car, int compound, Goal goal) {
    const Planner planner = s.planner();
    const bool may_stay_out = s.two_compounds[static_cast<std::size_t>(car)];

    std::vector<Trial> trials;
    std::vector<Lap> laps;
    for (int stop = s.race.lap + 1; stop < s.race.laps; ++stop) {
        Lap lap = {};
        lap.trial.fill(-1);
        const std::size_t before = trials.size();
        for (int tyres = 0; tyres < kCompounds; ++tyres) {
            const bool two = may_stay_out || tyres != s.race.cars[car].compound;
            for (int later = 0; later < kMaxStops && (compound == kBestTyres || compound == tyres); ++later) {
                const Planner::Choice rest = planner.with_stops(later, stop, tyres, 0, two);
                if (rest.cost < Planner::kImpossible) {
                    Trial trial;
                    trial.plan.stops[0] = {stop, tyres};
                    std::copy_n(rest.plan.stops, later, trial.plan.stops + 1);
                    lap.trial[way(tyres, later)] = static_cast<int>(trials.size());
                    trials.push_back(trial);
                }
            }
        }
        if (trials.size() > before) {
            laps.push_back(lap);
        }
    }
    const int stay_out = may_stay_out ? static_cast<int>(trials.size()) : -1;
    if (may_stay_out) {
        trials.emplace_back();
    }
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
    if (may_stay_out) {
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

std::vector<bool> holds(const Snapshot& s, int car, int compound, Goal goal, const Stop& stop, long long races) {
    std::vector<bool> out;
    for (const auto& wears : s.wear_cases) {
        Snapshot other = s;
        std::copy(wears.begin(), wears.end(), other.race.tyre_wear_ms);
        prepare(other);
        Query q;
        q.race = other.race;
        q.focus = car;
        q.races = races;
        q.plans = choose_plans(other, car, compound, goal).plans;
        const auto same_lap = [&](const Plan& plan) { return plan.stops[0].lap == stop.lap; };
        const auto there = std::find_if(q.plans.begin(), q.plans.end(), same_lap);
        if (there != q.plans.end() && stop.lap != kNoStop && there->stops[0].compound != stop.compound) {
            const std::vector<Plan> own = choose_plans(other, car, stop.compound, goal).plans;
            std::copy_if(own.begin(), own.end(), std::back_inserter(q.plans), same_lap);
        }
        double best = -std::numeric_limits<double>::infinity();
        double mine = best;
        const std::vector<Tally> tallies = engines().back().run(q).plans;
        for (std::size_t k = 0; k < tallies.size(); ++k) {
            const double v = score(tallies[k], races, goal);
            best = std::max(best, v);
            mine = same_lap(q.plans[k]) ? v : mine;  // with the tyres of the stop, if there are two: they come last
        }
        out.push_back(best - mine < (goal == kPlace ? 0.1 : 0.01));
    }
    return out;
}

}  // namespace f1
