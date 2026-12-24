#include "f1/choice.h"

#include <algorithm>
#include <limits>
#include <set>

#include "f1/stats.h"

namespace f1 {
namespace {

// Every way on is tried in so many races. Where the choice changes from one lap to the next, two of them are about as good.
// So these two get more races for some laps before and after the change. In 2,920 situations of 73 real races, the choice
// costs more than half a percentage point on one lap in 9000. That of the planner does on one in 40.
constexpr int kRaces = 4096;
constexpr int kMoreRaces = 4 * kRaces;
constexpr std::size_t kLapsAround = 4;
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

// The ways on after a stop at the end of one lap, by the number of later stops.
struct Lap {
    int trial[kMaxStops];  // -1: there is no such way
    double sum[kMaxStops];  // of the values from this lap to the last one, when the laps after it do their best
};

// Each change from one lap to the next costs a quarter of a percentage point. Without that, chance would decide lap by lap
// between ways that are equally good.
double sum_after(const Lap& lap, int later, int previous) {
    return lap.sum[later] - (later == previous ? 0.0 : 0.0025);
}

int best_after(const Lap& lap, int previous) {
    int best = 0;
    for (int later = 1; later < kMaxStops; ++later) {
        if (sum_after(lap, later, previous) > sum_after(lap, best, previous)) {
            best = later;
        }
    }
    return best;
}

// The best number of later stops for each lap.
std::vector<int> best_ways(std::vector<Lap>& laps, const std::vector<Trial>& trials, Goal goal) {
    for (std::size_t i = laps.size(); i-- > 0;) {
        for (int later = 0; later < kMaxStops; ++later) {
            double& sum = laps[i].sum[later];
            if (laps[i].trial[later] < 0) {
                sum = -std::numeric_limits<double>::infinity();
                continue;
            }
            sum = value(trials[static_cast<std::size_t>(laps[i].trial[later])], goal);
            if (i + 1 < laps.size()) {
                sum += sum_after(laps[i + 1], best_after(laps[i + 1], later), later);
            }
        }
    }
    std::vector<int> ways;
    for (const Lap& lap : laps) {
        ways.push_back(best_after(lap, ways.empty() ? -1 : ways.back()));
    }
    return ways;
}

// The trials of both ways on the laps around each change.
std::set<int> close_calls(const std::vector<Lap>& laps, const std::vector<int>& ways) {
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
    const bool two = may_stay_out || compound != s.race.cars[car].compound;

    std::vector<Trial> trials;
    std::vector<Lap> laps;
    for (int stop = s.race.lap + 1; stop < s.race.laps; ++stop) {
        Lap lap = {};
        const std::size_t before = trials.size();
        for (int later = 0; later < kMaxStops; ++later) {
            const Planner::Choice rest = planner.with_stops(later, stop, compound, 0, two);
            lap.trial[later] = -1;
            if (rest.cost < Planner::kImpossible) {
                Trial trial;
                trial.plan.stops[0] = {stop, compound};
                std::copy_n(rest.plan.stops, later, trial.plan.stops + 1);
                lap.trial[later] = static_cast<int>(trials.size());
                trials.push_back(trial);
            }
        }
        if (trials.size() > before) {
            laps.push_back(lap);
        }
    }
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
    std::set<int> which;
    for (std::size_t k = 0; k < trials.size(); ++k) {
        which.insert(static_cast<int>(k));
    }
    run(trials, which, q, kRaces);

    if (goal == kWithinReach) {
        const auto reached = [&](const Trial& t) { return score(t.tally, t.races, goal) >= 0.03; };
        goal = kWin;
        while (goal != kPlace && std::none_of(trials.begin(), trials.end(), reached)) {
            goal = static_cast<Goal>(goal + 1);
        }
    }
    std::vector<int> ways = best_ways(laps, trials, goal);
    which = close_calls(laps, ways);
    if (!which.empty()) {
        run(trials, which, q, kMoreRaces);
        ways = best_ways(laps, trials, goal);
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

std::vector<bool> holds(const Snapshot& s, int car, int compound, Goal goal, int stop, long long races) {
    std::vector<bool> out;
    for (const auto& wears : s.wear_cases) {
        Snapshot other = s;
        std::copy(wears.begin(), wears.end(), other.race.tyre_wear_ms);
        prepare(other);
        Query q;
        q.race = other.race;
        q.focus = car;
        q.plans = choose_plans(other, car, compound, goal).plans;
        q.races = races;
        double best = -std::numeric_limits<double>::infinity();
        double mine = best;
        const std::vector<Tally> tallies = engines().back().run(q).plans;
        for (std::size_t k = 0; k < tallies.size(); ++k) {
            const double v = score(tallies[k], races, goal);
            best = std::max(best, v);
            mine = q.plans[k].stops[0].lap == stop ? v : mine;
        }
        out.push_back(best - mine < (goal == kPlace ? 0.1 : 0.01));
    }
    return out;
}

}  // namespace f1
