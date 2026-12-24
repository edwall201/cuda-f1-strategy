#include "f1/choice.h"

#include <algorithm>
#include <limits>

#include "f1/stats.h"

namespace f1 {
namespace {

// In 2,920 situations of 73 real races, a choice after so many races costs more than half a percentage point on one lap in
// 2000. That of the planner does on one in 38.
constexpr int kRaces = 4096;
// The first of them. No question reaches so far: the races that chose a plan would make it look better than it is.
constexpr long long kFirstRace = 1LL << 41;

const char* const kNames[] = {"win", "podium", "top10", "place", "auto"};

// The score as a chance. A place is worth ten percentage points where it is the goal. Elsewhere it is worth half a point,
// which decides between plans with nearly the same chance.
double value(const Tally& t, Goal goal) {
    const double place = score(t, kRaces, kPlace);
    return goal == kPlace ? 0.1 * place : score(t, kRaces, goal) + 0.005 * place;
}

// The ways on after a stop at the end of one lap, by the number of later stops.
struct Lap {
    int plan[kMaxStops];  // which of the simulated ones; -1: there is none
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

    Query q;
    q.race = s.race;
    q.focus = car;
    q.races = kRaces;
    q.first_race = kFirstRace;
    std::vector<Lap> laps;
    for (int stop = s.race.lap + 1; stop < s.race.laps; ++stop) {
        Lap lap = {};
        const std::size_t before = q.plans.size();
        for (int later = 0; later < kMaxStops; ++later) {
            const Planner::Choice rest = planner.with_stops(later, stop, compound, 0, two);
            lap.plan[later] = -1;
            if (rest.cost < Planner::kImpossible) {
                Plan plan;
                plan.stops[0] = {stop, compound};
                std::copy_n(rest.plan.stops, later, plan.stops + 1);
                lap.plan[later] = static_cast<int>(q.plans.size());
                q.plans.push_back(plan);
            }
        }
        if (q.plans.size() > before) {
            laps.push_back(lap);
        }
    }
    if (may_stay_out) {
        q.plans.push_back({});
    }
    if (q.plans.empty()) {
        return {goal, {}};
    }
    // All engines agree on every race, so the fastest does this for the others too.
    const std::vector<Tally> tallies = engines().back().run(q).plans;

    if (goal == kWithinReach) {
        const auto reached = [&](const Tally& t) { return score(t, kRaces, goal) >= 0.03; };
        goal = kWin;
        while (goal != kPlace && std::none_of(tallies.begin(), tallies.end(), reached)) {
            goal = static_cast<Goal>(goal + 1);
        }
    }

    for (std::size_t i = laps.size(); i-- > 0;) {
        for (int later = 0; later < kMaxStops; ++later) {
            double& sum = laps[i].sum[later];
            if (laps[i].plan[later] < 0) {
                sum = -std::numeric_limits<double>::infinity();
                continue;
            }
            sum = value(tallies[static_cast<std::size_t>(laps[i].plan[later])], goal);
            if (i + 1 < laps.size()) {
                sum += sum_after(laps[i + 1], best_after(laps[i + 1], later), later);
            }
        }
    }
    Candidates chosen = {goal, {}};
    int later = -1;
    for (const Lap& lap : laps) {
        later = best_after(lap, later);
        chosen.plans.push_back(q.plans[static_cast<std::size_t>(lap.plan[later])]);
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
