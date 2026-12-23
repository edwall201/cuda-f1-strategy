// Pit stop plans: the stops that minimize a car's race time if it had the track to itself.
#pragma once

#include <array>
#include <vector>

#include "f1/race.h"

namespace f1 {

class Planner {
public:
    struct Choice {
        long long cost;  // time to the finish, in ms; kImpossible or more when there is no such plan
        Plan plan;
    };
    static constexpr long long kImpossible = 1LL << 40;

    // stop_cost_ms: what a stop costs in the plan.
    Planner(const Race& race, int stop_cost_ms);

    // The best plan from the end of `lap` on with exactly this many stops (0 to kMaxStops), for tyres that have done
    // `age` laps. The regulations ask for two different compounds in a dry race: two_compounds tells whether the car
    // has used them already. If it has not, it may stop as late as on the last lap but one.
    Choice with_stops(int stops, int lap, int compound, int age, bool two_compounds) const;

    // The best of these, when every stop costs extra_ms on top.
    Plan plan(int lap, int compound, int age, bool two_compounds, int extra_ms = 0) const;

    // The plan that stops at the end of `lap` for `next`, and then goes on as is best.
    Plan plan_with_stop(int lap, int compound, int next, bool two_compounds, int extra_ms = 0) const;

    // The compounds for a last stint from the end of `lap`, best first.
    std::array<int, kCompounds> to_finish(int lap) const;

    // Time that the plan costs from the end of `lap` to the finish.
    long long cost(const Plan& plan, int lap, int compound, int age) const;

private:
    struct Best {
        long long cost;
        Stop next;
    };

    long long stint(int compound, int age, int count) const;
    // The best way on from the end of `lap`, with tyres of this age and exactly `stops` more stops.
    Best best(int lap, int compound, int age, bool two_compounds, int stops) const;
    // Fills in the plan from its stop number `k` on.
    void follow(Plan& plan, int k, Best next, int compound, bool two_compounds, int stops) const;
    Best& fresh(int lap, int compound, bool two_compounds, int stops) {
        return fresh_[static_cast<std::size_t>((lap * kCompounds + compound) * 2 + two_compounds) * (kMaxStops + 1) +
                      static_cast<std::size_t>(stops)];
    }
    const Best& fresh(int lap, int compound, bool two_compounds, int stops) const {
        return const_cast<Planner*>(this)->fresh(lap, compound, two_compounds, stops);
    }

    int laps_;
    int offset_[kCompounds];
    int wear_[kCompounds];
    int life_[kCompounds];
    int stop_cost_;
    std::vector<Best> fresh_;  // on new tyres, by lap, compound, whether two compounds were used, stops to come
};

}  // namespace f1
