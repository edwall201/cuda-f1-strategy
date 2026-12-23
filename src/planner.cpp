#include "f1/planner.h"

#include <algorithm>

namespace f1 {

Planner::Planner(const Race& race, int stop_cost_ms) : laps_(race.laps), stop_cost_(stop_cost_ms) {
    std::copy(std::begin(race.tyre_offset_ms), std::end(race.tyre_offset_ms), offset_);
    std::copy(std::begin(race.tyre_wear_ms), std::end(race.tyre_wear_ms), wear_);
    std::copy(std::begin(race.tyre_life), std::end(race.tyre_life), life_);
    fresh_.resize(static_cast<std::size_t>(laps_ + 1) * kCompounds * 2 * (kMaxStops + 1));
    // Backwards from the finish, so that the best way on after each later stop is known.
    for (int lap = laps_; lap >= 0; --lap) {
        for (int stops = 0; stops <= kMaxStops; ++stops) {
            for (int compound = 0; compound < kCompounds; ++compound) {
                for (const bool two : {false, true}) {
                    fresh(lap, compound, two, stops) = best(lap, compound, 0, two, stops);
                }
            }
        }
    }
}

long long Planner::stint(int compound, int age, int count) const {
    const long long n = count;
    // Beyond its life a tyre costs a second more on every lap.
    const long long excess = std::max(0, age + count - life_[compound]);
    return offset_[compound] * n + wear_[compound] * (age * n + n * (n - 1) / 2) + excess * 1000;
}

Planner::Best Planner::best(int lap, int compound, int age, bool two_compounds, int stops) const {
    if (stops == 0) {
        return {stint(compound, age, laps_ - lap) + (two_compounds ? 0 : kImpossible), {}};
    }
    Best found = {kImpossible, {}};
    const int first = lap + (age == 0 ? kMinStint : 1);
    const int last = two_compounds ? laps_ - kMinStint : laps_ - 1;  // the regulations can ask for a very late stop
    for (int stop = first; stop <= last; ++stop) {
        for (int next = 0; next < kCompounds; ++next) {
            const bool two = two_compounds || next != compound;
            const long long cost =
                stint(compound, age, stop - lap) + stop_cost_ + fresh(stop, next, two, stops - 1).cost;
            if (cost < found.cost) {
                found = {cost, {stop, next}};
            }
        }
    }
    return found;
}

void Planner::follow(Plan& plan, int k, Best next, int compound, bool two_compounds, int stops) const {
    for (; stops > 0 && next.next.lap != kNoStop; --stops, ++k) {
        plan.stops[k] = next.next;
        two_compounds = two_compounds || next.next.compound != compound;
        compound = next.next.compound;
        next = fresh(next.next.lap, compound, two_compounds, stops - 1);
    }
}

Planner::Choice Planner::with_stops(int stops, int lap, int compound, int age, bool two_compounds) const {
    const Best first = best(lap, compound, age, two_compounds, stops);
    Choice choice = {first.cost, {}};
    follow(choice.plan, 0, first, compound, two_compounds, stops);
    return choice;
}

Plan Planner::plan(int lap, int compound, int age, bool two_compounds, int extra_ms) const {
    Choice found = with_stops(0, lap, compound, age, two_compounds);
    for (int stops = 1; stops <= kMaxStops; ++stops) {
        Choice more = with_stops(stops, lap, compound, age, two_compounds);
        more.cost += static_cast<long long>(stops) * extra_ms;
        if (more.cost < found.cost) {
            found = more;
        }
    }
    return found.plan;
}

Plan Planner::plan_with_stop(int lap, int compound, int next, bool two_compounds, int extra_ms) const {
    const bool two = two_compounds || next != compound;
    int stops = 0;
    for (int k = 1; k < kMaxStops; ++k) {
        if (fresh(lap, next, two, k).cost + static_cast<long long>(k - stops) * extra_ms <
            fresh(lap, next, two, stops).cost) {
            stops = k;
        }
    }
    Plan plan;
    plan.stops[0] = {lap, next};
    follow(plan, 1, fresh(lap, next, two, stops), next, two, stops);
    return plan;
}

std::array<int, kCompounds> Planner::to_finish(int lap) const {
    std::array<int, kCompounds> order = {kSoft, kMedium, kHard};
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return stint(a, 0, laps_ - lap) < stint(b, 0, laps_ - lap); });
    return order;
}

long long Planner::cost(const Plan& plan, int lap, int compound, int age) const {
    long long total = 0;
    for (const Stop& stop : plan.stops) {
        if (stop.lap == kNoStop) {
            break;
        }
        total += stint(compound, age, stop.lap - lap) + stop_cost_;
        lap = stop.lap;
        compound = stop.compound;
        age = 0;
    }
    return total + stint(compound, age, laps_ - lap);
}

}  // namespace f1
