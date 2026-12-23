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
    // A stint beyond the tyre's life is not impossible, only never worth it.
    const long long excess = std::max(0, age + count - life_[compound]);
    return offset_[compound] * n + wear_[compound] * (age * n + n * (n - 1) / 2) + excess * 10000;
}

Planner::Best Planner::best(int lap, int compound, int age, bool two_compounds, int stops) const {
    Best found = {stint(compound, age, laps_ - lap) + (two_compounds ? 0 : kImpossible), {}};
    if (stops == 0) {
        return found;
    }
    const int first = lap + (age == 0 ? kMinStint : 1);
    for (int stop = first; stop <= laps_ - kMinStint; ++stop) {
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

Plan Planner::plan(int lap, int compound, int age, bool two_compounds) const {
    Plan plan;
    Best next = best(lap, compound, age, two_compounds, kMaxStops);
    for (int k = 0; k < kMaxStops && next.next.lap != kNoStop; ++k) {
        plan.stops[k] = next.next;
        two_compounds = two_compounds || next.next.compound != compound;
        compound = next.next.compound;
        next = fresh(next.next.lap, compound, two_compounds, kMaxStops - 1 - k);
    }
    return plan;
}

Plan Planner::plan_with_stop(int lap, int compound, int next, bool two_compounds) const {
    Plan plan;
    plan.stops[0] = {lap, next};
    bool two = two_compounds || next != compound;
    Best way = fresh(lap, next, two, kMaxStops - 1);
    for (int k = 1; k < kMaxStops && way.next.lap != kNoStop; ++k) {
        two = two || way.next.compound != plan.stops[k - 1].compound;
        plan.stops[k] = way.next;
        way = fresh(way.next.lap, way.next.compound, two, kMaxStops - 1 - k);
    }
    return plan;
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
