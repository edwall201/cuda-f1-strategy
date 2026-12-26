#include "f1/planner.h"

#include <algorithm>

namespace f1 {

Planner::Planner(const Race& race, int stop_cost_ms, int car, const SetsLeft& sets, const SpecialRules& rules)
    : lap_(race.lap), laps_(race.laps), stop_cost_(stop_cost_ms), rules_(rules) {
    std::copy(std::begin(race.tyre_offset_ms), std::end(race.tyre_offset_ms), offset_);
    std::copy(std::begin(race.tyre_wear_ms), std::end(race.tyre_wear_ms), wear_);
    std::copy(std::begin(race.tyre_life), std::end(race.tyre_life), life_);
    for (int set = 0; set < 2 * kCompounds; ++set) {
        const int k = set / 2;
        const int used = car < 0 ? 0 : race.cars[car].used_ms[k][set % 2];
        const int laps = sets[static_cast<std::size_t>(k)][static_cast<std::size_t>(set % 2)];
        for (int count = 0; count <= laps_ - lap_; ++count) {
            planned_[k][set % 2][count] = laps == kNoSet ? stint(k, 0, 0, count, offset_[k] + used) + kNoSuchSet
                                                         : stint(k, laps, 0, count, offset_[k] + used);
        }
    }
    for (int k = 0; k < kCompounds; ++k) {
        done_[k] = sets[static_cast<std::size_t>(k)][0];
        alike_[k] = std::equal(std::begin(planned_[k][0]), std::end(planned_[k][0]), planned_[k][1]);
    }
    static_assert(kMaxStops == 3, "place() has room for these stops");
    fresh_.resize(place(laps_, {kCompounds - 1, 0, kFirst}, true, 1) + 1);
    change_.resize(fresh_.size());
    // For the tyres of the first stop of a plan, with one stop or two to come, and for those of the second one, with one.
    const auto for_all = [](const auto& work) {
        for (int compound = 0; compound < kCompounds; ++compound) {
            for (int before = kFirst; before < kCompounds; ++before) {
                const bool changed = before != kFirst && before != compound;  // so there have been two compounds
                for (int two = changed; two < 2; ++two) {
                    for (int stops = 1; stops <= (before == kFirst ? 2 : 1); ++stops) {
                        work(Tyres{compound, 0, before}, two != 0, stops);
                    }
                }
            }
        }
    };
    // Backwards from the finish, so that the best way on after each later stop is known.
    for (int lap = laps_; lap >= lap_; --lap) {
        // The first stop leaves more sets to choose from than the second one. If the best way on from there does without the
        // one that is gone, it is the best one from here, too.
        const auto fill = [&](std::vector<Best>& table, const Tyres& tyres, bool two, int stops, bool same, const auto& work) {
            if (tyres.before != kFirst && same) {
                const Best& free = table[place(lap, {tyres.compound, 0, kFirst}, two, stops - 1)];
                if (has_set(tyres, free.next.compound)) {
                    table[place(lap, tyres, two, stops - 1)] = free;
                    return;
                }
            }
            table[place(lap, tyres, two, stops - 1)] = work();
        };
        for_all([&](const Tyres& tyres, bool two, int stops) {
            const bool same = tyres.before != tyres.compound || alike_[tyres.compound];
            fill(fresh_, tyres, two, stops, same, [&] { return best(lap, tyres, two, stops); });
        });
        for_all([&](const Tyres& tyres, bool two, int stops) {
            fill(change_, tyres, two, stops, true, [&] { return change(lap, tyres, two, stops - 1); });
        });
    }
}

long long Planner::stint(int compound, int before, int age, int count, int every_lap) const {
    const long long n = count;
    // Beyond its life a tyre costs a second more on every lap.
    const long long excess = std::clamp(before + age + count - life_[compound], 0, count);
    return every_lap * n + wear_[compound] * (age * n + n * (n - 1) / 2) + excess * 1000 + too_long(before + age, count);
}

long long Planner::too_long(int done, int count) const {
    return std::clamp(done + count - rules_.most_laps, 0, count) * kNotAllowed;
}

Planner::Best Planner::best(int lap, const Tyres& tyres, bool two_compounds, int stops) const {
    if (stops == 0) {
        return to_the_end(lap, tyres, two_compounds);
    }
    Best found = {kImpossible, {}};
    const int first = lap + (tyres.age == 0 ? kMinStint : 1);
    // The regulations can ask for a very late stop.
    const int last = two_compounds && rules_.least_stops == 0 ? laps_ - kMinStint : laps_ - 1;
    const auto search = [&](const auto& stint_of, const auto& change_at) {
        for (int stop = first; stop <= last; ++stop) {
            const Best& then = change_at(stop);
            const long long cost = stint_of(stop - lap) + stop_cost_ + then.cost;
            if (cost < found.cost) {
                found = {cost, then.next};
            }
        }
    };
    if (tyres.before == kNoStopYet) {
        search([&](int count) { return stint(tyres, count); },
               [&](int stop) { return change(stop, tyres, two_compounds, stops - 1); });
    } else {  // this is where the time goes
        const long long* const stints = planned_[tyres.compound][tyres.before == tyres.compound];
        const Best* const changes = &change_[place(lap, tyres, two_compounds, stops - 1)];
        search([&](int count) { return stints[count]; }, [&](int stop) -> const Best& { return changes[stop - lap]; });
    }
    return found;
}

Planner::Best Planner::change(int lap, const Tyres& old, bool two_compounds, int stops) const {
    Best found = {kImpossible, {}};
    for (int next = 0; next < kCompounds; ++next) {
        const long long cost = fresh(lap, next_tyres(old, next), two_compounds || next != old.compound, stops).cost +
                               (has_set(old, next) ? 0 : kNoSuchSet);
        if (cost < found.cost) {
            found = {cost, {lap, next}};
        }
    }
    return found;
}

void Planner::follow(Plan& plan, int k, Best next, Tyres tyres, bool two_compounds, int stops) const {
    for (; stops > 0 && next.next.lap != kNoStop; --stops, ++k) {
        plan.stops[k] = next.next;
        two_compounds = two_compounds || next.next.compound != tyres.compound;
        tyres = next_tyres(tyres, next.next.compound);
        next = fresh(next.next.lap, tyres, two_compounds, stops - 1);
    }
}

Planner::Choice Planner::with_stops(int stops, int lap, int compound, int age, bool two_compounds) const {
    const Tyres tyres = {compound, age, kNoStopYet};
    const Best first = best(lap, tyres, two_compounds, stops);
    Choice choice = {first.cost + too_few(stops), {}};
    follow(choice.plan, 0, first, tyres, two_compounds, stops);
    return choice;
}

Planner::Choice Planner::after_stop(int stops, int lap, int compound, bool two_compounds) const {
    const Tyres tyres = {compound, 0, kFirst};
    const Best first = fresh(lap, tyres, two_compounds, stops);
    Choice choice = {first.cost + too_few(stops + 1), {}};
    follow(choice.plan, 0, first, tyres, two_compounds, stops);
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
    const Tyres tyres = {next, 0, kFirst};
    const auto with = [&](int later) {
        return fresh(lap, tyres, two, later).cost + too_few(later + 1) + static_cast<long long>(later) * extra_ms;
    };
    int stops = 0;
    for (int k = 1; k < kMaxStops; ++k) {
        stops = with(k) < with(stops) ? k : stops;
    }
    Plan plan;
    plan.stops[0] = {lap, next};
    follow(plan, 1, fresh(lap, tyres, two, stops), tyres, two, stops);
    return plan;
}

std::array<int, kCompounds> Planner::to_finish(int lap) const {
    std::array<int, kCompounds> order = {kSoft, kMedium, kHard};
    const int to_go = laps_ - lap, count = std::min(to_go, rules_.most_laps);
    const auto cost = [&](int compound) {
        return stint({compound, 0, kFirst}, count) - (to_go > count ? too_long(done_[compound], count) : 0);
    };
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return cost(a) < cost(b); });
    return order;
}

long long Planner::cost(const Plan& plan, int lap, int compound, int age) const {
    Tyres tyres = {compound, age, kNoStopYet};
    long long total = 0;
    for (const Stop& stop : plan.stops) {
        if (stop.lap == kNoStop) {
            break;
        }
        total += stint(tyres, stop.lap - lap) + stop_cost_ + (has_set(tyres, stop.compound) ? 0 : kNoSuchSet);
        lap = stop.lap;
        tyres = next_tyres(tyres, stop.compound);
    }
    return total + stint(tyres, laps_ - lap);
}

}  // namespace f1
