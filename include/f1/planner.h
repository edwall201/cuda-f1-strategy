// Pit stop plans: the stops that minimize a car's race time if it had the track to itself.
#pragma once

#include <array>
#include <vector>

#include "f1/race.h"

namespace f1 {

// By compound, how many laps the best two sets have done that a car has left, or kNoSet if there is none.
using SetsLeft = std::array<std::array<int, 2>, kCompounds>;
constexpr int kNoSet = 99;

// What a race may ask for on top of the usual rules.
struct SpecialRules {
    int most_laps = 999;  // that a set of tyres may do, with those before the race
    int least_stops = 0;  // still to be made by this car
};

class Planner {
public:
    struct Choice {
        long long cost;  // time to the finish, in ms
        Plan plan;
    };
    // The cost is at least this for each lap that a set may not do, more than for any of them if the car does not have the
    // tyres, and at least kImpossible if there is no legal plan.
    static constexpr long long kNotAllowed = 1LL << 30;
    static constexpr long long kNoSuchSet = kMaxLaps * kNotAllowed;
    static constexpr long long kImpossible = 1LL << 40;

    // Plans from the current lap of the race on. stop_cost_ms: what a stop costs in the plan. car: the one that gets the
    // tyres; without it, they cost no more than new ones. sets: those that it has left. Their laps count for the longest
    // stint, and what they cost is in Car::used_ms.
    Planner(const Race& race, int stop_cost_ms, int car = -1, const SetsLeft& sets = {}, const SpecialRules& rules = {});

    // The best plan from the end of `lap` on with exactly this many stops (0 to kMaxStops), for tyres that have done
    // `age` laps. The regulations ask for two different compounds in a dry race: two_compounds tells whether the car
    // has used them already. If it has not, or still has to stop, it may do so as late as on the last lap but one.
    Choice with_stops(int stops, int lap, int compound, int age, bool two_compounds) const;

    // The same after a stop at the end of `lap` that is a part of the plan and has brought this compound: so there are fewer
    // than kMaxStops to come.
    Choice after_stop(int stops, int lap, int compound, bool two_compounds) const;

    // The best of these, when every stop costs extra_ms on top.
    Plan plan(int lap, int compound, int age, bool two_compounds, int extra_ms = 0) const;

    // The plan that stops at the end of `lap` for `next`, and then goes on as is best.
    Plan plan_with_stop(int lap, int compound, int next, bool two_compounds, int extra_ms = 0) const;

    // The compounds for a last stint from the end of `lap`, best first. If no set may go that far, it is for as many laps as a
    // new one may do.
    std::array<int, kCompounds> to_finish(int lap) const;

    // Time that the plan costs from the end of `lap` to the finish.
    long long cost(const Plan& plan, int lap, int compound, int age) const;

    // Whether tyres that have done `age` laps now may stay on until the end of `lap`. The next lap is always possible.
    bool may_stay_on(int age, int lap) const { return lap <= lap_ + 1 || age + lap - lap_ <= rules_.most_laps; }

private:
    struct Best {
        long long cost;
        Stop next;
    };

    // The tyres on the car. Those of a stop of the plan are the best set of their compound, or the next best if the stop
    // before it was for the same compound.
    struct Tyres {
        int compound;
        int age;
        int before;  // the compound of the stop before; kFirst: this is the first one; kNoStopYet: they are not of the plan
    };
    static constexpr int kFirst = -1, kNoStopYet = -2;
    static Tyres next_tyres(const Tyres& old, int compound) {
        return {compound, 0, old.before == kNoStopYet ? kFirst : old.compound};
    }
    // Is there a set of this compound for the next stop, after those of the last two? A plan takes no more than two of a
    // compound, because no others are known. If they are not alike, they come one after the other: the races only look at
    // the stop before.
    bool has_set(const Tyres& old, int next) const {
        return old.before < 0 || next != old.before || (next != old.compound && alike_[next]);
    }

    long long stint(const Tyres& tyres, int count) const {
        return tyres.before == kNoStopYet ? stint(tyres.compound, 0, tyres.age, count, offset_[tyres.compound])
                                          : planned_[tyres.compound][tyres.before == tyres.compound][count];
    }
    // before: laps on the tyres that count for the longest stint, but cost no more than every_lap says.
    long long stint(int compound, int before, int age, int count, int every_lap) const;
    long long too_long(int done, int count) const;  // what it costs that a set does more laps than it may
    long long too_few(int stops) const { return stops < rules_.least_stops ? kImpossible : 0; }
    // The best way on from the end of `lap`, with exactly `stops` more stops.
    Best best(int lap, const Tyres& tyres, bool two_compounds, int stops) const;
    // The best tyres for a stop at the end of `lap`, and what it takes from there with exactly `stops` more.
    Best change(int lap, const Tyres& old, bool two_compounds, int stops) const;
    // Fills in the plan from its stop number `k` on.
    void follow(Plan& plan, int k, Best next, Tyres tyres, bool two_compounds, int stops) const;

    // The place in fresh_ and change_ for tyres that a stop of the plan has brought, if they come off with this many stops to
    // come after that: none or one after the first stop of the plan, and none after the second.
    std::size_t place(int lap, const Tyres& tyres, bool two_compounds, int stops_after) const {
        const int kind = stops_after == 0 ? tyres.before - kFirst : kCompounds + 1;
        return static_cast<std::size_t>((kind * kCompounds + tyres.compound) * 2 + two_compounds) *
                   static_cast<std::size_t>(laps_ - lap_ + 1) + static_cast<std::size_t>(lap - lap_);
    }
    // The best way on for tyres of the plan that come on at the end of `lap`.
    Best fresh(int lap, const Tyres& tyres, bool two_compounds, int stops) const {
        return stops == 0 ? to_the_end(lap, tyres, two_compounds) : fresh_[place(lap, tyres, two_compounds, stops - 1)];
    }
    Best to_the_end(int lap, const Tyres& tyres, bool two_compounds) const {
        return {stint(tyres, laps_ - lap) + (two_compounds ? 0 : kImpossible), {}};
    }

    int lap_;
    int laps_;
    int offset_[kCompounds];
    int wear_[kCompounds];
    int life_[kCompounds];
    int stop_cost_;
    SpecialRules rules_;
    long long planned_[kCompounds][2][kMaxLaps + 1] = {};  // the stints on tyres of the plan, by compound, set and laps
    int done_[kCompounds];  // by the best set
    bool alike_[kCompounds];  // both sets cost the same
    std::vector<Best> fresh_;   // what best() says for tyres of the plan that come on at the end of a lap
    std::vector<Best> change_;  // and what change() says for those that come off then
};

}  // namespace f1
