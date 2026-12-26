#include "f1/duel.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <optional>

#include "f1/engine.h"

namespace f1 {
namespace {

// Enough to tell who is close to whom: a mean place is off by about 0.1 then.
constexpr long long kForecastRaces = 2048;

Pairs transposed(const Pairs& table) {
    Pairs out(table[0].size(), std::vector<double>(table.size()));
    for (std::size_t x = 0; x < table.size(); ++x) {
        for (std::size_t y = 0; y < table[x].size(); ++y) {
            out[y][x] = table[x][y];
        }
    }
    return out;
}

// The number of the first plan whose stop is not before this lap. A plan without a stop comes last, on lap kNoStop.
std::size_t first_from(const std::vector<Plan>& plans, int lap) {
    std::size_t k = 0;
    while (k < plans.size() && plans[k].stops[0].lap < lap) {
        ++k;
    }
    return k;
}

// The best plan from number `first` on. Empty: there is none.
template <typename Score>
std::optional<std::size_t> best_from(std::size_t first, std::size_t plans, Score score) {
    std::optional<std::size_t> best;
    for (std::size_t k = first; k < plans; ++k) {
        if (!best || score(k) > score(*best)) {
            best = k;
        }
    }
    return best;
}

}  // namespace

Ending play(const std::vector<Plan>& plans, const std::vector<Plan>& other_plans, const Pairs& score, const Pairs& other_score,
            bool is_ahead) {
    if (!is_ahead) {
        const Ending e = play(other_plans, plans, transposed(other_score), transposed(score), true);
        return {e.other_plan, e.plan};
    }
    // From the last lap to the first one: how it ends if neither has stopped before this lap. Empty: one of them had to.
    std::optional<Ending> end;
    for (int lap = kNoStop; lap > 0; --lap) {
        // The one behind decides last. If it comes in, the one ahead can still take any later lap.
        const std::size_t y = first_from(other_plans, lap);
        if (y < other_plans.size() && other_plans[y].stops[0].lap == lap) {
            const auto answer = best_from(first_from(plans, lap + 1), plans.size(), [&](std::size_t k) { return score[k][y]; });
            if (answer && (!end || other_score[*answer][y] >= other_score[end->plan][end->other_plan])) {
                end = Ending{*answer, y};
            }
        }
        // The one ahead knows that. If it comes in, the one behind can follow it at once.
        const std::size_t x = first_from(plans, lap);
        if (x < plans.size() && plans[x].stops[0].lap == lap) {
            const auto answer = best_from(first_from(other_plans, lap), other_plans.size(),
                                          [&](std::size_t k) { return other_score[x][k]; });
            if (answer && (!end || score[x][*answer] >= score[end->plan][end->other_plan])) {
                end = Ending{x, *answer};
            }
        }
    }
    return end.value();
}

Duel duel(const Snapshot& s, int car, const Candidates& own, int other, const Candidates& others, long long races,
          uint64_t seed, const std::function<void()>& between) {
    Query q;
    q.race = s.race;
    q.race.firm |= 1u << other;
    q.focus = car;
    q.other = other;
    q.plans = own.plans;
    q.races = races;
    q.seed = seed;
    Duel d = {Pairs(own.plans.size()), Pairs(own.plans.size()), {}, 0.0};
    for (const Plan& plan : others.plans) {
        q.race.cars[other].follow(plan);
        between();
        const Result result = engines().back().run(q);
        d.elapsed_ms += result.elapsed_ms;
        for (std::size_t k = 0; k < own.plans.size(); ++k) {
            Tally its = {};  // score() only looks at the places
            std::copy(std::begin(result.plans[k].other_finish), std::end(result.plans[k].other_finish), its.finish);
            d.score[k].push_back(score(result.plans[k], races, own.goal));
            d.other_score[k].push_back(score(its, races, others.goal));
        }
    }
    d.ending = play(own.plans, others.plans, d.score, d.other_score, s.race.cars[car].gap_ms < s.race.cars[other].gap_ms);
    return d;
}

int closest_rival(const Snapshot& s, int car) {
    const std::vector<std::vector<long long>> places = forecast(s.race, kForecastRaces, 1);
    const auto mean = [&](int c) {
        double sum = 0.0;
        for (std::size_t p = 0; p < places[static_cast<std::size_t>(c)].size(); ++p) {
            sum += static_cast<double>(p) * static_cast<double>(places[static_cast<std::size_t>(c)][p]);
        }
        return sum / static_cast<double>(kForecastRaces);
    };
    int closest = -1;
    for (int c = 0; c < s.race.num_cars; ++c) {
        if (c != car && !s.race.cars[c].out &&
            (closest < 0 || std::fabs(mean(c) - mean(car)) < std::fabs(mean(closest) - mean(car)))) {
            closest = c;
        }
    }
    return closest;
}

}  // namespace f1
