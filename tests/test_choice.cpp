// How many stops should follow the next one? In races whose answer is known, and in a real one.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

#include "f1/choice.h"
#include "f1/stats.h"
#include "testing.h"

using testing::expect;

namespace {

// Nothing happens by chance, all tyres are the same, and only the car that is asked for stops.
f1::Snapshot quiet(int cars, int lap, int laps, int wear_ms) {
    f1::Snapshot s;
    s.race = testing::quiet_race(cars, lap, laps);
    std::fill(std::begin(s.race.tyre_offset_ms), std::end(s.race.tyre_offset_ms), 0);
    std::fill(std::begin(s.race.tyre_wear_ms), std::end(s.race.tyre_wear_ms), wear_ms);
    for (int c = 0; c < cars; ++c) {
        s.codes.push_back("CAR");
    }
    s.two_compounds.assign(static_cast<std::size_t>(cars), true);
    s.given_plan.assign(static_cast<std::size_t>(cars), true);
    s.stop_cost_ms = s.race.pit_loss_ms[f1::kGreen];
    return s;
}

int stops(const f1::Plan& plan) {
    return static_cast<int>(std::count_if(std::begin(plan.stops), std::end(plan.stops),
                                          [](const f1::Stop& stop) { return stop.lap != f1::kNoStop; }));
}

void test_score() {
    std::printf("Goals\n");
    f1::Tally t;
    t.finish[0] = 1;
    t.finish[2] = 2;
    t.finish[9] = 3;
    t.finish[10] = 4;
    expect(f1::score(t, 10, f1::kWin) == 0.1 && f1::score(t, 10, f1::kPodium) == 0.3 && f1::score(t, 10, f1::kTopTen) == 0.6 &&
               std::fabs(f1::score(t, 10, f1::kPlace) + 8.1) < 1e-12,
           "the score of 10 races");
    bool same = f1::parse_goal("points") == -1;
    for (const f1::Goal goal : {f1::kWin, f1::kPodium, f1::kTopTen, f1::kPlace, f1::kWithinReach}) {
        same = same && f1::parse_goal(f1::to_string(goal)) == goal;
    }
    expect(same, "their names");

    f1::Snapshot s = quiet(12, 10, 60, 0);  // on tyres that last, a stop gains nothing
    s.race.cars[1].gap_ms = 10000;  // so near that the leader only wins without one
    f1::prepare(s);
    const auto within_reach = [&](int car) { return f1::choose_plans(s, car, f1::kHard, f1::kWithinReach).goal; };
    expect(within_reach(0) == f1::kWin && within_reach(2) == f1::kPodium && within_reach(9) == f1::kTopTen &&
               within_reach(11) == f1::kPlace,
           "the first one within reach");
    expect(f1::choose_plans(s, 11, f1::kHard, f1::kWin).goal == f1::kWin, "but another one if it is asked for");
}

// The leader has 30 s, and the other car is 1.5 s per lap faster but cannot pass. After a stop now, for 20 s, the leader
// is still in front. After another one it is not. Alone on the track that would save 40 s.
void test_traffic() {
    std::printf("A place that cannot be won back\n");
    f1::Snapshot s = quiet(2, 10, 60, 100);
    s.race.cars[1].gap_ms = 30000;
    s.race.cars[1].pace_ms = -1500;
    std::fill(std::begin(s.race.pass_ms), std::end(s.race.pass_ms), static_cast<int16_t>(32000));
    f1::prepare(s);
    const f1::Plan alone = f1::candidate_plans(s, 0, f1::kHard).front();
    const f1::Plan chosen = f1::choose_plans(s, 0, f1::kHard, f1::kWin).plans.front();
    f1::Query q;
    q.race = s.race;
    q.plans = {alone, chosen};
    q.races = 16;
    const f1::Result r = f1::run_cpu_ref(q);
    expect(stops(alone) == 2 && r.plans[0].finish[1] == 16, "alone on the track it would stop again, and that loses the race");
    expect(stops(chosen) == 1 && r.plans[1].finish[0] == 16, "so it stays out, and wins");
}

// Every second counts, because nobody knows how fast the other car is: the fastest plan is the best one. A planner that is
// wrong about the price of a stop does not know which that is, but its plan for each number of stops is as good as ever.
void test_wrong_planner() {
    std::printf("A planner that is wrong about stops\n");
    f1::Snapshot s = quiet(2, 10, 70, 100);
    s.race.cars[1].gap_ms = 1;
    s.race.cars[1].pace_ms = -1200;  // as fast on average as the best plans
    s.race.cars[1].pace_sd_ms = 200;
    f1::prepare(s);
    const auto last_lap = [](const std::vector<f1::Plan>& plans, int with_stops) {
        int lap = 0;
        for (const f1::Plan& plan : plans) {
            lap = stops(plan) >= with_stops ? plan.stops[0].lap : lap;
        }
        return lap;
    };
    // Over n laps, the wear costs 50 n^2 ms on one set of tyres, 25 on two and 16.7 on three, and each stop costs 20 s. So
    // two more stops are the best with 49 laps to go or more, and one with 29.
    for (const f1::Goal goal : {f1::kWin, f1::kPlace}) {
        s.stop_cost_ms = goal == f1::kWin ? 1000 : 600000;
        const std::vector<f1::Plan> wrong = f1::candidate_plans(s, 0, f1::kHard);
        const std::vector<f1::Plan> chosen = f1::choose_plans(s, 0, f1::kHard, goal).plans;
        expect(std::abs(last_lap(wrong, 2) - 41) > 10 && std::abs(last_lap(chosen, 3) - 21) <= 3 &&
                   std::abs(last_lap(chosen, 2) - 41) <= 3,
               "a stop for %d s: two more until lap %d, one until lap %d; the planner says %d and %d", s.stop_cost_ms / 1000,
               last_lap(chosen, 3), last_lap(chosen, 2), last_lap(wrong, 3), last_lap(wrong, 2));
    }

    f1::Snapshot far = quiet(2, 10, 70, 100);
    far.race.cars[1].gap_ms = 250000;
    f1::prepare(far);
    const std::vector<f1::Plan> any = f1::choose_plans(far, 0, f1::kHard, f1::kWin).plans;
    expect(std::all_of(any.begin(), any.end(), [](const f1::Plan& plan) { return stops(plan) < 2; }),
           "a leader who wins with any plan does not stop again");
}

void test_rules() {
    std::printf("The regulations\n");
    f1::Snapshot s = quiet(2, 10, 40, 50);
    f1::prepare(s);
    const std::vector<f1::Plan> free = f1::choose_plans(s, 0, f1::kSoft, f1::kWin).plans;
    expect(free.size() == 30 && free.front().stops[0].lap == 11 && free[28].stops[0].lap == 39 && stops(free.back()) == 0,
           "a plan for each lap from the next to the last but one, and one without a stop");
    s.two_compounds[0] = false;
    s.race.cars[0].compound = f1::kSoft;
    const std::vector<f1::Plan> same = f1::choose_plans(s, 0, f1::kSoft, f1::kWin).plans;
    const bool all_change = std::all_of(same.begin(), same.end(), [](const f1::Plan& plan) {
        return std::any_of(std::begin(plan.stops), std::end(plan.stops),
                           [](const f1::Stop& stop) { return stop.lap != f1::kNoStop && stop.compound != f1::kSoft; });
    });
    expect(same.size() == f1::candidate_plans(s, 0, f1::kSoft).size() && all_change,
           "every plan of a car on its first compound uses a second one");
    s.race.lap = 38;
    s.race.cars[0].age = 38;
    expect(f1::choose_plans(s, 0, f1::kSoft, f1::kWin).plans.empty(), "and there is none when it is too late for that");
}

void test_real_race() {
    std::printf("Spain 2024, after lap 17\n");
    f1::Snapshot s = f1::load_race(f1::find_race("2024_spain")).after_lap.at(17);
    f1::Query q;
    q.race = s.race;
    q.focus = s.car("NOR");
    q.races = 1 << 15;
    q.plans = f1::candidate_plans(s, q.focus, f1::kMedium);
    const std::vector<f1::Plan> chosen = f1::choose_plans(s, q.focus, f1::kMedium, f1::kWin).plans;
    const std::size_t laps = q.plans.size();
    bool same_laps = chosen.size() == laps;
    for (std::size_t k = 0; same_laps && k < laps; ++k) {
        same_laps = chosen[k].stops[0].lap == q.plans[k].stops[0].lap && chosen[k].stops[0].compound == f1::kMedium;
    }
    expect(same_laps, "Norris for mediums: the same laps as for the planner");
    q.plans.insert(q.plans.end(), chosen.begin(), chosen.end());
    const f1::Result r = f1::engines().back().run(q);
    double least = 1.0;
    double most = -1.0;
    for (std::size_t k = 0; same_laps && k < laps; ++k) {
        const double gain = f1::score(r.plans[laps + k], q.races, f1::kWin) - f1::score(r.plans[k], q.races, f1::kWin);
        least = std::min(least, gain);
        most = std::max(most, gain);
    }
    expect(least > -0.005 && most > 0.05, "against its plans, the chance to win changes by %.1f to %+.1f points", 100.0 * least,
           100.0 * most);

    f1::set_neutral(s.race, f1::kVsc, 0);
    int changes = 0;
    const std::vector<f1::Plan> close = f1::choose_plans(s, s.car("TSU"), f1::kHard, f1::kTopTen).plans;
    for (std::size_t k = 1; k < close.size(); ++k) {
        changes += stops(close[k]) != stops(close[k - 1]);
    }
    expect(close.size() > 40 && changes < 2, "where it hardly matters, the number of stops does not change back and forth: %d",
           changes);
}

}  // namespace

int main() {
    return testing::run_all(test_score, test_traffic, test_wrong_planner, test_rules, test_real_race);
}
