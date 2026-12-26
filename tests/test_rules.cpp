// Checks the reference engine, cpu_ref, against results worked out by hand or from a formula: the generator, lap times,
// stops, traffic, safety cars, retirements, reactions to other cars, the planner, and that plans share their luck.

#include <array>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <vector>

#include "f1/philox.h"
#include "f1/planner.h"
#include "f1/race_file.h"
#include "f1/stats.h"
#include "testing.h"

using namespace testing;

namespace {

f1::Query one_plan(const f1::Race& race, const f1::Plan& plan = {}) {
    f1::Query q;
    q.race = race;
    q.plans.assign(1, plan);
    return q;
}

void test_generator() {
    std::printf("Philox4x32-7\n");
    struct Known {
        uint32_t counter[4];
        uint32_t key[2];
        uint32_t out[4];
    };
    // The vectors that Random123, the authors' library, tests itself with.
    const Known known[] = {
        {{0, 0, 0, 0}, {0, 0}, {0x5f6fb709, 0x0d893f64, 0x4f121f81, 0x4f730a48}},
        {{~0u, ~0u, ~0u, ~0u}, {~0u, ~0u}, {0x5207ddc2, 0x45165e59, 0x4d8ee751, 0x8c52f662}},
        {{0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344},
         {0xa4093822, 0x299f31d0},
         {0x4dfccaba, 0x190a87f0, 0xc47362ba, 0xb6b5242a}},
    };
    for (const Known& k : known) {
        const f1::Philox p = f1::philox(k.counter[0], k.counter[1], k.counter[2], k.counter[3], k.key[0], k.key[1]);
        expect(p.v[0] == k.out[0] && p.v[1] == k.out[1] && p.v[2] == k.out[2] && p.v[3] == k.out[3],
               "counter %08x...: %08x %08x %08x %08x", k.counter[0], p.v[0], p.v[1], p.v[2], p.v[3]);
    }
}

void test_lap_times() {
    std::printf("Lap times and stops, by hand\n");
    f1::Race race = quiet_race(2, 10, 20);
    race.cars[0].age = 3;
    race.cars[1].pace_ms = 100;
    race.cars[1].compound = f1::kHard;
    f1::Query q = one_plan(race);
    // Medium, 3 laps old: 10 * 200 + 50 * (3 + 4 + ... + 12). Hard, new, 100 ms per lap slower: 10 * 500 + 20 * 45.
    auto laps = f1::replay(q, 0, 0);
    expect(laps.back().time[0] - f1::kTimeOrigin == 5750, "10 laps on worn mediums cost %d ms (5750)",
           laps.back().time[0] - f1::kTimeOrigin);
    expect(laps.back().time[1] - f1::kTimeOrigin == 65900, "a slower car on new hards arrives %d ms later (65900)",
           laps.back().time[1] - f1::kTimeOrigin);

    q.plans[0].stops[0] = {14, f1::kSoft};
    laps = f1::replay(q, 0, 0);
    // Four laps of medium: 4 * 200 + 50 * (3 + 4 + 5 + 6); the stop: 20000; six laps of soft: 100 * 15.
    expect(laps.back().time[0] - f1::kTimeOrigin == 23200, "with a stop on lap 14: %d ms (23200)",
           laps.back().time[0] - f1::kTimeOrigin);
    expect(laps[3].stopped[0] && laps[3].time[0] - f1::kTimeOrigin == 21700, "the stop is paid on the lap into the pits");
}

void test_traffic() {
    std::printf("Traffic\n");
    f1::Race race = quiet_race(4, 10, 20);
    for (int c = 0; c < 4; ++c) {
        race.cars[c] = {};
        race.cars[c].gap_ms = 1000 * c;
        race.cars[c].pace_ms = c == 3 ? 0 : 2000;
        race.cars[c].compound = f1::kSoft;
    }
    race.tyre_wear_ms[f1::kSoft] = 0;
    race.follow_gap_ms[f1::kGreen] = 500;
    std::fill(std::begin(race.pass_ms), std::end(race.pass_ms), static_cast<int16_t>(100));
    const auto place_of = [&](const f1::LapRecord& lap, int car) {
        int place = 0;
        for (int c = 0; c < race.num_cars; ++c) {
            place += lap.time[c] < lap.time[car];
        }
        return place;
    };
    auto laps = f1::replay(one_plan(race), 0, 0);
    expect(place_of(laps[0], 3) == 2 && place_of(laps[1], 3) == 1 && place_of(laps[2], 3) == 0,
           "a car that is 2 s per lap faster passes one car per lap: places %d %d %d", place_of(laps[0], 3) + 1,
           place_of(laps[1], 3) + 1, place_of(laps[2], 3) + 1);
    expect(laps[0].time[3] - laps[0].time[1] == 500, "after the first pass it is stuck %d ms behind the next car",
           laps[0].time[3] - laps[0].time[1]);

    std::fill(std::begin(race.pass_ms), std::end(race.pass_ms), static_cast<int16_t>(30000));
    laps = f1::replay(one_plan(race), 0, 0);
    expect(place_of(laps.back(), 3) == 3 && laps.back().time[3] - laps.back().time[2] == 500,
           "where nobody can pass it finishes %d ms behind the last of them", laps.back().time[3] - laps.back().time[2]);

    f1::Plan stop;
    stop.stops[0] = {12, f1::kSoft};
    race.cars[2].follow(stop);  // the car right ahead leaves the queue
    laps = f1::replay(one_plan(race), 0, 0);
    expect(place_of(laps.back(), 3) == 2, "a stop by the car ahead lets it through");

    // Three slow cars as close to each other as they can be. The fast one has the highest index, so a tie would keep it
    // behind.
    std::fill(std::begin(race.pass_ms), std::end(race.pass_ms), static_cast<int16_t>(100));
    race.cars[2].follow({});
    for (int c = 0; c < 4; ++c) {
        race.cars[c].gap_ms = 500 * c;
    }
    laps = f1::replay(one_plan(race), 0, 0);
    const int slow = f1::kTimeOrigin + 2000;
    expect(laps[0].time[0] == slow && laps[0].time[1] == slow + 500 && laps[0].time[3] == slow + 1000 &&
               laps[0].time[2] == slow + 1500,
           "in a train it goes between two cars, and the one that it passed has to follow it");
    expect(place_of(laps[1], 3) == 1 && place_of(laps[2], 3) == 0, "and on to the front");

    // Car 1 loses 1.1 s behind the slow car 0. Car 2 would arrive 1 s before it, but its lap is no faster than that of
    // car 1 would have been.
    std::fill(std::begin(race.pass_ms), std::end(race.pass_ms), static_cast<int16_t>(800));
    const int paces[] = {700, 0, 0, 0};
    const int gaps[] = {0, 100, 200, 60000};
    for (int c = 0; c < 4; ++c) {
        race.cars[c].pace_ms = paces[c];
        race.cars[c].gap_ms = gaps[c];
    }
    laps = f1::replay(one_plan(race), 0, 0);
    expect(laps[0].time[0] == f1::kTimeOrigin + 700 && laps[0].time[1] == f1::kTimeOrigin + 1200 &&
               laps[0].time[2] == f1::kTimeOrigin + 1700,
           "a car does not pass one of the same pace that is held up itself");
}

void test_wake() {
    std::printf("Dirty air\n");
    f1::Race race = quiet_race(3, 10, 30);
    race.tyre_wear_ms[f1::kSoft] = 0;
    race.follow_gap_ms[f1::kGreen] = 1000;
    race.wake_ms = 4000;
    race.wake_cost = 64;  // a quarter
    std::fill(std::begin(race.pass_ms), std::end(race.pass_ms), static_cast<int16_t>(100));
    const int front = f1::kTimeOrigin;
    const auto laps_of = [&](std::array<int, 3> gaps, std::array<int, 3> paces) {
        for (int c = 0; c < 3; ++c) {
            race.cars[c].compound = f1::kSoft;
            race.cars[c].gap_ms = gaps[static_cast<std::size_t>(c)];
            race.cars[c].pace_ms = paces[static_cast<std::size_t>(c)];
        }
        return f1::replay(one_plan(race), 0, 0);
    };
    const auto is = [](const f1::LapRecord& lap, int a, int b, int c) {
        return lap.time[0] == a && lap.time[1] == b && lap.time[2] == c;
    };

    auto laps = laps_of({0, 2000, 60000}, {0, 0, 0});
    expect(is(laps[0], front, front + 2500, front + 60000) && is(laps[1], front, front + 2875, front + 60000) &&
               is(laps[2], front, front + 3156, front + 60000),
           "2 s behind a car it loses a quarter of the 2 s that are missing to 4 s: gaps of %d, %d and %d ms",
           laps[0].time[1] - front, laps[1].time[1] - front, laps[2].time[1] - front);
    laps = laps_of({0, 4000, 8001}, {0, 0, 0});
    expect(is(laps.back(), front, front + 4000, front + 8001), "from 4 s on nothing");
    laps = laps_of({0, 2500, 60000}, {600, 0, 0});
    expect(laps[0].time[1] == front + 2500 + 525, "what counts is how close it would come, 1.9 s: it loses %d ms (525)",
           laps[0].time[1] - front - 2500);
    laps = laps_of({0, 2000, 4500}, {0, 0, 0});
    expect(laps[0].time[2] == front + 5000, "and how late the car ahead is, which loses time itself: %d ms (500)",
           laps[0].time[2] - front - 4500);
    laps = laps_of({0, 1200, 60000}, {1200, 900, 0});
    expect(laps[0].time[1] == front + 2100 + 775, "a car that would come 0.9 s behind loses 775 ms");
    laps = laps_of({0, 50, 60000}, {600, 520, 0});
    expect(laps[0].time[1] == front + 1600, "one that would come ahead, but cannot pass, follows 1 s behind");

    laps = laps_of({0, 1000, 2000}, {1500, 0, 300});
    expect(is(laps[0], front + 2000, front + 1000, front + 2300 + 925),
           "a car that passes loses nothing, and the next one is in the wake of the car that was passed");
    laps = laps_of({0, 1000, 2000}, {0, 1500, 0});
    expect(is(laps[0], front, front + 3000, front + 2000), "even if it ends up in the wake of the car ahead of that one");

    race.cars[1].follow({{{11, f1::kSoft}}});
    laps = laps_of({0, 1000, 3000}, {0, 0, 0});
    expect(is(laps[0], front, front + 21000, front + 3250), "nor does a stop, and a car in the pit lane has no wake");
    race.cars[1].follow({});
    for (const f1::Phase phase : {f1::kVsc, f1::kSafetyCar}) {
        f1::set_neutral(race, phase, 0);
        laps = laps_of({0, 2000, 60000}, {0, 0, 0});
        expect(laps[0].phase == phase && laps[0].time[1] == front + 2000, "under phase %d there is none", phase);
    }
}

// Whatever happens in a race, a car that neither stops nor retires gains at most one place on others like it in a green
// lap, and none behind the safety car or under the VSC.
void test_passes() {
    std::printf("Passes in races with everything\n");
    const f1::Race race = busy_race(20, 5, 60);
    int passes[f1::kPhases] = {};
    int most = 0;
    for (int r = 0; r < 300; ++r) {
        const auto laps = f1::replay(one_plan(race), 0, r);
        for (std::size_t i = 1; i < laps.size(); ++i) {
            for (int a = 0; a < race.num_cars; ++a) {
                int gained = 0;
                for (int b = 0; b < race.num_cars; ++b) {
                    const bool both = !laps[i].stopped[a] && !laps[i].stopped[b] && laps[i].time[a] < f1::kOutTime &&
                                      laps[i].time[b] < f1::kOutTime;
                    gained += both && laps[i - 1].time[b] < laps[i - 1].time[a] && laps[i].time[a] < laps[i].time[b];
                }
                passes[laps[i].phase] += gained;
                most = std::max(most, gained);
            }
        }
    }
    expect(passes[f1::kGreen] > 1000 && most == 1, "%d under green, at most %d per car and lap", passes[f1::kGreen], most);
    expect(passes[f1::kVsc] == 0 && passes[f1::kSafetyCar] == 0, "%d under the VSC, %d behind the safety car",
           passes[f1::kVsc], passes[f1::kSafetyCar]);
}

void test_safety_car() {
    std::printf("Safety car\n");
    f1::Race race = quiet_race(5, 10, 30);
    const int gaps[] = {0, 10000, 11000, 40000, 90000};
    for (int c = 0; c < 5; ++c) {
        race.cars[c].gap_ms = gaps[c];
        race.cars[c].pace_ms = 300 * c;
    }
    race.follow_gap_ms[f1::kSafetyCar] = 1000;
    f1::set_neutral(race, f1::kSafetyCar, 0);  // it comes out now, for 5 laps
    race.stop_window[f1::kSafetyCar] = 10;
    for (int c = 0; c < 5; ++c) {
        race.cars[c].age = 10;
    }
    auto laps = f1::replay(one_plan(race), 0, 0);
    int phase_laps = 0;
    for (const f1::LapRecord& lap : laps) {
        phase_laps += lap.phase == f1::kSafetyCar;
    }
    expect(phase_laps == 5 && laps[4].phase == f1::kSafetyCar && laps[5].phase == f1::kGreen, "is out for its 5 laps");
    const int front = f1::kTimeOrigin;
    expect(laps[4].time[0] == front && laps[4].time[1] == front + 1000 && laps[4].time[2] == front + 2000 &&
               laps[4].time[3] == front + 3000 && laps[4].time[4] == front + 4000,
           "the field ends up in one queue, 1 s apart");
    expect(laps[0].time[1] == front + 10000 && laps[0].time[4] == front + 90000, "the gaps stay on its first lap");
    expect(laps[1].time[3] == front + 15000 && laps[2].time[4] == front + 40000, "then the field closes up by 25 s per lap");
    f1::set_neutral(race, f1::kSafetyCar, 2);
    laps = f1::replay(one_plan(race), 0, 0);
    expect(laps[0].time[3] == front + 15000 && laps[2].phase == f1::kSafetyCar && laps[3].phase == f1::kGreen,
           "one that has been out for 2 laps stays for 3, and the field closes up at once");
    f1::set_neutral(race, f1::kSafetyCar, 0);

    race.cars[1].follow({{{21, f1::kHard}}});  // 10 laps after the first lap behind the safety car
    race.cars[2].follow({{{27, f1::kHard}}});
    laps = f1::replay(one_plan(race), 0, 0);
    expect(laps[0].stopped[1], "a stop planned within the window is made at once");
    expect(laps[0].time[1] == front + 21000 && laps[1].time[1] == front + 2000 && laps[1].time[2] == front + 1000,
           "it costs 11 s, and the car then joins the queue");
    bool stops_early = false;
    for (int i = 0; i < 5; ++i) {
        stops_early = stops_early || laps[static_cast<std::size_t>(i)].stopped[2];
    }
    expect(!stops_early && laps[16].stopped[2], "a later one waits for its lap");
}

void test_place() {
    std::printf("The place of a car\n");
    f1::Race race = quiet_race(4, 10, 20);
    const int gaps[] = {9000, 0, 9000, 4000};
    for (int c = 0; c < 4; ++c) {
        race.cars[c].gap_ms = gaps[c];
    }
    expect(f1::place(race, 1) == 1 && f1::place(race, 3) == 2 && f1::place(race, 0) == 3 && f1::place(race, 2) == 4,
           "by its gap to the leader, and by its number if two are level");
    race.cars[3].out = true;
    expect(f1::place(race, 0) == 2, "cars that are out do not count");
}

void test_neutral_left() {
    std::printf("A safety car that is already out\n");
    f1::Race race = quiet_race(2, 10, 40);
    for (int i = 0; i < 256; ++i) {
        race.sc_laps[i] = static_cast<int8_t>(i < 64 ? 2 : i < 128 ? 4 : 6);
    }
    f1::set_neutral(race, f1::kSafetyCar, 3);  // so it is one of 4 laps or, twice as likely, of 6
    constexpr int kRaces = 6000;
    int one = 0;
    int three = 0;
    for (int r = 0; r < kRaces; ++r) {
        int more = 0;
        for (const f1::LapRecord& lap : f1::replay(one_plan(race), 0, r)) {
            more += lap.phase == f1::kSafetyCar;
        }
        one += more == 1;
        three += more == 3;
    }
    const double z = (one - kRaces / 3.0) / std::sqrt(kRaces * 2.0 / 9.0);
    expect(one + three == kRaces && std::fabs(z) < 4, "after 3 laps it stays for 1 more in %.4f of the races (0.3333), z = %+.2f",
           one / static_cast<double>(kRaces), z);
    f1::set_neutral(race, f1::kSafetyCar, 9);
    const auto laps = f1::replay(one_plan(race), 0, 0);
    expect(laps[0].phase == f1::kSafetyCar && laps[1].phase == f1::kGreen, "one that is longer than all others stays for 1 more");
}

// The laps at whose end a car came in, and the tyres it took.
std::vector<f1::Stop> stops_of(const f1::Race& race, int car, long long race_index = 0, const f1::Plan& plan = {}) {
    const auto laps = f1::replay(one_plan(race, plan), 0, race_index);
    std::vector<f1::Stop> stops;
    for (std::size_t i = 0; i + 1 < laps.size(); ++i) {
        if (laps[i].stopped[car]) {
            stops.push_back({race.lap + 1 + static_cast<int>(i), laps[i + 1].compound[car]});
        }
    }
    return stops;
}

void test_cheap_stops() {
    std::printf("Stops that a safety car brings\n");
    f1::Race race = quiet_race(4, 10, 40);
    race.sc_span = 1;  // one comes out on the next lap
    std::fill(std::begin(race.sc_age), std::end(race.sc_age), static_cast<int8_t>(12));
    for (f1::Car& car : race.cars) {
        for (auto& best : car.sc_compound) {
            best[0] = f1::kHard;
            best[1] = f1::kSoft;
        }
    }
    race.cars[0].age = 20;
    race.cars[1].age = 12;
    race.cars[2].age = 11;
    race.cars[3].age = 12;
    race.cars[3].compound = f1::kHard;
    auto stops = stops_of(race, 1);
    expect(stops.size() == 1 && stops[0].lap == 11 && stops[0].compound == f1::kHard,
           "tyres of 12 laps are old enough: in on its first lap for the best to the finish");
    expect(stops_of(race, 2).empty(), "11 laps are not, neither then nor on its later laps");
    stops = stops_of(race, 3);
    expect(stops.size() == 1 && stops[0].compound == f1::kSoft, "a car already on the best takes the second best");
    expect(stops_of(race, 0).empty(), "the car whose plan is given keeps to it");

    race.focus_window[f1::kSafetyCar] = 9;
    stops = stops_of(race, 0, 0, {{{20, f1::kSoft}}});
    expect(stops.size() == 1 && stops[0].lap == 11 && stops[0].compound == f1::kHard, "unless its stop is due soon");
    stops = stops_of(race, 0, 0, {{{26, f1::kSoft}}});  // 11 laps after the last behind the safety car
    expect(stops.size() == 1 && stops[0].lap == 26 && stops[0].compound == f1::kSoft, "and not when it is still far off");
    race.sc_span = 0;
    f1::set_neutral(race, f1::kSafetyCar, 0);
    stops = stops_of(race, 0, 0, {{{13, f1::kSoft}}});
    expect(stops.size() == 1 && stops[0].lap == 13 && stops[0].compound == f1::kSoft,
           "what to do about a safety car that is out at the start is up to the plan");
    expect(stops_of(race, 1).size() == 1, "the others react to it");
    f1::set_neutral(race, f1::kGreen, 0);
    race.sc_span = 1;

    race.cars[1].follow({{{18, f1::kSoft}, {30, f1::kMedium}}});
    stops = stops_of(race, 1);
    expect(stops.size() == 2 && stops[0].lap == 11 && stops[0].compound == f1::kHard && stops[1].lap == 30 &&
               stops[1].compound == f1::kMedium,
           "the stop replaces the next one of the plan, and the rest of the plan stays");

    race.cars[1].follow({});
    race.laps = 15;
    expect(stops_of(race, 1).empty() && stops_of(race, 3).empty(), "with 4 laps to go it is not worth it");
    race.laps = 16;
    expect(stops_of(race, 1).size() == 1 && stops_of(race, 3).size() == 1, "with 5 it is");
    race.laps = 40;
    race.sc_span = 0;
    f1::set_neutral(race, f1::kSafetyCar, 1);
    expect(stops_of(race, 3).empty(), "nor when the safety car has been out for a lap");

    race = quiet_race(2, 10, 40);
    race.stop_window[f1::kSafetyCar] = 15;
    std::fill(std::begin(race.sc_laps), std::end(race.sc_laps), static_cast<int8_t>(8));
    f1::set_neutral(race, f1::kSafetyCar, 0);
    race.cars[1].follow({{{25, f1::kHard}}});
    for (const int age : {0, 3, 5, 9}) {
        race.cars[1].age = age;
        stops = stops_of(race, 1);
        const int lap = 11 + std::max(0, 5 - age);
        expect(stops.size() == 1 && stops[0].lap == lap, "tyres of %d laps are changed on lap %d (%d), once they have done 5", age,
               stops.empty() ? 0 : stops[0].lap, lap);
    }
}

void test_used_tyres() {
    std::printf("Tyres that are not new\n");
    f1::Race race = quiet_race(2, 10, 40);
    f1::Car& car = race.cars[1];
    car.compound = f1::kHard;
    car.age = 6;
    const auto more = [&](const f1::Plan& plan) {
        car.follow(plan);
        std::fill_n(&car.used_ms[0][0], 2 * f1::kCompounds, 0);
        const int as_new = f1::replay(one_plan(race), 0, 0).back().time[1];
        const int used[f1::kCompounds][2] = {{40, 90}, {10, 3000}, {100, 250}};
        std::copy_n(&used[0][0], 2 * f1::kCompounds, &car.used_ms[0][0]);
        return f1::replay(one_plan(race), 0, 0).back().time[1] - as_new;
    };
    int ms = more({{{15, f1::kHard}}});
    expect(ms == 25 * 100, "a car gets the best set that it has left: %d ms more for the 25 laps on it (2500)", ms);
    ms = more({{{15, f1::kHard}, {22, f1::kHard}, {30, f1::kSoft}}});
    expect(ms == 7 * 100 + 8 * 250 + 10 * 40,
           "the same compound again: then that set is gone, and it gets the next one (%d ms, 3100)", ms);
    ms = more({{{15, f1::kSoft}, {22, f1::kMedium}, {30, f1::kMedium}}});
    expect(ms == 7 * 40 + 8 * 10 + 10 * 3000, "for every compound (%d ms, 30360)", ms);

    race.sc_span = 1;  // one comes out on the next lap, and stays for 5: there the tyres cost no time
    std::fill(std::begin(race.sc_age), std::end(race.sc_age), static_cast<int8_t>(5));
    race.cars[0].pace_ms = 9000;  // so that it is out of the way after that
    for (auto& best : car.sc_compound) {
        best[0] = f1::kHard;
        best[1] = f1::kSoft;
    }
    ms = more({{{30, f1::kHard}, {35, f1::kSoft}}});
    expect(ms == 20 * 40 + 5 * 90,
           "also at a stop that a safety car brings: softs on lap 11, and again on lap 35 (%d ms, 1250)", ms);
}

void test_plans() {
    std::printf("Which plan a car follows\n");
    f1::Race race = quiet_race(3, 10, 60);
    f1::Car& car = race.cars[1];
    car.plans[1] = {{{30, f1::kHard}}};
    car.plans[3] = {{{20, f1::kHard}, {30, f1::kSoft}, {45, f1::kHard}}};
    car.plan_end[0] = 26;
    car.plan_end[1] = car.plan_end[2] = 166;
    constexpr int kRaces = 8000;
    int count[4] = {};
    for (int r = 0; r < kRaces; ++r) {
        ++count[stops_of(race, 1, r).size()];
    }
    const int share[4] = {26, 140, 0, 90};
    for (int k = 0; k < 4; ++k) {
        const double p = share[k] / 256.0;
        const double z = p > 0 ? (count[k] - kRaces * p) / std::sqrt(kRaces * p * (1 - p)) : count[k];
        expect(std::fabs(z) < 4, "%d stops in %.4f of the races (%.4f), z = %+.2f", k,
               static_cast<double>(count[k]) / kRaces, p, z);
    }
    race.cars[2] = race.cars[1];
    bool together = true;
    for (int r = 0; r < 500; ++r) {
        together = together && stops_of(race, 1, r).size() == stops_of(race, 2, r).size();
    }
    expect(together, "two cars with the same choice make the same one in every race");
}

void test_cover() {
    std::printf("Covering a stop\n");
    f1::Race race = quiet_race(3, 10, 40);
    race.cars[1].gap_ms = 60000;
    race.cars[2].gap_ms = 62000;
    race.cover_gap_ms = 3000;
    race.cover_laps = 8;
    race.cars[2].follow({{{15, f1::kHard}}});
    const auto stop_lap = [&](int planned) {
        race.cars[1].follow({{{planned, f1::kHard}}});
        const auto laps = f1::replay(one_plan(race), 0, 0);
        for (std::size_t i = 0; i < laps.size(); ++i) {
            if (laps[i].stopped[1]) {
                return race.lap + 1 + static_cast<int>(i);
            }
        }
        return 0;
    };
    int lap = stop_lap(20);
    expect(lap == 16, "the car ahead planned lap 20, and answers a stop on lap 15 on lap %d (16)", lap);
    lap = stop_lap(30);
    expect(lap == 22, "one that planned lap 30 comes in on lap %d (22)", lap);
    race.cars[2].gap_ms = 64000;
    lap = stop_lap(20);
    expect(lap == 20, "a car 4 s behind is no threat: lap %d (20)", lap);
    race.cars[2].gap_ms = 62000;
    race.cars[2].follow({{{14, f1::kHard}}});
    lap = stop_lap(20);
    expect(lap == 20, "tyres that have done 4 laps are not changed for it: lap %d (20)", lap);
}

void test_firm() {
    std::printf("Another car that follows its plan to the lap\n");
    f1::Race race = quiet_race(4, 10, 40);
    race.cars[1].gap_ms = 60000;
    race.cars[2].gap_ms = 62000;
    race.cover_gap_ms = 3000;
    race.cover_laps = 8;
    std::fill(std::begin(race.plan_shift), std::end(race.plan_shift), static_cast<int8_t>(3));
    race.cars[1].follow({{{20, f1::kHard}, {30, f1::kSoft}}});
    race.cars[2].follow({{{15, f1::kHard}}});
    race.cars[1].age = race.cars[2].age = 10;
    using Laps = std::vector<int>;
    const auto stop_laps = [&](int car) {
        Laps out;
        for (const f1::Stop& stop : stops_of(race, car)) {
            out.push_back(stop.lap);
        }
        return out;
    };
    expect(stop_laps(2) == Laps{18} && stop_laps(1) == Laps({19, 33}),
           "usually, a stop is up to chance, and the next car ahead answers it");
    race.firm = 1u << 1;
    expect(stop_laps(2) == Laps{18} && stop_laps(1) == Laps({20, 30}), "but not the stops of this one");

    // A safety car comes out for lap 11 of every race, because car 3 retires.
    race.cars[3].retire_span = 1;
    race.sc_per_retirement = 256;
    std::fill(std::begin(race.sc_laps), std::end(race.sc_laps), static_cast<int8_t>(1));
    std::fill(std::begin(race.sc_age), std::end(race.sc_age), static_cast<int8_t>(8));
    race.stop_window[f1::kSafetyCar] = 10;
    race.focus_window[f1::kSafetyCar] = 8;
    expect(stop_laps(2) == Laps{11} && stop_laps(1) == Laps({20, 30}),
           "old tyres are not changed behind a safety car, nor is a stop made nine laps early");
    race.focus_window[f1::kSafetyCar] = 9;
    expect(stop_laps(1) == Laps({11, 30}), "unless that is what the car would do whose plans are compared");
    race.cars[3].retire_span = 0;
    f1::set_neutral(race, f1::kSafetyCar, 0);
    expect(stop_laps(2) == Laps{11} && stop_laps(1) == Laps({20, 30}),
           "and it does not do so for the one that is out at the start");

    const f1::Race busy = busy_race(20, 17, 66);
    const std::vector<f1::Plan> plans = every_lap(busy, f1::kMedium);
    const auto laps = [&](int focus, const f1::Plan& plan, int other, const f1::Plan& its_plan, long long race_index) {
        f1::Query q = one_plan(busy, plan);
        q.focus = focus;
        q.race.cars[other].follow(its_plan);
        q.race.firm = 1u << other;
        return f1::replay(q, 0, race_index);
    };
    int different = 0;
    for (std::size_t r = 0; r < 200; ++r) {
        const f1::Plan& mine = plans[r % plans.size()];
        const f1::Plan& its = plans[7 * r % plans.size()];
        const long long race_index = static_cast<long long>(r);
        const auto a = laps(4, mine, 5, its, race_index);
        const auto b = laps(5, its, 4, mine, race_index);
        different += !std::equal(a.begin(), a.end(), b.begin(), [](const f1::LapRecord& x, const f1::LapRecord& y) {
            return std::equal(std::begin(x.time), std::begin(x.time) + 20, std::begin(y.time));
        });
    }
    expect(different == 0, "of two such cars, it does not matter which one's plans are compared: %d of 200 races differ", different);

    const auto places = [&](int focus, const f1::Plan& plan, int other, const f1::Plan& its_plan, bool both) {
        f1::Query q = one_plan(busy, plan);
        q.focus = focus;
        q.other = both ? other : -1;
        q.race.cars[other].follow(its_plan);
        q.race.firm = 1u << other;
        q.races = 500;
        return f1::run_cpu_ref(q).plans[0];
    };
    const auto same = [](const long long (&a)[f1::kMaxCars], const long long (&b)[f1::kMaxCars]) {
        return std::equal(std::begin(a), std::end(a), std::begin(b));
    };
    const f1::Tally one = places(4, plans[3], 5, plans[20], true);
    const f1::Tally two = places(5, plans[20], 4, plans[3], true);
    expect(one.checksum == two.checksum && same(one.other_finish, two.finish) && same(two.other_finish, one.finish),
           "so the same races tell the places of both");
    const f1::Tally alone = places(4, plans[3], 5, plans[20], false);
    expect(same(alone.finish, one.finish) && same(alone.other_finish, f1::Tally().finish), "if that is asked for");
}

void test_chances() {
    std::printf("Retirements and safety cars, against their probabilities\n");
    constexpr int kRaces = 40000;
    f1::Race race = quiet_race(20, 10, 60);
    set_retire_span(race, 1000);
    race.cars[0].retire_span = 500;
    f1::Query q = one_plan(race);
    q.races = kRaces;
    for (q.focus = 0; q.focus < 2; ++q.focus) {
        const f1::Tally t = f1::run_cpu_omp(q).plans[0];
        const double p = 50.0 / race.cars[q.focus].retire_span;
        const double z = (static_cast<double>(t.retired) - kRaces * p) / std::sqrt(kRaces * p * (1 - p));
        expect(std::fabs(z) < 4, "car %d retires in %.4f of the races (%.4f), z = %+.2f", q.focus,
               static_cast<double>(t.retired) / kRaces, p, z);
    }

    // The first lap of the only safety car is even over the next sc_span laps, and it lasts 5 laps.
    set_retire_span(race, 0);
    race.sc_span = 200;
    int with_sc = 0;
    int sc_laps = 0;
    for (int r = 0; r < 4000; ++r) {
        int laps = 0;
        for (const f1::LapRecord& lap : f1::replay(one_plan(race), 0, r)) {
            laps += lap.phase == f1::kSafetyCar;
        }
        with_sc += laps > 0;
        sc_laps += laps;
    }
    const double p_sc = 50.0 / 200.0;
    const double z_sc = (with_sc - 4000 * p_sc) / std::sqrt(4000 * p_sc * (1 - p_sc));
    const double expected_laps = (46 * 5 + 4 + 3 + 2 + 1) / 200.0;  // the last four starts are cut by the finish
    expect(std::fabs(z_sc) < 4, "%.4f of the races have a safety car (%.4f), z = %+.2f", with_sc / 4000.0, p_sc, z_sc);
    expect(std::fabs(sc_laps / 4000.0 - expected_laps) < 0.15, "%.3f laps per race behind it (%.3f)", sc_laps / 4000.0,
           expected_laps);

    // Brought out by a retirement: 128 of 256.
    race.sc_span = 0;
    set_retire_span(race, 1000);
    race.sc_per_retirement = 128;
    int races_with = 0;
    bool on_that_lap = true;
    for (int r = 0; r < 4000; ++r) {
        bool sc = false;
        int running = 20;
        for (const f1::LapRecord& lap : f1::replay(one_plan(race), 0, r)) {
            const int still = static_cast<int>(std::count_if(lap.time, lap.time + 20, [](int t) { return t < f1::kOutTime; }));
            on_that_lap = on_that_lap && (sc || lap.phase != f1::kSafetyCar || still < running);
            running = still;
            sc = sc || lap.phase == f1::kSafetyCar;
        }
        races_with += sc;
    }
    expect(on_that_lap, "a safety car that a retirement brings out comes on the lap of the retirement");
    const double p_any = 1.0 - std::pow(1.0 - 0.05 * 0.5, 20);
    const double z_any = (races_with - 4000 * p_any) / std::sqrt(4000 * p_any * (1 - p_any));
    expect(std::fabs(z_any) < 4, "20 cars, each bringing one out with 2.5%%: %.4f of the races (%.4f), z = %+.2f",
           races_with / 4000.0, p_any, z_any);
}

void test_duel() {
    std::printf("Two cars in clear air, against the normal distribution\n");
    f1::Race race = quiet_race(2, 10, 50);
    race.tyre_wear_ms[f1::kMedium] = 0;
    set_normal(race.lap_noise_ms, 400.0);
    double variance = 0.0;
    for (const int16_t x : race.lap_noise_ms) {
        variance += x * x / 256.0;
    }
    for (const int gap : {0, 1500, 4000}) {
        race.cars[1].gap_ms = gap;
        race.cars[1].pace_ms = 20;
        race.cars[0].pace_ms = 60;  // 40 laps * 40 ms = 1.6 s gained on average
        race.cars[0].pace_sd_ms = race.cars[1].pace_sd_ms = 50;
        f1::Race normalized = race;
        f1::normalize_pace(normalized);
        f1::Query q = one_plan(normalized);
        q.focus = 1;
        q.races = 200000;
        const f1::Tally t = f1::run_cpu_omp(q).plans[0];
        const double won = static_cast<double>(t.finish[0]) / static_cast<double>(q.races);
        double pace_variance = 0.0;
        for (const int16_t x : race.normal) {
            const int pace = x * 50 >> 10;
            pace_variance += (pace + 0.5) * (pace + 0.5) / 256.0;  // the shift rounds down: the mean is about -0.5
        }
        const double sd = std::sqrt(2 * 40 * variance + 2 * 40 * 40 * pace_variance);
        const double p = normal_cdf((1600 - gap - 0.5) / sd);  // a tie goes to the first car
        const double z = (won - p) / std::sqrt(p * (1 - p) / static_cast<double>(q.races));
        expect(std::fabs(won - p) < 0.005, "%d ms behind, 40 ms per lap faster: wins %.4f (%.4f), z = %+.2f", gap, won, p, z);
    }
}

void test_planner() {
    std::printf("Planner\n");
    f1::Race race = quiet_race(2, 10, 60);
    for (int c = 0; c < f1::kCompounds; ++c) {
        race.tyre_offset_ms[c] = 0;
        race.tyre_wear_ms[c] = 60;
    }
    // With equal wear on both stints, a car whose tyres have done a laps stops after (laps to go - a) / 2.
    for (const int age : {4, 10, 20}) {
        const f1::Plan plan = f1::Planner(race, 40000).plan(10, f1::kMedium, age, false);
        expect(plan.stops[0].lap == 10 + (50 - age) / 2 && plan.stops[1].lap == f1::kNoStop,
               "one stop, tyres %d laps old: lap %d (%d)", age, plan.stops[0].lap, 10 + (50 - age) / 2);
    }

    // Against every plan with up to three stops.
    race = quiet_race(2, 3, 26);
    race.tyre_wear_ms[f1::kSoft] = 180;
    race.tyre_wear_ms[f1::kMedium] = 120;
    race.tyre_wear_ms[f1::kHard] = 90;
    race.tyre_life[f1::kSoft] = 9;
    const int used[2][f1::kCompounds][2] = {{{3000, 3000}, {3000, 3000}, {0, 400}}, {{0, 700}, {150, 200}, {350, 1100}}};
    for (int c = 0; c < 2; ++c) {
        std::copy_n(&used[c][0][0], 2 * f1::kCompounds, &race.cars[c].used_ms[0][0]);
    }
    struct Case {
        int stop_cost;
        int car;  // whose tyres cost more than new ones; -1: nobody's
        f1::SetsLeft sets;
        const char* tyres;
        f1::SpecialRules rules = {};
    };
    constexpr int kNo = f1::kNoSet;
    const f1::SetsLeft two_each = {}, no_softs = {{{kNo, kNo}, {0, 0}, {0, 0}}}, few_sets = {{{kNo, kNo}, {0, 0}, {0, kNo}}};
    for (const Case& now :
         {Case{600, -1, two_each, "new tyres"}, Case{1800, -1, two_each, "new tyres"}, Case{9000, -1, two_each, "new tyres"},
          Case{600, 1, two_each, "used ones"}, Case{1800, 1, two_each, "used ones"}, Case{9000, 1, two_each, "used ones"},
          Case{600, 0, two_each, "new hards only"}, Case{1800, 0, two_each, "new hards only"},
          Case{600, -1, {{{0, kNo}, {0, kNo}, {0, kNo}}}, "one new set of each"},
          Case{600, -1, {{{4, 7}, {0, 0}, {0, 0}}}, "softs that will not last long"},
          Case{600, 1, {{{0, kNo}, {0, 0}, {0, 0}}}, "one set of softs"}, Case{600, 1, no_softs, "no softs"},
          Case{600, 1, {{{kNo, kNo}, {0, kNo}, {0, kNo}}}, "no softs, one set of the others"},
          Case{9000, -1, two_each, "no more than 12 laps for a set", {12, 0}},
          Case{9000, 1, {{{0, 3}, {2, 4}, {0, 5}}}, "no more than 12 laps for a set, and most are used", {12, 0}},
          Case{9000, -1, two_each, "two stops at least", {99, 2}}, Case{600, 1, two_each, "three stops at least", {99, 3}},
          Case{9000, 1, two_each, "10 laps for a set, and two stops at least", {10, 2}}}) {
        const int stop_cost = now.stop_cost;
        const f1::Planner planner(race, stop_cost, now.car, now.sets, now.rules);
        for (const bool two : {false, true}) {
            constexpr long long kNone = 1LL << 60;
            long long best = kNone;
            long long best_from[26][3][4];  // by the lap and the compound of the first stop, and the number of stops
            std::fill_n(&best_from[0][0][0], 26 * 3 * 4, kNone);
            std::array<f1::Stop, 3> s;
            const auto consider = [&](int count) {
                bool changed = two;
                f1::Plan plan;
                int compound = f1::kMedium;
                bool worth_it = true;
                for (int k = 0; k < count; ++k) {
                    plan.stops[k] = s[static_cast<std::size_t>(k)];
                    if (changed && now.rules.least_stops == 0 && plan.stops[k].lap > 21) {  // too late, if no rule asks for it
                        worth_it = false;
                        if (k > 0) {
                            return;
                        }
                    }
                    changed = changed || plan.stops[k].compound != compound;
                    compound = plan.stops[k].compound;
                }
                if (changed && count >= now.rules.least_stops) {
                    const long long cost = planner.cost(plan, 3, f1::kMedium, 2);
                    best = worth_it ? std::min(best, cost) : best;
                    if (count > 0) {
                        long long& from = best_from[s[0].lap][s[0].compound][count];
                        from = std::min(from, cost);
                    }
                }
            };
            consider(0);
            for (int a = 4; a <= 25; ++a) {
                for (int x = 0; x < 3; ++x) {
                    s[0] = {a, x};
                    consider(1);
                    for (int b = a + 5; b <= 25; ++b) {
                        for (int y = 0; y < 3; ++y) {
                            s[1] = {b, y};
                            consider(2);
                            for (int c = b + 5; c <= 25; ++c) {
                                for (int w = 0; w < 3; ++w) {
                                    s[2] = {c, w};
                                    consider(3);
                                }
                            }
                        }
                    }
                }
            }
            const f1::Plan plan = planner.plan(3, f1::kMedium, 2, two);
            const long long found = planner.cost(plan, 3, f1::kMedium, 2);
            int stops = 0;
            while (stops < f1::kMaxStops && plan.stops[stops].lap != f1::kNoStop) {
                ++stops;
            }
            expect(found == best && found < f1::Planner::kNotAllowed,
                   "a stop costs %d ms, %s, %s: %d stops, %lld ms (best of all plans %lld)", stop_cost, now.tyres,
                   two ? "free choice" : "must change compound", stops, found, best);

            // The best way on after each first stop.
            int wrong = 0;
            for (int lap = 4; lap <= 25; ++lap) {
                const int laps = lap - 3;
                const int wear = 120 * (2 * laps + laps * (laps - 1) / 2);
                const long long not_allowed = std::clamp(2 + laps - now.rules.most_laps, 0, laps);
                const long long before = race.tyre_offset_ms[f1::kMedium] * laps + wear + stop_cost +
                                         not_allowed * f1::Planner::kNotAllowed;
                for (int tyres = 0; tyres < 3; ++tyres) {
                    const long long(&from)[4] = best_from[lap][tyres];
                    constexpr int kExtra = 300;  // for each stop, on top
                    long long least = kNone;
                    for (int count = 1; count <= 3; ++count) {
                        const f1::Planner::Choice rest = planner.after_stop(count - 1, lap, tyres, two || tyres != f1::kMedium);
                        f1::Plan way = {{{lap, tyres}}};
                        std::copy_n(rest.plan.stops, count - 1, way.stops + 1);
                        const long long cost = planner.cost(way, 3, f1::kMedium, 2);
                        const bool legal = rest.cost < f1::Planner::kImpossible;
                        wrong += legal ? cost != from[count] || before + rest.cost != cost : from[count] != kNone;
                        least = std::min(least, from[count] + count * kExtra);
                    }
                    if (least < kNone) {
                        const f1::Plan with_it = planner.plan_with_stop(lap, f1::kMedium, tyres, two, kExtra);
                        long long cost = planner.cost(with_it, 3, f1::kMedium, 2);
                        for (const f1::Stop& stop : with_it.stops) {
                            cost += stop.lap != f1::kNoStop ? kExtra : 0;
                        }
                        wrong += cost != least || with_it.stops[0].lap != lap || with_it.stops[0].compound != tyres;
                    }
                }
            }
            expect(wrong == 0, "and so is the way on after each first stop, with none to two more: %d wrong", wrong);
        }
    }

    // Tyres that there are not are only for plans that would not be legal without them.
    const f1::Planner all(race, 600, 1), few(race, 600, 1, few_sets), none(race, 600, 1, {{{kNo, kNo}, {kNo, kNo}, {kNo, kNo}}});
    expect(none.cost({}, 3, f1::kMedium, 2) == all.cost({}, 3, f1::kMedium, 2),
           "the tyres on the car are not one of the sets left");
    const f1::Plan same_twice = {{{9, f1::kSoft}, {14, f1::kHard}, {19, f1::kHard}}};
    const long long missing = few.cost(same_twice, 3, f1::kMedium, 2) - all.cost(same_twice, 3, f1::kMedium, 2);
    expect(missing == 2 * f1::Planner::kNoSuchSet, "a plan that needs two sets that there are not: %lld", missing);
    const f1::Planner::Choice only = none.with_stops(1, 3, f1::kMedium, 2, false);
    expect(only.plan.stops[0].compound != f1::kMedium && only.cost > f1::Planner::kNoSuchSet &&
               only.cost < f1::Planner::kImpossible,
           "with no sets at all, a car still does the stop that it must");

    // The races only know which set the stop before has taken, so a plan has no more than two of a compound, one after the other,
    // unless both are alike.
    const f1::SetsLeft unlike = {{{0, 6}, {0, 0}, {2, kNo}}};
    const f1::Planner sparing(race, 600, -1, unlike);
    int plans = 0, twice = 0;
    std::string wrong;
    for (int first = 0; first < f1::kCompounds; ++first) {
        for (int stop = 4; stop < 16; ++stop) {
            for (int more = 0; more < f1::kMaxStops; ++more) {
                const auto found = sparing.after_stop(more, stop, first, true);
                if (found.cost >= f1::Planner::kNotAllowed) {
                    continue;
                }
                f1::Plan plan = {{{stop, first}, found.plan.stops[0], found.plan.stops[1]}};
                std::string tyres;
                for (const f1::Stop& s : plan.stops) {
                    tyres += s.lap == f1::kNoStop ? "" : std::string(1, "SMH"[s.compound]);
                }
                ++plans;
                twice += tyres[0] == tyres[1] || tyres[1] == tyres[2];
                const bool again = tyres.size() == 3 && tyres[0] == tyres[2] && (tyres[1] == tyres[0] || tyres[0] != 'M');
                if (again || (tyres.find("HH") != std::string::npos)) {
                    wrong += " " + tyres;
                }
            }
        }
    }
    expect(plans > 80 && twice > 5 && wrong.empty(), "no set is used twice in %d plans, %d with two sets of a compound:%s", plans,
           twice, wrong.c_str());
    std::string possible;
    for (const std::string tyres : {"MSM", "MMS", "SSM", "MSH", "SMS", "MMM", "SSS", "HSH", "HHS"}) {
        f1::Plan plan;
        for (int k = 0; k < 3; ++k) {
            plan.stops[k] = {8 + 5 * k, static_cast<int>(std::string("SMH").find(tyres[static_cast<std::size_t>(k)]))};
        }
        possible += sparing.cost(plan, 3, f1::kMedium, 2) < f1::Planner::kNotAllowed ? " " + tyres : "";
    }
    expect(possible == " MSM MMS SSM MSH", "with two mediums that are alike, two softs that are not, and one set of hards:%s",
           possible.c_str());

    // Nine laps are the most for softs. A set that has done 5 before has 4 left, and one that has done 12 has none.
    const f1::Planner fresh(race, 600), worn(race, 600, -1, {{{5, 12}, {0, 0}, {0, 0}}});
    std::vector<long long> more;
    for (const f1::Plan& plan : {f1::Plan{{{9, f1::kSoft}, {13, f1::kHard}}}, f1::Plan{{{9, f1::kSoft}, {15, f1::kHard}}},
                                 f1::Plan{{{9, f1::kSoft}, {21, f1::kHard}}},
                                 f1::Plan{{{5, f1::kSoft}, {9, f1::kSoft}, {14, f1::kHard}}}}) {
        more.push_back(worn.cost(plan, 3, f1::kMedium, 2) - fresh.cost(plan, 3, f1::kMedium, 2));
    }
    expect(more == std::vector<long long>{0, 2000, 5000, 5000},
           "what a set has done before counts for the longest stint: a second for each lap above it");

    // Where the laps per set are limited, each lap above that costs more than any race takes.
    const f1::SetsLeft some_used = {{{5, 12}, {0, 0}, {0, 0}}};
    const f1::Planner anything(race, 600, -1, some_used), limited(race, 600, -1, some_used, {10, 0});
    std::vector<long long> above;
    for (const f1::Plan& plan : {f1::Plan{{{11, f1::kHard}, {21, f1::kMedium}}}, f1::Plan{{{12, f1::kHard}, {21, f1::kMedium}}},
                                 f1::Plan{{{11, f1::kSoft}, {16, f1::kMedium}}}, f1::Plan{{{11, f1::kSoft}, {17, f1::kHard}}},
                                 f1::Plan{{{11, f1::kHard}}}, f1::Plan{}}) {
        above.push_back(limited.cost(plan, 3, f1::kMedium, 2) - anything.cost(plan, 3, f1::kMedium, 2));
    }
    for (long long& laps : above) {
        laps = laps % f1::Planner::kNotAllowed == 0 ? laps / f1::Planner::kNotAllowed : -1;
    }
    expect(above == std::vector<long long>{0, 1, 0, 1, 5, 15}, "with 10 laps for a set, also for what it did before the race");
    expect(limited.may_stay_on(2, 11) && !limited.may_stay_on(2, 12) && limited.may_stay_on(30, 4) && !limited.may_stay_on(30, 5),
           "the tyres on the car stay on until then, but at least until the next lap");
    const f1::Planner no_new(race, 600, -1, {{{3, 3}, {kNo, kNo}, {kNo, kNo}}}, {10, 0});
    expect(no_new.to_finish(4)[0] == f1::kSoft && no_new.after_stop(0, 4, f1::kSoft, true).cost < f1::Planner::kNoSuchSet,
           "rather more laps than allowed than tyres that the car does not have");
    const f1::Planner mediums(race, 600, -1, {{{0, 0}, {1, 1}, {0, 0}}}, {10, 0});
    expect(mediums.to_finish(4) == std::array<int, 3>{f1::kMedium, f1::kHard, f1::kSoft} &&
               mediums.to_finish(16) == std::array<int, 3>{f1::kHard, f1::kSoft, f1::kMedium},
           "if no set may go to the finish, one that has done a lap may be the best, but not if only new ones may");

    // What it says that a plan costs is what the car takes in the race.
    for (const f1::Plan& plan : {f1::Plan{}, f1::Plan{{{9, f1::kHard}, {17, f1::kHard}}},
                                 f1::Plan{{{8, f1::kSoft}, {13, f1::kHard}, {19, f1::kMedium}}},
                                 f1::Plan{{{10, f1::kMedium}, {15, f1::kMedium}, {20, f1::kSoft}}}}) {
        race.cars[1].follow(plan);
        const long long cost = f1::Planner(race, race.pit_loss_ms[f1::kGreen], 1).cost(plan, 3, f1::kMedium, race.cars[1].age);
        const long long time = f1::replay(one_plan(race), 0, 0).back().time[1] - f1::kTimeOrigin - race.cars[1].gap_ms;
        expect(cost == time, "alone on the track, a plan takes as long as it says: %lld ms (%lld)", cost, time);
    }
    race.lap = 23;
    const f1::Plan late = f1::Planner(race, 9000).plan(23, f1::kMedium, 20, false);
    expect(late.stops[0].lap > 23 && late.stops[0].lap < 26 && late.stops[0].compound != f1::kMedium,
           "with 3 laps to go, a car that must still change compound does so on lap %d", late.stops[0].lap);
    const f1::Plan once = f1::Planner(race, 9000, -1, {}, {999, 1}).plan(23, f1::kMedium, 20, true);
    expect(once.stops[0].lap > 23 && once.stops[0].lap < 26 && f1::Planner(race, 9000).plan(23, f1::kMedium, 20, true).stops[0].lap == f1::kNoStop,
           "and so does one that must still stop, on lap %d. Others go to the end", once.stops[0].lap);
}

void test_forecast() {
    std::printf("Forecast\n");
    const f1::Race race = busy_race(8, 30, 60);
    constexpr int kRaces = 400;
    const auto count = f1::forecast(race, kRaces, 1);
    f1::Query q = one_plan(race);
    q.focus = -1;
    std::vector<std::vector<long long>> expected(8, std::vector<long long>(8));
    for (int r = 0; r < kRaces; ++r) {
        const f1::LapRecord last = f1::replay(q, 0, r).back();
        for (int c = 0; c < 8; ++c) {
            int place = 0;
            for (int other = 0; other < 8; ++other) {
                place += last.time[other] < last.time[c] || (last.time[other] == last.time[c] && other < c);
            }
            ++expected[static_cast<std::size_t>(c)][static_cast<std::size_t>(place)];
        }
    }
    expect(count == expected, "%d races of 8 cars, each on its own plan: the places are those of the replays", kRaces);
}

void test_rejoin() {
    std::printf("Where a car comes out after a stop\n");
    // A stop costs the leader 20 s. The second car is 8 s behind, and the third one 30 s, but it is 1 s per lap faster.
    f1::Race race = quiet_race(3, 10, 30);
    std::fill(std::begin(race.tyre_offset_ms), std::end(race.tyre_offset_ms), 0);
    std::fill(std::begin(race.tyre_wear_ms), std::end(race.tyre_wear_ms), 0);
    race.cars[1].gap_ms = 8000;
    race.cars[2].gap_ms = 30500;
    race.cars[2].pace_ms = -1000;
    const std::vector<f1::Rejoin> quiet = f1::rejoin(race, 0, every_lap(race, f1::kHard), 50);
    bool right = quiet.size() == 19;
    for (const f1::Rejoin& stop : quiet) {  // after a stop on lap 20, the third car has gained 11 s
        const std::size_t ahead = stop.lap < 20 ? 1 : 2;
        right = right && stop.lap == race.lap + 1 + static_cast<int>(&stop - quiet.data()) && stop.place[ahead] == 50 &&
                stop.behind[ahead] == 50;
    }
    expect(right, "a leader who loses 20 s: 2nd after a stop on lap 11 to 19, and 3rd once a faster car is less than 20 s behind");
    const std::vector<f1::Rejoin> never = f1::rejoin(race, 0, {{}}, 50);
    expect(never.size() == 1 && never[0].lap == f1::kNoStop && never[0].place == std::vector<long long>(3) &&
               never[0].behind == never[0].place,
           "nowhere without a stop");
    const auto in_short = [](std::vector<long long> place, std::vector<long long> behind) {
        const f1::RejoinSummary s = f1::summary({11, std::move(place), std::move(behind)});
        return std::vector<int>{s.first + 1, s.last + 1, s.ahead, static_cast<int>(std::lround(100.0 * s.share))};
    };
    expect(in_short({0, 1, 8, 1}, {2, 0, 7, 1}) == std::vector<int>{3, 3, 2, 70} &&
               in_short({0, 11, 78, 11}, {50, 0, 50, 0}) == std::vector<int>{2, 4, 0, 50} &&
               in_short({5, 0, 4, 1}, {4, 0, 1, 0}) == std::vector<int>{1, 3, -1, 50} &&
               in_short({5, 5}, {5, 0}) == std::vector<int>{1, 2, -1, 50} &&
               in_short({0, 0, 0, 0}, {0, 0, 0, 0})[3] == 0,
           "in short: the places without the best and the worst tenth of the races, and who is most often ahead");

    for (const f1::Phase phase : {f1::kGreen, f1::kVsc, f1::kSafetyCar}) {
        f1::Query q;
        q.race = busy_race(12, 20, 44);
        f1::set_neutral(q.race, phase, 0);
        q.focus = 3;
        q.race.cars[3].age = 2;  // so on the first laps, nothing brings its stop forward
        // For any tyres and in any order, some with another stop on the next lap, two of them for the same lap, and one
        // without a stop.
        q.plans = every_lap(q.race, f1::kSoft);
        for (std::size_t k = 0; k < q.plans.size(); ++k) {
            f1::Stop(&stops)[f1::kMaxStops] = q.plans[k].stops;
            stops[0].compound = static_cast<int>(k % 3);
            if (k % 4 == 1) {
                stops[1] = {stops[0].lap + 1, f1::kMedium};
            }
        }
        q.plans.push_back({{{23, f1::kSoft}}});
        q.plans.push_back({});
        std::rotate(q.plans.begin(), q.plans.begin() + 9, q.plans.end());
        q.seed = 7;
        constexpr int kRaces = 200;
        const std::vector<f1::Rejoin> found = f1::rejoin(q.race, q.focus, q.plans, kRaces, q.seed);
        bool same = found.size() == q.plans.size();
        int early = 0;
        int retired = 0;
        for (std::size_t k = 0; same && k < found.size(); ++k) {
            std::vector<long long> place(12);
            std::vector<long long> behind(12);
            const int lap = q.plans[k].stops[0].lap;
            const std::size_t planned = static_cast<std::size_t>(lap - q.race.lap - 1);
            for (int r = 0; r < kRaces && lap != f1::kNoStop; ++r) {
                const std::vector<f1::LapRecord> laps = f1::replay(q, static_cast<int>(k), r);
                std::size_t stop = 0;
                while (stop < laps.size() && !laps[stop].stopped[q.focus]) {
                    ++stop;
                }
                if (stop < planned) {
                    ++early;
                    continue;
                }
                const int(&time)[f1::kMaxCars] = laps[planned + 1].time;
                if (time[q.focus] >= f1::kOutTime) {
                    ++retired;
                    continue;
                }
                std::size_t ahead = 0;
                int next = -1;
                for (int c = 0; c < 12; ++c) {
                    if (std::make_pair(time[c], c) < std::make_pair(time[q.focus], q.focus)) {
                        ++ahead;
                        next = next < 0 || std::make_pair(time[next], next) < std::make_pair(time[c], c) ? c : next;
                    }
                }
                ++place[ahead];
                if (next >= 0) {
                    ++behind[static_cast<std::size_t>(next)];
                }
            }
            same = found[k].lap == lap && found[k].place == place && found[k].behind == behind;
        }
        expect(same && early > 0 && retired > 0,
               "from %s on: as in %d replays of each of %zu plans, without the %d stops that a safety car brings forward and "
               "the %d in which the car retires",
               f1::to_string(phase), kRaces, found.size(), early, retired);
    }
}

void test_wrong_queries() {
    std::printf("Queries that no engine accepts\n");
    const auto rejected = [](const std::function<void(f1::Query&)>& change) {
        f1::Query q = one_plan(quiet_race(3, 10, 40), {{{20, f1::kHard}, {30, f1::kSoft}}});
        q.races = 1;
        change(q);
        try {
            f1::run_cpu_ref(q);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    expect(!rejected([](f1::Query&) {}), "a good one is accepted");
    expect(rejected([](f1::Query& q) { q.focus = -1; }) && rejected([](f1::Query& q) { q.focus = 3; }) &&
               rejected([](f1::Query& q) { q.other = -2; }) && rejected([](f1::Query& q) { q.other = 3; }),
           "no such car");
    expect(rejected([](f1::Query& q) { q.race.cars[0].out = true; }), "a car that is out");
    expect(rejected([](f1::Query& q) { q.plans.clear(); }), "no plan");
    expect(rejected([](f1::Query& q) { q.races = 0; }), "no races");
    expect(rejected([](f1::Query& q) { q.plans[0].stops[0].lap = 10; }), "a stop on a lap that is over");
    expect(rejected([](f1::Query& q) { q.plans[0].stops[1].lap = 40; }), "a stop on the last lap");
    expect(rejected([](f1::Query& q) { std::swap(q.plans[0].stops[0], q.plans[0].stops[1]); }), "stops out of order");
    expect(rejected([](f1::Query& q) { q.plans[0].stops[2].compound = 3; }), "an unknown compound");
    const auto wake = [&](int reach, int cost) {
        return !rejected([&](f1::Query& q) {
            q.race.follow_gap_ms[f1::kGreen] = 700;
            q.race.wake_ms = reach;
            q.race.wake_cost = cost;
        });
    };
    expect(wake(5120, 35) && !wake(5121, 35) && wake(700, 255) && !wake(700, 256) && !wake(-1, 1),
           "a wake that holds a car back by more than the following distance");
    const auto sets = [&](int best, int next) {
        return !rejected([&](f1::Query& q) {
            q.race.cars[2].used_ms[f1::kSoft][0] = best;
            q.race.cars[2].used_ms[f1::kSoft][1] = next;
        });
    };
    expect(sets(0, 4095) && sets(90, 90) && !sets(91, 90) && !sets(0, 4096) && !sets(-1, 0),
           "used tyres that are faster than new ones, or than a better set, or slower than 4095 ms per lap");
    const auto largest_gap = [&](int used_ms) {
        int accepted = 0;
        for (int step = f1::kOutTime; step > 0; step /= 2) {
            accepted += rejected([&](f1::Query& q) {
                q.race.cars[2].gap_ms = accepted + step;
                q.race.cars[2].used_ms[f1::kSoft][1] = used_ms;
            }) ? 0 : step;
        }
        return accepted;
    };
    const int gap = largest_gap(0);
    const int less = gap - largest_gap(4000);
    expect(gap > 1000000 && less == 30 * 4000,
           "a car that could lose too much time: %d ms behind, and %d less on used tyres", gap, less);
}

void test_same_luck() {
    std::printf("Plans and runs\n");
    f1::Query q;
    q.race = busy_race(20, 17, 66);
    q.focus = 1;
    q.plans = every_lap(q.race, f1::kMedium);
    q.plans.push_back(q.plans[0]);
    q.races = 3000;
    const f1::Result all = f1::run_cpu_omp(q);
    const f1::Tally& same = all.plans.back();
    expect(same.checksum == all.plans[0].checksum && same.wins_gained == 0 && same.wins_lost == 0 && same.places == 0 &&
               same.places_squared == 0,
           "the same plan has the same races");
    bool different = true;
    bool consistent = true;
    for (std::size_t k = 1; k + 1 < q.plans.size(); ++k) {
        const f1::Tally& t = all.plans[k];
        different = different && t.checksum != all.plans[0].checksum;
        consistent = consistent && t.wins_gained - t.wins_lost == t.finish[0] - all.plans[0].finish[0];
    }
    expect(different, "every other lap to stop on has other races");
    expect(consistent, "wins gained and lost add up to the difference in wins");

    f1::Query part = q;
    part.races = 1200;
    f1::Result sum = f1::run_cpu_ref(part);
    part.first_race = 1200;
    part.races = 1800;
    const f1::Result rest = f1::run_cpu_ref(part);
    bool equal = true;
    for (std::size_t k = 0; k < q.plans.size(); ++k) {
        sum.plans[k].add(rest.plans[k]);
        equal = equal && sum.plans[k].checksum == all.plans[k].checksum &&
                std::equal(std::begin(sum.plans[k].finish), std::end(sum.plans[k].finish), std::begin(all.plans[k].finish));
    }
    expect(equal, "1200 and 1800 races on one thread are the 3000 races of cpu_omp");

    // Sharing the luck is what makes two plans comparable: the variance of the difference in places.
    double paired = 0.0;
    double independent = 0.0;
    for (std::size_t k = 1; k + 1 < 6; ++k) {
        const f1::Tally& t = all.plans[k];
        const double n = static_cast<double>(q.races);
        const double mean = static_cast<double>(t.places) / n;
        paired += static_cast<double>(t.places_squared) / n - mean * mean;
        for (const f1::Tally* one : {&t, &all.plans[0]}) {
            double m = 0.0;
            double m2 = 0.0;
            for (int p = 0; p < f1::kMaxCars; ++p) {
                m += p * static_cast<double>(one->finish[p]) / n;
                m2 += p * p * static_cast<double>(one->finish[p]) / n;
            }
            independent += m2 - m * m;
        }
    }
    expect(paired < 0.7 * independent, "variance of the difference in places is %.2f of that with independent races",
           paired / independent);
}

}  // namespace

int main() {
    return run_all(test_generator, test_lap_times, test_traffic, test_wake, test_passes, test_safety_car, test_place,
                   test_neutral_left, test_cheap_stops, test_used_tyres, test_plans, test_cover, test_firm, test_chances,
                   test_duel, test_planner, test_forecast, test_rejoin, test_wrong_queries, test_same_luck);
}
