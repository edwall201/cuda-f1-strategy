// Checks the reference engine, cpu_ref, against results worked out by hand or from a formula: the generator, lap times,
// stops, traffic, safety cars, retirements, reactions to other cars, the planner, and that plans share their luck.

#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "f1/philox.h"
#include "f1/planner.h"
#include "testing.h"

using namespace testing;

namespace {

f1::Query one_plan(const f1::Race& race, const f1::Plan& plan = {}) {
    f1::Query q;
    q.race = race;
    q.plans = {plan};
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
    for (int c = 0; c < 3; ++c) {
        race.cars[c] = {1000 * c, 2000, 0, f1::kSoft, 0, false, {}};
    }
    race.cars[3] = {3000, 0, 0, f1::kSoft, 0, false, {}};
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
    race.neutral_phase = f1::kSafetyCar;  // it comes out now, for 5 laps
    race.stop_window[f1::kSafetyCar] = 10;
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
    race.neutral_laps = 2;
    laps = f1::replay(one_plan(race), 0, 0);
    expect(laps[0].time[3] == front + 15000 && laps[2].phase == f1::kSafetyCar && laps[3].phase == f1::kGreen,
           "one that has been out for 2 laps stays for 3, and the field closes up at once");
    race.neutral_laps = 0;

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
    for (int lap = 0; lap <= race.laps; ++lap) {
        race.sc_compound[lap][0] = f1::kHard;
        race.sc_compound[lap][1] = f1::kSoft;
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
    race.neutral_phase = f1::kSafetyCar;
    stops = stops_of(race, 0, 0, {{{13, f1::kSoft}}});
    expect(stops.size() == 1 && stops[0].lap == 13 && stops[0].compound == f1::kSoft,
           "what to do about a safety car that is out at the start is up to the plan");
    expect(stops_of(race, 1).size() == 1, "the others react to it");
    race.neutral_phase = f1::kGreen;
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
    race.neutral_phase = f1::kSafetyCar;
    race.neutral_laps = 1;
    expect(stops_of(race, 3).empty(), "nor when the safety car has been out for a lap");
}

void test_plans() {
    std::printf("Which plan a car follows\n");
    f1::Race race = quiet_race(2, 10, 60);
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
}

void test_chances() {
    std::printf("Retirements and safety cars, against their probabilities\n");
    constexpr int kRaces = 40000;
    f1::Race race = quiet_race(20, 10, 60);
    race.retire_span = 500;
    f1::Query q = one_plan(race);
    q.races = kRaces;
    const f1::Tally t = f1::run_cpu_omp(q).plans[0];
    const double p = 50.0 / 500.0;
    const double z = (static_cast<double>(t.retired) - kRaces * p) / std::sqrt(kRaces * p * (1 - p));
    expect(std::fabs(z) < 4, "a car retires in %.4f of the races (%.4f), z = %+.2f",
           static_cast<double>(t.retired) / kRaces, p, z);

    // The first lap of the only safety car is even over the next sc_span laps, and it lasts 5 laps.
    race.retire_span = 0;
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
    race.retire_span = 1000;
    race.sc_per_retirement = 128;
    int races_with = 0;
    for (int r = 0; r < 4000; ++r) {
        bool sc = false;
        for (const f1::LapRecord& lap : f1::replay(one_plan(race), 0, r)) {
            sc = sc || lap.phase == f1::kSafetyCar;
        }
        races_with += sc;
    }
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
    for (const int stop_cost : {600, 1800, 9000}) {
        const f1::Planner planner(race, stop_cost);
        for (const bool two : {false, true}) {
            long long best = 1LL << 60;
            std::array<f1::Stop, 3> s;
            const auto consider = [&](int count) {
                bool changed = two;
                f1::Plan plan;
                int compound = f1::kMedium;
                for (int k = 0; k < count; ++k) {
                    plan.stops[k] = s[static_cast<std::size_t>(k)];
                    changed = changed || plan.stops[k].compound != compound;
                    compound = plan.stops[k].compound;
                }
                if (changed) {
                    best = std::min(best, planner.cost(plan, 3, f1::kMedium, 2));
                }
            };
            consider(0);
            for (int a = 4; a <= 21; ++a) {
                for (int x = 0; x < 3; ++x) {
                    s[0] = {a, x};
                    consider(1);
                    for (int b = a + 5; b <= 21; ++b) {
                        for (int y = 0; y < 3; ++y) {
                            s[1] = {b, y};
                            consider(2);
                            for (int c = b + 5; c <= 21; ++c) {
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
            expect(found == best, "a stop costs %d ms, %s: %d stops, %lld ms (best of all plans %lld)", stop_cost,
                   two ? "free choice" : "must change compound", stops, found, best);
        }
    }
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
    return run_all(test_generator, test_lap_times, test_traffic, test_safety_car, test_cheap_stops, test_plans,
                   test_cover, test_chances, test_duel, test_planner, test_same_luck);
}
