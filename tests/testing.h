// What the test programs share: a counter of failures and small races with known properties.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <exception>
#include <vector>

#include "f1/engine.h"

namespace testing {

inline int failures = 0;

inline void expect(bool ok, const char* format, ...) {
    std::printf("  [%s] ", ok ? "PASS" : "FAIL");
    va_list args;
    va_start(args, format);
    std::vprintf(format, args);
    va_end(args);
    std::printf("\n");
    failures += !ok;
}

// The last line, and the exit code. What has been printed is written at once: see done() in apps/cli.h.
inline int summary() {
    std::printf("\n%s (%d failure%s)\n", failures == 0 ? "OK" : "FAILED", failures, failures == 1 ? "" : "s");
    std::fflush(stdout);
    return failures == 0 ? 0 : 1;
}

// Runs the tests one by one and returns the exit code. A test that throws has failed.
template <typename... Tests>
int run_all(Tests... tests) {
    const auto run = [](void (*test)()) {
        try {
            test();
        } catch (const std::exception& e) {
            expect(false, "%s", e.what());
        }
        std::fflush(stdout);
    };
    (run(tests), ...);
    return summary();
}

// The normal quantile, by bisection: exact enough for tables of integers.
inline double normal_quantile(double p) {
    double lo = -9.0;
    double hi = 9.0;
    for (int i = 0; i < 80; ++i) {
        const double mid = 0.5 * (lo + hi);
        (0.5 * std::erfc(-mid / std::sqrt(2.0)) < p ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

inline double normal_cdf(double z) {
    return 0.5 * std::erfc(-z / std::sqrt(2.0));
}

inline void set_normal(int16_t (&table)[256], double sd) {
    for (int i = 0; i < 256; ++i) {
        table[i] = static_cast<int16_t>(std::lround(sd * normal_quantile((i + 0.5) / 256.0)));
    }
}

// Cars that do not touch each other, on a track where nothing happens by chance.
inline f1::Race quiet_race(int cars, int lap, int laps) {
    f1::Race race;
    race.num_cars = cars;
    race.lap = lap;
    race.laps = laps;
    race.tyre_offset_ms[f1::kSoft] = 0;
    race.tyre_offset_ms[f1::kMedium] = 200;
    race.tyre_offset_ms[f1::kHard] = 400;
    race.tyre_wear_ms[f1::kSoft] = 100;
    race.tyre_wear_ms[f1::kMedium] = 50;
    race.tyre_wear_ms[f1::kHard] = 20;
    for (int& life : race.tyre_life) {
        life = f1::kMaxLaps;
    }
    race.pit_loss_ms[f1::kGreen] = 20000;
    race.pit_loss_ms[f1::kVsc] = 13000;
    race.pit_loss_ms[f1::kSafetyCar] = 11000;
    race.sc_catch_ms = 25000;
    for (int& gap : race.follow_gap_ms) {
        gap = 1;
    }
    set_normal(race.normal, 1024.0);
    for (int i = 0; i < 256; ++i) {
        race.sc_laps[i] = 5;
        race.vsc_laps[i] = 2;
        race.sc_age[i] = 127;
    }
    for (int c = 0; c < cars; ++c) {
        race.cars[c].gap_ms = std::min(60000, 400000 / cars) * c;
    }
    return race;
}

// A race in which everything happens: traffic, stops, safety cars, retirements.
inline f1::Race busy_race(int cars, int lap, int laps) {
    f1::Race race = quiet_race(cars, lap, laps);
    set_normal(race.lap_noise_ms, 420.0);
    for (int i = 0; i < 256; ++i) {
        race.pass_ms[i] = static_cast<int16_t>(300 + 7 * i);
        race.pit_delay_ms[i] = static_cast<int16_t>(i < 128 ? 0 : i < 243 ? 12 * (i - 128) : 1380 + 500 * (i - 243));
        race.plan_shift[i] = static_cast<int8_t>(std::lround(4.0 * normal_quantile((i + 0.5) / 256.0)));
        race.sc_laps[i] = static_cast<int8_t>(3 + i * 4 / 256);
        race.vsc_laps[i] = static_cast<int8_t>(1 + i * 3 / 256);
        race.sc_age[i] = static_cast<int8_t>(4 + i / 10);
    }
    race.follow_gap_ms[f1::kGreen] = 700;
    race.follow_gap_ms[f1::kVsc] = 700;
    race.follow_gap_ms[f1::kSafetyCar] = 1000;
    race.wake_ms = 4000;
    race.wake_cost = 38;
    race.stop_window[f1::kVsc] = 3;
    race.stop_window[f1::kSafetyCar] = 6;
    race.focus_window[f1::kVsc] = 4;
    race.focus_window[f1::kSafetyCar] = 12;
    race.cover_gap_ms = 4000;
    race.cover_laps = 8;
    race.sc_span = 200;
    race.vsc_span = 150;
    race.sc_per_retirement = 90;
    race.vsc_per_retirement = 60;
    const int to_go = laps - lap;
    for (int c = 0; c < cars; ++c) {
        f1::Car& car = race.cars[c];
        car.gap_ms = 1700 * c + 90 * c * c % 1300;
        car.pace_ms = 60 * c;
        car.pace_sd_ms = 120;
        car.compound = c % 3;
        car.age = std::min(lap, 5 + 7 * c % 11);
        car.retire_span = 1000 - 45 * c;
        for (int k = 1; k < laps; ++k) {
            const int left = laps - k + c % 5;
            car.sc_compound[k][0] = static_cast<int8_t>(left > 27 ? f1::kHard : left > 14 ? f1::kMedium : f1::kSoft);
            car.sc_compound[k][1] = static_cast<int8_t>(left > 42 || left <= 14 ? f1::kMedium : f1::kSoft);
        }
        for (int k = 0; k < f1::kCompounds; ++k) {
            car.used_ms[k][0] = 45 * ((c + k) % 4);
            car.used_ms[k][1] = car.used_ms[k][0] + 35 * ((2 * c + k) % 5);
        }
        if (to_go > 24) {
            for (int k = 1; k <= f1::kMaxStops; ++k) {
                for (int i = 0; i < k; ++i) {
                    const int change = c % 4 == 1 ? 0 : i;  // these cars take the same compound at all their stops
                    car.plans[k].stops[i] = {lap + 1 + i * to_go / (k + 1) + (5 * c + 3 * k) % (to_go / (k + 1) - 1),
                                             (c + k + change) % 3};
                }
            }
            car.plan_end[0] = 10 * (c % 5);
            car.plan_end[1] = 90 + 6 * c;
            car.plan_end[2] = 250 - c % 2 * 20;
        }
    }
    f1::normalize_pace(race);
    return race;
}

inline void set_retire_span(f1::Race& race, int span) {
    for (f1::Car& car : race.cars) {
        car.retire_span = span;
    }
}

// Stopping for `compound` at the end of each lap from the next one to the last but one.
inline std::vector<f1::Plan> every_lap(const f1::Race& race, int compound) {
    std::vector<f1::Plan> plans;
    for (int lap = race.lap + 1; lap < race.laps; ++lap) {
        f1::Plan plan;
        plan.stops[0] = {lap, compound};
        plans.push_back(plan);
    }
    return plans;
}

}  // namespace testing
