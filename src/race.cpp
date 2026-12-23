#include "f1/race.h"

#include <algorithm>
#include <stdexcept>

namespace f1 {
namespace {

void require(bool ok, const char* what) {
    if (!ok) {
        throw std::invalid_argument(std::string("race: ") + what);
    }
}

// The slowest and the fastest pace of the day that a car can draw.
int slowest_pace(const Race& race, const Car& car) {
    return car.pace_ms + (*std::max_element(std::begin(race.normal), std::end(race.normal)) * car.pace_sd_ms >> 10);
}

int fastest_pace(const Race& race, const Car& car) {
    return car.pace_ms + (*std::min_element(std::begin(race.normal), std::end(race.normal)) * car.pace_sd_ms >> 10);
}

}  // namespace

void check(const Race& race) {
    require(race.num_cars >= 2 && race.num_cars <= kMaxCars, "needs 2 to 22 cars");
    require(race.lap >= 0 && race.lap < race.laps && race.laps <= kMaxLaps, "laps out of range");
    require(race.retire_span >= 0 && race.sc_span >= 0 && race.vsc_span >= 0, "event spans must not be negative");
    require(std::max({race.retire_span, race.sc_span, race.vsc_span}) < 1 << 15, "event spans must be below 32768");
    require(race.sc_per_retirement >= 0 && race.vsc_per_retirement >= 0 &&
                race.sc_per_retirement + race.vsc_per_retirement <= 256,
            "chances of a safety car must add up to at most 256");
    for (int c = 0; c < kCompounds; ++c) {
        require(race.tyre_offset_ms[c] >= 0 && race.tyre_offset_ms[c] < 4096, "tyre offsets must be in [0, 4096)");
        require(race.tyre_wear_ms[c] >= 0 && race.tyre_wear_ms[c] < 256, "tyre wear must be in [0, 256)");
    }
    for (int p = 0; p < kPhases; ++p) {
        require(race.pit_loss_ms[p] >= 0 && race.pit_loss_ms[p] < 1 << 16, "pit losses must be in [0, 65536)");
        require(race.follow_gap_ms[p] >= 0 && race.follow_gap_ms[p] < 4096, "follow gaps must be in [0, 4096)");
        require(race.stop_window[p] >= 0 && race.stop_window[p] < 32, "stop windows must be in [0, 32)");
    }
    require(race.sc_catch_ms >= 0 && race.sc_catch_ms <= race.pit_loss_ms[kSafetyCar],
            "a stop behind the safety car must cost more than a lap closing up gains");
    require(race.cover_laps >= 0 && race.cover_laps < 32 && race.cover_gap_ms >= 0, "cover out of range");

    const int to_go = race.laps - race.lap;
    const int fastest_noise = *std::min_element(std::begin(race.lap_noise_ms), std::end(race.lap_noise_ms));
    const int slowest_noise = *std::max_element(std::begin(race.lap_noise_ms), std::end(race.lap_noise_ms));
    require(*std::min_element(std::begin(race.pass_ms), std::end(race.pass_ms)) >= 0, "pass_ms must not be negative");
    require(*std::min_element(std::begin(race.pit_delay_ms), std::end(race.pit_delay_ms)) >= 0,
            "pit_delay_ms must not be negative");

    // No car can be quicker than the reference car by more than kTimeOrigin over the race, nor lose so much that it
    // would come after the retired ones, even with the best or worst luck on every lap.
    const int worst_offset = *std::max_element(std::begin(race.tyre_offset_ms), std::end(race.tyre_offset_ms));
    const int worst_wear = *std::max_element(std::begin(race.tyre_wear_ms), std::end(race.tyre_wear_ms));
    const int worst_stop = *std::max_element(std::begin(race.pit_loss_ms), std::end(race.pit_loss_ms)) +
                           *std::max_element(std::begin(race.pit_delay_ms), std::end(race.pit_delay_ms));
    const int worst_queue = kMaxCars * *std::max_element(std::begin(race.follow_gap_ms), std::end(race.follow_gap_ms));
    for (int c = 0; c < race.num_cars; ++c) {
        const Car& car = race.cars[c];
        if (car.out) {
            continue;
        }
        require(car.gap_ms >= 0, "gaps must not be negative");
        require(car.compound >= 0 && car.compound < kCompounds && car.age >= 0 && car.age < kMaxLaps,
                "tyres out of range");
        require(car.pace_sd_ms >= 0 && car.pace_sd_ms < 4096, "pace_sd_ms must be in [0, 4096)");
        const long long fastest = kTimeOrigin + static_cast<long long>(to_go) * (fastest_noise + fastest_pace(race, car));
        const long long slowest = kTimeOrigin + car.gap_ms + worst_queue + kMaxStops * static_cast<long long>(worst_stop) +
                                  static_cast<long long>(to_go) * (slowest_noise + slowest_pace(race, car) + worst_offset) +
                                  static_cast<long long>(worst_wear) * to_go * (2 * car.age + to_go) / 2;
        require(fastest >= 0, "a car could gain too much time: call normalize_pace()");
        require(slowest < kOutTime, "a car could lose too much time");
        int previous = race.lap;
        for (const Stop& stop : car.plan.stops) {
            require(stop.lap == kNoStop || (stop.lap > previous && stop.lap < race.laps), "stops must be in order of lap");
            require(stop.compound >= 0 && stop.compound < kCompounds, "stops need a compound");
            previous = stop.lap;
        }
    }
}

void normalize_pace(Race& race) {
    int fastest = 1 << 30;
    for (int c = 0; c < race.num_cars; ++c) {
        if (!race.cars[c].out) {
            fastest = std::min(fastest, fastest_pace(race, race.cars[c]));
        }
    }
    for (int c = 0; c < race.num_cars; ++c) {
        race.cars[c].pace_ms -= fastest;
    }
}

}  // namespace f1
