// The limits of the engines that pack a car into a few words: every engine but cpu_ref, cpu_omp and gpu_v0.
#pragma once

#include <algorithm>
#include <stdexcept>

#include "f1/race.h"

namespace f1 {

constexpr int kPaceBias = 1 << 15;  // added to a pace, which then has 17 bits
constexpr int kFitBias = 128;  // added to the lap that tyres were fitted on
constexpr int kNever = 127;  // the lap of an event that does not happen

// Throws if a pace could leave its 17 bits.
inline void check_packed(const Race& race) {
    const auto spread = std::minmax_element(std::begin(race.normal), std::end(race.normal));
    for (int c = 0; c < race.num_cars; ++c) {
        const Car& car = race.cars[c];
        for (int k = 0; k < kCompounds; ++k) {
            const int fastest = car.pace_ms + (*spread.first * car.pace_sd_ms >> 10) - race.tyre_wear_ms[k] * race.laps;
            const int slowest = car.pace_ms + (*spread.second * car.pace_sd_ms >> 10) + race.tyre_offset_ms[k] +
                                std::max(race.tyre_wear_ms[k] * car.age, car.used_ms[k][1]);
            if (!car.out && (fastest < -kPaceBias || slowest >= (1 << 17) - kPaceBias)) {
                throw std::invalid_argument("the pace of a car is out of the range of this engine");
            }
        }
    }
}

// For the engines whose running order starts with a place for nobody. When there is a safety car, that place is one gap
// ahead of the car in front. Throws if a car could get there by a stop.
inline void check_front_place(const Race& race) {
    const int fastest_stop = *std::min_element(std::begin(race.lap_noise_ms), std::end(race.lap_noise_ms)) +
                             *std::min_element(std::begin(race.pit_delay_ms), std::end(race.pit_delay_ms)) +
                             race.pit_loss_ms[kSafetyCar];
    if (fastest_stop <= -race.follow_gap_ms[kSafetyCar]) {
        throw std::invalid_argument("a stop behind the safety car is too fast for this engine");
    }
}

}  // namespace f1
