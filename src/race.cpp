#include "f1/race.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace f1 {
namespace {

void require(bool ok, const char* what) {
    if (!ok) {
        throw std::invalid_argument(std::string("race: ") + what);
    }
}

// The slowest and the fastest pace of the day that a car can draw.
long long slowest_pace(const Race& race, const Car& car) {
    const long long most = *std::max_element(std::begin(race.normal), std::end(race.normal));
    return car.pace_ms + (most * car.pace_sd_ms >> 10);
}

long long fastest_pace(const Race& race, const Car& car) {
    const long long least = *std::min_element(std::begin(race.normal), std::end(race.normal));
    return car.pace_ms + (least * car.pace_sd_ms >> 10);
}

}  // namespace

void Car::follow(const Plan& plan) {
    int stops = 0;
    while (stops < kMaxStops && plan.stops[stops].lap != kNoStop) {
        ++stops;
    }
    for (int k = 0; k <= kMaxStops; ++k) {
        plans[k] = k == stops ? plan : Plan{};
        plan_end[k] = k < stops ? 0 : 256;
    }
}

void check(const Race& race) {
    require(race.num_cars >= 2 && race.num_cars <= kMaxCars, "needs 2 to 22 cars");
    require(race.lap >= 0 && race.lap < race.laps && race.laps <= kMaxLaps, "laps out of range");
    const auto is_span = [](int span) { return span >= 0 && span < 1 << 15; };
    require(is_span(race.sc_span) && is_span(race.vsc_span) &&
                std::all_of(race.cars, race.cars + race.num_cars, [&](const Car& car) { return is_span(car.retire_span); }),
            "event spans must be in [0, 32768)");
    require(race.sc_per_retirement >= 0 && race.vsc_per_retirement >= 0 &&
                race.sc_per_retirement + race.vsc_per_retirement <= 256,
            "chances of a safety car must add up to at most 256");
    for (int c = 0; c < kCompounds; ++c) {
        require(race.tyre_offset_ms[c] >= 0 && race.tyre_offset_ms[c] < 4096, "tyre offsets must be in [0, 4096)");
        require(race.tyre_wear_ms[c] >= 0 && race.tyre_wear_ms[c] < 256, "tyre wear must be in [0, 256)");
    }
    for (int p = 0; p < kPhases; ++p) {
        require(race.pit_loss_ms[p] >= 0 && race.pit_loss_ms[p] < 1 << 16, "pit losses must be in [0, 65536)");
        // With a gap of at least 1 ms no two cars leave the queue at the same time.
        require(race.follow_gap_ms[p] >= 1 && race.follow_gap_ms[p] < 4096, "follow gaps must be in [1, 4096)");
        require(race.stop_window[p] >= 0 && race.stop_window[p] < 32 && race.focus_window[p] >= 0 &&
                    race.focus_window[p] < 32,
                "stop windows must be in [0, 32)");
    }
    require(race.stop_window[kGreen] == 0 && race.focus_window[kGreen] == 0, "under green, stops are made as planned");
    require(race.wake_ms >= 0 && race.wake_ms < 8192 && race.wake_cost >= 0 && race.wake_cost < 256, "wake out of range");
    // So the wake makes no difference to a car that is held up. Some engines give such a car a loss that is too small or
    // too large, but never one that would take it beyond the following distance.
    require(race.wake_ms * race.wake_cost <= 256 * race.follow_gap_ms[kGreen],
            "the wake must not cost more than the following distance");
    require(race.sc_catch_ms >= 0 && race.sc_catch_ms < 1 << 16, "sc_catch_ms must be in [0, 65536)");
    require(race.neutral_phase >= 0 && race.neutral_phase < kPhases && race.neutral_laps >= 0, "phase out of range");
    require(*std::min_element(std::begin(race.neutral_left), std::end(race.neutral_left)) >= 0,
            "neutral_left must not be negative");
    require(race.cover_laps >= 0 && race.cover_laps < 32 && race.cover_gap_ms >= 0, "cover out of range");

    const int to_go = race.laps - race.lap;
    const int fastest_noise = *std::min_element(std::begin(race.lap_noise_ms), std::end(race.lap_noise_ms));
    const int slowest_noise = *std::max_element(std::begin(race.lap_noise_ms), std::end(race.lap_noise_ms));
    require(*std::min_element(std::begin(race.pass_ms), std::end(race.pass_ms)) >= 0, "pass_ms must not be negative");
    require(*std::min_element(std::begin(race.pit_delay_ms), std::end(race.pit_delay_ms)) >= 0,
            "pit_delay_ms must not be negative");

    // No car can be quicker than the reference car by more than kTimeOrigin over the race, nor lose so much that it
    // would come after the retired ones, even with the best or worst luck on every lap. (Behind slower cars it could lose
    // more than this, but never as much as with such luck.)
    const int worst_offset = *std::max_element(std::begin(race.tyre_offset_ms), std::end(race.tyre_offset_ms));
    const int worst_wear = *std::max_element(std::begin(race.tyre_wear_ms), std::end(race.tyre_wear_ms));
    const int worst_stop = *std::max_element(std::begin(race.pit_loss_ms), std::end(race.pit_loss_ms)) +
                           *std::max_element(std::begin(race.pit_delay_ms), std::end(race.pit_delay_ms));
    // Every safety car may bring an unplanned stop, once the tyres are old enough.
    const int youngest = *std::min_element(std::begin(race.sc_age), std::end(race.sc_age));
    require(youngest >= 1, "sc_age must be positive");
    const int most_stops = kMaxStops + (race.sc_span > 0 || race.sc_per_retirement > 0 || race.neutral_phase == kSafetyCar
                                             ? to_go / (youngest + 1)
                                             : 0);
    // Neither the following distance nor the wake can take a car further back from the car ahead than this.
    const int worst_gap = std::max(race.wake_ms, *std::max_element(std::begin(race.follow_gap_ms), std::end(race.follow_gap_ms)));
    const int worst_queue = kMaxCars * worst_gap;
    for (int c = 0; c < race.num_cars; ++c) {
        const Car& car = race.cars[c];
        if (car.out) {
            continue;
        }
        require(car.gap_ms >= 0, "gaps must not be negative");
        for (const auto& best : car.sc_compound) {
            require(best[0] >= 0 && best[0] < kCompounds && best[1] >= 0 && best[1] < kCompounds, "unknown sc_compound");
        }
        int worst_used = 0;
        for (const auto& sets : car.used_ms) {
            require(sets[0] >= 0 && sets[1] >= sets[0] && sets[1] < 4096,
                    "used tyres must cost from 0 to 4095 ms per lap, the best set the least");
            worst_used = std::max(worst_used, sets[1]);
        }
        // An age of 127 laps stands for never in sc_age.
        require(car.compound >= 0 && car.compound < kCompounds && car.age >= 0 && car.age + to_go < 127,
                "tyres out of range");
        require(car.pace_sd_ms >= 0 && car.pace_sd_ms < 4096, "pace_sd_ms must be in [0, 4096)");
        const long long fastest = kTimeOrigin + static_cast<long long>(to_go) * (fastest_noise + fastest_pace(race, car));
        const long long slowest = kTimeOrigin + car.gap_ms + worst_queue + most_stops * static_cast<long long>(worst_stop) +
                                  static_cast<long long>(to_go) *
                                      (slowest_noise + slowest_pace(race, car) + worst_offset + worst_used) +
                                  static_cast<long long>(worst_wear) * to_go * (2 * car.age + to_go) / 2;
        require(fastest >= 0, "a car could gain too much time: call normalize_pace()");
        require(slowest < kOutTime, "a car could lose too much time");
        for (int k = 0; k <= kMaxStops; ++k) {
            require(car.plan_end[k] >= (k == 0 ? 0 : car.plan_end[k - 1]), "plan_end must not go down");
            int previous = race.lap;
            for (int i = 0; i < kMaxStops; ++i) {
                const Stop& stop = car.plans[k].stops[i];
                const bool used = car.plan_end[k] > (k == 0 ? 0 : car.plan_end[k - 1]) && i < k;
                require(!used || (stop.lap > previous && stop.lap < race.laps), "plan k needs k stops in order of lap");
                require(i < k || stop.lap == kNoStop, "plan k has more than k stops");
                require(stop.compound >= 0 && stop.compound < kCompounds, "stops need a compound");
                previous = stop.lap;
            }
        }
        require(car.plan_end[kMaxStops] == 256, "one of the plans must always be followed");
    }
}

void set_neutral(Race& race, Phase phase, int laps) {
    race.neutral_phase = phase;
    race.neutral_laps = laps;
    std::vector<int> left;
    for (const int length : phase == kSafetyCar ? race.sc_laps : race.vsc_laps) {
        if (length >= laps) {
            left.push_back(length - laps);
        }
    }
    std::sort(left.begin(), left.end());
    for (std::size_t i = 0; i < 256; ++i) {
        // Longer than any other: one more lap is as good a guess as any.
        race.neutral_left[i] = left.empty() ? 1 : static_cast<int8_t>(left[i * left.size() / 256]);
    }
}

void normalize_pace(Race& race) {
    int fastest = 1 << 30;
    for (int c = 0; c < race.num_cars; ++c) {
        if (!race.cars[c].out) {
            fastest = static_cast<int>(std::min<long long>(fastest, fastest_pace(race, race.cars[c])));
        }
    }
    for (int c = 0; c < race.num_cars; ++c) {
        race.cars[c].pace_ms -= fastest;
    }
}

int place(const Race& race, int car) {
    const int gap = race.cars[car].gap_ms;
    int ahead = 0;
    for (int c = 0; c < race.num_cars; ++c) {
        const Car& other = race.cars[c];
        ahead += !other.out && (other.gap_ms < gap || (other.gap_ms == gap && c < car));
    }
    return ahead + 1;
}

}  // namespace f1
