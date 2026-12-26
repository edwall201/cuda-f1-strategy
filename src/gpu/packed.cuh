// A car in four words. Every lap needs the first two; the others matter only when it stops.
//
//   key     time (23 bits) | car (5) | 00                      sorts by time, and equal times by car
//   state   next stop (7) | wear (8) | pace + kPaceBias (17)   a green lap costs pace + wear * (green laps so far)
//   plan    compounds of the next three stops (2 each) | laps of the second and the third (7 each) | sc_age (7)
//   tyres   the car's own pace + kPaceBias (17) | lap they were fitted on + kFitBias (8) | compound (2)
//
// The pace in `state` includes the offset of the tyres, and wear counts from the first simulated lap: so `state` only
// changes when the car stops, or when its plan does.
#pragma once

#include "../packing.h"
#include "gpu_common.cuh"

namespace f1 {
namespace gpu {

struct PackedCar {
    uint32_t key;
    uint32_t state;
    uint32_t plan;
    uint32_t tyres;
};

__device__ __forceinline__ uint32_t make_key(int time, int car) {
    return static_cast<uint32_t>(time) << 7 | static_cast<uint32_t>(car) << 2;
}
__device__ __forceinline__ int time_of(uint32_t key) {
    return static_cast<int>(key >> 7);
}
__device__ __forceinline__ int car_of(uint32_t key) {
    return static_cast<int>(key >> 2 & 31u);
}

__device__ __forceinline__ uint32_t make_state(int next_stop, int wear, int pace) {
    return static_cast<uint32_t>(next_stop) << 25 | static_cast<uint32_t>(wear) << 17 |
           static_cast<uint32_t>(pace + kPaceBias);
}
__device__ __forceinline__ int next_stop(uint32_t state) {
    return static_cast<int>(state >> 25);
}
__device__ __forceinline__ uint32_t with_next_stop(uint32_t state, int lap) {
    return (state & 0x01ffffffu) | static_cast<uint32_t>(lap) << 25;
}
// What the tyres and the car's pace cost on a green lap, after `green` green laps.
__device__ __forceinline__ int lap_cost(uint32_t state, int green) {
    return static_cast<int>(state >> 17 & 255u) * green + static_cast<int>(state & 0x1ffffu) - kPaceBias;
}

__device__ __forceinline__ uint32_t make_plan(const Plan& p, int sc_age) {
    return static_cast<uint32_t>(p.stops[0].compound) << 30 | static_cast<uint32_t>(p.stops[1].compound) << 28 |
           static_cast<uint32_t>(p.stops[2].compound) << 26 | static_cast<uint32_t>(p.stops[1].lap) << 14 |
           static_cast<uint32_t>(p.stops[2].lap) << 7 | static_cast<uint32_t>(sc_age);
}
__device__ __forceinline__ int next_compound(uint32_t plan) {
    return static_cast<int>(plan >> 30);
}
__device__ __forceinline__ int second_stop(uint32_t plan) {
    return static_cast<int>(plan >> 14 & 127u);
}
__device__ __forceinline__ int sc_age(uint32_t plan) {
    return static_cast<int>(plan & 127u);
}
__device__ __forceinline__ uint32_t after_stop(uint32_t plan) {
    return (plan & 0x3c000000u) << 2 | (plan & 127u << 7) << 7 | static_cast<uint32_t>(kNoStop) << 7 | (plan & 127u);
}

__device__ __forceinline__ uint32_t make_tyres(int pace, int fitted, int compound) {
    return static_cast<uint32_t>(pace + kPaceBias) << 10 | static_cast<uint32_t>(fitted + kFitBias) << 2 |
           static_cast<uint32_t>(compound);
}
__device__ __forceinline__ int own_pace(uint32_t tyres) {
    return static_cast<int>(tyres >> 10) - kPaceBias;
}
__device__ __forceinline__ int fitted(uint32_t tyres) {
    return static_cast<int>(tyres >> 2 & 255u) - kFitBias;
}
__device__ __forceinline__ int compound(uint32_t tyres) {
    return static_cast<int>(tyres & 3u);
}

__device__ __forceinline__ int byte_of(uint32_t word, int index) {
    return static_cast<int>(word >> (8 * index) & 255u);
}

// Does the car follow its plan to the lap? See with_focus().
__device__ __forceinline__ bool is_firm(const Race& race, int c) {
    return race.firm >> c & 1u;
}

// The compound of a stop that a safety car brings forward: the best one from here to the finish, but not the same again.
__device__ __forceinline__ int early_compound(const Race& race, int c, int lap, int old) {
    const int8_t(&best)[2] = race.cars[c].sc_compound[lap];
    return best[0] != old ? best[0] : best[1];
}

// What the tyres of a stop cost on each lap: the offset of the compound, and what the set lacks against a new one. It is the
// best one that the car has left, unless the old tyres were that one: the same compound, and fitted since the start.
__device__ __forceinline__ int fresh_offset(const Race& race, int c, int fresh, int old, int old_fitted) {
    return race.tyre_offset_ms[fresh] + race.cars[c].used_ms[fresh][fresh == old && old_fitted > race.lap];
}

// The safety cars and VSCs of a race, one bit per lap.
struct Phases {
    uint32_t sc[3];
    uint32_t vsc[3];

    __device__ __forceinline__ int at(int lap) const {
        const uint32_t bit = 1u << (lap & 31);
        return sc[lap >> 5] & bit ? kSafetyCar : vsc[lap >> 5] & bit ? kVsc : kGreen;
    }
    __device__ __forceinline__ void add(int kind, int first, int count, int laps) {
        for (int lap = first; lap < first + count && lap <= laps; ++lap) {
            (kind == kSafetyCar ? sc : vsc)[lap >> 5] |= 1u << (lap & 31);
        }
    }
};

__device__ __forceinline__ int lap_drawn_from(uint32_t word, int span, int first) {
    return span == 0 ? kNever : first + static_cast<int>((word & 0xffffu) * static_cast<uint32_t>(span) >> 16);
}

// What is drawn once per race for one car: its words, and the lap that it does not complete (kNever for any after
// the race, so that it fits a byte).
__device__ __forceinline__ PackedCar draw_car(const Race& race, int c, uint32_t word0, uint32_t word1, int plan_byte,
                                              const Plan* focus_plan, Phases& phases, int& out_lap) {
    const Car& car = race.cars[c];
    const int pace = car.pace_ms + (race.normal[byte_of(word1, 0)] * car.pace_sd_ms >> 10);
    const int wear = race.tyre_wear_ms[car.compound];
    out_lap = car.out ? race.lap : min(lap_drawn_from(word0, car.retire_span, race.lap + 1), kNever);
    if (!car.out && out_lap <= race.laps) {
        const int cause = byte_of(word0, 2);
        if (cause < race.sc_per_retirement) {
            phases.add(kSafetyCar, out_lap, race.sc_laps[byte_of(word0, 3)], race.laps);
        } else if (cause < race.sc_per_retirement + race.vsc_per_retirement) {
            phases.add(kVsc, out_lap, race.vsc_laps[byte_of(word0, 3)], race.laps);
        }
    }

    Plan plan;
    int age_for_sc = kNever;
    if (focus_plan != nullptr) {
        plan = *focus_plan;
    } else {
        int stops = 0;
        while (plan_byte >= car.plan_end[stops]) {
            ++stops;
        }
        plan = car.plans[stops];
        const bool firm = is_firm(race, c);
        age_for_sc = firm ? kNever : race.sc_age[byte_of(word1, 3)];
        int earliest = race.lap + 1;
        for (int k = 0; k < kMaxStops && plan.stops[k].lap != kNoStop && !firm; ++k) {
            int lap = plan.stops[k].lap + race.plan_shift[byte_of(word1, 1 + k)];
            lap = max(k == 0 ? min(lap, race.laps - 1) : lap, earliest);
            if (k > 0 && lap > race.laps - kMinStint) {
                for (; k < kMaxStops; ++k) {
                    plan.stops[k].lap = kNoStop;
                }
                break;
            }
            plan.stops[k].lap = lap;
            earliest = lap + kMinStint;
        }
    }

    PackedCar out;
    out.key = make_key(car.out ? kOutTime + race.laps - race.lap : kTimeOrigin + car.gap_ms, c);
    out.state = make_state(plan.stops[0].lap, wear, pace + race.tyre_offset_ms[car.compound] + wear * car.age);
    out.plan = make_plan(plan, age_for_sc);
    out.tyres = make_tyres(pace, race.lap - car.age, car.compound);
    return out;
}

// What the race itself draws; the phase of the lap before the first one counts when a safety car is out.
__device__ __forceinline__ void draw_phases(const Race& race, const Philox& common, Phases& phases) {
    if (race.neutral_laps > 0 && race.neutral_phase != kGreen) {
        phases.add(race.neutral_phase, race.lap, 1, race.laps);
    }
    phases.add(kSafetyCar, lap_drawn_from(common.v[0], race.sc_span, race.lap + 1), race.sc_laps[byte_of(common.v[0], 2)],
               race.laps);
    phases.add(kVsc, lap_drawn_from(common.v[1], race.vsc_span, race.lap + 1), race.vsc_laps[byte_of(common.v[1], 2)],
               race.laps);
    if (race.neutral_phase != kGreen) {
        phases.add(race.neutral_phase, race.lap + 1, race.neutral_left[byte_of(common.v[0], 3)], race.laps);
    }
}

__device__ __forceinline__ uint32_t hash_time(uint32_t key) {
    return (key >> 7) * (0x9E3779B1u * (2 * (key >> 2 & 31u) + 1));
}
__device__ __forceinline__ uint32_t finish_hash(uint32_t h, uint32_t race_index) {
    h ^= race_index * 0x85EBCA77u;
    h = (h ^ h >> 16) * 0x7FEB352Du;
    h = (h ^ h >> 15) * 0x846CA68Bu;
    return h ^ h >> 16;
}

// Adds one race under one plan to the tallies of the plan. first: where the car came with the first plan. other: where the
// second car came, or -1.
__device__ __forceinline__ void add_race(DeviceTally* tally, int finish, bool retired, uint32_t hash, int first, int other) {
    const int places = first - finish;
    atomicAdd(&tally->finish[finish], 1ull);
    if (other >= 0) {
        atomicAdd(&tally->other_finish[other], 1ull);
    }
    atomicAdd(&tally->retired, static_cast<unsigned long long>(retired));
    atomicAdd(&tally->wins_gained, static_cast<unsigned long long>(finish == 0 && first != 0));
    atomicAdd(&tally->wins_lost, static_cast<unsigned long long>(finish != 0 && first == 0));
    atomicAdd(&tally->places, static_cast<unsigned long long>(static_cast<long long>(places)));
    atomicAdd(&tally->places_squared, static_cast<unsigned long long>(places * places));
    atomicAdd(&tally->checksum, static_cast<unsigned long long>(hash));
}

}  // namespace gpu
}  // namespace f1
