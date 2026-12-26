// The cpu_avx2, cpu_avx512 and cpu_neon engines, written once for a vector type V. They are built like gpu_v6: a vector
// runs one race, and each of its lanes is one plan, so all lanes share the luck, the phases and the retirements, and
// nearly always do the same. And the laps before a stop are run only once: see plan_order.h.
//
// Two things differ from the GPU. The state of a car moves with its key through the running order, because reading it by
// car would take a gather per place. And cars that are out of the race are not looked at again, since every lane has the
// same number of them.
//
// Everything here has internal linkage, and nothing calls an inline function of another header: each file compiles its
// own copy for its own instruction set, and the linker must not take the AVX-512 copy for a CPU that lacks it. That is also
// why these files hand out their Vectors, and not an engine: it returns a Result, and MSVC would compile the destructor.
#pragma once

#include <cstdint>

#include "../packing.h"
#include "../plan_order.h"
#include "f1/engine.h"
#include "f1/random.h"

#if defined(_MSC_VER)
#define F1_SIMD_INLINE __forceinline
#define F1_SIMD_NOINLINE __declspec(noinline)
#pragma warning(disable : 4324)  // padding in structs with aligned members, which is wanted
#else
#define F1_SIMD_INLINE inline __attribute__((always_inline))
#define F1_SIMD_NOINLINE __attribute__((noinline))
#endif

namespace f1 {
namespace simd {

// A key is time << 8 | car, and fits a signed integer. The running order starts with a place for nobody, whom no car can
// catch.
constexpr int kKeyShift = 8;
constexpr int kKeyUnit = 1 << kKeyShift;  // a millisecond
constexpr int kCarBits = kKeyUnit - 1;
constexpr int kNobody = -(1 << 30) | 31;
constexpr int kOutKey = kOutTime * kKeyUnit;
constexpr int kTable = 32;  // entries of a table by car

// The question, and what cpu_simd.cpp can prepare for all races.
struct Job {
    const Race* race;
    int focus;
    int other;  // the second car, or -1
    uint32_t firm;  // Race::firm, with the focus car
    uint64_t seed;
    int num_plans;
    int num_groups;  // of as many plans as a vector has lanes
    // Of the focus car, in the order of plan_order.h, with copies of the last plan until all groups are full. A plan is packed
    // as in Draws.
    const int32_t* plans;
    const int32_t* first_stops;
    const int* group_stops;  // the earliest stop of every group but the first
    int running;  // cars that are not out
    int32_t start[1 + kMaxCars];  // the running order; the cars that are out come last
    int32_t record[kMaxCars];  // as in Field

    int32_t lap_noise[256];  // (lap_noise_ms - kPaceBias) * kKeyUnit
    int32_t pass[256];  // pass_ms * kKeyUnit
    int32_t pit_delay[256];  // pit_delay_ms * kKeyUnit
    alignas(64) int32_t tyre_wear[kTable];  // by compound
    int32_t fresh_offset[8 * kMaxCars];  // car * 8 | compound * 2 | whether the best set is gone: tyre_offset_ms + used_ms
    alignas(64) int32_t early_compound[kMaxLaps + 1][2][kTable];  // by car: sc_compound
    alignas(64) int32_t hash_factor[kTable];  // by car
};

// A race just before one of its laps, in which every group of plans goes on from one of these. The members are those of
// Field.
struct Checkpoint {
    int lap;
    bool still_out;  // the safety car or VSC of the start
    int running;
    int green;
    int32_t key[1 + kMaxCars];
    int32_t state[1 + kMaxCars];
    int32_t record[kMaxCars];
};

// What an engine has in the file for its instruction set. run_races() simulates races [first, first + count) and adds them
// to one tally per plan. `starts` has room for one race of each group.
struct Vectors {
    int lanes;
    void (*run_races)(const Job& job, uint64_t first, long long count, Checkpoint* starts, Tally* tallies);
};
extern const Vectors kAvx2;
extern const Vectors kAvx512;
extern const Vectors kNeon;
extern const Vectors kWasm;

namespace {

// The luck of a lap, by car, in units of a key.
struct LapLuck {
    alignas(64) int32_t own[kTable];  // lap_noise
    alignas(64) int32_t pass[kTable];  // lap_noise + pass
    alignas(64) int32_t delay[kTable];
};

// The luck of a race.
struct Draws {
    alignas(64) int32_t pace[kTable];  // of the day, + kPaceBias
    alignas(64) int32_t plan[kTable];  // compounds of three stops (2 bits each) | laps of the second and third (7 each) | 7
    alignas(64) int32_t sc_age[kTable];
    int32_t state[kTable];  // at the start, as in Field
    unsigned char phase[kMaxLaps + 1];
    uint32_t retiring[kMaxLaps + 1];  // in that lap; one bit per car
    int still_running[kMaxLaps + 1];  // after it
    LapLuck lap[kMaxLaps + 1];
};

// The field, under one plan per lane.
template <typename V>
struct Field {
    typename V::I key[1 + kMaxCars];  // in running order
    // Of the car in that place: next stop (7 bits) | pace + kPaceBias (17) | wear (8). The pace includes the offset of
    // the tyres, and a green lap costs pace + wear * (green laps so far).
    typename V::I state[1 + kMaxCars];
    // By car and lane, what only matters when a car stops: lap its tyres were fitted on + kFitBias | compound (2 bits) |
    // stops made (2; 3 for more).
    alignas(64) int32_t record[kMaxCars * V::kLanes];
    typename V::I plan;  // of the focus car
    int running;  // cars that are not out
    int green;  // laps so far
};

// The pass over the field, up to some place.
template <typename V>
struct Queue {
    typename V::I last;  // the car at the end of the queue, which the next one may still pass
    typename V::I last_own;  // its lap
    typename V::I last_state;
    typename V::I before_stop;  // the last car that was put in its place before one that left
    typename V::M left;  // lanes in which the car one place ahead has left: it stopped or retired
    typename V::M passed;  // lanes in which it has passed another one
    int leaving;  // places with a car that left in some lane
    int first;  // the first of them
    bool disorder;  // some car came out of the pits ahead of the last one of the queue
};

// What a lap is like in all lanes.
struct Lap {
    int number;
    int phase;
    bool cheap_stop;  // for cars whose tyres are old enough
    int window;  // stops planned within this many laps are made now
    int focus_window;
    int gap;  // in units of a key, like the next three
    int wake;
    int catch_up;
    int pit_loss;
    int wake_cost;  // out of 256
    uint32_t retiring;  // cars
};

F1_SIMD_INLINE int least(int a, int b) {
    return a < b ? a : b;
}
F1_SIMD_INLINE int most(int a, int b) {
    return a > b ? a : b;
}
F1_SIMD_INLINE int byte_of(uint32_t word, int index) {
    return static_cast<int>(word >> (8 * index) & 255u);
}
F1_SIMD_INLINE int lap_drawn_from(uint32_t word, int span, int first) {
    return span == 0 ? kNever : first + static_cast<int>((word & 0xffffu) * static_cast<uint32_t>(span) >> 16);
}

// Philox for the counters (first + i, 0, race): `count` of them, rounded up to whole vectors.
template <typename V>
F1_SIMD_INLINE void draw(uint32_t first, int count, uint64_t race, uint64_t seed, uint32_t (*words)[4]) {
    using I = typename V::I;
    for (int i = 0; i < count; i += V::kLanes) {
        I c0 = V::add(V::set1(static_cast<int>(first) + i), V::lane_numbers());
        I c1 = V::set1(0);
        I c2 = V::set1(static_cast<int>(static_cast<uint32_t>(race)));
        I c3 = V::set1(static_cast<int>(static_cast<uint32_t>(race >> 32)));
        uint32_t key0 = static_cast<uint32_t>(seed);
        uint32_t key1 = static_cast<uint32_t>(seed >> 32);
        for (int round = 0; round < kPhiloxRounds; ++round) {
            I hi0;
            I lo0;
            I hi1;
            I lo1;
            V::mulhilo(c0, 0xD2511F53u, hi0, lo0);
            V::mulhilo(c2, 0xCD9E8D57u, hi1, lo1);
            c0 = V::xor3(hi1, c1, V::set1(static_cast<int>(key0)));
            c2 = V::xor3(hi0, c3, V::set1(static_cast<int>(key1)));
            c1 = lo1;
            c3 = lo0;
            key0 += 0x9E3779B9u;
            key1 += 0xBB67AE85u;
        }
        alignas(64) int32_t out[4][V::kLanes];
        V::store(out[0], c0);
        V::store(out[1], c1);
        V::store(out[2], c2);
        V::store(out[3], c3);
        for (int lane = 0; lane < V::kLanes; ++lane) {
            for (int w = 0; w < 4; ++w) {
                words[i + lane][w] = static_cast<uint32_t>(out[w][lane]);
            }
        }
    }
}

template <typename V>
F1_SIMD_NOINLINE void draw_race(const Job& job, uint64_t race_index, Draws& d) {
    const Race& race = *job.race;
    for (int lap = race.lap; lap <= race.laps; ++lap) {
        d.phase[lap] = kGreen;
        d.retiring[lap] = 0;
    }
    const auto neutralize = [&](int kind, int first, int count) {
        for (int lap = first; lap < first + count && lap <= race.laps; ++lap) {
            d.phase[lap] = static_cast<unsigned char>(most(d.phase[lap], kind));
        }
    };
    if (race.neutral_laps > 0) {
        d.phase[race.lap] = static_cast<unsigned char>(race.neutral_phase);
    }

    constexpr int kSetupDraws = kSetupRaceSlot / kSetupCarsPerDraw + 1;
    uint32_t setup[kSetupDraws + V::kLanes][4];
    draw<V>(kSetupDraw, kSetupDraws, race_index, job.seed, setup);
    const uint32_t* const common = setup[kSetupRaceSlot / kSetupCarsPerDraw];
    for (int c = 0; c < race.num_cars; ++c) {
        const Car& car = race.cars[c];
        const uint32_t word0 = setup[c / kSetupCarsPerDraw][2 * (c % kSetupCarsPerDraw)];
        const uint32_t word1 = setup[c / kSetupCarsPerDraw][2 * (c % kSetupCarsPerDraw) + 1];
        const int out_lap = lap_drawn_from(word0, car.retire_span, race.lap + 1);
        if (!car.out && out_lap <= race.laps) {
            d.retiring[out_lap] |= 1u << c;
            const int cause = byte_of(word0, 2);
            if (cause < race.sc_per_retirement) {
                neutralize(kSafetyCar, out_lap, race.sc_laps[byte_of(word0, 3)]);
            } else if (cause < race.sc_per_retirement + race.vsc_per_retirement) {
                neutralize(kVsc, out_lap, race.vsc_laps[byte_of(word0, 3)]);
            }
        }

        // The plans of the focus car are in the lanes.
        int laps[kMaxStops] = {kNoStop, kNoStop, kNoStop};
        int compounds[kMaxStops] = {};
        const bool firm = job.firm >> c & 1u;
        d.sc_age[c] = firm ? kNever : race.sc_age[byte_of(word1, 3)];
        if (c != job.focus) {
            int k = 0;
            while (byte_of(common[1], 3) >= car.plan_end[k]) {
                ++k;
            }
            const Stop* const stops = car.plans[k].stops;
            int earliest = race.lap + 1;
            for (int i = 0; i < kMaxStops && stops[i].lap != kNoStop; ++i) {
                if (firm) {
                    laps[i] = stops[i].lap;
                    compounds[i] = stops[i].compound;
                    continue;
                }
                int lap = stops[i].lap + race.plan_shift[byte_of(word1, 1 + i)];
                lap = most(i == 0 ? least(lap, race.laps - 1) : lap, earliest);
                if (i > 0 && lap > race.laps - kMinStint) {
                    break;  // too late to be worth it: go to the end
                }
                laps[i] = lap;
                compounds[i] = stops[i].compound;
                earliest = lap + kMinStint;
            }
        }
        d.plan[c] = static_cast<int32_t>(static_cast<uint32_t>(compounds[0]) << 30 |
                                         static_cast<uint32_t>(compounds[1]) << 28 |
                                         static_cast<uint32_t>(compounds[2]) << 26 | static_cast<uint32_t>(laps[1]) << 14 |
                                         static_cast<uint32_t>(laps[2]) << 7);
        const int wear = race.tyre_wear_ms[car.compound];
        d.pace[c] = car.pace_ms + (race.normal[byte_of(word1, 0)] * car.pace_sd_ms >> 10) + kPaceBias;
        d.state[c] = car.out ? 0
                             : static_cast<int32_t>(
                                   static_cast<uint32_t>(laps[0]) << 25 |
                                   static_cast<uint32_t>(d.pace[c] + race.tyre_offset_ms[car.compound] + wear * car.age) << 8 |
                                   static_cast<uint32_t>(wear));
    }
    neutralize(kSafetyCar, lap_drawn_from(common[0], race.sc_span, race.lap + 1), race.sc_laps[byte_of(common[0], 2)]);
    neutralize(kVsc, lap_drawn_from(common[1], race.vsc_span, race.lap + 1), race.vsc_laps[byte_of(common[1], 2)]);
    if (race.neutral_phase != kGreen) {
        neutralize(race.neutral_phase, race.lap + 1, race.neutral_left[byte_of(common[0], 3)]);
    }

    int running = job.running;
    for (int lap = race.lap + 1; lap <= race.laps; ++lap) {
        for (uint32_t cars = d.retiring[lap]; cars != 0; cars &= cars - 1) {
            --running;
        }
        d.still_running[lap] = running;
    }

    uint32_t words[kDrawsPerLap * kMaxLaps + V::kLanes][4];
    draw<V>(static_cast<uint32_t>(kDrawsPerLap * (race.lap + 1)), kDrawsPerLap * (race.laps - race.lap), race_index, job.seed,
            words);
    for (int lap = race.lap + 1; lap <= race.laps; ++lap) {
        const uint32_t(*const of_lap)[4] = words + kDrawsPerLap * (lap - race.lap - 1);
        LapLuck& luck = d.lap[lap];
        for (int c = 0; c < race.num_cars; ++c) {
            const uint32_t bytes = of_lap[c / kCarsPerDraw][c % kCarsPerDraw / 2] >> (16 * (c % 2));
            const int noise = job.lap_noise[bytes & 255u];
            luck.own[c] = noise;
            luck.pass[c] = noise + job.pass[bytes >> 8 & 255u];
            luck.delay[c] = job.pit_delay[bytes >> 8 & 255u];
        }
    }
}

// This time for that car.
template <typename V>
F1_SIMD_INLINE typename V::I with_car(typename V::I key, typename V::I car) {
    return V::and_or(key, V::set1(~kCarBits), car);
}
template <typename V>
F1_SIMD_INLINE typename V::I car_of(typename V::I key) {
    return V::and_(key, V::set1(kCarBits));
}
template <typename V>
F1_SIMD_INLINE typename V::I next_stop_of(typename V::I state) {
    return V::template srl<25>(state);
}
template <typename V>
F1_SIMD_INLINE typename V::I with_next_stop(typename V::I state, typename V::I lap) {
    return V::and_or(state, V::set1(0x01ffffff), V::template sll<25>(lap));
}
template <typename V>
F1_SIMD_INLINE typename V::I record_of(const Field<V>& f, typename V::I car) {
    return V::gather(f.record, V::add(V::mul16(car, V::set1(V::kLanes)), V::lane_numbers()));
}
template <typename V>
F1_SIMD_INLINE typename V::I fitted_of(typename V::I record) {  // + kFitBias
    return V::template srl<4>(record);
}

// Is it one of these cars? They are the bits of a word.
template <typename V>
F1_SIMD_INLINE typename V::M is_among(typename V::I car, uint32_t cars) {
    return V::eq(V::and_(V::srlv(V::set1(static_cast<int>(cars)), car), V::set1(1)), V::set1(1));
}

// The time of a car that does not pass, if it would arrive at `alone`: held up by the car at `last`, or slowed down by its
// wake. Both are keys of this car. When the product overflows, the loss is too small, but then the car is held up.
template <typename V>
F1_SIMD_INLINE typename V::I behind_of(const Lap& lap, typename V::I last, typename V::I alone) {
    using I = typename V::I;
    const I closer = V::max(V::add(last, V::sub(V::set1(lap.wake), alone)), V::set1(0));  // than wake_ms
    const I loss = V::and_(V::mul16(V::template srl<kKeyShift>(closer), V::set1(lap.wake_cost)), V::set1(~kCarBits));
    return V::max(V::add(alone, loss), V::add(last, V::set1(lap.gap)));
}

// Where a car that passes comes in: behind the last one that was put in its place and is still racing.
template <typename V>
F1_SIMD_INLINE typename V::I ahead_of(const Field<V>& f, int p, typename V::M left, typename V::I before_stop) {
    return V::select(left, before_stop, f.key[p > 1 ? p - 2 : 0]);
}

// The step of the pass for a place whose car stops or retires in some lane, or could: `own` is its lap, and `may_pass`
// the lanes in which it passes unless it leaves.
template <typename V>
F1_SIMD_INLINE void special_place(const Job& job, const Draws& d, const Lap& lap, int p, typename V::I own,
                                  typename V::M may_pass, Field<V>& f, Queue<V>& q) {
    using I = typename V::I;
    using M = typename V::M;
    const Race& race = *job.race;
    const LapLuck& luck = d.lap[lap.number];
    const I key = f.key[p];
    const I state = f.state[p];
    const I car = car_of<V>(key);
    const I alone = V::add(key, own);
    const M is_focus = V::eq(car, V::set1(job.focus));
    const I record = record_of<V>(f, car);

    const I next_stop = next_stop_of<V>(state);
    const M planned = V::lt(next_stop, V::set1(lap.number + 1));
    M stops = planned;
    if (lap.phase != kGreen) {
        const I age = V::sub(V::set1(lap.number - 1 + kFitBias), fitted_of<V>(record));
        const I window = V::select(is_among<V>(car, job.firm), V::set1(lap.focus_window), V::set1(lap.window));
        const M soon = V::lt(next_stop, V::add(window, V::set1(lap.number + 1)));
        stops = V::or_m(stops, V::and_not(V::lt(age, V::set1(kMinStint)), soon));
        if (lap.cheap_stop) {
            stops = V::or_m(stops, V::and_not(V::lt(age, V::lookup(d.sc_age, car)), V::every_lane()));
        }
    }
    const M retires = is_among<V>(car, lap.retiring);
    stops = V::and_not(retires, stops);
    const M leaves = V::or_m(stops, retires);
    const M passes = V::and_not(leaves, may_pass);

    const I gap = V::set1(lap.gap);
    const I ahead = ahead_of<V>(f, p, q.left, q.before_stop);
    const I behind = behind_of<V>(lap, with_car<V>(q.last, car), alone);
    I placed = V::select(passes, V::max(alone, V::add(with_car<V>(ahead, car), gap)), q.last);
    I placed_state = V::select(passes, state, q.last_state);
    const I pushed = V::max(q.last, with_car<V>(V::add(placed, gap), car_of<V>(q.last)));

    if (V::any(leaves)) {
        const I arrival = V::add(alone, V::add(V::set1(lap.pit_loss), V::lookup(luck.delay, car)));
        const I out = V::or_(V::set1((kOutTime + race.laps - lap.number) * kKeyUnit), car);
        placed = V::select(stops, arrival, V::select(retires, out, placed));
        q.disorder = q.disorder || V::any(V::and_m(stops, V::lt(arrival, q.last)));
        q.before_stop = V::select(leaves, ahead, q.before_stop);
        q.first = q.leaving == 0 ? p - 1 : q.first;
        ++q.leaving;
    }
    if (V::any(stops)) {
        // The car one place ahead covers the stop: it brings its own forward.
        if (p > 1) {
            const I other_key = f.key[p - 1];
            const I other_state = V::select(q.passed, f.state[p - 2], q.last_state);
            const I other_car = car_of<V>(other_key);
            const I other_stop = next_stop_of<V>(other_state);
            const I other_age = V::sub(V::set1(lap.number + kFitBias), fitted_of<V>(record_of<V>(f, other_car)));
            const I distance = V::sub(V::template srl<kKeyShift>(key), V::template srl<kKeyShift>(other_key));
            M cannot = V::or_m(q.left, V::lt(V::set1(race.cover_gap_ms), distance));
            cannot = V::or_m(cannot, V::lt(other_age, V::set1(kMinStint)));
            cannot = V::or_m(cannot, is_among<V>(other_car, job.firm));
            cannot = V::or_m(cannot, V::eq(other_stop, V::set1(kNoStop)));
            const M covers = V::and_not(cannot, stops);
            const I sooner = V::max(V::set1(lap.number + 1), V::sub(other_stop, V::set1(race.cover_laps)));
            const I covering = with_next_stop<V>(other_state, sooner);
            f.state[p - 2] = V::select(V::and_m(covers, q.passed), covering, f.state[p - 2]);
            q.last_state = V::select(V::and_not(q.passed, covers), covering, q.last_state);
        }

        // New tyres.
        const I plan = V::select(is_focus, f.plan, V::lookup(d.plan, car));
        const I done = V::and_(record, V::set1(3));
        const I old = V::and_(V::template srl<2>(record), V::set1(3));
        I fresh = V::and_(V::srlv(plan, V::sub(V::set1(30), V::add(done, done))), V::set1(3));
        if (lap.phase == kSafetyCar) {
            const I best = V::lookup(job.early_compound[lap.number][0], car);
            const I second_best = V::lookup(job.early_compound[lap.number][1], car);
            fresh = V::select(planned, fresh, V::select(V::eq(best, old), second_best, best));
        }
        // The best set that is left, unless the old tyres were that one: the same compound, and fitted since the start.
        const M is_gone = V::and_m(V::eq(fresh, old), V::lt(V::set1(race.lap + kFitBias), fitted_of<V>(record)));
        const I set = V::add(V::add(V::template sll<3>(car), V::add(fresh, fresh)), V::select(is_gone, V::set1(1), V::set1(0)));
        I following = V::srlv(plan, V::select(V::eq(done, V::set1(0)), V::set1(14), V::set1(7)));
        following = V::select(V::lt(done, V::set1(2)), V::and_(following, V::set1(127)), V::set1(kNoStop));
        const I wear = V::lookup(job.tyre_wear, fresh);
        const I worn_off = V::mul16(wear, V::set1(f.green + (lap.phase == kGreen)));
        const I pace = V::sub(V::add(V::lookup(d.pace, car), V::gather(job.fresh_offset, set)), worn_off);
        placed_state = V::select(
            stops, V::or_(V::or_(V::template sll<25>(following), V::template sll<8>(pace)), wear), placed_state);
        const I fitted = V::set1((lap.number + kFitBias) << 4);
        const I made = V::min(V::add(done, V::set1(1)), V::set1(3));
        V::scatter(f.record, V::add(V::mul16(car, V::set1(V::kLanes)), V::lane_numbers()),
                   V::or_(V::or_(fitted, V::template sll<2>(fresh)), made), stops);
    }

    f.key[p - 1] = placed;
    f.state[p - 1] = placed_state;
    const M follows = V::and_not(V::or_m(leaves, passes), V::every_lane());
    q.last = V::select(follows, behind, V::select(passes, pushed, q.last));
    q.last_own = V::select(follows, own, q.last_own);
    q.last_state = V::select(follows, state, q.last_state);
    q.left = leaves;
    q.passed = passes;
}

// Moves the field on by one lap.
template <typename V, bool kIsGreen>
F1_SIMD_NOINLINE void run_lap(const Job& job, const Draws& d, const Lap& lap, Field<V>& f) {
    using I = typename V::I;
    using M = typename V::M;
    const LapLuck& luck = d.lap[lap.number];
    const I gap = V::set1(lap.gap);
    const I laps_worn = V::set1(f.green * kKeyUnit);
    const I no_pace = V::set1(kPaceBias * kKeyUnit - lap.catch_up);
    // Nobody has a stop to make this lap unless their state is below this.
    const int last_window = most(lap.window, lap.focus_window);
    const I due = V::set1(static_cast<int>(static_cast<uint32_t>(lap.number + last_window + 1) << 25));
    const int running = f.running;

    // From the front. Every step puts one car in its place: the last one of the queue, if the next one lines up behind it.
    Queue<V> q;
    q.last = V::set1(kNobody);
    if (lap.phase == kSafetyCar) {
        q.last = with_car<V>(V::sub(f.key[1], gap), V::set1(kNobody & kCarBits));
    }
    q.last_own = V::set1(0);
    q.last_state = V::set1(0);
    q.before_stop = q.last;
    q.left = V::every_lane();
    q.passed = V::no_lane();
    q.leaving = 0;
    q.first = 0;
    q.disorder = false;
    for (int p = 1; p <= running; ++p) {
        const I key = f.key[p];
        const I state = f.state[p];
        const I car = car_of<V>(key);
        I cost = no_pace;
        if constexpr (kIsGreen) {
            cost = V::add(V::and_(state, V::set1(0x01ffff00)), V::mul16(V::and_(state, V::set1(0xff)), laps_worn));
        }
        const I own = V::add(cost, V::lookup(luck.own, car));
        const I alone = V::add(key, own);
        const I behind = with_car<V>(q.last, car);
        M passes = V::no_lane();
        if constexpr (kIsGreen) {
            passes = V::lt(V::lt(alone, behind), V::add(cost, V::lookup(luck.pass, car)), q.last_own);
        }
        if (lap.cheap_stop || V::any(V::lt_unsigned(state, due)) ||
            (lap.retiring != 0 && V::any(is_among<V>(car, lap.retiring)))) {
            special_place<V>(job, d, lap, p, own, passes, f, q);
            continue;
        }
        I placed = q.last;
        I placed_state = q.last_state;
        if constexpr (kIsGreen) {
            q.last = behind_of<V>(lap, behind, alone);
        } else {
            q.last = V::max(alone, V::add(behind, gap));
        }
        if (V::any(passes)) {
            const I ahead = ahead_of<V>(f, p, q.left, q.before_stop);
            const I passed = placed;
            placed = V::select(passes, V::max(alone, V::add(with_car<V>(ahead, car), gap)), passed);
            q.last = V::select(passes, V::max(passed, with_car<V>(V::add(placed, gap), car_of<V>(passed))), q.last);
            q.last_own = V::select(passes, q.last_own, own);
            q.last_state = V::select(passes, q.last_state, state);
            placed_state = V::select(passes, state, placed_state);
        } else {
            q.last_own = own;
            q.last_state = state;
        }
        f.key[p - 1] = placed;
        f.state[p - 1] = placed_state;
        q.left = V::no_lane();
        q.passed = passes;
    }
    f.key[running] = q.last;
    f.state[running] = q.last_state;
    f.green += kIsGreen;

    // The rest is still in order, so each round of bubble sort brings one of the cars that left to its place.
    const int first = q.disorder ? 0 : q.first;
    const int rounds = q.disorder ? running : q.leaving;
    for (int end = running; end > running - rounds; --end) {
        I latest = f.key[first];
        I latest_state = f.state[first];
        for (int p = first + 1; p <= end; ++p) {
            const I key = f.key[p];
            const I state = f.state[p];
            const M sooner = V::lt(key, latest);
            f.key[p - 1] = V::min(key, latest);
            f.state[p - 1] = V::select(sooner, state, latest_state);
            latest = V::max(key, latest);
            latest_state = V::select(sooner, latest_state, state);
        }
        f.key[end] = latest;
        f.state[end] = latest_state;
    }
}

// Where the first group starts: with the race.
F1_SIMD_INLINE void start_race(const Job& job, const Draws& d, Checkpoint& start) {
    const Race& race = *job.race;
    start.lap = race.lap + 1;
    start.still_out = race.neutral_phase != kGreen;
    start.running = job.running;
    start.green = 0;
    start.key[0] = job.start[0];
    start.state[0] = 0;
    for (int p = 1; p <= race.num_cars; ++p) {
        start.key[p] = job.start[p];
        start.state[p] = d.state[job.start[p] & kCarBits];
    }
    for (int c = 0; c < race.num_cars; ++c) {
        start.record[c] = job.record[c];
    }
}

// Where another group starts: before this lap, in the race of the lane that stops last.
template <typename V>
F1_SIMD_NOINLINE void save(const Job& job, const Field<V>& f, int lap, bool still_out, Checkpoint& start) {
    const auto saved = [&](typename V::I a) {
        alignas(64) int32_t lanes[V::kLanes];
        V::store(lanes, a);
        return lanes[kSaving];
    };
    start.lap = lap;
    start.still_out = still_out;
    start.running = f.running;
    start.green = f.green;
    for (int p = 0; p <= job.race->num_cars; ++p) {
        start.key[p] = saved(f.key[p]);
        start.state[p] = saved(f.state[p]);
    }
    for (int c = 0; c < job.race->num_cars; ++c) {
        start.record[c] = f.record[c * V::kLanes + kSaving];
    }
}

// Simulates the race of `d` under one group of plans. The first one saves it for the others.
template <typename V>
F1_SIMD_INLINE void run_plans(const Job& job, const Draws& d, int group, Checkpoint* starts, Field<V>& f) {
    const Race& race = *job.race;
    const Checkpoint& start = starts[group];
    f.plan = V::load(job.plans + group * V::kLanes);
    for (int p = 0; p <= race.num_cars; ++p) {
        f.key[p] = V::set1(start.key[p]);
        f.state[p] = V::set1(start.state[p]);
        if ((start.key[p] & kCarBits) == job.focus) {
            f.state[p] = with_next_stop<V>(f.state[p], V::load(job.first_stops + group * V::kLanes));
        }
    }
    for (int c = 0; c < race.num_cars; ++c) {
        V::store(f.record + c * V::kLanes, V::set1(start.record[c]));
    }
    f.running = start.running;
    f.green = start.green;

    int before = d.phase[start.lap - 1];
    bool still_out = start.still_out;
    int next_group = group == 0 ? 1 : job.num_groups;  // whose start has to be saved
    for (int number = start.lap; number <= race.laps; ++number) {
        Lap lap;
        lap.number = number;
        lap.phase = d.phase[number];
        still_out = still_out && lap.phase == race.neutral_phase;
        const bool comes_out = lap.phase == kSafetyCar && before != kSafetyCar;
        lap.cheap_stop = comes_out && number <= race.laps - kMinStint;
        lap.window = race.stop_window[lap.phase];
        lap.focus_window = still_out ? 0 : race.focus_window[lap.phase];
        lap.gap = race.follow_gap_ms[lap.phase] * kKeyUnit;
        lap.wake = race.wake_ms * kKeyUnit;
        lap.wake_cost = lap.phase == kGreen ? race.wake_cost : 0;
        lap.catch_up = lap.phase == kSafetyCar && !comes_out ? race.sc_catch_ms * kKeyUnit : 0;
        lap.pit_loss = race.pit_loss_ms[lap.phase] * kKeyUnit + lap.catch_up;  // a car that stops does not catch up
        lap.retiring = d.retiring[number];
        if (next_group < job.num_groups) {
            // A stop that is planned for up to this lap is made now.
            const int age = number - 1 + kFitBias - (f.record[job.focus * V::kLanes + kSaving] >> 4);
            const int reach = number + (age >= kMinStint ? lap.focus_window : 0);
            for (; next_group < job.num_groups && job.group_stops[next_group - 1] <= reach; ++next_group) {
                save<V>(job, f, number, still_out, starts[next_group]);
            }
        }
        if (lap.phase == kGreen) {
            run_lap<V, true>(job, d, lap, f);
        } else {
            run_lap<V, false>(job, d, lap, f);
        }
        f.running = d.still_running[number];  // the others are behind them now
        before = lap.phase;
    }
}

template <typename V>
void run_races(const Job& job, uint64_t first, long long count, Checkpoint* starts, Tally* tallies) {
    using I = typename V::I;
    using M = typename V::M;
    Draws d;
    Field<V> f;
    for (uint64_t race_index = first; race_index < first + static_cast<uint64_t>(count); ++race_index) {
        draw_race<V>(job, race_index, d);
        start_race(job, d, starts[0]);
        int first_finish = 0;  // under the first plan
        for (int group = 0; group < job.num_groups; ++group) {
            run_plans<V>(job, d, group, starts, f);

            I hashes = V::set1(0);
            I finishes = V::set1(0);
            I others = V::set1(0);
            M retired = V::no_lane();
            for (int p = 1; p <= job.race->num_cars; ++p) {
                const I key = f.key[p];
                const I car = car_of<V>(key);
                const M is_focus = V::eq(car, V::set1(job.focus));
                hashes = V::add(hashes, V::mul(V::template srl<kKeyShift>(key), V::lookup(job.hash_factor, car)));
                finishes = V::select(is_focus, V::set1(p - 1), finishes);
                others = V::select(V::eq(car, V::set1(job.other)), V::set1(p - 1), others);
                retired = V::or_m(retired, V::and_not(V::lt(key, V::set1(kOutKey)), is_focus));
            }
            alignas(64) int32_t hash[V::kLanes];
            alignas(64) int32_t finish[V::kLanes];
            alignas(64) int32_t other[V::kLanes];
            alignas(64) int32_t out[V::kLanes];
            V::store(hash, hashes);
            V::store(finish, finishes);
            V::store(other, others);
            V::store(out, V::select(retired, V::set1(1), V::set1(0)));
            if (group == 0) {
                first_finish = finish[0];
            }
            const int plan = group * V::kLanes;
            for (int lane = 0; lane < V::kLanes && plan + lane < job.num_plans; ++lane) {
                uint32_t h = static_cast<uint32_t>(hash[lane]) ^ static_cast<uint32_t>(race_index) * 0x85EBCA77u;
                h = (h ^ h >> 16) * 0x7FEB352Du;
                h = (h ^ h >> 15) * 0x846CA68Bu;
                const int places = first_finish - finish[lane];
                Tally& t = tallies[plan + lane];
                ++t.finish[finish[lane]];
                t.other_finish[other[lane]] += job.other >= 0;
                t.retired += out[lane];
                t.wins_gained += finish[lane] == 0 && first_finish != 0;
                t.wins_lost += finish[lane] != 0 && first_finish == 0;
                t.places += places;
                t.places_squared += places * places;
                t.checksum += h ^ h >> 16;
            }
        }
    }
}

}  // namespace
}  // namespace simd
}  // namespace f1
