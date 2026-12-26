// v6: v5, but the laps before a stop only once.
//
// Until the car stops, a race goes the same way under every plan that stops later. So the plans are sorted by their first
// stop and cut into groups of 16 (plan_order.h). The first group starts with the race. In it is also the plan that stops
// last, and under that one the race is saved for every other group, just before the first of its plans can stop. That
// group goes on from there, in a launch of its own.
//
// On which lap this is depends on the race, because the car also stops when a safety car comes out shortly before the lap
// of its plan. A warp runs two races, and both have to start on the same lap. So the races are sorted by it first.
//
// The laps themselves are those of v5, with less around the pass over the field. Most of what looks odd in them is there
// for the compiler, and saves 1 to 5% each.
#include <memory>

#include "../plan_order.h"
#include "packed.cuh"

namespace f1 {
namespace {

using namespace gpu;

__constant__ Constant<Race> g_race;

// The running order starts with a place for nobody, whom no car can catch.
constexpr int kNobody = -(1 << 30) | 0xf8;
__constant__ int g_start[1 + kMaxCars];
__constant__ int g_wake;  // wake_ms << kKeyShift

// A key is time << 8 | car << 3, and fits a signed integer.
constexpr int kKeyShift = 8;
constexpr int kOutKey = static_cast<int>(static_cast<uint32_t>(kOutTime) << kKeyShift);
__device__ __forceinline__ int key_of(int time, int car) {
    return time << kKeyShift | car << 3;
}
// This time for the car of that other key. Written like this it is one instruction; the compiler would take two.
__device__ __forceinline__ int with_car(int key, int other) {
    int merged;
    asm("lop3.b32 %0, %1, %2, 0xff, 0xd8;" : "=r"(merged) : "r"(key), "r"(other));
    return merged;
}
// car << 3. The compiler does not see how it comes about, and so uses it for both addresses that depend on it, instead of
// doing half of the work twice.
__device__ __forceinline__ int car_bits(int key) {
    int bits;
    asm("and.b32 %0, %1, 0xf8;" : "=r"(bits) : "r"(key));
    return bits;
}

// The same value in a register of its own: the compiler does not know where it comes from.
__device__ __forceinline__ int opaque(int value) {
    int same;
    asm("mov.b32 %0, %1;" : "=r"(same) : "r"(value));
    return same;
}

// The state of a car: next stop (7 bits) | pace + kPaceBias (17) | wear (8).
__device__ __forceinline__ uint32_t pack_state(int next_stop, int wear, int pace) {
    return static_cast<uint32_t>(next_stop) << 25 | static_cast<uint32_t>(pace + kPaceBias) << 8 |
           static_cast<uint32_t>(wear);
}

struct Tables {
    int16_t lap_noise_ms[256];
    int16_t pass_ms[256];
    int16_t pit_delay_ms[256];
};

// What is drawn once per race. A warp has one of these for each of its races, like the next two.
struct Draws {
    int pace[kMaxCars];  // of the day
    uint32_t plan[kMaxCars];  // sc_age | rest_of() the plan (22 bits); that of the focus car is in the lanes
    uint32_t state[kMaxCars];  // at the start
    unsigned char out_lap[kMaxCars];
    Phases phases;
};

// What is drawn for the lap.
struct Slot {
    // Both << kKeyShift: lap_noise_ms - kPaceBias, minus the bits of the car, so that its key plus this is only a time;
    // and lap_noise_ms - kPaceBias + pass_ms.
    int2 luck[kMaxCars];
    int16_t pit_delay_ms[kMaxCars];
};

// The random numbers of a few laps: 16 bits for each car, as in random.h. One run of Philox makes those of eight cars. For
// a single lap of two races that would be work for six lanes.
constexpr int kLapsDrawn = 4;
struct alignas(16) Raw {
    uint16_t bits[kLapsDrawn][kDrawsPerLap * kCarsPerDraw];
};

// What a lane knows of a car that only matters when it stops: lap its tyres were fitted on + kFitBias (8 bits) |
// compound (2) | the rest of its plan (22), which is the compound of its next stop (2) | lap (7) and compound (2) of the
// one after that | the same of the last one | 11.
constexpr int kRestBits = 22;
constexpr uint32_t kRest = (1u << kRestBits) - 1u;
__device__ __forceinline__ uint32_t rest_of(uint32_t plan) {  // a plan as in PackedCar
    return plan >> 30 << 20 | (plan >> 14 & 127u) << 13 | (plan >> 28 & 3u) << 11 | (plan >> 7 & 127u) << 4 |
           (plan >> 26 & 3u) << 2 | 3u;
}
__device__ __forceinline__ uint32_t make_record(int fitted, int compound, uint32_t rest) {
    return static_cast<uint32_t>(fitted + kFitBias) << 24 | static_cast<uint32_t>(compound) << kRestBits | rest;
}
__device__ __forceinline__ int fitted_of(uint32_t record) {
    return static_cast<int>(record >> 24) - kFitBias;
}

struct Outcome {
    int finish;
    bool retired;
    uint32_t hash;
    int other;  // where the second car came, or -1
};

constexpr int kLanes = 16;  // per race: the size of a group of plans
constexpr int kRacesPerWarp = 32 / kLanes;
constexpr int kNoRace = -1;
constexpr int kNoGroup = 1000;  // a lap that no race has

// A race just before one of its laps.
struct Checkpoint {
    int key[1 + kMaxCars];
    uint2 car[kMaxCars];  // state and record
    short lap;
    short green;
    bool still_out;
};

// The groups of plans after the first one, for which that one saves the races.
struct Later {
    int count;
    const int* stops;  // the earliest of each group
    Checkpoint* saved;  // [group * stride + race]
    int stride;
    int* races_of_lap;  // [group][lap]: how many races the group goes on with before that lap
};

struct Lane {
    int focus;
    int other;  // the second car, or -1
    uint32_t rest;  // of the plan of the focus car
    int first_stop;
    const Draws* race;
    const Slot* slot;  // of its race
    uint32_t* states;  // of its cars, 32 words apart
    int number;  // of the race, in the launch
    const Checkpoint* start;  // not in the first group
    bool saves;  // in the first group: the lane whose plan stops last
};

// What a lane needs to do its part of the drawing for the whole warp.
struct Drawing {
    int lane;
    int cars;
    uint64_t seed;
    uint64_t first_race;  // of the launch
    const int* races;  // of the warp
    Raw* raw;
    Slot* slots;
};

// Entry e of the work is car e % kMaxCars of race e / kMaxCars.
__device__ void set_up_races(int focus, const Drawing& d, Draws* draws) {
    for (int r = d.lane; r < kRacesPerWarp; r += 32) {
        Phases phases = {};
        draw_phases(*g_race, setup_draw(d.seed, d.first_race + d.races[r], kSetupRaceSlot / kSetupCarsPerDraw), phases);
        draws[r].phases = phases;
    }
    __syncwarp();
    for (int e = d.lane; e < kRacesPerWarp * kMaxCars; e += 32) {
        const int c = e % kMaxCars;
        const uint64_t race = d.first_race + d.races[e / kMaxCars];
        Draws& of_race = draws[e / kMaxCars];
        if (c >= g_race->num_cars) {
            of_race.state[c] = 0;
            of_race.out_lap[c] = 0;
            continue;
        }
        const Philox common = setup_draw(d.seed, race, kSetupRaceSlot / kSetupCarsPerDraw);
        const Philox draw = setup_draw(d.seed, race, c / kSetupCarsPerDraw);
        const bool odd = c % kSetupCarsPerDraw != 0;
        Phases phases = {};
        int out = 0;
        const PackedCar car = draw_car(*g_race, c, odd ? draw.v[2] : draw.v[0], odd ? draw.v[3] : draw.v[1],
                                       byte_of(common.v[1], 3), nullptr, phases, out);
        of_race.pace[c] = own_pace(car.tyres);
        of_race.plan[c] = static_cast<uint32_t>(c == focus ? kNever : sc_age(car.plan)) << kRestBits | rest_of(car.plan);
        of_race.state[c] = g_race->cars[c].out ? 0u : pack_state(next_stop(car.state), car.state >> 17 & 255u,
                                                                static_cast<int>(car.state & 0x1ffffu) - kPaceBias);
        of_race.out_lap[c] = static_cast<unsigned char>(out);
        if (out <= g_race->laps && !g_race->cars[c].out) {
            for (int i = 0; i < 3; ++i) {
                atomicOr(&of_race.phases.sc[i], phases.sc[i]);
                atomicOr(&of_race.phases.vsc[i], phases.vsc[i]);
            }
        }
    }
    __syncwarp();
}

// The random numbers of this lap and of those up to the next multiple of kLapsDrawn.
__device__ void draw_laps(int lap, const Drawing& d) {
    constexpr int runs = kLapsDrawn * kDrawsPerLap;  // of Philox, per race
    for (int e = d.lane; e < kRacesPerWarp * runs; e += 32) {
        const int row = e / kDrawsPerLap % kLapsDrawn;
        const int draw = e % kDrawsPerLap;
        const Philox p = lap_draw(d.seed, d.first_race + d.races[e / runs], lap / kLapsDrawn * kLapsDrawn + row, draw);
        uint16_t* const bits = &d.raw[e / runs].bits[row][draw * kCarsPerDraw];
        *reinterpret_cast<uint4*>(bits) = make_uint4(p.v[0], p.v[1], p.v[2], p.v[3]);
    }
}

__device__ void look_up_lap(int lap, const Tables& tables, const Drawing& d) {
    __syncwarp();  // until every lane is done with the lap before, which this overwrites, and with its draws
    for (int e = d.lane; e < kRacesPerWarp * d.cars; e += 32) {
        const int c = e % d.cars;
        Slot& slot = d.slots[e / d.cars];
        const uint32_t bytes = d.raw[e / d.cars].bits[lap % kLapsDrawn][c];
        const int noise = (tables.lap_noise_ms[bytes & 255u] - kPaceBias) * (1 << kKeyShift);
        slot.luck[c] = make_int2(noise - (c << 3), noise + tables.pass_ms[bytes >> 8] * (1 << kKeyShift));
        slot.pit_delay_ms[c] = tables.pit_delay_ms[bytes >> 8];
    }
    __syncwarp();
}

// kCars: a number of cars known to the compiler. Those that the race does not have are out from the start.
// kFirst: for the first group of plans, which starts with the race and saves it for the others.
template <int kCars, bool kFirst>
__device__ Outcome simulate(const Lane& lane, const Tables& tables, const Drawing& drawing, const Later& later) {
    const Draws& race = *lane.race;
    const Slot& slot = *lane.slot;
    const int focus = lane.focus;
    const int other = lane.other;
    const auto state = [&](int c) -> uint32_t& { return lane.states[c * 32]; };
    const int laps = g_race->laps;
    const int n = g_race->num_cars;

    constexpr int kPlaces = 1 + kCars;
    int key[kPlaces];  // in running order
#pragma unroll
    for (int p = 0; p < kPlaces; ++p) {
        key[p] = kFirst ? g_start[p] : lane.start->key[p];
    }
    int lap = kFirst ? g_race->lap + 1 : lane.start->lap;  // the same for both races of the warp
    uint32_t record[kCars];
    int next_out = kNever;
#pragma unroll 4
    for (int c = 0; c < kCars; ++c) {
        uint2 car;
        if (kFirst) {
            const int fitted = c < n ? g_race->lap - g_race->cars[c].age : 0;
            car = make_uint2(race.state[c], make_record(fitted, c < n ? g_race->cars[c].compound : 0, race.plan[c] & kRest));
        } else {
            car = lane.start->car[c];
        }
        state(c) = c == focus && car.x != 0 ? with_next_stop(car.x, lane.first_stop) : car.x;
        record[c] = c == focus ? (car.y & ~kRest) | lane.rest : car.y;
        const int out = race.out_lap[c];  // before the first lap for those that are out already
        next_out = out >= lap ? min(next_out, out) : next_out;
    }

    const int first_lap = lap;
    int green = kFirst ? 0 : lane.start->green;  // laps so far
    int before = race.phases.at(lap - 1);
    bool still_out = kFirst ? g_race->neutral_phase != kGreen : lane.start->still_out;
    int group = 0;  // of the later ones, the next that needs a start
    int group_stop = kFirst && later.count > 0 ? later.stops[0] : kNoGroup;
    for (; lap <= laps; ++lap) {
        if (lap % kLapsDrawn == 0 || lap == first_lap) {
            draw_laps(lap, drawing);
        }
        look_up_lap(lap, tables, drawing);
        const int phase = race.phases.at(lap);
        const int gap = g_race->follow_gap_ms[phase] << kKeyShift;
        still_out = still_out && phase == g_race->neutral_phase;
        if (kFirst && lane.saves && group_stop <= lap + g_race->focus_window[phase]) {
            // A stop that is planned up to this lap is made now.
            const int reach = lap + (phase == kGreen || still_out || lap - 1 - fitted_of(record[focus]) < kMinStint
                                         ? 0 : g_race->focus_window[phase]);
            for (; group_stop <= reach; group_stop = ++group < later.count ? later.stops[group] : kNoGroup) {
                Checkpoint& to = later.saved[group * later.stride + lane.number];
#pragma unroll
                for (int p = 0; p < kPlaces; ++p) {
                    to.key[p] = key[p];
                }
#pragma unroll 4
                for (int c = 0; c < kCars; ++c) {
                    to.car[c] = make_uint2(state(c), record[c]);
                }
                to.lap = static_cast<short>(lap);
                to.green = static_cast<short>(green);
                to.still_out = still_out;
                atomicAdd(&later.races_of_lap[group * (kMaxLaps + 1) + lap], 1);
            }
        }
        if (kFirst) {
            __syncwarp();  // or a lane that has saved would run the lap by itself
        }
        const bool comes_out = phase == kSafetyCar && before != kSafetyCar;
        const int catch_up = phase == kSafetyCar && !comes_out ? g_race->sc_catch_ms : 0;
        before = phase;

        // Cars that do something this lap that was not in their plan. It becomes their plan.
        uint32_t early = 0;
        uint32_t retires = 0;
        if (phase != kGreen) {
            const bool cheap_stop = comes_out && lap <= laps - kMinStint;
            const int focus_window = still_out ? 0 : g_race->focus_window[phase];
            const int most = cheap_stop ? kNever : max(g_race->stop_window[phase], focus_window);  // of all cars
#pragma unroll 4
            for (int c = 0; c < kCars; ++c) {
                const uint32_t s = state(c);
                const int ahead = next_stop(s) - lap;
                if (ahead > 0 && ahead <= most) {
                    const int age = lap - 1 - fitted_of(record[c]);
                    const int window = is_firm(*g_race, c) ? focus_window : g_race->stop_window[phase];
                    if ((age >= kMinStint && ahead <= window) ||
                        (cheap_stop && age >= static_cast<int>(race.plan[c] >> kRestBits))) {
                        early |= 1u << c;
                        state(c) = with_next_stop(s, lap);
                    }
                }
            }
        }
        if (lap == next_out) {
            next_out = kNever;
#pragma unroll 4
            for (int c = 0; c < kCars; ++c) {
                const int out = race.out_lap[c];
                if (out == lap) {
                    retires |= 1u << c;
                    state(c) = 0;  // from now on always due
                } else if (out > lap) {
                    next_out = min(next_out, out);
                }
            }
        }

        // The field, from the front. `last` is the car at the end of the queue so far, which the next one may still pass.
        // Every step puts one car in its place: the last one, if the next one queues up behind it.
        const bool is_green = phase == kGreen;
        const uint32_t laps_worn = is_green ? green << kKeyShift : 0;
        const uint32_t pace_mask = is_green ? 0x01ffff00u : 0;
        const uint32_t no_pace = is_green ? 0 : (kPaceBias - catch_up) << kKeyShift;
        const int wake_cost = is_green ? g_race->wake_cost : 0;
        const uint32_t due = static_cast<uint32_t>(lap + 1) << 25;
        const int pit_loss = g_race->pit_loss_ms[phase] + catch_up;
        int last = phase == kSafetyCar ? with_car(key[1] - gap, 0xf8) : kNobody;
        int last_own = 0;
        uint32_t stops = 0;
        uint32_t covers = 0;
        int before_stop = 0;
        uint32_t state_ahead = ~0u;  // of the car one place ahead
        bool disorder = false;
#pragma unroll
        for (int p = 1; p < kPlaces; ++p) {
            const int k = key[p];
            const int bits = car_bits(k);
            const uint32_t s = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const char*>(lane.states) + bits * 16);
            const int2 luck = *reinterpret_cast<const int2*>(reinterpret_cast<const char*>(slot.luck) + bits);
            const int cost = static_cast<int>((s & 0xffu) * laps_worn + ((s & pace_mask) | no_pace));
            const int alone = k + cost + luck.x;
            const int closer = (last + g_wake - alone) >> kKeyShift;  // than wake_ms, in ms
            const int queue = last;
            int placed = queue;
            int next_last = with_car(max(alone + max(closer, 0) * wake_cost, last + gap), k);
            int next_own = cost + luck.x;
            const bool leaves = s < due;
            const bool passes = closer > g_race->wake_ms && last_own > cost + luck.y;
            if (leaves || passes) {
                // With a copy: then what is usually true, that `last` becomes a key as it is, takes no instruction.
                const int last = opaque(queue);
                // The last car that was put in its place and is still racing.
                const int ahead = key[p > 1 ? p - 2 : 0];
                const bool ahead_stopped = state_ahead < due;
                if (leaves) {
                    if (k >= kOutKey) {  // out for good: only such cars come after it
                        next_last = k;
                    } else {
                        const int c = bits >> 3;
                        before_stop = ahead_stopped ? before_stop : ahead;
                        next_last = last;
                        next_own = last_own;
                        // stops |= 1u << c, once and here, and not in each of the branches below.
                        asm volatile("or.b32 %0, %1, %2;" : "=r"(stops) : "r"(stops), "r"(1u << c));
                        if (retires >> c & 1u) {
                            placed = key_of(kOutTime + laps - lap, c);
                        } else {
                            placed = with_car(alone + ((pit_loss + slot.pit_delay_ms[c]) << kKeyShift), k);
                            disorder = disorder || placed < last;
                            const int next_ahead = key[p - 1];
                            if (p > 1 && (k >> kKeyShift) - (next_ahead >> kKeyShift) <= g_race->cover_gap_ms) {
                                covers |= 1u << (next_ahead >> 3 & 31);
                            }
                        }
                    }
                } else if (passes && is_green) {
                    placed = with_car(max(alone, (ahead_stopped ? before_stop : ahead) + gap), k);
                    next_last = max(last, with_car(placed + gap, last));
                    next_own = last_own;
                }
            }
            key[p - 1] = placed;
            last = next_last;
            last_own = next_own;
            state_ahead = s;
        }
        key[kPlaces - 1] = last;
        green += is_green;

        if (stops != 0) {
            // The rest is still in order, so each round of bubble sort brings one of these cars to its place.
            for (int rounds = disorder ? kPlaces : __popc(stops); rounds > 0; --rounds) {
                int latest = key[0];
#pragma unroll
                for (int p = 1; p < kPlaces; ++p) {
                    const int k = key[p];
                    key[p - 1] = min(latest, k);
                    latest = max(latest, k);
                }
                key[kPlaces - 1] = latest;
            }
            for (uint32_t cars = covers & ~stops; cars != 0; cars &= cars - 1) {
                const int c = __ffs(cars) - 1;
                const uint32_t s = state(c);
                if (!is_firm(*g_race, c) && next_stop(s) != kNoStop && lap - fitted_of(record[c]) >= kMinStint) {
                    state(c) = with_next_stop(s, max(lap + 1, next_stop(s) - g_race->cover_laps));
                }
            }
            for (uint32_t cars = stops & ~retires; cars != 0; cars &= cars - 1) {
                const int c = __ffs(cars) - 1;
                const uint32_t r = record[c];
                const int old = r >> kRestBits & 3u;
                int fresh = r >> 20 & 3u;
                if (phase == kSafetyCar && (early >> c & 1u)) {
                    fresh = early_compound(*g_race, c, lap, old);
                }
                const int wear = g_race->tyre_wear_ms[fresh];
                const int offset = fresh_offset(*g_race, c, fresh, old, fitted_of(r));
                state(c) = pack_state(r >> 13 & 127u, wear, race.pace[c] + offset - wear * green);
                record[c] = make_record(lap, fresh, (r << 9 & kRest) | 0x1ffu);  // kNoStop comes in from behind
            }
        }
    }

    Outcome outcome = {0, false, 0, -1};
#pragma unroll
    for (int p = 1; p < kPlaces; ++p) {
        if (p <= n) {
            const uint32_t k = static_cast<uint32_t>(key[p]);
            outcome.hash += (k >> kKeyShift) * (0x9E3779B1u * (2 * (k >> 3 & 31u) + 1));
            if ((k >> 3 & 31u) == static_cast<uint32_t>(focus)) {
                outcome.finish = p - 1;
                outcome.retired = key[p] >= kOutKey;
            }
            if ((k >> 3 & 31u) == static_cast<uint32_t>(other)) {
                outcome.other = p - 1;
            }
        }
    }
    outcome.hash = finish_hash(outcome.hash, static_cast<uint32_t>(drawing.first_race + lane.number));
    return outcome;
}

// What a warp needs of the shared memory, besides the tables.
template <int kCars>
struct WarpMemory {
    Raw raw[kRacesPerWarp];
    Slot slots[kRacesPerWarp];
    Draws draws[kRacesPerWarp];
    uint32_t states[kCars * 32];
    int races[kRacesPerWarp];
};

// Five of these blocks fit on an SM, if a thread needs no more than 96 registers. The compiler gets by with that.
constexpr int kThreads = 128;
constexpr int kBlocksPerSm = 5;

// One group of plans. order: the races for a later group, two for each warp, or kNoRace; not used by the first one.
template <int kCars, bool kFirst>
__global__ void __launch_bounds__(kThreads, kBlocksPerSm)
    race_kernel(uint64_t seed, uint64_t first_race, int races, int focus, int other, const Plan* plans, int count,
                Later later, const Checkpoint* starts, const int* order, unsigned char* first_finish, DeviceTally* tallies) {
    extern __shared__ uint32_t shared[];
    Tables& tables = *reinterpret_cast<Tables*>(shared);
    WarpMemory<kCars>& mine = reinterpret_cast<WarpMemory<kCars>*>(&tables + 1)[threadIdx.x / 32];
    for (int k = threadIdx.x; k < 256; k += blockDim.x) {
        tables.lap_noise_ms[k] = g_race->lap_noise_ms[k];
        tables.pass_ms[k] = g_race->pass_ms[k];
        tables.pit_delay_ms[k] = g_race->pit_delay_ms[k];
    }
    __syncthreads();

    // Lanes that are left over repeat a plan, and places that are left over a race, which nobody counts.
    const int lane = threadIdx.x % 32;
    const int slot = lane / kLanes;
    const int plan = lane % kLanes < count ? lane % kLanes : 0;
    const int place = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * kRacesPerWarp;
    const bool counted = lane % kLanes < count && (kFirst ? place + slot < races : order[place + slot] != kNoRace);
    if (lane < kRacesPerWarp) {
        mine.races[lane] = kFirst ? place + lane : order[order[place + lane] != kNoRace ? place + lane : place];
    }
    __syncwarp();
    if (!kFirst && mine.races[0] == kNoRace) {
        return;  // with the whole warp
    }
    const int race = mine.races[slot];
    const Drawing drawing = {lane, kCars, seed, first_race, mine.races, mine.raw, mine.slots};
    set_up_races(focus, drawing, mine.draws);

    const Plan my_plan = plans[plan];
    uint32_t* const states = reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(mine.states) + opaque(lane * 4));
    const Lane me = {focus, other, rest_of(make_plan(my_plan, 0)), my_plan.stops[0].lap, mine.draws + slot, mine.slots + slot,
                     states, race, kFirst ? nullptr : starts + race, counted && lane % kLanes == kSaving};
    const Outcome o = simulate<kCars, kFirst>(me, tables, drawing, later);

    // The first plan of the first group is the one that all are compared with.
    const int first = kFirst ? __shfl_sync(0xffffffffu, o.finish, slot * kLanes) : first_finish[race];
    if (counted) {
        add_race(tallies + plan, o.finish, o.retired, o.hash, first, o.other);
        if (kFirst && plan == 0) {
            first_finish[race] = static_cast<unsigned char>(o.finish);
        }
    }
}

// Sorts the races by the lap on which a group goes on with them. The first race of a lap gets the first place of a warp.
__global__ void sort_races(int races, const Checkpoint* starts, const int* races_of_lap, int* placed_of_lap, int* order) {
    for (int race = blockIdx.x * blockDim.x + threadIdx.x; race < races; race += gridDim.x * blockDim.x) {
        const int lap = starts[race].lap;
        int place = atomicAdd(&placed_of_lap[lap], 1);
        for (int before = 0; before < lap; ++before) {
            place += (races_of_lap[before] + kRacesPerWarp - 1) / kRacesPerWarp * kRacesPerWarp;
        }
        order[place] = race;
    }
}

template <int kCars>
Result run(const Query& q) {
    check(q);
    check_packed(q.race);
    check_front_place(q.race);
    const auto first_kernel = f1::race_kernel<kCars, true>;
    const auto later_kernel = f1::race_kernel<kCars, false>;
    const int threads = std::min(gpu::block_size(first_kernel, q.threads_per_block),
                                 gpu::block_size(later_kernel, q.threads_per_block));
    const int block_races = threads / 32 * kRacesPerWarp;

    const Race race = gpu::with_focus(q);
    CUDA_CHECK(cudaMemcpyToSymbol(g_race, &race, sizeof race));
    const int wake = q.race.wake_ms << kKeyShift;
    CUDA_CHECK(cudaMemcpyToSymbol(g_wake, &wake, sizeof wake));
    int start[1 + kMaxCars] = {kNobody};
    for (int c = 0; c < kMaxCars; ++c) {
        const Car& car = q.race.cars[c];
        const int time = c >= q.race.num_cars ? (1 << 23) - 1
                         : car.out            ? kOutTime + q.race.laps - q.race.lap
                                              : kTimeOrigin + car.gap_ms;
        start[1 + c] = static_cast<int>(static_cast<uint32_t>(time) << kKeyShift | static_cast<uint32_t>(c) << 3);
    }
    std::sort(std::begin(start), std::end(start));
    CUDA_CHECK(cudaMemcpyToSymbol(g_start, start, sizeof(start)));

    const PlanOrder sorted = order_plans(q, kLanes);
    const std::size_t groups = 1 + sorted.group_stops.size();
    gpu::DeviceArray<Plan> plans(sorted.plans.size());
    plans.write(sorted.plans.data(), sorted.plans.size());
    gpu::DeviceArray<int> group_stops(groups);
    group_stops.write(sorted.group_stops.data(), groups - 1);
    gpu::DeviceArray<DeviceTally> tallies(sorted.plans.size());

    // Every race of a launch is saved for each group but the first: 18 MB for three groups, and never more than 256 MB.
    constexpr long long kRacesPerLaunch = 1 << 15;
    const long long most = std::max(1LL, (256LL << 20) / static_cast<long long>(groups * sizeof(Checkpoint)));
    Query cut = q;
    cut.races_per_launch = std::min({q.races, q.races_per_launch > 0 ? q.races_per_launch : kRacesPerLaunch, most});
    const int stride = static_cast<int>(cut.races_per_launch);
    const int lonely = (q.race.laps - q.race.lap) * (kRacesPerWarp - 1);  // the most places that sorting leaves over
    const std::size_t places = static_cast<std::size_t>(stride + lonely + block_races);
    constexpr int kRow = kMaxLaps + 1;
    gpu::DeviceArray<Checkpoint> saved(static_cast<std::size_t>(stride) * (groups - 1) + 1);
    gpu::DeviceArray<int> races_of_lap(groups * kRow);
    gpu::DeviceArray<int> placed_of_lap(groups * kRow);
    gpu::DeviceArray<int> order(places);
    gpu::DeviceArray<unsigned char> first_finish(static_cast<std::size_t>(stride));
    const Later later = {static_cast<int>(groups) - 1, group_stops.data(), saved.data(), stride, races_of_lap.data()};
    const std::size_t shared = sizeof(Tables) + static_cast<std::size_t>(threads / 32) * sizeof(WarpMemory<kCars>);

    gpu::EventTimer timer;
    timer.start();
    gpu::in_launches(cut, cut.races_per_launch, [&](long long first_race, int races) {
        CUDA_CHECK(cudaMemsetAsync(races_of_lap.data(), 0, groups * kRow * sizeof(int)));
        CUDA_CHECK(cudaMemsetAsync(placed_of_lap.data(), 0, groups * kRow * sizeof(int)));
        for (std::size_t g = 0; g < groups; ++g) {
            const bool first = g == 0;
            const Checkpoint* const starts = first ? nullptr : saved.data() + (g - 1) * static_cast<std::size_t>(stride);
            if (!first) {
                CUDA_CHECK(cudaMemsetAsync(order.data(), 0xff, places * sizeof(int)));  // kNoRace
                sort_races<<<(races + 255) / 256, 256>>>(races, starts, races_of_lap.data() + (g - 1) * kRow,
                                                         placed_of_lap.data() + (g - 1) * kRow, order.data());
                CUDA_CHECK(cudaGetLastError());
            }
            const std::size_t first_plan = g * kLanes;
            const int count = static_cast<int>(std::min<std::size_t>(kLanes, sorted.plans.size() - first_plan));
            const int blocks = ((first ? races : races + lonely) + block_races - 1) / block_races;
            (first ? first_kernel : later_kernel)<<<blocks, threads, shared>>>(
                q.seed, static_cast<uint64_t>(first_race), races, q.focus, q.other, plans.data() + first_plan, count,
                later, starts, order.data(), first_finish.data(), tallies.data() + first_plan);
            CUDA_CHECK(cudaGetLastError());
        }
    });
    const double elapsed_ms = timer.stop();

    Result result = gpu::to_result(tallies, elapsed_ms);
    const std::vector<Tally> in_order = std::move(result.plans);
    result.plans.resize(in_order.size());
    for (std::size_t i = 0; i < in_order.size(); ++i) {
        result.plans[sorted.of_query[i]] = in_order[i];
    }
    return result;
}

}  // namespace

Result run_gpu_v6(const Query& q) {
    return q.race.num_cars <= 20 ? run<20>(q) : run<kMaxCars>(q);
}

}  // namespace f1
