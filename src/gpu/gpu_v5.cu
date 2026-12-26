// v5: v4 with less arithmetic.
//
// Times are not taken out of the keys: a key is the time in 1/256 of a millisecond, with the car in the bits that this
// leaves free, and the pass over the field works in the same unit. It does only what every car needs. The rest (stops,
// retirements, passes) is behind one branch per place, which the warp takes when any of its lanes has to.
#include <memory>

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

// What is drawn once per race. A block has one of these for each of its races.
struct Draws {
    int pace[kMaxCars];  // of the day
    uint32_t plan[kMaxCars];  // as in PackedCar; the focus car has none here
    uint32_t state[kMaxCars];  // at the start
    unsigned char out_lap[kMaxCars];
    Phases phases;
};

// What is drawn for the lap. A warp has one of these for each race that its lanes are in.
struct Slot {
    // Both << kKeyShift: lap_noise_ms - kPaceBias, minus the bits of the car, so that its key plus this is only a time;
    // and lap_noise_ms - kPaceBias + pass_ms.
    int2 luck[kMaxCars];
    int16_t pit_delay_ms[kMaxCars];
};

// What a lane knows of a car that only matters when it stops: lap its tyres were fitted on + kFitBias (8 bits),
// compound (2), stops made (2; 3 for more).
__device__ __forceinline__ uint16_t make_record(int fitted, int compound, int done) {
    return static_cast<uint16_t>((fitted + kFitBias) << 4 | compound << 2 | done);
}
__device__ __forceinline__ int record_fitted(uint16_t r) {
    return (r >> 4) - kFitBias;
}

struct Outcome {
    int finish;
    bool retired;
    uint32_t hash;
    int other;  // where the second car came, or -1
};

struct Lane {
    int focus;
    int other;  // the second car, or -1
    uint32_t plan;  // of the focus car
    int first_stop;
    const Draws* race;
    const Slot* slot;  // of its race
    uint32_t* states;  // of its cars, 32 words apart
};

// Entry e of the warp's work: car e % n of slot e / n.
struct Entries {
    int lane;
    int count;
    int cars;
    uint64_t first_race;
    Slot* slots;
};

// Thread t of the block does car t % kMaxCars of race t / kMaxCars.
__device__ void set_up_races(uint64_t seed, int focus, uint64_t first_race, int races, Draws* draws) {
    for (int r = threadIdx.x; r < races; r += blockDim.x) {
        Phases phases = {};
        draw_phases(*g_race, setup_draw(seed, first_race + r, kSetupRaceSlot / kSetupCarsPerDraw), phases);
        draws[r].phases = phases;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < races * kMaxCars; e += blockDim.x) {
        const int c = e % kMaxCars;
        const uint64_t race = first_race + e / kMaxCars;
        Draws& d = draws[e / kMaxCars];
        if (c >= g_race->num_cars) {
            d.state[c] = 0;
            continue;
        }
        const Philox common = setup_draw(seed, race, kSetupRaceSlot / kSetupCarsPerDraw);
        const Philox draw = setup_draw(seed, race, c / kSetupCarsPerDraw);
        const bool odd = c % kSetupCarsPerDraw != 0;
        Phases phases = {};
        int out = 0;
        const PackedCar car = draw_car(*g_race, c, odd ? draw.v[2] : draw.v[0], odd ? draw.v[3] : draw.v[1],
                                       byte_of(common.v[1], 3), nullptr, phases, out);
        d.pace[c] = own_pace(car.tyres);
        d.plan[c] = c == focus ? static_cast<uint32_t>(kNever) : car.plan;
        d.state[c] = g_race->cars[c].out ? 0u : pack_state(next_stop(car.state), car.state >> 17 & 255u,
                                                          static_cast<int>(car.state & 0x1ffffu) - kPaceBias);
        d.out_lap[c] = static_cast<unsigned char>(out);
        if (out <= g_race->laps && !g_race->cars[c].out) {
            for (int i = 0; i < 3; ++i) {
                atomicOr(&d.phases.sc[i], phases.sc[i]);
                atomicOr(&d.phases.vsc[i], phases.vsc[i]);
            }
        }
    }
    __syncthreads();
}

__device__ void draw_lap(uint64_t seed, int lap, const Tables& tables, const Entries& all) {
    __syncwarp();  // until every lane is done with the lap before, which this overwrites
    for (int e = all.lane; e < all.count; e += 32) {
        const int c = e % all.cars;
        Slot& slot = all.slots[e / all.cars];
        const Philox draw = lap_draw(seed, all.first_race + e / all.cars, lap, c / kCarsPerDraw);
        const int i = c % kCarsPerDraw;
        const uint32_t word = i < 4 ? (i < 2 ? draw.v[0] : draw.v[1]) : (i < 6 ? draw.v[2] : draw.v[3]);
        const uint32_t bytes = word >> (16 * (c & 1));
        const int noise = (tables.lap_noise_ms[bytes & 255u] - kPaceBias) * (1 << kKeyShift);
        slot.luck[c] = make_int2(noise - (c << 3), noise + tables.pass_ms[bytes >> 8 & 255u] * (1 << kKeyShift));
        slot.pit_delay_ms[c] = tables.pit_delay_ms[bytes >> 8 & 255u];
    }
    __syncwarp();
}

// kCars: a number of cars known to the compiler. Those that the race does not have are out from the start.
template <int kCars>
__device__ Outcome simulate(uint64_t seed, uint64_t race_index, const Lane& lane, const Tables& tables,
                            const Entries& all) {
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
        key[p] = g_start[p];
    }
    uint16_t record[kCars];
    int next_out = kNever;
    for (int c = 0; c < kCars; ++c) {
        state(c) = c == focus ? with_next_stop(race.state[c], lane.first_stop) : race.state[c];
        record[c] = c < n ? make_record(g_race->lap - g_race->cars[c].age, g_race->cars[c].compound, 0) : 0;
        if (c < n && !g_race->cars[c].out) {
            next_out = min(next_out, static_cast<int>(race.out_lap[c]));
        }
    }

    int green = 0;  // laps so far
    int before = race.phases.at(g_race->lap);
    bool still_out = g_race->neutral_phase != kGreen;
    for (int lap = g_race->lap + 1; lap <= laps; ++lap) {
        draw_lap(seed, lap, tables, all);
        const int phase = race.phases.at(lap);
        const int gap = g_race->follow_gap_ms[phase] << kKeyShift;
        still_out = still_out && phase == g_race->neutral_phase;
        const bool comes_out = phase == kSafetyCar && before != kSafetyCar;
        const int catch_up = phase == kSafetyCar && !comes_out ? g_race->sc_catch_ms : 0;
        before = phase;

        // Cars that do something this lap that was not in their plan. It becomes their plan.
        uint32_t early = 0;
        uint32_t retires = 0;
        if (phase != kGreen) {
            const bool cheap_stop = comes_out && lap <= laps - kMinStint;
            for (int c = 0; c < n; ++c) {
                const int next = next_stop(state(c));
                const int age = lap - 1 - record_fitted(record[c]);
                const int window = !is_firm(*g_race, c) ? g_race->stop_window[phase]
                                   : still_out                 ? 0
                                                               : g_race->focus_window[phase];
                if (next > lap &&
                    ((age >= kMinStint && next <= lap + window) || (cheap_stop && age >= sc_age(race.plan[c])))) {
                    early |= 1u << c;
                    state(c) = with_next_stop(state(c), lap);
                }
            }
        }
        if (lap == next_out) {
            next_out = kNever;
            for (int c = 0; c < n; ++c) {
                const int out = race.out_lap[c];
                if (out == lap && !g_race->cars[c].out) {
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
            int placed = last;
            int next_last = with_car(max(alone + max(closer, 0) * wake_cost, last + gap), k);
            int next_own = cost + luck.x;
            const bool leaves = s < due;
            const bool passes = closer > g_race->wake_ms && last_own > cost + luck.y;
            if (__any_sync(0xffffffffu, leaves || passes)) {
                // The last car that was put in its place and is still racing.
                const int ahead = key[p > 1 ? p - 2 : 0];
                const bool ahead_stopped = stops >> (ahead >> 3 & 31) & 1u;
                if (leaves) {
                    if (k >= kOutKey) {  // out for good: only such cars come after it
                        next_last = k;
                    } else {
                        const int c = bits >> 3;
                        before_stop = ahead_stopped ? before_stop : ahead;
                        next_last = last;
                        next_own = last_own;
                        stops |= 1u << c;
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
                if (!is_firm(*g_race, c) && next_stop(s) != kNoStop && lap - record_fitted(record[c]) >= kMinStint) {
                    state(c) = with_next_stop(s, max(lap + 1, next_stop(s) - g_race->cover_laps));
                }
            }
            for (uint32_t cars = stops & ~retires; cars != 0; cars &= cars - 1) {
                const int c = __ffs(cars) - 1;
                const uint32_t plan = c == focus ? lane.plan : race.plan[c];
                const int done = record[c] & 3;
                const int old = record[c] >> 2 & 3;
                int fresh = plan >> (30 - 2 * done) & 3u;
                if (phase == kSafetyCar && (early >> c & 1u)) {
                    fresh = early_compound(*g_race, c, lap, old);
                }
                const int next = done == 0 ? plan >> 14 & 127u : done == 1 ? plan >> 7 & 127u : static_cast<uint32_t>(kNoStop);
                const int wear = g_race->tyre_wear_ms[fresh];
                const int offset = fresh_offset(*g_race, c, fresh, old, record_fitted(record[c]));
                state(c) = pack_state(next, wear, race.pace[c] + offset - wear * green);
                record[c] = make_record(lap, fresh, min(done + 1, 3));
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
    outcome.hash = finish_hash(outcome.hash, static_cast<uint32_t>(race_index));
    return outcome;
}

// How a block of threads and its shared memory are divided.
struct Layout {
    int plans;  // per race
    int races;  // per block
    int threads;
    int slots;  // per warp: as many races as 32 lanes can touch
    int cars;

    __host__ __device__ int warp_bytes() const {
        return slots * static_cast<int>(sizeof(Slot)) + cars * 32 * static_cast<int>(sizeof(uint32_t));
    }
    // The tables, the draws, and where the first plan came in each race; a multiple of 8, because of the int2 in Slot.
    __host__ __device__ int common_bytes() const {
        return static_cast<int>(sizeof(Tables)) + (races * static_cast<int>(sizeof(Draws) + sizeof(int)) + 7) / 8 * 8;
    }
    __host__ __device__ int bytes() const {
        return common_bytes() + threads / 32 * warp_bytes();
    }
};

template <int kCars>
__global__ void race_kernel(uint64_t seed, uint64_t first_race, int races, int focus, int other, Layout layout,
                            const Plan* plans, DeviceTally* tallies, bool skip_first) {
    extern __shared__ uint32_t shared[];
    char* const memory = reinterpret_cast<char*>(shared);
    Tables& tables = *reinterpret_cast<Tables*>(memory);
    Draws* const draws = reinterpret_cast<Draws*>(memory + sizeof(Tables));
    int* const first_finish = reinterpret_cast<int*>(draws + layout.races);
    const int t = threadIdx.x;
    const int lane = t % 32;
    for (int k = t; k < 256; k += blockDim.x) {
        tables.lap_noise_ms[k] = g_race->lap_noise_ms[k];
        tables.pass_ms[k] = g_race->pass_ms[k];
        tables.pit_delay_ms[k] = g_race->pit_delay_ms[k];
    }
    __syncthreads();

    // Lanes that are left over repeat a race whose result nobody uses.
    const int race = min(t / layout.plans, layout.races - 1);
    const int plan = t % layout.plans;
    const int warp_first = min((t - lane) / layout.plans, layout.races - 1);
    const int warp_last = min((t - lane + 31) / layout.plans, layout.races - 1);
    const uint64_t block_race = first_race + static_cast<uint64_t>(blockIdx.x) * layout.races;

    char* const mine = memory + layout.common_bytes() + t / 32 * layout.warp_bytes();
    Slot* const slots = reinterpret_cast<Slot*>(mine);
    uint32_t* const states = reinterpret_cast<uint32_t*>(slots + layout.slots);
    const Entries all = {lane, (warp_last - warp_first + 1) * layout.cars, layout.cars, block_race + warp_first, slots};
    set_up_races(seed, focus, block_race, layout.races, draws);

    const Plan my_plan = plans[plan];
    const Lane me = {focus, other, make_plan(my_plan, kNever), my_plan.stops[0].lap, draws + race, slots + (race - warp_first),
                     states + lane};
    const Outcome o = simulate<kCars>(seed, block_race + race, me, tables, all);

    if (plan == 0 && t < layout.races * layout.plans) {
        first_finish[race] = o.finish;
    }
    __syncthreads();
    if (t < layout.races * layout.plans && static_cast<long long>(blockIdx.x) * layout.races + race < races &&
        !(plan == 0 && skip_first)) {
        add_race(tallies + plan, o.finish, o.retired, o.hash, first_finish[race], o.other);
    }
}

// The number of races per block that leaves the fewest lanes idle.
Layout choose_layout(int plans, int cars, int max_threads, int max_bytes) {
    Layout best = {};
    double best_use = 0.0;
    for (int races = 1; races * plans <= max_threads; ++races) {
        Layout l = {plans, races, (races * plans + 31) / 32 * 32, 1, cars};
        for (int first = 0; first < l.threads; first += 32) {
            l.slots = std::max(l.slots, std::min((first + 31) / plans, races - 1) - std::min(first / plans, races - 1) + 1);
        }
        const double use = static_cast<double>(races * plans) / l.threads;
        if (l.bytes() <= max_bytes && use > best_use + 1e-9) {
            best = l;
            best_use = use;
        }
    }
    if (best.races == 0) {
        throw std::invalid_argument("too many plans for the block size");
    }
    return best;
}

template <int kCars>
Result run(const Query& q) {
    check(q);
    check_packed(q.race);
    check_front_place(q.race);
    const auto race_kernel = f1::race_kernel<kCars>;
    constexpr long long kRacesPerLaunch = 1 << 15;
    constexpr int kMaxBytes = 48 << 10;
    const int max_threads = gpu::block_size(race_kernel, q.threads_per_block);
    // Every group of plans has the first one with it, because the others are compared with that.
    const int group = std::max(max_threads / 2, 32);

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

    struct Group {
        std::vector<Plan> plans;
        std::size_t first;  // tally of its lane 0
        Layout layout;
    };
    std::vector<Group> groups;
    for (std::size_t done = 0; done < q.plans.size();) {
        Group g;
        if (done > 0) {
            g.plans.push_back(q.plans[0]);
        }
        g.first = done > 0 ? done - 1 : 0;
        while (done < q.plans.size() && g.plans.size() < static_cast<std::size_t>(group)) {
            g.plans.push_back(q.plans[done++]);
        }
        g.layout = choose_layout(static_cast<int>(g.plans.size()), kCars, max_threads, kMaxBytes);
        groups.push_back(g);
    }
    std::vector<std::unique_ptr<gpu::DeviceArray<Plan>>> plans;
    for (const Group& g : groups) {
        plans.push_back(std::make_unique<gpu::DeviceArray<Plan>>(g.plans.size()));
        plans.back()->write(g.plans.data(), g.plans.size());
    }
    gpu::DeviceArray<DeviceTally> tallies(q.plans.size());

    gpu::EventTimer timer;
    timer.start();
    gpu::in_launches(q, kRacesPerLaunch, [&](long long first_race, int races) {
        for (std::size_t i = 0; i < groups.size(); ++i) {
            const Layout& l = groups[i].layout;
            race_kernel<<<(races + l.races - 1) / l.races, l.threads, static_cast<std::size_t>(l.bytes())>>>(
                q.seed, static_cast<uint64_t>(first_race), races, q.focus, q.other, l, plans[i]->data(),
                tallies.data() + groups[i].first, i > 0);
            CUDA_CHECK(cudaGetLastError());
        }
    });
    const double elapsed_ms = timer.stop();
    return gpu::to_result(tallies, elapsed_ms);
}

}  // namespace

Result run_gpu_v5(const Query& q) {
    return q.race.num_cars <= 20 ? run<20>(q) : run<kMaxCars>(q);
}

}  // namespace f1
