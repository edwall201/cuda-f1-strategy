// v4: a warp runs one race, and its lanes are the plans.
//
// All plans have the same luck, so the lanes of a warp see the same safety cars and retirements, and most rivals stop on
// the same laps in all of them. And what a race draws is worked out once and shared by its lanes: each lap one lane
// per car, instead of all cars in every lane.
//
// The number of plans is rarely a multiple of 32, so a warp may hold the end of one race and the start of the next. It
// has a slot in shared memory for each.
#include <memory>

#include "packed.cuh"

namespace f1 {
namespace {

using namespace gpu;

__constant__ Constant<Race> g_race;
__constant__ uint32_t g_start[kMaxCars];  // the running order, with keys above all others after the last car

struct Tables {
    int16_t lap_noise_ms[256];
    int16_t pass_ms[256];
    int16_t pit_delay_ms[256];
};

// What the lanes of a race share.
struct Slot {
    uint32_t luck[kMaxCars];  // this lap: lap_noise_ms (16 bits) | pass_ms (16 bits)
    int pit_ms[kMaxCars];  // this lap: the cost of a stop
    int pace[kMaxCars];  // of the day
    uint32_t plan[kMaxCars];  // as in PackedCar; the focus car has none here
    uint32_t state[kMaxCars];  // at the start
    unsigned char out_lap[kMaxCars];
    Phases phases;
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
    Slot* slot;  // of its race
    uint32_t* states;  // of its cars, 32 words apart
    uint16_t* records;  // likewise
};

// Entry e of the warp's work: car e % n of slot e / n.
struct Entries {
    int lane;
    int count;
    int cars;
    uint64_t first_race;
    Slot* slots;
};

__device__ void set_up_races(uint64_t seed, int focus, const Entries& all) {
    if (all.lane * all.cars < all.count) {
        Phases phases = {};
        draw_phases(*g_race, setup_draw(seed, all.first_race + all.lane, kSetupRaceSlot / kSetupCarsPerDraw), phases);
        all.slots[all.lane].phases = phases;
    }
    __syncwarp();
    for (int e = all.lane; e < all.count; e += 32) {
        const int c = e % all.cars;
        Slot& slot = all.slots[e / all.cars];
        const uint64_t race = all.first_race + e / all.cars;
        const Philox common = setup_draw(seed, race, kSetupRaceSlot / kSetupCarsPerDraw);
        const Philox draw = setup_draw(seed, race, c / kSetupCarsPerDraw);
        const bool odd = c % kSetupCarsPerDraw != 0;
        Phases phases = {};
        int out = 0;
        const PackedCar car = draw_car(*g_race, c, odd ? draw.v[2] : draw.v[0], odd ? draw.v[3] : draw.v[1],
                                       byte_of(common.v[1], 3), nullptr, phases, out);
        slot.pace[c] = own_pace(car.tyres);
        slot.plan[c] = c == focus ? static_cast<uint32_t>(kNever) : car.plan;
        slot.state[c] = car.state;
        slot.out_lap[c] = static_cast<unsigned char>(out);
        if (out <= g_race->laps && !g_race->cars[c].out) {
            for (int i = 0; i < 3; ++i) {
                atomicOr(&slot.phases.sc[i], phases.sc[i]);
                atomicOr(&slot.phases.vsc[i], phases.vsc[i]);
            }
        }
    }
    __syncwarp();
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
        slot.luck[c] = static_cast<uint32_t>(tables.lap_noise_ms[bytes & 255u]) << 16 |
                       static_cast<uint32_t>(tables.pass_ms[bytes >> 8 & 255u]);
        slot.pit_ms[c] = g_race->pit_loss_ms[slot.phases.at(lap)] + tables.pit_delay_ms[bytes >> 8 & 255u];
    }
    __syncwarp();
}

__device__ Outcome simulate(uint64_t seed, uint64_t race_index, const Lane& lane, const Tables& tables,
                            const Entries& all) {
    Slot& slot = *lane.slot;
    const int focus = lane.focus;
    const int other = lane.other;
    const auto state = [&](int c) -> uint32_t& { return lane.states[c * 32]; };
    const auto record = [&](int c) -> uint16_t& { return lane.records[c * 32]; };
    const int laps = g_race->laps;
    const int n = g_race->num_cars;

    uint32_t key[kMaxCars];  // in running order
#pragma unroll
    for (int p = 0; p < kMaxCars; ++p) {
        key[p] = g_start[p];
    }
    int running = 0;
    int next_out = kNever;
    for (int c = 0; c < n; ++c) {
        state(c) = c == focus ? with_next_stop(slot.state[c], lane.first_stop) : slot.state[c];
        record(c) = make_record(g_race->lap - g_race->cars[c].age, g_race->cars[c].compound, 0);
        if (!g_race->cars[c].out) {
            ++running;
            next_out = min(next_out, static_cast<int>(slot.out_lap[c]));
        }
    }

    int green = 0;  // laps so far
    int before = slot.phases.at(g_race->lap);
    bool still_out = g_race->neutral_phase != kGreen;
    for (int lap = g_race->lap + 1; lap <= laps; ++lap) {
        draw_lap(seed, lap, tables, all);
        const int phase = slot.phases.at(lap);
        const int gap = g_race->follow_gap_ms[phase];
        const int wake_cost = phase == kGreen ? g_race->wake_cost : 0;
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
                const int age = lap - 1 - record_fitted(record(c));
                const int window = !is_firm(*g_race, c) ? g_race->stop_window[phase]
                                   : still_out                 ? 0
                                                               : g_race->focus_window[phase];
                if (next > lap &&
                    ((age >= kMinStint && next <= lap + window) || (cheap_stop && age >= sc_age(slot.plan[c])))) {
                    early |= 1u << c;
                    state(c) = with_next_stop(state(c), lap);
                }
            }
        }
        if (lap == next_out) {
            next_out = kNever;
            for (int c = 0; c < n; ++c) {
                const int out = slot.out_lap[c];
                if (out == lap && !g_race->cars[c].out) {
                    retires |= 1u << c;
                    state(c) = with_next_stop(state(c), lap);
                } else if (out > lap) {
                    next_out = min(next_out, out);
                }
            }
        }

        // The field, from the front. `open` is the last car of the queue so far, which the next one may still pass.
        int last = phase == kSafetyCar ? time_of(key[0]) - gap : -(1 << 24);
        int second = last;
        int last_own = 0;
        uint32_t open = 0;
        uint32_t stops = 0;
        uint32_t covers = 0;
        bool disorder = false;
#pragma unroll
        for (int p = 0; p < kMaxCars; ++p) {
            const uint32_t k = key[p];
            uint32_t placed = open;
            if (p >= running) {
                open = k;
            } else {
                const int c = car_of(k);
                const uint32_t s = state(c);
                const uint32_t luck = slot.luck[c];
                const int own = (static_cast<int>(luck) >> 16) + (phase == kGreen ? lap_cost(s, green) : 0);
                int alone = time_of(k) + own;
                if (next_stop(s) <= lap) {
                    stops |= 1u << c;
                    if (retires >> c & 1u) {
                        alone = kOutTime + laps - lap;
                    } else {
                        alone += slot.pit_ms[c];
                        if (p > 0 && time_of(k) - time_of(key[p > 0 ? p - 1 : 0]) <= g_race->cover_gap_ms) {
                            covers |= 1u << car_of(key[p > 0 ? p - 1 : 0]);
                        }
                    }
                    disorder = disorder || alone < last;
                    placed = make_key(alone, c);
                    if (p == 0) {
                        open = placed;
                    }
                } else {
                    alone -= catch_up;
                    if (phase == kGreen && alone < last && last_own - own > static_cast<int>(luck & 0xffffu)) {
                        second = max(alone, second + gap);
                        placed = make_key(second, c);
                        last = max(last, second + gap);
                        open = make_key(last, car_of(open));
                    } else {
                        const int closer = max(last + g_race->wake_ms - alone, 0);  // than wake_ms
                        second = last;
                        last = max(alone + (closer * wake_cost >> 8), last + gap);
                        last_own = own;
                        open = make_key(last, c);
                    }
                }
            }
            if (p > 0) {
                key[p - 1] = placed;
            }
        }
        key[kMaxCars - 1] = open;
        green += phase == kGreen;

        if (stops != 0) {
            // The rest is still in order, so each round of bubble sort brings one of these cars to its place.
            for (int rounds = disorder ? kMaxCars : __popc(stops); rounds > 0; --rounds) {
                uint32_t latest = key[0];
#pragma unroll
                for (int p = 1; p < kMaxCars; ++p) {
                    const uint32_t k = key[p];
                    key[p - 1] = min(latest, k);
                    latest = max(latest, k);
                }
                key[kMaxCars - 1] = latest;
            }
            for (uint32_t cars = covers & ~stops; cars != 0; cars &= cars - 1) {
                const int c = __ffs(cars) - 1;
                const uint32_t s = state(c);
                if (!is_firm(*g_race, c) && next_stop(s) != kNoStop && lap - record_fitted(record(c)) >= kMinStint) {
                    state(c) = with_next_stop(s, max(lap + 1, next_stop(s) - g_race->cover_laps));
                }
            }
            running -= __popc(retires);
            for (uint32_t cars = stops & ~retires; cars != 0; cars &= cars - 1) {
                const int c = __ffs(cars) - 1;
                const uint32_t plan = c == focus ? lane.plan : slot.plan[c];
                const int done = record(c) & 3;
                const int old = record(c) >> 2 & 3;
                int fresh = plan >> (30 - 2 * done) & 3u;
                if (phase == kSafetyCar && (early >> c & 1u)) {
                    fresh = early_compound(*g_race, c, lap, old);
                }
                const int next = done == 0 ? plan >> 14 & 127u : done == 1 ? plan >> 7 & 127u : static_cast<uint32_t>(kNoStop);
                const int wear = g_race->tyre_wear_ms[fresh];
                const int offset = fresh_offset(*g_race, c, fresh, old, record_fitted(record(c)));
                state(c) = make_state(next, wear, slot.pace[c] + offset - wear * green);
                record(c) = make_record(lap, fresh, min(done + 1, 3));
            }
        }
    }

    Outcome outcome = {0, false, 0, -1};
#pragma unroll
    for (int p = 0; p < kMaxCars; ++p) {
        if (p < n) {
            outcome.hash += hash_time(key[p]);
            if (car_of(key[p]) == focus) {
                outcome.finish = p;
                outcome.retired = p >= running;
            }
            if (car_of(key[p]) == other) {
                outcome.other = p;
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
        return slots * static_cast<int>(sizeof(Slot)) + cars * 32 * static_cast<int>(sizeof(uint32_t) + sizeof(uint16_t));
    }
    __host__ __device__ int bytes() const {
        return static_cast<int>(sizeof(Tables)) + races * static_cast<int>(sizeof(int)) + threads / 32 * warp_bytes();
    }
};

__global__ void race_kernel(uint64_t seed, uint64_t first_race, int races, int focus, int other, Layout layout,
                            const Plan* plans, DeviceTally* tallies, bool skip_first) {
    extern __shared__ uint32_t shared[];
    char* const memory = reinterpret_cast<char*>(shared);
    Tables& tables = *reinterpret_cast<Tables*>(memory);
    int* const first_finish = reinterpret_cast<int*>(memory + sizeof(Tables));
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

    char* const mine = memory + sizeof(Tables) + layout.races * sizeof(int) + t / 32 * layout.warp_bytes();
    Slot* const slots = reinterpret_cast<Slot*>(mine);
    uint32_t* const states = reinterpret_cast<uint32_t*>(slots + layout.slots);
    uint16_t* const records = reinterpret_cast<uint16_t*>(states + 32 * layout.cars);
    const Entries all = {lane, (warp_last - warp_first + 1) * layout.cars, layout.cars, block_race + warp_first, slots};
    set_up_races(seed, focus, all);

    const Plan my_plan = plans[plan];
    const Lane me = {focus, other, make_plan(my_plan, kNever), my_plan.stops[0].lap, slots + (race - warp_first), states + lane,
                     records + lane};
    const Outcome o = simulate(seed, block_race + race, me, tables, all);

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

}  // namespace

Result run_gpu_v4(const Query& q) {
    check(q);
    check_packed(q.race);
    constexpr long long kRacesPerLaunch = 1 << 15;
    constexpr int kMaxBytes = 48 << 10;
    const int max_threads = gpu::block_size(race_kernel, q.threads_per_block);
    // Every group of plans has the first one with it, because the others are compared with that.
    const int group = std::max(max_threads / 2, 32);

    const Race race = gpu::with_focus(q);
    CUDA_CHECK(cudaMemcpyToSymbol(g_race, &race, sizeof race));
    uint32_t start[kMaxCars];
    std::fill(std::begin(start), std::end(start), 0xffffffffu);
    for (int c = 0; c < q.race.num_cars; ++c) {
        const Car& car = q.race.cars[c];
        start[c] = static_cast<uint32_t>(car.out ? kOutTime + q.race.laps - q.race.lap : kTimeOrigin + car.gap_ms) << 7 |
                   static_cast<uint32_t>(c) << 2;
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
        g.layout = choose_layout(static_cast<int>(g.plans.size()), q.race.num_cars, max_threads, kMaxBytes);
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

}  // namespace f1
