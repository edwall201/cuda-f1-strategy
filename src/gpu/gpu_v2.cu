// v2: the running order in registers.
//
// An array can only be in registers if every index into it is known when the kernel is compiled. In the pass over the
// field it is: when car p has been looked at, p cars have found their place and one is open, so what step p writes always
// goes to place p - 1. Everything else is found by car number, and what every lap needs of it is in shared memory.
//
// v3: the same with the tables of lap times, passes and pit stops in shared memory instead of constant memory.
#include "packed.cuh"

namespace f1 {
namespace {

using namespace gpu;

__constant__ Constant<Race> g_race;
__constant__ Constant<Plan> g_plan;

struct Outcome {
    int finish;
    bool retired;
    uint32_t hash;
    int other;  // where the second car came, or -1
};

constexpr int kBitWords = 4 * kDrawsPerLap;
constexpr int kSharedWords = kMaxCars + kBitWords;  // per thread

struct Tables {
    int16_t lap_noise_ms[256];
    int16_t pass_ms[256];
    int16_t pit_delay_ms[256];
};

// Constant memory gives a warp one address per cycle, so 32 lanes that look up 32 random entries wait for each other.
struct ConstantTables {
    __device__ int lap_noise_ms(uint32_t i) const { return g_race->lap_noise_ms[i]; }
    __device__ int pass_ms(uint32_t i) const { return g_race->pass_ms[i]; }
    __device__ int pit_delay_ms(uint32_t i) const { return g_race->pit_delay_ms[i]; }
};

struct SharedTables {
    const Tables* t;
    __device__ int lap_noise_ms(uint32_t i) const { return t->lap_noise_ms[i]; }
    __device__ int pass_ms(uint32_t i) const { return t->pass_ms[i]; }
    __device__ int pit_delay_ms(uint32_t i) const { return t->pit_delay_ms[i]; }
};

template <typename Lookup>
__device__ Outcome simulate(uint64_t seed, uint64_t race_index, int focus, int other, uint32_t* shared, int threads,
                            const Lookup& tables) {
    const auto state = [&](int c) -> uint32_t& { return shared[c * threads]; };
    const auto bits = [&](int i) -> uint32_t& { return shared[(kMaxCars + i) * threads]; };
    const int laps = g_race->laps;
    const int n = g_race->num_cars;
    uint32_t key[kMaxCars];  // in running order; the places after the last car hold keys above all others
    uint32_t plan[kMaxCars];  // by car, like the rest
    uint32_t tyres[kMaxCars];
    unsigned char out_lap[kMaxCars];

    Phases phases = {};
    const Philox common = setup_draw(seed, race_index, kSetupRaceSlot / kSetupCarsPerDraw);
    int running = 0;
    int next_out = kNever;
    {
        uint32_t unsorted[kMaxCars];
        for (int c = 0; c < n; ++c) {
            const Philox draw = setup_draw(seed, race_index, c / kSetupCarsPerDraw);
            const int i = 2 * (c % kSetupCarsPerDraw);
            int out = 0;
            const PackedCar car = draw_car(*g_race, c, draw.v[i], draw.v[i + 1], byte_of(common.v[1], 3),
                                           c == focus ? &*g_plan : nullptr, phases, out);
            state(c) = car.state;
            plan[c] = car.plan;
            tyres[c] = car.tyres;
            out_lap[c] = static_cast<unsigned char>(out);
            if (!g_race->cars[c].out) {
                ++running;
                next_out = min(next_out, out);
            }
            int j = c;
            for (; j > 0 && unsorted[j - 1] > car.key; --j) {
                unsorted[j] = unsorted[j - 1];
            }
            unsorted[j] = car.key;
        }
#pragma unroll
        for (int p = 0; p < kMaxCars; ++p) {
            key[p] = p < n ? unsorted[p] : 0xffffffffu;
        }
    }
    draw_phases(*g_race, common, phases);

    int green = 0;  // laps so far
    int before = phases.at(g_race->lap);
    bool still_out = g_race->neutral_phase != kGreen;
    for (int lap = g_race->lap + 1; lap <= laps; ++lap) {
        const int phase = phases.at(lap);
        const int gap = g_race->follow_gap_ms[phase];
        const int wake_cost = phase == kGreen ? g_race->wake_cost : 0;
        still_out = still_out && phase == g_race->neutral_phase;
        const bool comes_out = phase == kSafetyCar && before != kSafetyCar;
        const int catch_up = phase == kSafetyCar && !comes_out ? g_race->sc_catch_ms : 0;
        before = phase;
        for (int d = 0; d < kDrawsPerLap; ++d) {
            const Philox draw = lap_draw(seed, race_index, lap, d);
            for (int i = 0; i < 4; ++i) {
                bits(4 * d + i) = draw.v[i];
            }
        }

        // Cars that do something this lap that was not in their plan. It becomes their plan.
        uint32_t early = 0;
        uint32_t retires = 0;
        if (phase != kGreen) {
            const bool cheap_stop = comes_out && lap <= laps - kMinStint;
            for (int c = 0; c < n; ++c) {
                const int next = next_stop(state(c));
                const int age = lap - 1 - fitted(tyres[c]);
                const int window = !is_firm(*g_race, c) ? g_race->stop_window[phase]
                                   : still_out                 ? 0
                                                               : g_race->focus_window[phase];
                if (next > lap && ((age >= kMinStint && next <= lap + window) || (cheap_stop && age >= sc_age(plan[c])))) {
                    early |= 1u << c;
                    state(c) = with_next_stop(state(c), lap);
                }
            }
        }
        if (lap == next_out) {
            next_out = kNever;
            for (int c = 0; c < n; ++c) {
                if (out_lap[c] == lap && !g_race->cars[c].out) {
                    retires |= 1u << c;
                    state(c) = with_next_stop(state(c), lap);
                } else if (out_lap[c] > lap) {
                    next_out = min(next_out, static_cast<int>(out_lap[c]));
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
                const uint32_t bytes = bits(c >> 1) >> (16 * (c & 1));
                const int own = tables.lap_noise_ms(bytes & 255u) + (phase == kGreen ? lap_cost(s, green) : 0);
                int alone = time_of(k) + own;
                if (next_stop(s) <= lap) {
                    stops |= 1u << c;
                    if (retires >> c & 1u) {
                        alone = kOutTime + laps - lap;
                    } else {
                        alone += g_race->pit_loss_ms[phase] + tables.pit_delay_ms(bytes >> 8 & 255u);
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
                    if (phase == kGreen && alone < last && last_own - own > tables.pass_ms(bytes >> 8 & 255u)) {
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
                if (!is_firm(*g_race, c) && next_stop(s) != kNoStop && lap - fitted(tyres[c]) >= kMinStint) {
                    state(c) = with_next_stop(s, max(lap + 1, next_stop(s) - g_race->cover_laps));
                }
            }
            running -= __popc(retires);
            for (uint32_t cars = stops & ~retires; cars != 0; cars &= cars - 1) {
                const int c = __ffs(cars) - 1;
                const int old = compound(tyres[c]);
                int fresh = gpu::next_compound(plan[c]);
                if (phase == kSafetyCar && (early >> c & 1u)) {
                    fresh = early_compound(*g_race, c, lap, old);
                }
                const int pace = own_pace(tyres[c]);
                const int wear = g_race->tyre_wear_ms[fresh];
                const int offset = fresh_offset(*g_race, c, fresh, old, fitted(tyres[c]));
                state(c) = make_state(second_stop(plan[c]), wear, pace + offset - wear * green);
                plan[c] = after_stop(plan[c]);
                tyres[c] = make_tyres(pace, lap, fresh);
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

template <bool kSharedTables>
__global__ void race_kernel(uint64_t seed, long long first_race, int races, int focus, int other,
                            bool is_first_plan, unsigned char* first_finish, DeviceTally* tally) {
    extern __shared__ uint32_t shared[];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t race_index = static_cast<uint64_t>(first_race + i);
    uint32_t* const own = shared + threadIdx.x;
    Outcome o;
    if constexpr (kSharedTables) {
        Tables& tables = *reinterpret_cast<Tables*>(shared + kSharedWords * blockDim.x);
        for (int k = threadIdx.x; k < 256; k += blockDim.x) {
            tables.lap_noise_ms[k] = g_race->lap_noise_ms[k];
            tables.pass_ms[k] = g_race->pass_ms[k];
            tables.pit_delay_ms[k] = g_race->pit_delay_ms[k];
        }
        __syncthreads();
        if (i >= races) {
            return;
        }
        o = simulate(seed, race_index, focus, other, own, blockDim.x, SharedTables{&tables});
    } else {
        if (i >= races) {
            return;
        }
        o = simulate(seed, race_index, focus, other, own, blockDim.x, ConstantTables{});
    }
    if (is_first_plan) {
        first_finish[i] = static_cast<unsigned char>(o.finish);
    }
    add_race(tally, o.finish, o.retired, o.hash, first_finish[i], o.other);
}

template <bool kSharedTables>
Result run(const Query& q) {
    check(q);
    check_packed(q.race);
    constexpr long long kRacesPerLaunch = 1 << 19;
    constexpr int kBytes = kSharedWords * sizeof(uint32_t);
    constexpr int kTableBytes = kSharedTables ? sizeof(Tables) : 0;
    const auto kernel = race_kernel<kSharedTables>;
    const int threads =
        std::min(gpu::block_size(kernel, q.threads_per_block), ((48 << 10) - kTableBytes) / kBytes / 32 * 32);
    const Race race = gpu::with_focus(q);
    CUDA_CHECK(cudaMemcpyToSymbol(g_race, &race, sizeof race));
    gpu::DeviceArray<unsigned char> first_finish(
        static_cast<std::size_t>(std::min(q.races, q.races_per_launch > 0 ? q.races_per_launch : kRacesPerLaunch)));
    gpu::DeviceArray<DeviceTally> tallies(q.plans.size());

    gpu::EventTimer timer;
    timer.start();
    gpu::in_launches(q, kRacesPerLaunch, [&](long long first_race, int races) {
        for (std::size_t k = 0; k < q.plans.size(); ++k) {
            CUDA_CHECK(cudaMemcpyToSymbol(g_plan, &q.plans[k], sizeof(Plan)));
            kernel<<<(races + threads - 1) / threads, threads, static_cast<std::size_t>(threads * kBytes + kTableBytes)>>>(
                q.seed, first_race, races, q.focus, q.other, k == 0, first_finish.data(), tallies.data() + k);
            CUDA_CHECK(cudaGetLastError());
        }
    });
    const double elapsed_ms = timer.stop();
    return gpu::to_result(tallies, elapsed_ms);
}

}  // namespace

Result run_gpu_v2(const Query& q) {
    return run<false>(q);
}

Result run_gpu_v3(const Query& q) {
    return run<true>(q);
}

}  // namespace f1
