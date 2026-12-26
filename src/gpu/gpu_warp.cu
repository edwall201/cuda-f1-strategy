// The other way to put a race on a GPU, as a comparison: a warp runs one race, and each lane is one car.
//
// Lane p has the car in place p, all of its state is in registers, and no two races ever share a warp. But a lap has to
// be put together from what the lanes know: the queue is a prefix maximum over the places, a pass changes the queue for
// everybody behind it, and when the order changes the cars have to move to other lanes. And 32 lanes run one race under
// one plan, where v4 and v5 run it under 32 plans.
#include "packed.cuh"

namespace f1 {
namespace {

using namespace gpu;

__constant__ Constant<Race> g_race;
__constant__ Constant<Plan> g_plan;

constexpr int kBatch = 32 / kDrawsPerLap;  // laps whose random numbers one draw per lane is enough for

// The shared memory of a warp.
struct Board {
    uint32_t random[32][4];
    uint32_t key[32];
    uint32_t state[32];
    uint32_t plan[32];
    uint32_t tyres[32];
    Phases phases;
    unsigned char out_lap[32];  // by car
};

__device__ __forceinline__ uint32_t below(int lane) {
    return (1u << lane) - 1;
}
__device__ __forceinline__ int highest(uint32_t mask) {
    return 31 - __clz(mask);
}
__device__ __forceinline__ int from_lane(int value, int lane) {
    return __shfl_sync(0xffffffffu, value, lane);
}

// Puts every car into the lane of its place.
__device__ __forceinline__ void sort(Board& board, int lane, int n, PackedCar& car) {
    if (lane < n) {
        board.key[lane] = car.key;
    }
    __syncwarp();
    if (lane < n) {
        int place = 0;
        for (int i = 0; i < n; ++i) {
            place += board.key[i] < car.key;
        }
        __syncwarp(below(n));
        board.key[place] = car.key;
        board.state[place] = car.state;
        board.plan[place] = car.plan;
        board.tyres[place] = car.tyres;
        __syncwarp(below(n));
        car = {board.key[lane], board.state[lane], board.plan[lane], board.tyres[lane]};
    }
    __syncwarp();
}

struct Outcome {
    int finish;
    bool retired;
    uint32_t hash;
    int other;  // where the second car came, or -1
};

__device__ Outcome simulate(uint64_t seed, uint64_t race_index, int focus, int other, Board& board) {
    const int lane = threadIdx.x & 31;
    const int laps = g_race->laps;
    const int n = g_race->num_cars;

    PackedCar car = {~0u, 0, 0, 0};
    if (lane == 0) {
        board.phases = {};
    }
    __syncwarp();
    Phases phases = {};
    const Philox common = setup_draw(seed, race_index, kSetupRaceSlot / kSetupCarsPerDraw);
    if (lane == 0) {
        draw_phases(*g_race, common, phases);
    }
    if (lane < n) {
        const Philox bits = setup_draw(seed, race_index, lane / kSetupCarsPerDraw);
        const int i = 2 * (lane % kSetupCarsPerDraw);
        int out = 0;
        car = draw_car(*g_race, lane, bits.v[i], bits.v[i + 1], byte_of(common.v[1], 3), lane == focus ? &*g_plan : nullptr,
                       phases, out);
        board.out_lap[lane] = static_cast<unsigned char>(out);
        for (int k = 0; k < 3; ++k) {
            atomicOr(&board.phases.sc[k], phases.sc[k]);
            atomicOr(&board.phases.vsc[k], phases.vsc[k]);
        }
    }
    __syncwarp();
    phases = board.phases;
    sort(board, lane, n, car);
    int running = __popc(__ballot_sync(0xffffffffu, lane < n && time_of(car.key) < kOutTime));

    int green = 0;  // laps so far
    int in_batch = 0;
    int before = phases.at(g_race->lap);
    bool still_out = g_race->neutral_phase != kGreen;
    for (int lap = g_race->lap + 1; lap <= laps; ++lap) {
        if (in_batch == 0) {
            const Philox draw = lap_draw(seed, race_index, lap + lane / kDrawsPerLap, lane % kDrawsPerLap);
            for (int i = 0; i < 4; ++i) {
                board.random[lane][i] = draw.v[i];
            }
            __syncwarp();
        }
        const int phase = phases.at(lap);
        const bool is_green = phase == kGreen;
        still_out = still_out && phase == g_race->neutral_phase;
        const bool comes_out = phase == kSafetyCar && before != kSafetyCar;
        const bool cheap_stop = comes_out && lap <= laps - kMinStint;
        const int catch_up = phase == kSafetyCar && !comes_out ? g_race->sc_catch_ms : 0;
        const int gap = g_race->follow_gap_ms[phase];
        before = phase;

        // Every car alone.
        const int c = car_of(car.key);
        const int start = time_of(car.key);
        const bool racing = lane < running;
        uint32_t bytes = 0;
        int own = 0;
        bool stops = false;
        bool retires = false;
        if (racing) {
            bytes = reinterpret_cast<const uint16_t*>(board.random[in_batch * kDrawsPerLap])[c];
            own = g_race->lap_noise_ms[bytes & 255u] + (is_green ? lap_cost(car.state, green) : 0);
            retires = lap >= board.out_lap[c];
            stops = next_stop(car.state) <= lap;
            if (!is_green && !stops) {
                const int age = lap - 1 - fitted(car.tyres);
                const int window = !is_firm(*g_race, c) ? g_race->stop_window[phase]
                                   : still_out                 ? 0
                                                               : g_race->focus_window[phase];
                stops = (age >= kMinStint && next_stop(car.state) <= lap + window) ||
                        (cheap_stop && age >= sc_age(car.plan));
            }
            stops = stops && !retires;
        }
        const int alone = start + own - catch_up;
        const uint32_t queue = __ballot_sync(0xffffffffu, racing && !stops && !retires);

        // The queue. The end of it at a car is the latest of: that car alone, the car ahead alone + 1 gap, and so on. What
        // the wake costs a car depends on the end of the queue ahead of it, so this starts without the wake and repeats
        // until nothing changes; every time, at least one more car is right. The first pass from the front is right, too,
        // and changes the end of the queue for the cars behind it: so once more for them, until there is none.
        int last = phase == kSafetyCar ? from_lane(start, 0) - gap : -(1 << 24);
        int second = last;
        int last_own = 0;
        int last_car = 32;
        int arrival = 0;
        bool order_changed = false;
        for (uint32_t rest = queue; rest != 0;) {
            const bool in_rest = rest >> lane & 1u;
            const uint32_t ahead = rest & below(lane);
            const int rank = __popc(ahead);
            const int next = ahead != 0 ? highest(ahead) : lane;
            int end;
            int my_last;
            int loss = 0;
            for (bool settled = false; !settled;) {
                end = in_rest ? alone + loss - rank * gap : -(1 << 30);
#pragma unroll
                for (int d = 1; d < 32; d *= 2) {
                    const int other = __shfl_up_sync(0xffffffffu, end, d);
                    end = lane >= d ? max(end, other) : end;
                }
                end = max(end, last + gap) + rank * gap;
                const int end_ahead = from_lane(end, next);
                my_last = ahead != 0 ? end_ahead : last;
                const int guess = loss;
                const int closer = min(max(my_last + g_race->wake_ms - alone, 0), g_race->wake_ms);
                loss = in_rest && is_green ? closer * g_race->wake_cost >> 8 : 0;
                settled = __all_sync(0xffffffffu, loss == guess);
            }
            const int own_ahead = from_lane(own, next);
            const int my_last_own = ahead != 0 ? own_ahead : last_own;
            if (in_rest) {
                arrival = end;
            }
            const bool passes =
                in_rest && is_green && alone < my_last && my_last_own - own > g_race->pass_ms[bytes >> 8];
            const uint32_t passing = __ballot_sync(0xffffffffu, passes);
            if (passing == 0) {
                break;
            }
            order_changed = true;
            const int who = __ffs(passing) - 1;
            const int last_ahead = from_lane(my_last, next);
            const int my_second = max(alone, (ahead != 0 ? last_ahead : second) + gap);
            last_car = from_lane(ahead != 0 ? next : last_car, who);
            last_own = from_lane(my_last_own, who);
            last = from_lane(max(my_last, my_second + gap), who);
            second = from_lane(my_second, who);
            if (lane == who) {
                arrival = second;
            } else if (lane == last_car) {
                arrival = last;
            }
            rest &= ~(below(who) | 1u << who);
        }

        const uint32_t stopping = __ballot_sync(0xffffffffu, stops);
        const uint32_t retiring = __ballot_sync(0xffffffffu, retires);
        green += is_green;
        if (stopping != 0) {
            // Cover a stop by the car right behind.
            const int start_behind = __shfl_down_sync(0xffffffffu, start, 1);
            if (racing && !stops && lane < 31 && (stopping >> (lane + 1) & 1u) && !is_firm(*g_race, c) &&
                next_stop(car.state) != kNoStop && lap - fitted(car.tyres) >= kMinStint &&
                start_behind - start <= g_race->cover_gap_ms) {
                car.state = with_next_stop(car.state, max(lap + 1, next_stop(car.state) - g_race->cover_laps));
            }
            if (stops) {
                const int old = compound(car.tyres);
                int fresh = gpu::next_compound(car.plan);
                if (phase == kSafetyCar && lap < next_stop(car.state)) {
                    fresh = early_compound(*g_race, c, lap, old);
                }
                const int pace = own_pace(car.tyres);
                const int wear = g_race->tyre_wear_ms[fresh];
                const int offset = fresh_offset(*g_race, c, fresh, old, fitted(car.tyres));
                car.state = make_state(second_stop(car.plan), wear, pace + offset - wear * green);
                car.plan = after_stop(car.plan);
                car.tyres = make_tyres(pace, lap, fresh);
                arrival = start + own + g_race->pit_loss_ms[phase] + g_race->pit_delay_ms[bytes >> 8];
            }
        }
        if (racing) {
            car.key = make_key(retires ? kOutTime + laps - lap : arrival, c);
        }
        if (order_changed || (stopping | retiring) != 0) {
            sort(board, lane, n, car);
            running -= __popc(retiring);
        }
        in_batch = in_batch + 1 == kBatch ? 0 : in_batch + 1;
    }

    Outcome outcome;
    outcome.finish = __ffs(__ballot_sync(0xffffffffu, lane < n && car_of(car.key) == focus)) - 1;
    outcome.other = __ffs(__ballot_sync(0xffffffffu, lane < n && car_of(car.key) == other)) - 1;
    outcome.retired = outcome.finish >= running;
    outcome.hash = lane < n ? hash_time(car.key) : 0;
#pragma unroll
    for (int d = 16; d > 0; d /= 2) {
        outcome.hash += __shfl_down_sync(0xffffffffu, outcome.hash, d);
    }
    outcome.hash = finish_hash(outcome.hash, static_cast<uint32_t>(race_index));
    return outcome;
}

__global__ void race_kernel(uint64_t seed, long long first_race, int races, int focus, int other,
                            bool is_first_plan, unsigned char* first_finish, DeviceTally* tally) {
    extern __shared__ Board boards[];
    const int warp = threadIdx.x / 32;
    const int i = blockIdx.x * (blockDim.x / 32) + warp;
    if (i >= races) {
        return;
    }
    const Outcome o = simulate(seed, static_cast<uint64_t>(first_race + i), focus, other, boards[warp]);
    if (threadIdx.x % 32 == 0) {
        if (is_first_plan) {
            first_finish[i] = static_cast<unsigned char>(o.finish);
        }
        add_race(tally, o.finish, o.retired, o.hash, first_finish[i], o.other);
    }
}

}  // namespace

Result run_gpu_warp(const Query& q) {
    check(q);
    check_packed(q.race);
    constexpr long long kRacesPerLaunch = 1 << 17;
    const int threads = gpu::block_size(race_kernel, q.threads_per_block);
    const int warps = threads / 32;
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
            race_kernel<<<(races + warps - 1) / warps, threads, warps * sizeof(Board)>>>(
                q.seed, first_race, races, q.focus, q.other, k == 0, first_finish.data(), tallies.data() + k);
            CUDA_CHECK(cudaGetLastError());
        }
    });
    const double elapsed_ms = timer.stop();
    return gpu::to_result(tallies, elapsed_ms);
}

}  // namespace f1
