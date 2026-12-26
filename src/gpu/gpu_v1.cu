// v1: a car in 16 bytes instead of 72, and one pass per lap over the cars in running order.
//
// The pass writes the keys of the next lap as it goes. The last car of the queue is still open, because the next one may
// pass it; every step closes one car, so the keys come out in order, except for the cars that stop.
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

__device__ Outcome simulate(uint64_t seed, uint64_t race_index, int focus, int other) {
    const int laps = g_race->laps;
    const int n = g_race->num_cars;
    uint32_t key[kMaxCars];  // in running order
    uint32_t state[kMaxCars];  // by car, like the rest
    uint32_t plan[kMaxCars];
    uint32_t tyres[kMaxCars];
    unsigned char out_lap[kMaxCars];

    Phases phases = {};
    const Philox common = setup_draw(seed, race_index, kSetupRaceSlot / kSetupCarsPerDraw);
    int running = 0;
    int next_out = kNever;
    for (int c = 0; c < n; ++c) {
        const Philox bits = setup_draw(seed, race_index, c / kSetupCarsPerDraw);
        const int i = 2 * (c % kSetupCarsPerDraw);
        int out = 0;
        const PackedCar car = draw_car(*g_race, c, bits.v[i], bits.v[i + 1], byte_of(common.v[1], 3),
                                       c == focus ? &*g_plan : nullptr, phases, out);
        key[c] = car.key;
        state[c] = car.state;
        plan[c] = car.plan;
        tyres[c] = car.tyres;
        out_lap[c] = static_cast<unsigned char>(out);
        if (!g_race->cars[c].out) {
            ++running;
            next_out = min(next_out, out);
        }
    }
    draw_phases(*g_race, common, phases);
    const auto sort = [&]() {
        for (int i = 1; i < n; ++i) {
            const uint32_t k = key[i];
            int j = i;
            while (j > 0 && key[j - 1] > k) {
                key[j] = key[j - 1];
                --j;
            }
            key[j] = k;
        }
    };
    sort();

    int green = 0;  // laps so far
    int before = phases.at(g_race->lap);
    bool still_out = g_race->neutral_phase != kGreen;
    for (int lap = g_race->lap + 1; lap <= laps; ++lap) {
        const int phase = phases.at(lap);
        still_out = still_out && phase == g_race->neutral_phase;
        const bool comes_out = phase == kSafetyCar && before != kSafetyCar;
        const bool cheap_stop = comes_out && lap <= laps - kMinStint;
        const int catch_up = phase == kSafetyCar && !comes_out ? g_race->sc_catch_ms : 0;
        const int window = g_race->stop_window[phase];
        const int focus_window = still_out ? 0 : g_race->focus_window[phase];
        const int gap = g_race->follow_gap_ms[phase];
        const int wake_cost = phase == kGreen ? g_race->wake_cost : 0;
        const int green_after = green + (phase == kGreen);
        before = phase;

        uint32_t bits[4 * kDrawsPerLap];
        for (int d = 0; d < kDrawsPerLap; ++d) {
            const Philox draw = lap_draw(seed, race_index, lap, d);
            for (int i = 0; i < 4; ++i) {
                bits[4 * d + i] = draw.v[i];
            }
        }

        int last = phase == kSafetyCar ? time_of(key[0]) - gap : -(1 << 24);
        int second = last;
        int last_own = 0;
        uint32_t open = 0;  // the key of the last car of the queue
        int closed = 0;  // keys written
        bool ahead_stops = true;  // the car ahead in the order of the last lap
        uint32_t ahead = 0;
        int left = running;
        for (int p = 0; p < running; ++p) {
            const uint32_t k = key[p];
            const int c = car_of(k);
            const uint32_t s = state[c];
            const uint32_t bytes = bits[c >> 1] >> (16 * (c & 1));
            const int own = g_race->lap_noise_ms[bytes & 255u] + (phase == kGreen ? lap_cost(s, green) : 0);
            int alone = time_of(k) + own;

            bool stops = next_stop(s) <= lap;
            if (phase != kGreen && !stops) {
                const int age = lap - 1 - fitted(tyres[c]);
                stops = (age >= kMinStint && next_stop(s) <= lap + (is_firm(*g_race, c) ? focus_window : window)) ||
                        (cheap_stop && age >= sc_age(plan[c]));
            }
            const bool retires = lap == next_out && lap >= out_lap[c];
            if (retires || stops) {
                if (retires) {
                    --left;
                    alone = kOutTime + laps - lap;
                } else {
                    alone += g_race->pit_loss_ms[phase] + g_race->pit_delay_ms[bytes >> 8 & 255u];
                    const int old = compound(tyres[c]);
                    int fresh = gpu::next_compound(plan[c]);
                    if (phase == kSafetyCar && lap < next_stop(s)) {
                        fresh = early_compound(*g_race, c, lap, old);
                    }
                    const int pace = own_pace(tyres[c]);
                    const int wear = g_race->tyre_wear_ms[fresh];
                    const int offset = fresh_offset(*g_race, c, fresh, old, fitted(tyres[c]));
                    state[c] = make_state(second_stop(plan[c]), wear, pace + offset - wear * green_after);
                    plan[c] = after_stop(plan[c]);
                    tyres[c] = make_tyres(pace, lap, fresh);
                    // The car ahead covers the stop.
                    const int a = car_of(ahead);
                    if (!ahead_stops && !is_firm(*g_race, a) && next_stop(state[a]) != kNoStop &&
                        lap - fitted(tyres[a]) >= kMinStint && time_of(k) - time_of(ahead) <= g_race->cover_gap_ms) {
                        state[a] = with_next_stop(state[a], max(lap + 1, next_stop(state[a]) - g_race->cover_laps));
                    }
                }
                key[closed++] = make_key(alone, c);
            } else {
                alone -= catch_up;
                if (phase == kGreen && alone < last && last_own - own > g_race->pass_ms[bytes >> 8 & 255u]) {
                    second = max(alone, second + gap);
                    key[closed++] = make_key(second, c);
                    last = max(last, second + gap);
                    open = make_key(last, car_of(open));
                } else {
                    if (open != 0) {
                        key[closed++] = open;
                    }
                    const int closer = max(last + g_race->wake_ms - alone, 0);  // than wake_ms
                    second = last;
                    last = max(alone + (closer * wake_cost >> 8), last + gap);
                    last_own = own;
                    open = make_key(last, c);
                }
            }
            ahead = k;
            ahead_stops = stops;
        }
        if (open != 0) {
            key[closed] = open;
        }
        green = green_after;

        sort();
        if (lap == next_out) {
            running = left;
            next_out = kNever;
            for (int p = 0; p < running; ++p) {
                next_out = min(next_out, static_cast<int>(out_lap[car_of(key[p])]));
            }
        }
    }

    Outcome outcome = {0, false, 0, -1};
    for (int p = 0; p < n; ++p) {
        outcome.hash += hash_time(key[p]);
        if (car_of(key[p]) == focus) {
            outcome.finish = p;
            outcome.retired = p >= running;
        }
        if (car_of(key[p]) == other) {
            outcome.other = p;
        }
    }
    outcome.hash = finish_hash(outcome.hash, static_cast<uint32_t>(race_index));
    return outcome;
}

__global__ void race_kernel(uint64_t seed, long long first_race, int races, int focus, int other,
                            bool is_first_plan, unsigned char* first_finish, DeviceTally* tally) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= races) {
        return;
    }
    const Outcome o = simulate(seed, static_cast<uint64_t>(first_race + i), focus, other);
    if (is_first_plan) {
        first_finish[i] = static_cast<unsigned char>(o.finish);
    }
    add_race(tally, o.finish, o.retired, o.hash, first_finish[i], o.other);
}

}  // namespace

Result run_gpu_v1(const Query& q) {
    check(q);
    check_packed(q.race);
    constexpr long long kRacesPerLaunch = 1 << 18;
    const int threads = gpu::block_size(race_kernel, q.threads_per_block);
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
            race_kernel<<<(races + threads - 1) / threads, threads>>>(
                q.seed, first_race, races, q.focus, q.other, k == 0, first_finish.data(), tallies.data() + k);
            CUDA_CHECK(cudaGetLastError());
        }
    });
    const double elapsed_ms = timer.stop();
    return gpu::to_result(tallies, elapsed_ms);
}

}  // namespace f1
