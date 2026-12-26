// v0: cpu_ref, line by line. One thread simulates one race under one plan, every car is a struct, and each finishing
// position goes straight into the global tallies.
#include "gpu_common.cuh"

namespace f1 {
namespace {

using gpu::Constant;
using gpu::DeviceTally;

__constant__ Constant<Race> g_race;
__constant__ Constant<Plan> g_plan;

constexpr int kNobody = -(1 << 24);
constexpr int kNever = 127;

struct CarState {
    int time;
    int out_lap;
    int pace;
    int compound;
    int tyre;
    int wear;
    int age;
    int cover_laps;
    int sc_age;
    const int* window;
    bool firm;
    Plan plan;
};

__device__ int byte_of(uint32_t word, int index) {
    return static_cast<int>(word >> (8 * index) & 255u);
}

__device__ int lap_drawn_from(uint32_t word, int span, int first) {
    return span == 0 ? kNever : first + static_cast<int>((word & 0xffffu) * static_cast<uint32_t>(span) >> 16);
}

__device__ void neutralize(int* phase, int kind, int first, int count) {
    for (int lap = first; lap < first + count && lap <= g_race->laps; ++lap) {
        phase[lap] = max(phase[lap], kind);
    }
}

__device__ void set_up(uint64_t seed, uint64_t race_index, int focus, CarState* cars, int* phase) {
    for (int lap = 0; lap <= g_race->laps; ++lap) {
        phase[lap] = kGreen;
    }
    phase[g_race->lap] = g_race->neutral_laps > 0 ? g_race->neutral_phase : kGreen;

    const Philox common = setup_draw(seed, race_index, kSetupRaceSlot / kSetupCarsPerDraw);
    for (int c = 0; c < g_race->num_cars; ++c) {
        const Philox bits = setup_draw(seed, race_index, c / kSetupCarsPerDraw);
        const uint32_t word0 = bits.v[2 * (c % kSetupCarsPerDraw)];
        const uint32_t word1 = bits.v[2 * (c % kSetupCarsPerDraw) + 1];
        const Car& car = g_race->cars[c];
        CarState& s = cars[c];

        s.time = kTimeOrigin + car.gap_ms;
        s.pace = car.pace_ms + (g_race->normal[byte_of(word1, 0)] * car.pace_sd_ms >> 10);
        s.compound = car.compound;
        s.wear = g_race->tyre_wear_ms[car.compound];
        s.tyre = g_race->tyre_offset_ms[car.compound] + s.wear * car.age;
        s.age = car.age;
        s.out_lap = car.out ? g_race->lap : lap_drawn_from(word0, car.retire_span, g_race->lap + 1);

        if (!car.out && s.out_lap <= g_race->laps) {
            const int cause = byte_of(word0, 2);
            if (cause < g_race->sc_per_retirement) {
                neutralize(phase, kSafetyCar, s.out_lap, g_race->sc_laps[byte_of(word0, 3)]);
            } else if (cause < g_race->sc_per_retirement + g_race->vsc_per_retirement) {
                neutralize(phase, kVsc, s.out_lap, g_race->vsc_laps[byte_of(word0, 3)]);
            }
        }

        int stops = 0;
        while (byte_of(common.v[1], 3) >= car.plan_end[stops]) {
            ++stops;
        }
        s.plan = c == focus ? *g_plan : car.plans[stops];
        s.firm = g_race->firm >> c & 1u;
        if (s.firm) {
            s.cover_laps = 0;
            s.sc_age = kNever;
            s.window = g_race->focus_window;
        } else {
            s.cover_laps = g_race->cover_laps;
            s.sc_age = g_race->sc_age[byte_of(word1, 3)];
            s.window = g_race->stop_window;
            for (int k = 0; k < kMaxStops && s.plan.stops[k].lap != kNoStop; ++k) {
                int& lap = s.plan.stops[k].lap;
                lap += g_race->plan_shift[byte_of(word1, 1 + k)];
                if (k == 0) {
                    lap = max(min(lap, g_race->laps - 1), g_race->lap + 1);
                } else {
                    lap = max(lap, s.plan.stops[k - 1].lap + kMinStint);
                    if (lap > g_race->laps - kMinStint) {
                        for (int later = k; later < kMaxStops; ++later) {
                            s.plan.stops[later].lap = kNoStop;
                        }
                        break;
                    }
                }
            }
        }
    }

    neutralize(phase, kSafetyCar, lap_drawn_from(common.v[0], g_race->sc_span, g_race->lap + 1),
               g_race->sc_laps[byte_of(common.v[0], 2)]);
    neutralize(phase, kVsc, lap_drawn_from(common.v[1], g_race->vsc_span, g_race->lap + 1),
               g_race->vsc_laps[byte_of(common.v[1], 2)]);
    if (g_race->neutral_phase != kGreen) {
        neutralize(phase, g_race->neutral_phase, g_race->lap + 1, g_race->neutral_left[byte_of(common.v[0], 3)]);
    }
}

// First to last; equal times in order of index.
__device__ void sort_by_time(int* order, const CarState* cars, int n) {
    for (int i = 1; i < n; ++i) {
        const int c = order[i];
        int j = i;
        while (j > 0 && (cars[order[j - 1]].time > cars[c].time ||
                         (cars[order[j - 1]].time == cars[c].time && order[j - 1] > c))) {
            order[j] = order[j - 1];
            --j;
        }
        order[j] = c;
    }
}

struct Outcome {
    int finish;
    bool retired;
    uint32_t hash;
    int other;  // where the second car came, or -1
};

__device__ int place_of(int car, const int* order) {
    int place = 0;
    while (order[place] != car) {
        ++place;
    }
    return place;
}

__device__ Outcome simulate(uint64_t seed, uint64_t race_index, int focus, int other) {
    const int n = g_race->num_cars;
    CarState cars[kMaxCars];
    int phases[kMaxLaps + 1];
    set_up(seed, race_index, focus, cars, phases);

    int order[kMaxCars];
    for (int c = 0; c < n; ++c) {
        order[c] = c;
        if (g_race->cars[c].out) {
            cars[c].time = kOutTime + g_race->laps - g_race->lap;
        }
    }
    sort_by_time(order, cars, n);

    bool still_out = g_race->neutral_phase != kGreen;
    for (int lap = g_race->lap + 1; lap <= g_race->laps; ++lap) {
        const int phase = phases[lap];
        still_out = still_out && phase == g_race->neutral_phase;
        const bool comes_out = phase == kSafetyCar && phases[lap - 1] != kSafetyCar;
        const bool closing_up = phase == kSafetyCar && !comes_out;
        const bool cheap_stop = comes_out && lap <= g_race->laps - kMinStint;
        Philox draws[kDrawsPerLap];
        for (int d = 0; d < kDrawsPerLap; ++d) {
            draws[d] = lap_draw(seed, race_index, lap, d);
        }
        const auto random_byte = [&](int c, int which) {
            const int i = 2 * (c % kCarsPerDraw) + which;
            return byte_of(draws[c / kCarsPerDraw].v[i / 4], i % 4);
        };

        int alone[kMaxCars];
        bool stops[kMaxCars];
        for (int c = 0; c < n; ++c) {
            const CarState& s = cars[c];
            stops[c] = false;
            if (lap >= s.out_lap) {
                alone[c] = kOutTime + g_race->laps - max(s.out_lap, g_race->lap);
                continue;
            }
            const int window = s.age < kMinStint || (s.firm && still_out) ? 0 : s.window[phase];
            stops[c] = s.plan.stops[0].lap <= lap + window || (cheap_stop && s.age >= s.sc_age);
            alone[c] = s.time + g_race->lap_noise_ms[random_byte(c, 0)];
            if (phase == kGreen) {
                alone[c] += s.pace + s.tyre;
            }
            if (stops[c]) {
                alone[c] += g_race->pit_loss_ms[phase] + g_race->pit_delay_ms[random_byte(c, 1)];
            } else if (closing_up) {
                alone[c] -= g_race->sc_catch_ms;
            }
        }

        const int gap = g_race->follow_gap_ms[phase];
        const int front = cars[order[0]].time;
        int last = phase == kSafetyCar ? front - gap : kNobody;
        int second = last;
        int last_car = -1;
        int arrival[kMaxCars];
        for (int p = 0; p < n; ++p) {
            const int c = order[p];
            if (lap >= cars[c].out_lap || stops[c]) {
                arrival[c] = alone[c];
                continue;
            }
            if (phase == kGreen && alone[c] < last &&
                (alone[last_car] - cars[last_car].time) - (alone[c] - cars[c].time) > g_race->pass_ms[random_byte(c, 1)]) {
                second = arrival[c] = max(alone[c], second + gap);
                last = arrival[last_car] = max(last, second + gap);
            } else {
                const int closer = phase != kGreen ? 0 : min(max(last + g_race->wake_ms - alone[c], 0), g_race->wake_ms);
                second = last;
                last = arrival[c] = max(alone[c] + closer * g_race->wake_cost / 256, last + gap);
                last_car = c;
            }
        }

        for (int c = 0; c < n; ++c) {
            CarState& s = cars[c];
            if (stops[c]) {
                const int old = s.compound;
                if (phase == kSafetyCar && lap < s.plan.stops[0].lap) {
                    const int8_t(&best)[2] = g_race->cars[c].sc_compound[lap];
                    s.compound = best[0] != old ? best[0] : best[1];
                } else {
                    s.compound = s.plan.stops[0].compound;
                }
                const bool best_is_gone = s.compound == old && lap - 1 - s.age > g_race->lap;
                s.age = 0;
                s.wear = g_race->tyre_wear_ms[s.compound];
                s.tyre = g_race->tyre_offset_ms[s.compound] + g_race->cars[c].used_ms[s.compound][best_is_gone];
                for (int k = 0; k + 1 < kMaxStops; ++k) {
                    s.plan.stops[k] = s.plan.stops[k + 1];
                }
                s.plan.stops[kMaxStops - 1].lap = kNoStop;
            } else {
                ++s.age;
                s.tyre += phase == kGreen ? s.wear : 0;
            }
        }
        for (int p = 0; p + 1 < n; ++p) {
            CarState& s = cars[order[p]];
            const int behind = order[p + 1];
            if (stops[behind] && !stops[order[p]] && s.age >= kMinStint && s.plan.stops[0].lap != kNoStop &&
                cars[behind].time - s.time <= g_race->cover_gap_ms) {
                s.plan.stops[0].lap = max(lap + 1, s.plan.stops[0].lap - s.cover_laps);
            }
        }

        for (int c = 0; c < n; ++c) {
            cars[c].time = arrival[c];
        }
        sort_by_time(order, cars, n);
    }

    Outcome outcome = {place_of(focus, order), cars[focus].time >= kOutTime, 0, other < 0 ? -1 : place_of(other, order)};
    uint32_t h = 0;
    for (int c = 0; c < n; ++c) {
        h += static_cast<uint32_t>(cars[c].time) * (0x9E3779B1u * static_cast<uint32_t>(2 * c + 1));
    }
    h ^= static_cast<uint32_t>(race_index) * 0x85EBCA77u;
    h = (h ^ h >> 16) * 0x7FEB352Du;
    h = (h ^ h >> 15) * 0x846CA68Bu;
    outcome.hash = h ^ h >> 16;
    return outcome;
}

// first_finish: where the car came with the first plan, by race.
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
    const int first = first_finish[i];
    const int places = first - o.finish;
    atomicAdd(&tally->finish[o.finish], 1ull);
    if (o.other >= 0) {
        atomicAdd(&tally->other_finish[o.other], 1ull);
    }
    atomicAdd(&tally->retired, static_cast<unsigned long long>(o.retired));
    atomicAdd(&tally->wins_gained, static_cast<unsigned long long>(o.finish == 0 && first != 0));
    atomicAdd(&tally->wins_lost, static_cast<unsigned long long>(o.finish != 0 && first == 0));
    atomicAdd(&tally->places, static_cast<unsigned long long>(static_cast<long long>(places)));
    atomicAdd(&tally->places_squared, static_cast<unsigned long long>(places * places));
    atomicAdd(&tally->checksum, static_cast<unsigned long long>(o.hash));
}

}  // namespace

Result run_gpu_v0(const Query& q) {
    check(q);
    constexpr long long kRacesPerLaunch = 1 << 17;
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
