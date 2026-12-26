// What cpu_avx2, cpu_avx512 and cpu_neon share and what must run on any CPU: the choice between them, the preparation of
// a query, and the threads. simd_race.h has the races.
#include <algorithm>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(_OPENMP)
#include <omp.h>
#endif

#include "../plan_order.h"
#include "f1/timer.h"
#include "simd_race.h"
#if defined(F1_HAS_WASM)
#include "../browser/workers.h"
#endif

namespace f1 {
namespace {

using namespace simd;

#if defined(_MSC_VER)
// The state that the operating system must save, and the features that /arch lets the compiler use.
bool cpu_has(unsigned long long os_state, int leaf1_ecx, int leaf7_ebx) {
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) {
        return false;
    }
    __cpuid(r, 1);
    leaf1_ecx |= 1 << 27;  // OSXSAVE: _xgetbv exists
    if ((r[2] & leaf1_ecx) != leaf1_ecx || (_xgetbv(0) & os_state) != os_state) {
        return false;
    }
    __cpuidex(r, 7, 0);
    return (r[1] & leaf7_ebx) == leaf7_ebx;
}
constexpr int kAvxFma = 1 << 28 | 1 << 12;
constexpr int kAvx2Bmi = 1 << 5 | 1 << 3 | 1 << 8;
#endif

int32_t pack_plan(const Plan& p) {
    return static_cast<int32_t>(
        static_cast<uint32_t>(p.stops[0].compound) << 30 | static_cast<uint32_t>(p.stops[1].compound) << 28 |
        static_cast<uint32_t>(p.stops[2].compound) << 26 | static_cast<uint32_t>(p.stops[1].lap) << 14 |
        static_cast<uint32_t>(p.stops[2].lap) << 7);
}

Result run(const Query& q, const Vectors& vectors) {
    check(q);
    check_packed(q.race);
    check_front_place(q.race);
    const Race& race = q.race;

    const std::size_t lanes = static_cast<std::size_t>(vectors.lanes);
    const PlanOrder order = order_plans(q, lanes);
    std::vector<int32_t> plans;
    std::vector<int32_t> first_stops;
    for (const Plan& p : order.plans) {
        plans.push_back(pack_plan(p));
        first_stops.push_back(p.stops[0].lap);
    }
    const std::size_t num_groups = 1 + order.group_stops.size();
    plans.resize(num_groups * lanes, plans.back());
    first_stops.resize(plans.size(), first_stops.back());

    Job job = {};
    job.race = &race;
    job.focus = q.focus;
    job.other = q.other;
    job.firm = race.firm | 1u << q.focus;
    job.seed = q.seed;
    job.num_plans = static_cast<int>(q.plans.size());
    job.num_groups = static_cast<int>(num_groups);
    job.plans = plans.data();
    job.first_stops = first_stops.data();
    job.group_stops = order.group_stops.data();
    job.start[0] = kNobody;
    for (int c = 0; c < race.num_cars; ++c) {
        const Car& car = race.cars[c];
        job.running += !car.out;
        job.start[1 + c] = (car.out ? kOutTime + race.laps - race.lap : kTimeOrigin + car.gap_ms) * kKeyUnit + c;
        job.record[c] = (race.lap - car.age + kFitBias) << 4 | car.compound << 2;
        job.hash_factor[c] = static_cast<int32_t>(0x9E3779B1u * static_cast<uint32_t>(2 * c + 1));
        for (int set = 0; set < 2 * kCompounds; ++set) {
            job.fresh_offset[8 * c + set] = race.tyre_offset_ms[set / 2] + car.used_ms[set / 2][set % 2];
        }
        for (int lap = race.lap; lap <= race.laps; ++lap) {
            for (int k = 0; k < 2; ++k) {
                job.early_compound[lap][k][c] = car.sc_compound[lap][k];
            }
        }
    }
    std::sort(job.start, job.start + 1 + race.num_cars);
    for (int i = 0; i < 256; ++i) {
        job.lap_noise[i] = (race.lap_noise_ms[i] - kPaceBias) * kKeyUnit;
        job.pass[i] = race.pass_ms[i] * kKeyUnit;
        job.pit_delay[i] = race.pit_delay_ms[i] * kKeyUnit;
    }
    for (int k = 0; k < kCompounds; ++k) {
        job.tyre_wear[k] = race.tyre_wear_ms[k];
    }

    Result result;
    result.plans.resize(q.plans.size());
    [[maybe_unused]] int threads = 1;
#if defined(_OPENMP)
    threads = q.cpu_threads > 0 ? q.cpu_threads : omp_get_max_threads();
#endif
    constexpr long long kChunk = 64;
    const long long chunks = (q.races + kChunk - 1) / kChunk;
    const WallTimer timer;
#pragma omp parallel num_threads(threads)
    {
        std::vector<Tally> mine(q.plans.size());
        std::vector<Checkpoint> starts(num_groups);
#pragma omp for schedule(dynamic)
        for (long long i = 0; i < chunks; ++i) {
            const long long first = i * kChunk;
            vectors.run_races(job, static_cast<uint64_t>(q.first_race + first), std::min(kChunk, q.races - first),
                              starts.data(), mine.data());
        }
#pragma omp critical
        for (std::size_t k = 0; k < mine.size(); ++k) {
            result.plans[order.of_query[k]].add(mine[k]);
        }
    }
    result.elapsed_ms = timer.elapsed_ms();
    return result;
}

}  // namespace

#if defined(F1_HAS_AVX)
bool cpu_has_avx2() {
#if defined(_MSC_VER)
    return cpu_has(0x6, kAvxFma, kAvx2Bmi);
#else
    return __builtin_cpu_supports("avx2");
#endif
}

bool cpu_has_avx512() {
#if defined(_MSC_VER)
    return cpu_has(0xE6, kAvxFma, kAvx2Bmi | 1 << 16 | 1 << 17 | 1 << 28 | 1 << 30 | static_cast<int>(1u << 31));
#else
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512cd") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
#endif
}

Result run_cpu_avx2(const Query& q) {
    return run(q, kAvx2);
}

Result run_cpu_avx512(const Query& q) {
    return run(q, kAvx512);
}
#endif

#if defined(F1_HAS_NEON)
Result run_cpu_neon(const Query& q) {
    return run(q, kNeon);
}
#endif

#if defined(F1_HAS_WASM)
Result run_cpu_wasm(const Query& q) {
    check(q);
    check_packed(q.race);
    check_front_place(q.race);
    return run_on_workers("cpu_wasm", q, [](const Query& part) { return run(part, kWasm); });
}
#endif

}  // namespace f1
