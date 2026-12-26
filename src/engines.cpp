#include "f1/engine.h"

#include <stdexcept>

namespace f1 {

void check(const Query& q) {
    const auto require = [](bool ok, const char* what) {
        if (!ok) {
            throw std::invalid_argument(std::string("query: ") + what);
        }
    };
    check(q.race);
    require(q.focus >= 0 && q.focus < q.race.num_cars && !q.race.cars[q.focus].out, "the car must be in the race");
    require(q.other >= -1 && q.other < q.race.num_cars, "unknown second car");
    require(!q.plans.empty(), "needs at least one plan");
    require(q.races > 0 && q.first_race >= 0, "needs at least one race, counted from 0");
    require(q.races_per_launch >= 0 && q.races_per_launch <= 1 << 24, "at most 2^24 races per launch");
    for (const Plan& plan : q.plans) {
        int previous = q.race.lap;
        for (const Stop& stop : plan.stops) {
            require(stop.compound >= 0 && stop.compound < kCompounds, "unknown compound");
            require(stop.lap == kNoStop || (stop.lap > previous && stop.lap < q.race.laps),
                    "stops must be in order, on laps that are still to come");
            previous = stop.lap;
        }
    }
}

void Tally::add(const Tally& other) {
    for (int p = 0; p < kMaxCars; ++p) {
        finish[p] += other.finish[p];
        other_finish[p] += other.other_finish[p];
    }
    retired += other.retired;
    wins_gained += other.wins_gained;
    wins_lost += other.wins_lost;
    places += other.places;
    places_squared += other.places_squared;
    checksum += other.checksum;
}

const std::vector<Engine>& engines() {
    static const std::vector<Engine> list = [] {
        std::vector<Engine> e = {
            {"cpu_ref", "the rules as written, one thread", false, run_cpu_ref},
            {"cpu_omp", "cpu_ref on every core", false, run_cpu_omp},
        };
#if defined(F1_HAS_AVX)
        if (cpu_has_avx2()) {
            e.push_back({"cpu_avx2", "every core, a vector runs one race under 8 plans", false, run_cpu_avx2});
        }
        if (cpu_has_avx512()) {
            e.push_back({"cpu_avx512", "the same under 16 plans", false, run_cpu_avx512});
        }
#endif
#if defined(F1_HAS_NEON)
        e.push_back({"cpu_neon", "every core, a vector runs one race under 8 plans", false, run_cpu_neon});
#endif
#if defined(F1_HAS_WASM)
        e.push_back({"cpu_wasm", "every core, a vector runs one race under 4 plans", false, run_cpu_wasm});
        if (!gpu_web_name().empty()) {
            e.push_back({"gpu_web", "the design of gpu_v6 for the GPU of any browser", true, run_gpu_web});
        }
#endif
#if defined(F1_HAS_CUDA)
        if (gpu_available()) {
            const Engine gpu[] = {
                {"gpu_v0", "cpu_ref line by line, one thread per race", true, run_gpu_v0},
                {"gpu_v1", "a car in 16 bytes, one pass per lap", true, run_gpu_v1},
                {"gpu_v2", "the running order in registers", true, run_gpu_v2},
                {"gpu_v3", "tables in shared memory", true, run_gpu_v3},
                {"gpu_warp", "a warp runs one race, its lanes the cars", true, run_gpu_warp},
                {"gpu_v4", "a warp runs one race, its lanes the plans", true, run_gpu_v4},
                {"gpu_v5", "less arithmetic per car", true, run_gpu_v5},
                {"gpu_v6", "the laps before a stop only once", true, run_gpu_v6},
            };
            e.insert(e.end(), std::begin(gpu), std::end(gpu));
        }
#endif
        return e;
    }();
    return list;
}

const Engine* find_engine(const std::string& name) {
    for (const Engine& e : engines()) {
        if (e.name == name) {
            return &e;
        }
    }
    return nullptr;
}

}  // namespace f1
