// The question that every engine answers, and the list of engines.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "f1/race.h"

namespace f1 {

// How does the race of one car end under each of these plans? Race number r has the same luck under every plan (the
// same safety cars, retirements, lap times and rivals' intentions), so the plans are compared race by race.
struct Query {
    Race race;
    int focus = 0;  // the car that the plans are for
    int other = -1;  // a second car, to count its places in the same races as well; -1: none
    std::vector<Plan> plans;  // the first is the one that the others are compared with
    long long races = 1 << 16;  // per plan
    long long first_race = 0;  // to extend an earlier run
    uint64_t seed = 1;

    int threads_per_block = 256;  // GPU
    long long races_per_launch = 0;  // GPU; 0: the engine's choice
    int cpu_threads = 0;  // 0: OpenMP's default
};

// Throws std::invalid_argument when an engine could not answer. Every engine calls it first.
void check(const Query& query);

struct Tally {
    long long finish[kMaxCars] = {};  // races in which the car came in this position, from 0
    long long other_finish[kMaxCars] = {};  // the same for the second car of the query
    long long retired = 0;  // of those, races that it did not finish
    // Against the first plan, in the same race:
    long long wins_gained = 0;  // won with this plan only
    long long wins_lost = 0;  // won with the first plan only
    long long places = 0;  // positions gained
    long long places_squared = 0;
    // Sum over the races of a hash of every car's final time. Two engines with equal checksums simulated the same races.
    uint64_t checksum = 0;

    void add(const Tally& other);
};

struct Result {
    std::vector<Tally> plans;
    double elapsed_ms = 0.0;  // of the simulation alone: GPU time from events, CPU time from the wall clock
};

struct Engine {
    std::string name;
    std::string description;
    bool gpu;
    Result (*run)(const Query&);
};

const std::vector<Engine>& engines();  // the ones that this build has and this computer can run
const Engine* find_engine(const std::string& name);

Result run_cpu_ref(const Query& query);
Result run_cpu_omp(const Query& query);
#if defined(F1_HAS_AVX)
Result run_cpu_avx2(const Query& query);
Result run_cpu_avx512(const Query& query);

bool cpu_has_avx2();
bool cpu_has_avx512();
#endif
#if defined(F1_HAS_NEON)
Result run_cpu_neon(const Query& query);
#endif
#if defined(F1_HAS_WASM)
Result run_cpu_wasm(const Query& query);
Result run_gpu_web(const Query& query);

std::string gpu_web_name();  // empty: the browser has no GPU for us
#endif
#if defined(F1_HAS_CUDA)
Result run_gpu_v0(const Query& query);
Result run_gpu_v1(const Query& query);
Result run_gpu_v2(const Query& query);
Result run_gpu_v3(const Query& query);
Result run_gpu_v4(const Query& query);
Result run_gpu_v5(const Query& query);
Result run_gpu_v6(const Query& query);
Result run_gpu_warp(const Query& query);

bool gpu_available();  // one that this build has kernels for
std::string gpu_name();
#endif

// One race of cpu_ref lap by lap, for the tests and to make timing data whose true parameters are known. With focus -1
// all cars follow their own plans.
struct LapRecord {
    Phase phase;
    int time[kMaxCars];  // as in the rules: relative to the reference car, from kOutTime on for a retired car
    bool stopped[kMaxCars];  // came in at the end of the lap
    int compound[kMaxCars];  // the tyres the lap was driven on
};
std::vector<LapRecord> replay(const Query& query, int plan, long long race_index);

// How often each car comes in each position when all of them follow their own plans: [car][position from 0].
std::vector<std::vector<long long>> forecast(const Race& race, long long races, uint64_t seed);

// Where does a car come out after its next stop? One lap after the stop, when all that it has lost shows in the times. This
// counts the races in which it does stop on the lap of the plan. A safety car can bring the stop forward, and the car can
// retire.
struct Rejoin {
    int lap;  // of the stop
    std::vector<long long> place;   // races in which it comes out in this place, from 0
    std::vector<long long> behind;  // and in which this car is the next one ahead, by index
};
// For each of the plans, or an empty one for a plan without a stop.
std::vector<Rejoin> rejoin(const Race& race, int car, const std::vector<Plan>& plans, long long races = 2048,
                           uint64_t seed = 1);

}  // namespace f1
