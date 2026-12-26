// gpu_web: the design of gpu_v6 for any GPU that a browser can use. The kernels are written in WGSL, in web/gpu.js. This file
// puts the question into words for them and adds up what they count.
//
// Until the browser has compiled them, the helpers of cpu_wasm run the races. Every engine simulates the same ones, so nobody
// can tell, except by the time.
#include <emscripten.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../packing.h"
#include "../plan_order.h"
#include "f1/engine.h"
#include "f1/timer.h"

namespace f1 {
namespace {

// As in web/gpu.js:
constexpr std::size_t kLanes = 16;  // the plans of a group
constexpr std::size_t kCounts = 2 * kMaxCars + 7;  // words for each plan
constexpr int kLeast = kMaxCars - 1;  // added to the places that a race gains or loses, so that no count is negative
constexpr long long kMostRaces = 1 << 22;  // the squares of the places that they gain fit into 32 bits
struct Numbers {
    uint32_t seed[2];
    uint32_t first_race[2];  // web/gpu.js changes this and `races`, because the kernels run a batch of them at a time
    int32_t laps, lap, cars, laps_to_go;
    uint32_t firm;
    int32_t wake_ms, wake_cost, sc_catch_ms;
    int32_t cover_gap_ms, cover_laps, focus, other;
    int32_t sc_span, vsc_span, sc_per_retirement, vsc_per_retirement;
    int32_t neutral_phase, neutral_laps, races, plans;
    int32_t pit_loss_ms[4], follow_gap_ms[4], stop_window[4], focus_window[4];  // by phase
    int32_t tyre_offset_ms[4], tyre_wear_ms[4];  // by compound
};
static_assert(sizeof(Numbers) == 48 * 4);

uint32_t halves(int high, int low) {
    return static_cast<uint32_t>(high) << 16 | (static_cast<uint32_t>(low) & 0xffffu);
}

// Lap (7 bits) and compound (2) of each stop, the first one on top.
uint32_t pack(const Plan& plan) {
    uint32_t word = 0;
    for (const Stop& stop : plan.stops) {
        word = word << 9 | static_cast<uint32_t>(stop.lap) << 2 | static_cast<uint32_t>(stop.compound);
    }
    return word;
}

Numbers numbers_of(const Query& q) {
    const Race& race = q.race;
    const auto first_race = static_cast<uint64_t>(q.first_race);
    Numbers n = {};
    n.seed[0] = static_cast<uint32_t>(q.seed);
    n.seed[1] = static_cast<uint32_t>(q.seed >> 32);
    n.first_race[0] = static_cast<uint32_t>(first_race);
    n.first_race[1] = static_cast<uint32_t>(first_race >> 32);
    n.laps = race.laps;
    n.lap = race.lap;
    n.cars = race.num_cars;
    n.laps_to_go = race.laps - race.lap;
    n.firm = race.firm | 1u << q.focus;  // as in with_focus() of the other GPU engines
    n.wake_ms = race.wake_ms;
    n.wake_cost = race.wake_cost;
    n.sc_catch_ms = race.sc_catch_ms;
    n.cover_gap_ms = race.cover_gap_ms;
    n.cover_laps = race.cover_laps;
    n.focus = q.focus;
    n.other = q.other;
    n.sc_span = race.sc_span;
    n.vsc_span = race.vsc_span;
    n.sc_per_retirement = race.sc_per_retirement;
    n.vsc_per_retirement = race.vsc_per_retirement;
    n.neutral_phase = race.neutral_phase;
    n.neutral_laps = race.neutral_laps;
    n.races = static_cast<int32_t>(q.races);
    n.plans = static_cast<int32_t>(q.plans.size());
    std::copy_n(race.pit_loss_ms, kPhases, n.pit_loss_ms);
    std::copy_n(race.follow_gap_ms, kPhases, n.follow_gap_ms);
    std::copy_n(race.stop_window, kPhases, n.stop_window);
    std::copy_n(race.focus_window, kPhases, n.focus_window);
    std::copy_n(race.tyre_offset_ms, kCompounds, n.tyre_offset_ms);
    std::copy_n(race.tyre_wear_ms, kCompounds, n.tyre_wear_ms);
    return n;
}

// Four tables with 256 words each, 32 words for each car, and the running order at the start.
std::vector<uint32_t> words_of(const Race& race) {
    std::vector<uint32_t> w;
    for (int i = 0; i < 256; ++i) {
        w.push_back(halves(race.lap_noise_ms[i], race.normal[i]));
    }
    for (int i = 0; i < 256; ++i) {
        w.push_back(halves(race.pass_ms[i], race.pit_delay_ms[i]));
    }
    for (int i = 0; i < 256; ++i) {
        w.push_back(halves(race.plan_shift[i] * 256 + race.sc_age[i], race.sc_laps[i] * 256 + race.vsc_laps[i]));
    }
    for (int i = 0; i < 256; ++i) {
        w.push_back(static_cast<uint32_t>(race.neutral_left[i]));
    }
    std::vector<uint32_t> order;
    for (int c = 0; c < kMaxCars; ++c) {
        const Car& car = race.cars[c];
        const bool out = c >= race.num_cars || car.out;
        const std::size_t begin = w.size();
        w.push_back(static_cast<uint32_t>(car.compound) | static_cast<uint32_t>(out) << 2 | static_cast<uint32_t>(car.age) << 8);
        w.push_back(static_cast<uint32_t>(car.pace_ms));
        w.push_back(static_cast<uint32_t>(car.pace_sd_ms));
        w.push_back(static_cast<uint32_t>(car.retire_span));
        for (const auto& sets : car.used_ms) {
            w.insert(w.end(), {static_cast<uint32_t>(sets[0]), static_cast<uint32_t>(sets[1])});
        }
        w.insert(w.end(), std::begin(car.plan_end), std::end(car.plan_end));
        for (const Plan& plan : car.plans) {
            w.push_back(pack(plan));
        }
        w.resize(begin + 32);  // the rest: the best compounds for a stop on each lap, 4 bits
        for (int lap = 0; lap <= kMaxLaps; ++lap) {
            w[begin + 18 + static_cast<std::size_t>(lap / 8)] |=
                static_cast<uint32_t>(car.sc_compound[lap][0] | car.sc_compound[lap][1] << 2) << 4 * (lap % 8);
        }
        const int time = c >= race.num_cars ? (1 << 23) - 1 : out ? kOutTime + race.laps - race.lap : kTimeOrigin + car.gap_ms;
        order.push_back(static_cast<uint32_t>(time) << 8 | static_cast<uint32_t>(c) << 3);
    }
    std::sort(order.begin(), order.end());
    w.insert(w.end(), order.begin(), order.end());
    return w;
}

EM_JS_DEPS(gpu_web, "$stringToUTF8");
EM_JS(void, name_of_gpu, (char* name, int size), { stringToUTF8(Module.gpu ? Module.gpu.name : "", name, size); });
EM_JS(bool, has_kernels, (int cars), { return Module.gpu.isReady(cars); });
EM_JS(void, give_up, (), { Module.gpu.giveUp('It gets other races than the CPU.'); });

// Promises to count, or false if the GPU has failed. Sizes are in words.
EM_ASYNC_JS(bool, run_kernels, (const void* numbers, int size, const uint32_t* words, int num_words, const uint32_t* plans,
                                int num_plans, int batch, uint32_t* counts), {
    const part = (at, count) => HEAPU32.slice(at >> 2, (at >> 2) + count);
    const found = await Module.gpu.run(part(numbers, size), part(words, num_words), part(plans, num_plans), batch);
    if (found) {
        HEAPU32.set(found, counts >> 2);
    }
    return !!found;
});

// Without any plans if the GPU has failed.
Result run(const Query& q) {
    const WallTimer timer;
    const PlanOrder order = order_plans(q, kLanes);
    const Numbers numbers = numbers_of(q);
    const std::vector<uint32_t> words = words_of(q.race);
    std::vector<uint32_t> plans;
    for (const Plan& plan : order.plans) {
        plans.push_back(pack(plan));
    }
    plans.insert(plans.end(), order.group_stops.begin(), order.group_stops.end());

    std::vector<uint32_t> counts(q.plans.size() * kCounts);
    Result result;
    if (!run_kernels(&numbers, sizeof numbers / 4, words.data(), static_cast<int>(words.size()), plans.data(),
                     static_cast<int>(plans.size()), static_cast<int>(q.races_per_launch), counts.data())) {
        return result;
    }
    result.plans.resize(q.plans.size());
    const uint32_t* n = counts.data();
    for (const std::size_t plan : order.of_query) {
        Tally& tally = result.plans[plan];
        std::copy_n(n, kMaxCars, tally.finish);
        std::copy_n(n + kMaxCars, kMaxCars, tally.other_finish);
        n += 2 * kMaxCars;
        tally.retired = n[0];
        tally.wins_gained = n[1];
        tally.wins_lost = n[2];
        tally.places = n[3] - kLeast * q.races;
        tally.places_squared = n[4];
        tally.checksum = static_cast<uint64_t>(n[6]) << 32 | n[5];
        n += kCounts - 2 * kMaxCars;
    }
    result.elapsed_ms = timer.elapsed_ms();
    return result;
}

// Nobody has tried the kernels on every GPU that there is, or its driver. So each has to simulate some races first that the CPU
// simulates, too.
bool is_right(Query q) {
    q.races = std::min(q.races, 256LL);
    const Result mine = run(q);
    const Result right = run_cpu_wasm(q);
    return !mine.plans.empty() && std::equal(mine.plans.begin(), mine.plans.end(), right.plans.begin(),
                                             [](const Tally& a, const Tally& b) { return std::memcmp(&a, &b, sizeof a) == 0; });
}

}  // namespace

std::string gpu_web_name() {
    char name[128];
    name_of_gpu(name, sizeof name);
    return name;
}

Result run_gpu_web(const Query& q) {
    check(q);
    check_packed(q.race);
    check_front_place(q.race);
    if (q.races > kMostRaces) {
        throw std::invalid_argument("too many races at once for this engine");
    }
    static bool trusted[2] = {};
    bool& these = trusted[q.race.num_cars > 20];  // there are kernels for 20 cars and for 22
    if (has_kernels(q.race.num_cars) && !these) {
        these = is_right(q);
        if (!these) {
            give_up();
        }
    }
    if (has_kernels(q.race.num_cars)) {
        Result result = run(q);
        if (!result.plans.empty()) {
            return result;
        }
    }
    return run_cpu_wasm(q);
}

}  // namespace f1
