// Every engine must simulate the races of cpu_ref for any race that check() lets pass, not only for the scenarios that
// somebody has thought of. So this makes up races, many of them with values at the limits of what is allowed.
//
//     test_random [how many [the first one [engine...]]]      default: 100, from number 1, every engine of this build
//
// Race number n is the same on every computer: `test_random 1 n` looks into a failure again.
//
// Exits with 77 (skipped) when there is nothing but the reference to test.

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "testing.h"

using namespace testing;

namespace {

class Dice {
public:
    explicit Dice(uint64_t number) : bits_(number) {}

    uint64_t bits() { return bits_(); }
    // From lo to hi, both included. The distributions of the standard library differ from one compiler to the next.
    int in(int lo, int hi) {
        const uint64_t values = static_cast<uint64_t>(static_cast<long long>(hi) - lo + 1);
        return static_cast<int>(lo + static_cast<long long>(bits() % values));
    }
    bool one_in(int n) { return in(1, n) == 1; }
    // Mistakes are at the ends more often than in the middle.
    int limit(int lo, int hi) {
        const int around[] = {lo, hi, std::min(lo + 1, hi), std::max(hi - 1, lo)};
        const int k = in(0, 7);
        return k < 4 ? around[k] : in(lo, hi);
    }
    // One value, two, a slope, or anything between two values.
    template <typename T>
    void fill(T (&table)[256], int lo, int hi) {
        const int a = limit(lo, hi);
        const int b = limit(lo, hi);
        const int kind = in(0, 3);
        for (int i = 0; i < 256; ++i) {
            const int value = kind == 0 ? a : kind == 1 ? (i < 128 ? a : b) : kind == 2 ? a + (b - a) * i / 255
                                            : in(std::min(a, b), std::max(a, b));
            table[i] = static_cast<T>(value);
        }
    }

private:
    std::mt19937_64 bits_;
};

f1::Car& some_car(f1::Race& r, Dice& d) {
    return r.cars[d.in(0, r.num_cars - 1)];
}

// Stops on different laps to come, at most this many.
f1::Plan some_plan(const f1::Race& r, Dice& d, int stops) {
    std::vector<int> laps;
    for (int i = 0; i < stops && r.lap + 1 < r.laps; ++i) {
        laps.push_back(d.in(r.lap + 1, r.laps - 1));
    }
    std::sort(laps.begin(), laps.end());
    laps.erase(std::unique(laps.begin(), laps.end()), laps.end());
    f1::Plan plan;
    for (std::size_t i = 0; i < laps.size(); ++i) {
        plan.stops[i] = {laps[i], d.in(0, f1::kCompounds - 1)};
    }
    return plan;
}

void change_plans(const f1::Race& r, Dice& d, f1::Car& car) {
    int end = 0;
    for (int k = 0; k <= f1::kMaxStops; ++k) {
        car.plans[k] = some_plan(r, d, k);
        car.plan_end[k] = end = k == f1::kMaxStops ? 256 : d.limit(end, 256);
    }
}

// One change of a race each. check() may not like it, or not together with the others.
using Change = void (*)(f1::Race&, Dice&);
const Change kChanges[] = {
    [](f1::Race& r, Dice& d) { r.num_cars = d.in(2, r.num_cars); },
    [](f1::Race& r, Dice& d) { some_car(r, d).gap_ms = d.limit(0, 3000000); },
    [](f1::Race& r, Dice& d) {
        const int most = d.one_in(2) ? 3 : 200000;
        std::for_each(r.cars, r.cars + r.num_cars, [&](f1::Car& car) { car.gap_ms = d.in(0, most); });
    },
    [](f1::Race& r, Dice& d) { some_car(r, d).pace_ms += d.limit(-3000, 60000); },
    [](f1::Race& r, Dice& d) { some_car(r, d).pace_sd_ms = d.limit(0, 4095); },
    [](f1::Race& r, Dice& d) { some_car(r, d).compound = d.in(0, f1::kCompounds - 1); },
    [](f1::Race& r, Dice& d) { some_car(r, d).age = d.limit(0, 126); },
    [](f1::Race& r, Dice& d) { some_car(r, d).out = true; },
    [](f1::Race& r, Dice& d) { some_car(r, d).retire_span = d.limit(0, 32767); },
    [](f1::Race& r, Dice& d) { set_retire_span(r, d.limit(0, 100)); },
    [](f1::Race& r, Dice& d) { change_plans(r, d, some_car(r, d)); },
    [](f1::Race& r, Dice& d) {
        std::for_each(r.cars, r.cars + r.num_cars, [&](f1::Car& car) { change_plans(r, d, car); });
    },
    [](f1::Race& r, Dice& d) { r.tyre_offset_ms[d.in(0, 2)] = d.limit(0, 4095); },
    [](f1::Race& r, Dice& d) { r.tyre_wear_ms[d.in(0, 2)] = d.limit(0, 255); },
    [](f1::Race& r, Dice& d) { d.fill(r.lap_noise_ms, -d.in(0, 6000), 32767); },
    [](f1::Race& r, Dice& d) { d.fill(r.pass_ms, 0, d.one_in(2) ? 300 : 32767); },
    [](f1::Race& r, Dice& d) { d.fill(r.pit_delay_ms, 0, 32767); },
    [](f1::Race& r, Dice& d) { d.fill(r.normal, -4096, 4096); },
    [](f1::Race& r, Dice& d) { d.fill(r.plan_shift, -128, 127); },
    [](f1::Race& r, Dice& d) { d.fill(r.sc_age, 1, 127); },
    [](f1::Race& r, Dice& d) { d.fill(r.sc_laps, 0, d.one_in(2) ? 2 : 127); },
    [](f1::Race& r, Dice& d) { d.fill(r.vsc_laps, 0, d.one_in(2) ? 2 : 127); },
    [](f1::Race& r, Dice& d) { r.pit_loss_ms[d.in(0, 2)] = d.limit(0, 65535); },
    [](f1::Race& r, Dice& d) { r.follow_gap_ms[d.in(0, 2)] = d.limit(1, 4095); },
    [](f1::Race& r, Dice& d) { r.stop_window[d.in(1, 2)] = d.limit(0, 31); },
    [](f1::Race& r, Dice& d) { r.focus_window[d.in(1, 2)] = d.limit(0, 31); },
    [](f1::Race& r, Dice& d) {
        r.wake_ms = d.limit(1, 8191);
        r.wake_cost = d.limit(0, std::min(255, 256 * r.follow_gap_ms[f1::kGreen] / r.wake_ms));
    },
    [](f1::Race& r, Dice& d) { r.sc_catch_ms = d.limit(0, 65535); },
    [](f1::Race& r, Dice& d) {
        for (auto& best : some_car(r, d).sc_compound) {
            best[0] = static_cast<int8_t>(d.in(0, f1::kCompounds - 1));
            best[1] = static_cast<int8_t>(d.in(0, f1::kCompounds - 1));
        }
    },
    [](f1::Race& r, Dice& d) {
        auto& sets = some_car(r, d).used_ms[d.in(0, 2)];
        sets[0] = d.limit(0, 4095);
        sets[1] = d.limit(sets[0], 4095);
    },
    [](f1::Race& r, Dice& d) { r.cover_gap_ms = d.limit(0, d.one_in(2) ? 60000 : INT_MAX); },
    [](f1::Race& r, Dice& d) { r.cover_laps = d.limit(0, 31); },
    [](f1::Race& r, Dice& d) { r.sc_span = d.limit(0, d.one_in(2) ? 60 : 32767); },
    [](f1::Race& r, Dice& d) { r.vsc_span = d.limit(0, d.one_in(2) ? 60 : 32767); },
    [](f1::Race& r, Dice& d) {
        r.sc_per_retirement = d.limit(0, 256);
        r.vsc_per_retirement = d.limit(0, 256 - r.sc_per_retirement);
    },
    [](f1::Race& r, Dice& d) {
        const int left = d.limit(0, 40);
        f1::set_neutral(r, d.one_in(2) ? f1::kSafetyCar : f1::kVsc, left);
    },
    [](f1::Race& r, Dice& d) { d.fill(r.neutral_left, 0, 127); },
    [](f1::Race& r, Dice& d) { r.firm = 1u << d.in(0, f1::kMaxCars - 1); },
    [](f1::Race& r, Dice& d) { r.firm = static_cast<uint32_t>(d.bits()); },
};

bool is_valid(const f1::Race& race) {
    try {
        f1::check(race);
        return std::any_of(race.cars, race.cars + race.num_cars, [](const f1::Car& car) { return !car.out; });
    } catch (const std::invalid_argument&) {
        return false;
    }
}

// Never throws the dice for two arguments of one call: which one comes first depends on the compiler.
f1::Query made_up(uint64_t number) {
    Dice d(number);
    f1::Query q;
    const int laps = d.one_in(4) ? d.in(2, f1::kMaxLaps) : d.in(40, f1::kMaxLaps);
    const int lap = d.in(0, d.one_in(3) ? laps - 1 : laps / 2);
    const int cars = d.one_in(3) ? d.in(2, f1::kMaxCars) : d.in(18, f1::kMaxCars);
    q.race = busy_race(cars, lap, laps);
    for (int changes = d.in(0, 12); changes > 0; --changes) {
        f1::Race next = q.race;
        kChanges[static_cast<std::size_t>(d.in(0, static_cast<int>(std::size(kChanges)) - 1))](next, d);
        if (d.one_in(2)) {
            f1::normalize_pace(next);
        }
        q.race = is_valid(next) ? next : q.race;
    }
    do {
        q.focus = d.in(0, q.race.num_cars - 1);
    } while (q.race.cars[q.focus].out);
    for (int plans = d.in(1, d.one_in(4) ? 100 : 40); plans > 0; --plans) {
        q.plans.push_back(some_plan(q.race, d, d.in(0, f1::kMaxStops)));
    }
    q.races = d.in(1, d.one_in(4) ? 40 : 400);
    q.seed = d.bits();
    q.first_race = static_cast<long long>(d.bits() >> d.in(2, 63));
    q.threads_per_block = 32 << d.in(0, 5);
    q.races_per_launch = d.one_in(2) ? 0 : q.races / d.in(1, 4);
    q.cpu_threads = d.one_in(2) ? 0 : d.in(1, 12);
    q.other = d.in(-1, q.race.num_cars - 1);
    return q;
}

bool operator!=(const f1::Tally& a, const f1::Tally& b) {
    return std::memcmp(&a, &b, sizeof a) != 0;
}

struct Tested {
    const f1::Engine* engine;
    int refused = 0;
    std::vector<std::string> wrong;
};

}  // namespace

int main(int argc, char** argv) {
    const uint64_t count = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 100;
    const uint64_t first = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1;
    std::vector<Tested> tested;
    for (const f1::Engine& e : f1::engines()) {
        const bool named = argc <= 3 || std::find(argv + 3, argv + argc, e.name) != argv + argc;
        if (named && e.name != "cpu_ref" && e.name != "cpu_omp") {
            tested.push_back({&e, 0, {}});
        }
    }
    if (tested.empty()) {
        std::printf("nothing to compare with cpu_ref in this build\n");
        return 77;
    }

    long long simulated = 0;
    for (uint64_t number = first; number < first + count; ++number) {
        const f1::Query q = made_up(number);
        const f1::Result reference = f1::run_cpu_omp(q);
        simulated += q.races * static_cast<long long>(q.plans.size());
        for (Tested& t : tested) {
            std::string wrong;
            try {
                const std::vector<f1::Tally> plans = t.engine->run(q).plans;
                const auto [a, b] = std::mismatch(plans.begin(), plans.end(), reference.plans.begin(), reference.plans.end(),
                                                  [](const f1::Tally& x, const f1::Tally& y) { return !(x != y); });
                wrong = a != plans.end() || b != reference.plans.end() ? "plan " + std::to_string(a - plans.begin()) : "";
            } catch (const std::invalid_argument&) {
                ++t.refused;  // some engines have narrower limits, and say so
            } catch (const std::exception& e) {
                wrong = e.what();
            }
            if (!wrong.empty()) {
                t.wrong.push_back(std::to_string(number) + " (" + wrong + ")");
            }
        }
    }
    std::printf("%llu races made up, with %lld simulated\n", static_cast<unsigned long long>(count), simulated);
    expect(count != 100 || first != 1 || simulated == 459998, "these are the races that every computer makes up");
    for (const Tested& t : tested) {
        const std::string examples = t.wrong.empty() ? "" : ", wrong: number " + t.wrong.front();
        expect(t.wrong.empty() && (count < 50 || 10 * static_cast<uint64_t>(t.refused) < count), "%s: %zu wrong, %d refused%s",
               t.engine->name.c_str(), t.wrong.size(), t.refused, examples.c_str());
    }
    return summary();
}
