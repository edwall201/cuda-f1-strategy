// Every engine must simulate exactly the races of cpu_ref: all tallies are equal, and so is the sum over the races of a
// hash of all final times.
//
//     test_exact [--quick] [engine...]      default: every engine of this build
//
// Exits with 77 (skipped) when there is nothing but the reference to test.

#include <algorithm>
#include <cinttypes>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "f1/race_file.h"
#include "f1/timer.h"
#include "testing.h"

using namespace testing;

namespace {

struct Scenario {
    std::string name;
    f1::Query query;
};

f1::Query query(const f1::Race& race, int focus, std::vector<f1::Plan> plans, long long races) {
    f1::Query q;
    q.race = race;
    q.focus = focus;
    q.other = (focus + 3) % race.num_cars;
    q.plans = std::move(plans);
    q.races = races;
    return q;
}

// Some plans out of many, the first one included.
std::vector<f1::Plan> thin_out(const std::vector<f1::Plan>& plans, std::size_t step) {
    std::vector<f1::Plan> out;
    for (std::size_t i = 0; i < plans.size(); i += step) {
        out.push_back(plans[i]);
    }
    return out;
}

// For each lap to come: one stop, a second one eight laps later, and a third eight laps after that. And ten times no stop.
std::vector<f1::Plan> three_ways(const f1::Race& race) {
    std::vector<f1::Plan> out;
    for (const f1::Plan& plan : every_lap(race, f1::kHard)) {
        f1::Plan p = plan;
        out.push_back(p);
        for (int k = 1; k < f1::kMaxStops && p.stops[k - 1].lap + 8 < race.laps; ++k) {
            p.stops[k] = {p.stops[k - 1].lap + 8, k};
            out.push_back(p);
        }
    }
    out.resize(out.size() + 10);
    return out;
}

std::vector<Scenario> scenarios(bool quick) {
    std::vector<Scenario> out;
    const auto add = [&](const char* name, f1::Query q) {
        q.races = quick ? std::min(q.races, 5000LL) : q.races;
        out.push_back({name, std::move(q)});
    };

    const f1::Race busy = busy_race(20, 5, 60);
    add("20 cars, everything happens", query(busy, 7, thin_out(every_lap(busy, f1::kHard), 9), 40000));
    add("the same for the leader", query(busy, 0, thin_out(every_lap(busy, f1::kMedium), 20), 40000));
    add("the same for the last car, 64-bit race numbers and seed", [&] {
        f1::Query q = query(busy, 19, thin_out(every_lap(busy, f1::kSoft), 20), 40000);
        q.first_race = (1LL << 41) + (1LL << 32) - 12345;  // choose_plans() begins at 2^41
        q.seed = 0x123456789abcdef0ull;
        return q;
    }());

    const f1::Race full = busy_race(22, 30, 80);
    add("22 cars, to lap 80", query(full, 21, thin_out(every_lap(full, f1::kSoft), 16), 30000));

    f1::Race duel = busy_race(2, 40, 58);
    add("two cars", query(duel, 1, every_lap(duel, f1::kSoft), 10000));

    f1::Race last = busy_race(20, 57, 58);
    add("the last lap", query(last, 3, {{}, {}}, 30000));

    f1::Race chaos = busy_race(21, 10, 50);
    set_retire_span(chaos, 60);
    chaos.cars[4].retire_span = 0;
    chaos.cars[13].retire_span = 1;
    chaos.sc_span = 25;
    chaos.vsc_span = 25;
    chaos.sc_per_retirement = 150;
    chaos.vsc_per_retirement = 106;
    std::vector<f1::Plan> three_stops = {{}, {{{12, 0}, {13, 1}, {14, 2}}}, {{{20, 2}, {30, 1}, {45, 0}}}, {{{49, 0}}}};
    add("retirements, safety cars and VSCs all the time", query(chaos, 10, three_stops, 40000));

    f1::Race firm = chaos;
    firm.firm = 0x155555;
    add("the same, and every other car follows its plan to the lap", query(firm, 10, every_lap(firm, f1::kHard), 4000));

    for (const f1::Phase phase : {f1::kSafetyCar, f1::kVsc}) {
        for (const int laps : {0, 2}) {
            f1::Race out_now = busy_race(20, 25, 55);
            f1::set_neutral(out_now, phase, laps);
            out_now.cars[4].out = out_now.cars[17].out = true;  // two retired cars, too
            add(phase == f1::kVsc ? laps == 0 ? "a VSC comes out" : "a VSC is out"
                                  : laps == 0 ? "a safety car comes out" : "a safety car is out",
                query(out_now, 5, thin_out(every_lap(out_now, f1::kMedium), 7), 30000));
        }
    }

    // Behind the safety car the queue gets longer than a stop, so cars come out of the pits ahead of several others.
    f1::Race shuffle = busy_race(20, 10, 55);
    shuffle.sc_span = 40;
    shuffle.follow_gap_ms[f1::kSafetyCar] = 3500;
    shuffle.pit_loss_ms[f1::kSafetyCar] = 3000;
    add("stops that gain places", query(shuffle, 6, thin_out(every_lap(shuffle, f1::kHard), 13), 30000));

    // Every stop is answered by the car ahead, as early as the rules allow. A car without a stop to come must not answer.
    f1::Race nervous = busy_race(20, 10, 60);
    nervous.cover_gap_ms = 20000;
    nervous.cover_laps = 31;
    add("every stop is covered", query(nervous, 9, thin_out(every_lap(nervous, f1::kMedium), 12), 30000));

    f1::Race never = busy_race(20, 12, 60);
    set_retire_span(never, 0);
    never.sc_span = never.vsc_span = 0;
    std::fill(std::begin(never.pass_ms), std::end(never.pass_ms), static_cast<int16_t>(30000));
    add("no events, and nobody can pass", query(never, 8, thin_out(every_lap(never, f1::kHard), 23), 20000));

    f1::Race easy = busy_race(20, 12, 60);
    std::fill(std::begin(easy.pass_ms), std::end(easy.pass_ms), static_cast<int16_t>(0));
    std::fill(std::begin(easy.follow_gap_ms), std::end(easy.follow_gap_ms), 1);
    easy.wake_cost = 0;
    add("passing is easy, and cars may be 1 ms apart", query(easy, 8, thin_out(every_lap(easy, f1::kHard), 23), 20000));

    f1::Race wide = busy_race(20, 12, 60);
    wide.follow_gap_ms[f1::kGreen] = 4000;
    wide.wake_ms = 8000;
    wide.wake_cost = 128;
    add("the most dirty air that there can be", query(wide, 8, thin_out(every_lap(wide, f1::kMedium), 23), 20000));

    // The laps of the others would end up to 45 s before those of the car ahead, which is more than 16 bits can hold.
    f1::Race train = busy_race(20, 12, 60);
    std::fill(std::begin(train.pass_ms), std::end(train.pass_ms), static_cast<int16_t>(32000));
    train.cars[2].pace_ms += 31000;
    train.cars[2].retire_span = 0;
    train.wake_ms = 8000;
    train.wake_cost = 22;
    add("all stuck behind a very slow car", query(train, 8, thin_out(every_lap(train, f1::kHard), 23), 20000));

    // Some engines cut the plans into groups by the first stop, and run the laps before that only once. So here are more
    // plans, in another order.
    std::vector<f1::Plan> mixed = every_lap(busy, f1::kHard);
    std::reverse(mixed.begin(), mixed.end());
    std::rotate(mixed.begin(), mixed.begin() + 30, mixed.end());
    add("20 cars, every lap to come", query(busy, 7, mixed, 4000));
    std::rotate(mixed.begin(), std::find_if(mixed.begin(), mixed.end(), [](const f1::Plan& p) { return p.stops[0].lap == 59; }),
                mixed.end());
    add("the same, compared with the last lap", query(busy, 7, mixed, 4000));
    add("22 cars, every lap to come", query(full, 21, every_lap(full, f1::kSoft), 3000));
    add("retirements, safety cars and VSCs all the time, every lap to come",
        query(chaos, 10, every_lap(chaos, f1::kMedium), 4000));
    f1::Race behind = busy_race(20, 25, 55);
    f1::set_neutral(behind, f1::kSafetyCar, 2);
    behind.cars[5].age = 2;  // too fresh for a stop at first
    add("a safety car is out, and three ways on after every lap", query(behind, 5, three_ways(behind), 2000));

    const f1::RaceFile spain = f1::load_race(f1::find_race("2024_spain"));
    const f1::Snapshot& now = spain.after_lap.at(17);
    const int car = now.car("NOR");
    add("Norris after lap 17 in Spain 2024", query(now.race, car, f1::candidate_plans(now, car, f1::kHard), 10000));
    return out;
}

std::string first_difference(const f1::Result& a, const f1::Result& b) {
    char text[160];
    if (a.plans.size() != b.plans.size()) {
        return "a different number of plans";
    }
    for (std::size_t k = 0; k < a.plans.size(); ++k) {
        const f1::Tally& x = a.plans[k];
        const f1::Tally& y = b.plans[k];
        const auto differ = [&](const char* what, long long u, long long v) {
            std::snprintf(text, sizeof text, "plan %zu: %s %lld instead of %lld", k, what, v, u);
            return u != v;
        };
        for (int p = 0; p < f1::kMaxCars; ++p) {
            const std::string position = "position " + std::to_string(p + 1);
            if (differ(position.c_str(), x.finish[p], y.finish[p]) ||
                differ((position + " of the second car").c_str(), x.other_finish[p], y.other_finish[p])) {
                return text;
            }
        }
        if (differ("retired", x.retired, y.retired) || differ("wins gained", x.wins_gained, y.wins_gained) ||
            differ("wins lost", x.wins_lost, y.wins_lost) || differ("places", x.places, y.places) ||
            differ("places squared", x.places_squared, y.places_squared)) {
            return text;
        }
        if (x.checksum != y.checksum) {
            std::snprintf(text, sizeof text, "plan %zu: checksum %016" PRIx64 " instead of %016" PRIx64, k, y.checksum,
                          x.checksum);
            return text;
        }
    }
    return {};
}

}  // namespace

int main(int argc, char** argv) {
    bool quick = false;
    std::vector<const f1::Engine*> tested;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) {
            quick = true;
        } else if (const f1::Engine* e = f1::find_engine(argv[i])) {
            tested.push_back(e);
        } else {
            std::fprintf(stderr, "no engine %s here\n", argv[i]);
            return 2;
        }
    }
    if (tested.empty()) {
        for (const f1::Engine& e : f1::engines()) {
            if (e.name != "cpu_ref" && e.name != "cpu_omp") {
                tested.push_back(&e);
            }
        }
    }
    if (tested.empty()) {
        std::printf("nothing to compare with cpu_ref in this build\n");
        return 77;
    }

    try {
        long long simulated = 0;
        for (const Scenario& s : scenarios(quick)) {
            std::printf("%s: %zu plans, %lld races\n", s.name.c_str(), s.query.plans.size(), s.query.races);
            const f1::Result reference = f1::run_cpu_omp(s.query);
            simulated += s.query.races * static_cast<long long>(s.query.plans.size());
            for (const f1::Engine* e : tested) {
                const std::string difference = first_difference(reference, e->run(s.query));
                expect(difference.empty(), "%s %s", e->name.c_str(), difference.c_str());
            }
        }
        std::printf("%lld races in all\n", simulated);

        // The result must not depend on how the work is cut up.
        const std::vector<Scenario> some = scenarios(true);
        f1::Query q = std::find_if(some.begin(), some.end(), [](const Scenario& s) { return s.query.plans.size() > 50; })->query;
        q.races = 2099;
        q.first_race = (1LL << 32) - 1500;  // the numbers of the races need a second word, from the middle of a launch on
        const f1::Result reference = f1::run_cpu_omp(q);
        std::printf("Block sizes, launches and threads\n");
        for (const f1::Engine* e : tested) {
            for (const int threads : {32, 96, 512, 1024}) {
                for (const long long part : {0LL, 1LL << 10, 1001LL}) {
                    q.threads_per_block = threads;
                    q.races_per_launch = part;
                    q.cpu_threads = threads / 96 + 1;
                    const std::string difference = first_difference(reference, e->run(q));
                    if (!difference.empty() || (threads == 1024 && part == 1001)) {
                        expect(difference.empty(), "%s, for example %d threads and %lld races per launch %s", e->name.c_str(),
                               threads, part, difference.c_str());
                    }
                }
            }
        }

        // Most engines keep the pace of a car in 17 bits, together with what its tyres cost. They must refuse a car that is
        // too slow for that, also when only its second best set makes it so, and be right about the slowest that they take.
        std::printf("The slowest car that an engine takes\n");
        q = {};
        q.race = busy_race(20, 30, 50);
        q.plans = {{{{33, f1::kHard}, {38, f1::kHard}}}};
        q.races = 1000;
        q.race.tyre_wear_ms[f1::kHard] = 0;
        f1::Car& slow = q.race.cars[q.focus];
        slow.pace_sd_ms = 0;
        slow.used_ms[f1::kHard][0] = 100;
        slow.used_ms[f1::kHard][1] = 4000;
        for (const f1::Engine* e : tested) {
            slow.pace_ms = 0;
            for (int step = 1 << 16; step > 0; step /= 2) {
                f1::Query slower = q;
                slower.race.cars[q.focus].pace_ms += step;
                slower.races = 1;
                try {
                    e->run(slower);
                    slow.pace_ms += step;
                } catch (const std::invalid_argument&) {
                }
            }
            const std::string difference = first_difference(f1::run_cpu_omp(q), e->run(q));
            expect(difference.empty(), "%s, %d ms per lap slower %s", e->name.c_str(), slow.pace_ms, difference.c_str());
        }
    } catch (const std::exception& e) {
        expect(false, "%s", e.what());
    }
    return summary();
}
