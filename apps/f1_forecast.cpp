// Forecasts for calibrate/validate.py: simulates each race file from each lap in it, with every car on its own plan.
//
//   f1_forecast [--races N] [--plans | --advice | --replay R] FILE...
//
// Prints one line per file, lap and car: file, lap, car, and the chance of each finishing position from 1 on. With
// --plans, only the best plans: file, lap, car, number of stops, the time that the plan takes, and lap and compound of
// each stop. With --advice, what to do with the cars in places 1, 3, 6 and 10: file, lap, car, lap of the next stop (0:
// none), and for each case of the tyre wear in the file, 1 if the advice holds there and 0 if not. With --replay, race
// number R lap by lap: lap, phase, car, time in ms, compound, and 1 for a stop.

#include <algorithm>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "cli.h"
#include "f1/choice.h"
#include "f1/engine.h"
#include "f1/race_file.h"

namespace {

void print_plans(const std::string& path, int lap, const f1::Snapshot& s) {
    const f1::Planner planner = s.planner();
    for (std::size_t c = 0; c < s.codes.size(); ++c) {
        const f1::Car& car = s.race.cars[c];
        for (int stops = 0; stops <= f1::kMaxStops && !car.out; ++stops) {
            const f1::Planner::Choice best = planner.with_stops(stops, lap, car.compound, car.age, s.two_compounds[c]);
            if (best.cost >= f1::Planner::kImpossible) {
                continue;
            }
            std::printf("%s,%d,%s,%d,%lld", path.c_str(), lap, s.codes[c].c_str(), stops, best.cost);
            for (int k = 0; k < stops; ++k) {
                const f1::Stop& stop = best.plan.stops[k];
                std::printf(",%d,%s", stop.lap, f1::to_string(static_cast<f1::Compound>(stop.compound)));
            }
            std::printf("\n");
        }
    }
}

void print_advice(const std::string& path, int lap, const f1::Snapshot& s, long long races) {
    std::vector<int> order;
    for (int c = 0; c < s.race.num_cars; ++c) {
        if (!s.race.cars[c].out) {
            order.push_back(c);
        }
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) { return s.race.cars[a].gap_ms < s.race.cars[b].gap_ms; });
    for (const std::size_t place : {1, 3, 6, 10}) {
        if (place > order.size()) {
            break;
        }
        f1::Query q;
        q.race = s.race;
        q.focus = order[place - 1];
        q.races = races;
        const int compound = f1::next_compound(s, q.focus);
        const f1::Candidates chosen = f1::choose_plans(s, q.focus, compound, f1::kWithinReach);
        q.plans = chosen.plans;
        if (q.plans.size() < 2) {
            continue;
        }
        const int stop = q.plans[f1::advised(f1::engines().back().run(q).plans, races, chosen.goal)].stops[0].lap;
        std::printf("%s,%d,%s,%d", path.c_str(), lap, s.codes[static_cast<std::size_t>(q.focus)].c_str(),
                    stop == f1::kNoStop ? 0 : stop);
        for (const bool held : f1::holds(s, q.focus, compound, chosen.goal, stop, races)) {
            std::printf(",%d", held);
        }
        std::printf("\n");
    }
}

void print_replay(const f1::Snapshot& s, long long race_index) {
    f1::Query q;
    q.race = s.race;
    q.focus = -1;
    q.plans.resize(1);  // not used, as no car is in focus
    int lap = s.race.lap;
    for (const f1::LapRecord& record : f1::replay(q, 0, race_index)) {
        ++lap;
        for (std::size_t c = 0; c < s.codes.size(); ++c) {
            if (record.time[c] < f1::kOutTime) {
                std::printf("%d,%s,%s,%d,%s,%d\n", lap, f1::to_string(record.phase), s.codes[c].c_str(),
                            record.time[c] - f1::kTimeOrigin, f1::to_string(static_cast<f1::Compound>(record.compound[c])),
                            record.stopped[c]);
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    using namespace f1::cli;
    long long races = 10000;
    bool plans = false;
    bool advice = false;
    long long replay = -1;
    std::vector<std::string> paths;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--races" && i + 1 < argc) {
            races = parse_count(argv[++i]);
        } else if (arg == "--plans") {
            plans = true;
        } else if (arg == "--advice") {
            advice = true;
        } else if (arg == "--replay" && i + 1 < argc) {
            replay = static_cast<long long>(parse_seed(argv[++i]));
        } else {
            paths.push_back(arg);
        }
    }
    if (paths.empty()) {
        fail("usage: f1_forecast [--races N] [--plans | --advice | --replay R] FILE...");
    }
    try {
        for (const std::string& path : paths) {
            const f1::RaceFile file = f1::load_race(path);
            for (const auto& [lap, s] : file.after_lap) {
                const std::size_t n = s.codes.size();
                if (plans) {
                    print_plans(path, lap, s);
                    continue;
                }
                if (advice) {
                    print_advice(path, lap, s, races);
                    continue;
                }
                if (replay >= 0) {
                    print_replay(s, replay);
                    continue;
                }
                const auto finish = f1::forecast(s.race, races, 1);
                for (std::size_t c = 0; c < n; ++c) {
                    std::printf("%s,%d,%s", path.c_str(), lap, s.codes[c].c_str());
                    for (const long long count : finish[c]) {
                        std::printf(",%.5f", static_cast<double>(count) / static_cast<double>(races));
                    }
                    std::printf("\n");
                }
            }
        }
    } catch (const std::exception& e) {
        fail(e.what());
    }
    return done();
}
