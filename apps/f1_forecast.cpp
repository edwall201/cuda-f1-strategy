// Forecasts for calibrate/validate.py: simulates each race file from each lap in it, with every car on its own plan.
//
//   f1_forecast [--races N] [--plans] FILE...
//
// Prints one line per file, lap and car: file, lap, car, the chance of each finishing position from 1 on, and the mean
// time after every later lap, in ms behind the first of the means. With --plans, only the best plans: file, lap, car,
// number of stops, the time that the plan takes, and lap and compound of each stop.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "cli.h"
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

}  // namespace

int main(int argc, char** argv) {
    using namespace f1::cli;
    long long races = 10000;
    bool plans = false;
    std::vector<std::string> paths;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--races" && i + 1 < argc) {
            races = parse_count(argv[++i]);
        } else if (arg == "--plans") {
            plans = true;
        } else {
            paths.push_back(arg);
        }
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
                const f1::Forecast f = f1::forecast(s.race, races, 1);
                std::vector<double> first(f.mean_time.size(), 1e30);
                for (std::size_t l = 0; l < f.mean_time.size(); ++l) {
                    for (const double t : f.mean_time[l]) {
                        first[l] = std::isnan(t) ? first[l] : std::min(first[l], t);
                    }
                }
                for (std::size_t c = 0; c < n; ++c) {
                    std::printf("%s,%d,%s", path.c_str(), lap, s.codes[c].c_str());
                    for (const long long count : f.finish[c]) {
                        std::printf(",%.5f", static_cast<double>(count) / static_cast<double>(races));
                    }
                    for (std::size_t l = 0; l < f.mean_time.size(); ++l) {
                        std::printf(",%.0f", f.mean_time[l][c] - first[l]);
                    }
                    std::printf("\n");
                }
            }
        }
    } catch (const std::exception& e) {
        fail(e.what());
    }
    return 0;
}
