// How fast are the engines? Runs one question on each of them, in turn, and prints the median of the rounds.
//
//   f1_bench --engines gpu_v0,gpu_v1 --races 2^16 --rounds 15 --csv results/bench.csv

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <string>
#include <vector>

#include "cli.h"
#include "f1/engine.h"
#include "f1/race_file.h"
#include "f1/stats.h"

namespace {

using namespace f1::cli;

struct Options {
    std::string race = "2024_spain";
    std::string car = "NOR";
    int lap = 17;
    std::vector<std::string> engines;  // all
    long long races = 0;  // default_races()
    int rounds = 5;
    int warmup = 1;
    int plans = 0;  // all
    int threads_per_block = 0;  // as in Query
    long long races_per_launch = 0;
    std::string csv;
};

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "\n"
        "  --race NAME, --lap L, --car CODE   the question (default 2024_spain, 17, NOR): a stop on any lap to come\n"
        "  --plans K         only the first K of its plans\n"
        "  --engines A,B     which engines (default: all); A@N gives this one N races\n"
        "  --races N         races per plan (default 2^16, fewer for cpu_ref and cpu_omp)\n"
        "  --rounds R        times that each engine runs, in turn with the others (default 5)\n"
        "  --warmup W        rounds before that, not counted (default 1)\n"
        "  --block T         threads per block\n"
        "  --launch N        races per launch\n"
        "  --csv FILE        append a line per engine and round\n",
        prog);
}

Options parse_args(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                fail("missing value for " + arg);
            }
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(EXIT_SUCCESS);
        } else if (arg == "--race") {
            o.race = value();
        } else if (arg == "--lap") {
            o.lap = static_cast<int>(parse_count(value()));
        } else if (arg == "--car") {
            o.car = value();
        } else if (arg == "--plans") {
            o.plans = static_cast<int>(parse_count(value()));
        } else if (arg == "--engines") {
            o.engines = split_list(value());
        } else if (arg == "--races") {
            o.races = parse_count(value());
        } else if (arg == "--rounds") {
            o.rounds = static_cast<int>(parse_count(value()));
        } else if (arg == "--warmup") {
            const std::string v = value();
            o.warmup = v == "0" ? 0 : static_cast<int>(parse_count(v));
        } else if (arg == "--block") {
            o.threads_per_block = static_cast<int>(parse_count(value()));
        } else if (arg == "--launch") {
            o.races_per_launch = parse_count(value());
        } else if (arg == "--csv") {
            o.csv = value();
        } else {
            fail("unknown option " + arg + " (see --help)");
        }
    }
    return o;
}

// An engine, how many races it gets, and how long it took for them in each round.
struct Entry {
    const f1::Engine* engine;
    long long races;
    std::vector<double> ms = {};
};

// Enough for a steady time. The two engines that are written to be read would need minutes for as many races as the rest.
long long default_races(const f1::Engine& engine) {
    return engine.name == "cpu_ref" ? 1 << 9 : engine.name == "cpu_omp" ? 1 << 12 : 1 << 16;
}

// The standard deviation, over the races, of what a plan wins or loses against the first one: the median plan's.
double typical_spread(const f1::Result& r, long long races) {
    std::vector<double> errors;
    for (std::size_t k = 1; k < r.plans.size(); ++k) {
        errors.push_back(f1::win_gain(r.plans[k], races).std_error);
    }
    return errors.empty() ? 0.0 : median(errors) * std::sqrt(static_cast<double>(races));
}

int run(const Options& o) {
    const f1::RaceFile file = f1::load_race(f1::find_race(o.race));
    const auto it = file.after_lap.find(o.lap);
    if (it == file.after_lap.end()) {
        fail(file.name + " has no state after lap " + std::to_string(o.lap));
    }
    const f1::Snapshot& s = it->second;
    const int car = s.car(o.car);
    if (car < 0 || s.race.cars[car].out) {
        fail(o.car + " is not in the race");
    }
    f1::Query q;
    q.race = s.race;
    q.focus = car;
    q.plans = f1::candidate_plans(s, car, f1::next_compound(s, car));
    if (o.plans > 0 && static_cast<std::size_t>(o.plans) < q.plans.size()) {
        q.plans.resize(static_cast<std::size_t>(o.plans));
    }
    q.races_per_launch = o.races_per_launch;
    if (o.threads_per_block > 0) {
        q.threads_per_block = o.threads_per_block;
    }

    std::vector<Entry> entries;
    const auto races_for = [&](const f1::Engine& e) { return o.races > 0 ? o.races : default_races(e); };
    if (o.engines.empty()) {
        for (const f1::Engine& e : f1::engines()) {
            entries.push_back({&e, races_for(e)});
        }
    }
    for (const std::string& name : o.engines) {
        const std::size_t at = name.find('@');
        const f1::Engine* e = f1::find_engine(name.substr(0, at));
        if (e == nullptr) {
            fail("no engine " + name.substr(0, at) + " here");
        }
        entries.push_back({e, at == std::string::npos ? races_for(*e) : parse_count(name.substr(at + 1))});
    }

    const int laps = s.race.laps - s.race.lap;
    std::printf("%s, %s after lap %d: %d cars, %d laps to go, %zu plans", file.name.c_str(), o.car.c_str(), o.lap,
                s.race.num_cars, laps, q.plans.size());
#if defined(F1_HAS_CUDA)
    std::printf(", on a %s", f1::gpu_available() ? f1::gpu_name().c_str() : "computer without a GPU");
#endif
    std::printf("\n\n");
    double spread = 0.0;  // from the engine with the most races
    long long most = 0;
    std::ofstream csv;
    if (!o.csv.empty()) {
        const bool is_new = !std::ifstream(o.csv).good();
        csv.open(o.csv, std::ios::app);
        if (!csv) {
            fail("cannot write " + o.csv);
        }
        if (is_new) {
            csv << "engine,race,lap,car,plans,races_per_plan,laps,round,ms\n";
        }
    }
    for (int round = -o.warmup; round < o.rounds; ++round) {
        for (std::size_t k = 0; k < entries.size(); ++k) {
            // Each round starts with another engine, so that none always runs on the warmest GPU.
            Entry& e = entries[(k + static_cast<std::size_t>(round + o.warmup)) % entries.size()];
            q.races = e.races;
            const f1::Result r = e.engine->run(q);
            if (round < 0) {
                continue;
            }
            e.ms.push_back(r.elapsed_ms);
            if (e.races > most) {
                most = e.races;
                spread = typical_spread(r, e.races);
            }
            if (csv.is_open()) {
                csv << e.engine->name << ',' << file.name << ',' << o.lap << ',' << o.car << ',' << q.plans.size() << ','
                    << q.races << ',' << laps << ',' << round << ',' << r.elapsed_ms << '\n';
            }
        }
    }

    std::printf("engine     races per plan        ms   (fastest - slowest)   M races/s   ns per car and lap   ms to +-0.1 %% points\n");
    for (const Entry& e : entries) {
        const double ms = median(e.ms);
        const auto range = std::minmax_element(e.ms.begin(), e.ms.end());
        const double races = static_cast<double>(e.races) * static_cast<double>(q.plans.size());
        const double needed = (spread / 0.001) * (spread / 0.001);  // races per plan, for a standard error of 0.1 points
        std::printf("%-10s %14lld %9.2f   (%.2f - %.2f)   %9.3f   %18.4f   %12.1f\n", e.engine->name.c_str(), e.races, ms,
                    *range.first, *range.second, races / ms / 1000.0, 1e6 * ms / (races * laps * s.race.num_cars),
                    ms * needed / static_cast<double>(e.races));
    }
    return EXIT_SUCCESS;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(parse_args(argc, argv));
    } catch (const std::exception& e) {
        fail(e.what());
    }
}
