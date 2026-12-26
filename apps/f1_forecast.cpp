// Forecasts for calibrate/validate.py: simulates each race file from each lap in it, with every car on its own plan.
//
//   f1_forecast [--races N] [--plans | --advice | --rejoin | --tyres | --times | --replay R] FILE...
//
// Prints one line per file, lap and car: file, lap, car, and the chance of each finishing position from 1 on. With
// --plans, only the best plans: file, lap, car, number of stops, the time that the plan takes, and lap and compound of
// each stop. With --advice, what to do with the cars in places 1, 3, 6 and 10: file, lap, car, lap of the next stop (0:
// none), and for each case of the tyre wear in the file, 1 if the advice holds there and 0 if not. With --rejoin, where the
// cars come out that did stop on one of the next 10 laps: file, lap, car, lap of its stop, the place (from 0) by the gaps of
// now and the usual loss, the car that is most often ahead and how often, and the chance of each place from 1 on. With
// --tyres, for the cars that did stop on the next lap: file, lap, car, the compound that it took, that of the fastest plan
// for a car alone on the track, and the best one in the simulation. With --times: file, lap, car, and the time in ms at
// which it finishes each race, or nan if it does not. With --replay, race number R lap by lap: lap, phase, car, time in
// ms, compound, and 1 for a stop.

#include <algorithm>
#include <cstdio>
#include <exception>
#include <numeric>
#include <string>
#include <vector>

#include "cli.h"
#include "f1/choice.h"
#include "f1/engine.h"
#include "f1/race_file.h"
#include "f1/stats.h"

namespace {

void print_plans(const std::string& path, int lap, const f1::Snapshot& s) {
    for (std::size_t c = 0; c < s.codes.size(); ++c) {
        const f1::Car& car = s.race.cars[c];
        const f1::Planner planner = s.planner(static_cast<int>(c));
        for (int stops = 0; stops <= f1::kMaxStops && !car.out; ++stops) {
            const f1::Planner::Choice best = planner.with_stops(stops, lap, car.compound, car.age, s.two_compounds[c]);
            if (best.cost >= f1::Planner::kNotAllowed) {
                continue;  // it is not legal, or the car does not have the tyres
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
        const f1::Candidates chosen = f1::choose_plans(s, q.focus, f1::kBestTyres, f1::kWithinReach);
        q.plans = chosen.plans;
        if (q.plans.size() < 2) {
            continue;
        }
        const f1::Stop stop = q.plans[f1::advised(f1::engines().back().run(q).plans, races, chosen.goal)].stops[0];
        std::printf("%s,%d,%s,%d", path.c_str(), lap, s.codes[static_cast<std::size_t>(q.focus)].c_str(),
                    stop.lap == f1::kNoStop ? 0 : stop.lap);
        for (const bool held : f1::holds(s, q.focus, f1::kBestTyres, chosen.goal, stop)) {
            std::printf(",%d", held);
        }
        std::printf("\n");
    }
}

void print_rejoin(const std::string& path, int lap, const f1::RaceFile& file, const f1::Snapshot& s) {
    const f1::Race& race = s.race;
    const int usual_loss = race.pit_loss_ms[race.neutral_phase] +
                           std::accumulate(std::begin(race.pit_delay_ms), std::end(race.pit_delay_ms), 0) / 256;
    for (const f1::Raced& raced : file.raced) {
        const int car = s.car(raced.code);
        const auto stop = std::find_if(raced.stops.begin(), raced.stops.end(), [&](const f1::Stop& x) { return x.lap > lap; });
        if (car < 0 || race.cars[car].out || stop == raced.stops.end() || stop->compound < 0 ||
            stop->lap > std::min(lap + 10, race.laps - 1)) {
            continue;
        }
        int now = 0;
        for (int c = 0; c < race.num_cars; ++c) {
            now += c != car && !race.cars[c].out && race.cars[c].gap_ms < race.cars[car].gap_ms + usual_loss;
        }
        const f1::Rejoin there = f1::rejoin(race, car, {f1::Plan{{*stop}}}).at(0);
        const f1::RejoinSummary most = f1::summary(there);
        std::printf("%s,%d,%s,%d,%d,%s,%.4f", path.c_str(), lap, raced.code.c_str(), stop->lap, now,
                    most.ahead < 0 ? "nobody" : s.codes[static_cast<std::size_t>(most.ahead)].c_str(), most.share);
        const long long races = std::accumulate(there.place.begin(), there.place.end(), 0LL);
        for (const long long count : there.place) {
            std::printf(",%.5f", static_cast<double>(count) / static_cast<double>(std::max(races, 1LL)));
        }
        std::printf("\n");
    }
}

void print_tyres(const std::string& path, int lap, const f1::RaceFile& file, const f1::Snapshot& s) {
    for (const f1::Raced& raced : file.raced) {
        const int car = s.car(raced.code);
        const auto stop = std::find_if(raced.stops.begin(), raced.stops.end(), [&](const f1::Stop& x) { return x.lap == lap + 1; });
        if (car < 0 || s.race.cars[car].out || stop == raced.stops.end() || stop->compound < 0) {
            continue;
        }
        const std::vector<f1::Plan> plans = f1::choose_plans(s, car, f1::kBestTyres, f1::kWithinReach).plans;
        if (!plans.empty() && plans[0].stops[0].lap == lap + 1) {
            std::printf("%s,%d,%s", path.c_str(), lap, raced.code.c_str());
            for (const int compound : {stop->compound, f1::next_compound(s, car), plans[0].stops[0].compound}) {
                std::printf(",%s", f1::to_string(static_cast<f1::Compound>(compound)));
            }
            std::printf("\n");
        }
    }
}

f1::Query without_focus(const f1::Snapshot& s) {
    f1::Query q;
    q.race = s.race;
    q.focus = -1;
    q.plans.resize(1);  // not used, as no car is in focus
    return q;
}

void print_times(const std::string& path, int lap, const f1::Snapshot& s, long long races) {
    const f1::Query q = without_focus(s);
    std::vector<f1::LapRecord> finish;
    for (long long k = 0; k < races; ++k) {
        finish.push_back(f1::replay(q, 0, k).back());
    }
    for (std::size_t c = 0; c < s.codes.size(); ++c) {
        std::printf("%s,%d,%s", path.c_str(), lap, s.codes[c].c_str());
        for (const f1::LapRecord& last : finish) {
            const std::string time = std::to_string(last.time[c] - f1::kTimeOrigin);
            std::printf(",%s", last.time[c] < f1::kOutTime ? time.c_str() : "nan");
        }
        std::printf("\n");
    }
}

void print_replay(const f1::Snapshot& s, long long race_index) {
    int lap = s.race.lap;
    for (const f1::LapRecord& record : f1::replay(without_focus(s), 0, race_index)) {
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
    bool rejoin = false;
    bool tyres = false;
    bool times = false;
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
        } else if (arg == "--rejoin") {
            rejoin = true;
        } else if (arg == "--tyres") {
            tyres = true;
        } else if (arg == "--times") {
            times = true;
        } else if (arg == "--replay" && i + 1 < argc) {
            replay = static_cast<long long>(parse_seed(argv[++i]));
        } else {
            paths.push_back(arg);
        }
    }
    if (paths.empty()) {
        fail("usage: f1_forecast [--races N] [--plans | --advice | --rejoin | --tyres | --times | --replay R] FILE...");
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
                if (rejoin) {
                    print_rejoin(path, lap, file, s);
                    continue;
                }
                if (tyres) {
                    print_tyres(path, lap, file, s);
                    continue;
                }
                if (times) {
                    print_times(path, lap, s, races);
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
