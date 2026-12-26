// Pit now, or later? Simulates the rest of a race for every lap on which a car could stop.
//
//   f1_strategy --race 2024_spain --car NOR --lap 17 --tyre MEDIUM

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <optional>
#include <string>
#include <vector>

#include "cli.h"
#include "f1/choice.h"
#include "f1/duel.h"
#include "f1/engine.h"
#include "f1/race_file.h"
#include "f1/stats.h"

namespace {

using namespace f1::cli;

struct Options {
    std::string race = "2024_spain";
    std::string car = "NOR";
    std::string tyre;  // the best for each lap
    int goal = f1::kWithinReach;
    std::string engine;  // the fastest
    int lap = 0;  // the first that the file has
    long long races = 1 << 16;
    unsigned long long seed = 1;
    int neutral = f1::kGreen;
    std::string pitted;
    std::string against;
    bool rivals = false;
    bool wear = false;
    bool whole_race = false;
};

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "\n"
        "  --race NAME     race file (default 2024_spain), see races/\n"
        "  --lap L         the race so far: L laps (default: the first that the file has)\n"
        "  --car CODE      whose stop (default NOR)\n"
        "  --tyre T        SOFT, MEDIUM or HARD to change to (default: the best ones for each lap)\n"
        "  --goal G        win, podium, top10 or place: what decides on the tyres and how many stops follow (default:\n"
        "                  the first of these that is within reach)\n"
        "  --races N       simulated races per plan, e.g. 65536 or 2^20 (default 2^16)\n"
        "  --sc, --vsc     a safety car or virtual safety car comes out now\n"
        "  --pitted CODES  what if these cars had just pitted, at the end of the last lap? E.g. VER or VER,LEC\n"
        "  --engine NAME   see --list (default: the last one in the list)\n"
        "  --seed S        random seed (default 1)\n"
        "  --rivals        also print the state of the race and what the others are expected to do\n"
        "  --against CODE  also ask what happens if this car does not do what it usually does, but what is best for it, and\n"
        "                  both answer the stop of the other one. With auto, it is the car that will most likely finish next\n"
        "                  to it. Every pair of laps gets an eighth of the races\n"
        "  --wear          also ask whether the advice holds for other tyre wear, in each of the cases of the race file\n"
        "  --whole-race    instead: what the car could still expect after each lap that the file has, with the best plan,\n"
        "                  with a stop on the next lap, and with the one that it made there. Goes with --race, --car, --goal\n"
        "  --list          list the engines and exit\n",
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
        } else if (arg == "--list") {
            for (const f1::Engine& e : f1::engines()) {
                std::printf("  %-10s %s\n", e.name.c_str(), e.description.c_str());
            }
            std::exit(done());
        } else if (arg == "--race") {
            o.race = value();
        } else if (arg == "--lap") {
            o.lap = static_cast<int>(parse_count(value()));
        } else if (arg == "--car") {
            o.car = value();
        } else if (arg == "--tyre") {
            o.tyre = value();
        } else if (arg == "--goal") {
            const std::string name = value();
            o.goal = f1::parse_goal(name);
            if (o.goal < 0) {
                fail("unknown goal " + name);
            }
        } else if (arg == "--races") {
            o.races = parse_count(value());
        } else if (arg == "--sc") {
            o.neutral = f1::kSafetyCar;
        } else if (arg == "--vsc") {
            o.neutral = f1::kVsc;
        } else if (arg == "--pitted") {
            o.pitted = value();
        } else if (arg == "--engine") {
            o.engine = value();
        } else if (arg == "--seed") {
            o.seed = parse_seed(value());
        } else if (arg == "--against") {
            o.against = value();
        } else if (arg == "--rivals") {
            o.rivals = true;
        } else if (arg == "--wear") {
            o.wear = true;
        } else if (arg == "--whole-race") {
            o.whole_race = true;
        } else {
            fail("unknown option " + arg + " (see --help)");
        }
    }
    return o;
}

// "28 H, 47 s": the laps of the stops and the tyres, with a small letter for a set that is not new.
std::string describe(const f1::Snapshot& s, int car, const f1::Plan& plan, std::size_t from, std::size_t to = f1::kMaxStops) {
    const auto laps = s.laps_done(car, plan);
    std::string text;
    for (std::size_t k = from; k < to && plan.stops[k].lap != f1::kNoStop; ++k) {
        const char* const letters = laps[k] > 0 ? "smh" : "SMH";
        text += (text.empty() ? "" : ", ") + std::to_string(plan.stops[k].lap) + " " + letters[plan.stops[k].compound];
    }
    return text;
}

// "SOFT 3 laps old, MEDIUM new, no HARD": the best set of each compound that the car has left.
std::string sets_left(const f1::Snapshot& s, int car) {
    std::string text;
    for (int k = 0; k < f1::kCompounds; ++k) {
        const std::string name = f1::to_string(static_cast<f1::Compound>(k));
        const int laps = s.sets[static_cast<std::size_t>(car)][static_cast<std::size_t>(k)][0];
        const std::string age = laps == 0 ? " new" : " " + std::to_string(laps) + (laps == 1 ? " lap old" : " laps old");
        text += (k == 0 ? "" : ", ") + (laps == f1::kNoSet ? "no " + name : name + age);
    }
    return text;
}

// In which places the car comes out, and which one is most often ahead then.
std::string describe(const f1::Rejoin& stop, const f1::Snapshot& s) {
    const f1::RejoinSummary most = f1::summary(stop);
    if (most.share == 0.0) {
        return "-";
    }
    const std::string ahead = most.ahead < 0 ? "nobody" : s.codes[static_cast<std::size_t>(most.ahead)];
    char text[64];
    std::snprintf(text, sizeof text, "%2d%-3s  %s %.0f%%", most.first + 1,
                  most.last == most.first ? "" : ("-" + std::to_string(most.last + 1)).c_str(), ahead.c_str(),
                  100.0 * most.share);
    return text;
}

const char* const kWhat[] = {"chance to win", "chance of a podium", "chance of the top 10", "mean finishing place"};

// What score() says about this goal, in percent, or as a place.
std::string describe(double score, f1::Goal goal) {
    char text[32];
    std::snprintf(text, sizeof text, goal == f1::kPlace ? "%.2f" : "%.1f%%", goal == f1::kPlace ? -score : 100.0 * score);
    return text;
}

// The other car does what is best for it, too: when does each of them stop then?
void print_duel(const f1::Snapshot& s, int car, const f1::Candidates& own, const Options& o) {
    const int other = o.against == "auto" ? f1::closest_rival(s, car) : s.car(o.against);
    if (other < 0 || s.race.cars[other].out) {
        fail(o.against == "auto" ? "there is no other car in the race" : o.against + " is not in the race");
    }
    if (other == car) {
        fail(o.car + " cannot race against itself");
    }
    const std::string& code = s.codes[static_cast<std::size_t>(other)];
    const f1::Candidates others = f1::choose_plans(s, other, f1::kBestTyres, f1::kWithinReach);
    if (others.plans.empty()) {
        fail("no legal plan is left for " + code);
    }
    const long long races = std::max(o.races / 8, 1LL);
    const f1::Duel d = f1::duel(s, car, own, other, others, races, o.seed);
    const auto stop = [&](int c, const f1::Plan& plan) {
        return plan.stops[0].lap == f1::kNoStop ? std::string("never") : "lap " + describe(s, c, plan, 0, 1);
    };
    const bool is_ahead = s.race.cars[car].gap_ms < s.race.cars[other].gap_ms;
    std::printf("\n%s against %s, if both do what is best for them, and see what the other one does (%s is ahead, and decides "
                "first on each lap):\n",
                o.car.c_str(), code.c_str(), (is_ahead ? o.car : code).c_str());
    const auto [x, y] = d.ending;
    std::printf("%s stops: %s, %s: %s. The %s of %s is %s then, and the %s of %s %s.\n", o.car.c_str(),
                stop(car, own.plans[x]).c_str(), code.c_str(), stop(other, others.plans[y]).c_str(), kWhat[own.goal],
                o.car.c_str(), describe(d.score[x][y], own.goal).c_str(), kWhat[others.goal], code.c_str(),
                describe(d.other_score[x][y], others.goal).c_str());
    std::printf("\nif %s stops     best for %s     %s     %s     (%lld races for each pair of laps, %.1f ms)\n", code.c_str(),
                o.car.c_str(), o.car.c_str(), code.c_str(), races, d.elapsed_ms);
    for (std::size_t k = 0; k < others.plans.size(); ++k) {
        std::size_t best = 0;
        for (std::size_t i = 0; i < own.plans.size(); ++i) {
            best = d.score[i][k] > d.score[best][k] ? i : best;
        }
        std::printf("%-12s     %-12s %7s %7s\n", stop(other, others.plans[k]).c_str(), stop(car, own.plans[best]).c_str(),
                    describe(d.score[best][k], own.goal).c_str(), describe(d.other_score[best][k], others.goal).c_str());
    }
}

// What this race asks of a car on top of the usual rules.
void print_rules(const f1::Snapshot& s, const std::string& code) {
    const f1::SpecialRules usual, rules = s.rules_for(s.car(code));
    if (rules.most_laps != usual.most_laps) {
        std::printf("No set of tyres may do more than %d laps in this race.\n", rules.most_laps);
    }
    if (rules.least_stops > 0) {
        const char* const times[] = {"once", "twice", "three times"};
        std::printf("%s still has to stop at least %s.\n", code.c_str(), times[rules.least_stops - 1]);
    }
}

// The whole race, as it was: what the car could still expect after each lap.
int whole_race(const f1::RaceFile& file, const Options& o) {
    std::vector<f1::Stop> stops;
    for (const f1::Raced& r : file.raced) {
        if (r.code == o.car) {
            stops = r.stops;
        }
    }
    f1::Goal goal = static_cast<f1::Goal>(o.goal);
    const auto number = [&](const std::optional<double>& score) {
        char text[32] = "     -";
        if (score && goal == f1::kPlace) {
            std::snprintf(text, sizeof text, "%6.2f", -*score);
        } else if (score) {
            std::snprintf(text, sizeof text, "%5.1f%%", 100.0 * *score);
        }
        return std::string(text);
    };
    const std::vector<int> laps = file.laps_with(o.car);
    if (laps.empty()) {
        fail(o.car + " is not in the race");
    }
    const f1::Snapshot& first = file.after_lap.at(laps[0]);
    if (goal == f1::kWithinReach) {  // the same one for all laps, or the numbers could not be compared
        goal = f1::choose_plans(first, first.car(o.car), f1::kBestTyres, goal).goal;
    }
    std::printf("%s %s, %s: its %s after each lap\n", file.title.c_str(), file.date.substr(0, 4).c_str(), o.car.c_str(),
                kWhat[goal]);
    print_rules(first, o.car);
    std::printf("\nlap      place  tyres     best plan       next lap    as raced\n");
    for (const int lap : laps) {
        const f1::Snapshot& s = file.after_lap.at(lap);
        const int car = s.car(o.car);
        const int next = lap + 1;
        const auto made = std::find_if(stops.begin(), stops.end(), [&](const f1::Stop& stop) { return stop.lap == next; });
        const f1::Stop stop = made == stops.end() ? f1::Stop{next, f1::kBestTyres} : *made;
        const f1::Judgement j = f1::judge(s, car, f1::kBestTyres, goal, stop);
        const char* const phase[] = {"", "VSC", "SC"};
        const std::string best = j.best_plan.stops[0].lap == f1::kNoStop ? "stay" : describe(s, car, j.best_plan, 0, 1);
        const f1::Car& now = s.race.cars[car];
        std::printf("%3d %-3s  %5d  %c %2d      %-5s %s     %s      %s\n", lap, phase[s.race.neutral_phase],
                    f1::place(s.race, car), "SMH"[now.compound], now.age, j.best ? best.c_str() : "", number(j.best).c_str(),
                    number(j.same_lap).c_str(), made == stops.end() ? "" : number(j.stop).c_str());
    }
    std::printf("\nbest plan: its next stop, and what the plan gives; next lap: with the best stop there; as raced: with the one "
                "that it made there\n");
    return done();
}

int run(const Options& o) {
    const f1::RaceFile file = f1::load_race(f1::find_race(o.race));
    if (o.whole_race) {
        return whole_race(file, o);
    }
    const auto it = o.lap == 0 ? file.after_lap.begin() : file.after_lap.find(o.lap);
    if (it == file.after_lap.end()) {
        fail(file.name + " has no state after lap " + std::to_string(o.lap));
    }
    f1::Snapshot s = it->second;
    const std::string pitted = f1::just_pitted(s, o.pitted);
    if (pitted.empty() && !o.pitted.empty()) {
        fail(o.pitted + " is not in the race");
    }
    if (o.neutral != f1::kGreen) {
        f1::set_neutral(s.race, static_cast<f1::Phase>(o.neutral), 0);
    }
    const int car = s.car(o.car);
    if (car < 0 || s.race.cars[car].out) {
        fail(o.car + " is not in the race");
    }
    const f1::Car& now = s.race.cars[car];
    const f1::Engine* engine = o.engine.empty() ? &f1::engines().back() : f1::find_engine(o.engine);
    if (engine == nullptr) {
        fail("unknown engine " + o.engine + " (see --list)");
    }

    const int compound = o.tyre.empty() ? f1::kBestTyres : f1::parse_compound(o.tyre);
    if (!o.tyre.empty() && compound < 0) {
        fail("unknown tyre " + o.tyre);
    }

    std::printf("%s %s, after lap %d of %d%s\n", file.title.c_str(), file.date.substr(0, 4).c_str(), s.race.lap,
                file.laps, s.race.neutral_phase == f1::kSafetyCar ? ", safety car"
                            : s.race.neutral_phase == f1::kVsc    ? ", virtual safety car"
                                                                  : "");
    if (!pitted.empty()) {
        std::printf("As if %s had just pitted.\n", pitted.c_str());
    }
    print_rules(s, o.car);
    if (o.rivals) {
        std::vector<int> order;
        for (int c = 0; c < s.race.num_cars; ++c) {
            if (!s.race.cars[c].out) {
                order.push_back(c);
            }
        }
        std::sort(order.begin(), order.end(),
                  [&](int a, int b) { return s.race.cars[a].gap_ms < s.race.cars[b].gap_ms; });
        int fastest = 1 << 30;
        for (const int c : order) {
            fastest = std::min(fastest, s.race.cars[c].pace_ms);
        }
        std::printf("\n      gap      tyres        pace per lap     most likely stops\n");
        for (std::size_t p = 0; p < order.size(); ++p) {
            const f1::Car& k = s.race.cars[order[p]];
            int likely = 0;
            int chance = k.plan_end[0];
            for (int i = 1; i <= f1::kMaxStops; ++i) {
                if (k.plan_end[i] - k.plan_end[i - 1] > chance) {
                    chance = k.plan_end[i] - k.plan_end[i - 1];
                    likely = i;
                }
            }
            std::printf("%2d %s %8.3f  %-6s %2d laps  %+.2f +- %.2f    %3.0f%%  %s\n", static_cast<int>(p) + 1,
                        s.codes[static_cast<std::size_t>(order[p])].c_str(), k.gap_ms / 1000.0,
                        f1::to_string(static_cast<f1::Compound>(k.compound)), k.age, (k.pace_ms - fastest) / 1000.0,
                        k.pace_sd_ms / 1000.0, chance / 2.56,
                        likely == 0 ? "none" : describe(s, order[p], k.plans[likely], 0).c_str());
        }
    }

    f1::Query q;
    q.race = s.race;
    q.focus = car;
    const f1::Candidates chosen = f1::choose_plans(s, car, compound, static_cast<f1::Goal>(o.goal));
    q.plans = chosen.plans;
    q.races = o.races;
    q.seed = o.seed;
    if (q.plans.empty()) {
        fail(o.tyre.empty()            ? "no legal plan is left"
             : s.has_set(car, compound) ? "no legal plan is left with these tyres"
                                        : "no such tyres are left: " + sets_left(s, car));
    }
    const f1::Result r = engine->run(q);
    const std::vector<f1::Rejoin> rejoins = f1::rejoin(s.race, car, q.plans);

    const std::string question = o.tyre.empty() ? "stop, and for which tyres"
                                                : std::string("change to ") + f1::to_string(static_cast<f1::Compound>(compound));
    std::printf("\n%s on %s, %d laps old: when to %s?  %lld races per plan, %s, %.1f ms\n", o.car.c_str(),
                f1::to_string(static_cast<f1::Compound>(now.compound)), now.age, question.c_str(), o.races,
                engine->name.c_str(), r.elapsed_ms);
    std::printf("the best sets that it has left: %s\n\n", sets_left(s, car).c_str());
    const int first_lap = q.plans[0].stops[0].lap;
    std::printf("stop on        win   podium   top 10   mean   comes out          against %s\n",
                first_lap == f1::kNoStop ? "no stop" : ("stopping on lap " + std::to_string(first_lap)).c_str());
    std::printf("                 %%        %%        %%  place   place  behind      win, %% points       places         then\n");
    const char* const mark[] = {"   <- best for a win", "   <- best for the podium", "   <- best for the top 10",
                                "   <- best mean place"};
    std::size_t best = 0;
    for (std::size_t k = 0; k < q.plans.size(); ++k) {
        if (f1::score(r.plans[k], o.races, chosen.goal) > f1::score(r.plans[best], o.races, chosen.goal)) {
            best = k;
        }
    }
    for (std::size_t k = 0; k < q.plans.size(); ++k) {
        const f1::Tally& t = r.plans[k];
        const f1::Estimate win = f1::win_gain(t, o.races);
        const f1::Estimate places = f1::places_gain(t, o.races);
        const bool stops = q.plans[k].stops[0].lap != f1::kNoStop;
        const std::string out = stops ? describe(rejoins[k], s) : "";
        std::printf("%-9s %8.2f %8.2f %8.2f %6.2f   %-17s  %+6.2f +- %.2f   %+6.3f +- %.3f   %s%s\n",
                    stops ? ("lap " + describe(s, car, q.plans[k], 0, 1)).c_str() : "never",
                    100.0 * f1::chance_of_top(t, o.races, 1).value, 100.0 * f1::chance_of_top(t, o.races, 3).value,
                    100.0 * f1::chance_of_top(t, o.races, 10).value, f1::mean_position(t, o.races).value, out.c_str(),
                    100.0 * win.value, 100.0 * win.std_error, places.value, places.std_error,
                    describe(s, car, q.plans[k], 1).c_str(), k == best ? mark[chosen.goal] : "");
    }
    std::printf("\ncomes out: its places one lap after the stop, without the best and the worst tenth of the races, and the car "
                "that is most often ahead\n");
    if (!o.against.empty()) {
        print_duel(s, car, chosen, o);
    }
    if (o.wear) {
        const f1::Plan& plan = q.plans[f1::advised(r.plans, o.races, chosen.goal)];
        const f1::Stop stop = plan.stops[0];
        const std::vector<bool> held = f1::holds(s, car, compound, chosen.goal, stop);
        if (held.empty()) {
            fail("this race file has no other cases of the tyre wear (calibrate/fit.py writes them)");
        }
        std::string advice = "not to stop";
        if (stop.lap != f1::kNoStop) {
            const char* const names[] = {"softs", "mediums", "hards"};
            const char* const used = s.laps_done(car, plan)[0] > 0 ? "used " : "";
            advice = "to stop on lap " + std::to_string(stop.lap) + " for " + used + names[stop.compound];
        }
        std::printf("\nThe advice is %s. It holds in %d of %d equally likely cases of the tyre wear.\n", advice.c_str(),
                    static_cast<int>(std::count(held.begin(), held.end(), true)), static_cast<int>(held.size()));
    }
    return done();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(parse_args(argc, argv));
    } catch (const std::exception& e) {
        fail(e.what());
    }
}
