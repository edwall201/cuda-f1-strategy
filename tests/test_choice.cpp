// For which tyres to stop, and how many stops should follow? In races whose answer is known, and in a real one.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

#include "f1/choice.h"
#include "f1/stats.h"
#include "testing.h"

using testing::expect;

namespace {

// Nothing happens by chance, all tyres are the same, and only the car that is asked for stops.
f1::Snapshot quiet(int cars, int lap, int laps, int wear_ms) {
    f1::Snapshot s;
    s.race = testing::quiet_race(cars, lap, laps);
    std::fill(std::begin(s.race.tyre_offset_ms), std::end(s.race.tyre_offset_ms), 0);
    std::fill(std::begin(s.race.tyre_wear_ms), std::end(s.race.tyre_wear_ms), wear_ms);
    for (int c = 0; c < cars; ++c) {
        s.codes.push_back("CAR");
    }
    s.two_compounds.assign(static_cast<std::size_t>(cars), true);
    s.given_plan.assign(static_cast<std::size_t>(cars), true);
    s.stop_cost_ms = s.race.pit_loss_ms[f1::kGreen];
    return s;
}

// Spain 2024 after lap 17, with so many percent of the expected tyre wear. All cars have new sets of all tyres: with these,
// the situations below are hard to judge.
f1::Snapshot spain(int wear, f1::Phase phase) {
    f1::Snapshot s = f1::load_race(f1::find_race("2024_spain")).after_lap.at(17);
    s.sets.assign(s.sets.size(), {});
    for (int& ms : s.race.tyre_wear_ms) {
        ms = ms * wear / 100;
    }
    s.race.neutral_phase = phase;
    f1::prepare(s);
    return s;
}

int stops(const f1::Plan& plan) {
    return static_cast<int>(std::count_if(std::begin(plan.stops), std::end(plan.stops),
                                          [](const f1::Stop& stop) { return stop.lap != f1::kNoStop; }));
}

// By how many points of the chance (or tenths of a place) are the chosen plans worse than the best way on for the same lap?
// This tries all tyres with up to two later stops, for every fourth lap.
std::vector<double> losses(const f1::Snapshot& s, int car, f1::Goal goal, const std::vector<f1::Plan>& chosen) {
    const f1::Planner planner = s.planner(car);
    f1::Query q;
    q.race = s.race;
    q.focus = car;
    q.races = 1 << 15;
    std::vector<std::size_t> first;  // the plan that was chosen, and after it the others for this lap
    for (std::size_t k = 0; k < chosen.size() && chosen[k].stops[0].lap != f1::kNoStop; k += 4) {
        first.push_back(q.plans.size());
        q.plans.push_back(chosen[k]);
        const int lap = chosen[k].stops[0].lap;
        for (int tyres = 0; tyres < f1::kCompounds; ++tyres) {
            const bool two = s.two_compounds[static_cast<std::size_t>(car)] || tyres != s.race.cars[car].compound;
            for (int later = 0; later < f1::kMaxStops; ++later) {
                const f1::Planner::Choice rest = planner.after_stop(later, lap, tyres, two);
                if (rest.cost < f1::Planner::kNotAllowed) {
                    q.plans.push_back({{{lap, tyres}}});
                    std::copy_n(rest.plan.stops, later, q.plans.back().stops + 1);
                }
            }
        }
    }
    first.push_back(q.plans.size());
    const std::vector<f1::Tally> tallies = f1::engines().back().run(q).plans;
    std::vector<double> out;
    for (std::size_t i = 0; i + 1 < first.size(); ++i) {
        double best = -1000.0;
        for (std::size_t k = first[i]; k < first[i + 1]; ++k) {
            best = std::max(best, f1::score(tallies[k], q.races, goal));
        }
        out.push_back((goal == f1::kPlace ? 10.0 : 100.0) * (best - f1::score(tallies[first[i]], q.races, goal)));
    }
    return out;
}

// For which plans is the number of stops not that of the one before? The plan without a stop does not count.
std::vector<std::size_t> changes(const std::vector<f1::Plan>& plans) {
    std::vector<std::size_t> out;
    for (std::size_t k = 1; k < plans.size(); ++k) {
        if (stops(plans[k]) != stops(plans[k - 1]) && stops(plans[k]) > 0) {
            out.push_back(k);
        }
    }
    return out;
}

void test_score() {
    std::printf("Goals\n");
    f1::Tally t;
    t.finish[0] = 1;
    t.finish[2] = 2;
    t.finish[9] = 3;
    t.finish[10] = 4;
    expect(f1::score(t, 10, f1::kWin) == 0.1 && f1::score(t, 10, f1::kPodium) == 0.3 && f1::score(t, 10, f1::kTopTen) == 0.6 &&
               std::fabs(f1::score(t, 10, f1::kPlace) + 8.1) < 1e-12,
           "the score of 10 races");
    bool same = f1::parse_goal("points") == -1;
    for (const f1::Goal goal : {f1::kWin, f1::kPodium, f1::kTopTen, f1::kPlace, f1::kWithinReach}) {
        same = same && f1::parse_goal(f1::to_string(goal)) == goal;
    }
    expect(same, "their names");

    f1::Snapshot s = quiet(12, 10, 60, 0);  // on tyres that last, a stop gains nothing
    s.race.cars[1].gap_ms = 10000;  // so near that the leader only wins without one
    f1::prepare(s);
    const auto within_reach = [&](int car) { return f1::choose_plans(s, car, f1::kHard, f1::kWithinReach).goal; };
    expect(within_reach(0) == f1::kWin && within_reach(2) == f1::kPodium && within_reach(9) == f1::kTopTen &&
               within_reach(11) == f1::kPlace,
           "the first one within reach");
    expect(f1::choose_plans(s, 11, f1::kHard, f1::kWin).goal == f1::kWin, "but another one if it is asked for");

    // These two win or are on the podium in about 3% of their races. More of them could change the goal, but only as long as
    // nothing has been dropped for the first one.
    struct Close {
        const char* code;
        int faster_ms;
    };
    for (const Close& close : {Close{"BOT", 575}, Close{"PER", -200}}) {
        f1::Snapshot changed = spain(100, f1::kGreen);
        const int car = changed.car(close.code);
        changed.race.cars[car].pace_ms -= close.faster_ms;
        f1::prepare(changed);
        const f1::Candidates found = f1::choose_plans(changed, car, f1::kBestTyres, f1::kWithinReach);
        const f1::Candidates asked = f1::choose_plans(changed, car, f1::kBestTyres, found.goal);
        const auto equal = [](const f1::Plan& a, const f1::Plan& b) {
            return std::equal(std::begin(a.stops), std::end(a.stops), std::begin(b.stops), [](const f1::Stop& x, const f1::Stop& y) {
                return x.lap == y.lap && (x.lap == f1::kNoStop || x.compound == y.compound);
            });
        };
        expect(std::equal(found.plans.begin(), found.plans.end(), asked.plans.begin(), asked.plans.end(), equal),
               "%s, with a goal that is barely within reach: the same plans as for %s", close.code, f1::to_string(found.goal));
    }
}

// The leader has 30 s, and the other car is 1.5 s per lap faster but cannot pass. After a stop now, for 20 s, the leader
// is still in front. After another one it is not. Alone on the track that would save 40 s.
void test_traffic() {
    std::printf("A place that cannot be won back\n");
    f1::Snapshot s = quiet(2, 10, 60, 100);
    s.race.cars[1].gap_ms = 30000;
    s.race.cars[1].pace_ms = -1500;
    std::fill(std::begin(s.race.pass_ms), std::end(s.race.pass_ms), static_cast<int16_t>(32000));
    f1::prepare(s);
    const f1::Plan alone = f1::candidate_plans(s, 0, f1::kHard).front();
    const f1::Plan chosen = f1::choose_plans(s, 0, f1::kHard, f1::kWin).plans.front();
    f1::Query q;
    q.race = s.race;
    q.plans = {alone, chosen};
    q.races = 16;
    const f1::Result r = f1::run_cpu_ref(q);
    expect(stops(alone) == 2 && r.plans[0].finish[1] == 16, "alone on the track it would stop again, and that loses the race");
    expect(stops(chosen) == 1 && r.plans[1].finish[0] == 16, "so it stays out, and wins");
}

// The leader has 30 s again, but the tyres differ: hards last, and the others are faster at first. Alone on the track, the
// leader would take softs twice. The other car can only be kept behind with one stop, and only on hards.
void test_tyres() {
    std::printf("Tyres that the planner would not take\n");
    f1::Snapshot s = quiet(2, 10, 60, 100);
    s.race.tyre_offset_ms[f1::kMedium] = 4000;
    s.race.tyre_offset_ms[f1::kHard] = 1300;
    s.race.tyre_wear_ms[f1::kHard] = 20;
    std::fill(std::begin(s.race.pass_ms), std::end(s.race.pass_ms), static_cast<int16_t>(2500));
    s.race.cars[0].compound = f1::kMedium;
    s.race.cars[1].compound = f1::kHard;
    s.race.cars[1].gap_ms = 30000;
    s.race.cars[1].pace_ms = -300;
    s.race.cars[0].age = s.race.cars[1].age = 10;
    f1::prepare(s);
    const auto wins = [&](int compound) {
        f1::Query q;
        q.race = s.race;
        q.plans = f1::choose_plans(s, 0, compound, f1::kWin).plans;
        q.races = 16;
        const f1::Result r = f1::run_cpu_ref(q);
        std::vector<int> laps;
        for (std::size_t k = 0; k < q.plans.size(); ++k) {
            if (r.plans[k].finish[0] == 16) {
                laps.push_back(q.plans[k].stops[0].lap);
            }
        }
        return laps;
    };
    const std::vector<int> best = wins(f1::kBestTyres);
    expect(f1::next_compound(s, 0) == f1::kSoft && wins(f1::kSoft).empty() && wins(f1::kMedium).empty(),
           "softs, the planner says. The leader does not win on them, and not on mediums either");
    expect(!best.empty() && best.front() == 11 && best == wins(f1::kHard), "so it changes to hards on lap 11, and wins");

    // Every plan wins, so nothing speaks against the tyres of the planner.
    f1::Snapshot far = quiet(2, 10, 60, 50);
    far.race.cars[1].gap_ms = 250000;
    bool same = true;
    for (int c = 0; c < f1::kCompounds; ++c) {
        std::fill(std::begin(far.race.tyre_offset_ms), std::end(far.race.tyre_offset_ms), 10);
        far.race.tyre_offset_ms[c] = 0;
        f1::prepare(far);
        const std::vector<f1::Plan> plans = f1::choose_plans(far, 0, f1::kBestTyres, f1::kWin).plans;
        same = same && f1::next_compound(far, 0) == c && plans.size() == 50 &&
               std::all_of(plans.begin(), plans.end() - 1, [&](const f1::Plan& plan) { return plan.stops[0].compound == c; });
    }
    expect(same, "where every plan wins, it takes the tyres of the planner");
}

// Every second counts, because nobody knows how fast the other car is: the fastest plan is the best one. A planner that is
// wrong about the price of a stop does not know which that is, but its plan for each number of stops is as good as ever.
void test_wrong_planner() {
    std::printf("A planner that is wrong about stops\n");
    f1::Snapshot s = quiet(2, 10, 70, 100);
    s.race.cars[1].gap_ms = 1;
    s.race.cars[1].pace_ms = -1200;  // as fast on average as the best plans
    s.race.cars[1].pace_sd_ms = 200;
    f1::prepare(s);
    const auto last_lap = [](const std::vector<f1::Plan>& plans, int with_stops) {
        int lap = 0;
        for (const f1::Plan& plan : plans) {
            lap = stops(plan) >= with_stops ? plan.stops[0].lap : lap;
        }
        return lap;
    };
    // Over n laps, the wear costs 50 n^2 ms on one set of tyres, 25 on two and 16.7 on three, and each stop costs 20 s. So
    // two more stops are the best with 49 laps to go or more, and one with 29.
    for (const f1::Goal goal : {f1::kWin, f1::kPlace}) {
        s.stop_cost_ms = goal == f1::kWin ? 1000 : 600000;
        const std::vector<f1::Plan> wrong = f1::candidate_plans(s, 0, f1::kHard);
        const std::vector<f1::Plan> chosen = f1::choose_plans(s, 0, f1::kHard, goal).plans;
        expect(std::abs(last_lap(wrong, 2) - 41) > 10 && std::abs(last_lap(chosen, 3) - 21) <= 3 &&
                   std::abs(last_lap(chosen, 2) - 41) <= 3,
               "a stop for %d s: two more until lap %d, one until lap %d; the planner says %d and %d", s.stop_cost_ms / 1000,
               last_lap(chosen, 3), last_lap(chosen, 2), last_lap(wrong, 3), last_lap(wrong, 2));
    }

    // Where a stop costs 1 s, one more pays as long as there are enough laps for it.
    f1::Snapshot cheap = quiet(2, 10, 70, 100);
    std::fill(std::begin(cheap.race.pit_loss_ms), std::end(cheap.race.pit_loss_ms), 1000);
    cheap.stop_cost_ms = 1000;
    cheap.race.cars[1].gap_ms = 1;
    cheap.race.cars[1].pace_ms = -1500;
    cheap.race.cars[1].pace_sd_ms = 500;
    f1::prepare(cheap);
    std::vector<f1::Plan> many = f1::choose_plans(cheap, 0, f1::kHard, f1::kWin).plans;
    expect(last_lap(many, 3) == 70 - 3 * f1::kMinStint && last_lap(many, 2) == 70 - 2 * f1::kMinStint,
           "and if it really costs 1 s: two more until lap %d, one until lap %d", last_lap(many, 3), last_lap(many, 2));
    many = f1::choose_plans(cheap, 0, f1::kHard, f1::kPodium).plans;
    expect(last_lap(many, 3) == 70 - 3 * f1::kMinStint, "where every plan is on the podium, the place decides");

    f1::Snapshot far = quiet(2, 10, 70, 100);
    far.race.cars[1].gap_ms = 250000;
    f1::prepare(far);
    const std::vector<f1::Plan> any = f1::choose_plans(far, 0, f1::kHard, f1::kWin).plans;
    expect(std::all_of(any.begin(), any.end(), [](const f1::Plan& plan) { return stops(plan) < 2; }),
           "a leader who wins with any plan does not stop again");
}

void test_advice() {
    std::printf("Which of the plans to advise\n");
    const auto advised = [](const std::vector<int>& wins, f1::Goal goal) {  // of 1000 races of two cars
        std::vector<f1::Tally> plans(wins.size());
        for (std::size_t k = 0; k < wins.size(); ++k) {
            plans[k].finish[0] = wins[k];
            plans[k].finish[1] = 1000 - wins[k];
        }
        return f1::advised(plans, 1000, goal);
    };
    expect(advised({500, 502, 504, 490}, f1::kWin) == 0 && advised({500, 530, 540, 510}, f1::kPlace) == 0,
           "the first one if waiting gains next to nothing");
    expect(advised({500, 502, 506, 490}, f1::kWin) == 2 && advised({500, 530, 560, 510}, f1::kPlace) == 2,
           "else the best one");
    expect(advised({500, 490, 504}, f1::kWin) == 2, "also if the laps in between are worse");
}

// The leader has 10 s, a stop costs 20 s, and the other car does not stop. New tyres that last gain nothing. If all of them
// lose 100 ms per lap, a stop half-way gains more than a minute.
void test_other_wear() {
    std::printf("The same advice for other tyre wear\n");
    f1::Snapshot s = quiet(2, 10, 60, 50);
    s.race.cars[1].gap_ms = 10000;
    s.wear_cases = {{0, 0, 0}, {100, 100, 100}, {0, 0, 100}};
    f1::prepare(s);
    const auto holds = [&](int car, int lap) { return f1::holds(s, car, f1::kHard, f1::kWin, {lap, f1::kHard}); };
    const std::vector<bool> all = {true, true, true};
    expect(holds(0, 35) == std::vector<bool>{false, true, false} && holds(0, f1::kNoStop) == all,
           "the leader may only stop if the old tyres wear, too");
    expect(holds(1, 35) == all && holds(1, f1::kNoStop) == std::vector<bool>{true, false, true},
           "and then the other car must, or else it cannot win anyway");
    s.race.cars[1].gap_ms = 30000;
    s.wear_cases = {{0, 0, 0}, {0, 0, 100}, {100, 100, 100}};
    f1::prepare(s);
    const auto holds_for = [&](int tyres) { return f1::holds(s, 0, f1::kBestTyres, f1::kWin, {35, tyres}); };
    expect(holds_for(f1::kMedium) == all && holds_for(f1::kHard) == std::vector<bool>{true, false, true},
           "with 30 s it may, but not for hards if only these wear");
    expect(holds(0, 10) == std::vector<bool>(3, false), "a stop on a lap that is over never holds");
    s.wear_cases.clear();
    expect(holds(0, 35).empty(), "a file without other cases");
    const f1::Judgement lost = f1::judge(s, 1, f1::kBestTyres, f1::kWin, {35, f1::kMedium});
    expect(lost.best == 0.0 && lost.stop == 0.0 && lost.best_plan.stops[0].lap == 35 &&
               lost.best_plan.stops[0].compound == f1::kMedium,
           "where nothing helps, no plan is better than the stop itself");

    const f1::Snapshot spain = f1::load_race(f1::find_race("2024_spain")).after_lap.at(17);
    expect(spain.wear_cases.size() == 20, "the race file has 20 cases of the wear (calibrate/fit.py writes them)");
}

// What a single stop is worth, in every second case of the wear.
void test_judge() {
    std::printf("Spain 2024, what a single stop is worth\n");
    const f1::Snapshot spain = f1::load_race(f1::find_race("2024_spain")).after_lap.at(17);
    const int car = spain.car("NOR");
    const struct {
        int compound;
        f1::Stop stop;
        f1::Goal goal;
    } questions[] = {{f1::kBestTyres, {28, f1::kHard}, f1::kWin},
                     {f1::kHard, {18, f1::kHard}, f1::kWin},
                     {f1::kHard, {19, f1::kHard}, f1::kPlace},
                     {f1::kBestTyres, {23, f1::kMedium}, f1::kPodium}};
    int exact = 0;
    int close = 0;
    int same_verdict = 0;
    double most_lost = 0.0;  // by the plan that is called the best, in percentage points or tenths of a place
    int cases = 0;
    for (std::size_t i = 0; i < spain.wear_cases.size(); i += 2) {
        const auto& question = questions[cases++ % 4];
        const int compound = question.compound;
        const f1::Stop stop = question.stop;
        const f1::Goal goal = question.goal;
        f1::Snapshot s = spain;
        std::copy(spain.wear_cases[i].begin(), spain.wear_cases[i].end(), s.race.tyre_wear_ms);
        f1::prepare(s);
        const f1::Judgement j = f1::judge(s, car, compound, goal, stop);
        const double unit = goal == f1::kPlace ? 0.1 : 0.01;
        const double cost = (*j.best - *j.stop) / unit;

        f1::Query q;
        q.race = s.race;
        q.focus = car;
        const auto scores = [&](long long first, long long races) {
            q.first_race = first;
            q.races = races;
            std::vector<double> out;
            for (const f1::Tally& t : f1::engines().back().run(q).plans) {
                out.push_back(f1::score(t, races, goal));
            }
            return out;
        };
        const f1::Planner planner = s.planner(car);
        const auto add = [&](int lap, int tyres, int later) {
            const auto rest = planner.after_stop(later, lap, tyres, tyres != s.race.cars[car].compound);
            if (lap > s.race.lap && lap < s.race.laps && rest.cost < f1::Planner::kImpossible) {
                f1::Plan plan;
                plan.stops[0] = {lap, tyres};
                std::copy_n(rest.plan.stops, later, plan.stops + 1);
                q.plans.push_back(plan);
            }
        };

        // Its values are those of 21,504 races, or of 70,656 if the cost is close to the limit. A plan on a lap that was not
        // among the first has 1,024 fewer.
        q.plans = {j.best_plan};
        for (int way = 0; way < f1::kCompounds * f1::kMaxStops; ++way) {
            if (compound == f1::kBestTyres || way / f1::kMaxStops == compound) {
                add(stop.lap, way / f1::kMaxStops, way % f1::kMaxStops);
            }
        }
        const auto of_races = [&](long long races) {
            const std::vector<double> there = scores(1LL << 41, races);
            double same_lap = there[1];
            double same_stop = -1e9;
            for (std::size_t k = 1; k < there.size(); ++k) {
                same_lap = std::max(same_lap, there[k]);
                same_stop = q.plans[k].stops[0].compound == stop.compound ? std::max(same_stop, there[k]) : same_stop;
            }
            return same_lap == j.same_lap && same_stop == j.stop &&
                   (there[0] == j.best || scores((1LL << 41) + 1024, races - 1024)[0] == j.best);
        };
        const bool is_close = std::fabs(cost - 1.0) < 0.3;
        close += is_close;
        exact += of_races(70656) || (!is_close && of_races(21504));

        // And there is no better plan: not on the laps around it nor on every third one, and not for other tyres. The three
        // that look best after a few races get more of them.
        const f1::Plan& best = j.best_plan;
        const int later = static_cast<int>(std::count_if(best.stops + 1, best.stops + f1::kMaxStops,
                                                         [](const f1::Stop& x) { return x.lap != f1::kNoStop; }));
        q.plans = {best};
        for (int lap = s.race.lap + 1; lap < s.race.laps; ++lap) {
            if (lap % 3 == 0 || std::abs(lap - best.stops[0].lap) <= 2) {
                add(lap, best.stops[0].compound, later);
            }
        }
        for (int way = 0; way < f1::kCompounds * f1::kMaxStops; ++way) {
            if (compound == f1::kBestTyres || way / f1::kMaxStops == compound) {
                add(best.stops[0].lap, way / f1::kMaxStops, way % f1::kMaxStops);
            }
        }
        std::vector<double> of_few = scores(0, 1 << 12);
        std::vector<f1::Plan> rivals = {best};
        while (rivals.size() < 4) {
            const auto next = std::max_element(of_few.begin() + 1, of_few.end());
            rivals.push_back(q.plans[static_cast<std::size_t>(next - of_few.begin())]);
            *next = -1e9;
        }
        q.plans = rivals;
        const std::vector<double> of_many = scores(1 << 12, 1 << 16);
        most_lost = std::max(most_lost, (*std::max_element(of_many.begin(), of_many.end()) - of_many[0]) / unit);

        f1::Snapshot only = spain;
        only.wear_cases = {spain.wear_cases[i]};
        same_verdict += f1::holds(only, car, compound, goal, stop) == std::vector<bool>{cost < 1.0};
    }
    expect(exact == cases && close > 0, "the values are those of 21,504 races, or of 70,656 where it is close (%d of %d, %d close)",
           exact, cases, close);
    expect(most_lost < 0.4, "no other plan is better than the best one (by %.2f points)", most_lost);
    expect(same_verdict == cases, "a stop holds where it costs less than a point (%d of %d)", same_verdict, cases);

    const auto judged = [&](int compound, const f1::Stop& stop) { return f1::judge(spain, car, compound, f1::kWin, stop); };
    const auto none = [&](int compound, const f1::Stop& stop) {
        const f1::Judgement j = judged(compound, stop);
        return j.best && !j.same_lap && !j.stop;
    };
    expect(none(f1::kBestTyres, {17, f1::kHard}) && none(f1::kBestTyres, {66, f1::kHard}) && none(f1::kBestTyres, {}),
           "no value for a stop on a lap that is over, on the last one, or for no stop where the rules want one");
    const f1::Judgement other = judged(f1::kHard, {30, f1::kMedium});
    expect(other.same_lap && !other.stop && other.best_plan.stops[0].compound == f1::kHard,
           "nor for other tyres than those asked for, but for a stop on the same lap");
    const f1::Judgement any = judged(f1::kBestTyres, {30, f1::kBestTyres});
    expect(any.stop && any.stop == any.same_lap && *any.stop < *any.best && any.best == judged(f1::kBestTyres, {30, f1::kHard}).best,
           "the best tyres can be asked for, too");

    f1::Snapshot end = quiet(2, 39, 40, 50);
    f1::prepare(end);
    const f1::Judgement over = f1::judge(end, 0, f1::kBestTyres, f1::kWin, {40, f1::kBestTyres});
    expect(over.best == 1.0 && over.best_plan.stops[0].lap == f1::kNoStop && !over.stop, "after the last lap but one, only to stay out is left");
    end.two_compounds[0] = false;
    f1::prepare(end);
    expect(!f1::judge(end, 0, f1::kBestTyres, f1::kWin, {}).best, "or nothing, if the car has used one compound only");
}

void test_rules() {
    std::printf("The regulations\n");
    f1::Snapshot s = quiet(2, 10, 40, 50);
    f1::prepare(s);
    const std::vector<f1::Plan> free = f1::choose_plans(s, 0, f1::kSoft, f1::kWin).plans;
    expect(free.size() == 30 && free.front().stops[0].lap == 11 && free[28].stops[0].lap == 39 && stops(free.back()) == 0,
           "a plan for each lap from the next to the last but one, and one without a stop");
    s.two_compounds[0] = false;
    s.race.cars[0].compound = f1::kSoft;
    const std::vector<f1::Plan> same = f1::choose_plans(s, 0, f1::kSoft, f1::kWin).plans;
    const bool all_change = std::all_of(same.begin(), same.end(), [](const f1::Plan& plan) {
        return std::any_of(std::begin(plan.stops), std::end(plan.stops),
                           [](const f1::Stop& stop) { return stop.lap != f1::kNoStop && stop.compound != f1::kSoft; });
    });
    expect(same.size() == f1::candidate_plans(s, 0, f1::kSoft).size() && all_change,
           "every plan of a car on its first compound uses a second one");
    s.race.lap = 38;
    s.race.cars[0].age = 38;
    expect(f1::choose_plans(s, 0, f1::kSoft, f1::kWin).plans.empty(), "and there is none when it is too late for that");
    const std::vector<f1::Plan> last = f1::choose_plans(s, 0, f1::kBestTyres, f1::kWin).plans;
    expect(last.size() == 1 && last[0].stops[0].lap == 39 && last[0].stops[0].compound != f1::kSoft, "but for other tyres");
}

void test_special_rules() {
    std::printf("Rules of a single race\n");
    f1::Snapshot s = quiet(2, 10, 40, 50);
    s.race.cars[0].age = 4;
    s.most_laps = 14;
    f1::prepare(s);
    const auto chosen = [&] { return f1::choose_plans(s, 0, f1::kBestTyres, f1::kWin).plans; };
    const auto longest = [&](const f1::Plan& plan) {  // laps on one set
        int most = 0;
        int began = s.race.lap - s.race.cars[0].age;
        for (const f1::Stop& stop : plan.stops) {
            if (stop.lap != f1::kNoStop) {
                most = std::max(most, stop.lap - began);
                began = stop.lap;
            }
        }
        return std::max(most, s.race.laps - began);
    };
    std::vector<f1::Plan> plans = chosen();
    expect(plans.size() == 10 && plans.front().stops[0].lap == 11 && plans.back().stops[0].lap == 20 &&
               std::all_of(plans.begin(), plans.end(), [&](const f1::Plan& plan) { return longest(plan) <= 14; }),
           "if a set may do 14 laps, one that has done 4 stays on for 10 more, and no plan has more on any other");
    const auto judged = [&](const f1::Stop& stop) { return f1::judge(s, 0, f1::kBestTyres, f1::kWin, stop); };
    expect(judged({20, f1::kHard}).stop && !judged({21, f1::kHard}).stop && !judged({}).stop && judged({21, f1::kHard}).best,
           "a later stop has no value, nor has none at all");
    s.race.cars[0].age = 20;
    plans = chosen();
    expect(plans.size() == 1 && plans[0].stops[0].lap == 11, "if it has done more already, it comes off on the next lap");
    s = quiet(2, 28, 40, 50);
    s.most_laps = 14;
    s.race.cars[0].age = 2;
    f1::prepare(s);
    const int without = stops(chosen().back());
    s.race.cars[0].age = 3;
    expect(without == 0 && stops(chosen().back()) == 1, "one that has done 2 laps stays on for the last 12, but not after 3");

    s = quiet(2, 20, 40, 50);
    s.least_stops = {2, 0};
    f1::prepare(s);
    plans = chosen();
    expect(plans.size() == 14 && std::all_of(plans.begin(), plans.end(), [](const f1::Plan& plan) { return stops(plan) > 1; }),
           "if a car has to stop twice, all plans do, and the first stop is on lap 34 at the latest, five before the second");
    s.least_stops = {1, 0};
    plans = chosen();
    expect(plans.size() == 19 && stops(plans.back()) == 1, "if it has to stop once, only staying out is no plan");

    // On the way from one lap to the next, a way on can get possible and not only impossible.
    f1::Snapshot real = f1::load_race(f1::find_race("2024_spain")).after_lap.at(17);
    real.most_laps = 27;
    f1::prepare(real);
    for (const char* code : {"NOR", "VER", "GAS"}) {
        const int car = real.car(code);
        const f1::Candidates now = f1::choose_plans(real, car, f1::kBestTyres, f1::kWithinReach);
        const std::vector<double> lost = losses(real, car, now.goal, now.plans);
        const double most = *std::max_element(lost.begin(), lost.end());
        expect(now.plans.back().stops[0].lap == 17 + 27 - real.race.cars[car].age && most < 1.0,
               "Spain 2024 with 27 laps for a set, %s: the last stop is on lap %d, and all are within %.2f points of the best", code,
               now.plans.back().stops[0].lap, most);
    }
}

void test_real_race() {
    std::printf("Spain 2024, after lap 17\n");
    const f1::Snapshot s = spain(100, f1::kGreen);
    const int car = s.car("NOR");
    const std::vector<f1::Plan> usual = f1::candidate_plans(s, car, f1::kMedium);
    const std::vector<f1::Plan> chosen = f1::choose_plans(s, car, f1::kMedium, f1::kWin).plans;
    f1::Query q;
    q.race = s.race;
    q.focus = car;
    q.races = 1 << 17;
    bool same_laps = chosen.size() == usual.size();
    for (std::size_t k = 0; same_laps && k < usual.size(); ++k) {
        same_laps = chosen[k].stops[0].lap == usual[k].stops[0].lap && chosen[k].stops[0].compound == f1::kMedium;
        if (stops(chosen[k]) != stops(usual[k])) {
            q.plans.insert(q.plans.end(), {usual[k], chosen[k]});
        }
    }
    expect(same_laps, "Norris for mediums: the same laps as for the planner");
    const f1::Result r = f1::engines().back().run(q);
    double least = 1.0;
    double most = -1.0;
    for (std::size_t k = 0; k < q.plans.size(); k += 2) {
        const double gain = f1::score(r.plans[k + 1], q.races, f1::kWin) - f1::score(r.plans[k], q.races, f1::kWin);
        least = std::min(least, gain);
        most = std::max(most, gain);
    }
    expect(least > -0.005 && most > 0.05, "on %zu of them another number of stops, which wins %.1f to %.1f points more often",
           q.plans.size() / 2, 100.0 * least, 100.0 * most);

    const f1::Snapshot vsc = spain(100, f1::kVsc);
    expect(changes(f1::choose_plans(vsc, vsc.car("ZHO"), f1::kHard, f1::kWin).plans).empty(),
           "for a car that cannot win, the number of stops hardly matters. So it does not change");
}

// The tyres last 2.5 times as long as expected. So hards are the best for a stop now, and softs for one after lap 40. The
// planner has only one answer for all laps, and behind a safety car it is wrong.
void test_real_tyres() {
    std::printf("Spain 2024, which tyres for which lap\n");
    const struct {
        f1::Phase phase;
        const char* code;
        f1::Goal goal;
    } situations[] = {{f1::kGreen, "VER", f1::kWin}, {f1::kSafetyCar, "STR", f1::kTopTen}, {f1::kVsc, "RIC", f1::kPlace}};
    for (const auto& now : situations) {
        const f1::Snapshot s = spain(40, now.phase);
        const int car = s.car(now.code);
        const std::vector<f1::Plan> chosen = f1::choose_plans(s, car, f1::kBestTyres, now.goal).plans;
        const std::vector<double> lost = losses(s, car, now.goal, chosen);
        const std::vector<double> usual =
            losses(s, car, now.goal, f1::choose_plans(s, car, f1::next_compound(s, car), now.goal).plans);
        const double most = *std::max_element(lost.begin(), lost.end());
        expect(chosen[0].stops[0].compound == f1::kHard && chosen[35].stops[0].compound == f1::kSoft && most < 1.0 && usual[0] > 2.0,
               "%s (%s), %s: every choice within %.2f points of the best; the planner's tyres lose %.1f", now.code,
               f1::to_string(now.goal), f1::to_string(now.phase), most, usual[0]);
    }

    // If they last much shorter, what is good for wins is not good enough for the points.
    const f1::Snapshot s = spain(170, f1::kGreen);
    const int car = s.car("VER");
    const std::vector<double> lost = losses(s, car, f1::kTopTen, f1::choose_plans(s, car, f1::kBestTyres, f1::kTopTen).plans);
    const double most = *std::max_element(lost.begin(), lost.end());
    expect(most < 1.0, "the leader, if only the top 10 count: within %.2f points", most);
}

// By itself, the choice takes hards for most laps and mediums for some.
void test_sets() {
    std::printf("Spain 2024, with the tyres that are left\n");
    f1::Snapshot s = f1::load_race(f1::find_race("2024_spain")).after_lap.at(17);
    expect(f1::choose_plans(s, s.car("HAM"), f1::kMedium, f1::kTopTen).plans.empty() &&
               !f1::choose_plans(s, s.car("HAM"), f1::kHard, f1::kTopTen).plans.empty(),
           "no answer for mediums if none are left, although the car may go to the end");
    const int leclerc = s.car("LEC");  // not the first car of the file, whose sets are others
    const auto car = static_cast<std::size_t>(leclerc);
    const auto stops_for = [&](int next, int asked = f1::kBestTyres) {
        const std::vector<f1::Plan> plans = f1::choose_plans(s, leclerc, asked, f1::kPodium).plans;
        return static_cast<int>(
            std::count_if(plans.begin(), plans.end(), [&](const f1::Plan& plan) { return plan.stops[0].compound == next; }));
    };
    const int mediums = stops_for(f1::kMedium);
    s.sets[car][f1::kMedium] = {20, 20};
    f1::prepare(s);
    expect(mediums > 5 && stops_for(f1::kMedium) == 0 && stops_for(f1::kMedium, f1::kMedium) > 40,
           "%d stops for new mediums, none for those that have done 20 laps, unless they are asked for", mediums);
    const int hards = stops_for(f1::kHard);
    s.sets[car][f1::kHard] = {f1::kNoSet, f1::kNoSet};
    f1::prepare(s);
    expect(hards > 20 && stops_for(f1::kHard) == 0 && f1::choose_plans(s, leclerc, f1::kHard, f1::kPodium).plans.empty(),
           "%d for hards, and none at all if there are none left", hards);

    // The later stops, too: if the tyres wear a third faster, how many plans have two sets of hards?
    for (int& ms : s.race.tyre_wear_ms) {
        ms = ms * 4 / 3;
    }
    const auto two_sets = [&](int second, int others) {
        s.sets[car] = {{{others, others}, {others, others}, {0, second}}};
        f1::prepare(s);
        const std::vector<f1::Plan> plans = f1::choose_plans(s, leclerc, f1::kHard, f1::kPodium).plans;
        const auto twice = std::count_if(plans.begin(), plans.end(), [](const f1::Plan& plan) { return stops(plan) > 1; });
        return std::make_pair(plans.size(), static_cast<int>(twice));
    };
    const auto have = two_sets(0, 20), one = two_sets(f1::kNoSet, f1::kNoSet);
    expect(have.second > 5 && one.first == have.first && one.second == 0,
           "%d plans with a second set of hards, and none if there is only one set and nothing else", have.second);
}

// One more stop is better before some lap, and none after it. On the laps around that one, both are about as good. In these
// situations, a trial with fewer races takes the wrong one, or a trial with some other mistake.
void test_close_calls() {
    std::printf("Spain 2024, around the lap where the number of stops changes\n");
    const struct {
        int wear;
        f1::Phase phase;
        const char* code;
        f1::Compound compound;
        f1::Goal goal;
    } situations[] = {{100, f1::kGreen, "NOR", f1::kHard, f1::kWin},
                      {80, f1::kGreen, "NOR", f1::kMedium, f1::kWin},
                      {80, f1::kSafetyCar, "OCO", f1::kSoft, f1::kTopTen},
                      {100, f1::kSafetyCar, "PIA", f1::kHard, f1::kTopTen},
                      {80, f1::kVsc, "HAM", f1::kHard, f1::kTopTen},
                      {125, f1::kVsc, "STR", f1::kSoft, f1::kPlace}};
    for (const auto& now : situations) {
        const f1::Snapshot s = spain(now.wear, now.phase);
        const int car = s.car(now.code);
        const std::vector<f1::Plan> chosen = f1::choose_plans(s, car, now.compound, now.goal).plans;
        const std::vector<std::size_t> change = changes(chosen);
        if (change.size() != 1 || change[0] < 2) {
            expect(false, "%s: the number of stops changes once, on the third lap or later", now.code);
            continue;
        }
        f1::Query q;
        q.race = s.race;
        q.focus = car;
        q.races = 1 << 17;
        for (std::size_t k = change[0] - 2; k < change[0] + 2; ++k) {
            const int lap = chosen[k].stops[0].lap;
            const int other = stops(chosen[k < change[0] ? change[0] : change[0] - 1]) - 1;
            q.plans.insert(q.plans.end(), {chosen[k], {{{lap, now.compound}}}});
            std::copy_n(s.planner(car).after_stop(other, lap, now.compound, true).plan.stops, other, q.plans.back().stops + 1);
        }
        const std::vector<f1::Tally> tallies = f1::engines().back().run(q).plans;
        double least = 100.0;
        for (std::size_t k = 0; k < tallies.size(); k += 2) {
            const double mine = f1::score(tallies[k], q.races, now.goal);
            least = std::min(least, mine - f1::score(tallies[k + 1], q.races, now.goal));
        }
        const bool places = now.goal == f1::kPlace;
        expect(least > (places ? -0.05 : -0.005),
               "%s (%s), lap %d: just before and after it, the other number is worse by %.2f %s or more", now.code,
               f1::to_string(now.goal), chosen[change[0]].stops[0].lap, places ? least : 100.0 * least,
               places ? "places" : "points");
    }
}

}  // namespace

int main() {
    return testing::run_all(test_score, test_traffic, test_tyres, test_wrong_planner, test_advice, test_other_wear, test_judge,
                            test_rules, test_special_rules, test_real_race, test_real_tyres, test_sets, test_close_calls);
}
