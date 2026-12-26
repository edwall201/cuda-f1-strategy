// Reading race files, and the plans that are made from them.
#include <algorithm>
#include <array>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "f1/engine.h"
#include "f1/race_file.h"
#include "testing.h"

using testing::expect;

namespace {

const char* const kFile = R"(# a comment
race test_race
title A Race for Testing
date 2024-06-23
laps 40
pit_delay 0:0 0.5:0 1:1000
plan_shift -1:1 0:2 1:1
sc_laps 3:1
vsc_laps 1:1
lap_noise 0:-100 1:100
pass 0:0 0.25:1000 0.25:30000 1:30000  # a jump
pit_loss 20000 12000 14000
follow_gap 700 700 500
wake 4000 38
stop_window 0 5 10
sc_catch 17000
cover 4000 8
spans 500 200 300
per_retirement 40 20
stop_cost 25000
used_tyres 127

lap 10
phase green 0
tyre SOFT 0 100 20
tyre MEDIUM 200 60 30
tyre HARD 400 40 40
wear_cases SOFT 90 100 130
wear_cases HARD 30 50 40
car NOR 1500 SOFT 10 1 -200 90 1300
car VER 0 MEDIUM 4 2 -100 80
sets NOR 1 3 0 5 21 99
car SAR out

lap 11
phase sc 2
stop_cost 60000
pit_loss 21000 12000 14000
tyre SOFT 0 100 20
tyre MEDIUM 200 60 30
tyre HARD 400 40 40
car NOR 1600 S 11 1 -200 90
car VER 0 M 5 2 -100 80
stops VER 20 HARD 30 SOFT
raced NOR 2 23 MEDIUM 37 S:4
raced VER out
raced SAR 3 5 UNKNOWN
)";

f1::RaceFile read(const std::string& text) {
    std::istringstream in(text);
    return f1::read_race(in, "test");
}

std::string error_of(const std::string& text) {
    try {
        read(text);
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return "";
}

std::string with(const std::string& from, const std::string& to) {
    std::string text = kFile;
    text.replace(text.find(from), from.size(), to);
    return text;
}

void test_values() {
    std::printf("Values\n");
    const f1::RaceFile file = read(kFile);
    expect(file.name == "test_race" && file.title == "A Race for Testing" && file.date == "2024-06-23" &&
               file.laps == 40 && file.after_lap.size() == 2,
           "name, title, date, distance and two laps");
    const f1::Snapshot& s = file.after_lap.at(10);
    const f1::Race& race = s.race;
    expect(race.num_cars == 3 && race.lap == 10 && race.laps == 40 && s.car("VER") == 1 && s.car("XYZ") == -1,
           "three cars after lap 10");
    expect(race.cars[0].gap_ms == 1500 && race.cars[0].compound == f1::kSoft && race.cars[0].age == 10 &&
               race.cars[0].pace_sd_ms == 90 && race.cars[1].pace_ms - race.cars[0].pace_ms == 100 && race.cars[2].out,
           "gap, tyres and pace of the cars");
    expect(!s.two_compounds[0] && s.two_compounds[1], "who has used two compounds");
    const int used[f1::kCompounds][2] = {{50, 149}, {0, 149}, {397, 397}};
    expect(std::equal(&used[0][0], &used[0][0] + 6, &race.cars[0].used_ms[0][0]),
           "the sets that a car has left: 127 / 256 of the wear for each lap, up to 20 of them");
    expect(std::all_of(&race.cars[1].used_ms[0][0], &race.cars[1].used_ms[0][0] + 6, [](int ms) { return ms == 0; }),
           "without such a line, they are all new");
    expect(race.cars[0].retire_span == 1300 && race.cars[1].retire_span == 500,
           "the chance to retire: its own if the line has one, otherwise that of the spans");
    expect(race.tyre_offset_ms[f1::kHard] == 400 && race.tyre_wear_ms[f1::kMedium] == 60 && race.tyre_life[f1::kSoft] == 20,
           "tyres");
    const std::vector<std::array<int, f1::kCompounds>> cases = {{90, 60, 30}, {100, 60, 50}, {130, 60, 40}};
    expect(s.wear_cases == cases && file.after_lap.at(11).wear_cases.empty(),
           "cases of the wear, as expected where the file has none");
    expect(race.pit_loss_ms[f1::kSafetyCar] == 14000 && race.follow_gap_ms[f1::kSafetyCar] == 500 &&
               race.wake_ms == 4000 && race.wake_cost == 38 && race.stop_window[f1::kVsc] == 5 &&
               race.sc_catch_ms == 17000 && race.cover_gap_ms == 4000 && race.cover_laps == 8 &&
               race.sc_span == 200 && race.vsc_span == 300 &&
               race.sc_per_retirement == 40 && race.vsc_per_retirement == 20,
           "the parameters of the rules");
}

void test_tables() {
    std::printf("Tables\n");
    const f1::Race race = read(kFile).after_lap.at(10).race;
    expect(race.lap_noise_ms[0] == -100 && race.lap_noise_ms[255] == 100 && race.lap_noise_ms[128] == 0,
           "quantiles are interpolated: %d %d %d", race.lap_noise_ms[0], race.lap_noise_ms[128], race.lap_noise_ms[255]);
    expect(race.pit_delay_ms[127] == 0 && race.pit_delay_ms[192] == 504, "piece by piece: %d", race.pit_delay_ms[192]);
    expect(race.pass_ms[63] == 992 && race.pass_ms[64] == 30000, "with jumps: %d, %d", race.pass_ms[63], race.pass_ms[64]);
    expect(std::count(std::begin(race.plan_shift), std::end(race.plan_shift), -1) == 64 &&
               std::count(std::begin(race.plan_shift), std::end(race.plan_shift), 0) == 128,
           "weights become shares of the 256 values");
}

void test_later_lap() {
    std::printf("What a lap says about itself\n");
    const f1::RaceFile file = read(kFile);
    const f1::Snapshot& first = file.after_lap.at(10);
    const f1::Snapshot& second = file.after_lap.at(11);
    expect(second.race.neutral_phase == f1::kSafetyCar && second.race.neutral_laps == 2 && second.race.num_cars == 2 &&
               second.race.neutral_left[0] == 1 && second.race.neutral_left[255] == 1,
           "a safety car that has been out for 2 laps, of the 3 that they all last");
    expect(first.stop_cost_ms == 25000 && second.stop_cost_ms == 60000 && first.race.pit_loss_ms[0] == 20000 &&
               second.race.pit_loss_ms[0] == 21000,
           "its own parameters replace the common ones, and only for that lap");
    const f1::Stop* stops = second.race.cars[1].plans[2].stops;
    expect(stops[0].lap == 20 && stops[0].compound == f1::kHard && stops[1].lap == 30 && stops[1].compound == f1::kSoft &&
               stops[2].lap == f1::kNoStop,
           "stops given for a car");
    expect(first.race.cars[0].plan_end[0] == 0, "the planner makes up for the others");

    const f1::RaceFile other = read(with("car NOR 1600 S 11 1 -200 90", "car NOR out"));
    const auto laps = [&](const char* code) { return other.laps_with(code); };
    expect(laps("VER") == std::vector<int>{10, 11} && laps("NOR") == std::vector<int>{10} && laps("SAR").empty() &&
               laps("XYZ").empty(),
           "a car is in the race until it is out");
}

void test_sets() {
    std::printf("Plans for the tyres that are left\n");
    f1::Snapshot s = read(kFile).after_lap.at(10);
    const auto next = [&](const char* laps) {
        std::string text = with("sets NOR 1 3 0 5 21 99", std::string("sets NOR ") + laps);
        return f1::next_compound(read(text).after_lap.at(10), 0);
    };
    const int best = next("0 0 0 0 0 0");
    const int other = next(best == f1::kMedium ? "0 0 12 12 0 0" : "0 0 0 0 12 12");
    expect(best != other, "%s if all are new, and %s if those have done 12 laps",
           f1::to_string(static_cast<f1::Compound>(best)), f1::to_string(static_cast<f1::Compound>(other)));

    const std::array<int, f1::kMaxStops> other_tyres = {1, 0, 1}, same_tyres = {1, 3, 21};
    expect(s.laps_done(0, {{{15, f1::kSoft}, {25, f1::kMedium}, {30, f1::kSoft}}}) == other_tyres &&
               s.laps_done(0, {{{15, f1::kSoft}, {20, f1::kSoft}, {30, f1::kHard}}}) == same_tyres,
           "a stop brings the best set, but the next best one if the last stop was for the same compound");

    // Hards that have done 20 laps cost as much as if there were none.
    const auto plans_hards = [&](const char* laps) {
        const f1::Race race = read(with("sets NOR 1 3 0 5 21 99", std::string("sets NOR ") + laps)).after_lap.at(10).race;
        int stops = 0;
        for (const f1::Plan& plan : race.cars[0].plans) {
            for (const f1::Stop& stop : plan.stops) {
                stops += stop.lap != f1::kNoStop && stop.compound == f1::kHard;
            }
        }
        return stops + (race.cars[0].sc_compound[12][0] == f1::kHard);
    };
    expect(plans_hards("20 20 20 20 20 20") > 1 && plans_hards("20 20 20 20 99 99") == 0,
           "a car without hards does not plan for them, nor take them behind a safety car");

    const f1::Car& car = s.race.cars[0];
    const f1::Car& all_new = s.race.cars[1];
    expect(car.sc_compound[15][0] == f1::kMedium && all_new.sc_compound[15][0] == f1::kHard, "also behind a safety car");
    for (int& wear : s.race.tyre_wear_ms) {
        wear /= 2;
    }
    f1::prepare(s);
    expect(car.used_ms[f1::kSoft][1] == 74 && car.used_ms[f1::kHard][0] == 198, "what they cost goes with the wear");
    s.used_tyres = 256;
    std::fill(std::begin(s.race.tyre_wear_ms), std::end(s.race.tyre_wear_ms), 255);
    f1::prepare(s);
    expect(car.used_ms[f1::kSoft][1] == 765 && car.used_ms[f1::kHard][0] == 4095, "but not beyond what the engines take");

    // The tyres for a stop that a safety car brings forward, after lap 15, by those on the car and the compounds used so far.
    const auto early = [](const char* tyres, const char* laps) {
        std::string text = with("car NOR 1500 SOFT 10 1", std::string("car NOR 1500 ") + tyres);
        text.replace(text.find("sets NOR 1 3 0 5 21 99"), 22, std::string("sets NOR ") + laps);
        const f1::Car now = read(text).after_lap.at(10).race.cars[0];
        return std::string() + "SMH"[now.sc_compound[15][0]] + "SMH"[now.sc_compound[15][1]];
    };
    const std::string now[] = {early("MEDIUM 10 2", "99 99 0 0 5 5"), early("MEDIUM 10 2", "99 99 0 0 99 99"),
                               early("SOFT 10 1", "99 99 0 0 99 99"), early("MEDIUM 10 1", "99 99 0 0 99 99"),
                               early("MEDIUM 10 2", "99 99 99 99 99 99")};
    expect(now[0] == "MH" && now[1] == "MM" && now[2] == "MM" && now[3][0] == 'M' && now[3][1] != 'M' && now[4][0] != now[4][1],
           "with sets of one compound only, a safety car brings the same tyres again, unless the car must still change: %s %s %s "
           "%s %s", now[0].c_str(), now[1].c_str(), now[2].c_str(), now[3].c_str(), now[4].c_str());
}

void test_special_rules() {
    std::printf("Rules of a single race\n");
    const auto longest = [](const f1::Snapshot& s, int c) {  // laps on one set, in any plan that the car may follow
        const f1::Car& car = s.race.cars[c];
        int most = 0;
        for (int k = 0; k <= f1::kMaxStops; ++k) {
            if (car.plan_end[k] == (k == 0 ? 0 : car.plan_end[k - 1])) {
                continue;
            }
            int began = s.race.lap - car.age;
            const auto before = s.laps_done(c, car.plans[k]);
            for (int i = 0; i < f1::kMaxStops && car.plans[k].stops[i].lap != f1::kNoStop; ++i) {
                most = std::max(most, car.plans[k].stops[i].lap - began);
                began = car.plans[k].stops[i].lap - before[static_cast<std::size_t>(i)];
            }
            most = std::max(most, s.race.laps - began);
        }
        return most;
    };
    for (const char* choice : {"", "stop_choice 9000 38000 11000\n"}) {
        const auto after_10 = [&](const std::string& common, const std::string& more) {
            std::string text = with("lap 10\n", choice + common + "lap 10\n");
            text.insert(text.find("car SAR"), more);
            return read(text).after_lap.at(10);
        };
        const f1::Snapshot usual = after_10("", ""), limited = after_10("most_laps 14\n", "");
        expect(longest(usual, 0) > 14 && longest(usual, 1) > 14 && longest(limited, 0) <= 14 && longest(limited, 1) <= 14 &&
                   limited.rules_for(1).most_laps == 14,
               "with 14 laps for a set, no plan has more: %d and %d, not %d and %d", longest(limited, 0), longest(limited, 1),
               longest(usual, 0), longest(usual, 1));
        const f1::Snapshot two = after_10("", "least_stops VER 2\n");
        const auto fewest = [](const f1::Car& car) {
            int k = 0;
            while (car.plan_end[k] == 0) {
                ++k;
            }
            return std::count_if(std::begin(car.plans[k].stops), std::end(car.plans[k].stops),
                                 [](const f1::Stop& stop) { return stop.lap != f1::kNoStop; });
        };
        expect(fewest(usual.race.cars[1]) < 2 && fewest(two.race.cars[1]) == 2 && two.rules_for(1).least_stops == 2 &&
                   std::equal(std::begin(two.race.cars[0].plan_end), std::end(two.race.cars[0].plan_end),
                              usual.race.cars[0].plan_end),
               "a car that has to stop twice does, and the others do what they did");
        const f1::Snapshot alike = after_10("", "sets NOR 0 0 0 0 0 0\nleast_stops VER 2\n");
        expect(fewest(alike.race.cars[0]) < 2 && fewest(alike.race.cars[1]) == 2, "also if both have the same tyres left");
    }

    f1::Snapshot s = read(with("lap 10\n", "most_laps 14\nlap 10\n")).after_lap.at(10);
    const auto plans = f1::candidate_plans(s, 1, f1::kHard);  // on tyres that have done 4 laps
    expect(plans.front().stops[0].lap == 11 && plans.back().stops[0].lap == 20, "to compare, there are only stops until then");
    s.race.cars[1].age = 30;
    expect(f1::candidate_plans(s, 1, f1::kHard).size() == 1, "or only one on the next lap, if they have done more already");
    s.race.cars[1].age = 1;
    s.race.lap = 28;
    expect(f1::candidate_plans(s, 1, f1::kHard).size() == 12, "near the finish, they may stay on");
    s.least_stops = {0, 1, 0};
    expect(f1::candidate_plans(s, 1, f1::kHard).size() == 11, "but not if the car has to stop once more");

    int too_few = 0;
    for (s.race.lap = 26; s.race.lap < 34; ++s.race.lap) {  // later, there is no plan for that any more
        s.least_stops = {0, 2, 0};
        f1::prepare(s);
        f1::Query q;
        q.race = s.race;
        q.plans = {{}};
        for (int race = 0; race < 50; ++race) {
            const auto laps = f1::replay(q, 0, race);
            const auto stops = std::count_if(laps.begin(), laps.end(), [](const f1::LapRecord& lap) { return lap.stopped[1]; });
            too_few += stops < 2 && laps.back().time[1] < f1::kOutTime;
        }
    }
    expect(too_few == 0, "a rival that still has to stop twice does so, even in the last laps: %d times not", too_few);
    s.least_stops = {0, 1, 0};
    f1::prepare(s);
    expect(s.race.firm == 0, "and is free again after the first of them");

    expect(error_of(with("lap 10\n", "most_laps 0\nlap 10\n")) == "test:23: expected at least one lap", "no laps at all");
    expect(error_of(with("car SAR", "least_stops SAR 1\ncar SAR")) == "test:33: no car SAR above this line",
           "stops of a car that comes later");
    for (const char* number : {"4", "-1"}) {
        const std::string line = std::string("least_stops VER ") + number + "\ncar SAR";
        expect(error_of(with("car SAR", line.c_str())) == "test:33: expected a number from 0 to 3", "%s stops", number);
    }
}

void test_just_pitted() {
    std::printf("What if a car had just pitted\n");
    const auto after = [](int lap, const std::string& codes, const std::string& text = kFile) {
        f1::Snapshot s = read(text).after_lap.at(lap);
        f1::just_pitted(s, codes);
        return s;
    };
    const auto stops = [](const f1::Car& car, int lap) {  // on this lap, in some plan that it may follow
        return std::any_of(std::begin(car.plans), std::end(car.plans), [&](const f1::Plan& p) { return p.stops[0].lap == lap; });
    };
    const int loss = 20000 + 4;  // the fastest stop and half of the delays
    const f1::Snapshot one = after(10, "VER"), both = after(10, "NOR,VER,NOR");
    const f1::Car &nor = one.race.cars[0], &ver = one.race.cars[1];
    expect(nor.gap_ms == 0 && ver.gap_ms == loss - 1500, "the leader falls behind the second car: %d", ver.gap_ms);
    expect(ver.compound == f1::kHard && ver.age == 0 && one.sets[1][f1::kHard] == std::array{0, f1::kNoSet} &&
               one.sets[1][f1::kMedium] == std::array{0, 0},
           "on the hards, which are best for the 30 laps to go, and then it has one set less");
    expect(nor.compound == f1::kSoft && nor.age == 10 && !one.two_compounds[0], "the other one stays as it was");
    expect(both.race.cars[1].gap_ms == 0 && both.race.cars[0].gap_ms == 1500, "both of them, and nobody twice: the gap stays");
    expect(both.race.cars[0].compound == f1::kMedium && both.two_compounds[0] &&
               both.sets[0][f1::kMedium] == std::array{5, f1::kNoSet},
           "mediums for the one that has only old hards, and that is its second compound");

    std::string text = kFile;
    text.replace(text.find("sets NOR 1 3 0 5 21 99"), 22, "sets NOR 1 3 5 7 21 99");
    const f1::Snapshot used = after(10, "NOR", text);
    expect(used.race.cars[0].compound == f1::kMedium && used.race.cars[0].age == 5 &&
               used.sets[0][f1::kMedium] == std::array{7, f1::kNoSet},
           "used tyres are as old as they are");
    text.replace(text.find("sets NOR 1 3 5 7 21 99"), 22, "sets NOR 99 99 99 99 99 99");
    expect(after(10, "NOR", text).race.cars[0].age == 20, "a car without any gets worn ones");

    text = with("tyre SOFT 0 100 20\ntyre MEDIUM 200 60 30\ntyre HARD 400 40 40\nwear_cases",
                "tyre SOFT 0 1 90\ntyre MEDIUM 2000 60 30\ntyre HARD 4000 40 40\nwear_cases");
    const f1::Snapshot again = after(10, "NOR", text);
    text.insert(text.find("lap 10\n"), "stop_choice 900000 0 11000\n");
    const f1::Snapshot once = after(10, "NOR", text);
    expect(again.race.cars[0].compound == f1::kSoft && !again.two_compounds[0],
           "softs again if the others are much slower, and then it still needs a second compound");
    expect(once.race.cars[0].compound == f1::kMedium && once.two_compounds[0], "but not if teams hate to stop once more for that");

    const f1::Snapshot behind = after(11, "NOR");
    expect(behind.race.cars[0].gap_ms == 1600 + 14000 + 4, "less is lost behind the safety car: %d", behind.race.cars[0].gap_ms);
    f1::Snapshot now = read(kFile).after_lap.at(11);
    now.race.neutral_laps = 0;
    f1::just_pitted(now, "NOR");
    expect(now.race.cars[0].gap_ms == 1600 + 21000 + 4, "but not when it has only just come out: %d", now.race.cars[0].gap_ms);
    expect(stops(read(kFile).after_lap.at(11).race.cars[1], 20) && !stops(after(11, "VER").race.cars[1], 20),
           "the stops that the file gives are forgotten");

    text = kFile;
    text.insert(text.find("car SAR"), "least_stops VER 2\n");
    expect(after(10, "VER", text).least_stops[1] == 1 && after(10, "VER").least_stops[1] == 0,
           "it is one of the stops that it has to make");

    const auto as_it_was = [&](const std::string& codes) {
        const f1::Snapshot was = read(kFile).after_lap.at(10), is = after(10, codes);
        return is.race.cars[0].gap_ms == was.race.cars[0].gap_ms && is.race.cars[1].gap_ms == 0 && is.sets == was.sets &&
               is.race.cars[2].out;
    };
    expect(as_it_was("") && as_it_was("SAR"), "nobody, or one that has retired: nothing changes");
    f1::Snapshot some = read(kFile).after_lap.at(10);
    expect(f1::just_pitted(some, "SAR,VER,NOR,VER") == "VER,NOR" && f1::just_pitted(some, "SAR").empty(), "it says who did");
    std::string error;
    try {
        after(10, "VER,XYZ");
    } catch (const std::invalid_argument& e) {
        error = e.what();
    }
    expect(error == "XYZ is not in the race", "a car that there is not: %s", error.c_str());
}

void test_what_happened() {
    std::printf("What happened in the race\n");
    const auto raced = read(kFile).raced;
    expect(raced.size() == 3 && raced[0].code == "NOR" && raced[0].place == 2 && raced[0].stops.size() == 2 &&
               raced[0].stops[1].lap == 37 && raced[0].stops[1].compound == f1::kSoft &&
               raced[0].laps_done == std::vector<int>{0, 4},
           "the place, the stops, and what the tyres had done before");
    expect(raced.size() == 3 && raced[1].place == 0 && raced[1].stops.empty() && raced[2].stops.size() == 1 &&
               raced[2].stops[0].compound == -1,
           "a car that did not finish, and tyres that nobody knows");

    std::string windows;
    for (const char* c = kFile; *c != '\0'; ++c) {
        windows += *c == '\n' ? "\r\n" : std::string(1, *c);
    }
    const f1::RaceFile file = read(windows);
    expect(file.title == "A Race for Testing" && file.after_lap.size() == 2 && file.raced.size() == 3, "line ends from Windows");
    const f1::RaceFile finer = read(with("car NOR 1500", "car NOR 1499.7"));
    expect(finer.after_lap.at(10).race.cars[0].gap_ms == 1500, "times are rounded to milliseconds");
}

void test_mistakes() {
    std::printf("Mistakes\n");
    expect(error_of(with("30 SOFT", "30")) == "test:44: the line ends too early", "a stop without tyres");
    expect(error_of(with("30 SOFT", "30 WET")) == "test:44: expected up to three times a lap and a compound",
           "a stop for tyres that the simulator does not have");
    expect(error_of(with("37 S:4", "37 S:")) == "test:45: not a number: ", "or for used ones without their laps");
    expect(error_of(with("tyre SOFT 0", "tyre SOFTER 0")) == "test:25: unknown compound SOFTER", "an unknown compound");
    expect(error_of(with("car NOR 1500", "car NOR fast")) == "test:30: not a number: fast", "a word for a number");
    for (const char* wear : {"30 50", "30 50 40 60", "30 50 -1", "30 50 256"}) {
        expect(error_of(with("30 50 40", wear)) == "test:29: expected as many numbers for each compound, from 0 to 255",
               "wear cases %s", wear);
    }
    expect(error_of(with("0 5 21 99", "0 5 21")) == "test:32: the line ends too early", "a set that is missing");
    expect(error_of(with("0 5 21 99", "5 0 21 99")) ==
               "test:32: expected the laps of the two best sets of each compound, the best one first",
           "sets in the wrong order");
    expect(error_of(with("sets NOR", "sets SAR")) == "test:32: no car SAR above this line", "sets of a car that comes later");
    expect(error_of(with("used_tyres 127", "used_tyres 257")) == "test:21: expected a number from 0 to 256", "worse than wear");
    expect(error_of(with("spans 500 200 300", "spans 500 200")) == "test:18: the line ends too early", "a missing number");
    expect(error_of(with("sc_catch", "sc_cach")) == "test:16: unknown item, or one that belongs after a lap: sc_cach",
           "an unknown item");
    expect(error_of(with("1:1000", "1:40000")) == "test:6: value out of range in a table", "a value that is too large");
    expect(error_of(with("laps 40", "laps 5000000000")) == "test:5: out of range: 5000000000" &&
               error_of(with("37 S:4", "37 S:1e9")) == "test:45: out of range: 1e9" &&
               error_of(with("car VER 0", "car VER -1e9")) == "test:31: out of range: -1e9",
           "one that is far too large");
    expect(!error_of(with("car VER 0", "car VER -5")).empty(), "a race that breaks the limits of the rules");
    expect(error_of(with("tyre SOFT 0 100 20\ntyre MEDIUM 200 60 30\ntyre HARD 400 40 40\nwear_cases",
                         "tyre SOFT 0 100 20\ntyre MEDIUM 200 9999999 30\ntyre HARD 400 40 40\nwear_cases")) ==
                   "test, lap 10: race: tyre wear must be in [0, 256)" &&
               error_of(with("2 -100 80\nsets", "2 -100 9999999\nsets")) == "test, lap 10: race: a car could lose too much time",
           "or would overflow in the plans that are made before that is checked");
    expect(error_of(with("laps 40", "laps 800")) == "test:5: a race has 1 to 80 laps", "a race that is too long");
    expect(error_of(with("lap 11", "lap 40")) == "test:35: the race has 40 laps", "a lap after which nothing is left");
}

void test_last_laps() {
    std::printf("The last laps\n");
    for (const char* choice : {"", "stop_choice 9000 38000 11000\n"}) {
        for (const int lap : {33, 35, 37, 38, 39}) {
            std::string text = with("lap 10\n", choice + ("lap " + std::to_string(lap)) + "\n");
            text.resize(text.find("lap 11\n"));
            const f1::Snapshot s = read(text).after_lap.at(lap);
            const f1::Car& car = s.race.cars[0];  // has only used softs
            bool stops_in_time = true;
            for (int k = 0; k <= f1::kMaxStops; ++k) {
                if (car.plan_end[k] > (k == 0 ? 0 : car.plan_end[k - 1])) {
                    bool changes = false;
                    for (const f1::Stop& stop : car.plans[k].stops) {
                        changes = changes || (stop.lap < 40 && stop.compound != f1::kSoft);
                    }
                    stops_in_time = stops_in_time && changes;
                }
            }
            expect(stops_in_time == (lap < 39), "%s lap %d: a car that must still change compound %s", *choice ? "by chance," : "best plan,",
                   lap, lap < 39 ? "does" : "cannot any more, and goes on");
        }
    }
}

void test_candidates() {
    std::printf("Candidates\n");
    const f1::Snapshot s = read(kFile).after_lap.at(10);
    const auto same = f1::candidate_plans(s, 0, f1::kSoft);  // has only used softs
    const bool all_change = std::all_of(same.begin(), same.end(), [](const f1::Plan& p) {
        return std::any_of(std::begin(p.stops), std::end(p.stops),
                           [](const f1::Stop& stop) { return stop.lap != f1::kNoStop && stop.compound != f1::kSoft; });
    });
    expect(!same.empty() && all_change, "every plan of a car on its first compound uses a second one");
    const auto free = f1::candidate_plans(s, 1, f1::kHard);  // has used two
    expect(free.size() == 30 && free.front().stops[0].lap == 11 && free[28].stops[0].lap == 39 &&
               free.back().stops[0].lap == f1::kNoStop,
           "one plan for each lap from the next to the last but one, and one without a stop");
}

}  // namespace

int main() {
    return testing::run_all(test_values, test_tables, test_later_lap, test_sets, test_special_rules, test_just_pitted,
                            test_what_happened, test_mistakes, test_last_laps, test_candidates);
}
