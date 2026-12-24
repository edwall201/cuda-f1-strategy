// Reading race files, and the plans that are made from them.
#include <algorithm>
#include <array>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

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

lap 10
phase green 0
tyre SOFT 0 100 20
tyre MEDIUM 200 60 30
tyre HARD 400 40 40
wear_cases SOFT 90 100 130
wear_cases HARD 30 50 40
car NOR 1500 SOFT 10 1 -200 90 1300
car VER 0 MEDIUM 4 2 -100 80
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
raced NOR 2 23 MEDIUM 37 S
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
}

void test_what_happened() {
    std::printf("What happened in the race\n");
    const auto raced = read(kFile).raced;
    expect(raced.size() == 3 && raced[0].code == "NOR" && raced[0].place == 2 && raced[0].stops.size() == 2 &&
               raced[0].stops[1].lap == 37 && raced[0].stops[1].compound == f1::kSoft,
           "the place and the stops");
    expect(raced.size() == 3 && raced[1].place == 0 && raced[1].stops.empty() && raced[2].stops.size() == 1 &&
               raced[2].stops[0].compound == -1,
           "a car that did not finish, and tyres that nobody knows");

    std::string windows;
    for (const char* c = kFile; *c != '\0'; ++c) {
        windows += *c == '\n' ? "\r\n" : std::string(1, *c);
    }
    const f1::RaceFile file = read(windows);
    expect(file.title == "A Race for Testing" && file.after_lap.size() == 2 && file.raced.size() == 3, "line ends from Windows");
}

void test_mistakes() {
    std::printf("Mistakes\n");
    expect(error_of(with("30 SOFT", "30")) == "test:42: the line ends too early", "a stop without tyres");
    expect(error_of(with("30 SOFT", "30 WET")) == "test:42: expected up to three times a lap and a compound",
           "a stop for tyres that the simulator does not have");
    expect(error_of(with("tyre SOFT 0", "tyre SOFTER 0")) == "test:24: unknown compound SOFTER", "an unknown compound");
    expect(error_of(with("car NOR 1500", "car NOR fast")) == "test:29: not a number: fast", "a word for a number");
    for (const char* wear : {"30 50", "30 50 40 60", "30 50 -1", "30 50 256"}) {
        expect(error_of(with("30 50 40", wear)) == "test:28: expected as many numbers for each compound, from 0 to 255",
               "wear cases %s", wear);
    }
    expect(error_of(with("spans 500 200 300", "spans 500 200")) == "test:18: the line ends too early", "a missing number");
    expect(error_of(with("sc_catch", "sc_cach")) == "test:16: unknown item, or one that belongs after a lap: sc_cach",
           "an unknown item");
    expect(error_of(with("1:1000", "1:40000")) == "test:6: value out of range in a table", "a value that is too large");
    expect(!error_of(with("car VER 0", "car VER -5")).empty(), "a race that breaks the limits of the rules");
    expect(error_of(with("laps 40", "laps 800")) == "test:5: a race has 1 to 80 laps", "a race that is too long");
    expect(error_of(with("lap 11", "lap 40")) == "test:33: the race has 40 laps", "a lap after which nothing is left");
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
    return testing::run_all(test_values, test_tables, test_later_lap, test_what_happened, test_mistakes, test_last_laps, test_candidates);
}
