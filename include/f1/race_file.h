// The files that calibrate/fit.py writes: the parameters of one race, and the state of the cars after some of its laps.
//
// Text, one item per line, # starts a comment. Times are in milliseconds.
//   race 2024_spain                 the name; then title, date and laps
//   lap_noise 0:-1200 0.5:0 1:1200  a table by its quantiles, linear in between; also pass and pit_delay
//   sc_laps 3:9 4:6 5:1             a table by value:weight; also vsc_laps and plan_shift
//   pit_loss 22400 14000 30000      by phase: green, virtual safety car, safety car; also follow_gap and stop_window
//   stop_cost, sc_catch, cover (gap, laps), spans (retirement, safety car, VSC), per_retirement (safety car, VSC)
//   wake 4000 38                    how far dirty air reaches; and of 256, what every ms closer than that costs
//   used_tyres 154                  of 256: what each lap before the race makes tyres slower, against a lap in the race
//   most_laps 25                    optional, a rule of this race: no set of tyres may do more, with those before the race
//   raced NOR 2 23 MEDIUM 47 SOFT:3 optional: what happened in the end, the place (or out), and for each stop the lap and
//                                   the tyres, with the laps that they had done before
// and for every lap that a simulation can start from:
//   lap 17
//   phase green 0                   or vsc or sc, and the laps it has lasted
//   tyre SOFT 0 101 25              offset, wear per lap, longest stint
//   wear_cases SOFT 62 88 101 133   optional: versions of the wear that are all as likely; the n-th ones belong together
//   car NOR 5104 SOFT 17 1 0 90 900 gap to the leader, tyres, their age, compounds used, pace, its uncertainty; and
//                                   optional: this car's own span for a retirement
//   car SAR out
//   sets NOR 3 3 0 9 0 99           optional: how many laps the best two sets of softs, of mediums and of hards have done
//                                   that this car still has; 99: there is none. Without this line, they are all new
//   least_stops NOR 2               optional, a rule of this race: so many stops the car still has to make at least
//   stops NOR 23 MEDIUM 47 SOFT     optional: instead of what the planner expects of this car
#pragma once

#include <array>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "f1/planner.h"
#include "f1/race.h"

namespace f1 {

struct Snapshot {
    Race race;  // what the cars may do is filled in by the planner
    std::vector<std::string> codes;  // by car: "NOR"
    std::vector<bool> two_compounds;  // by car: has already used two compounds
    std::vector<bool> given_plan;  // by car: its stops are in the file
    std::vector<SetsLeft> sets;  // by car
    int most_laps = SpecialRules().most_laps;
    std::vector<int> least_stops;  // by car, from here on
    int used_tyres = 256;  // of 256: what a lap before the race makes tyres slower, against a lap in the race
    int stop_cost_ms = 0;
    std::vector<std::array<int, kCompounds>> wear_cases;  // for race.tyre_wear_ms, to see what depends on it
    // Teams do not always go for the plan with the least time. They count something on top of each stop, more of it the
    // later in the race, and the chance of a plan falls by a factor e with every stop_spread_ms that it costs more. 0:
    // always the best plan.
    int stop_extra_ms = 0;  // at half distance
    int stop_extra_rise_ms = 0;  // from the start to the finish
    int stop_spread_ms = 0;

    int car(const std::string& code) const;  // -1 when there is no such car
    SpecialRules rules_for(int car) const;
    Planner planner(int car) const;
    bool has_set(int car, int compound) const;
    // The laps that the tyres of each stop of a plan have done before it: the best set, or the next best one if the stop
    // before was for the same compound.
    std::array<int, kMaxStops> laps_done(int car, const Plan& plan) const;
    int stop_extra(int lap) const;
};

// What a car did in the real race. The simulator does not use it.
struct Raced {
    std::string code;
    int place = 0;  // 0: it did not finish
    std::vector<Stop> stops;  // compound -1: unknown
    std::vector<int> laps_done;  // by stop: by its tyres before it
};

struct RaceFile {
    std::string name;
    std::string title;
    std::string date;
    int laps = 0;
    std::vector<Raced> raced;
    std::map<int, Snapshot> after_lap;

    std::vector<int> laps_with(const std::string& code) const;  // those of after_lap in which this car is still in the race
};

// Throws std::runtime_error with the line of the first mistake.
RaceFile load_race(const std::filesystem::path& path);
RaceFile read_race(std::istream& in, const std::string& path);  // path: for the messages

// Fills in what follows from the rest: what the cars may do and on which tyres, and how long the safety car that is out may
// still last. load_race() has done this; it is needed again after a change of a parameter. Throws
// std::invalid_argument when a value is out of range.
void prepare(Snapshot& s);

// What if these cars ("VER,LEC") had just pitted, at the end of the current lap? Each loses the usual time for that and gets
// the tyres that the planner finds best. Returns those that did: cars that are out of the race do not. Throws
// std::invalid_argument for one that there is not.
std::string just_pitted(Snapshot& s, const std::string& codes);

// The plans to compare for one car: a stop at the end of each lap from the next one on for tyres of this compound,
// followed by what the planner finds best. The last plan is to stay out to the finish. Plans that would end the race
// on a single compound, which the regulations forbid, are left out. choose_plans() in choice.h knows the traffic too.
std::vector<Plan> candidate_plans(const Snapshot& s, int car, int compound);

// The tyres that the best plan for a car changes to at its next stop. The planner is the one for this car.
int next_compound(const Snapshot& s, const Planner& planner, int car);
inline int next_compound(const Snapshot& s, int car) { return next_compound(s, s.planner(car), car); }

// The race file with this name: races/laps/<name>.txt, which has every lap, or else races/<name>.txt. A path to a file
// is returned as it is.
std::filesystem::path find_race(const std::string& name);

const char* to_string(Compound c);
const char* to_string(Phase p);
int parse_compound(const std::string& name);  // SOFT, MEDIUM, HARD or their first letters; -1 for anything else

}  // namespace f1
