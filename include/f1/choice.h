// Which plans to compare for a stop on each lap to come: for which tyres, and how many stops should follow that one?
//
// The planner has an answer for a car that is alone on the track. Among the others it can be far off: one more stop may give
// away a place that cannot be won back, or be the only way past a slower car. So every compound with every number of later
// stops is tried in a short simulation, and the way on that serves the goal best is kept.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "f1/engine.h"
#include "f1/race_file.h"

namespace f1 {

// What counts for the car: a win, a place among the first three or ten, or the mean finishing place. kWithinReach stands
// for the first of these that some plan reaches in 3% of the races, or else for the mean place.
enum Goal { kWin, kPodium, kTopTen, kPlace, kWithinReach };

const char* to_string(Goal goal);  // win, podium, top10, place or auto
int parse_goal(const std::string& name);  // -1 for anything else

// How well the races went for the goal: the chance to reach it, or minus the mean place.
double score(const Tally& tally, long long races, Goal goal);

// Instead of a compound: for each lap the one that serves the goal best.
constexpr int kBestTyres = -1;

struct Candidates {
    Goal goal;  // what kWithinReach stood for
    std::vector<Plan> plans;  // for the same laps as those of candidate_plans(), but with the best way on for each
};

// Simulates a few thousand races for each way on. The compound is that of the next stop; the car needs a set of it.
Candidates choose_plans(const Snapshot& s, int car, int compound, Goal goal);

// Which of these plans to advise: the best one, or the first one if waiting for the best gains less than half a
// percentage point, or 0.05 places.
std::size_t advised(const std::vector<Tally>& plans, long long races, Goal goal);

// What a stop is worth, and what else there is, all as score() has it. A value is missing if there is no such plan: the rules do
// not allow it, the car has no such tyres left, or the lap is over.
struct Judgement {
    Plan best_plan;  // for the compound that was asked for, or with kBestTyres for any
    std::optional<double> best;
    std::optional<double> same_lap;  // the best that a stop on the same lap gives
    std::optional<double> stop;  // the stop itself, with the best ones after it
};

// Judges one stop (on lap kNoStop: none) for a goal other than kWithinReach. Its tyres may be kBestTyres. That takes far fewer
// races than the chances for every lap: a plan that falls behind gets no more of them.
Judgement judge(const Snapshot& s, int car, int compound, Goal goal, const Stop& stop);

// The tyre wear is an estimate. Would this stop still be right if the tyres wore differently? For each of s.wear_cases:
// whether it costs less than a percentage point, or a tenth of a place, against the best plan.
std::vector<bool> holds(const Snapshot& s, int car, int compound, Goal goal, const Stop& stop);

}  // namespace f1
