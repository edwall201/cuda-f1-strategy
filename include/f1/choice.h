// Which plans to compare for a stop on each lap to come: how many stops should follow that one?
//
// The planner has an answer for a car that is alone on the track. Among the others it can be far off: one more stop may give
// away a place that cannot be won back, or be the only way past a slower car. So every number of later stops is tried in a
// short simulation, and the one that serves the goal best is kept.
#pragma once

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

struct Candidates {
    Goal goal;  // what kWithinReach stood for
    std::vector<Plan> plans;  // like those of candidate_plans(), except for the number of later stops
};

// Simulates a few thousand races for each way on.
Candidates choose_plans(const Snapshot& s, int car, int compound, Goal goal);

// Which of these plans to advise: the best one, or the first one if waiting for the best gains less than half a
// percentage point, or 0.05 places.
std::size_t advised(const std::vector<Tally>& plans, long long races, Goal goal);

// The tyre wear is an estimate. Would a stop on this lap (kNoStop: none) still be right if the tyres wore differently?
// For each of s.wear_cases: whether it costs less than a percentage point, or a tenth of a place, against the best lap.
std::vector<bool> holds(const Snapshot& s, int car, int compound, Goal goal, int stop, long long races);

}  // namespace f1
