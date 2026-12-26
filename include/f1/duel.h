// Two cars that fight for the same place, and each of them answers what the other one does. Who stops first gains time on new
// tyres, and who stops last has the better ones at the end, so the best lap for one car depends on that of the other. The plans
// of choose_plans() are compared against a rival that does what it usually does. Here it does what is best for it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "f1/choice.h"
#include "f1/race_file.h"

namespace f1 {

// A number for each pair of plans: [plan of the car][plan of the other one].
using Pairs = std::vector<std::vector<double>>;

struct Ending {
    std::size_t plan;
    std::size_t other_plan;
};

// How it ends if both do what is best for them, and know that of each other. On each lap, the car that is ahead decides first
// whether to come in, because it gets to the pit lane first, and the one behind has seen that when it decides. A car only
// waits if that gains something. Once one of them has stopped, the other one takes the lap that is the best then. The plans are
// in the order of their laps, one for each.
Ending play(const std::vector<Plan>& plans, const std::vector<Plan>& other_plans, const Pairs& score, const Pairs& other_score,
            bool is_ahead);

struct Duel {
    Pairs score;  // what the car can expect, as score() has it for its goal
    Pairs other_score;  // and the other one, for its own goal
    Ending ending;
    double elapsed_ms;  // of the engine
};

// Simulates every pair of plans in so many races, all with the same luck. Both cars follow their plans to the lap, and only a
// safety car can bring a stop forward. So the same races count for both. `between` is called before each run of the engine,
// and may throw to give up.
Duel duel(const Snapshot& s, int car, const Candidates& own, int other, const Candidates& others, long long races,
          uint64_t seed = 1, const std::function<void()>& between = [] {});

// The car that this one will most likely have to fight with: the one whose mean place at the end is the closest to its own, if
// all do what they usually do. -1: no other car is left.
int closest_rival(const Snapshot& s, int car);

}  // namespace f1
