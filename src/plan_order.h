// For the engines that run the laps before a stop only once: gpu_v6, cpu_avx2, cpu_avx512 and cpu_neon.
//
// Until the car stops, a race goes the same way under every plan that stops later. So these engines sort the plans by
// their first stop and cut them into groups of as many as they run side by side. The first group starts with the race.
// In it is also the plan that stops last: under that one the race is saved for every other group, just before the first
// of its plans can stop.
#pragma once

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <utility>
#include <vector>

#include "f1/engine.h"

namespace f1 {

// The place in the order of the plan that stops last.
constexpr int kSaving = 1;

struct PlanOrder {
    std::vector<std::size_t> of_query;  // for each place in the order: which plan of the query
    std::vector<Plan> plans;
    std::vector<int> group_stops;  // of every group but the first: the earliest stop, or the last lap if none stops
};

// The first plan of the query, with which all are compared, stays the first one, whenever it stops.
inline PlanOrder order_plans(const Query& q, std::size_t group_size) {
    const auto first_stop = [&](std::size_t k) { return std::min(q.plans[k].stops[0].lap, q.race.laps); };
    PlanOrder order;
    std::vector<std::size_t>& of_query = order.of_query;
    of_query.resize(q.plans.size());
    std::iota(of_query.begin(), of_query.end(), std::size_t{0});
    std::stable_sort(of_query.begin() + 1, of_query.end(),
                     [&](std::size_t a, std::size_t b) { return first_stop(a) < first_stop(b); });
    if (of_query.size() > 2) {
        std::rotate(of_query.begin() + kSaving, of_query.end() - 1, of_query.end());
    }
    for (std::size_t i = 0; i < of_query.size(); ++i) {
        order.plans.push_back(q.plans[of_query[i]]);
        if (i > 0 && i % group_size == 0) {
            order.group_stops.push_back(first_stop(of_query[i]));
        }
    }
    return order;
}

}  // namespace f1
