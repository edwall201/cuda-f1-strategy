// What a tally says: probabilities and their standard errors.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>

#include "f1/engine.h"

namespace f1 {

struct Estimate {
    double value;
    double std_error;
};

// Chance of finishing in one of the first `places` positions.
inline Estimate chance_of_top(const Tally& t, long long races, int places) {
    long long hits = 0;
    for (int p = 0; p < places && p < kMaxCars; ++p) {
        hits += t.finish[p];
    }
    const double n = static_cast<double>(races);
    const double p = static_cast<double>(hits) / n;
    return {p, std::sqrt(p * (1.0 - p) / n)};
}

// Mean finishing position, from 1. Retired cars count with their place at the end of the order.
inline Estimate mean_position(const Tally& t, long long races) {
    double sum = 0.0;
    double sum_sq = 0.0;
    for (int p = 0; p < kMaxCars; ++p) {
        sum += (p + 1.0) * static_cast<double>(t.finish[p]);
        sum_sq += (p + 1.0) * (p + 1.0) * static_cast<double>(t.finish[p]);
    }
    const double n = static_cast<double>(races);
    const double mean = sum / n;
    return {mean, std::sqrt((sum_sq / n - mean * mean) / n)};
}

// How much more often this plan wins than the first one. Both had the same races, so only the races that one of them
// won and the other did not count: the standard error is far below that of two independent runs.
inline Estimate win_gain(const Tally& t, long long races) {
    const double n = static_cast<double>(races);
    const double gained = static_cast<double>(t.wins_gained);
    const double lost = static_cast<double>(t.wins_lost);
    const double mean = (gained - lost) / n;
    return {mean, std::sqrt(((gained + lost) / n - mean * mean) / n)};
}

// Positions gained over the first plan, likewise.
inline Estimate places_gain(const Tally& t, long long races) {
    const double n = static_cast<double>(races);
    const double mean = static_cast<double>(t.places) / n;
    return {mean, std::sqrt((static_cast<double>(t.places_squared) / n - mean * mean) / n)};
}

// Where a car comes out, in short.
struct RejoinSummary {
    int first = 0;  // the places from 0, without the best tenth of the races and the worst one
    int last = 0;
    int ahead = -1;  // the car that is most often the next one ahead; -1: most often it leads
    double share = 0.0;  // of the races
};

inline RejoinSummary summary(const Rejoin& stop) {
    RejoinSummary s;
    const long long races = std::accumulate(stop.place.begin(), stop.place.end(), 0LL);
    long long before = 0;
    for (std::size_t p = 0; p < stop.place.size(); ++p) {
        s.first = 10 * before <= races ? static_cast<int>(p) : s.first;
        s.last = 10 * before < 9 * races ? static_cast<int>(p) : s.last;
        before += stop.place[p];
    }
    const auto most = std::max_element(stop.behind.begin(), stop.behind.end());
    if (*most > stop.place[0]) {
        s.ahead = static_cast<int>(most - stop.behind.begin());
    }
    s.share = races > 0 ? static_cast<double>(std::max(*most, stop.place[0])) / static_cast<double>(races) : 0.0;
    return s;
}

}  // namespace f1
