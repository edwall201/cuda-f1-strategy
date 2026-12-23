// What a tally says: probabilities and their standard errors.
#pragma once

#include <cmath>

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

}  // namespace f1
