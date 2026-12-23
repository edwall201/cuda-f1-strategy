// The rules of a race, written to be read. Every other engine has to reproduce its races to the millisecond.
#include <algorithm>
#include <utility>

#if defined(_OPENMP)
#include <omp.h>
#endif

#include "f1/engine.h"
#include "f1/random.h"
#include "f1/timer.h"

namespace f1 {
namespace {

constexpr int kNobody = -(1 << 24);  // the time of a car ahead that does not exist
constexpr int kNever = 127;  // the lap of an event that does not happen

struct CarState {
    int time;  // at the end of the last lap
    int out_lap;  // the lap it does not complete
    int pace;
    int compound;
    int tyre;  // cost of the next lap on these tyres
    int wear;
    int age;  // laps done by the tyres
    int cover_laps;
    int sc_age;
    const int* window;  // by phase
    Plan plan;
};

struct Outcome {
    int finish;
    bool retired;
    uint32_t hash;
};

int byte_of(uint32_t word, int index) {
    return static_cast<int>(word >> (8 * index) & 255u);
}

int lap_drawn_from(uint32_t word, int span, int first) {
    return span == 0 ? kNever : first + static_cast<int>((word & 0xffffu) * static_cast<uint32_t>(span) >> 16);
}

// The part of the race's luck that is drawn before its first lap.
void set_up(const Query& q, const Plan& plan, uint64_t race_index, CarState (&cars)[kMaxCars],
            Phase (&phase)[kMaxLaps + 1]) {
    const Race& race = q.race;
    std::fill(std::begin(phase), std::end(phase), kGreen);
    phase[race.lap] = race.neutral_laps > 0 ? static_cast<Phase>(race.neutral_phase) : kGreen;
    const auto neutralize = [&](Phase kind, int first, int count) {
        for (int lap = first; lap < first + count && lap <= race.laps; ++lap) {
            phase[lap] = std::max(phase[lap], kind);  // a safety car takes precedence over a VSC
        }
    };

    for (int c = 0; c < race.num_cars; ++c) {
        const Philox bits = setup_draw(q.seed, race_index, c / kSetupCarsPerDraw);
        const uint32_t word0 = bits.v[2 * (c % kSetupCarsPerDraw)];
        const uint32_t word1 = bits.v[2 * (c % kSetupCarsPerDraw) + 1];
        const Car& car = race.cars[c];
        CarState& s = cars[c];

        s.time = kTimeOrigin + car.gap_ms;
        s.pace = car.pace_ms + (race.normal[byte_of(word1, 0)] * car.pace_sd_ms >> 10);
        s.compound = car.compound;
        s.wear = race.tyre_wear_ms[car.compound];
        s.tyre = race.tyre_offset_ms[car.compound] + s.wear * car.age;
        s.age = car.age;
        s.out_lap = car.out ? race.lap : lap_drawn_from(word0, race.retire_span, race.lap + 1);

        if (!car.out && s.out_lap <= race.laps) {
            const int cause = byte_of(word0, 2);
            if (cause < race.sc_per_retirement) {
                neutralize(kSafetyCar, s.out_lap, race.sc_laps[byte_of(word0, 3)]);
            } else if (cause < race.sc_per_retirement + race.vsc_per_retirement) {
                neutralize(kVsc, s.out_lap, race.vsc_laps[byte_of(word0, 3)]);
            }
        }

        if (c == q.focus) {  // follows its plan to the lap
            s.plan = plan;
            s.cover_laps = 0;
            s.sc_age = kNever;
            s.window = race.focus_window;
        } else {
            int stops = 0;
            while (byte_of(word0, 3) >= car.plan_end[stops]) {
                ++stops;
            }
            s.plan = car.plans[stops];
            s.cover_laps = race.cover_laps;
            s.sc_age = race.sc_age[byte_of(word1, 3)];
            s.window = race.stop_window;
            for (int k = 0; k < kMaxStops && s.plan.stops[k].lap != kNoStop; ++k) {
                int& lap = s.plan.stops[k].lap;
                lap += race.plan_shift[byte_of(word1, 1 + k)];
                if (k == 0) {
                    lap = std::max(std::min(lap, race.laps - 1), race.lap + 1);
                } else {
                    lap = std::max(lap, s.plan.stops[k - 1].lap + kMinStint);
                    if (lap > race.laps - kMinStint) {
                        s.plan.stops[k].lap = kNoStop;  // too late to be worth it: go to the end
                        for (int later = k + 1; later < kMaxStops; ++later) {
                            s.plan.stops[later].lap = kNoStop;
                        }
                        break;
                    }
                }
            }
        }
    }

    // Safety cars and VSCs with other causes, and one that is out already.
    const Philox bits = setup_draw(q.seed, race_index, kSetupRaceSlot / kSetupCarsPerDraw);
    neutralize(kSafetyCar, lap_drawn_from(bits.v[0], race.sc_span, race.lap + 1), race.sc_laps[byte_of(bits.v[0], 2)]);
    neutralize(kVsc, lap_drawn_from(bits.v[1], race.vsc_span, race.lap + 1), race.vsc_laps[byte_of(bits.v[1], 2)]);
    if (race.neutral_phase == kSafetyCar) {
        neutralize(kSafetyCar, race.lap + 1, race.sc_laps[byte_of(bits.v[0], 3)] - race.neutral_laps);
    } else if (race.neutral_phase == kVsc) {
        neutralize(kVsc, race.lap + 1, race.vsc_laps[byte_of(bits.v[1], 3)] - race.neutral_laps);
    }
}

Outcome simulate(const Query& q, const Plan& plan, uint64_t race_index, int (&order)[kMaxCars],
                 std::vector<LapRecord>* laps = nullptr) {
    const Race& race = q.race;
    const int n = race.num_cars;
    CarState cars[kMaxCars];
    Phase phases[kMaxLaps + 1];
    set_up(q, plan, race_index, cars, phases);

    // First to last; equal times in order of index.
    const auto ahead = [&](int a, int b) { return std::make_pair(cars[a].time, a) < std::make_pair(cars[b].time, b); };
    for (int c = 0; c < n; ++c) {
        order[c] = c;
        if (race.cars[c].out) {
            cars[c].time = kOutTime + race.laps - race.lap;
        }
    }
    std::sort(order, order + n, ahead);

    bool still_out = race.neutral_phase != kGreen;  // the safety car or VSC of the start
    for (int lap = race.lap + 1; lap <= race.laps; ++lap) {
        const Phase phase = phases[lap];
        still_out = still_out && phase == race.neutral_phase;
        const bool comes_out = phase == kSafetyCar && phases[lap - 1] != kSafetyCar;
        const bool closing_up = phase == kSafetyCar && !comes_out;
        const bool cheap_stop = comes_out && lap <= race.laps - kMinStint;
        Philox draws[kDrawsPerLap];
        for (int d = 0; d < kDrawsPerLap; ++d) {
            draws[d] = lap_draw(q.seed, race_index, lap, d);
        }
        const auto random_byte = [&](int c, int which) {
            const int i = 2 * (c % kCarsPerDraw) + which;
            return byte_of(draws[c / kCarsPerDraw].v[i / 4], i % 4);
        };

        // Each car's time if it had the track to itself.
        int alone[kMaxCars];
        bool stops[kMaxCars];
        for (int c = 0; c < n; ++c) {
            const CarState& s = cars[c];
            stops[c] = false;
            if (lap >= s.out_lap) {
                alone[c] = kOutTime + race.laps - std::max(s.out_lap, race.lap);
                continue;
            }
            const int window = c == q.focus && still_out ? 0 : s.window[phase];
            stops[c] = s.plan.stops[0].lap <= lap + window || (cheap_stop && s.age >= s.sc_age);
            alone[c] = s.time + race.lap_noise_ms[random_byte(c, 0)];
            if (phase == kGreen) {
                alone[c] += s.pace + s.tyre;
            }
            if (stops[c]) {
                alone[c] += race.pit_loss_ms[phase] + race.pit_delay_ms[random_byte(c, 1)];
            } else if (closing_up) {
                alone[c] -= race.sc_catch_ms;
            }
        }

        // In running order, a car that catches the one ahead stays behind it, unless it is fast enough to pass. It can
        // pass one car per lap: `last` and `second` are the times of the last two cars of the queue so far. The safety
        // car leads the queue at the pace of the car that was in front. Cars in the pit lane hold up nobody.
        const int gap = race.follow_gap_ms[phase];
        const int front = cars[order[0]].time;
        int last = phase == kSafetyCar ? front - gap : kNobody;
        int second = last;
        int arrival[kMaxCars];
        for (int p = 0; p < n; ++p) {
            const int c = order[p];
            if (lap >= cars[c].out_lap || stops[c]) {
                arrival[c] = alone[c];
                continue;
            }
            const int held_up = last + gap - alone[c];
            const bool passes = phase == kGreen && held_up > race.pass_ms[random_byte(c, 1)];
            arrival[c] = std::max(alone[c], (passes ? second : last) + gap);
            second = std::min(last, arrival[c]);
            last = std::max(last, arrival[c]);
        }

        if (laps != nullptr) {
            LapRecord record = {};
            record.phase = phase;
            for (int c = 0; c < n; ++c) {
                record.time[c] = arrival[c];
                record.stopped[c] = stops[c];
                record.compound[c] = cars[c].compound;
            }
            laps->push_back(record);
        }

        // Tyres and plans for the next lap.
        for (int c = 0; c < n; ++c) {
            CarState& s = cars[c];
            if (stops[c]) {
                if (phase == kSafetyCar && lap < s.plan.stops[0].lap) {
                    // Earlier than planned: the best tyres to the finish, but not the same again, so that the rule
                    // about two compounds is kept.
                    const int8_t(&best)[2] = race.sc_compound[lap];
                    s.compound = best[0] != s.compound ? best[0] : best[1];
                } else {
                    s.compound = s.plan.stops[0].compound;
                }
                s.age = 0;
                s.wear = race.tyre_wear_ms[s.compound];
                s.tyre = race.tyre_offset_ms[s.compound];
                for (int k = 0; k + 1 < kMaxStops; ++k) {
                    s.plan.stops[k] = s.plan.stops[k + 1];
                }
                s.plan.stops[kMaxStops - 1].lap = kNoStop;
            } else {
                ++s.age;
                s.tyre += phase == kGreen ? s.wear : 0;
            }
        }
        for (int p = 0; p + 1 < n; ++p) {  // cover a stop by the car right behind
            CarState& s = cars[order[p]];
            const int behind = order[p + 1];
            if (stops[behind] && !stops[order[p]] && s.plan.stops[0].lap != kNoStop &&
                cars[behind].time - s.time <= race.cover_gap_ms) {
                s.plan.stops[0].lap = std::max(lap + 1, s.plan.stops[0].lap - s.cover_laps);
            }
        }

        for (int c = 0; c < n; ++c) {
            cars[c].time = arrival[c];
        }
        std::sort(order, order + n, ahead);
    }

    Outcome outcome = {};
    outcome.finish = static_cast<int>(std::find(order, order + n, q.focus) - order);
    outcome.retired = cars[q.focus].time >= kOutTime;
    uint32_t h = 0;
    for (int c = 0; c < n; ++c) {
        h += static_cast<uint32_t>(cars[c].time) * (0x9E3779B1u * static_cast<uint32_t>(2 * c + 1));
    }
    h ^= static_cast<uint32_t>(race_index) * 0x85EBCA77u;
    h = (h ^ h >> 16) * 0x7FEB352Du;
    h = (h ^ h >> 15) * 0x846CA68Bu;
    outcome.hash = h ^ h >> 16;
    return outcome;
}

Result run(const Query& q, int threads) {
    check(q.race);
    const int plans = static_cast<int>(q.plans.size());
    Result result;
    result.plans.resize(q.plans.size());
    const WallTimer timer;
#pragma omp parallel num_threads(threads)
    {
        std::vector<Tally> mine(q.plans.size());
#pragma omp for schedule(static)
        for (long long i = 0; i < q.races; ++i) {
            const uint64_t race_index = static_cast<uint64_t>(q.first_race + i);
            Outcome first = {};
            int order[kMaxCars];
            for (int k = 0; k < plans; ++k) {
                const Outcome o = simulate(q, q.plans[static_cast<std::size_t>(k)], race_index, order);
                if (k == 0) {
                    first = o;
                }
                Tally& t = mine[static_cast<std::size_t>(k)];
                ++t.finish[o.finish];
                t.retired += o.retired;
                t.wins_gained += o.finish == 0 && first.finish != 0;
                t.wins_lost += o.finish != 0 && first.finish == 0;
                const int places = first.finish - o.finish;
                t.places += places;
                t.places_squared += places * places;
                t.checksum += o.hash;
            }
        }
#pragma omp critical
        for (std::size_t k = 0; k < mine.size(); ++k) {
            result.plans[k].add(mine[k]);
        }
    }
    result.elapsed_ms = timer.elapsed_ms();
    return result;
}

}  // namespace

std::vector<LapRecord> replay(const Query& q, int plan, long long race_index) {
    check(q.race);
    std::vector<LapRecord> laps;
    int order[kMaxCars];
    simulate(q, q.plans[static_cast<std::size_t>(plan)], static_cast<uint64_t>(race_index), order, &laps);
    return laps;
}

Forecast forecast(const Race& race, long long races, uint64_t seed) {
    check(race);
    Query q;
    q.race = race;
    q.focus = -1;
    q.seed = seed;
    const std::size_t n = static_cast<std::size_t>(race.num_cars);
    const std::size_t to_go = static_cast<std::size_t>(race.laps - race.lap);
    Forecast sum;
    sum.finish.assign(n, std::vector<long long>(n));
    sum.mean_time.assign(to_go, std::vector<double>(n));
    std::vector<std::vector<long long>> running(to_go, std::vector<long long>(n));
#pragma omp parallel
    {
        Forecast mine = {std::vector<std::vector<long long>>(n, std::vector<long long>(n)),
                         std::vector<std::vector<double>>(to_go, std::vector<double>(n))};
        std::vector<std::vector<long long>> mine_running(to_go, std::vector<long long>(n));
        std::vector<LapRecord> laps;
#pragma omp for schedule(static)
        for (long long i = 0; i < races; ++i) {
            int order[kMaxCars];
            laps.clear();
            simulate(q, {}, static_cast<uint64_t>(i), order, &laps);
            for (std::size_t p = 0; p < n; ++p) {
                ++mine.finish[static_cast<std::size_t>(order[p])][p];
            }
            for (std::size_t l = 0; l < to_go; ++l) {
                for (std::size_t c = 0; c < n; ++c) {
                    if (laps[l].time[c] < kOutTime) {
                        mine.mean_time[l][c] += laps[l].time[c];
                        ++mine_running[l][c];
                    }
                }
            }
        }
#pragma omp critical
        {
            for (std::size_t c = 0; c < n; ++c) {
                for (std::size_t p = 0; p < n; ++p) {
                    sum.finish[c][p] += mine.finish[c][p];
                }
                for (std::size_t l = 0; l < to_go; ++l) {
                    sum.mean_time[l][c] += mine.mean_time[l][c];
                    running[l][c] += mine_running[l][c];
                }
            }
        }
    }
    for (std::size_t l = 0; l < to_go; ++l) {
        for (std::size_t c = 0; c < n; ++c) {
            sum.mean_time[l][c] /= static_cast<double>(running[l][c]);  // NaN for a car that never ran
        }
    }
    return sum;
}

Result run_cpu_ref(const Query& q) {
    return run(q, 1);
}

Result run_cpu_omp(const Query& q) {
#if defined(_OPENMP)
    return run(q, q.cpu_threads > 0 ? q.cpu_threads : omp_get_max_threads());
#else
    return run(q, 1);
#endif
}

}  // namespace f1
