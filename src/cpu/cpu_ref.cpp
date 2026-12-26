// The rules of a race, written to be read. Every other engine has to reproduce its races to the millisecond.
#include <algorithm>
#include <utility>

#if defined(_OPENMP)
#include <omp.h>
#endif

#include "f1/engine.h"
#include "f1/random.h"
#include "f1/timer.h"
#if defined(F1_HAS_WASM)
#include "../browser/workers.h"
#endif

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
    bool firm;
    Plan plan;
};

// A race at the end of a lap.
struct Field {
    CarState cars[kMaxCars];
    int order[kMaxCars];  // first to last; equal times in order of index
    Phase phase[kMaxLaps + 1];  // of every lap, also of those to come
    int out_until;  // the last lap of the safety car or VSC that is out at the start
};

struct Outcome {
    int finish;
    bool retired;
    uint32_t hash;
    int other;  // where the second car came, or -1
};

int byte_of(uint32_t word, int index) {
    return static_cast<int>(word >> (8 * index) & 255u);
}

int lap_drawn_from(uint32_t word, int span, int first) {
    return span == 0 ? kNever : first + static_cast<int>((word & 0xffffu) * static_cast<uint32_t>(span) >> 16);
}

void sort(Field& field, int cars) {
    std::sort(field.order, field.order + cars, [&](int a, int b) {
        return std::make_pair(field.cars[a].time, a) < std::make_pair(field.cars[b].time, b);
    });
}

// The field before the first lap that is simulated, with the part of the race's luck that is drawn then.
Field start(const Query& q, const Plan& plan, uint64_t race_index) {
    const Race& race = q.race;
    Field field;
    auto& cars = field.cars;
    auto& phase = field.phase;
    std::fill(std::begin(phase), std::end(phase), kGreen);
    phase[race.lap] = race.neutral_laps > 0 ? static_cast<Phase>(race.neutral_phase) : kGreen;
    const auto neutralize = [&](Phase kind, int first, int count) {
        for (int lap = first; lap < first + count && lap <= race.laps; ++lap) {
            phase[lap] = std::max(phase[lap], kind);  // a safety car takes precedence over a VSC
        }
    };

    const Philox common = setup_draw(q.seed, race_index, kSetupRaceSlot / kSetupCarsPerDraw);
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
        s.out_lap = car.out ? race.lap : lap_drawn_from(word0, car.retire_span, race.lap + 1);

        if (!car.out && s.out_lap <= race.laps) {
            const int cause = byte_of(word0, 2);
            if (cause < race.sc_per_retirement) {
                neutralize(kSafetyCar, s.out_lap, race.sc_laps[byte_of(word0, 3)]);
            } else if (cause < race.sc_per_retirement + race.vsc_per_retirement) {
                neutralize(kVsc, s.out_lap, race.vsc_laps[byte_of(word0, 3)]);
            }
        }

        int stops = 0;
        while (byte_of(common.v[1], 3) >= car.plan_end[stops]) {
            ++stops;
        }
        s.plan = c == q.focus ? plan : car.plans[stops];
        s.firm = c == q.focus || (race.firm >> c & 1u);
        if (s.firm) {
            s.cover_laps = 0;
            s.sc_age = kNever;
            s.window = race.focus_window;
        } else {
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
    neutralize(kSafetyCar, lap_drawn_from(common.v[0], race.sc_span, race.lap + 1), race.sc_laps[byte_of(common.v[0], 2)]);
    neutralize(kVsc, lap_drawn_from(common.v[1], race.vsc_span, race.lap + 1), race.vsc_laps[byte_of(common.v[1], 2)]);
    if (race.neutral_phase != kGreen) {
        neutralize(static_cast<Phase>(race.neutral_phase), race.lap + 1, race.neutral_left[byte_of(common.v[0], 3)]);
    }
    field.out_until = race.lap;
    while (race.neutral_phase != kGreen && field.out_until < race.laps &&
           phase[field.out_until + 1] == race.neutral_phase) {
        ++field.out_until;
    }

    for (int c = 0; c < race.num_cars; ++c) {
        field.order[c] = c;
        if (race.cars[c].out) {
            cars[c].time = kOutTime + race.laps - race.lap;
        }
    }
    sort(field, race.num_cars);
    return field;
}

// On this lap, the car makes a stop that is planned within so many laps.
int window(const Field& field, int c, int lap) {
    const CarState& s = field.cars[c];
    return s.age < kMinStint || (s.firm && lap <= field.out_until) ? 0 : s.window[field.phase[lap]];
}

// One lap.
void drive(const Query& q, uint64_t race_index, int lap, Field& field, std::vector<LapRecord>* laps = nullptr) {
    const Race& race = q.race;
    const int n = race.num_cars;
    auto& cars = field.cars;
    const auto& order = field.order;
    const Phase phase = field.phase[lap];
    const bool comes_out = phase == kSafetyCar && field.phase[lap - 1] != kSafetyCar;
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

    // When each car would arrive if it had the track to itself.
    int alone[kMaxCars];
    bool stops[kMaxCars];
    for (int c = 0; c < n; ++c) {
        const CarState& s = cars[c];
        stops[c] = false;
        if (lap >= s.out_lap) {
            alone[c] = kOutTime + race.laps - std::max(s.out_lap, race.lap);
            continue;
        }
        stops[c] = s.plan.stops[0].lap <= lap + window(field, c, lap) || (cheap_stop && s.age >= s.sc_age);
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

    // In running order, a car that catches the last one of the queue so far stays behind it. It passes when its own
    // pace would take it across the line first, with a lap that is faster than that of the other car by enough. Then
    // it goes between the last two, `second` and `last`, and the car that it passed has to follow it. So it can pass
    // one car per lap, and the queue stays in order, with a gap after each car. The safety car leads the queue at the
    // pace of the car that was in front. Cars in the pit lane hold up nobody.
    //
    // A car that comes close to the last one of the queue, but not past it, loses time in its dirty air: the more, the
    // closer it would come.
    const int gap = race.follow_gap_ms[phase];
    const int front = cars[order[0]].time;
    int last = phase == kSafetyCar ? front - gap : kNobody;
    int second = last;
    int last_car = -1;
    int arrival[kMaxCars];
    for (int p = 0; p < n; ++p) {
        const int c = order[p];
        if (lap >= cars[c].out_lap || stops[c]) {
            arrival[c] = alone[c];
            continue;
        }
        if (phase == kGreen && alone[c] < last &&
            (alone[last_car] - cars[last_car].time) - (alone[c] - cars[c].time) > race.pass_ms[random_byte(c, 1)]) {
            second = arrival[c] = std::max(alone[c], second + gap);
            last = arrival[last_car] = std::max(last, second + gap);
        } else {
            const int closer = phase != kGreen ? 0 : std::clamp(last + race.wake_ms - alone[c], 0, race.wake_ms);
            second = last;
            last = arrival[c] = std::max(alone[c] + closer * race.wake_cost / 256, last + gap);
            last_car = c;
        }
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
            const int old = s.compound;
            if (phase == kSafetyCar && lap < s.plan.stops[0].lap) {
                // Earlier than planned: the best tyres to the finish, but not the same again, so that the rule
                // about two compounds is kept.
                const int8_t(&best)[2] = race.cars[c].sc_compound[lap];
                s.compound = best[0] != old ? best[0] : best[1];
            } else {
                s.compound = s.plan.stops[0].compound;
            }
            // The best set that is left, unless the old tyres were that one: they came on in one of the laps since the start.
            const bool best_is_gone = s.compound == old && lap - 1 - s.age > race.lap;
            s.age = 0;
            s.wear = race.tyre_wear_ms[s.compound];
            s.tyre = race.tyre_offset_ms[s.compound] + race.cars[c].used_ms[s.compound][best_is_gone];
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
        if (stops[behind] && !stops[order[p]] && s.age >= kMinStint && s.plan.stops[0].lap != kNoStop &&
            cars[behind].time - s.time <= race.cover_gap_ms) {
            s.plan.stops[0].lap = std::max(lap + 1, s.plan.stops[0].lap - s.cover_laps);
        }
    }

    for (int c = 0; c < n; ++c) {
        cars[c].time = arrival[c];
    }
    sort(field, n);
}

Field simulate(const Query& q, const Plan& plan, uint64_t race_index, std::vector<LapRecord>* laps = nullptr) {
    Field field = start(q, plan, race_index);
    for (int lap = q.race.lap + 1; lap <= q.race.laps; ++lap) {
        drive(q, race_index, lap, field, laps);
    }
    return field;
}

int place_of(int car, const Field& field, int cars) {
    return static_cast<int>(std::find(field.order, field.order + cars, car) - field.order);
}

Outcome outcome_of(const Query& q, uint64_t race_index, const Field& finish) {
    const int n = q.race.num_cars;
    Outcome outcome = {};
    outcome.finish = place_of(q.focus, finish, n);
    outcome.other = q.other < 0 ? -1 : place_of(q.other, finish, n);
    outcome.retired = finish.cars[q.focus].time >= kOutTime;
    uint32_t h = 0;
    for (int c = 0; c < n; ++c) {
        h += static_cast<uint32_t>(finish.cars[c].time) * (0x9E3779B1u * static_cast<uint32_t>(2 * c + 1));
    }
    h ^= static_cast<uint32_t>(race_index) * 0x85EBCA77u;
    h = (h ^ h >> 16) * 0x7FEB352Du;
    h = (h ^ h >> 15) * 0x846CA68Bu;
    outcome.hash = h ^ h >> 16;
    return outcome;
}

Result run(const Query& q, [[maybe_unused]] int threads) {
    check(q);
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
            for (int k = 0; k < plans; ++k) {
                const Field finish = simulate(q, q.plans[static_cast<std::size_t>(k)], race_index);
                const Outcome o = outcome_of(q, race_index, finish);
                if (k == 0) {
                    first = o;
                }
                Tally& t = mine[static_cast<std::size_t>(k)];
                ++t.finish[o.finish];
                if (o.other >= 0) {
                    ++t.other_finish[o.other];
                }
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
    simulate(q, q.plans.at(static_cast<std::size_t>(plan)), static_cast<uint64_t>(race_index), &laps);
    return laps;
}

std::vector<std::vector<long long>> forecast(const Race& race, long long races, uint64_t seed) {
    check(race);
    Query q;
    q.race = race;
    q.focus = -1;  // nobody follows a plan of ours
    q.seed = seed;
    const std::size_t n = static_cast<std::size_t>(race.num_cars);
    std::vector<std::vector<long long>> count(n, std::vector<long long>(n));
#pragma omp parallel
    {
        std::vector<std::vector<long long>> mine(n, std::vector<long long>(n));
#pragma omp for schedule(static)
        for (long long i = 0; i < races; ++i) {
            const Field finish = simulate(q, {}, static_cast<uint64_t>(i));
            for (std::size_t p = 0; p < n; ++p) {
                ++mine[static_cast<std::size_t>(finish.order[p])][p];
            }
        }
#pragma omp critical
        for (std::size_t c = 0; c < n; ++c) {
            for (std::size_t p = 0; p < n; ++p) {
                count[c][p] += mine[c][p];
            }
        }
    }
    return count;
}

std::vector<Rejoin> rejoin(const Race& race, int car, const std::vector<Plan>& plans, long long races, uint64_t seed) {
    Query q;
    q.race = race;
    q.focus = car;
    q.plans = plans;
    q.races = races;
    q.seed = seed;
    check(q);
    const std::size_t n = static_cast<std::size_t>(race.num_cars);
    std::vector<Rejoin> count;
    int last = race.lap;
    for (const Plan& plan : plans) {
        const int lap = plan.stops[0].lap;
        count.push_back({lap, std::vector<long long>(n), std::vector<long long>(n)});
        last = lap < race.laps ? std::max(last, lap) : last;
    }
#pragma omp parallel
    {
        std::vector<Rejoin> mine = count;
#pragma omp for schedule(static)
        for (long long i = 0; i < races; ++i) {
            const uint64_t race_index = static_cast<uint64_t>(i);
            // Until it stops, the race goes as if the car stayed out. So that one is simulated once, and left for two laps
            // from every lap on which the car could stop.
            Field stays_out = start(q, {}, race_index);
            int called_in = race.lap;  // a safety car or VSC has already brought forward the stops planned up to here
            for (int lap = race.lap + 1; lap <= last && lap + 1 < stays_out.cars[car].out_lap; ++lap) {
                for (std::size_t k = 0; k < mine.size() && lap > called_in; ++k) {
                    if (mine[k].lap != lap) {
                        continue;
                    }
                    Field stops = stays_out;
                    stops.cars[car].plan = plans[k];
                    drive(q, race_index, lap, stops);
                    drive(q, race_index, lap + 1, stops);
                    const int place = place_of(car, stops, race.num_cars);
                    ++mine[k].place[static_cast<std::size_t>(place)];
                    if (place > 0) {
                        ++mine[k].behind[static_cast<std::size_t>(stops.order[place - 1])];
                    }
                }
                called_in = std::max(called_in, lap + window(stays_out, car, lap));
                drive(q, race_index, lap, stays_out);
            }
        }
#pragma omp critical
        for (std::size_t k = 0; k < count.size(); ++k) {
            for (std::size_t c = 0; c < n; ++c) {
                count[k].place[c] += mine[k].place[c];
                count[k].behind[c] += mine[k].behind[c];
            }
        }
    }
    return count;
}

Result run_cpu_ref(const Query& q) {
    return run(q, 1);
}

Result run_cpu_omp(const Query& q) {
#if defined(_OPENMP)
    return run(q, q.cpu_threads > 0 ? q.cpu_threads : omp_get_max_threads());
#elif defined(F1_HAS_WASM)
    check(q);
    return run_on_workers("cpu_omp", q, run_cpu_ref);
#else
    return run(q, 1);
#endif
}

}  // namespace f1
