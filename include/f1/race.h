// A race from the end of one lap to the finish: the state of the cars, and the parameters of the rules that move them
// on. docs/model.md describes the rules; cpu_ref.cpp is their definition in code.
//
// Every time is a whole number of milliseconds, the precision of the official timing, and every random quantity is
// read from a table of 256 integers with a random byte. So there is no rounding anywhere, and every engine must
// reproduce every race of cpu_ref exactly.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace f1 {

constexpr int kMaxCars = 22;
constexpr int kMaxLaps = 80;
constexpr int kMaxStops = 3;  // planned per car, from the current lap on
constexpr int kNoStop = 127;  // the lap of a stop that is not planned: later than any lap or window reaches

enum Compound { kSoft, kMedium, kHard, kCompounds };
enum Phase { kGreen, kVsc, kSafetyCar, kPhases };

struct Stop {
    int lap = kNoStop;  // the car comes in at the end of this lap
    int compound = kSoft;
};

// Stops in order of lap; the unused ones are at kNoStop.
struct Plan {
    Stop stops[kMaxStops];
};

// A car at the end of the current lap.
struct Car {
    int gap_ms = 0;  // to the leader
    int pace_ms = 0;  // per lap, slower than the reference car on the same tyres
    int pace_sd_ms = 0;  // uncertainty of pace_ms, drawn once per race
    int compound = kMedium;
    int age = 0;  // laps done by the tyres
    bool out = false;  // retired
    int retire_span = 0;  // its chance to retire is 1 / retire_span per lap, see Race::sc_span

    // Which tyres it gets at a stop. Not every car still has new ones of every compound: this is how much slower than new
    // ones the best set is that it has left, per lap, and the next best one. That one comes on when the car changes to
    // the same compound twice in a row.
    int used_ms[kCompounds][2] = {};
    // The best tyres from the end of each lap to the finish, and the second best: for stops that a safety car brings
    // forward.
    int8_t sc_compound[kMaxLaps + 1][2] = {};

    // What it may do. Plan k has k stops, and a race follows the first plan whose plan_end is above a random byte. The
    // byte is the same for all cars, because what makes one team stop once more, such as tyres that last less than
    // expected, does it to the others too. The stops are then shifted at random, each on its own. Unless told
    // otherwise, a car goes to the finish without a stop.
    Plan plans[kMaxStops + 1];
    int plan_end[kMaxStops + 1] = {256, 256, 256, 256};

    void follow(const Plan& plan);  // this plan in every race
};

struct Race {
    int num_cars = 0;
    int lap = 0;  // completed
    int laps = 0;  // race distance
    Car cars[kMaxCars];
    // Cars, one bit each, that follow their plans to the lap, like the car whose plans are compared: no random shift, no
    // stop to cover another one, and focus_window instead of stop_window and sc_age.
    uint32_t firm = 0;

    // A lap on a compound costs offset + wear * (laps done by the tyres); after a stop, also Car::used_ms.
    int tyre_offset_ms[kCompounds] = {};
    int tyre_wear_ms[kCompounds] = {};
    int tyre_life[kCompounds] = {};  // the longest stint that a plan may have; the rules do not use it

    // Tables of 256 equally likely values.
    int16_t lap_noise_ms[256] = {};  // each car, each lap
    int16_t pass_ms[256] = {};  // how much faster a car's lap must be to pass the next one, each lap
    int16_t pit_delay_ms[256] = {};  // each stop
    int16_t normal[256] = {};  // standard normal * 1024, for the pace of the day
    int8_t plan_shift[256] = {};  // laps by which a planned stop moves
    int8_t sc_age[256] = {};  // each car: how old its tyres must be for a stop when a safety car comes out
    int8_t sc_laps[256] = {};  // length of a safety car period
    int8_t vsc_laps[256] = {};

    // By phase: green, virtual safety car, safety car.
    int pit_loss_ms[kPhases] = {};  // of the fastest stop, against a car that drives on
    int follow_gap_ms[kPhases] = {};  // the closest a car follows another across the line
    int stop_window[kPhases] = {};  // a stop planned within this many laps is made now
    // The same for the car whose plans are compared, and for those that are firm. It does not hold for the safety car or
    // VSC that is out at the start, because what to do about that one is for the plans to say.
    int focus_window[kPhases] = {};

    // Under green, a car that would cross the line within wake_ms of the car ahead drives in its dirty air. That costs it
    // wake_cost / 256 of every millisecond that it would be closer than that.
    int wake_ms = 0;
    int wake_cost = 0;

    // Behind the safety car the field closes up: by this much per lap, from the second lap of the period on.
    int sc_catch_ms = 0;

    int cover_gap_ms = 0;  // a stop by a car this close behind brings the next stop of the car ahead
    int cover_laps = 0;    //   forward by this many laps

    // Chances per lap are 1 / span: the event falls on a lap drawn evenly from the next `span` laps. 0: never.
    int sc_span = 0;  // a safety car that no retirement in the simulation explains
    int vsc_span = 0;
    int sc_per_retirement = 0;  // out of 256
    int vsc_per_retirement = 0;  // out of 256

    // A safety car or VSC that is out at the end of the current lap: the laps it has lasted (0: it comes out now), and
    // a table of how many more it will last. set_neutral() fills in all three.
    int neutral_phase = kGreen;
    int neutral_laps = 0;
    int8_t neutral_left[256] = {};
};

// Times are relative: a car that laps like the reference car on new tyres of zero offset stays where it is. The
// leader starts at kTimeOrigin, and every running car stays inside [0, kOutTime), so a time fits 23 bits.
constexpr int kTimeOrigin = 1 << 17;
constexpr int kOutTime = 1 << 22;  // retired cars come after all others, the last to retire first

// Laps between two planned stops, and between the last one and the finish. Tyres that have done less are not changed
// early, whatever happens.
constexpr int kMinStint = 5;

// Throws std::invalid_argument when a time could leave that range, or a parameter its own.
void check(const Race& race);

// A safety car or VSC that has been out for this many laps. It will be as long as one of those in sc_laps or vsc_laps
// that lasted at least as long.
void set_neutral(Race& race, Phase phase, int laps);

// Moves every pace by the same amount, which changes no race, so that no car can gain on the reference car by its pace.
void normalize_pace(Race& race);

// The place of a car that is still in the race after race.lap: 1 for the leader.
int place(const Race& race, int car);

}  // namespace f1
