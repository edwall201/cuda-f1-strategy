// Which random bits decide what. Every engine draws the same bits, so all of them simulate the same races.
//
// Philox's key is the seed and its counter (draw, 0, race). A lap uses three draws: 16 bytes for eight cars each,
//   byte 2 * car       index into lap_noise_ms
//   byte 2 * car + 1   index into pass_ms, or into pit_delay_ms when the car stops
// with bytes counted from the lowest of word 0. The draws from kSetupDraw on are made once per race. Each has two
// words for two cars:
//   word 0             bits 0-15 the lap of the retirement, 16-23 whether it brings out a safety car, 24-31 for how long
//   word 1             bits 0-7 the pace of the day, 8-15, 16-23 and 24-31 the shifts of the three planned stops;
//                      24-31 also index sc_age, since few cars ever make a third stop
// and the two words after the last car's are for the race itself:
//   word 0             bits 0-15 the lap of a safety car that no retirement brings out, 16-23 how long it stays, 24-31
//                      how long the one stays that is out at the start
//   word 1             bits 0-15 and 16-23 the same for a VSC, 24-31 which plan the cars follow
#pragma once

#include "f1/philox.h"
#include "f1/race.h"

namespace f1 {

constexpr int kDrawsPerLap = 3;
constexpr int kCarsPerDraw = 8;
constexpr int kSetupDraw = 256;
constexpr int kSetupCarsPerDraw = 2;
constexpr int kSetupRaceSlot = kMaxCars;  // its draw is kSetupDraw + kMaxCars / 2

F1_HD Philox lap_draw(uint64_t seed, uint64_t race, int lap, int index) {
    return philox(static_cast<uint32_t>(kDrawsPerLap * lap + index), 0u, static_cast<uint32_t>(race),
                  static_cast<uint32_t>(race >> 32), static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
}

F1_HD Philox setup_draw(uint64_t seed, uint64_t race, int index) {
    return philox(static_cast<uint32_t>(kSetupDraw + index), 0u, static_cast<uint32_t>(race),
                  static_cast<uint32_t>(race >> 32), static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
}

}  // namespace f1
