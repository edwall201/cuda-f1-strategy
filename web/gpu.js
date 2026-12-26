// The engine gpu_web: the design of gpu_v6 in WGSL, for any GPU that a browser can use. src/browser/gpu_web.cpp puts the question
// into words for it, and web/worker.js starts it.
//
// A batch of races takes four kernels, which hand their results on in buffers: `set up` draws everything that is random, `first
// group` runs the races under the first 16 plans and saves them for the others, `later groups` goes on from there under the
// others, 16 at a time, and `count` adds up what came out. WGSL has no templates, so JavaScript writes the unrolled loops.
'use strict';

const THREADS = 64;                        // of a workgroup
const LANES = 16;                          // of a race: the plans of a group
const CARS = 1024, CAR = 32, ORDER = CARS + 22 * CAR;  // in `words`: the cars, the words of a car, the running order
const ROW = 24;                            // words that are drawn for a lap: of 22 cars, what happens, who retires
const START = 68;                          // of a race just before a lap: 22 keys, 22 states, 22 records, the lap
const COUNTS = 51;                         // of a plan, see count()
const BINDINGS = [[0, 1, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7], [0, 7, 8]];  // of the kernels

const times = (n, text, from = 0) => Array.from({length: n}, (_, i) => text(i + from)).join('\n');

// Key, state, record and plan have the same bits as in gpu_v6.
const common = `
struct Race {
  seed: vec2u, first_race: vec2u,
  laps: i32, lap: i32, cars: i32, laps_to_go: u32,
  firm: u32, wake_ms: i32, wake_cost: i32, sc_catch_ms: i32,
  cover_gap_ms: i32, cover_laps: i32, focus: u32, other: u32,
  sc_span: u32, vsc_span: u32, sc_per_retirement: u32, vsc_per_retirement: u32,
  neutral_phase: u32, neutral_laps: i32, races: u32, plans: u32,
  pit_loss_ms: vec4i, follow_gap_ms: vec4i, stop_window: vec4i, focus_window: vec4i,
  tyre_offset_ms: vec4i, tyre_wear_ms: vec4i,
}
const GREEN = 0u;
const VSC = 1u;
const SAFETY_CAR = 2u;
const PACE_BIAS = 32768;
const FIT_BIAS = 128;
const MIN_STINT = 5;
const NEVER = 127;
const OUT_TIME = 1 << 22u;
const REST = (1u << 22u) - 1u;
@group(0) @binding(0) var<uniform> race: Race;
@group(0) @binding(1) var<storage, read> words: array<u32>;

fn upper(word: u32) -> i32 { return i32(word) >> 16u; }
fn lower(word: u32) -> i32 { return i32(word << 16u) >> 16u; }
fn byte_of(word: u32, i: u32) -> u32 { return extractBits(word, 8u * i, 8u); }
fn has(mask: u32, i: u32) -> bool { return ((mask >> i) & 1u) != 0u; }
fn pack_state(next_stop: i32, wear: i32, pace: i32) -> u32 {
  return (u32(next_stop) << 25u) | (u32(pace + PACE_BIAS) << 8u) | u32(wear);
}
fn make_record(fitted: i32, compound: u32, rest: u32) -> u32 {
  return (u32(fitted + FIT_BIAS) << 24u) | (compound << 22u) | rest;
}
fn rest_of(plan: u32) -> u32 { return ((plan & 0xfffffu) << 2u) | 3u; }
`;

// Everything that is random. The first threads draw what is drawn once per race, one thread for all of its cars. The others
// draw what is drawn for each car on each lap, one run of Philox for eight cars.
const setUp = () => `${common}
@group(0) @binding(3) var<storage, read_write> fixed: array<u32>;   // [race][car]: pace + PACE_BIAS | sc_age << 24
@group(0) @binding(4) var<storage, read_write> luck: array<u32>;    // [race][lap][ROW], a car: pass_ms | lap_noise_ms << 16
@group(0) @binding(5) var<storage, read_write> delays: array<u32>;  // [race][lap][11]: pit_delay_ms of two cars
@group(0) @binding(6) var<storage, read_write> starts: array<u32>;  // [group][race][START]

fn upper_half(a: u32, b: u32) -> u32 {  // of a * b, which WGSL does not have
  let a0 = a & 0xffffu; let a1 = a >> 16u; let b0 = b & 0xffffu; let b1 = b >> 16u;
  let low = a0 * b1;
  let middle = ((a0 * b0) >> 16u) + (low & 0xffffu) + a1 * b0;
  return a1 * b1 + (low >> 16u) + (middle >> 16u);
}
fn philox(draw: u32, number: vec2u) -> vec4u {
  var x = vec4u(draw, 0u, number);
  var key = race.seed;
  ${times(7, () => `x = vec4u(upper_half(x.z, 0xCD9E8D57u) ^ x.y ^ key.x, x.z * 0xCD9E8D57u,
            upper_half(x.x, 0xD2511F53u) ^ x.w ^ key.y, x.x * 0xD2511F53u);
  key += vec2u(0x9E3779B9u, 0xBB67AE85u);`)}
  return x;
}
fn number_of(r: u32) -> vec2u {
  let low = race.first_race.x + r;
  return vec2u(low, race.first_race.y + u32(low < r));
}

var<private> phases: array<u32, 6>;  // one bit per lap: the safety cars, then the VSCs
fn add_phase(kind: u32, first: i32, count: i32) {
  for (var lap = first; lap < first + count && lap <= race.laps; lap++) {
    phases[select(3u, 0u, kind == SAFETY_CAR) + (u32(lap) >> 5u)] |= 1u << (u32(lap) & 31u);
  }
}
fn phase_at(lap: i32) -> u32 {
  let i = u32(lap) >> 5u; let bit = 1u << (u32(lap) & 31u);
  return select(select(GREEN, VSC, (phases[3u + i] & bit) != 0u), SAFETY_CAR, (phases[i] & bit) != 0u);
}
fn lap_from(word: u32, span: u32) -> i32 {
  return select(race.lap + 1 + i32(((word & 0xffffu) * span) >> 16u), NEVER, span == 0u);
}

// The plan of a rival for this race: see draw_plan() in src/cpu/cpu_ref.cpp.
fn moved(plan: u32, word: u32) -> u32 {
  var result = 0u;
  var earliest = race.lap + 1;
  var over = false;
  for (var k = 0u; k < 3u; k++) {
    let stop = (plan >> (18u - 9u * k)) & 511u;
    var lap = i32(stop >> 2u);
    over = over || lap == NEVER;
    if (!over) {
      lap += upper(words[512u + byte_of(word, 1u + k)]) >> 8u;
      lap = max(select(lap, min(lap, race.laps - 1), k == 0u), earliest);
      over = k > 0u && lap > race.laps - MIN_STINT;
      earliest = lap + MIN_STINT;
    }
    result = (result << 9u) | (u32(select(lap, NEVER, over)) << 2u) | (stop & 3u);
  }
  return result;
}

fn set_up(r: u32) {
  let number = number_of(r);
  let mine = philox(256u + 11u, number);
  let rows = r * race.laps_to_go * ${ROW}u;
  let start = r * ${START}u;
  for (var i = 0u; i < race.laps_to_go; i++) { luck[rows + i * ${ROW}u + 23u] = 0u; }
  var draw: vec4u;
  for (var c = 0u; c < 22u; c++) {
    if (c % 2u == 0u) { draw = philox(256u + c / 2u, number); }
    let word = select(draw.xy, draw.zw, c % 2u == 1u);
    let car = ${CARS}u + c * ${CAR}u;
    let tyres = words[car];
    let compound = tyres & 3u;
    let is_out = (tyres & 4u) != 0u;
    let age = i32(tyres >> 8u);
    let is_firm = has(race.firm, c);
    if (!is_out) {
      let out_lap = lap_from(word.x, words[car + 3u]);
      if (out_lap <= race.laps) {
        luck[rows + u32(out_lap - race.lap - 1) * ${ROW}u + 23u] |= 1u << c;
        let cause = byte_of(word.x, 2u);
        let periods = words[512u + byte_of(word.x, 3u)];
        if (cause < race.sc_per_retirement) {
          add_phase(SAFETY_CAR, out_lap, i32(byte_of(periods, 1u)));
        } else if (cause < race.sc_per_retirement + race.vsc_per_retirement) {
          add_phase(VSC, out_lap, i32(byte_of(periods, 0u)));
        }
      }
    }
    var stops = 0u;
    while (byte_of(mine.y, 3u) >= words[car + 10u + stops]) { stops++; }
    var plan = words[car + 14u + stops];
    if (!is_firm) { plan = moved(plan, word.y); }
    let sc_age = select(byte_of(words[512u + byte_of(word.y, 3u)], 2u), u32(NEVER), is_firm);
    let pace = i32(words[car + 1u]) + ((lower(words[byte_of(word.y, 0u)]) * i32(words[car + 2u])) >> 10u);
    let wear = race.tyre_wear_ms[compound];
    let state = pack_state(i32(plan >> 20u), wear, pace + race.tyre_offset_ms[compound] + wear * age);
    fixed[r * 22u + c] = u32(pace + PACE_BIAS) | (sc_age << 24u);
    starts[start + c] = words[${ORDER}u + c];
    starts[start + 22u + c] = select(state, 0u, is_out);
    starts[start + 44u + c] = make_record(race.lap - age, compound, rest_of(plan));
  }
  starts[start + 66u] = u32(race.lap + 1);

  if (race.neutral_laps > 0 && race.neutral_phase != GREEN) { add_phase(race.neutral_phase, race.lap, 1); }
  add_phase(SAFETY_CAR, lap_from(mine.x, race.sc_span), i32(byte_of(words[512u + byte_of(mine.x, 2u)], 1u)));
  add_phase(VSC, lap_from(mine.y, race.vsc_span), i32(byte_of(words[512u + byte_of(mine.y, 2u)], 0u)));
  if (race.neutral_phase != GREEN) { add_phase(race.neutral_phase, race.lap + 1, i32(words[768u + byte_of(mine.x, 3u)])); }

  // What happens on a lap: the phase | whether a safety car comes out << 2 | whether what there was at the start still goes on
  // << 3 | the green laps before it << 8.
  var green = 0u;
  var before = phase_at(race.lap);
  var still = race.neutral_phase != GREEN;
  for (var i = 0u; i < race.laps_to_go; i++) {
    let phase = phase_at(race.lap + 1 + i32(i));
    let comes_out = phase == SAFETY_CAR && before != SAFETY_CAR;
    still = still && phase == race.neutral_phase;
    luck[rows + i * ${ROW}u + 22u] = phase | (u32(comes_out) << 2u) | (u32(still) << 3u) | (green << 8u);
    green += u32(phase == GREEN);
    before = phase;
  }
}

fn draw_lap(i: u32) {
  let row = i / 3u; let draw = i % 3u;  // row: of all races
  if (row >= race.races * race.laps_to_go) { return; }
  let bits = philox(3u * (u32(race.lap) + 1u + row % race.laps_to_go) + draw, number_of(row / race.laps_to_go));
  ${times(4, two => `if (${two === 3 ? 'draw < 2u' : 'true'}) {
    let word = bits[${two}]; let others = vec2u(words[256u + byte_of(word, 1u)], words[256u + byte_of(word, 3u)]);
    let to = row * ${ROW}u + draw * 8u + ${2 * two}u;
    luck[to] = (words[byte_of(word, 0u)] & 0xffff0000u) | (others.x >> 16u);
    luck[to + 1u] = (words[byte_of(word, 2u)] & 0xffff0000u) | (others.y >> 16u);
    delays[row * 11u + draw * 4u + ${two}u] = (others.x & 0xffffu) | (others.y << 16u);
  }`)}
}

@compute @workgroup_size(${THREADS})
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) thread: u32) {
  let i = group.x * ${THREADS}u + thread;
  let laps = (race.races + ${THREADS - 1}u) / ${THREADS}u * ${THREADS}u;  // where they begin
  if (i < race.races) { set_up(i); } else if (i >= laps) { draw_lap(i - laps); }
}`;

// The races, with their laps as in simulate() of gpu_v6. N: a number of cars known to the compiler. Those that the race does
// not have are out from the start. The state of the cars is in the memory of the workgroup, and everything else in registers.
const races = (N, isFirst) => `${common}
@group(0) @binding(2) var<storage, read> plans: array<u32>;  // sorted by the first stop; then the first stops of the later groups
@group(0) @binding(3) var<storage, read> fixed: array<u32>;
@group(0) @binding(4) var<storage, read> luck: array<u32>;
@group(0) @binding(5) var<storage, read> delays: array<u32>;
@group(0) @binding(6) var<storage, ${isFirst ? 'read_write' : 'read'}> starts: array<u32>;
// [race][plan][2]: finish | whether the car has retired << 5 | place of the other car << 8; a hash of the whole result
@group(0) @binding(7) var<storage, read_write> ends: array<u32>;

const NOBODY = -(1 << 30u) | 0xf8;
const OUT_KEY = OUT_TIME << 8u;
var<workgroup> states: array<u32, ${24 * THREADS}>;  // [car][thread]
var<private> records: array<u32, 24>;

fn with_car(key: i32, other: i32) -> i32 { return (key & ~255) | (other & 255); }
fn with_next_stop(state: u32, lap: i32) -> u32 { return (state & 0x01ffffffu) | (u32(lap) << 25u); }
fn fitted_of(record: u32) -> i32 { return i32(record >> 24u) - FIT_BIAS; }

@compute @workgroup_size(${THREADS})
fn main(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
  let i = id.x * ${THREADS / LANES}u + thread / ${LANES}u;  // the races of one group, then those of the next one
  let r = i % race.races;
  let group = i / race.races${isFirst ? '' : ' + 1u'};
  let place = group * ${LANES}u + thread % ${LANES}u;
  if (${isFirst ? 'group > 0u || ' : ''}place >= race.plans) { return; }
  let plan = plans[place];
  let start = i * ${START}u${isFirst ? '' : ` + race.races * ${START}u`};
  let rows = r * race.laps_to_go;

  var key0 = 0;
  ${times(N, p => `var key${p} = i32(starts[start + ${p - 1}u]);`, 1)}
  for (var c = 0u; c < ${N}u; c++) {
    states[c * ${THREADS}u + thread] = starts[start + 22u + c];
    records[c] = starts[start + 44u + c];
  }
  let own_state = starts[start + 22u + race.focus];
  if (own_state != 0u) { states[race.focus * ${THREADS}u + thread] = with_next_stop(own_state, i32(plan >> 20u)); }
  records[race.focus] = (records[race.focus] & ~REST) | rest_of(plan);
  ${isFirst ? `
  // The plan that stops last saves the race for the later groups.
  let groups = (race.plans + ${LANES - 1}u) / ${LANES}u;
  var next_group = 1u;
  var group_stop = 1000;
  if (place == min(1u, race.plans - 1u) && groups > 1u) { group_stop = i32(plans[race.plans]); }` : ''}

  for (var lap = i32(starts[start + 66u]); lap <= race.laps; lap++) {
    let row = rows + u32(lap - race.lap - 1);
    let what = luck[row * ${ROW}u + 22u];
    let phase = what & 3u;
    let is_green = phase == GREEN;
    let comes_out = (what & 4u) != 0u;
    let still = (what & 8u) != 0u;
    var green = i32(what >> 8u);
    ${isFirst ? `
    if (group_stop <= lap + race.focus_window[phase]) {
      let waits = is_green || still || lap - 1 - fitted_of(records[race.focus]) < MIN_STINT;
      while (group_stop <= lap + select(race.focus_window[phase], 0, waits)) {
        let to = (next_group * race.races + r) * ${START}u;
        ${times(N, p => `starts[to + ${p - 1}u] = u32(key${p});`, 1)}
        for (var c = 0u; c < ${N}u; c++) {
          starts[to + 22u + c] = states[c * ${THREADS}u + thread];
          starts[to + 44u + c] = records[c];
        }
        starts[to + 66u] = u32(lap);
        next_group++;
        group_stop = 1000;
        if (next_group < groups) { group_stop = i32(plans[race.plans + next_group - 1u]); }
      }
    }` : ''}
    let gap = race.follow_gap_ms[phase] << 8u;
    let catch_up = select(0, race.sc_catch_ms, phase == SAFETY_CAR && !comes_out);

    // Cars that do something this lap that was not in their plan. It becomes their plan.
    var early = 0u;
    let retires = luck[row * ${ROW}u + 23u];
    if (!is_green) {
      let cheap_stop = comes_out && lap <= race.laps - MIN_STINT;
      let focus_window = select(race.focus_window[phase], 0, still);
      let most = select(max(race.stop_window[phase], focus_window), NEVER, cheap_stop);
      for (var c = 0u; c < ${N}u; c++) {
        let s = states[c * ${THREADS}u + thread];
        let ahead = i32(s >> 25u) - lap;
        if (ahead > 0 && ahead <= most) {
          let age = lap - 1 - fitted_of(records[c]);
          let window = select(race.stop_window[phase], focus_window, has(race.firm, c));
          if ((age >= MIN_STINT && ahead <= window) || (cheap_stop && age >= i32(fixed[r * 22u + c] >> 24u))) {
            early |= 1u << c;
            states[c * ${THREADS}u + thread] = with_next_stop(s, lap);
          }
        }
      }
    }
    for (var cars = retires; cars != 0u; cars &= cars - 1u) { states[countTrailingZeros(cars) * ${THREADS}u + thread] = 0u; }

    // The field, from the front.
    let laps_worn = select(0u, u32(green) << 8u, is_green);
    let pace_mask = select(0u, 0x01ffff00u, is_green);
    let no_pace = select(u32(PACE_BIAS - catch_up) << 8u, 0u, is_green);
    let wake_cost = select(0, race.wake_cost, is_green);
    let due = u32(lap + 1) << 25u;
    let pit_loss = race.pit_loss_ms[phase] + catch_up;
    var last = select(NOBODY, with_car(key1 - gap, 0xf8), phase == SAFETY_CAR);
    var last_own = 0;
    var stops = 0u;
    var covers = 0u;
    var before_stop = 0;
    var state_ahead = ~0u;
    var disorder = false;
    ${times(N, p => `{
      let k = key${p};
      let car = (u32(k) >> 3u) & 31u;
      let s = states[car * ${THREADS}u + thread];
      let drawn = i32(luck[row * ${ROW}u + car]);
      let own = i32((s & 0xffu) * laps_worn + ((s & pace_mask) | no_pace)) + (((drawn >> 16u) - PACE_BIAS) << 8u);
      let alone = (k & ~255) + own;
      let closer = (last + (race.wake_ms << 8u) - alone) >> 8u;
      let queue = last;
      var placed = queue;
      var next_last = with_car(max(alone + max(closer, 0) * wake_cost, last + gap), k);
      var next_own = own;
      let leaves = s < due;
      let passes = (closer > race.wake_ms) & (last_own > own + ((drawn << 16u) >> 8u));  // && would be a branch
      if (leaves | passes) {
        let ahead = key${Math.max(p - 2, 0)};
        let ahead_stopped = state_ahead < due;
        if (leaves) {
          if (k >= OUT_KEY) {
            next_last = k;
          } else {
            before_stop = select(ahead, before_stop, ahead_stopped);
            next_last = queue;
            next_own = last_own;
            stops |= 1u << car;
            if (has(retires, car)) {
              placed = ((OUT_TIME + race.laps - lap) << 8u) | i32(car << 3u);
            } else {
              let delay = i32((delays[row * 11u + car / 2u] >> (16u * (car & 1u))) << 16u) >> 16u;
              placed = with_car(alone + ((pit_loss + delay) << 8u), k);
              disorder = disorder | (placed < queue);
              ${p > 1 ? `
              if ((k >> 8u) - (key${p - 1} >> 8u) <= race.cover_gap_ms) {
                covers |= 1u << ((u32(key${p - 1}) >> 3u) & 31u);
              }` : ''}
            }
          }
        } else if (is_green) {
          placed = with_car(max(alone, select(ahead, before_stop, ahead_stopped) + gap), k);
          next_last = max(queue, with_car(placed + gap, queue));
          next_own = last_own;
        }
      }
      key${p - 1} = placed;
      last = next_last;
      last_own = next_own;
      state_ahead = s;
    }`, 1)}
    key${N} = last;
    green += i32(is_green);

    if (stops != 0u) {
      for (var rounds = select(countOneBits(stops), ${N + 1}u, disorder); rounds > 0u; rounds--) {
        var latest = key0;
        ${times(N, p => `{ let k = key${p}; key${p - 1} = min(latest, k); latest = max(latest, k); }`, 1)}
        key${N} = latest;
      }
      for (var cars = covers & ~stops; cars != 0u; cars &= cars - 1u) {
        let c = countTrailingZeros(cars);
        let s = states[c * ${THREADS}u + thread];
        if (!has(race.firm, c) && i32(s >> 25u) != NEVER && lap - fitted_of(records[c]) >= MIN_STINT) {
          states[c * ${THREADS}u + thread] = with_next_stop(s, max(lap + 1, i32(s >> 25u) - race.cover_laps));
        }
      }
      for (var cars = stops & ~retires; cars != 0u; cars &= cars - 1u) {
        let c = countTrailingZeros(cars);
        let car = ${CARS}u + c * ${CAR}u;
        let old = records[c];
        let old_compound = (old >> 22u) & 3u;
        var fresh = (old >> 20u) & 3u;
        if (phase == SAFETY_CAR && has(early, c)) {
          let best = words[car + 18u + (u32(lap) >> 3u)] >> (4u * (u32(lap) & 7u));
          fresh = select((best >> 2u) & 3u, best & 3u, (best & 3u) != old_compound);
        }
        let used = i32(words[car + 4u + 2u * fresh + u32(fresh == old_compound && fitted_of(old) > race.lap)]);
        let wear = race.tyre_wear_ms[fresh];
        let pace = i32(fixed[r * 22u + c] & 0xffffffu) - PACE_BIAS + race.tyre_offset_ms[fresh] + used - wear * green;
        states[c * ${THREADS}u + thread] = pack_state(i32((old >> 13u) & 127u), wear, pace);
        records[c] = make_record(lap, fresh, ((old << 9u) & REST) | 0x1ffu);
      }
    }
  }

  var hash = 0u;
  var end = 0u;
  ${times(N, p => `if (${p} <= race.cars) {
    let c = (u32(key${p}) >> 3u) & 31u;
    hash += (u32(key${p}) >> 8u) * (0x9E3779B1u * (2u * c + 1u));
    if (c == race.focus) { end |= ${p - 1}u | (u32(key${p} >= OUT_KEY) << 5u); }
    if (c == race.other) { end |= ${p}u << 8u; }
  }`, 1)}
  hash ^= (race.first_race.x + r) * 0x85EBCA77u;
  hash = (hash ^ (hash >> 16u)) * 0x7FEB352Du;
  hash = (hash ^ (hash >> 15u)) * 0x846CA68Bu;
  let to = (r * race.plans + place) * 2u;
  ends[to] = end;
  ends[to + 1u] = hash ^ (hash >> 16u);
}`;

// What came out, as in struct Tally. A workgroup counts 2048 races of a plan: 22 places of the car, 22 of the other one, retired,
// wins gained and lost, places gained (+ 21 per race, so that none is negative) and their squares, and the checksum in two words.
const count = () => `${common}
@group(0) @binding(7) var<storage, read> ends: array<u32>;
@group(0) @binding(8) var<storage, read_write> counts: array<atomic<u32>>;
var<workgroup> sums: array<atomic<u32>, ${COUNTS}>;

@compute @workgroup_size(${THREADS})
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) thread: u32) {
  let plan = group.y;
  var retired = 0u; var gained = 0u; var lost = 0u; var places = 0u; var squares = 0u; var low = 0u; var high = 0u;
  for (var i = thread; i < 2048u; i += ${THREADS}u) {
    let r = group.x * 2048u + i;
    if (r >= race.races) { break; }
    let row = r * race.plans * 2u;
    let end = ends[row + plan * 2u];
    let hash = ends[row + plan * 2u + 1u];
    let finish = i32(end & 31u);
    let first = i32(ends[row] & 31u);
    let other = end >> 8u;
    atomicAdd(&sums[finish], 1u);
    if (other != 0u) { atomicAdd(&sums[21u + other], 1u); }
    retired += (end >> 5u) & 1u;
    gained += u32(finish == 0 && first != 0);
    lost += u32(finish != 0 && first == 0);
    places += u32(first - finish + 21);
    squares += u32((first - finish) * (first - finish));
    low += hash & 0xffffu;
    high += hash >> 16u;
  }
  atomicAdd(&sums[44], retired); atomicAdd(&sums[45], gained); atomicAdd(&sums[46], lost);
  atomicAdd(&sums[47], places); atomicAdd(&sums[48], squares); atomicAdd(&sums[49], low); atomicAdd(&sums[50], high);
  workgroupBarrier();
  let to = plan * ${COUNTS}u;
  if (thread < 49u) { atomicAdd(&counts[to + thread], atomicLoad(&sums[thread])); }
  if (thread == 49u) {
    let halves = atomicLoad(&sums[50]);
    let sum = atomicLoad(&sums[49]) + (halves << 16u);
    let before = atomicAdd(&counts[to + 49u], sum);
    atomicAdd(&counts[to + 50u], (halves >> 16u) + u32(sum < (halves << 16u)) + u32(before + sum < before));
  }
}`;

const MOST_RACES = 8192;   // of a batch
const MOST_MS = 12;        // that it should take: the GPU has to draw the screen, too

// Promises the GPU of the browser, or null if there is none for us. One that is made of software is slower than the workers, but
// good enough for a test.
async function openGPU({software = false} = {}) {
  const adapter = await navigator.gpu?.requestAdapter({powerPreference: 'high-performance'});
  if (!adapter || (adapter.info.isFallbackAdapter && !software)) return null;
  const device = await adapter.requestDevice(), {limits} = device, {vendor, architecture} = adapter.info;
  const maker = {nvidia: 'NVIDIA', amd: 'AMD', intel: 'Intel', apple: 'Apple'}[vendor] ?? vendor;
  const buffers = {}, kernels = {};  // by the number of cars that they are for: 20 or 22
  let trouble = null;  // why the GPU cannot be used any more
  let speed = 100;     // races per ms under one plan, a guess until it is known

  const gpu = {
    name: [maker, 'GPU', architecture && `(${architecture})`].filter(Boolean).join(' '),
    runs: 0,
    giveUp(reason) {
      if (!trouble) console.warn(`The GPU is not used any more. ${trouble = reason}`);
    },
    // Whether there are kernels for so many cars. If not, they are on their way.
    isReady(cars) {
      const n = cars <= 20 ? 20 : 22;
      kernels[n] ??= {};
      kernels[n].promise ??= compile(n).then(list => { kernels[n].list = list; }, ({message}) => gpu.giveUp(message));
      return !trouble && !!kernels[n].list;
    },
    // Promises the counts of each plan, or null if the GPU has failed.
    run: (...question) => run(...question).catch(({message}) => { gpu.giveUp(message); }).then(counts => trouble ? null : counts),
  };
  device.lost.then(({message}) => gpu.giveUp(message));
  device.onuncapturederror = ({error}) => gpu.giveUp(error.message);
  gpu.isReady(20);
  return gpu;

  function compile(n) {
    const code = {'set up': setUp(), 'first group': races(n, true), 'later groups': races(n, false), count: count()};
    return Promise.all(Object.entries(code).map(([label, code]) =>
      device.createComputePipelineAsync({label, layout: 'auto', compute: {module: device.createShaderModule({label, code})}})));
  }

  function buffer(name, words, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC) {
    if (!(buffers[name]?.size >= 4 * words)) {
      buffers[name]?.destroy();
      buffers[name] = device.createBuffer({label: name, size: 4 * words, usage});
    }
    return buffers[name];
  }

  // The question comes as three arrays of words: struct Race, what the kernels know as `words`, and the plans. most: races of a
  // batch, or 0 for as many as seem good.
  async function run(numbers, words, plans, most) {
    const [, , first, high, , , cars, laps] = numbers, [races, n] = numbers.slice(22);
    const groups = Math.ceil(n / LANES), lanes = groups * LANES, since = performance.now();
    // Words per race in the buffers for a batch.
    const each = {fixed: 22, luck: ROW * laps, delays: 11 * laps, starts: START * groups, ends: 2 * n};
    const fits = Math.min(limits.maxStorageBufferBindingSize / 4 / Math.max(...Object.values(each)),
      limits.maxComputeWorkgroupsPerDimension * THREADS / Math.max(3 * laps + 2, lanes), MOST_RACES);
    const batch = Math.min(races, most || 2 ** Math.floor(Math.log2(Math.min(fits, Math.max(speed * MOST_MS / lanes, THREADS)))));
    const all = [
      buffer('numbers', numbers.length, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST),
      buffer('words', words.length), buffer('plans', plans.length),
      ...Object.entries(each).map(([name, words]) => buffer(name, words * batch)), buffer('counts', COUNTS * n)];
    const back = buffer('back', COUNTS * n, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const jobs = kernels[cars <= 20 ? 20 : 22].list.map((kernel, k) => [kernel, device.createBindGroup({
      layout: kernel.getBindGroupLayout(0), entries: BINDINGS[k].map(binding => ({binding, resource: {buffer: all[binding]}})),
    })]);
    device.queue.writeBuffer(buffers.words, 0, words);
    device.queue.writeBuffer(buffers.plans, 0, plans);

    let before = null;  // the batch before the last one: at most two wait, or the screen would have to wait for all
    for (let done = 0; done < races; done += batch) {
      const some = Math.min(batch, races - done), encoder = device.createCommandEncoder();
      numbers.set([first + done, high + (first + done >= 2 ** 32)], 2);
      numbers[22] = some;
      device.queue.writeBuffer(buffers.numbers, 0, numbers);
      if (done === 0) encoder.clearBuffer(buffers.counts);
      const pass = encoder.beginComputePass(), units = threads => Math.ceil(threads / THREADS);
      const sizes = [[units(some) + units(some * laps * 3)], [units(some * LANES)], [units(some * (lanes - LANES))],
        [Math.ceil(some / 2048), n]];
      for (const [k, [kernel, group]] of jobs.entries()) {
        if (sizes[k][0] === 0) continue;  // there is only one group
        pass.setPipeline(kernel);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(...sizes[k]);
      }
      pass.end();
      if (done + some === races) encoder.copyBufferToBuffer(buffers.counts, 0, back, 0, 4 * COUNTS * n);
      device.queue.submit([encoder.finish()]);
      const last = device.queue.onSubmittedWorkDone();
      await before;
      before = last;
    }
    await back.mapAsync(GPUMapMode.READ, 0, 4 * COUNTS * n);
    const counts = new Uint32Array(back.getMappedRange(0, 4 * COUNTS * n)).slice();
    back.unmap();
    gpu.runs++;
    speed = Math.max(speed / 2, races * lanes / (performance.now() - since));
    return counts;
  }
}
