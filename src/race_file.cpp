#include "f1/race_file.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "f1/data.h"

namespace f1 {
namespace {

double normal_quantile(double p) {
    double lo = -9.0;
    double hi = 9.0;
    for (int i = 0; i < 80; ++i) {
        const double mid = 0.5 * (lo + hi);
        (0.5 * std::erfc(-mid / std::sqrt(2.0)) < p ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

// One line of the file, read word by word.
class Line {
public:
    Line(const std::string& text, const std::string& where) : in_(text), where_(where) {}

    [[noreturn]] void fail(const std::string& what) const { throw std::runtime_error(where_ + ": " + what); }

    std::string word() {
        std::string w;
        if (!(in_ >> w)) {
            fail("the line ends too early");
        }
        return w;
    }

    double number(const std::string& text) const {
        std::size_t used = 0;
        double v = 0.0;
        try {
            v = std::stod(text, &used);
        } catch (const std::exception&) {
            used = 0;
        }
        if (used == 0 || used != text.size() || !std::isfinite(v)) {
            fail("not a number: " + text);
        }
        return v;
    }

    int integer(const std::string& text) const {
        const double v = number(text);
        if (std::abs(v) > 1e7) {  // so that nothing overflows before check() has had a look at the race
            fail("out of range: " + text);
        }
        return static_cast<int>(std::lround(v));
    }

    int integer() { return integer(word()); }

    bool more() { return !(in_ >> std::ws).eof(); }

    std::vector<int> integers() {  // at least one
        std::vector<int> out = {integer()};
        while (more()) {
            out.push_back(integer());
        }
        return out;
    }

    int compound() {
        const std::string name = word();
        const int c = parse_compound(name);
        if (c < 0) {
            fail("unknown compound " + name);
        }
        return c;
    }

    std::string rest() {
        std::string text;
        std::getline(in_ >> std::ws, text);
        return text;
    }

    // "lap compound lap compound ...", with -1 for a compound that there is not.
    std::vector<Stop> stops() {
        std::vector<Stop> out;
        for (std::string lap; in_ >> lap;) {
            out.push_back({integer(lap), parse_compound(word())});
        }
        return out;
    }

    // "a:b c:d ..."
    std::vector<std::pair<double, double>> pairs() {
        std::vector<std::pair<double, double>> out;
        for (std::string w; in_ >> w;) {
            const std::string::size_type colon = w.find(':');
            if (colon == std::string::npos) {
                fail("expected a:b instead of " + w);
            }
            out.emplace_back(number(w.substr(0, colon)), number(w.substr(colon + 1)));
        }
        if (out.empty()) {
            fail("the table is empty");
        }
        return out;
    }

private:
    std::istringstream in_;
    std::string where_;
};

template <typename T>
T checked(Line& line, double value) {
    const long long v = std::llround(value);
    if (v < std::numeric_limits<T>::min() || v > std::numeric_limits<T>::max()) {
        line.fail("value out of range in a table");
    }
    return static_cast<T>(v);
}

// level:value, the quantile function at some levels from 0 to 1.
template <typename T>
void read_quantiles(Line& line, T (&table)[256]) {
    const auto knots = line.pairs();
    if (knots.front().first != 0.0 || knots.back().first != 1.0) {
        line.fail("the quantiles must run from 0 to 1");
    }
    std::size_t k = 0;
    for (int i = 0; i < 256; ++i) {
        const double level = (i + 0.5) / 256.0;
        while (knots[k + 1].first < level) {
            ++k;
        }
        const double width = knots[k + 1].first - knots[k].first;
        const double t = width > 0.0 ? (level - knots[k].first) / width : 1.0;
        table[i] = checked<T>(line, knots[k].second + t * (knots[k + 1].second - knots[k].second));
    }
}

// value:weight, a distribution over whole numbers.
void read_weights(Line& line, int8_t (&table)[256]) {
    const auto values = line.pairs();
    double total = 0.0;
    for (const auto& v : values) {
        if (v.second < 0.0) {
            line.fail("a weight is negative");
        }
        total += v.second;
    }
    if (!(total > 0.0)) {
        line.fail("the weights add up to 0");
    }
    std::size_t k = 0;
    double sum = values[0].second;
    for (int i = 0; i < 256; ++i) {
        while (sum < total * (i + 0.5) / 256.0 && k + 1 < values.size()) {
            sum += values[++k].second;
        }
        table[i] = checked<int8_t>(line, values[k].first);
    }
}

// The best plan for each number of stops, and how likely the team is to choose it.
void make_plans(const Snapshot& s, const Planner& planner, Car& car, bool two_compounds) {
    const int extra = s.stop_extra(s.race.lap);
    if (s.stop_spread_ms == 0) {
        car.follow(planner.plan(s.race.lap, car.compound, car.age, two_compounds, extra));
        return;
    }
    Planner::Choice choices[kMaxStops + 1];
    double costs[kMaxStops + 1];
    double cheapest = std::numeric_limits<double>::infinity();
    for (int k = 0; k <= kMaxStops; ++k) {
        choices[k] = planner.with_stops(k, s.race.lap, car.compound, car.age, two_compounds);
        const bool possible = choices[k].cost < Planner::kImpossible;
        costs[k] = possible ? static_cast<double>(choices[k].cost) + static_cast<double>(k) * extra
                            : std::numeric_limits<double>::infinity();
        cheapest = std::min(cheapest, costs[k]);
    }
    if (std::isinf(cheapest)) {  // too late for the stop that the regulations ask for
        car.follow({});
        return;
    }
    double weights[kMaxStops + 1];
    double total = 0.0;
    for (int k = 0; k <= kMaxStops; ++k) {
        weights[k] = std::exp((cheapest - costs[k]) / s.stop_spread_ms);
        total += weights[k];
    }
    double sum = 0.0;
    for (int k = 0; k <= kMaxStops; ++k) {
        sum += weights[k];
        car.plan_end[k] = static_cast<int>(std::lround(256.0 * sum / total));
        const bool used = car.plan_end[k] > (k == 0 ? 0 : car.plan_end[k - 1]);
        car.plans[k] = used ? choices[k].plan : Plan{};
    }
}

// A set that has done more laps than this, or that there is not, costs as much as if it had done these. In 2,994 stops, teams
// took a compound of which the best set had done more than nine laps 19 times.
constexpr int kWorstSet = 20;

// What the sets that a car has left are slower than new ones, so far as the engines allow it. So this goes with the wear.
void use_sets(Snapshot& s) {
    s.sets.resize(static_cast<std::size_t>(s.race.num_cars));
    for (std::size_t c = 0; c < s.sets.size(); ++c) {
        for (std::size_t k = 0; k < kCompounds; ++k) {
            for (std::size_t i = 0; i < 2; ++i) {
                const long long laps = std::min(s.sets[c][k][i], kWorstSet);
                const long long slower = (laps * s.race.tyre_wear_ms[k] * s.used_tyres + 128) / 256;
                s.race.cars[c].used_ms[k][i] = static_cast<int>(std::min(slower, 4095LL));
            }
        }
    }
}

void finish(Snapshot& s, const std::string& where) {
    s.race.num_cars = static_cast<int>(s.codes.size());
    try {
        prepare(s);
    } catch (const std::exception& e) {
        throw std::runtime_error(where + ", lap " + std::to_string(s.race.lap) + ": " + e.what());
    }
}

}  // namespace

const char* to_string(Compound c) {
    const char* const names[] = {"SOFT", "MEDIUM", "HARD"};
    return names[c];
}

const char* to_string(Phase p) {
    const char* const names[] = {"green", "vsc", "sc"};
    return names[p];
}

int parse_compound(const std::string& name) {
    for (int c = 0; c < kCompounds; ++c) {
        const std::string full = to_string(static_cast<Compound>(c));
        if (name == full || name == full.substr(0, 1)) {
            return c;
        }
    }
    return -1;
}

int Snapshot::stop_extra(int lap) const {
    return stop_extra_ms + stop_extra_rise_ms * (2 * lap - race.laps) / (2 * race.laps);
}

int Snapshot::car(const std::string& code) const {
    const auto it = std::find(codes.begin(), codes.end(), code);
    return it == codes.end() ? -1 : static_cast<int>(it - codes.begin());
}

SpecialRules Snapshot::rules_for(int car) const {
    const auto c = static_cast<std::size_t>(car);
    return {most_laps, c < least_stops.size() ? least_stops[c] : 0};
}

Planner Snapshot::planner(int car) const {
    return Planner(race, stop_cost_ms, car, sets[static_cast<std::size_t>(car)], rules_for(car));
}

bool Snapshot::has_set(int car, int compound) const {
    return sets[static_cast<std::size_t>(car)][static_cast<std::size_t>(compound)][0] != kNoSet;
}

std::array<int, kMaxStops> Snapshot::laps_done(int car, const Plan& plan) const {
    std::array<int, kMaxStops> laps = {};
    int before = -1;
    for (std::size_t k = 0; k < kMaxStops && plan.stops[k].lap != kNoStop; ++k) {
        const int compound = plan.stops[k].compound;
        laps[k] = sets[static_cast<std::size_t>(car)][static_cast<std::size_t>(compound)][compound == before];
        before = compound;
    }
    return laps;
}

std::vector<int> RaceFile::laps_with(const std::string& code) const {
    std::vector<int> found;
    for (const auto& [lap, s] : after_lap) {
        const int c = s.car(code);
        if (c >= 0 && !s.race.cars[c].out) {
            found.push_back(lap);
        }
    }
    return found;
}

void prepare(Snapshot& s) {
    Race& race = s.race;
    set_neutral(race, static_cast<Phase>(race.neutral_phase), race.neutral_laps);
    use_sets(s);
    race.firm = 0;
    const int most_shifted = *std::max_element(std::begin(race.plan_shift), std::end(race.plan_shift));
    std::map<std::pair<SetsLeft, int>, Planner> planners;  // one for all cars with the same tyres left, and stops to make
    for (int c = 0; c < race.num_cars; ++c) {
        Car& car = race.cars[c];
        if (car.out) {
            continue;
        }
        const std::pair key(s.sets[static_cast<std::size_t>(c)], s.rules_for(c).least_stops);
        if (planners.count(key) == 0) {
            planners.emplace(key, s.planner(c));
        }
        const Planner& planner = planners.at(key);
        if (!s.given_plan[static_cast<std::size_t>(c)]) {
            make_plans(s, planner, car, s.two_compounds[static_cast<std::size_t>(c)]);
        }
        // In the races, a rival leaves out a second or third stop that comes in the last laps. If the rules ask for it, the car
        // follows its plan to the lap instead.
        if (key.second > 1 && std::any_of(std::begin(car.plans), std::end(car.plans), [&](const Plan& plan) {
                const int last = plan.stops[key.second - 1].lap;
                return last + most_shifted > race.laps - kMinStint && last != kNoStop;
            })) {
            race.firm |= 1u << c;
        }
        for (int lap = race.lap; lap < race.laps; ++lap) {
            const auto order = planner.to_finish(lap);
            const int best = order[0];
            const int second = order[1];
            // A stop behind a safety car is for other tyres than those on the car. But if there is no set of any other
            // compound, and the rules do not ask for one, it is for the same again.
            const bool two = s.two_compounds[static_cast<std::size_t>(c)] || car.compound != best;
            const bool same_again = two && s.has_set(c, best) && !s.has_set(c, second);
            car.sc_compound[lap][0] = static_cast<int8_t>(best);
            car.sc_compound[lap][1] = static_cast<int8_t>(same_again ? best : second);
        }
    }
    normalize_pace(race);
    check(race);
}

std::string just_pitted(Snapshot& s, const std::string& codes) {
    Race& race = s.race;
    std::set<int> cars;
    std::string did;
    std::istringstream in(codes);
    for (std::string code; std::getline(in, code, ',');) {
        const int car = s.car(code);
        if (car < 0) {
            throw std::invalid_argument(code + " is not in the race");
        }
        if (!race.cars[car].out && cars.insert(car).second) {
            did += (did.empty() ? "" : ",") + code;
        }
    }
    if (cars.empty()) {
        return did;
    }
    std::vector<int> delays(std::begin(race.pit_delay_ms), std::end(race.pit_delay_ms));
    std::nth_element(delays.begin(), delays.begin() + 128, delays.end());
    const int loss = race.pit_loss_ms[race.neutral_laps > 0 ? race.neutral_phase : kGreen] + delays[128];
    for (const int c : cars) {
        const auto i = static_cast<std::size_t>(c);
        Car& car = race.cars[c];
        const Planner planner = s.planner(c);
        const auto two = [&](int compound) { return s.two_compounds[i] || compound != car.compound; };
        const auto cost = [&](int compound) {
            long long least = std::numeric_limits<long long>::max();
            for (int later = 0; later < kMaxStops; ++later) {
                least = std::min(least, planner.after_stop(later, race.lap, compound, two(compound)).cost +
                                            static_cast<long long>(later) * s.stop_extra(race.lap));
            }
            return least;
        };
        int best = 0;
        for (int compound = 1; compound < kCompounds; ++compound) {
            best = cost(compound) < cost(best) ? compound : best;
        }
        auto& sets = s.sets[i][static_cast<std::size_t>(best)];
        s.two_compounds[i] = two(best);
        s.least_stops[i] = std::max(s.least_stops[i] - 1, 0);
        s.given_plan[i] = false;
        car.gap_ms += loss;
        car.compound = best;
        car.age = std::min(sets[0], kWorstSet);
        sets = {sets[1], kNoSet};
    }
    int lead = std::numeric_limits<int>::max();  // it may have been the leader
    for (int c = 0; c < race.num_cars; ++c) {
        lead = race.cars[c].out ? lead : std::min(lead, race.cars[c].gap_ms);
    }
    for (int c = 0; c < race.num_cars; ++c) {
        race.cars[c].gap_ms -= lead;
    }
    prepare(s);
    return did;
}

RaceFile load_race(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open " + path.u8string());
    }
    return read_race(in, path.u8string());
}

RaceFile read_race(std::istream& in, const std::string& path) {
    RaceFile file;
    Snapshot common;  // what all laps share
    for (int i = 0; i < 256; ++i) {
        common.race.normal[i] = static_cast<int16_t>(std::lround(1024.0 * normal_quantile((i + 0.5) / 256.0)));
        common.race.sc_age[i] = 127;
    }
    Snapshot* current = nullptr;
    int number = 0;
    std::string where;
    for (std::string text; std::getline(in, text);) {
        ++number;
        if (!text.empty() && text.back() == '\r') {  // a file from Windows on another system
            text.pop_back();
        }
        text = text.substr(0, text.find('#'));
        if (text.find_first_not_of(" \t\r") == std::string::npos) {
            continue;
        }
        where = path + ":" + std::to_string(number);
        Line line(text, where);
        const std::string key = line.word();
        Race& race = (current != nullptr ? current : &common)->race;
        const auto by_phase = [&](int (&out)[kPhases]) {
            for (int& v : out) {
                v = line.integer();
            }
        };
        const auto known_car = [&] {
            const std::string code = line.word();
            const int c = current->car(code);
            if (c < 0) {
                line.fail("no car " + code + " above this line");
            }
            return c;
        };
        if (key == "race") {
            file.name = line.word();
        } else if (key == "title") {
            file.title = line.rest();
        } else if (key == "date") {
            file.date = line.word();
        } else if (key == "laps") {
            file.laps = race.laps = line.integer();
            if (race.laps < 1 || race.laps > kMaxLaps) {
                line.fail("a race has 1 to " + std::to_string(kMaxLaps) + " laps");
            }
        } else if (key == "raced") {
            Raced car;
            car.code = line.word();
            const std::string place = line.word();
            car.place = place == "out" ? 0 : line.integer(place);
            while (line.more()) {
                const int lap = line.integer();
                const std::string tyres = line.word();
                const std::string::size_type colon = tyres.find(':');
                car.stops.push_back({lap, parse_compound(tyres.substr(0, colon))});
                car.laps_done.push_back(colon == std::string::npos ? 0 : line.integer(tyres.substr(colon + 1)));
            }
            file.raced.push_back(std::move(car));
        } else if (key == "stop_cost") {
            (current != nullptr ? current : &common)->stop_cost_ms = line.integer();
        } else if (key == "stop_choice") {
            Snapshot& s = current != nullptr ? *current : common;
            s.stop_extra_ms = line.integer();
            s.stop_extra_rise_ms = line.integer();
            s.stop_spread_ms = line.integer();
        } else if (key == "used_tyres") {
            int& used = (current != nullptr ? current : &common)->used_tyres;
            used = line.integer();
            if (used < 0 || used > 256) {
                line.fail("expected a number from 0 to 256");
            }
        } else if (key == "most_laps") {
            int& most = (current != nullptr ? current : &common)->most_laps;
            most = line.integer();
            if (most < 1) {
                line.fail("expected at least one lap");
            }
        } else if (key == "sc_age") {
            read_quantiles(line, race.sc_age);
        } else if (key == "lap_noise") {
            read_quantiles(line, race.lap_noise_ms);
        } else if (key == "pass") {
            read_quantiles(line, race.pass_ms);
        } else if (key == "pit_delay") {
            read_quantiles(line, race.pit_delay_ms);
        } else if (key == "plan_shift") {
            read_weights(line, race.plan_shift);
        } else if (key == "sc_laps") {
            read_weights(line, race.sc_laps);
        } else if (key == "vsc_laps") {
            read_weights(line, race.vsc_laps);
        } else if (key == "pit_loss") {
            by_phase(race.pit_loss_ms);
        } else if (key == "follow_gap") {
            by_phase(race.follow_gap_ms);
        } else if (key == "wake") {
            race.wake_ms = line.integer();
            race.wake_cost = line.integer();
        } else if (key == "stop_window") {
            by_phase(race.stop_window);
        } else if (key == "focus_window") {
            by_phase(race.focus_window);
        } else if (key == "sc_catch") {
            race.sc_catch_ms = line.integer();
        } else if (key == "cover") {
            race.cover_gap_ms = line.integer();
            race.cover_laps = line.integer();
        } else if (key == "spans") {
            const int retire_span = line.integer();  // of the cars for which their line has no other
            for (Car& car : race.cars) {
                car.retire_span = retire_span;
            }
            race.sc_span = line.integer();
            race.vsc_span = line.integer();
        } else if (key == "per_retirement") {
            race.sc_per_retirement = line.integer();
            race.vsc_per_retirement = line.integer();
        } else if (key == "lap") {
            if (current != nullptr) {
                finish(*current, path);
            }
            const int lap = line.integer();
            if (lap < 0 || lap >= file.laps) {
                line.fail("the race has " + std::to_string(file.laps) + " laps");
            }
            current = &(file.after_lap[lap] = common);
            current->race.lap = lap;
        } else if (current == nullptr) {
            line.fail("unknown item, or one that belongs after a lap: " + key);
        } else if (key == "phase") {
            const std::string phase = line.word();
            const int p = phase == "green" ? kGreen : phase == "vsc" ? kVsc : phase == "sc" ? kSafetyCar : -1;
            if (p < 0) {
                line.fail("unknown phase " + phase);
            }
            race.neutral_phase = p;
            race.neutral_laps = line.integer();
        } else if (key == "tyre") {
            const int c = line.compound();
            race.tyre_offset_ms[c] = line.integer();
            race.tyre_wear_ms[c] = line.integer();
            race.tyre_life[c] = line.integer();
        } else if (key == "wear_cases") {
            const std::size_t c = static_cast<std::size_t>(line.compound());
            const std::vector<int> wear = line.integers();
            auto& cases = current->wear_cases;
            if (cases.empty()) {
                cases.assign(wear.size(), {race.tyre_wear_ms[kSoft], race.tyre_wear_ms[kMedium], race.tyre_wear_ms[kHard]});
            }
            if (wear.size() != cases.size() || *std::min_element(wear.begin(), wear.end()) < 0 ||
                *std::max_element(wear.begin(), wear.end()) > 255) {
                line.fail("expected as many numbers for each compound, from 0 to 255");
            }
            for (std::size_t k = 0; k < wear.size(); ++k) {
                cases[k][c] = wear[k];
            }
        } else if (key == "car") {
            const std::size_t c = current->codes.size();
            if (c == kMaxCars) {
                line.fail("more than 22 cars");
            }
            current->codes.push_back(line.word());
            const std::string gap = line.word();
            Car& car = race.cars[c];
            bool two = false;
            if (gap == "out") {
                car.out = true;
            } else {
                car.gap_ms = line.integer(gap);
                car.compound = line.compound();
                car.age = line.integer();
                two = line.integer() >= 2;
                car.pace_ms = line.integer();
                car.pace_sd_ms = line.integer();
                if (line.more()) {
                    car.retire_span = line.integer();
                }
            }
            current->two_compounds.push_back(two);
            current->given_plan.push_back(false);
            current->sets.push_back({});
            current->least_stops.push_back(0);
        } else if (key == "sets") {
            const int c = known_car();
            for (std::array<int, 2>& laps : current->sets[static_cast<std::size_t>(c)]) {
                laps[0] = line.integer();
                laps[1] = line.integer();
                if (laps[0] < 0 || laps[1] < laps[0]) {
                    line.fail("expected the laps of the two best sets of each compound, the best one first");
                }
            }
        } else if (key == "least_stops") {
            const int c = known_car();
            int& least = current->least_stops[static_cast<std::size_t>(c)];
            least = line.integer();
            if (least < 0 || least > kMaxStops) {
                line.fail("expected a number from 0 to 3");
            }
        } else if (key == "stops") {
            const int c = known_car();
            current->given_plan[static_cast<std::size_t>(c)] = true;
            const std::vector<Stop> stops = line.stops();
            const bool known = std::all_of(stops.begin(), stops.end(), [](const Stop& stop) { return stop.compound >= 0; });
            if (stops.size() > kMaxStops || !known) {
                line.fail("expected up to three times a lap and a compound");
            }
            Plan plan;
            std::copy(stops.begin(), stops.end(), plan.stops);
            race.cars[c].follow(plan);
        } else {
            line.fail("unknown item " + key);
        }
    }
    if (current == nullptr) {
        throw std::runtime_error(path + ": no lap to start from");
    }
    finish(*current, path);
    return file;
}

std::vector<Plan> candidate_plans(const Snapshot& s, int car, int compound) {
    const Planner planner = s.planner(car);
    const Car& now = s.race.cars[car];
    const bool two = s.two_compounds[static_cast<std::size_t>(car)];
    std::vector<Plan> plans;
    for (int lap = s.race.lap + 1; lap < s.race.laps && planner.may_stay_on(now.age, lap); ++lap) {
        const Plan plan = planner.plan_with_stop(lap, now.compound, compound, two, s.stop_extra(lap));
        bool legal = two;
        for (const Stop& stop : plan.stops) {
            legal = legal || (stop.lap != kNoStop && stop.compound != now.compound);
        }
        if (legal) {
            plans.push_back(plan);
        }
    }
    if (planner.with_stops(0, s.race.lap, now.compound, now.age, two).cost < Planner::kNotAllowed) {
        plans.push_back({});
    }
    return plans;
}

int next_compound(const Snapshot& s, const Planner& planner, int car) {
    const Car& now = s.race.cars[car];
    const bool two = s.two_compounds[static_cast<std::size_t>(car)];
    Planner::Choice best = planner.with_stops(1, s.race.lap, now.compound, now.age, two);
    for (int k = 2; k <= kMaxStops; ++k) {
        Planner::Choice more = planner.with_stops(k, s.race.lap, now.compound, now.age, two);
        more.cost += static_cast<long long>(k - 1) * s.stop_extra(s.race.lap);
        if (more.cost < best.cost) {
            best = more;
        }
    }
    if (best.plan.stops[0].lap != kNoStop) {
        return best.plan.stops[0].compound;
    }
    const auto order = planner.to_finish(s.race.lap);  // too close to the finish for a plan
    return order[0] != now.compound ? order[0] : order[1];
}

std::filesystem::path find_race(const std::string& name) {
    const std::filesystem::path races = data_dir("races"), file = name + ".txt";
    for (const std::filesystem::path& path : {races / "laps" / file, races / file, std::filesystem::path(name)}) {
        if (std::ifstream(path)) {
            return path;
        }
    }
    throw std::runtime_error("no race file for " + name + ": make one with calibrate/fit.py");
}

}  // namespace f1
