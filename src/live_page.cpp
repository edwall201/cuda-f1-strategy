#include "f1/live_page.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <list>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "f1/choice.h"
#include "f1/data.h"
#include "f1/duel.h"
#include "f1/engine.h"
#include "f1/race_file.h"
#include "httplib.h"

namespace f1 {
namespace {

// The most that one request may ask for: a slow engine would keep the others waiting.
constexpr long long kMostRaces = 1 << 20;
constexpr long long kMostRacesPerPair = 1 << 16;  // of plans, of which there can be 4,000

// The request is wrong, not the server.
struct BadRequest : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The connection was closed before the answer was there.
struct GaveUp {};

// Writes JSON from front to back, and adds the commas.
class Json {
public:
    Json& open(char bracket) {
        separate();
        text_ += bracket;
        first_ = true;
        return *this;
    }
    Json& close(char bracket) {
        text_ += bracket;
        first_ = false;
        return *this;
    }
    Json& key(const char* name) {
        value(name);
        text_ += ':';
        first_ = true;
        return *this;
    }
    Json& value(const std::string& s) {
        separate();
        text_ += '"';
        for (const char c : s) {
            if (c == '"' || c == '\\') {
                text_ += '\\';
            }
            if (static_cast<unsigned char>(c) < 0x20) {
                char code[8];
                std::snprintf(code, sizeof code, "\\u%04x", c);
                text_ += code;
            } else {
                text_ += c;
            }
        }
        text_ += '"';
        return *this;
    }
    Json& value(const char* s) { return value(std::string(s)); }
    Json& null() { return raw("null"); }
    Json& value(bool b) { return raw(b ? "true" : "false"); }
    Json& value(int v) { return raw(std::to_string(v)); }
    Json& value(long long v) { return raw(std::to_string(v)); }
    Json& value(double v) {
        char number[32];
        std::snprintf(number, sizeof number, "%.6g", v);
        return raw(number);
    }
    Json& value(const std::optional<double>& v) { return v ? value(*v) : null(); }
    template <typename T>
    Json& field(const char* name, const T& v) {
        return key(name).value(v);
    }
    const std::string& text() const { return text_; }

private:
    void separate() {
        if (!first_) {
            text_ += ',';
        }
        first_ = false;
    }
    Json& raw(const std::string& s) {
        separate();
        text_ += s;
        return *this;
    }

    std::string text_;
    bool first_ = true;
};

std::string text_param(const httplib::Request& request, const char* name) {
    if (!request.has_param(name)) {
        throw BadRequest(std::string("missing parameter: ") + name);
    }
    return request.get_param_value(name);
}

long long number_param(const httplib::Request& request, const char* name, long long least, long long most) {
    const std::string text = text_param(request, name);
    std::size_t used = 0;
    long long v = least - 1;
    try {
        v = std::stoll(text, &used);
    } catch (const std::exception&) {
    }
    if (used != text.size() || v < least || v > most) {
        throw BadRequest(std::string(name) + " must be a number from " + std::to_string(least) + " to " + std::to_string(most));
    }
    return v;
}

// What the page has to know about a race before it can ask for it.
struct Listed {
    std::string title;
    std::string date;
    int laps = 0;
    std::vector<int> known;  // the file has the state after these laps
    std::filesystem::path file;
};

// By name. A line of a race file starts with what it is about.
std::map<std::string, Listed> list_races(const std::filesystem::path& folder) {
    std::map<std::string, Listed> races;
    for (const std::filesystem::path& directory : {folder / "laps", folder}) {
        std::error_code none;
        for (const auto& entry : std::filesystem::directory_iterator(directory, none)) {
            const std::string name = entry.path().stem().string();
            if (entry.path().extension() != ".txt" || races.count(name) != 0) {
                continue;
            }
            Listed& race = races[name];
            race.file = entry.path();
            std::ifstream in(race.file);
            for (std::string line; std::getline(in, line);) {
                if (!line.empty() && line.back() == '\r') {
                    line.pop_back();
                }
                const auto is = [&](const char* key) { return line.rfind(key, 0) == 0; };
                if (is("title ")) {
                    race.title = line.substr(6);
                } else if (is("date ")) {
                    race.date = line.substr(5);
                } else if (is("laps ")) {
                    race.laps = std::atoi(line.c_str() + 5);
                } else if (is("lap ")) {
                    race.known.push_back(std::atoi(line.c_str() + 4));
                }
            }
        }
    }
    return races;
}

// What the cars are in, and what the page can change about it.
struct Situation {
    std::string key;  // of the request
    std::string race;
    Snapshot now;
    std::map<std::array<int, 3>, Candidates> plans;  // that were chosen so far, by car, compound and goal
};

}  // namespace

struct LivePage::Impl {
    httplib::Server server;
    std::filesystem::path page;
    int port = 0;

    std::mutex mutex;  // of all that follows, and of the engines, which use every core or the whole GPU
    const std::map<std::string, Listed> races;
    std::map<std::string, RaceFile> loaded;
    std::list<Situation> recent;  // the latest first

    explicit Impl(const std::filesystem::path& folder) : races(list_races(folder)) {}

    const RaceFile& load(const std::string& name) {
        const auto it = loaded.find(name);
        if (it != loaded.end()) {
            return it->second;
        }
        const auto listed = races.find(name);  // a name is not a path
        if (listed == races.end()) {
            throw BadRequest("no race called " + name);
        }
        return loaded[name] = load_race(listed->second.file);
    }

    Situation& situation(const httplib::Request& request) {
        const std::string race = text_param(request, "race");
        const std::string neutral = text_param(request, "neutral");
        const int lap = static_cast<int>(number_param(request, "lap", 0, kMaxLaps));
        const int wear = static_cast<int>(number_param(request, "wear", 0, 300));
        // One of the cases that the file has for the wear, or 0 for the wear that it expects.
        const int which = request.has_param("case") ? static_cast<int>(number_param(request, "case", 0, 1000)) : 0;
        const std::string pitted = request.get_param_value("pitted");  // what if these cars had just done so? May be missing
        const std::string key = race + '/' + std::to_string(lap) + '/' + neutral + '/' + std::to_string(wear) + '/' +
                                std::to_string(which) + '/' + pitted;
        const auto known = std::find_if(recent.begin(), recent.end(), [&](const Situation& s) { return s.key == key; });
        if (known != recent.end()) {
            recent.splice(recent.begin(), recent, known);
            return recent.front();
        }

        const RaceFile& file = load(race);
        const auto it = file.after_lap.find(lap);
        if (it == file.after_lap.end()) {
            throw BadRequest(race + " has no state after lap " + std::to_string(lap));
        }
        Situation s = {key, race, it->second, {}};
        just_pitted(s.now, pitted);  // first, so that the tyres that they got do not depend on the rest
        Race& r = s.now.race;
        if (which > static_cast<int>(s.now.wear_cases.size())) {
            throw BadRequest(race + " has no case " + std::to_string(which) + " of the wear after lap " +
                             std::to_string(lap));
        }
        if (which > 0) {
            const auto& wears = s.now.wear_cases[static_cast<std::size_t>(which - 1)];
            std::copy(wears.begin(), wears.end(), r.tyre_wear_ms);
        }
        for (int& ms : r.tyre_wear_ms) {
            ms = std::min(static_cast<int>(std::lround(ms * wear / 100.0)), 255);
        }
        if (neutral == "sc" || neutral == "vsc") {
            r.neutral_phase = neutral == "sc" ? kSafetyCar : kVsc;
            r.neutral_laps = 0;
        } else if (neutral != "as_it_was") {
            throw BadRequest("neutral must be as_it_was, vsc or sc");
        }
        prepare(s.now);
        recent.push_front(std::move(s));
        if (recent.size() > 1024) {  // 7 MB; with all the cases of the wear, a question on the page has 21
            recent.pop_back();
        }
        return recent.front();
    }

    std::string setup() {
        Json json;
        json.open('{').key("engines").open('[');
        for (const Engine& e : engines()) {
            json.open('{').field("name", e.name).field("description", e.description).field("gpu", e.gpu).close('}');
        }
        json.close(']').key("races").open('[');
        for (const auto& [name, race] : races) {
            json.open('{').field("name", name).field("title", race.title).field("date", race.date).field("laps", race.laps);
            json.key("known_laps").open('[');
            for (const int lap : race.known) {
                json.value(lap);
            }
            json.close(']').close('}');
        }
        json.close(']').field("threads", static_cast<int>(std::thread::hardware_concurrency()));
#if defined(F1_HAS_CUDA)
        json.field("gpu", gpu_available() ? gpu_name() : std::string());
#else
        json.field("gpu", "");
#endif
        return json.close('}').text();
    }

    std::string state(const httplib::Request& request) {
        const Situation& s = situation(request);
        const Race& race = s.now.race;
        const RaceFile& file = load(s.race);
        std::vector<int> order;
        int fastest = 1 << 30;
        for (int c = 0; c < race.num_cars; ++c) {
            order.push_back(c);
            fastest = race.cars[c].out ? fastest : std::min(fastest, race.cars[c].pace_ms);
        }
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            const Car& x = race.cars[a];
            const Car& y = race.cars[b];
            return x.out != y.out ? y.out : !x.out && x.gap_ms < y.gap_ms;
        });

        Json json;
        json.open('{').field("race", s.race).field("lap", race.lap).field("laps", race.laps);
        json.field("phase", to_string(static_cast<Phase>(race.neutral_phase))).field("phase_laps", race.neutral_laps);
        const bool limited = s.now.most_laps != SpecialRules().most_laps;
        json.field("most_laps", limited ? std::optional<double>(s.now.most_laps) : std::nullopt).key("tyres").open('[');
        for (int k = 0; k < kCompounds; ++k) {
            json.open('{').field("name", to_string(static_cast<Compound>(k))).field("offset_ms", race.tyre_offset_ms[k]);
            json.field("wear_ms", race.tyre_wear_ms[k]);
            json.field("expected_wear_ms", file.after_lap.at(race.lap).race.tyre_wear_ms[k]);
            json.key("wear_cases_ms").open('[');
            for (const auto& wears : s.now.wear_cases) {
                json.value(wears[static_cast<std::size_t>(k)]);
            }
            json.close(']').close('}');
        }
        json.close(']').key("cars").open('[');
        for (const int c : order) {
            const Car& car = race.cars[c];
            const std::string& code = s.now.codes[static_cast<std::size_t>(c)];
            json.open('{').field("code", code).field("out", car.out);
            for (const Raced& raced : file.raced) {
                if (raced.code == code) {
                    json.key("raced").open('{').field("place", raced.place).key("stops");
                    stops(json, raced.stops, raced.laps_done);
                    json.close('}');
                }
            }
            if (!car.out) {
                int likely = 0;
                int chance = car.plan_end[0];
                for (int k = 1; k <= kMaxStops; ++k) {
                    if (car.plan_end[k] - car.plan_end[k - 1] > chance) {
                        chance = car.plan_end[k] - car.plan_end[k - 1];
                        likely = k;
                    }
                }
                json.field("gap_ms", car.gap_ms).field("compound", to_string(static_cast<Compound>(car.compound)));
                json.field("age", car.age).field("pace_ms", car.pace_ms - fastest);
                json.field("least_stops", s.now.rules_for(c).least_stops);
                json.key("sets").open('[');  // the laps that the best two sets of each compound have done
                const SetsLeft& sets = s.now.sets[static_cast<std::size_t>(c)];
                for (std::size_t k = 0; k < kCompounds; ++k) {
                    json.open('[');
                    for (std::size_t i = 0; i < 2; ++i) {  // not a loop over sets[k]: MSVC 19.44 left it out for k > 0
                        if (sets[k][i] != kNoSet) {
                            json.value(sets[k][i]);
                        }
                    }
                    json.close(']');
                }
                json.close(']').field("chance", chance / 256.0).key("stops");
                stops(json, car.plans[likely].stops, s.now.laps_done(c, car.plans[likely]));
            }
            json.close('}');
        }
        return json.close(']').close('}').text();
    }

    // For each stop the lap, the tyres and how many laps they have done before; null: as far as is known, there are none left.
    template <typename Stops, typename Laps>
    static void stops(Json& json, const Stops& list, const Laps& laps_done) {
        json.open('[');
        for (std::size_t k = 0; k < std::size(list) && list[k].lap != kNoStop; ++k) {
            json.open('[').value(list[k].lap);
            json.value(list[k].compound < 0 ? "UNKNOWN" : to_string(static_cast<Compound>(list[k].compound)));
            (laps_done[k] == kNoSet ? json.null() : json.value(laps_done[k])).close(']');
        }
        json.close(']');
    }

    // One car after each lap that the file has, as long as it was in the race.
    std::string laps(const httplib::Request& request) {
        const RaceFile& file = load(text_param(request, "race"));
        const std::string code = text_param(request, "car");
        Json json;
        json.open('{').key("laps").open('[');
        for (const int lap : file.laps_with(code)) {
            const Snapshot& now = file.after_lap.at(lap);
            const int c = now.car(code);
            const Car& car = now.race.cars[c];
            json.open('{').field("lap", lap).field("phase", to_string(static_cast<Phase>(now.race.neutral_phase)));
            json.field("place", place(now.race, c)).field("compound", to_string(static_cast<Compound>(car.compound)));
            json.field("age", car.age).close('}');
        }
        return json.close(']').close('}').text();
    }

    // Whose stop.
    static int car_of(const httplib::Request& request, const Snapshot& now, const char* name = "car") {
        const int car = now.car(text_param(request, name));
        if (car < 0 || now.race.cars[car].out) {
            throw BadRequest(text_param(request, name) + " is not in the race");
        }
        return car;
    }

    // For which tyres.
    static int compound_of(const httplib::Request& request, const char* name = "compound") {
        const std::string tyres = text_param(request, name);
        const int compound = tyres == "auto" ? kBestTyres : parse_compound(tyres);
        if (compound < 0 && tyres != "auto") {
            throw BadRequest(std::string(name) + " must be SOFT, MEDIUM, HARD or auto");
        }
        return compound;
    }

    static Goal goal_of(const httplib::Request& request) {
        const int goal = parse_goal(text_param(request, "goal"));
        if (goal < 0) {
            throw BadRequest("goal must be win, podium, top10, place or auto");
        }
        return static_cast<Goal>(goal);
    }

    // The plans to compare for this car.
    static const Candidates& candidates(const httplib::Request& request, Situation& s, int car) {
        return candidates(s, car, compound_of(request), goal_of(request));
    }
    static const Candidates& candidates(Situation& s, int car, int compound, Goal goal) {
        const std::array<int, 3> asked = {car, compound, goal};
        auto known = s.plans.find(asked);
        if (known == s.plans.end()) {
            known = s.plans.emplace(asked, choose_plans(s.now, car, compound, goal)).first;
        }
        if (known->second.plans.empty()) {
            throw BadRequest(compound == kBestTyres         ? "no legal plan is left"
                             : s.now.has_set(car, compound) ? "no legal plan is left with these tyres"
                                                            : "no such tyres are left");
        }
        return known->second;
    }

    std::string rejoin(const httplib::Request& request) {
        Situation& s = situation(request);
        const Snapshot& now = s.now;
        const int car = car_of(request, now);
        Json json;
        json.open('{').key("stops").open('[');
        for (const Rejoin& stop : f1::rejoin(now.race, car, candidates(request, s, car).plans)) {
            if (stop.lap == kNoStop) {
                continue;
            }
            json.open('{').field("lap", stop.lap).key("place").open('[');
            for (const long long count : stop.place) {
                json.value(count);
            }
            json.close(']').key("behind").open('{');
            for (std::size_t c = 0; c < stop.behind.size(); ++c) {
                if (stop.behind[c] > 0) {
                    json.field(now.codes[c].c_str(), stop.behind[c]);
                }
            }
            json.close('}').close('}');
        }
        return json.close(']').close('}').text();
    }

    std::string judge(const httplib::Request& request) {
        const Situation& s = situation(request);
        const int car = car_of(request, s.now);
        const Goal goal = goal_of(request);
        if (goal == kWithinReach) {
            throw BadRequest("to judge a stop, the goal must be win, podium, top10 or place");
        }
        const int lap = static_cast<int>(number_param(request, "stop", 0, kMaxLaps));
        const Stop stop = lap == 0 ? Stop{} : Stop{lap, compound_of(request, "tyres")};
        const Judgement j = f1::judge(s.now, car, compound_of(request), goal, stop);
        Json json;
        json.open('{').key("plan");
        stops(json, j.best_plan.stops, s.now.laps_done(car, j.best_plan));
        return json.field("best", j.best).field("same_lap", j.same_lap).field("stop", j.stop).close('}').text();
    }

    std::string duel(const httplib::Request& request) {
        Situation& s = situation(request);
        const int car = car_of(request, s.now);
        const bool closest = text_param(request, "other") == "auto";
        const int other = closest ? closest_rival(s.now, car) : car_of(request, s.now, "other");
        if (other < 0 || other == car) {
            throw BadRequest(other < 0 ? "no other car is left in the race" : "a car has no duel with itself");
        }
        const long long each = number_param(request, "races", 1, kMostRacesPerPair);
        const Candidates& own = candidates(request, s, car);
        const Candidates& others = candidates(s, other, kBestTyres, kWithinReach);
        const Duel d = f1::duel(s.now, car, own, other, others, each, 1, [&] {
            if (request.is_connection_closed()) {
                throw GaveUp();
            }
        });

        Json json;
        json.open('{').field("ms", d.elapsed_ms).field("races", each);
        const auto side = [&](const char* name, int c, const Candidates& mine, const Pairs& score, std::size_t ending) {
            json.key(name).open('{').field("code", s.now.codes[static_cast<std::size_t>(c)]).field("goal", to_string(mine.goal));
            json.field("ending", static_cast<int>(ending)).key("plans").open('[');
            for (const Plan& plan : mine.plans) {
                stops(json, plan.stops, s.now.laps_done(c, plan));
            }
            json.close(']').key("score").open('[');  // [plan of the car][plan of the other one]
            for (const std::vector<double>& row : score) {
                json.open('[');
                for (const double v : row) {
                    json.value(v);
                }
                json.close(']');
            }
            json.close(']').close('}');
        };
        side("car", car, own, d.score, d.ending.plan);
        side("other", other, others, d.other_score, d.ending.other_plan);
        return json.close('}').text();
    }

    std::string run(const httplib::Request& request) {
        Situation& s = situation(request);
        Query q;
        q.race = s.now.race;
        q.focus = car_of(request, s.now);
        const Engine* const engine = find_engine(text_param(request, "engine"));
        if (engine == nullptr) {
            throw BadRequest("no engine called " + text_param(request, "engine"));
        }
        const Candidates& chosen = candidates(request, s, q.focus);
        q.plans = chosen.plans;
        q.races = number_param(request, "races", 1, kMostRaces);
        q.first_race = number_param(request, "first", 0, 1LL << 40);
        const Result result = engine->run(q);

        Json json;
        json.open('{').field("ms", result.elapsed_ms).field("races", q.races).field("goal", to_string(chosen.goal));
        json.key("plans").open('[');
        uint64_t checksum = 0;
        for (std::size_t k = 0; k < q.plans.size(); ++k) {
            const Tally& t = result.plans[k];
            json.open('{').key("stops");
            stops(json, q.plans[k].stops, s.now.laps_done(q.focus, q.plans[k]));
            json.key("finish").open('[');
            for (int p = 0; p < q.race.num_cars; ++p) {
                json.value(t.finish[p]);
            }
            json.close(']').field("retired", t.retired).field("wins_gained", t.wins_gained).field("wins_lost", t.wins_lost);
            json.field("places", t.places).field("places_squared", t.places_squared).close('}');
            checksum = checksum * 0x9E3779B97F4A7C15u + t.checksum;
        }
        char hex[17];
        std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(checksum));
        return json.close(']').field("checksum", hex).close('}').text();
    }

    // Other sites that are open in the browser must not reach the engines: neither by a name that they point to this
    // computer, which shows in Host, nor by a request to it from their pages.
    bool is_own_request(const httplib::Request& request) const {
        std::string host = request.get_header_value("Host");
        const std::string site = request.get_header_value("Sec-Fetch-Site");
        const std::string at = ":" + std::to_string(port);
        if (port == 80 && host.find(':') == std::string::npos) {
            host += at;  // which browsers leave out
        }
        return (host == "127.0.0.1" + at || host == "localhost" + at) &&
               (site.empty() || site == "same-origin" || site == "none");
    }

    void answer(const char* path, std::function<std::string(const httplib::Request&)> make) {
        server.Get(path, [this, make = std::move(make)](const httplib::Request& request, httplib::Response& response) {
            const auto fail = [&](int status, const char* what) {
                response.status = status;
                response.set_content(Json().open('{').field("error", what).close('}').text(), "application/json");
            };
            try {
                const std::lock_guard<std::mutex> lock(mutex);
                response.set_content(make(request), "application/json");
            } catch (const BadRequest& e) {
                fail(400, e.what());
            } catch (const GaveUp&) {
                fail(503, "nobody waits for this answer any more");
            } catch (const std::invalid_argument& e) {  // a parameter that the rules or an engine cannot take
                fail(400, e.what());
            } catch (const std::exception& e) {
                fail(500, e.what());
            }
        });
    }
};

LivePage::LivePage(const std::filesystem::path& page, const std::filesystem::path& races)
    : impl_(std::make_unique<Impl>(races)) {
    Impl& i = *impl_;
    i.page = page;
    i.server.set_tcp_nodelay(true);
    // The defaults of the library let two servers open the same port, and nobody knows which of them answers.
    i.server.set_socket_options([](socket_t socket) {
#if defined(_WIN32)
        httplib::set_socket_opt(socket, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1);
#else
        httplib::set_socket_opt(socket, SOL_SOCKET, SO_REUSEADDR, 1);  // only: right after another one has closed it
#endif
    });
    i.server.set_pre_routing_handler([&i](const httplib::Request& request, httplib::Response& response) {
        if (i.is_own_request(request)) {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        response.status = 403;
        response.set_content("Open this page at http://127.0.0.1:" + std::to_string(i.port) + "\n", "text/plain");
        return httplib::Server::HandlerResponse::Handled;
    });
    i.server.set_default_headers({{"Cache-Control", "no-store"},
                                  {"X-Content-Type-Options", "nosniff"},
                                  {"Referrer-Policy", "no-referrer"},
                                  {"Content-Security-Policy",
                                   "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; "
                                   "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"}});
    i.server.Get("/", [&i](const httplib::Request&, httplib::Response& response) {
        std::ifstream in(i.page, std::ios::binary);
        std::ostringstream text;
        text << in.rdbuf();
        if (!in) {
            response.status = 500;
            response.set_content("cannot read " + i.page.u8string() + "\n", "text/plain");
            return;
        }
        response.set_content(text.str(), "text/html; charset=utf-8");
    });
    i.answer("/api/setup", [&i](const httplib::Request&) { return i.setup(); });
    i.answer("/api/state", [&i](const httplib::Request& request) { return i.state(request); });
    i.answer("/api/laps", [&i](const httplib::Request& request) { return i.laps(request); });
    i.answer("/api/run", [&i](const httplib::Request& request) { return i.run(request); });
    i.answer("/api/rejoin", [&i](const httplib::Request& request) { return i.rejoin(request); });
    i.answer("/api/judge", [&i](const httplib::Request& request) { return i.judge(request); });
    i.answer("/api/duel", [&i](const httplib::Request& request) { return i.duel(request); });
}

LivePage::~LivePage() = default;

int LivePage::bind(int port) {
    impl_->port = port;
    if (port == 0) {
        impl_->port = impl_->server.bind_to_any_port("127.0.0.1");
    }
    if (impl_->port <= 0 || (port != 0 && !impl_->server.bind_to_port("127.0.0.1", port))) {
        throw std::runtime_error("cannot open port " + std::to_string(port) + " on this computer: is it in use?");
    }
    return impl_->port;
}

void LivePage::serve() {
    impl_->server.listen_after_bind();
}

void LivePage::stop() {
    impl_->server.wait_until_ready();  // before that it would not hear it
    impl_->server.stop();
}

}  // namespace f1
