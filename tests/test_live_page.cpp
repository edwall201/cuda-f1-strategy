// The web server of the live page, asked over a real connection.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "f1/choice.h"
#include "f1/data.h"
#include "f1/duel.h"
#include "f1/engine.h"
#include "f1/live_page.h"
#include "f1/race_file.h"
#include "httplib.h"
#include "testing.h"

namespace {

using testing::expect;

const std::string kSituation = "race=2024_spain&lap=17&neutral=as_it_was&wear=100";

// The numbers after "key": in the text, up to the closing bracket if there is one.
std::vector<long long> numbers(const std::string& json, const std::string& key, std::size_t& from) {
    std::vector<long long> values;
    const std::size_t at = json.find('"' + key + "\":", from);
    if (at == std::string::npos) {
        from = at;
        return values;
    }
    std::size_t i = at + key.size() + 3;
    const bool list = json[i] == '[';
    for (i += list ? 1 : 0; i < json.size();) {
        char* end = nullptr;
        values.push_back(std::strtoll(json.c_str() + i, &end, 10));
        i = static_cast<std::size_t>(end - json.c_str());
        if (!list || json[i] != ',') {
            break;
        }
        ++i;
    }
    from = i;
    return values;
}

// Everything that /api/run says about the plans, one after the other.
std::vector<long long> tallies(const std::string& json) {
    std::vector<long long> all;
    for (std::size_t at = 0;;) {
        for (const char* key : {"finish", "retired", "wins_gained", "wins_lost", "places", "places_squared"}) {
            const auto part = numbers(json, key, at);
            if (part.empty()) {
                return all;
            }
            all.insert(all.end(), part.begin(), part.end());
        }
    }
}

std::vector<long long> tallies(const f1::Result& result, int cars) {
    std::vector<long long> all;
    for (const f1::Tally& t : result.plans) {
        all.insert(all.end(), t.finish, t.finish + cars);
        all.insert(all.end(), {t.retired, t.wins_gained, t.wins_lost, t.places, t.places_squared});
    }
    return all;
}

// The server on a free port, and a browser.
struct Served {
    std::filesystem::path races = f1::data_dir("races");
    f1::LivePage page{f1::data_dir("web") / "index.html", races};
    int port = page.bind(0);
    std::thread thread{[this] { page.serve(); }};
    httplib::Client client{"127.0.0.1", port};

    ~Served() {
        page.stop();
        thread.join();
    }
    httplib::Response get(const std::string& path, const httplib::Headers& headers = {}) {
        const auto answer = client.Get(path, headers);
        return answer ? *answer : httplib::Response{};
    }
};

void serves_the_page() {
    std::printf("The page\n");
    Served s;
    const auto html = s.get("/");
    expect(html.status == 200 && html.body.find("<title>Pit now, or later?</title>") != std::string::npos, "it is there");
    expect(html.get_header_value("Cache-Control") == "no-store" &&
               html.get_header_value("Content-Security-Policy").find("frame-ancestors 'none'") != std::string::npos,
           "no caching, no frames");
    const std::string setup = s.get("/api/setup").body;
    bool all = setup.find("\"name\":\"2024_spain\",\"title\":\"Spanish Grand Prix\"") != std::string::npos;
    for (const f1::Engine& e : f1::engines()) {
        all = all && setup.find('"' + e.name + '"') != std::string::npos;
    }
    expect(all, "it can offer every engine, and the race in Spain");
}

void has_the_port_alone() {
    std::printf("The port\n");
    int port = 0;
    {
        Served first;
        port = first.port;
        bool refused = false;
        try {
            f1::LivePage second{f1::data_dir("web") / "index.html"};
            second.bind(port);
        } catch (const std::runtime_error&) {
            refused = true;
        }
        expect(refused && first.get("/").status == 200, "a second server cannot open it");
    }
    bool again = true;
    try {
        f1::LivePage next{f1::data_dir("web") / "index.html"};
        next.bind(port);
    } catch (const std::runtime_error&) {
        again = false;
    }
    expect(again, "but can as soon as the first one has gone");
}

void tells_the_state() {
    std::printf("The state of the race\n");
    Served s;
    const f1::Snapshot now = f1::load_race(f1::find_race("2024_spain")).after_lap.at(17);
    const std::string state = s.get("/api/state?" + kSituation).body;
    std::size_t at = state.find("\"code\":\"NOR\"");
    expect(at != std::string::npos && at < state.find("\"code\":\"VER\""), "the first car on the road comes first");
    expect(numbers(state, "gap_ms", at) == std::vector<long long>{now.race.cars[now.car("NOR")].gap_ms}, "its gap");
    const std::string worn = s.get("/api/state?race=2024_spain&lap=17&neutral=as_it_was&wear=150").body;
    bool same = now.wear_cases.size() > 1;
    at = 0;
    for (std::size_t k = 0; k < f1::kCompounds; ++k) {
        const long long expected = now.race.tyre_wear_ms[k];
        std::vector<long long> cases;
        for (const auto& wears : now.wear_cases) {
            cases.push_back(wears[k]);
        }
        same = same && numbers(worn, "wear_ms", at) == std::vector<long long>{std::lround(1.5 * expected)} &&
               numbers(worn, "expected_wear_ms", at) == std::vector<long long>{expected} &&
               numbers(worn, "wear_cases_ms", at) == cases;
    }
    expect(same, "the wear of each compound: as asked for, as expected, and in %zu other cases", now.wear_cases.size());
    expect(state.find("\"code\":\"NOR\",\"out\":false,"
                      "\"raced\":{\"place\":2,\"stops\":[[23,\"MEDIUM\",0],[47,\"SOFT\",3]]}") != std::string::npos,
           "what it did in the end, the second time on tyres that had done 3 laps");
    expect(state.find("\"sets\":[[3,3],[0],[0]]", state.find("\"code\":\"NOR\"")) < state.find("\"code\":\"VER\""),
           "the best two sets of softs, mediums and hards that it has left");
    expect(state.find("\"most_laps\":null") != std::string::npos && state.find("\"least_stops\":0") != std::string::npos,
           "that this race has no special rules");
    f1::Snapshot in = now;
    f1::just_pitted(in, "NOR,LEC");
    const std::string told = s.get("/api/state?" + kSituation + "&pitted=NOR,LEC").body;
    const auto gap = [&](const char* code) {
        at = told.find(std::string("\"code\":\"") + code + '"');
        return at == std::string::npos ? std::vector<long long>{} : numbers(told, "gap_ms", at);
    };
    const int nor = in.car("NOR"), lec = in.car("LEC");
    expect(in.race.cars[nor].gap_ms > now.race.cars[nor].gap_ms &&
               gap("NOR") == std::vector<long long>{in.race.cars[nor].gap_ms} &&
               gap("LEC") == std::vector<long long>{in.race.cars[lec].gap_ms},
           "or what it would be if two cars had just pitted");
}

void tells_special_rules() {
    std::printf("Rules of a single race\n");
    std::ifstream in(f1::find_race("2024_spain"), std::ios::binary);
    std::string text(std::istreambuf_iterator<char>(in), {});
    text.insert(text.find('\n', text.find("\ncar NOR", text.find("\nlap 17")) + 1) + 1, "least_stops NOR 2\n");
    text.insert(text.find("\nlap ") + 1, "most_laps 25\n");
    const std::filesystem::path folder = std::filesystem::temp_directory_path() / ("f1_" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(folder);
    std::ofstream(folder / "rules.txt", std::ios::binary) << text;
    {
        Served s{folder};
        const std::string setup = s.get("/api/setup").body;
        expect(setup.find("\"name\":\"rules\"") != std::string::npos && setup.find("2024_spain") == std::string::npos,
               "the races of another folder");
        const std::string state = s.get("/api/state?race=rules&lap=17&neutral=as_it_was&wear=100").body;
        std::size_t nor = state.find("\"code\":\"NOR\""), ver = state.find("\"code\":\"VER\""), at = 0;
        expect(numbers(state, "most_laps", at) == std::vector<long long>{25} &&
                   numbers(state, "least_stops", nor) == std::vector<long long>{2} &&
                   numbers(state, "least_stops", ver) == std::vector<long long>{0},
               "25 laps for a set, and one of the cars has to stop twice");
    }
    std::filesystem::remove_all(folder);
}

void runs_the_engines() {
    std::printf("The simulation\n");
    Served s;
    const f1::Snapshot spain = f1::load_race(f1::find_race("2024_spain")).after_lap.at(17);
    const auto direct = [&](const f1::Snapshot& now, f1::Goal goal, int compound = f1::kHard) {
        f1::Query q;
        q.race = now.race;
        q.focus = now.car("NOR");
        q.plans = f1::choose_plans(now, q.focus, compound, goal).plans;
        q.races = 300;
        return tallies(f1::find_engine("cpu_omp")->run(q), q.race.num_cars);
    };
    const std::string run = "/api/run?engine=" + f1::engines().back().name + '&';
    const auto ask = [&](const std::string& what, const char* compound = "HARD") {
        return tallies(s.get(run + "car=NOR&compound=" + compound + '&' + what).body);
    };
    const std::string all = "&first=0&races=300";
    const auto expected = direct(spain, f1::kWin);
    expect(ask(kSituation + "&goal=win" + all) == expected, "300 races as from the engine itself");
    auto sum = ask(kSituation + "&goal=win&first=0&races=100");
    const auto rest = ask(kSituation + "&goal=win&first=100&races=200");
    for (std::size_t i = 0; i < sum.size() && i < rest.size(); ++i) {
        sum[i] += rest[i];
    }
    expect(sum == expected, "or in two parts");

    const auto podium = ask(kSituation + "&goal=podium" + all);
    expect(podium != expected && podium == direct(spain, f1::kPodium), "other plans for another goal");
    expect(ask(kSituation + "&goal=win" + all, "SOFT") == direct(spain, f1::kWin, f1::kSoft), "or for other tyres");
    const auto goal = [&](const std::string& what) {
        const std::string json = s.get(run + kSituation + all + "&compound=HARD" + what).body;
        const std::size_t at = json.find("\"goal\":\"") + 8;
        return json.substr(at, json.find('"', at) - at);
    };
    expect(goal("&car=NOR&goal=auto") == "win" && goal("&car=PIA&goal=auto") == "podium" && goal("&car=PIA&goal=win") == "win",
           "it says which goal that was");

    f1::Snapshot now = spain;
    f1::set_neutral(now.race, f1::kSafetyCar, 0);
    expect(ask("race=2024_spain&lap=17&neutral=sc&wear=100&goal=win" + all) == direct(now, f1::kWin), "a safety car now");

    now = spain;
    f1::just_pitted(now, "LEC,PIA");
    f1::set_neutral(now.race, f1::kSafetyCar, 0);
    const auto two_in = ask("race=2024_spain&lap=17&neutral=sc&wear=100&pitted=LEC,PIA&goal=win" + all);
    expect(two_in == direct(now, f1::kWin) && two_in != ask("race=2024_spain&lap=17&neutral=sc&wear=100&goal=win" + all),
           "right after two rivals have pitted");

    now = spain;
    for (int& ms : now.race.tyre_wear_ms) {
        ms = (2 * ms + 2) / 5;
    }
    f1::prepare(now);
    const std::string lasting = "race=2024_spain&lap=17&neutral=as_it_was&wear=40&goal=win" + all;
    const auto best = ask(lasting, "auto");
    expect(best == direct(now, f1::kWin, f1::kBestTyres) && best != ask(lasting),
           "the best tyres for each lap, if they last 2.5 times as long: not only hards");

    now = spain;
    for (int& ms : now.race.tyre_wear_ms) {
        ms = (3 * ms + 1) / 2;
    }
    f1::prepare(now);
    const auto worn = ask("race=2024_spain&lap=17&neutral=as_it_was&wear=150&goal=win" + all);
    expect(worn != expected && worn == direct(now, f1::kWin), "tyres that wear 1.5 times as fast, and new plans for everybody");
    expect(spain.wear_cases.size() == 20, "the race file has 20 cases of the wear (calibrate/fit.py writes them)");
    if (spain.wear_cases.size() < 3) {
        return;
    }
    now = spain;
    std::copy(now.wear_cases[2].begin(), now.wear_cases[2].end(), now.race.tyre_wear_ms);
    f1::prepare(now);
    const auto third = ask(kSituation + "&case=3&goal=win" + all);
    expect(third != expected && third == direct(now, f1::kWin), "the third of the cases of the wear");
    expect(ask(kSituation + "&goal=win" + all) == expected, "which leaves the race as it was untouched");
}

void tells_where_it_comes_out() {
    std::printf("Where the car comes out\n");
    Served s;
    f1::Snapshot now = f1::load_race(f1::find_race("2024_spain")).after_lap.at(17);
    const auto as_told = [&](const std::string& question, const char* code, int compound = f1::kBestTyres) {
        const std::string tyres = compound < 0 ? "auto" : f1::to_string(static_cast<f1::Compound>(compound));
        const std::string told = s.get("/api/rejoin?" + question + "&goal=win&car=" + code + "&compound=" + tyres).body;
        const int car = now.car(code);
        std::vector<f1::Plan> plans = f1::choose_plans(now, car, compound, f1::kWin).plans;
        plans.erase(std::remove_if(plans.begin(), plans.end(), [](const f1::Plan& p) { return p.stops[0].lap == f1::kNoStop; }),
                    plans.end());
        std::size_t at = 0;
        bool same = plans.size() == 48;
        for (const f1::Rejoin& stop : f1::rejoin(now.race, car, plans)) {
            same = same && numbers(told, "lap", at) == std::vector<long long>{stop.lap} && numbers(told, "place", at) == stop.place;
            for (std::size_t c = 0; same && c < stop.behind.size(); ++c) {
                same = stop.behind[c] == 0 || numbers(told, now.codes[c], at) == std::vector<long long>{stop.behind[c]};
            }
        }
        return same && numbers(told, "lap", at).empty();
    };
    expect(as_told(kSituation, "NOR") && as_told(kSituation, "HAM", f1::kSoft), "as the reference engine has it");
    expect(f1::choose_plans(now, now.car("VER"), f1::kBestTyres, f1::kWin).plans.size() == 49 && as_told(kSituation, "VER"),
           "and nothing for the plan without a stop");
    for (int& ms : now.race.tyre_wear_ms) {
        ms = (3 * ms + 1) / 2;
    }
    f1::set_neutral(now.race, f1::kVsc, 0);
    f1::prepare(now);
    expect(as_told("race=2024_spain&lap=17&neutral=vsc&wear=150", "NOR", f1::kHard) && !as_told(kSituation, "NOR"),
           "also under a VSC, on tyres that wear 1.5 times as fast");
}

void judges_a_stop() {
    std::printf("What a single stop is worth\n");
    Served s;
    f1::Snapshot now = f1::load_race(f1::find_race("2024_spain")).after_lap.at(17);
    std::copy(now.wear_cases[2].begin(), now.wear_cases[2].end(), now.race.tyre_wear_ms);
    f1::prepare(now);
    const auto as_told = [&](const char* code, f1::Goal goal, int compound, const f1::Stop& stop, const std::string& words) {
        const std::string tyres = compound < 0 ? "auto" : f1::to_string(static_cast<f1::Compound>(compound));
        const std::string told = s.get("/api/judge?" + kSituation + "&case=3&car=" + code + "&compound=" + tyres +
                                       "&goal=" + f1::to_string(goal) + words).body;
        const f1::Judgement j = f1::judge(now, now.car(code), compound, goal, stop);
        std::string plan;
        const auto laps_done = now.laps_done(now.car(code), j.best_plan);
        for (std::size_t k = 0; k < f1::kMaxStops && j.best_plan.stops[k].lap != f1::kNoStop; ++k) {
            plan += (plan.empty() ? "[" : ",[") + std::to_string(j.best_plan.stops[k].lap) + ",\"" +
                    f1::to_string(static_cast<f1::Compound>(j.best_plan.stops[k].compound)) + "\"," +
                    std::to_string(laps_done[k]) + "]";
        }
        const auto number = [](const std::optional<double>& v) {
            char text[32] = "null";
            if (v) {
                std::snprintf(text, sizeof text, "%.6g", *v);
            }
            return std::string(text);
        };
        return told == "{\"plan\":[" + plan + "],\"best\":" + number(j.best) + ",\"same_lap\":" + number(j.same_lap) +
                           ",\"stop\":" + number(j.stop) + "}" && j.best > j.stop;
    };
    expect(as_told("NOR", f1::kPodium, f1::kBestTyres, {40, f1::kMedium}, "&stop=40&tyres=MEDIUM"),
           "a stop of Norris on lap 40 for mediums, if the tyres wear as in the third case");
    expect(as_told("NOR", f1::kPlace, f1::kHard, {19, f1::kHard}, "&stop=19&tyres=HARD"), "or one for hards, against hards only");
    expect(as_told("VER", f1::kWin, f1::kBestTyres, {}, "&stop=0"), "or no stop at all");
    expect(as_told("ALO", f1::kTopTen, f1::kHard, {40, f1::kHard}, "&stop=40&tyres=HARD"),
           "or for hards, of which Alonso has only a used set");
    expect(as_told("NOR", f1::kWin, f1::kBestTyres, {18, f1::kBestTyres}, "&stop=18&tyres=auto"), "or now, for the best tyres");
    expect(as_told("NOR", f1::kWin, f1::kBestTyres, {17, f1::kHard}, "&stop=17&tyres=HARD"), "and null for a lap that is over");
}

void tells_a_duel() {
    std::printf("Two cars that answer each other\n");
    Served s;
    const f1::Snapshot now = f1::load_race(f1::find_race("2024_spain")).after_lap.at(17);
    const int nor = now.car("NOR"), ver = now.car("VER");
    const f1::Candidates own = f1::choose_plans(now, nor, f1::kHard, f1::kPodium);
    const f1::Candidates its = f1::choose_plans(now, ver, f1::kBestTyres, f1::kWithinReach);
    const f1::Duel d = f1::duel(now, nor, own, ver, its, 64);
    const auto side = [&](int car, const f1::Candidates& c, std::size_t ending, const f1::Pairs& score) {
        std::string plans, table;
        for (const f1::Plan& plan : c.plans) {
            std::string stops;
            const auto laps_done = now.laps_done(car, plan);
            for (std::size_t k = 0; k < f1::kMaxStops && plan.stops[k].lap != f1::kNoStop; ++k) {
                const char* const tyres = f1::to_string(static_cast<f1::Compound>(plan.stops[k].compound));
                stops += (k == 0 ? "[" : ",[") + std::to_string(plan.stops[k].lap) + ",\"" + tyres + "\"," +
                         std::to_string(laps_done[k]) + "]";
            }
            plans += (plans.empty() ? "[" : ",[") + stops + "]";
        }
        for (const std::vector<double>& row : score) {
            table += table.empty() ? "[" : ",[";
            for (std::size_t k = 0; k < row.size(); ++k) {
                char number[32];
                std::snprintf(number, sizeof number, k == 0 ? "%.6g" : ",%.6g", row[k]);
                table += number;
            }
            table += "]";
        }
        return "{\"code\":\"" + now.codes[static_cast<std::size_t>(car)] + "\",\"goal\":\"" + f1::to_string(c.goal) +
               "\",\"ending\":" + std::to_string(ending) + ",\"plans\":[" + plans + "],\"score\":[" + table + "]}";
    };
    const std::string ask = "/api/duel?" + kSituation + "&goal=podium&car=NOR&compound=HARD&races=";
    const auto told = [&](const std::string& question) {
        const std::string body = s.get(question).body;
        const std::size_t at = body.find(",\"races\":");  // before that, there is how long it took
        return at == std::string::npos ? body : body.substr(at);
    };
    const std::string expected = ",\"races\":64,\"car\":" + side(nor, own, d.ending.plan, d.score) +
                                 ",\"other\":" + side(ver, its, d.ending.other_plan, d.other_score) + "}";
    expect(told(ask + "64&other=VER") == expected, "Norris on hards for the podium, against Verstappen");
    expect(told(ask + "64&other=auto") == expected, "who is also the closest rival");

    // It takes a while, and nobody waits for the answer. The next one should not have to wait for it either.
    const auto ms_since = [](std::chrono::steady_clock::time_point start) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    };
    auto start = std::chrono::steady_clock::now();
    s.get(ask + "256&other=VER");
    const long long races = std::min(32768LL, 256 * static_cast<long long>(1.0 + 1500.0 / ms_since(start)));
    const std::string much = ask + std::to_string(races) + "&other=VER";
    start = std::chrono::steady_clock::now();
    s.get(much);
    const double whole = ms_since(start);
    httplib::Client impatient{"127.0.0.1", s.port};
    impatient.set_read_timeout(std::chrono::milliseconds(50));
    const bool gave_up = !impatient.Get(much);
    impatient.stop();
    start = std::chrono::steady_clock::now();
    const bool answered = s.get("/api/laps?race=2024_spain&car=NOR").status == 200;
    const double waited = ms_since(start);
    expect(gave_up && answered && waited < whole / 2, "it stops when the connection is closed: %.0f ms later instead of %.0f",
           waited, whole);
}

void tells_a_race_lap_by_lap() {
    std::printf("One car, lap by lap\n");
    Served s;
    const auto says = [&](const char* car, const std::string& words) {
        return s.get(std::string("/api/laps?race=2024_spain&car=") + car).body.find(words) != std::string::npos;
    };
    expect(says("NOR", "{\"lap\":17,\"phase\":\"green\",\"place\":1,\"compound\":\"SOFT\",\"age\":17}") &&
               says("VER", "{\"lap\":17,\"phase\":\"green\",\"place\":4,\"compound\":\"MEDIUM\",\"age\":0}"),
           "the place and the tyres after a lap");
    expect(says("XYZ", "{\"laps\":[]}"), "nothing for a car that is not in the race");
}

void refuses_the_rest() {
    std::printf("What it refuses\n");
    Served s;
    const auto refuses = [&](const char* what, int status, const std::string& path, const httplib::Headers& headers = {}) {
        const int got = s.get(path, headers).status;
        expect(got == status, "%s: %d", what, got);
    };
    const std::string run = "/api/run?" + kSituation + "&first=0";
    const std::string win = run + "&goal=win";
    refuses("a name that points here", 403, "/", {{"Host", "example.com:" + std::to_string(s.port)}});
    refuses("another port", 403, "/", {{"Host", "127.0.0.1:1"}});
    refuses("a request from another site", 403, "/api/setup", {{"Sec-Fetch-Site", "cross-site"}});
    refuses("a race that is a path", 400, "/api/state?race=..%2Fraces%2F2024_spain&lap=17&neutral=sc&wear=100");
    refuses("a lap that the file does not have", 400, "/api/state?race=2024_spain&lap=0&neutral=sc&wear=100");
    refuses("a lap that is no number", 400, "/api/state?race=2024_spain&lap=17x&neutral=sc&wear=100");
    refuses("another kind of safety car", 400, "/api/state?race=2024_spain&lap=17&neutral=red&wear=100");
    refuses("a case of the wear that the file does not have", 400, "/api/state?" + kSituation + "&case=21");
    refuses("that an unknown car had just pitted", 400, "/api/state?" + kSituation + "&pitted=VER,XYZ");
    const std::string judge = "/api/judge?" + kSituation + "&car=NOR&compound=auto";
    refuses("a stop for tyres that nobody has", 400, judge + "&goal=win&stop=30&tyres=WOOD");
    refuses("to judge a stop without a goal", 400, judge + "&goal=auto&stop=30&tyres=HARD");
    refuses("the laps of an unknown race", 400, "/api/laps?race=1950_spain&car=NOR");
    const std::string duel = "/api/duel?" + kSituation + "&goal=win&car=NOR&compound=HARD";
    refuses("a duel without a rival", 400, duel + "&races=1");
    refuses("a duel with an unknown car", 400, duel + "&races=1&other=XYZ");
    refuses("a duel of a car with itself", 400, duel + "&races=1&other=NOR");
    refuses("too many races for each pair of plans", 400, duel + "&races=65537&other=VER");
    refuses("a missing parameter", 400, "/api/state?race=2024_spain&lap=17&neutral=sc");
    refuses("no races", 400, win + "&car=NOR&compound=HARD&engine=cpu_omp&races=0");
    refuses("too many races", 400, win + "&car=NOR&compound=HARD&engine=cpu_omp&races=1048577");
    refuses("an unknown car", 400, win + "&car=XYZ&compound=HARD&engine=cpu_omp&races=1");
    refuses("an unknown engine", 400, win + "&car=NOR&compound=HARD&engine=cpu&races=1");
    refuses("an unknown compound", 400, win + "&car=NOR&compound=WET&engine=cpu_omp&races=1");
    refuses("an unknown goal", 400, run + "&car=NOR&compound=HARD&engine=cpu_omp&races=1&goal=points");
    refuses("no goal", 400, run + "&car=NOR&compound=HARD&engine=cpu_omp&races=1");
    refuses("no compound", 400, "/api/rejoin?" + kSituation + "&goal=win&car=NOR");
    refuses("nobody", 400, "/api/rejoin?" + kSituation + "&goal=win&car=&compound=HARD");
    refuses("other files", 404, "/CMakeLists.txt");
    refuses("other files by a path", 404, "/../CMakeLists.txt");
}

}  // namespace

int main() {
    return testing::run_all(serves_the_page, has_the_port_alone, tells_the_state, tells_special_rules, runs_the_engines,
                            tells_where_it_comes_out, judges_a_stop, tells_a_duel, tells_a_race_lap_by_lap, refuses_the_rest);
}
