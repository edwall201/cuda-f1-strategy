// The web server of the live page, asked over a real connection.

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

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
    f1::LivePage page{F1_WEB_DIR "/index.html"};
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
            f1::LivePage second{F1_WEB_DIR "/index.html"};
            second.bind(port);
        } catch (const std::runtime_error&) {
            refused = true;
        }
        expect(refused && first.get("/").status == 200, "a second server cannot open it");
    }
    bool again = true;
    try {
        f1::LivePage next{F1_WEB_DIR "/index.html"};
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
    expect(state.find("\"code\":\"NOR\",\"out\":false,\"raced\":{\"place\":2,\"stops\":[[23,\"MEDIUM\"],[47,\"SOFT\"]]}") !=
               std::string::npos,
           "what it did in the end");
}

void runs_the_engines() {
    std::printf("The simulation\n");
    Served s;
    f1::Snapshot now = f1::load_race(f1::find_race("2024_spain")).after_lap.at(17);
    f1::Query q;
    q.race = now.race;
    q.focus = now.car("NOR");
    q.plans = f1::candidate_plans(now, q.focus, f1::kHard);
    q.races = 300;
    const auto direct = [&] { return tallies(f1::find_engine("cpu_omp")->run(q), q.race.num_cars); };
    const auto ask = [&](const std::string& what) {
        return tallies(s.get("/api/run?car=NOR&compound=HARD&engine=" + f1::engines().back().name + '&' + what).body);
    };
    const auto expected = direct();
    expect(ask(kSituation + "&first=0&races=300") == expected, "300 races as from the engine itself");
    auto sum = ask(kSituation + "&first=0&races=100");
    const auto rest = ask(kSituation + "&first=100&races=200");
    for (std::size_t i = 0; i < sum.size() && i < rest.size(); ++i) {
        sum[i] += rest[i];
    }
    expect(sum == expected, "or in two parts");

    f1::set_neutral(q.race, f1::kSafetyCar, 0);
    expect(ask("race=2024_spain&lap=17&neutral=sc&wear=100&first=0&races=300") == direct(), "a safety car now");

    for (int& ms : now.race.tyre_wear_ms) {
        ms = (3 * ms + 1) / 2;
    }
    f1::prepare(now);
    q.race = now.race;
    q.plans = f1::candidate_plans(now, q.focus, f1::kHard);
    const auto worn = ask("race=2024_spain&lap=17&neutral=as_it_was&wear=150&first=0&races=300");
    expect(worn != expected && worn == direct(), "tyres that wear 1.5 times as fast, and new plans for everybody");
    expect(ask(kSituation + "&first=0&races=300") == expected, "which leaves the race as it was untouched");
}

void refuses_the_rest() {
    std::printf("What it refuses\n");
    Served s;
    const auto refuses = [&](const char* what, int status, const std::string& path, const httplib::Headers& headers = {}) {
        const int got = s.get(path, headers).status;
        expect(got == status, "%s: %d", what, got);
    };
    const std::string run = "/api/run?" + kSituation + "&first=0";
    refuses("a name that points here", 403, "/", {{"Host", "example.com:" + std::to_string(s.port)}});
    refuses("another port", 403, "/", {{"Host", "127.0.0.1:1"}});
    refuses("a request from another site", 403, "/api/setup", {{"Sec-Fetch-Site", "cross-site"}});
    refuses("a race that is a path", 400, "/api/state?race=..%2Fraces%2F2024_spain&lap=17&neutral=sc&wear=100");
    refuses("a lap that the file does not have", 400, "/api/state?race=2024_spain&lap=0&neutral=sc&wear=100");
    refuses("a lap that is no number", 400, "/api/state?race=2024_spain&lap=17x&neutral=sc&wear=100");
    refuses("another kind of safety car", 400, "/api/state?race=2024_spain&lap=17&neutral=red&wear=100");
    refuses("a missing parameter", 400, "/api/state?race=2024_spain&lap=17&neutral=sc");
    refuses("no races", 400, run + "&car=NOR&compound=HARD&engine=cpu_omp&races=0");
    refuses("too many races", 400, run + "&car=NOR&compound=HARD&engine=cpu_omp&races=1048577");
    refuses("an unknown car", 400, run + "&car=XYZ&compound=HARD&engine=cpu_omp&races=1");
    refuses("an unknown engine", 400, run + "&car=NOR&compound=HARD&engine=cpu&races=1");
    refuses("an unknown compound", 400, run + "&car=NOR&compound=WET&engine=cpu_omp&races=1");
    refuses("other files", 404, "/CMakeLists.txt");
    refuses("other files by a path", 404, "/../CMakeLists.txt");
}

}  // namespace

int main() {
    return testing::run_all(serves_the_page, has_the_port_alone, tells_the_state, runs_the_engines, refuses_the_rest);
}
