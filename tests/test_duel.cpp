// Two cars that answer each other's stops: does it end where it has to, and are the chances those of the races?
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "f1/duel.h"
#include "f1/engine.h"
#include "testing.h"

using testing::expect;

namespace {

// A plan for each of these laps. f1::kNoStop: none.
std::vector<f1::Plan> stops_on(const std::vector<int>& laps) {
    std::vector<f1::Plan> plans;
    for (const int lap : laps) {
        plans.push_back({{{lap, f1::kHard}}});
    }
    return plans;
}

template <typename Score>
f1::Pairs table(const std::vector<f1::Plan>& a, const std::vector<f1::Plan>& b, Score score) {
    f1::Pairs out;
    for (const f1::Plan& x : a) {
        out.emplace_back();
        for (const f1::Plan& y : b) {
            out.back().push_back(score(x.stops[0].lap, y.stops[0].lap));
        }
    }
    return out;
}

void test_play() {
    std::printf("Who stops when\n");
    std::vector<int> laps(30);
    std::generate(laps.begin(), laps.end(), [lap = 10]() mutable { return ++lap; });
    laps.push_back(f1::kNoStop);
    const std::vector<f1::Plan> plans = stops_on(laps);
    const auto ends = [&](const auto& ahead, const auto& behind) {
        const f1::Ending e = f1::play(plans, plans, table(plans, plans, ahead), table(plans, plans, behind), true);
        return std::pair<int, int>(laps[e.plan], laps[e.other_plan]);
    };
    const auto off = [](int lap, int best) { return static_cast<double>(-std::abs(lap - best)); };
    auto end = ends([&](int a, int) { return off(a, 20); }, [&](int, int b) { return off(b, 25); });
    expect(end == std::pair(20, 25), "if the other one does not matter, both take their own best laps: %d and %d (20, 25)",
           end.first, end.second);

    // To stop before the other one is worth as much as ten and a half laps off the best one. So from lap 15 on, ten laps off,
    // the one behind would come in, and the one ahead does so before it.
    const auto undercut = [&](int mine, int its) { return off(mine, 25) + (mine < its ? 10.5 : 0.0); };
    end = ends([&](int a, int b) { return undercut(a, b); }, [&](int a, int b) { return undercut(b, a); });
    expect(end == std::pair(15, 25), "it pays to be the first one: %d and %d (15, 25)", end.first, end.second);

    // The other way round, nobody wants to be the first one, and waiting costs more with each lap. On the last lap of all it is
    // the one ahead that has to come in. So on the lap before, the one behind would, and it gives in on its best lap already.
    const auto overcut = [&](int mine, int its) { return off(mine, 20) + (mine > its ? 10.5 : 0.0); };
    end = ends([&](int a, int b) { return overcut(a, b); }, [&](int a, int b) { return overcut(b, a); });
    expect(end == std::pair(21, 20), "it pays to be the last one: %d and %d (21, 20)", end.first, end.second);

    end = ends([](int, int) { return 1.0; }, [](int, int) { return 0.0; });
    expect(end == std::pair(11, 11), "nobody waits for nothing: %d and %d (11, 11)", end.first, end.second);
    end = ends([&](int a, int) { return off(a, 20); }, [](int, int) { return 0.0; });
    expect(end == std::pair(20, 11), "nor does the one behind, if the other one does: %d and %d (20, 11)", end.first, end.second);

    const auto stay_out = [](int lap) { return lap == f1::kNoStop ? 1.0 : 0.0; };
    end = ends([&](int a, int) { return stay_out(a); }, [&](int, int b) { return stay_out(b); });
    expect(end == std::pair(f1::kNoStop, f1::kNoStop), "both may stay out: %d and %d (%d)", end.first, end.second, f1::kNoStop);
}

// The same game from the front: who has stopped already, and on which lap is it? Every decision is tried.
struct Tree {
    const std::vector<f1::Plan>& a;  // ahead
    const std::vector<f1::Plan>& b;
    const f1::Pairs& score_a;
    const f1::Pairs& score_b;

    static int lap_of(const std::vector<f1::Plan>& plans, std::size_t k) { return plans[k].stops[0].lap; }

    // How it goes on at the end of this lap, if so far a has taken plan x and b plan y. -1: none yet.
    std::pair<int, int> from(int lap, int x, int y) const {
        if (x >= 0 && y >= 0) {
            return {x, y};
        }
        if (lap > f1::kNoStop) {
            return {-1, -1};  // against the rules
        }
        std::pair<int, int> stay = b_decides(lap, x, y);
        for (std::size_t k = 0; k < a.size() && x < 0; ++k) {
            if (lap_of(a, k) == lap) {
                const std::pair<int, int> come = b_decides(lap, static_cast<int>(k), y);
                stay = better(score_a, come, stay) ? come : stay;
            }
        }
        return stay;
    }
    std::pair<int, int> b_decides(int lap, int x, int y) const {
        std::pair<int, int> stay = from(lap + 1, x, y);
        for (std::size_t k = 0; k < b.size() && y < 0; ++k) {
            if (lap_of(b, k) == lap) {
                const std::pair<int, int> come = from(lap + 1, x, static_cast<int>(k));
                stay = better(score_b, come, stay) ? come : stay;
            }
        }
        return stay;
    }
    static bool better(const f1::Pairs& score, std::pair<int, int> one, std::pair<int, int> two) {
        const auto value = [&](std::pair<int, int> e) {
            return score[static_cast<std::size_t>(e.first)][static_cast<std::size_t>(e.second)];
        };
        return one.first >= 0 && one.second >= 0 && (two.first < 0 || two.second < 0 || value(one) >= value(two));
    }
};

void test_play_against_every_decision() {
    std::printf("Made-up chances, against a search through every decision\n");
    std::mt19937 random(1);
    int wrong = 0;
    constexpr int kGames = 400;
    for (int game = 0; game < kGames; ++game) {
        const auto some_laps = [&] {  // in any case one, and gaps between them
            std::vector<int> laps;
            for (int lap = 1; lap <= 30; ++lap) {
                if (random() % 4 != 0) {
                    laps.push_back(lap);
                }
            }
            if (laps.empty() || random() % 2 == 0) {
                laps.push_back(f1::kNoStop);
            }
            return laps;
        };
        const std::vector<f1::Plan> a = stops_on(some_laps());
        const std::vector<f1::Plan> b = stops_on(some_laps());
        const auto any = [&](int, int) { return static_cast<double>(random()); };
        const f1::Pairs score_a = table(a, b, any);
        const f1::Pairs score_b = table(a, b, any);
        const std::pair<int, int> known = Tree{a, b, score_a, score_b}.from(1, -1, -1);
        const f1::Ending e = f1::play(a, b, score_a, score_b, true);
        wrong += static_cast<int>(e.plan) != known.first || static_cast<int>(e.other_plan) != known.second;
        // Seen from the other car, it is the same game.
        const auto turned = [](const f1::Pairs& t) {
            f1::Pairs out(t[0].size(), std::vector<double>(t.size()));
            for (std::size_t x = 0; x < t.size(); ++x) {
                for (std::size_t y = 0; y < t[x].size(); ++y) {
                    out[y][x] = t[x][y];
                }
            }
            return out;
        };
        const f1::Ending same = f1::play(b, a, turned(score_b), turned(score_a), false);
        wrong += same.plan != e.other_plan || same.other_plan != e.plan;
    }
    expect(wrong == 0, "%d of %d games end in another way", wrong, kGames);
}

void test_chances_of_the_races() {
    std::printf("The chances are those of the races\n");
    f1::Snapshot s = f1::load_race(f1::find_race("2024_spain")).after_lap.at(17);
    const int nor = s.car("NOR");
    const int ver = s.car("VER");
    const int lec = s.car("LEC");
    s.race.firm = 1u << lec;  // as if the rules of the race asked for that
    f1::Candidates own = f1::choose_plans(s, nor, f1::kBestTyres, f1::kWin);
    f1::Candidates its = f1::choose_plans(s, ver, f1::kBestTyres, f1::kPodium);
    own.plans.resize(12);
    its.plans.erase(its.plans.begin(), its.plans.end() - 9);
    constexpr int kRaces = 300;
    int runs = 0;
    const f1::Duel d = f1::duel(s, nor, own, ver, its, kRaces, 1, [&] { ++runs; });
    expect(d.score.size() == 12 && d.score[0].size() == 9 && d.other_score.size() == 12 && d.other_score[0].size() == 9,
           "one for each pair of plans");
    expect(runs == 9, "one run for each plan of the rival, and a chance to give up before it: %d (9)", runs);

    // Both cars follow their plans to the lap, whichever of them is asked for.
    int wrong = 0;
    for (std::size_t x = 0; x < own.plans.size(); x += 3) {
        for (std::size_t y = 0; y < its.plans.size(); y += 2) {
            const auto chance = [&](int car, const f1::Plan& plan, int other, const f1::Plan& its_plan, f1::Goal goal) {
                f1::Query q;
                q.race = s.race;
                q.race.cars[other].follow(its_plan);
                q.race.firm = 1u << other | 1u << lec;
                q.focus = car;
                q.plans = {plan};
                q.races = kRaces;
                return f1::score(f1::run_cpu_ref(q).plans[0], kRaces, goal);
            };
            wrong += d.score[x][y] != chance(nor, own.plans[x], ver, its.plans[y], f1::kWin);
            wrong += d.other_score[x][y] != chance(ver, its.plans[y], nor, own.plans[x], f1::kPodium);
        }
    }
    expect(wrong == 0, "as cpu_ref has them, each for its own goal: %d wrong", wrong);

    const f1::Ending e = f1::play(own.plans, its.plans, d.score, d.other_score, true);
    expect(e.plan == d.ending.plan && e.other_plan == d.ending.other_plan, "NOR is ahead after lap 17, and decides first");
    const f1::Duel other = f1::duel(s, ver, its, nor, own, kRaces);
    bool same = other.ending.plan == d.ending.other_plan && other.ending.other_plan == d.ending.plan;
    for (std::size_t x = 0; x < own.plans.size(); ++x) {
        for (std::size_t y = 0; y < its.plans.size(); ++y) {
            same = same && other.score[y][x] == d.other_score[x][y] && other.other_score[y][x] == d.score[x][y];
        }
    }
    expect(same, "VER against NOR is the same as NOR against VER");
    expect(d.elapsed_ms > 0.0, "it takes time: %.3f ms", d.elapsed_ms);
    expect(f1::duel(s, nor, own, ver, its, kRaces, 2).score != d.score, "with another seed, it is another luck");

    runs = 0;
    bool gave_up = false;
    try {
        f1::duel(s, nor, own, ver, its, kRaces, 1, [&] {
            if (++runs == 5) {
                throw std::runtime_error("enough");
            }
        });
    } catch (const std::runtime_error&) {
        gave_up = true;
    }
    expect(gave_up && runs == 5, "whoever has asked can give up");
}

// Mostly it does not matter who decides first. Here it does.
void test_who_is_ahead() {
    std::printf("The car that is ahead decides first\n");
    const f1::Snapshot s = f1::load_race(f1::find_race("2024_spain")).after_lap.at(17);
    const int rus = s.car("RUS");
    const int sai = s.car("SAI");
    const auto plans = [&](int car) {
        f1::Candidates out = f1::choose_plans(s, car, f1::kBestTyres, f1::kPodium);
        out.plans = {out.plans.begin() + 12, out.plans.begin() + 24};
        return out;
    };
    const f1::Candidates own = plans(rus);
    const f1::Candidates its = plans(sai);
    const f1::Duel d = f1::duel(s, rus, own, sai, its, 300);
    const f1::Ending first = f1::play(own.plans, its.plans, d.score, d.other_score, true);
    const f1::Ending second = f1::play(own.plans, its.plans, d.score, d.other_score, false);
    expect(first.plan != second.plan && first.other_plan != second.other_plan, "RUS and SAI: it matters who does");
    expect(d.ending.plan == first.plan && d.ending.other_plan == first.other_plan, "RUS is ahead");
    const f1::Ending e = f1::duel(s, sai, its, rus, own, 300).ending;
    expect(e.plan == first.other_plan && e.other_plan == first.plan, "and also if SAI asks");
}

void test_closest_rival() {
    std::printf("Who is the rival?\n");
    f1::Snapshot s = f1::load_race(f1::find_race("2024_spain")).after_lap.at(17);
    const int nor = s.car("NOR");
    const int ver = s.car("VER");
    int rival = f1::closest_rival(s, nor);
    const std::string name = rival < 0 ? "nobody" : s.codes[static_cast<std::size_t>(rival)];
    expect(rival == ver, "that of NOR in Spain 2024 is %s (VER)", name.c_str());
    const int ham = s.car("HAM");
    rival = f1::closest_rival(s, ham);
    expect(rival == s.car("RUS"), "that of HAM is not one of those far ahead: car %d (%d)", rival, s.car("RUS"));
    s.race.cars[ver].out = true;
    rival = f1::closest_rival(s, nor);
    expect(rival >= 0 && rival != ver && rival != nor, "without that one, it is another one");
    for (int c = 0; c < s.race.num_cars; ++c) {
        s.race.cars[c].out = c != nor;
    }
    expect(f1::closest_rival(s, nor) == -1, "and in the end nobody");
}

}  // namespace

int main() {
    return testing::run_all(test_play, test_play_against_every_decision, test_chances_of_the_races, test_who_is_ahead,
                            test_closest_rival);
}
