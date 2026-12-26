// What the page asks, and the answers. An answer depends on the question alone, so the page can add up runs, and the same
// question gets the same answer from every engine. The server of f1/live_page.h passes requests on to this. So does the page
// that needs no server, where all of this runs in the browser (apps/f1_web.cpp).
//
//   /api/setup       the engines and the races there are
//   /api/state       ?race=2024_spain&lap=17&neutral=as_it_was&wear=100
//                    the cars after that lap, and what they are expected to do; the tyres and their wear. With
//                    &pitted=LEC,PIA, here and below, as if these cars had just pitted
//   /api/run         the same and &car=NOR&compound=HARD&goal=win&engine=gpu_v6&first=0&races=4096
//                    how the race of that car ends, for a stop on every lap to come. compound=auto takes the best one for
//                    each lap, and goal=auto the first goal within reach. With &case=1, for the first of the cases of the
//                    wear instead of the expected one
//   /api/rejoin      the same up to the goal
//                    in which places it comes out after such a stop, and behind which cars, by the number of races
//   /api/judge       the same, but for a goal other than auto, and &stop=28&tyres=HARD (or auto), or &stop=0 for no stop
//                    what that stop is worth, and which plan is the best one: see f1::judge()
//   /api/duel        the same as for rejoin, and &other=VER&races=4096 (or other=auto, for the closest rival)
//                    both cars follow their plans to the lap: what each of them can expect for each pair of plans, and how
//                    it ends if both do what is best for them, see f1::duel()
//   /api/laps        ?race=2024_spain&car=NOR
//                    the place and the tyres of that car after each lap that the file has, as long as it was in the race
#pragma once

#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <string>

#include "f1/data.h"

namespace f1 {

struct Question {
    std::string path;
    std::map<std::string, std::string> parameters;
    // Whether nobody waits for the answer any more. A duel takes long enough to ask that in between.
    std::function<bool()> given_up = [] { return false; };
};

struct Answer {
    int status;  // as in HTTP: 200, or else the text is {"error": "what is wrong"}
    std::string json;
};

class Answers {
public:
    // A folder with race files. Those in its folder laps, which have every lap, come first.
    explicit Answers(const std::filesystem::path& races = data_dir("races"));
    ~Answers();

    // One after the other, because an engine takes every core or the whole GPU.
    Answer to(const Question& question);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace f1
