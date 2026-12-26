// The live page: a web server that only this computer can reach. It serves web/index.html and runs the engines when the
// page asks. Every answer depends on the request alone, so the page can add up runs, and the same question gets the same
// answer from every engine.
//
//   GET /                the page
//   GET /api/setup       the engines and the races there are
//   GET /api/state       ?race=2024_spain&lap=17&neutral=as_it_was&wear=100
//                        the cars after that lap, and what they are expected to do; the tyres and their wear. With
//                        &pitted=LEC,PIA, here and below, as if these cars had just pitted
//   GET /api/run         the same and &car=NOR&compound=HARD&goal=win&engine=gpu_v6&first=0&races=4096
//                        how the race of that car ends, for a stop on every lap to come. compound=auto takes the best one
//                        for each lap, and goal=auto the first goal within reach. With &case=1, for the first of the cases
//                        of the wear instead of the expected one
//   GET /api/rejoin      the same up to the goal
//                        in which places it comes out after such a stop, and behind which cars, by the number of races
//   GET /api/judge       the same, but for a goal other than auto, and &stop=28&tyres=HARD (or auto), or &stop=0 for no stop
//                        what that stop is worth, and which plan is the best one: see f1::judge()
//   GET /api/duel        the same as for rejoin, and &other=VER&races=4096 (or other=auto, for the closest rival)
//                        both cars follow their plans to the lap: what each of them can expect for each pair of plans, and
//                        how it ends if both do what is best for them, see f1::duel(). Whoever does not want to wait for the
//                        answer any more only has to close the connection
//   GET /api/laps        ?race=2024_spain&car=NOR
//                        the place and the tyres of that car after each lap that the file has, as long as it was in the race
#pragma once

#include <filesystem>
#include <memory>

#include "f1/data.h"

namespace f1 {

class LivePage {
public:
    // page: index.html. races: a folder with race files. Those in its folder laps, which have every lap, come first.
    explicit LivePage(const std::filesystem::path& page, const std::filesystem::path& races = data_dir("races"));
    ~LivePage();

    // Reserves a port on 127.0.0.1, or any free one for 0, and returns it. Throws if it is taken.
    int bind(int port);
    void serve();  // until another thread calls stop()
    void stop();   // only if serve() has been called, or is about to be

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace f1
