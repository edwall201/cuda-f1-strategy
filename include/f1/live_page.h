// The live page: a web server that only this computer can reach. It serves web/index.html, and runs the engines when the page
// asks (f1/answers.h). Whoever does not want to wait for an answer any more only has to close the connection.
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
