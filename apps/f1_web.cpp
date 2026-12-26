// The simulator for the page without a server: in a worker of the browser, it answers what f1_server answers otherwise.
// web/worker.js calls these functions.

#include <emscripten.h>

#include <memory>
#include <sstream>
#include <string>

#include "f1/answers.h"

// Whether the page no longer waits for the answer.
EM_JS(bool, given_up, (), { return Module.givenUp; });

namespace {

std::unique_ptr<f1::Answers> answers;
f1::Answer latest;

}  // namespace

extern "C" {

// The folder `races` has to be there. Of every race, the lines are enough that say what laps there are.
EMSCRIPTEN_KEEPALIVE void open_races() {
    answers = std::make_unique<f1::Answers>("races");
}

// The parameters are lines with name=value. Returns the status, as in HTTP.
EMSCRIPTEN_KEEPALIVE int answer(const char* path, const char* parameters) {
    f1::Question question;
    question.path = path;
    std::istringstream lines(parameters);
    for (std::string line; std::getline(lines, line);) {
        const std::size_t is = line.find('=');
        question.parameters[line.substr(0, is)] = is == std::string::npos ? "" : line.substr(is + 1);
    }
    question.given_up = given_up;
    latest = answers->to(question);
    return latest.status;
}

// The latest answer: JSON.
EMSCRIPTEN_KEEPALIVE const char* json() {
    return latest.json.c_str();
}
}
