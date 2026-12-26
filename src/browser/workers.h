// The other cores of a computer, as a program in a browser gets them. It has one thread there. Its workers are programs of
// their own, which share no memory with it and get the question as a copy (web/worker.js).
#pragma once

#include "f1/engine.h"

namespace f1 {

// Divides the races among the workers, on which this engine then runs them. Without any, as in the tests, `here` does it.
Result run_on_workers(const char* engine, const Query& query, Result (*here)(const Query&));

int num_workers();

}  // namespace f1
