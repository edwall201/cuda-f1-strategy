// Command-line parsing, the median, and how to end, shared by the executables.
#pragma once

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace f1 {
namespace cli {

[[noreturn]] inline void fail(const std::string& msg) {
    std::fprintf(stderr, "error: %s\n", msg.c_str());
    std::exit(EXIT_FAILURE);
}

inline double parse_double(const std::string& s) {
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0') {
        fail("not a number: " + s);
    }
    return v;
}

inline unsigned long long parse_seed(const std::string& s) {
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (s.empty() || s[0] == '-' || end == s.c_str() || *end != '\0' || errno == ERANGE) {
        fail("seed must be a non-negative integer: " + s);
    }
    return v;
}

inline long long parse_count(const std::string& s) {
    const std::string::size_type caret = s.find('^');
    double v = 0.0;
    if (caret != std::string::npos) {
        v = std::pow(parse_double(s.substr(0, caret)), parse_double(s.substr(caret + 1)));
    } else {
        v = parse_double(s);
    }
    if (!(v >= 1.0 && v <= 9.0e15)) {  // also true for NaN
        fail("count out of range: " + s);
    }
    return static_cast<long long>(std::llround(v));
}

inline std::vector<std::string> split_list(const std::string& s) {
    std::vector<std::string> out;
    std::string::size_type start = 0;
    while (start <= s.size()) {
        const std::string::size_type comma = s.find(',', start);
        const std::string item = s.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!item.empty()) {
            out.push_back(item);
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return out;
}

inline double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 == 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// The end of a program that has printed an answer. The C library holds back the last few KB of what goes into a file or to
// another program, and passes them on while the process ends. With a busy GPU, 2 of 100 runs ended without that.
inline int done() {
    if (std::fflush(stdout) != 0 || std::ferror(stdout) != 0) {
        fail("cannot write the answer");
    }
    return EXIT_SUCCESS;
}

}  // namespace cli
}  // namespace f1
