#include "f1/engine.h"

namespace f1 {

void Tally::add(const Tally& other) {
    for (int p = 0; p < kMaxCars; ++p) {
        finish[p] += other.finish[p];
    }
    retired += other.retired;
    wins_gained += other.wins_gained;
    wins_lost += other.wins_lost;
    places += other.places;
    places_squared += other.places_squared;
    checksum += other.checksum;
}

const std::vector<Engine>& engines() {
    static const std::vector<Engine> list = [] {
        std::vector<Engine> e = {
            {"cpu_ref", "the rules as written, one thread", false, run_cpu_ref},
            {"cpu_omp", "cpu_ref on every core", false, run_cpu_omp},
        };
        return e;
    }();
    return list;
}

const Engine* find_engine(const std::string& name) {
    for (const Engine& e : engines()) {
        if (e.name == name) {
            return &e;
        }
    }
    return nullptr;
}

}  // namespace f1
