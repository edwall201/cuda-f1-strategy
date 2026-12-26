#include "workers.h"

#include <emscripten.h>

#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "f1/timer.h"

namespace f1 {
namespace {

// What a worker gets, with the plans behind it.
struct Order {
    char engine[16];
    Race race;
    int focus;
    int other;
    uint64_t seed;
    long long first_race;
    int num_plans;
};
static_assert(std::is_trivially_copyable_v<Order> && std::is_trivially_copyable_v<Plan> &&
              std::is_trivially_copyable_v<Tally>);

EM_JS(int, count_workers, (), { return Module.workers || 0; });

// Module.divide() promises the tallies of every part, or none if a worker has failed. They are put one behind the other, into
// memory that the caller frees.
EM_ASYNC_JS(char*, divide, (const char* order, int order_size, double races, int part_size, int* parts), {
    const found = await Module.divide(HEAPU8.slice(order, order + order_size), races, part_size);
    const all = _malloc(found.length * part_size);
    found.forEach((part, i) => HEAPU8.set(part, all + i * part_size));
    HEAP32[parts >> 2] = found.length;
    return all;
});

}  // namespace

int num_workers() {
    return count_workers();
}

Result run_on_workers(const char* engine, const Query& q, Result (*here)(const Query&)) {
    if (num_workers() == 0) {
        return here(q);
    }
    const WallTimer timer;
    Order order = {};
    std::strncpy(order.engine, engine, sizeof order.engine - 1);
    order.race = q.race;
    order.focus = q.focus;
    order.other = q.other;
    order.seed = q.seed;
    order.first_race = q.first_race;
    order.num_plans = static_cast<int>(q.plans.size());
    std::vector<char> bytes(sizeof order + q.plans.size() * sizeof(Plan));
    std::memcpy(bytes.data(), &order, sizeof order);
    std::memcpy(bytes.data() + sizeof order, q.plans.data(), q.plans.size() * sizeof(Plan));

    int parts = 0;
    const std::unique_ptr<char, decltype(&std::free)> found(
        divide(bytes.data(), static_cast<int>(bytes.size()), static_cast<double>(q.races),
               static_cast<int>(q.plans.size() * sizeof(Tally)), &parts),
        std::free);
    if (parts == 0) {
        throw std::runtime_error("a part of the simulator has failed");
    }
    Result result;
    result.plans.resize(q.plans.size());
    const Tally* tallies = reinterpret_cast<const Tally*>(found.get());
    for (int part = 0; part < parts; ++part) {
        for (Tally& sum : result.plans) {
            sum.add(*tallies++);
        }
    }
    result.elapsed_ms = timer.elapsed_ms();
    return result;
}

}  // namespace f1

// For web/worker.js. A worker runs some races of an order, whose first one is number 0. The tallies, one per plan, stay until
// the next call.
extern "C" EMSCRIPTEN_KEEPALIVE const f1::Tally* run_part(const char* bytes, double first, double races) {
    using namespace f1;
    static Result result;
    Order order;
    std::memcpy(&order, bytes, sizeof order);
    Query q;
    q.race = order.race;
    q.focus = order.focus;
    q.other = order.other;
    q.seed = order.seed;
    q.plans.resize(static_cast<std::size_t>(order.num_plans));
    std::memcpy(q.plans.data(), bytes + sizeof order, q.plans.size() * sizeof(Plan));
    q.first_race = order.first_race + static_cast<long long>(first);
    q.races = static_cast<long long>(races);
    result = find_engine(order.engine)->run(q);
    return result.plans.data();
}
