// What can this GPU do at most? Loops that do nothing but compute, and loops that do nothing but load. These are the roofs
// of the roofline in docs/optimization_log.md.
//
//   f1_ceilings --csv results/ceilings.csv

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "cli.h"
#include "gpu_common.cuh"

namespace {

using namespace f1::cli;
using f1::gpu::DeviceArray;

constexpr int kThreads = 256;       // per block
constexpr int kInstructions = 512;  // in the body of a loop, so many that the end of the loop does not count
constexpr int kLoads = 16;          // in the body of a loop
constexpr double kSettleMs = 1000.0, kMeasureMs = 2000.0;

// Keeps the compiler from leaving out the work that led to this value.
__device__ __forceinline__ void use(uint32_t value, uint32_t* out) {
    if (value == 0x9E3779B9) {
        *out = value;
    }
}

// Adds and multiply-adds in turn, because they run on different units: on an RTX 30, each of these takes 64 lanes per cycle,
// and an SM can issue instructions for 128. A lane has eight numbers, so that no instruction waits for the one before it.
__global__ void instructions(int repeats, uint32_t salt, uint32_t* out) {
    uint32_t x[8];
    for (int i = 0; i < 8; ++i) {
        x[i] = salt * (threadIdx.x + 8 * blockIdx.x + i);
    }
    for (int r = 0; r < repeats; ++r) {
#pragma unroll
        for (int k = 0; k < kInstructions; ++k) {
            uint32_t& a = x[k % 8];
            const uint32_t b = x[(k + 1) % 8];
            a = k % 2 ? a * b + salt : a + b + salt;
        }
    }
    use(x[0] ^ x[1] ^ x[2] ^ x[3] ^ x[4] ^ x[5] ^ x[6] ^ x[7], out);
}

// A load of 16 bytes that the L1 cache may not answer.
__device__ __forceinline__ uint4 load_past_l1(const uint4* from) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(from));
    return v;
}

// Each block reads one row of values after the other. Their number, a power of two, decides whether they fit the L2 cache.
__global__ void global_memory(int repeats, const uint4* data, uint32_t rows, uint32_t* out) {
    const uint32_t first = rows / gridDim.x * blockIdx.x;
    uint32_t sum = 0;
    for (int r = 0; r < repeats; ++r) {
#pragma unroll
        for (int k = 0; k < kLoads; ++k) {
            const uint4 v = load_past_l1(data + ((first + r * kLoads + k) & (rows - 1)) * kThreads + threadIdx.x);
            sum += v.x ^ v.y ^ v.z ^ v.w;
        }
    }
    use(sum, out);
}

struct Ceiling {
    const char* name;
    const char* what;
    double amount;  // what a launch does: instructions, counted for each lane, or bytes
    std::function<void()> launch;
};

// 1e9 per second, while the GPU does nothing else. Its clock falls until it keeps its power limit, so wait for that first.
double measure(const Ceiling& c) {
    f1::gpu::EventTimer timer;
    std::vector<double> ms;
    for (double total = 0.0; total < kSettleMs + kMeasureMs; total += ms.back()) {
        if (total < kSettleMs) {
            ms.clear();
        }
        timer.start();
        c.launch();
        CUDA_CHECK(cudaGetLastError());
        ms.push_back(timer.stop());
    }
    return c.amount / median(ms) / 1e6;
}

int run(const std::string& csv) {
    cudaDeviceProp gpu;
    CUDA_CHECK(cudaGetDeviceProperties(&gpu, 0));
    const int blocks = gpu.multiProcessorCount * (gpu.maxThreadsPerMultiProcessor / kThreads);  // all at the same time
    constexpr uint32_t kInL2 = 1 << 9, kInDram = 1 << 18;  // rows of 4 KB: 2 MB and 1 GB
    DeviceArray<uint4> data(std::size_t{kInDram} * kThreads);
    DeviceArray<uint32_t> out(1);
    const uint4* const d = data.data();
    uint32_t* const o = out.data();
    const double lanes = static_cast<double>(blocks) * kThreads, bytes = lanes * kLoads * sizeof(uint4);
    const std::vector<Ceiling> ceilings = {
        {"instructions", "1e9 instructions per second, counted for each lane", lanes * kInstructions * 4096,
         [=] { instructions<<<blocks, kThreads>>>(4096, 3, o); }},
        {"l2", "GB/s from the L2 cache", bytes * 2048, [=] { global_memory<<<blocks, kThreads>>>(2048, d, kInL2, o); }},
        {"dram", "GB/s from DRAM", bytes * 1024, [=] { global_memory<<<blocks, kThreads>>>(1024, d, kInDram, o); }},
    };

    std::ofstream file;
    if (!csv.empty()) {
        const bool fresh = !std::ifstream(csv).good();
        file.open(csv, std::ios::app);
        if (!file) {
            fail("cannot write " + csv);
        }
        if (fresh) {
            file << "ceiling,billion_per_second\n";
        }
    }
    for (const Ceiling& c : ceilings) {
        char value[32];
        std::snprintf(value, sizeof value, "%.1f", measure(c));
        std::printf("%-12s %8s   %s\n", c.name, value, c.what);
        if (file.is_open()) {
            file << c.name << ',' << value << '\n';
        }
    }
    return EXIT_SUCCESS;
}

}  // namespace

int main(int argc, char** argv) {
    std::string csv;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--csv" && i + 1 < argc) {
            csv = argv[++i];
        } else {
            std::printf("Usage: %s [--csv FILE]\n\nMeasures what this GPU can do at most, in about 9 seconds.\n", argv[0]);
            return arg == "-h" || arg == "--help" ? EXIT_SUCCESS : EXIT_FAILURE;
        }
    }
    try {
        return run(csv);
    } catch (const std::exception& e) {
        fail(e.what());
    }
}
