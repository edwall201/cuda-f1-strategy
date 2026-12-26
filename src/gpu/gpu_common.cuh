// What all GPU engines share: error handling, timing, device memory, the tallies, and splitting a run into launches.
#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "f1/engine.h"
#include "f1/random.h"

#define CUDA_CHECK(call) ::f1::gpu::throw_on_error((call), #call, __func__, __LINE__)

namespace f1 {
namespace gpu {

inline void throw_on_error(cudaError_t error, const char* call, const char* function, int line) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(error) + " in " + call + " (" + function +
                                 ", line " + std::to_string(line) + ")");
    }
}

// To get memory from the driver and to give it back takes longer than a small run. So the arrays share the memory pool of
// the device, which keeps up to 64 MB for the next run. False if this device has none.
inline bool has_pool() {
    static const bool has = [] {
        int device = 0;
        int supported = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device));
        if (supported) {
            cudaMemPool_t pool = nullptr;
            uint64_t kept = 64 << 20;
            CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, device));
            CUDA_CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &kept));
        }
        return supported != 0;
    }();
    return has;
}

// A value in constant memory, used like a pointer. nvcc allows no types with initializers there. CUDA 12 lets them pass, but
// CUDA 13 only the smaller ones.
template <typename T>
struct Constant {
    alignas(T) unsigned char bytes[sizeof(T)];  // from cudaMemcpyToSymbol

    __device__ const T& operator*() const { return *reinterpret_cast<const T*>(bytes); }
    __device__ const T* operator->() const { return reinterpret_cast<const T*>(bytes); }
};

// The race as the kernels get it: the car in focus is one of those that follow their plans to the lap.
inline Race with_focus(const Query& q) {
    Race race = q.race;
    race.firm |= 1u << q.focus;
    return race;
}

// Zeroed device memory, for work on the default stream.
template <typename T>
class DeviceArray {
public:
    explicit DeviceArray(std::size_t count) : count_(count) {
        const std::size_t bytes = count * sizeof(T);
        CUDA_CHECK(has_pool() ? cudaMallocAsync(&data_, bytes, 0) : cudaMalloc(&data_, bytes));
        CUDA_CHECK(cudaMemset(data_, 0, bytes));
    }
    ~DeviceArray() { has_pool() ? cudaFreeAsync(data_, 0) : cudaFree(data_); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    T* data() { return data_; }
    void write(const T* host, std::size_t count) {
        CUDA_CHECK(cudaMemcpy(data_, host, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> read() const {
        std::vector<T> host(count_);
        CUDA_CHECK(cudaMemcpy(host.data(), data_, count_ * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }

private:
    std::size_t count_;
    T* data_ = nullptr;
};

class EventTimer {
public:
    EventTimer() {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }
    ~EventTimer() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }
    EventTimer(const EventTimer&) = delete;
    EventTimer& operator=(const EventTimer&) = delete;

    void start() { CUDA_CHECK(cudaEventRecord(start_)); }

    // Waits for the work since start() and returns the time it took, in ms.
    double stop() {
        CUDA_CHECK(cudaEventRecord(stop_));
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }

private:
    cudaEvent_t start_ = nullptr;
    cudaEvent_t stop_ = nullptr;
};

// The sums of a Tally, for atomicAdd.
struct DeviceTally {
    unsigned long long finish[kMaxCars];
    unsigned long long other_finish[kMaxCars];
    unsigned long long retired;
    unsigned long long wins_gained;
    unsigned long long wins_lost;
    unsigned long long places;  // two's complement
    unsigned long long places_squared;
    unsigned long long checksum;

    Tally host() const {
        Tally t;
        for (int p = 0; p < kMaxCars; ++p) {
            t.finish[p] = static_cast<long long>(finish[p]);
            t.other_finish[p] = static_cast<long long>(other_finish[p]);
        }
        t.retired = static_cast<long long>(retired);
        t.wins_gained = static_cast<long long>(wins_gained);
        t.wins_lost = static_cast<long long>(wins_lost);
        t.places = static_cast<long long>(places);
        t.places_squared = static_cast<long long>(places_squared);
        t.checksum = checksum;
        return t;
    }
};

inline Result to_result(const DeviceArray<DeviceTally>& tallies, double elapsed_ms) {
    Result result;
    for (const DeviceTally& t : tallies.read()) {
        result.plans.push_back(t.host());
    }
    result.elapsed_ms = elapsed_ms;
    return result;
}

// The block size asked for, or the largest one that this kernel can have: threads with many registers may not fit.
template <typename Kernel>
int block_size(Kernel kernel, int threads_per_block) {
    if (threads_per_block < 32 || threads_per_block > 1024 || threads_per_block % 32 != 0) {
        throw std::invalid_argument("threads per block must be a multiple of 32 up to 1024");
    }
    cudaFuncAttributes attributes;
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
    return std::min(threads_per_block, attributes.maxThreadsPerBlock / 32 * 32);
}

// Calls launch(first race, races) for consecutive parts of the run. A launch must stay well below the 2 s after which
// Windows resets a GPU that does not answer; the screen also waits for it.
template <typename Launch>
void in_launches(const Query& q, long long default_races_per_launch, Launch&& launch) {
    const long long part = q.races_per_launch > 0 ? q.races_per_launch : default_races_per_launch;
    for (long long done = 0; done < q.races; done += part) {
        launch(q.first_race + done, static_cast<int>(std::min(part, q.races - done)));
    }
}

}  // namespace gpu
}  // namespace f1
