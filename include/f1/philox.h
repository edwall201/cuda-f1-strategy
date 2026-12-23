// Philox4x32 (Salmon et al., "Parallel Random Numbers: As Easy as 1, 2, 3", SC11), the counter-based generator behind
// every random number of a race. A number depends only on the seed and on where it is used (race, lap, car), so a race
// can be simulated on any thread, in any order, and with a different pit stop but the same luck.
//
// Seven rounds are the fewest that the authors found to pass TestU01's BigCrush.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define F1_HD __host__ __device__ __forceinline__
#elif defined(_MSC_VER)
#define F1_HD __forceinline
#else
#define F1_HD inline __attribute__((always_inline))
#endif

namespace f1 {

constexpr int kPhiloxRounds = 7;

struct Philox {
    uint32_t v[4];
};

F1_HD Philox philox(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t key0, uint32_t key1) {
    for (int round = 0; round < kPhiloxRounds; ++round) {
        const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0;
        const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        const uint32_t next0 = static_cast<uint32_t>(p1 >> 32) ^ c1 ^ key0;
        const uint32_t next2 = static_cast<uint32_t>(p0 >> 32) ^ c3 ^ key1;
        c1 = static_cast<uint32_t>(p1);
        c3 = static_cast<uint32_t>(p0);
        c0 = next0;
        c2 = next2;
        key0 += 0x9E3779B9u;
        key1 += 0xBB67AE85u;
    }
    return {{c0, c1, c2, c3}};
}

}  // namespace f1
