// cpu_avx2: simd_race.h with 8 lanes. Built with AVX2 and called only on a CPU that has it.
#include <immintrin.h>

#include "simd_race.h"

namespace f1 {
namespace simd {
namespace {

struct Avx2 {
    static constexpr int kLanes = 8;
    using I = __m256i;
    using M = __m256i;  // all bits of a lane, or none

    static I set1(int a) { return _mm256_set1_epi32(a); }
    static I lane_numbers() { return _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7); }
    static I load(const int32_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
    static void store(int32_t* p, I a) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a); }

    static I add(I a, I b) { return _mm256_add_epi32(a, b); }
    static I sub(I a, I b) { return _mm256_sub_epi32(a, b); }
    static I min(I a, I b) { return _mm256_min_epi32(a, b); }
    static I max(I a, I b) { return _mm256_max_epi32(a, b); }
    static I mul(I a, I b) { return _mm256_mullo_epi32(a, b); }
    static I mul16(I a, I b) { return _mm256_madd_epi16(a, b); }  // for factors in [0, 32768)
    static void mulhilo(I a, uint32_t factor, I& hi, I& lo) {
        const I m = set1(static_cast<int>(factor));
        const I even = _mm256_mul_epu32(a, m);
        const I odd = _mm256_mul_epu32(_mm256_srli_epi64(a, 32), m);
        hi = _mm256_blend_epi32(_mm256_srli_epi64(even, 32), odd, 0xAA);
        lo = _mm256_blend_epi32(even, _mm256_slli_epi64(odd, 32), 0xAA);
    }

    static I and_(I a, I b) { return _mm256_and_si256(a, b); }
    static I or_(I a, I b) { return _mm256_or_si256(a, b); }
    static I and_or(I a, I b, I c) { return _mm256_or_si256(_mm256_and_si256(a, b), c); }  // (a & b) | c
    static I xor3(I a, I b, I c) { return _mm256_xor_si256(_mm256_xor_si256(a, b), c); }
    template <int kBits>
    static I sll(I a) { return _mm256_slli_epi32(a, kBits); }
    template <int kBits>
    static I srl(I a) { return _mm256_srli_epi32(a, kBits); }
    template <int kBits>
    static I sra(I a) { return _mm256_srai_epi32(a, kBits); }
    static I srlv(I a, I bits) { return _mm256_srlv_epi32(a, bits); }

    static M lt(I a, I b) { return _mm256_cmpgt_epi32(b, a); }
    static M lt(M among, I a, I b) { return _mm256_and_si256(among, lt(a, b)); }
    static M lt_unsigned(I a, I b) {
        const I sign = set1(static_cast<int>(0x80000000u));
        return lt(_mm256_xor_si256(a, sign), _mm256_xor_si256(b, sign));
    }
    static M eq(I a, I b) { return _mm256_cmpeq_epi32(a, b); }
    static M no_lane() { return _mm256_setzero_si256(); }
    static M every_lane() { return set1(-1); }
    static M and_m(M a, M b) { return _mm256_and_si256(a, b); }
    static M or_m(M a, M b) { return _mm256_or_si256(a, b); }
    static M and_not(M a, M b) { return _mm256_andnot_si256(a, b); }  // b without a
    static bool any(M a) { return _mm256_movemask_epi8(a) != 0; }
    static I select(M m, I a, I b) { return _mm256_blendv_epi8(b, a, m); }  // m ? a : b

    // Three shuffles, for the 22 cars that there can be; a gather is slower.
    static I lookup(const int32_t (&table)[kTable], I index) {
        const __m256 first = _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(load(table), index));
        const __m256 second = _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(load(table + 8), index));
        const __m256 third = _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(load(table + 16), index));
        const __m256 bit3 = _mm256_castsi256_ps(sll<28>(index));
        const __m256 bit4 = _mm256_castsi256_ps(sll<27>(index));
        return _mm256_castps_si256(_mm256_blendv_ps(_mm256_blendv_ps(first, second, bit3), third, bit4));
    }
    static I gather(const int32_t* p, I index) { return _mm256_i32gather_epi32(p, index, 4); }
    static void scatter(int32_t* p, I index, I value, M m) {
        alignas(32) int32_t at[kLanes];
        alignas(32) int32_t what[kLanes];
        alignas(32) int32_t where[kLanes];
        store(at, index);
        store(what, value);
        store(where, m);
        for (int i = 0; i < kLanes; ++i) {
            if (where[i] != 0) {
                p[at[i]] = what[i];
            }
        }
    }
};

}  // namespace

void run_avx2(const Job& job, uint64_t first, long long count, Checkpoint* starts, Tally* tallies) {
    run_races<Avx2>(job, first, count, starts, tallies);
}

}  // namespace simd
}  // namespace f1
