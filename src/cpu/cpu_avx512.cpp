// cpu_avx512: simd_race.h with 16 lanes. Built with AVX-512 and called only on a CPU that has it.
#include <immintrin.h>

#include "simd_race.h"

namespace f1 {
namespace simd {
namespace {

struct Avx512 {
    static constexpr int kLanes = 16;
    using I = __m512i;
    using M = __mmask16;

    static I set1(int a) { return _mm512_set1_epi32(a); }
    static I lane_numbers() { return _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); }
    static I load(const int32_t* p) { return _mm512_loadu_si512(p); }
    static void store(int32_t* p, I a) { _mm512_storeu_si512(p, a); }

    static I add(I a, I b) { return _mm512_add_epi32(a, b); }
    static I sub(I a, I b) { return _mm512_sub_epi32(a, b); }
    static I min(I a, I b) { return _mm512_min_epi32(a, b); }
    static I max(I a, I b) { return _mm512_max_epi32(a, b); }
    static I mul(I a, I b) { return _mm512_mullo_epi32(a, b); }
    static I mul16(I a, I b) { return _mm512_madd_epi16(a, b); }  // for factors in [0, 32768)
    static void mulhilo(I a, uint32_t factor, I& hi, I& lo) {
        // Shuffles of 32-bit words rather than 64-bit shifts, which would all run on the port of the multiplications.
        const I m = set1(static_cast<int>(factor));
        const I even = _mm512_mul_epu32(a, m);
        const I odd = _mm512_mul_epu32(_mm512_shuffle_epi32(a, _MM_PERM_DDBB), m);
        hi = _mm512_mask_blend_epi32(0xAAAA, _mm512_shuffle_epi32(even, _MM_PERM_DDBB), odd);
        lo = _mm512_mask_blend_epi32(0xAAAA, even, _mm512_shuffle_epi32(odd, _MM_PERM_CCAA));
    }

    static I and_(I a, I b) { return _mm512_and_si512(a, b); }
    static I or_(I a, I b) { return _mm512_or_si512(a, b); }
    static I and_or(I a, I b, I c) { return _mm512_ternarylogic_epi32(a, b, c, 0xEA); }  // (a & b) | c
    static I xor3(I a, I b, I c) { return _mm512_ternarylogic_epi32(a, b, c, 0x96); }
    template <int kBits>
    static I sll(I a) { return _mm512_slli_epi32(a, kBits); }
    template <int kBits>
    static I srl(I a) { return _mm512_srli_epi32(a, kBits); }
    template <int kBits>
    static I sra(I a) { return _mm512_srai_epi32(a, kBits); }
    static I srlv(I a, I bits) { return _mm512_srlv_epi32(a, bits); }

    static M lt(I a, I b) { return _mm512_cmplt_epi32_mask(a, b); }
    static M lt(M among, I a, I b) { return _mm512_mask_cmplt_epi32_mask(among, a, b); }
    static M lt_unsigned(I a, I b) { return _mm512_cmplt_epu32_mask(a, b); }
    static M eq(I a, I b) { return _mm512_cmpeq_epi32_mask(a, b); }
    static M no_lane() { return 0; }
    static M every_lane() { return 0xffff; }
    static M and_m(M a, M b) { return static_cast<M>(a & b); }
    static M or_m(M a, M b) { return static_cast<M>(a | b); }
    static M and_not(M a, M b) { return static_cast<M>(~a & b); }  // b without a
    static bool any(M a) { return a != 0; }
    static I select(M m, I a, I b) { return _mm512_mask_blend_epi32(m, b, a); }  // m ? a : b

    static I lookup(const int32_t (&table)[kTable], I index) {
        return _mm512_permutex2var_epi32(_mm512_load_si512(table), index, _mm512_load_si512(table + 16));
    }
    static I gather(const int32_t* p, I index) { return _mm512_i32gather_epi32(index, p, 4); }
    static void scatter(int32_t* p, I index, I value, M m) { _mm512_mask_i32scatter_epi32(p, m, index, value, 4); }
};

}  // namespace

void run_avx512(const Job& job, uint64_t first, long long count, Checkpoint* starts, Tally* tallies) {
    run_races<Avx512>(job, first, count, starts, tallies);
}

}  // namespace simd
}  // namespace f1
