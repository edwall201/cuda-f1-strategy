// cpu_wasm: simd_race.h with 4 lanes, for a browser: WebAssembly has vectors of 128 bits.
#include <wasm_simd128.h>

#include "simd_race.h"

namespace f1 {
namespace simd {
namespace {

struct Wasm {
    static constexpr int kLanes = 4;
    using I = v128_t;
    using M = v128_t;  // all bits of a lane, or none

    static I set1(int a) { return wasm_i32x4_splat(a); }
    static I lane_numbers() { return wasm_i32x4_const(0, 1, 2, 3); }
    static I load(const int32_t* p) { return wasm_v128_load(p); }
    static void store(int32_t* p, I a) { wasm_v128_store(p, a); }

    static I add(I a, I b) { return wasm_i32x4_add(a, b); }
    static I sub(I a, I b) { return wasm_i32x4_sub(a, b); }
    static I min(I a, I b) { return wasm_i32x4_min(a, b); }
    static I max(I a, I b) { return wasm_i32x4_max(a, b); }
    static I mul(I a, I b) { return wasm_i32x4_mul(a, b); }
    static I mul16(I a, I b) { return wasm_i32x4_dot_i16x8(a, b); }  // for factors in [0, 32768)
    static void mulhilo(I a, uint32_t factor, I& hi, I& lo) {
        const I m = wasm_u32x4_splat(factor);
        const I first = wasm_u64x2_extmul_low_u32x4(a, m);
        const I second = wasm_u64x2_extmul_high_u32x4(a, m);
        hi = wasm_i32x4_shuffle(first, second, 1, 3, 5, 7);
        lo = wasm_i32x4_shuffle(first, second, 0, 2, 4, 6);
    }

    static I and_(I a, I b) { return wasm_v128_and(a, b); }
    static I or_(I a, I b) { return wasm_v128_or(a, b); }
    static I and_or(I a, I b, I c) { return wasm_v128_or(wasm_v128_and(a, b), c); }  // (a & b) | c
    static I xor3(I a, I b, I c) { return wasm_v128_xor(wasm_v128_xor(a, b), c); }
    template <int kBits>
    static I sll(I a) { return wasm_i32x4_shl(a, kBits); }
    template <int kBits>
    static I srl(I a) { return wasm_u32x4_shr(a, kBits); }
    static I srlv(I a, I bits) {
        return wasm_u32x4_make(wasm_u32x4_extract_lane(a, 0) >> wasm_u32x4_extract_lane(bits, 0),
                               wasm_u32x4_extract_lane(a, 1) >> wasm_u32x4_extract_lane(bits, 1),
                               wasm_u32x4_extract_lane(a, 2) >> wasm_u32x4_extract_lane(bits, 2),
                               wasm_u32x4_extract_lane(a, 3) >> wasm_u32x4_extract_lane(bits, 3));
    }

    static M lt(I a, I b) { return wasm_i32x4_lt(a, b); }
    static M lt(M among, I a, I b) { return wasm_v128_and(among, wasm_i32x4_lt(a, b)); }
    static M lt_unsigned(I a, I b) { return wasm_u32x4_lt(a, b); }
    static M eq(I a, I b) { return wasm_i32x4_eq(a, b); }
    static M no_lane() { return wasm_i32x4_const_splat(0); }
    static M every_lane() { return wasm_i32x4_const_splat(-1); }
    static M and_m(M a, M b) { return wasm_v128_and(a, b); }
    static M or_m(M a, M b) { return wasm_v128_or(a, b); }
    static M and_not(M a, M b) { return wasm_v128_andnot(b, a); }  // b without a
    static bool any(M a) { return wasm_v128_any_true(a); }
    static I select(M m, I a, I b) { return wasm_v128_bitselect(a, b, m); }  // m ? a : b

    static I lookup(const int32_t (&table)[kTable], I index) { return gather(table, index); }
    static I gather(const int32_t* p, I index) {
        return wasm_i32x4_make(p[wasm_i32x4_extract_lane(index, 0)], p[wasm_i32x4_extract_lane(index, 1)],
                               p[wasm_i32x4_extract_lane(index, 2)], p[wasm_i32x4_extract_lane(index, 3)]);
    }
    static void scatter(int32_t* p, I index, I value, M m) {
        if (wasm_i32x4_extract_lane(m, 0) != 0) {
            p[wasm_i32x4_extract_lane(index, 0)] = wasm_i32x4_extract_lane(value, 0);
        }
        if (wasm_i32x4_extract_lane(m, 1) != 0) {
            p[wasm_i32x4_extract_lane(index, 1)] = wasm_i32x4_extract_lane(value, 1);
        }
        if (wasm_i32x4_extract_lane(m, 2) != 0) {
            p[wasm_i32x4_extract_lane(index, 2)] = wasm_i32x4_extract_lane(value, 2);
        }
        if (wasm_i32x4_extract_lane(m, 3) != 0) {
            p[wasm_i32x4_extract_lane(index, 3)] = wasm_i32x4_extract_lane(value, 3);
        }
    }
};

}  // namespace

const Vectors kWasm = {Wasm::kLanes, run_races<Wasm>};

}  // namespace simd
}  // namespace f1
