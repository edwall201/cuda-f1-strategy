// cpu_neon: simd_race.h with 8 lanes, for 64-bit ARM, where every CPU has NEON: Macs with an Apple chip, and Linux.
#include <arm_neon.h>

#include "simd_race.h"

namespace f1 {
namespace simd {
namespace {

// One register.
struct Neon {
    static constexpr int kLanes = 4;
    using I = int32x4_t;
    using M = uint32x4_t;  // all bits of a lane, or none

    static I set1(int a) { return vdupq_n_s32(a); }
    static I lane_numbers() {
        const int32_t numbers[kLanes] = {0, 1, 2, 3};
        return vld1q_s32(numbers);
    }
    static I load(const int32_t* p) { return vld1q_s32(p); }
    static void store(int32_t* p, I a) { vst1q_s32(p, a); }

    static I add(I a, I b) { return vaddq_s32(a, b); }
    static I sub(I a, I b) { return vsubq_s32(a, b); }
    static I min(I a, I b) { return vminq_s32(a, b); }
    static I max(I a, I b) { return vmaxq_s32(a, b); }
    static I mul(I a, I b) { return vmulq_s32(a, b); }
    static I mul16(I a, I b) { return vmulq_s32(a, b); }
    static void mulhilo(I a, uint32_t factor, I& hi, I& lo) {
        const uint32x4_t u = vreinterpretq_u32_s32(a);
        const uint32x4_t first = vreinterpretq_u32_u64(vmull_n_u32(vget_low_u32(u), factor));
        const uint32x4_t second = vreinterpretq_u32_u64(vmull_high_n_u32(u, factor));
        hi = vreinterpretq_s32_u32(vuzp2q_u32(first, second));
        lo = vreinterpretq_s32_u32(vuzp1q_u32(first, second));
    }

    static I and_(I a, I b) { return vandq_s32(a, b); }
    static I or_(I a, I b) { return vorrq_s32(a, b); }
    static I and_or(I a, I b, I c) { return vorrq_s32(vandq_s32(a, b), c); }  // (a & b) | c
    static I xor3(I a, I b, I c) { return veorq_s32(veorq_s32(a, b), c); }
    template <int kBits>
    static I sll(I a) { return vshlq_n_s32(a, kBits); }
    template <int kBits>
    static I srl(I a) { return vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32(a), kBits)); }
    static I srlv(I a, I bits) { return vreinterpretq_s32_u32(vshlq_u32(vreinterpretq_u32_s32(a), vnegq_s32(bits))); }

    static M lt(I a, I b) { return vcltq_s32(a, b); }
    static M lt(M among, I a, I b) { return vandq_u32(among, vcltq_s32(a, b)); }
    static M lt_unsigned(I a, I b) { return vcltq_u32(vreinterpretq_u32_s32(a), vreinterpretq_u32_s32(b)); }
    static M eq(I a, I b) { return vceqq_s32(a, b); }
    static M no_lane() { return vdupq_n_u32(0); }
    static M every_lane() { return vdupq_n_u32(~0u); }
    static M and_m(M a, M b) { return vandq_u32(a, b); }
    static M or_m(M a, M b) { return vorrq_u32(a, b); }
    static M and_not(M a, M b) { return vbicq_u32(b, a); }  // b without a
    static bool any(M a) { return vmaxvq_u32(a) != 0; }
    static I select(M m, I a, I b) { return vbslq_s32(m, a, b); }  // m ? a : b

    // For the 22 cars that there can be: the bytes of entries 0 to 15, then those of 16 to 23.
    static I lookup(const int32_t (&table)[kTable], I index) {
        const uint8_t* const bytes = reinterpret_cast<const uint8_t*>(table);
        const uint8x16_t at = vreinterpretq_u8_s32(vaddq_s32(vmulq_s32(index, set1(0x04040404)), set1(0x03020100)));
        const uint8x16_t first = vqtbl4q_u8(vld1q_u8_x4(bytes), at);
        return vreinterpretq_s32_u8(vqtbx2q_u8(first, vld1q_u8_x2(bytes + 64), vsubq_u8(at, vdupq_n_u8(64))));
    }
    static I gather(const int32_t* p, I index) {
        int32_t at[kLanes];
        store(at, index);
        const int32_t found[kLanes] = {p[at[0]], p[at[1]], p[at[2]], p[at[3]]};
        return load(found);
    }
    static void scatter(int32_t* p, I index, I value, M m) {
        int32_t at[kLanes];
        int32_t what[kLanes];
        uint32_t where[kLanes];
        store(at, index);
        store(what, value);
        vst1q_u32(where, m);
        for (int i = 0; i < kLanes; ++i) {
            if (where[i] != 0) {
                p[at[i]] = what[i];
            }
        }
    }
};

// Two vectors as one. Each car waits for the one ahead of it, so a core that starts four vector instructions per cycle has
// not enough to do with one race at a time: an M1 is 24% faster with 8 plans in two registers than with 4 in one, and a
// Neoverse N2, which starts two, 5%. AVX2 and AVX-512 lose by it on the CPU of docs/optimization_log.md.
template <typename V>
struct Twice {
    static constexpr int kLanes = 2 * V::kLanes;
    struct I {
        typename V::I a, b;
    };
    struct M {
        typename V::M a, b;
    };

    static I set1(int x) { return {V::set1(x), V::set1(x)}; }
    static I lane_numbers() { return {V::lane_numbers(), V::add(V::lane_numbers(), V::set1(V::kLanes))}; }
    static I load(const int32_t* p) { return {V::load(p), V::load(p + V::kLanes)}; }
    static void store(int32_t* p, I x) {
        V::store(p, x.a);
        V::store(p + V::kLanes, x.b);
    }

    static I add(I x, I y) { return {V::add(x.a, y.a), V::add(x.b, y.b)}; }
    static I sub(I x, I y) { return {V::sub(x.a, y.a), V::sub(x.b, y.b)}; }
    static I min(I x, I y) { return {V::min(x.a, y.a), V::min(x.b, y.b)}; }
    static I max(I x, I y) { return {V::max(x.a, y.a), V::max(x.b, y.b)}; }
    static I mul(I x, I y) { return {V::mul(x.a, y.a), V::mul(x.b, y.b)}; }
    static I mul16(I x, I y) { return {V::mul16(x.a, y.a), V::mul16(x.b, y.b)}; }
    static void mulhilo(I x, uint32_t factor, I& hi, I& lo) {
        V::mulhilo(x.a, factor, hi.a, lo.a);
        V::mulhilo(x.b, factor, hi.b, lo.b);
    }

    static I and_(I x, I y) { return {V::and_(x.a, y.a), V::and_(x.b, y.b)}; }
    static I or_(I x, I y) { return {V::or_(x.a, y.a), V::or_(x.b, y.b)}; }
    static I and_or(I x, I y, I z) { return {V::and_or(x.a, y.a, z.a), V::and_or(x.b, y.b, z.b)}; }
    static I xor3(I x, I y, I z) { return {V::xor3(x.a, y.a, z.a), V::xor3(x.b, y.b, z.b)}; }
    template <int kBits>
    static I sll(I x) { return {V::template sll<kBits>(x.a), V::template sll<kBits>(x.b)}; }
    template <int kBits>
    static I srl(I x) { return {V::template srl<kBits>(x.a), V::template srl<kBits>(x.b)}; }
    static I srlv(I x, I bits) { return {V::srlv(x.a, bits.a), V::srlv(x.b, bits.b)}; }

    static M lt(I x, I y) { return {V::lt(x.a, y.a), V::lt(x.b, y.b)}; }
    static M lt(M among, I x, I y) { return {V::lt(among.a, x.a, y.a), V::lt(among.b, x.b, y.b)}; }
    static M lt_unsigned(I x, I y) { return {V::lt_unsigned(x.a, y.a), V::lt_unsigned(x.b, y.b)}; }
    static M eq(I x, I y) { return {V::eq(x.a, y.a), V::eq(x.b, y.b)}; }
    static M no_lane() { return {V::no_lane(), V::no_lane()}; }
    static M every_lane() { return {V::every_lane(), V::every_lane()}; }
    static M and_m(M x, M y) { return {V::and_m(x.a, y.a), V::and_m(x.b, y.b)}; }
    static M or_m(M x, M y) { return {V::or_m(x.a, y.a), V::or_m(x.b, y.b)}; }
    static M and_not(M x, M y) { return {V::and_not(x.a, y.a), V::and_not(x.b, y.b)}; }
    static bool any(M x) { return V::any(V::or_m(x.a, x.b)); }
    static I select(M m, I x, I y) { return {V::select(m.a, x.a, y.a), V::select(m.b, x.b, y.b)}; }

    static I lookup(const int32_t (&table)[kTable], I index) { return {V::lookup(table, index.a), V::lookup(table, index.b)}; }
    static I gather(const int32_t* p, I index) { return {V::gather(p, index.a), V::gather(p, index.b)}; }
    static void scatter(int32_t* p, I index, I value, M m) {
        V::scatter(p, index.a, value.a, m.a);
        V::scatter(p, index.b, value.b, m.b);
    }
};

}  // namespace

const Vectors kNeon = {Twice<Neon>::kLanes, run_races<Twice<Neon>>};

}  // namespace simd
}  // namespace f1
