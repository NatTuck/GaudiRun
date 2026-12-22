// SPDX-License-Identifier: Apache-2.0
// Mistral 5 (NemoChonk-Nano-95B-A7B-Preview) table-free Gaudi2 TPC math helpers.
// Built directly on top of g2m_math_gaudi2.h (0 LOOKUP, 0 CALC_FP_SPECIAL, 0 scalar global writes).
#pragma once

#include "g2m_math_gaudi2.h"

// Alias g2m table-free primitives under m5_ names used by Mistral 5 kernels.
#define m5_r_sum64  g2m_sum64
#define m5_r_max64  g2m_max64
#define m5_r_min64  g2m_min64
#define m5_rsqrt64  g2m_rsqrt
#define ink_srecip  g2m_srecip
#define ink_recip   g2m_recip
#define ink_sigmoid g2m_sigmoid

// Scalar table-free exp(x) for x in [-87, 88] (degree-5 polynomial on f in [-0.5, 0.5]).
static inline float m5_s_exp(float x) {
    float xc = x;
    if (xc < -87.0f) xc = -87.0f;
    if (xc >  88.0f) xc =  88.0f;
    const float t = xc * 1.4426950408889634f;
    const int n = (int)(t >= 0.0f ? (t + 0.5f) : (t - 0.5f));
    const float f = t - (float)n;
    float p = 0.0013333558f;
    p = p * f + 0.0096181291f;
    p = p * f + 0.0555041087f;
    p = p * f + 0.2402265070f;
    p = p * f + 0.6931471806f;
    p = p * f + 1.0f;
    const int bits = (n + 127) << 23;
    return p * as_float(bits);
}

static inline float m5_s_sigmoid(float x) {
    const float ax = (x < 0.0f) ? -x : x;
    const float e = m5_s_exp(-ax);
    const float r = g2m_srecip(1.0f + e);
    return (x < 0.0f) ? (e * r) : r;
}

static inline float m5_s_softplus(float x) {
    const float ax = (x < 0.0f) ? -x : x;
    const float u = m5_s_exp(-ax);
    const float t = u * g2m_srecip(2.0f + u);
    const float t2 = t * t;
    float p = 0.0909090909f;
    p = p * t2 + 0.1111111111f;
    p = p * t2 + 0.1428571429f;
    p = p * t2 + 0.2000000000f;
    p = p * t2 + 0.3333333333f;
    p = p * t2 + 1.0f;
    const float mx = (x > 0.0f) ? x : 0.0f;
    return mx + (2.0f * t) * p;
}

// IEEE RNE float32 -> bfloat16 -> float32 rounding (scalar).
static inline float m5_s_bf16_round(float x) {
    const unsigned int u = (unsigned int)as_int(x);
    const unsigned int r = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    return as_float((int)r);
}

// IEEE RNE float64 vector -> bfloat16 -> float64 rounding.
static inline float64 m5_bf16_round(float64 x) {
    const uint64 u = as_uint64(x);
    const uint64 r = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    return as_float64(r);
}

// Fast linear BF16[0..127] -> float64_pair_t {v1=[0..63], v2=[64..127]} via g2m_eo_to_nat.
static inline float64_pair_t m5_bf16_to_f32_linear(bfloat128 x) {
    const float64_pair_t eo = v_convert_bf16_to_f32_all_b(x);
    return g2m_eo_to_nat(eo.v1, eo.v2);
}

// Fast linear {lo=[0..63], hi=[64..127]} F32 -> BF16[0..127] (reuses g2m_f32_pair_to_bf16_fast).
static inline bfloat128 m5_f32_pair_to_bf16_linear(float64 lo, float64 hi) {
    return g2m_f32_pair_to_bf16_fast(lo, hi);
}

// 4-way interleaved 64-lane butterfly horizontal sum (in-place, zero extra temporaries).
#define M5_SUM64_X4(A, B, C, D, C4, C2, C1) do { \
        (A) += v_f32_mov_dual_group_all_b((A), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
        (B) += v_f32_mov_dual_group_all_b((B), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
        (C) += v_f32_mov_dual_group_all_b((C), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
        (D) += v_f32_mov_dual_group_all_b((D), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
        (A) += v_f32_mov_dual_group_all_b((A), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
        (B) += v_f32_mov_dual_group_all_b((B), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
        (C) += v_f32_mov_dual_group_all_b((C), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
        (D) += v_f32_mov_dual_group_all_b((D), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
        (A) += v_f32_mov_group_b((A), 0xffffffff, 63, 0); \
        (B) += v_f32_mov_group_b((B), 0xffffffff, 63, 0); \
        (C) += v_f32_mov_group_b((C), 0xffffffff, 63, 0); \
        (D) += v_f32_mov_group_b((D), 0xffffffff, 63, 0); \
        (A) += v_f32_shuffle_b((A), (C4), 0, (A)); \
        (B) += v_f32_shuffle_b((B), (C4), 0, (B)); \
        (C) += v_f32_shuffle_b((C), (C4), 0, (C)); \
        (D) += v_f32_shuffle_b((D), (C4), 0, (D)); \
        (A) += v_f32_shuffle_b((A), (C2), 0, (A)); \
        (B) += v_f32_shuffle_b((B), (C2), 0, (B)); \
        (C) += v_f32_shuffle_b((C), (C2), 0, (C)); \
        (D) += v_f32_shuffle_b((D), (C2), 0, (D)); \
        (A) += v_f32_shuffle_b((A), (C1), 0, (A)); \
        (B) += v_f32_shuffle_b((B), (C1), 0, (B)); \
        (C) += v_f32_shuffle_b((C), (C1), 0, (C)); \
        (D) += v_f32_shuffle_b((D), (C1), 0, (D)); \
    } while (0)

// Vector table-free SiLU: x * sigmoid(x).
static inline float64 m5_silu(float64 x) {
    return x * g2m_sigmoid(x);
}

// Vector table-free tanh(z) = (1 - e^-2|z|) / (1 + e^-2|z|) * sign(z), overflow-free.
static inline float64 m5_tanh(float64 z) {
    const float64 e = g2m_exp(-2.0f * v_f32_abs_b(z));
    const float64 a = (1.0f - e) * g2m_recip(1.0f + e);
    return v_f32_sel_less_f32_b(z, 0.0f, -a, a);
}

// Clamped squared-ReLU: relu(bf16(scale * tanh(x / scale)))^2 (exact match to Golden Oracle).
static inline float64 m5_clamped_relu2(float64 x, float scale, float inv_scale) {
    const float64 z = v_f32_max_b(x, 0.0f) * inv_scale;
    const float64 c = m5_bf16_round(scale * m5_tanh(z));
    return c * c;
}

// 2-way lockstep interleaved Clamped Squared-ReLU (for z >= 0: tanh(z) = (1 - e^-2z) / (1 + e^-2z)).
#define M5_CLAMPED_RELU2_X2(X0, X1, SCALE, INV_SCALE, O0, O1) do { \
        const float64 _z0 = v_f32_max_b((X0), 0.0f) * (INV_SCALE); \
        const float64 _z1 = v_f32_max_b((X1), 0.0f) * (INV_SCALE); \
        const float64 _xc0 = v_f32_min_b(v_f32_max_b(-2.0f * _z0, -87.0f), 0.0f); \
        const float64 _xc1 = v_f32_min_b(v_f32_max_b(-2.0f * _z1, -87.0f), 0.0f); \
        const float64 _t0 = _xc0 * 1.4426950408889634f, _t1 = _xc1 * 1.4426950408889634f; \
        const int64 _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE); \
        const int64 _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE); \
        const float64 _f0 = _t0 - v_convert_i32_to_f32_b(_n0, 0); \
        const float64 _f1 = _t1 - v_convert_i32_to_f32_b(_n1, 0); \
        float64 _p0 = 0.0013333558f, _p1 = 0.0013333558f; \
        _p0 = v_f32_mac_b(_p0, _f0, 0.0096181291f); _p1 = v_f32_mac_b(_p1, _f1, 0.0096181291f); \
        _p0 = v_f32_mac_b(_p0, _f0, 0.0555041087f); _p1 = v_f32_mac_b(_p1, _f1, 0.0555041087f); \
        _p0 = v_f32_mac_b(_p0, _f0, 0.2402265070f); _p1 = v_f32_mac_b(_p1, _f1, 0.2402265070f); \
        _p0 = v_f32_mac_b(_p0, _f0, 0.6931471806f); _p1 = v_f32_mac_b(_p1, _f1, 0.6931471806f); \
        _p0 = v_f32_mac_b(_p0, _f0, 1.0f);          _p1 = v_f32_mac_b(_p1, _f1, 1.0f); \
        const float64 _e0 = _p0 * as_float64((_n0 + 127) << 23); \
        const float64 _e1 = _p1 * as_float64((_n1 + 127) << 23); \
        const float64 _d0 = 1.0f + _e0, _d1 = 1.0f + _e1; \
        float64 _r0 = as_float64((int64)0x7ef311c3 - as_int64(_d0)); \
        float64 _r1 = as_float64((int64)0x7ef311c3 - as_int64(_d1)); \
        _r0 = _r0 * (2.0f - _d0 * _r0); _r1 = _r1 * (2.0f - _d1 * _r1); \
        _r0 = _r0 * (2.0f - _d0 * _r0); _r1 = _r1 * (2.0f - _d1 * _r1); \
        _r0 = v_f32_mac_b(_r0, v_f32_mac_b(-_d0, _r0, 1.0f), _r0); \
        _r1 = v_f32_mac_b(_r1, v_f32_mac_b(-_d1, _r1, 1.0f), _r1); \
        _r0 = v_f32_mac_b(_r0, v_f32_mac_b(-_d0, _r0, 1.0f), _r0); \
        _r1 = v_f32_mac_b(_r1, v_f32_mac_b(-_d1, _r1, 1.0f), _r1); \
        const float64 _a0 = (1.0f - _e0) * _r0; \
        const float64 _a1 = (1.0f - _e1) * _r1; \
        const float64 _c0 = m5_bf16_round((SCALE) * _a0); \
        const float64 _c1 = m5_bf16_round((SCALE) * _a1); \
        (O0) = _c0 * _c0; \
        (O1) = _c1 * _c1; \
    } while (0)

// ---------------------------------------------------------------------------
// Self-contained pure-VPU 64-lane stream compaction helpers (0 tables, 0 LOOKUP,
// 0 scalar global writes, 0 VLM). Modeled on dsv41_indexer_topk_gaudi2.c:43-200.
// ---------------------------------------------------------------------------

// Branchless popcount of a 32-bit unsigned bitmask (0 tables, 0 LOOKUP).
static inline int m5_popcnt32(unsigned int x) {
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    x = (x + (x >> 4)) & 0x0f0f0f0fu;
    x = x + (x >> 8);
    x = x + (x >> 16);
    return (int)(x & 0x3fu);
}

// Rotate the 8-lane shuffle index within each 16-lane group by `add8` (bit 7 = write enable).
static inline uchar256 m5_shuf8_rot(uint64 l16_u, unsigned int add8) {
    const uint64 l8 = l16_u & 7u;
    const uint64 g1_bit = (l16_u & 8u) << 2;
    const uint64 u = (((l8 + add8) & 7u) | g1_bit | 0x80u) * 0x01010101u;
    return *((const uchar256*)&u);
}

static inline int64 m5_pull_plus_16_raw(int64 x) {
    return v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

static inline int64 m5_pull_minus_16_raw(int64 x) {
    return v_i32_mov_dual_group_all_b(x, 0xffffffff, 0, 0, 1, 2, MkWrA(3, 3, 3, 3), 0);
}

static inline int64 m5_pull_plus_8_raw(int64 x, int64 l16_i, int swap_g) {
    const int64 sw = v_i32_mov_group_b(x, 0xffffffff, swap_g, x);
    const int64 sw_n = v_i32_mov_dual_group_all_b(sw, 0xffffffff, 1, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
    return v_i32_sel_less_i32_b(l16_i, 8, sw, sw_n);
}

static inline int64 m5_pull_minus_8_raw(int64 x, int64 l16_i, int swap_g) {
    const int64 sw = v_i32_mov_group_b(x, 0xffffffff, swap_g, x);
    const int64 sw_p = v_i32_mov_dual_group_all_b(sw, 0xffffffff, 0, 0, 1, 2, MkWrA(3, 3, 3, 3), 0);
    return v_i32_sel_geq_i32_b(l16_i, 8, sw, sw_p);
}

static inline int64 m5_pull_plus_small_raw(int64 x, uchar256 sh_p, int64 l16_i, int64 l8_i, int swap_g, int lim8) {
    const int64 x8 = m5_pull_plus_8_raw(x, l16_i, swap_g);
    const int64 a = v_i32_shuffle_b(x, sh_p, 0, x);
    const int64 b = v_i32_shuffle_b(x8, sh_p, 0, x8);
    return v_i32_sel_less_i32_b(l8_i, lim8, a, b);
}

static inline int64 m5_pull_minus_small_raw(int64 x, uchar256 sh_m, int64 l16_i, int64 l8_i, int swap_g, int d) {
    const int64 x8 = m5_pull_minus_8_raw(x, l16_i, swap_g);
    const int64 a = v_i32_shuffle_b(x, sh_m, 0, x);
    const int64 b = v_i32_shuffle_b(x8, sh_m, 0, x8);
    return v_i32_sel_geq_i32_b(l8_i, d, a, b);
}

// Exact ascending tie selection on 64-bit (GT0, GT1, EQ0, EQ1) masks.
// Consumes up to TIES eq-bits in ascending lane order, decrementing TIES in place.
#define M5_SELECT_TIES_MASK64(GT0, GT1, EQ0, EQ1, TIES, M0, M1) do { \
        unsigned int te0_ = 0u, te1_ = 0u; \
        if ((TIES) > 0 && (((EQ0) | (EQ1)) != 0u)) { \
            if ((EQ0) != 0u) { \
                const int c0_ = m5_popcnt32((EQ0)); \
                if ((TIES) >= c0_) { te0_ = (EQ0); (TIES) -= c0_; } \
                else { \
                    unsigned int e_ = (EQ0); \
                    while ((TIES) > 0 && e_ != 0u) { \
                        const unsigned int b_ = e_ & (0u - e_); \
                        te0_ |= b_; e_ ^= b_; --(TIES); \
                    } \
                } \
            } \
            if ((TIES) > 0 && (EQ1) != 0u) { \
                const int c1_ = m5_popcnt32((EQ1)); \
                if ((TIES) >= c1_) { te1_ = (EQ1); (TIES) -= c1_; } \
                else { \
                    unsigned int e_ = (EQ1); \
                    while ((TIES) > 0 && e_ != 0u) { \
                        const unsigned int b_ = e_ & (0u - e_); \
                        te1_ |= b_; e_ ^= b_; --(TIES); \
                    } \
                } \
            } \
        } \
        (M0) = (GT0) | te0_; \
        (M1) = (GT1) | te1_; \
    } while (0)

// 64-lane pure-VPU stream compaction of int64 I_IO into lanes 0..cnt-1 (ascending lane order).
// Requires in-scope: lane_id, l16_u, l16_i, l8_i, bit32_u, swap_g.
// Fast-path bypass when all 64 lanes are active (M0 == M1 == 0xffffffff).
#define M5_COMPACT64_I32(M0, M1, I_IO) do { \
        if (!(((M0) == 0xffffffffu) && ((M1) == 0xffffffffu))) { \
            const uint64 wm_ = v_u32_sel_less_i32_b(lane_id, 32, (uint64)(M0), (uint64)(M1)); \
            const bool64 act_ = v_u32_cmp_neq_b(wm_ & bit32_u, 0u); \
            int64 pz_ = v_i32_mov_vb((int64)0, 0, (int64)1, act_, 0); \
            pz_ += v_i32_sel_geq_i32_b(lane_id, 1,  m5_pull_minus_small_raw(pz_, m5_shuf8_rot(l16_u, 7u), l16_i, l8_i, swap_g, 1), 0); \
            pz_ += v_i32_sel_geq_i32_b(lane_id, 2,  m5_pull_minus_small_raw(pz_, m5_shuf8_rot(l16_u, 6u), l16_i, l8_i, swap_g, 2), 0); \
            pz_ += v_i32_sel_geq_i32_b(lane_id, 4,  m5_pull_minus_small_raw(pz_, m5_shuf8_rot(l16_u, 4u), l16_i, l8_i, swap_g, 4), 0); \
            pz_ += v_i32_sel_geq_i32_b(lane_id, 8,  m5_pull_minus_8_raw(pz_, l16_i, swap_g), 0); \
            pz_ += v_i32_sel_geq_i32_b(lane_id, 16, m5_pull_minus_16_raw(pz_), 0); \
            pz_ += v_i32_sel_geq_i32_b(lane_id, 32, v_i32_mov_dual_group_all_b(pz_, 0xffffffff, 0, 0, 0, 1, MkWrA(3, 3, 3, 3), 0), 0); \
            int64 sh_ = v_i32_mov_vb(pz_, 0, (int64)0, act_, 0); \
            { \
                const uchar256 sp_ = m5_shuf8_rot(l16_u, 1u); \
                const int64 sr_ = v_i32_sel_less_i32_b(lane_id, 63, m5_pull_plus_small_raw(sh_, sp_, l16_i, l8_i, swap_g, 7), 0); \
                const bool64 mv_ = v_i32_cmp_neq_b(sr_ & 1, 0); \
                sh_ = v_i32_mov_vb(sr_, 0, v_i32_sel_eq_i32_b(sh_ & 1, 0, sh_, 0), mv_, 0); \
                (I_IO) = v_i32_mov_vb(m5_pull_plus_small_raw((I_IO), sp_, l16_i, l8_i, swap_g, 7), 0, (I_IO), mv_, 0); \
            } \
            { \
                const uchar256 sp_ = m5_shuf8_rot(l16_u, 2u); \
                const int64 sr_ = v_i32_sel_less_i32_b(lane_id, 62, m5_pull_plus_small_raw(sh_, sp_, l16_i, l8_i, swap_g, 6), 0); \
                const bool64 mv_ = v_i32_cmp_neq_b(sr_ & 2, 0); \
                sh_ = v_i32_mov_vb(sr_, 0, v_i32_sel_eq_i32_b(sh_ & 2, 0, sh_, 0), mv_, 0); \
                (I_IO) = v_i32_mov_vb(m5_pull_plus_small_raw((I_IO), sp_, l16_i, l8_i, swap_g, 6), 0, (I_IO), mv_, 0); \
            } \
            { \
                const uchar256 sp_ = m5_shuf8_rot(l16_u, 4u); \
                const int64 sr_ = v_i32_sel_less_i32_b(lane_id, 60, m5_pull_plus_small_raw(sh_, sp_, l16_i, l8_i, swap_g, 4), 0); \
                const bool64 mv_ = v_i32_cmp_neq_b(sr_ & 4, 0); \
                sh_ = v_i32_mov_vb(sr_, 0, v_i32_sel_eq_i32_b(sh_ & 4, 0, sh_, 0), mv_, 0); \
                (I_IO) = v_i32_mov_vb(m5_pull_plus_small_raw((I_IO), sp_, l16_i, l8_i, swap_g, 4), 0, (I_IO), mv_, 0); \
            } \
            { \
                const int64 sr_ = v_i32_sel_less_i32_b(lane_id, 56, m5_pull_plus_8_raw(sh_, l16_i, swap_g), 0); \
                const bool64 mv_ = v_i32_cmp_neq_b(sr_ & 8, 0); \
                sh_ = v_i32_mov_vb(sr_, 0, v_i32_sel_eq_i32_b(sh_ & 8, 0, sh_, 0), mv_, 0); \
                (I_IO) = v_i32_mov_vb(m5_pull_plus_8_raw((I_IO), l16_i, swap_g), 0, (I_IO), mv_, 0); \
            } \
            { \
                const int64 sr_ = v_i32_sel_less_i32_b(lane_id, 48, m5_pull_plus_16_raw(sh_), 0); \
                const bool64 mv_ = v_i32_cmp_neq_b(sr_ & 16, 0); \
                sh_ = v_i32_mov_vb(sr_, 0, v_i32_sel_eq_i32_b(sh_ & 16, 0, sh_, 0), mv_, 0); \
                (I_IO) = v_i32_mov_vb(m5_pull_plus_16_raw((I_IO)), 0, (I_IO), mv_, 0); \
            } \
            { \
                const int64 sr_ = v_i32_sel_less_i32_b(lane_id, 32, v_i32_mov_dual_group_all_b(sh_, 0xffffffff, 2, 3, 2, 3, MkWrA(3, 3, 3, 3), 0), 0); \
                const bool64 mv_ = v_i32_cmp_neq_b(sr_ & 32, 0); \
                (I_IO) = v_i32_mov_vb(v_i32_mov_dual_group_all_b((I_IO), 0xffffffff, 2, 3, 2, 3, MkWrA(3, 3, 3, 3), 0), 0, (I_IO), mv_, 0); \
            } \
        } \
    } while (0)

// Pack lanes 0..3 of gw into lanes 0..3 and lanes 0..3 of ew into lanes 4..7 of one uint64.
// sh_m4 = ((l8 & 3) | g1_bit | 0x80) * 0x01010101 (replicates ew[0..3] into lanes 4..7).
static inline uint64 m5_pack_bm8_u32(uint64 gw, uint64 ew, int64 ilanes, uchar256 sh_m4) {
    const uint64 ew_hi = v_u32_shuffle_b(ew, sh_m4, 0, ew);
    return v_u32_sel_less_i32_b(ilanes, 4, gw, ew_hi);
}
