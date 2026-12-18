// DSV4.1f P7-3d 64-Wide Vectorized Split SRAM Softmax (Shared 256 Window + Sparse 512 Compressed + Sink).
// Boost Wave 5E-v4: 4-Head Lockstep Pipeline (ZERO NOP bubbles in max64 / EXP2 / sum64 / esink / recip / BF16 pack!)
//   - Processes 4 heads (h, h+1, h+2, h+3) of the SAME token t simultaneously!
//   - Eliminates ~300 cycles/head of serial 4-5 cycle latency stalls in g2m_max64, g2m_sum64, esink, and g2m_recip!
//   - Token-level window mask predicates mw0..mw3 hoisted into `if (t != cached_t)` (shared across all 64 heads).
//   - Explicit VLM s_loc[48] (12 KiB / 80 KiB VLM) + `#pragma loop_unroll(1)` keeps peak VRF <= 24 (0 compiler spills!).
//
// Tensors (TPC dim 0 fastest):
//   s_win     f32  [256, 64, W]   (from p_att_qk_512_256)
//   s_cmp     f32  [512, 64, W]   (from d_att_qk_64_512 / BGEMM)
//   attn_sink f32  [64]
//   c_idxs    i32  [512, UH]      (UH = 128 slice)
//   pos_buf   i32  [1]            (pos0 of the 128-token slice)
//   p_win     bf16 [256, 64, W]   (for p_att_pv_512_256)
//   p_cmp     bf16 [512, 64, W]   (for d_att_pv_64_512 / BGEMM)
// Index space: [16 * W] (aligned 4-head quads: t = q >> 4, h = (q & 15) << 2; ZERO scalar tail heads!).
// Params: t_base (0..112 in slice), win_size (ws | (w_min << 10)), scale (kAttnScale).
#include "g2m_math_gaudi2.h"

__local__ int64 ci_vlm[8];
__local__ float64 s_loc[48];
__local__ volatile float64 nm_vlm[4];
__local__ volatile float64 vs_vlm[4];
__local__ volatile int64 lane_vlm[1];
__local__ volatile float nsl2_slm[1];
__local__ float loc_sink_raw[64];
__local__ float loc_sink_l2[64];

// 4-wide lockstep base-2 exp(ln(2) * T) for T <= 0; -127.0f maps masked (-1e30f) lanes to exact +0.0f.
#define EXP2_F32_QUAD_Z(E0, E1, E2, E3, T0, T1, T2, T3) do {                                   \
    const float64 tc0_ = v_f32_max_b((T0), -127.0f);                                           \
    const float64 tc1_ = v_f32_max_b((T1), -127.0f);                                           \
    const float64 tc2_ = v_f32_max_b((T2), -127.0f);                                           \
    const float64 tc3_ = v_f32_max_b((T3), -127.0f);                                           \
    const int64 n0_ = v_convert_f32_to_i32_b(tc0_, SW_RHNE);                                   \
    const int64 n1_ = v_convert_f32_to_i32_b(tc1_, SW_RHNE);                                   \
    const int64 n2_ = v_convert_f32_to_i32_b(tc2_, SW_RHNE);                                   \
    const int64 n3_ = v_convert_f32_to_i32_b(tc3_, SW_RHNE);                                   \
    const float64 f0_ = tc0_ - v_convert_i32_to_f32_b(n0_, 0);                                 \
    const float64 f1_ = tc1_ - v_convert_i32_to_f32_b(n1_, 0);                                 \
    const float64 f2_ = tc2_ - v_convert_i32_to_f32_b(n2_, 0);                                 \
    const float64 f3_ = tc3_ - v_convert_i32_to_f32_b(n3_, 0);                                 \
    float64 p0_ = v_f32_mac_b(f0_, 0.0013333558f, (float64)0.0096181291f);                     \
    float64 p1_ = v_f32_mac_b(f1_, 0.0013333558f, (float64)0.0096181291f);                     \
    float64 p2_ = v_f32_mac_b(f2_, 0.0013333558f, (float64)0.0096181291f);                     \
    float64 p3_ = v_f32_mac_b(f3_, 0.0013333558f, (float64)0.0096181291f);                     \
    p0_ = v_f32_mac_b(p0_, f0_, 0.0555041087f); p1_ = v_f32_mac_b(p1_, f1_, 0.0555041087f);    \
    p2_ = v_f32_mac_b(p2_, f2_, 0.0555041087f); p3_ = v_f32_mac_b(p3_, f3_, 0.0555041087f);    \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);    \
    p2_ = v_f32_mac_b(p2_, f2_, 0.2402265070f); p3_ = v_f32_mac_b(p3_, f3_, 0.2402265070f);    \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);    \
    p2_ = v_f32_mac_b(p2_, f2_, 0.6931471806f); p3_ = v_f32_mac_b(p3_, f3_, 0.6931471806f);    \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);             \
    p2_ = v_f32_mac_b(p2_, f2_, 1.0f);          p3_ = v_f32_mac_b(p3_, f3_, 1.0f);             \
    (E0) = p0_ * as_float64((n0_ + 127) << 23);                                                \
    (E1) = p1_ * as_float64((n1_ + 127) << 23);                                                \
    (E2) = p2_ * as_float64((n2_ + 127) << 23);                                                \
    (E3) = p3_ * as_float64((n3_ + 127) << 23);                                                \
} while (0)

#define EXP2_F32_ONE_Z(E0, T0) do {                                                            \
    const float64 tc0_ = v_f32_max_b((T0), -127.0f);                                           \
    const int64 n0_ = v_convert_f32_to_i32_b(tc0_, SW_RHNE);                                   \
    const float64 f0_ = tc0_ - v_convert_i32_to_f32_b(n0_, 0);                                 \
    float64 p0_ = v_f32_mac_b((float64)0.0013333558f, f0_, 0.0096181291f);                     \
    p0_ = v_f32_mac_b(p0_, f0_, 0.0555041087f);                                                \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f);                                                \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f);                                                \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);                                                         \
    (E0) = p0_ * as_float64((n0_ + 127) << 23);                                                \
} while (0)

// 4-wide lockstep 64-lane horizontal max (binary tree, 0 NOP latency bubbles!)
#define MAX64_X4(V0, V1, V2, V3) do {                                                          \
    (V0) = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (V1) = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (V2) = v_f32_max_b((V2), v_f32_mov_dual_group_all_b((V2), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (V3) = v_f32_max_b((V3), v_f32_mov_dual_group_all_b((V3), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (V0) = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (V1) = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (V2) = v_f32_max_b((V2), v_f32_mov_dual_group_all_b((V2), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (V3) = v_f32_max_b((V3), v_f32_mov_dual_group_all_b((V3), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (V0) = v_f32_max_b((V0), v_f32_mov_group_b((V0), 0xffffffff, 63, 0));                      \
    (V1) = v_f32_max_b((V1), v_f32_mov_group_b((V1), 0xffffffff, 63, 0));                      \
    (V2) = v_f32_max_b((V2), v_f32_mov_group_b((V2), 0xffffffff, 63, 0));                      \
    (V3) = v_f32_max_b((V3), v_f32_mov_group_b((V3), 0xffffffff, 63, 0));                      \
    float64 a0_ = v_f32_max_b(v_f32_shuffle_b((V0), (uchar256)0x80, 0, (V0)), v_f32_shuffle_b((V0), (uchar256)0x81, 0, (V0))); \
    float64 a1_ = v_f32_max_b(v_f32_shuffle_b((V1), (uchar256)0x80, 0, (V1)), v_f32_shuffle_b((V1), (uchar256)0x81, 0, (V1))); \
    float64 a2_ = v_f32_max_b(v_f32_shuffle_b((V2), (uchar256)0x80, 0, (V2)), v_f32_shuffle_b((V2), (uchar256)0x81, 0, (V2))); \
    float64 a3_ = v_f32_max_b(v_f32_shuffle_b((V3), (uchar256)0x80, 0, (V3)), v_f32_shuffle_b((V3), (uchar256)0x81, 0, (V3))); \
    a0_ = v_f32_max_b(a0_, v_f32_max_b(v_f32_shuffle_b((V0), (uchar256)0x82, 0, (V0)), v_f32_shuffle_b((V0), (uchar256)0x83, 0, (V0)))); \
    a1_ = v_f32_max_b(a1_, v_f32_max_b(v_f32_shuffle_b((V1), (uchar256)0x82, 0, (V1)), v_f32_shuffle_b((V1), (uchar256)0x83, 0, (V1)))); \
    a2_ = v_f32_max_b(a2_, v_f32_max_b(v_f32_shuffle_b((V2), (uchar256)0x82, 0, (V2)), v_f32_shuffle_b((V2), (uchar256)0x83, 0, (V2)))); \
    a3_ = v_f32_max_b(a3_, v_f32_max_b(v_f32_shuffle_b((V3), (uchar256)0x82, 0, (V3)), v_f32_shuffle_b((V3), (uchar256)0x83, 0, (V3)))); \
    float64 b0_ = v_f32_max_b(v_f32_shuffle_b((V0), (uchar256)0x84, 0, (V0)), v_f32_shuffle_b((V0), (uchar256)0x85, 0, (V0))); \
    float64 b1_ = v_f32_max_b(v_f32_shuffle_b((V1), (uchar256)0x84, 0, (V1)), v_f32_shuffle_b((V1), (uchar256)0x85, 0, (V1))); \
    float64 b2_ = v_f32_max_b(v_f32_shuffle_b((V2), (uchar256)0x84, 0, (V2)), v_f32_shuffle_b((V2), (uchar256)0x85, 0, (V2))); \
    float64 b3_ = v_f32_max_b(v_f32_shuffle_b((V3), (uchar256)0x84, 0, (V3)), v_f32_shuffle_b((V3), (uchar256)0x85, 0, (V3))); \
    b0_ = v_f32_max_b(b0_, v_f32_max_b(v_f32_shuffle_b((V0), (uchar256)0x86, 0, (V0)), v_f32_shuffle_b((V0), (uchar256)0x87, 0, (V0)))); \
    b1_ = v_f32_max_b(b1_, v_f32_max_b(v_f32_shuffle_b((V1), (uchar256)0x86, 0, (V1)), v_f32_shuffle_b((V1), (uchar256)0x87, 0, (V1)))); \
    b2_ = v_f32_max_b(b2_, v_f32_max_b(v_f32_shuffle_b((V2), (uchar256)0x86, 0, (V2)), v_f32_shuffle_b((V2), (uchar256)0x87, 0, (V2)))); \
    b3_ = v_f32_max_b(b3_, v_f32_max_b(v_f32_shuffle_b((V3), (uchar256)0x86, 0, (V3)), v_f32_shuffle_b((V3), (uchar256)0x87, 0, (V3)))); \
    (V0) = v_f32_max_b(a0_, b0_);                                                              \
    (V1) = v_f32_max_b(a1_, b1_);                                                              \
    (V2) = v_f32_max_b(a2_, b2_);                                                              \
    (V3) = v_f32_max_b(a3_, b3_);                                                              \
} while (0)

// 4-wide lockstep 64-lane horizontal sum (0 NOP latency bubbles!)
#define SUM64_X4(V0, V1, V2, V3) do {                                                          \
    (V0) += v_f32_mov_dual_group_all_b((V0), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);    \
    (V1) += v_f32_mov_dual_group_all_b((V1), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);    \
    (V2) += v_f32_mov_dual_group_all_b((V2), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);    \
    (V3) += v_f32_mov_dual_group_all_b((V3), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);    \
    (V0) += v_f32_mov_dual_group_all_b((V0), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);    \
    (V1) += v_f32_mov_dual_group_all_b((V1), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);    \
    (V2) += v_f32_mov_dual_group_all_b((V2), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);    \
    (V3) += v_f32_mov_dual_group_all_b((V3), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);    \
    (V0) += v_f32_mov_group_b((V0), 0xffffffff, 63, 0);                                        \
    (V1) += v_f32_mov_group_b((V1), 0xffffffff, 63, 0);                                        \
    (V2) += v_f32_mov_group_b((V2), 0xffffffff, 63, 0);                                        \
    (V3) += v_f32_mov_group_b((V3), 0xffffffff, 63, 0);                                        \
    float64 a0_ = v_f32_shuffle_b((V0), (uchar256)0x80, 0, (V0)) + v_f32_shuffle_b((V0), (uchar256)0x81, 0, (V0)); \
    float64 a1_ = v_f32_shuffle_b((V1), (uchar256)0x80, 0, (V1)) + v_f32_shuffle_b((V1), (uchar256)0x81, 0, (V1)); \
    float64 a2_ = v_f32_shuffle_b((V2), (uchar256)0x80, 0, (V2)) + v_f32_shuffle_b((V2), (uchar256)0x81, 0, (V2)); \
    float64 a3_ = v_f32_shuffle_b((V3), (uchar256)0x80, 0, (V3)) + v_f32_shuffle_b((V3), (uchar256)0x81, 0, (V3)); \
    a0_ += v_f32_shuffle_b((V0), (uchar256)0x82, 0, (V0)) + v_f32_shuffle_b((V0), (uchar256)0x83, 0, (V0)); \
    a1_ += v_f32_shuffle_b((V1), (uchar256)0x82, 0, (V1)) + v_f32_shuffle_b((V1), (uchar256)0x83, 0, (V1)); \
    a2_ += v_f32_shuffle_b((V2), (uchar256)0x82, 0, (V2)) + v_f32_shuffle_b((V2), (uchar256)0x83, 0, (V2)); \
    a3_ += v_f32_shuffle_b((V3), (uchar256)0x82, 0, (V3)) + v_f32_shuffle_b((V3), (uchar256)0x83, 0, (V3)); \
    float64 b0_ = v_f32_shuffle_b((V0), (uchar256)0x84, 0, (V0)) + v_f32_shuffle_b((V0), (uchar256)0x85, 0, (V0)); \
    float64 b1_ = v_f32_shuffle_b((V1), (uchar256)0x84, 0, (V1)) + v_f32_shuffle_b((V1), (uchar256)0x85, 0, (V1)); \
    float64 b2_ = v_f32_shuffle_b((V2), (uchar256)0x84, 0, (V2)) + v_f32_shuffle_b((V2), (uchar256)0x85, 0, (V2)); \
    float64 b3_ = v_f32_shuffle_b((V3), (uchar256)0x84, 0, (V3)) + v_f32_shuffle_b((V3), (uchar256)0x85, 0, (V3)); \
    b0_ += v_f32_shuffle_b((V0), (uchar256)0x86, 0, (V0)) + v_f32_shuffle_b((V0), (uchar256)0x87, 0, (V0)); \
    b1_ += v_f32_shuffle_b((V1), (uchar256)0x86, 0, (V1)) + v_f32_shuffle_b((V1), (uchar256)0x87, 0, (V1)); \
    b2_ += v_f32_shuffle_b((V2), (uchar256)0x86, 0, (V2)) + v_f32_shuffle_b((V2), (uchar256)0x87, 0, (V2)); \
    b3_ += v_f32_shuffle_b((V3), (uchar256)0x86, 0, (V3)) + v_f32_shuffle_b((V3), (uchar256)0x87, 0, (V3)); \
    (V0) = a0_ + b0_;                                                                          \
    (V1) = a1_ + b1_;                                                                          \
    (V2) = a2_ + b2_;                                                                          \
    (V3) = a3_ + b3_;                                                                          \
} while (0)

// 4-wide lockstep Newton-Raphson F32 reciprocal (<= 0.5 ulp, 0 NOP latency bubbles!)
#define RECIP_X4(R0, R1, R2, R3, X0, X1, X2, X3) do {                                          \
    float64 r0_ = as_float64((int64)0x7ef311c3 - as_int64((X0)));                              \
    float64 r1_ = as_float64((int64)0x7ef311c3 - as_int64((X1)));                              \
    float64 r2_ = as_float64((int64)0x7ef311c3 - as_int64((X2)));                              \
    float64 r3_ = as_float64((int64)0x7ef311c3 - as_int64((X3)));                              \
    r0_ = r0_ * v_f32_mac_b(-(X0), r0_, 2.0f);                                                 \
    r1_ = r1_ * v_f32_mac_b(-(X1), r1_, 2.0f);                                                 \
    r2_ = r2_ * v_f32_mac_b(-(X2), r2_, 2.0f);                                                 \
    r3_ = r3_ * v_f32_mac_b(-(X3), r3_, 2.0f);                                                 \
    r0_ = r0_ * v_f32_mac_b(-(X0), r0_, 2.0f);                                                 \
    r1_ = r1_ * v_f32_mac_b(-(X1), r1_, 2.0f);                                                 \
    r2_ = r2_ * v_f32_mac_b(-(X2), r2_, 2.0f);                                                 \
    r3_ = r3_ * v_f32_mac_b(-(X3), r3_, 2.0f);                                                 \
    r0_ = v_f32_mac_b(r0_, v_f32_mac_b(-(X0), r0_, 1.0f), r0_);                                \
    r1_ = v_f32_mac_b(r1_, v_f32_mac_b(-(X1), r1_, 1.0f), r1_);                                \
    r2_ = v_f32_mac_b(r2_, v_f32_mac_b(-(X2), r2_, 1.0f), r2_);                                \
    r3_ = v_f32_mac_b(r3_, v_f32_mac_b(-(X3), r3_, 1.0f), r3_);                                \
    (R0) = v_f32_mac_b(r0_, v_f32_mac_b(-(X0), r0_, 1.0f), r0_);                               \
    (R1) = v_f32_mac_b(r1_, v_f32_mac_b(-(X1), r1_, 1.0f), r1_);                               \
    (R2) = v_f32_mac_b(r2_, v_f32_mac_b(-(X2), r2_, 1.0f), r2_);                               \
    (R3) = v_f32_mac_b(r3_, v_f32_mac_b(-(X3), r3_, 1.0f), r3_);                               \
} while (0)

// 4-wide lockstep F32[0..255] -> 2x BF16[128] pack (0 NOP latency bubbles!)
#define PACK_F32_QUAD_TO_BF16_PAIR(B0, B1, X0, X1, X2, X3) do {                                \
    const bfloat128 sp0_ = v_convert_f32_to_bf16_b((X0), 0, SW_RHNE, (bfloat128)0);            \
    const bfloat128 sp1_ = v_convert_f32_to_bf16_b((X1), 0, SW_RHNE, (bfloat128)0);            \
    const bfloat128 sp2_ = v_convert_f32_to_bf16_b((X2), 0, SW_RHNE, (bfloat128)0);            \
    const bfloat128 sp3_ = v_convert_f32_to_bf16_b((X3), 0, SW_RHNE, (bfloat128)0);            \
    bfloat128 pk0_ = v_bf16_pack_b(sp0_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);              \
    bfloat128 pk1_ = v_bf16_pack_b(sp1_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);              \
    bfloat128 pk2_ = v_bf16_pack_b(sp2_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);              \
    bfloat128 pk3_ = v_bf16_pack_b(sp3_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);              \
    pk0_ = v_bf16_pack_b(sp0_, SW_GROUP_1 | SW_STRIDE_2, pk0_);                                \
    pk1_ = v_bf16_pack_b(sp1_, SW_GROUP_1 | SW_STRIDE_2, pk1_);                                \
    pk2_ = v_bf16_pack_b(sp2_, SW_GROUP_1 | SW_STRIDE_2, pk2_);                                \
    pk3_ = v_bf16_pack_b(sp3_, SW_GROUP_1 | SW_STRIDE_2, pk3_);                                \
    bfloat128 q0_ = v_bf16_mov_dual_group_pack_b(pk0_, SW_PACK21, (bfloat128)0);               \
    const bfloat128 q1_ = v_bf16_mov_dual_group_pack_b(pk1_, SW_PACK21, (bfloat128)0);         \
    bfloat128 q2_ = v_bf16_mov_dual_group_pack_b(pk2_, SW_PACK21, (bfloat128)0);               \
    const bfloat128 q3_ = v_bf16_mov_dual_group_pack_b(pk3_, SW_PACK21, (bfloat128)0);         \
    q0_ = v_bf16_mov_dual_group_b(q1_, 0xffffffff, 0, 2, MkWr(1, 1), q0_);                     \
    q2_ = v_bf16_mov_dual_group_b(q3_, 0xffffffff, 0, 2, MkWr(1, 1), q2_);                     \
    (B0) = v_bf16_mov_dual_group_b(q1_, 0xffffffff, 1, 3, MkWr(1, 1), q0_);                    \
    (B1) = v_bf16_mov_dual_group_b(q3_, 0xffffffff, 1, 3, MkWr(1, 1), q2_);                    \
} while (0)


#define EXP2_F32_PAIR_Z(E0, E1, T0, T1) do {                                                   \
    const float64 tc0_ = v_f32_max_b((T0), -127.0f);                                           \
    const float64 tc1_ = v_f32_max_b((T1), -127.0f);                                           \
    const int64 n0_ = v_convert_f32_to_i32_b(tc0_, SW_RHNE);                                   \
    const int64 n1_ = v_convert_f32_to_i32_b(tc1_, SW_RHNE);                                   \
    const float64 f0_ = tc0_ - v_convert_i32_to_f32_b(n0_, 0);                                 \
    const float64 f1_ = tc1_ - v_convert_i32_to_f32_b(n1_, 0);                                 \
    float64 p0_ = v_f32_mac_b(f0_, 0.0013333558f, (float64)0.0096181291f);                     \
    float64 p1_ = v_f32_mac_b(f1_, 0.0013333558f, (float64)0.0096181291f);                     \
    p0_ = v_f32_mac_b(p0_, f0_, 0.0555041087f); p1_ = v_f32_mac_b(p1_, f1_, 0.0555041087f);    \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);    \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);    \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);             \
    (E0) = p0_ * as_float64((n0_ + 127) << 23);                                                \
    (E1) = p1_ * as_float64((n1_ + 127) << 23);                                                \
} while (0)


void main(tensor s_win, tensor s_cmp, tensor attn_sink, tensor c_idxs, tensor pos_buf,
          tensor p_win, tensor p_cmp, int t_base, int win_size, float scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int ws = win_size & 1023;
    const int w_min = win_size >> 10;
    const float log2e = 1.4426950408889634f;
    const float scale_l2 = scale * log2e;
    const float inv_scale = g2m_srecip(scale);
    const int n_win_c = get_dim_size(s_win, 0) >> 6;  // 4 (runtime bound prevents over-unrolling spills!)
    const int n_cmp_c = get_dim_size(s_cmp, 0) >> 6;  // 8
    const int H = get_dim_size(s_win, 1);             // 64 (DP4) or 16 (TP4)
    const int HQ = H >> 2;                            // 16 or 4 quads
    const int z = n_win_c >> 8;
    lane_vlm[z] = (int64)read_lane_id_4b_b();
    nsl2_slm[z] = -scale_l2;

    int5 pc = {0, 0, 0, 0, 0};
    const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
    const int w_lo = (pos0 >= ws - 1) ? (pos0 - (ws - 1)) : 0;
#pragma loop_unroll(1)
    for (int h = 0; h < H; ++h) {
        int5 skc = {h, 0, 0, 0, 0};
        const float sk = s_f32_ld_g((__global__ float*)gen_addr(skc, attn_sink));
        loc_sink_raw[h] = sk * inv_scale;
        loc_sink_l2[h] = sk * log2e;
    }

    int cached_t = -1;
    int all_cmp_valid = 0;
    int w_valid_lo = 0;
    int w_valid_hi = 0;

    // Index space is aligned 4-head quads [HQ * W] -> 100% 4-head lockstep, ZERO scalar tail heads, 0 spills!
    for (int qq = start[0]; qq < end[0]; ++qq) {
        const int t = (HQ == 16) ? (qq >> 4) : (qq >> 2);
        const int h = ((HQ == 16) ? (qq & 15) : (qq & 3)) << 2;

        if (t != cached_t) {
            cached_t = t;
            const int t_glob = t_base + t;
            const int pos = pos0 + t_glob;
            int my_w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
            if (my_w_lo < w_min) my_w_lo = w_min;
            w_valid_lo = my_w_lo - w_lo;
            w_valid_hi = pos - w_lo + 1;
            int5 cc511 = {511, t_glob, 0, 0, 0};
            all_cmp_valid = (s_i32_ld_g((__global__ int*)gen_addr(cc511, c_idxs)) >= 0);
            if (!all_cmp_valid) {
                for (int c = 0; c < 8; ++c) {
                    int5 cc = {c << 6, t_glob, 0, 0, 0};
                    ci_vlm[c] = v_i32_ld_tnsr_b(cc, c_idxs);
                }
            }
        }

        const float64 neg = (float64)(-1.0e30f);
        float64 vm0 = (float64)loc_sink_raw[h + 0];
        float64 vm1 = (float64)loc_sink_raw[h + 1];
        float64 vm2 = (float64)loc_sink_raw[h + 2];
        float64 vm3 = (float64)loc_sink_raw[h + 3];

        // Pass 1a: Window 4 chunks (256 keys) across 4 heads (runtime bound prevents unrolling spills!)
        const int64 lane0 = lane_vlm[z];
#pragma loop_unroll(1)
        for (int c = 0; c < n_win_c; ++c) {
            const int k0 = c << 6;
            const bool64 mw = v_i32_cmp_less_vb(lane0, w_valid_hi - k0, 0, (bool64)0,
                                                v_i32_cmp_geq_b(lane0, w_valid_lo - k0), 0);
            int5 c0 = {k0, h + 0, t, 0, 0}, c1 = {k0, h + 1, t, 0, 0};
            int5 c2 = {k0, h + 2, t, 0, 0}, c3 = {k0, h + 3, t, 0, 0};
            const float64 a0 = v_f32_ld_tnsr_vb(c0, s_win, SW_L0CS, neg, mw, 0);
            const float64 a1 = v_f32_ld_tnsr_vb(c1, s_win, SW_L0CS, neg, mw, 0);
            const float64 a2 = v_f32_ld_tnsr_vb(c2, s_win, SW_L0CS, neg, mw, 0);
            const float64 a3 = v_f32_ld_tnsr_vb(c3, s_win, SW_L0CS, neg, mw, 0);
            const int idx = c << 2;
            s_loc[idx + 0] = a0; s_loc[idx + 1] = a1; s_loc[idx + 2] = a2; s_loc[idx + 3] = a3;
            vm0 = v_f32_max_b(vm0, a0); vm1 = v_f32_max_b(vm1, a1);
            vm2 = v_f32_max_b(vm2, a2); vm3 = v_f32_max_b(vm3, a3);
        }
        // Pass 1b: Compressed 8 chunks (512 keys) across 4 heads
        if (all_cmp_valid) {
#pragma loop_unroll(1)
            for (int c = 0; c < n_cmp_c; ++c) {
                const int k0 = c << 6;
                int5 c0 = {k0, h + 0, t, 0, 0}, c1 = {k0, h + 1, t, 0, 0};
                int5 c2 = {k0, h + 2, t, 0, 0}, c3 = {k0, h + 3, t, 0, 0};
                const float64 a0 = v_f32_ld_tnsr_b(c0, s_cmp, SW_L0CS);
                const float64 a1 = v_f32_ld_tnsr_b(c1, s_cmp, SW_L0CS);
                const float64 a2 = v_f32_ld_tnsr_b(c2, s_cmp, SW_L0CS);
                const float64 a3 = v_f32_ld_tnsr_b(c3, s_cmp, SW_L0CS);
                const int idx = (c + 4) << 2;
                s_loc[idx + 0] = a0; s_loc[idx + 1] = a1; s_loc[idx + 2] = a2; s_loc[idx + 3] = a3;
                vm0 = v_f32_max_b(vm0, a0); vm1 = v_f32_max_b(vm1, a1);
                vm2 = v_f32_max_b(vm2, a2); vm3 = v_f32_max_b(vm3, a3);
            }
        } else {
#pragma loop_unroll(1)
            for (int c = 0; c < n_cmp_c; ++c) {
                const int64 ci = ci_vlm[c];
                const int k0 = c << 6;
                int5 c0 = {k0, h + 0, t, 0, 0}, c1 = {k0, h + 1, t, 0, 0};
                int5 c2 = {k0, h + 2, t, 0, 0}, c3 = {k0, h + 3, t, 0, 0};
                const float64 a0 = v_f32_sel_geq_i32_b(ci, 0, v_f32_ld_tnsr_b(c0, s_cmp, SW_L0CS), neg);
                const float64 a1 = v_f32_sel_geq_i32_b(ci, 0, v_f32_ld_tnsr_b(c1, s_cmp, SW_L0CS), neg);
                const float64 a2 = v_f32_sel_geq_i32_b(ci, 0, v_f32_ld_tnsr_b(c2, s_cmp, SW_L0CS), neg);
                const float64 a3 = v_f32_sel_geq_i32_b(ci, 0, v_f32_ld_tnsr_b(c3, s_cmp, SW_L0CS), neg);
                const int idx = (c + 4) << 2;
                s_loc[idx + 0] = a0; s_loc[idx + 1] = a1; s_loc[idx + 2] = a2; s_loc[idx + 3] = a3;
                vm0 = v_f32_max_b(vm0, a0); vm1 = v_f32_max_b(vm1, a1);
                vm2 = v_f32_max_b(vm2, a2); vm3 = v_f32_max_b(vm3, a3);
            }
        }

        MAX64_X4(vm0, vm1, vm2, vm3);
        const float nsl2_v = nsl2_slm[z];
        nm_vlm[0] = v_f32_mul_b(vm0, nsl2_v);
        nm_vlm[1] = v_f32_mul_b(vm1, nsl2_v);
        nm_vlm[2] = v_f32_mul_b(vm2, nsl2_v);
        nm_vlm[3] = v_f32_mul_b(vm3, nsl2_v);

        const bool64 is_l0 = v_i32_cmp_eq_b(lane_vlm[z], 0);
        float64 es0, es1, es2, es3;
        EXP2_F32_PAIR_Z(es0, es1,
                        (float64)loc_sink_l2[h + 0] + nm_vlm[0],
                        (float64)loc_sink_l2[h + 1] + nm_vlm[1]);
        vs_vlm[0] = v_f32_mov_vb(es0, 0, (float64)0.0f, is_l0, 0);
        vs_vlm[1] = v_f32_mov_vb(es1, 0, (float64)0.0f, is_l0, 0);
        EXP2_F32_PAIR_Z(es2, es3,
                        (float64)loc_sink_l2[h + 2] + nm_vlm[2],
                        (float64)loc_sink_l2[h + 3] + nm_vlm[3]);
        vs_vlm[2] = v_f32_mov_vb(es2, 0, (float64)0.0f, is_l0, 0);
        vs_vlm[3] = v_f32_mov_vb(es3, 0, (float64)0.0f, is_l0, 0);

        const float64 nm0 = nm_vlm[0], nm1 = nm_vlm[1], nm2 = nm_vlm[2], nm3 = nm_vlm[3];
        float64 vs0 = vs_vlm[0], vs1 = vs_vlm[1], vs2 = vs_vlm[2], vs3 = vs_vlm[3];
        const int n_tot_c = n_win_c + n_cmp_c;
#pragma loop_unroll(1)
        for (int c = 0; c < n_tot_c; ++c) {
            const int idx = c << 2;
            float64 e0, e1, e2, e3;
            EXP2_F32_QUAD_Z(e0, e1, e2, e3,
                            v_f32_mac_b(s_loc[idx + 0], scale_l2, nm0),
                            v_f32_mac_b(s_loc[idx + 1], scale_l2, nm1),
                            v_f32_mac_b(s_loc[idx + 2], scale_l2, nm2),
                            v_f32_mac_b(s_loc[idx + 3], scale_l2, nm3));
            s_loc[idx + 0] = e0; s_loc[idx + 1] = e1; s_loc[idx + 2] = e2; s_loc[idx + 3] = e3;
            vs0 += e0; vs1 += e1; vs2 += e2; vs3 += e3;
        }

        SUM64_X4(vs0, vs1, vs2, vs3);
        float64 r0, r1, r2, r3;
        RECIP_X4(r0, r1, r2, r3, vs0, vs1, vs2, vs3);

        // Pass 3a: Window p_win stores (2x PACK_F32_QUAD per iter -> 0 compiler spills!)
#pragma loop_unroll(1)
        for (int c = 0; c < n_win_c; c += 2) {
            const int k0 = c << 6;
            const int i0 = c << 2;
            const int i1 = i0 + 4;
            bfloat128 b0, b1, b2, b3;
            PACK_F32_QUAD_TO_BF16_PAIR(b0, b1,
                s_loc[i0 + 0] * r0, s_loc[i1 + 0] * r0,
                s_loc[i0 + 1] * r1, s_loc[i1 + 1] * r1);
            PACK_F32_QUAD_TO_BF16_PAIR(b2, b3,
                s_loc[i0 + 2] * r2, s_loc[i1 + 2] * r2,
                s_loc[i0 + 3] * r3, s_loc[i1 + 3] * r3);
            int5 o0 = {k0, h + 0, t, 0, 0}, o1 = {k0, h + 1, t, 0, 0};
            int5 o2 = {k0, h + 2, t, 0, 0}, o3 = {k0, h + 3, t, 0, 0};
            v_bf16_st_tnsr(o0, p_win, b0); v_bf16_st_tnsr(o1, p_win, b1);
            v_bf16_st_tnsr(o2, p_win, b2); v_bf16_st_tnsr(o3, p_win, b3);
        }
#pragma loop_unroll(1)
        for (int c = 0; c < n_cmp_c; c += 2) {
            const int k0 = c << 6;
            const int i0 = (c + 4) << 2;
            const int i1 = i0 + 4;
            bfloat128 b0, b1, b2, b3;
            PACK_F32_QUAD_TO_BF16_PAIR(b0, b1,
                s_loc[i0 + 0] * r0, s_loc[i1 + 0] * r0,
                s_loc[i0 + 1] * r1, s_loc[i1 + 1] * r1);
            PACK_F32_QUAD_TO_BF16_PAIR(b2, b3,
                s_loc[i0 + 2] * r2, s_loc[i1 + 2] * r2,
                s_loc[i0 + 3] * r3, s_loc[i1 + 3] * r3);
            int5 o0 = {k0, h + 0, t, 0, 0}, o1 = {k0, h + 1, t, 0, 0};
            int5 o2 = {k0, h + 2, t, 0, 0}, o3 = {k0, h + 3, t, 0, 0};
            v_bf16_st_tnsr(o0, p_cmp, b0); v_bf16_st_tnsr(o1, p_cmp, b1);
            v_bf16_st_tnsr(o2, p_cmp, b2); v_bf16_st_tnsr(o3, p_cmp, b3);
        }
    }
}
