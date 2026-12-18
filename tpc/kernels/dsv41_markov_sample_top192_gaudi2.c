// DSV4.1f Phase 6 W1.2 (Topic 6A): Pure-VPU Vectorized Top-192 Softmax + Top-K/Top-P + Sampling!
// Mirrors CPU build_filtered_dist_sparse + finish_filtered_dist for non-penalty T > 0 C1 Leviathan draft:
// replaces 378 us O(192^2) scalar selection-sort with ~10-15 us pure-VPU 3-register max-peel + 64-lane
// inclusive prefix scan (0 VLM spills, 0 st_g, 0 Pitfall #23.1/#24A/#24B hazards, 100% bit-exact tie-break!).
//
// Tensors (TPC dim 0 fastest):
//   0: part_val      f32 [64, 24, 1]   (lanes 0..7 per part=0..23 from markov_add_argmax or TP4 mk_ag)
//   1: part_idx      i32 [64, 24, 1]   (token IDs for those 192 candidates; -1 if unused)
//   2: params        u32 [64]          ([0]=inv_temp, [1]=top_k, [2]=top_p, [3]=cut_n(20.0f), [4..8]=u5[0..4])
//   3: prev_tok      i32 [64]          (writes sampled dk at index 0 to feed next Markov step)
//   4: out_toks      i32 [64]          (writes sampled dk at index dst_step; [3]=rb, [5]=is_tree at step 0)
//   5: out_cand_prob f32 [192, 5]      (normalized filtered probs q(dk), sentinel 0.0f at keep if < 192)
//   6: out_cand_id   i32 [192, 5]      (token IDs aligned with out_cand_prob, sentinel -1 at keep if < 192)
//   7: tree_flag_out i32 [64, 24, 1]   (writes [63,0,0] = is_tree for Step-3 base_logits[:,1] selection)
// Index space: [1]. Param: step_idx (0..4).
#include "g2m_math_gaudi2.h"

static inline float64 g2m_prefix_sum64(float64 x, int64 pos0, int64 gl, int64 g16,
                                       uchar256 sh_m1, uchar256 sh_m2, uchar256 sh_m4) {
    // 1. Inclusive prefix within each 8-lane group (sh_m1/m2/m4 carry g1_bit=(pos0&8)<<2 for Group 1!)
    const float64 s1 = v_f32_shuffle_b(x, sh_m1, 0, x);
    x = v_f32_sel_geq_i32_b(gl, 1, x + s1, x);
    const float64 s2 = v_f32_shuffle_b(x, sh_m2, 0, x);
    x = v_f32_sel_geq_i32_b(gl, 2, x + s2, x);
    const float64 s4 = v_f32_shuffle_b(x, sh_m4, 0, x);
    x = v_f32_sel_geq_i32_b(gl, 4, x + s4, x);

    // 2. Propagate Group 0 lane 7 (0x87) -> Group 1 lanes [0..7] inside every dual-group
    const float64 g0_7 = v_f32_shuffle_b(x, (uchar256)0x87, 0, x);
    x = v_f32_sel_geq_i32_b(g16, 8, x + g0_7, x);

    // 3. Propagate dual-group totals DG0[15], DG1[15], DG2[15] (Group 1 lane 7 = 0xa7!) across dual-groups
    const float64 dg_tot = v_f32_shuffle_b(x, (uchar256)0xa7, 0, x);
    const float64 d0 = v_f32_mov_dual_group_all_b(dg_tot, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    const float64 d1 = v_f32_mov_dual_group_all_b(dg_tot, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    const float64 d2 = v_f32_mov_dual_group_all_b(dg_tot, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
    const float64 d01 = d0 + d1;
    const float64 add_dg = v_f32_sel_geq_i32_b(pos0, 48, d01 + d2,
                           v_f32_sel_geq_i32_b(pos0, 32, d01,
                           v_f32_sel_geq_i32_b(pos0, 16, d0, 0.0f)));
    return x + add_dg;
}

static inline float64 g2m_bcast_lane63(float64 cum) {
    // Group 1 lane 7 (0xa7) inside dual-group 3 is lane 63
    const float64 dg15 = v_f32_shuffle_b(cum, (uchar256)0xa7, 0, cum);
    return v_f32_mov_dual_group_all_b(dg15, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

void main(tensor part_val, tensor part_idx, tensor params, tensor prev_tok, tensor out_toks,
          tensor out_cand_prob, tensor out_cand_id, tensor tree_flag_out, int step_idx)
{
    // Hoist ALL scalar global loads of out_toks BEFORE any st_tnsr (strict Pitfall #23.1 compliance!)
    int5 oc5 = {5, 0, 0, 0, 0};
    const int prev_is_tree = (step_idx > 0) ? s_i32_ld_g((__global__ int*)gen_addr(oc5, out_toks)) : 0;
    if (step_idx == 4 && prev_is_tree != 0) return;
    int5 oc3_r = {3, 0, 0, 0, 0};
    const int saved_rb = (step_idx == 2 && prev_is_tree != 0) ? s_i32_ld_g((__global__ int*)gen_addr(oc3_r, out_toks)) : 0;
    const int dst_step = (step_idx == 3 && prev_is_tree != 0) ? 4 : step_idx;

    int5 pc = {0, 0, 0, 0, 0};
    const float inv_temp = s_f32_ld_g((__global__ float*)gen_addr(pc, params));
    pc[0] = 1;
    const int top_k_raw = s_i32_ld_g((__global__ int*)gen_addr(pc, params));
    pc[0] = 2;
    const float top_p = s_f32_ld_g((__global__ float*)gen_addr(pc, params));
    pc[0] = 3;
    const float cut_n = s_f32_ld_g((__global__ float*)gen_addr(pc, params));
    pc[0] = 4 + step_idx;
    const float u_k = s_f32_ld_g((__global__ float*)gen_addr(pc, params));

    int allow_tree = 0;
    float max_p1 = 0.0f, min_p2 = 0.0f, min_rat = 0.0f;
    if (step_idx == 0) {
        int5 p10 = {10, 0, 0, 0, 0}, p11 = {11, 0, 0, 0, 0}, p12 = {12, 0, 0, 0, 0}, p13 = {13, 0, 0, 0, 0};
        allow_tree = s_i32_ld_g((__global__ int*)gen_addr(p10, params));
        max_p1     = s_f32_ld_g((__global__ float*)gen_addr(p11, params));
        min_p2     = s_f32_ld_g((__global__ float*)gen_addr(p12, params));
        min_rat    = s_f32_ld_g((__global__ float*)gen_addr(p13, params));
    }

    const int64 pos0 = (int64)read_lane_id_4b_b();

    // 1. Pack 24 rows x 8 lanes into 3 float64 + 3 int64 registers (low register pressure: 0 VLM spills!)
    float64 p0, p1, p2;
    int64 k0, k1, k2;
#define MS_PACK_F32(PBASE, VOUT) do { \
        int5 c_ = {0, (PBASE), 0, 0, 0}; \
        float64 a_ = v_f32_ld_tnsr_b(c_, part_val); c_[1] = (PBASE) + 1; \
        float64 b_ = v_f32_ld_tnsr_b(c_, part_val); \
        float64 acc_ = v_f32_sel_less_i32_b(pos0, 8, a_, v_f32_mov_group_b(b_, 0xffffffff, 63, 0)); \
        c_[1] = (PBASE) + 2; a_ = v_f32_ld_tnsr_b(c_, part_val); \
        c_[1] = (PBASE) + 3; b_ = v_f32_ld_tnsr_b(c_, part_val); \
        acc_ = v_f32_mov_dual_group_b(v_f32_sel_less_i32_b(pos0, 8, a_, v_f32_mov_group_b(b_, 0xffffffff, 63, 0)), 0xffffffff, 0, 1, MkWr(1, 1), acc_); \
        c_[1] = (PBASE) + 4; a_ = v_f32_ld_tnsr_b(c_, part_val); \
        c_[1] = (PBASE) + 5; b_ = v_f32_ld_tnsr_b(c_, part_val); \
        acc_ = v_f32_mov_dual_group_b(v_f32_sel_less_i32_b(pos0, 8, a_, v_f32_mov_group_b(b_, 0xffffffff, 63, 0)), 0xffffffff, 0, 2, MkWr(1, 1), acc_); \
        c_[1] = (PBASE) + 6; a_ = v_f32_ld_tnsr_b(c_, part_val); \
        c_[1] = (PBASE) + 7; b_ = v_f32_ld_tnsr_b(c_, part_val); \
        (VOUT) = v_f32_mov_dual_group_b(v_f32_sel_less_i32_b(pos0, 8, a_, v_f32_mov_group_b(b_, 0xffffffff, 63, 0)), 0xffffffff, 0, 3, MkWr(1, 1), acc_); \
    } while (0)
#define MS_PACK_I32(PBASE, IOUT) do { \
        int5 c_ = {0, (PBASE), 0, 0, 0}; \
        int64 a_ = v_i32_ld_tnsr_b(c_, part_idx); c_[1] = (PBASE) + 1; \
        int64 b_ = v_i32_ld_tnsr_b(c_, part_idx); \
        int64 acc_ = v_i32_sel_less_i32_b(pos0, 8, a_, v_i32_mov_group_b(b_, 0xffffffff, 63, 0)); \
        c_[1] = (PBASE) + 2; a_ = v_i32_ld_tnsr_b(c_, part_idx); \
        c_[1] = (PBASE) + 3; b_ = v_i32_ld_tnsr_b(c_, part_idx); \
        acc_ = v_i32_mov_dual_group_b(v_i32_sel_less_i32_b(pos0, 8, a_, v_i32_mov_group_b(b_, 0xffffffff, 63, 0)), 0xffffffff, 0, 1, MkWr(1, 1), acc_); \
        c_[1] = (PBASE) + 4; a_ = v_i32_ld_tnsr_b(c_, part_idx); \
        c_[1] = (PBASE) + 5; b_ = v_i32_ld_tnsr_b(c_, part_idx); \
        acc_ = v_i32_mov_dual_group_b(v_i32_sel_less_i32_b(pos0, 8, a_, v_i32_mov_group_b(b_, 0xffffffff, 63, 0)), 0xffffffff, 0, 2, MkWr(1, 1), acc_); \
        c_[1] = (PBASE) + 6; a_ = v_i32_ld_tnsr_b(c_, part_idx); \
        c_[1] = (PBASE) + 7; b_ = v_i32_ld_tnsr_b(c_, part_idx); \
        (IOUT) = v_i32_mov_dual_group_b(v_i32_sel_less_i32_b(pos0, 8, a_, v_i32_mov_group_b(b_, 0xffffffff, 63, 0)), 0xffffffff, 0, 3, MkWr(1, 1), acc_); \
    } while (0)
    MS_PACK_F32(0,  p0);
    MS_PACK_F32(8,  p1);
    MS_PACK_F32(16, p2);
    MS_PACK_I32(0,  k0);
    MS_PACK_I32(8,  k1);
    MS_PACK_I32(16, k2);
#undef MS_PACK_F32
#undef MS_PACK_I32

    // Mask invalid (id < 0 or sentinel id >= 0x7fffff) lanes to -1e38f and build unique positive keys without signed shift overflow!
    k0 = v_i32_sel_less_i32_b(k0, 0x7fffff, k0, -1);
    k1 = v_i32_sel_less_i32_b(k1, 0x7fffff, k1, -1);
    k2 = v_i32_sel_less_i32_b(k2, 0x7fffff, k2, -1);
    p0 = v_f32_sel_geq_i32_b(k0, 0, p0, -1.0e38f);
    p1 = v_f32_sel_geq_i32_b(k1, 0, p1, -1.0e38f);
    p2 = v_f32_sel_geq_i32_b(k2, 0, p2, -1.0e38f);
    k0 = v_i32_sel_geq_i32_b(k0, 0, (k0 << 8) | pos0,        (int64)0x7fffff00 | pos0);
    k1 = v_i32_sel_geq_i32_b(k1, 0, ((k1 << 8) | 64) | pos0, (int64)0x7fffff40 | pos0);
    k2 = v_i32_sel_geq_i32_b(k2, 0, ((k2 << 8) | 128) | pos0,(int64)0x7fffff80 | pos0);

    // 2. Global max logit across valid (id >= 0) lanes + in-place shifted softmax numerators
    {
        const float64 raw_mx = g2m_max64(v_f32_max_b(v_f32_max_b(p0, p1), p2));
        const float64 neg_cut = (float64)(-cut_n);
        const float64 d0 = (p0 - raw_mx) * (float64)inv_temp;
        p0 = v_f32_sel_less_i32_b(k0, 0x7fffff00, v_f32_sel_geq_f32_b(d0, neg_cut, v_f32_max_b(g2m_exp(d0), 0.0f), 0.0f), 0.0f);
        const float64 d1 = (p1 - raw_mx) * (float64)inv_temp;
        p1 = v_f32_sel_less_i32_b(k1, 0x7fffff00, v_f32_sel_geq_f32_b(d1, neg_cut, v_f32_max_b(g2m_exp(d1), 0.0f), 0.0f), 0.0f);
        const float64 d2 = (p2 - raw_mx) * (float64)inv_temp;
        p2 = v_f32_sel_less_i32_b(k2, 0x7fffff00, v_f32_sel_geq_f32_b(d2, neg_cut, v_f32_max_b(g2m_exp(d2), 0.0f), 0.0f), 0.0f);
    }

    // 3. Branch-free 3-chunk VPU Max-Peel (largest prob, smallest id tie-break; 0 VLM spills!)
    const int max_rk = (top_k_raw > 0 && top_k_raw < 192) ? top_k_raw : 192;
    const int n0 = (max_rk < 64) ? max_rk : 64;
    const int n1 = (max_rk > 64) ? ((max_rk < 128) ? (max_rk - 64) : 64) : 0;
    const int n2 = (max_rk > 128) ? (max_rk - 128) : 0;

#define PEEL_STEP(L_IDX, OV, OI) do { \
        const float64 mx_ = g2m_max64(v_f32_max_b(v_f32_max_b(p0, p1), p2)); \
        const int64 e0_ = v_i32_sel_eq_f32_b(p0, mx_, k0, 0x7fffffff); \
        const int64 e1_ = v_i32_sel_eq_f32_b(p1, mx_, k1, 0x7fffffff); \
        const int64 e2_ = v_i32_sel_eq_f32_b(p2, mx_, k2, 0x7fffffff); \
        const int64 bk_ = g2m_min64_i32(v_i32_min_b(v_i32_min_b(e0_, e1_), e2_)); \
        const int64 raw_id_ = v_i32_sel_grt_f32_b(mx_, 0.0f, bk_ >> 8, -1); \
        const float64 w_mx_ = v_f32_sel_grt_f32_b(mx_, 0.0f, mx_, 0.0f); \
        p0 = v_f32_sel_eq_i32_b(k0, bk_, 0.0f, p0); \
        p1 = v_f32_sel_eq_i32_b(k1, bk_, 0.0f, p1); \
        p2 = v_f32_sel_eq_i32_b(k2, bk_, 0.0f, p2); \
        (OV) = v_f32_sel_eq_i32_b(pos0, (L_IDX), w_mx_, (OV)); \
        (OI) = v_i32_sel_eq_i32_b(pos0, (L_IDX), raw_id_, (OI)); \
    } while (0)

    float64 ov0 = (float64)0.0f;
    int64   oi0 = (int64)(-1);
#pragma loop_unroll(1)
    for (int l = 0; l < n0; ++l) { PEEL_STEP(l, ov0, oi0); }

    float64 ov1 = (float64)0.0f;
    int64   oi1 = (int64)(-1);
#pragma loop_unroll(1)
    for (int l = 0; l < n1; ++l) { PEEL_STEP(l, ov1, oi1); }

    float64 ov2 = (float64)0.0f;
    int64   oi2 = (int64)(-1);
#pragma loop_unroll(1)
    for (int l = 0; l < n2; ++l) { PEEL_STEP(l, ov2, oi2); }
#undef PEEL_STEP

    // 4. Compute lim_v & inclusive 192-lane prefix sum (reusing p0,p1,p2 for cum0,cum1,cum2; k0..k2 are dead!)
    const int64 lim_v = g2m_sum64_i32(
        v_i32_sel_grt_f32_b(ov0, 0.0f, 1, 0) +
        v_i32_sel_grt_f32_b(ov1, 0.0f, 1, 0) +
        v_i32_sel_grt_f32_b(ov2, 0.0f, 1, 0));
    float64 sum_k;
    {
        const int64 gl = pos0 & 7;
        const int64 g16 = pos0 & 15;
        const uint64 g1_bit = ((uint64)(pos0 & 8)) << 2;
        const uint64 s1_u = ((uint64)v_i32_sel_geq_i32_b(gl, 1, gl - 1, 0) | g1_bit | 0x80u) * 0x01010101u;
        const uint64 s2_u = ((uint64)v_i32_sel_geq_i32_b(gl, 2, gl - 2, 0) | g1_bit | 0x80u) * 0x01010101u;
        const uint64 s4_u = ((uint64)v_i32_sel_geq_i32_b(gl, 4, gl - 4, 0) | g1_bit | 0x80u) * 0x01010101u;
        const uchar256 sh_m1 = *((const uchar256*)&s1_u);
        const uchar256 sh_m2 = *((const uchar256*)&s2_u);
        const uchar256 sh_m4 = *((const uchar256*)&s4_u);
        p0 = g2m_prefix_sum64(ov0, pos0, gl, g16, sh_m1, sh_m2, sh_m4);
        const float64 tot0 = g2m_bcast_lane63(p0);
        p1 = g2m_prefix_sum64(ov1, pos0, gl, g16, sh_m1, sh_m2, sh_m4) + tot0;
        const float64 tot1 = g2m_bcast_lane63(p1);
        p2 = g2m_prefix_sum64(ov2, pos0, gl, g16, sh_m1, sh_m2, sh_m4) + tot1;
        sum_k = g2m_bcast_lane63(p2);
    }

    // 5. Exact Top-P nucleus cutoff (using pos0 vs lim_v-64 / lim_v-128 to avoid pos0+64/128 CSEs!)
    int64 keep_v = lim_v;
    float64 final_sum = sum_k;
    if (top_p > 0.0f && top_p < 1.0f) {
        const float64 thr = (float64)top_p * sum_k;
        const int64 c0 = v_i32_sel_less_i32_b(pos0, lim_v,       v_i32_sel_geq_f32_b(p0, thr, pos0,       192), 192);
        const int64 c1 = v_i32_sel_less_i32_b(pos0, lim_v - 64,  v_i32_sel_geq_f32_b(p1, thr, pos0 | 64,  192), 192);
        const int64 c2 = v_i32_sel_less_i32_b(pos0, lim_v - 128, v_i32_sel_geq_f32_b(p2, thr, pos0 | 128, 192), 192);
        const int64 min_cut = g2m_min64_i32(v_i32_min_b(v_i32_min_b(c0, c1), c2));
        const int64 cut_idx = v_i32_sel_less_i32_b(min_cut, lim_v, min_cut, lim_v - 1);
        const float64 cut_sum = g2m_sum64(
            v_f32_sel_eq_i32_b(pos0, cut_idx,       p0, 0.0f) +
            v_f32_sel_eq_i32_b(pos0, cut_idx - 64,  p1, 0.0f) +
            v_f32_sel_eq_i32_b(pos0, cut_idx - 128, p2, 0.0f));
        const int64 use_p = v_i32_sel_grt_i32_b(lim_v, 1, v_i32_sel_grt_f32_b(sum_k, 0.0f, 1, 0), 0);
        keep_v    = v_i32_sel_neq_i32_b(use_p, 0, cut_idx + 1, lim_v);
        final_sum = v_f32_sel_eq_i32_b(use_p, 0, sum_k, cut_sum);
    }

    const int64 valid_dist = v_i32_sel_grt_i32_b(keep_v, 0, v_i32_sel_grt_f32_b(final_sum, 0.0f, 1, 0), 0);
    keep_v = v_i32_sel_neq_i32_b(valid_dist, 0, keep_v, 0);

    // 6. Exact inverse-CDF sampling using u_k * final_sum
    const float64 target = (float64)u_k * final_sum;
    const int64 pk0 = v_i32_sel_less_i32_b(pos0, keep_v,       v_i32_sel_geq_f32_b(p0, target, pos0,       192), 192);
    const int64 pk1 = v_i32_sel_less_i32_b(pos0, keep_v - 64,  v_i32_sel_geq_f32_b(p1, target, pos0 | 64,  192), 192);
    const int64 pk2 = v_i32_sel_less_i32_b(pos0, keep_v - 128, v_i32_sel_geq_f32_b(p2, target, pos0 | 128, 192), 192);
    const int64 min_pk = g2m_min64_i32(v_i32_min_b(v_i32_min_b(pk0, pk1), pk2));
    const int64 pick_idx = v_i32_sel_less_i32_b(min_pk, keep_v, min_pk, v_i32_max_b(keep_v - 1, 0));
    const int64 picked_id = g2m_sum64_i32(
        v_i32_sel_eq_i32_b(pos0, pick_idx,       oi0, 0) +
        v_i32_sel_eq_i32_b(pos0, pick_idx - 64,  oi1, 0) +
        v_i32_sel_eq_i32_b(pos0, pick_idx - 128, oi2, 0));
    // Note: if any id >= 0 exists, d_max == 0.0 >= -cut_n -> exp(0) = 1.0 -> valid_dist == 1 always!
    // If all 192 ids < 0, valid_dist == 0 and fallback token is 0.
    const int64 dk_v = v_i32_sel_neq_i32_b(valid_dist, 0, picked_id, 0);

    // 7. Normalize in-place + store out_cand_prob & out_cand_id (6 full 64-lane vector stores!)
    const float64 inv_sum = g2m_recip(v_f32_max_b(final_sum, 1.0e-38f));
    ov0 = v_f32_sel_less_i32_b(pos0, keep_v,       ov0 * inv_sum, 0.0f);
    ov1 = v_f32_sel_less_i32_b(pos0, keep_v - 64,  ov1 * inv_sum, 0.0f);
    ov2 = v_f32_sel_less_i32_b(pos0, keep_v - 128, ov2 * inv_sum, 0.0f);
    oi0 = v_i32_sel_less_i32_b(pos0, keep_v,       oi0, -1);
    oi1 = v_i32_sel_less_i32_b(pos0, keep_v - 64,  oi1, -1);
    oi2 = v_i32_sel_less_i32_b(pos0, keep_v - 128, oi2, -1);

    int5 sc0 = {0,   dst_step, 0, 0, 0};
    int5 sc1 = {64,  dst_step, 0, 0, 0};
    int5 sc2 = {128, dst_step, 0, 0, 0};
    v_f32_st_tnsr(sc0, out_cand_prob, ov0);
    v_f32_st_tnsr(sc1, out_cand_prob, ov1);
    v_f32_st_tnsr(sc2, out_cand_prob, ov2);
    v_i32_st_tnsr(sc0, out_cand_id,   oi0);
    v_i32_st_tnsr(sc1, out_cand_id,   oi1);
    v_i32_st_tnsr(sc2, out_cand_id,   oi2);

    // 8. Adaptive Tree Root-B decision (step 0) & Branch-B switch (step 2)
    int64 next_prev_v = dk_v;
    if (step_idx == 0) {
        const float64 q_ra = g2m_sum64(
            v_f32_sel_eq_i32_b(pos0, pick_idx,       ov0, 0.0f) +
            v_f32_sel_eq_i32_b(pos0, pick_idx - 64,  ov1, 0.0f) +
            v_f32_sel_eq_i32_b(pos0, pick_idx - 128, ov2, 0.0f));
        const int64 si0 = g2m_sum64_i32(v_i32_sel_eq_i32_b(pos0, 0, oi0, 0));
        const int64 si1 = g2m_sum64_i32(v_i32_sel_eq_i32_b(pos0, 1, oi0, 0));
        const float64 p0_top = g2m_sum64(v_f32_sel_eq_i32_b(pos0, 0, ov0, 0.0f));
        const float64 p1_top = g2m_sum64(v_f32_sel_eq_i32_b(pos0, 1, ov0, 0.0f));
        const int64 rb_v = v_i32_sel_neq_i32_b(si0, dk_v, si0, si1);
        const float64 q_rb = v_f32_sel_eq_i32_b(si0, dk_v, p1_top, p0_top);
        const int64 base_ok =
            v_i32_sel_geq_i32_b(keep_v, 2,
            v_i32_sel_grt_f32_b(final_sum, 0.0f,
            v_i32_sel_geq_i32_b(rb_v, 0,
            v_i32_sel_neq_i32_b(rb_v, dk_v, 1, 0), 0), 0), 0);
        int64 is_tree_v = (int64)0;
        if (allow_tree == 2) {
            is_tree_v = base_ok;
        } else if (allow_tree == 1) {
            const int64 p_ok =
                v_i32_sel_less_f32_b(q_ra, (float64)max_p1,
                v_i32_sel_geq_f32_b(q_rb, (float64)min_p2,
                v_i32_sel_grt_f32_b(q_rb, (float64)min_rat * q_ra, 1, 0), 0), 0);
            is_tree_v = base_ok & p_ok;
        }
        const int64 rb_out = v_i32_sel_neq_i32_b(is_tree_v, 0, rb_v, 0);
        int5 oc3 = {3, 0, 0, 0, 0};
        int5 fc = {63, 0, 0, 0, 0};
        v_i32_st_tnsr_partial(oc3, out_toks, rb_out, 0, 0);
        v_i32_st_tnsr_partial(oc5, out_toks, is_tree_v, 0, 0);
        v_i32_st_tnsr_partial(fc, tree_flag_out, is_tree_v, 0, 0);
    } else if (step_idx == 2) {
        if (prev_is_tree != 0) {
            next_prev_v = (int64)saved_rb;
        }
        int5 fc = {63, 0, 0, 0, 0};
        v_i32_st_tnsr_partial(fc, tree_flag_out, (int64)prev_is_tree, 0, 0);
    }

    int5 pc0 = {0, 0, 0, 0, 0};
    v_i32_st_tnsr_partial(pc0, prev_tok, next_prev_v, 0, 0);
    int5 otc = {dst_step, 0, 0, 0, 0};
    v_i32_st_tnsr_partial(otc, out_toks, dk_v, 0, 0);
}
