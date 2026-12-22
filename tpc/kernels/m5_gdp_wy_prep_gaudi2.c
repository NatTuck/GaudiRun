// SPDX-License-Identifier: Apache-2.0
// Mistral 5 GDP Wave P5.2c chunk16 (C=16, m=48) WY pre-pack (ZERO ld_g, ZERO m5_s_exp, literal 0/0 VLM spill).
// Reads pre-activated g_t and beta_i from SRAM db_act_f32 via L0CS vector load + lane broadcast.
// Two disjoint outer loops so g2m_eo_to_nat masks (V_b) never collide with L2-norm (Q/K).
// Keeps ALL K=128 tensors in split even/odd order matching m5_gdp_recur_f32 / m5_gdp_recur_pf_f32.
// Batch ordering: b_idx = c * H_loc + h so Stage-2 per-chunk H_loc heads are contiguous.
// Tensors (dim 0 fastest):
//   qkv         bf16 [H_loc*704, T]
//   db_act_f32  f32  [128, 16, N_c]    (read-only: lanes 0..H_loc-1 = g_t, H_loc..4*H_loc-1 = beta_i)
//   k_bf16      bf16 [128, 48, B_tot]
//   q_bf16      bf16 [128, 16, B_tot]
//   k_bg_bf16   bf16 [128, 48, B_tot]
//   v_b_bf16    bf16 [128, 24, B_tot]  (view of [64, 48, B_tot], pairs of linear 64-lane beta_i * v_i)
//   g_beta_f32  f32  [64, 3, B_tot]    (row 2: gamma_end)
//   q_gam_bf16  bf16 [128, 16, B_tot]
//   k_end_bf16  bf16 [128, 48, B_tot]
// Index space: [B_tot] (1D split_dim=0, tpcs=24). Params: int H_loc.
#include "m5_math_gaudi2.h"

static inline int m5_wy_div_h(int b_idx, int H_loc) {
    if (H_loc == 6)  return (int)(((unsigned int)b_idx * 43691u) >> 18);
    if (H_loc == 12) return (int)(((unsigned int)b_idx * 43691u) >> 19);
    if (H_loc == 24) return (int)(((unsigned int)b_idx * 43691u) >> 20);
    return b_idx / H_loc;
}

static inline float64 m5_wy_bcast_lane(float64 v, int j) {
    const int dg = j >> 4;
    if (dg == 0)      v = v_f32_mov_dual_group_all_b(v, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    else if (dg == 1) v = v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    else if (dg == 2) v = v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
    else              v = v_f32_mov_dual_group_all_b(v, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
    const int all_dg = SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    if ((j >> 3) & 1) v = v_f32_mov_group_b(v, 0xffffffff, SW_GROUP0_EN | all_dg, v);
    else              v = v_f32_mov_group_b(v, 0xffffffff, SW_GROUP1_EN | all_dg, v);
    const unsigned char m = (unsigned char)(0x80u | (unsigned int)(j & 7));
    return v_f32_shuffle_b(v, (uchar256)m, 0, v);
}

static inline float64 m5_wy_load_db_bcast(tensor db_act_f32, int idx, int t, int c) {
    int5 dc = {idx & 64, t, c, 0, 0};
    return m5_wy_bcast_lane(v_f32_ld_tnsr_b(dc, db_act_f32, SW_L0CS), idx & 63);
}

void main(tensor qkv, tensor db_act_f32,
          tensor k_bf16, tensor q_bf16, tensor k_bg_bf16, tensor v_b_bf16,
          tensor g_beta_f32, tensor q_gam_bf16, tensor k_end_bf16,
          int H_loc)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const float q_scale = 0.08838834764831845f;  // 1 / sqrt(128)
    const int q_dim = H_loc << 7;
    const int v_off = H_loc * 512;

    // Outer Loop 1: linear beta_i * v_i pack ONLY (zero L2-norm, inline db broadcast so max 1 b_v live).
    #pragma loop_unroll(1)
    for (int b_idx = start[0]; b_idx < end[0]; ++b_idx) {
        const int c = m5_wy_div_h(b_idx, H_loc);
        const int h = b_idx - c * H_loc;
        const int t_base = c << 4;
        const int bh0 = H_loc + h * 3 + 0;
        const int bh1 = bh0 + 1;
        const int bh2 = bh0 + 2;

        #pragma loop_unroll(1)
        for (int k = 0; k < 8; ++k) {
            const int tk0 = k << 1;
            const int tk1 = tk0 + 1;
            const int t0 = t_base + tk0;
            const int t1 = t_base + tk1;

            int5 vc00 = {v_off + h * 192,      t0, 0, 0, 0};
            const float64_pair_t v01 = m5_bf16_to_f32_linear(v_bf16_ld_tnsr_b(vc00, qkv, SW_L0CS));
            const float64 s0 = v01.v1 * m5_wy_load_db_bcast(db_act_f32, bh0, tk0, c);
            const float64 s1 = v01.v2 * m5_wy_load_db_bcast(db_act_f32, bh1, tk0, c);
            int5 vo0 = {0, k * 3 + 0, b_idx, 0, 0};
            v_bf16_st_tnsr(vo0, v_b_bf16, m5_f32_pair_to_bf16_linear(s0, s1));

            int5 vc01 = {v_off + h * 192 + 64, t0, 0, 0, 0};
            const float64 v2 = m5_bf16_to_f32_linear(v_bf16_ld_tnsr_b(vc01, qkv, SW_L0CS)).v2 *
                               m5_wy_load_db_bcast(db_act_f32, bh2, tk0, c);

            int5 vc10 = {v_off + h * 192,      t1, 0, 0, 0};
            const float64_pair_t w01 = m5_bf16_to_f32_linear(v_bf16_ld_tnsr_b(vc10, qkv, SW_L0CS));
            int5 vo1 = {0, k * 3 + 1, b_idx, 0, 0};
            v_bf16_st_tnsr(vo1, v_b_bf16,
                           m5_f32_pair_to_bf16_linear(v2, w01.v1 * m5_wy_load_db_bcast(db_act_f32, bh0, tk1, c)));

            const float64 w1 = w01.v2 * m5_wy_load_db_bcast(db_act_f32, bh1, tk1, c);
            int5 vc11 = {v_off + h * 192 + 64, t1, 0, 0, 0};
            const float64 w2 = m5_bf16_to_f32_linear(v_bf16_ld_tnsr_b(vc11, qkv, SW_L0CS)).v2 *
                               m5_wy_load_db_bcast(db_act_f32, bh2, tk1, c);
            int5 vo2 = {0, k * 3 + 2, b_idx, 0, 0};
            v_bf16_st_tnsr(vo2, v_b_bf16, m5_f32_pair_to_bf16_linear(w1, w2));
        }
    }

    // Outer Loop 2: gamma_end + Q/Q_gam ONLY (zero K live pressure).
    #pragma loop_unroll(1)
    for (int b_idx = start[0]; b_idx < end[0]; ++b_idx) {
        const int c = m5_wy_div_h(b_idx, H_loc);
        const int h = b_idx - c * H_loc;
        const int t_base = c << 4;

        {
            const float64 g_end_v = m5_wy_load_db_bcast(db_act_f32, h, 15, c);
            int5 og2 = {0, 2, b_idx, 0, 0};
            v_f32_st_tnsr(og2, g_beta_f32, g2m_exp(g_end_v));
        }

        #pragma loop_unroll(1)
        for (int t = 0; t < 16; ++t) {
            const float64 gam_v = g2m_exp(m5_wy_load_db_bcast(db_act_f32, h, t, c));
            const int tg = t_base + t;
            int5 qc = {h * 128, tg, 0, 0, 0};
            float64_pair_t v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(qc, qkv, SW_L0CS));
            const float64 sq = m5_r_sum64(v_f32_mac_b(v.v2, v.v2, v.v1 * v.v1));
            const float64 sc = m5_rsqrt64(sq + 1.0e-6f) * q_scale;
            const float64 qv1 = v.v1 * sc;
            const float64 qv2 = v.v2 * sc;
            int5 qo = {0, t, b_idx, 0, 0};
            v_bf16_st_tnsr(qo, q_bf16, m5_f32_pair_to_bf16_linear(qv1, qv2));
            v_bf16_st_tnsr(qo, q_gam_bf16, m5_f32_pair_to_bf16_linear(qv1 * gam_v, qv2 * gam_v));
        }
    }

    // Outer Loop 3: K / K_bg / K_end in native split even/odd k-order (zero ld_g, zero VLM spill).
    #pragma loop_unroll(1)
    for (int b_idx = start[0]; b_idx < end[0]; ++b_idx) {
        const int c = m5_wy_div_h(b_idx, H_loc);
        const int h = b_idx - c * H_loc;
        const int t_base = c << 4;
        const float64 g_end_v = m5_wy_load_db_bcast(db_act_f32, h, 15, c);

        #pragma loop_unroll(1)
        for (int t = 0; t < 16; ++t) {
            const float64 gt_v = m5_wy_load_db_bcast(db_act_f32, h, t, c);
            const float64 gam_v = g2m_exp(gt_v);
            const float64 g_e_sub_v = g2m_exp(g_end_v - gt_v);
            const int tg = t_base + t;
            #pragma loop_unroll(1)
            for (int r = 0; r < 3; ++r) {
                const int i = t * 3 + r;
                int5 kc = {q_dim + h * 384 + (r << 7), tg, 0, 0, 0};
                float64_pair_t v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(kc, qkv, SW_L0CS));
                const float64 sq = m5_r_sum64(v_f32_mac_b(v.v2, v.v2, v.v1 * v.v1));
                const float64 sc = m5_rsqrt64(sq + 1.0e-6f);
                const float64 kv1 = v.v1 * sc;
                const float64 kv2 = v.v2 * sc;
                int5 ko = {0, i, b_idx, 0, 0};
                v_bf16_st_tnsr(ko, k_bf16, m5_f32_pair_to_bf16_linear(kv1, kv2));
                const float64 bg_v = m5_wy_load_db_bcast(db_act_f32, H_loc + h * 3 + r, t, c) * gam_v;
                v_bf16_st_tnsr(ko, k_bg_bf16, m5_f32_pair_to_bf16_linear(kv1 * bg_v, kv2 * bg_v));
                v_bf16_st_tnsr(ko, k_end_bf16, m5_f32_pair_to_bf16_linear(kv1 * g_e_sub_v, kv2 * g_e_sub_v));
            }
        }
    }
}
