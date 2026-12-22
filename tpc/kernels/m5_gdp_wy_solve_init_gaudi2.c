// SPDX-License-Identifier: Apache-2.0
// Mistral 5 GDP Wave P5.2c Variant S block-doubling init (ZERO ld_g, ZERO SLM, literal 0/0 VLM spill).
// Emits causal decayed M_QK [48,16,B_tot], strictly lower-triangular A [48,48,B_tot],
// closed-form exact 3x3 block-diagonal inverse T_3 [48,48,B_tot], and k=3 off-diag blocks O_3 [48,48,B_tot].
// Tensors (dim 0 fastest):
//   g_kk_f32    f32  [48, 48, B_tot]  (read-only: K @ K^T)
//   g_qk_f32    f32  [48, 16, B_tot]  (read-only: Q @ K^T)
//   db_act_f32  f32  [128, 16, N_c]   (read-only: lanes 0..H_loc-1 = g_t, H_loc..4*H_loc-1 = beta_i)
//   m_qk_bf16   bf16 [48, 16, B_tot]  (write-only)
//   a_bf16      bf16 [48, 48, B_tot]  (write-only)
//   t3_bf16     bf16 [48, 48, B_tot]  (write-only)
//   o3_bf16     bf16 [48, 48, B_tot]  (write-only)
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

void main(tensor g_kk_f32, tensor g_qk_f32, tensor db_act_f32,
          tensor m_qk_bf16, tensor a_bf16, tensor t3_bf16, tensor o3_bf16,
          int H_loc)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int64 ilanes = (int64)read_lane_id_4b_b();
    const int64 j_tok = (ilanes * 43691) >> 17;  // exact j / 3 for j in 0..47

    #pragma loop_unroll(1)
    for (int b = start[0]; b < end[0]; ++b) {
        const int c = m5_wy_div_h(b, H_loc);
        const int h = b - c * H_loc;

        float64 g_j_vec = 0.0f;
        #pragma loop_unroll(1)
        for (int t = 0; t < 16; ++t) {
            g_j_vec = v_f32_sel_eq_i32_b(j_tok, t, m5_wy_load_db_bcast(db_act_f32, h, t, c), g_j_vec);
        }

        #pragma loop_unroll(1)
        for (int t = 0; t < 16; ++t) {
            const float64 exp_tok = g2m_exp(m5_wy_load_db_bcast(db_act_f32, h, t, c) - g_j_vec);

            {
                int5 qc = {0, t, b, 0, 0};
                float64 mrow = v_f32_ld_tnsr_b(qc, g_qk_f32, SW_L0CS) * exp_tok;
                mrow = v_f32_sel_less_i32_b(ilanes, 3 * t + 3, mrow, 0.0f);
                v_bf16_st_tnsr(qc, m_qk_bf16, g2m_f32_to_bf16_lo64(mrow));
            }

            const int i0 = 3 * t;
            const int i1 = i0 + 1;
            const int i2 = i0 + 2;
            const int odd_t = t & 1;

            // Row i0
            {
                int5 rc0 = {0, i0, b, 0, 0};
                const float64 b0_v = m5_wy_load_db_bcast(db_act_f32, H_loc + h * 3 + 0, t, c);
                float64 a0 = v_f32_ld_tnsr_b(rc0, g_kk_f32, SW_L0CS) * (b0_v * exp_tok);
                a0 = v_f32_sel_less_i32_b(ilanes, i0, a0, 0.0f);
                v_bf16_st_tnsr(rc0, a_bf16, g2m_f32_to_bf16_lo64(a0));
                if (odd_t) {
                    v_bf16_st_tnsr(rc0, o3_bf16, g2m_f32_to_bf16_lo64(v_f32_sel_eq_i32_b(j_tok, t - 1, a0, 0.0f)));
                } else {
                    v_bf16_st_tnsr(rc0, o3_bf16, (bfloat128)0);
                }
                v_bf16_st_tnsr(rc0, t3_bf16, g2m_f32_to_bf16_lo64(v_f32_sel_eq_i32_b(ilanes, i0, 1.0f, 0.0f)));
            }

            // Row i1 (extract a10 directly from vector a1 via lane broadcast — zero ld_g)
            float64 a10_v;
            {
                int5 rc1 = {0, i1, b, 0, 0};
                const float64 b1_v = m5_wy_load_db_bcast(db_act_f32, H_loc + h * 3 + 1, t, c);
                float64 a1 = v_f32_ld_tnsr_b(rc1, g_kk_f32, SW_L0CS) * (b1_v * exp_tok);
                a1 = v_f32_sel_less_i32_b(ilanes, i1, a1, 0.0f);
                v_bf16_st_tnsr(rc1, a_bf16, g2m_f32_to_bf16_lo64(a1));
                if (odd_t) {
                    v_bf16_st_tnsr(rc1, o3_bf16, g2m_f32_to_bf16_lo64(v_f32_sel_eq_i32_b(j_tok, t - 1, a1, 0.0f)));
                } else {
                    v_bf16_st_tnsr(rc1, o3_bf16, (bfloat128)0);
                }
                a10_v = m5_wy_bcast_lane(a1, i0);
                const float64 t_r1 = v_f32_sel_eq_i32_b(ilanes, i1, 1.0f,
                                     v_f32_sel_eq_i32_b(ilanes, i0, -a10_v, 0.0f));
                v_bf16_st_tnsr(rc1, t3_bf16, g2m_f32_to_bf16_lo64(t_r1));
            }

            // Row i2 (extract a20/a21 directly from vector a2 via lane broadcast — zero ld_g)
            {
                int5 rc2 = {0, i2, b, 0, 0};
                const float64 b2_v = m5_wy_load_db_bcast(db_act_f32, H_loc + h * 3 + 2, t, c);
                float64 a2 = v_f32_ld_tnsr_b(rc2, g_kk_f32, SW_L0CS) * (b2_v * exp_tok);
                a2 = v_f32_sel_less_i32_b(ilanes, i2, a2, 0.0f);
                v_bf16_st_tnsr(rc2, a_bf16, g2m_f32_to_bf16_lo64(a2));
                if (odd_t) {
                    v_bf16_st_tnsr(rc2, o3_bf16, g2m_f32_to_bf16_lo64(v_f32_sel_eq_i32_b(j_tok, t - 1, a2, 0.0f)));
                } else {
                    v_bf16_st_tnsr(rc2, o3_bf16, (bfloat128)0);
                }
                const float64 a20_v = m5_wy_bcast_lane(a2, i0);
                const float64 a21_v = m5_wy_bcast_lane(a2, i1);
                const float64 t_r2 = v_f32_sel_eq_i32_b(ilanes, i2, 1.0f,
                                     v_f32_sel_eq_i32_b(ilanes, i1, -a21_v,
                                     v_f32_sel_eq_i32_b(ilanes, i0, v_f32_mac_b(a21_v, a10_v, -a20_v), 0.0f)));
                v_bf16_st_tnsr(rc2, t3_bf16, g2m_f32_to_bf16_lo64(t_r2));
            }
        }
    }
}
