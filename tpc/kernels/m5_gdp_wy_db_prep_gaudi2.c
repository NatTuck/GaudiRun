// SPDX-License-Identifier: Apache-2.0
// Mistral 5 GDP Wave P5.2b vectorized db activation prep (table-free, 0 st_g, literal 0/0 VLM spill).
// Computes per-chunk cumulative log-decay g_t (lanes 0..H_loc-1) and beta_i = sigmoid(b_i) (lanes H_loc..4*H_loc-1)
// across all local heads in a vectorized pass into SRAM overlay db_act_f32 [128, 16, N_c].
// Disjoint outer loops keep VRF live sets minimal (literal st_l_v=0 ld_l_v=0).
// Tensors (dim 0 fastest):
//   db          bf16 [128, T]          (read-only)
//   a_log       f32  [H_loc]           (read-only)
//   dt_bias     f32  [H_loc]           (read-only)
//   db_act_f32  f32  [128, 16, N_c]    (write-only: SRAM overlay on lay.y_inter_f32)
// Index space: [N_c] (1D split_dim=0, tpcs=min(N_c, 24)). Params: none.
#include "m5_math_gaudi2.h"

void main(tensor db, tensor a_log, tensor dt_bias, tensor db_act_f32)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H_loc = get_dim_size(a_log, 0);

    // Loop 1: lanes 64..127 -> sigmoid(db_hi).
    #pragma loop_unroll(1)
    for (int c = start[0]; c < end[0]; ++c) {
        const int t_base = c << 4;
        #pragma loop_unroll(1)
        for (int t = 0; t < 16; ++t) {
            int5 dc = {0, t_base + t, 0, 0, 0};
            const float64 v2 = m5_bf16_to_f32_linear(v_bf16_ld_tnsr_b(dc, db, SW_L0CS)).v2;
            int5 oc1 = {64, t, c, 0, 0};
            v_f32_st_tnsr(oc1, db_act_f32, g2m_sigmoid(v2));
        }
    }

    // Loop 2: lanes 0..63 -> g_t (lanes 0..H_loc-1) and sigmoid(db_lo) (lanes H_loc..63).
    // Uses SLM scalar-free single-vector g_acc reload avoided by splitting g_acc from sigmoid via v_f32_sel_less.
    #pragma loop_unroll(1)
    for (int c = start[0]; c < end[0]; ++c) {
        const int t_base = c << 4;
        const int5 p0 = {0, 0, 0, 0, 0};
        float64 g_acc = 0.0f;
        #pragma loop_unroll(1)
        for (int t = 0; t < 16; ++t) {
            int5 dc = {0, t_base + t, 0, 0, 0};
            const float64 sp = g2m_softplus(
                m5_bf16_to_f32_linear(v_bf16_ld_tnsr_b(dc, db, SW_L0CS)).v1 +
                v_f32_ld_tnsr_b(p0, dt_bias, SW_L0CS));
            g_acc = v_f32_mac_b(-g2m_exp(v_f32_ld_tnsr_b(p0, a_log, SW_L0CS)), sp, g_acc);
            const float64 sig_lo = g2m_sigmoid(
                m5_bf16_to_f32_linear(v_bf16_ld_tnsr_b(dc, db, SW_L0CS)).v1);
            int5 oc0 = {0, t, c, 0, 0};
            v_f32_st_tnsr(oc0, db_act_f32,
                          v_f32_sel_less_i32_b((int64)read_lane_id_4b_b(), H_loc, g_acc, sig_lo));
        }
    }
}
