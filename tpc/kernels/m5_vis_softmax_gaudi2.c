// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Pixtral ViT masked softmax (F32 scores -> BF16 probs, table-free, 0 VLM spill).
// Tensors (dim 0 fastest):
//   scores_f32  f32  [S_b, M_q, 8]   (S_b % 128 == 0)
//   probs_bf16  bf16 [S_b, M_q, 8]
// Scalar params: scale (float, 1/sqrt(128)), valid_N (int).
// Index space: [M_q, 8], split_dim=0, tpcs=24.
#include "m5_math_gaudi2.h"

void main(tensor scores_f32, tensor probs_bf16, float scale, int valid_N)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int S = get_dim_size(scores_f32, 0);
    const int NG = S >> 6;
    const int64 ilanes = (int64)read_lane_id_4b_b();

    for (int h = start[1]; h < end[1]; ++h) {
        for (int q = start[0]; q < end[0]; ++q) {
            float64 mx = -1.0e38f;
            #pragma loop_unroll(1)
            for (int g = 0; g < NG; ++g) {
                const int j0 = g << 6;
                int5 sc = {j0, q, h, 0, 0};
                float64 v = v_f32_ld_tnsr_b(sc, scores_f32, SW_L0CS) * scale;
                v = v_f32_sel_less_i32_b(ilanes + j0, valid_N, v, -1.0e30f);
                mx = v_f32_max_b(mx, v);
            }
            const float64 row_max = g2m_max64(mx);

            float64 sum_e = 0.0f;
            #pragma loop_unroll(1)
            for (int g = 0; g < NG; ++g) {
                const int j0 = g << 6;
                int5 sc = {j0, q, h, 0, 0};
                float64 v = v_f32_ld_tnsr_b(sc, scores_f32, SW_L0CS) * scale;
                float64 e = g2m_exp(v - row_max);
                e = v_f32_sel_less_i32_b(ilanes + j0, valid_N, e, 0.0f);
                sum_e += e;
            }
            const float64 inv_sum = g2m_recip(g2m_sum64(sum_e));

            #pragma loop_unroll(1)
            for (int g = 0; g < NG; g += 2) {
                const int j0 = g << 6;
                int5 sc0 = {j0,      q, h, 0, 0};
                int5 sc1 = {j0 + 64, q, h, 0, 0};
                float64 v0 = v_f32_ld_tnsr_b(sc0, scores_f32, SW_L0CS) * scale;
                float64 v1 = v_f32_ld_tnsr_b(sc1, scores_f32, SW_L0CS) * scale;
                float64 e0 = g2m_exp(v0 - row_max) * inv_sum;
                float64 e1 = g2m_exp(v1 - row_max) * inv_sum;
                e0 = v_f32_sel_less_i32_b(ilanes + j0,      valid_N, e0, 0.0f);
                e1 = v_f32_sel_less_i32_b(ilanes + j0 + 64, valid_N, e1, 0.0f);
                v_bf16_st_tnsr(sc0, probs_bf16, g2m_f32_pair_to_bf16_fast(e0, e1));
            }
        }
    }
}
