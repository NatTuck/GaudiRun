// SPDX-License-Identifier: Apache-2.0
// Mistral 5 MQA scaled causal/unmasked softmax (F32 scores -> BF16 probs, table-free, 0 spill).
// Tensors (dim 0 fastest):
//   scores_f32  f32  [S, NH=16, T]   (S % 64 == 0)
//   pos0        i32  [1]
//   probs_bf16  bf16 [S, NH=16, T]
// Scalar params: scale (float, 1/sqrt(256)=0.0625f), causal (int: 0=unmasked topk, 1=j <= pos0+t).
// Index space: [NH=16, T].
#include "m5_math_gaudi2.h"

void main(tensor scores_f32, tensor pos0, tensor probs_bf16, float scale, int causal)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int S = get_dim_size(scores_f32, 0);
    const int NG = S >> 6;
    const int64 ilanes = (int64)read_lane_id_4b_b();
    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));

    for (int t = start[1]; t < end[1]; ++t) {
        const int lim = causal ? (p0 + t + 1) : S;
        for (int h = start[0]; h < end[0]; ++h) {
            float64 mx = -1.0e38f;
            for (int g = 0; g < NG; ++g) {
                const int j0 = g << 6;
                int5 sc = {j0, h, t, 0, 0};
                float64 v = v_f32_ld_tnsr_b(sc, scores_f32, SW_L0CS) * scale;
                if (causal) {
                    v = v_f32_sel_less_i32_b(ilanes + j0, lim, v, -1.0e30f);
                }
                mx = v_f32_max_b(mx, v);
            }
            const float64 row_max = g2m_max64(mx);

            float64 sum_e = 0.0f;
            for (int g = 0; g < NG; ++g) {
                const int j0 = g << 6;
                int5 sc = {j0, h, t, 0, 0};
                float64 v = v_f32_ld_tnsr_b(sc, scores_f32, SW_L0CS) * scale;
                float64 e = g2m_exp(v - row_max);
                if (causal) {
                    e = v_f32_sel_less_i32_b(ilanes + j0, lim, e, 0.0f);
                }
                sum_e += e;
            }
            const float64 inv_sum = g2m_recip(g2m_sum64(sum_e));

            for (int g = 0; g < NG; g += 2) {
                const int j0 = g << 6;
                int5 sc0 = {j0,      h, t, 0, 0};
                int5 sc1 = {j0 + 64, h, t, 0, 0};
                float64 v0 = v_f32_ld_tnsr_b(sc0, scores_f32, SW_L0CS) * scale;
                float64 v1 = v_f32_ld_tnsr_b(sc1, scores_f32, SW_L0CS) * scale;
                float64 e0 = g2m_exp(v0 - row_max) * inv_sum;
                float64 e1 = g2m_exp(v1 - row_max) * inv_sum;
                if (causal) {
                    e0 = v_f32_sel_less_i32_b(ilanes + j0,      lim, e0, 0.0f);
                    e1 = v_f32_sel_less_i32_b(ilanes + j0 + 64, lim, e1, 0.0f);
                }
                v_bf16_st_tnsr(sc0, probs_bf16, g2m_f32_pair_to_bf16_fast(e0, e1));
            }
        }
    }
}
