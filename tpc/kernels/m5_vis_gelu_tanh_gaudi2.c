// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Pixtral ViT tanh-approximated GELU (table-free, 0 VLM spill, non-aliasing).
// Tensors (dim 0 fastest): in_x bf16 [3072, M], out_x bf16 [3072, M].
// Index space: [24, M], split_dim=1, tpcs=24.
#include "m5_math_gaudi2.h"

void main(tensor in_x, tensor out_x)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const float k_sqrt_2_over_pi = 0.7978845608028654f;
    const float k_coeff = 0.044715f;

    for (int t = start[1]; t < end[1]; ++t) {
        for (int blk = start[0]; blk < end[0]; ++blk) {
            int5 c = {blk << 7, t, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, in_x, SW_L0CS));
            const float64 x1 = xf.v1;
            const float64 x2 = xf.v2;
            const float64 u1 = k_sqrt_2_over_pi * (x1 + k_coeff * x1 * x1 * x1);
            const float64 u2 = k_sqrt_2_over_pi * (x2 + k_coeff * x2 * x2 * x2);
            float64_pair_t op;
            op.v1 = 0.5f * x1 * (1.0f + m5_tanh(u1));
            op.v2 = 0.5f * x2 * (1.0f + m5_tanh(u2));
            v_bf16_st_tnsr(c, out_x, v_convert_f32_to_bf16_all_b(op));
        }
    }
}
