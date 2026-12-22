// SPDX-License-Identifier: Apache-2.0
// Mistral 5 LayerNorm (dim=D, D % 128 == 0, affine weight + bias, table-free, 0 VLM spill).
// Tensors (dim 0 fastest): x bf16 [D, T], w bf16 [D], b bf16 [D], out bf16 [D, T].
// Scalar param (SRF 0): eps (float, 1e-6f).
// Index space: [T].
#include "m5_math_gaudi2.h"

void main(tensor x, tensor w, tensor b, tensor out, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(out, 0);
    const int NB = D >> 7;
    const float inv_d = g2m_srecip((float)D);

    for (int t = start[0]; t < end[0]; ++t) {
        float64 s1 = 0.0f;
        for (int blk = 0; blk < NB; ++blk) {
            int5 c = {blk << 7, t, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, x));
            s1 += xf.v1 + xf.v2;
        }
        const float64 mean = g2m_sum64(s1) * inv_d;

        float64 s2 = 0.0f;
        for (int blk = 0; blk < NB; ++blk) {
            int5 c = {blk << 7, t, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, x));
            const float64 d1 = xf.v1 - mean;
            const float64 d2 = xf.v2 - mean;
            s2 = v_f32_mac_b(d1, d1, s2);
            s2 = v_f32_mac_b(d2, d2, s2);
        }
        const float64 var = g2m_sum64(s2) * inv_d;
        const float64 inv_std = g2m_rsqrt(var + eps);

        for (int blk = 0; blk < NB; ++blk) {
            const int d = blk << 7;
            int5 c = {d, t, 0, 0, 0};
            int5 wc = {d, 0, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, x));
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w, SW_L0CS));
            const float64_pair_t bf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, b, SW_L0CS));
            float64_pair_t op;
            op.v1 = v_f32_mac_b((xf.v1 - mean) * inv_std, wf.v1, bf.v1);
            op.v2 = v_f32_mac_b((xf.v2 - mean) * inv_std, wf.v2, bf.v2);
            v_bf16_st_tnsr(c, out, v_convert_f32_to_bf16_all_b(op));
        }
    }
}
