// SPDX-License-Identifier: Apache-2.0
// Mistral 5 RMSNorm + fused FP8_143 dynamic quantizer (LUT-free, 0 st_g, 0/0 VLM spill).
// Writes BF16 out_bf16 AND natural FP8_143 out_f8 + per-token out_sc.
// Pass 1 streams x/norm_w (SW_L0CS) accumulating sum(x^2) and max(|x * w|) for the exact scale.
// Pass 2 emits 256 elements per iteration (two bf16 blocks) plus the fused FP8_143 pack.
// Tensors (dim 0 fastest):
//   x          bf16 [H, T]
//   norm_w     bf16 [H]
//   out_bf16   bf16 [H, T]
//   out_f8     u8   [H, T]
//   out_sc     f32  [T]
// Scalar param (SRF 0): eps (float).
// Index space: [T].
#include "m5_math_gaudi2.h"

__local__ volatile int m5_rnf8_z[1];

void main(tensor x, tensor norm_w, tensor out_bf16, tensor out_f8, tensor out_sc, float eps)
{
    m5_rnf8_z[0] = 0;

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(out_bf16, 0);
    const int NB = H >> 7;   // 3072 / 128 = 24
    const int NB2 = H >> 8;  // 3072 / 256 = 12
    const float inv_h = ink_srecip((float)H);

    for (int t = start[0]; t < end[0]; ++t) {
        float64 sq = 0.0f;
        float64 amax_raw = 0.0f;
        #pragma loop_unroll(1)
        for (int b = 0; b < NB; ++b) {
            const int d = b << 7;
            int5 c0 = {d, t, 0, 0, 0};
            int5 wc = {d, 0, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, x, SW_L0CS));
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w, SW_L0CS));
            sq = v_f32_mac_b(xf.v1, xf.v1, sq);
            sq = v_f32_mac_b(xf.v2, xf.v2, sq);
            amax_raw = v_f32_max_b(amax_raw, v_f32_max_b(v_f32_abs_b(xf.v1 * wf.v1), v_f32_abs_b(xf.v2 * wf.v2)));
        }
        const float64 inv_rms = m5_rsqrt64(m5_r_sum64(sq) * inv_h + eps);
        const float64 amax = m5_r_max64(amax_raw) * inv_rms;
        const g2m_pot_scale_t ps = g2m_exact_scale_from_amax(amax);
        int5 sc_c = {t, 0, 0, 0, 0};
        v_f32_st_tnsr_partial(sc_c, out_sc, ps.scale, 0, 0);

        #pragma loop_unroll(1)
        for (int b2 = 0; b2 < NB2 + m5_rnf8_z[0]; ++b2) {
            const int d0 = b2 << 8;
            bfloat128 b0, b1;
            {
                int5 c0 = {d0, t, 0, 0, 0};
                int5 wc = {d0, 0, 0, 0, 0};
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, x, SW_L0CS));
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w, SW_L0CS));
                float64_pair_t op = {(xf.v1 * inv_rms) * wf.v1, (xf.v2 * inv_rms) * wf.v2};
                b0 = v_convert_f32_to_bf16_all_b(op);
                v_bf16_st_tnsr(c0, out_bf16, b0);
            }
            m5_rnf8_z[0] = 0;
            {
                const int d1 = d0 + 128;
                int5 c1 = {d1, t, 0, 0, 0};
                int5 wc = {d1, 0, 0, 0, 0};
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1, x, SW_L0CS));
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w, SW_L0CS));
                float64_pair_t op = {(xf.v1 * inv_rms) * wf.v1, (xf.v2 * inv_rms) * wf.v2};
                b1 = v_convert_f32_to_bf16_all_b(op);
                v_bf16_st_tnsr(c1, out_bf16, b1);
            }
            int5 oc = {d0, t, 0, 0, 0};
            v_u8_st_tnsr(oc, out_f8, g2m_bf16_pair_to_f8_143_fast_sub(b0 * ps.inv_bf16, b1 * ps.inv_bf16));
        }
    }
}
