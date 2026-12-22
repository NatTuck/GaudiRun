// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Wide-Residual Read + RMSNorm + fused FP8_143 dynamic quantizer (LUT-free, 0 st_g, 0/0 VLM spill).
// Writes BF16 out_bf16 (for gdp_db) AND natural FP8_143 out_f8 + per-token out_sc (for gdp_qkvg_f8 / sh_w1_f8 / dense_w1_f8).
// Tensors (dim 0 fastest):
//   streams    bf16 [3*H=9216, T]
//   read_logit f32  [3]
//   norm_w     bf16 [H=3072]
//   out_bf16   bf16 [H=3072, T]
//   out_f8     u8   [H=3072, T]
//   out_sc     f32  [T]
// Scalar param (SRF 0): eps (float).
// Index space: [T].
#include "m5_math_gaudi2.h"

__local__ volatile int m5_wrnf8_z[1];

void main(tensor streams, tensor read_logit, tensor norm_w, tensor out_bf16, tensor out_f8, tensor out_sc, float eps)
{
    m5_wrnf8_z[0] = 0;

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(out_bf16, 0);
    const int NB = H >> 7;   // 3072 / 128 = 24
    const int NB2 = H >> 8;  // 3072 / 256 = 12

    int5 lc = {0, 0, 0, 0, 0};
    const float f0 = m5_s_bf16_round(m5_s_sigmoid(s_f32_ld_g((__global__ float*)gen_addr(lc, read_logit))));
    lc[0] = 1;
    const float f1 = m5_s_bf16_round(m5_s_sigmoid(s_f32_ld_g((__global__ float*)gen_addr(lc, read_logit))));
    lc[0] = 2;
    const float f2 = m5_s_bf16_round(m5_s_sigmoid(s_f32_ld_g((__global__ float*)gen_addr(lc, read_logit))));
    const float64 vf0 = (float64)f0, vf1 = (float64)f1, vf2 = (float64)f2;
    const float inv_h = ink_srecip((float)H);

    for (int t = start[0]; t < end[0]; ++t) {
        float64 sq = 0.0f;
        float64 amax_raw = 0.0f;
        #pragma loop_unroll(1)
        for (int b = 0; b < NB; ++b) {
            const int d = b << 7;
            int5 c0 = {d,         t, 0, 0, 0};
            int5 c1 = {d + H,     t, 0, 0, 0};
            int5 c2 = {d + 2 * H, t, 0, 0, 0};
            int5 wc = {d,         0, 0, 0, 0};
            const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, streams, SW_L0CS));
            const float64_pair_t x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1, streams, SW_L0CS));
            const float64_pair_t x2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c2, streams, SW_L0CS));
            float64_pair_t mp;
            mp.v1 = v_f32_mac_b(x2.v1, vf2, v_f32_mac_b(x1.v1, vf1, x0.v1 * vf0));
            mp.v2 = v_f32_mac_b(x2.v2, vf2, v_f32_mac_b(x1.v2, vf1, x0.v2 * vf0));
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(mp));
            sq = v_f32_mac_b(mf.v1, mf.v1, sq);
            sq = v_f32_mac_b(mf.v2, mf.v2, sq);
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w, SW_L0CS));
            amax_raw = v_f32_max_b(amax_raw, v_f32_max_b(v_f32_abs_b(mf.v1 * wf.v1), v_f32_abs_b(mf.v2 * wf.v2)));
        }
        const float64 inv_rms = m5_rsqrt64(m5_r_sum64(sq) * inv_h + eps);
        const float64 amax = m5_r_max64(amax_raw) * inv_rms;
        const g2m_pot_scale_t ps = g2m_exact_scale_from_amax(amax);
        int5 sc_c = {t, 0, 0, 0, 0};
        v_f32_st_tnsr_partial(sc_c, out_sc, ps.scale, 0, 0);

        #pragma loop_unroll(1)
        for (int b2 = 0; b2 < NB2 + m5_wrnf8_z[0]; ++b2) {
            const int d0 = b2 << 8;
            bfloat128 b0, b1;
            {
                int5 c0 = {d0,         t, 0, 0, 0};
                int5 c1 = {d0 + H,     t, 0, 0, 0};
                int5 c2 = {d0 + 2 * H, t, 0, 0, 0};
                int5 wc = {d0,         0, 0, 0, 0};
                const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, streams, SW_L0CS));
                const float64_pair_t x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1, streams, SW_L0CS));
                const float64_pair_t x2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c2, streams, SW_L0CS));
                float64_pair_t mp;
                mp.v1 = v_f32_mac_b(x2.v1, vf2, v_f32_mac_b(x1.v1, vf1, x0.v1 * vf0));
                mp.v2 = v_f32_mac_b(x2.v2, vf2, v_f32_mac_b(x1.v2, vf1, x0.v2 * vf0));
                const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(mp));
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w, SW_L0CS));
                float64_pair_t op = {(mf.v1 * inv_rms) * wf.v1, (mf.v2 * inv_rms) * wf.v2};
                b0 = v_convert_f32_to_bf16_all_b(op);
                v_bf16_st_tnsr(c0, out_bf16, b0);
            }
            m5_wrnf8_z[0] = 0;
            {
                const int d1 = d0 + 128;
                int5 c0 = {d1,         t, 0, 0, 0};
                int5 c1 = {d1 + H,     t, 0, 0, 0};
                int5 c2 = {d1 + 2 * H, t, 0, 0, 0};
                int5 wc = {d1,         0, 0, 0, 0};
                const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, streams, SW_L0CS));
                const float64_pair_t x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1, streams, SW_L0CS));
                const float64_pair_t x2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c2, streams, SW_L0CS));
                float64_pair_t mp;
                mp.v1 = v_f32_mac_b(x2.v1, vf2, v_f32_mac_b(x1.v1, vf1, x0.v1 * vf0));
                mp.v2 = v_f32_mac_b(x2.v2, vf2, v_f32_mac_b(x1.v2, vf1, x0.v2 * vf0));
                const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(mp));
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w, SW_L0CS));
                float64_pair_t op = {(mf.v1 * inv_rms) * wf.v1, (mf.v2 * inv_rms) * wf.v2};
                b1 = v_convert_f32_to_bf16_all_b(op);
                v_bf16_st_tnsr(c0, out_bf16, b1);
            }
            int5 oc = {d0, t, 0, 0, 0};
            v_u8_st_tnsr(oc, out_f8, g2m_bf16_pair_to_f8_143_fast_sub(b0 * ps.inv_bf16, b1 * ps.inv_bf16));
        }
    }
}
