// DSV4.1f Final hc_pre + RMSNorm (exact match to model.py:1268-1269).
//   h_norm[d, t] = RMSNorm(bf16(sum_{c=0..3} pre_mix[c, t] * h[d, c, t]), norm_w[d], eps=1e-20)
//
// Tensors (TPC dim 0 fastest):
//   h        bf16 [5120, 4, T]
//   pre_mix  f32  [4, T]
//   norm_w   bf16 [5120]
//   h_norm   bf16 [5120, T]
// Index space: [T]. Params: eps (1e-20f).
#include "g2m_math_gaudi2.h"

void main(tensor h, tensor pre_mix, tensor norm_w, tensor h_norm, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(h, 0);  // 5120
    const int NT = D >> 7;             // 40
    const float inv_d = g2m_srecip((float)D);

    for (int t = start[0]; t < end[0]; ++t) {
        int5 pic = {0, t, 0, 0, 0};
        const float p0 = s_f32_ld_g((__global__ float*)gen_addr(pic, pre_mix)); pic[0] = 1;
        const float p1 = s_f32_ld_g((__global__ float*)gen_addr(pic, pre_mix)); pic[0] = 2;
        const float p2 = s_f32_ld_g((__global__ float*)gen_addr(pic, pre_mix)); pic[0] = 3;
        const float p3 = s_f32_ld_g((__global__ float*)gen_addr(pic, pre_mix));

        bfloat128 buf[40];
        const int NT_CH = NT >> 2;
        float64 ss_tot = 0.0f;
#pragma loop_unroll(1)
        for (int ch = 0; ch < 4; ++ch) {
            const int tile_beg = ch * NT_CH;
            const int tile_end = tile_beg + NT_CH;
            float64 ss0 = 0.0f, ss1 = 0.0f;
#pragma loop_unroll(1)
            for (int tile = tile_beg; tile < tile_end; ++tile) {
                const int d0 = tile << 7;
                int5 hc = {d0, 0, t, 0, 0};
                const float64_pair_t h0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h, SW_L0CS)); hc[1] = 1;
                const float64_pair_t h1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h, SW_L0CS)); hc[1] = 2;
                const float64_pair_t h2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h, SW_L0CS)); hc[1] = 3;
                const float64_pair_t h3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h, SW_L0CS));
                float64_pair_t s;
                s.v1 = v_f32_mac_b(h3.v1, p3, v_f32_mac_b(h2.v1, p2, v_f32_mac_b(h1.v1, p1, h0.v1 * p0)));
                s.v2 = v_f32_mac_b(h3.v2, p3, v_f32_mac_b(h2.v2, p2, v_f32_mac_b(h1.v2, p1, h0.v2 * p0)));
                const bfloat128 xb = v_convert_f32_to_bf16_all_b(s);
                buf[tile] = xb;
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb);
                ss0 = v_f32_mac_b(xf.v1, xf.v1, ss0);
                ss1 = v_f32_mac_b(xf.v2, xf.v2, ss1);
            }
            ss_tot = ss_tot + (ss0 + ss1);
        }
        const float64 r = g2m_rsqrt(g2m_sum64(ss_tot) * inv_d + eps);
        for (int tile = 0; tile < NT; ++tile) {
            const int d0 = tile << 7;
            int5 xc = {d0, t, 0, 0, 0};
            int5 wc = {d0, 0, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(buf[tile]);
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w));
            float64_pair_t y;
            y.v1 = (xf.v1 * r) * wf.v1;
            y.v2 = (xf.v2 * r) * wf.v2;
            v_bf16_st_tnsr(xc, h_norm, v_convert_f32_to_bf16_all_b(y));
        }
    }
}
