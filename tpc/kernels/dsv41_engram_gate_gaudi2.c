// DSV4.1f Engram gated residual injection (layers 1 & 14, exact match to model.py:354-365, table-free).
//   rstd = rsqrt(mean(h^2) + eps) * rsqrt(mean(k^2) + eps)
//   dot  = sum(h * qk_w * k) * rstd * (5120^-0.5)
//   gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))
//   h_out[c] = bf16(h[c] + gate * val)
//
// Tensors (TPC dim 0 fastest):
//   h     bf16 [5120, 4, T]    (in-place safe if h_out aliases h)
//   kv_e  bf16 [25600, T]      ([0..20480) = key [5120, 4], [20480..25600) = val [5120])
//   qk_w  f32  [5120, 4]       (premultiplied q_weight * k_weight in natural F32 order)
//   h_out bf16 [5120, 4, T]
// Index space: [4 * T] (1 point per (hc_copy, token)). Params: eps (1e-20f).
#include "g2m_math_gaudi2.h"

void main(tensor h, tensor kv_e, tensor qk_w, tensor h_out, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(h, 0);                // 5120
    const int NT = D >> 7;                           // 40 chunks of 128 bf16
    const float inv_d = g2m_srecip((float)D);
    const float inv_sqrt_d = 0.013975424859373686f;  // 5120^-0.5

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp >> 2;
        const int c = pp & 3;
        const int k_base = c * D;
        const int v_base = 4 * D;

        float64 sh0 = 0.0f, sh1 = 0.0f;
        float64 sk0 = 0.0f, sk1 = 0.0f;
        float64 dt0 = 0.0f, dt1 = 0.0f;

        for (int tile = 0; tile < NT; ++tile) {
            const int d0 = tile << 7;
            int5 hc = {d0, c, t, 0, 0};
            int5 kc = {k_base + d0, t, 0, 0, 0};
            int5 wc0 = {d0, c, 0, 0, 0};
            int5 wc1 = {d0 + 64, c, 0, 0, 0};

            const float64_pair_t hv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h));
            const float64_pair_t kv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(kc, kv_e));
            const float64_pair_t wv = g2m_nat_to_eo(v_f32_ld_tnsr_b(wc0, qk_w), v_f32_ld_tnsr_b(wc1, qk_w));

            sh0 = v_f32_mac_b(hv.v1, hv.v1, sh0);
            sh1 = v_f32_mac_b(hv.v2, hv.v2, sh1);
            sk0 = v_f32_mac_b(kv.v1, kv.v1, sk0);
            sk1 = v_f32_mac_b(kv.v2, kv.v2, sk1);
            dt0 = v_f32_mac_b(hv.v1 * wv.v1, kv.v1, dt0);
            dt1 = v_f32_mac_b(hv.v2 * wv.v2, kv.v2, dt1);
        }

        const float64 rstd_h = g2m_rsqrt(g2m_sum64(sh0 + sh1) * inv_d + eps);
        const float64 rstd_k = g2m_rsqrt(g2m_sum64(sk0 + sk1) * inv_d + eps);
        const float64 dot = g2m_sum64(dt0 + dt1) * (rstd_h * rstd_k) * inv_sqrt_d;
        const float64 mag = g2m_sqrt(v_f32_max_b(v_f32_abs_b(dot), 1.0e-6f));
        const float64 signed_mag = v_f32_sel_less_f32_b(dot, 0.0f, -mag, mag);
        const float64 gate = g2m_sigmoid(signed_mag);

        for (int tile = 0; tile < NT; ++tile) {
            const int d0 = tile << 7;
            int5 hc = {d0, c, t, 0, 0};
            int5 vc = {v_base + d0, t, 0, 0, 0};
            const float64_pair_t hv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h));
            const float64_pair_t vv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(vc, kv_e));
            float64_pair_t out_p;
            out_p.v1 = v_f32_mac_b(vv.v1, gate, hv.v1);
            out_p.v2 = v_f32_mac_b(vv.v2, gate, hv.v2);
            v_bf16_st_tnsr(hc, h_out, v_convert_f32_to_bf16_all_b(out_p));
        }
    }
}
