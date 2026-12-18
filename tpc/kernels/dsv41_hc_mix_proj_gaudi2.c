// DSV4.1f Batched BM=6 Pre-Interleaved Weight-Reused Hyper-Connections mixes projection (table-free, zero-spill, exact FP32):
//   mixes[r, t] = dot(h_flat[t], hc_fn[r]) * rsqrt(mean(h_flat[t]^2) + eps)
// Reuses each 2.0 MiB [even64, odd64] pre-interleaved hc_fn row across up to 6 tokens in registers (0 g2m_nat_to_eo!).
//
// Tensors (TPC dim 0 fastest):
//   h      bf16 [20480, T]     (alias of h [5120, 4, T])
//   hc_fn  f32  [20480, 24]    (raw checkpoint F32 [24, 20480], dim 0 = 20480 natural order!)
//   mixes  f32  [24, T]
// Index space: [24 * ((T + 5) / 6)] (100% 24-TPC utilization at T=1 AND T=6..48!). Params: eps (1e-20f).
#include "g2m_math_gaudi2.h"

void main(tensor h, tensor hc_fn, tensor mixes, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(hc_fn, 0);   // 20480
    const int T = get_dim_size(h, 1);
    const int NT = D >> 7;                  // 160 chunks of 128 elements
    const int n_tb = (T + 5) / 6;
    const float inv_d = g2m_srecip((float)D);

    int r = start[0] / n_tb;
    int tb = start[0] - r * n_tb;
    for (int pp = start[0]; pp < end[0]; ++pp) {
        if (r >= 24) break;
        const int t0 = tb * 6;
        const int m_cnt = (T - t0 >= 6) ? 6 : (T - t0);
        if (m_cnt <= 0) { if (++tb == n_tb) { tb = 0; ++r; } continue; }

        if (m_cnt == 1) {
            float64 dot0 = 0.0f, dot1 = 0.0f;
            float64 ss0 = 0.0f, ss1 = 0.0f;
#pragma loop_unroll(1)
            for (int tile = 0; tile < NT; ++tile) {
                const int d0 = tile << 7;
                int5 hc = {d0, t0, 0, 0, 0};
                int5 fc0 = {d0, r, 0, 0, 0};
                int5 fc1 = {d0 + 64, r, 0, 0, 0};
                const float64_pair_t hv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h));
                const float64 fv1 = v_f32_ld_tnsr_b(fc0, hc_fn, SW_L0CS);
                const float64 fv2 = v_f32_ld_tnsr_b(fc1, hc_fn, SW_L0CS);
                dot0 = v_f32_mac_b(hv.v1, fv1, dot0);
                dot1 = v_f32_mac_b(hv.v2, fv2, dot1);
                ss0 = v_f32_mac_b(hv.v1, hv.v1, ss0);
                ss1 = v_f32_mac_b(hv.v2, hv.v2, ss1);
            }
            const float64 out_v = g2m_sum64(dot0 + dot1) * g2m_rsqrt(g2m_sum64(ss0 + ss1) * inv_d + eps);
            int5 oc = {r, t0, 0, 0, 0};
            v_f32_st_tnsr_partial(oc, mixes, out_v, 0, 0);
        } else if (m_cnt <= 3) {
            const int t1 = (m_cnt >= 2) ? (t0 + 1) : t0;
            const int t2 = (m_cnt >= 3) ? (t0 + 2) : t0;
            float64 d0a = 0.0f, d1a = 0.0f, d2a = 0.0f;
            float64 s0a = 0.0f, s1a = 0.0f, s2a = 0.0f;
            for (int tile = 0; tile < NT; ++tile) {
                const int d0 = tile << 7;
                int5 fc0 = {d0, r, 0, 0, 0};
                int5 fc1 = {d0 + 64, r, 0, 0, 0};
                const float64 fv1 = v_f32_ld_tnsr_b(fc0, hc_fn, SW_L0CS);
                const float64 fv2 = v_f32_ld_tnsr_b(fc1, hc_fn, SW_L0CS);
                int5 hc = {d0, t0, 0, 0, 0};
                { const float64_pair_t hv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h));
                  d0a = v_f32_mac_b(hv.v2, fv2, v_f32_mac_b(hv.v1, fv1, d0a));
                  s0a = v_f32_mac_b(hv.v2, hv.v2, v_f32_mac_b(hv.v1, hv.v1, s0a)); }
                hc[1] = t1;
                { const float64_pair_t hv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h));
                  d1a = v_f32_mac_b(hv.v2, fv2, v_f32_mac_b(hv.v1, fv1, d1a));
                  s1a = v_f32_mac_b(hv.v2, hv.v2, v_f32_mac_b(hv.v1, hv.v1, s1a)); }
                if (m_cnt >= 3) {
                    hc[1] = t2;
                    const float64_pair_t hv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h));
                    d2a = v_f32_mac_b(hv.v2, fv2, v_f32_mac_b(hv.v1, fv1, d2a));
                    s2a = v_f32_mac_b(hv.v2, hv.v2, v_f32_mac_b(hv.v1, hv.v1, s2a));
                }
            }
            int5 oc = {r, t0, 0, 0, 0};
            v_f32_st_tnsr_partial(oc, mixes, g2m_sum64(d0a) * g2m_rsqrt(g2m_sum64(s0a) * inv_d + eps), 0, 0);
            if (m_cnt >= 2) { oc[1] = t1; v_f32_st_tnsr_partial(oc, mixes, g2m_sum64(d1a) * g2m_rsqrt(g2m_sum64(s1a) * inv_d + eps), 0, 0); }
            if (m_cnt >= 3) { oc[1] = t2; v_f32_st_tnsr_partial(oc, mixes, g2m_sum64(d2a) * g2m_rsqrt(g2m_sum64(s2a) * inv_d + eps), 0, 0); }
        } else {
            // 4..6 tokens (exact match for K=6 verify, B=4, B=8, T=12, 24, 40, 48 -> 6x weight reuse, 16 VRFs, ZERO spills!)
            const int t1 = t0 + 1, t2 = t0 + 2, t3 = t0 + 3;
            const int t4 = (m_cnt >= 5) ? (t0 + 4) : t3;
            const int t5 = (m_cnt >= 6) ? (t0 + 5) : t4;
            float64 d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f, d4a = 0.0f, d5a = 0.0f;
            float64 s0a = 0.0f, s1a = 0.0f, s2a = 0.0f, s3a = 0.0f, s4a = 0.0f, s5a = 0.0f;
#pragma loop_unroll(1)
            for (int tile = 0; tile < NT; ++tile) {
                const int d0 = tile << 7;
                int5 fc0 = {d0, r, 0, 0, 0};
                int5 fc1 = {d0 + 64, r, 0, 0, 0};
                const float64 fv1 = v_f32_ld_tnsr_b(fc0, hc_fn, SW_L0CS);
                const float64 fv2 = v_f32_ld_tnsr_b(fc1, hc_fn, SW_L0CS);
                int5 hc = {d0, t0, 0, 0, 0};
#define HC_ACC(TI, DA, SA) do { \
                    hc[1] = (TI); \
                    const float64_pair_t hv_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h)); \
                    (DA) = v_f32_mac_b(hv_.v2, fv2, v_f32_mac_b(hv_.v1, fv1, (DA))); \
                    (SA) = v_f32_mac_b(hv_.v2, hv_.v2, v_f32_mac_b(hv_.v1, hv_.v1, (SA))); \
                } while (0)
                HC_ACC(t0, d0a, s0a);
                HC_ACC(t1, d1a, s1a);
                HC_ACC(t2, d2a, s2a);
                HC_ACC(t3, d3a, s3a);
                HC_ACC(t4, d4a, s4a);
                HC_ACC(t5, d5a, s5a);
#undef HC_ACC
            }
            int5 oc = {r, t0, 0, 0, 0};
            v_f32_st_tnsr_partial(oc, mixes, g2m_sum64(d0a) * g2m_rsqrt(g2m_sum64(s0a) * inv_d + eps), 0, 0);
            oc[1] = t1; v_f32_st_tnsr_partial(oc, mixes, g2m_sum64(d1a) * g2m_rsqrt(g2m_sum64(s1a) * inv_d + eps), 0, 0);
            oc[1] = t2; v_f32_st_tnsr_partial(oc, mixes, g2m_sum64(d2a) * g2m_rsqrt(g2m_sum64(s2a) * inv_d + eps), 0, 0);
            oc[1] = t3; v_f32_st_tnsr_partial(oc, mixes, g2m_sum64(d3a) * g2m_rsqrt(g2m_sum64(s3a) * inv_d + eps), 0, 0);
            if (m_cnt >= 5) { oc[1] = t4; v_f32_st_tnsr_partial(oc, mixes, g2m_sum64(d4a) * g2m_rsqrt(g2m_sum64(s4a) * inv_d + eps), 0, 0); }
            if (m_cnt >= 6) { oc[1] = t5; v_f32_st_tnsr_partial(oc, mixes, g2m_sum64(d5a) * g2m_rsqrt(g2m_sum64(s5a) * inv_d + eps), 0, 0); }
        }
        if (++tb == n_tb) { tb = 0; ++r; }
    }
}
