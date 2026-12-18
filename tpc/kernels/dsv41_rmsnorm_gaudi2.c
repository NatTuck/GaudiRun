// DSV4.1f general BF16 RMSNorm (D % 128 == 0, eps=1e-20, in-place safe, table-free).
// Handles q_norm (D=1280), kv_norm (D=512), comp.norm (D=512), idx.k_norm (D=128), norm (D=5120).
//
// Tensors (TPC dim 0 fastest):
//   x  bf16 [D, T]
//   w  bf16 [D]
//   y  bf16 [D, T]   (may alias x)
// Index space: [T]. Params: eps (1e-20f).
#include "g2m_math_gaudi2.h"

void main(tensor x, tensor w, tensor y, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(x, 0);
    const int NT = D >> 7;
    const float inv_d = g2m_srecip((float)D);

    for (int t = start[0]; t < end[0]; ++t) {
        float64 ss0 = 0.0f, ss1 = 0.0f;
        for (int tile = 0; tile < NT; ++tile) {
            int5 xc = {tile << 7, t, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x));
            ss0 = v_f32_mac_b(xf.v1, xf.v1, ss0);
            ss1 = v_f32_mac_b(xf.v2, xf.v2, ss1);
        }
        const float64 r = g2m_rsqrt(g2m_sum64(ss0 + ss1) * inv_d + eps);
        for (int tile = 0; tile < NT; ++tile) {
            const int d0 = tile << 7;
            int5 xc = {d0, t, 0, 0, 0};
            int5 wc = {d0, 0, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x));
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w));
            float64_pair_t out_p;
            out_p.v1 = (xf.v1 * r) * wf.v1;
            out_p.v2 = (xf.v2 * r) * wf.v2;
            v_bf16_st_tnsr(xc, y, v_convert_f32_to_bf16_all_b(out_p));
        }
    }
}
