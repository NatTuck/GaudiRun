// DSV4.1f Fused Split-K F32 Reduction + BF16 Rounding + RMSNorm (zero shuffles, table-free).
// Consumes `part f32 [D, K_split, T]` written by dsv41_mxfp8_gemv_sk_gaudi2 (each 128-elem half stored as [v1(64), v2(64)]),
// sums over K_split, rounds to BF16 (matching exact GEMV -> BF16 -> RMSNorm semantics), and applies RMSNorm with `w`!
//
// Tensors (TPC dim 0 fastest):
//   part f32  [D, K_split, T]   (D = 1280 for q_norm or 512 for kv_norm; D % 256 == 0)
//   w    bf16 [D]
//   y    bf16 [D, T]
// Index space: [T]. Params: eps (1e-20f).
#include "g2m_math_gaudi2.h"

void main(tensor part, tensor w, tensor y, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(part, 0);
    const int KS = get_dim_size(part, 1);
    const int NT = D >> 7;  // D / 128 (10 for q_norm, 4 for kv_norm)
    const float inv_d = g2m_srecip((float)D);

    for (int t = start[0]; t < end[0]; ++t) {
        // Store BF16-rounded reduced tiles in VLM (<= 16 tiles = 4 KiB) to avoid HBM store-to-load race on y!
        bfloat128 buf[16];
        float64 ss0 = 0.0f, ss1 = 0.0f;
        for (int tile = 0; tile < NT; ++tile) {
            const int d0 = tile << 7;
            float64_pair_t acc = {0};
            for (int ks = 0; ks < KS; ++ks) {
                int5 pc = {d0, ks, t, 0, 0};
                acc.v1 += v_f32_ld_tnsr_b(pc, part, SW_L0CS);
                pc[0] = d0 + 64;
                acc.v2 += v_f32_ld_tnsr_b(pc, part, SW_L0CS);
            }
            // Match exact BF16 round between GEMV and RMSNorm
            const bfloat128 xb = v_convert_f32_to_bf16_all_b(acc);
            buf[tile] = xb;
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb);
            ss0 = v_f32_mac_b(xf.v1, xf.v1, ss0);
            ss1 = v_f32_mac_b(xf.v2, xf.v2, ss1);
        }
        const float64 r = g2m_rsqrt(g2m_sum64(ss0 + ss1) * inv_d + eps);
        for (int tile = 0; tile < NT; ++tile) {
            const int d0 = tile << 7;
            int5 yc = {d0, t, 0, 0, 0};
            int5 wc = {d0, 0, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(buf[tile]);
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w));
            float64_pair_t out_p;
            out_p.v1 = (xf.v1 * r) * wf.v1;
            out_p.v2 = (xf.v2 * r) * wf.v2;
            v_bf16_st_tnsr(yc, y, v_convert_f32_to_bf16_all_b(out_p));
        }
    }
}
