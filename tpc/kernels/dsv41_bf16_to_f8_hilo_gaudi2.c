// DSV4.1f 24-TPC One-Pass Hi+Lo Stacked Per-Token Exact /240.0 BF16 -> Natural FP8_143 Quantizer (0 spills).
// Encodes x[K, t, gr] into stacked [hi; lo] rows in x_out[K, 2*T, G]:
//   scale = max(amax, 1e-30f) / 240.0f
//   hi = fp8_143(x / scale),  lo = fp8_143((x / scale - hi) * 16.0f)  -> 7-bit BF16-equivalent mantissa!
//
// Tensors (TPC dim 0 fastest):
//   x_in    bf16 [K, T, G]      (K multiple of 256)
//   x_out   u8   [K, 2*T, G]    (natural FP8_143 stacked: rows [0..T-1]=hi, rows [T..2*T-1]=lo)
//   x_scale f32  [64, T, G]     (writes F32 scale at lane 0 of (t, gr))
// Index space: [T * G].
#include "g2m_math_gaudi2.h"

__local__ bfloat128 x_hilo_buf[48];  // 12 KiB VLM: caches up to K=6144 BF16 in 1 HBM read pass!

void main(tensor x_in, tensor x_out, tensor x_scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int K = get_dim_size(x_in, 0);
    const int T = get_dim_size(x_in, 1);
    const int NT = K >> 7;
    const int NK = K >> 8;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int gr = pp / T;
        const int t = pp - gr * T;

        bfloat128 bm0 = (bfloat128)0;
        bfloat128 bm1 = (bfloat128)0;
        int5 c0 = {0, t, gr, 0, 0};
        if (NT <= 48) {
            int5 c1 = {128, t, gr, 0, 0};
            int5 c2 = {256, t, gr, 0, 0};
            int5 c3 = {384, t, gr, 0, 0};
            int tile = 0;
#pragma loop_unroll(1)
            for (; tile + 4 <= NT; tile += 4) {
                const int d0 = tile << 7;
                c0[0] = d0; c1[0] = d0 + 128; c2[0] = d0 + 256; c3[0] = d0 + 384;
                const bfloat128 b0 = v_bf16_ld_tnsr_b(c0, x_in, SW_L0CS);
                const bfloat128 b1 = v_bf16_ld_tnsr_b(c1, x_in, SW_L0CS);
                const bfloat128 b2 = v_bf16_ld_tnsr_b(c2, x_in, SW_L0CS);
                const bfloat128 b3 = v_bf16_ld_tnsr_b(c3, x_in, SW_L0CS);
                x_hilo_buf[tile + 0] = b0;
                x_hilo_buf[tile + 1] = b1;
                x_hilo_buf[tile + 2] = b2;
                x_hilo_buf[tile + 3] = b3;
                bm0 = v_bf16_max_b(bm0, v_bf16_max_b(v_bf16_abs_b(b0), v_bf16_abs_b(b2)));
                bm1 = v_bf16_max_b(bm1, v_bf16_max_b(v_bf16_abs_b(b1), v_bf16_abs_b(b3)));
            }
            for (; tile < NT; ++tile) {
                c0[0] = tile << 7;
                const bfloat128 b0 = v_bf16_ld_tnsr_b(c0, x_in, SW_L0CS);
                x_hilo_buf[tile] = b0;
                bm0 = v_bf16_max_b(bm0, v_bf16_abs_b(b0));
            }
        } else {
#pragma loop_unroll(1)
            for (int tile = 0; tile < NT; ++tile) {
                c0[0] = tile << 7;
                const bfloat128 b0 = v_bf16_ld_tnsr_b(c0, x_in, SW_L0CS);
                bm0 = v_bf16_max_b(bm0, v_bf16_abs_b(b0));
            }
        }

        const float64_pair_t fbm = v_convert_bf16_to_f32_all_b(v_bf16_max_b(bm0, bm1));
        const float64 amax = g2m_max64(v_f32_max_b(fbm.v1, fbm.v2));
        const float64 scale_raw = v_f32_max_b(amax, 1.0e-30f) * (1.0f / 240.0f);
        const float64 inv = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 0.0f, g2m_recip(scale_raw));
        const float64 scale = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 1.0f, scale_raw);

        int5 sc = {0, t, gr, 0, 0};
        v_f32_st_tnsr(sc, x_scale, scale);

        int5 oc_hi = {0, t, gr, 0, 0};
        int5 oc_lo = {0, T + t, gr, 0, 0};
        if (NT <= 48) {
#pragma loop_unroll(2)
            for (int kb = 0; kb < NK; ++kb) {
                const int k0 = kb << 8;
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(x_hilo_buf[(kb << 1) + 0]);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(x_hilo_buf[(kb << 1) + 1]);
                const g2m_u8_pair_t hl = g2m_f32_quad_to_f8_143_hilo(f0.v1 * inv, f0.v2 * inv, f1.v1 * inv, f1.v2 * inv);
                oc_hi[0] = k0;
                oc_lo[0] = k0;
                v_u8_st_tnsr(oc_hi, x_out, hl.hi);
                v_u8_st_tnsr(oc_lo, x_out, hl.lo);
            }
        } else {
            int5 c1 = {128, t, gr, 0, 0};
#pragma loop_unroll(1)
            for (int kb = 0; kb < NK; ++kb) {
                const int k0 = kb << 8;
                c0[0] = k0;
                c1[0] = k0 + 128;
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, x_in, SW_L0CS));
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1, x_in, SW_L0CS));
                const g2m_u8_pair_t hl = g2m_f32_quad_to_f8_143_hilo(f0.v1 * inv, f0.v2 * inv, f1.v1 * inv, f1.v2 * inv);
                oc_hi[0] = k0;
                oc_lo[0] = k0;
                v_u8_st_tnsr(oc_hi, x_out, hl.hi);
                v_u8_st_tnsr(oc_lo, x_out, hl.lo);
            }
        }
    }
}
