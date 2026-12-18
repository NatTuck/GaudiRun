// DSV4.1f Fused FP8_143 Per-Channel + Per-Token Rescale (optional Hi+Lo) + RMSNorm + Optional FP8_143 Quantizer (0 spills!).
// Consumes wq_a or wkv Direct FP8_143 MME output x[D, hm_in*T], recomposes Hi+Lo (0.0625f), applies (c_scale * x_scale_in),
// computes RMSNorm(eps=1e-20) -> BF16 y[D, T] (in-place safe if y aliases x), and optionally quantizes y directly from VLM
// into x_out[D, hm_out*T] + x_scale_out[64, T] (eliminating standalone rescale & quantize kernels!).
//
// Tensors (TPC dim 0 fastest):
//   x           bf16 [D, hm_in * T]   (D <= 5120, D % 256 == 0: 1280 for wq_a, 512 for wkv)
//   c_scale     f32  [D]              (pre-interleaved [even 64, odd 64] per 128 cols from dsv41_mxfp8_deq_f8_pc)
//   x_scale_in  f32  [64, T]          (lane 0 = dynamic scale of input activation x_norm)
//   w           bf16 [D]              (q_norm or kv_norm weight)
//   y           bf16 [D, T]           (may alias x)
//   x_out       u8   [D, hm_out * T]  (written only if quant_out != 0; pass dummy otherwise)
//   x_scale_out f32  [64, T]          (written only if quant_out != 0; pass dummy otherwise)
// Index space: [T].
// Params: eps (1e-20f), flags (bit0=in_hilo, bit1=quant_out, bit2=out_hilo).
#include "g2m_math_gaudi2.h"

__local__ bfloat128 rn_buf[40];

void main(tensor x, tensor c_scale, tensor x_scale_in, tensor w, tensor y,
          tensor x_out, tensor x_scale_out, float eps, int flags)
{
    const int in_hilo   = flags & 1;
    const int quant_out = (flags >> 1) & 1;
    const int out_hilo  = (flags >> 2) & 1;
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(y, 0);
    const int T = get_dim_size(y, 1);
    const int NT = D >> 7;
    const int NK = D >> 8;
    const float inv_d = g2m_srecip((float)D);

    for (int t = start[0]; t < end[0]; ++t) {
        int5 sxic = {0, t, 0, 0, 0};
        const float64 sx_in = (float64)s_f32_ld_g((__global__ float*)gen_addr(sxic, x_scale_in));

        float64 ss0 = 0.0f, ss1 = 0.0f;
#pragma loop_unroll(1)
        for (int tile = 0; tile < NT; ++tile) {
            const int d0 = tile << 7;
            int5 xc = {d0, t, 0, 0, 0};
            float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x, SW_L0CS));
            if (in_hilo) {
                int5 xlc = {d0, T + t, 0, 0, 0};
                const float64_pair_t xl = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xlc, x, SW_L0CS));
                xf.v1 = v_f32_mac_b(xl.v1, 0.0625f, xf.v1);
                xf.v2 = v_f32_mac_b(xl.v2, 0.0625f, xf.v2);
            }
            int5 cs0 = {d0, 0, 0, 0, 0};
            int5 cs1 = {d0 + 64, 0, 0, 0, 0};
            const float64 fc0 = v_f32_ld_tnsr_b(cs0, c_scale) * sx_in;
            const float64 fc1 = v_f32_ld_tnsr_b(cs1, c_scale) * sx_in;
            xf.v1 *= fc0;
            xf.v2 *= fc1;
            const bfloat128 xb = v_convert_f32_to_bf16_all_b(xf);
            rn_buf[tile] = xb;
            const float64_pair_t xbf = v_convert_bf16_to_f32_all_b(xb);
            ss0 = v_f32_mac_b(xbf.v1, xbf.v1, ss0);
            ss1 = v_f32_mac_b(xbf.v2, xbf.v2, ss1);
        }
        const float64 r = g2m_rsqrt(g2m_sum64(ss0 + ss1) * inv_d + eps);

        float64 vmax0 = 0.0f, vmax1 = 0.0f;
#pragma loop_unroll(1)
        for (int tile = 0; tile < NT; ++tile) {
            const int d0 = tile << 7;
            int5 yc = {d0, t, 0, 0, 0};
            int5 wc = {d0, 0, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(rn_buf[tile]);
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w));
            float64_pair_t out_p;
            out_p.v1 = (xf.v1 * r) * wf.v1;
            out_p.v2 = (xf.v2 * r) * wf.v2;
            const bfloat128 yb = v_convert_f32_to_bf16_all_b(out_p);
            v_bf16_st_tnsr(yc, y, yb);
            if (quant_out) {
                rn_buf[tile] = yb;
                const float64_pair_t yf = v_convert_bf16_to_f32_all_b(yb);
                vmax0 = v_f32_max_b(vmax0, v_f32_abs_b(yf.v1));
                vmax1 = v_f32_max_b(vmax1, v_f32_abs_b(yf.v2));
            }
        }

        if (!quant_out) continue;

        const float64 amax = g2m_max64(v_f32_max_b(vmax0, vmax1));
        if (out_hilo) {
            const float64 scale_raw = v_f32_max_b(amax, 1.0e-30f) * (1.0f / 240.0f);
            const float64 inv = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 0.0f, g2m_recip(scale_raw));
            const float64 scale = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 1.0f, scale_raw);
            int5 sc = {0, t, 0, 0, 0};
            v_f32_st_tnsr(sc, x_scale_out, scale);

            int5 oc_hi = {0, t, 0, 0, 0};
            int5 oc_lo = {0, T + t, 0, 0, 0};
#pragma loop_unroll(1)
            for (int kb = 0; kb < NK; ++kb) {
                const int k0 = kb << 8;
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(rn_buf[(kb << 1) + 0]);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(rn_buf[(kb << 1) + 1]);
                const g2m_u8_pair_t hl = g2m_f32_quad_to_f8_143_hilo(f0.v1 * inv, f0.v2 * inv, f1.v1 * inv, f1.v2 * inv);
                oc_hi[0] = k0;
                oc_lo[0] = k0;
                v_u8_st_tnsr(oc_hi, x_out, hl.hi);
                v_u8_st_tnsr(oc_lo, x_out, hl.lo);
            }
        } else {
            const g2m_pot_scale_t ps = g2m_exact_scale_from_amax(amax);
            int5 sc = {0, t, 0, 0, 0};
            v_f32_st_tnsr(sc, x_scale_out, ps.scale);

            int5 oc = {0, t, 0, 0, 0};
#pragma loop_unroll(1)
            for (int kb = 0; kb < NK; ++kb) {
                oc[0] = kb << 8;
                const bfloat128 x0 = rn_buf[(kb << 1) + 0] * ps.inv_bf16;
                const bfloat128 x1 = rn_buf[(kb << 1) + 1] * ps.inv_bf16;
                v_u8_st_tnsr(oc, x_out, g2m_bf16_pair_to_f8_143_fast_sub(x0, x1));
            }
        }
    }
}
