// DSV4.1f 3-in-1 24-TPC Fused wo_a Rescale + Transpose [1024, T, 8]->[8192, T] + Dynamic FP8_143 Quant.
// Supports both Single-Pass (use_hilo=0) and One-Pass Hi+Lo Stacked [1024, 2*T, 8]->[8192, 2*T] (use_hilo=1)!
//
// Tensors (TPC dim 0 fastest):
//   o_proj_grp  bf16 [1024, T_or_2T, 8]
//   c_scale     f32  [1024, 8]          (pre-interleaved [even 64, odd 64] per 128 cols from dsv41_mxfp8_deq_f8_pc)
//   x_scale_woa f32  [64, 8 * T]        (group gr row is at gr * T + t)
//   act_f8_out  u8   [8192, T_or_2T]    (natural FP8_143 input ready for wo_b MME!)
//   x_scale_wob f32  [64, T]            (lane 0 = per-token scale for hc_post_f8!)
// Index space: [T]. Params: use_hilo (legacy: 0=1p->1p, 1=hilo->hilo, 2=1p->hilo, 3=hilo->hilo;
//   explicit bit-2 set (4|in|(out<<1)): 4=1p->1p, 5=hilo->1p, 6=1p->hilo, 7=hilo->hilo).
#include "g2m_math_gaudi2.h"

__local__ bfloat128 woa_buf[64];
__local__ float64   woa_cs_vlm[128];

void main(tensor o_proj_grp, tensor c_scale, tensor x_scale_woa, tensor act_f8_out, tensor x_scale_wob, int use_hilo)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int in_hilo = use_hilo & 1;
    const int out_hilo = ((use_hilo & 4) != 0) ? ((use_hilo >> 1) & 1) : ((use_hilo == 1) ? 1 : ((use_hilo >> 1) & 1));
    const int T_dim = get_dim_size(o_proj_grp, 1);
    const int n_grp = get_dim_size(o_proj_grp, 2);
    const int n_blk = n_grp << 2;
    const int T = in_hilo ? (T_dim >> 1) : T_dim;
    const int preload_cs = ((end[0] - start[0]) >= 4);
    if (preload_cs) {
        for (int gr = 0; gr < n_grp; ++gr) {
            int5 cc = {0, gr, 0, 0, 0};
#pragma loop_unroll(1)
            for (int i = 0; i < 16; ++i) {
                cc[0] = i << 6;
                woa_cs_vlm[(gr << 4) + i] = v_f32_ld_tnsr_b(cc, c_scale);
            }
        }
    }

    for (int t = start[0]; t < end[0]; ++t) {
        float64 vmax0 = 0.0f;
        float64 vmax1 = 0.0f;
        int idx = 0;

        if (!in_hilo) {
            for (int gr = 0; gr < n_grp; ++gr) {
                int5 sxc = {0, gr * T + t, 0, 0, 0};
                const float64 sx = (float64)s_f32_ld_g((__global__ float*)gen_addr(sxc, x_scale_woa));
                int5 ic0 = {0, t, gr, 0, 0};
                int5 ic1 = {128, t, gr, 0, 0};
                const int cs_b = gr << 4;
#pragma loop_unroll(2)
                for (int k = 0; k < 8; k += 2) {
                    const int d0 = k << 7;
                    ic0[0] = d0; ic1[0] = d0 + 128;
                    const bfloat128 by0 = v_bf16_ld_tnsr_b(ic0, o_proj_grp, SW_L0CS);
                    const bfloat128 by1 = v_bf16_ld_tnsr_b(ic1, o_proj_grp, SW_L0CS);
                    float64 fc0, fc1, fc2, fc3;
                    if (preload_cs) {
                        const int ci = cs_b + (k << 1);
                        fc0 = woa_cs_vlm[ci + 0]; fc1 = woa_cs_vlm[ci + 1];
                        fc2 = woa_cs_vlm[ci + 2]; fc3 = woa_cs_vlm[ci + 3];
                    } else {
                        int5 cc0 = {d0, gr, 0, 0, 0}, cc1 = {d0 + 64, gr, 0, 0, 0};
                        int5 cc2 = {d0 + 128, gr, 0, 0, 0}, cc3 = {d0 + 192, gr, 0, 0, 0};
                        fc0 = v_f32_ld_tnsr_b(cc0, c_scale); fc1 = v_f32_ld_tnsr_b(cc1, c_scale);
                        fc2 = v_f32_ld_tnsr_b(cc2, c_scale); fc3 = v_f32_ld_tnsr_b(cc3, c_scale);
                    }
                    const float64_pair_t fy0 = v_convert_bf16_to_f32_all_b(by0);
                    const float64_pair_t fy1 = v_convert_bf16_to_f32_all_b(by1);
                    float64_pair_t fo0 = {fy0.v1 * (fc0 * sx), fy0.v2 * (fc1 * sx)};
                    float64_pair_t fo1 = {fy1.v1 * (fc2 * sx), fy1.v2 * (fc3 * sx)};
                    vmax0 = v_f32_max_b(vmax0, v_f32_max_b(v_f32_abs_b(fo0.v1), v_f32_abs_b(fo1.v1)));
                    vmax1 = v_f32_max_b(vmax1, v_f32_max_b(v_f32_abs_b(fo0.v2), v_f32_abs_b(fo1.v2)));
                    woa_buf[idx++] = v_convert_f32_to_bf16_all_b(fo0);
                    woa_buf[idx++] = v_convert_f32_to_bf16_all_b(fo1);
                }
            }
        } else {
            for (int gr = 0; gr < n_grp; ++gr) {
                int5 sxc = {0, gr * T + t, 0, 0, 0};
                const float64 sx = (float64)s_f32_ld_g((__global__ float*)gen_addr(sxc, x_scale_woa));
                int5 ic0 = {0, t, gr, 0, 0};
                int5 il0 = {0, T + t, gr, 0, 0};
                int5 ic1 = {128, t, gr, 0, 0};
                int5 il1 = {128, T + t, gr, 0, 0};
                const int cs_b = gr << 4;
#pragma loop_unroll(1)
                for (int k = 0; k < 8; k += 2) {
                    const int d0 = k << 7;
                    ic0[0] = d0; il0[0] = d0; ic1[0] = d0 + 128; il1[0] = d0 + 128;
                    const bfloat128 by0 = v_bf16_ld_tnsr_b(ic0, o_proj_grp, SW_L0CS);
                    const bfloat128 bl0 = v_bf16_ld_tnsr_b(il0, o_proj_grp, SW_L0CS);
                    const bfloat128 by1 = v_bf16_ld_tnsr_b(ic1, o_proj_grp, SW_L0CS);
                    const bfloat128 bl1 = v_bf16_ld_tnsr_b(il1, o_proj_grp, SW_L0CS);
                    float64 fc0, fc1, fc2, fc3;
                    if (preload_cs) {
                        const int ci = cs_b + (k << 1);
                        fc0 = woa_cs_vlm[ci + 0]; fc1 = woa_cs_vlm[ci + 1];
                        fc2 = woa_cs_vlm[ci + 2]; fc3 = woa_cs_vlm[ci + 3];
                    } else {
                        int5 cc0 = {d0, gr, 0, 0, 0}, cc1 = {d0 + 64, gr, 0, 0, 0};
                        int5 cc2 = {d0 + 128, gr, 0, 0, 0}, cc3 = {d0 + 192, gr, 0, 0, 0};
                        fc0 = v_f32_ld_tnsr_b(cc0, c_scale); fc1 = v_f32_ld_tnsr_b(cc1, c_scale);
                        fc2 = v_f32_ld_tnsr_b(cc2, c_scale); fc3 = v_f32_ld_tnsr_b(cc3, c_scale);
                    }
                    float64_pair_t fy0 = v_convert_bf16_to_f32_all_b(by0);
                    const float64_pair_t fl0 = v_convert_bf16_to_f32_all_b(bl0);
                    fy0.v1 = v_f32_mac_b(fl0.v1, 0.0625f, fy0.v1);
                    fy0.v2 = v_f32_mac_b(fl0.v2, 0.0625f, fy0.v2);
                    float64_pair_t fy1 = v_convert_bf16_to_f32_all_b(by1);
                    const float64_pair_t fl1 = v_convert_bf16_to_f32_all_b(bl1);
                    fy1.v1 = v_f32_mac_b(fl1.v1, 0.0625f, fy1.v1);
                    fy1.v2 = v_f32_mac_b(fl1.v2, 0.0625f, fy1.v2);
                    float64_pair_t fo0 = {fy0.v1 * (fc0 * sx), fy0.v2 * (fc1 * sx)};
                    float64_pair_t fo1 = {fy1.v1 * (fc2 * sx), fy1.v2 * (fc3 * sx)};
                    vmax0 = v_f32_max_b(vmax0, v_f32_max_b(v_f32_abs_b(fo0.v1), v_f32_abs_b(fo1.v1)));
                    vmax1 = v_f32_max_b(vmax1, v_f32_max_b(v_f32_abs_b(fo0.v2), v_f32_abs_b(fo1.v2)));
                    woa_buf[idx++] = v_convert_f32_to_bf16_all_b(fo0);
                    woa_buf[idx++] = v_convert_f32_to_bf16_all_b(fo1);
                }
            }
        }

        const float64 amax = g2m_max64(v_f32_max_b(vmax0, vmax1));
        if (out_hilo) {
            const float64 scale_raw = v_f32_max_b(amax, 1.0e-30f) * (1.0f / 240.0f);
            const float64 inv = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 0.0f, g2m_recip(scale_raw));
            const float64 scale = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 1.0f, scale_raw);
            int5 sc = {0, t, 0, 0, 0};
            v_f32_st_tnsr(sc, x_scale_wob, scale);

            int5 oc_hi = {0, t, 0, 0, 0};
            int5 oc_lo = {0, T + t, 0, 0, 0};
#pragma loop_unroll(2)
            for (int b = 0; b < n_blk; ++b) {
                const int d0 = b << 8;
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(woa_buf[(b << 1) + 0]);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(woa_buf[(b << 1) + 1]);
                const g2m_u8_pair_t hl = g2m_f32_quad_to_f8_143_hilo(f0.v1 * inv, f0.v2 * inv, f1.v1 * inv, f1.v2 * inv);
                oc_hi[0] = d0;
                oc_lo[0] = d0;
                v_u8_st_tnsr(oc_hi, act_f8_out, hl.hi);
                v_u8_st_tnsr(oc_lo, act_f8_out, hl.lo);
            }
        } else {
            const g2m_pot_scale_t ps = g2m_exact_scale_from_amax(amax);
            int5 sc = {0, t, 0, 0, 0};
            v_f32_st_tnsr(sc, x_scale_wob, ps.scale);

            int5 oc = {0, t, 0, 0, 0};
#pragma loop_unroll(4)
            for (int b = 0; b < n_blk; ++b) {
                oc[0] = b << 8;
                const bfloat128 x0 = woa_buf[(b << 1) + 0] * ps.inv_bf16;
                const bfloat128 x1 = woa_buf[(b << 1) + 1] * ps.inv_bf16;
                v_u8_st_tnsr(oc, act_f8_out, g2m_bf16_pair_to_f8_143_fast_sub(x0, x1));
            }
        }
    }
}
