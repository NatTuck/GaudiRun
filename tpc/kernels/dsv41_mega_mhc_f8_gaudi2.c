// DSV4.1f Mega-MHC: Fused Post-Sublayer Update + Next-Sublayer Pre-Mix + RMSNorm + Optional FP8_143 (Hi+Lo / 1-Pass PoT).
// Eliminates Seam A (attn_out -> h -> ffn_norm) and Seam B (moe+sh_out -> h -> next.attn_norm) TPC grid barriers
// and HBM round-trips for h[5120, 4, T] and x_in[5120, T].
//
// Tensors (TPC dim 0 fastest):
//   0:  sub_out   bf16/f32 [5120, ...]   (attn_out [5120, hm*T] or y_moe_sum [5120, T] or y_moe_ag [5120, T, W])
//   1:  aux_out   bf16     [5120, ...]   (s_out [5120, hm*T] when MM_AUX=1; pass dummy when MM_AUX=0)
//   2:  residual  bf16     [5120, 4, T]  (in-place safe with h_out: all 4 streams loaded before h_out stores!)
//   3:  post      f32      [4, T]
//   4:  comb      f32      [16, T]       (or [T, 16] when MM_COMB_TR=1)
//   5:  h_out     bf16     [5120, 4, T]
//   6:  c_scale   f32      [5120]        (pass dummy when !(MM_SCALE_SUB | MM_SCALE_AUX))
//   7:  in_scale  f32      [64, T]       (pass dummy when !(MM_SCALE_SUB | MM_SCALE_AUX))
//   8:  pre_next  f32      [4, T]        (pass dummy when !MM_DO_NORM)
//   9:  norm_w    bf16     [5120]        (pass dummy when !MM_DO_NORM)
//   10: x_norm    bf16     [5120, T]     (pass dummy when !(MM_DO_NORM & MM_OUT_BF16))
//   11: x_f8      u8       [5120, hm*T]  (pass dummy when !(MM_DO_NORM & MM_OUT_F8))
//   12: out_scale f32      [64, T]       (pass dummy when !(MM_DO_NORM & MM_OUT_F8))
// Index space: [T] (token-parallel across TPCs).
// Params:
//   flags: bit0=MM_AUX, bit1=MM_SCALE_SUB, bit2=MM_SCALE_AUX, bit3=MM_SUB_HILO, bit4=MM_AG_REDUCE,
//          bit5=MM_DO_NORM, bit6=MM_OUT_BF16, bit7=MM_OUT_F8, bit8=MM_OUT_HILO, bit9=MM_F32_SUB, bit10=MM_COMB_TR
//   eps:   1e-20f
#include "g2m_math_gaudi2.h"

__local__ float mm_p[4];
__local__ float mm_c[16];
__local__ float mm_pre[4];
__local__ bfloat128 mm_buf[40];  // 10 KiB VLM -> 0 spills!

static inline float64_pair_t mm_rescale_bf16(tensor t_data, tensor c_scale, int d0, int t, int T_dim,
                                             int is_hilo, float64 sx) {
    int5 sc = {d0, t, 0, 0, 0};
    const bfloat128 bhi = v_bf16_ld_tnsr_b(sc, t_data, SW_L0CS);
    bfloat128 blo = (bfloat128)0;
    if (is_hilo) {
        int5 slc = {d0, T_dim + t, 0, 0, 0};
        blo = v_bf16_ld_tnsr_b(slc, t_data, SW_L0CS);
    }
    int5 c0 = {d0, 0, 0, 0, 0};
    int5 c1 = {d0 + 64, 0, 0, 0, 0};
    const float64 fc0 = v_f32_ld_tnsr_b(c0, c_scale);
    const float64 fc1 = v_f32_ld_tnsr_b(c1, c_scale);
    float64_pair_t x = v_convert_bf16_to_f32_all_b(bhi);
    if (is_hilo) {
        const float64_pair_t xl = v_convert_bf16_to_f32_all_b(blo);
        x.v1 = v_f32_mac_b(xl.v1, 0.0625f, x.v1);
        x.v2 = v_f32_mac_b(xl.v2, 0.0625f, x.v2);
    }
    x.v1 = x.v1 * (fc0 * sx);
    x.v2 = x.v2 * (fc1 * sx);
    return x;
}

void main(tensor sub_out, tensor aux_out, tensor residual, tensor post, tensor comb, tensor h_out,
          tensor c_scale, tensor in_scale, tensor pre_next, tensor norm_w, tensor x_norm,
          tensor x_f8, tensor out_scale, int flags, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(h_out, 0);    // 5120
    const int NT = D >> 7;                   // 40
    const int NK = D >> 8;                   // 20
    const int T_dim = get_dim_size(h_out, 2);

    const int use_aux     = flags & 1;
    const int scale_sub   = (flags >> 1) & 1;
    const int scale_aux   = (flags >> 2) & 1;
    const int sub_hilo    = (flags >> 3) & 1;
    const int ag_reduce   = (flags >> 4) & 1;
    const int do_norm     = (flags >> 5) & 1;
    const int out_bf16    = (flags >> 6) & 1;
    const int out_f8      = (flags >> 7) & 1;
    const int out_hilo    = (flags >> 8) & 1;
    const int f32_sub     = (flags >> 9) & 1;
    const int aux_ag      = (flags >> 10) & 1;
    const int W = ag_reduce ? get_dim_size(sub_out, 2) : 1;
    const int W_aux = (use_aux && aux_ag) ? get_dim_size(aux_out, 2) : 1;
    const float inv_d = g2m_srecip((float)D);

    for (int t = start[0]; t < end[0]; ++t) {
#pragma loop_unroll(1)
        for (int c = 0; c < 4; ++c) {
            int5 pc = {c, t, 0, 0, 0};
            mm_p[c] = s_f32_ld_g((__global__ float*)gen_addr(pc, post));
        }
#pragma loop_unroll(1)
        for (int k = 0; k < 16; ++k) {
            int5 cc = {k, t, 0, 0, 0};
            mm_c[k] = s_f32_ld_g((__global__ float*)gen_addr(cc, comb));
        }
        if (do_norm) {
#pragma loop_unroll(1)
            for (int c = 0; c < 4; ++c) {
                int5 prc = {c, t, 0, 0, 0};
                mm_pre[c] = s_f32_ld_g((__global__ float*)gen_addr(prc, pre_next));
            }
        }

        float sx_val = 1.0f;
        if (scale_sub || scale_aux) {
            int5 sxc = {0, t, 0, 0, 0};
            sx_val = s_f32_ld_g((__global__ float*)gen_addr(sxc, in_scale));
        }
        const float64 sx = (float64)sx_val;

        const float p0 = mm_p[0], p1 = mm_p[1], p2 = mm_p[2], p3 = mm_p[3];
        float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f, n3 = 0.0f;
        if (do_norm) {
            n0 = mm_pre[0]; n1 = mm_pre[1]; n2 = mm_pre[2]; n3 = mm_pre[3];
        }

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
            int5 sc = {d0, t, 0, 0, 0};
            float64_pair_t x;
            float64_pair_t scaled = {(float64)0.0f, (float64)0.0f};
            if (scale_sub || scale_aux) {
                scaled = mm_rescale_bf16(scale_sub ? sub_out : aux_out, c_scale, d0, t, T_dim, sub_hilo, sx);
            }
            if (scale_sub) {
                x = scaled;
            } else {
                if (f32_sub) {
                    int5 sc1 = {d0 + 64, t, 0, 0, 0};
                    x.v1 = v_f32_ld_tnsr_b(sc, sub_out, SW_L0CS);
                    x.v2 = v_f32_ld_tnsr_b(sc1, sub_out, SW_L0CS);
                } else {
                    x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, sub_out, SW_L0CS));
#pragma loop_unroll(1)
                    for (int r = 1; r < W; ++r) {
                        sc[2] = r;
                        const float64_pair_t xr = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, sub_out, SW_L0CS));
                        x.v1 = x.v1 + xr.v1;
                        x.v2 = x.v2 + xr.v2;
                    }
                    if (ag_reduce) {
                        x = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(x));
                    }
                }
                if (use_aux) {
                    float64_pair_t a;
                    if (scale_aux) {
                        a = scaled;
                    } else {
                        int5 ac = {d0, t, 0, 0, 0};
                        a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ac, aux_out, SW_L0CS));
#pragma loop_unroll(1)
                        for (int r = 1; r < W_aux; ++r) {
                            ac[2] = r;
                            const float64_pair_t ar = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ac, aux_out, SW_L0CS));
                            a.v1 = a.v1 + ar.v1;
                            a.v2 = a.v2 + ar.v2;
                        }
                        if (aux_ag) {
                            a = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(a));
                        }
                    }
                    x.v1 = x.v1 + a.v1;
                    x.v2 = x.v2 + a.v2;
                    x = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(x));
                }
            }

            int5 rc0 = {d0, 0, t, 0, 0};
            int5 rc1 = {d0, 1, t, 0, 0};
            int5 rc2 = {d0, 2, t, 0, 0};
            int5 rc3 = {d0, 3, t, 0, 0};
            const bfloat128 br0 = v_bf16_ld_tnsr_b(rc0, residual, SW_L0CS);
            const bfloat128 br1 = v_bf16_ld_tnsr_b(rc1, residual, SW_L0CS);
            const bfloat128 br2 = v_bf16_ld_tnsr_b(rc2, residual, SW_L0CS);
            const bfloat128 br3 = v_bf16_ld_tnsr_b(rc3, residual, SW_L0CS);

            float64 y0e = x.v1 * p0, y1e = x.v1 * p1, y2e = x.v1 * p2, y3e = x.v1 * p3;
            float64 y0o = x.v2 * p0, y1o = x.v2 * p1, y2o = x.v2 * p2, y3o = x.v2 * p3;
            const float64_pair_t r0 = v_convert_bf16_to_f32_all_b(br0);
            y0e = v_f32_mac_b(r0.v1, mm_c[0],  y0e);  y0o = v_f32_mac_b(r0.v2, mm_c[0],  y0o);
            y1e = v_f32_mac_b(r0.v1, mm_c[1],  y1e);  y1o = v_f32_mac_b(r0.v2, mm_c[1],  y1o);
            y2e = v_f32_mac_b(r0.v1, mm_c[2],  y2e);  y2o = v_f32_mac_b(r0.v2, mm_c[2],  y2o);
            y3e = v_f32_mac_b(r0.v1, mm_c[3],  y3e);  y3o = v_f32_mac_b(r0.v2, mm_c[3],  y3o);
            const float64_pair_t r1 = v_convert_bf16_to_f32_all_b(br1);
            y0e = v_f32_mac_b(r1.v1, mm_c[4],  y0e);  y0o = v_f32_mac_b(r1.v2, mm_c[4],  y0o);
            y1e = v_f32_mac_b(r1.v1, mm_c[5],  y1e);  y1o = v_f32_mac_b(r1.v2, mm_c[5],  y1o);
            y2e = v_f32_mac_b(r1.v1, mm_c[6],  y2e);  y2o = v_f32_mac_b(r1.v2, mm_c[6],  y2o);
            y3e = v_f32_mac_b(r1.v1, mm_c[7],  y3e);  y3o = v_f32_mac_b(r1.v2, mm_c[7],  y3o);
            const float64_pair_t r2 = v_convert_bf16_to_f32_all_b(br2);
            y0e = v_f32_mac_b(r2.v1, mm_c[8],  y0e);  y0o = v_f32_mac_b(r2.v2, mm_c[8],  y0o);
            y1e = v_f32_mac_b(r2.v1, mm_c[9],  y1e);  y1o = v_f32_mac_b(r2.v2, mm_c[9],  y1o);
            y2e = v_f32_mac_b(r2.v1, mm_c[10], y2e);  y2o = v_f32_mac_b(r2.v2, mm_c[10], y2o);
            y3e = v_f32_mac_b(r2.v1, mm_c[11], y3e);  y3o = v_f32_mac_b(r2.v2, mm_c[11], y3o);
            const float64_pair_t r3 = v_convert_bf16_to_f32_all_b(br3);
            y0e = v_f32_mac_b(r3.v1, mm_c[12], y0e);  y0o = v_f32_mac_b(r3.v2, mm_c[12], y0o);
            y1e = v_f32_mac_b(r3.v1, mm_c[13], y1e);  y1o = v_f32_mac_b(r3.v2, mm_c[13], y1o);
            y2e = v_f32_mac_b(r3.v1, mm_c[14], y2e);  y2o = v_f32_mac_b(r3.v2, mm_c[14], y2o);
            y3e = v_f32_mac_b(r3.v1, mm_c[15], y3e);  y3o = v_f32_mac_b(r3.v2, mm_c[15], y3o);

            const bfloat128 yb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){y0e, y0o});
            const bfloat128 yb1 = v_convert_f32_to_bf16_all_b((float64_pair_t){y1e, y1o});
            const bfloat128 yb2 = v_convert_f32_to_bf16_all_b((float64_pair_t){y2e, y2o});
            const bfloat128 yb3 = v_convert_f32_to_bf16_all_b((float64_pair_t){y3e, y3o});
            v_bf16_st_tnsr(rc0, h_out, yb0);
            v_bf16_st_tnsr(rc1, h_out, yb1);
            v_bf16_st_tnsr(rc2, h_out, yb2);
            v_bf16_st_tnsr(rc3, h_out, yb3);

            if (do_norm) {
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(yb0);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(yb1);
                const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(yb2);
                const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(yb3);
                float64_pair_t s;
                s.v1 = v_f32_mac_b(f3.v1, n3, v_f32_mac_b(f2.v1, n2, v_f32_mac_b(f1.v1, n1, f0.v1 * n0)));
                s.v2 = v_f32_mac_b(f3.v2, n3, v_f32_mac_b(f2.v2, n2, v_f32_mac_b(f1.v2, n1, f0.v2 * n0)));
                const bfloat128 xb = v_convert_f32_to_bf16_all_b(s);
                mm_buf[tile] = xb;
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb);
                ss0 = v_f32_mac_b(xf.v1, xf.v1, ss0);
                ss1 = v_f32_mac_b(xf.v2, xf.v2, ss1);
            }
            }
            if (do_norm) ss_tot = ss_tot + (ss0 + ss1);
        }
        if (!do_norm) continue;

        const float64 r = g2m_rsqrt(g2m_sum64(ss_tot) * inv_d + eps);
        float64 vmax0 = 0.0f, vmax1 = 0.0f;
#pragma loop_unroll(1)
        for (int tile = 0; tile < NT; ++tile) {
            const int d0 = tile << 7;
            int5 xc = {d0, t, 0, 0, 0};
            int5 wc = {d0, 0, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(mm_buf[tile]);
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w));
            float64_pair_t y;
            y.v1 = (xf.v1 * r) * wf.v1;
            y.v2 = (xf.v2 * r) * wf.v2;
            const bfloat128 yb = v_convert_f32_to_bf16_all_b(y);
            if (out_bf16) {
                v_bf16_st_tnsr(xc, x_norm, yb);
            }
            if (out_f8) {
                mm_buf[tile] = yb;
                const float64_pair_t yf = v_convert_bf16_to_f32_all_b(yb);
                vmax0 = v_f32_max_b(vmax0, v_f32_abs_b(yf.v1));
                vmax1 = v_f32_max_b(vmax1, v_f32_abs_b(yf.v2));
            }
        }
        if (!out_f8) continue;

        const float64 amax = g2m_max64(v_f32_max_b(vmax0, vmax1));
        int5 sc = {0, t, 0, 0, 0};
        if (out_hilo) {
            const float64 scale_raw = v_f32_max_b(amax, 1.0e-30f) * (1.0f / 240.0f);
            const float64 inv = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 0.0f, g2m_recip(scale_raw));
            const float64 scale = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 1.0f, scale_raw);
            v_f32_st_tnsr(sc, out_scale, scale);

            int5 oc = {0, t, 0, 0, 0};
#pragma loop_unroll(1)
            for (int kb = 0; kb < NK; ++kb) {
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(mm_buf[(kb << 1) + 0]);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(mm_buf[(kb << 1) + 1]);
                const g2m_u8_pair_t p = g2m_f32_quad_to_f8_143_hilo(f0.v1 * inv, f0.v2 * inv,
                                                                   f1.v1 * inv, f1.v2 * inv);
                oc[0] = kb << 8;
                oc[1] = t;
                v_u8_st_tnsr(oc, x_f8, p.hi);
                oc[1] = T_dim + t;
                v_u8_st_tnsr(oc, x_f8, p.lo);
            }
        } else {
            const g2m_pot_scale_t ps = g2m_exact_scale_from_amax(amax);
            v_f32_st_tnsr(sc, out_scale, ps.scale);

            int5 oc = {0, t, 0, 0, 0};
#pragma loop_unroll(1)
            for (int kb = 0; kb < NK; ++kb) {
                oc[0] = kb << 8;
                const bfloat128 x0 = mm_buf[(kb << 1) + 0] * ps.inv_bf16;
                const bfloat128 x1 = mm_buf[(kb << 1) + 1] * ps.inv_bf16;
                v_u8_st_tnsr(oc, x_f8, g2m_bf16_pair_to_f8_143_fast_sub(x0, x1));
            }
        }
    }
}
