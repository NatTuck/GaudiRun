// DSV4.1f 24-TPC 3-Stage Split Mega-MHC (Post-Sublayer + Pre-Mix + RMSNorm + Parallel FP8_143 Quant).
// Splits D=5120 into 4 chunks per token (grid = 4 * UT -> all 24 TPCs active at UT=6, 10 tiles/TPC instead of 40!).
// Stage 0 (mode=0): ag_reduce + aux_ag + hc_post -> h_out, pre_mix -> x_norm, partial sum-of-squares -> partial_buf[0, ch, t].
// Stage 1 (mode=1): 4-chunk ss reduction + rsqrt + RMSNorm in-place on x_norm; if MM_OUT_F8, partial amax -> partial_buf[0, 4+ch, t].
// Stage 2 (mode=2): 4-chunk amax reduction + FP8_143 (Hi+Lo or 1-Pass PoT) x_norm -> x_f8 + out_scale (runs IN PARALLEL with MME!).
//
// Tensors (TPC dim 0 fastest):
//   0:  sub_out     bf16 [5120, UT] or [5120, UT, W]
//   1:  aux_out     bf16 [5120, UT] or [5120, UT, W_aux]
//   2:  residual    bf16 [5120, 4, UT]
//   3:  post        f32  [4, UT]
//   4:  comb        f32  [16, UT]
//   5:  h_out       bf16 [5120, 4, UT]
//   6:  pre_next    f32  [4, UT]
//   7:  norm_w      bf16 [5120]
//   8:  x_norm      bf16 [5120, UT]
//   9:  x_f8        u8   [5120, hm*UT]
//   10: out_scale   f32  [64, UT]
//   11: partial_buf f32  [64, 8, UT]
// Index space: [4 * UT].
// Params:
//   flags: bit0=MM_AUX, bit4=MM_AG_REDUCE, bit7=MM_OUT_F8, bit8=MM_OUT_HILO, bit10=MM_AUX_AG,
//          bits12..13=STAGE (0, 1, 2)
//   eps:   1e-20f
#include "g2m_math_gaudi2.h"

__local__ float mm24_c[16];

void main(tensor sub_out, tensor aux_out, tensor residual, tensor post, tensor comb, tensor h_out,
          tensor pre_next, tensor norm_w, tensor x_norm, tensor x_f8, tensor out_scale,
          tensor partial_buf, int flags, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(x_norm, 0);    // 5120
    const int NT = D >> 7;                    // 40
    const int NT_CH = NT >> 2;                // 10
    const int NK = D >> 8;                    // 20
    const int NK_CH = NK >> 2;                // 5
    const int T_dim = get_dim_size(x_norm, 1);

    const int use_aux   = flags & 1;
    const int ag_reduce = (flags >> 4) & 1;
    const int out_f8    = (flags >> 7) & 1;
    const int out_hilo  = (flags >> 8) & 1;
    const int aux_ag    = (flags >> 10) & 1;
    const int stage     = (flags >> 12) & 3;
    const int W         = ag_reduce ? get_dim_size(sub_out, 2) : 1;
    const int W_aux     = (use_aux && aux_ag) ? get_dim_size(aux_out, 2) : 1;
    const float inv_d   = g2m_srecip((float)D);

    if (stage == 0) {
        for (int pp = start[0]; pp < end[0]; ++pp) {
            const int t  = pp >> 2;
            const int ch = pp & 3;
            const int tile_beg = ch * NT_CH;
            const int tile_end = tile_beg + NT_CH;

            int5 pc0 = {0, t, 0, 0, 0}, pc1 = {1, t, 0, 0, 0}, pc2 = {2, t, 0, 0, 0}, pc3 = {3, t, 0, 0, 0};
            const float p0 = s_f32_ld_g((__global__ float*)gen_addr(pc0, post));
            const float p1 = s_f32_ld_g((__global__ float*)gen_addr(pc1, post));
            const float p2 = s_f32_ld_g((__global__ float*)gen_addr(pc2, post));
            const float p3 = s_f32_ld_g((__global__ float*)gen_addr(pc3, post));
            const float n0 = s_f32_ld_g((__global__ float*)gen_addr(pc0, pre_next));
            const float n1 = s_f32_ld_g((__global__ float*)gen_addr(pc1, pre_next));
            const float n2 = s_f32_ld_g((__global__ float*)gen_addr(pc2, pre_next));
            const float n3 = s_f32_ld_g((__global__ float*)gen_addr(pc3, pre_next));

            for (int k = 0; k < 16; k += 4) {
                int5 c0 = {k + 0, t, 0, 0, 0}, c1 = {k + 1, t, 0, 0, 0};
                int5 c2 = {k + 2, t, 0, 0, 0}, c3 = {k + 3, t, 0, 0, 0};
                const float v0 = s_f32_ld_g((__global__ float*)gen_addr(c0, comb));
                const float v1 = s_f32_ld_g((__global__ float*)gen_addr(c1, comb));
                const float v2 = s_f32_ld_g((__global__ float*)gen_addr(c2, comb));
                const float v3 = s_f32_ld_g((__global__ float*)gen_addr(c3, comb));
                mm24_c[k + 0] = v0; mm24_c[k + 1] = v1; mm24_c[k + 2] = v2; mm24_c[k + 3] = v3;
            }

            float64 ss0 = 0.0f, ss1 = 0.0f;
#pragma loop_unroll(1)
            for (int tile = tile_beg; tile < tile_end; ++tile) {
                const int d0 = tile << 7;
                int5 sc = {d0, t, 0, 0, 0};
                int5 rc0 = {d0, 0, t, 0, 0};
                int5 rc1 = {d0, 1, t, 0, 0};
                int5 rc2 = {d0, 2, t, 0, 0};
                int5 rc3 = {d0, 3, t, 0, 0};
                const bfloat128 bs0 = v_bf16_ld_tnsr_b(sc, sub_out, SW_L0CS);
                const bfloat128 br0 = v_bf16_ld_tnsr_b(rc0, residual, SW_L0CS);
                const bfloat128 br1 = v_bf16_ld_tnsr_b(rc1, residual, SW_L0CS);
                const bfloat128 br2 = v_bf16_ld_tnsr_b(rc2, residual, SW_L0CS);
                const bfloat128 br3 = v_bf16_ld_tnsr_b(rc3, residual, SW_L0CS);

                float64_pair_t x = v_convert_bf16_to_f32_all_b(bs0);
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
                if (use_aux) {
                    int5 ac = {d0, t, 0, 0, 0};
                    float64_pair_t a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ac, aux_out, SW_L0CS));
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
                    x.v1 = x.v1 + a.v1;
                    x.v2 = x.v2 + a.v2;
                    x = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(x));
                }

                float64 y0e = x.v1 * p0, y1e = x.v1 * p1, y2e = x.v1 * p2, y3e = x.v1 * p3;
                float64 y0o = x.v2 * p0, y1o = x.v2 * p1, y2o = x.v2 * p2, y3o = x.v2 * p3;
                const float64_pair_t r0 = v_convert_bf16_to_f32_all_b(br0);
                y0e = v_f32_mac_b(r0.v1, mm24_c[0],  y0e);  y0o = v_f32_mac_b(r0.v2, mm24_c[0],  y0o);
                y1e = v_f32_mac_b(r0.v1, mm24_c[1],  y1e);  y1o = v_f32_mac_b(r0.v2, mm24_c[1],  y1o);
                y2e = v_f32_mac_b(r0.v1, mm24_c[2],  y2e);  y2o = v_f32_mac_b(r0.v2, mm24_c[2],  y2o);
                y3e = v_f32_mac_b(r0.v1, mm24_c[3],  y3e);  y3o = v_f32_mac_b(r0.v2, mm24_c[3],  y3o);
                const float64_pair_t r1 = v_convert_bf16_to_f32_all_b(br1);
                y0e = v_f32_mac_b(r1.v1, mm24_c[4],  y0e);  y0o = v_f32_mac_b(r1.v2, mm24_c[4],  y0o);
                y1e = v_f32_mac_b(r1.v1, mm24_c[5],  y1e);  y1o = v_f32_mac_b(r1.v2, mm24_c[5],  y1o);
                y2e = v_f32_mac_b(r1.v1, mm24_c[6],  y2e);  y2o = v_f32_mac_b(r1.v2, mm24_c[6],  y2o);
                y3e = v_f32_mac_b(r1.v1, mm24_c[7],  y3e);  y3o = v_f32_mac_b(r1.v2, mm24_c[7],  y3o);
                const float64_pair_t r2 = v_convert_bf16_to_f32_all_b(br2);
                y0e = v_f32_mac_b(r2.v1, mm24_c[8],  y0e);  y0o = v_f32_mac_b(r2.v2, mm24_c[8],  y0o);
                y1e = v_f32_mac_b(r2.v1, mm24_c[9],  y1e);  y1o = v_f32_mac_b(r2.v2, mm24_c[9],  y1o);
                y2e = v_f32_mac_b(r2.v1, mm24_c[10], y2e);  y2o = v_f32_mac_b(r2.v2, mm24_c[10], y2o);
                y3e = v_f32_mac_b(r2.v1, mm24_c[11], y3e);  y3o = v_f32_mac_b(r2.v2, mm24_c[11], y3o);
                const float64_pair_t r3 = v_convert_bf16_to_f32_all_b(br3);
                y0e = v_f32_mac_b(r3.v1, mm24_c[12], y0e);  y0o = v_f32_mac_b(r3.v2, mm24_c[12], y0o);
                y1e = v_f32_mac_b(r3.v1, mm24_c[13], y1e);  y1o = v_f32_mac_b(r3.v2, mm24_c[13], y1o);
                y2e = v_f32_mac_b(r3.v1, mm24_c[14], y2e);  y2o = v_f32_mac_b(r3.v2, mm24_c[14], y2o);
                y3e = v_f32_mac_b(r3.v1, mm24_c[15], y3e);  y3o = v_f32_mac_b(r3.v2, mm24_c[15], y3o);

                const bfloat128 yb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){y0e, y0o});
                const bfloat128 yb1 = v_convert_f32_to_bf16_all_b((float64_pair_t){y1e, y1o});
                const bfloat128 yb2 = v_convert_f32_to_bf16_all_b((float64_pair_t){y2e, y2o});
                const bfloat128 yb3 = v_convert_f32_to_bf16_all_b((float64_pair_t){y3e, y3o});
                v_bf16_st_tnsr(rc0, h_out, yb0);
                v_bf16_st_tnsr(rc1, h_out, yb1);
                v_bf16_st_tnsr(rc2, h_out, yb2);
                v_bf16_st_tnsr(rc3, h_out, yb3);

                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(yb0);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(yb1);
                const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(yb2);
                const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(yb3);
                float64_pair_t s;
                s.v1 = v_f32_mac_b(f3.v1, n3, v_f32_mac_b(f2.v1, n2, v_f32_mac_b(f1.v1, n1, f0.v1 * n0)));
                s.v2 = v_f32_mac_b(f3.v2, n3, v_f32_mac_b(f2.v2, n2, v_f32_mac_b(f1.v2, n1, f0.v2 * n0)));
                const bfloat128 xb = v_convert_f32_to_bf16_all_b(s);
                int5 xc = {d0, t, 0, 0, 0};
                v_bf16_st_tnsr(xc, x_norm, xb);
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb);
                ss0 = v_f32_mac_b(xf.v1, xf.v1, ss0);
                ss1 = v_f32_mac_b(xf.v2, xf.v2, ss1);
            }
            int5 pbc = {0, ch, t, 0, 0};
            v_f32_st_tnsr(pbc, partial_buf, ss0 + ss1);
        }
    } else if (stage == 1) {
        for (int pp = start[0]; pp < end[0]; ++pp) {
            const int t  = pp >> 2;
            const int ch = pp & 3;
            const int tile_beg = ch * NT_CH;
            const int tile_end = tile_beg + NT_CH;

            int5 pbc0 = {0, 0, t, 0, 0};
            int5 pbc1 = {0, 1, t, 0, 0};
            int5 pbc2 = {0, 2, t, 0, 0};
            int5 pbc3 = {0, 3, t, 0, 0};
            const float64 s0 = v_f32_ld_tnsr_b(pbc0, partial_buf, SW_L0CS);
            const float64 s1 = v_f32_ld_tnsr_b(pbc1, partial_buf, SW_L0CS);
            const float64 s2 = v_f32_ld_tnsr_b(pbc2, partial_buf, SW_L0CS);
            const float64 s3 = v_f32_ld_tnsr_b(pbc3, partial_buf, SW_L0CS);
            const float64 ss_tot = g2m_sum64(((s0 + s1) + s2) + s3);
            const float64 r = g2m_rsqrt(ss_tot * inv_d + eps);

            float64 vmax0 = 0.0f, vmax1 = 0.0f;
#pragma loop_unroll(1)
            for (int tile = tile_beg; tile < tile_end; ++tile) {
                const int d0 = tile << 7;
                int5 xc = {d0, t, 0, 0, 0};
                int5 wc = {d0, 0, 0, 0, 0};
                const bfloat128 xb = v_bf16_ld_tnsr_b(xc, x_norm, SW_L0CS);
                const bfloat128 wb = v_bf16_ld_tnsr_b(wc, norm_w);
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb);
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(wb);
                float64_pair_t y;
                y.v1 = (xf.v1 * r) * wf.v1;
                y.v2 = (xf.v2 * r) * wf.v2;
                const bfloat128 yb = v_convert_f32_to_bf16_all_b(y);
                v_bf16_st_tnsr(xc, x_norm, yb);
                if (out_f8) {
                    const float64_pair_t yf = v_convert_bf16_to_f32_all_b(yb);
                    vmax0 = v_f32_max_b(vmax0, v_f32_abs_b(yf.v1));
                    vmax1 = v_f32_max_b(vmax1, v_f32_abs_b(yf.v2));
                }
            }
            if (out_f8) {
                int5 amc = {0, 4 + ch, t, 0, 0};
                v_f32_st_tnsr(amc, partial_buf, g2m_max64(v_f32_max_b(vmax0, vmax1)));
            }
        }
    } else {
        for (int pp = start[0]; pp < end[0]; ++pp) {
            const int t  = pp >> 2;
            const int ch = pp & 3;
            const int kb_beg = ch * NK_CH;
            const int kb_end = kb_beg + NK_CH;

            int5 amc0 = {0, 4, t, 0, 0};
            int5 amc1 = {0, 5, t, 0, 0};
            int5 amc2 = {0, 6, t, 0, 0};
            int5 amc3 = {0, 7, t, 0, 0};
            const float64 m0 = v_f32_ld_tnsr_b(amc0, partial_buf, SW_L0CS);
            const float64 m1 = v_f32_ld_tnsr_b(amc1, partial_buf, SW_L0CS);
            const float64 m2 = v_f32_ld_tnsr_b(amc2, partial_buf, SW_L0CS);
            const float64 m3 = v_f32_ld_tnsr_b(amc3, partial_buf, SW_L0CS);
            const float64 amax = v_f32_max_b(v_f32_max_b(m0, m1), v_f32_max_b(m2, m3));
            int5 sc = {0, t, 0, 0, 0};
            if (out_hilo) {
                const float64 scale_raw = v_f32_max_b(amax, 1.0e-30f) * (1.0f / 240.0f);
                const float64 inv = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 0.0f, g2m_recip(scale_raw));
                const float64 scale = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 1.0f, scale_raw);
                if (ch == 0) v_f32_st_tnsr(sc, out_scale, scale);

                int5 oc = {0, t, 0, 0, 0};
#pragma loop_unroll(1)
                for (int kb = kb_beg; kb < kb_end; ++kb) {
                    const int k0 = kb << 8;
                    int5 x0c = {k0, t, 0, 0, 0};
                    int5 x1c = {k0 + 128, t, 0, 0, 0};
                    const bfloat128 b0 = v_bf16_ld_tnsr_b(x0c, x_norm, SW_L0CS);
                    const bfloat128 b1 = v_bf16_ld_tnsr_b(x1c, x_norm, SW_L0CS);
                    const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(b0);
                    const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(b1);
                    const g2m_u8_pair_t p = g2m_f32_quad_to_f8_143_hilo(f0.v1 * inv, f0.v2 * inv,
                                                                       f1.v1 * inv, f1.v2 * inv);
                    oc[0] = k0;
                    oc[1] = t;
                    v_u8_st_tnsr(oc, x_f8, p.hi);
                    oc[1] = T_dim + t;
                    v_u8_st_tnsr(oc, x_f8, p.lo);
                }
            } else {
                const g2m_pot_scale_t ps = g2m_exact_scale_from_amax(amax);
                if (ch == 0) v_f32_st_tnsr(sc, out_scale, ps.scale);

                int5 oc = {0, t, 0, 0, 0};
#pragma loop_unroll(1)
                for (int kb = kb_beg; kb < kb_end; ++kb) {
                    const int k0 = kb << 8;
                    int5 x0c = {k0, t, 0, 0, 0};
                    int5 x1c = {k0 + 128, t, 0, 0, 0};
                    const bfloat128 b0 = v_bf16_ld_tnsr_b(x0c, x_norm, SW_L0CS);
                    const bfloat128 b1 = v_bf16_ld_tnsr_b(x1c, x_norm, SW_L0CS);
                    oc[0] = k0;
                    const bfloat128 x0 = b0 * ps.inv_bf16;
                    const bfloat128 x1 = b1 * ps.inv_bf16;
                    v_u8_st_tnsr(oc, x_f8, g2m_bf16_pair_to_f8_143_fast_sub(x0, x1));
                }
            }
        }
    }
}
