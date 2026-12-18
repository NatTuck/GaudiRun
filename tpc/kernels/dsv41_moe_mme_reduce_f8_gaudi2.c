// DSV4.1f Ultra-Fast 24-TPC Rescaled F32 Reduce + 256-Col De-Interleave for FP8_143 Direct MME MoE Down Output!
// Index space is [TG << g_shift]: multiplies each active expert's y_w2 by (c_scale_w2 * exp_as[m, e]) in F32,
// accumulates across active local experts, and writes natural BF16 y_out via g2m_f32_pair_to_bf16_fast.
//
// Tensors (TPC dim 0 fastest):
//   y_w2       bf16 [H, M_cap, E_loc]   (H = 5120, 256-col interleaved)
//   c_scale_w2 bf16 [H, E_all]          (exact matching 256-col interleave from dsv41_mxfp4_chan_scale)
//   exp_as     f32  [64, 256, E_loc]    (per-row PoT scale from dsv41_moe_sram_swiglu_f8)
//   idx_local  i32  [J, TG]
//   tok_em     i32  [64, J, TG]         (lane 0 = (e << 8) | m)
//   y_out      bf16 [H, TG]             (natural order [0..H-1])
//   exp_meta   i32  [384]               (idx 256 = fallback e_base when param e_base < 0 -> zero host patching!)
// Index space: [TG << g_shift]. Params: g_shift, e_base (if >=0 direct; if <0 read exp_meta[256]).
#include "g2m_math_gaudi2.h"

void main(tensor y_w2, tensor c_scale_w2, tensor exp_as, tensor idx_local, tensor tok_em, tensor y_out,
          tensor exp_meta, int g_shift, int e_base)
{
    const int stage_j = (g_shift >> 12) & 1;
    const int indirect_ge = (g_shift >> 11) & 1;
    int eb = e_base;
    if (!indirect_ge && eb < 0) {
        int5 ebc = {256, 0, 0, 0, 0};
        eb = s_i32_ld_g((__global__ int*)gen_addr(ebc, exp_meta));
    }
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(y_out, 0) >> 8;  // 20
    const int JJ = get_dim_size(idx_local, 0);   // 6
    const int f32_out = (g_shift >> 10) & 1;
    const int hilo = (g_shift >> 9) & 1;
    const int accum = (g_shift >> 8) & 1;
    const int gs_raw = g_shift & 0xff;
    const int g_sh = (gs_raw > 0) ? gs_raw : 0;
    const int n_gsl = 1 << g_sh;
    const int g_mask = n_gsl - 1;
    const int g_blk = (NG + n_gsl - 1) >> g_sh;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp >> g_sh;
        const int sl = pp & g_mask;
        const int g_beg = sl * g_blk;
        const int g_end_raw = g_beg + g_blk;
        const int g_end = (g_end_raw < NG) ? g_end_raw : NG;
        if (g_beg >= g_end) continue;

        if (stage_j) {
            // Canonical j-slot F32 EO staging: writes each active expert's contribution to y_out[:, t*JJ + j]
            // so multi-pass overflow sums in exact canonical j=0..JJ-1 order (0 FP32 non-associativity drift!).
            const float64 lo_s = 0.0625f;
#pragma loop_unroll(1)
            for (int j = 0; j < JJ; ++j) {
                int5 ic = {j, t, 0, 0, 0};
                const int il = s_i32_ld_g((__global__ int*)gen_addr(ic, idx_local));
                int em = -1;
                if (il >= 0) {
                    int5 tmc = {0, j, t, 0, 0};
                    em = s_i32_ld_g((__global__ int*)gen_addr(tmc, tok_em));
                }
                int5 oc = {0, t * JJ + j, 0, 0, 0};
                if (em < 0) {
                    if (accum) continue;
                    const float64 zf = (float64)0.0f;
#pragma loop_unroll(1)
                    for (int g = g_beg; g < g_end; ++g) {
                        const int n0 = g << 8;
                        oc[0] = n0;       v_f32_st_tnsr(oc, y_out, zf);
                        oc[0] = n0 + 64;  v_f32_st_tnsr(oc, y_out, zf);
                        oc[0] = n0 + 128; v_f32_st_tnsr(oc, y_out, zf);
                        oc[0] = n0 + 192; v_f32_st_tnsr(oc, y_out, zf);
                    }
                    continue;
                }
                const int e = em >> 8;
                const int m = em & 0xff;
                int ge = eb + e;
                if (indirect_ge) {
                    int5 mc = {e, 0, 0, 0, 0};
                    ge = s_i32_ld_g((__global__ int*)gen_addr(mc, exp_meta));
                }
                int5 asc = {0, m, e, 0, 0};
                const float64 as0 = (float64)s_f32_ld_g((__global__ float*)gen_addr(asc, exp_as));
                int5 ych = {0, hilo ? (m << 1) : m, e, 0, 0};
                int5 ycl = {0, (m << 1) + 1, e, 0, 0};
                int5 cc  = {0, ge, 0, 0, 0};
#pragma loop_unroll(1)
                for (int g = g_beg; g < g_end; ++g) {
                    const int n0 = g << 8;
                    ych[0] = n0; ycl[0] = n0; cc[0] = n0;
                    float64_pair_t fa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ych, y_w2, SW_L0CS));
                    if (hilo) {
                        const float64_pair_t fla = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ycl, y_w2, SW_L0CS));
                        fa.v1 += fla.v1 * lo_s;
                        fa.v2 += fla.v2 * lo_s;
                    }
                    const float64_pair_t sa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc, c_scale_w2));
                    const float64 sa0 = (fa.v1 * sa.v1) * as0;
                    const float64 sb0 = (fa.v2 * sa.v2) * as0;

                    ych[0] = n0 + 128; ycl[0] = n0 + 128; cc[0] = n0 + 128;
                    float64_pair_t fb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ych, y_w2, SW_L0CS));
                    if (hilo) {
                        const float64_pair_t flb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ycl, y_w2, SW_L0CS));
                        fb.v1 += flb.v1 * lo_s;
                        fb.v2 += flb.v2 * lo_s;
                    }
                    const float64_pair_t sb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc, c_scale_w2));
                    const float64 sa1 = (fb.v1 * sb.v1) * as0;
                    const float64 sb1 = (fb.v2 * sb.v2) * as0;

                    const float64_pair_t out0 = g2m_nat_to_eo(sa0, sa1);
                    const float64_pair_t out1 = g2m_nat_to_eo(sb0, sb1);
                    oc[0] = n0;       v_f32_st_tnsr(oc, y_out, out0.v1);
                    oc[0] = n0 + 64;  v_f32_st_tnsr(oc, y_out, out0.v2);
                    oc[0] = n0 + 128; v_f32_st_tnsr(oc, y_out, out1.v1);
                    oc[0] = n0 + 192; v_f32_st_tnsr(oc, y_out, out1.v2);
                }
            }
            continue;
        }

        int e_act[6];
        int ge_act[6];
        int m_act[6];
        float as_act[6];
        int n_act = 0;

        for (int j = 0; j < JJ; ++j) {
            int5 ic = {j, t, 0, 0, 0};
            if (s_i32_ld_g((__global__ int*)gen_addr(ic, idx_local)) < 0) continue;
            int5 tmc = {0, j, t, 0, 0};
            const int em = s_i32_ld_g((__global__ int*)gen_addr(tmc, tok_em));
            if (em < 0) continue;
            const int e = em >> 8;
            const int m = em & 0xff;
            int5 asc = {0, m, e, 0, 0};
            e_act[n_act] = e;
            if (indirect_ge) {
                int5 mc = {e, 0, 0, 0, 0};
                ge_act[n_act] = s_i32_ld_g((__global__ int*)gen_addr(mc, exp_meta));
            } else {
                ge_act[n_act] = eb + e;
            }
            m_act[n_act] = m;
            as_act[n_act] = s_f32_ld_g((__global__ float*)gen_addr(asc, exp_as));
            ++n_act;
        }

#define G2M_RED_STORE_256(SA0, SA1, SB0, SB1) do { \
        if (f32_out) { \
            float64_pair_t out0_ = g2m_nat_to_eo((SA0), (SA1)); \
            float64_pair_t out1_ = g2m_nat_to_eo((SB0), (SB1)); \
            if (accum) { \
                oc[0] = n0;       out0_.v1 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS); \
                oc[0] = n0 + 64;  out0_.v2 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS); \
                oc[0] = n0 + 128; out1_.v1 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS); \
                oc[0] = n0 + 192; out1_.v2 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS); \
            } \
            oc[0] = n0;       v_f32_st_tnsr(oc, y_out, out0_.v1); \
            oc[0] = n0 + 64;  v_f32_st_tnsr(oc, y_out, out0_.v2); \
            oc[0] = n0 + 128; v_f32_st_tnsr(oc, y_out, out1_.v1); \
            oc[0] = n0 + 192; v_f32_st_tnsr(oc, y_out, out1_.v2); \
        } else if (accum) { \
            float64_pair_t out0_ = v_convert_bf16_to_f32_all_b(g2m_f32_pair_to_bf16_fast((SA0), (SA1))); \
            float64_pair_t out1_ = v_convert_bf16_to_f32_all_b(g2m_f32_pair_to_bf16_fast((SB0), (SB1))); \
            oc[0] = n0; \
            const float64_pair_t p0_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(oc, y_out, SW_L0CS)); \
            oc[0] = n0 + 128; \
            const float64_pair_t p1_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(oc, y_out, SW_L0CS)); \
            out0_.v1 += p0_.v1; out0_.v2 += p0_.v2; \
            out1_.v1 += p1_.v1; out1_.v2 += p1_.v2; \
            oc[0] = n0;       v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(out0_)); \
            oc[0] = n0 + 128; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(out1_)); \
        } else { \
            oc[0] = n0;       v_bf16_st_tnsr(oc, y_out, g2m_f32_pair_to_bf16_fast((SA0), (SA1))); \
            oc[0] = n0 + 128; v_bf16_st_tnsr(oc, y_out, g2m_f32_pair_to_bf16_fast((SB0), (SB1))); \
        } \
    } while (0)

        if (n_act == 0) {
            if (accum) continue;
            int5 oc = {0, t, 0, 0, 0};
            if (f32_out) {
                const float64 zf = (float64)0.0f;
                for (int g = g_beg; g < g_end; ++g) {
                    const int n0 = g << 8;
                    oc[0] = n0;       v_f32_st_tnsr(oc, y_out, zf);
                    oc[0] = n0 + 64;  v_f32_st_tnsr(oc, y_out, zf);
                    oc[0] = n0 + 128; v_f32_st_tnsr(oc, y_out, zf);
                    oc[0] = n0 + 192; v_f32_st_tnsr(oc, y_out, zf);
                }
            } else {
                const bfloat128 z = (bfloat128)0;
                for (int g = g_beg; g < g_end; ++g) {
                    const int n0 = g << 8;
                    oc[0] = n0;       v_bf16_st_tnsr(oc, y_out, z);
                    oc[0] = n0 + 128; v_bf16_st_tnsr(oc, y_out, z);
                }
            }
        } else if (hilo) {
            const float64 lo_s = 0.0625f;
            int5 oc = {0, t, 0, 0, 0};
            if (n_act == 1) {
                const int ge0 = ge_act[0];
                const float64 as0 = (float64)as_act[0];
                int5 ych = {0, m_act[0] << 1, e_act[0], 0, 0};
                int5 ycl = {0, (m_act[0] << 1) + 1, e_act[0], 0, 0};
                int5 cc  = {0, ge0, 0, 0, 0};
#pragma loop_unroll(1)
                for (int g = g_beg; g < g_end; ++g) {
                    const int n0 = g << 8;
                    ych[0] = n0; ycl[0] = n0; cc[0] = n0;
                    const float64_pair_t fha = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ych, y_w2, SW_L0CS));
                    const float64_pair_t fla = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ycl, y_w2, SW_L0CS));
                    const float64_pair_t sa  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc, c_scale_w2));
                    const float64 sa0 = (fha.v1 + fla.v1 * lo_s) * sa.v1 * as0;
                    const float64 sb0 = (fha.v2 + fla.v2 * lo_s) * sa.v2 * as0;

                    ych[0] = n0 + 128; ycl[0] = n0 + 128; cc[0] = n0 + 128;
                    const float64_pair_t fhb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ych, y_w2, SW_L0CS));
                    const float64_pair_t flb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ycl, y_w2, SW_L0CS));
                    const float64_pair_t sb  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc, c_scale_w2));
                    const float64 sa1 = (fhb.v1 + flb.v1 * lo_s) * sb.v1 * as0;
                    const float64 sb1 = (fhb.v2 + flb.v2 * lo_s) * sb.v2 * as0;

                    G2M_RED_STORE_256(sa0, sa1, sb0, sb1);
                }
            } else {
                // Software-pipelined across (g, a): hides HBM latency across all n_act experts (0 VLM spills!).
                const int g0 = g_beg << 8;
                int5 ych = {g0, m_act[0] << 1, e_act[0], 0, 0};
                int5 ycl = {g0, (m_act[0] << 1) + 1, e_act[0], 0, 0};
                int5 cc  = {g0, ge_act[0], 0, 0, 0};
                bfloat128 ha = v_bf16_ld_tnsr_b(ych, y_w2, SW_L0CS);
                bfloat128 la = v_bf16_ld_tnsr_b(ycl, y_w2, SW_L0CS);
                bfloat128 ca = v_bf16_ld_tnsr_b(cc, c_scale_w2);
                ych[0] = g0 + 128; ycl[0] = g0 + 128; cc[0] = g0 + 128;
                bfloat128 hb = v_bf16_ld_tnsr_b(ych, y_w2, SW_L0CS);
                bfloat128 lb = v_bf16_ld_tnsr_b(ycl, y_w2, SW_L0CS);
                bfloat128 cb = v_bf16_ld_tnsr_b(cc, c_scale_w2);
#pragma loop_unroll(1)
                for (int g = g_beg; g < g_end; ++g) {
                    const int n0 = g << 8;
                    float64 sa0 = 0.0f, sb0 = 0.0f, sa1 = 0.0f, sb1 = 0.0f;
#pragma loop_unroll(1)
                    for (int a = 0; a < n_act; ++a) {
                        const bfloat128 c_ha = ha, c_la = la, c_ca = ca;
                        const bfloat128 c_hb = hb, c_lb = lb, c_cb = cb;
                        const int has_next_a = (a + 1 < n_act);
                        if (has_next_a || (g + 1 < g_end)) {
                            const int na = has_next_a ? (a + 1) : 0;
                            const int nn = has_next_a ? n0 : ((g + 1) << 8);
                            int5 nych = {nn, m_act[na] << 1, e_act[na], 0, 0};
                            int5 nycl = {nn, (m_act[na] << 1) + 1, e_act[na], 0, 0};
                            int5 ncc  = {nn, ge_act[na], 0, 0, 0};
                            ha = v_bf16_ld_tnsr_b(nych, y_w2, SW_L0CS);
                            la = v_bf16_ld_tnsr_b(nycl, y_w2, SW_L0CS);
                            ca = v_bf16_ld_tnsr_b(ncc, c_scale_w2);
                            nych[0] = nn + 128; nycl[0] = nn + 128; ncc[0] = nn + 128;
                            hb = v_bf16_ld_tnsr_b(nych, y_w2, SW_L0CS);
                            lb = v_bf16_ld_tnsr_b(nycl, y_w2, SW_L0CS);
                            cb = v_bf16_ld_tnsr_b(ncc, c_scale_w2);
                        }
                        const float64 asa = (float64)as_act[a];
                        const float64_pair_t fha = v_convert_bf16_to_f32_all_b(c_ha);
                        const float64_pair_t fla = v_convert_bf16_to_f32_all_b(c_la);
                        const float64_pair_t sa  = v_convert_bf16_to_f32_all_b(c_ca);
                        sa0 += (fha.v1 + fla.v1 * lo_s) * sa.v1 * asa;
                        sb0 += (fha.v2 + fla.v2 * lo_s) * sa.v2 * asa;

                        const float64_pair_t fhb = v_convert_bf16_to_f32_all_b(c_hb);
                        const float64_pair_t flb = v_convert_bf16_to_f32_all_b(c_lb);
                        const float64_pair_t sb  = v_convert_bf16_to_f32_all_b(c_cb);
                        sa1 += (fhb.v1 + flb.v1 * lo_s) * sb.v1 * asa;
                        sb1 += (fhb.v2 + flb.v2 * lo_s) * sb.v2 * asa;
                    }
                    G2M_RED_STORE_256(sa0, sa1, sb0, sb1);
                }
            }
        } else if (n_act == 1) {
            const int ge0 = ge_act[0];
            const float64 as0 = (float64)as_act[0];
            int5 yc = {g_beg << 8, m_act[0], e_act[0], 0, 0};
            int5 cc = {g_beg << 8, ge0, 0, 0, 0};
            int5 oc = {0, t, 0, 0, 0};
            bfloat128 xa = v_bf16_ld_tnsr_b(yc, y_w2, SW_L0CS);
            bfloat128 ca = v_bf16_ld_tnsr_b(cc, c_scale_w2);
            yc[0] = (g_beg << 8) + 128;
            cc[0] = (g_beg << 8) + 128;
            bfloat128 xb = v_bf16_ld_tnsr_b(yc, y_w2, SW_L0CS);
            bfloat128 cb = v_bf16_ld_tnsr_b(cc, c_scale_w2);
#pragma loop_unroll(1)
            for (int g = g_beg; g < g_end; ++g) {
                bfloat128 nxa = xa, nxb = xb, nca = ca, ncb = cb;
                if (g + 1 < g_end) {
                    const int n1 = (g + 1) << 8;
                    yc[0] = n1;       nxa = v_bf16_ld_tnsr_b(yc, y_w2, SW_L0CS);
                    cc[0] = n1;       nca = v_bf16_ld_tnsr_b(cc, c_scale_w2);
                    yc[0] = n1 + 128; nxb = v_bf16_ld_tnsr_b(yc, y_w2, SW_L0CS);
                    cc[0] = n1 + 128; ncb = v_bf16_ld_tnsr_b(cc, c_scale_w2);
                }
                const float64_pair_t fa = v_convert_bf16_to_f32_all_b(xa);
                const float64_pair_t sa = v_convert_bf16_to_f32_all_b(ca);
                const float64_pair_t fb = v_convert_bf16_to_f32_all_b(xb);
                const float64_pair_t sb = v_convert_bf16_to_f32_all_b(cb);
                const int n0 = g << 8;
                const float64 sa0 = fa.v1 * (sa.v1 * as0);
                const float64 sb0 = fa.v2 * (sa.v2 * as0);
                const float64 sa1 = fb.v1 * (sb.v1 * as0);
                const float64 sb1 = fb.v2 * (sb.v2 * as0);
                G2M_RED_STORE_256(sa0, sa1, sb0, sb1);
                xa = nxa; xb = nxb;
                ca = nca; cb = ncb;
            }
        } else if (n_act == 2) {
            const float64 as0 = (float64)as_act[0];
            const float64 as1 = (float64)as_act[1];
            const int g0 = g_beg << 8;
            int5 oc  = {0, t, 0, 0, 0};
            int5 yc0 = {g0, m_act[0], e_act[0], 0, 0};
            int5 cc0 = {g0, ge_act[0], 0, 0, 0};
            int5 yc1 = {g0, m_act[1], e_act[1], 0, 0};
            int5 cc1 = {g0, ge_act[1], 0, 0, 0};
            bfloat128 p0a = v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS);
            bfloat128 c0a = v_bf16_ld_tnsr_b(cc0, c_scale_w2);
            bfloat128 p1a = v_bf16_ld_tnsr_b(yc1, y_w2, SW_L0CS);
            bfloat128 c1a = v_bf16_ld_tnsr_b(cc1, c_scale_w2);
            yc0[0] = g0 + 128; cc0[0] = g0 + 128;
            yc1[0] = g0 + 128; cc1[0] = g0 + 128;
            bfloat128 p0b = v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS);
            bfloat128 c0b = v_bf16_ld_tnsr_b(cc0, c_scale_w2);
            bfloat128 p1b = v_bf16_ld_tnsr_b(yc1, y_w2, SW_L0CS);
            bfloat128 c1b = v_bf16_ld_tnsr_b(cc1, c_scale_w2);
#pragma loop_unroll(1)
            for (int g = g_beg; g < g_end; ++g) {
                const int n0 = g << 8;
                const float64_pair_t f0a = v_convert_bf16_to_f32_all_b(p0a);
                const float64_pair_t s0a = v_convert_bf16_to_f32_all_b(c0a);
                const float64_pair_t f0b = v_convert_bf16_to_f32_all_b(p0b);
                const float64_pair_t s0b = v_convert_bf16_to_f32_all_b(c0b);
                if (g + 1 < g_end) {
                    const int n1 = (g + 1) << 8;
                    yc0[0] = n1;       p0a = v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS);
                    cc0[0] = n1;       c0a = v_bf16_ld_tnsr_b(cc0, c_scale_w2);
                    yc0[0] = n1 + 128; p0b = v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS);
                    cc0[0] = n1 + 128; c0b = v_bf16_ld_tnsr_b(cc0, c_scale_w2);
                }
                float64 sa0 = f0a.v1 * (s0a.v1 * as0);
                float64 sb0 = f0a.v2 * (s0a.v2 * as0);
                float64 sa1 = f0b.v1 * (s0b.v1 * as0);
                float64 sb1 = f0b.v2 * (s0b.v2 * as0);

                const float64_pair_t f1a = v_convert_bf16_to_f32_all_b(p1a);
                const float64_pair_t s1a = v_convert_bf16_to_f32_all_b(c1a);
                const float64_pair_t f1b = v_convert_bf16_to_f32_all_b(p1b);
                const float64_pair_t s1b = v_convert_bf16_to_f32_all_b(c1b);
                if (g + 1 < g_end) {
                    const int n1 = (g + 1) << 8;
                    yc1[0] = n1;       p1a = v_bf16_ld_tnsr_b(yc1, y_w2, SW_L0CS);
                    cc1[0] = n1;       c1a = v_bf16_ld_tnsr_b(cc1, c_scale_w2);
                    yc1[0] = n1 + 128; p1b = v_bf16_ld_tnsr_b(yc1, y_w2, SW_L0CS);
                    cc1[0] = n1 + 128; c1b = v_bf16_ld_tnsr_b(cc1, c_scale_w2);
                }
                sa0 = v_f32_mac_b(f1a.v1, s1a.v1 * as1, sa0);
                sb0 = v_f32_mac_b(f1a.v2, s1a.v2 * as1, sb0);
                sa1 = v_f32_mac_b(f1b.v1, s1b.v1 * as1, sa1);
                sb1 = v_f32_mac_b(f1b.v2, s1b.v2 * as1, sb1);
                G2M_RED_STORE_256(sa0, sa1, sb0, sb1);
            }
        } else {
            // Software-pipelined across (g, a) for n_act >= 3 (critical for TP8/TP4 where n_act == 6!).
            int5 oc = {0, t, 0, 0, 0};
            const int g0 = g_beg << 8;
            int5 yc0 = {g0, m_act[0], e_act[0], 0, 0};
            int5 cc0 = {g0, ge_act[0], 0, 0, 0};
            bfloat128 pa = v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS);
            bfloat128 ca = v_bf16_ld_tnsr_b(cc0, c_scale_w2);
            yc0[0] = g0 + 128; cc0[0] = g0 + 128;
            bfloat128 pb = v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS);
            bfloat128 cb = v_bf16_ld_tnsr_b(cc0, c_scale_w2);
#pragma loop_unroll(1)
            for (int g = g_beg; g < g_end; ++g) {
                const int n0 = g << 8;
                float64 sa0 = 0.0f, sb0 = 0.0f, sa1 = 0.0f, sb1 = 0.0f;
#pragma loop_unroll(1)
                for (int a = 0; a < n_act; ++a) {
                    const bfloat128 c_pa = pa, c_ca = ca;
                    const bfloat128 c_pb = pb, c_cb = cb;
                    const int has_next_a = (a + 1 < n_act);
                    if (has_next_a || (g + 1 < g_end)) {
                        const int na = has_next_a ? (a + 1) : 0;
                        const int nn = has_next_a ? n0 : ((g + 1) << 8);
                        int5 nyc = {nn, m_act[na], e_act[na], 0, 0};
                        int5 ncc = {nn, ge_act[na], 0, 0, 0};
                        pa = v_bf16_ld_tnsr_b(nyc, y_w2, SW_L0CS);
                        ca = v_bf16_ld_tnsr_b(ncc, c_scale_w2);
                        nyc[0] = nn + 128; ncc[0] = nn + 128;
                        pb = v_bf16_ld_tnsr_b(nyc, y_w2, SW_L0CS);
                        cb = v_bf16_ld_tnsr_b(ncc, c_scale_w2);
                    }
                    const float64 asa = (float64)as_act[a];
                    const float64_pair_t fa = v_convert_bf16_to_f32_all_b(c_pa);
                    const float64_pair_t sa = v_convert_bf16_to_f32_all_b(c_ca);
                    const float64_pair_t fb = v_convert_bf16_to_f32_all_b(c_pb);
                    const float64_pair_t sb = v_convert_bf16_to_f32_all_b(c_cb);
                    if (a == 0) {
                        sa0 = fa.v1 * (sa.v1 * asa);
                        sb0 = fa.v2 * (sa.v2 * asa);
                        sa1 = fb.v1 * (sb.v1 * asa);
                        sb1 = fb.v2 * (sb.v2 * asa);
                    } else {
                        sa0 = v_f32_mac_b(fa.v1, sa.v1 * asa, sa0);
                        sb0 = v_f32_mac_b(fa.v2, sa.v2 * asa, sb0);
                        sa1 = v_f32_mac_b(fb.v1, sb.v1 * asa, sa1);
                        sb1 = v_f32_mac_b(fb.v2, sb.v2 * asa, sb1);
                    }
                }
                G2M_RED_STORE_256(sa0, sa1, sb0, sb1);
            }
        }
#undef G2M_RED_STORE_256
    }
}
