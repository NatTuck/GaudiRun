// DSV4.1f 24-TPC Fused Rescaled Clamped SwiGLU * top_w + Dynamic Per-Row PoT FP8_143 Quant for Active-Only SRAM MoE!
// For each active expert k and token row m = par, par + p_step, ...:
//   Pass 1: loads y_w13 (9 x 512 BF16) + c_scale_w13 (256-col interleave matching y_w13 -> 0 shuffles!),
//           rescales by (c_scale * exp_sx[m, e]), evaluates clamped SwiGLU * tw, tracks row amax, and caches BF16 in sw_buf[18].
//   Pass 2: computes tight PoT scale exp_as[m, e] and writes natural FP8_143 act_exp[F, m, e] via g2m_bf16_pair_to_f8_143_fast.
//
// Tensors (TPC dim 0 fastest):
//   y_w13       bf16 [2F, M_cap, K_CHUNK]  (2F = 4608, 256-col interleaved)
//   c_scale_w13 bf16 [2F, E_all]           (exact matching 256-col interleave from dsv41_mxfp4_chan_scale)
//   exp_cnt     i32  [64, E_loc]
//   exp_tw      f32  [256, E_loc]
//   exp_sx      f32  [256, E_loc]          (input activation per-row PoT scale gathered alongside exp_tw)
//   exp_meta    i32  [96, 2]               (row 0: global expert index g_e, row 1: local expert index e, or -1)
//   act_exp     u8   [F, M_cap, E_loc]     (F = 2304, natural FP8_143 for MME w2)
//   exp_as      f32  [64, 256, E_loc]     (per-row PoT scale written for dsv41_moe_mme_reduce_f8; 256B cacheline per m!)
// Index space: [p_step * k_chunk] (per-row work items so row amax stays completely register/VLM local!).
// Params: limit (10.0f), k_off (chunk base into exp_meta), k_chunk, par_shift.
#include "g2m_math_gaudi2.h"

__local__ bfloat128 sw_buf[18];

static inline float64 swiglu64(float64 g, float64 u, float limit, float tw) {
    const float64 gc = v_f32_min_b(g, limit);
    const float64 uct = v_f32_min_b(v_f32_max_b(u, -limit), limit) * tw;
    return (gc * g2m_sigmoid(gc)) * uct;
}

void main(tensor y_w13, tensor c_scale_w13, tensor exp_cnt, tensor exp_tw, tensor exp_sx,
          tensor exp_meta, tensor act_exp, tensor exp_as,
          float limit, int k_off, int k_chunk, int par_shift)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int F = get_dim_size(act_exp, 0);
    const int NB = (F + 255) >> 8;  // 9 for 2304, 3 for 576 (HW pads OOB loads with 0 & clips stores at dim0=F)
    if (NB > 9) return;
    const int direct = (k_chunk <= 0) ? 1 : 0;
    const int KC = direct ? 1 : k_chunk;
    const int hilo = (par_shift >> 8) & 1;
    const int flat_mode = ((par_shift >> 10) & 1) && !direct;
    const int p_sh_raw = par_shift & 0xff;
    const int p_sh = (p_sh_raw > 0) ? p_sh_raw : 0;
    const int p_step = 1 << p_sh;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        int acc = 0;
        int k_cur = 0;
        int row = pp;
        int k = 0, e = 0, g_e = 0, cnt = 0, m = 0;
        if (!flat_mode) {
            // Bijective (par, k) scatter: spreads both par=0..p_step-1 AND tier-sorted hot experts uniformly across all 24 TPCs.
            const int par = pp & (p_step - 1);
            const int k_base = pp >> p_sh;
            k = direct ? 0 : ((k_base + par * 19) % KC);
            if (direct) {
                e = -k_chunk - 1;
                g_e = k_off;
                if (e < 0 || g_e < 0) continue;
            } else {
                const int meta_k = k_off + k;

                int5 mc_e = {meta_k, 1, 0, 0, 0};
                e = s_i32_ld_g((__global__ int*)gen_addr(mc_e, exp_meta));
                if (e < 0) continue;

                int5 mc_g = {meta_k, 0, 0, 0, 0};
                g_e = s_i32_ld_g((__global__ int*)gen_addr(mc_g, exp_meta));
                if (g_e < 0) continue;
            }

            int5 cc = {0, e, 0, 0, 0};
            cnt = s_i32_ld_g((__global__ int*)gen_addr(cc, exp_cnt));
            m = par;
        }

        for (;;) {
            if (flat_mode) {
                // Phase 8 W2.2: Exact 1-row-per-TPC flat active (k, m) distribution across all 24 TPCs!
                while (k_cur < KC) {
                    const int meta_k = k_off + k_cur;
                    int5 mc_e = {meta_k, 1, 0, 0, 0};
                    const int ek = s_i32_ld_g((__global__ int*)gen_addr(mc_e, exp_meta));
                    if (ek < 0) { ++k_cur; continue; }
                    int5 mc_g = {meta_k, 0, 0, 0, 0};
                    const int gek = s_i32_ld_g((__global__ int*)gen_addr(mc_g, exp_meta));
                    if (gek < 0) { ++k_cur; continue; }
                    int5 cc = {0, ek, 0, 0, 0};
                    const int c = s_i32_ld_g((__global__ int*)gen_addr(cc, exp_cnt));
                    if (row < acc + c) {
                        k = k_cur;
                        e = ek;
                        g_e = gek;
                        m = row - acc;
                        break;
                    }
                    acc += c;
                    ++k_cur;
                }
                if (k_cur >= KC) break;
            } else {
                if (m >= cnt) break;
            }
            int5 twc = {m, e, 0, 0, 0};
            const float tw = s_f32_ld_g((__global__ float*)gen_addr(twc, exp_tw));
            const float sx = s_f32_ld_g((__global__ float*)gen_addr(twc, exp_sx));

            float64 amax = 0.0f;
            int5 ic = {0, m, k, 0, 0};
            int5 csc = {0, g_e, 0, 0, 0};

#pragma loop_unroll(1)
            for (int b = 0; b < NB; ++b) {
                const int in0 = b << 9;
                ic[0] = in0;       csc[0] = in0;
                const bfloat128 y0 = v_bf16_ld_tnsr_b(ic, y_w13, SW_L0CS);
                const bfloat128 c0 = v_bf16_ld_tnsr_b(csc, c_scale_w13);
                ic[0] = in0 + 128; csc[0] = in0 + 128;
                const bfloat128 y1 = v_bf16_ld_tnsr_b(ic, y_w13, SW_L0CS);
                const bfloat128 c1 = v_bf16_ld_tnsr_b(csc, c_scale_w13);

                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(y0);
                const float64_pair_t s0 = v_convert_bf16_to_f32_all_b(c0);
                const float64 o0 = swiglu64(f0.v1 * s0.v1 * sx, f0.v2 * s0.v2 * sx, limit, tw);
                amax = v_f32_max_b(amax, v_f32_abs_b(o0));

                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(y1);
                const float64_pair_t s1 = v_convert_bf16_to_f32_all_b(c1);
                const float64 o1 = swiglu64(f1.v1 * s1.v1 * sx, f1.v2 * s1.v2 * sx, limit, tw);
                amax = v_f32_max_b(amax, v_f32_abs_b(o1));
                sw_buf[(b << 1) + 0] = g2m_f32_pair_to_bf16_fast(o0, o1);

                ic[0] = in0 + 256; csc[0] = in0 + 256;
                const bfloat128 y2 = v_bf16_ld_tnsr_b(ic, y_w13, SW_L0CS);
                const bfloat128 c2 = v_bf16_ld_tnsr_b(csc, c_scale_w13);
                ic[0] = in0 + 384; csc[0] = in0 + 384;
                const bfloat128 y3 = v_bf16_ld_tnsr_b(ic, y_w13, SW_L0CS);
                const bfloat128 c3 = v_bf16_ld_tnsr_b(csc, c_scale_w13);

                const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(y2);
                const float64_pair_t s2 = v_convert_bf16_to_f32_all_b(c2);
                const float64 o2 = swiglu64(f2.v1 * s2.v1 * sx, f2.v2 * s2.v2 * sx, limit, tw);
                amax = v_f32_max_b(amax, v_f32_abs_b(o2));

                const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(y3);
                const float64_pair_t s3 = v_convert_bf16_to_f32_all_b(c3);
                const float64 o3 = swiglu64(f3.v1 * s3.v1 * sx, f3.v2 * s3.v2 * sx, limit, tw);
                amax = v_f32_max_b(amax, v_f32_abs_b(o3));
                sw_buf[(b << 1) + 1] = g2m_f32_pair_to_bf16_fast(o2, o3);
            }

            if (hilo) {
                const float64 row_max = g2m_max64(amax);
                const float64 scale_raw = v_f32_max_b(row_max, 1.0e-30f) * (1.0f / 240.0f);
                const float64 inv = v_f32_sel_leq_f32_b(row_max, 1.0e-30f, 0.0f, g2m_recip(scale_raw));
                const float64 scale = v_f32_sel_leq_f32_b(row_max, 1.0e-30f, 1.0f, scale_raw);
                int5 asc = {0, m, e, 0, 0};
                v_f32_st_tnsr(asc, exp_as, scale);

                int5 oc_hi = {0, m << 1, e, 0, 0};
                int5 oc_lo = {0, (m << 1) + 1, e, 0, 0};
#pragma loop_unroll(1)
                for (int b = 0; b < NB; ++b) {
                    const int k0 = b << 8;
                    const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(sw_buf[(b << 1) + 0]);
                    const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(sw_buf[(b << 1) + 1]);
                    const g2m_u8_pair_t hl = g2m_f32_quad_to_f8_143_hilo(f0.v1 * inv, f0.v2 * inv, f1.v1 * inv, f1.v2 * inv);
                    oc_hi[0] = k0;
                    oc_lo[0] = k0;
                    v_u8_st_tnsr(oc_hi, act_exp, hl.hi);
                    v_u8_st_tnsr(oc_lo, act_exp, hl.lo);
                }
            } else {
                const g2m_pot_scale_t ps = g2m_exact_scale_from_amax(g2m_max64(amax));
                int5 asc = {0, m, e, 0, 0};
                v_f32_st_tnsr(asc, exp_as, ps.scale);

                int5 oc = {0, m, e, 0, 0};
#pragma loop_unroll(3)
                for (int b = 0; b < NB; ++b) {
                    oc[0] = b << 8;
                    const bfloat128 p0 = sw_buf[(b << 1) + 0] * ps.inv_bf16;
                    const bfloat128 p1 = sw_buf[(b << 1) + 1] * ps.inv_bf16;
                    v_u8_st_tnsr(oc, act_exp, g2m_bf16_pair_to_f8_143_fast_sub(p0, p1));
                }
            }
            if (flat_mode) row += 24;
            else m += p_step;
        }
    }
}
