// DSV4.1f 24-TPC Fused Rescaled Clamped SwiGLU * top_w + Dynamic Per-Row PoT/HiLo FP8_143 Quant for Paged Flat-Row MoE!
// Boost Wave 5E (0-spill): 4 upfront HBM/L0 loads per 128-col pair (b2=0..17) + 2-wide lockstep SWIGLU_F32_PAIR
// (bit-exact e*r sigmoid, zero volatile scheduling barriers, peak VRF <= 26 -> 0 compiler VLM spills!).
//
// Tensors (TPC dim 0 fastest):
//   y_w13_flat   bf16 [2F, Y13_ROWS]    (2F = 4608, 256-col interleaved)
//   c_scale_w13  bf16 [2F, E_all]       (exact matching 256-col interleave)
//   exp_tw_flat  f32  [64, MAX_ROWS]    (256B cacheline-isolated per flat row r)
//   exp_sx_flat  f32  [64, MAX_ROWS]    (256B cacheline-isolated per flat row r)
//   exp_meta     i32  [1024]            ([0..127]=g_e, [128..255]=e, [384+e]=row_off, [512+e]=y13_off, [640+e]=cnt)
//   act_exp_flat u8   [F, ACT_ROWS]     (row r if !hilo; 2*r & 2*r+1 if hilo)
//   exp_as_flat  f32  [64, MAX_ROWS]    (256B cacheline per flat row r)
// Index space: [24] when (par_shift & 0x200), else [(1 << p_sh) * k_chunk].
// Params: limit (10.0f), k_off, k_chunk, par_shift (p_sh | (hilo << 8) | (balanced24 << 9)).
#include "g2m_math_gaudi2.h"

__local__ bfloat128 sw_buf[18];
__local__ bfloat128 cs_buf[36];

// 2-wide lockstep clamped SwiGLU * tw (bit-exact to 2x swiglu64, 3-iter NR exact for d in [1,2], 0 compiler spills!).
#define SWIGLU_F32_PAIR(G0, U0, G1, U1, LIM, TW, O0, O1) do { \
        const float64 gc0_ = v_f32_min_b((G0), (LIM)); \
        const float64 gc1_ = v_f32_min_b((G1), (LIM)); \
        const float64 t0_ = v_f32_max_b(-v_f32_abs_b(gc0_), -87.0f) * 1.4426950408889634f; \
        const float64 t1_ = v_f32_max_b(-v_f32_abs_b(gc1_), -87.0f) * 1.4426950408889634f; \
        const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE); \
        const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE); \
        const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0); \
        const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0); \
        float64 p0_ = v_f32_mac_b((float64)0.0013333558f, f0_, 0.0096181291f); \
        float64 p1_ = v_f32_mac_b((float64)0.0013333558f, f1_, 0.0096181291f); \
        p0_ = v_f32_mac_b(p0_, f0_, 0.0555041087f); p1_ = v_f32_mac_b(p1_, f1_, 0.0555041087f); \
        p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f); \
        p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f); \
        p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f); \
        const float64 e0_ = p0_ * as_float64((n0_ + 127) << 23); \
        const float64 e1_ = p1_ * as_float64((n1_ + 127) << 23); \
        const float64 d0_ = 1.0f + e0_, d1_ = 1.0f + e1_; \
        float64 r0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_)); \
        float64 r1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_)); \
        r0_ = r0_ * v_f32_mac_b(-d0_, r0_, 2.0f); r1_ = r1_ * v_f32_mac_b(-d1_, r1_, 2.0f); \
        r0_ = r0_ * v_f32_mac_b(-d0_, r0_, 2.0f); r1_ = r1_ * v_f32_mac_b(-d1_, r1_, 2.0f); \
        r0_ = v_f32_mac_b(r0_, v_f32_mac_b(-d0_, r0_, 1.0f), r0_); \
        r1_ = v_f32_mac_b(r1_, v_f32_mac_b(-d1_, r1_, 1.0f), r1_); \
        const float64 s0_ = v_f32_sel_less_f32_b(gc0_, 0.0f, e0_ * r0_, r0_); \
        const float64 s1_ = v_f32_sel_less_f32_b(gc1_, 0.0f, e1_ * r1_, r1_); \
        const float64 nlim_ = -(LIM); \
        const float64 uct0_ = v_f32_min_b(v_f32_max_b((U0), nlim_), (LIM)) * (TW); \
        const float64 uct1_ = v_f32_min_b(v_f32_max_b((U1), nlim_), (LIM)) * (TW); \
        (O0) = (gc0_ * s0_) * uct0_; \
        (O1) = (gc1_ * s1_) * uct1_; \
    } while (0)

void main(tensor y_w13_flat, tensor c_scale_w13, tensor exp_tw_flat, tensor exp_sx_flat,
          tensor exp_meta, tensor act_exp_flat, tensor exp_as_flat,
          float limit, int k_off, int k_chunk, int par_shift)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int F = get_dim_size(act_exp_flat, 0);
    const int NB = (F + 255) >> 8;  // 9 for 2304, 3 for 576 (HW pads OOB loads with 0 & clips stores at dim0=F)
    if (NB > 9) return;
    const int wide_meta = (get_dim_size(exp_meta, 0) > 1024) ? 1 : 0;
    const int ge_off = wide_meta ? 384 : 0;
    const int e_off  = wide_meta ? 768 : 128;
    const int ro_off = wide_meta ? 1152 : 384;
    const int yo_off = wide_meta ? 1536 : 512;
    const int cn_off = wide_meta ? 1920 : 640;
    const int balanced24 = (par_shift >> 9) & 1;
    const int hilo = (par_shift >> 8) & 1;
    const int p_sh_raw = par_shift & 0xff;
    const int p_sh = (p_sh_raw > 0) ? p_sh_raw : 0;
    const int p_step = balanced24 ? 24 : (1 << p_sh);

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int par = balanced24 ? pp : (pp / k_chunk);
        const int k_beg = balanced24 ? 0 : (pp - par * k_chunk);
        const int k_end = balanced24 ? k_chunk : (k_beg + 1);
        int phase = par;  // Exact global load-balance cursor across all k_chunk experts (+/- 1 row across all 24 TPCs!)

        for (int k = k_beg; k < k_end; ++k) {
            const int meta_k = k_off + k;
            int5 mc0 = {e_off + meta_k, 0, 0, 0, 0};
            int5 mc1 = {ge_off + meta_k, 0, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(mc0, exp_meta));
            const int g_e = s_i32_ld_g((__global__ int*)gen_addr(mc1, exp_meta));
            if (e < 0 || g_e < 0) continue;

            int5 mc2 = {cn_off + e, 0, 0, 0, 0};
            int5 mc3 = {ro_off + e, 0, 0, 0, 0};
            int5 mc4 = {yo_off + e, 0, 0, 0, 0};
            const int cnt = s_i32_ld_g((__global__ int*)gen_addr(mc2, exp_meta));
            const int row_base = s_i32_ld_g((__global__ int*)gen_addr(mc3, exp_meta));
            const int y13_base = s_i32_ld_g((__global__ int*)gen_addr(mc4, exp_meta));
            const int m0 = balanced24 ? phase : par;
            if (balanced24 && cnt > 0 && row_base >= 0) {
                phase -= (cnt % 24);
                if (phase < 0) phase += 24;
            }
            if (cnt <= m0 || row_base < 0) continue;

            // Preload c_scale_w13[0..4*NB-1] (9 KiB) into VLM ONLY when this core processes >= 2 rows of expert k!
            const int preload_cs = ((m0 + p_step) < cnt);
            if (preload_cs) {
                int5 csc = {0, g_e, 0, 0, 0};
#pragma loop_unroll(1)
                for (int b = 0; b < NB; ++b) {
                    const int in0 = b << 9;
                    const int ci = b << 2;
                    csc[0] = in0;       cs_buf[ci + 0] = v_bf16_ld_tnsr_b(csc, c_scale_w13);
                    csc[0] = in0 + 128; cs_buf[ci + 1] = v_bf16_ld_tnsr_b(csc, c_scale_w13);
                    csc[0] = in0 + 256; cs_buf[ci + 2] = v_bf16_ld_tnsr_b(csc, c_scale_w13);
                    csc[0] = in0 + 384; cs_buf[ci + 3] = v_bf16_ld_tnsr_b(csc, c_scale_w13);
                }
            }

#pragma loop_unroll(1)
            for (int m = m0; m < cnt; m += p_step) {
                const int r = row_base + m;
                const int ry = y13_base + m;

                int5 rc = {0, r, 0, 0, 0};
                const float64 tw = v_f32_ld_tnsr_b(rc, exp_tw_flat, SW_L0CS);
                const float64 sx = v_f32_ld_tnsr_b(rc, exp_sx_flat, SW_L0CS);

                float64 amax = 0.0f;
                int5 ic = {0, ry, 0, 0, 0};
                int5 csc = {0, g_e, 0, 0, 0};

                const int n_pairs = NB << 1;  // 18 pairs of 128 cols (0 VLM spills!)
#pragma loop_unroll(1)
                for (int b = 0; b < n_pairs; ++b) {
                    const int in0 = b << 8;
                    const int ci = b << 1;
                    ic[0] = in0;       const bfloat128 y0 = v_bf16_ld_tnsr_b(ic, y_w13_flat, SW_L0CS);
                    ic[0] = in0 + 128; const bfloat128 y1 = v_bf16_ld_tnsr_b(ic, y_w13_flat, SW_L0CS);
                    bfloat128 c0, c1;
                    if (preload_cs) {
                        c0 = cs_buf[ci + 0];
                        c1 = cs_buf[ci + 1];
                    } else {
                        csc[0] = in0;       c0 = v_bf16_ld_tnsr_b(csc, c_scale_w13);
                        csc[0] = in0 + 128; c1 = v_bf16_ld_tnsr_b(csc, c_scale_w13);
                    }

                    const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(y0);
                    const float64_pair_t s0 = v_convert_bf16_to_f32_all_b(c0);
                    const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(y1);
                    const float64_pair_t s1 = v_convert_bf16_to_f32_all_b(c1);
                    float64 o0, o1;
                    SWIGLU_F32_PAIR((f0.v1 * s0.v1) * sx, (f0.v2 * s0.v2) * sx,
                                    (f1.v1 * s1.v1) * sx, (f1.v2 * s1.v2) * sx,
                                    limit, tw, o0, o1);
                    amax = v_f32_max_b(amax, v_f32_max_b(v_f32_abs_b(o0), v_f32_abs_b(o1)));
                    sw_buf[b] = g2m_f32_pair_to_bf16_fast(o0, o1);
                }

                if (hilo) {
                    const float64 row_max = g2m_max64(amax);
                    const float64 scale_raw = v_f32_max_b(row_max, 1.0e-30f) * (1.0f / 240.0f);
                    const float64 inv = v_f32_sel_leq_f32_b(row_max, 1.0e-30f, 0.0f, g2m_recip(scale_raw));
                    const float64 scale = v_f32_sel_leq_f32_b(row_max, 1.0e-30f, 1.0f, scale_raw);
                    int5 asc = {0, r, 0, 0, 0};
                    v_f32_st_tnsr(asc, exp_as_flat, scale);

                    int5 oc_hi = {0, r << 1, 0, 0, 0};
                    int5 oc_lo = {0, (r << 1) + 1, 0, 0, 0};
#pragma loop_unroll(1)
                    for (int b = 0; b < NB; ++b) {
                        const int k0 = b << 8;
                        const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(sw_buf[(b << 1) + 0]);
                        const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(sw_buf[(b << 1) + 1]);
                        const g2m_u8_pair_t hl = g2m_f32_quad_to_f8_143_hilo(f0.v1 * inv, f0.v2 * inv, f1.v1 * inv, f1.v2 * inv);
                        oc_hi[0] = k0;
                        oc_lo[0] = k0;
                        v_u8_st_tnsr(oc_hi, act_exp_flat, hl.hi);
                        v_u8_st_tnsr(oc_lo, act_exp_flat, hl.lo);
                    }
                } else {
                    const g2m_pot_scale_t ps = g2m_exact_scale_from_amax(g2m_max64(amax));
                    int5 asc = {0, r, 0, 0, 0};
                    v_f32_st_tnsr(asc, exp_as_flat, ps.scale);

                    int5 oc = {0, r, 0, 0, 0};
#pragma loop_unroll(3)
                    for (int b = 0; b < NB; ++b) {
                        oc[0] = b << 8;
                        const bfloat128 p0 = sw_buf[(b << 1) + 0] * ps.inv_bf16;
                        const bfloat128 p1 = sw_buf[(b << 1) + 1] * ps.inv_bf16;
                        v_u8_st_tnsr(oc, act_exp_flat, g2m_bf16_pair_to_f8_143_fast_sub(p0, p1));
                    }
                }
            }
        }
    }
}
