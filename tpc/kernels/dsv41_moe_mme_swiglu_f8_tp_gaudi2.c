// DSV4.1f Phase 8 W3 Plane-Split TP8/TP4 FP8_143 Clamped SwiGLU * top_w + FP8_143 Quantize (0 VLM spills!).
// Handles balanced W13 trans_b=true layout where Gate and Up occupy two M-planes:
//   y_w13 bf16 [F_loc, 2 * M_plane_cap, E_slice]
//     row m              (0 .. m_plane-1)         = Gate(m)  [or Hi/Lo rows 2*m, 2*m+1 when w13_hilo=1]
//     row m_plane + m    (m_plane .. 2*m_plane-1) = Up(m)    [or Hi/Lo rows m_plane+2*m, m_plane+2*m+1]
//   c_scale_w13 bf16 [2 * F_loc, E_all]  (plane-split: [0..F_loc-1]=Gate, [F_loc..2*F_loc-1]=Up)
// Uses 2-pass L0D-cached streaming (F_loc <= 576 is <= 1.1 KiB in L0D -> 0 __local__ VLM arrays, 0 spills!).
//
// Tensors (exact same 8-tensor ABI as dsv41_moe_mme_swiglu_f8_gaudi2):
//   0: y_w13       bf16 [F_loc, 2 * M_plane_cap, E_slice]
//   1: c_scale_w13 bf16 [2 * F_loc, E_all]
//   2: exp_cnt     i32  [64, E_slice]
//   3: exp_tw      f32  [256, E_slice]
//   4: exp_sx      f32  [256, E_slice]
//   5: act_exp     u8   [F_loc, M_out, E_slice]
//   6: exp_as      f32  [64, M_cap, E_slice]
//   7: exp_meta    i32  [2048]
// Params: limit (10.0f), e_sub_off, par_shift:
//   bit 8  = hilo (output W2 HiLo), bit 9 = w13_hilo (input W13 HiLo),
//   bit 10 = flat_mode (compact exp_meta worklist), bit 11 = indirect_ge (exp_meta[320+e_sub_off+e]),
//   bit 12 = fixed_m_plane (use get_dim_size(y_w13,1)>>1 instead of tier from cnt).
#include "g2m_math_gaudi2.h"

static inline float64 swiglu64_tp(float64 gv, float64 uv, float limit, float tw) {
    const float64 gc = v_f32_min_b(gv, limit);
    const float64 uc = v_f32_min_b(v_f32_max_b(uv, -limit), limit);
    return ((gc * g2m_sigmoid(gc)) * uc) * tw;
}

static inline float64_pair_t eval_chunk_f32_tp(
    tensor y_w13, tensor c_scale_w13,
    int ch0, int half_tail, int F_loc, int e, int g_e,
    int row_gh, int row_uh, int row_gl, int row_ul,
    int w13_hilo, float sx, float limit, float tw)
{
    int5 gch = {ch0, row_gh, e, 0, 0};
    int5 uch = {ch0, row_uh, e, 0, 0};
    int5 csg = {ch0, g_e, 0, 0, 0};
    int5 csu = {F_loc + ch0, g_e, 0, 0, 0};
    float64_pair_t fg = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(gch, y_w13));
    float64_pair_t fu = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uch, y_w13));
    if (w13_hilo) {
        const float64 lo_s = (float64)(1.0f / 16.0f);
        int5 gcl = {ch0, row_gl, e, 0, 0};
        int5 ucl = {ch0, row_ul, e, 0, 0};
        const float64_pair_t fgl = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(gcl, y_w13));
        const float64_pair_t ful = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ucl, y_w13));
        fg.v1 = v_f32_mac_b(fgl.v1, lo_s, fg.v1);
        fg.v2 = v_f32_mac_b(fgl.v2, lo_s, fg.v2);
        fu.v1 = v_f32_mac_b(ful.v1, lo_s, fu.v1);
        fu.v2 = v_f32_mac_b(ful.v2, lo_s, fu.v2);
    }
    const float64_pair_t fsg = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(csg, c_scale_w13));
    const float64_pair_t fsu = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(csu, c_scale_w13));
    float64_pair_t out;
    out.v1 = swiglu64_tp(fg.v1 * fsg.v1 * sx, fu.v1 * fsu.v1 * sx, limit, tw);
    out.v2 = swiglu64_tp(fg.v2 * fsg.v2 * sx, fu.v2 * fsu.v2 * sx, limit, tw);
    if (half_tail < 64) {
        const int64 lanes = (int64)read_lane_id_4b_b();
        out.v1 = v_f32_sel_less_i32_b(lanes, half_tail, out.v1, 0.0f);
        out.v2 = v_f32_sel_less_i32_b(lanes, half_tail, out.v2, 0.0f);
    }
    return out;
}

static inline void process_row_tp(
    tensor y_w13, tensor c_scale_w13, tensor exp_tw, tensor exp_sx,
    tensor act_exp, tensor exp_as,
    int F_loc, int m_plane, int e, int g_e, int m,
    float limit, int hilo, int w13_hilo)
{
    int5 tc = {m, e, 0, 0, 0};
    const float tw = s_f32_ld_g((__global__ float*)gen_addr(tc, exp_tw));
    const float sx = s_f32_ld_g((__global__ float*)gen_addr(tc, exp_sx));

    const int row_gh = w13_hilo ? (m << 1) : m;
    const int row_gl = row_gh + 1;
    const int row_uh = m_plane + row_gh;
    const int row_ul = row_uh + 1;

    // Pass 1: compute row amax (leaves <=1.1 KiB y_w13 + c_scale hot in L0D cache; peak ~12 VRFs, 0 spills!)
    float64 amax = (float64)0.0f;
#pragma loop_unroll(1)
    for (int ch0 = 0; ch0 < F_loc; ch0 += 128) {
        const int rem = F_loc - ch0;
        const int ht = (rem >= 128) ? 64 : (rem >> 1);
        const float64_pair_t p = eval_chunk_f32_tp(
            y_w13, c_scale_w13, ch0, ht, F_loc, e, g_e,
            row_gh, row_uh, row_gl, row_ul, w13_hilo, sx, limit, tw);
        amax = v_f32_max_b(amax, v_f32_max_b(v_f32_abs_b(p.v1), v_f32_abs_b(p.v2)));
    }

    // Pass 2: quantize & store 256 cols per iteration (peak ~22 VRFs, strictly 0 spills!)
    if (hilo) {
        const float64 row_max = g2m_max64(amax);
        const float64 scale_raw = v_f32_max_b(row_max, 1.0e-30f) * (1.0f / 240.0f);
        const float64 inv = v_f32_sel_leq_f32_b(row_max, 1.0e-30f, 0.0f, g2m_recip(scale_raw));
        const float64 scale = v_f32_sel_leq_f32_b(row_max, 1.0e-30f, 1.0f, scale_raw);
        int5 asc = {0, m, e, 0, 0};
        v_f32_st_tnsr(asc, exp_as, scale);

#pragma loop_unroll(1)
        for (int ch0 = 0; ch0 < F_loc; ch0 += 256) {
            const int rem = F_loc - ch0;
            const int ht0 = (rem >= 128) ? 64 : (rem >> 1);
            const float64_pair_t f0 = eval_chunk_f32_tp(
                y_w13, c_scale_w13, ch0, ht0, F_loc, e, g_e,
                row_gh, row_uh, row_gl, row_ul, w13_hilo, sx, limit, tw);
            float64_pair_t f1;
            if (rem > 128) {
                const int ht1 = (rem >= 256) ? 64 : ((rem - 128) >> 1);
                f1 = eval_chunk_f32_tp(
                    y_w13, c_scale_w13, ch0 + 128, ht1, F_loc, e, g_e,
                    row_gh, row_uh, row_gl, row_ul, w13_hilo, sx, limit, tw);
            } else {
                f1.v1 = (float64)0.0f;
                f1.v2 = (float64)0.0f;
            }
            const g2m_u8_pair_t hl = g2m_f32_quad_to_f8_143_hilo(
                f0.v1 * inv, f0.v2 * inv, f1.v1 * inv, f1.v2 * inv);
            int5 oc_hi = {ch0, m << 1, e, 0, 0};
            int5 oc_lo = {ch0, (m << 1) + 1, e, 0, 0};
            if (rem >= 256) {
                v_u8_st_tnsr(oc_hi, act_exp, hl.hi);
                v_u8_st_tnsr(oc_lo, act_exp, hl.lo);
            } else {
                v_u8_st_tnsr_partial(oc_hi, act_exp, hl.hi, rem - 1, 0);
                v_u8_st_tnsr_partial(oc_lo, act_exp, hl.lo, rem - 1, 0);
            }
        }
    } else {
        const g2m_pot_scale_t ps = g2m_exact_scale_from_amax(g2m_max64(amax));
        int5 asc = {0, m, e, 0, 0};
        v_f32_st_tnsr(asc, exp_as, ps.scale);

#pragma loop_unroll(1)
        for (int ch0 = 0; ch0 < F_loc; ch0 += 256) {
            const int rem = F_loc - ch0;
            const int ht0 = (rem >= 128) ? 64 : (rem >> 1);
            const bfloat128 b0 = v_convert_f32_to_bf16_all_b(eval_chunk_f32_tp(
                y_w13, c_scale_w13, ch0, ht0, F_loc, e, g_e,
                row_gh, row_uh, row_gl, row_ul, w13_hilo, sx, limit, tw)) * ps.inv_bf16;
            bfloat128 b1 = (bfloat128)0;
            if (rem > 128) {
                const int ht1 = (rem >= 256) ? 64 : ((rem - 128) >> 1);
                b1 = v_convert_f32_to_bf16_all_b(eval_chunk_f32_tp(
                    y_w13, c_scale_w13, ch0 + 128, ht1, F_loc, e, g_e,
                    row_gh, row_uh, row_gl, row_ul, w13_hilo, sx, limit, tw)) * ps.inv_bf16;
            }
            const uchar256 q = g2m_bf16_pair_to_f8_143_fast_sub(b0, b1);
            int5 oc = {ch0, m, e, 0, 0};
            if (rem >= 256) {
                v_u8_st_tnsr(oc, act_exp, q);
            } else {
                v_u8_st_tnsr_partial(oc, act_exp, q, rem - 1, 0);
            }
        }
    }
}

void main(tensor y_w13, tensor c_scale_w13, tensor exp_cnt, tensor exp_tw, tensor exp_sx,
          tensor act_exp, tensor exp_as, tensor exp_meta,
          float limit, int e_sub_off, int par_shift)
{
    int5 ebc = {256, 0, 0, 0, 0};
    const int e_base = s_i32_ld_g((__global__ int*)gen_addr(ebc, exp_meta)) + e_sub_off;

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int F_loc = get_dim_size(act_exp, 0);
    const int M_plane_cap = get_dim_size(y_w13, 1) >> 1;
    const int E_slice = get_dim_size(act_exp, 2);
    if (F_loc < 128 || F_loc > 640 || (F_loc & 31) != 0) return;

    const int hilo = (par_shift >> 8) & 1;
    const int w13_hilo = (par_shift >> 9) & 1;
    const int flat_mode = (par_shift >> 10) & 1;
    const int indirect_ge = (par_shift >> 11) & 1;
    const int fixed_m_plane = (par_shift >> 12) & 1;
    const int p_sh_raw = par_shift & 0xff;
    const int p_sh = (p_sh_raw > 0) ? p_sh_raw : 0;
    const int p_step = 1 << p_sh;
    const int meta_base = (e_sub_off > 0) ? 128 : 0;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        int row = pp;
        int e = 0, g_e = 0, cnt = 0, m = 0, m_plane = M_plane_cap;
        if (!flat_mode) {
            const int par = pp & (p_step - 1);
            const int e_idx = pp >> p_sh;
            e = (E_slice <= 1) ? 0 : ((e_idx + par * 19) % E_slice);
            if (indirect_ge) {
                int5 gmc = {320 + e_sub_off + e, 0, 0, 0, 0};
                g_e = s_i32_ld_g((__global__ int*)gen_addr(gmc, exp_meta));
            } else {
                g_e = e_base + e;
            }
            int5 cc = {0, e, 0, 0, 0};
            cnt = s_i32_ld_g((__global__ int*)gen_addr(cc, exp_cnt));
            m = par;
            if (!fixed_m_plane && cnt > 0) {
                const int cw = w13_hilo ? (cnt << 1) : cnt;
                m_plane = (cw <= 8) ? 8 : ((cw <= 16) ? 16 : ((cw <= 32) ? 32 : ((cw <= 64) ? 64 : ((cw <= 128) ? 128 : 256))));
            }
        }
        for (;;) {
            if (flat_mode) {
                if (row >= 128) break;
                int5 mc_f = {meta_base + row, 0, 0, 0, 0};
                const int em = s_i32_ld_g((__global__ int*)gen_addr(mc_f, exp_meta));
                if (em < 0) break;
                e = em >> 8;
                m = em & 0xff;
                if (indirect_ge) {
                    int5 gmc = {320 + e_sub_off + e, 0, 0, 0, 0};
                    g_e = s_i32_ld_g((__global__ int*)gen_addr(gmc, exp_meta));
                } else {
                    g_e = e_base + e;
                }
                m_plane = M_plane_cap;
                row += 24;
            } else {
                if (m >= cnt) break;
            }

            process_row_tp(y_w13, c_scale_w13, exp_tw, exp_sx, act_exp, exp_as,
                           F_loc, m_plane, e, g_e, m, limit, hilo, w13_hilo);

            if (!flat_mode) m += p_step;
        }
    }
}
