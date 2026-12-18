// DSV4.1f Phase 8 W3 Flat-Row Plane-Split TP8/TP4 FP8_143 Clamped SwiGLU * top_w + FP8_143 Quantize (0 VLM spills!).
// Exact 7-tensor / 4-scalar ABI match with dsv41_moe_swiglu_flat_f8_gaudi2.
// Handles Prefill balanced W13 trans_b=true flat-row layout where each expert chunk of <=256 padded rows
// writes Gate plane at row_g = 2*(y13_base + blk*256) + loc_m and Up plane at row_u = row_g + c_pm.
// Wide exp_meta[2688] layout (when get_dim_size(exp_meta, 0) > 1024):
//   [256]          = l * E_loc (for reduce_flat_f8)
//   [384 .. 767]   = g_e[mk]   (-1 unused)
//   [768 .. 1151]  = e[mk]     (-1 unused)
//   [1152 .. 1535] = row_off[e] (-1 skip)
//   [1536 .. 1919] = y13_off[e]
//   [1920 .. 2303] = cnt[e]
//   [2304 .. 2687] = pm_tot[e]
//
// Tensors (TPC dim 0 fastest):
//   0: y_w13_flat   bf16 [F_loc, 2 * R_y13_cap]
//   1: c_scale_w13  bf16 [2 * F_loc, E_all]      (plane-split: [0..F_loc-1]=Gate, [F_loc..2*F_loc-1]=Up)
//   2: exp_tw_flat  f32  [64, R_cap]
//   3: exp_sx_flat  f32  [64, R_cap]
//   4: exp_meta     i32  [2688]
//   5: act_exp_flat u8   [F_loc, R_out]
//   6: exp_as_flat  f32  [64, R_cap]
// Index space: [24] when (par_shift & 0x200), else [(1 << p_sh) * k_chunk].
// Params: limit (10.0f), k_off, k_chunk, par_shift (p_sh | (hilo << 8) | (balanced24 << 9)).
#include "g2m_math_gaudi2.h"

static inline float64 swiglu64_fl(float64 gv, float64 uv, float limit, float tw) {
    const float64 gc = v_f32_min_b(gv, limit);
    const float64 uc = v_f32_min_b(v_f32_max_b(uv, -limit), limit);
    return ((gc * g2m_sigmoid(gc)) * uc) * tw;
}

static inline float64_pair_t eval_chunk_f32_fl(
    tensor y_w13_flat, tensor c_scale_w13,
    int ch0, int half_tail, int F_loc, int g_e, int row_g, int row_u,
    float sx, float limit, float tw)
{
    int5 gch = {ch0, row_g, 0, 0, 0};
    int5 uch = {ch0, row_u, 0, 0, 0};
    int5 csg = {ch0, g_e, 0, 0, 0};
    int5 csu = {F_loc + ch0, g_e, 0, 0, 0};
    const float64_pair_t fg = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(gch, y_w13_flat));
    const float64_pair_t fu = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uch, y_w13_flat));
    const float64_pair_t fsg = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(csg, c_scale_w13));
    const float64_pair_t fsu = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(csu, c_scale_w13));
    float64_pair_t out;
    out.v1 = swiglu64_fl(fg.v1 * fsg.v1 * sx, fu.v1 * fsu.v1 * sx, limit, tw);
    out.v2 = swiglu64_fl(fg.v2 * fsg.v2 * sx, fu.v2 * fsu.v2 * sx, limit, tw);
    if (half_tail < 64) {
        const int64 lanes = (int64)read_lane_id_4b_b();
        out.v1 = v_f32_sel_less_i32_b(lanes, half_tail, out.v1, 0.0f);
        out.v2 = v_f32_sel_less_i32_b(lanes, half_tail, out.v2, 0.0f);
    }
    return out;
}

static inline void process_row_fl(
    tensor y_w13_flat, tensor c_scale_w13, tensor exp_tw_flat, tensor exp_sx_flat,
    tensor act_exp_flat, tensor exp_as_flat,
    int F_loc, int g_e, int r, int row_g, int row_u,
    float limit, int hilo)
{
    int5 rc = {0, r, 0, 0, 0};
    const float tw = s_f32_ld_g((__global__ float*)gen_addr(rc, exp_tw_flat));
    const float sx = s_f32_ld_g((__global__ float*)gen_addr(rc, exp_sx_flat));

    float64 amax = (float64)0.0f;
#pragma loop_unroll(1)
    for (int ch0 = 0; ch0 < F_loc; ch0 += 128) {
        const int rem = F_loc - ch0;
        const int ht = (rem >= 128) ? 64 : (rem >> 1);
        const float64_pair_t p = eval_chunk_f32_fl(
            y_w13_flat, c_scale_w13, ch0, ht, F_loc, g_e, row_g, row_u, sx, limit, tw);
        amax = v_f32_max_b(amax, v_f32_max_b(v_f32_abs_b(p.v1), v_f32_abs_b(p.v2)));
    }

    if (hilo) {
        const float64 row_max = g2m_max64(amax);
        const float64 scale_raw = v_f32_max_b(row_max, 1.0e-30f) * (1.0f / 240.0f);
        const float64 inv = v_f32_sel_leq_f32_b(row_max, 1.0e-30f, 0.0f, g2m_recip(scale_raw));
        const float64 scale = v_f32_sel_leq_f32_b(row_max, 1.0e-30f, 1.0f, scale_raw);
        v_f32_st_tnsr(rc, exp_as_flat, scale);

#pragma loop_unroll(1)
        for (int ch0 = 0; ch0 < F_loc; ch0 += 256) {
            const int rem = F_loc - ch0;
            const int ht0 = (rem >= 128) ? 64 : (rem >> 1);
            const float64_pair_t f0 = eval_chunk_f32_fl(
                y_w13_flat, c_scale_w13, ch0, ht0, F_loc, g_e, row_g, row_u, sx, limit, tw);
            float64_pair_t f1;
            if (rem > 128) {
                const int ht1 = (rem >= 256) ? 64 : ((rem - 128) >> 1);
                f1 = eval_chunk_f32_fl(
                    y_w13_flat, c_scale_w13, ch0 + 128, ht1, F_loc, g_e, row_g, row_u, sx, limit, tw);
            } else {
                f1.v1 = (float64)0.0f;
                f1.v2 = (float64)0.0f;
            }
            const g2m_u8_pair_t hl = g2m_f32_quad_to_f8_143_hilo(
                f0.v1 * inv, f0.v2 * inv, f1.v1 * inv, f1.v2 * inv);
            int5 och = {ch0, r << 1, 0, 0, 0};
            int5 ocl = {ch0, (r << 1) + 1, 0, 0, 0};
            if (rem >= 256) {
                v_u8_st_tnsr(och, act_exp_flat, hl.hi);
                v_u8_st_tnsr(ocl, act_exp_flat, hl.lo);
            } else {
                v_u8_st_tnsr_partial(och, act_exp_flat, hl.hi, rem - 1, 0);
                v_u8_st_tnsr_partial(ocl, act_exp_flat, hl.lo, rem - 1, 0);
            }
        }
    } else {
        const g2m_pot_scale_t ps = g2m_exact_scale_from_amax(g2m_max64(amax));
        v_f32_st_tnsr(rc, exp_as_flat, ps.scale);

#pragma loop_unroll(1)
        for (int ch0 = 0; ch0 < F_loc; ch0 += 256) {
            const int rem = F_loc - ch0;
            const int ht0 = (rem >= 128) ? 64 : (rem >> 1);
            const bfloat128 b0 = v_convert_f32_to_bf16_all_b(eval_chunk_f32_fl(
                y_w13_flat, c_scale_w13, ch0, ht0, F_loc, g_e, row_g, row_u, sx, limit, tw)) * ps.inv_bf16;
            bfloat128 b1 = (bfloat128)0;
            if (rem > 128) {
                const int ht1 = (rem >= 256) ? 64 : ((rem - 128) >> 1);
                b1 = v_convert_f32_to_bf16_all_b(eval_chunk_f32_fl(
                    y_w13_flat, c_scale_w13, ch0 + 128, ht1, F_loc, g_e, row_g, row_u, sx, limit, tw)) * ps.inv_bf16;
            }
            const uchar256 q = g2m_bf16_pair_to_f8_143_fast_sub(b0, b1);
            int5 oc = {ch0, r, 0, 0, 0};
            if (rem >= 256) {
                v_u8_st_tnsr(oc, act_exp_flat, q);
            } else {
                v_u8_st_tnsr_partial(oc, act_exp_flat, q, rem - 1, 0);
            }
        }
    }
}

void main(tensor y_w13_flat, tensor c_scale_w13, tensor exp_tw_flat, tensor exp_sx_flat,
          tensor exp_meta, tensor act_exp_flat, tensor exp_as_flat,
          float limit, int k_off, int k_chunk, int par_shift)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int F_loc = get_dim_size(act_exp_flat, 0);
    if (F_loc < 128 || F_loc > 640 || (F_loc & 31) != 0) return;

    const int wide = (get_dim_size(exp_meta, 0) > 1024) ? 1 : 0;
    const int off_ge    = wide ? 384 : 0;
    const int off_e     = wide ? 768 : 128;
    const int off_rbase = wide ? 1152 : 384;
    const int off_y13b  = wide ? 1536 : 512;
    const int off_cnt   = wide ? 1920 : 640;
    const int off_pm    = wide ? 2304 : 768;

    const int balanced24 = (par_shift >> 9) & 1;
    const int hilo = (par_shift >> 8) & 1;
    const int p_sh_raw = par_shift & 0xff;
    const int p_sh = (p_sh_raw > 0) ? p_sh_raw : 0;
    const int p_step = balanced24 ? 24 : (1 << p_sh);

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int par = balanced24 ? pp : (pp / k_chunk);
        const int k_beg = balanced24 ? 0 : (pp - par * k_chunk);
        const int k_end = balanced24 ? k_chunk : (k_beg + 1);
        int phase = par;

        for (int k = k_beg; k < k_end; ++k) {
            const int meta_k = k_off + k;
            int5 mc0 = {off_e + meta_k, 0, 0, 0, 0};
            int5 mc1 = {off_ge + meta_k, 0, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(mc0, exp_meta));
            const int g_e = s_i32_ld_g((__global__ int*)gen_addr(mc1, exp_meta));
            if (e < 0 || g_e < 0) continue;

            int5 mc2 = {off_cnt + e, 0, 0, 0, 0};
            int5 mc3 = {off_rbase + e, 0, 0, 0, 0};
            int5 mc4 = {off_y13b + e, 0, 0, 0, 0};
            int5 mc5 = {off_pm + e, 0, 0, 0, 0};
            const int cnt = s_i32_ld_g((__global__ int*)gen_addr(mc2, exp_meta));
            const int row_base = s_i32_ld_g((__global__ int*)gen_addr(mc3, exp_meta));
            const int y13_base = s_i32_ld_g((__global__ int*)gen_addr(mc4, exp_meta));
            const int pm_tot   = s_i32_ld_g((__global__ int*)gen_addr(mc5, exp_meta));

            const int m0 = balanced24 ? phase : par;
            if (balanced24 && cnt > 0 && row_base >= 0) {
                phase -= (cnt % 24);
                if (phase < 0) phase += 24;
            }
            if (cnt <= m0 || row_base < 0) continue;

#pragma loop_unroll(1)
            for (int m = m0; m < cnt; m += p_step) {
                const int r = row_base + m;
                const int blk = m >> 8;
                const int loc_m = m & 255;
                const int rem_pm = pm_tot - (blk << 8);
                const int c_pm = (rem_pm > 256) ? 256 : rem_pm;
                const int row_g = ((y13_base + (blk << 8)) << 1) + loc_m;
                const int row_u = row_g + c_pm;

                process_row_fl(y_w13_flat, c_scale_w13, exp_tw_flat, exp_sx_flat,
                               act_exp_flat, exp_as_flat,
                               F_loc, g_e, r, row_g, row_u, limit, hilo);
            }
        }
    }
}
