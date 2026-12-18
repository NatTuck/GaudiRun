// DSV4.1f Stage-2 24-TPC Paged Flat-Row Zero-Overflow FP8_143 Gather for Direct MME Routed MoE (0 spills, 0 table ops!).
// Packs variable-count experts into contiguous flat rows [row_off[e] .. row_off[e] + cnt[e] - 1] with NO m_cap=128 limit!
// Mode s_shift == 4 (token-major streaming): iterates t in [t0..t1-1] reading idx_local (passed in slot 4!) sequentially,
// caches x_glob_fp8[t] ONCE in 5 KiB VLM when a token hits >= 2 local experts, and eliminates all sram_hits traffic!
//
// Tensors (TPC dim 0 fastest):
//   x_glob_fp8   u8  [K, TG]              (K = 5120, natural FP8_143)
//   top_w        f32 [J * TG]             (1D flattened [J, TG])
//   x_scale      f32 [64, TG]             (lane 0 = input activation PoT scale)
//   sram_cnt     i32 [cnt_stride, 24]     (SRAM from route_pkt / moe_route_pack)
//   sram_hits    i32 [dp_mpt, E_loc, 24]  (OR idx_local [J, TG] when s_shift == 4!)
//   exp_meta     i32 [1024]               ([384+e]=row_off[e] (<0 skip), [640+e]=cnt[e])
//   x_exp_flat   u8  [K, MAX_ROWS]        (flat FP8_143 rows for Direct MME)
//   exp_tw_flat  f32 [64, MAX_ROWS]       (256B cacheline-isolated flat top_w per row — zero cross-TPC false sharing!)
//   exp_sx_flat  f32 [64, MAX_ROWS]       (256B cacheline-isolated flat input x_scale per row)
//   tok_em       i32 [64, J, TG]          (lane 0..63 = flat row r, or -1 if skipped)
// Index space: [24] when s_shift == 4, else [(1 << s_shift) * E_loc].
// Params: jj_cfg (J | (s_shift << 8) | (e_loc << 12)).
#include "g2m_math_gaudi2.h"

__local__ int cur_r_slm[384];
__local__ uchar256 x_tok_vlm[20];  // 20 x 256B = 5 KiB VLM (<< 80 KiB VLM!)

static inline void copy_fp8_row_flat(int t, int r, int NK, tensor x_glob_fp8, tensor x_exp_flat) {
    int5 xc = {0, t, 0, 0, 0};
    int5 oc = {0, r, 0, 0, 0};
    int kb = 0;
#pragma loop_unroll(1)
    for (; kb + 4 <= NK; kb += 4) {
        const int k0 = kb << 8;
        xc[0] = k0;       const uchar256 v0 = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
        xc[0] = k0 + 256; const uchar256 v1 = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
        xc[0] = k0 + 512; const uchar256 v2 = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
        xc[0] = k0 + 768; const uchar256 v3 = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
        oc[0] = k0;       v_u8_st_tnsr(oc, x_exp_flat, v0);
        oc[0] = k0 + 256; v_u8_st_tnsr(oc, x_exp_flat, v1);
        oc[0] = k0 + 512; v_u8_st_tnsr(oc, x_exp_flat, v2);
        oc[0] = k0 + 768; v_u8_st_tnsr(oc, x_exp_flat, v3);
    }
    for (; kb < NK; ++kb) {
        const int k0 = kb << 8;
        xc[0] = k0;
        oc[0] = k0;
        v_u8_st_tnsr(oc, x_exp_flat, v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS));
    }
}

void main(tensor x_glob_fp8, tensor top_w, tensor x_scale, tensor sram_cnt, tensor sram_hits,
          tensor exp_meta, tensor x_exp_flat, tensor exp_tw_flat, tensor exp_sx_flat, tensor tok_em,
          int jj_cfg)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    const int J = jj_cfg & 0xff;
    const int s_shift = (jj_cfg >> 8) & 0xf;
    const int K = get_dim_size(x_glob_fp8, 0);
    const int NK = K >> 8;

    // Mode s_shift == 4 (index space = [24]): token-major streaming using idx_local in slot 4!
    // Reads each multi-hit token's 5120B FP8 row ONCE into 5 KiB VLM, zero sram_hits traffic, 100% exact row order!
    if (s_shift == 4) {
        const int E_loc = (jj_cfg >> 12) & 0x1ff;
        const int row_base_off = (E_loc > 128) ? 1152 : 384;
        const int TG = get_dim_size(x_glob_fp8, 1);
        for (int p = start[0]; p < end[0]; ++p) {
            for (int e = 0; e < E_loc; ++e) {
                int5 mc = {row_base_off + e, 0, 0, 0, 0};
                const int base_row = s_i32_ld_g((__global__ int*)gen_addr(mc, exp_meta));
                if (base_row >= 0) {
                    int local_off = 0;
                    for (int q = 0; q < p; ++q) {
                        int5 qc = {e, q, 0, 0, 0};
                        local_off += s_i32_ld_g((__global__ int*)gen_addr(qc, sram_cnt));
                    }
                    cur_r_slm[e] = base_row + local_off;
                } else {
                    cur_r_slm[e] = -1;
                }
            }

            const int t0 = (TG * p) / 24;
            const int t1 = (TG * (p + 1)) / 24;

#pragma loop_unroll(1)
            for (int t = t0; t < t1; ++t) {
                int hit_j[6];
                int hit_r[6];
                int n_hit = 0;
                for (int j = 0; j < J; ++j) {
                    int5 ic = {j, t, 0, 0, 0};
                    const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, sram_hits));
                    if (e < 0) continue;
                    const int r = cur_r_slm[e];
                    if (r >= 0) {
                        hit_j[n_hit] = j;
                        hit_r[n_hit] = r;
                        cur_r_slm[e] = r + 1;
                        ++n_hit;
                    } else {
                        int5 tmc = {0, j, t, 0, 0};
                        v_i32_st_tnsr(tmc, tok_em, (int64)(-1));
                    }
                }
                if (n_hit == 0) continue;

                int5 sxc = {0, t, 0, 0, 0};
                const float64 sx_v = (float64)s_f32_ld_g((__global__ float*)gen_addr(sxc, x_scale));

                if (n_hit == 1) {
                    const int j0 = hit_j[0];
                    const int r0 = hit_r[0];
                    int5 wc = {t * J + j0, 0, 0, 0, 0};
                    const float tw = s_f32_ld_g((__global__ float*)gen_addr(wc, top_w));
                    int5 rc = {0, r0, 0, 0, 0};
                    int5 tmc = {0, j0, t, 0, 0};
                    v_f32_st_tnsr(rc, exp_tw_flat, (float64)tw);
                    v_f32_st_tnsr(rc, exp_sx_flat, sx_v);
                    v_i32_st_tnsr(tmc, tok_em, (int64)r0);
                    copy_fp8_row_flat(t, r0, NK, x_glob_fp8, x_exp_flat);
                } else {
                    // Load token's 5120B FP8 row ONCE into 5 KiB VLM, then scatter to all n_hit experts!
                    int5 xc = {0, t, 0, 0, 0};
#pragma loop_unroll(1)
                    for (int kb = 0; kb < NK; kb += 4) {
                        const int k0 = kb << 8;
                        xc[0] = k0;       x_tok_vlm[kb + 0] = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
                        xc[0] = k0 + 256; x_tok_vlm[kb + 1] = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
                        xc[0] = k0 + 512; x_tok_vlm[kb + 2] = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
                        xc[0] = k0 + 768; x_tok_vlm[kb + 3] = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
                    }
                    for (int a = 0; a < n_hit; ++a) {
                        const int ja = hit_j[a];
                        const int ra = hit_r[a];
                        int5 wc = {t * J + ja, 0, 0, 0, 0};
                        const float tw = s_f32_ld_g((__global__ float*)gen_addr(wc, top_w));
                        int5 rc = {0, ra, 0, 0, 0};
                        int5 tmc = {0, ja, t, 0, 0};
                        v_f32_st_tnsr(rc, exp_tw_flat, (float64)tw);
                        v_f32_st_tnsr(rc, exp_sx_flat, sx_v);
                        v_i32_st_tnsr(tmc, tok_em, (int64)ra);
                        int5 oc = {0, ra, 0, 0, 0};
#pragma loop_unroll(1)
                        for (int kb = 0; kb < NK; kb += 4) {
                            const int k0 = kb << 8;
                            oc[0] = k0;       v_u8_st_tnsr(oc, x_exp_flat, x_tok_vlm[kb + 0]);
                            oc[0] = k0 + 256; v_u8_st_tnsr(oc, x_exp_flat, x_tok_vlm[kb + 1]);
                            oc[0] = k0 + 512; v_u8_st_tnsr(oc, x_exp_flat, x_tok_vlm[kb + 2]);
                            oc[0] = k0 + 768; v_u8_st_tnsr(oc, x_exp_flat, x_tok_vlm[kb + 3]);
                        }
                    }
                }
            }
        }
        return;
    }

    const int E_loc_b = (jj_cfg >> 12) & 0x1ff;
    const int row_base_off_b = (E_loc_b > 128) ? 1152 : 384;
    const int cnt_off_b = (E_loc_b > 128) ? 1920 : 640;
    const int n_slices = 1 << (s_shift & 3);
    const int p_step = 24 >> (s_shift & 3);

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int e = pp >> s_shift;
        const int sl = pp & (n_slices - 1);
        const int p_beg = sl * p_step;
        const int p_end = p_beg + p_step;

        int5 mc = {cnt_off_b + e, 0, 0, 0, 0};
        const int ecnt = s_i32_ld_g((__global__ int*)gen_addr(mc, exp_meta));
        if (ecnt <= 0) continue;

        mc[0] = row_base_off_b + e;
        const int base_row = s_i32_ld_g((__global__ int*)gen_addr(mc, exp_meta));

        int local_off = 0;
        for (int p = 0; p < p_beg; ++p) {
            int5 sc = {e, p, 0, 0, 0};
            local_off += s_i32_ld_g((__global__ int*)gen_addr(sc, sram_cnt));
        }

        int r = base_row + local_off;
        for (int p = p_beg; p < p_end; ++p) {
            int5 sc = {e, p, 0, 0, 0};
            const int cp = s_i32_ld_g((__global__ int*)gen_addr(sc, sram_cnt));
            if (cp <= 0) continue;

#pragma loop_unroll(1)
            for (int i = 0; i < cp; ++i) {
                int5 hc = {i, e, p, 0, 0};
                const int tj = s_i32_ld_g((__global__ int*)gen_addr(hc, sram_hits));
                const int t = tj >> 4;
                const int j = tj & 15;
                int5 tmc = {0, j, t, 0, 0};

                if (base_row >= 0) {
                    int5 wc = {t * J + j, 0, 0, 0, 0};
                    const float tw = s_f32_ld_g((__global__ float*)gen_addr(wc, top_w));
                    int5 sxc = {0, t, 0, 0, 0};
                    const float sx = s_f32_ld_g((__global__ float*)gen_addr(sxc, x_scale));
                    int5 rc = {0, r, 0, 0, 0};
                    v_f32_st_tnsr(rc, exp_tw_flat, (float64)tw);
                    v_f32_st_tnsr(rc, exp_sx_flat, (float64)sx);
                    v_i32_st_tnsr(tmc, tok_em, (int64)r);
                    copy_fp8_row_flat(t, r, NK, x_glob_fp8, x_exp_flat);
                    ++r;
                } else {
                    v_i32_st_tnsr(tmc, tok_em, (int64)(-1));
                }
            }
        }
    }
}
