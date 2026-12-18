// DSV4.1f Phase 3C Zero-Bounce Parallel Compact MoE Pack + FP8_143 Gather for T <= 24 (B=2 T=12, B=4 T=24)!
// Uses compact linked-list SLM layout (~3.5 KiB / 16 KiB SLM, 0 VLM spills!) + mtp_varlen tok_active[T] filtering!
// Also supports k_sram == 0 (routes all active hits to ovf_grp/ovf_meta/ovf_idx for Zero-Bounce HBM f8_vmoe_f8!).
//
// Tensors (TPC dim 0 fastest):
//   0:  x_glob_fp8 u8  [5120, T]
//   1:  idx_local  i32 [6, T]
//   2:  top_w      f32 [6, T]
//   3:  x_scale    f32 [64, T]
//   4:  tok_active i32 [T]                 (0 = padded/inactive mtp_varlen token -> skip!)
//   5:  x_exp      u8  [5120, m_cap, k_sram]
//   6:  exp_cnt    i32 [64, k_sram]
//   7:  exp_tw     f32 [256, k_sram]
//   8:  exp_sx     f32 [256, k_sram]
//   9:  tok_em     i32 [64, 6, T]          ((k << 8) | m for SRAM slots k < k_sram, -1 otherwise)
//   10: exp_meta   i32 [128, 2]            (row 0: l_off + e_k or -1; row 1: k or -1)
//   11: ovf_grp    i32 [384, 4]            (col0=l_off+e_k, col1=cnt, col2=tj0|(tj1<<16), col3=tj2|(tj3<<16))
//   12: ovf_meta   i32 [64]                (lane 0..63 = n_ovf_groups)
//   13: ovf_idx    i32 [6, T]              (local expert id for overflow hits, -1 otherwise)
// Index space: [T]. Params: l_off ((l - hbmL) * e_loc), k_sram (0 or even in [6..28]), e_loc (100).
#include "g2m_math_gaudi2.h"

__local__ int uniq_e[144];
__local__ int uniq_cnt[144];
__local__ int head_hit[144];
__local__ int next_hit[144];
__local__ int hit_tj[144];
__local__ int order_idx[144];

static inline void copy_fp8_row_zb(int t, int m, int k, int nk, tensor x_glob_fp8, tensor x_exp) {
    int5 xc = {0, t, 0, 0, 0};
    int5 oc = {0, m, k, 0, 0};
#pragma loop_unroll(1)
    for (int kb = 0; kb < nk; kb += 4) {
        const int k0 = kb << 8;
        xc[0] = k0;       const uchar256 v0 = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
        xc[0] = k0 + 256; const uchar256 v1 = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
        xc[0] = k0 + 512; const uchar256 v2 = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
        xc[0] = k0 + 768; const uchar256 v3 = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
        oc[0] = k0;       v_u8_st_tnsr(oc, x_exp, v0);
        oc[0] = k0 + 256; v_u8_st_tnsr(oc, x_exp, v1);
        oc[0] = k0 + 512; v_u8_st_tnsr(oc, x_exp, v2);
        oc[0] = k0 + 768; v_u8_st_tnsr(oc, x_exp, v3);
    }
}

void main(tensor x_glob_fp8, tensor idx_local, tensor top_w, tensor x_scale, tensor tok_active,
          tensor x_exp, tensor exp_cnt, tensor exp_tw, tensor exp_sx, tensor tok_em,
          tensor exp_meta, tensor ovf_grp, tensor ovf_meta, tensor ovf_idx,
          int l_off, int k_sram, int e_loc)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int J = get_dim_size(idx_local, 0);         // 6
    const int T = get_dim_size(idx_local, 1);         // 12 or 24
    if (T > 24 || J > 6) return;
    const int NK = get_dim_size(x_glob_fp8, 0) >> 8;  // 20 (multiple of 4)
    const int64 neg1_v = (int64)(-1);

    // 1. All TPCs read tiny idx_local[6, T] + tok_active[T] and build identical deterministic expert table.
    int n_act = 0;
    int n_hits = 0;
#pragma loop_unroll(1)
    for (int t = 0; t < T; ++t) {
        int5 tac = {t, 0, 0, 0, 0};
        if (s_i32_ld_g((__global__ int*)gen_addr(tac, tok_active)) == 0) continue;
        for (int j = 0; j < J; ++j) {
            int5 ic = {j, t, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx_local));
            if (e < 0 || e >= e_loc) continue;

            int u = -1;
            for (int i = 0; i < n_act; ++i) {
                if (uniq_e[i] == e) { u = i; break; }
            }
            if (u < 0) {
                u = n_act++;
                uniq_e[u] = e;
                uniq_cnt[u] = 0;
                head_hit[u] = -1;
            }
            const int h = n_hits++;
            hit_tj[h] = (t << 3) | j;
            next_hit[h] = head_hit[u];
            head_hit[u] = h;
            ++uniq_cnt[u];
        }
    }

    int n_ord = 0;
    for (int c = T; c >= 1; --c) {
        for (int i = 0; i < n_act; ++i) {
            if (uniq_cnt[i] == c) order_idx[n_ord++] = i;
        }
    }
    const int n_sram = (n_ord < k_sram) ? n_ord : k_sram;
    const int64 lanes = (int64)read_lane_id_4b_b();

    // 2. Per-token parallel scatter + FP8 row copy; token 0 writes compact metadata + overflow groups.
    for (int t_my = start[0]; t_my < end[0]; ++t_my) {
        for (int j = 0; j < J; ++j) {
            int5 tmc = {0, j, t_my, 0, 0};
            v_i32_st_tnsr(tmc, tok_em, neg1_v);
        }

        if (t_my == 0) {
#pragma loop_unroll(1)
            for (int k = 0; k < n_sram; ++k) {
                const int u = order_idx[k];
                const int e = uniq_e[u];
                const int cnt = uniq_cnt[u];

                int5 m0 = {k, 0, 0, 0, 0};
                int5 m1 = {k, 1, 0, 0, 0};
                v_i32_st_tnsr_partial(m0, exp_meta, (int64)(l_off + e), 0, 0);
                v_i32_st_tnsr_partial(m1, exp_meta, (int64)k, 0, 0);

                int5 cc = {0, k, 0, 0, 0};
                v_i32_st_tnsr(cc, exp_cnt, (int64)cnt);

                float64 tw_v = (float64)0.0f;
                float64 sx_v = (float64)0.0f;
                int m = 0;
#pragma loop_unroll(1)
                for (int h = head_hit[u]; h >= 0; h = next_hit[h]) {
                    const int tj = hit_tj[h];
                    const int t = tj >> 3;
                    const int j = tj & 7;
                    int5 wc = {j, t, 0, 0, 0};
                    const float tw = s_f32_ld_g((__global__ float*)gen_addr(wc, top_w));
                    int5 sxc = {0, t, 0, 0, 0};
                    const float sx = s_f32_ld_g((__global__ float*)gen_addr(sxc, x_scale));
                    tw_v = v_f32_sel_eq_i32_b(lanes, m, tw, tw_v);
                    sx_v = v_f32_sel_eq_i32_b(lanes, m, sx, sx_v);
                    ++m;
                }
                v_f32_st_tnsr(cc, exp_tw, tw_v);
                v_f32_st_tnsr(cc, exp_sx, sx_v);
            }
            for (int k = n_sram; k < k_sram; ++k) {
                int5 m0 = {k, 0, 0, 0, 0};
                int5 m1 = {k, 1, 0, 0, 0};
                v_i32_st_tnsr_partial(m0, exp_meta, neg1_v, 0, 0);
                v_i32_st_tnsr_partial(m1, exp_meta, neg1_v, 0, 0);
                int5 cc = {0, k, 0, 0, 0};
                v_i32_st_tnsr(cc, exp_cnt, (int64)0);
            }

            int n_ovf = 0;
#pragma loop_unroll(1)
            for (int k = n_sram; k < n_ord; ++k) {
                const int u = order_idx[k];
                const int ge = l_off + uniq_e[u];
                int h = head_hit[u];
                while (h >= 0) {
                    int take = 0;
                    int p0 = 0, p1 = 0;
                    while (h >= 0 && take < 4) {
                        const int tj = hit_tj[h];
                        if (take == 0) p0 = tj;
                        else if (take == 1) p0 |= (tj << 16);
                        else if (take == 2) p1 = tj;
                        else p1 |= (tj << 16);
                        ++take;
                        h = next_hit[h];
                    }
                    int5 gc = {n_ovf, 0, 0, 0, 0};
                    v_i32_st_tnsr_partial(gc, ovf_grp, (int64)ge, 0, 0);   gc[1] = 1;
                    v_i32_st_tnsr_partial(gc, ovf_grp, (int64)take, 0, 0); gc[1] = 2;
                    v_i32_st_tnsr_partial(gc, ovf_grp, (int64)p0, 0, 0);   gc[1] = 3;
                    v_i32_st_tnsr_partial(gc, ovf_grp, (int64)p1, 0, 0);
                    ++n_ovf;
                }
            }
            int5 omc = {0, 0, 0, 0, 0};
            v_i32_st_tnsr(omc, ovf_meta, (int64)n_ovf);
        }

        int64 ovf_v = neg1_v;
        int5 tac_my = {t_my, 0, 0, 0, 0};
        if (s_i32_ld_g((__global__ int*)gen_addr(tac_my, tok_active)) != 0) {
            // Parallel per-token SRAM pack copies & tok_em writes
#pragma loop_unroll(1)
            for (int k = 0; k < n_sram; ++k) {
                const int u = order_idx[k];
                int m = 0;
                for (int h = head_hit[u]; h >= 0; h = next_hit[h]) {
                    const int tj = hit_tj[h];
                    if ((tj >> 3) == t_my) {
                        const int j = tj & 7;
                        int5 tmc = {0, j, t_my, 0, 0};
                        v_i32_st_tnsr(tmc, tok_em, (int64)((k << 8) | m));
                        copy_fp8_row_zb(t_my, m, k, NK, x_glob_fp8, x_exp);
                    }
                    ++m;
                }
            }
            for (int k = n_sram; k < n_ord; ++k) {
                const int u = order_idx[k];
                for (int h = head_hit[u]; h >= 0; h = next_hit[h]) {
                    const int tj = hit_tj[h];
                    if ((tj >> 3) == t_my) {
                        const int j = tj & 7;
                        ovf_v = v_i32_sel_eq_i32_b(lanes, j, uniq_e[u], ovf_v);
                    }
                }
            }
        }
        int5 oc_ovf = {0, t_my, 0, 0, 0};
        v_i32_st_tnsr_partial(oc_ovf, ovf_idx, ovf_v, J - 1, 0);
    }
}
