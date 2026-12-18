// DSV4.1f Phase P9-1 Zero-Bounce 6-TPC Parallel Compact C1 MoE Pack + FP8_143 Gather (0 VLM spills!).
// Eliminates ALL 40x per-layer Host round-trips (PDMA_RX + wait_host_credits + CPU ECB build + PDMA_TX) on C1 verify!
// Grid = [6] (one TPC per token t = 0..5): every TPC reads idx_local[6, 6] (144 B L1 hit) and computes the exact same
// deterministic descending-cnt expert order. TPC 0 writes exp_meta/exp_cnt/exp_tw/exp_sx/ovf_grp/ovf_meta, while all
// 6 TPCs copy their own token's FP8_143 rows into x_exp[5120, 8, k_sram] & write tok_em/ovf_idx in parallel (6x faster!).
//
// Tensors (TPC dim 0 fastest):
//   x_glob_fp8 u8  [5120, 6]          (FP8_143 quantized x_norm from final_norm_f8)
//   idx_local  i32 [6, 6]             (local expert id in [0..e_loc-1] or -1 if remote)
//   top_w      f32 [6, 6]             (routing weights)
//   x_scale    f32 [64, 6]            (lane 0 = input activation PoT scale)
//   x_exp      u8  [5120, 8, k_sram]  (compact packed FP8_143 inputs for static MME w13)
//   exp_cnt    i32 [64, k_sram]       (lane 0..63 = cnt for compact slot k)
//   exp_tw     f32 [256, k_sram]      (lane m = top_w for compact slot k)
//   exp_sx     f32 [256, k_sram]      (lane m = x_scale for compact slot k)
//   tok_em     i32 [64, 6, 6]         ((k << 8) | m for SRAM slots k < k_sram, -1 otherwise)
//   exp_meta   i32 [96, 2]            (row 0: l_off + e_k or -1; row 1: k or -1)
//   ovf_grp    i32 [384, 4]           (overflow groups: col0=l_off+e_k, col1=cnt, col2=tj0|(tj1<<16), col3=tj2|(tj3<<16))
//   ovf_meta   i32 [64]               (lane 0..63 = n_ovf_groups; 0 on >95% of layers)
//   ovf_idx    i32 [6, 6]             (local expert id for overflow hits, -1 otherwise)
// Index space: [6]. Params: l_off ((l - hbmL) * e_loc), k_sram (even in [6..20]), e_loc (96).
#include "g2m_math_gaudi2.h"

__local__ int uniq_e[36];
__local__ int uniq_cnt[36];
__local__ int uniq_tj[36 * 6];
__local__ int order_idx[36];

static inline void copy_fp8_row_c1(int t, int m, int k, int nk, tensor x_glob_fp8, tensor x_exp) {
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

void main(tensor x_glob_fp8, tensor idx_local, tensor top_w, tensor x_scale,
          tensor x_exp, tensor exp_cnt, tensor exp_tw, tensor exp_sx, tensor tok_em,
          tensor exp_meta, tensor ovf_grp, tensor ovf_meta, tensor ovf_idx,
          int l_off, int k_sram, int e_loc)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int J = get_dim_size(idx_local, 0);         // 6
    const int T = get_dim_size(idx_local, 1);         // 6
    const int NK = get_dim_size(x_glob_fp8, 0) >> 8;  // 20 (multiple of 4)
    const int64 neg1_v = (int64)(-1);

    // 1. All TPCs read tiny idx_local[6, 6] (144 B) and build the exact same deterministic expert table.
    int n_act = 0;
#pragma loop_unroll(1)
    for (int t = 0; t < T; ++t) {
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
            }
            const int m = uniq_cnt[u];
            if (m < 6) {
                uniq_tj[u * 6 + m] = (t << 3) | j;
                uniq_cnt[u] = m + 1;
            }
        }
    }

    int n_ord = 0;
    for (int c = 6; c >= 1; --c) {
        for (int i = 0; i < n_act; ++i) {
            if (uniq_cnt[i] == c) order_idx[n_ord++] = i;
        }
    }
    const int n_sram = (n_ord < k_sram) ? n_ord : k_sram;
    const int64 lanes = (int64)read_lane_id_4b_b();

    // 2. Per-token parallel scatter + FP8 row copy across 6 TPCs; token 0 also writes compact metadata.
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
#pragma loop_unroll(1)
                for (int m = 0; m < cnt; ++m) {
                    const int tj = uniq_tj[u * 6 + m];
                    const int t = tj >> 3;
                    const int j = tj & 7;
                    int5 wc = {j, t, 0, 0, 0};
                    const float tw = s_f32_ld_g((__global__ float*)gen_addr(wc, top_w));
                    int5 sxc = {0, t, 0, 0, 0};
                    const float sx = s_f32_ld_g((__global__ float*)gen_addr(sxc, x_scale));
                    tw_v = v_f32_sel_eq_i32_b(lanes, m, tw, tw_v);
                    sx_v = v_f32_sel_eq_i32_b(lanes, m, sx, sx_v);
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
                const int cnt = uniq_cnt[u];
                for (int off = 0; off < cnt; off += 4) {
                    const int take = (cnt - off >= 4) ? 4 : (cnt - off);
                    int p0 = 0, p1 = 0;
                    for (int m = 0; m < take; ++m) {
                        const int tj = uniq_tj[u * 6 + off + m];
                        if (m == 0) p0 = tj;
                        else if (m == 1) p0 |= (tj << 16);
                        else if (m == 2) p1 = tj;
                        else p1 |= (tj << 16);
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

        // Parallel per-token SRAM pack copies & tok_em writes
#pragma loop_unroll(1)
        for (int k = 0; k < n_sram; ++k) {
            const int u = order_idx[k];
            const int cnt = uniq_cnt[u];
            for (int m = 0; m < cnt; ++m) {
                const int tj = uniq_tj[u * 6 + m];
                if ((tj >> 3) != t_my) continue;
                const int j = tj & 7;
                int5 tmc = {0, j, t_my, 0, 0};
                v_i32_st_tnsr(tmc, tok_em, (int64)((k << 8) | m));
                copy_fp8_row_c1(t_my, m, k, NK, x_glob_fp8, x_exp);
            }
        }
        int64 ovf_v = neg1_v;
        for (int k = n_sram; k < n_ord; ++k) {
            const int u = order_idx[k];
            const int cnt = uniq_cnt[u];
            for (int m = 0; m < cnt; ++m) {
                const int tj = uniq_tj[u * 6 + m];
                if ((tj >> 3) != t_my) continue;
                const int j = tj & 7;
                ovf_v = v_i32_sel_eq_i32_b(lanes, j, uniq_e[u], ovf_v);
            }
        }
        int5 oc = {0, t_my, 0, 0, 0};
        v_i32_st_tnsr_partial(oc, ovf_idx, ovf_v, 5, 0);
    }
}
