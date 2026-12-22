// SPDX-License-Identifier: Apache-2.0
// Mistral 5 MoE Expert Deduplication Planner (1 TPC, vectorized output, table-free, 0 spill, 0 truncation).
// Supports E <= 512 experts and J <= 16 top-k via code = (t << 4) | j.
// Tensors (TPC dim 0 fastest):
//   idx  i32 [J, T]        (expert id 0..num_experts-1, or -1 to skip)
//   grp  i32 [G_max, 4]    (0=e, 1=cnt, 2=tj0|(tj1<<16), 3=tj2|(tj3<<16); tj=(t<<4)|j)
//   meta i32 [64]          (lane 0..63 = num_groups)
// Scalar param (SRF 0): num_experts (int, 512).
// Index space: [1].
#include "m5_math_gaudi2.h"

__local__ int part_cnt[512];
__local__ int part_p0[512];
__local__ int part_p1[512];
__local__ int touched[512];

void main(tensor idx, tensor grp, tensor meta, int num_experts)
{
    const int J = get_dim_size(idx, 0);
    const int T = get_dim_size(idx, 1);
    const int G_max = get_dim_size(grp, 0);
    const int E_lim = (num_experts > 512) ? 512 : num_experts;

    int e_init = 0;
    for (; e_init + 3 < E_lim; e_init += 4) {
        part_cnt[e_init + 0] = -1;
        part_cnt[e_init + 1] = -1;
        part_cnt[e_init + 2] = -1;
        part_cnt[e_init + 3] = -1;
    }
    for (; e_init < E_lim; ++e_init) {
        part_cnt[e_init] = -1;
    }
    int n_touched = 0;

    const int64 lanes = (int64)read_lane_id_4b_b();
    int64 ve  = (int64)-1;
    int64 vc  = (int64)0;
    int64 vp0 = (int64)0;
    int64 vp1 = (int64)0;
    int nu = 0;
    int out_base = 0;
    int buf_n = 0;

    #define M5_FLUSH_GRP_CHUNK() do { \
        int5 oc_ = {out_base, 0, 0, 0, 0}; \
        v_i32_st_tnsr(oc_, grp, ve); \
        oc_[1] = 1; v_i32_st_tnsr(oc_, grp, vc); \
        oc_[1] = 2; v_i32_st_tnsr(oc_, grp, vp0); \
        oc_[1] = 3; v_i32_st_tnsr(oc_, grp, vp1); \
        out_base += 64; \
        buf_n = 0; \
        ve  = (int64)-1; \
        vc  = (int64)0; \
        vp0 = (int64)0; \
        vp1 = (int64)0; \
    } while (0)

    #define M5_EMIT_GRP_ITEM(E_VAL, C_VAL, P0_VAL, P1_VAL) do { \
        if (nu < G_max) { \
            ve  = v_i32_sel_eq_i32_b(lanes, buf_n, (E_VAL),  ve); \
            vc  = v_i32_sel_eq_i32_b(lanes, buf_n, (C_VAL),  vc); \
            vp0 = v_i32_sel_eq_i32_b(lanes, buf_n, (P0_VAL), vp0); \
            vp1 = v_i32_sel_eq_i32_b(lanes, buf_n, (P1_VAL), vp1); \
            ++buf_n; \
            ++nu; \
            if (buf_n == 64) { \
                M5_FLUSH_GRP_CHUNK(); \
            } \
        } \
    } while (0)

    #pragma loop_unroll(1)
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < J; ++j) {
            int5 ic = {j, t, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx));
            if (e < 0 || e >= E_lim) continue;
            int m = part_cnt[e];
            if (m < 0) {
                touched[n_touched++] = e;
                m = 0;
            }
            const int code = (t << 4) | j;
            if (m == 0) {
                part_p0[e] = code;
                part_p1[e] = 0;
                part_cnt[e] = 1;
            } else if (m == 1) {
                part_p0[e] = part_p0[e] | (code << 16);
                part_cnt[e] = 2;
            } else if (m == 2) {
                part_p1[e] = code;
                part_cnt[e] = 3;
            } else {
                const int p1_full = part_p1[e] | (code << 16);
                M5_EMIT_GRP_ITEM(e, 4, part_p0[e], p1_full);
                part_cnt[e] = 0;
                part_p0[e] = 0;
                part_p1[e] = 0;
            }
        }
    }

    for (int c = 3; c >= 1; --c) {
        #pragma loop_unroll(1)
        for (int i = 0; i < n_touched; ++i) {
            const int e = touched[i];
            if (part_cnt[e] == c) {
                M5_EMIT_GRP_ITEM(e, c, part_p0[e], part_p1[e]);
            }
        }
    }

    if (buf_n > 0) {
        M5_FLUSH_GRP_CHUNK();
    }
    #undef M5_EMIT_GRP_ITEM
    #undef M5_FLUSH_GRP_CHUNK

    int5 mc = {0, 0, 0, 0, 0};
    v_i32_st_tnsr(mc, meta, (int64)nu);
}
