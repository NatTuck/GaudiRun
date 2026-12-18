// DSV4.1f Multi-Stream EP MoE Expert Deduplication Planner (1 TPC, vectorized output, table-free, 0-truncation).
// Phase 9B W9B.0 Root Fix: replaces fixed raw_e[384] SLM array (which silently dropped expert picks when
// num_groups > 384 under CMD_PREFILL_DP / large T_glob) with streaming full-group (cnt==4) emission directly
// into 64-entry vectorized HBM chunks, storing only 1 partial group per expert in SLM (3 * 384 ints = 4.5 KiB,
// -40% SLM vs prior 7.5 KiB!) and emitting remaining cnt=3,2,1 partials in O(T*J + 3*E_loc) linear time!
// Supports arbitrary G_max = get_dim_size(grp, 0) (384 for DSpark ABI parity, up to 2048+ for CMD_PREFILL_DP).
//
// Tensors (TPC dim 0 fastest):
//   idx_local i32 [J, T_glob]     (local expert id 0..E_loc-1, or -1 if remote)
//   grp       i32 [G_max, 4]      (col 0=e, col 1=cnt, col 2=tj0|(tj1<<16), col 3=tj2|(tj3<<16); tj=(t<<3)|j)
//   meta      i32 [64]            (lane 0..63 = num_groups)
// Index space: [1]. Params: e_loc (48 for EP8, 96 for EP4, up to 384).
#include "g2m_math_gaudi2.h"

__local__ int part_cnt[384];
__local__ int part_p0[384];
__local__ int part_p1[384];

void main(tensor idx_local, tensor grp, tensor meta, int e_loc)
{
    const int J = get_dim_size(idx_local, 0);
    const int T = get_dim_size(idx_local, 1);
    const int G_max = get_dim_size(grp, 0);
    const int E_lim = (e_loc > 384) ? 384 : e_loc;

    for (int e = 0; e < E_lim; ++e) {
        part_cnt[e] = 0;
        part_p0[e] = 0;
        part_p1[e] = 0;
    }

    const int64 lanes = (int64)read_lane_id_4b_b();
    int64 ve  = (int64)-1;
    int64 vc  = (int64)0;
    int64 vp0 = (int64)0;
    int64 vp1 = (int64)0;
    int nu = 0;
    int out_base = 0;
    int buf_n = 0;

#define FLUSH_GRP_CHUNK() do { \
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

#define EMIT_GRP_ITEM(E_VAL, C_VAL, P0_VAL, P1_VAL) do { \
    if (nu < G_max) { \
        ve  = v_i32_sel_eq_i32_b(lanes, buf_n, (E_VAL),  ve); \
        vc  = v_i32_sel_eq_i32_b(lanes, buf_n, (C_VAL),  vc); \
        vp0 = v_i32_sel_eq_i32_b(lanes, buf_n, (P0_VAL), vp0); \
        vp1 = v_i32_sel_eq_i32_b(lanes, buf_n, (P1_VAL), vp1); \
        ++buf_n; \
        ++nu; \
        if (buf_n == 64) { \
            FLUSH_GRP_CHUNK(); \
        } \
    } \
} while (0)

    // Phase 1: Stream all full groups (cnt == 4) immediately into sorted prefix of grp[]!
#pragma loop_unroll(1)
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < J; ++j) {
            int5 ic = {j, t, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx_local));
            if (e < 0 || e >= E_lim) continue;
            const int m = part_cnt[e];
            const int code = (t << 3) | j;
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
                EMIT_GRP_ITEM(e, 4, part_p0[e], p1_full);
                part_cnt[e] = 0;
                part_p0[e] = 0;
                part_p1[e] = 0;
            }
        }
    }

    // Phase 2: Emit remaining partial groups strictly sorted descending by cnt (3, 2, 1)!
    for (int c = 3; c >= 1; --c) {
#pragma loop_unroll(1)
        for (int e = 0; e < E_lim; ++e) {
            if (part_cnt[e] == c) {
                EMIT_GRP_ITEM(e, c, part_p0[e], part_p1[e]);
            }
        }
    }

    if (buf_n > 0) {
        FLUSH_GRP_CHUNK();
    }

    // Store total num_groups into meta[0..63] via 1 vector store
    int5 mc = {0, 0, 0, 0, 0};
    v_i32_st_tnsr(mc, meta, (int64)nu);
}
