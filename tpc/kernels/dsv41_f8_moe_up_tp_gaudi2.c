// DSV4.1f Phase 8 W3 Routed Per-Channel FP8_143 Transposed Plane-Split Gate+Up + Clamped SwiGLU * top_w.
// Used by standalone T=1 decode_step() and non-DSpark decode_batch() when Full TP8/TP4-MoE is active
// (fp8_w13_addr_[l] stored as W13_T [K, 2*F_loc, E_loc] and c_scale as [2*F_loc, E_loc]).
// Strictly 0 VLM spills and 0 scalar global writes.
//
// Tensors (TPC dim 0 fastest):
//   0: x          bf16 [K, T]                (K = 5120, multiple of 256)
//   1: idx_local  i32  [J, T]                (J = 6; local expert id 0..E_loc-1 or -1)
//   2: top_w      f32  [J, T]
//   3: w          u8   [K, 2 * F_loc, E_loc] (FP8_143 plane-split: [0..F_loc-1]=Gate, [F_loc..2*F_loc-1]=Up)
//   4: c_scale    bf16 [2 * F_loc, E_loc]    (plane-split: [0..F_loc-1]=Gate, [F_loc..2*F_loc-1]=Up)
//   5: act        bf16 [F_act, J, T]         (F_act = align_up_128(F_loc) for 256B-aligned exclusive cachelines!)
// Index space: [((F_loc + 127) / 128) * J * T]. Params: limit (10.0f).
#include "g2m_math_gaudi2.h"

static inline float64 eval_tp_half64(tensor x, tensor w, tensor c_scale,
                                     int K, int F_loc, int t, int e, int r0,
                                     float tw_s, float limit, int64 lanes) {
    float64 g_vec = (float64)0.0f;
    float64 u_vec = (float64)0.0f;
    const int rem = F_loc - r0;
    const int n_rows = (rem >= 64) ? 64 : ((rem > 0) ? rem : 0);

#pragma loop_unroll(1)
    for (int dr = 0; dr < n_rows; ++dr) {
        const int row = r0 + dr;
        float128 ag = {0};
        float128 au = {0};
#pragma loop_unroll(1)
        for (int k = 0; k < K; k += 256) {
            int5 xc0 = {k, t, 0, 0, 0};
            int5 xc1 = {k + 128, t, 0, 0, 0};
            const float64_pair_t fa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc0, x));
            const float64_pair_t fb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc1, x));
            const bfloat128 x_ev = v_convert_f32_to_bf16_all_b(g2m_nat_to_eo(fa.v1, fb.v1));
            const bfloat128 x_od = v_convert_f32_to_bf16_all_b(g2m_nat_to_eo(fa.v2, fb.v2));

            int5 wgc = {k, row, e, 0, 0};
            const uchar256 wg = v_u8_ld_tnsr_b(wgc, w, SW_L0CS);
            const bfloat128_pair_t pg = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&wg));
            ag = v_bf16_mac_acc32_b(pg.v1, x_ev, ag, 0);
            ag = v_bf16_mac_acc32_b(pg.v2, x_od, ag, 0);

            int5 wuc = {k, F_loc + row, e, 0, 0};
            const uchar256 wu = v_u8_ld_tnsr_b(wuc, w, SW_L0CS);
            const bfloat128_pair_t pu = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&wu));
            au = v_bf16_mac_acc32_b(pu.v1, x_ev, au, 0);
            au = v_bf16_mac_acc32_b(pu.v2, x_od, au, 0);
        }
        const float64 gs = g2m_sum64(ag.v1 + ag.v2);
        const float64 us = g2m_sum64(au.v1 + au.v2);
        g_vec = v_f32_sel_eq_i32_b(lanes, dr, gs, g_vec);
        u_vec = v_f32_sel_eq_i32_b(lanes, dr, us, u_vec);
    }

    int5 csg = {r0, e, 0, 0, 0};
    const float64_pair_t cgp = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(csg, c_scale, SW_L0CS));
    const float64 cs_g = g2m_eo_to_nat(cgp.v1, cgp.v2).v1;

    int5 csu = {F_loc + r0, e, 0, 0, 0};
    const float64_pair_t cup = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(csu, c_scale, SW_L0CS));
    const float64 cs_u = g2m_eo_to_nat(cup.v1, cup.v2).v1;

    const float64 gv = v_f32_min_b(g_vec * cs_g, limit);
    const float64 uv = v_f32_min_b(v_f32_max_b(u_vec * cs_u, -limit), limit);
    const float64 out = ((gv * g2m_sigmoid(gv)) * uv) * tw_s;
    return v_f32_sel_less_i32_b(lanes, n_rows, out, (float64)0.0f);
}

void main(tensor x, tensor idx_local, tensor top_w, tensor w, tensor c_scale, tensor act, float limit)
{
    const int5 st = get_index_space_offset();
    const int5 en = st + get_index_space_size();
    const int K = get_dim_size(w, 0);          // 5120
    const int F_loc = get_dim_size(w, 1) >> 1; // 288 or 576 (multiple of 32)
    const int JJ = get_dim_size(idx_local, 0); // 6
    const int n_tiles = (F_loc + 127) >> 7;    // 3 (F=288) or 5 (F=576); 128 bf16 = 256B exclusive cacheline!
    const int64 lanes = (int64)read_lane_id_4b_b();

    for (int wi = st[0]; wi < en[0]; ++wi) {
        const int tj = wi / n_tiles;
        const int tile_b = wi - tj * n_tiles;
        const int t = tj / JJ;
        const int j = tj - t * JJ;

        int5 ic = {j, t, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx_local));
        if (e < 0) continue;
        const float tw_s = s_f32_ld_g((__global__ float*)gen_addr(ic, top_w));
        const int b0 = tile_b << 7;

        const float64 lo = eval_tp_half64(x, w, c_scale, K, F_loc, t, e, b0, tw_s, limit, lanes);
        const float64 hi = (b0 + 64 < F_loc)
                               ? eval_tp_half64(x, w, c_scale, K, F_loc, t, e, b0 + 64, tw_s, limit, lanes)
                               : (float64)0.0f;

        int5 oc = {b0, j, t, 0, 0};
        v_bf16_st_tnsr(oc, act, g2m_f32_pair_to_bf16_fast(lo, hi));
    }
}
