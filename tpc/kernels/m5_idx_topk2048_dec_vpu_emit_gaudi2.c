// SPDX-License-Identifier: Apache-2.0
// Mistral 5 DSA Decode 24-TPC pure-VPU top-2048 emit: exact ascending index emission from bitmaps.
// Table-free, 0 scalar global writes, LITERAL ZERO VLM spill (st_l_v=0, ld_l_v=0).
// Tensors (dim 0 fastest):
//   tile_max_u16 u16 [S / 128, T]  (128-key tile max, scalar prune)
//   part_last    i32 [64, W, T]    (pass-3 output: [0..16]=count >= lo3+k, [17]=lo3)
//   bm           f32 [S / 16, T]   (bit-cast: 8 uint32 words per 128-key tile, [0..3]=gt, [4..7]=eq)
//   out_idx      i32 [2048, T]
// Index space: 1D [W * T] (split across 24 TPCs). Params: none.
#include "m5_math_gaudi2.h"

void main(tensor tile_max_u16, tensor part_last, tensor bm, tensor out_idx)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NV = get_dim_size(tile_max_u16, 0);
    const int W = get_dim_size(part_last, 1);
    const int K_SEL = 2048;

    const uint64 lanes = read_lane_id_4b_b();
    const int64 lane_id = (int64)lanes;
    const int64 ilanes = lane_id;
    const uint64 l16_u = lanes & 15u;
    const int64 l16_i = (int64)l16_u;
    const int64 l8_i = l16_i & 7;
    const uint64 bit32_u = ((uint64)1u) << (lanes & 31u);
    const int swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                       SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;

    // Exact tile partition without udiv_4step (W == 24 for T=1, W == 6 for T=4).
    int base;
    if (W == 24) base = NV / 24;
    else if (W == 6) base = NV / 6;
    else base = NV / W;
    const int rem = NV - base * W;

    for (int wi = start[0]; wi < end[0]; ++wi) {
        int t = 0, p = wi;
        while (p >= W) { p -= W; ++t; }

        const int v0 = p * base + ((p < rem) ? p : rem);
        const int v1 = v0 + base + ((p < rem) ? 1 : 0);

        int5 lc = {17, 0, t, 0, 0};
        const int lo3 = s_i32_ld_g((__global__ int*)gen_addr(lc, part_last));

        // 4-step binary search for the largest k in [0..15] with sum_w part_last[k, w, t] >= 2048.
        int lo_k = 0, hi_k = 15;
        while (lo_k < hi_k) {
            const int mid = (lo_k + hi_k + 1) >> 1;
            int s = 0;
            for (int w = 0; w < W; ++w) {
                int5 pc = {mid, w, t, 0, 0};
                s += s_i32_ld_g((__global__ int*)gen_addr(pc, part_last));
            }
            if (s >= K_SEL) lo_k = mid;
            else hi_k = mid - 1;
        }
        const int k_fin = lo_k;
        const int thresh = lo3 + k_fin;

        int total_gt = 0;
        for (int w = 0; w < W; ++w) {
            int5 gc = {k_fin + 1, w, t, 0, 0};
            total_gt += s_i32_ld_g((__global__ int*)gen_addr(gc, part_last));
        }
        const int need_eq = K_SEL - total_gt;

        // out_off = sum_{w<p} (gt_w + min(eq_w, max(0, need_eq - pref_before_w)))
        int out_off = 0;
        int pref_eq = 0;
        int eq_rem = 0;
        int gt_w_p = 0;
        for (int w = 0; w < W; ++w) {
            int5 gc = {k_fin + 1, w, t, 0, 0};
            const int gw = s_i32_ld_g((__global__ int*)gen_addr(gc, part_last));
            int5 ec = {k_fin, w, t, 0, 0};
            const int ew = s_i32_ld_g((__global__ int*)gen_addr(ec, part_last)) - gw;
            int rem_eq = need_eq - pref_eq;
            if (rem_eq < 0) rem_eq = 0;
            const int take_eq = (ew < rem_eq) ? ew : rem_eq;
            if (w < p) {
                out_off += gw + take_eq;
            } else if (w == p) {
                eq_rem = take_eq;
                gt_w_p = gw;
            }
            pref_eq += ew;
        }
        const int my_cnt = gt_w_p + eq_rem;
        if (my_cnt == 0) continue;

        int out_pos = out_off;
        int emitted = 0;
        int buf_n = 0;
        int64 buf_v = (int64)0;

        int5 tmc = {v0, t, 0, 0, 0};
        __global__ unsigned short* tmp = (__global__ unsigned short*)gen_addr(tmc, tile_max_u16);
#pragma loop_unroll(1)
        for (int v = v0; v < v1 && emitted < my_cnt; ++v) {
            const unsigned int tm = (unsigned int)s_u16_ld_g_inc(&tmp);
            if (tm < (unsigned int)thresh) continue;
            int5 bc = {v << 3, t, 0, 0, 0};
            __global__ int* bp = (__global__ int*)gen_addr(bc, bm);
            const unsigned int gt0 = (unsigned int)s_i32_ld_g_inc(&bp);
            const unsigned int gt1 = (unsigned int)s_i32_ld_g_inc(&bp);
            const unsigned int gt2 = (unsigned int)s_i32_ld_g_inc(&bp);
            const unsigned int gt3 = (unsigned int)s_i32_ld_g_inc(&bp);
            unsigned int eq0 = 0u, eq1 = 0u, eq2 = 0u, eq3 = 0u;
            if (eq_rem > 0) {
                eq0 = (unsigned int)s_i32_ld_g_inc(&bp);
                eq1 = (unsigned int)s_i32_ld_g_inc(&bp);
                eq2 = (unsigned int)s_i32_ld_g_inc(&bp);
                eq3 = (unsigned int)s_i32_ld_g_inc(&bp);
            }
#pragma loop_unroll(1)
            for (int hf = 0; hf < 2 && emitted < my_cnt; ++hf) {
                const unsigned int gt_a = (hf == 0) ? gt0 : gt2;
                const unsigned int gt_b = (hf == 0) ? gt1 : gt3;
                const unsigned int eq_a = (eq_rem > 0) ? ((hf == 0) ? eq0 : eq2) : 0u;
                const unsigned int eq_b = (eq_rem > 0) ? ((hf == 0) ? eq1 : eq3) : 0u;
                unsigned int act_a = gt_a | eq_a;
                unsigned int act_b = gt_b | eq_b;
                if ((act_a | act_b) == 0u) continue;
                const int half_base = (v << 7) + (hf << 6);
                // Zero-popcnt sparse test: (t0 | t1) == 0 iff popcnt(act_a) <= 3 && popcnt(act_b) <= 3.
                unsigned int t0 = act_a & (act_a - 1u); t0 &= (t0 - 1u); t0 &= (t0 - 1u);
                unsigned int t1 = act_b & (act_b - 1u); t1 &= (t1 - 1u); t1 &= (t1 - 1u);
                if ((t0 | t1) == 0u) {
                    while (act_a != 0u && emitted < my_cnt) {
                        const int b = s_u32_find_first(act_a, SW_FIND_ONE | SW_LSB);
                        const unsigned int bm_b = 1u << b;
                        act_a ^= bm_b;
                        if ((gt_a & bm_b) == 0u) {
                            if (eq_rem <= 0) { act_a &= gt_a; continue; }
                            --eq_rem;
                            if (eq_rem == 0) act_a &= gt_a;
                        }
                        buf_v = v_i32_sel_eq_i32_b(ilanes, buf_n, (int64)(half_base + b), buf_v);
                        ++buf_n;
                        ++emitted;
                        if (buf_n == 64) {
                            int5 oc = {out_pos, t, 0, 0, 0};
                            v_i32_st_tnsr_partial(oc, out_idx, buf_v, 63, 0);
                            out_pos += 64;
                            buf_n = 0;
                            buf_v = (int64)0;
                        }
                    }
                    if (eq_rem <= 0) act_b &= gt_b;
                    while (act_b != 0u && emitted < my_cnt) {
                        const int b = s_u32_find_first(act_b, SW_FIND_ONE | SW_LSB);
                        const unsigned int bm_b = 1u << b;
                        act_b ^= bm_b;
                        if ((gt_b & bm_b) == 0u) {
                            if (eq_rem <= 0) { act_b &= gt_b; continue; }
                            --eq_rem;
                            if (eq_rem == 0) act_b &= gt_b;
                        }
                        buf_v = v_i32_sel_eq_i32_b(ilanes, buf_n, (int64)(half_base + 32 + b), buf_v);
                        ++buf_n;
                        ++emitted;
                        if (buf_n == 64) {
                            int5 oc = {out_pos, t, 0, 0, 0};
                            v_i32_st_tnsr_partial(oc, out_idx, buf_v, 63, 0);
                            out_pos += 64;
                            buf_n = 0;
                            buf_v = (int64)0;
                        }
                    }
                } else {
                    unsigned int m0 = 0u, m1 = 0u;
                    M5_SELECT_TIES_MASK64(gt_a, gt_b, eq_a, eq_b, eq_rem, m0, m1);
                    const int cnt = m5_popcnt32(m0) + m5_popcnt32(m1);
                    if (cnt == 0) continue;
                    int take = cnt;
                    if (emitted + take > my_cnt) take = my_cnt - emitted;
                    if (take <= 12) {
                        unsigned int w0 = m0, w1 = m1;
                        for (int e = 0; e < take; ++e) {
                            int idx;
                            if (w0 != 0u) {
                                const int b = s_u32_find_first(w0, SW_FIND_ONE | SW_LSB);
                                w0 &= (w0 - 1u);
                                idx = half_base + b;
                            } else {
                                const int b = s_u32_find_first(w1, SW_FIND_ONE | SW_LSB);
                                w1 &= (w1 - 1u);
                                idx = half_base + 32 + b;
                            }
                            buf_v = v_i32_sel_eq_i32_b(ilanes, buf_n, (int64)idx, buf_v);
                            ++buf_n;
                            ++emitted;
                            if (buf_n == 64) {
                                int5 oc = {out_pos, t, 0, 0, 0};
                                v_i32_st_tnsr_partial(oc, out_idx, buf_v, 63, 0);
                                out_pos += 64;
                                buf_n = 0;
                                buf_v = (int64)0;
                            }
                        }
                    } else {
                        if (buf_n > 0) {
                            int5 oc = {out_pos, t, 0, 0, 0};
                            v_i32_st_tnsr_partial(oc, out_idx, buf_v, buf_n - 1, 0);
                            out_pos += buf_n;
                            buf_n = 0;
                            buf_v = (int64)0;
                        }
                        int64 idx_v = ilanes + half_base;
                        M5_COMPACT64_I32(m0, m1, idx_v);
                        int5 oc = {out_pos, t, 0, 0, 0};
                        v_i32_st_tnsr_partial(oc, out_idx, idx_v, take - 1, 0);
                        out_pos += take;
                        emitted += take;
                    }
                }
            }
        }
        if (buf_n > 0) {
            int5 oc = {out_pos, t, 0, 0, 0};
            v_i32_st_tnsr_partial(oc, out_idx, buf_v, buf_n - 1, 0);
        }
    }
}
