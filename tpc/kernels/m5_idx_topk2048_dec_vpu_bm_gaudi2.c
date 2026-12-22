// SPDX-License-Identifier: Apache-2.0
// Mistral 5 DSA Decode 24-TPC pure-VPU top-2048 bitmap pack: gt/eq bitmaps for the exact threshold.
// Table-free, 0 scalar global writes, LITERAL ZERO VLM spill (st_l_v=0, ld_l_v=0).
// Tensors (dim 0 fastest):
//   ord_u16      u16 [S, T]        (S % 128 == 0, 2048 <= S <= 1048576)
//   tile_max_u16 u16 [S / 128, T]  (128-key tile max, scalar prune)
//   part_last    i32 [64, W, T]    (pass-3 output: [0..16]=count >= lo3+k, [17]=lo3)
//   bm           f32 [S / 16, T]   (bit-cast: 8 uint32 words per 128-key tile, [0..3]=gt, [4..7]=eq)
// Index space: 1D [W * T] (split across 24 TPCs). Params: none.
#include "m5_math_gaudi2.h"

void main(tensor ord_u16, tensor tile_max_u16, tensor part_last, tensor bm)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int S = get_dim_size(ord_u16, 0);
    const int NV = S >> 7;
    const int W = get_dim_size(part_last, 1);
    const int K_SEL = 2048;

    const uint64 lanes = read_lane_id_4b_b();
    const int64 ilanes = (int64)lanes;
    const uint64 l8 = lanes & 7u;
    const uint64 g1_bit = (lanes & 8u) << 2;
    const uint64 sh_m4_u = ((l8 & 3u) | g1_bit | 0x80u) * 0x01010101u;
    const uchar256 sh_m4 = *((const uchar256*)&sh_m4_u);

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

        // Per-worker gt/eq counts at the exact threshold.
        int total_gt = 0;
        int pref_eq = 0;
        int eq_w_p = 0;
        int gt_w_p = 0;
        for (int w = 0; w < W; ++w) {
            int5 gc = {k_fin + 1, w, t, 0, 0};
            const int gw = s_i32_ld_g((__global__ int*)gen_addr(gc, part_last));
            int5 ec = {k_fin, w, t, 0, 0};
            const int ew = s_i32_ld_g((__global__ int*)gen_addr(ec, part_last)) - gw;
            total_gt += gw;
            if (w < p) pref_eq += ew;
            if (w == p) { eq_w_p = ew; gt_w_p = gw; }
        }
        const int need_eq = K_SEL - total_gt;
        int eq_rem = need_eq - pref_eq;
        if (eq_rem < 0) eq_rem = 0;
        if (eq_rem > eq_w_p) eq_rem = eq_w_p;
        const int my_cnt = gt_w_p + eq_rem;
        if (my_cnt == 0) continue;

        const uint64 th_u = as_uint64((int64)thresh);
        const ushort128 thresh_v = convert_uint128_to_ushort128((uint128){th_u, th_u}, SW_LINEAR);

        int5 tmc = {v0, t, 0, 0, 0};
        __global__ unsigned short* tmp = (__global__ unsigned short*)gen_addr(tmc, tile_max_u16);
#pragma loop_unroll(1)
        for (int v = v0; v < v1; ++v) {
            const unsigned int tm = (unsigned int)s_u16_ld_g_inc(&tmp);
            if (tm < (unsigned int)thresh) continue;
            int5 sc = {v << 7, t, 0, 0, 0};
            const ushort128 x = v_u16_ld_tnsr_b(sc, ord_u16, SW_L0CS);
            const uint64 gw = g2m_pack128_u32(v_u16_cmp_grt_b(x, thresh_v), lanes);
            const uint64 ew = g2m_pack128_u32(v_u16_cmp_eq_b(x, thresh_v), lanes);
            const uint64 bm8 = m5_pack_bm8_u32(gw, ew, ilanes, sh_m4);
            int5 bc = {v << 3, t, 0, 0, 0};
            v_f32_st_tnsr_partial(bc, bm, as_float64(bm8), 7, 0);
        }
    }
}
