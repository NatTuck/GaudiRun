// SPDX-License-Identifier: Apache-2.0
// Mistral 5 DSA Decode 24-TPC pure-VPU top-2048 radix pass (pass 0..3, 16-bin per pass).
// Table-free, 0 scalar global writes, LITERAL ZERO VLM spill (st_l_v=0, ld_l_v=0).
// Tensors (dim 0 fastest):
//   ord_u16      u16 [S, T]        (S % 128 == 0, 2048 <= S <= 1048576)
//   tile_max_u16 u16 [S / 128, T]  (128-key tile max, scalar prune)
//   part_in      i32 [64, W, T]    (in: [0..16]=count >= lo+k*step, [17]=lo)
//   part_out     i32 [64, W, T]    (out: same layout; ALWAYS a distinct buffer from part_in)
// Index space: 1D [W * T] (split across 24 TPCs). Params: pass (0..3).
#include "m5_math_gaudi2.h"

void main(tensor ord_u16, tensor tile_max_u16, tensor part_in, tensor part_out, int pass)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int S = get_dim_size(ord_u16, 0);
    const int NV = S >> 7;
    const int W = get_dim_size(part_in, 1);
    const int K_SEL = 2048;
    const int step = 1 << (12 - (pass << 2));   // 4096, 256, 16, 1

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

        int lo = 0;
        int c0 = 0;
        int c16 = 0;
        if (pass == 0) {
            // lo = 0: every ord16 is >= 0, and no u16 is >= 65536 = 0 + 16 * 4096.
            lo = 0;
            c0 = (v1 - v0) << 7;
            c16 = 0;
        } else {
            int5 lc = {17, 0, t, 0, 0};
            const int lo_prev = s_i32_ld_g((__global__ int*)gen_addr(lc, part_in));
            // 4-step binary search for the largest k in [0..15] with sum_w part_in[k, w, t] >= 2048.
            int lo_k = 0, hi_k = 15;
            while (lo_k < hi_k) {
                const int mid = (lo_k + hi_k + 1) >> 1;
                int s = 0;
                for (int w = 0; w < W; ++w) {
                    int5 pc = {mid, w, t, 0, 0};
                    s += s_i32_ld_g((__global__ int*)gen_addr(pc, part_in));
                }
                if (s >= K_SEL) lo_k = mid;
                else hi_k = mid - 1;
            }
            const int k_prev = lo_k;
            lo = lo_prev + (k_prev << (16 - (pass << 2)));
            int5 cc = {k_prev, p, t, 0, 0};
            c0 = s_i32_ld_g((__global__ int*)gen_addr(cc, part_in));
            cc[0] = k_prev + 1;
            c16 = s_i32_ld_g((__global__ int*)gen_addr(cc, part_in));
        }

        const uint64 lo_u = as_uint64((int64)lo);
        const ushort128 lo16 = convert_uint128_to_ushort128((uint128){lo_u, lo_u}, SW_LINEAR);

        // 15 short128 lane counters + x + lo16 + d = 18 VRF regs (no ilanes / threshold vectors live here).
        short128 c1 = (short128)0, c2 = (short128)0, c3 = (short128)0, c4 = (short128)0, c5 = (short128)0;
        short128 c6 = (short128)0, c7 = (short128)0, c8 = (short128)0, c9 = (short128)0, c10 = (short128)0;
        short128 c11 = (short128)0, c12 = (short128)0, c13 = (short128)0, c14 = (short128)0, c15 = (short128)0;

        int5 tmc = {v0, t, 0, 0, 0};
        __global__ unsigned short* tmp = (__global__ unsigned short*)gen_addr(tmc, tile_max_u16);
#pragma loop_unroll(1)
        for (int v = v0; v < v1; ++v) {
            const unsigned int tm = (unsigned int)s_u16_ld_g_inc(&tmp);
            if (tm < (unsigned int)(lo + step)) continue;
            int5 sc = {v << 7, t, 0, 0, 0};
            const ushort128 x = v_u16_ld_tnsr_b(sc, ord_u16, SW_L0CS);
            // d = max(x - lo, 0); then x >= lo + k*step  <=>  d > k*step - 1.
            const ushort128 d = v_u16_sel_geq_u16_b(x, lo16, x - lo16, (ushort128)0);
            c1  = v_i16_add_vb(c1,  1, 0, c1,  v_u16_cmp_grt_b(d, (unsigned short)(step * 1  - 1)), 0);
            c2  = v_i16_add_vb(c2,  1, 0, c2,  v_u16_cmp_grt_b(d, (unsigned short)(step * 2  - 1)), 0);
            c3  = v_i16_add_vb(c3,  1, 0, c3,  v_u16_cmp_grt_b(d, (unsigned short)(step * 3  - 1)), 0);
            c4  = v_i16_add_vb(c4,  1, 0, c4,  v_u16_cmp_grt_b(d, (unsigned short)(step * 4  - 1)), 0);
            c5  = v_i16_add_vb(c5,  1, 0, c5,  v_u16_cmp_grt_b(d, (unsigned short)(step * 5  - 1)), 0);
            c6  = v_i16_add_vb(c6,  1, 0, c6,  v_u16_cmp_grt_b(d, (unsigned short)(step * 6  - 1)), 0);
            c7  = v_i16_add_vb(c7,  1, 0, c7,  v_u16_cmp_grt_b(d, (unsigned short)(step * 7  - 1)), 0);
            c8  = v_i16_add_vb(c8,  1, 0, c8,  v_u16_cmp_grt_b(d, (unsigned short)(step * 8  - 1)), 0);
            c9  = v_i16_add_vb(c9,  1, 0, c9,  v_u16_cmp_grt_b(d, (unsigned short)(step * 9  - 1)), 0);
            c10 = v_i16_add_vb(c10, 1, 0, c10, v_u16_cmp_grt_b(d, (unsigned short)(step * 10 - 1)), 0);
            c11 = v_i16_add_vb(c11, 1, 0, c11, v_u16_cmp_grt_b(d, (unsigned short)(step * 11 - 1)), 0);
            c12 = v_i16_add_vb(c12, 1, 0, c12, v_u16_cmp_grt_b(d, (unsigned short)(step * 12 - 1)), 0);
            c13 = v_i16_add_vb(c13, 1, 0, c13, v_u16_cmp_grt_b(d, (unsigned short)(step * 13 - 1)), 0);
            c14 = v_i16_add_vb(c14, 1, 0, c14, v_u16_cmp_grt_b(d, (unsigned short)(step * 14 - 1)), 0);
            c15 = v_i16_add_vb(c15, 1, 0, c15, v_u16_cmp_grt_b(d, (unsigned short)(step * 15 - 1)), 0);
        }

        // Store lanes 0..17 directly; non-unrolled switch keeps only ONE g2m_sum128_i16 live (0/0 VLM spill).
        {
            int5 oc = {0, p, t, 0, 0};
            v_i32_st_tnsr_partial(oc, part_out, (int64)c0, 0, 0);
            oc[0] = 16; v_i32_st_tnsr_partial(oc, part_out, (int64)c16, 0, 0);
            oc[0] = 17; v_i32_st_tnsr_partial(oc, part_out, (int64)lo,  0, 0);
#pragma loop_unroll(1)
            for (int k = 1; k <= 15; ++k) {
                short128 ck;
                switch (k) {
                    case 1:  ck = c1;  break;
                    case 2:  ck = c2;  break;
                    case 3:  ck = c3;  break;
                    case 4:  ck = c4;  break;
                    case 5:  ck = c5;  break;
                    case 6:  ck = c6;  break;
                    case 7:  ck = c7;  break;
                    case 8:  ck = c8;  break;
                    case 9:  ck = c9;  break;
                    case 10: ck = c10; break;
                    case 11: ck = c11; break;
                    case 12: ck = c12; break;
                    case 13: ck = c13; break;
                    case 14: ck = c14; break;
                    default: ck = c15; break;
                }
                oc[0] = k;
                v_i32_st_tnsr_partial(oc, part_out, g2m_sum128_i16(ck), 0, 0);
            }
        }
    }
}
