// SPDX-License-Identifier: Apache-2.0
// Mistral 5 DSA Prefill multi-TPC VPU top-2048 single-kernel pass: 8-pass 2-bit radix + bm + tnz + W=3 meta.
// Table-free, 0 scalar global writes, LITERAL ZERO VLM spill (st_l_v=0, ld_l_v=0).
// Supports S <= 1048576 (NV <= 8192 << 32767 so short128 lane counters never overflow).
// Tensors (dim 0 fastest):
//   ord_u16  u16 [S, T]          (S % 128 == 0, 2048 <= S <= 1048576)
//   bm       f32 [S / 16, T]     (bit-cast: 8 uint32 words per 128-key tile, [0..3]=gt, [4..7]=eq)
//   tnz      f32 [tnz_stride, T] (1 bit per tile, tnz_stride = max(64, align64(NV / 32)))
//   meta     i32 [64, T]         (out: [0..2]=out_off[0..2], [3..5]=my_cnt[0..2], [6..8]=eq_rem[0..2])
// Index space: [T] (split across 24 TPCs). Params: none.
#include "m5_math_gaudi2.h"

void main(tensor ord_u16, tensor bm, tensor tnz, tensor meta)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int S = get_dim_size(ord_u16, 0);
    const int NV = S >> 7;
    const int K_SEL = 2048;

    for (int t = start[0]; t < end[0]; ++t) {
        int64 lo_v = (int64)0;
        const int nv4 = NV & ~3;

        // Phase A: 8 passes x 2-bit radix (4x tile-unrolled flat VPU loop, no prev_gt needed).
#pragma loop_unroll(1)
        for (int pass = 0; pass < 8; ++pass) {
            const int step = 1 << (14 - (pass << 1));
            const uint64 lo_u = as_uint64(lo_v);
            const ushort128 base16 = convert_uint128_to_ushort128((uint128){lo_u, lo_u}, SW_LINEAR);
            const ushort128 th1 = base16 + (unsigned short)(step);
            const ushort128 th2 = base16 + (unsigned short)(step * 2);
            const ushort128 th3 = base16 + (unsigned short)(step * 3);
            short128 c1 = (short128)0, c2 = (short128)0, c3 = (short128)0;

#pragma loop_unroll(1)
            for (int v = 0; v < nv4; v += 4) {
                int5 s0 = {(v + 0) << 7, t, 0, 0, 0};
                int5 s1 = {(v + 1) << 7, t, 0, 0, 0};
                int5 s2 = {(v + 2) << 7, t, 0, 0, 0};
                int5 s3 = {(v + 3) << 7, t, 0, 0, 0};
                const ushort128 x0 = v_u16_ld_tnsr_b(s0, ord_u16, SW_L0CS);
                const ushort128 x1 = v_u16_ld_tnsr_b(s1, ord_u16, SW_L0CS);
                const ushort128 x2 = v_u16_ld_tnsr_b(s2, ord_u16, SW_L0CS);
                const ushort128 x3 = v_u16_ld_tnsr_b(s3, ord_u16, SW_L0CS);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(x0, th1), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(x0, th2), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(x0, th3), 0);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(x1, th1), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(x1, th2), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(x1, th3), 0);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(x2, th1), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(x2, th2), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(x2, th3), 0);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(x3, th1), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(x3, th2), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(x3, th3), 0);
            }
#pragma loop_unroll(1)
            for (int v = nv4; v < NV; ++v) {
                int5 sc = {v << 7, t, 0, 0, 0};
                const ushort128 x = v_u16_ld_tnsr_b(sc, ord_u16, SW_L0CS);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(x, th1), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(x, th2), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(x, th3), 0);
            }
            const int64 n1 = g2m_sum128_i16(c1);
            const int64 n2 = g2m_sum128_i16(c2);
            const int64 n3 = g2m_sum128_i16(c3);
            int64 new_lo = lo_v;
            new_lo = v_i32_sel_geq_i32_b(n1, K_SEL, lo_v + step,     new_lo);
            new_lo = v_i32_sel_geq_i32_b(n2, K_SEL, lo_v + step * 2, new_lo);
            new_lo = v_i32_sel_geq_i32_b(n3, K_SEL, lo_v + step * 3, new_lo);
            lo_v = new_lo;
        }

        // Phase B: Pass 8 (bm + tnz + W=3 partition metadata). All Phase-B vectors are declared
        // strictly after Phase A so they are never live during the radix passes.
        {
            const uint64 lanes = read_lane_id_4b_b();
            const int64 ilanes = (int64)lanes;
            const uint64 l8 = lanes & 7u;
            const uint64 g1_bit = (lanes & 8u) << 2;
            const uint64 sh_m4_u = ((l8 & 3u) | g1_bit | 0x80u) * 0x01010101u;
            const uchar256 sh_m4 = *((const uchar256*)&sh_m4_u);
            const uint64 sh1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
            const uint64 sh2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
            const uchar256 sh1 = *((const uchar256*)&sh1_u);
            const uchar256 sh2 = *((const uchar256*)&sh2_u);
            const uint64 th_u = as_uint64(lo_v);
            const ushort128 thresh = convert_uint128_to_ushort128((uint128){th_u, th_u}, SW_LINEAR);

            // Exact division-free W=3 partition (0 <= NV <= 8192): 21846/65536 = 1/3 + 1/196608.
            const int base = (NV * 21846) >> 16;
            const int rem = NV - base * 3;

            uint64 tnz_acc = (uint64)0u, tnz_vec = (uint64)0u;
            int64 gt0 = (int64)0, gt1 = (int64)0, gt2 = (int64)0;
            int64 eq0 = (int64)0, eq1 = (int64)0, eq2 = (int64)0;

#pragma loop_unroll(1)
            for (int w = 0; w < 3; ++w) {
                const int v0 = w * base + ((w < rem) ? w : rem);
                const int v1 = v0 + base + ((w < rem) ? 1 : 0);
                short128 gt_c = (short128)0, eq_c = (short128)0;
#pragma loop_unroll(1)
                for (int v = v0; v < v1; ++v) {
                    int5 sc = {v << 7, t, 0, 0, 0};
                    const ushort128 x = v_u16_ld_tnsr_b(sc, ord_u16, SW_L0CS);
                    const bool128 gp = v_u16_cmp_grt_b(x, thresh);
                    const bool128 ep = v_u16_cmp_eq_b(x, thresh);
                    gt_c = v_i16_add_vb(gt_c, 1, 0, gt_c, gp, 0);
                    eq_c = v_i16_add_vb(eq_c, 1, 0, eq_c, ep, 0);
                    const uint64 gw = g2m_pack128_u32(gp, lanes);
                    const uint64 ew = g2m_pack128_u32(ep, lanes);
                    const uint64 bm8 = m5_pack_bm8_u32(gw, ew, ilanes, sh_m4);
                    int5 bc = {v << 3, t, 0, 0, 0};
                    v_f32_st_tnsr_partial(bc, bm, as_float64(bm8), 7, 0);
                    const uint64 any_w = gw | ew;
                    uint64 s_or = any_w | v_u32_shuffle_b(any_w, sh1, 0, any_w);
                    s_or = s_or | v_u32_shuffle_b(s_or, sh2, 0, s_or);
                    const uint64 s0 = v_u32_shuffle_b(s_or, (uchar256)0x80u, 0, s_or);
                    tnz_acc = v_u32_or_vb(tnz_acc, 1u << (v & 31), 0, tnz_acc, v_u32_cmp_neq_b(s0, 0u), 0);
                    if ((v & 31) == 31 || v + 1 == NV) {
                        const int tw = v >> 5;
                        const uint64 tb = v_u32_mov_dual_group_all_b(
                            v_u32_shuffle_b(tnz_acc, (uchar256)0x80u, 0, tnz_acc),
                            0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                        tnz_vec = v_u32_sel_eq_i32_b(ilanes, tw & 63, tb, tnz_vec);
                        tnz_acc = (uint64)0u;
                        if ((tw & 63) == 63 || v + 1 == NV) {
                            int5 tc = {tw & ~63, t, 0, 0, 0};
                            v_f32_st_tnsr(tc, tnz, as_float64(tnz_vec));
                            tnz_vec = (uint64)0u;
                        }
                    }
                }
                const int64 gt_w = g2m_sum128_i16(gt_c);
                const int64 eq_w = g2m_sum128_i16(eq_c);
                if (w == 0) { gt0 = gt_w; eq0 = eq_w; }
                else if (w == 1) { gt1 = gt_w; eq1 = eq_w; }
                else { gt2 = gt_w; eq2 = eq_w; }
            }

            // Prefix arithmetic (pure VPU, all int64).
            const int64 total_gt = gt0 + gt1 + gt2;
            const int64 need_eq = v_i32_max_b((int64)K_SEL - total_gt, (int64)0);
            const int64 te0 = v_i32_min_b(eq0, need_eq);
            const int64 rem1 = v_i32_max_b(need_eq - eq0, (int64)0);
            const int64 te1 = v_i32_min_b(eq1, rem1);
            const int64 rem2 = v_i32_max_b(rem1 - eq1, (int64)0);
            const int64 te2 = v_i32_min_b(eq2, rem2);
            const int64 cnt0 = gt0 + te0;
            const int64 cnt1 = gt1 + te1;
            const int64 cnt2 = gt2 + te2;
            const int64 off1 = cnt0;
            const int64 off2 = cnt0 + cnt1;
            int64 mv = (int64)0;
            mv = v_i32_sel_eq_i32_b(ilanes, 0, (int64)0, mv);
            mv = v_i32_sel_eq_i32_b(ilanes, 1, off1, mv);
            mv = v_i32_sel_eq_i32_b(ilanes, 2, off2, mv);
            mv = v_i32_sel_eq_i32_b(ilanes, 3, cnt0, mv);
            mv = v_i32_sel_eq_i32_b(ilanes, 4, cnt1, mv);
            mv = v_i32_sel_eq_i32_b(ilanes, 5, cnt2, mv);
            mv = v_i32_sel_eq_i32_b(ilanes, 6, te0, mv);
            mv = v_i32_sel_eq_i32_b(ilanes, 7, te1, mv);
            mv = v_i32_sel_eq_i32_b(ilanes, 8, te2, mv);
            int5 mc = {0, t, 0, 0, 0};
            v_i32_st_tnsr_partial(mc, meta, mv, 8, 0);
        }
    }
}
