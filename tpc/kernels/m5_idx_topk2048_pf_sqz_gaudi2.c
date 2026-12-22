// SPDX-License-Identifier: Apache-2.0
// Mistral 5 DSA Prefill 1-TPC-Per-Token Exact Pure-VPU ST_TNSR_SQZ Top-2048 Selector (S up to 1M+).
//   - Single 2-tensor kernel: (ord_u16, top_idx), 0 scalar params, 0 bitmaps, 0 tnz, 0 meta, 0 SLM.
//   - Stage 1: 4x-unrolled 8-pass 4-way radix over ushort128 keys with 272-vec (68 KiB) VLM cache.
//     For NV <= 272 (S <= 34,816), pass 0 loads HBM once into VLM and passes 1..7 + Stage 2 run 100% on-chip.
//     For NV > 272, the first 272 vectors stay cached in VLM and the tail streams 4x-unrolled from HBM.
//   - Stage 2: Parallel 4-DG prefix scan with zero-bubble income=0 shuffles + flat ST_TNSR_SQZ emission.
// Tensors (dim 0 fastest):
//   ord_u16   u16 [S, T]
//   top_idx   i32 [2048, T]
// Index space: [T].
#include "m5_math_gaudi2.h"

#define M5_PFTK_K        2048
#define M5_PFTK_VLM_VECS 272
#define M5_PFTK_ALL (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                     SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

__local__ ushort128 pftk_vlm[M5_PFTK_VLM_VECS];  // 68.0 KiB VLM

static inline uchar256 pftk_shuf(uint64 lane_ctl, uint64 grp_bit4) {
    const uint64 m = (lane_ctl | grp_bit4) * 0x01010101u;
    return *((const uchar256*)&m);
}

static inline int64 pftk_sum64_xor(int64 x, uchar256 sh4, uchar256 sh2, uchar256 sh1) {
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, M5_PFTK_ALL, 0);
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, M5_PFTK_ALL, 0);
    x = x + v_i32_mov_group_b(x, 0xffffffff, 63, 0);
    x = x + v_i32_shuffle_b(x, sh4, 0, 0);
    x = x + v_i32_shuffle_b(x, sh2, 0, 0);
    x = x + v_i32_shuffle_b(x, sh1, 0, 0);
    return x;
}

static inline int64 pftk_sum128_u16_xor(short128 c, uchar256 sh4, uchar256 sh2, uchar256 sh1) {
    const uint64 u = as_uint64(c);
    return pftk_sum64_xor((int64)(u & (uint64)0xFFFFu) + (int64)(u >> 16), sh4, sh2, sh1);
}

#define PFTK_ACC(xv) do { \
    c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b((xv), th1), 0); \
    c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b((xv), th2), 0); \
    c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b((xv), th3), 0); \
} while (0)

void main(tensor ord_u16, tensor top_idx)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int S = get_dim_size(ord_u16, 0);
    const int NV = S >> 7;
    const int nv_vlm = (NV < M5_PFTK_VLM_VECS) ? NV : M5_PFTK_VLM_VECS;
    const int nv_vlm4 = nv_vlm & ~3;
    const int nv_rem4 = nv_vlm + ((NV - nv_vlm) & ~3);

    // Reset all 4 hardware SQZ counters ONCE at kernel entry.
    reset_sqz_cntr(0, 0, 1, 0);
    reset_sqz_cntr(1, 0, 1, 0);
    reset_sqz_cntr(2, 0, 1, 0);
    reset_sqz_cntr(3, 0, 1, 0);

    int sqz_used = 0;

#pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        if (NV <= 16) {
            const int64 lanes_s = (int64)read_lane_id_4b_b();
            for (int j = 0; j < M5_PFTK_K; j += 64) {
                int5 oc = {j, t, 0, 0, 0};
                v_i32_st_tnsr(oc, top_idx, lanes_s + j);
            }
            continue;
        }

        const int cslot = sqz_used & 3;
        if (sqz_used >= 4) {
            if (cslot == 0)      reset_sqz_cntr(0, 0, 1, 0);
            else if (cslot == 1) reset_sqz_cntr(1, 0, 1, 0);
            else if (cslot == 2) reset_sqz_cntr(2, 0, 1, 0);
            else                 reset_sqz_cntr(3, 0, 1, 0);
        }
        ++sqz_used;

        int64 lo_v = (int64)0;
        int64 n_gt_v = (int64)0;

        // ---- Stage 1: 4x-unrolled 8-pass exact 4-way radix ----
        {
            const uint64 ul1 = read_lane_id_4b_b();
            const uint64 u8_1 = ul1 & 7u;
            const uint64 grp_1 = (ul1 & 8u) << 2;
            const uchar256 sh4 = pftk_shuf((u8_1 ^ 4u) | 0x80u, grp_1);
            const uchar256 sh2 = pftk_shuf((u8_1 ^ 2u) | 0x80u, grp_1);
            const uchar256 sh1 = pftk_shuf((u8_1 ^ 1u) | 0x80u, grp_1);

#pragma loop_unroll(1)
            for (int pass = 0; pass < 8; ++pass) {
                const int step = 1 << (14 - (pass << 1));
                const uint64 lo_u = as_uint64(lo_v);
                const ushort128 base16 = convert_uint128_to_ushort128((uint128){lo_u, lo_u}, SW_LINEAR);
                const ushort128 th1 = base16 + (unsigned short)(step);
                const ushort128 th2 = base16 + (unsigned short)(step * 2);
                const ushort128 th3 = base16 + (unsigned short)(step * 3);
                short128 c1 = (short128)0, c2 = (short128)0, c3 = (short128)0;

                if (pass == 0) {
#pragma loop_unroll(1)
                    for (int a = 0; a < nv_vlm4; a += 4) {
                        int5 s0 = {(a + 0) << 7, t, 0, 0, 0};
                        int5 s1 = {(a + 1) << 7, t, 0, 0, 0};
                        int5 s2 = {(a + 2) << 7, t, 0, 0, 0};
                        int5 s3 = {(a + 3) << 7, t, 0, 0, 0};
                        const ushort128 x0 = v_u16_ld_tnsr_b(s0, ord_u16, SW_L0CS);
                        const ushort128 x1 = v_u16_ld_tnsr_b(s1, ord_u16, SW_L0CS);
                        const ushort128 x2 = v_u16_ld_tnsr_b(s2, ord_u16, SW_L0CS);
                        const ushort128 x3 = v_u16_ld_tnsr_b(s3, ord_u16, SW_L0CS);
                        pftk_vlm[a + 0] = x0;
                        pftk_vlm[a + 1] = x1;
                        pftk_vlm[a + 2] = x2;
                        pftk_vlm[a + 3] = x3;
                        PFTK_ACC(x0);
                        PFTK_ACC(x1);
                        PFTK_ACC(x2);
                        PFTK_ACC(x3);
                    }
#pragma loop_unroll(1)
                    for (int a = nv_vlm4; a < nv_vlm; ++a) {
                        int5 sc = {a << 7, t, 0, 0, 0};
                        const ushort128 x = v_u16_ld_tnsr_b(sc, ord_u16, SW_L0CS);
                        pftk_vlm[a] = x;
                        PFTK_ACC(x);
                    }
                } else {
#pragma loop_unroll(1)
                    for (int a = 0; a < nv_vlm4; a += 4) {
                        const ushort128 x0 = pftk_vlm[a + 0];
                        const ushort128 x1 = pftk_vlm[a + 1];
                        const ushort128 x2 = pftk_vlm[a + 2];
                        const ushort128 x3 = pftk_vlm[a + 3];
                        PFTK_ACC(x0);
                        PFTK_ACC(x1);
                        PFTK_ACC(x2);
                        PFTK_ACC(x3);
                    }
#pragma loop_unroll(1)
                    for (int a = nv_vlm4; a < nv_vlm; ++a) {
                        const ushort128 x = pftk_vlm[a];
                        PFTK_ACC(x);
                    }
                }

                if (NV > M5_PFTK_VLM_VECS) {
#pragma loop_unroll(1)
                    for (int v = nv_vlm; v < nv_rem4; v += 4) {
                        int5 s0 = {(v + 0) << 7, t, 0, 0, 0};
                        int5 s1 = {(v + 1) << 7, t, 0, 0, 0};
                        int5 s2 = {(v + 2) << 7, t, 0, 0, 0};
                        int5 s3 = {(v + 3) << 7, t, 0, 0, 0};
                        const ushort128 x0 = v_u16_ld_tnsr_b(s0, ord_u16, SW_L0CS);
                        const ushort128 x1 = v_u16_ld_tnsr_b(s1, ord_u16, SW_L0CS);
                        const ushort128 x2 = v_u16_ld_tnsr_b(s2, ord_u16, SW_L0CS);
                        const ushort128 x3 = v_u16_ld_tnsr_b(s3, ord_u16, SW_L0CS);
                        PFTK_ACC(x0);
                        PFTK_ACC(x1);
                        PFTK_ACC(x2);
                        PFTK_ACC(x3);
                    }
#pragma loop_unroll(1)
                    for (int v = nv_rem4; v < NV; ++v) {
                        int5 sc = {v << 7, t, 0, 0, 0};
                        const ushort128 x = v_u16_ld_tnsr_b(sc, ord_u16, SW_L0CS);
                        PFTK_ACC(x);
                    }
                }

                int64 n1 = (int64)0, n2 = (int64)0, n3 = (int64)0;
#pragma loop_unroll(1)
                for (int k = 0; k < 3; ++k) {
                    const short128 ck = (k == 0) ? c1 : ((k == 1) ? c2 : c3);
                    const int64 nk = pftk_sum128_u16_xor(ck, sh4, sh2, sh1);
                    if (k == 0) n1 = nk;
                    else if (k == 1) n2 = nk;
                    else n3 = nk;
                }
                int64 new_lo = lo_v;
                int64 new_gt = n1;
                new_lo = v_i32_sel_geq_i32_b(n1, M5_PFTK_K, lo_v + step,     new_lo);
                new_gt = v_i32_sel_geq_i32_b(n1, M5_PFTK_K, n2,              new_gt);
                new_lo = v_i32_sel_geq_i32_b(n2, M5_PFTK_K, lo_v + step * 2, new_lo);
                new_gt = v_i32_sel_geq_i32_b(n2, M5_PFTK_K, n3,              new_gt);
                new_lo = v_i32_sel_geq_i32_b(n3, M5_PFTK_K, lo_v + step * 3, new_lo);
                new_gt = v_i32_sel_geq_i32_b(n3, M5_PFTK_K, n_gt_v,          new_gt);
                lo_v = new_lo;
                n_gt_v = new_gt;
            }
        }

        // ---- Stage 2: Parallel 4-DG prefix scan + ST_TNSR_SQZ ----
        {
            const int64 thr_i32 = lo_v;
            const int64 eq_lim = (int64)M5_PFTK_K - n_gt_v;
            int64 eq_seen = (int64)0;

            const uint64 ulanes = read_lane_id_4b_b();
            const int64 lanes = (int64)ulanes;
            const uint64 u8 = ulanes & 7u;
            const int64 l8 = (int64)u8;
            const int64 l_bit3 = lanes & 8;
            const uint64 grp_bit4 = (ulanes & 8u) << 2;

            const uchar256 sh_r1 = pftk_shuf(((u8 + 7u) & 7u) | 0x80u, grp_bit4);
            const uchar256 sh_r2 = pftk_shuf(((u8 + 6u) & 7u) | 0x80u, grp_bit4);
            const uchar256 sh_c4 = pftk_shuf((u8 ^ 4u) | 0x80u, grp_bit4);
            const uchar256 sh_g7 = pftk_shuf((uint64)0x87u, grp_bit4);
            const int5 oc0 = {0, t, 0, 0, 0};

#pragma loop_unroll(1)
            for (int v = 0; v < NV; ++v) {
                const int b0 = v << 7;
                ushort128 x;
                if (v < M5_PFTK_VLM_VECS) {
                    x = pftk_vlm[v];
                } else {
                    int5 sc = {b0, t, 0, 0, 0};
                    x = v_u16_ld_tnsr_b(sc, ord_u16, SW_L0CS);
                }

                const uint128 w = convert_ushort128_to_uint128(x, SW_LINEAR);
                const int64 x0 = (int64)w.v1;
                const int64 x1 = (int64)w.v2;
                const int64 gt0 = v_i32_sel_grt_i32_b(x0, thr_i32, 1, 0);
                const int64 gt1 = v_i32_sel_grt_i32_b(x1, thr_i32, 1, 0);
                const int64 eq0 = v_i32_sel_eq_i32_b(x0,  thr_i32, 1, 0);
                const int64 eq1 = v_i32_sel_eq_i32_b(x1,  thr_i32, 1, 0);

                // Intra-group 8-lane inclusive scan with income=0 shuffles (interleaved 0/1).
                int64 a0 = eq0, a1 = eq1;
                a0 = a0 + v_i32_sel_less_i32_b(l8, 1, 0, v_i32_shuffle_b(a0, sh_r1, 0, 0));
                a1 = a1 + v_i32_sel_less_i32_b(l8, 1, 0, v_i32_shuffle_b(a1, sh_r1, 0, 0));
                a0 = a0 + v_i32_sel_less_i32_b(l8, 2, 0, v_i32_shuffle_b(a0, sh_r2, 0, 0));
                a1 = a1 + v_i32_sel_less_i32_b(l8, 2, 0, v_i32_shuffle_b(a1, sh_r2, 0, 0));
                a0 = a0 + v_i32_sel_less_i32_b(l8, 4, 0, v_i32_shuffle_b(a0, sh_c4, 0, 0));
                a1 = a1 + v_i32_sel_less_i32_b(l8, 4, 0, v_i32_shuffle_b(a1, sh_c4, 0, 0));

                // Parallel 4-DG prefix scan (zero serialized ror16/rol32/bcast_lane63 chains).
                const int64 s0 = v_i32_shuffle_b(a0, sh_g7, 0, 0);
                const int64 s1 = v_i32_shuffle_b(a1, sh_g7, 0, 0);
                const int64 sw0 = v_i32_mov_group_b(s0, 0xffffffff, 63, 0);
                const int64 sw1 = v_i32_mov_group_b(s1, 0xffffffff, 63, 0);
                const int64 d0 = s0 + sw0;
                const int64 d1 = s1 + sw1;

                const int64 u0 = v_i32_mov_dual_group_all_b(d0, 0xffffffff, 0, 0, 0, 0, M5_PFTK_ALL, 0);
                const int64 u1 = v_i32_mov_dual_group_all_b(d1, 0xffffffff, 0, 0, 0, 0, M5_PFTK_ALL, 0);
                const int64 v0 = v_i32_mov_dual_group_all_b(d0, 0xffffffff, 1, 1, 1, 1, M5_PFTK_ALL, 0);
                const int64 v1 = v_i32_mov_dual_group_all_b(d1, 0xffffffff, 1, 1, 1, 1, M5_PFTK_ALL, 0);
                const int64 w0 = v_i32_mov_dual_group_all_b(d0, 0xffffffff, 2, 2, 2, 2, M5_PFTK_ALL, 0);
                const int64 w1 = v_i32_mov_dual_group_all_b(d1, 0xffffffff, 2, 2, 2, 2, M5_PFTK_ALL, 0);
                const int64 z0 = v_i32_mov_dual_group_all_b(d0, 0xffffffff, 3, 3, 3, 3, M5_PFTK_ALL, 0);
                const int64 z1 = v_i32_mov_dual_group_all_b(d1, 0xffffffff, 3, 3, 3, 3, M5_PFTK_ALL, 0);

                const int64 tot0 = (u0 + v0) + (w0 + z0);
                const int64 tot1 = (u1 + v1) + (w1 + z1);

                int64 ep0 = a0 + v_i32_sel_eq_i32_b(l_bit3, 0, 0, sw0);
                int64 ep1 = a1 + v_i32_sel_eq_i32_b(l_bit3, 0, 0, sw1);
                ep0 = ep0 + v_i32_sel_less_i32_b(lanes, 16, 0, u0);
                ep1 = ep1 + v_i32_sel_less_i32_b(lanes, 16, 0, u1);
                ep0 = ep0 + v_i32_sel_less_i32_b(lanes, 32, 0, v0);
                ep1 = ep1 + v_i32_sel_less_i32_b(lanes, 32, 0, v1);
                ep0 = ep0 + v_i32_sel_less_i32_b(lanes, 48, 0, w0);
                ep1 = ep1 + v_i32_sel_less_i32_b(lanes, 48, 0, w1);

                // For eq lanes ep >= 1, so r <= 0 automatically rejects without max(..., 0).
                const int64 r0 = eq_lim - eq_seen;
                const int64 es1 = eq_seen + tot0;
                const int64 r1 = eq_lim - es1;
                eq_seen = es1 + tot1;

                const int64 tk0 = gt0 | (eq0 & v_i32_sel_geq_i32_b(r0, ep0, 1, 0));
                const int64 tk1 = gt1 | (eq1 & v_i32_sel_geq_i32_b(r1, ep1, 1, 0));
                const bool256 pm0 = from_bool64(v_i32_cmp_neq_b(tk0, 0, 0, (bool64)0));
                const bool256 pm1 = from_bool64(v_i32_cmp_neq_b(tk1, 0, 0, (bool64)0));
                if (cslot == 0) {
                    v_i32_st_tnsr_sqz(oc0, top_idx, 0, lanes + b0,      0, pm0, 0);
                    v_i32_st_tnsr_sqz(oc0, top_idx, 0, lanes + b0 + 64, 0, pm1, 0);
                } else if (cslot == 1) {
                    v_i32_st_tnsr_sqz(oc0, top_idx, 1, lanes + b0,      0, pm0, 0);
                    v_i32_st_tnsr_sqz(oc0, top_idx, 1, lanes + b0 + 64, 0, pm1, 0);
                } else if (cslot == 2) {
                    v_i32_st_tnsr_sqz(oc0, top_idx, 2, lanes + b0,      0, pm0, 0);
                    v_i32_st_tnsr_sqz(oc0, top_idx, 2, lanes + b0 + 64, 0, pm1, 0);
                } else {
                    v_i32_st_tnsr_sqz(oc0, top_idx, 3, lanes + b0,      0, pm0, 0);
                    v_i32_st_tnsr_sqz(oc0, top_idx, 3, lanes + b0 + 64, 0, pm1, 0);
                }
            }
        }
    }
}
