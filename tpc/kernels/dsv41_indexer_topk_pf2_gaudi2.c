// DSV4.1f Prefill 1-Token-Per-Workitem Indexer Top-K Phase 2 (100% Vector-Gather Streaming seg>0 Emit!).
// 100% hardware-coherent handoff from pf1 (0 same-kernel st_tnsr -> ld_g, 0 scalar s_f32_ld_g, 0 VLM spills!).
// Early-returns in 10 cycles when !stream_mode || is_first_seg.
//
// Tensors (identical binding to pf0/pf1):
//   0: scores          f32 [isc_stride, T]   (read via 64-lane vector load for n_sw == -3/-1)
//   1: pos_buf         (unused)
//   2: cand_blocks     (unused)
//   3: cand_cnt        i32 [64, T]           ([21]=T_run f32, [22]=gt_tot, [23]=n_sw: -3 24-chunk mode6, -2 compact4k, -1 radix, >0 small S)
//   4: cand_bmax       f32 [bmax_stride, T]  (when n_sw == -3 & cnt_ci<=512: [ci*1024..+cnt-1]=local j_loc, [24576+ci]=chunk_cnt)
//   5: bm_buf          f32 [12288, T]        (n_sw==-3: p0[0..3071]/S_gt[3072..6143]/S_eq[6144..9215]/vnz[9216..9343]; n_sw==-2: [2048..10495])
//   6: meta_buf        i32 [64, T]           ([0..15]=R_gt, [16..31]=R_eq, [32..47]=S_gt/cnz/vnz/tnz, [48..63]=S_eq/cnz/vnz/tnz)
//   7: c_idxs          i32 [512, T]
//   8: stream_topk_val f32 [512, T]
//   9: stream_cand_val (unused)
// Index space: [T].
// Params: ratio, is_prefill, cand_mode, topk (512), cand_topk_blocks, phase (2).
#include "g2m_math_gaudi2.h"

__local__ float64 out_vlm_f[8];  // 2,048 B VLM
__local__ int64   out_vlm_i[8];  // 2,048 B VLM (total VLM = 4 KiB << 80 KiB -> 0 spills!)
__local__ unsigned int p0_slm[64]; // 256 B SLM (mode-6 n_sw==-3 >512 overflow chunk exact p0 fallback)

static inline int chunk24_sc_base(int ci) {
    const int t8 = (ci * 43) >> 7;  // exact floor(ci / 3) for ci in 0..23
    const int sb = ci - t8 * 3;
    return (t8 << 13) + ((sb == 0) ? 0 : ((sb == 1) ? 2816 : 5504));
}

static inline float64 bcast_lane64_f32(float64 v, float64 v_sw, int lane64) {
    const float64 src = ((lane64 & 8) != 0) ? v_sw : v;
    const uchar256 mask = (unsigned char)(0x80 | (lane64 & 7));
    const float64 sh = v_f32_shuffle_b(src, mask, 0, src);
    const int dg = (lane64 >> 4) & 3;
    if (dg == 0) return v_f32_mov_dual_group_all_b(sh, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    if (dg == 1) return v_f32_mov_dual_group_all_b(sh, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    if (dg == 2) return v_f32_mov_dual_group_all_b(sh, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
    return              v_f32_mov_dual_group_all_b(sh, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

static inline int64 bcast_lane64_i32(int64 v, int64 v_sw, int lane64) {
    return as_int64(bcast_lane64_f32(as_float64(v), as_float64(v_sw), lane64));
}

void main(tensor scores, tensor pos_buf, tensor cand_blocks, tensor cand_cnt, tensor cand_bmax,
          tensor bm_buf, tensor meta_buf, tensor c_idxs, tensor stream_topk_val, tensor stream_cand_val,
          int ratio, int is_prefill, int cand_mode, int topk, int cand_topk_blocks, int phase)
{
    (void)pos_buf; (void)cand_blocks;
    (void)stream_cand_val; (void)ratio; (void)is_prefill; (void)cand_topk_blocks; (void)phase;

    const int stream_mode = ((cand_mode & 0x200) != 0);
    const int rev_mode = ((cand_mode & 0x800) != 0);
    const int rev_first = ((cand_mode & 0x1000) != 0);
    const int seg_idx = stream_mode ? ((cand_mode >> 16) & 0xff) : 0;
    const int k_seg = seg_idx << 16;
    const int is_first_seg = rev_mode ? rev_first : (seg_idx == 0);
    if (!stream_mode || is_first_seg) return;

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int64 lane_id = (int64)read_lane_id_4b_b();
    const int swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                       SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;

    for (int t = start[0]; t < end[0]; ++t) {
        int5 cc = {23, t, 0, 0, 0};
        const int n_sw = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_cnt));
        if (n_sw == 0) continue;

        cc[0] = 22;
        const int gt_tot = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_cnt));
        int ties_k = (gt_tot < topk) ? (topk - gt_tot) : 0;

        int out_k = 0;
        float64 ov_f = (float64)(-1.0e30f);
        int64   ov_i = (int64)(-1);
        int5 mc = {0, t, 0, 0, 0};

        // Pass 0..1: emit smaller-index set FIRST (R then S if forward; S then R if reverse) -> 100% ascending order & tie-break!
        for (int pass = 0; pass < 2 && out_k < topk; ++pass) {
            const int do_s = rev_mode ? (pass == 0) : (pass == 1);
            if (!do_s) {
#pragma loop_unroll(1)
                for (int v = 0; v < 8 && out_k < topk; ++v) {
                    const int w0_i = v << 1;
                    mc[0] = w0_i;
                    const unsigned int gt_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    mc[0] = w0_i + 1;
                    const unsigned int gt_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    unsigned int eq_w0 = 0u, eq_w1 = 0u;
                    if (ties_k > 0) {
                        mc[0] = 16 + w0_i;
                        eq_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                        mc[0] = 16 + w0_i + 1;
                        eq_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    }
                    if (((gt_w0 | eq_w0) | (gt_w1 | eq_w1)) == 0u) continue;
                    int5 rc = {v << 6, t, 0, 0, 0};
                    const float64 rv = v_f32_ld_tnsr_b(rc, stream_topk_val, SW_L0CS);
                    const int64   ri = v_i32_ld_tnsr_b(rc, c_idxs, SW_L0CS);
                    if (gt_w0 == 0xffffffffu && gt_w1 == 0xffffffffu && (out_k & 63) == 0 && out_k + 64 <= topk) {
                        const int oi_v = out_k >> 6;
                        out_vlm_f[oi_v] = rv;
                        out_vlm_i[oi_v] = ri;
                        out_k += 64;
                        continue;
                    }
                    const float64 rv_sw = v_f32_mov_group_b(rv, 0xffffffff, swap_g, rv);
                    const int64   ri_sw = v_i32_mov_group_b(ri, 0xffffffff, swap_g, ri);
                    for (int hw = 0; hw < 2 && out_k < topk; ++hw) {
                        const unsigned int gt_w = (hw == 0) ? gt_w0 : gt_w1;
                        const unsigned int eq_w = (ties_k > 0) ? ((hw == 0) ? eq_w0 : eq_w1) : 0u;
                        unsigned int active = gt_w | eq_w;
                        if (active == 0u) continue;
                        const int l_off = hw << 5;
                        while (active != 0u && out_k < topk) {
                            const int bit = s_u32_find_first(active, SW_FIND_ONE | SW_LSB);
                            const unsigned int bm = 1u << bit;
                            active ^= bm;
                            if ((gt_w & bm) == 0u) {
                                if (ties_k <= 0) { active &= gt_w; continue; }
                                --ties_k;
                                if (ties_k == 0) active &= gt_w;
                            }
                            const int lane64 = l_off + bit;
                            const int sl = out_k & 63;
                            ov_f = v_f32_sel_eq_i32_b(lane_id, sl, bcast_lane64_f32(rv, rv_sw, lane64), ov_f);
                            ov_i = v_i32_sel_eq_i32_b(lane_id, sl, bcast_lane64_i32(ri, ri_sw, lane64), ov_i);
                            ++out_k;
                            if ((out_k & 63) == 0) {
                                const int oi_v = (out_k >> 6) - 1;
                                out_vlm_f[oi_v] = ov_f;
                                out_vlm_i[oi_v] = ov_i;
                                ov_f = (float64)(-1.0e30f);
                                ov_i = (int64)(-1);
                            }
                        }
                    }
                }
            } else if (n_sw == -3) {
                // Phase 1B.2 24-Chunk Zero-Imbalance Dual-SQZ bitmap-S emit (mode == 6):
                //   cnt_ci <= 512: direct squeezed scores[sc_base(ci)] + cand_bmax[ci*1024] (0 p0_slm!)
                //   cnt_ci >  512: 2 blocks (blk=0..1) + monotonic lazy p0_a/p0_b cursor from bm_buf[ci*128..+127]!
                mc[0] = 32;
                const unsigned int gt_cnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                unsigned int eq_cnz = 0u;
                if (ties_k > 0) {
                    mc[0] = 48;
                    eq_cnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                }
                unsigned int active_c = gt_cnz | eq_cnz;
                while (active_c != 0u && out_k < topk) {
                    const int ci = s_u32_find_first(active_c, SW_FIND_ONE | SW_LSB);
                    const unsigned int cbit = 1u << ci;
                    active_c ^= cbit;
                    const int c_has_gt = ((gt_cnz & cbit) != 0u);
                    const int c_has_eq = (ties_k > 0) && ((eq_cnz & cbit) != 0u);
                    if (!c_has_gt && !c_has_eq) continue;
                    int5 cc_c = {24576 + ci, t, 0, 0, 0};
                    const int cnt_ci = s_i32_ld_g((__global__ int*)gen_addr(cc_c, cand_bmax));
                    if (cnt_ci <= 0) continue;
                    const int sc_b = chunk24_sc_base(ci);
                    if (cnt_ci <= 512) {
                        unsigned int gt_vnz = 0u, eq_vnz = 0u;
                        if (c_has_gt) {
                            int5 vc = {9216 + (ci << 1), t, 0, 0, 0};
                            gt_vnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(vc, bm_buf));
                        }
                        if (c_has_eq && ties_k > 0) {
                            int5 vc = {9280 + (ci << 1), t, 0, 0, 0};
                            eq_vnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(vc, bm_buf));
                        }
                        unsigned int active_vecs = gt_vnz | eq_vnz;
                        const int id_b = ci << 10;  // ci * 1024
                        while (active_vecs != 0u && out_k < topk) {
                            const int v = s_u32_find_first(active_vecs, SW_FIND_ONE | SW_LSB);
                            const unsigned int vbit = 1u << v;
                            active_vecs ^= vbit;
                            const int has_gt = ((gt_vnz & vbit) != 0u);
                            const int has_eq = (ties_k > 0) && ((eq_vnz & vbit) != 0u);
                            if (!has_gt && !has_eq) continue;
                            const int w0_i = (ci << 7) + (v << 1);
                            unsigned int gt_w0 = 0u, gt_w1 = 0u;
                            if (has_gt) {
                                int5 gc = {3072 + w0_i, t, 0, 0, 0};
                                gt_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                                gc[0] = 3072 + w0_i + 1;
                                gt_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                            }
                            unsigned int eq_w0 = 0u, eq_w1 = 0u;
                            if (has_eq && ties_k > 0) {
                                int5 gc = {6144 + w0_i, t, 0, 0, 0};
                                eq_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                                gc[0] = 6144 + w0_i + 1;
                                eq_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                            }
                            if (((gt_w0 | eq_w0) | (gt_w1 | eq_w1)) == 0u) continue;
                            int5 sc_v = {sc_b + (v << 6), t, 0, 0, 0};
                            const float64 sv = v_f32_ld_tnsr_b(sc_v, scores, SW_L0CS);
                            int5 id_v = {id_b + (v << 6), t, 0, 0, 0};
                            const int64   si = as_int64(v_f32_ld_tnsr_b(id_v, cand_bmax, SW_L0CS)) + k_seg;
                            if (gt_w0 == 0xffffffffu && gt_w1 == 0xffffffffu && (out_k & 63) == 0 && out_k + 64 <= topk) {
                                const int oi_v = out_k >> 6;
                                out_vlm_f[oi_v] = sv;
                                out_vlm_i[oi_v] = si;
                                out_k += 64;
                                continue;
                            }
                            const float64 sv_sw = v_f32_mov_group_b(sv, 0xffffffff, swap_g, sv);
                            const int64   si_sw = v_i32_mov_group_b(si, 0xffffffff, swap_g, si);
                            for (int hw = 0; hw < 2 && out_k < topk; ++hw) {
                                const unsigned int gt_w = (hw == 0) ? gt_w0 : gt_w1;
                                const unsigned int eq_w = (ties_k > 0) ? ((hw == 0) ? eq_w0 : eq_w1) : 0u;
                                unsigned int active = gt_w | eq_w;
                                if (active == 0u) continue;
                                const int l_off = hw << 5;
                                while (active != 0u && out_k < topk) {
                                    const int bit = s_u32_find_first(active, SW_FIND_ONE | SW_LSB);
                                    const unsigned int bm = 1u << bit;
                                    active ^= bm;
                                    if ((gt_w & bm) == 0u) {
                                        if (ties_k <= 0) { active &= gt_w; continue; }
                                        --ties_k;
                                        if (ties_k == 0) { active &= gt_w; active_vecs &= gt_vnz; active_c &= gt_cnz; }
                                    }
                                    const int lane64 = l_off + bit;
                                    const int sl = out_k & 63;
                                    ov_f = v_f32_sel_eq_i32_b(lane_id, sl, bcast_lane64_f32(sv, sv_sw, lane64), ov_f);
                                    ov_i = v_i32_sel_eq_i32_b(lane_id, sl, bcast_lane64_i32(si, si_sw, lane64), ov_i);
                                    ++out_k;
                                    if ((out_k & 63) == 0) {
                                        const int oi_v = (out_k >> 6) - 1;
                                        out_vlm_f[oi_v] = ov_f;
                                        out_vlm_i[oi_v] = ov_i;
                                        ov_f = (float64)(-1.0e30f);
                                        ov_i = (int64)(-1);
                                    }
                                }
                            }
                        }
                    } else {
                        const int t8 = (ci * 43) >> 7;
                        const int sb = ci - t8 * 3;
                        const int n_k = (sb == 0) ? 22 : 21;
                        int loaded_half = -1;
                        unsigned int any_p0 = 0u;
                        int cur_k = 0, cur_h = 0, cur_l = 0, cur_pos = 0;
#pragma loop_unroll(1)
                        for (int blk = 0; blk < 2 && out_k < topk; ++blk) {
                            unsigned int gt_vnz = 0u, eq_vnz = 0u;
                            if (c_has_gt) {
                                int5 vc = {9216 + (ci << 1) + blk, t, 0, 0, 0};
                                gt_vnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(vc, bm_buf));
                            }
                            if (c_has_eq && ties_k > 0) {
                                int5 vc = {9280 + (ci << 1) + blk, t, 0, 0, 0};
                                eq_vnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(vc, bm_buf));
                            }
                            unsigned int active_vecs = gt_vnz | eq_vnz;
                            if (active_vecs == 0u) continue;
                            while (active_vecs != 0u && out_k < topk) {
                                const int b = s_u32_find_first(active_vecs, SW_FIND_ONE | SW_LSB);
                                const unsigned int vbit = 1u << b;
                                active_vecs ^= vbit;
                                const int has_gt = ((gt_vnz & vbit) != 0u);
                                const int has_eq = (ties_k > 0) && ((eq_vnz & vbit) != 0u);
                                if (!has_gt && !has_eq) continue;
                                const int v = (blk << 5) + b;
                                const int w0_i = (ci << 7) + (v << 1);
                                unsigned int gt_w0 = 0u, gt_w1 = 0u;
                                if (has_gt) {
                                    int5 gc = {3072 + w0_i, t, 0, 0, 0};
                                    gt_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                                    gc[0] = 3072 + w0_i + 1;
                                    gt_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                                }
                                unsigned int eq_w0 = 0u, eq_w1 = 0u;
                                if (has_eq && ties_k > 0) {
                                    int5 gc = {6144 + w0_i, t, 0, 0, 0};
                                    eq_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                                    gc[0] = 6144 + w0_i + 1;
                                    eq_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                                }
                                if (((gt_w0 | eq_w0) | (gt_w1 | eq_w1)) == 0u) continue;
                                int5 sc_v = {sc_b + (v << 6), t, 0, 0, 0};
                                const float64 sv = v_f32_ld_tnsr_b(sc_v, scores, SW_L0CS);
                                const float64 sv_sw = v_f32_mov_group_b(sv, 0xffffffff, swap_g, sv);
                                for (int hw = 0; hw < 2 && out_k < topk; ++hw) {
                                    const unsigned int gt_w = (hw == 0) ? gt_w0 : gt_w1;
                                    const unsigned int eq_w = (ties_k > 0) ? ((hw == 0) ? eq_w0 : eq_w1) : 0u;
                                    unsigned int active = gt_w | eq_w;
                                    if (active == 0u) continue;
                                    const int l_off = hw << 5;
                                    while (active != 0u && out_k < topk) {
                                        const int bit = s_u32_find_first(active, SW_FIND_ONE | SW_LSB);
                                        const unsigned int bm = 1u << bit;
                                        active ^= bm;
                                        if ((gt_w & bm) == 0u) {
                                            if (ties_k <= 0) { active &= gt_w; continue; }
                                            --ties_k;
                                            if (ties_k == 0) { active &= gt_w; active_vecs &= gt_vnz; active_c &= gt_cnz; }
                                        }
                                        const int lane64 = l_off + bit;
                                        const int target_pos = (v << 6) + lane64;
                                        int found_jloc = 0;
                                        int found = 0;
                                        while (!found && cur_k < n_k) {
                                            const int need_half = cur_k >> 4;
                                            if (need_half != loaded_half) {
                                                any_p0 = 0u;
                                                const int p0_base = (ci << 7) + (need_half << 6);
#pragma loop_unroll(1)
                                                for (int l = 0; l < 64; ++l) {
                                                    int5 pc0 = {p0_base + l, t, 0, 0, 0};
                                                    const unsigned int pw = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(pc0, bm_buf));
                                                    p0_slm[l] = pw;
                                                    any_p0 |= pw;
                                                }
                                                loaded_half = need_half;
                                                if (any_p0 == 0u) {
                                                    cur_k = (need_half + 1) << 4;
                                                    cur_h = 0;
                                                    cur_l = 0;
                                                    continue;
                                                }
                                            }
                                            const unsigned int bmask = 1u << ((cur_h << 4) + (cur_k & 15));
                                            if ((any_p0 & bmask) == 0u) {
                                                cur_l = 0;
                                                if (++cur_h == 2) { cur_h = 0; ++cur_k; }
                                                continue;
                                            }
                                            for (; cur_l < 64; ++cur_l) {
                                                if ((p0_slm[cur_l] & bmask) != 0u) {
                                                    if (cur_pos == target_pos) {
                                                        found_jloc = sc_b + (cur_k << 7) + (cur_h << 6) + cur_l;
                                                        ++cur_pos;
                                                        ++cur_l;
                                                        found = 1;
                                                        break;
                                                    }
                                                    ++cur_pos;
                                                }
                                            }
                                            if (!found) {
                                                cur_l = 0;
                                                if (++cur_h == 2) { cur_h = 0; ++cur_k; }
                                            }
                                        }
                                        const int sl = out_k & 63;
                                        ov_f = v_f32_sel_eq_i32_b(lane_id, sl, bcast_lane64_f32(sv, sv_sw, lane64), ov_f);
                                        ov_i = v_i32_sel_eq_i32_b(lane_id, sl, k_seg + found_jloc, ov_i);
                                        ++out_k;
                                        if ((out_k & 63) == 0) {
                                            const int oi_v = (out_k >> 6) - 1;
                                            out_vlm_f[oi_v] = ov_f;
                                            out_vlm_i[oi_v] = ov_i;
                                            ov_f = (float64)(-1.0e30f);
                                            ov_i = (int64)(-1);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (n_sw == -2) {
                // Phase 1B.1/1B.2 Compact-4K L2-hot bm_buf[2048..10495] S emit (512 < cnt_s <= 4096): 0 scores reads!
#pragma loop_unroll(1)
                for (int m = 0; m < 2 && out_k < topk; ++m) {
                    mc[0] = 32 + m;
                    const unsigned int gt_vnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    unsigned int eq_vnz = 0u;
                    if (ties_k > 0) {
                        mc[0] = 48 + m;
                        eq_vnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    }
                    unsigned int active_vecs = gt_vnz | eq_vnz;
                    if (active_vecs == 0u) continue;
                    const int v_m0 = m << 5;
                    while (active_vecs != 0u && out_k < topk) {
                        const int b = s_u32_find_first(active_vecs, SW_FIND_ONE | SW_LSB);
                        const unsigned int vbit = 1u << b;
                        active_vecs ^= vbit;
                        const int has_gt = ((gt_vnz & vbit) != 0u);
                        const int has_eq = (ties_k > 0) && ((eq_vnz & vbit) != 0u);
                        if (!has_gt && !has_eq) continue;
                        const int v = v_m0 + b;
                        const int w0_i = v << 1;
                        unsigned int gt_w0 = 0u, gt_w1 = 0u;
                        if (has_gt) {
                            int5 gc = {10240 + w0_i, t, 0, 0, 0};
                            gt_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                            gc[0] = 10240 + w0_i + 1;
                            gt_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                        }
                        unsigned int eq_w0 = 0u, eq_w1 = 0u;
                        if (has_eq && ties_k > 0) {
                            int5 gc = {10368 + w0_i, t, 0, 0, 0};
                            eq_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                            gc[0] = 10368 + w0_i + 1;
                            eq_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                        }
                        if (((gt_w0 | eq_w0) | (gt_w1 | eq_w1)) == 0u) continue;
                        int5 bmc = {2048 + (v << 6), t, 0, 0, 0};
                        const float64 sv = v_f32_ld_tnsr_b(bmc, bm_buf, SW_L0CS);
                        bmc[0] = 6144 + (v << 6);
                        const int64   si = as_int64(v_f32_ld_tnsr_b(bmc, bm_buf, SW_L0CS));
                        if (gt_w0 == 0xffffffffu && gt_w1 == 0xffffffffu && (out_k & 63) == 0 && out_k + 64 <= topk) {
                            const int oi_v = out_k >> 6;
                            out_vlm_f[oi_v] = sv;
                            out_vlm_i[oi_v] = si;
                            out_k += 64;
                            continue;
                        }
                        const float64 sv_sw = v_f32_mov_group_b(sv, 0xffffffff, swap_g, sv);
                        const int64   si_sw = v_i32_mov_group_b(si, 0xffffffff, swap_g, si);
                        for (int hw = 0; hw < 2 && out_k < topk; ++hw) {
                            const unsigned int gt_w = (hw == 0) ? gt_w0 : gt_w1;
                            const unsigned int eq_w = (ties_k > 0) ? ((hw == 0) ? eq_w0 : eq_w1) : 0u;
                            unsigned int active = gt_w | eq_w;
                            if (active == 0u) continue;
                            const int l_off = hw << 5;
                            while (active != 0u && out_k < topk) {
                                const int bit = s_u32_find_first(active, SW_FIND_ONE | SW_LSB);
                                const unsigned int bm = 1u << bit;
                                active ^= bm;
                                if ((gt_w & bm) == 0u) {
                                    if (ties_k <= 0) { active &= gt_w; continue; }
                                    --ties_k;
                                    if (ties_k == 0) { active &= gt_w; active_vecs &= gt_vnz; }
                                }
                                const int lane64 = l_off + bit;
                                const int sl = out_k & 63;
                                ov_f = v_f32_sel_eq_i32_b(lane_id, sl, bcast_lane64_f32(sv, sv_sw, lane64), ov_f);
                                ov_i = v_i32_sel_eq_i32_b(lane_id, sl, bcast_lane64_i32(si, si_sw, lane64), ov_i);
                                ++out_k;
                                if ((out_k & 63) == 0) {
                                    const int oi_v = (out_k >> 6) - 1;
                                    out_vlm_f[oi_v] = ov_f;
                                    out_vlm_i[oi_v] = ov_i;
                                    ov_f = (float64)(-1.0e30f);
                                    ov_i = (int64)(-1);
                                }
                            }
                        }
                    }
                }
            } else if (n_sw < 0) {
                // Phase 1B.1 VPU Radix exact bitmap-S emit (cnt_s > 4096): 64-lane vector load of active scores vectors!
#pragma loop_unroll(1)
                for (int g = 0; g < 16 && out_k < topk; ++g) {
                    mc[0] = 32 + g;
                    const unsigned int gt_tnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    unsigned int eq_tnz = 0u;
                    if (ties_k > 0) {
                        mc[0] = 48 + g;
                        eq_tnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    }
                    unsigned int active_tiles = gt_tnz | eq_tnz;
                    if (active_tiles == 0u) continue;
                    const int ti_g0 = g << 5;
                    while (active_tiles != 0u && out_k < topk) {
                        const int b = s_u32_find_first(active_tiles, SW_FIND_ONE | SW_LSB);
                        const unsigned int tbit = 1u << b;
                        active_tiles ^= tbit;
                        const int has_gt = ((gt_tnz & tbit) != 0u);
                        const int has_eq = (ties_k > 0) && ((eq_tnz & tbit) != 0u);
                        if (!has_gt && !has_eq) continue;
                        const int ti = ti_g0 + b;
                        const int off_g = ti << 2;
                        const int t_base = ti << 7;
#pragma loop_unroll(1)
                        for (int vh = 0; vh < 2 && out_k < topk; ++vh) {
                            const int off_h = off_g + (vh << 1);
                            unsigned int gt_w0 = 0u, gt_w1 = 0u;
                            if (has_gt) {
                                int5 gc = {off_h, t, 0, 0, 0};
                                gt_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                                gc[0] = off_h + 1;
                                gt_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                            }
                            unsigned int eq_w0 = 0u, eq_w1 = 0u;
                            if (has_eq && ties_k > 0) {
                                int5 gc = {2048 + off_h, t, 0, 0, 0};
                                eq_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                                gc[0] = 2048 + off_h + 1;
                                eq_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                            }
                            if (((gt_w0 | eq_w0) | (gt_w1 | eq_w1)) == 0u) continue;
                            const int j_base = t_base + (vh << 6);
                            int5 sc_v = {j_base, t, 0, 0, 0};
                            const float64 raw = v_f32_ld_tnsr_b(sc_v, scores, SW_L0CS);
                            if (gt_w0 == 0xffffffffu && gt_w1 == 0xffffffffu && (out_k & 63) == 0 && out_k + 64 <= topk) {
                                const int oi_v = out_k >> 6;
                                out_vlm_f[oi_v] = raw;
                                out_vlm_i[oi_v] = lane_id + (k_seg + j_base);
                                out_k += 64;
                                continue;
                            }
                            const float64 raw_sw = v_f32_mov_group_b(raw, 0xffffffff, swap_g, raw);
                            for (int hw = 0; hw < 2 && out_k < topk; ++hw) {
                                const unsigned int gt_w = (hw == 0) ? gt_w0 : gt_w1;
                                const unsigned int eq_w = (ties_k > 0) ? ((hw == 0) ? eq_w0 : eq_w1) : 0u;
                                unsigned int active = gt_w | eq_w;
                                if (active == 0u) continue;
                                const int l_off = hw << 5;
                                while (active != 0u && out_k < topk) {
                                    const int bit = s_u32_find_first(active, SW_FIND_ONE | SW_LSB);
                                    const unsigned int bm = 1u << bit;
                                    active ^= bm;
                                    if ((gt_w & bm) == 0u) {
                                        if (ties_k <= 0) { active &= gt_w; continue; }
                                        --ties_k;
                                        if (ties_k == 0) { active &= gt_w; active_tiles &= gt_tnz; }
                                    }
                                    const int lane64 = l_off + bit;
                                    const int sl = out_k & 63;
                                    ov_f = v_f32_sel_eq_i32_b(lane_id, sl, bcast_lane64_f32(raw, raw_sw, lane64), ov_f);
                                    ov_i = v_i32_sel_eq_i32_b(lane_id, sl, k_seg + j_base + lane64, ov_i);
                                    ++out_k;
                                    if ((out_k & 63) == 0) {
                                        const int oi_v = (out_k >> 6) - 1;
                                        out_vlm_f[oi_v] = ov_f;
                                        out_vlm_i[oi_v] = ov_i;
                                        ov_f = (float64)(-1.0e30f);
                                        ov_i = (int64)(-1);
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                // n_sw > 0 (cnt_s <= 512): L2-hot bm_buf[0..511 / 512..1023] vectorized S emit!
                const int n_sv = n_sw >> 1;
#pragma loop_unroll(1)
                for (int v = 0; v < n_sv && out_k < topk; ++v) {
                    const int w0_i = v << 1;
                    mc[0] = 32 + w0_i;
                    const unsigned int gt_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    mc[0] = 32 + w0_i + 1;
                    const unsigned int gt_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    unsigned int eq_w0 = 0u, eq_w1 = 0u;
                    if (ties_k > 0) {
                        mc[0] = 48 + w0_i;
                        eq_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                        mc[0] = 48 + w0_i + 1;
                        eq_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    }
                    if (((gt_w0 | eq_w0) | (gt_w1 | eq_w1)) == 0u) continue;
                    int5 sc = {v << 6, t, 0, 0, 0};
                    const float64 sv = v_f32_ld_tnsr_b(sc, bm_buf, SW_L0CS);
                    sc[0] = 512 + (v << 6);
                    const int64   si = as_int64(v_f32_ld_tnsr_b(sc, bm_buf, SW_L0CS));
                    if (gt_w0 == 0xffffffffu && gt_w1 == 0xffffffffu && (out_k & 63) == 0 && out_k + 64 <= topk) {
                        const int oi_v = out_k >> 6;
                        out_vlm_f[oi_v] = sv;
                        out_vlm_i[oi_v] = si;
                        out_k += 64;
                        continue;
                    }
                    const float64 sv_sw = v_f32_mov_group_b(sv, 0xffffffff, swap_g, sv);
                    const int64   si_sw = v_i32_mov_group_b(si, 0xffffffff, swap_g, si);
                    for (int hw = 0; hw < 2 && out_k < topk; ++hw) {
                        const unsigned int gt_w = (hw == 0) ? gt_w0 : gt_w1;
                        const unsigned int eq_w = (ties_k > 0) ? ((hw == 0) ? eq_w0 : eq_w1) : 0u;
                        unsigned int active = gt_w | eq_w;
                        if (active == 0u) continue;
                        const int l_off = hw << 5;
                        while (active != 0u && out_k < topk) {
                            const int bit = s_u32_find_first(active, SW_FIND_ONE | SW_LSB);
                            const unsigned int bm = 1u << bit;
                            active ^= bm;
                            if ((gt_w & bm) == 0u) {
                                if (ties_k <= 0) { active &= gt_w; continue; }
                                --ties_k;
                                if (ties_k == 0) active &= gt_w;
                            }
                            const int lane64 = l_off + bit;
                            const int sl = out_k & 63;
                            ov_f = v_f32_sel_eq_i32_b(lane_id, sl, bcast_lane64_f32(sv, sv_sw, lane64), ov_f);
                            ov_i = v_i32_sel_eq_i32_b(lane_id, sl, bcast_lane64_i32(si, si_sw, lane64), ov_i);
                            ++out_k;
                            if ((out_k & 63) == 0) {
                                const int oi_v = (out_k >> 6) - 1;
                                out_vlm_f[oi_v] = ov_f;
                                out_vlm_i[oi_v] = ov_i;
                                ov_f = (float64)(-1.0e30f);
                                ov_i = (int64)(-1);
                            }
                        }
                    }
                }
            }
        }

        const int valid_out = out_k;
        if ((out_k & 63) != 0) {
            const int oi_v = out_k >> 6;
            out_vlm_f[oi_v] = ov_f;
            out_vlm_i[oi_v] = ov_i;
            out_k = (out_k + 63) & ~63;
        }
        const int n_out_v = out_k >> 6;
        for (int oi_v = 0; oi_v < n_out_v; ++oi_v) {
            int5 oc = {oi_v << 6, t, 0, 0, 0};
            v_f32_st_tnsr(oc, stream_topk_val, out_vlm_f[oi_v]);
            v_i32_st_tnsr(oc, c_idxs, out_vlm_i[oi_v]);
        }
        for (int j_base = out_k; j_base < topk; j_base += 64) {
            int5 oc = {j_base, t, 0, 0, 0};
            v_f32_st_tnsr(oc, stream_topk_val, (float64)(-1.0e30f));
            v_i32_st_tnsr(oc, c_idxs, (int64)(-1));
        }
        if (valid_out < topk) {
            cc[0] = 21;
            v_f32_st_tnsr_partial(cc, cand_cnt, (float64)(-1.0e30f), 0, 0);
        }
    }
}
