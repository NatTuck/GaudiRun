// DSV4.1f CSA2 Indexer score computation (table-free, 24-TPC, 8-head packed butterfly + cand_blocks pruning + 64-wide stores).
//   scores[j, t] = sum_{h=0..31} relu(dot(iq[:, h, t], ik_cache[:, j])) * iw[h, t]
//
// Optimizations vs baseline:
//   1. 8-head packed butterfly reduction: packs 8 heads into 1 float64 (1 per 8-lane group) before XOR-shuffle
//      reduction + ReLU + iw-weighted MAC -> ~3x fewer VPU instructions per key and zero register spills.
//   2. cand_mode == 2 block pruning (L24/28/32/36): when cand_cnt[0, t] >= 0 (clen > 16,384, e.g. 128K),
//      scores ONLY the <= 2048 candidate blocks (<= 16,384 keys, 8x less work!) into compact scores[0..n_blk*8-1, t].
//   3. 64-key aligned full 256-byte vector stores (v_f32_st_tnsr) instead of 1-float partial stores.
//
// Tensors (TPC dim 0 fastest):
//   iq          bf16 [128, 32, T]
//   ik_cache    bf16 [128, max_cmp, n_slots]
//   iw          f32  [32, T]
//   pos_buf     i32  [1 or T]
//   cand_blocks i32  [2048, T]      (used only when cand_mode == 2 && cand_cnt[0, t] >= 0)
//   cand_cnt    i32  [64, T]        (< 0 => unpruned [0..clen); >= 0 => pruned n_blk blocks in cand_blocks)
//   scores      f32  [max_cmp, T]
// Index space: [24 * T]. Params: ratio (2 or 1), is_prefill (0 or 1), cand_mode (0/1/2).
#include "g2m_math_gaudi2.h"

__local__ bfloat128 iq_loc[32];
__local__ float64 iw_grp[4];

static inline float64 score_one_key(bfloat128 ik_j, uchar256 sh4, uchar256 sh2, uchar256 sh1) {
    const float128 zero128 = {0};
    const int swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                       SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    const int wr_dg01 = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1;
    const int wr_dg23 = SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    const int wr_up   = SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3;

    float64 acc = (float64)0.0f;
#pragma loop_unroll(1)
    for (int g = 0; g < 4; ++g) {
        const int hb = g << 3;
        const float128 p0 = v_bf16_mac_acc32_b(iq_loc[hb + 0], ik_j, zero128, 0);
        const float128 p1 = v_bf16_mac_acc32_b(iq_loc[hb + 1], ik_j, zero128, 0);
        const float128 p2 = v_bf16_mac_acc32_b(iq_loc[hb + 2], ik_j, zero128, 0);
        const float128 p3 = v_bf16_mac_acc32_b(iq_loc[hb + 3], ik_j, zero128, 0);
        const float128 p4 = v_bf16_mac_acc32_b(iq_loc[hb + 4], ik_j, zero128, 0);
        const float128 p5 = v_bf16_mac_acc32_b(iq_loc[hb + 5], ik_j, zero128, 0);
        const float128 p6 = v_bf16_mac_acc32_b(iq_loc[hb + 6], ik_j, zero128, 0);
        const float128 p7 = v_bf16_mac_acc32_b(iq_loc[hb + 7], ik_j, zero128, 0);

        const float64 s0 = p0.v1 + p0.v2;
        const float64 s1 = p1.v1 + p1.v2;
        const float64 s2 = p2.v1 + p2.v2;
        const float64 s3 = p3.v1 + p3.v2;
        const float64 s4 = p4.v1 + p4.v2;
        const float64 s5 = p5.v1 + p5.v2;
        const float64 s6 = p6.v1 + p6.v2;
        const float64 s7 = p7.v1 + p7.v2;

        // Pair-combine 4 dual-groups -> 2 dual-groups per head:
        // ab = [s0_dg0+s0_dg2, s0_dg1+s0_dg3, s1_dg0+s1_dg2, s1_dg1+s1_dg3]
        const float64 ab = v_f32_mov_dual_group_all_b(s1, 0xffffffff, 0, 0, 0, 1, wr_dg23, s0) +
                           v_f32_mov_dual_group_all_b(s0, 0xffffffff, 2, 3, 0, 0, wr_dg01, s1);
        const float64 cd = v_f32_mov_dual_group_all_b(s3, 0xffffffff, 0, 0, 0, 1, wr_dg23, s2) +
                           v_f32_mov_dual_group_all_b(s2, 0xffffffff, 2, 3, 0, 0, wr_dg01, s3);
        const float64 ef = v_f32_mov_dual_group_all_b(s5, 0xffffffff, 0, 0, 0, 1, wr_dg23, s4) +
                           v_f32_mov_dual_group_all_b(s4, 0xffffffff, 2, 3, 0, 0, wr_dg01, s5);
        const float64 gh = v_f32_mov_dual_group_all_b(s7, 0xffffffff, 0, 0, 0, 1, wr_dg23, s6) +
                           v_f32_mov_dual_group_all_b(s6, 0xffffffff, 2, 3, 0, 0, wr_dg01, s7);

        // Quad-combine 2 dual-groups -> 1 dual-group per head:
        // abcd = [h0, h1, h2, h3] (16 lanes each), efgh = [h4, h5, h6, h7] (16 lanes each)
        float64 a0 = v_f32_mov_dual_group_all_b(ab, 0xffffffff, 0, 2, 0, 0, wr_dg01, 0.0f);
        a0         = v_f32_mov_dual_group_all_b(cd, 0xffffffff, 0, 0, 0, 2, wr_dg23, a0);
        float64 a1 = v_f32_mov_dual_group_all_b(ab, 0xffffffff, 1, 3, 0, 0, wr_dg01, 0.0f);
        a1         = v_f32_mov_dual_group_all_b(cd, 0xffffffff, 0, 0, 1, 3, wr_dg23, a1);
        float64 abcd = a0 + a1;

        float64 e0 = v_f32_mov_dual_group_all_b(ef, 0xffffffff, 0, 2, 0, 0, wr_dg01, 0.0f);
        e0         = v_f32_mov_dual_group_all_b(gh, 0xffffffff, 0, 0, 0, 2, wr_dg23, e0);
        float64 e1 = v_f32_mov_dual_group_all_b(ef, 0xffffffff, 1, 3, 0, 0, wr_dg01, 0.0f);
        e1         = v_f32_mov_dual_group_all_b(gh, 0xffffffff, 0, 0, 1, 3, wr_dg23, e1);
        float64 efgh = e0 + e1;

        // Reduce 16->8 lanes per head (result identical in G0 & G1 of each DG), then pack 8 heads into 8 groups:
        // Groups 0..7 hold heads [h0, h4, h1, h5, h2, h6, h3, h7]
        abcd = abcd + v_f32_mov_group_b(abcd, 0xffffffff, swap_g, abcd);
        efgh = efgh + v_f32_mov_group_b(efgh, 0xffffffff, swap_g, efgh);
        float64 v8 = v_f32_mov_dual_group_all_b(efgh, 0xffffffff, 0, 1, 2, 3, wr_up, abcd);

        // Reduce each 8-lane group independently in parallel (3 XOR shuffles + 3 adds)
        v8 = v8 + v_f32_shuffle_b(v8, sh4, 0, v8);
        v8 = v8 + v_f32_shuffle_b(v8, sh2, 0, v8);
        v8 = v8 + v_f32_shuffle_b(v8, sh1, 0, v8);

        // ReLU + iw-weighted accumulation for all 8 heads simultaneously!
        acc = v_f32_mac_b(v_f32_max_b(v8, 0.0f), iw_grp[g], acc);
    }

    // Sum all 8 group accumulators (each constant across its 8 lanes) -> all 64 lanes hold final scalar score!
    acc = acc + v_f32_mov_group_b(acc, 0xffffffff, swap_g, acc);
    acc = acc + v_f32_mov_dual_group_all_b(acc, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    acc = acc + v_f32_mov_dual_group_all_b(acc, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    return acc;
}

void main(tensor iq, tensor ik_cache, tensor iw, tensor pos_buf,
          tensor cand_blocks, tensor cand_cnt, tensor scores,
          int ratio, int is_prefill, int cand_mode)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T = get_dim_size(iq, 2);

    const int multi = (!is_prefill) && (get_dim_size(pos_buf, 0) > 1);
    const int n_kv_slots = get_dim_size(ik_cache, 2);
    const int multi_kv = (!is_prefill) && (n_kv_slots > 1);
    const int k_per_slot = (multi_kv && T > n_kv_slots) ? (T / n_kv_slots) : 1;
    int5 pc = {0, 0, 0, 0, 0};
    const int pos0_raw = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
    const int start_pos = multi ? 0 : pos0_raw;
    const int end_pos = start_pos + T;
    const int cmp_len_base = (ratio == 2) ? (end_pos >> 1) : end_pos;
    if (!multi && cmp_len_base <= 0) return;
    const int is_gen_tree = (multi && g2m_pos_is_gen_tree(pos_buf)) ? 1 : 0;
    int gt_N = 0, gt_nr2 = 0, gt_pos0 = pos0_raw;
    if (is_gen_tree) {
        int5 c17 = {17, 0, 0, 0, 0}, c18 = {18, 0, 0, 0, 0};
        const int m17 = s_i32_ld_g((__global__ int*)gen_addr(c17, pos_buf));
        gt_N = m17 & 0xff;
        gt_nr2 = (m17 >> 8) & 0xff;
        gt_pos0 = s_i32_ld_g((__global__ int*)gen_addr(c18, pos_buf));
    }
    int is_tree = is_gen_tree;
    if (!is_tree && multi && !multi_kv && T == 6) {
        int5 p1c = {1, 0, 0, 0, 0}, p4c = {4, 0, 0, 0, 0};
        is_tree = (s_i32_ld_g((__global__ int*)gen_addr(p1c, pos_buf)) == pos0_raw + 1) &&
                  (s_i32_ld_g((__global__ int*)gen_addr(p4c, pos_buf)) == pos0_raw + 1);
    }

    // Precompute 8-lane intra-group XOR shuffle masks
    const uint64 lanes_u = read_lane_id_4b_b();
    const int64 lane_id = (int64)lanes_u;
    const int64 grp_id = lane_id >> 3;  // 0..7
    const uint64 l8 = lanes_u & 7;
    const uint64 g1_bit = (lanes_u & 8) << 2;
    const uint64 u4 = ((l8 ^ 4) | g1_bit | 0x80) * 0x01010101;
    const uint64 u2 = ((l8 ^ 2) | g1_bit | 0x80) * 0x01010101;
    const uint64 u1 = ((l8 ^ 1) | g1_bit | 0x80) * 0x01010101;
    const uchar256 sh4 = *((uchar256*)&u4);
    const uchar256 sh2 = *((uchar256*)&u2);
    const uchar256 sh1 = *((uchar256*)&u1);

    int cached_t = -1;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp / 24;
        const int p = pp - t * 24;

        int cmp_len = cmp_len_base;
        int skip_lo = 0, skip_hi = 0;
        int gt_vis = 0;
        if (multi) {
            if (is_gen_tree) {
                int5 vc = {37 + t, 0, 0, 0, 0};
                const int vis = s_i32_ld_g((__global__ int*)gen_addr(vc, pos_buf));
                gt_vis = (ratio == 2) ? ((vis >> 16) & 0xffff) : (vis & 0xffff);
                if (ratio == 2) {
                    int5 prc = {21 + t, 0, 0, 0, 0};
                    const int d_r2 = (s_i32_ld_g((__global__ int*)gen_addr(prc, pos_buf)) >> 24) & 0xff;
                    cmp_len = (gt_pos0 >> 1) + d_r2;
                } else {
                    cmp_len = gt_pos0 + t + 1;
                }
            } else if (is_tree && t >= 4) {
                if (ratio == 1) {
                    cmp_len = pos0_raw + t + 1;
                    skip_lo = pos0_raw + 1;
                    skip_hi = pos0_raw + 4;
                } else {
                    const int m = pos0_raw >> 1;
                    if ((pos0_raw & 1) == 0) {
                        cmp_len = m + 3;
                        skip_lo = m;
                        skip_hi = m + 2;
                    } else if (t == 4) {
                        cmp_len = m + 1;
                    } else {
                        cmp_len = m + 3;
                        skip_lo = m + 1;
                        skip_hi = m + 2;
                    }
                }
            } else {
                int5 ptc = {t, 0, 0, 0, 0};
                const int pt = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf)) + 1;
                cmp_len = (ratio == 2) ? (pt >> 1) : pt;
            }
        }
        if (cmp_len <= 0) continue;

        const int clen = is_prefill ? ((ratio == 2) ? ((start_pos + t + 1) >> 1) : (start_pos + t + 1)) : cmp_len;
        if (clen <= 0) continue;

        // Check if pruned candidate blocks apply (cmode == 2 && cand_cnt[0, t] >= 0)
        const int stream_seg = ((cand_mode & 0x40000000) != 0);
        const int cmode = cand_mode & 3;
        const int j_start = stream_seg ? 0 : (cand_mode >> 2);  // 0 for full scan, or 64-aligned tail start for hybrid MME+TPC tail scoring!
        const int k_seg = stream_seg ? (((cand_mode >> 16) & 0xff) << 16) : 0;
        const int seg_end = stream_seg ? ((clen - k_seg < 65536) ? clen : (k_seg + 65536)) : clen;
        int n_blk_pruned = -1;
        if (cmode == 2) {
            int5 cc = {0, t, 0, 0, 0};
            n_blk_pruned = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_cnt));
        }

        if (n_blk_pruned >= 0) {
            // Pruned path (L24/28/32/36 at >16K ctx): score ONLY n_blk_pruned * 8 <= 16,384 keys!
            const int nb_vec = (n_blk_pruned + 7) >> 3;  // groups of 8 blocks = 64 keys
            const int bv0 = (nb_vec * p) / 24;
            const int bv1 = (nb_vec * (p + 1)) / 24;
            if (bv0 >= bv1) continue;

            if (t != cached_t) {
                cached_t = t;
                for (int h = 0; h < 32; ++h) {
                    int5 qc = {0, h, t, 0, 0};
                    iq_loc[h] = v_bf16_ld_tnsr_b(qc, iq);
                }
                for (int g = 0; g < 4; ++g) {
                    const int hb = g << 3;
                    int5 wc = {0, t, 0, 0, 0};
                    wc[0] = hb + 0; const float w0 = s_f32_ld_g((__global__ float*)gen_addr(wc, iw));
                    wc[0] = hb + 4; const float w1 = s_f32_ld_g((__global__ float*)gen_addr(wc, iw));
                    wc[0] = hb + 1; const float w2 = s_f32_ld_g((__global__ float*)gen_addr(wc, iw));
                    wc[0] = hb + 5; const float w3 = s_f32_ld_g((__global__ float*)gen_addr(wc, iw));
                    wc[0] = hb + 2; const float w4 = s_f32_ld_g((__global__ float*)gen_addr(wc, iw));
                    wc[0] = hb + 6; const float w5 = s_f32_ld_g((__global__ float*)gen_addr(wc, iw));
                    wc[0] = hb + 3; const float w6 = s_f32_ld_g((__global__ float*)gen_addr(wc, iw));
                    wc[0] = hb + 7; const float w7 = s_f32_ld_g((__global__ float*)gen_addr(wc, iw));
                    float64 wg = (float64)w0;
                    wg = v_f32_sel_eq_i32_b(grp_id, 1, w1, wg);
                    wg = v_f32_sel_eq_i32_b(grp_id, 2, w2, wg);
                    wg = v_f32_sel_eq_i32_b(grp_id, 3, w3, wg);
                    wg = v_f32_sel_eq_i32_b(grp_id, 4, w4, wg);
                    wg = v_f32_sel_eq_i32_b(grp_id, 5, w5, wg);
                    wg = v_f32_sel_eq_i32_b(grp_id, 6, w6, wg);
                    wg = v_f32_sel_eq_i32_b(grp_id, 7, w7, wg);
                    iw_grp[g] = wg;
                }
            }

            const int kv_b = multi_kv ? (t / k_per_slot) : 0;
            for (int bv = bv0; bv < bv1; ++bv) {
                float64 out_v = (float64)(-1.0e30f);
                const int b_base = bv << 3;
                for (int bi_off = 0; bi_off < 8; ++bi_off) {
                    const int bi = b_base + bi_off;
                    if (bi >= n_blk_pruned) break;
                    int5 bc = {bi, t, 0, 0, 0};
                    const int blk_id = s_i32_ld_g((__global__ int*)gen_addr(bc, cand_blocks));
                    const int j_base = blk_id << 3;
                    const int fold_gt = (is_gen_tree && ratio == 1);
                    int clen_act_s = clen;
                    if (fold_gt) {
                        int5 ptc = {t, 0, 0, 0, 0};
                        clen_act_s = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf)) + 1;
                    }
                    const int j_lim = fold_gt ? clen_act_s : clen;
                    const int gt_base = (ratio == 2) ? (gt_pos0 >> 1) : gt_pos0;
                    const int gt_n = (ratio == 2) ? gt_nr2 : gt_N;
                    for (int r = 0; r < 8; ++r) {
                        const int j = j_base + r;
                        if (j >= j_lim) break;
                        int pj = j;
                        if (fold_gt) {
                            if (j >= gt_pos0) pj = gt_pos0 + g2m_gen_tree_nth_anc(gt_vis, j - gt_pos0);
                        } else if (is_gen_tree && j >= gt_base && j < gt_base + gt_n &&
                                   !((gt_vis >> (j - gt_base)) & 1)) {
                            continue;
                        }
                        int5 kc = {0, pj, kv_b, 0, 0};
                        const bfloat128 ik_j = v_bf16_ld_tnsr_b(kc, ik_cache, SW_L0CS);
                        const float64 sc_val = score_one_key(ik_j, sh4, sh2, sh1);
                        out_v = v_f32_sel_eq_i32_b(lane_id, (bi_off << 3) + r, sc_val, out_v);
                    }
                }
                int5 sc = {bv << 6, t, 0, 0, 0};
                v_f32_st_tnsr(sc, scores, out_v);
            }
            continue;
        }

        // Unpruned path: split [j_start, clen) (or 64K stream segment [k_seg, seg_end)) in 64-key aligned vectors across 24 TPCs!
        const int v_beg = stream_seg ? (k_seg >> 6) : (j_start >> 6);
        const int v_end = (seg_end + 63) >> 6;
        const int nvec = v_end - v_beg;
        if (nvec <= 0) continue;
        const int v0 = v_beg + (nvec * p) / 24;
        const int v1 = v_beg + (nvec * (p + 1)) / 24;
        if (v0 >= v1) continue;

        if (t != cached_t) {
            cached_t = t;
            for (int h = 0; h < 32; ++h) {
                int5 qc = {0, h, t, 0, 0};
                iq_loc[h] = v_bf16_ld_tnsr_b(qc, iq);
            }
            for (int g = 0; g < 4; ++g) {
                const int hb = g << 3;
                int5 wc = {0, t, 0, 0, 0};
                wc[0] = hb + 0; const float w0 = s_f32_ld_g((__global__ float*)gen_addr(wc, iw));
                wc[0] = hb + 4; const float w1 = s_f32_ld_g((__global__ float*)gen_addr(wc, iw));
                wc[0] = hb + 1; const float w2 = s_f32_ld_g((__global__ float*)gen_addr(wc, iw));
                wc[0] = hb + 5; const float w3 = s_f32_ld_g((__global__ float*)gen_addr(wc, iw));
                wc[0] = hb + 2; const float w4 = s_f32_ld_g((__global__ float*)gen_addr(wc, iw));
                wc[0] = hb + 6; const float w5 = s_f32_ld_g((__global__ float*)gen_addr(wc, iw));
                wc[0] = hb + 3; const float w6 = s_f32_ld_g((__global__ float*)gen_addr(wc, iw));
                wc[0] = hb + 7; const float w7 = s_f32_ld_g((__global__ float*)gen_addr(wc, iw));
                float64 wg = (float64)w0;
                wg = v_f32_sel_eq_i32_b(grp_id, 1, w1, wg);
                wg = v_f32_sel_eq_i32_b(grp_id, 2, w2, wg);
                wg = v_f32_sel_eq_i32_b(grp_id, 3, w3, wg);
                wg = v_f32_sel_eq_i32_b(grp_id, 4, w4, wg);
                wg = v_f32_sel_eq_i32_b(grp_id, 5, w5, wg);
                wg = v_f32_sel_eq_i32_b(grp_id, 6, w6, wg);
                wg = v_f32_sel_eq_i32_b(grp_id, 7, w7, wg);
                iw_grp[g] = wg;
            }
        }

        const int kv_b = multi_kv ? (t / k_per_slot) : 0;
        const int wrap_ik = (get_dim_size(ik_cache, 1) == 65536);
        const int wrap_sc = stream_seg || (get_dim_size(scores, 0) == 65536);
        for (int v = v0; v < v1; ++v) {
            const int j_base = v << 6;
            const int rem = seg_end - j_base;
            const int n_k = (rem < 64) ? rem : 64;
            float64 out_v = (float64)(-1.0e30f);
            const int gt_base = (ratio == 2) ? (gt_pos0 >> 1) : gt_pos0;
            const int gt_n = (ratio == 2) ? gt_nr2 : gt_N;
            for (int r = 0; r < n_k; ++r) {
                const int j_cur = j_base + r;
                if (is_gen_tree) {
                    if (j_cur >= gt_base && j_cur < gt_base + gt_n && !((gt_vis >> (j_cur - gt_base)) & 1)) continue;
                } else if (skip_hi > skip_lo && j_cur >= skip_lo && j_cur < skip_hi) {
                    continue;
                }
                const int j_ik = wrap_ik ? (j_cur & 65535) : j_cur;
                int5 kc = {0, j_ik, kv_b, 0, 0};
                const bfloat128 ik_j = v_bf16_ld_tnsr_b(kc, ik_cache, SW_L0CS);
                const float64 sc_val = score_one_key(ik_j, sh4, sh2, sh1);
                out_v = v_f32_sel_eq_i32_b(lane_id, r, sc_val, out_v);
            }
            int5 sc = {wrap_sc ? (j_base & 65535) : j_base, t, 0, 0, 0};
            v_f32_st_tnsr(sc, scores, out_v);
        }
    }
}
