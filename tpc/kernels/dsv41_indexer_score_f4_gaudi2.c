// DSV4.1f Physical Compact MXFP4 (68 B/row) CSA2 Indexer Score (table-free, 24-TPC, 0 VLM spills!).
// Reads physical idx_k u8[256, max_cmp/4, n_slots] (4 keys per 256B vector) + idx_sc u8[16, max_cmp/4, n_slots]
// directly with 3.76x lower HBM bandwidth than BF16 idx_k, matching dsv41_indexer_score_gaudi2.c bit-for-bit!
//
// Phase 4B W1.4 (#1): Same-slot K-token shared HBM read & MXFP4->BF16 unpack (K in {2,3,6}, 0 ABI changes):
//   - Keeps grid = {24 * T, 1, 1, 1, 1}. Groups K_grp same-slot tokens across P_grp = 24 * K_grp partitions,
//     reading & unpacking each 4-key MXFP4 quad ONCE and scoring all <=6 active tokens in that slot from VLM!
//   - Compile-time constant unsigned division table (0 udiv_4step / 0 udiv.u32).
//   - Explicit scalar float64 out0..out5 + pairwise head reduction -> <= (4, 72) VLM baseline (0 compiler spills!).
//   - All 7 guards preserved: mixed-pruning fallback, pos_flat<0/clen<=0 compaction, v < v_end_act[m] canary guard,
//     is_tree / t0_sf!=0 fallback, stream_seg, wrap_sc, and pg_b < 0 -> -1.0e30f fail-closed.
//
// Tensors (TPC dim 0 fastest):
//   iq          bf16 [128, 32, T]
//   ik_cache    u8   [256, max_cmp/4, n_slots]  (4 packed 64B E2M1 keys per row)
//   ik_sc       u8   [16,  max_cmp/4, n_slots]  (4x4 UE8M0 group-32 scale bytes per row)
//   iw          f32  [32, T]
//   pos_buf     i32  [1 or T]
//   cand_blocks i32  [2048, T]      (used only when cand_mode == 2 && cand_cnt[0, t] >= 0)
//   cand_cnt    i32  [64, T]        (< 0 => unpruned [0..clen); >= 0 => pruned n_blk blocks in cand_blocks)
//   scores      f32  [max_cmp, T]
//   idx_pt      i32  [129, N_phys]  page table; dims {1,1} => legacy unpaged (never dereferenced).
//               Paged: ik_cache u8 [256, 2048, P] / ik_sc u8 [16, 2048, P], strides[2] = 557056 (544 KiB frame,
//               sc at +524288); quad q of slot s lives in frame idx_pt[q >> 11, s] at row q & 2047; < 0 => fail-closed.
// Index space: [24 * T]. Params: ratio (2 or 1), is_prefill (0 or 1), cand_mode (0/1/2), slot_fold (KV-ABI v2).
// Unmapped (< 0) pages keep -1e30 scores (fail-closed). Dense path: 1 page lookup per 64-key vector (outside r loop).
#include "g2m_math_gaudi2.h"
#include "dsv41_compact_kv_unpack_gaudi2.h"

__local__ bfloat128 iq_loc[192];  // 6 tokens x 32 heads x 256 B = 48 KiB
__local__ float64 iw_grp[24];     // 6 tokens x 4 groups x 256 B =  6 KiB (total 54 KiB <= 80 KiB VLM)

static inline int div_by_24k(int x, int k) {
    const unsigned int u = (unsigned int)x;
    if (k == 6) return (int)(u / 144u);
    if (k == 3) return (int)(u / 72u);
    if (k == 2) return (int)(u / 48u);
    if (k == 4) return (int)(u / 96u);
    if (k == 5) return (int)(u / 120u);
    return (int)(u / 24u);
}

static inline int div_by_k(int x, int k) {
    const unsigned int u = (unsigned int)x;
    if (k == 6) return (int)(u / 6u);
    if (k == 3) return (int)(u / 3u);
    if (k == 2) return (int)(u / 2u);
    if (k == 4) return (int)(u >> 2);
    if (k == 5) return (int)(u / 5u);
    return x;
}

static inline float64 reduce_8heads_to_v8(bfloat128 ik_j, int hb) {
    const float64 z0 = (float64)0.0f;
    const int swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                       SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    const int wr_dg01 = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1;
    const int wr_dg23 = SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    const int wr_up   = SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3;

    // Pairwise mul.bf16 acc_fp32 (0 zero-init movs, keeps peak VRF <= 9 so v8_0..v8_3 stay in VRF with 0 spills!).
    const float128 p0 = v_bf16_mul_acc32_b(iq_loc[hb + 0], ik_j, 0);
    const float128 p1 = v_bf16_mul_acc32_b(iq_loc[hb + 1], ik_j, 0);
    const float64 s0 = p0.v1 + p0.v2;
    const float64 s1 = p1.v1 + p1.v2;
    const float64 ab = v_f32_mov_dual_group_all_b(s1, 0xffffffff, 0, 0, 0, 1, wr_dg23, s0) +
                       v_f32_mov_dual_group_all_b(s0, 0xffffffff, 2, 3, 0, 0, wr_dg01, s1);

    const float128 p2 = v_bf16_mul_acc32_b(iq_loc[hb + 2], ik_j, 0);
    const float128 p3 = v_bf16_mul_acc32_b(iq_loc[hb + 3], ik_j, 0);
    const float64 s2 = p2.v1 + p2.v2;
    const float64 s3 = p3.v1 + p3.v2;
    const float64 cd = v_f32_mov_dual_group_all_b(s3, 0xffffffff, 0, 0, 0, 1, wr_dg23, s2) +
                       v_f32_mov_dual_group_all_b(s2, 0xffffffff, 2, 3, 0, 0, wr_dg01, s3);

    float64 a0 = v_f32_mov_dual_group_all_b(ab, 0xffffffff, 0, 2, 0, 0, wr_dg01, z0);
    a0         = v_f32_mov_dual_group_all_b(cd, 0xffffffff, 0, 0, 0, 2, wr_dg23, a0);
    float64 a1 = v_f32_mov_dual_group_all_b(ab, 0xffffffff, 1, 3, 0, 0, wr_dg01, z0);
    a1         = v_f32_mov_dual_group_all_b(cd, 0xffffffff, 0, 0, 1, 3, wr_dg23, a1);
    float64 abcd = a0 + a1;

    const float128 p4 = v_bf16_mul_acc32_b(iq_loc[hb + 4], ik_j, 0);
    const float128 p5 = v_bf16_mul_acc32_b(iq_loc[hb + 5], ik_j, 0);
    const float64 s4 = p4.v1 + p4.v2;
    const float64 s5 = p5.v1 + p5.v2;
    const float64 ef = v_f32_mov_dual_group_all_b(s5, 0xffffffff, 0, 0, 0, 1, wr_dg23, s4) +
                       v_f32_mov_dual_group_all_b(s4, 0xffffffff, 2, 3, 0, 0, wr_dg01, s5);

    const float128 p6 = v_bf16_mul_acc32_b(iq_loc[hb + 6], ik_j, 0);
    const float128 p7 = v_bf16_mul_acc32_b(iq_loc[hb + 7], ik_j, 0);
    const float64 s6 = p6.v1 + p6.v2;
    const float64 s7 = p7.v1 + p7.v2;
    const float64 gh = v_f32_mov_dual_group_all_b(s7, 0xffffffff, 0, 0, 0, 1, wr_dg23, s6) +
                       v_f32_mov_dual_group_all_b(s6, 0xffffffff, 2, 3, 0, 0, wr_dg01, s7);

    float64 e0 = v_f32_mov_dual_group_all_b(ef, 0xffffffff, 0, 2, 0, 0, wr_dg01, z0);
    e0         = v_f32_mov_dual_group_all_b(gh, 0xffffffff, 0, 0, 0, 2, wr_dg23, e0);
    float64 e1 = v_f32_mov_dual_group_all_b(ef, 0xffffffff, 1, 3, 0, 0, wr_dg01, z0);
    e1         = v_f32_mov_dual_group_all_b(gh, 0xffffffff, 0, 0, 1, 3, wr_dg23, e1);
    float64 efgh = e0 + e1;

    const float64 abcd_sw = v_f32_mov_group_b(abcd, 0xffffffff, swap_g, z0);
    const float64 efgh_sw = v_f32_mov_group_b(efgh, 0xffffffff, swap_g, z0);
    abcd = abcd + abcd_sw;
    efgh = efgh + efgh_sw;
    return v_f32_mov_dual_group_all_b(efgh, 0xffffffff, 0, 1, 2, 3, wr_up, abcd);
}

static inline float64 score_one_key_tok(bfloat128 ik_j, int iq_off, int iw_off, uint64 u4_mask) {
    const float64 z0 = (float64)0.0f;
    const int swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                       SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    const uchar256 sh4 = *((const uchar256*)&u4_mask);
    const uint64 u2_mask = u4_mask ^ 0x06060606u;
    const uchar256 sh2 = *((const uchar256*)&u2_mask);
    const uint64 u1_mask = u4_mask ^ 0x05050505u;
    const uchar256 sh1 = *((const uchar256*)&u1_mask);

    // Nested 2x2 #pragma loop_unroll(1): keeps reduce_8heads_to_v8 isolated (0 VLM spills!) AND interleaves (v8_0, v8_1)!
    float64 acc = z0;
#pragma loop_unroll(1)
    for (int g = 0; g < 4; g += 2) {
        float64 v8_0 = z0, v8_1 = z0;
#pragma loop_unroll(1)
        for (int s = 0; s < 2; ++s) {
            const float64 v8 = reduce_8heads_to_v8(ik_j, iq_off + ((g + s) << 3));
            if (s == 0) v8_0 = v8;
            else        v8_1 = v8;
        }

        float64 t0, t1;
        t0 = v_f32_shuffle_b(v8_0, sh4, 0, z0);
        t1 = v_f32_shuffle_b(v8_1, sh4, 0, z0);
        v8_0 = v8_0 + t0;
        v8_1 = v8_1 + t1;

        t0 = v_f32_shuffle_b(v8_0, sh2, 0, z0);
        t1 = v_f32_shuffle_b(v8_1, sh2, 0, z0);
        v8_0 = v8_0 + t0;
        v8_1 = v8_1 + t1;

        t0 = v_f32_shuffle_b(v8_0, sh1, 0, z0);
        t1 = v_f32_shuffle_b(v8_1, sh1, 0, z0);
        v8_0 = v8_0 + t0;
        v8_1 = v8_1 + t1;

        v8_0 = v_f32_max_b(v8_0, 0.0f);
        v8_1 = v_f32_max_b(v8_1, 0.0f);

        acc = v_f32_mac_b(v8_0, iw_grp[iw_off + g], acc);
        acc = v_f32_mac_b(v8_1, iw_grp[iw_off + g + 1], acc);
    }

    acc = acc + v_f32_mov_group_b(acc, 0xffffffff, swap_g, z0);
    acc = acc + v_f32_mov_dual_group_all_b(acc, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), z0);
    acc = acc + v_f32_mov_dual_group_all_b(acc, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), z0);
    return acc;
}

static inline void load_iq_iw_slot(tensor iq, tensor iw, int t, int m, int64 lane_id) {
    const int iq_base = m << 5;
    const int iw_base = m << 2;
#pragma loop_unroll(1)
    for (int h = 0; h < 32; ++h) {
        int5 qc = {0, h, t, 0, 0};
        iq_loc[iq_base + h] = v_bf16_ld_tnsr_b(qc, iq);
    }
#pragma loop_unroll(1)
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
        float64 wg = (float64)w7;
        wg = v_f32_sel_less_i32_b(lane_id, 56, w6, wg);
        wg = v_f32_sel_less_i32_b(lane_id, 48, w5, wg);
        wg = v_f32_sel_less_i32_b(lane_id, 40, w4, wg);
        wg = v_f32_sel_less_i32_b(lane_id, 32, w3, wg);
        wg = v_f32_sel_less_i32_b(lane_id, 24, w2, wg);
        wg = v_f32_sel_less_i32_b(lane_id, 16, w1, wg);
        wg = v_f32_sel_less_i32_b(lane_id,  8, w0, wg);
        iw_grp[iw_base + g] = wg;
    }
}

void main(tensor iq, tensor ik_cache, tensor ik_sc, tensor iw, tensor pos_buf,
          tensor cand_blocks, tensor cand_cnt, tensor scores, tensor idx_pt,
          int ratio, int is_prefill, int cand_mode, int slot_fold)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T = get_dim_size(iq, 2);

    const int multi = (!is_prefill) && (get_dim_size(pos_buf, 0) > 1);
    const int use_pt = (get_dim_size(idx_pt, 0) > 1);
    // Paged: dim 2 of the cache tensors counts 544 KiB page frames; logical slots = idx_pt columns.
    const int n_kv_slots = use_pt ? get_dim_size(idx_pt, 1) : get_dim_size(ik_cache, 2);
    const int multi_kv = (slot_fold == 0) && (!is_prefill) && (n_kv_slots > 1);
    const int k_per_slot = multi_kv ? g2m_legacy_k_per_slot(T, n_kv_slots) : 1;
    const int tree_ok = (slot_fold == 0) ? !multi_kv : (((unsigned int)slot_fold & 0xffff00ffu) == 6u);
    int5 pc = {0, 0, 0, 0, 0};
    const int pos0_raw = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
    const int start_pos = multi ? 0 : pos0_raw;
    const int end_pos = start_pos + T;
    const int cmp_len_base = (ratio == 2) ? (end_pos >> 1) : end_pos;
    if (!multi && cmp_len_base <= 0) return;
    const int is_gen_tree = (multi && g2m_pos_is_gen_tree(pos_buf)) ? 1 : 0;
    const int is_mtree = (!is_gen_tree && multi && g2m_pos_is_multi_tree(pos_buf)) ? 1 : 0;
    int gt_N = 0, gt_nr2 = 0, gt_pos0 = pos0_raw;
    if (is_gen_tree) {
        int5 c17 = {17, 0, 0, 0, 0}, c18 = {18, 0, 0, 0, 0};
        const int m17 = s_i32_ld_g((__global__ int*)gen_addr(c17, pos_buf));
        gt_N = m17 & 0xff;
        gt_nr2 = (m17 >> 8) & 0xff;
        gt_pos0 = s_i32_ld_g((__global__ int*)gen_addr(c18, pos_buf));
    }
    int is_tree = is_gen_tree || is_mtree;
    if (!is_tree && multi && tree_ok && T == 6) {
        int5 p1c = {1, 0, 0, 0, 0}, p4c = {4, 0, 0, 0, 0};
        is_tree = (s_i32_ld_g((__global__ int*)gen_addr(p1c, pos_buf)) == pos0_raw + 1) &&
                  (s_i32_ld_g((__global__ int*)gen_addr(p4c, pos_buf)) == pos0_raw + 1);
    }

    // Determine same-slot group width K_grp in [1..6] (0 ABI change; falls back cleanly to K_grp=1 for
    // prefill, !multi, is_tree, anti-tree t0_sf != 0, K > 6, or non-divisible T).
    int K_grp = 1;
    if (multi && !is_tree) {
        if (slot_fold != 0) {
            const int k_sf = slot_fold & 0xff;
            const int t0_sf = (slot_fold >> 16) & 0xffff;
            if (t0_sf == 0 && k_sf >= 2 && k_sf <= 6 && (div_by_k(T, k_sf) * k_sf == T)) {
                K_grp = k_sf;
            }
        } else if (multi_kv) {
            if (k_per_slot >= 2 && k_per_slot <= 6 && (div_by_k(T, k_per_slot) * k_per_slot == T)) {
                K_grp = k_per_slot;
            }
        } else {
            // Single-slot decode (n_kv_slots == 1, e.g. C1 K=6 or B1_t12 T=12): all tokens share slot 0!
            if (T == 6 || T == 12) K_grp = 6;
        }
    }

    const uint64 lanes_u = read_lane_id_4b_b();
    const int64 lane_id = (int64)lanes_u;
    const uint64 l8 = lanes_u & 7;
    const uint64 g1_bit = (lanes_u & 8) << 2;
    // Keep only u4 (1 VRF) and uk0 (1 VRF) across inner loops; derive sh2/sh1/sh_k1 locally -> 0 compiler spills!
    const uint64 b4 = (l8 ^ 4) | g1_bit | 0x80u;
    uint64 u4 = b4 | (b4 << 8); u4 = u4 | (u4 << 16);

    const uint64 g4_u = lanes_u >> 4;
    const uint64 bk0 = g4_u | 0x80u;
    uint64 uk0 = bk0 | (bk0 << 8); uk0 = uk0 | (uk0 << 16);

    const int stream_seg = ((cand_mode & 0x40000000) != 0);
    const int cmode = cand_mode & 3;
    const int j_start = stream_seg ? 0 : (cand_mode >> 2);
    const int k_seg = stream_seg ? (((cand_mode >> 16) & 0xff) << 16) : 0;
    const int wrap_sc = stream_seg || (get_dim_size(scores, 0) == 65536);

    int cached_t = -1;
    int cached_grp = -1;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        // Fast path: same-slot K_grp-token shared MXFP4 read & unpack (unpruned dense vectors).
        if (K_grp > 1) {
            const int grp = div_by_24k(pp, K_grp);
            const int P_grp = 24 * K_grp;
            const int p_g = pp - grp * P_grp;
            const int t_base = grp * K_grp;
            const int v_beg = stream_seg ? (k_seg >> 6) : (j_start >> 6);

            int any_pruned = 0;
            int n_act = 0;
            int v_end_max = v_beg;
            int tok_act[6];
            int seg_end_act[6];
            int v_end_act[6];

            for (int ki = 0; ki < K_grp; ++ki) {
                const int tk = t_base + ki;
                int5 ptc = {tk, 0, 0, 0, 0};
                const int pt = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf)) + 1;
                const int clen_k = (ratio == 2) ? (pt >> 1) : pt;
                if (clen_k <= 0) continue;
                if (cmode == 2) {
                    int5 cc = {0, tk, 0, 0, 0};
                    if (s_i32_ld_g((__global__ int*)gen_addr(cc, cand_cnt)) >= 0) {
                        any_pruned = 1;
                        break;
                    }
                }
                const int seg_e = stream_seg ? ((clen_k - k_seg < 65536) ? clen_k : (k_seg + 65536)) : clen_k;
                const int ve = (seg_e + 63) >> 6;
                if (ve <= v_beg) continue;
                tok_act[n_act] = tk;
                seg_end_act[n_act] = seg_e;
                v_end_act[n_act] = ve;
                if (ve > v_end_max) v_end_max = ve;
                ++n_act;
            }

            if (!any_pruned) {
                if (n_act == 0) continue;
                const int nvec_max = v_end_max - v_beg;
                const int v0 = v_beg + div_by_24k(nvec_max * p_g, K_grp);
                const int v1 = v_beg + div_by_24k(nvec_max * (p_g + 1), K_grp);
                if (v0 >= v1) continue;

                if (grp != cached_grp) {
                    cached_grp = grp;
                    cached_t = -1;
#pragma loop_unroll(1)
                    for (int m = 0; m < n_act; ++m) {
                        load_iq_iw_slot(iq, iw, tok_act[m], m, lane_id);
                    }
                }

                const int kv_b = g2m_resolve_kv_b(tok_act[0], multi_kv, k_per_slot, slot_fold);
                for (int v = v0; v < v1; ++v) {
                    const int j_base = v << 6;
                    int n_k_act[6];
                    int n_k_max = 0;
                    for (int m = 0; m < n_act; ++m) {
                        if (v < v_end_act[m]) {
                            const int rem_m = seg_end_act[m] - j_base;
                            const int nk = (rem_m < 64) ? rem_m : 64;
                            n_k_act[m] = (nk > 0) ? nk : 0;
                            if (n_k_act[m] > n_k_max) n_k_max = n_k_act[m];
                        } else {
                            n_k_act[m] = 0;
                        }
                    }
                    int pg_b = kv_b, q_adj = 0;
                    if (use_pt) {
                        int5 ptc = {j_base >> 13, kv_b, 0, 0, 0};
                        pg_b = s_i32_ld_g((__global__ int*)gen_addr(ptc, idx_pt));
                        q_adj = -((j_base >> 2) & ~(G2M_KV_PAGE_QUADS - 1));
                        if (pg_b < 0) n_k_max = 0;
                    }

                    // Explicit scalar accumulators (NEVER float64 out_v[6]) -> 0 VLM spills!
                    float64 out0 = (float64)(-1.0e30f);
                    float64 out1 = (float64)(-1.0e30f);
                    float64 out2 = (float64)(-1.0e30f);
                    float64 out3 = (float64)(-1.0e30f);
                    float64 out4 = (float64)(-1.0e30f);
                    float64 out5 = (float64)(-1.0e30f);

                    for (int r = 0; r < n_k_max; r += 4) {
                        // Single HBM load + staged 2+2 BF16 unpack -> outputs k0..k3 with minimum peak VRF (0 spills!).
                        bfloat128 k0, k1, k2, k3;
                        {
                            int5 dc_ = {0, ((j_base + r) >> 2) + q_adj, pg_b, 0, 0};
                            const uchar256 pk4_ = v_u8_ld_tnsr_b(dc_, ik_cache, SW_L0CS);
                            const uchar256 sc_raw_ = v_u8_ld_tnsr_b(dc_, ik_sc, SW_L0CS);
                            const ushort256 sc_u16_ = convert_uchar256_to_ushort256(sc_raw_, SW_LINEAR);
                            const uint128 sc_u32_ = convert_ushort128_to_uint128(sc_u16_.v1, SW_LINEAR);
                            const float64 sc16_ = as_float64(((int64)sc_u32_.v1) << 23);
                            const float64 d0_ = v_f32_mov_dual_group_all_b(sc16_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                            uchar256 lo_u8_, hi_u8_;
                            G2M_MXFP4_UNPACK_ASH(pk4_, lo_u8_, hi_u8_);
                            const bfloat256 lo_bf_ = convert_minifloat256_to_bfloat256(*((minifloat256*)&lo_u8_), SW_LINEAR);
                            const bfloat256 hi_bf_ = convert_minifloat256_to_bfloat256(*((minifloat256*)&hi_u8_), SW_LINEAR);
                            const uint64 uk1_ = uk0 | 0x04040404u;
                            const uchar256 sh_k0_ = *((const uchar256*)&uk0);
                            const uchar256 sh_k1_ = *((const uchar256*)&uk1_);
                            {
                                const float64 s0_ = v_f32_shuffle_b(d0_, sh_k0_, 0, d0_);
                                const float64 s1_ = v_f32_shuffle_b(d0_, sh_k1_, 0, d0_);
                                const float128 lo_f0_ = convert_bfloat128_to_float128(lo_bf_.v1, SW_LINEAR);
                                const float128 hi_f0_ = convert_bfloat128_to_float128(hi_bf_.v1, SW_LINEAR);
                                float64_pair_t f0_ = { (lo_f0_.v1 * 64.0f) * s0_, (hi_f0_.v1 * 64.0f) * s0_ };
                                float64_pair_t f1_ = { (lo_f0_.v2 * 64.0f) * s1_, (hi_f0_.v2 * 64.0f) * s1_ };
                                k0 = v_convert_f32_to_bf16_all_b(f0_);
                                k1 = v_convert_f32_to_bf16_all_b(f1_);
                            }
                            {
                                const int swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                                                   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
                                const float64 d0_sw_ = v_f32_mov_group_b(d0_, 0xffffffff, swap_g, d0_);
                                const float64 s2_ = v_f32_shuffle_b(d0_sw_, sh_k0_, 0, d0_sw_);
                                const float64 s3_ = v_f32_shuffle_b(d0_sw_, sh_k1_, 0, d0_sw_);
                                const float128 lo_f1_ = convert_bfloat128_to_float128(lo_bf_.v2, SW_LINEAR);
                                const float128 hi_f1_ = convert_bfloat128_to_float128(hi_bf_.v2, SW_LINEAR);
                                float64_pair_t f2_ = { (lo_f1_.v1 * 64.0f) * s2_, (hi_f1_.v1 * 64.0f) * s2_ };
                                float64_pair_t f3_ = { (lo_f1_.v2 * 64.0f) * s3_, (hi_f1_.v2 * 64.0f) * s3_ };
                                k2 = v_convert_f32_to_bf16_all_b(f2_);
                                k3 = v_convert_f32_to_bf16_all_b(f3_);
                            }
                        }
#pragma loop_unroll(1)
                        for (int qi = 0; qi < 4; ++qi) {
                            const int r_cur = r + qi;
                            if (r_cur >= n_k_max) break;
                            const bfloat128 k_cur = (qi == 0) ? k0 : ((qi == 1) ? k1 : ((qi == 2) ? k2 : k3));
#pragma loop_unroll(1)
                            for (int m = 0; m < n_act; ++m) {
                                if (r_cur < n_k_act[m]) {
                                    const float64 sv = score_one_key_tok(k_cur, m << 5, m << 2, u4);
                                    if (m == 0)      out0 = v_f32_sel_eq_i32_b(lane_id, r_cur, sv, out0);
                                    else if (m == 1) out1 = v_f32_sel_eq_i32_b(lane_id, r_cur, sv, out1);
                                    else if (m == 2) out2 = v_f32_sel_eq_i32_b(lane_id, r_cur, sv, out2);
                                    else if (m == 3) out3 = v_f32_sel_eq_i32_b(lane_id, r_cur, sv, out3);
                                    else if (m == 4) out4 = v_f32_sel_eq_i32_b(lane_id, r_cur, sv, out4);
                                    else             out5 = v_f32_sel_eq_i32_b(lane_id, r_cur, sv, out5);
                                }
                            }
                        }
                    }

                    const int sc_j = wrap_sc ? (j_base & 65535) : j_base;
                    if (n_act > 0 && v < v_end_act[0]) { int5 sc = {sc_j, tok_act[0], 0, 0, 0}; v_f32_st_tnsr(sc, scores, out0); }
                    if (n_act > 1 && v < v_end_act[1]) { int5 sc = {sc_j, tok_act[1], 0, 0, 0}; v_f32_st_tnsr(sc, scores, out1); }
                    if (n_act > 2 && v < v_end_act[2]) { int5 sc = {sc_j, tok_act[2], 0, 0, 0}; v_f32_st_tnsr(sc, scores, out2); }
                    if (n_act > 3 && v < v_end_act[3]) { int5 sc = {sc_j, tok_act[3], 0, 0, 0}; v_f32_st_tnsr(sc, scores, out3); }
                    if (n_act > 4 && v < v_end_act[4]) { int5 sc = {sc_j, tok_act[4], 0, 0, 0}; v_f32_st_tnsr(sc, scores, out4); }
                    if (n_act > 5 && v < v_end_act[5]) { int5 sc = {sc_j, tok_act[5], 0, 0, 0}; v_f32_st_tnsr(sc, scores, out5); }
                }
                continue;
            }
            // Mixed or all pruned (any_pruned != 0): fall through to exact per-token path below!
        }

        // Exact per-token path (K_grp == 1: prefill / is_tree / t0_sf != 0, OR any_pruned != 0 fallback).
        const int t = (int)((unsigned int)pp / 24u);
        const int p = pp - t * 24;

        int cmp_len = cmp_len_base;
        int cmp_act = cmp_len_base;
        int skip_lo = 0, skip_hi = 0;
        int gt_vis = 0;
        int gt_act = is_gen_tree;
        int gt_p0_t = gt_pos0;
        int gt_N_t = gt_N;
        int gt_nr2_t = gt_nr2;
        if (multi) {
            if (is_gen_tree) {
                int5 ptc = {t, 0, 0, 0, 0};
                const int pt = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf)) + 1;
                cmp_act = (ratio == 2) ? (pt >> 1) : pt;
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
            } else if (is_mtree) {
                int5 ptc = {t, 0, 0, 0, 0};
                const int raw_p = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf));
                const int pt = (raw_p < 0) ? 0 : (raw_p + 1);
                cmp_act = (ratio == 2) ? (pt >> 1) : pt;
                const int bm = g2m_div_k_fold(t, 6);
                const int mh = g2m_mtree_hdr(pos_buf, bm);
                if (raw_p >= 0 && ((mh & 1) != 0)) {
                    gt_act = 1;
                    const int kk = t - bm * 6;
                    gt_N_t = (mh >> 1) & 0x7f;
                    gt_nr2_t = (mh >> 8) & 0xff;
                    gt_p0_t = g2m_mtree_pos0(pos_buf, bm);
                    const int vis = g2m_mtree_vis(pos_buf, bm, kk);
                    gt_vis = (ratio == 2) ? ((vis >> 16) & 0xffff) : (vis & 0xffff);
                    if (ratio == 2) {
                        const int d_r2 = (g2m_mtree_par_r2(pos_buf, bm, kk) >> 24) & 0xff;
                        cmp_len = (gt_p0_t >> 1) + d_r2;
                    } else {
                        cmp_len = gt_p0_t + kk + 1;
                    }
                } else {
                    cmp_len = cmp_act;
                }
            } else if (!is_mtree && is_tree && t >= 4) {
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
        const int clen_act = is_prefill ? clen : cmp_act;
        if (clen <= 0) continue;

        const int seg_end = stream_seg ? ((clen - k_seg < 65536) ? clen : (k_seg + 65536)) : clen;
        int n_blk_pruned = -1;
        if (cmode == 2) {
            int5 cc = {0, t, 0, 0, 0};
            n_blk_pruned = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_cnt));
        }

        int i_beg = 0, i_end = 0;
        if (n_blk_pruned >= 0) {
            const int nb_vec = (n_blk_pruned + 7) >> 3;
            i_beg = (int)(((unsigned int)(nb_vec * p)) / 24u);
            i_end = (int)(((unsigned int)(nb_vec * (p + 1))) / 24u);
        } else {
            const int v_beg = stream_seg ? (k_seg >> 6) : (j_start >> 6);
            const int v_end = (seg_end + 63) >> 6;
            const int nvec = v_end - v_beg;
            if (nvec <= 0) continue;
            i_beg = v_beg + (int)(((unsigned int)(nvec * p)) / 24u);
            i_end = v_beg + (int)(((unsigned int)(nvec * (p + 1))) / 24u);
        }
        if (i_beg >= i_end) continue;

        // Single shared load_iq_iw_slot call site for BOTH pruned & single-token dense -> total <= 4 st_l_v!
        if (t != cached_t) {
            cached_t = t;
            cached_grp = -1;
            load_iq_iw_slot(iq, iw, t, 0, lane_id);
        }

        const int kv_b = is_prefill ? ((slot_fold >> 8) & 0xff)
                                    : g2m_resolve_kv_b(t, multi_kv, k_per_slot, slot_fold);
        if (n_blk_pruned >= 0) {
            for (int bv = i_beg; bv < i_end; ++bv) {
                float64 out_v = (float64)(-1.0e30f);
                const int b_base = bv << 3;
                for (int bi_off = 0; bi_off < 8; ++bi_off) {
                    const int bi = b_base + bi_off;
                    if (bi >= n_blk_pruned) break;
                    int5 bc = {bi, t, 0, 0, 0};
                    const int blk_id = s_i32_ld_g((__global__ int*)gen_addr(bc, cand_blocks));
                    const int j_base = blk_id << 3;
                    int pg_b = kv_b, q_adj = 0;
                    if (use_pt) {
                        int5 ptc = {j_base >> 13, kv_b, 0, 0, 0};
                        pg_b = s_i32_ld_g((__global__ int*)gen_addr(ptc, idx_pt));
                        q_adj = -((j_base >> 2) & ~(G2M_KV_PAGE_QUADS - 1));
                        if (pg_b < 0) continue;
                    }
                    const int fold_tail = (gt_act && ratio == 1 && j_base + 7 >= gt_p0_t);
                    const int n_iter = fold_tail ? 8 : 2;
                    for (int rq = 0; rq < n_iter; ++rq) {
                        const int r0 = rq << 2;
                        int q_row = 0;
                        int pg_b_eff = pg_b;
                        int pg_fold = 0;
                        if (fold_tail) {
                            const int lg = j_base + rq;
                            if (lg >= clen_act) break;
                            pg_fold = (lg < gt_p0_t)
                                          ? lg
                                          : (gt_p0_t + g2m_gen_tree_nth_anc(gt_vis, lg - gt_p0_t));
                            int p_q_adj = 0;
                            if (use_pt) {
                                int5 ptc = {pg_fold >> 13, kv_b, 0, 0, 0};
                                pg_b_eff = s_i32_ld_g((__global__ int*)gen_addr(ptc, idx_pt));
                                p_q_adj = -((pg_fold >> 2) & ~(G2M_KV_PAGE_QUADS - 1));
                                if (pg_b_eff < 0) continue;
                            } else {
                                pg_b_eff = kv_b;
                            }
                            q_row = (pg_fold >> 2) + p_q_adj;
                        } else {
                            if (j_base + r0 >= clen) break;
                            q_row = ((j_base + r0) >> 2) + q_adj;
                        }
                        bfloat128 k0, k1, k2, k3;
                        {
                            int5 dc_ = {0, q_row, pg_b_eff, 0, 0};
                            const uchar256 pk4_ = v_u8_ld_tnsr_b(dc_, ik_cache, SW_L0CS);
                            const uchar256 sc_raw_ = v_u8_ld_tnsr_b(dc_, ik_sc, SW_L0CS);
                            const ushort256 sc_u16_ = convert_uchar256_to_ushort256(sc_raw_, SW_LINEAR);
                            const uint128 sc_u32_ = convert_ushort128_to_uint128(sc_u16_.v1, SW_LINEAR);
                            const float64 sc16_ = as_float64(((int64)sc_u32_.v1) << 23);
                            const float64 d0_ = v_f32_mov_dual_group_all_b(sc16_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                            const int swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                                               SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
                            const float64 d0_sw_ = v_f32_mov_group_b(d0_, 0xffffffff, swap_g, d0_);
                            uchar256 lo_u8_, hi_u8_;
                            G2M_MXFP4_UNPACK_ASH(pk4_, lo_u8_, hi_u8_);
                            const bfloat256 lo_bf_ = convert_minifloat256_to_bfloat256(*((minifloat256*)&lo_u8_), SW_LINEAR);
                            const bfloat256 hi_bf_ = convert_minifloat256_to_bfloat256(*((minifloat256*)&hi_u8_), SW_LINEAR);
                            const uint64 uk1_ = uk0 | 0x04040404u;
                            const uchar256 sh_k0_ = *((const uchar256*)&uk0);
                            const uchar256 sh_k1_ = *((const uchar256*)&uk1_);
                            {
                                const float64 s0_ = v_f32_shuffle_b(d0_, sh_k0_, 0, d0_);
                                const float64 s1_ = v_f32_shuffle_b(d0_, sh_k1_, 0, d0_);
                                const float128 lo_f0_ = convert_bfloat128_to_float128(lo_bf_.v1, SW_LINEAR);
                                const float128 hi_f0_ = convert_bfloat128_to_float128(hi_bf_.v1, SW_LINEAR);
                                float64_pair_t f0_ = { (lo_f0_.v1 * 64.0f) * s0_, (hi_f0_.v1 * 64.0f) * s0_ };
                                float64_pair_t f1_ = { (lo_f0_.v2 * 64.0f) * s1_, (hi_f0_.v2 * 64.0f) * s1_ };
                                k0 = v_convert_f32_to_bf16_all_b(f0_);
                                k1 = v_convert_f32_to_bf16_all_b(f1_);
                            }
                            {
                                const float64 s2_ = v_f32_shuffle_b(d0_sw_, sh_k0_, 0, d0_sw_);
                                const float64 s3_ = v_f32_shuffle_b(d0_sw_, sh_k1_, 0, d0_sw_);
                                const float128 lo_f1_ = convert_bfloat128_to_float128(lo_bf_.v2, SW_LINEAR);
                                const float128 hi_f1_ = convert_bfloat128_to_float128(hi_bf_.v2, SW_LINEAR);
                                float64_pair_t f2_ = { (lo_f1_.v1 * 64.0f) * s2_, (hi_f1_.v1 * 64.0f) * s2_ };
                                float64_pair_t f3_ = { (lo_f1_.v2 * 64.0f) * s3_, (hi_f1_.v2 * 64.0f) * s3_ };
                                k2 = v_convert_f32_to_bf16_all_b(f2_);
                                k3 = v_convert_f32_to_bf16_all_b(f3_);
                            }
                        }
                        if (fold_tail) {
                            const int qi = pg_fold & 3;
                            const bfloat128 k_cur = (qi == 0) ? k0 : ((qi == 1) ? k1 : ((qi == 2) ? k2 : k3));
                            out_v = v_f32_sel_eq_i32_b(lane_id, (bi_off << 3) + rq,
                                                       score_one_key_tok(k_cur, 0, 0, u4), out_v);
                        } else {
                            const int out_base = (bi_off << 3) + r0;
                            const int gt_base = (ratio == 2) ? (gt_p0_t >> 1) : gt_p0_t;
                            const int gt_n = (ratio == 2) ? gt_nr2_t : gt_N_t;
#pragma loop_unroll(1)
                            for (int qi = 0; qi < 4; ++qi) {
                                const int j_cur = j_base + r0 + qi;
                                if (j_cur >= clen) break;
                                if (gt_act && j_cur >= gt_base && j_cur < gt_base + gt_n &&
                                    !((gt_vis >> (j_cur - gt_base)) & 1)) continue;
                                const bfloat128 k_cur = (qi == 0) ? k0 : ((qi == 1) ? k1 : ((qi == 2) ? k2 : k3));
                                out_v = v_f32_sel_eq_i32_b(lane_id, out_base + qi,
                                                           score_one_key_tok(k_cur, 0, 0, u4), out_v);
                            }
                        }
                    }
                }
                int5 sc = {bv << 6, t, 0, 0, 0};
                v_f32_st_tnsr(sc, scores, out_v);
            }
            continue;
        }

        for (int v = i_beg; v < i_end; ++v) {
            const int j_base = v << 6;
            const int rem = seg_end - j_base;
            int n_k = (rem < 64) ? rem : 64;
            int pg_b = kv_b, q_adj = 0;
            if (use_pt) {
                int5 ptc = {j_base >> 13, kv_b, 0, 0, 0};
                pg_b = s_i32_ld_g((__global__ int*)gen_addr(ptc, idx_pt));
                q_adj = -((j_base >> 2) & ~(G2M_KV_PAGE_QUADS - 1));
                if (pg_b < 0) n_k = 0;
            }
            float64 out_v = (float64)(-1.0e30f);
            for (int r = 0; r < n_k; r += 4) {
                bfloat128 k0, k1, k2, k3;
                {
                    int5 dc_ = {0, ((j_base + r) >> 2) + q_adj, pg_b, 0, 0};
                    const uchar256 pk4_ = v_u8_ld_tnsr_b(dc_, ik_cache, SW_L0CS);
                    const uchar256 sc_raw_ = v_u8_ld_tnsr_b(dc_, ik_sc, SW_L0CS);
                    const ushort256 sc_u16_ = convert_uchar256_to_ushort256(sc_raw_, SW_LINEAR);
                    const uint128 sc_u32_ = convert_ushort128_to_uint128(sc_u16_.v1, SW_LINEAR);
                    const float64 sc16_ = as_float64(((int64)sc_u32_.v1) << 23);
                    const float64 d0_ = v_f32_mov_dual_group_all_b(sc16_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                    const int swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                                       SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
                    const float64 d0_sw_ = v_f32_mov_group_b(d0_, 0xffffffff, swap_g, d0_);
                    uchar256 lo_u8_, hi_u8_;
                    G2M_MXFP4_UNPACK_ASH(pk4_, lo_u8_, hi_u8_);
                    const bfloat256 lo_bf_ = convert_minifloat256_to_bfloat256(*((minifloat256*)&lo_u8_), SW_LINEAR);
                    const bfloat256 hi_bf_ = convert_minifloat256_to_bfloat256(*((minifloat256*)&hi_u8_), SW_LINEAR);
                    const uint64 uk1_ = uk0 | 0x04040404u;
                    const uchar256 sh_k0_ = *((const uchar256*)&uk0);
                    const uchar256 sh_k1_ = *((const uchar256*)&uk1_);
                    {
                        const float64 s0_ = v_f32_shuffle_b(d0_, sh_k0_, 0, d0_);
                        const float64 s1_ = v_f32_shuffle_b(d0_, sh_k1_, 0, d0_);
                        const float128 lo_f0_ = convert_bfloat128_to_float128(lo_bf_.v1, SW_LINEAR);
                        const float128 hi_f0_ = convert_bfloat128_to_float128(hi_bf_.v1, SW_LINEAR);
                        float64_pair_t f0_ = { (lo_f0_.v1 * 64.0f) * s0_, (hi_f0_.v1 * 64.0f) * s0_ };
                        float64_pair_t f1_ = { (lo_f0_.v2 * 64.0f) * s1_, (hi_f0_.v2 * 64.0f) * s1_ };
                        k0 = v_convert_f32_to_bf16_all_b(f0_);
                        k1 = v_convert_f32_to_bf16_all_b(f1_);
                    }
                    {
                        const float64 s2_ = v_f32_shuffle_b(d0_sw_, sh_k0_, 0, d0_sw_);
                        const float64 s3_ = v_f32_shuffle_b(d0_sw_, sh_k1_, 0, d0_sw_);
                        const float128 lo_f1_ = convert_bfloat128_to_float128(lo_bf_.v2, SW_LINEAR);
                        const float128 hi_f1_ = convert_bfloat128_to_float128(hi_bf_.v2, SW_LINEAR);
                        float64_pair_t f2_ = { (lo_f1_.v1 * 64.0f) * s2_, (hi_f1_.v1 * 64.0f) * s2_ };
                        float64_pair_t f3_ = { (lo_f1_.v2 * 64.0f) * s3_, (hi_f1_.v2 * 64.0f) * s3_ };
                        k2 = v_convert_f32_to_bf16_all_b(f2_);
                        k3 = v_convert_f32_to_bf16_all_b(f3_);
                    }
                }
#pragma loop_unroll(1)
                for (int qi = 0; qi < 4; ++qi) {
                    if (r + qi >= n_k) break;
                    const bfloat128 k_cur = (qi == 0) ? k0 : ((qi == 1) ? k1 : ((qi == 2) ? k2 : k3));
                    out_v = v_f32_sel_eq_i32_b(lane_id, r + qi,
                                               score_one_key_tok(k_cur, 0, 0, u4), out_v);
                }
            }
            if (gt_act) {
                const int gt_base = (ratio == 2) ? (gt_p0_t >> 1) : gt_p0_t;
                const int gt_n = (ratio == 2) ? gt_nr2_t : gt_N_t;
                out_v = g2m_mask_gen_tree_scores(out_v, lane_id + j_base, gt_base, gt_n, gt_vis);
            } else if (skip_hi > skip_lo) {
                const int64 j_v = lane_id + j_base;
                const bool64 sk = v_i32_cmp_geq_b(j_v, skip_lo) & v_i32_cmp_less_b(j_v, skip_hi);
                out_v = v_f32_mov_vb((float64)(-1.0e30f), 0, out_v, sk, 0);
            }
            int5 sc = {wrap_sc ? (j_base & 65535) : j_base, t, 0, 0, 0};
            v_f32_st_tnsr(sc, scores, out_v);
        }
    }
}
