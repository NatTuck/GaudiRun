// DSV4.1f 24-TPC Physical MXFP4 (68 B/row) Candidate Block Key Packer for Pruned Direct MME Indexer.
// Unpacks cand_blocks[0..nb-1, t_idx] * 8 MXFP4 keys [68 B/row] from ik_cache/ik_sc into SRAM sram_k bf16 [128, 16384].
//
// Tensors (TPC dim 0 fastest):
//   ik_cache    u8   [256, max_cmp/4, n_slots]
//   ik_sc       u8   [16,  max_cmp/4, n_slots]
//   cand_blocks i32  [2048, T_full]
//   cand_cnt    i32  [64, T_full]
//   pos_buf     i32  [1 or T_full]
//   sram_k      bf16 [128, 16384]   (SRAM output: 4.0 MiB)
//   idx_pt      i32  [129, N_phys]  page table; dims {1,1} => legacy unpaged (never dereferenced).
//               Paged: ik_cache u8 [256, 2048, P] / ik_sc u8 [16, 2048, P], strides[2] = 557056 (544 KiB frame,
//               sc at +524288); quad q of slot s lives in frame idx_pt[q >> 11, s] at row q & 2047; < 0 => fail-closed.
// Index space: [24]. Params: t_idx, ratio (1), is_prefill (0), slot_fold (KV-ABI v2: slot = (sf >> 8) & 0xff).
// Unmapped (< 0) pages emit zero keys (fail-closed).
#include "g2m_math_gaudi2.h"
#include "dsv41_compact_kv_unpack_gaudi2.h"

__local__ int pk_blk[96];
__local__ int pk_pg[96];

void main(tensor ik_cache, tensor ik_sc, tensor cand_blocks, tensor cand_cnt, tensor pos_buf, tensor sram_k,
          tensor idx_pt, int t_idx, int ratio, int is_prefill, int slot_fold)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T_full = get_dim_size(cand_cnt, 1);

    const int is_pf = is_prefill & 0x01;
    const int allow_unpruned = (is_prefill & 0x02) != 0;
    const int t_eff = (is_prefill >> 8) + t_idx;

    int5 cc = {0, t_eff, 0, 0, 0};
    const int nb_raw = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_cnt));
    if (nb_raw == 0 || (nb_raw < 0 && !allow_unpruned)) return;

    const int multi = (!is_pf) && (get_dim_size(pos_buf, 0) > 1);
    const int is_gen_tree = (multi && g2m_pos_is_gen_tree(pos_buf)) ? 1 : 0;
    const int is_mtree = (!is_gen_tree && multi && g2m_pos_is_multi_tree(pos_buf)) ? 1 : 0;
    int gt_act = is_gen_tree;
    int clen = 0;
    int clen_act = 0;
    int gt_pos0 = 0;
    int gt_vis_p = 0;
    if (is_gen_tree) {
        int5 c18 = {18, 0, 0, 0, 0};
        const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(c18, pos_buf));
        gt_pos0 = pos0;
        int5 ptc = {t_eff, 0, 0, 0, 0};
        const int pt = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf)) + 1;
        clen_act = (ratio == 2) ? (pt >> 1) : pt;
        if (ratio == 2) {
            int5 prc = {21 + t_eff, 0, 0, 0, 0};
            const int d_r2 = (s_i32_ld_g((__global__ int*)gen_addr(prc, pos_buf)) >> 24) & 0xff;
            clen = (pos0 >> 1) + d_r2;
        } else {
            clen = pos0 + t_eff + 1;
            int5 vc_p = {37 + t_eff, 0, 0, 0, 0};
            gt_vis_p = s_i32_ld_g((__global__ int*)gen_addr(vc_p, pos_buf)) & 0xffff;
        }
    } else if (is_mtree) {
        int5 ptc = {t_eff, 0, 0, 0, 0};
        const int raw_p = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf));
        const int pt = (raw_p < 0) ? 0 : (raw_p + 1);
        clen_act = (ratio == 2) ? (pt >> 1) : pt;
        const int bm = g2m_div_k_fold(t_eff, 6);
        const int mh = g2m_mtree_hdr(pos_buf, bm);
        if (raw_p >= 0 && ((mh & 1) != 0)) {
            gt_act = 1;
            const int kk = t_eff - bm * 6;
            const int pos0 = g2m_mtree_pos0(pos_buf, bm);
            gt_pos0 = pos0;
            if (ratio == 2) {
                const int d_r2 = (g2m_mtree_par_r2(pos_buf, bm, kk) >> 24) & 0xff;
                clen = (pos0 >> 1) + d_r2;
            } else {
                clen = pos0 + kk + 1;
                gt_vis_p = g2m_mtree_vis(pos_buf, bm, kk) & 0xffff;
            }
        } else {
            clen = clen_act;
        }
    } else if (multi) {
        int5 ptc = {t_eff, 0, 0, 0, 0};
        const int pt = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf)) + 1;
        clen = (ratio == 2) ? (pt >> 1) : pt;
        clen_act = clen;
    } else {
        int5 pc = {0, 0, 0, 0, 0};
        const int start_pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
        const int ep = is_pf ? (start_pos + t_eff + 1) : (start_pos + T_full);
        clen = (ratio == 2) ? (ep >> 1) : ep;
        clen_act = clen;
    }
    if (clen <= 0) return;

    // When allow_unpruned (is_prefill bit 1, C1 verify straddling 16384): cand_cnt[0, t_eff] < 0 means
    // L20 left this token unpruned (clen <= 16384); pack identity blocks [0..nb-1]!
    const int unpruned = (nb_raw < 0) ? 1 : 0;
    const int fold_gt = (gt_act && !unpruned && ratio == 1);
    const int clen_fast = fold_gt ? gt_pos0 : clen;
    int nb = unpruned ? ((clen + 7) >> 3) : nb_raw;
    if (nb <= 0) return;
    if (nb > 2048) nb = 2048;

    // Publish last 3 sorted candidate block IDs into unused cand_cnt[1..3, t_eff] for pruned gen-tree masking!
    if (gt_act && start[0] == 0) {
        int tb0 = -1, tb1 = -1, tb2 = -1;
        if (unpruned) {
            if (nb >= 3) tb0 = nb - 3;
            if (nb >= 2) tb1 = nb - 2;
            if (nb >= 1) tb2 = nb - 1;
        } else {
            if (nb >= 3) { int5 bc = {nb - 3, t_eff, 0, 0, 0}; tb0 = s_i32_ld_g((__global__ int*)gen_addr(bc, cand_blocks)); }
            if (nb >= 2) { int5 bc = {nb - 2, t_eff, 0, 0, 0}; tb1 = s_i32_ld_g((__global__ int*)gen_addr(bc, cand_blocks)); }
            if (nb >= 1) { int5 bc = {nb - 1, t_eff, 0, 0, 0}; tb2 = s_i32_ld_g((__global__ int*)gen_addr(bc, cand_blocks)); }
        }
        const int64 lid = (int64)read_lane_id_4b_b();
        int64 tv = (int64)tb0;
        tv = v_i32_sel_eq_i32_b(lid, 1, (int64)tb1, tv);
        tv = v_i32_sel_eq_i32_b(lid, 2, (int64)tb2, tv);
        int5 oc_tb = {1, t_eff, 0, 0, 0};
        v_i32_st_tnsr_partial(oc_tb, cand_cnt, tv, 2, 0);
    }

    const uint64 g4_u = read_lane_id_4b_b() >> 4;
    const uint64 uk0 = (g4_u | 0x80u) * 0x01010101u;
    const uint64 uk1 = ((g4_u + 4u) | 0x80u) * 0x01010101u;
    const uint64 uk2 = (g4_u | 0x20u | 0x80u) * 0x01010101u;
    const uint64 uk3 = ((g4_u + 4u) | 0x20u | 0x80u) * 0x01010101u;
    const uchar256 sh_k0 = *((const uchar256*)&uk0);
    const uchar256 sh_k1 = *((const uchar256*)&uk1);
    const uchar256 sh_k2 = *((const uchar256*)&uk2);
    const uchar256 sh_k3 = *((const uchar256*)&uk3);

    const bfloat128 zero_v = (bfloat128)0;
    const int kv_b = (slot_fold >> 8) & 0xff;
    const int use_pt = (get_dim_size(idx_pt, 0) > 1);
    for (int p = start[0]; p < end[0]; ++p) {
        const int b0 = (nb * p) / 24;
        const int b1 = (nb * (p + 1)) / 24;
        const int n_loc = b1 - b0;
        if (n_loc <= 0) continue;

        // Pass 1: 4-way MLP preload of candidate block IDs (and page frames when paged) into SLM (<=96 ints)!
        const int cached = (n_loc <= 96);
        if (cached) {
            if (!unpruned) {
                int i = 0;
#pragma loop_unroll(1)
                for (; i + 4 <= n_loc; i += 4) {
                    int5 c0 = {b0 + i + 0, t_eff, 0, 0, 0};
                    int5 c1 = {b0 + i + 1, t_eff, 0, 0, 0};
                    int5 c2 = {b0 + i + 2, t_eff, 0, 0, 0};
                    int5 c3 = {b0 + i + 3, t_eff, 0, 0, 0};
                    pk_blk[i + 0] = s_i32_ld_g((__global__ int*)gen_addr(c0, cand_blocks));
                    pk_blk[i + 1] = s_i32_ld_g((__global__ int*)gen_addr(c1, cand_blocks));
                    pk_blk[i + 2] = s_i32_ld_g((__global__ int*)gen_addr(c2, cand_blocks));
                    pk_blk[i + 3] = s_i32_ld_g((__global__ int*)gen_addr(c3, cand_blocks));
                }
                for (; i < n_loc; ++i) {
                    int5 c0 = {b0 + i, t_eff, 0, 0, 0};
                    pk_blk[i] = s_i32_ld_g((__global__ int*)gen_addr(c0, cand_blocks));
                }
            } else {
                for (int i = 0; i < n_loc; ++i) pk_blk[i] = b0 + i;
            }
            if (use_pt) {
                int i = 0;
#pragma loop_unroll(1)
                for (; i + 4 <= n_loc; i += 4) {
                    int5 p0 = {pk_blk[i + 0] >> 10, kv_b, 0, 0, 0};
                    int5 p1 = {pk_blk[i + 1] >> 10, kv_b, 0, 0, 0};
                    int5 p2 = {pk_blk[i + 2] >> 10, kv_b, 0, 0, 0};
                    int5 p3 = {pk_blk[i + 3] >> 10, kv_b, 0, 0, 0};
                    pk_pg[i + 0] = s_i32_ld_g((__global__ int*)gen_addr(p0, idx_pt));
                    pk_pg[i + 1] = s_i32_ld_g((__global__ int*)gen_addr(p1, idx_pt));
                    pk_pg[i + 2] = s_i32_ld_g((__global__ int*)gen_addr(p2, idx_pt));
                    pk_pg[i + 3] = s_i32_ld_g((__global__ int*)gen_addr(p3, idx_pt));
                }
                for (; i < n_loc; ++i) {
                    int5 p0 = {pk_blk[i] >> 10, kv_b, 0, 0, 0};
                    pk_pg[i] = s_i32_ld_g((__global__ int*)gen_addr(p0, idx_pt));
                }
            }
        }

        // Pass 2: Pipelined 2-quad HBM load (4 vector loads in flight per 8-key block -> 0 VLM spills!)
#pragma loop_unroll(1)
        for (int i = 0; i < n_loc; ++i) {
            const int bi = b0 + i;
            int blk_id = cached ? pk_blk[i] : bi;
            if (!cached && !unpruned) {
                int5 bc = {bi, t_eff, 0, 0, 0};
                blk_id = s_i32_ld_g((__global__ int*)gen_addr(bc, cand_blocks));
            }
            const int j_base = blk_id << 3;
            const int dst_base = bi << 3;
            int pg_b = kv_b, q_adj = 0;
            if (use_pt) {  // 8-key block never straddles an 8192-row frame
                if (cached) {
                    pg_b = pk_pg[i];
                } else {
                    int5 ptc = {j_base >> 13, kv_b, 0, 0, 0};
                    pg_b = s_i32_ld_g((__global__ int*)gen_addr(ptc, idx_pt));
                }
                q_adj = -((j_base >> 2) & ~(G2M_KV_PAGE_QUADS - 1));
            }
            if (j_base + 7 < clen_fast && pg_b >= 0) {
                // Fast full-block path (~99.9% blocks): issue both quads (4 HBM loads) before unpacking quad 0!
                const int q0 = (j_base >> 2) + q_adj;
                int5 d0 = {0, q0,     pg_b, 0, 0};
                int5 d1 = {0, q0 + 1, pg_b, 0, 0};
                const uchar256 pk0 = v_u8_ld_tnsr_b(d0, ik_cache, SW_L0CS);
                const uchar256 sc0 = v_u8_ld_tnsr_b(d0, ik_sc, SW_L0CS);
                const uchar256 pk1 = v_u8_ld_tnsr_b(d1, ik_cache, SW_L0CS);
                const uchar256 sc1 = v_u8_ld_tnsr_b(d1, ik_sc, SW_L0CS);
                bfloat128 k0, k1, k2, k3;
                G2M_UNPACK_IDX_F4_X4_LOADED(pk0, sc0, sh_k0, sh_k1, sh_k2, sh_k3, k0, k1, k2, k3);
                int5 oc = {0, dst_base, 0, 0, 0};
                v_bf16_st_tnsr(oc, sram_k, k0); oc[1] = dst_base + 1;
                v_bf16_st_tnsr(oc, sram_k, k1); oc[1] = dst_base + 2;
                v_bf16_st_tnsr(oc, sram_k, k2); oc[1] = dst_base + 3;
                v_bf16_st_tnsr(oc, sram_k, k3);
                G2M_UNPACK_IDX_F4_X4_LOADED(pk1, sc1, sh_k0, sh_k1, sh_k2, sh_k3, k0, k1, k2, k3);
                oc[1] = dst_base + 4; v_bf16_st_tnsr(oc, sram_k, k0);
                oc[1] = dst_base + 5; v_bf16_st_tnsr(oc, sram_k, k1);
                oc[1] = dst_base + 6; v_bf16_st_tnsr(oc, sram_k, k2);
                oc[1] = dst_base + 7; v_bf16_st_tnsr(oc, sram_k, k3);
            } else if (fold_gt) {
                // Pruned general-tree tail block (<= 2 blocks/token): fold logical [gt_pos0..clen_act) -> physical ancestors!
                for (int r = 0; r < 8; ++r) {
                    const int lg = j_base + r;
                    bfloat128 kv = zero_v;
                    if (lg < clen_act) {
                        const int pg = (lg < gt_pos0)
                                           ? lg
                                           : (gt_pos0 + g2m_gen_tree_nth_anc(gt_vis_p, lg - gt_pos0));
                        int p_pg_b = kv_b, p_q_adj = 0;
                        if (use_pt) {
                            int5 ptc = {pg >> 13, kv_b, 0, 0, 0};
                            p_pg_b = s_i32_ld_g((__global__ int*)gen_addr(ptc, idx_pt));
                            p_q_adj = -((pg >> 2) & ~(G2M_KV_PAGE_QUADS - 1));
                        }
                        if (p_pg_b >= 0) {
                            bfloat128 k0, k1, k2, k3;
                            G2M_UNPACK_IDX_F4_X4_TO_BF16(ik_cache, ik_sc, (pg >> 2) + p_q_adj, p_pg_b,
                                                         sh_k0, sh_k1, sh_k2, sh_k3, k0, k1, k2, k3);
                            const int ln = pg & 3;
                            kv = (ln == 0) ? k0 : ((ln == 1) ? k1 : ((ln == 2) ? k2 : k3));
                        }
                    }
                    int5 oc = {0, dst_base + r, 0, 0, 0};
                    v_bf16_st_tnsr(oc, sram_k, kv);
                }
            } else {
                for (int rq = 0; rq < 2; ++rq) {
                    const int r0 = rq << 2;
                    const int j0 = j_base + r0;
                    bfloat128 k0 = zero_v, k1 = zero_v, k2 = zero_v, k3 = zero_v;
                    if (j0 < clen && pg_b >= 0) {
                        G2M_UNPACK_IDX_F4_X4_TO_BF16(ik_cache, ik_sc, (j0 >> 2) + q_adj, pg_b,
                                                     sh_k0, sh_k1, sh_k2, sh_k3, k0, k1, k2, k3);
                        if (j0 + 1 >= clen) k1 = zero_v;
                        if (j0 + 2 >= clen) k2 = zero_v;
                        if (j0 + 3 >= clen) k3 = zero_v;
                    }
                    int5 oc = {0, dst_base + r0, 0, 0, 0};
                    v_bf16_st_tnsr(oc, sram_k, k0); oc[1] = dst_base + r0 + 1;
                    v_bf16_st_tnsr(oc, sram_k, k1); oc[1] = dst_base + r0 + 2;
                    v_bf16_st_tnsr(oc, sram_k, k2); oc[1] = dst_base + r0 + 3;
                    v_bf16_st_tnsr(oc, sram_k, k3);
                }
            }
        }
    }
}
