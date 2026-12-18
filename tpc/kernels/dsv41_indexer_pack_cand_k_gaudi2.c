// DSV4.1f 24-TPC Candidate Block Key Packer for Pruned Direct MME Indexer (L24/28/32/36, cand_mode == 2).
// Gathers cand_blocks[0..nb-1, t_idx] * 8 BF16 keys [128] from ik_cache into contiguous SRAM sram_k [128, 16384].
//
// Tensors (TPC dim 0 fastest):
//   ik_cache    bf16 [128, max_cmp, n_slots]
//   cand_blocks i32  [2048, T_full]
//   cand_cnt    i32  [64, T_full]
//   pos_buf     i32  [1 or T_full]
//   sram_k      bf16 [128, 16384]   (SRAM output: 4.0 MiB)
// Index space: [24]. Params: t_idx, ratio (1), is_prefill (0).
#include "g2m_math_gaudi2.h"

void main(tensor ik_cache, tensor cand_blocks, tensor cand_cnt, tensor pos_buf, tensor sram_k,
          int t_idx, int ratio, int is_prefill)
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

    const int unpruned = (nb_raw < 0) ? 1 : 0;
    const int fold_gt = (is_gen_tree && !unpruned && ratio == 1);
    int nb = unpruned ? ((clen + 7) >> 3) : nb_raw;
    if (nb <= 0) return;
    if (nb > 2048) nb = 2048;

    if (is_gen_tree && start[0] == 0) {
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

    const bfloat128 zero_v = (bfloat128)0;
    for (int p = start[0]; p < end[0]; ++p) {
        const int b0 = (nb * p) / 24;
        const int b1 = (nb * (p + 1)) / 24;
#pragma loop_unroll(1)
        for (int bi = b0; bi < b1; ++bi) {
            int blk_id = bi;
            if (!unpruned) {
                int5 bc = {bi, t_eff, 0, 0, 0};
                blk_id = s_i32_ld_g((__global__ int*)gen_addr(bc, cand_blocks));
            }
            const int j_base = blk_id << 3;
            const int dst_base = bi << 3;
            const int j_lim = fold_gt ? clen_act : clen;
            for (int r = 0; r < 8; ++r) {
                const int j = j_base + r;
                bfloat128 kv = zero_v;
                if (j < j_lim) {
                    const int pj = (fold_gt && j >= gt_pos0)
                                       ? (gt_pos0 + g2m_gen_tree_nth_anc(gt_vis_p, j - gt_pos0))
                                       : j;
                    int5 kc = {0, pj, 0, 0, 0};
                    kv = v_bf16_ld_tnsr_b(kc, ik_cache, SW_L0CS);
                }
                int5 oc = {0, dst_base + r, 0, 0, 0};
                v_bf16_st_tnsr(oc, sram_k, kv);
            }
        }
    }
}
