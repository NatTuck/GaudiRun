// DSV4.1f DSpark Fused Markov Logits Add + 24-TPC Argmax (zero temporary logits write!).
// Computes argmax_v (base_logits[v, step_idx, b] + bias[v, b]) across vocab_size=129280 for all B streams,
// AND optionally writes the combined logits in-place into bias[v, b] when write_comb != 0 (for T > 0 sampling!).
//
// Tensors (TPC dim 0 fastest):
//   base_logits f32 [V, 5, B]      (V = 129280)
//   bias        f32 [V, B]         (Markov bias from d_markov_tB MME)
//   out_val     f32 [64, 24, B]    (lane 0 = partial max per TPC)
//   out_idx     i32 [64, 24, B]    (lane 0 = partial argmax idx per TPC)
//   write_comb bitfield:
//     bit 0 (1): write combined logits to bias (unless bit 2 or 3 set)
//     bit 1 (2): scale base_logits by 1/256 (FP8 LM head path)
//     bit 2 (4): Top-8 sparse extraction per TPC (192 total candidates) into out_val/out_idx[0..7, part, b] (zero bias write!)
//     bit 3 (8): Top-2 + exact sum_exp extraction per TPC into out_val[0..2, part, b] / out_idx[0..1, part, b] (Tree Step 0!)
//     bit 4 (16): Adaptive Tree Step-3 override: if out_idx[63, 0, b] != 0, use base_logits[:, 1] for Branch B b1!
//     bit 5 (32): Phase 8 W1.1 0Tr-FGCB-Tree mode: broadcast base_logits[:, eff_step, 0] across all B parents +
//                 Top-8 into out_val[0..7]/out_idx[0..7] + exact l_tot = sum exp(val - mv0) into out_val[8, part, b]!
// Index space: [24 * B]. Params: vocab_size (129280), step_idx (0..4), write_comb, vocab_offset.
#include "g2m_math_gaudi2.h"

void main(tensor base_logits, tensor bias, tensor out_val, tensor out_idx,
          int vocab_size, int step_idx, int write_comb, int vocab_offset)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int nvec = vocab_size >> 6;  // 2020 or 505 vectors of 64
    const int64 lane_id = (int64)read_lane_id_4b_b();
    const int64 v_off64 = (int64)vocab_offset;
    const int do_tree_batch = (write_comb & 64) != 0;
    const int do_tree_topk8 = ((write_comb & 32) != 0) || do_tree_batch;
    const int do_topk8 = ((write_comb & 4) != 0) || do_tree_topk8;
    const int do_top2_lse = ((write_comb & 8) != 0) && !do_topk8;
    const int do_lse = do_top2_lse || do_tree_topk8;
    const int do_write = ((write_comb & 1) != 0) && !do_topk8 && !do_top2_lse;
    const int tree_step3 = write_comb & 16;
    const float64 base_scale = (float64)((write_comb & 2) ? (1.0f / 256.0f) : 1.0f);
    const int batch_w2 = do_tree_batch && (get_dim_size(bias, 1) > get_dim_size(base_logits, 2));

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int b = pp / 24;
        const int part = pp - b * 24;
        const int v0 = (nvec * part) / 24;
        const int v1 = (nvec * (part + 1)) / 24;
        const int base_b = do_tree_batch ? (batch_w2 ? (b >> 1) : b) : (do_tree_topk8 ? 0 : b);

        int eff_step = step_idx;
        if (tree_step3) {
            int5 fc = {63, 0, b, 0, 0};
            if (s_i32_ld_g((__global__ int*)gen_addr(fc, out_idx)) != 0) eff_step = 1;
        }

        float64 best_v = -1.0e30f;
        int64 best_i = 0;
        float64 sec_v = -1.0e30f;
        int64 sec_i = 0;
        float64 m_v = -1.0e30f;
        float64 l_v = 0.0f;

        for (int v = v0; v < v1; ++v) {
            const int base = v << 6;
            int5 bc = {base, eff_step, base_b, 0, 0};
            int5 mc = {base, b, 0, 0, 0};
            const float64 val = v_f32_mac_b(v_f32_ld_tnsr_b(bc, base_logits, SW_L0CS), base_scale,
                                            v_f32_ld_tnsr_b(mc, bias, SW_L0CS));
            if (do_write) v_f32_st_tnsr(mc, bias, val);
            const int64 idx = lane_id + base + v_off64;
            if (do_topk8 || do_top2_lse) {
                const float64 new_sec_v = v_f32_sel_grt_f32_b(val, best_v, best_v, v_f32_max_b(val, sec_v));
                const int64 new_sec_i = v_i32_sel_grt_f32_b(
                    val, best_v, best_i, v_i32_sel_grt_f32_b(val, sec_v, idx, sec_i));
                sec_v = new_sec_v;
                sec_i = new_sec_i;
            }
            if (do_lse) {
                const float64 nm = v_f32_max_b(m_v, val);
                l_v = v_f32_mac_b(l_v, g2m_exp(m_v - nm), g2m_exp(val - nm));
                m_v = nm;
            }
            best_i = v_i32_sel_grt_f32_b(val, best_v, idx, best_i);
            best_v = v_f32_max_b(val, best_v);
        }

        int5 oc = {0, part, b, 0, 0};
        if (do_topk8) {
            float64 l_tot = (float64)0.0f;
            if (do_tree_topk8) {
                const float64 mv0 = g2m_max64(best_v);
                l_tot = g2m_sum64(l_v * g2m_exp(m_v - mv0));
            }
            float64 rv = -1.0e30f;
            int64 ri = 0;
#pragma loop_unroll(1)
            for (int k = 0; k < 8; ++k) {
                const float64 mv = g2m_max64(best_v);
                const int64 cand = v_i32_sel_eq_f32_b(best_v, mv, best_i, 0x7fffffff);
                const int64 mi = g2m_min64_i32(cand);
                rv = v_f32_sel_eq_i32_b(lane_id, k, mv, rv);
                ri = v_i32_sel_eq_i32_b(lane_id, k, mi, ri);
                const int64 old_bi = best_i;
                best_v = v_f32_sel_eq_i32_b(old_bi, mi, sec_v, best_v);
                best_i = v_i32_sel_eq_i32_b(old_bi, mi, sec_i, best_i);
                sec_v = v_f32_sel_eq_i32_b(old_bi, mi, -1.0e30f, sec_v);
                sec_i = v_i32_sel_eq_i32_b(old_bi, mi, 0, sec_i);
            }
            if (do_tree_topk8) {
                rv = v_f32_sel_eq_i32_b(lane_id, 8, l_tot, rv);
                v_f32_st_tnsr_partial(oc, out_val, rv, 8, 0);
            } else {
                v_f32_st_tnsr_partial(oc, out_val, rv, 7, 0);
            }
            v_i32_st_tnsr_partial(oc, out_idx, ri, 7, 0);
        } else if (do_top2_lse) {
            const float64 mv1 = g2m_max64(best_v);
            const int64 mi1 = g2m_min64_i32(v_i32_sel_eq_f32_b(best_v, mv1, best_i, 0x7fffffff));
            const float64 bv2 = v_f32_sel_eq_i32_b(best_i, mi1, sec_v, best_v);
            const int64 bi2 = v_i32_sel_eq_i32_b(best_i, mi1, sec_i, best_i);
            const float64 mv2 = g2m_max64(bv2);
            const int64 mi2 = g2m_min64_i32(v_i32_sel_eq_f32_b(bv2, mv2, bi2, 0x7fffffff));
            const float64 l_tot = g2m_sum64(l_v * g2m_exp(m_v - mv1));
            float64 rv = mv1;
            rv = v_f32_sel_eq_i32_b(lane_id, 1, mv2, rv);
            rv = v_f32_sel_eq_i32_b(lane_id, 2, l_tot, rv);
            int64 ri = mi1;
            ri = v_i32_sel_eq_i32_b(lane_id, 1, mi2, ri);
            v_f32_st_tnsr_partial(oc, out_val, rv, 2, 0);
            v_i32_st_tnsr_partial(oc, out_idx, ri, 1, 0);
        } else {
            const float64 mv = g2m_max64(best_v);
            const int64 cand = v_i32_sel_eq_f32_b(best_v, mv, best_i, 0x7fffffff);
            const int64 mi = g2m_min64_i32(cand);
            v_f32_st_tnsr_partial(oc, out_val, mv, 0, 0);
            v_i32_st_tnsr_partial(oc, out_idx, mi, 0, 0);
        }
    }
}
