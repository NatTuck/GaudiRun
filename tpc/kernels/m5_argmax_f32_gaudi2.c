// SPDX-License-Identifier: Apache-2.0
// Mistral 5 2-stage F32 Argmax (single-TPC stage-1 reduction, lower-index tie-break, 0 spill).
// Note: stage 0 writes 24 partials via v_f32_st_tnsr_partial / v_i32_st_tnsr_partial (NO scalar st_g!).
// Tensors (dim 0 fastest):
//   logits    f32 [V]       (V % 64 == 0)
//   part_val  f32 [24]
//   part_idx  i32 [24]
//   out_idx   i32 [2]       (slot 0 = argmax index, slot 1 = bitcast F32 max value; stage 1 writes both)
// Scalar param (SRF 0): stage (int32_t: 0 = 24-TPC partial, 1 = 1-TPC final reduce).
// Index space: stage 0 -> [24], stage 1 -> [1].
#include "m5_math_gaudi2.h"

void main(tensor logits, tensor part_val, tensor part_idx, tensor out_idx, int stage)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int64 ilanes = (int64)read_lane_id_4b_b();

    if (stage == 0) {
        const int V = get_dim_size(logits, 0);
        const int ngrp = V >> 6;  // 262144 / 64 = 4096
        const int nparts = get_dim_size(part_val, 0);
        const int per = (ngrp + nparts - 1) / nparts;
        for (int p = start[0]; p < end[0]; ++p) {
            int g0 = p * per;
            int g1 = g0 + per;
            if (g1 > ngrp) g1 = ngrp;
            float64 best_v = -1.0e38f;
            int64 best_i = 0;
            for (int g = g0; g < g1; ++g) {
                int5 c = {g << 6, 0, 0, 0, 0};
                const float64 v = v_f32_ld_tnsr_b(c, logits, SW_L0CS);
                const int64 idx = ilanes + (g << 6);
                const bool64 gt = v_f32_cmp_grt_b(v, best_v);
                const bool64 eq = v_f32_cmp_eq_b(v, best_v);
                const bool64 lt_i = v_i32_cmp_less_b(idx, best_i);
                const bool64 take = to_bool64(from_bool64(gt) | (from_bool64(eq) & from_bool64(lt_i)));
                best_v = v_f32_mov_vb(v, 0, best_v, take, 0);
                best_i = v_i32_mov_vb(idx, 0, best_i, take, 0);
            }
            const float64 max_v = g2m_max64(best_v);
            const int64 tie_i = v_i32_sel_eq_f32_b(best_v, max_v, best_i, 0x7fffffff);
            const int64 win_i = g2m_min64_i32(tie_i);
            int5 oc = {p, 0, 0, 0, 0};
            v_f32_st_tnsr_partial(oc, part_val, max_v, 0, 0);
            v_i32_st_tnsr_partial(oc, part_idx, win_i, 0, 0);
        }
    } else {
        int5 c0 = {0, 0, 0, 0, 0};
        const int nparts = get_dim_size(part_val, 0);
        const float64 pv = v_f32_ld_tnsr_b(c0, part_val);
        const int64 pi = v_i32_ld_tnsr_b(c0, part_idx);
        const float64 valid_v = v_f32_sel_less_i32_b(ilanes, nparts, pv, -1.0e38f);
        const float64 max_v = g2m_max64(valid_v);
        const int64 tie_i = v_i32_sel_eq_f32_b(valid_v, max_v, pi, 0x7fffffff);
        const int64 win_i = g2m_min64_i32(tie_i);
        v_i32_st_tnsr_partial(c0, out_idx, win_i, 0, 0);
        int5 c1 = {1, 0, 0, 0, 0};
        v_i32_st_tnsr_partial(c1, out_idx, as_int64(max_v), 0, 0);
    }
}
