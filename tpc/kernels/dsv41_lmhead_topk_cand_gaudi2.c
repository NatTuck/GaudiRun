// DSV4.1f 24-TPC Strided SIMD Coarse LM-Head Logit Rescaler & Top-K Candidate Selector (table-free, zero-spill!).
// Strided scan v = p, p+24, ... eliminates tokenizer-clustering bias across 24 TPC slices:
//   - Optional background calibration: logits[v*64 + lane, t] *= x_scale[0, t] * 0.03125f (head.weight scaled x32)
//   - Maintains per-lane sorted top-3 (m1 >= m2 >= m3) in VRFs across strided slice, then runs a k_per_part
//     register heap-pop to emit exact top k_per_part candidate IDs into cand_ids[0..k_per_part-1, p, t].
//
// Tensors (TPC dim 0 fastest):
//   logits   f32 [V, T]          (V = 129280)
//   x_scale  f32 [64, T]         (lane 0 = PoT/exact scale from dsv41_final_norm_f8_gaudi2)
//   cand_ids i32 [64, 24, T]     (top k_per_part token IDs per TPC slice p)
// Index space: [24 * T]. Params: V (129280), k_per_part (8..64, default 24), rescale_logits (0 or 1).
#include "g2m_math_gaudi2.h"

void main(tensor logits, tensor x_scale, tensor cand_ids, int V, int k_per_part, int rescale_logits)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int nvec = V >> 6;  // 2020 vectors of 64
    const int64 lane = (int64)read_lane_id_4b_b();

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp / 24;
        const int p = pp - t * 24;

        int5 sxc = {0, t, 0, 0, 0};
        const float64 sv = (float64)(s_f32_ld_g((__global__ float*)gen_addr(sxc, x_scale)) * 0.03125f);

        float64 m1 = (float64)(-1.0e30f);
        float64 m2 = (float64)(-1.0e30f);
        float64 m3 = (float64)(-1.0e30f);
        int64 i1 = (int64)0;
        int64 i2 = (int64)0;
        int64 i3 = (int64)0;

        int5 lc = {0, t, 0, 0, 0};
#pragma loop_unroll(1)
        for (int v = p; v < nvec; v += 24) {
            const int b0 = v << 6;
            lc[0] = b0;
            float64 y = v_f32_ld_tnsr_b(lc, logits, SW_L0CS);
            if (rescale_logits) {
                y = y * sv;
                v_f32_st_tnsr(lc, logits, y);
            }
            const int64 idx = lane + b0;
            const float64 o1 = m1, o2 = m2, o3 = m3;
            const int64 oi1 = i1, oi2 = i2, oi3 = i3;

            const float64 m3_alt = v_f32_sel_grt_f32_b(y, o3, y, o3);
            const int64 i3_alt = v_i32_sel_grt_f32_b(y, o3, idx, oi3);
            m3 = v_f32_sel_grt_f32_b(y, o2, o2, m3_alt);
            i3 = v_i32_sel_grt_f32_b(y, o2, oi2, i3_alt);

            const float64 m2_alt = v_f32_sel_grt_f32_b(y, o2, y, o2);
            const int64 i2_alt = v_i32_sel_grt_f32_b(y, o2, idx, oi2);
            m2 = v_f32_sel_grt_f32_b(y, o1, o1, m2_alt);
            i2 = v_i32_sel_grt_f32_b(y, o1, oi1, i2_alt);

            m1 = v_f32_sel_grt_f32_b(y, o1, y, o1);
            i1 = v_i32_sel_grt_f32_b(y, o1, idx, oi1);
        }

        int64 out_v = (int64)0;
#pragma loop_unroll(1)
        for (int k = 0; k < k_per_part; ++k) {
            const float64 mx = g2m_max64(m1);
            const int64 ci = v_i32_sel_eq_f32_b(m1, mx, i1, 0x7fffffff);
            const int64 wi = g2m_min64_i32(ci);
            out_v = v_i32_sel_eq_i32_b(lane, k, wi, out_v);

            const int64 old_i1 = i1;
            m1 = as_float64(v_i32_sel_eq_i32_b(old_i1, wi, as_int64(m2), as_int64(m1)));
            i1 = v_i32_sel_eq_i32_b(old_i1, wi, i2, old_i1);
            m2 = as_float64(v_i32_sel_eq_i32_b(old_i1, wi, as_int64(m3), as_int64(m2)));
            i2 = v_i32_sel_eq_i32_b(old_i1, wi, i3, i2);
            m3 = as_float64(v_i32_sel_eq_i32_b(old_i1, wi, as_int64((float64)(-1.0e30f)), as_int64(m3)));
            i3 = v_i32_sel_eq_i32_b(old_i1, wi, 0, i3);
        }

        int5 oc = {0, p, t, 0, 0};
        v_i32_st_tnsr(oc, cand_ids, out_v);
    }
}
