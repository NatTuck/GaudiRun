// DFly2-B6 64-Wide SIMD Batched Uncorrected-Logit Top-K Candidate Selector (zero sort, zero spills!).
// Splits V=129280 (= 2020 * 64 = 4 * 505 * 64) into 4 chunks x 64 interleaved mod-64 lanes:
//   keep_top2 == 0 -> K_cand = 256 (top-1 per lane per chunk, 1 single HBM pass!)
//   keep_top2 == 1 -> K_cand = 512 (top-2 per lane per chunk, 1 single HBM pass!)
// Processes ONLY predicted slots s = 0..4 (rows b*6 + s + 1 of logits [129280, 6*B], skipping anchor slot 0).
//
// Tensors (TPC dim 0 fastest):
//   logits   f32 [129280, 6 * B]
//   cand_ids i32 [K_cand, 5, B]     (K_cand = 256 if keep_top2==0 else 512)
// Index space: [4 * 5 * B] = [20 * B] split across 24 TPCs. Params: V (129280), keep_top2 (0 or 1).
#include "g2m_math_gaudi2.h"

void main(tensor logits, tensor cand_ids, int V, int keep_top2)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int nvec = V >> 6;         // 2020
    const int per_ch = nvec >> 2;    // 505
    const int64 lane = (int64)read_lane_id_4b_b();

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int bs = pp >> 2;
        const int ch = pp & 3;
        const int b = bs / 5;
        const int s = bs - b * 5;
        const int row = b * 6 + s + 1;
        const int v0 = ch * per_ch;
        const int v1 = (ch == 3) ? nvec : (v0 + per_ch);

        if (!keep_top2) {
            float64 m1 = (float64)(-1.0e30f);
            int64 i1 = (int64)0;
            int v = v0;
#pragma loop_unroll(1)
            for (; v + 4 <= v1; v += 4) {
                const int b0 = v << 6;
                int5 c0 = {b0,       row, 0, 0, 0};
                int5 c1 = {b0 + 64,  row, 0, 0, 0};
                int5 c2 = {b0 + 128, row, 0, 0, 0};
                int5 c3 = {b0 + 192, row, 0, 0, 0};
                const float64 y0 = v_f32_ld_tnsr_b(c0, logits, SW_L0CS);
                const float64 y1 = v_f32_ld_tnsr_b(c1, logits, SW_L0CS);
                const float64 y2 = v_f32_ld_tnsr_b(c2, logits, SW_L0CS);
                const float64 y3 = v_f32_ld_tnsr_b(c3, logits, SW_L0CS);
                const int64 idx0 = lane + b0;
                const int64 idx1 = lane + (b0 + 64);
                const int64 idx2 = lane + (b0 + 128);
                const int64 idx3 = lane + (b0 + 192);
                const float64 o0 = m1; m1 = v_f32_sel_grt_f32_b(y0, o0, y0, o0); i1 = v_i32_sel_grt_f32_b(y0, o0, idx0, i1);
                const float64 o1 = m1; m1 = v_f32_sel_grt_f32_b(y1, o1, y1, o1); i1 = v_i32_sel_grt_f32_b(y1, o1, idx1, i1);
                const float64 o2 = m1; m1 = v_f32_sel_grt_f32_b(y2, o2, y2, o2); i1 = v_i32_sel_grt_f32_b(y2, o2, idx2, i1);
                const float64 o3 = m1; m1 = v_f32_sel_grt_f32_b(y3, o3, y3, o3); i1 = v_i32_sel_grt_f32_b(y3, o3, idx3, i1);
            }
            for (; v < v1; ++v) {
                const int b0 = v << 6;
                int5 c0 = {b0, row, 0, 0, 0};
                const float64 y0 = v_f32_ld_tnsr_b(c0, logits, SW_L0CS);
                const int64 idx0 = lane + b0;
                const float64 o0 = m1;
                m1 = v_f32_sel_grt_f32_b(y0, o0, y0, o0);
                i1 = v_i32_sel_grt_f32_b(y0, o0, idx0, i1);
            }
            int5 oc = {ch << 6, s, b, 0, 0};
            v_i32_st_tnsr(oc, cand_ids, i1);
        } else {
            float64 m1 = (float64)(-1.0e30f), m2 = (float64)(-1.0e30f);
            int64 i1 = (int64)0, i2 = (int64)0;
#pragma loop_unroll(1)
            for (int v = v0; v < v1; ++v) {
                const int b0 = v << 6;
                int5 c0 = {b0, row, 0, 0, 0};
                const float64 y = v_f32_ld_tnsr_b(c0, logits, SW_L0CS);
                const int64 idx = lane + b0;
                const float64 o1 = m1, o2 = m2;
                const int64 oi1 = i1, oi2 = i2;
                const float64 m2_alt = v_f32_sel_grt_f32_b(y, o2, y, o2);
                const int64 i2_alt = v_i32_sel_grt_f32_b(y, o2, idx, oi2);
                m2 = v_f32_sel_grt_f32_b(y, o1, o1, m2_alt);
                i2 = v_i32_sel_grt_f32_b(y, o1, oi1, i2_alt);
                m1 = v_f32_sel_grt_f32_b(y, o1, y, o1);
                i1 = v_i32_sel_grt_f32_b(y, o1, idx, oi1);
            }
            int5 oc = {ch << 6, s, b, 0, 0};
            v_i32_st_tnsr(oc, cand_ids, i1);
            oc[0] = (4 + ch) << 6;
            v_i32_st_tnsr(oc, cand_ids, i2);
        }
    }
}
