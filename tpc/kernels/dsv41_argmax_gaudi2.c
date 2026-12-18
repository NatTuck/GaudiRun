// DSV4.1f 24-TPC parallel argmax (and optional strided sparse top-K) over logits f32 [V, T] (V = 129280, ties broken by lowest index, table-free).
// Tensors (TPC dim 0 fastest):
//   logits   f32 [V, T]
//   max_val  f32 [64, 24, T]   (lane 0 = slice max; when k_part=(V_packed>>24)&63 > 0, lanes 1..k_part = sorted top-k_part vals)
//   max_idx  i32 [64, 24, T]   (lane 0 = slice argmax; when k_part > 0, lanes 1..k_part = sorted top-k_part global token IDs)
// Index space: [24 * T]. Params: V_packed = V | (k_part << 24) (k_part=0: fast argmax-only; 1..63: top-k_part per strided slice), vocab_offset.
#include "g2m_math_gaudi2.h"

void main(tensor logits, tensor max_val, tensor max_idx, int V_packed, int vocab_offset)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int k_part = (V_packed >> 24) & 63;
    const int V = V_packed & 0xffffff;
    const int nch = (V + 63) >> 6;
    const int64 lane = (int64)read_lane_id_4b_b();
    const int64 v_off64 = (int64)vocab_offset;

    if (k_part > 0) {
        const int nvec = V >> 6;
        for (int pp = start[0]; pp < end[0]; ++pp) {
            const int t = pp / 24;
            const int p = pp - t * 24;
            float64 m1 = (float64)(-1.0e30f);
            float64 m2 = (float64)(-1.0e30f);
            float64 m3 = (float64)(-1.0e30f);
            int64 i1 = (int64)0x7fffffff;
            int64 i2 = (int64)0x7fffffff;
            int64 i3 = (int64)0x7fffffff;

            int5 lc = {0, t, 0, 0, 0};
#pragma loop_unroll(1)
            for (int v = p; v < nvec; v += 24) {
                const int b0 = v << 6;
                lc[0] = b0;
                const float64 y = v_f32_ld_tnsr_b(lc, logits, SW_L0CS);
                const int64 idx = lane + b0 + v_off64;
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

            float64 out_v = (float64)(-1.0e30f);
            int64 out_i = (int64)(-1);
#pragma loop_unroll(1)
            for (int k = 0; k < k_part; ++k) {
                const float64 mx = g2m_max64(m1);
                const int64 ci = v_i32_sel_eq_f32_b(m1, mx, i1, 0x7fffffff);
                const int64 wi = g2m_min64_i32(ci);
                if (k == 0) {
                    out_v = v_f32_sel_eq_i32_b(lane, 0, mx, out_v);
                    out_i = v_i32_sel_eq_i32_b(lane, 0, wi, out_i);
                }
                out_v = v_f32_sel_eq_i32_b(lane, k + 1, mx, out_v);
                out_i = v_i32_sel_eq_i32_b(lane, k + 1, wi, out_i);

                const int64 old_i1 = i1;
                m1 = as_float64(v_i32_sel_eq_i32_b(old_i1, wi, as_int64(m2), as_int64(m1)));
                i1 = v_i32_sel_eq_i32_b(old_i1, wi, i2, old_i1);
                m2 = as_float64(v_i32_sel_eq_i32_b(old_i1, wi, as_int64(m3), as_int64(m2)));
                i2 = v_i32_sel_eq_i32_b(old_i1, wi, i3, i2);
                m3 = as_float64(v_i32_sel_eq_i32_b(old_i1, wi, as_int64((float64)(-1.0e30f)), as_int64(m3)));
                i3 = v_i32_sel_eq_i32_b(old_i1, wi, 0x7fffffff, i3);
            }

            int5 oc = {0, p, t, 0, 0};
            v_f32_st_tnsr(oc, max_val, out_v);
            v_i32_st_tnsr(oc, max_idx, out_i);
        }
        return;
    }

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp / 24;
        const int p = pp - t * 24;
        const int ch0 = (nch * p) / 24;
        const int ch1 = (nch * (p + 1)) / 24;
        float64 bv = -1.0e30f;
        int64 bi = 0x7fffffff;

        int ch = ch0;
        const int fast_end = ch1 - 4;
        for (; ch <= fast_end && ((ch + 4) << 6) <= V; ch += 4) {
            const int b = ch << 6;
            int5 c0 = {b, t, 0, 0, 0};
            int5 c1 = {b + 64, t, 0, 0, 0};
            int5 c2 = {b + 128, t, 0, 0, 0};
            int5 c3 = {b + 192, t, 0, 0, 0};
            const float64 y0 = v_f32_ld_tnsr_b(c0, logits);
            const float64 y1 = v_f32_ld_tnsr_b(c1, logits);
            const float64 y2 = v_f32_ld_tnsr_b(c2, logits);
            const float64 y3 = v_f32_ld_tnsr_b(c3, logits);
            const int64 i0 = lane + b + v_off64, i1 = lane + (b + 64) + v_off64;
            const int64 i2 = lane + (b + 128) + v_off64, i3 = lane + (b + 192) + v_off64;
            const float64 ov0 = bv; bv = v_f32_sel_grt_f32_b(y0, ov0, y0, ov0); bi = v_i32_sel_grt_f32_b(y0, ov0, i0, bi);
            const float64 ov1 = bv; bv = v_f32_sel_grt_f32_b(y1, ov1, y1, ov1); bi = v_i32_sel_grt_f32_b(y1, ov1, i1, bi);
            const float64 ov2 = bv; bv = v_f32_sel_grt_f32_b(y2, ov2, y2, ov2); bi = v_i32_sel_grt_f32_b(y2, ov2, i2, bi);
            const float64 ov3 = bv; bv = v_f32_sel_grt_f32_b(y3, ov3, y3, ov3); bi = v_i32_sel_grt_f32_b(y3, ov3, i3, bi);
        }
        for (; ch < ch1; ++ch) {
            const int b = ch << 6;
            int5 c0 = {b, t, 0, 0, 0};
            const float64 y0 = v_f32_ld_tnsr_b(c0, logits);
            const int64 idx = lane + b;
            const float64 ym = v_f32_sel_less_i32_b(idx, V, y0, -1.0e30f);
            const float64 ov = bv;
            bv = v_f32_sel_grt_f32_b(ym, ov, ym, ov);
            bi = v_i32_sel_grt_f32_b(ym, ov, idx + v_off64, bi);
        }

        const float64 mv = g2m_max64(bv);
        const int64 ci = v_i32_sel_eq_f32_b(bv, mv, bi, 0x7fffffff);
        const int64 mi = g2m_min64_i32(ci);
        int5 oc = {0, p, t, 0, 0};
        v_f32_st_tnsr(oc, max_val, mv);
        v_i32_st_tnsr(oc, max_idx, mi);
    }
}
