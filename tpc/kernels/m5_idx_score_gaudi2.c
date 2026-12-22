// SPDX-License-Identifier: Apache-2.0
// Mistral 5 DSA Lightning Indexer causal token scorer (LUT-free, Direct-safe, outputs monotonic u16 ord16 directly).
//   s(j, t) = (off_k + j <= pos0 + t) ? sum_{h=0..3} (iw[h, t] * weights_scale) * relu(scores_4h[j, h, t]) : -1e30f
//   out_ord16[j, t] = g2m_f32_to_ord_u16(s(j, t))  (in [1..65535])
// For T <= 4 (decode) also emits the 128-key Tile-Max summary out_tile_max[S/128, T] (1/128 the size of ord_u16)
// so the top-2048 radix passes can prune dead tiles with a single scalar compare. For T > 4 (prefill T=32) the
// tile-max summary is skipped (clean P5.0 inner loop, no SW_L0CS) to keep the score kernel at its 15.3 ms floor.
// Reads iw directly from ikw[128..131, t] (zero slice copy!).
// Tensors (dim 0 fastest):
//   scores_4h    f32  [S, 4, T]   (S % 128 == 0)
//   ikw          bf16 [132, T]
//   pos0         i32  [1]
//   out_ord16    u16  [S, T]
//   out_tile_max u16  [S / 128, T]
// Scalar params:
//   SRF 0: weights_scale (float, 128^-0.5 * 4^-0.5 = 0.04419417382415922f).
//   SRF 1: off_k (int, global key start offset for segmented >65536 contexts).
// Index space: [S / 128, T].
#include "m5_math_gaudi2.h"

void main(tensor scores_4h, tensor ikw, tensor pos0, tensor out_ord16, tensor out_tile_max,
          float weights_scale, int off_k)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    const int64 lanes = (int64)read_lane_id_4b_b();
    const int T_dim = get_dim_size(out_ord16, 1);

    if (T_dim <= 4) {
        // Decode (T <= 4): emit BOTH out_ord16 and the 128-key tile-max summary.
        // u16_lanes = [0, 1, ..., 127] (v1 -> lanes 0..63, v2 -> lanes 64..127 under SW_LINEAR).
        const ushort128 u16_lanes = convert_uint128_to_ushort128((uint128){(uint64)lanes, (uint64)lanes + 64u}, SW_LINEAR);

        for (int t = start[1]; t < end[1]; ++t) {
            const int lim = p0 + t + 1;
            int5 wc = {128, t, 0, 0, 0};
            const float64 w0 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale); wc[0] = 129;
            const float64 w1 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale); wc[0] = 130;
            const float64 w2 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale); wc[0] = 131;
            const float64 w3 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale);

            ushort128 tm_v = (ushort128)0;
            int k_loc = 0;

            for (int sg = start[0]; sg < end[0]; ++sg) {
                const int j0 = sg << 7;
                const int64 jidx0 = lanes + (off_k + j0);
                const int64 jidx1 = lanes + (off_k + j0 + 64);

                int5 sc0 = {j0, 0, t, 0, 0};
                float64 acc0 = v_f32_max_b(v_f32_ld_tnsr_b(sc0, scores_4h, SW_L0CS), 0.0f) * w0;
                sc0[1] = 1; acc0 = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b(sc0, scores_4h, SW_L0CS), 0.0f), w1, acc0);
                sc0[1] = 2; acc0 = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b(sc0, scores_4h, SW_L0CS), 0.0f), w2, acc0);
                sc0[1] = 3; acc0 = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b(sc0, scores_4h, SW_L0CS), 0.0f), w3, acc0);
                const float64 m0 = v_f32_sel_less_i32_b(jidx0, lim, acc0, -1.0e30f);

                int5 sc1 = {j0 + 64, 0, t, 0, 0};
                float64 acc1 = v_f32_max_b(v_f32_ld_tnsr_b(sc1, scores_4h, SW_L0CS), 0.0f) * w0;
                sc1[1] = 1; acc1 = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b(sc1, scores_4h, SW_L0CS), 0.0f), w1, acc1);
                sc1[1] = 2; acc1 = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b(sc1, scores_4h, SW_L0CS), 0.0f), w2, acc1);
                sc1[1] = 3; acc1 = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b(sc1, scores_4h, SW_L0CS), 0.0f), w3, acc1);
                const float64 m1 = v_f32_sel_less_i32_b(jidx1, lim, acc1, -1.0e30f);

                const uint64 o0 = g2m_f32_to_ord_u16(m0);
                const uint64 o1 = g2m_f32_to_ord_u16(m1);
                const ushort128 pk = convert_uint128_to_ushort128((uint128){o0, o1}, SW_LINEAR);

                int5 oc = {j0, t, 0, 0, 0};
                v_u16_st_tnsr(oc, out_ord16, pk);

                // 128-key tile max (ord16 values are in [1..65535], so signed i32 max is exact).
                const int64 mx_v = g2m_max64_i32(v_i32_max_b((int64)o0, (int64)o1));
                const ushort128 mx16 = convert_uint128_to_ushort128((uint128){as_uint64(mx_v), as_uint64(mx_v)}, SW_LINEAR);
                tm_v = v_u16_sel_eq_u16_b(u16_lanes, (unsigned short)(k_loc & 127), mx16, tm_v);
                ++k_loc;

                if ((k_loc & 127) == 0 || sg + 1 == end[0]) {
                    const int n_emit = ((k_loc - 1) & 127) + 1;
                    int5 mc = {sg + 1 - n_emit, t, 0, 0, 0};
                    v_bf16_st_tnsr_partial(mc, out_tile_max, *((const bfloat128*)&tm_v), n_emit - 1, 0);
                    tm_v = (ushort128)0;
                }
            }
        }
    } else {
        // Prefill (T > 4, e.g. T=32): emit ONLY out_ord16 with the clean P5.0 inner loop
        // (no tile-max reduction, no SW_L0CS on scores_4h).
        for (int t = start[1]; t < end[1]; ++t) {
            const int lim = p0 + t + 1;
            int5 wc = {128, t, 0, 0, 0};
            const float64 w0 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale); wc[0] = 129;
            const float64 w1 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale); wc[0] = 130;
            const float64 w2 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale); wc[0] = 131;
            const float64 w3 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale);

            for (int sg = start[0]; sg < end[0]; ++sg) {
                const int j0 = sg << 7;
                const int64 jidx0 = lanes + (off_k + j0);
                const int64 jidx1 = lanes + (off_k + j0 + 64);

                int5 sc0 = {j0, 0, t, 0, 0};
                float64 acc0 = v_f32_max_b(v_f32_ld_tnsr_b(sc0, scores_4h), 0.0f) * w0;
                sc0[1] = 1; acc0 = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b(sc0, scores_4h), 0.0f), w1, acc0);
                sc0[1] = 2; acc0 = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b(sc0, scores_4h), 0.0f), w2, acc0);
                sc0[1] = 3; acc0 = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b(sc0, scores_4h), 0.0f), w3, acc0);
                const float64 m0 = v_f32_sel_less_i32_b(jidx0, lim, acc0, -1.0e30f);

                int5 sc1 = {j0 + 64, 0, t, 0, 0};
                float64 acc1 = v_f32_max_b(v_f32_ld_tnsr_b(sc1, scores_4h), 0.0f) * w0;
                sc1[1] = 1; acc1 = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b(sc1, scores_4h), 0.0f), w1, acc1);
                sc1[1] = 2; acc1 = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b(sc1, scores_4h), 0.0f), w2, acc1);
                sc1[1] = 3; acc1 = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b(sc1, scores_4h), 0.0f), w3, acc1);
                const float64 m1 = v_f32_sel_less_i32_b(jidx1, lim, acc1, -1.0e30f);

                const uint64 o0 = g2m_f32_to_ord_u16(m0);
                const uint64 o1 = g2m_f32_to_ord_u16(m1);
                const ushort128 pk = convert_uint128_to_ushort128((uint128){o0, o1}, SW_LINEAR);

                int5 oc = {j0, t, 0, 0, 0};
                v_u16_st_tnsr(oc, out_ord16, pk);
            }
        }
    }
}
