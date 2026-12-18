// DSV4.1f Direct FP8_143 MME Indexer 128-Wide BF16->F32 ReLU*iw_eff*k_scale Head Reduction.
// Reads BF16 dot-product tiles from SRAM (from iq_f8 @ ik_f8^T), accumulates ReLU * (iw * q_scale) in F32,
// de-interleaves ONCE via g2m_eo_to_nat, multiplies by per-key k_scale[j_loc], and stores F32 scores to HBM!
// Table-free (0 LOOKUP, 0 CALC_FP_SPECIAL), 0 VLM spills.
//
// Tensors (TPC dim 0 fastest):
//   0: dots_bf16 bf16 [TILE_N, 32, TW]     (SRAM output of Direct FP8 MME iq_f8 @ ik_f8^T in BF16)
//   1: iw_eff    f32  [32, T_full]         (HBM: iw * q_scale)
//   2: pos_buf   i32  [1 or T_full]        (HBM)
//   3: cand_cnt  i32  [64, T_full]         (HBM; used only when is_pruned != 0)
//   4: scores    f32  [max_cmp_pad, T_full](HBM)
//   5: k_scale   f32  [65536]              (HBM: per-key F32 exact scale for active 64K segment)
// Index space: [(TILE_N / 128) * TW].
// Params: t_base, k_base, ratio (2 or 1), is_prefill (0 or 1), is_pruned (0 or 1 or 2).
#include "g2m_math_gaudi2.h"

__local__ float iw_loc[32];

void main(tensor dots_bf16, tensor iw_eff, tensor pos_buf, tensor cand_cnt, tensor scores, tensor k_scale,
          int t_base, int k_base, int ratio, int is_prefill, int is_pruned)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int tile_n = get_dim_size(dots_bf16, 0);
    const int nv = tile_n >> 7;
    const int T_full = get_dim_size(iw_eff, 1);
    const int wrap_64k = (get_dim_size(scores, 0) == 65536);

    const int multi = (!is_prefill) && (get_dim_size(pos_buf, 0) > 1);
    int5 pc = {0, 0, 0, 0, 0};
    const int start_pos = multi ? 0 : s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
    const int end_pos = start_pos + T_full;
    const int cmp_len_base = (ratio == 2) ? (end_pos >> 1) : end_pos;

    const int64 lane_id = (int64)read_lane_id_4b_b();
    int cached_t = -1;
    int cached_N_eff = 0;

    int wt = start[0] / nv;
    int v = start[0] - wt * nv;
    for (int idx = start[0]; idx < end[0]; ++idx) {
        const int t = (is_pruned == 2) ? (t_base + (wt >> 1)) : (t_base + wt);
        const int eff_k_base = (is_pruned == 2) ? (k_base + ((wt & 1) << 13)) : k_base;

        if (t != cached_t) {
            cached_t = t;
            int cmp_len = cmp_len_base;
            if (multi) {
                int5 ptc = {t, 0, 0, 0, 0};
                const int pt = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf)) + 1;
                cmp_len = (ratio == 2) ? (pt >> 1) : pt;
            }
            const int clen = is_prefill ? ((ratio == 2) ? ((start_pos + t + 1) >> 1) : (start_pos + t + 1)) : cmp_len;
            int N_eff = clen;
            if (clen > 0 && is_pruned != 0) {
                int5 cc = {0, t, 0, 0, 0};
                const int nb = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_cnt));
                N_eff = (nb > 0) ? (((nb - 1) << 3) + (((clen - 1) & 7) + 1)) : 0;
            }
            cached_N_eff = N_eff;
            if (N_eff > 0) {
#pragma loop_unroll(8)
                for (int h = 0; h < 32; ++h) {
                    int5 wc = {h, t, 0, 0, 0};
                    iw_loc[h] = s_f32_ld_g((__global__ float*)gen_addr(wc, iw_eff));
                }
            }
        }

        const int N_eff = cached_N_eff;
        const int j0 = eff_k_base + (v << 7);
        if (j0 < N_eff) {
            const int dv = v << 7;
            float64 ae0 = (float64)0.0f, ao0 = (float64)0.0f;
            float64 ae1 = (float64)0.0f, ao1 = (float64)0.0f;
            float64 ae2 = (float64)0.0f, ao2 = (float64)0.0f;
            float64 ae3 = (float64)0.0f, ao3 = (float64)0.0f;
            const bfloat128 z_bf = (bfloat128)0;
#pragma loop_unroll(2)
            for (int h = 0; h < 32; h += 4) {
                int5 dc0 = {dv, h + 0, wt, 0, 0};
                int5 dc1 = {dv, h + 1, wt, 0, 0};
                int5 dc2 = {dv, h + 2, wt, 0, 0};
                int5 dc3 = {dv, h + 3, wt, 0, 0};
                const bfloat128 r0 = v_bf16_ld_tnsr_b(dc0, dots_bf16, SW_L0CS);
                const bfloat128 r1 = v_bf16_ld_tnsr_b(dc1, dots_bf16, SW_L0CS);
                const bfloat128 r2 = v_bf16_ld_tnsr_b(dc2, dots_bf16, SW_L0CS);
                const bfloat128 r3 = v_bf16_ld_tnsr_b(dc3, dots_bf16, SW_L0CS);
                const bfloat128 b0 = v_bf16_max_b(r0, z_bf);
                const bfloat128 b1 = v_bf16_max_b(r1, z_bf);
                const bfloat128 b2 = v_bf16_max_b(r2, z_bf);
                const bfloat128 b3 = v_bf16_max_b(r3, z_bf);
                const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(b0);
                const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(b1);
                const float64_pair_t p2 = v_convert_bf16_to_f32_all_b(b2);
                const float64_pair_t p3 = v_convert_bf16_to_f32_all_b(b3);
                const float w0 = iw_loc[h + 0];
                const float w1 = iw_loc[h + 1];
                const float w2 = iw_loc[h + 2];
                const float w3 = iw_loc[h + 3];
                ae0 = v_f32_mac_b(p0.v1, w0, ae0);
                ao0 = v_f32_mac_b(p0.v2, w0, ao0);
                ae1 = v_f32_mac_b(p1.v1, w1, ae1);
                ao1 = v_f32_mac_b(p1.v2, w1, ao1);
                ae2 = v_f32_mac_b(p2.v1, w2, ae2);
                ao2 = v_f32_mac_b(p2.v2, w2, ao2);
                ae3 = v_f32_mac_b(p3.v1, w3, ae3);
                ao3 = v_f32_mac_b(p3.v2, w3, ao3);
            }
            const float64 acc_e = (ae0 + ae1) + (ae2 + ae3);
            const float64 acc_o = (ao0 + ao1) + (ao2 + ao3);
            const float64_pair_t nat = g2m_eo_to_nat(acc_e, acc_o);

            const int j_seg = j0 & 65535;
            int5 ksc = {j_seg, 0, 0, 0, 0};
            const float64 ks_lo = v_f32_ld_tnsr_b(ksc, k_scale, SW_L0CS);
            ksc[0] = j_seg + 64;
            const float64 ks_hi = v_f32_ld_tnsr_b(ksc, k_scale, SW_L0CS);

            const float64 s_lo = v_f32_sel_less_i32_b(lane_id + j0,        N_eff, nat.v1 * ks_lo, (float64)(-1.0e30f));
            const float64 s_hi = v_f32_sel_less_i32_b(lane_id + (j0 + 64), N_eff, nat.v2 * ks_hi, (float64)(-1.0e30f));

            const int j_loc = wrap_64k ? j_seg : j0;
            int5 sc = {j_loc, t, 0, 0, 0};
            v_f32_st_tnsr(sc, scores, s_lo);
            sc[0] = j_loc + 64;
            v_f32_st_tnsr(sc, scores, s_hi);
        }

        if (++v == nv) {
            v = 0;
            ++wt;
        }
    }
}
