// DSV4.1f 24-TPC Ultra-Fast BF16 v_bf16_mac_acc32 Hyper-Connections Projection + Load-Balanced rrms!
// Reads pre-converted natural BF16 hc_fn [20480, 24] (0.96 MiB = 0.5x F32 BW, SW_L0CS keeps h hot in L0)
// and computes dot_f32(h[:, t], hc_fn[:, r]) via single-cycle 128-wide v_bf16_mac_acc32_b (0 VLM spills!).
// Load-balanced rrms: only TPCs r in [0..m_cnt-1] compute rrms[t0 + r] in the SAME pass over h and write
// mixes[24, t0 + r], which dsv41_hc_sinkhorn_only auto-detects via get_dim_size(mixes, 0) > 24!
//
// Tensors (TPC dim 0 fastest):
//   0: h       bf16 [20480, T]    (contiguous alias of h [5120, 4, T])
//   1: hc_fn   bf16 [20480, 24]   (natural BF16 hc_{attn,ffn}.fn already resident in HBM)
//   2: mixes   f32  [32, T]       ([0..23, t] = raw dot, [24, t] = rrms[t])
// Index space: [24 * ((T + 5) / 6)]. Params: eps (1e-20f).
#include "g2m_math_gaudi2.h"

static inline float64 hc_bf16_sum64_4(float64 v, uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    v += v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    v += v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    v += v_f32_mov_group_b(v, 0xffffffff, 63, 0);
    v += v_f32_shuffle_b(v, sh4, 0, v);
    v += v_f32_shuffle_b(v, sh2, 0, v);
    v += v_f32_shuffle_b(v, sh1, 0, v);
    return v;
}

void main(tensor h, tensor hc_fn, tensor mixes, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(hc_fn, 0);   // 20480
    const int T = get_dim_size(h, 1);
    const int NT = D >> 7;                  // 160 tiles of 128 BF16
    const int n_tb = (T + 5) / 6;
    const float inv_d = g2m_srecip((float)D);

    const uint64 lanes = read_lane_id_4b_b();
    const uint64 ul = lanes & 7;
    const uint64 g1_bit = (lanes & 8) << 2;
    const uint64 u1 = ((ul ^ 1) | g1_bit | 0x80) * 0x01010101;
    const uint64 u2 = ((ul ^ 2) | g1_bit | 0x80) * 0x01010101;
    const uint64 u4 = ((ul ^ 4) | g1_bit | 0x80) * 0x01010101;
    const uchar256 sh1 = *((uchar256*)&u1);
    const uchar256 sh2 = *((uchar256*)&u2);
    const uchar256 sh4 = *((uchar256*)&u4);

    int r = start[0] / n_tb;
    int tb = start[0] - r * n_tb;
    for (int pp = start[0]; pp < end[0]; ++pp) {
        if (r >= 24) break;
        const int t0 = tb * 6;
        const int m_cnt = (T - t0 >= 6) ? 6 : (T - t0);
        if (m_cnt <= 0) { if (++tb == n_tb) { tb = 0; ++r; } continue; }

        if (m_cnt == 1) {
            float128 a0 = {0}, a1 = {0};
            float128 sq0 = {0}, sq1 = {0};
            const int do_rrms = (r == 0);
            int5 iw0 = {0, r, 0, 0, 0}, iw1 = {128, r, 0, 0, 0};
            int5 ix0 = {0, t0, 0, 0, 0}, ix1 = {128, t0, 0, 0, 0};
            if (!do_rrms) {
#pragma loop_unroll(1)
                for (int ti = 0; ti < NT; ti += 2) {
                    const bfloat128 w0 = v_bf16_ld_tnsr_b(iw0, hc_fn, SW_L0CS); iw0[0] += 256;
                    const bfloat128 w1 = v_bf16_ld_tnsr_b(iw1, hc_fn, SW_L0CS); iw1[0] += 256;
                    const bfloat128 x0 = v_bf16_ld_tnsr_b(ix0, h); ix0[0] += 256;
                    const bfloat128 x1 = v_bf16_ld_tnsr_b(ix1, h); ix1[0] += 256;
                    a0 = v_bf16_mac_acc32_b(x0, w0, a0, (e_no_negation) << 1);
                    a1 = v_bf16_mac_acc32_b(x1, w1, a1, (e_no_negation) << 1);
                }
            } else {
#pragma loop_unroll(1)
                for (int ti = 0; ti < NT; ti += 2) {
                    const bfloat128 w0 = v_bf16_ld_tnsr_b(iw0, hc_fn, SW_L0CS); iw0[0] += 256;
                    const bfloat128 w1 = v_bf16_ld_tnsr_b(iw1, hc_fn, SW_L0CS); iw1[0] += 256;
                    const bfloat128 x0 = v_bf16_ld_tnsr_b(ix0, h); ix0[0] += 256;
                    const bfloat128 x1 = v_bf16_ld_tnsr_b(ix1, h); ix1[0] += 256;
                    a0 = v_bf16_mac_acc32_b(x0, w0, a0, (e_no_negation) << 1);
                    a1 = v_bf16_mac_acc32_b(x1, w1, a1, (e_no_negation) << 1);
                    sq0 = v_bf16_mac_acc32_b(x0, x0, sq0, (e_no_negation) << 1);
                    sq1 = v_bf16_mac_acc32_b(x1, x1, sq1, (e_no_negation) << 1);
                }
            }
            const float64 dv = hc_bf16_sum64_4((a0.v1 + a1.v1) + (a0.v2 + a1.v2), sh1, sh2, sh4);
            int5 oc = {r, t0, 0, 0, 0};
            v_f32_st_tnsr_partial(oc, mixes, dv, 0, 0);
            if (do_rrms) {
                const float64 sv = hc_bf16_sum64_4((sq0.v1 + sq1.v1) + (sq0.v2 + sq1.v2), sh1, sh2, sh4);
                oc[0] = 24;
                v_f32_st_tnsr_partial(oc, mixes, g2m_rsqrt(sv * inv_d + eps), 0, 0);
            }
        } else if (m_cnt <= 3) {
            const int t1 = (m_cnt >= 2) ? (t0 + 1) : t0;
            const int t2 = (m_cnt >= 3) ? (t0 + 2) : t0;
            const int do_rrms = (r < m_cnt);
            const bool is_r1 = (r == 1), is_r2 = (r == 2);
            float128 a0 = {0}, a1 = {0}, a2 = {0};
            float128 sq = {0};
            int5 iw = {0, r, 0, 0, 0};
            int5 ix0 = {0, t0, 0, 0, 0}, ix1 = {0, t1, 0, 0, 0}, ix2 = {0, t2, 0, 0, 0};
#pragma loop_unroll(1)
            for (int ti = 0; ti < NT; ++ti) {
                const bfloat128 w = v_bf16_ld_tnsr_b(iw, hc_fn, SW_L0CS); iw[0] += 128;
                const bfloat128 x0 = v_bf16_ld_tnsr_b(ix0, h); ix0[0] += 128;
                const bfloat128 x1 = v_bf16_ld_tnsr_b(ix1, h); ix1[0] += 128;
                a0 = v_bf16_mac_acc32_b(x0, w, a0, (e_no_negation) << 1);
                a1 = v_bf16_mac_acc32_b(x1, w, a1, (e_no_negation) << 1);
                bfloat128 x2 = x0;
                if (m_cnt >= 3) {
                    x2 = v_bf16_ld_tnsr_b(ix2, h); ix2[0] += 128;
                    a2 = v_bf16_mac_acc32_b(x2, w, a2, (e_no_negation) << 1);
                }
                if (do_rrms) {
                    bfloat128 xr = x0;
                    xr = v_bf16_mov_b(x1, 0, xr, is_r1, 0);
                    xr = v_bf16_mov_b(x2, 0, xr, is_r2, 0);
                    sq = v_bf16_mac_acc32_b(xr, xr, sq, (e_no_negation) << 1);
                }
            }
            int5 oc = {r, t0, 0, 0, 0};
            v_f32_st_tnsr_partial(oc, mixes, hc_bf16_sum64_4(a0.v1 + a0.v2, sh1, sh2, sh4), 0, 0);
            if (m_cnt >= 2) { oc[1] = t1; v_f32_st_tnsr_partial(oc, mixes, hc_bf16_sum64_4(a1.v1 + a1.v2, sh1, sh2, sh4), 0, 0); }
            if (m_cnt >= 3) { oc[1] = t2; v_f32_st_tnsr_partial(oc, mixes, hc_bf16_sum64_4(a2.v1 + a2.v2, sh1, sh2, sh4), 0, 0); }
            if (do_rrms) {
                oc[0] = 24; oc[1] = t0 + r;
                v_f32_st_tnsr_partial(oc, mixes, g2m_rsqrt(hc_bf16_sum64_4(sq.v1 + sq.v2, sh1, sh2, sh4) * inv_d + eps), 0, 0);
            }
        } else {
            // 4..6 tokens (exact match for C1 K=6, draft K=5, wide K=8/12 -> 0 VLM spills!)
            // Software-pipelined w + batch-6 x0..x5 HBM MLP + zero-reload rrms (eliminates 458 us r=0..5 skew!)
            const int t1 = t0 + 1, t2 = t0 + 2, t3 = t0 + 3;
            const int t4 = (m_cnt >= 5) ? (t0 + 4) : t3;
            const int t5 = (m_cnt >= 6) ? (t0 + 5) : t4;
            const int do_rrms = (r < m_cnt);
            float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0}, a4 = {0}, a5 = {0};
            float128 sq = {0};
            int5 iw = {0, r, 0, 0, 0};
            int5 ix0 = {0, t0, 0, 0, 0}, ix1 = {0, t1, 0, 0, 0}, ix2 = {0, t2, 0, 0, 0};
            int5 ix3 = {0, t3, 0, 0, 0}, ix4 = {0, t4, 0, 0, 0}, ix5 = {0, t5, 0, 0, 0};
            bfloat128 w = v_bf16_ld_tnsr_b(iw, hc_fn, SW_L0CS); iw[0] += 128;
            if (!do_rrms) {
#pragma loop_unroll(1)
                for (int ti = 0; ti < NT - 1; ++ti) {
                    const bfloat128 x0 = v_bf16_ld_tnsr_b(ix0, h); ix0[0] += 128;
                    const bfloat128 x1 = v_bf16_ld_tnsr_b(ix1, h); ix1[0] += 128;
                    const bfloat128 x2 = v_bf16_ld_tnsr_b(ix2, h); ix2[0] += 128;
                    const bfloat128 x3 = v_bf16_ld_tnsr_b(ix3, h); ix3[0] += 128;
                    const bfloat128 x4 = v_bf16_ld_tnsr_b(ix4, h); ix4[0] += 128;
                    const bfloat128 x5 = v_bf16_ld_tnsr_b(ix5, h); ix5[0] += 128;
                    const bfloat128 wn = v_bf16_ld_tnsr_b(iw, hc_fn, SW_L0CS); iw[0] += 128;
                    a0 = v_bf16_mac_acc32_b(x0, w, a0, (e_no_negation) << 1);
                    a1 = v_bf16_mac_acc32_b(x1, w, a1, (e_no_negation) << 1);
                    a2 = v_bf16_mac_acc32_b(x2, w, a2, (e_no_negation) << 1);
                    a3 = v_bf16_mac_acc32_b(x3, w, a3, (e_no_negation) << 1);
                    a4 = v_bf16_mac_acc32_b(x4, w, a4, (e_no_negation) << 1);
                    a5 = v_bf16_mac_acc32_b(x5, w, a5, (e_no_negation) << 1);
                    w = wn;
                }
                {
                    const bfloat128 x0 = v_bf16_ld_tnsr_b(ix0, h);
                    const bfloat128 x1 = v_bf16_ld_tnsr_b(ix1, h);
                    const bfloat128 x2 = v_bf16_ld_tnsr_b(ix2, h);
                    const bfloat128 x3 = v_bf16_ld_tnsr_b(ix3, h);
                    const bfloat128 x4 = v_bf16_ld_tnsr_b(ix4, h);
                    const bfloat128 x5 = v_bf16_ld_tnsr_b(ix5, h);
                    a0 = v_bf16_mac_acc32_b(x0, w, a0, (e_no_negation) << 1);
                    a1 = v_bf16_mac_acc32_b(x1, w, a1, (e_no_negation) << 1);
                    a2 = v_bf16_mac_acc32_b(x2, w, a2, (e_no_negation) << 1);
                    a3 = v_bf16_mac_acc32_b(x3, w, a3, (e_no_negation) << 1);
                    a4 = v_bf16_mac_acc32_b(x4, w, a4, (e_no_negation) << 1);
                    a5 = v_bf16_mac_acc32_b(x5, w, a5, (e_no_negation) << 1);
                }
            } else {
                const bool is_r1 = (r == 1), is_r2 = (r == 2), is_r3 = (r == 3), is_r4 = (r == 4), is_r5 = (r == 5);
#pragma loop_unroll(1)
                for (int ti = 0; ti < NT - 1; ++ti) {
                    const bfloat128 x0 = v_bf16_ld_tnsr_b(ix0, h); ix0[0] += 128;
                    const bfloat128 x1 = v_bf16_ld_tnsr_b(ix1, h); ix1[0] += 128;
                    const bfloat128 x2 = v_bf16_ld_tnsr_b(ix2, h); ix2[0] += 128;
                    const bfloat128 x3 = v_bf16_ld_tnsr_b(ix3, h); ix3[0] += 128;
                    const bfloat128 x4 = v_bf16_ld_tnsr_b(ix4, h); ix4[0] += 128;
                    const bfloat128 x5 = v_bf16_ld_tnsr_b(ix5, h); ix5[0] += 128;
                    const bfloat128 wn = v_bf16_ld_tnsr_b(iw, hc_fn, SW_L0CS); iw[0] += 128;
                    bfloat128 xr = x0;
                    xr = v_bf16_mov_b(x1, 0, xr, is_r1, 0);
                    xr = v_bf16_mov_b(x2, 0, xr, is_r2, 0);
                    xr = v_bf16_mov_b(x3, 0, xr, is_r3, 0);
                    xr = v_bf16_mov_b(x4, 0, xr, is_r4, 0);
                    xr = v_bf16_mov_b(x5, 0, xr, is_r5, 0);
                    a0 = v_bf16_mac_acc32_b(x0, w, a0, (e_no_negation) << 1);
                    a1 = v_bf16_mac_acc32_b(x1, w, a1, (e_no_negation) << 1);
                    a2 = v_bf16_mac_acc32_b(x2, w, a2, (e_no_negation) << 1);
                    a3 = v_bf16_mac_acc32_b(x3, w, a3, (e_no_negation) << 1);
                    a4 = v_bf16_mac_acc32_b(x4, w, a4, (e_no_negation) << 1);
                    a5 = v_bf16_mac_acc32_b(x5, w, a5, (e_no_negation) << 1);
                    sq = v_bf16_mac_acc32_b(xr, xr, sq, (e_no_negation) << 1);
                    w = wn;
                }
                {
                    const bfloat128 x0 = v_bf16_ld_tnsr_b(ix0, h);
                    const bfloat128 x1 = v_bf16_ld_tnsr_b(ix1, h);
                    const bfloat128 x2 = v_bf16_ld_tnsr_b(ix2, h);
                    const bfloat128 x3 = v_bf16_ld_tnsr_b(ix3, h);
                    const bfloat128 x4 = v_bf16_ld_tnsr_b(ix4, h);
                    const bfloat128 x5 = v_bf16_ld_tnsr_b(ix5, h);
                    bfloat128 xr = x0;
                    xr = v_bf16_mov_b(x1, 0, xr, is_r1, 0);
                    xr = v_bf16_mov_b(x2, 0, xr, is_r2, 0);
                    xr = v_bf16_mov_b(x3, 0, xr, is_r3, 0);
                    xr = v_bf16_mov_b(x4, 0, xr, is_r4, 0);
                    xr = v_bf16_mov_b(x5, 0, xr, is_r5, 0);
                    a0 = v_bf16_mac_acc32_b(x0, w, a0, (e_no_negation) << 1);
                    a1 = v_bf16_mac_acc32_b(x1, w, a1, (e_no_negation) << 1);
                    a2 = v_bf16_mac_acc32_b(x2, w, a2, (e_no_negation) << 1);
                    a3 = v_bf16_mac_acc32_b(x3, w, a3, (e_no_negation) << 1);
                    a4 = v_bf16_mac_acc32_b(x4, w, a4, (e_no_negation) << 1);
                    a5 = v_bf16_mac_acc32_b(x5, w, a5, (e_no_negation) << 1);
                    sq = v_bf16_mac_acc32_b(xr, xr, sq, (e_no_negation) << 1);
                }
            }
            int5 oc = {r, t0, 0, 0, 0};
            v_f32_st_tnsr_partial(oc, mixes, hc_bf16_sum64_4(a0.v1 + a0.v2, sh1, sh2, sh4), 0, 0);
            oc[1] = t1; v_f32_st_tnsr_partial(oc, mixes, hc_bf16_sum64_4(a1.v1 + a1.v2, sh1, sh2, sh4), 0, 0);
            oc[1] = t2; v_f32_st_tnsr_partial(oc, mixes, hc_bf16_sum64_4(a2.v1 + a2.v2, sh1, sh2, sh4), 0, 0);
            oc[1] = t3; v_f32_st_tnsr_partial(oc, mixes, hc_bf16_sum64_4(a3.v1 + a3.v2, sh1, sh2, sh4), 0, 0);
            if (m_cnt >= 5) { oc[1] = t4; v_f32_st_tnsr_partial(oc, mixes, hc_bf16_sum64_4(a4.v1 + a4.v2, sh1, sh2, sh4), 0, 0); }
            if (m_cnt >= 6) { oc[1] = t5; v_f32_st_tnsr_partial(oc, mixes, hc_bf16_sum64_4(a5.v1 + a5.v2, sh1, sh2, sh4), 0, 0); }
            if (do_rrms) {
                oc[0] = 24; oc[1] = t0 + r;
                v_f32_st_tnsr_partial(oc, mixes, g2m_rsqrt(hc_bf16_sum64_4(sq.v1 + sq.v2, sh1, sh2, sh4) * inv_d + eps), 0, 0);
            }
        }
        if (++tb == n_tb) { tb = 0; ++r; }
    }
}
