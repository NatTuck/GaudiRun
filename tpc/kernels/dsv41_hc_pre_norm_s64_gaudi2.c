// DSV4.1f Hyper-Connections Pre-Norm + Mixes Softmax Prep for 64-Lane Zero-Shuffle Sinkhorn (0 s_f32_ld_g, 0 spills!).
// Computes in ONE HBM pass over h [5120, 4, T] (keeping xb_loc[40] in VLM):
//   1) x_norm[0..5119, t] = RMSNorm(sum_{c=0..3} pre_in[c, t] * h[:, c, t], norm_w, eps=1e-20)
//   2) Optional h_flat RMS normalization of MME mixes (when cfg has bit 8 = 0x100 set)
//   3) pre_out[0..3, t], post_out[0..3, t], and row-softmaxed + hc_eps comb_t[t, 0..15] ready for dsv41_sinkhorn_64lane!
//
// Tensors (TPC dim 0 fastest):
//   h        bf16 [5120, 4, T]
//   pre_in   f32  [4, T]
//   mixes    f32  [24, T]
//   hc_scale f32  [3]
//   hc_base  f32  [24]
//   norm_w   bf16 [5120]
//   x_norm   bf16 [5120, T]
//   pre_out  f32  [4, T]
//   post_out f32  [4, T]
//   comb_t   f32  [T, 16]      (transposed [T, 16] for 100%-VPU 64-lane zero-shuffle Sinkhorn!)
// Index space: [T]. Params: norm_eps (1e-20f), hc_eps (1e-6f), cfg (div_h_rms ? 0x100 : 0).
#include "g2m_math_gaudi2.h"

__local__ bfloat128 xb_loc[40];

static inline float64 pre_bcast_dg0(float64 v) {
    v = v_f32_mov_dual_group_b(v, 0xffffffff, 0, 1, MkWr(1, 1), v);
    v = v_f32_mov_dual_group_b(v, 0xffffffff, 0, 2, MkWr(1, 1), v);
    return v_f32_mov_dual_group_b(v, 0xffffffff, 0, 3, MkWr(1, 1), v);
}

void main(tensor h, tensor pre_in, tensor mixes, tensor hc_scale, tensor hc_base, tensor norm_w,
          tensor x_norm, tensor pre_out, tensor post_out, tensor comb_t,
          float norm_eps, float hc_eps, int cfg)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(h, 0);  // 5120
    const int NT = D >> 7;             // 40 chunks of 128 bf16
    const float inv_d = g2m_srecip((float)D);
    const float inv_4d = g2m_srecip((float)(D << 2));
    const int div_h_rms = (cfg >> 8) & 1;

    for (int t = start[0]; t < end[0]; ++t) {
        // 1. Vector-load pre_in[0..3, t] (eliminates 4x s_f32_ld_g stalls per token!)
        int5 pic = {0, t, 0, 0, 0};
        const float64 pv = v_f32_ld_tnsr_b(pic, pre_in);
        const float64 p0 = pre_bcast_dg0(v_f32_shuffle_b(pv, (uchar256)0x80, 0, pv));
        const float64 p1 = pre_bcast_dg0(v_f32_shuffle_b(pv, (uchar256)0x81, 0, pv));
        const float64 p2 = pre_bcast_dg0(v_f32_shuffle_b(pv, (uchar256)0x82, 0, pv));
        const float64 p3 = pre_bcast_dg0(v_f32_shuffle_b(pv, (uchar256)0x83, 0, pv));

        const int NT_CH = NT >> 2;
        float64 ss_tot = 0.0f;
        float64 hs0 = 0.0f, hs1 = 0.0f;
#pragma loop_unroll(1)
        for (int ch = 0; ch < 4; ++ch) {
            const int tile_beg = ch * NT_CH;
            const int tile_end = tile_beg + NT_CH;
            float64 ss0 = 0.0f, ss1 = 0.0f;
#pragma loop_unroll(1)
            for (int tile = tile_beg; tile < tile_end; ++tile) {
                const int d0 = tile << 7;
                int5 hc0 = {d0, 0, t, 0, 0}, hc1 = {d0, 1, t, 0, 0}, hc2 = {d0, 2, t, 0, 0}, hc3 = {d0, 3, t, 0, 0};
                const bfloat128 bh0 = v_bf16_ld_tnsr_b(hc0, h, SW_L0CS);
                const bfloat128 bh1 = v_bf16_ld_tnsr_b(hc1, h, SW_L0CS);
                const bfloat128 bh2 = v_bf16_ld_tnsr_b(hc2, h, SW_L0CS);
                const bfloat128 bh3 = v_bf16_ld_tnsr_b(hc3, h, SW_L0CS);
                float64_pair_t s;
                {
                    const float64_pair_t h0 = v_convert_bf16_to_f32_all_b(bh0);
                    const float64_pair_t h1 = v_convert_bf16_to_f32_all_b(bh1);
                    if (div_h_rms) {
                        hs0 = v_f32_mac_b(h0.v1, h0.v1, hs0); hs1 = v_f32_mac_b(h0.v2, h0.v2, hs1);
                        hs0 = v_f32_mac_b(h1.v1, h1.v1, hs0); hs1 = v_f32_mac_b(h1.v2, h1.v2, hs1);
                    }
                    s.v1 = v_f32_mac_b(h1.v1, p1, h0.v1 * p0);
                    s.v2 = v_f32_mac_b(h1.v2, p1, h0.v2 * p0);
                }
                {
                    const float64_pair_t h2 = v_convert_bf16_to_f32_all_b(bh2);
                    const float64_pair_t h3 = v_convert_bf16_to_f32_all_b(bh3);
                    if (div_h_rms) {
                        hs0 = v_f32_mac_b(h2.v1, h2.v1, hs0); hs1 = v_f32_mac_b(h2.v2, h2.v2, hs1);
                        hs0 = v_f32_mac_b(h3.v1, h3.v1, hs0); hs1 = v_f32_mac_b(h3.v2, h3.v2, hs1);
                    }
                    s.v1 = v_f32_mac_b(h3.v1, p3, v_f32_mac_b(h2.v1, p2, s.v1));
                    s.v2 = v_f32_mac_b(h3.v2, p3, v_f32_mac_b(h2.v2, p2, s.v2));
                }
                const bfloat128 xb = v_convert_f32_to_bf16_all_b(s);
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb);
                ss0 = v_f32_mac_b(xf.v1, xf.v1, ss0);
                ss1 = v_f32_mac_b(xf.v2, xf.v2, ss1);
                xb_loc[tile] = xb;
            }
            ss_tot = ss_tot + (ss0 + ss1);
        }

        // Write normalized x_norm directly from VLM (2-tile pipelined L0 norm_w loads + HBM stores, 0 spills!)
        const float64 r = g2m_rsqrt(g2m_sum64(ss_tot) * inv_d + norm_eps);
        int tile = 0;
#pragma loop_unroll(1)
        for (; tile + 2 <= NT; tile += 2) {
            const int d0 = tile << 7;
            int5 wc0 = {d0, 0, 0, 0, 0}, wc1 = {d0 + 128, 0, 0, 0, 0};
            const bfloat128 bw0 = v_bf16_ld_tnsr_b(wc0, norm_w);
            const bfloat128 bw1 = v_bf16_ld_tnsr_b(wc1, norm_w);
            int5 xc = {d0, t, 0, 0, 0};
            {
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb_loc[tile + 0]);
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(bw0);
                float64_pair_t y = {(xf.v1 * r) * wf.v1, (xf.v2 * r) * wf.v2};
                v_bf16_st_tnsr(xc, x_norm, v_convert_f32_to_bf16_all_b(y));
            }
            {
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb_loc[tile + 1]);
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(bw1);
                float64_pair_t y = {(xf.v1 * r) * wf.v1, (xf.v2 * r) * wf.v2};
                xc[0] = d0 + 128; v_bf16_st_tnsr(xc, x_norm, v_convert_f32_to_bf16_all_b(y));
            }
        }
        for (; tile < NT; ++tile) {
            const int d0 = tile << 7;
            int5 xc = {d0, t, 0, 0, 0};
            int5 wc = {d0, 0, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb_loc[tile]);
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w));
            float64_pair_t y;
            y.v1 = (xf.v1 * r) * wf.v1;
            y.v2 = (xf.v2 * r) * wf.v2;
            v_bf16_st_tnsr(xc, x_norm, v_convert_f32_to_bf16_all_b(y));
        }

        // 2. Vector-load hc_scale[0..2] & hc_base & mixes sequentially (0 VLM spills!)
        const float64 h_inv = div_h_rms ? g2m_rsqrt(g2m_sum64(hs0 + hs1) * inv_4d + norm_eps) : (float64)1.0f;
        int5 sc0 = {0, 0, 0, 0, 0};
        const float64 sv = v_f32_ld_tnsr_b(sc0, hc_scale);
        int5 oc = {0, t, 0, 0, 0};
        {
            const float64 s0 = pre_bcast_dg0(v_f32_shuffle_b(sv, (uchar256)0x80, 0, sv));
            int5 bc = {0, 0, 0, 0, 0};
            int5 mc = {0, t, 0, 0, 0};
            const float64 bp = v_f32_ld_tnsr_b(bc, hc_base);
            float64 mp = v_f32_ld_tnsr_b(mc, mixes);
            if (div_h_rms) mp *= h_inv;
            const float64 pre_v = g2m_sigmoid(mp * s0 + bp) + hc_eps;
            v_f32_st_tnsr_partial(oc, pre_out, pre_v, 3, 0);
        }
        {
            const float64 s1 = pre_bcast_dg0(v_f32_shuffle_b(sv, (uchar256)0x81, 0, sv));
            int5 bc = {4, 0, 0, 0, 0};
            int5 mc = {4, t, 0, 0, 0};
            const float64 bq = v_f32_ld_tnsr_b(bc, hc_base);
            float64 mq = v_f32_ld_tnsr_b(mc, mixes);
            if (div_h_rms) mq *= h_inv;
            const float64 post_v = 2.0f * g2m_sigmoid(mq * s1 + bq);
            v_f32_st_tnsr_partial(oc, post_out, post_v, 3, 0);
        }
        float64 comb;
        {
            const float64 s2 = pre_bcast_dg0(v_f32_shuffle_b(sv, (uchar256)0x82, 0, sv));
            int5 bc = {8, 0, 0, 0, 0};
            int5 mc = {8, t, 0, 0, 0};
            const float64 bm = v_f32_ld_tnsr_b(bc, hc_base);
            float64 mm = v_f32_ld_tnsr_b(mc, mixes);
            if (div_h_rms) mm *= h_inv;
            comb = mm * s2 + bm;
        }

        const uint64 lanes = read_lane_id_4b_b();
        const uint64 ul = lanes & 7;
        const uint64 g1_bit = (lanes & 8) << 2;
        const uint64 u1 = ((ul ^ 1) | g1_bit | 0x80) * 0x01010101;
        const uint64 u2 = ((ul ^ 2) | g1_bit | 0x80) * 0x01010101;
        const uchar256 sh1 = *((uchar256*)&u1);
        const uchar256 sh2 = *((uchar256*)&u2);

        float64 rmax = v_f32_max_b(comb, v_f32_shuffle_b(comb, sh1, 0, comb));
        rmax = v_f32_max_b(rmax, v_f32_shuffle_b(rmax, sh2, 0, rmax));
        comb = g2m_exp(comb - rmax);
        float64 rsum = comb + v_f32_shuffle_b(comb, sh1, 0, comb);
        rsum = rsum + v_f32_shuffle_b(rsum, sh2, 0, rsum);
        comb = comb * g2m_recip(rsum) + hc_eps;

        int5 cc = {t, 0, 0, 0, 0};
        const int n_ch = get_dim_size(comb_t, 1) >> 1;  // 8 (runtime bound prevents 16-shuffle VRF spike -> 0 spills!)
#pragma loop_unroll(1)
        for (int k = 0; k < n_ch; ++k) {
            cc[1] = k;
            v_f32_st_tnsr_partial(cc, comb_t, v_f32_shuffle_b(comb, (uchar256)(0x80u | (unsigned int)k), 0, comb), 0, 0);
            cc[1] = 8 + k;
            v_f32_st_tnsr_partial(cc, comb_t, v_f32_shuffle_b(comb, (uchar256)(0xa0u | (unsigned int)k), 0, comb), 0, 0);
        }
    }
}
