// DSV4.1f DSpark Confidence Head Projection (table-free, zero-repack mtp2.conf.proj bf16).
// Computes per-draft-token acceptance probability p_i = sigmoid(clamp(dot([h_before_norm, markov_emb], conf_w) / T_i, -60, 60)),
// where h_before_norm[d, t] = bf16(sum_{c=0..3} pre_mix[c, t] * h[d, c, t]) matches dsv41_final_norm_gaudi2.c.
//
// Tensors (TPC dim 0 fastest):
//   h          bf16 [5120, 4, 5*B]   (draft residual streams before mtp2.norm)
//   pre_mix    f32  [4, 5*B]         (pre_mix_a from last MTP sublayer)
//   markov_emb bf16 [256, B]         (markov_w1 embedding for step_idx's previous token)
//   conf_w     bf16 [5376]           (mtp2.conf.proj: [5120] hidden weights + [256] markov weights)
//   out_conf   f32  [64, 5, B]       (writes out_conf[0, step_idx, b] for 256B cacheline isolation)
// Index space: [B]. Params: step_idx (0..4), inv_temp (1.0f / T_step_idx).
#include "g2m_math_gaudi2.h"

void main(tensor h, tensor pre_mix, tensor markov_emb, tensor conf_w, tensor out_conf,
          int step_idx, float inv_temp)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(h, 0);          // 5120
    const int M_RANK = get_dim_size(markov_emb, 0);  // 256
    const int NT = D >> 7;                     // 40
    const int MT = M_RANK >> 7;                // 2

    for (int b = start[0]; b < end[0]; ++b) {
        const int t = b * 5 + step_idx;
        int5 pic = {0, t, 0, 0, 0};
        const float p0 = s_f32_ld_g((__global__ float*)gen_addr(pic, pre_mix)); pic[0] = 1;
        const float p1 = s_f32_ld_g((__global__ float*)gen_addr(pic, pre_mix)); pic[0] = 2;
        const float p2 = s_f32_ld_g((__global__ float*)gen_addr(pic, pre_mix)); pic[0] = 3;
        const float p3 = s_f32_ld_g((__global__ float*)gen_addr(pic, pre_mix));

        float64_pair_t a0, a1;
        a0.v1 = (float64)0.0f;
        a0.v2 = (float64)0.0f;
        a1.v1 = (float64)0.0f;
        a1.v2 = (float64)0.0f;
        for (int tile = 0; tile < NT; ++tile) {
            const int d0 = tile << 7;
            int5 hc = {d0, 0, t, 0, 0};
            const float64_pair_t h0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h, SW_L0CS)); hc[1] = 1;
            const float64_pair_t h1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h, SW_L0CS)); hc[1] = 2;
            const float64_pair_t h2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h, SW_L0CS)); hc[1] = 3;
            const float64_pair_t h3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h, SW_L0CS));
            float64_pair_t s;
            s.v1 = v_f32_mac_b(h3.v1, p3, v_f32_mac_b(h2.v1, p2, v_f32_mac_b(h1.v1, p1, h0.v1 * p0)));
            s.v2 = v_f32_mac_b(h3.v2, p3, v_f32_mac_b(h2.v2, p2, v_f32_mac_b(h1.v2, p1, h0.v2 * p0)));
            const bfloat128 xb = v_convert_f32_to_bf16_all_b(s);
            int5 wc = {d0, 0, 0, 0, 0};
            const bfloat128 w = v_bf16_ld_tnsr_b(wc, conf_w, SW_L0CS);
            if (tile & 1) a1 = v_bf16_mac_acc32_b(xb, w, a1, 0);
            else          a0 = v_bf16_mac_acc32_b(xb, w, a0, 0);
        }

        for (int mt = 0; mt < MT; ++mt) {
            const int m0 = mt << 7;
            int5 mc = {m0, b, 0, 0, 0};
            int5 wc = {D + m0, 0, 0, 0, 0};
            const bfloat128 mk = v_bf16_ld_tnsr_b(mc, markov_emb, SW_L0CS);
            const bfloat128 w = v_bf16_ld_tnsr_b(wc, conf_w, SW_L0CS);
            if (mt & 1) a1 = v_bf16_mac_acc32_b(mk, w, a1, 0);
            else        a0 = v_bf16_mac_acc32_b(mk, w, a0, 0);
        }

        const float64 total = g2m_sum64((a0.v1 + a1.v1) + (a0.v2 + a1.v2));
        const float64 scaled = total * (float64)inv_temp;
        const float64 clamped = v_f32_min_b(v_f32_max_b(scaled, -60.0f), 60.0f);
        const float64 prob = g2m_sigmoid(clamped);

        int5 oc = {0, step_idx, b, 0, 0};
        v_f32_st_tnsr(oc, out_conf, prob);
    }
}
