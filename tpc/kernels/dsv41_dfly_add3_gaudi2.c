// DFly2-B6 Residual Add3 + Optional Native FP8_143 (E4M3) Conversion for 2x Faster Direct MME LM Head!
//   mode == 0: h_corr[d, b] = bf16(draft_h[d, b*6 + slot_k] + delta_mlp[d, b] + delta_attn[d, b])  (grid [40 * B])
//   mode == 1: h_corr_f8[d, b] = fp8_143(clamp((draft_h + delta_mlp + delta_attn) * scale, -224, 224))  (grid [20 * B])
//   mode == 2: dst_f8[d, r] = fp8_143(clamp(draft_h[d, r] * scale, -224, 224))  (grid [N_rows], startup head.weight quant!)
//
// Tensors (TPC dim 0 fastest):
//   draft_h    bf16 [5120, 6 * B] (or [5120, N_rows] in mode 2)
//   delta_mlp  bf16 [5120, B]     (unused in mode 2)
//   delta_attn bf16 [5120, B]     (unused in mode 2)
//   h_corr     bf16 [5120, B] (mode 0) OR u8 [5120, B / N_rows] FP8_143 (mode 1 / 2)
// Params: slot_k (1..5), mode (0/1/2), scale (f32).
#include "g2m_math_gaudi2.h"

static inline uchar256 pack_f32_to_f8_143(float64_pair_t fa, float64_pair_t fb, float scale)
{
    const float64 sv = (float64)scale;
    const float64 lo = (float64)(-224.0f);
    const float64 hi = (float64)(224.0f);
    const float64 a1 = v_f32_min_b(v_f32_max_b(fa.v1 * sv, lo), hi);
    const float64 a2 = v_f32_min_b(v_f32_max_b(fa.v2 * sv, lo), hi);
    const float64 b1 = v_f32_min_b(v_f32_max_b(fb.v1 * sv, lo), hi);
    const float64 b2 = v_f32_min_b(v_f32_max_b(fb.v2 * sv, lo), hi);
    bfloat128_pair_t p;
    p.v1 = v_convert_f32_to_bf16_all_b(g2m_nat_to_eo(a1, b1));
    p.v2 = v_convert_f32_to_bf16_all_b(g2m_nat_to_eo(a2, b2));
    const minifloat256 f8 = v_convert_bf16_to_f8_all_b(p);
    return *((uchar256*)&f8);
}

void main(tensor draft_h, tensor delta_mlp, tensor delta_attn, tensor h_corr,
          int slot_k, int mode, float scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    if (mode == 2) {
        const int NK = get_dim_size(h_corr, 0) >> 8;  // 20 chunks of 256
        for (int r = start[0]; r < end[0]; ++r) {
            int5 c0 = {0, r, 0, 0, 0};
            int5 c1 = {128, r, 0, 0, 0};
#pragma loop_unroll(1)
            for (int kb = 0; kb < NK; ++kb) {
                const int d0 = kb << 8;
                c0[0] = d0;
                c1[0] = d0 + 128;
                const float64_pair_t fa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, draft_h, SW_L0CS));
                const float64_pair_t fb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1, draft_h, SW_L0CS));
                v_u8_st_tnsr(c0, h_corr, pack_f32_to_f8_143(fa, fb, scale));
            }
        }
        return;
    }

    if (mode == 1) {
        const int NK = get_dim_size(h_corr, 0) >> 8;  // 20 chunks of 256
        for (int pp = start[0]; pp < end[0]; ++pp) {
            const int b = pp / NK;
            const int kb = pp - b * NK;
            const int d0 = kb << 8;
            int5 h0c = {d0, b * 6 + slot_k, 0, 0, 0};
            int5 h1c = {d0 + 128, b * 6 + slot_k, 0, 0, 0};
            int5 b0c = {d0, b, 0, 0, 0};
            int5 b1c = {d0 + 128, b, 0, 0, 0};
            const float64_pair_t ha = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(h0c, draft_h, SW_L0CS));
            const float64_pair_t dma = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(b0c, delta_mlp, SW_L0CS));
            const float64_pair_t daa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(b0c, delta_attn, SW_L0CS));
            const float64_pair_t hb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(h1c, draft_h, SW_L0CS));
            const float64_pair_t dmb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(b1c, delta_mlp, SW_L0CS));
            const float64_pair_t dab = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(b1c, delta_attn, SW_L0CS));
            float64_pair_t fa, fb;
            fa.v1 = ha.v1 + dma.v1 + daa.v1;
            fa.v2 = ha.v2 + dma.v2 + daa.v2;
            fb.v1 = hb.v1 + dmb.v1 + dab.v1;
            fb.v2 = hb.v2 + dmb.v2 + dab.v2;
            v_u8_st_tnsr(b0c, h_corr, pack_f32_to_f8_143(fa, fb, scale));
        }
        return;
    }

    const int NB = get_dim_size(h_corr, 0) >> 7;
    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int b = pp / NB;
        const int g = pp - b * NB;
        const int d0 = g << 7;
        int5 hc = {d0, b * 6 + slot_k, 0, 0, 0};
        int5 bc = {d0, b, 0, 0, 0};
        const float64_pair_t h0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, draft_h, SW_L0CS));
        const float64_pair_t dm = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(bc, delta_mlp, SW_L0CS));
        const float64_pair_t da = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(bc, delta_attn, SW_L0CS));
        float64_pair_t o;
        o.v1 = h0.v1 + dm.v1 + da.v1;
        o.v2 = h0.v2 + dm.v2 + da.v2;
        v_bf16_st_tnsr(bc, h_corr, v_convert_f32_to_bf16_all_b(o));
    }
}
