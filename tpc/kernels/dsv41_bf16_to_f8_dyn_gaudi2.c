// DSV4.1f 24-TPC Per-Token Dynamic Power-of-Two BF16 -> Natural FP8_143 Quantizer (0 LOOKUP, 0 VLM spills).
// Computes tight PoT scale s_t = 2^p <= 240 boundary per row t, stores f32 scale to x_scale[0, t],
// multiplies x_in * 2^-p directly in BF16 (exact for PoT!) and packs to Gaudi2 FP8_143 with subnormal flush.
// Supports strided packet output x_out (e.g. 5376 B stride with scale tucked inside metadata tail!).
//
// Tensors (TPC dim 0 fastest):
//   x_in    bf16 [K, T, G]  (K multiple of 256, G=1 for 2D or G>1 for grouped e.g. wo_a)
//   x_out   u8   [K, T, G]  (natural FP8_143, supports custom row stride)
//   x_scale f32  [S, T, G]  (writes scalar F32 scale at lane 0 of (t, gr))
// Index space: [T * G].
#include "g2m_math_gaudi2.h"

void main(tensor x_in, tensor x_out, tensor x_scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int K = get_dim_size(x_in, 0);
    const int T = get_dim_size(x_in, 1);
    const int G = get_dim_size(x_in, 2);
    const int NT = K >> 7;
    const int NK = K >> 8;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int gr = (G > 1) ? (pp / T) : 0;
        const int t = (G > 1) ? (pp - gr * T) : pp;
        float64 vmax0 = 0.0f;
        float64 vmax1 = 0.0f;
        int5 c0 = {0, t, gr, 0, 0};
#pragma loop_unroll(1)
        for (int tile = 0; tile < NT; ++tile) {
            c0[0] = tile << 7;
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, x_in, SW_L0CS));
            vmax0 = v_f32_max_b(vmax0, v_f32_abs_b(xf.v1));
            vmax1 = v_f32_max_b(vmax1, v_f32_abs_b(xf.v2));
        }
        const float64 amax = g2m_max64(v_f32_max_b(vmax0, vmax1));
        const g2m_pot_scale_t ps = g2m_exact_scale_from_amax(amax);

        int5 sc = {0, t, gr, 0, 0};
        v_f32_st_tnsr(sc, x_scale, ps.scale);

        int5 c1 = {128, t, gr, 0, 0};
#pragma loop_unroll(2)
        for (int kb = 0; kb < NK; ++kb) {
            const int k0 = kb << 8;
            c0[0] = k0;
            c1[0] = k0 + 128;
            const bfloat128 x0 = v_bf16_ld_tnsr_b(c0, x_in, SW_L0CS) * ps.inv_bf16;
            const bfloat128 x1 = v_bf16_ld_tnsr_b(c1, x_in, SW_L0CS) * ps.inv_bf16;
            v_u8_st_tnsr(c0, x_out, g2m_bf16_pair_to_f8_143_fast_sub(x0, x1));
        }
    }
}
