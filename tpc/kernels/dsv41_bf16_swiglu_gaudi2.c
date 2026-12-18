// DSV4.1f Clamped SwiGLU on BF16 MME output tile (each 256-col block is [gate 0..127 | up 128..255]).
// Tensors (TPC dim 0 fastest):
//   y_tile bf16 [N_tile, T]      (N_tile = mult of 256, produced by Direct MME on dequantized w13 tile)
//   act    bf16 [F, T]           (output F = 2304; writes slice [f_off .. f_off + N_tile/2 - 1])
// Index space: [(N_tile / 256) * T]. Params: f_off (mult of 128), limit (10.0f).
#include "g2m_math_gaudi2.h"

void main(tensor y_tile, tensor act, int f_off, float limit)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(y_tile, 0) >> 8;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp / NG;
        const int g = pp - t * NG;
        const int n0 = g << 8;

        int5 ic = {n0, t, 0, 0, 0};
        const float64_pair_t gf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, y_tile, SW_L0CS));
        ic[0] = n0 + 128;
        const float64_pair_t uf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, y_tile, SW_L0CS));

        const float64 ge = v_f32_min_b(gf.v1, limit);
        const float64 go = v_f32_min_b(gf.v2, limit);
        const float64 ue = v_f32_min_b(v_f32_max_b(uf.v1, -limit), limit);
        const float64 uo = v_f32_min_b(v_f32_max_b(uf.v2, -limit), limit);

        float64_pair_t p;
        p.v1 = (ge * g2m_sigmoid(ge)) * ue;
        p.v2 = (go * g2m_sigmoid(go)) * uo;

        int5 oc = {f_off + (g << 7), t, 0, 0, 0};
        v_bf16_st_tnsr(oc, act, v_convert_f32_to_bf16_all_b(p));
    }
}
