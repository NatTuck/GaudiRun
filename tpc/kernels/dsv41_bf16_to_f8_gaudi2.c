// DSV4.1f Fast 24-TPC Natural BF16 -> Natural FP8_143 (bias_a) Cast for Dense Direct MME.
// Converts x_in [K, T] BF16 -> x_out [K, T] natural FP8_143 scaled by `scale = 2^(bias_a - 7)`.
//
// Tensors (TPC dim 0 fastest):
//   x_in   bf16 [K, T]    (K multiple of 256)
//   x_out  u8   [K, T]    (natural IEEE FP8_143)
// Index space: [(K / 256) * T].
// Params: float scale (e.g. 2.0f for bias=8, 4.0f for bias=9, 16.0f for bias=11).
#include "g2m_math_gaudi2.h"

void main(tensor x_in, tensor x_out, float scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NK = get_dim_size(x_in, 0) >> 8;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp / NK;
        const int kb = pp - t * NK;
        const int k0 = kb << 8;

        int5 c0 = {k0, t, 0, 0, 0};
        int5 c1 = {k0 + 128, t, 0, 0, 0};
        const bfloat128 x0 = v_bf16_ld_tnsr_b(c0, x_in, SW_L0CS);
        const bfloat128 x1 = v_bf16_ld_tnsr_b(c1, x_in, SW_L0CS);

        v_u8_st_tnsr(c0, x_out, g2m_bf16_pair_to_f8_143(x0, x1, scale));
    }
}
