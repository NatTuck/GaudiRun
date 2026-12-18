// DSV4.1f 24-TPC Natural BF16 -> Natural FP8_152 Cast (runs concurrently with d_gate MME -> zero critical-path cost!).
// Converts x_glob [K, TG] BF16 -> x_glob_fp8 [K, TG] natural FP8_152 ONCE before moe_mme_gather.
//
// Tensors (TPC dim 0 fastest):
//   x_in   bf16 [K, TG]    (K = 5120, multiple of 256)
//   x_out  u8   [K, TG]    (natural FP8_152)
// Index space: [(K / 256) * TG] = [20 * TG].
#include "g2m_math_gaudi2.h"

void main(tensor x_in, tensor x_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NK = get_dim_size(x_in, 0) >> 8;  // 20

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp / NK;
        const int kb = pp - t * NK;
        const int k0 = kb << 8;

        int5 c0 = {k0, t, 0, 0, 0};
        int5 c1 = {k0 + 128, t, 0, 0, 0};
        const bfloat128 x0 = v_bf16_ld_tnsr_b(c0, x_in, SW_L0CS);
        const bfloat128 x1 = v_bf16_ld_tnsr_b(c1, x_in, SW_L0CS);

        v_u8_st_tnsr(c0, x_out, g2m_bf16_pair_to_h8_fast(x0, x1));
    }
}
