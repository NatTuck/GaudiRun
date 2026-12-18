// DSV4.1f Fast 24-TPC 3D BF16 Transpose [D, A, B] -> [D, B, A] (for wo_a grouped Direct BF16 MME).
// Moves 128 BF16 elements (256 bytes) per work item at full HBM bandwidth (< 3 us for B=8!).
//
// Tensors (TPC dim 0 fastest):
//   src  bf16 [D, A, B]   (D = mult of 128)
//   dst  bf16 [D, B, A]
// Index space: [(D / 128) * A * B].
#include "g2m_math_gaudi2.h"

void main(tensor src, tensor dst)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int ND = get_dim_size(src, 0) >> 7;
    const int NA = get_dim_size(src, 1);
    const int NDA = ND * NA;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int b = pp / NDA;
        const int rem = pp - b * NDA;
        const int a = rem / ND;
        const int d = (rem - a * ND) << 7;

        int5 sc = {d, a, b, 0, 0};
        int5 dc = {d, b, a, 0, 0};
        v_bf16_st_tnsr(dc, dst, v_bf16_ld_tnsr_b(sc, src, SW_L0CS));
    }
}
