// SPDX-License-Identifier: Apache-2.0
// Mistral 5 GDP Wave P5.2b Stage-2 U(c) = bf16(U0(c) - P_c) elementwise paired-row pack.
// ZERO transpose, ZERO shuffles, ZERO loops (table-free, 0 st_g, literal 0/0 VLM spill).
// Tensors (dim 0 fastest):
//   u0_f32    f32  [64, 48, H_loc]
//   p_f32     f32  [64, 48, H_loc]
//   u_bf16    bf16 [128, 24, H_loc]  (bitwise identical to [64, 48, H_loc])
// Index space: [24 * H_loc] (1D split_dim=0, tpcs=24). Params: none.
#include "m5_math_gaudi2.h"

void main(tensor u0_f32, tensor p_f32, tensor u_bf16)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int h = (int)(((unsigned int)wi * 43691u) >> 20);  // exact wi / 24 for wi < 576
        const int p = wi - h * 24;
        const int r0 = p << 1;
        const int r1 = r0 + 1;
        int5 c0 = {0, r0, h, 0, 0};
        int5 c1 = {0, r1, h, 0, 0};
        const float64 d0 = v_f32_ld_tnsr_b(c0, u0_f32, SW_L0CS) - v_f32_ld_tnsr_b(c0, p_f32, SW_L0CS);
        const float64 d1 = v_f32_ld_tnsr_b(c1, u0_f32, SW_L0CS) - v_f32_ld_tnsr_b(c1, p_f32, SW_L0CS);
        int5 oc = {0, p, h, 0, 0};
        v_bf16_st_tnsr(oc, u_bf16, m5_f32_pair_to_bf16_linear(d0, d1));
    }
}
