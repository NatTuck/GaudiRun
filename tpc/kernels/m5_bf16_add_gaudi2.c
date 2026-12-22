// SPDX-License-Identifier: Apache-2.0
// Mistral 5 BF16 elementwise add: out = bf16(a + b) (table-free, 0 spill).
// Tensors (dim 0 fastest): a bf16 [N, T], b bf16 [N, T], out bf16 [N, T] (N % 128 == 0).
// Index space: [N/128, T]. Params: none.
#include "m5_math_gaudi2.h"

void main(tensor a, tensor b, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    for (int t = start[1]; t < end[1]; ++t) {
        for (int blk = start[0]; blk < end[0]; ++blk) {
            int5 c = {blk << 7, t, 0, 0, 0};
            const float64_pair_t af = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, a, SW_L0CS));
            const float64_pair_t bf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, b, SW_L0CS));
            float64_pair_t op;
            op.v1 = af.v1 + bf.v1;
            op.v2 = af.v2 + bf.v2;
            v_bf16_st_tnsr(c, out, v_convert_f32_to_bf16_all_b(op));
        }
    }
}
