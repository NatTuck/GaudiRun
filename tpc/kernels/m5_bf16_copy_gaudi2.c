// SPDX-License-Identifier: Apache-2.0
// Mistral 5 BF16 block copy (table-free, 0 st_g, 0/0 VLM spill).
// Tensors (dim 0 fastest): src bf16 [H], dst bf16 [H] (H % 128 == 0).
// Index space: [H / 128]. Params: none.
#include "m5_math_gaudi2.h"

void main(tensor src, tensor dst)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    for (int b = start[0]; b < end[0]; ++b) {
        int5 c = {b << 7, 0, 0, 0, 0};
        const bfloat128 x = v_bf16_ld_tnsr_b(c, src, SW_L0CS);
        v_bf16_st_tnsr(c, dst, x);
    }
}
