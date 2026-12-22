// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Pixtral ViT attention head output flatten [128, 4096, 16] -> [2048, M] (0 VLM spill).
// Scalar param (SRF 0): t_base (int).
// Index space: [16, M], split_dim=1, tpcs=24.
#include "m5_math_gaudi2.h"

void main(tensor o_heads, tensor o_flat, int t_base)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    for (int t = start[1]; t < end[1]; ++t) {
        const int src_t = t_base + t;
        for (int h = start[0]; h < end[0]; ++h) {
            int5 sc = {0, src_t, h, 0, 0};
            int5 dc = {h << 7, t, 0, 0, 0};
            v_bf16_st_tnsr(dc, o_flat, v_bf16_ld_tnsr_b(sc, o_heads, SW_L0CS));
        }
    }
}
