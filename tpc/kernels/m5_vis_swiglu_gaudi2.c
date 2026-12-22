// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Pixtral ViT SwiGLU: out = bf16(silu(gate) * up) (table-free, 0 VLM spill).
// Tensors (dim 0 fastest): gu bf16 [12288, M], out bf16 [6144, M].
// Index space: [48, M], split_dim=1, tpcs=24.
#include "m5_math_gaudi2.h"

void main(tensor gu, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    for (int t = start[1]; t < end[1]; ++t) {
        for (int blk = start[0]; blk < end[0]; ++blk) {
            const int d = blk << 7;
            int5 gc = {d, t, 0, 0, 0};
            int5 uc = {6144 + d, t, 0, 0, 0};
            const float64_pair_t gf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(gc, gu, SW_L0CS));
            const float64_pair_t uf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, gu, SW_L0CS));
            float64_pair_t op;
            op.v1 = m5_silu(gf.v1) * uf.v1;
            op.v2 = m5_silu(gf.v2) * uf.v2;
            v_bf16_st_tnsr(gc, out, v_convert_f32_to_bf16_all_b(op));
        }
    }
}
