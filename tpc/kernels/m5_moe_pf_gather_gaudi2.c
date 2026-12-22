// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Rolling-SRAM MoE prefill gather: pack latent inputs [768, T] -> sorted [768, M_pad].
// Padding rows (gather_tok[m] < 0) are zero-filled to guarantee NaN-free MME tiles.
// Tensors (dim 0 fastest):
//   x          bf16 [K=768, T]
//   gather_tok i32  [M_pad]
//   x_sorted   bf16 [K=768, M_pad]
// Index space: [M_pad] (split across 24 TPCs). Params: none.
#include "m5_math_gaudi2.h"

void main(tensor x, tensor gather_tok, tensor x_sorted)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NB = get_dim_size(x_sorted, 0) >> 7;
    const bfloat128 z = (bfloat128)(bf16)0.0f;

    for (int m = start[0]; m < end[0]; ++m) {
        int5 gc = {m, 0, 0, 0, 0};
        const int tok = s_i32_ld_g((__global__ int*)gen_addr(gc, gather_tok));
        if (tok < 0) {
            for (int blk = 0; blk < NB; ++blk) {
                int5 oc = {blk << 7, m, 0, 0, 0};
                v_bf16_st_tnsr(oc, x_sorted, z);
            }
        } else {
            for (int blk = 0; blk < NB; ++blk) {
                int5 sc = {blk << 7, tok, 0, 0, 0};
                int5 oc = {blk << 7, m, 0, 0, 0};
                v_bf16_st_tnsr(oc, x_sorted, v_bf16_ld_tnsr_b(sc, x, SW_L0CS));
            }
        }
    }
}
