// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Pixtral ViT 2x2 PatchMerger zero-shuffle concat (0 VLM spill, 0 integer div/mod).
// Paired with load-time column permutation of merging_layer.weight [2048, 2048, 4] -> [2048, 4, 2048].
// Tensors (dim 0 fastest): x bf16 [2048, 4096], out bf16 [8192, 1024].
// Scalar params: n_llm_h, n_llm_w, n_llm_pad.
// Index space: [1024], split_dim=0, tpcs=24.
#include "m5_math_gaudi2.h"

void main(tensor x, tensor out, int n_llm_h, int n_llm_w, int n_llm_pad)
{
    if (n_llm_w <= 0) return;
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int n_vit_w = n_llm_w << 1;
    const int n_valid = n_llm_h * n_llm_w;

    int ih = 0;
    int rem = start[0];
    while (rem >= n_llm_w) {
        rem -= n_llm_w;
        ++ih;
    }
    int iw = rem;

    for (int idx = start[0]; idx < end[0]; ++idx) {
        if (idx >= n_llm_pad) break;
        if (idx >= n_valid) {
            const bfloat128 z = (bfloat128)0;
            #pragma loop_unroll(1)
            for (int c = 0; c < 64; ++c) {
                int5 dc = {c << 7, idx, 0, 0, 0};
                v_bf16_st_tnsr(dc, out, z);
            }
        } else {
            const int p00 = ((ih << 1) * n_vit_w) + (iw << 1);
            const int p01 = p00 + 1;
            const int p10 = p00 + n_vit_w;
            const int p11 = p10 + 1;
            #pragma loop_unroll(1)
            for (int c = 0; c < 16; ++c) {
                const int d = c << 7;
                int5 s00 = {d, p00, 0, 0, 0};
                int5 s01 = {d, p01, 0, 0, 0};
                int5 s10 = {d, p10, 0, 0, 0};
                int5 s11 = {d, p11, 0, 0, 0};
                int5 d00 = {d,        idx, 0, 0, 0};
                int5 d01 = {2048 + d, idx, 0, 0, 0};
                int5 d10 = {4096 + d, idx, 0, 0, 0};
                int5 d11 = {6144 + d, idx, 0, 0, 0};
                v_bf16_st_tnsr(d00, out, v_bf16_ld_tnsr_b(s00, x, SW_L0CS));
                v_bf16_st_tnsr(d01, out, v_bf16_ld_tnsr_b(s01, x, SW_L0CS));
                v_bf16_st_tnsr(d10, out, v_bf16_ld_tnsr_b(s10, x, SW_L0CS));
                v_bf16_st_tnsr(d11, out, v_bf16_ld_tnsr_b(s11, x, SW_L0CS));
            }
        }
        if (++iw == n_llm_w) {
            iw = 0;
            ++ih;
        }
    }
}
