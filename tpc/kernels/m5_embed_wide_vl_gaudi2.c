// SPDX-License-Identifier: Apache-2.0
// Mistral 5 VL Embedding lookup -> 3-stream Wide Residual initialization (table-free, 0 spill).
// Per-token source select: vl_idx[t] >= 0 -> row vl_idx[t] of vl_emb; vl_idx[t] < 0 -> row tok_ids[t] of embed_w.
// Tensors (dim 0 fastest):
//   embed_w  bf16 [H=3072, V=262144]
//   tok_ids  i32  [T]
//   vl_emb   bf16 [H=3072, T]
//   vl_idx   i32  [T]
//   streams  bf16 [3*H=9216, T]
// Index space: [H/128 = 24, T]. Params: none. Literal st_l_v=0, ld_l_v=0.
#include "m5_math_gaudi2.h"

void main(tensor embed_w, tensor tok_ids, tensor vl_emb, tensor vl_idx, tensor streams)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(embed_w, 0);

    for (int t = start[1]; t < end[1]; ++t) {
        int5 tc = {t, 0, 0, 0, 0};
        const int vidx = s_i32_ld_g((__global__ int*)gen_addr(tc, vl_idx));
        const int tok = (vidx >= 0) ? 0 : s_i32_ld_g((__global__ int*)gen_addr(tc, tok_ids));
        for (int b = start[0]; b < end[0]; ++b) {
            const int d = b << 7;
            bfloat128 v;
            if (vidx >= 0) {
                int5 vc = {d, vidx, 0, 0, 0};
                v = v_bf16_ld_tnsr_b(vc, vl_emb, SW_L0CS);
            } else {
                int5 ec = {d, tok, 0, 0, 0};
                v = v_bf16_ld_tnsr_b(ec, embed_w, SW_L0CS);
            }
            int5 oc0 = {d,         t, 0, 0, 0};
            int5 oc1 = {d + H,     t, 0, 0, 0};
            int5 oc2 = {d + 2 * H, t, 0, 0, 0};
            v_bf16_st_tnsr(oc0, streams, v);
            v_bf16_st_tnsr(oc1, streams, v);
            v_bf16_st_tnsr(oc2, streams, v);
        }
    }
}
