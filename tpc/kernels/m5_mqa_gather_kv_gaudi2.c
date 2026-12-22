// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Sparse MQA KV gather: gather top-2048 K and V rows into contiguous [256, 2048, T_g] buffers.
// Tensors (dim 0 fastest):
//   k_cache  bf16 [256, cap]
//   v_cache  bf16 [256, cap]
//   sel_idx  i32  [K_SEL=2048, T_g]
//   k_sel    bf16 [256, K_SEL=2048, T_g]
//   v_sel    bf16 [256, K_SEL=2048, T_g]
// Index space: 1D [128 * T_g] (16 rows per workitem, split across 24 TPCs). Params: none.
#include "m5_math_gaudi2.h"

void main(tensor k_cache, tensor v_cache, tensor sel_idx, tensor k_sel, tensor v_sel)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int K_SEL = get_dim_size(sel_idx, 0);

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int t = wi >> 7;
        const int j0 = (wi & 127) << 4;
        int5 ic = {j0, t, 0, 0, 0};
        __global__ int* ip = (__global__ int*)gen_addr(ic, sel_idx);
#pragma loop_unroll(1)
        for (int off = 0; off < 16; off += 2) {
            const int j = j0 + off;
            if (j >= K_SEL) break;
            const int src0 = s_i32_ld_g_inc(&ip);
            if (j + 1 >= K_SEL) {
                // Odd K_SEL tail: emit the single remaining row.
                int5 ksc0 = {0, src0, 0, 0, 0}, ksc1 = {128, src0, 0, 0, 0};
                int5 kdc0 = {0, j, t, 0, 0}, kdc1 = {128, j, t, 0, 0};
                v_bf16_st_tnsr(kdc0, k_sel, v_bf16_ld_tnsr_b(ksc0, k_cache, SW_L0CS));
                v_bf16_st_tnsr(kdc1, k_sel, v_bf16_ld_tnsr_b(ksc1, k_cache, SW_L0CS));
                v_bf16_st_tnsr(kdc0, v_sel, v_bf16_ld_tnsr_b(ksc0, v_cache, SW_L0CS));
                v_bf16_st_tnsr(kdc1, v_sel, v_bf16_ld_tnsr_b(ksc1, v_cache, SW_L0CS));
                break;
            }
            const int src1 = s_i32_ld_g_inc(&ip);
            int5 ksc0a = {0, src0, 0, 0, 0}, ksc1a = {128, src0, 0, 0, 0};
            int5 ksc0b = {0, src1, 0, 0, 0}, ksc1b = {128, src1, 0, 0, 0};
            int5 kdc0a = {0, j, t, 0, 0}, kdc1a = {128, j, t, 0, 0};
            int5 kdc0b = {0, j + 1, t, 0, 0}, kdc1b = {128, j + 1, t, 0, 0};
            const bfloat128 k0a = v_bf16_ld_tnsr_b(ksc0a, k_cache, SW_L0CS);
            const bfloat128 k1a = v_bf16_ld_tnsr_b(ksc1a, k_cache, SW_L0CS);
            const bfloat128 v0a = v_bf16_ld_tnsr_b(ksc0a, v_cache, SW_L0CS);
            const bfloat128 v1a = v_bf16_ld_tnsr_b(ksc1a, v_cache, SW_L0CS);
            const bfloat128 k0b = v_bf16_ld_tnsr_b(ksc0b, k_cache, SW_L0CS);
            const bfloat128 k1b = v_bf16_ld_tnsr_b(ksc1b, k_cache, SW_L0CS);
            const bfloat128 v0b = v_bf16_ld_tnsr_b(ksc0b, v_cache, SW_L0CS);
            const bfloat128 v1b = v_bf16_ld_tnsr_b(ksc1b, v_cache, SW_L0CS);
            v_bf16_st_tnsr(kdc0a, k_sel, k0a);
            v_bf16_st_tnsr(kdc1a, k_sel, k1a);
            v_bf16_st_tnsr(kdc0a, v_sel, v0a);
            v_bf16_st_tnsr(kdc1a, v_sel, v1a);
            v_bf16_st_tnsr(kdc0b, k_sel, k0b);
            v_bf16_st_tnsr(kdc1b, k_sel, k1b);
            v_bf16_st_tnsr(kdc0b, v_sel, v0b);
            v_bf16_st_tnsr(kdc1b, v_sel, v1b);
        }
    }
}
