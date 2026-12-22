// SPDX-License-Identifier: Apache-2.0
// Mistral 5 MQA QKV split & KV cache commit (supports single-slot sequential & multi-slot batched).
// Tensors (dim 0 fastest, TP-dynamic: D_q = get_dim_size(q_out, 0) = 4096 / 2048 / 1024 for TP=1/2/4):
//   qkv      bf16 [D_q + 512, T] (q: 0..D_q-1, k: D_q..D_q+255, v: D_q+256..D_q+511)
//   pos0     i32  [1]            (used when use_pos_arr == 0)
//   q_out    bf16 [D_q, T]
//   k_cache  bf16 [256, cap]
//   v_cache  bf16 [256, cap]
// Scalar params: n_valid (SRF 0, first scalar). KV cache commit (k_cache / v_cache) is guarded to rows
//                t < n_valid when n_valid > 0; n_valid <= 0 keeps legacy unguarded behavior (all T rows
//                committed, identical to n_valid >= T). q_out always writes every t so no downstream
//                reader ever sees uninitialized rows (padding rows can never corrupt the KV cache).
// Index space: [(D_q + 512)/128, T]  (36 / 20 / 12 for TP=1/2/4).
#include "m5_math_gaudi2.h"

void main(tensor qkv, tensor pos0, tensor q_out, tensor k_cache, tensor v_cache, int n_valid)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int q_dim = get_dim_size(q_out, 0);
    const int k_end = q_dim + 256;
    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));

    for (int t = start[1]; t < end[1]; ++t) {
        const int dst_pos = p0 + t;
        const bool kv_on = (n_valid <= 0) || (t < n_valid);
        for (int b = start[0]; b < end[0]; ++b) {
            const int d = b << 7;
            int5 sc = {d, t, 0, 0, 0};
            const bfloat128 x = v_bf16_ld_tnsr_b(sc, qkv, SW_L0CS);
            if (d < q_dim) {
                v_bf16_st_tnsr(sc, q_out, x);
            } else if (kv_on) {
                if (d < k_end) {
                    int5 kc = {d - q_dim, dst_pos, 0, 0, 0};
                    v_bf16_st_tnsr(kc, k_cache, x);
                } else {
                    int5 vc = {d - k_end, dst_pos, 0, 0, 0};
                    v_bf16_st_tnsr(vc, v_cache, x);
                }
            }
        }
    }
}
