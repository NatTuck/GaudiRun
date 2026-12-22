// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Pixtral ViT QKV split + native interleaved 2D axial RoPE (table-free, 0 VLM spill).
// Tensors (dim 0 fastest):
//   qkv      bf16 [6144, M]        (q: 0..2047, k: 2048..4095, v: 4096..6143)
//   cos_f32  f32  [64, M]
//   sin_f32  f32  [64, M]
//   q_out    bf16 [128, 4096, 16]
//   k_out    bf16 [128, 4096, 16]
//   v_out    bf16 [128, 4096, 16]
// Scalar param (SRF 0): t_base (int).
// Index space: [16, M], split_dim=1, tpcs=24.
#include "m5_math_gaudi2.h"

void main(tensor qkv, tensor cos_t, tensor sin_t,
          tensor q_out, tensor k_out, tensor v_out, int t_base)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    for (int t = start[1]; t < end[1]; ++t) {
        int5 rc = {0, t, 0, 0, 0};
        const float64 c = v_f32_ld_tnsr_b(rc, cos_t, SW_L0CS);
        const float64 s = v_f32_ld_tnsr_b(rc, sin_t, SW_L0CS);
        const int dst_t = t_base + t;

        for (int h = start[0]; h < end[0]; ++h) {
            const int d = h << 7;
            int5 qc = {d, t, 0, 0, 0};
            const float64_pair_t qp = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(qc, qkv, SW_L0CS));
            float64_pair_t qop;
            qop.v1 = qp.v1 * c - qp.v2 * s;
            qop.v2 = qp.v2 * c + qp.v1 * s;
            int5 oc = {0, dst_t, h, 0, 0};
            v_bf16_st_tnsr(oc, q_out, v_convert_f32_to_bf16_all_b(qop));

            int5 kc = {2048 + d, t, 0, 0, 0};
            const float64_pair_t kp = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(kc, qkv, SW_L0CS));
            float64_pair_t kop;
            kop.v1 = kp.v1 * c - kp.v2 * s;
            kop.v2 = kp.v2 * c + kp.v1 * s;
            v_bf16_st_tnsr(oc, k_out, v_convert_f32_to_bf16_all_b(kop));

            int5 vc = {4096 + d, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, v_out, v_bf16_ld_tnsr_b(vc, qkv, SW_L0CS));
        }
    }
}
