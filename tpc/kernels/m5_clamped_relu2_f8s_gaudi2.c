// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Clamped Squared-ReLU + per-token/per-channel FP8_143 scale-restore -> lossless BF16 (table-free, 0/0 VLM spill).
// a = bf16(relu(bf16(clamp_scale * tanh(x * w_sc * x_sc / clamp_scale)))^2), 128 rows/iter.
// Tensors (dim 0 fastest):
//   x    bf16 [N, T]
//   x_sc f32  [T]     (per-token dynamic scale)
//   w_sc bf16 [N]     (per-channel scale)
//   y    bf16 [N, T]  (N % 128 == 0)
// Scalar param: clamp_scale (float, 16.0f).
// Index space: [N/128, T].
#include "m5_math_gaudi2.h"

void main(tensor x, tensor x_sc, tensor w_sc, tensor y, float clamp_scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const float inv_scale = ink_srecip(clamp_scale);

    for (int t = start[1]; t < end[1]; ++t) {
        int5 tc = {t, 0, 0, 0, 0};
        const float xsc = s_f32_ld_g((__global__ float*)gen_addr(tc, x_sc));
        #pragma loop_unroll(1)
        for (int b = start[0]; b < end[0]; ++b) {
            const int n0 = b << 7;
            int5 c = {n0, t, 0, 0, 0};
            int5 wc = {n0, 0, 0, 0, 0};
            const float64_pair_t f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, x, SW_L0CS));
            const float64_pair_t ws = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w_sc, SW_L0CS));
            float64_pair_t op;
            M5_CLAMPED_RELU2_X2(f.v1 * (ws.v1 * xsc), f.v2 * (ws.v2 * xsc), clamp_scale, inv_scale, op.v1, op.v2);
            v_bf16_st_tnsr(c, y, v_convert_f32_to_bf16_all_b(op));
        }
    }
}
