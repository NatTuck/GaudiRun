// SPDX-License-Identifier: Apache-2.0
// Mistral 5 TP-MoE post-AllReduce unpack + RMSNorm (table-free, literal 0/0 VLM spill).
// Reads AllReduce result ar_recv [D+H=3840, T]:
//   - [0..D-1, t]:   2-pass RMSNorm with norm_w [D=768] -> moe_comb [D=768, T]
//   - [D..D+H-1, t]: copy -> sh_out [H=3072, T]
// Scalar param (SRF 0): eps (float, 1e-5f).
// Index space: [T].
#include "m5_math_gaudi2.h"

void main(tensor ar_recv, tensor norm_w, tensor moe_comb, tensor sh_out, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(moe_comb, 0);
    const int H = get_dim_size(sh_out, 0);
    const int nb_d = D >> 7;
    const int nb_h = H >> 7;
    const float inv_d = ink_srecip((float)D);

    for (int t = start[0]; t < end[0]; ++t) {
        float64 sq = 0.0f;
        #pragma loop_unroll(1)
        for (int b = 0; b < nb_d; ++b) {
            int5 xc = {b << 7, t, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, ar_recv, SW_L0CS));
            sq = v_f32_mac_b(xf.v1, xf.v1, sq);
            sq = v_f32_mac_b(xf.v2, xf.v2, sq);
        }

        const float64 inv_rms = m5_rsqrt64(m5_r_sum64(sq) * inv_d + eps);

        #pragma loop_unroll(1)
        for (int b = 0; b < nb_d; ++b) {
            const int d = b << 7;
            int5 xc = {d, t, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, ar_recv, SW_L0CS));
            int5 wc = {d, 0, 0, 0, 0};
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w, SW_L0CS));
            float64_pair_t op;
            op.v1 = (xf.v1 * inv_rms) * wf.v1;
            op.v2 = (xf.v2 * inv_rms) * wf.v2;
            v_bf16_st_tnsr(xc, moe_comb, v_convert_f32_to_bf16_all_b(op));
        }

        #pragma loop_unroll(1)
        for (int b = 0; b < nb_h; ++b) {
            const int h = b << 7;
            int5 sc = {D + h, t, 0, 0, 0};
            const bfloat128 x = v_bf16_ld_tnsr_b(sc, ar_recv, SW_L0CS);
            int5 oc = {h, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, sh_out, x);
        }
    }
}
