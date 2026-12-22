// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Fused TP AllGather rank-reduce + Wide-Residual Write (table-free, literal 0/0 VLM spill).
// Computes exact BF16-rounded sum_r ag[d, t, r], then updates 3 wide-residual streams sequentially.
// Tensors (dim 0 fastest):
//   ag          bf16 [H, T, W]
//   streams_in  bf16 [3*H, T]
//   write_logit f32  [3]
//   ret_logit   f32  [3]
//   streams_out bf16 [3*H, T]
// Scalar param (SRF 0): max_forget (float, 0.1f).
// Index space: [H/128 = 24, T].
#include "m5_math_gaudi2.h"

void main(tensor ag, tensor streams_in, tensor write_logit, tensor ret_logit, tensor streams_out, float max_forget)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(ag, 0);
    const int W = get_dim_size(ag, 2);

    float w[3], ret[3];
    for (int s = 0; s < 3; ++s) {
        int5 lc = {s, 0, 0, 0, 0};
        const float wl = s_f32_ld_g((__global__ float*)gen_addr(lc, write_logit));
        const float rl = s_f32_ld_g((__global__ float*)gen_addr(lc, ret_logit));
        w[s] = 2.0f * m5_s_sigmoid(wl);
        ret[s] = 1.0f - max_forget * m5_s_sigmoid(-rl);
    }

    for (int t = start[1]; t < end[1]; ++t) {
        for (int b = start[0]; b < end[0]; ++b) {
            const int d = b << 7;
            float64 acc_v1 = 0.0f, acc_v2 = 0.0f;
            #pragma loop_unroll(1)
            for (int r = 0; r < W; ++r) {
                int5 ac = {d, t, r, 0, 0};
                const float64_pair_t af = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ac, ag, SW_L0CS));
                acc_v1 += af.v1;
                acc_v2 += af.v2;
            }
            float64_pair_t sp;
            sp.v1 = acc_v1; sp.v2 = acc_v2;
            const float64_pair_t uf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(sp));

            #pragma loop_unroll(1)
            for (int s = 0; s < 3; ++s) {
                int5 c = {d + s * H, t, 0, 0, 0};
                const float64_pair_t xs = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, streams_in, SW_L0CS));
                const float ws = w[s];
                const float rs = ret[s];
                float64_pair_t os;
                os.v1 = v_f32_mac_b(uf.v1, ws, xs.v1 * rs);
                os.v2 = v_f32_mac_b(uf.v2, ws, xs.v2 * rs);
                v_bf16_st_tnsr(c, streams_out, v_convert_f32_to_bf16_all_b(os));
            }
        }
    }
}
