// SPDX-License-Identifier: Apache-2.0
// Mistral 5 TP AllGather rank-reduce: out[d, t] = bf16(sum_r ag[d, t, r]) (table-free, 0 VLM spill).
// Tensors (dim 0 fastest):
//   ag   bf16 [D, T, W]  (rank-major AllGather output, W = tp_world, D % 128 == 0)
//   out  bf16 [D, T]
// Index space: [D/128, T]. Params: none.
#include "m5_math_gaudi2.h"

void main(tensor ag, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int W = get_dim_size(ag, 2);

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
            float64_pair_t op;
            op.v1 = acc_v1;
            op.v2 = acc_v2;
            int5 oc = {d, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(op));
        }
    }
}
