// SPDX-License-Identifier: Apache-2.0
// Mistral 5 TP-MoE fused pre-AllReduce packer with Split-K support (table-free, literal 0/0 VLM spill).
// Combines routed MoE weighted sum over J experts * KS split-K [D=768, T] with shared expert update [H=3072, T]
// into one contiguous buffer ar_pack [D+H=3840, T] so a single AllReduce serves both paths!
// Tensors (dim 0 fastest):
//   ys      bf16 [D=768, J*KS, T]
//   rw      f32  [J=10, T]
//   sh_upd  bf16 [H=3072, T]
//   ar_pack bf16 [D+H=3840, T]
// Index space: [(D+H)/128 = 30, T]. Params: none.
#include "m5_math_gaudi2.h"

void main(tensor ys, tensor rw, tensor sh_upd, tensor ar_pack)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(ys, 0);
    const int J = get_dim_size(rw, 0);
    const int KS = get_dim_size(ys, 1) / J;
    const int nb_d = D >> 7;

    for (int t = start[1]; t < end[1]; ++t) {
        #pragma loop_unroll(1)
        for (int b = start[0]; b < end[0]; ++b) {
            if (b < nb_d) {
                const int d = b << 7;
                float64 a1 = 0.0f, a2 = 0.0f;
                #pragma loop_unroll(1)
                for (int j = 0; j < J; ++j) {
                    int5 rc = {j, t, 0, 0, 0};
                    const float64 vw = (float64)s_f32_ld_g((__global__ float*)gen_addr(rc, rw));
                    float64 p1 = 0.0f, p2 = 0.0f;
                    for (int ks = 0; ks < KS; ++ks) {
                        int5 yc = {d, j * KS + ks, t, 0, 0};
                        const float64_pair_t yf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, ys, SW_L0CS));
                        p1 += yf.v1;
                        p2 += yf.v2;
                    }
                    a1 = v_f32_mac_b(p1, vw, a1);
                    a2 = v_f32_mac_b(p2, vw, a2);
                }
                float64_pair_t ap;
                ap.v1 = a1;
                ap.v2 = a2;
                int5 oc = {d, t, 0, 0, 0};
                v_bf16_st_tnsr(oc, ar_pack, v_convert_f32_to_bf16_all_b(ap));
            } else {
                const int h = (b - nb_d) << 7;
                int5 sc = {h, t, 0, 0, 0};
                const bfloat128 x = v_bf16_ld_tnsr_b(sc, sh_upd, SW_L0CS);
                int5 oc = {D + h, t, 0, 0, 0};
                v_bf16_st_tnsr(oc, ar_pack, x);
            }
        }
    }
}
