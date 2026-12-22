// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Batched / Multi-Step GDP causal depthwise conv1d (k=4, no bias) + SiLU + FP8_143 scale-restore.
// Rescales qkvg[c, t] by x_sc[t] * w_sc[c] -> BF16 BEFORE conv MAC and conv_out state shift!
// Tensors (dim 0 fastest):
//   qkvg     bf16 [gqkvg_loc, B*k_steps]
//   x_sc     f32  [B*k_steps]
//   w_sc     bf16 [gqkvg_loc]
//   conv_in  bf16 [gconv_loc, 3, num_sb]
//   conv_w   bf16 [gconv_loc, 4]
//   in_sb    i32  [B*k_steps]
//   out_sb   i32  [B*k_steps]
//   qkv_out  bf16 [gconv_loc, B*k_steps]
//   conv_out bf16 [gconv_loc, 3, num_sb]
// Scalar: k_steps (1, 2, or 4).
// Index space: [B * (gconv_loc / 128)] (1D, split_dim=0, tpcs=min(grid, 24)).
#include "m5_math_gaudi2.h"

void main(tensor qkvg, tensor x_sc, tensor w_sc, tensor conv_in, tensor conv_w, tensor in_sb, tensor out_sb,
          tensor qkv_out, tensor conv_out, int k_steps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int nb = get_dim_size(qkv_out, 0) >> 7;

    for (int gid = start[0]; gid < end[0]; ++gid) {
        const int blk = gid % nb;
        const int b = gid / nb;
        const int c = blk << 7;
        const int t0 = b * k_steps;

        int5 sbc0 = {t0, 0, 0, 0, 0};
        const int in_b0 = s_i32_ld_g((__global__ int*)gen_addr(sbc0, in_sb));

        int5 wsc_c = {c, 0, 0, 0, 0};
        const float64_pair_t ws = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wsc_c, w_sc, SW_L0CS));

        int5 wc = {c, 0, 0, 0, 0};
        const bfloat128 w0 = v_bf16_ld_tnsr_b(wc, conv_w, SW_L0CS); wc[1] = 1;
        const bfloat128 w1 = v_bf16_ld_tnsr_b(wc, conv_w, SW_L0CS); wc[1] = 2;
        const bfloat128 w2 = v_bf16_ld_tnsr_b(wc, conv_w, SW_L0CS); wc[1] = 3;
        const bfloat128 w3 = v_bf16_ld_tnsr_b(wc, conv_w, SW_L0CS);

        int5 sc = {c, 0, in_b0, 0, 0};
        bfloat128 b0 = v_bf16_ld_tnsr_b(sc, conv_in, SW_L0CS); sc[1] = 1;
        bfloat128 b1 = v_bf16_ld_tnsr_b(sc, conv_in, SW_L0CS); sc[1] = 2;
        bfloat128 b2 = v_bf16_ld_tnsr_b(sc, conv_in, SW_L0CS);

        #pragma loop_unroll(1)
        for (int s = 0; s < k_steps; ++s) {
            const int t = t0 + s;
            int5 sbco = {t, 0, 0, 0, 0};
            const int ob = s_i32_ld_g((__global__ int*)gen_addr(sbco, out_sb));
            const float xsc = s_f32_ld_g((__global__ float*)gen_addr(sbco, x_sc));
            int5 xc = {c, t, 0, 0, 0};
            float64_pair_t bxf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, qkvg, SW_L0CS));
            bxf.v1 *= ws.v1 * xsc;
            bxf.v2 *= ws.v2 * xsc;
            const bfloat128 bx = v_convert_f32_to_bf16_all_b(bxf);

            float128 acc = {0};
            acc = v_bf16_mac_acc32_b(b0, w0, acc, 0);
            acc = v_bf16_mac_acc32_b(b1, w1, acc, 0);
            acc = v_bf16_mac_acc32_b(b2, w2, acc, 0);
            acc = v_bf16_mac_acc32_b(bx, w3, acc, 0);

            float64_pair_t op;
            op.v1 = m5_silu(acc.v1);
            op.v2 = m5_silu(acc.v2);
            int5 oc_q = {c, t, 0, 0, 0};
            v_bf16_st_tnsr(oc_q, qkv_out, v_convert_f32_to_bf16_all_b(op));

            b0 = b1; b1 = b2; b2 = bx;

            int5 oc = {c, 0, ob, 0, 0};
            v_bf16_st_tnsr(oc, conv_out, b0); oc[1] = 1;
            v_bf16_st_tnsr(oc, conv_out, b1); oc[1] = 2;
            v_bf16_st_tnsr(oc, conv_out, b2);
        }
    }
}
