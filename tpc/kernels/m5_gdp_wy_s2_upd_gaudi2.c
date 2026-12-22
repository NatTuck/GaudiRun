// SPDX-License-Identifier: Apache-2.0
// Mistral 5 GDP Wave P5.2 Stage-2 SSM state load/update (table-free, 0 st_g, literal 0/0 VLM spill).
//   mode == 0: copy HBM ssm_in -> SRAM s_f32[0] + s_bf16
//   mode != 0: s_out = gamma_end * s_in + ds_in, and update s_bf16_out
// Tensors (dim 0 fastest, split even/odd K=128):
//   s_in       f32  [128, 64, H_loc]
//   ds_in      f32  [128, 64, H_loc]
//   g_beta_c   f32  [64, 3, H_loc]
//   s_out      f32  [128, 64, H_loc]
//   s_bf16_out bf16 [128, 64, H_loc]
// Index space: [64 * H_loc] (1D split_dim=0, tpcs=24). Params: int mode.
#include "m5_math_gaudi2.h"

void main(tensor s_in, tensor ds_in, tensor g_beta_c, tensor s_out, tensor s_bf16_out, int mode)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int h = wi >> 6;
        const int r = wi & 63;

        int5 c0 = {0,  r, h, 0, 0};
        int5 c1 = {64, r, h, 0, 0};
        float64 sl = v_f32_ld_tnsr_b(c0, s_in, SW_L0CS);
        float64 sh = v_f32_ld_tnsr_b(c1, s_in, SW_L0CS);

        if (mode != 0) {
            int5 gc = {0, 2, h, 0, 0};
            const float gam = s_f32_ld_g((__global__ float*)gen_addr(gc, g_beta_c));
            const float64 gv = (float64)gam;
            sl = v_f32_mac_b(sl, gv, v_f32_ld_tnsr_b(c0, ds_in, SW_L0CS));
            sh = v_f32_mac_b(sh, gv, v_f32_ld_tnsr_b(c1, ds_in, SW_L0CS));
        }

        v_f32_st_tnsr(c0, s_out, sl);
        v_f32_st_tnsr(c1, s_out, sh);
        v_bf16_st_tnsr(c0, s_bf16_out, m5_f32_pair_to_bf16_linear(sl, sh));
    }
}
