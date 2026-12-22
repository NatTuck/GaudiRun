// SPDX-License-Identifier: Apache-2.0
// Mistral 5 GDP Wave P5.2 output sum & direct scatter to y_gdp [64, H_loc, T] (eliminates y_transpose!).
// Table-free, 0 st_g, literal 0/0 VLM spill.
// Tensors (dim 0 fastest):
//   y_inter_f32 f32 [64, 16, B_tot]
//   y_intra_f32 f32 [64, 16, B_tot]
//   y_out       f32 [64, H_loc, T]
// Index space: [H_loc * T] (1D split_dim=0, tpcs=24). Params: none.
#include "m5_math_gaudi2.h"

static inline int m5_wy_div_h(int b_idx, int H_loc) {
    if (H_loc == 6)  return (int)(((unsigned int)b_idx * 43691u) >> 18);
    if (H_loc == 12) return (int)(((unsigned int)b_idx * 43691u) >> 19);
    if (H_loc == 24) return (int)(((unsigned int)b_idx * 43691u) >> 20);
    return b_idx / H_loc;
}

void main(tensor y_inter_f32, tensor y_intra_f32, tensor y_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H_loc = get_dim_size(y_out, 1);

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int b_idx = wi >> 4;
        const int t_in = wi & 15;
        const int c = m5_wy_div_h(b_idx, H_loc);
        const int h = b_idx - c * H_loc;
        const int t_glob = (c << 4) + t_in;

        int5 ic = {0, t_in, b_idx, 0, 0};
        int5 oc = {0, h, t_glob, 0, 0};
        const float64 y = v_f32_ld_tnsr_b(ic, y_inter_f32, SW_L0CS) +
                          v_f32_ld_tnsr_b(ic, y_intra_f32, SW_L0CS);
        v_f32_st_tnsr(oc, y_out, y);
    }
}
