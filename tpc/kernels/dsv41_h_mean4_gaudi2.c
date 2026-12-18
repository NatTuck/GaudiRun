// DSV4.1f DSpark Target State Capture: main_hidden[:, s, t] = mean_{c=0..3} h[:, c, t] (BF16).
// Captures target layers 37 (s=0), 38 (s=1), 39 (s=2) attention inputs into contiguous [15360, T] for mtp0.main_proj!
//
// Tensors (TPC dim 0 fastest):
//   h            bf16 [5120, 4, T]
//   main_hidden  bf16 [15360, T]       (3 slices of 5120: slice 0=L37, 1=L38, 2=L39)
// Index space: [40 * T] (40 chunks of 128 BF16s per token). Params: slice_idx (0, 1, or 2).
#include "g2m_math_gaudi2.h"

void main(tensor h, tensor main_hidden, int slice_idx)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NT = get_dim_size(h, 0) >> 7;  // 40
    const int dst_off = slice_idx * get_dim_size(h, 0);

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp / NT;
        const int tile = pp - t * NT;
        const int d0 = tile << 7;

        int5 hc = {d0, 0, t, 0, 0};
        const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h, SW_L0CS));
        hc[1] = 1;
        const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h, SW_L0CS));
        hc[1] = 2;
        const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h, SW_L0CS));
        hc[1] = 3;
        const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h, SW_L0CS));

        float64_pair_t m;
        m.v1 = ((f0.v1 + f1.v1) + (f2.v1 + f3.v1)) * 0.25f;
        m.v2 = ((f0.v2 + f1.v2) + (f2.v2 + f3.v2)) * 0.25f;

        int5 oc = {dst_off + d0, t, 0, 0, 0};
        v_bf16_st_tnsr(oc, main_hidden, v_convert_f32_to_bf16_all_b(m));
    }
}
