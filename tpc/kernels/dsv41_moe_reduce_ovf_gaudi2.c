// DSV4.1f Phase P9-1 Conditional Zero-Cost Overflow Accumulate Reduce for Zero-Bounce C1 MoE!
// Exits immediately on first scalar load when ovf_meta[0] <= 0 (>95% of layers -> <0.5 us!).
// When overflow experts ran via mxfp4_vmoe_up/dn, accumulates active y_grp[:, j, t] (where ovf_idx[j, t] >= 0)
// into existing y_out[:, t] in FP32 and writes back (supports BF16 or EO-F32 y_out via f32_out param).
//
// Tensors (TPC dim 0 fastest):
//   y_grp    bf16 [H, J, T]
//   ovf_idx  i32  [J, T]      (>= 0 if overflow expert active, -1 otherwise)
//   ovf_meta i32  [64]        (lane 0 = num_ovf_groups)
//   y_out    bf16/f32 [H, T]
// Index space: [(H / 256) * T] = [20 * T]. Params: f32_out (0=BF16, 1=EO-F32).
#include "g2m_math_gaudi2.h"

void main(tensor y_grp, tensor ovf_idx, tensor ovf_meta, tensor y_out, int f32_out)
{
    int5 mc = {0, 0, 0, 0, 0};
    if (s_i32_ld_g((__global__ int*)gen_addr(mc, ovf_meta)) <= 0) return;

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(y_out, 0) >> 8;  // 20
    const int JJ = get_dim_size(ovf_idx, 0);     // 6

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp / NG;
        const int g = pp - t * NG;
        const int n0 = g << 8;

        float64_pair_t s0 = {0}, s1 = {0};
        int any = 0;
        for (int j = 0; j < JJ; ++j) {
            int5 ic = {j, t, 0, 0, 0};
            if (s_i32_ld_g((__global__ int*)gen_addr(ic, ovf_idx)) < 0) continue;
            any = 1;
            int5 yc = {n0, j, t, 0, 0};
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y_grp, SW_L0CS));
            yc[0] = n0 + 128;
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y_grp, SW_L0CS));
            s0.v1 += f0.v1; s0.v2 += f0.v2;
            s1.v1 += f1.v1; s1.v2 += f1.v2;
        }
        if (!any) continue;

        int5 oc = {n0, t, 0, 0, 0};
        if (f32_out) {
            s0.v1 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS); oc[0] = n0 + 64;
            s0.v2 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS); oc[0] = n0 + 128;
            s1.v1 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS); oc[0] = n0 + 192;
            s1.v2 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS);
            oc[0] = n0;       v_f32_st_tnsr(oc, y_out, s0.v1);
            oc[0] = n0 + 64;  v_f32_st_tnsr(oc, y_out, s0.v2);
            oc[0] = n0 + 128; v_f32_st_tnsr(oc, y_out, s1.v1);
            oc[0] = n0 + 192; v_f32_st_tnsr(oc, y_out, s1.v2);
        } else {
            const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(oc, y_out, SW_L0CS));
            oc[0] = n0 + 128;
            const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(oc, y_out, SW_L0CS));
            s0.v1 += p0.v1; s0.v2 += p0.v2;
            s1.v1 += p1.v1; s1.v2 += p1.v2;
            oc[0] = n0;       v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(s0));
            oc[0] = n0 + 128; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(s1));
        }
    }
}
