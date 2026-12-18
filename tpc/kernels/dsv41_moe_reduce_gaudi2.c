// DSV4.1f Fast 24-TPC MoE Local Expert Reduce (sums active y_grp[:, j, t] into y_moe_glob[:, t] in F32!).
// Tensors (TPC dim 0 fastest):
//   y_grp      bf16 [H, J, T_glob]   (H = 5120, J = 6)
//   idx_local  i32  [J, T_glob]      (>= 0 if local expert active, -1 if remote)
//   y_out      bf16/f32 [H, T_glob]  (0 if no local expert active and accum==0; preserved if accum==1; F32 [even64, odd64] when bit1 set)
// Index space: [(H / 256) * T_glob] = [20 * T_glob]. Params: accum (bit0: 0=overwrite, 1=add; bit1: 0=BF16, 1=F32 [even64, odd64]).
#include "g2m_math_gaudi2.h"

void main(tensor y_grp, tensor idx_local, tensor y_out, int accum)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(y_out, 0) >> 8;  // 20
    const int JJ = get_dim_size(idx_local, 0);   // 6
    const int do_accum = accum & 1;
    const int f32_out  = (accum >> 1) & 1;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp / NG;
        const int g = pp - t * NG;
        const int n0 = g << 8;

        float64_pair_t s0 = {0}, s1 = {0};
        int any = 0;
        for (int j = 0; j < JJ; ++j) {
            int5 ic = {j, t, 0, 0, 0};
            if (s_i32_ld_g((__global__ int*)gen_addr(ic, idx_local)) < 0) continue;
            any = 1;
            int5 yc = {n0, j, t, 0, 0};
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y_grp, SW_L0CS));
            yc[0] = n0 + 128;
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y_grp, SW_L0CS));
            s0.v1 += f0.v1; s0.v2 += f0.v2;
            s1.v1 += f1.v1; s1.v2 += f1.v2;
        }
        int5 oc = {n0, t, 0, 0, 0};
        if (!any) {
            if (!do_accum) {
                if (f32_out) {
                    const float64 zf = (float64)0.0f;
                    v_f32_st_tnsr(oc, y_out, zf);
                    oc[0] = n0 + 64;  v_f32_st_tnsr(oc, y_out, zf);
                    oc[0] = n0 + 128; v_f32_st_tnsr(oc, y_out, zf);
                    oc[0] = n0 + 192; v_f32_st_tnsr(oc, y_out, zf);
                } else {
                    v_bf16_st_tnsr(oc, y_out, (bfloat128)0);
                    oc[0] = n0 + 128;
                    v_bf16_st_tnsr(oc, y_out, (bfloat128)0);
                }
            }
        } else if (f32_out) {
            if (do_accum) {
                oc[0] = n0;       s0.v1 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS);
                oc[0] = n0 + 64;  s0.v2 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS);
                oc[0] = n0 + 128; s1.v1 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS);
                oc[0] = n0 + 192; s1.v2 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS);
            }
            oc[0] = n0;       v_f32_st_tnsr(oc, y_out, s0.v1);
            oc[0] = n0 + 64;  v_f32_st_tnsr(oc, y_out, s0.v2);
            oc[0] = n0 + 128; v_f32_st_tnsr(oc, y_out, s1.v1);
            oc[0] = n0 + 192; v_f32_st_tnsr(oc, y_out, s1.v2);
        } else {
            if (do_accum) {
                s0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(s0));
                s1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(s1));
                const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(oc, y_out, SW_L0CS));
                int5 oc1 = {n0 + 128, t, 0, 0, 0};
                const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(oc1, y_out, SW_L0CS));
                s0.v1 += p0.v1; s0.v2 += p0.v2;
                s1.v1 += p1.v1; s1.v2 += p1.v2;
            }
            v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(s0));
            oc[0] = n0 + 128;
            v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(s1));
        }
    }
}
