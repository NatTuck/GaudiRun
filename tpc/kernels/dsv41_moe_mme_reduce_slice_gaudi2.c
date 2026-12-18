// DSV4.1f Sliced F32 Reduce + 256-Col De-Interleave for Large-Batch Direct FP8 MME MoE (Prefill T=128 / TG=1024!).
// Reduces only local experts in [e_off, e_off + e_cnt) using y_w2 [H, M_cap, e_cnt] (reusing existing 4096-row scratch!),
// either initializing y_out (accum == 0) or accumulating onto y_out (accum == 1)!
//
// Tensors (TPC dim 0 fastest):
//   y_w2       bf16 [H, M_cap, e_cnt]   (H = 5120, 256-col interleaved)
//   idx_local  i32  [J, TG]
//   tok_em     i32  [64, J, TG]         (lane 0 = (e_glob << 8) | m)
//   y_out      bf16/f32 [H, TG]         (natural BF16 or F32 [even64, odd64] when bit1 set)
// Index space: [TG]. Params: e_off, e_cnt, accum (bit0: 0=overwrite, 1=accumulate; bit1: 0=BF16, 1=F32 [even64, odd64]).
#include "g2m_math_gaudi2.h"

void main(tensor y_w2, tensor idx_local, tensor tok_em, tensor y_out, int e_off, int e_cnt, int accum)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(y_out, 0) >> 8;  // 20
    const int JJ = get_dim_size(idx_local, 0);   // 6
    const int e_hi = e_off + e_cnt;
    const int do_accum = accum & 1;
    const int f32_out  = (accum >> 1) & 1;

    for (int t = start[0]; t < end[0]; ++t) {
        int e_act[6];
        int m_act[6];
        int n_act = 0;

        for (int j = 0; j < JJ; ++j) {
            int5 ic = {j, t, 0, 0, 0};
            const int le = s_i32_ld_g((__global__ int*)gen_addr(ic, idx_local));
            if (le < e_off || le >= e_hi) continue;
            int5 tmc = {0, j, t, 0, 0};
            const int em = s_i32_ld_g((__global__ int*)gen_addr(tmc, tok_em));
            if (em < 0) continue;
            e_act[n_act] = (em >> 8) - e_off;
            m_act[n_act] = em & 0xff;
            ++n_act;
        }

        if (n_act == 0) {
            if (do_accum) continue;
            int5 oc = {0, t, 0, 0, 0};
            if (f32_out) {
                const float64 zf = (float64)0.0f;
                for (int g = 0; g < NG; ++g) {
                    const int n0 = g << 8;
                    oc[0] = n0;       v_f32_st_tnsr(oc, y_out, zf);
                    oc[0] = n0 + 64;  v_f32_st_tnsr(oc, y_out, zf);
                    oc[0] = n0 + 128; v_f32_st_tnsr(oc, y_out, zf);
                    oc[0] = n0 + 192; v_f32_st_tnsr(oc, y_out, zf);
                }
            } else {
                const bfloat128 z = (bfloat128)0;
                for (int g = 0; g < NG; ++g) {
                    const int n0 = g << 8;
                    oc[0] = n0;       v_bf16_st_tnsr(oc, y_out, z);
                    oc[0] = n0 + 128; v_bf16_st_tnsr(oc, y_out, z);
                }
            }
            continue;
        }

        int5 oc = {0, t, 0, 0, 0};
#pragma loop_unroll(1)
        for (int g = 0; g < NG; ++g) {
            const int n0 = g << 8;
            int5 yc0 = {n0, m_act[0], e_act[0], 0, 0};
            const float64_pair_t f0a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS));
            yc0[0] = n0 + 128;
            const float64_pair_t f0b = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS));
            float64 sa0 = f0a.v1, sb0 = f0a.v2, sa1 = f0b.v1, sb1 = f0b.v2;

            for (int a = 1; a < n_act; ++a) {
                int5 yc = {n0, m_act[a], e_act[a], 0, 0};
                const float64_pair_t fa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y_w2, SW_L0CS));
                yc[0] = n0 + 128;
                const float64_pair_t fb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y_w2, SW_L0CS));
                sa0 += fa.v1; sb0 += fa.v2;
                sa1 += fb.v1; sb1 += fb.v2;
            }

            float64_pair_t out0 = g2m_nat_to_eo(sa0, sa1);
            float64_pair_t out1 = g2m_nat_to_eo(sb0, sb1);
            if (f32_out) {
                if (do_accum) {
                    oc[0] = n0;       out0.v1 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS);
                    oc[0] = n0 + 64;  out0.v2 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS);
                    oc[0] = n0 + 128; out1.v1 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS);
                    oc[0] = n0 + 192; out1.v2 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS);
                }
                oc[0] = n0;       v_f32_st_tnsr(oc, y_out, out0.v1);
                oc[0] = n0 + 64;  v_f32_st_tnsr(oc, y_out, out0.v2);
                oc[0] = n0 + 128; v_f32_st_tnsr(oc, y_out, out1.v1);
                oc[0] = n0 + 192; v_f32_st_tnsr(oc, y_out, out1.v2);
            } else {
                if (do_accum) {
                    oc[0] = n0;
                    const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(oc, y_out, SW_L0CS));
                    oc[0] = n0 + 128;
                    const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(oc, y_out, SW_L0CS));
                    out0.v1 += p0.v1; out0.v2 += p0.v2;
                    out1.v1 += p1.v1; out1.v2 += p1.v2;
                }
                oc[0] = n0;       v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(out0));
                oc[0] = n0 + 128; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(out1));
            }
        }
    }
}
