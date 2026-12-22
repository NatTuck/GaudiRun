// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Rolling-SRAM MoE prefill scatter + RMSNorm (TP=1) or pack_ar (TP>1).
// Zero VLM spill (st_l_v=0, ld_l_v=0), 0 st_g, exact RMSNorm matching m5_moe_combine_norm_gaudi2.c.
// Tensors (dim 0 fastest):
//   y_sorted    bf16 [D=768, M_pad]
//   scatter_pos i32  [J=10, T]
//   top_rw      f32  [J=10, T]
//   moe_norm    bf16 [D=768]
//   sh_upd      bf16 [H=3072, T]   (read only when pack_ar != 0)
//   out         bf16 [out_dim, T]  (768 if pack_ar==0 else 3840)
// Scalar params:
//   SRF 0: float eps
//   SRF 1: int pack_ar (0 = TP=1 RMSNorm -> moe_comb; 1 = TP>1 pack [comb_partial(768), sh_upd(3072)] -> ar_send)
// Index space: [T] (split across 24 TPCs).
#include "m5_math_gaudi2.h"

void main(tensor y_sorted, tensor scatter_pos, tensor top_rw, tensor moe_norm, tensor sh_upd, tensor out,
          float eps, int pack_ar)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(y_sorted, 0);   // 768
    const int NB = D >> 7;                     // 6
    const int J = get_dim_size(scatter_pos, 0);
    const int H = get_dim_size(sh_upd, 0);     // 3072
    const int HNB = H >> 7;                    // 24
    const float inv_d = ink_srecip((float)D);

    for (int t = start[0]; t < end[0]; ++t) {
        if (pack_ar != 0) {
            #pragma loop_unroll(1)
            for (int blk = 0; blk < NB; ++blk) {
                float64 a1 = 0.0f, a2 = 0.0f;
                for (int j = 0; j < J; ++j) {
                    int5 pc = {j, t, 0, 0, 0};
                    const int row = s_i32_ld_g((__global__ int*)gen_addr(pc, scatter_pos));
                    if (row < 0) continue;
                    const float rw = s_f32_ld_g((__global__ float*)gen_addr(pc, top_rw));
                    int5 sc = {blk << 7, row, 0, 0, 0};
                    const float64_pair_t f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, y_sorted, SW_L0CS));
                    a1 = v_f32_mac_b(f.v1, rw, a1);
                    a2 = v_f32_mac_b(f.v2, rw, a2);
                }
                float64_pair_t ap = {a1, a2};
                int5 oc = {blk << 7, t, 0, 0, 0};
                v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(ap));
            }
            #pragma loop_unroll(1)
            for (int blk = 0; blk < HNB; ++blk) {
                int5 sc = {blk << 7, t, 0, 0, 0};
                int5 oc = {D + (blk << 7), t, 0, 0, 0};
                v_bf16_st_tnsr(oc, out, v_bf16_ld_tnsr_b(sc, sh_upd, SW_L0CS));
            }
        } else {
            // TP=1: store BF16-rounded comb into out first? Avoid read-after-write hazard (Pitfall #24A) by
            // doing two tiny passes over the 10 active rows per block (all resident in L1 cache!).
            float64 sq = 0.0f;
            #pragma loop_unroll(1)
            for (int blk = 0; blk < NB; ++blk) {
                float64 a1 = 0.0f, a2 = 0.0f;
                for (int j = 0; j < J; ++j) {
                    int5 pc = {j, t, 0, 0, 0};
                    const int row = s_i32_ld_g((__global__ int*)gen_addr(pc, scatter_pos));
                    if (row < 0) continue;
                    const float rw = s_f32_ld_g((__global__ float*)gen_addr(pc, top_rw));
                    int5 sc = {blk << 7, row, 0, 0, 0};
                    const float64_pair_t f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, y_sorted, SW_L0CS));
                    a1 = v_f32_mac_b(f.v1, rw, a1);
                    a2 = v_f32_mac_b(f.v2, rw, a2);
                }
                float64_pair_t ap = {a1, a2};
                const bfloat128 mbf = v_convert_f32_to_bf16_all_b(ap);
                const float64_pair_t mf = v_convert_bf16_to_f32_all_b(mbf);
                sq = v_f32_mac_b(mf.v2, mf.v2, v_f32_mac_b(mf.v1, mf.v1, sq));
            }
            const float64 inv_rms = m5_rsqrt64(m5_r_sum64(sq) * inv_d + eps);
            #pragma loop_unroll(1)
            for (int blk = 0; blk < NB; ++blk) {
                float64 a1 = 0.0f, a2 = 0.0f;
                for (int j = 0; j < J; ++j) {
                    int5 pc = {j, t, 0, 0, 0};
                    const int row = s_i32_ld_g((__global__ int*)gen_addr(pc, scatter_pos));
                    if (row < 0) continue;
                    const float rw = s_f32_ld_g((__global__ float*)gen_addr(pc, top_rw));
                    int5 sc = {blk << 7, row, 0, 0, 0};
                    const float64_pair_t f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, y_sorted, SW_L0CS));
                    a1 = v_f32_mac_b(f.v1, rw, a1);
                    a2 = v_f32_mac_b(f.v2, rw, a2);
                }
                float64_pair_t ap = {a1, a2};
                const bfloat128 mbf = v_convert_f32_to_bf16_all_b(ap);
                const float64_pair_t mf = v_convert_bf16_to_f32_all_b(mbf);
                int5 wc = {blk << 7, 0, 0, 0, 0};
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, moe_norm, SW_L0CS));
                float64_pair_t op = {(mf.v1 * inv_rms) * wf.v1, (mf.v2 * inv_rms) * wf.v2};
                int5 oc = {blk << 7, t, 0, 0, 0};
                v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(op));
            }
        }
    }
}
