// SPDX-License-Identifier: Apache-2.0
// Mistral 5 MTP-3 prep: eh = concat([rms_norm(embed_w[tok_ids[t]], norm_e), rms_norm(h[:, t], norm_h)])
// in BF16 [2*H=6144, T] (embed FIRST [0..H-1], hidden SECOND [H..2*H-1], table-free, 0 VLM spill).
// Tensors (dim 0 fastest):
//   embed_w  bf16 [H=3072, V]
//   tok_ids  i32  [T]
//   h        bf16 [H=3072, T]
//   norm_e   bf16 [H=3072]
//   norm_h   bf16 [H=3072]
//   eh       bf16 [2*H=6144, T]
// Scalar param (SRF 0): eps (float, 1e-5f).
// Index space: [2, T] (half=0 -> embed RMSNorm -> eh[0..H-1, t]; half=1 -> hidden RMSNorm -> eh[H..2*H-1, t]).
#include "m5_math_gaudi2.h"

void main(tensor embed_w, tensor tok_ids, tensor h, tensor norm_e, tensor norm_h, tensor eh, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(h, 0);
    const int NB = H >> 7;  // 3072 / 128 = 24
    const float inv_h = ink_srecip((float)H);

    for (int hidx = start[0]; hidx < end[0]; ++hidx) {
        if (hidx == 0) {
            for (int t = start[1]; t < end[1]; ++t) {
                int5 tc = {t, 0, 0, 0, 0};
                const int tok = s_i32_ld_g((__global__ int*)gen_addr(tc, tok_ids));
                float64 sq = 0.0f;
                #pragma loop_unroll(1)
                for (int b = 0; b < NB; ++b) {
                    int5 ec = {b << 7, tok, 0, 0, 0};
                    const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ec, embed_w, SW_L0CS));
                    sq = v_f32_mac_b(xf.v1, xf.v1, sq);
                    sq = v_f32_mac_b(xf.v2, xf.v2, sq);
                }
                const float64 inv_rms = m5_rsqrt64(m5_r_sum64(sq) * inv_h + eps);
                #pragma loop_unroll(1)
                for (int b = 0; b < NB; ++b) {
                    const int d = b << 7;
                    int5 ec = {d, tok, 0, 0, 0};
                    const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ec, embed_w, SW_L0CS));
                    int5 wc = {d, 0, 0, 0, 0};
                    const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_e, SW_L0CS));
                    float64_pair_t op;
                    op.v1 = (xf.v1 * inv_rms) * wf.v1;
                    op.v2 = (xf.v2 * inv_rms) * wf.v2;
                    int5 oc = {d, t, 0, 0, 0};
                    v_bf16_st_tnsr(oc, eh, v_convert_f32_to_bf16_all_b(op));
                }
            }
        } else {
            for (int t = start[1]; t < end[1]; ++t) {
                float64 sq = 0.0f;
                #pragma loop_unroll(1)
                for (int b = 0; b < NB; ++b) {
                    int5 hc = {b << 7, t, 0, 0, 0};
                    const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h, SW_L0CS));
                    sq = v_f32_mac_b(xf.v1, xf.v1, sq);
                    sq = v_f32_mac_b(xf.v2, xf.v2, sq);
                }
                const float64 inv_rms = m5_rsqrt64(m5_r_sum64(sq) * inv_h + eps);
                #pragma loop_unroll(1)
                for (int b = 0; b < NB; ++b) {
                    const int d = b << 7;
                    int5 hc = {d, t, 0, 0, 0};
                    const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h, SW_L0CS));
                    int5 wc = {d, 0, 0, 0, 0};
                    const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_h, SW_L0CS));
                    float64_pair_t op;
                    op.v1 = (xf.v1 * inv_rms) * wf.v1;
                    op.v2 = (xf.v2 * inv_rms) * wf.v2;
                    int5 oc = {H + d, t, 0, 0, 0};
                    v_bf16_st_tnsr(oc, eh, v_convert_f32_to_bf16_all_b(op));
                }
            }
        }
    }
}
