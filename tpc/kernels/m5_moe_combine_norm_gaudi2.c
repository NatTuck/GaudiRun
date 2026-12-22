// SPDX-License-Identifier: Apache-2.0
// Mistral 5 MoE combine (single-pass ys read, weighted sum over J=10 experts * KS split-K in F32)
// + BF16 round + RMSNorm (D=768, LUT-free, 0 VLM spill).
// Tensors (dim 0 fastest): ys bf16 [D=768, J*KS, T], rw f32 [J=10, T], norm_w bf16 [D=768], out bf16 [D=768, T].
// Scalar param (SRF 0): eps (float, 1e-5f).
// Index space: [T].
#include "m5_math_gaudi2.h"

void main(tensor ys, tensor rw, tensor norm_w, tensor out, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(out, 0);
    const int NB = D >> 7;
    const int J = get_dim_size(rw, 0);
    const int KS = get_dim_size(ys, 1) / J;
    const float inv_d = ink_srecip((float)D);

    for (int t = start[0]; t < end[0]; ++t) {
        if (NB == 6) {
            float64 a1_0 = 0.0f, a2_0 = 0.0f;
            float64 a1_1 = 0.0f, a2_1 = 0.0f;
            float64 a1_2 = 0.0f, a2_2 = 0.0f;
            float64 a1_3 = 0.0f, a2_3 = 0.0f;
            float64 a1_4 = 0.0f, a2_4 = 0.0f;
            float64 a1_5 = 0.0f, a2_5 = 0.0f;

            #pragma loop_unroll(1)
            for (int j = 0; j < J; ++j) {
                int5 rc = {j, t, 0, 0, 0};
                const float64 vw = (float64)s_f32_ld_g((__global__ float*)gen_addr(rc, rw));
                float64 p1_0 = 0.0f, p2_0 = 0.0f;
                float64 p1_1 = 0.0f, p2_1 = 0.0f;
                float64 p1_2 = 0.0f, p2_2 = 0.0f;
                float64 p1_3 = 0.0f, p2_3 = 0.0f;
                float64 p1_4 = 0.0f, p2_4 = 0.0f;
                float64 p1_5 = 0.0f, p2_5 = 0.0f;
                for (int ks = 0; ks < KS; ++ks) {
                    const int col = j * KS + ks;
                    int5 yc = {0, col, t, 0, 0};
                    float64_pair_t yf;
                    yf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, ys, SW_L0CS)); p1_0 += yf.v1; p2_0 += yf.v2; yc[0] = 128;
                    yf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, ys, SW_L0CS)); p1_1 += yf.v1; p2_1 += yf.v2; yc[0] = 256;
                    yf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, ys, SW_L0CS)); p1_2 += yf.v1; p2_2 += yf.v2; yc[0] = 384;
                    yf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, ys, SW_L0CS)); p1_3 += yf.v1; p2_3 += yf.v2; yc[0] = 512;
                    yf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, ys, SW_L0CS)); p1_4 += yf.v1; p2_4 += yf.v2; yc[0] = 640;
                    yf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, ys, SW_L0CS)); p1_5 += yf.v1; p2_5 += yf.v2;
                }
                a1_0 = v_f32_mac_b(p1_0, vw, a1_0); a2_0 = v_f32_mac_b(p2_0, vw, a2_0);
                a1_1 = v_f32_mac_b(p1_1, vw, a1_1); a2_1 = v_f32_mac_b(p2_1, vw, a2_1);
                a1_2 = v_f32_mac_b(p1_2, vw, a1_2); a2_2 = v_f32_mac_b(p2_2, vw, a2_2);
                a1_3 = v_f32_mac_b(p1_3, vw, a1_3); a2_3 = v_f32_mac_b(p2_3, vw, a2_3);
                a1_4 = v_f32_mac_b(p1_4, vw, a1_4); a2_4 = v_f32_mac_b(p2_4, vw, a2_4);
                a1_5 = v_f32_mac_b(p1_5, vw, a1_5); a2_5 = v_f32_mac_b(p2_5, vw, a2_5);
            }

            float64_pair_t ap;
            ap.v1 = a1_0; ap.v2 = a2_0; const bfloat128 m0 = v_convert_f32_to_bf16_all_b(ap);
            ap.v1 = a1_1; ap.v2 = a2_1; const bfloat128 m1 = v_convert_f32_to_bf16_all_b(ap);
            ap.v1 = a1_2; ap.v2 = a2_2; const bfloat128 m2 = v_convert_f32_to_bf16_all_b(ap);
            ap.v1 = a1_3; ap.v2 = a2_3; const bfloat128 m3 = v_convert_f32_to_bf16_all_b(ap);
            ap.v1 = a1_4; ap.v2 = a2_4; const bfloat128 m4 = v_convert_f32_to_bf16_all_b(ap);
            ap.v1 = a1_5; ap.v2 = a2_5; const bfloat128 m5 = v_convert_f32_to_bf16_all_b(ap);

            float64 sq = 0.0f;
            float64_pair_t mf;
            mf = v_convert_bf16_to_f32_all_b(m0); sq = v_f32_mac_b(mf.v2, mf.v2, v_f32_mac_b(mf.v1, mf.v1, sq));
            mf = v_convert_bf16_to_f32_all_b(m1); sq = v_f32_mac_b(mf.v2, mf.v2, v_f32_mac_b(mf.v1, mf.v1, sq));
            mf = v_convert_bf16_to_f32_all_b(m2); sq = v_f32_mac_b(mf.v2, mf.v2, v_f32_mac_b(mf.v1, mf.v1, sq));
            mf = v_convert_bf16_to_f32_all_b(m3); sq = v_f32_mac_b(mf.v2, mf.v2, v_f32_mac_b(mf.v1, mf.v1, sq));
            mf = v_convert_bf16_to_f32_all_b(m4); sq = v_f32_mac_b(mf.v2, mf.v2, v_f32_mac_b(mf.v1, mf.v1, sq));
            mf = v_convert_bf16_to_f32_all_b(m5); sq = v_f32_mac_b(mf.v2, mf.v2, v_f32_mac_b(mf.v1, mf.v1, sq));

            const float64 inv_rms = m5_rsqrt64(m5_r_sum64(sq) * inv_d + eps);

            #define M5_CB_STORE(B_IDX, M_BF) do { \
                const int d_ = (B_IDX) << 7; \
                const float64_pair_t mf_ = v_convert_bf16_to_f32_all_b((M_BF)); \
                int5 wc_ = {d_, 0, 0, 0, 0}; \
                const float64_pair_t wf_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc_, norm_w, SW_L0CS)); \
                float64_pair_t op_; \
                op_.v1 = (mf_.v1 * inv_rms) * wf_.v1; \
                op_.v2 = (mf_.v2 * inv_rms) * wf_.v2; \
                int5 oc_ = {d_, t, 0, 0, 0}; \
                v_bf16_st_tnsr(oc_, out, v_convert_f32_to_bf16_all_b(op_)); \
            } while (0)
            M5_CB_STORE(0, m0);
            M5_CB_STORE(1, m1);
            M5_CB_STORE(2, m2);
            M5_CB_STORE(3, m3);
            M5_CB_STORE(4, m4);
            M5_CB_STORE(5, m5);
            #undef M5_CB_STORE
        } else {
            float64 sq = 0.0f;
            for (int b = 0; b < NB; ++b) {
                const int d = b << 7;
                float64 a1 = 0.0f, a2 = 0.0f;
                for (int j = 0; j < J; ++j) {
                    int5 rc = {j, t, 0, 0, 0};
                    const float64 vw = (float64)s_f32_ld_g((__global__ float*)gen_addr(rc, rw));
                    float64 p1 = 0.0f, p2 = 0.0f;
                    for (int ks = 0; ks < KS; ++ks) {
                        int5 yc = {d, j * KS + ks, t, 0, 0};
                        const float64_pair_t yf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, ys, SW_L0CS));
                        p1 += yf.v1; p2 += yf.v2;
                    }
                    a1 = v_f32_mac_b(p1, vw, a1);
                    a2 = v_f32_mac_b(p2, vw, a2);
                }
                float64_pair_t ap;
                ap.v1 = a1; ap.v2 = a2;
                const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(ap));
                sq = v_f32_mac_b(mf.v2, mf.v2, v_f32_mac_b(mf.v1, mf.v1, sq));
            }
            const float64 inv_rms = m5_rsqrt64(m5_r_sum64(sq) * inv_d + eps);
            for (int b = 0; b < NB; ++b) {
                const int d = b << 7;
                float64 a1 = 0.0f, a2 = 0.0f;
                for (int j = 0; j < J; ++j) {
                    int5 rc = {j, t, 0, 0, 0};
                    const float64 vw = (float64)s_f32_ld_g((__global__ float*)gen_addr(rc, rw));
                    float64 p1 = 0.0f, p2 = 0.0f;
                    for (int ks = 0; ks < KS; ++ks) {
                        int5 yc = {d, j * KS + ks, t, 0, 0};
                        const float64_pair_t yf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, ys, SW_L0CS));
                        p1 += yf.v1; p2 += yf.v2;
                    }
                    a1 = v_f32_mac_b(p1, vw, a1);
                    a2 = v_f32_mac_b(p2, vw, a2);
                }
                float64_pair_t ap;
                ap.v1 = a1; ap.v2 = a2;
                const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(ap));
                int5 wc = {d, 0, 0, 0, 0};
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w, SW_L0CS));
                float64_pair_t op;
                op.v1 = (mf.v1 * inv_rms) * wf.v1;
                op.v2 = (mf.v2 * inv_rms) * wf.v2;
                int5 oc = {d, t, 0, 0, 0};
                v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(op));
            }
        }
    }
}
