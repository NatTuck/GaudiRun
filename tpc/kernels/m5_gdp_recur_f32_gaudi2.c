// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Gated DeltaProduct (GDP, Householder-3, vectorized L2 norm & hoisted q/k) single-step F32 recurrence.
// Literal ZERO VLM spill (st_l_v=0, ld_l_v=0): native even/odd k-order (zero shuffle masks).
// Tensors (dim 0 fastest, TP-dynamic: H_loc = get_dim_size(a_log, 0) = 24 / 12 / 6 for TP=1/2/4):
//   ssm_in   f32  [128, 64, H_loc]
//   qkv      bf16 [H_loc*704, 1]
//   db       bf16 [4*H_loc, 1]
//   a_log    f32  [H_loc]
//   dt_bias  f32  [H_loc]
//   ssm_out  f32  [128, 64, H_loc]
//   y_out    f32  [64, H_loc, 1]
// Index space: [H_loc]. Params: none.
#include "m5_math_gaudi2.h"

static inline float64_pair_t m5_load_l2_norm_128(int5 coord, tensor qkv, float extra_scale) {
    float64_pair_t v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(coord, qkv, SW_L0CS));
    const float64 sq = m5_r_sum64(v_f32_mac_b(v.v2, v.v2, v.v1 * v.v1));
    const float64 sc = m5_rsqrt64(sq + 1.0e-6f) * extra_scale;
    v.v1 = v.v1 * sc;
    v.v2 = v.v2 * sc;
    return v;
}

void main(tensor ssm_in, tensor qkv, tensor db, tensor a_log, tensor dt_bias, tensor ssm_out, tensor y_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const float q_scale = 0.08838834764831845f;  // 1 / sqrt(128)
    const int64 ilanes = (int64)read_lane_id_4b_b();
    const int H_loc = get_dim_size(a_log, 0);
    const int q_dim = H_loc << 7;
    const int v_off = q_dim + H_loc * 384;

    for (int h = start[0]; h < end[0]; ++h) {
        int5 pc = {h, 0, 0, 0, 0};
        const float neg_a = -m5_s_exp(s_f32_ld_g((__global__ float*)gen_addr(pc, a_log)));
        const float dtb = s_f32_ld_g((__global__ float*)gen_addr(pc, dt_bias));

        int5 dc = {h, 0, 0, 0, 0};
        const float d_raw = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(dc, db));
        const float dec = m5_s_exp(neg_a * m5_s_softplus(d_raw + dtb));
        dc[0] = H_loc + h * 3 + 0; const float b0 = m5_s_sigmoid((float)s_bf16_ld_g((__global__ bf16*)gen_addr(dc, db)));
        dc[0] = H_loc + h * 3 + 1; const float b1 = m5_s_sigmoid((float)s_bf16_ld_g((__global__ bf16*)gen_addr(dc, db)));
        dc[0] = H_loc + h * 3 + 2; const float b2 = m5_s_sigmoid((float)s_bf16_ld_g((__global__ bf16*)gen_addr(dc, db)));

        int5 qc  = {h * 128,              0, 0, 0, 0};
        int5 k0c = {q_dim + h * 384,       0, 0, 0, 0};
        int5 k1c = {q_dim + h * 384 + 128, 0, 0, 0, 0};
        int5 k2c = {q_dim + h * 384 + 256, 0, 0, 0, 0};
        const float64_pair_t qn  = m5_load_l2_norm_128(qc,  qkv, q_scale);
        const float64_pair_t k0n = m5_load_l2_norm_128(k0c, qkv, 1.0f);
        const float64_pair_t k1n = m5_load_l2_norm_128(k1c, qkv, 1.0f);
        const float64_pair_t k2n = m5_load_l2_norm_128(k2c, qkv, 1.0f);

        int5 vc0 = {v_off + h * 192 + 0,   0, 0, 0, 0};
        int5 vc1 = {v_off + h * 192 + 64,  0, 0, 0, 0};
        int5 vc2 = {v_off + h * 192 + 128, 0, 0, 0, 0};
        __global__ bf16* vp0 = (__global__ bf16*)gen_addr(vc0, qkv);
        __global__ bf16* vp1 = (__global__ bf16*)gen_addr(vc1, qkv);
        __global__ bf16* vp2 = (__global__ bf16*)gen_addr(vc2, qkv);

        float64 y_vec = 0.0f;

        #pragma loop_unroll(1)
        for (int r = 0; r < 64; ++r) {
            int5 s0 = {0, r, h, 0, 0}, s1 = {64, r, h, 0, 0};
            float64 sl = v_f32_ld_tnsr_b(s0, ssm_in, SW_L0CS) * dec;
            float64 sh = v_f32_ld_tnsr_b(s1, ssm_in, SW_L0CS) * dec;

            {
                const float v0 = (float)s_bf16_ld_g_inc(&vp0);
                const float64 p = m5_r_sum64(v_f32_mac_b(sh, k0n.v2, sl * k0n.v1));
                const float64 d = (v0 - p) * b0;
                sl = v_f32_mac_b(k0n.v1, d, sl);
                sh = v_f32_mac_b(k0n.v2, d, sh);
            }
            {
                const float v1 = (float)s_bf16_ld_g_inc(&vp1);
                const float64 p = m5_r_sum64(v_f32_mac_b(sh, k1n.v2, sl * k1n.v1));
                const float64 d = (v1 - p) * b1;
                sl = v_f32_mac_b(k1n.v1, d, sl);
                sh = v_f32_mac_b(k1n.v2, d, sh);
            }
            {
                const float v2 = (float)s_bf16_ld_g_inc(&vp2);
                const float64 p = m5_r_sum64(v_f32_mac_b(sh, k2n.v2, sl * k2n.v1));
                const float64 d = (v2 - p) * b2;
                sl = v_f32_mac_b(k2n.v1, d, sl);
                sh = v_f32_mac_b(k2n.v2, d, sh);
            }
            {
                const float64 yr = m5_r_sum64(v_f32_mac_b(sh, qn.v2, sl * qn.v1));
                y_vec = v_f32_sel_eq_i32_b(ilanes, r, yr, y_vec);
            }

            v_f32_st_tnsr(s0, ssm_out, sl);
            v_f32_st_tnsr(s1, ssm_out, sh);
        }

        int5 yc = {0, h, 0, 0, 0};
        v_f32_st_tnsr(yc, y_out, y_vec);
    }
}
