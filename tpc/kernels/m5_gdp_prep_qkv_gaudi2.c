// SPDX-License-Identifier: Apache-2.0
// Mistral 5 GDP prefill Q/K L2-norm + V/decay/beta pre-pack (table-free, 0 st_g, literal 0/0 VLM spill).
// Layouts chosen for zero-miss vectorized loads in m5_gdp_recur_pf_f32_gaudi2.c (t contiguous per h).
// Tensors (dim 0 fastest):
//   qkv      bf16 [H_loc*704, T]
//   db       bf16 [128, T]           (padded stride 128 on all TP ranks)
//   a_log    f32  [H_loc]
//   dt_bias  f32  [H_loc]
//   prep_qk  f32  [512, T, H_loc]    (0..127=q_n, 128..255=k0_n, 256..383=k1_n, 384..511=k2_n)
//   prep_vdb f32  [256, T, H_loc]    (0..63=v0, 64..127=v1, 128..191=v2, 192..255={dec,b0,b1,b2} per 8-lane group)
// Index space: [H_loc * T] (1D split_dim=0, tpcs=24). Params: none.
#include "m5_math_gaudi2.h"

void main(tensor qkv, tensor db, tensor a_log, tensor dt_bias, tensor prep_qk, tensor prep_vdb)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const float q_scale = 0.08838834764831845f;  // 1 / sqrt(128)
    const int64 l8 = (int64)(read_lane_id_4b_b() & 7u);
    const int H_loc = get_dim_size(a_log, 0);
    const int T = get_dim_size(qkv, 1);
    const int q_dim = H_loc << 7;
    const int v_off = H_loc * 512;

    // Pass 1: decay/beta + linear V pack (separate loop so g2m_eo_to_nat masks never collide with L2-norm masks).
    #pragma loop_unroll(1)
    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int h = wi / T;
        const int t = wi - h * T;

        int5 pc = {h, 0, 0, 0, 0};
        const float neg_a = -m5_s_exp(s_f32_ld_g((__global__ float*)gen_addr(pc, a_log)));
        const float dtb = s_f32_ld_g((__global__ float*)gen_addr(pc, dt_bias));

        int5 dc = {h, t, 0, 0, 0};
        const float d_raw = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(dc, db));
        const float dec = m5_s_exp(neg_a * m5_s_softplus(d_raw + dtb));
        dc[0] = H_loc + h * 3 + 0; const float b0 = m5_s_sigmoid((float)s_bf16_ld_g((__global__ bf16*)gen_addr(dc, db)));
        dc[0] = H_loc + h * 3 + 1; const float b1 = m5_s_sigmoid((float)s_bf16_ld_g((__global__ bf16*)gen_addr(dc, db)));
        dc[0] = H_loc + h * 3 + 2; const float b2 = m5_s_sigmoid((float)s_bf16_ld_g((__global__ bf16*)gen_addr(dc, db)));

        float64 dv = (float64)dec;
        dv = v_f32_sel_eq_i32_b(l8, 1, (float64)b0, dv);
        dv = v_f32_sel_eq_i32_b(l8, 2, (float64)b1, dv);
        dv = v_f32_sel_eq_i32_b(l8, 3, (float64)b2, dv);
        int5 od = {192, t, h, 0, 0};
        v_f32_st_tnsr(od, prep_vdb, dv);

        int5 vc0 = {v_off + h * 192, t, 0, 0, 0};
        const float64_pair_t v01 = m5_bf16_to_f32_linear(v_bf16_ld_tnsr_b(vc0, qkv, SW_L0CS));
        int5 ov0 = {0, t, h, 0, 0};
        int5 ov1 = {64, t, h, 0, 0};
        v_f32_st_tnsr(ov0, prep_vdb, v01.v1);
        v_f32_st_tnsr(ov1, prep_vdb, v01.v2);

        int5 vc1 = {v_off + h * 192 + 64, t, 0, 0, 0};
        const float64_pair_t v12 = m5_bf16_to_f32_linear(v_bf16_ld_tnsr_b(vc1, qkv, SW_L0CS));
        int5 ov2 = {128, t, h, 0, 0};
        v_f32_st_tnsr(ov2, prep_vdb, v12.v2);
    }

    // Pass 2: Q/K L2-norm (native even/odd k-order, 0 shuffle masks -> literal 0/0 VLM spill).
    #pragma loop_unroll(1)
    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int h = wi / T;
        const int t = wi - h * T;
        #pragma loop_unroll(1)
        for (int ki = 0; ki < 4; ++ki) {
            const int src_c = (ki == 0) ? (h * 128) : (q_dim + h * 384 + (ki - 1) * 128);
            const float ex = (ki == 0) ? q_scale : 1.0f;
            int5 sc = {src_c, t, 0, 0, 0};
            float64_pair_t v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, qkv, SW_L0CS));
            const float64 sq = m5_r_sum64(v_f32_mac_b(v.v2, v.v2, v.v1 * v.v1));
            const float64 scale = m5_rsqrt64(sq + 1.0e-6f) * ex;
            int5 oc0 = {ki << 7, t, h, 0, 0};
            int5 oc1 = {(ki << 7) + 64, t, h, 0, 0};
            v_f32_st_tnsr(oc0, prep_qk, v.v1 * scale);
            v_f32_st_tnsr(oc1, prep_qk, v.v2 * scale);
        }
    }
}
