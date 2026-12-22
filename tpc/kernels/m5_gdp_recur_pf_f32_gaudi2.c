// SPDX-License-Identifier: Apache-2.0
// Mistral 5 GDP Prefill multi-row F32 recurrence (Householder-3, state resident in VRFs, ZERO scalar DRAM loads!).
// Each workitem owns 4 consecutive rows of S[128, 64, H_loc] across ALL T tokens.
// Table-free, 0 st_g, 0 s_*_ld_g inside t loop, LITERAL ZERO VLM spill (st_l_v=0, ld_l_v=0).
// Tensors (dim 0 fastest):
//   ssm_in   f32 [128, 64, H_loc]
//   prep_qk  f32 [512, T, H_loc]
//   prep_vdb f32 [256, T, H_loc]
//   ssm_out  f32 [128, 64, H_loc]
//   y_t      f32 [T_pad64, 64, H_loc]   (T_pad64 multiple of 64)
// Index space: [16 * H_loc] (1D split_dim=0, tpcs=24 -> 384 TP1, 96 TP4). Params: none.
#include "m5_math_gaudi2.h"

static inline float64 m5_bcast_dg_grp(float64 v, int dg, int grp) {
    if (dg == 0)      v = v_f32_mov_dual_group_all_b(v, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    else if (dg == 1) v = v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    else if (dg == 2) v = v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
    else              v = v_f32_mov_dual_group_all_b(v, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
    const int all_dg = SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    if (grp) return v_f32_mov_group_b(v, 0xffffffff, SW_GROUP0_EN | all_dg, v);
    return v_f32_mov_group_b(v, 0xffffffff, SW_GROUP1_EN | all_dg, v);
}

void main(tensor ssm_in, tensor prep_qk, tensor prep_vdb, tensor ssm_out, tensor y_t)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T = get_dim_size(prep_qk, 1);
    const uint64 lanes = read_lane_id_4b_b();
    const int64 ilanes = (int64)lanes;
    const uint64 l8 = lanes & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 C4 = *((uchar256*)&c4u);
    const uchar256 C2 = *((uchar256*)&c2u);
    const uchar256 C1 = *((uchar256*)&c1u);

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int h = wi >> 4;
        const int rg = wi & 15;
        const int r0 = rg << 2;
        const int dg = rg >> 2;
        const int grp = (rg >> 1) & 1;
        const int hf = rg & 1;
        const unsigned char vm0 = (unsigned char)(0x80u | (unsigned int)((hf << 2) + 0));
        const unsigned char vm1 = (unsigned char)(0x80u | (unsigned int)((hf << 2) + 1));
        const unsigned char vm2 = (unsigned char)(0x80u | (unsigned int)((hf << 2) + 2));
        const unsigned char vm3 = (unsigned char)(0x80u | (unsigned int)((hf << 2) + 3));

        int5 sc0 = {0,  r0 + 0, h, 0, 0}, sc1 = {0,  r0 + 1, h, 0, 0};
        int5 sc2 = {0,  r0 + 2, h, 0, 0}, sc3 = {0,  r0 + 3, h, 0, 0};
        int5 hc0 = {64, r0 + 0, h, 0, 0}, hc1 = {64, r0 + 1, h, 0, 0};
        int5 hc2 = {64, r0 + 2, h, 0, 0}, hc3 = {64, r0 + 3, h, 0, 0};

        float64 sl0 = v_f32_ld_tnsr_b(sc0, ssm_in, SW_L0CS);
        float64 sl1 = v_f32_ld_tnsr_b(sc1, ssm_in, SW_L0CS);
        float64 sl2 = v_f32_ld_tnsr_b(sc2, ssm_in, SW_L0CS);
        float64 sl3 = v_f32_ld_tnsr_b(sc3, ssm_in, SW_L0CS);
        float64 sh0 = v_f32_ld_tnsr_b(hc0, ssm_in, SW_L0CS);
        float64 sh1 = v_f32_ld_tnsr_b(hc1, ssm_in, SW_L0CS);
        float64 sh2 = v_f32_ld_tnsr_b(hc2, ssm_in, SW_L0CS);
        float64 sh3 = v_f32_ld_tnsr_b(hc3, ssm_in, SW_L0CS);

        float64 ya0 = 0.0f, ya1 = 0.0f, ya2 = 0.0f, ya3 = 0.0f;

        #pragma loop_unroll(1)
        for (int t = 0; t < T; ++t) {
            int5 dc = {192, t, h, 0, 0};
            const float64 dbv = v_f32_ld_tnsr_b(dc, prep_vdb, SW_L0CS);
            {
                const float64 dec = v_f32_shuffle_b(dbv, (uchar256)(unsigned char)0x80u, 0, dbv);
                sl0 *= dec; sl1 *= dec; sl2 *= dec; sl3 *= dec;
                sh0 *= dec; sh1 *= dec; sh2 *= dec; sh3 *= dec;
            }

            #define M5_HH_STEP(K_OFF, V_OFF, BMASK) do { \
                int5 kc0_ = {(K_OFF),      t, h, 0, 0}; \
                int5 kc1_ = {(K_OFF) + 64, t, h, 0, 0}; \
                const float64 kl_ = v_f32_ld_tnsr_b(kc0_, prep_qk, SW_L0CS); \
                const float64 kh_ = v_f32_ld_tnsr_b(kc1_, prep_qk, SW_L0CS); \
                float64 p0_ = v_f32_mac_b(sh0, kh_, sl0 * kl_); \
                float64 p1_ = v_f32_mac_b(sh1, kh_, sl1 * kl_); \
                float64 p2_ = v_f32_mac_b(sh2, kh_, sl2 * kl_); \
                float64 p3_ = v_f32_mac_b(sh3, kh_, sl3 * kl_); \
                M5_SUM64_X4(p0_, p1_, p2_, p3_, C4, C2, C1); \
                int5 vc_ = {(V_OFF), t, h, 0, 0}; \
                const float64 vv_ = m5_bcast_dg_grp(v_f32_ld_tnsr_b(vc_, prep_vdb, SW_L0CS), dg, grp); \
                const float64 beta_ = v_f32_shuffle_b(dbv, (uchar256)(unsigned char)(BMASK), 0, dbv); \
                const float64 d0_ = (v_f32_shuffle_b(vv_, (uchar256)vm0, 0, vv_) - p0_) * beta_; \
                const float64 d1_ = (v_f32_shuffle_b(vv_, (uchar256)vm1, 0, vv_) - p1_) * beta_; \
                const float64 d2_ = (v_f32_shuffle_b(vv_, (uchar256)vm2, 0, vv_) - p2_) * beta_; \
                const float64 d3_ = (v_f32_shuffle_b(vv_, (uchar256)vm3, 0, vv_) - p3_) * beta_; \
                sl0 = v_f32_mac_b(kl_, d0_, sl0); sh0 = v_f32_mac_b(kh_, d0_, sh0); \
                sl1 = v_f32_mac_b(kl_, d1_, sl1); sh1 = v_f32_mac_b(kh_, d1_, sh1); \
                sl2 = v_f32_mac_b(kl_, d2_, sl2); sh2 = v_f32_mac_b(kh_, d2_, sh2); \
                sl3 = v_f32_mac_b(kl_, d3_, sl3); sh3 = v_f32_mac_b(kh_, d3_, sh3); \
            } while (0)

            M5_HH_STEP(128, 0,   0x81u);
            M5_HH_STEP(256, 64,  0x82u);
            M5_HH_STEP(384, 128, 0x83u);
            #undef M5_HH_STEP

            {
                int5 qc0 = {0,  t, h, 0, 0};
                int5 qc1 = {64, t, h, 0, 0};
                const float64 ql = v_f32_ld_tnsr_b(qc0, prep_qk, SW_L0CS);
                const float64 qh = v_f32_ld_tnsr_b(qc1, prep_qk, SW_L0CS);
                float64 yr0 = v_f32_mac_b(sh0, qh, sl0 * ql);
                float64 yr1 = v_f32_mac_b(sh1, qh, sl1 * ql);
                float64 yr2 = v_f32_mac_b(sh2, qh, sl2 * ql);
                float64 yr3 = v_f32_mac_b(sh3, qh, sl3 * ql);
                M5_SUM64_X4(yr0, yr1, yr2, yr3, C4, C2, C1);
                const int tm = t & 63;
                ya0 = v_f32_sel_eq_i32_b(ilanes, tm, yr0, ya0);
                ya1 = v_f32_sel_eq_i32_b(ilanes, tm, yr1, ya1);
                ya2 = v_f32_sel_eq_i32_b(ilanes, tm, yr2, ya2);
                ya3 = v_f32_sel_eq_i32_b(ilanes, tm, yr3, ya3);
                if (tm == 63 || t + 1 == T) {
                    const int tb = t & ~63;
                    int5 yc0 = {tb, r0 + 0, h, 0, 0}, yc1 = {tb, r0 + 1, h, 0, 0};
                    int5 yc2 = {tb, r0 + 2, h, 0, 0}, yc3 = {tb, r0 + 3, h, 0, 0};
                    v_f32_st_tnsr(yc0, y_t, ya0);
                    v_f32_st_tnsr(yc1, y_t, ya1);
                    v_f32_st_tnsr(yc2, y_t, ya2);
                    v_f32_st_tnsr(yc3, y_t, ya3);
                    ya0 = 0.0f; ya1 = 0.0f; ya2 = 0.0f; ya3 = 0.0f;
                }
            }
        }

        v_f32_st_tnsr(sc0, ssm_out, sl0); v_f32_st_tnsr(hc0, ssm_out, sh0);
        v_f32_st_tnsr(sc1, ssm_out, sl1); v_f32_st_tnsr(hc1, ssm_out, sh1);
        v_f32_st_tnsr(sc2, ssm_out, sl2); v_f32_st_tnsr(hc2, ssm_out, sh2);
        v_f32_st_tnsr(sc3, ssm_out, sl3); v_f32_st_tnsr(hc3, ssm_out, sh3);
    }
}
