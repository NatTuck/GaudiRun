// SPDX-License-Identifier: Apache-2.0
// Mistral 5 GDP Prefill vectorized output transpose: y_t f32 [T_pad64, 64, H_loc] -> y_out f32 [64, H_loc, T].
// ZERO scalar DRAM loads, coalesced 256B loads & stores, literal ZERO VLM spill (st_l_v=0, ld_l_v=0).
// Index space: [((T + 3) / 4) * H_loc] (1D split_dim=0, tpcs=24). Params: none.
#include "m5_math_gaudi2.h"

static inline float64 m5_yt_bcast_dg_grp(float64 v, int dg, int grp) {
    if (dg == 0)      v = v_f32_mov_dual_group_all_b(v, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    else if (dg == 1) v = v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    else if (dg == 2) v = v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
    else              v = v_f32_mov_dual_group_all_b(v, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
    const int all_dg = SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    if (grp) return v_f32_mov_group_b(v, 0xffffffff, SW_GROUP0_EN | all_dg, v);
    return v_f32_mov_group_b(v, 0xffffffff, SW_GROUP1_EN | all_dg, v);
}

void main(tensor y_t, tensor y_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T = get_dim_size(y_out, 2);
    const int n_tq = (T + 3) >> 2;
    const int64 ilanes = (int64)read_lane_id_4b_b();

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int h = wi / n_tq;
        const int tq = wi - h * n_tq;
        const int t0 = tq << 2;
        const int t0_64 = t0 & ~63;
        const int sub4 = (t0 & 63) >> 2;
        const int dg = sub4 >> 2;
        const int grp = (sub4 >> 1) & 1;
        const int hf = sub4 & 1;
        const unsigned char m0 = (unsigned char)(0x80u | (unsigned int)((hf << 2) + 0));
        const unsigned char m1 = (unsigned char)(0x80u | (unsigned int)((hf << 2) + 1));
        const unsigned char m2 = (unsigned char)(0x80u | (unsigned int)((hf << 2) + 2));
        const unsigned char m3 = (unsigned char)(0x80u | (unsigned int)((hf << 2) + 3));

        float64 o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma loop_unroll(1)
        for (int r = 0; r < 64; ++r) {
            int5 sc = {t0_64, r, h, 0, 0};
            const float64 vv = m5_yt_bcast_dg_grp(v_f32_ld_tnsr_b(sc, y_t, SW_L0CS), dg, grp);
            o0 = v_f32_sel_eq_i32_b(ilanes, r, v_f32_shuffle_b(vv, (uchar256)m0, 0, vv), o0);
            o1 = v_f32_sel_eq_i32_b(ilanes, r, v_f32_shuffle_b(vv, (uchar256)m1, 0, vv), o1);
            o2 = v_f32_sel_eq_i32_b(ilanes, r, v_f32_shuffle_b(vv, (uchar256)m2, 0, vv), o2);
            o3 = v_f32_sel_eq_i32_b(ilanes, r, v_f32_shuffle_b(vv, (uchar256)m3, 0, vv), o3);
        }
        if (t0 + 0 < T) { int5 oc = {0, h, t0 + 0, 0, 0}; v_f32_st_tnsr(oc, y_out, o0); }
        if (t0 + 1 < T) { int5 oc = {0, h, t0 + 1, 0, 0}; v_f32_st_tnsr(oc, y_out, o1); }
        if (t0 + 2 < T) { int5 oc = {0, h, t0 + 2, 0, 0}; v_f32_st_tnsr(oc, y_out, o2); }
        if (t0 + 3 < T) { int5 oc = {0, h, t0 + 3, 0, 0}; v_f32_st_tnsr(oc, y_out, o3); }
    }
}
