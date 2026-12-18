// DSV4.1f P7-3d Fused Split-PV Sum (O_cmp + O_win) + Inverse RoPE + 3D Transpose [4096, M_mme, 8]!
// Reads both SRAM PV outputs o_cmp & o_win [512, 64, W], accumulates in F32, applies exact Inverse RoPE on [384..511],
// and writes transposed o_grp [4096, M_mme, 8] directly for Direct MME wo_a! (0 spills, 0 table ops!)
//
// Tensors (TPC dim 0 fastest):
//   o_cmp   bf16 [512, 64, W]
//   o_win   bf16 [512, 64, W]
//   cos_tab f32  [64, max_pos]
//   sin_tab f32  [64, max_pos]
//   pos_buf i32  [W]
//   o_grp   bf16 [4096, M_mme, 8]
// Index space: [64 * W].
#include "g2m_math_gaudi2.h"

void main(tensor o_cmp, tensor o_win, tensor cos_tab, tensor sin_tab, tensor pos_buf, tensor o_grp)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    const int H = get_dim_size(o_cmp, 1);

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = (H == 64) ? (pp >> 6) : (pp >> 4);
        const int h = (H == 64) ? (pp & 63) : (pp & 15);
        const int grp = h >> 3;
        const int h_in = h & 7;
        const int d_off = h_in << 9;

        int5 pc = {t, 0, 0, 0, 0};
        const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));

        int5 ic = {0, h, t, 0, 0};
        const float64_pair_t c0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, o_cmp, SW_L0CS));
        const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, o_win, SW_L0CS));
        ic[0] = 128;
        const float64_pair_t c1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, o_cmp, SW_L0CS));
        const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, o_win, SW_L0CS));
        ic[0] = 256;
        const float64_pair_t c2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, o_cmp, SW_L0CS));
        const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, o_win, SW_L0CS));
        ic[0] = 384;
        const float64_pair_t c3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, o_cmp, SW_L0CS));
        const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, o_win, SW_L0CS));

        const float64_pair_t s0 = {c0.v1 + w0.v1, c0.v2 + w0.v2};
        const float64_pair_t s1 = {c1.v1 + w1.v1, c1.v2 + w1.v2};
        const float64_pair_t s2 = {c2.v1 + w2.v1, c2.v2 + w2.v2};
        const float64_pair_t s3 = {c3.v1 + w3.v1, c3.v2 + w3.v2};

        float64 c, s;
        G2M_LOAD_ROPE_CS(cos_tab, sin_tab, pos, c, s);
        float64_pair_t rot;
        rot.v1 = v_f32_mac_b(s3.v2, s, s3.v1 * c);
        rot.v2 = v_f32_mac_b(-s3.v1, s, s3.v2 * c);

        int5 oc = {d_off, t, grp, 0, 0};
        v_bf16_st_tnsr(oc, o_grp, v_convert_f32_to_bf16_all_b(s0)); oc[0] = d_off + 128;
        v_bf16_st_tnsr(oc, o_grp, v_convert_f32_to_bf16_all_b(s1)); oc[0] = d_off + 256;
        v_bf16_st_tnsr(oc, o_grp, v_convert_f32_to_bf16_all_b(s2)); oc[0] = d_off + 384;
        v_bf16_st_tnsr(oc, o_grp, v_convert_f32_to_bf16_all_b(rot));
    }
}
