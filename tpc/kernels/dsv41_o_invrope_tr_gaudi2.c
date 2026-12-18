// DSV4.1f Fused Inverse RoPE (last 128 dims of each 512-dim head) + 3D Transpose [4096, 8, T] -> [4096, M_mme, 8]!
// Reads PV output O [512, 64, T] straight from 48 MiB SRAM, applies exact Inverse RoPE to [384..511] of each head,
// and writes transposed o_grp [4096, M_mme, 8] directly for Direct BF16 MME wo_a!
// Eliminates BOTH standalone InvRoPE AND standalone woa_transpose AND HBM round-trip of sc_.o!
//
// Tensors (TPC dim 0 fastest):
//   o_src   bf16 [512, 64, T]         (SRAM PV output!)
//   cos_tab f32  [64, max_pos]
//   sin_tab f32  [64, max_pos]
//   pos_buf i32  [T]                  (per-token pos)
//   o_grp   bf16 [4096, M_mme, 8]     (transposed output ready for 8x wo_a MME!)
// Index space: [64 * T] (one head per work item -> 384 at C1/C8, 3072 at C64 -> 100% 24-TPC utilization!).
#include "g2m_math_gaudi2.h"

void main(tensor o_src, tensor cos_tab, tensor sin_tab, tensor pos_buf, tensor o_grp)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(o_src, 1);

    int prev_t = -1;
    float64 c = 0.0f, s = 0.0f;
    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = (H == 64) ? (pp >> 6) : (pp >> 4);
        const int h = (H == 64) ? (pp & 63) : (pp & 15);
        const int grp = h >> 3;        // 0..7 or 0..1 (8 heads per group!)
        const int h_in = h & 7;        // 0..7
        const int d_off = h_in << 9;   // h_in * 512 inside 4096

        if (t != prev_t) {
            int5 pc = {t, 0, 0, 0, 0};
            const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            G2M_LOAD_ROPE_CS(cos_tab, sin_tab, pos, c, s);
            prev_t = t;
        }

        int5 ic = {0, h, t, 0, 0};
        const bfloat128 v0 = v_bf16_ld_tnsr_b(ic, o_src, SW_L0CS); ic[0] = 128;
        const bfloat128 v1 = v_bf16_ld_tnsr_b(ic, o_src, SW_L0CS); ic[0] = 256;
        const bfloat128 v2 = v_bf16_ld_tnsr_b(ic, o_src, SW_L0CS); ic[0] = 384;
        const float64_pair_t v3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, o_src, SW_L0CS));

        float64_pair_t rot;
        rot.v1 = v_f32_mac_b(v3.v2, s, v3.v1 * c);
        rot.v2 = v_f32_mac_b(-v3.v1, s, v3.v2 * c);

        int5 oc = {d_off, t, grp, 0, 0};
        v_bf16_st_tnsr(oc, o_grp, v0); oc[0] = d_off + 128;
        v_bf16_st_tnsr(oc, o_grp, v1); oc[0] = d_off + 256;
        v_bf16_st_tnsr(oc, o_grp, v2); oc[0] = d_off + 384;
        v_bf16_st_tnsr(oc, o_grp, v_convert_f32_to_bf16_all_b(rot));
    }
}
