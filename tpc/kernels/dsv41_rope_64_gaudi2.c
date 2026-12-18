// DSV4.1f Zero-Shuffle Complex RoPE on the last 64 dims of every head (forward or inverse, in-place).
// Exploits Gaudi2 v_convert_bf16_to_f32_all_b splitting even/odd lanes:
//   - Load 128 bf16 at [D - 128, h, t]: lanes 0..31 of v1/v2 are untouched nope dims;
//     lanes 32..63 of v1 are real parts (even dims), lanes 32..63 of v2 are imag parts (odd dims)!
//   - cos_tab[0..31] = 1.0f, cos_tab[32..63] = cos(theta[0..31])
//   - sin_tab[0..31] = 0.0f, sin_tab[32..63] = sin(theta[0..31])
//
// Tensors (TPC dim 0 fastest):
//   x       bf16 [D, H, T]      (D >= 128: D=512 H=64 for q/o; D=512 H=1 for kv/latent; D=128 H=32 for iq; D=128 H=1 for ik)
//   cos_tab f32  [64, max_pos]
//   sin_tab f32  [64, max_pos]
//   pos_buf i32  [1]            (start_pos read dynamically from HBM!)
// Index space: [H * T]. Params: inv (0=forward, 1=inverse), pos_stride (1 normally, or ratio=2 for compressed latents), pos_offset.
#include "g2m_math_gaudi2.h"

void main(tensor x, tensor cos_tab, tensor sin_tab, tensor pos_buf, int inv, int pos_stride, int pos_offset)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(x, 0);
    const int H = get_dim_size(x, 1);
    const int d_off = D - 128;

    const int multi_pos = (get_dim_size(pos_buf, 0) > 1);
    int5 pc = {0, 0, 0, 0, 0};
    const int base_pos = multi_pos ? 0 : (s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf)) + pos_offset);

    int have_pos = 0;
    int prev_pos = 0;
    float64 c = 0.0f, s = 0.0f;
    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp / H;
        const int h = pp - t * H;
        int pos;
        if (multi_pos) {
            int5 ptc = {t, 0, 0, 0, 0};
            pos = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf)) + pos_offset;
            if (pos < 0) continue;
        } else {
            pos = base_pos + t * pos_stride;
        }

        if (!have_pos || pos != prev_pos) {
            G2M_LOAD_ROPE_CS(cos_tab, sin_tab, pos, c, s);
            have_pos = 1;
            prev_pos = pos;
        }

        int5 xc = {d_off, h, t, 0, 0};
        const float64_pair_t p = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x));
        float64_pair_t yr;
        if (inv) {
            yr.v1 = v_f32_mac_b(p.v2, s, p.v1 * c);
            yr.v2 = v_f32_mac_b(-p.v1, s, p.v2 * c);
        } else {
            yr.v1 = v_f32_mac_b(-p.v2, s, p.v1 * c);
            yr.v2 = v_f32_mac_b(p.v1, s, p.v2 * c);
        }
        v_bf16_st_tnsr(xc, x, v_convert_f32_to_bf16_all_b(yr));
    }
}
