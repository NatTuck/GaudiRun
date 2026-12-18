// DSV4.1f Fused Indexer Q (idx.wq_b) Per-Channel + Per-Token Rescale (optional Hi+Lo) + Complex RoPE-64 (in-place, 0 spills!).
// Zero extra kernel launches after idx.wq_b FP8_143 MME: rescales iq[128, 32, hm*T] by (c_scale * x_scale) in F32
// and applies RoPE-64 on the last 64 dims [64..127] (cos_tab[0..31]=1, sin_tab[0..31]=0 leaves [0..63] unrotated).
//
// Tensors (TPC dim 0 fastest):
//   iq      bf16 [128, 32, T_or_2T]
//   c_scale f32  [128, 32]           (pre-interleaved [even 64, odd 64] per head from dsv41_mxfp8_deq_f8_pc)
//   x_scale f32  [64, T_real]        (lane 0 = dynamic scale of qr from q_norm / bf16_to_f8_hilo)
//   cos_tab f32  [64, max_pos]
//   sin_tab f32  [64, max_pos]
//   pos_buf i32  [1 or T_real]
// Index space: [32 * T_real]. Params: inv (0=forward), pos_stride, pos_offset, use_hilo (0 or 1).
#include "g2m_math_gaudi2.h"

void main(tensor iq, tensor c_scale, tensor x_scale, tensor cos_tab, tensor sin_tab, tensor pos_buf,
          int inv, int pos_stride, int pos_offset, int use_hilo)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(iq, 1);
    const int T_dim = get_dim_size(iq, 2);
    const int T_real = use_hilo ? (T_dim >> 1) : T_dim;

    const int multi_pos = (get_dim_size(pos_buf, 0) > 1);
    int5 pc = {0, 0, 0, 0, 0};
    const int base_pos = multi_pos ? 0 : (s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf)) + pos_offset);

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

        int5 sxc = {0, t, 0, 0, 0};
        const float64 sx = (float64)s_f32_ld_g((__global__ float*)gen_addr(sxc, x_scale));

        int5 qc = {0, h, t, 0, 0};
        float64_pair_t fq = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(qc, iq, SW_L0CS));
        if (use_hilo) {
            int5 qlc = {0, h, T_real + t, 0, 0};
            const float64_pair_t ql = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(qlc, iq, SW_L0CS));
            fq.v1 = v_f32_mac_b(ql.v1, 0.0625f, fq.v1);
            fq.v2 = v_f32_mac_b(ql.v2, 0.0625f, fq.v2);
        }
        int5 cc0 = {0, h, 0, 0, 0};
        int5 cc1 = {64, h, 0, 0, 0};
        const float64 fc0 = v_f32_ld_tnsr_b(cc0, c_scale, SW_L0CS);
        const float64 fc1 = v_f32_ld_tnsr_b(cc1, c_scale, SW_L0CS);
        const float64 p1 = fq.v1 * (fc0 * sx);
        const float64 p2 = fq.v2 * (fc1 * sx);

        float64 c, s;
        G2M_LOAD_ROPE_CS_FL(cos_tab, sin_tab, pos, SW_L0CS, c, s);

        float64_pair_t yr;
        if (inv) {
            yr.v1 = v_f32_mac_b(p2, s, p1 * c);
            yr.v2 = v_f32_mac_b(-p1, s, p2 * c);
        } else {
            yr.v1 = v_f32_mac_b(-p2, s, p1 * c);
            yr.v2 = v_f32_mac_b(p1, s, p2 * c);
        }
        v_bf16_st_tnsr(qc, iq, v_convert_f32_to_bf16_all_b(yr));
    }
}
