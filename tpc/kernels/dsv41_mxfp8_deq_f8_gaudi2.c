// Startup 24-TPC MXFP8 (256-col interleaved E4M3FN exp<=14 + OCP E8M0) -> natural [N_tile, K] FP8_143 (bias_b = 7 + bias_shift).
// Undoes 256-col interleave and pre-multiplies by E8M0 * 2^bias_shift (e.g. bias_shift=4 for bias_b=11 -> x16) so MME runs 2x faster FP8_143!
//
// Tensors (TPC dim 0 fastest):
//   w    u8   [N_total, K, G]      (exp<=14 normalized E4M3FN, 256-col interleaved)
//   bs   u8   [N_total, K/32, G]   (OCP E8M0, 256-col interleaved)
//   out  u8   [N_tile, K]          (natural column order [0..N_tile-1] IEEE FP8_143)
// Index space: [(N_tile / 256) * k_splits] split across 24 TPCs.
// Params: n_off (col offset in w, mult of 256), g_idx (0..G-1), k_splits (>= 1), bias_shift (4 for bias_b=11).
#include "g2m_math_gaudi2.h"

void main(tensor w, tensor bs, tensor out, int n_off, int g_idx, int k_splits, int bias_shift)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int KB = get_dim_size(bs, 1);
    const int KS = (k_splits > 1) ? k_splits : 1;
    const unsigned short bshift = (unsigned short)bias_shift;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int n_blk = pp / KS;
        const int ks = pp - n_blk * KS;
        const int kb_beg = (KB * ks) / KS;
        const int kb_end = (KB * (ks + 1)) / KS;
        if (kb_beg >= kb_end) continue;

        const int out_n0 = n_blk << 8;
        const int w_n0 = n_off + out_n0;

        int5 bc = {w_n0, kb_beg, g_idx, 0, 0};
        int5 wc = {w_n0, kb_beg << 5, g_idx, 0, 0};
        int5 oc = {out_n0, 0, 0, 0, 0};

        uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
#pragma loop_unroll(1)
        for (int kb = kb_beg; kb < kb_end; ++kb) {
            const ushort128_pair_t su = v_convert_u8_to_u16_all_b(bs_cur);
            if (kb + 1 < kb_end) {
                bc[1] = kb + 1;
                bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            }
            const ushort128 s1u = (su.v1 + bshift) << 7;
            const ushort128 s2u = (su.v2 + bshift) << 7;
            const bfloat128 s0 = *((bfloat128*)&s1u);
            const bfloat128 s1 = *((bfloat128*)&s2u);
            const int kbase = kb << 5;
#pragma loop_unroll(1)
            for (int h = 0; h < 32; ++h) {
                wc[1] = kbase + h;
                const uchar256 b0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                const bfloat128_pair_t p0 = v_convert_f8_to_bf16_all_b(*((minifloat256*)&b0));
                oc[1] = kbase + h;
                v_u8_st_tnsr(oc, out, g2m_bf16_pair_to_f8_143(p0.v1 * s0, p0.v2 * s1, 1.0f));
            }
        }
    }
}
