// Exact 24-TPC SRAM-targeted MXFP8 (normalized exp<=14 E4M3FN + OCP E8M0 block-32) -> BF16 dequantizer.
// Undoes 256-col interleave in zero shuffles, producing natural [N_tile, K] BF16 ready for Direct MME (transpose_b=false)!
// Supports N-slice tiling (n_off), group selection (g_idx), and 2D K-block splitting (k_splits) to saturate all 24 TPCs!
//
// Tensors (TPC dim 0 fastest):
//   w    u8   [N_total, K, G]      (exp<=14 normalized E4M3FN, 256-col interleaved)
//   bs   u8   [N_total, K/32, G]   (OCP E8M0, 256-col interleaved)
//   out  bf16 [N_tile, K]          (SRAM or HBM, natural column order [0..N_tile-1])
// Index space: [(N_tile / 256) * k_splits] split across 24 TPCs.
// Params: n_off (col offset in w, mult of 256), g_idx (0..G-1), k_splits (>= 1).
#include "g2m_math_gaudi2.h"

void main(tensor w, tensor bs, tensor out, int n_off, int g_idx, int k_splits,
          int kb_off, int valid_n_blks, int valid_kb)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int KB = get_dim_size(out, 1) >> 5;
    const int KS = (k_splits > 1) ? k_splits : 1;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int n_blk = pp / KS;
        const int ks = pp - n_blk * KS;
        const int kb_beg = (KB * ks) / KS;
        const int kb_end = (KB * (ks + 1)) / KS;
        if (kb_beg >= kb_end) continue;

        const int out_n0 = n_blk << 8;
        int5 o0 = {out_n0, 0, 0, 0, 0};
        int5 o1 = {out_n0 + 128, 0, 0, 0, 0};

        if (valid_n_blks > 0 && n_blk >= valid_n_blks) {
            const bfloat128 z128 = (bfloat128)0;
            const int k0_beg = kb_beg << 5;
            const int k0_end = kb_end << 5;
#pragma loop_unroll(1)
            for (int k = k0_beg; k < k0_end; ++k) {
                o0[1] = k; o1[1] = k;
                v_bf16_st_tnsr(o0, out, z128);
                v_bf16_st_tnsr(o1, out, z128);
            }
            continue;
        }

        const int w_n0 = n_off + out_n0;
        const int kb_end_act = (valid_kb > 0 && valid_kb < kb_end) ? valid_kb : kb_end;
        int5 bc = {w_n0, kb_off + kb_beg, g_idx, 0, 0};
        int5 wc = {w_n0, (kb_off + kb_beg) << 5, g_idx, 0, 0};

        if (kb_beg < kb_end_act) {
            uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
#pragma loop_unroll(1)
            for (int kb = kb_beg; kb < kb_end_act; ++kb) {
                const ushort128_pair_t su = v_convert_u8_to_u16_all_b(bs_cur);
                if (kb + 1 < kb_end_act) {
                    bc[1] = kb_off + kb + 1;
                    bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
                }
                const ushort128 s1u = su.v1 << 7;
                const ushort128 s2u = su.v2 << 7;
                const bfloat128 s0 = *((bfloat128*)&s1u);
                const bfloat128 s1 = *((bfloat128*)&s2u);
                const int w_kbase = (kb_off + kb) << 5;
                const int o_kbase = kb << 5;
#pragma loop_unroll(1)
                for (int h = 0; h < 32; h += 4) {
                    wc[1] = w_kbase + h;     const uchar256 b0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = w_kbase + h + 1; const uchar256 b1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = w_kbase + h + 2; const uchar256 b2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = w_kbase + h + 3; const uchar256 b3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
#define DEQ8_ROW(B, OFF) do { \
                        const bfloat128_pair_t p_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&(B))); \
                        o0[1] = o_kbase + h + (OFF); o1[1] = o_kbase + h + (OFF); \
                        v_bf16_st_tnsr(o0, out, p_.v1 * s0); \
                        v_bf16_st_tnsr(o1, out, p_.v2 * s1); \
                    } while (0)
                    DEQ8_ROW(b0, 0);
                    DEQ8_ROW(b1, 1);
                    DEQ8_ROW(b2, 2);
                    DEQ8_ROW(b3, 3);
#undef DEQ8_ROW
                }
            }
        }
        if (kb_end_act < kb_end) {
            const bfloat128 z128 = (bfloat128)0;
            const int z_beg = ((kb_beg > kb_end_act) ? kb_beg : kb_end_act) << 5;
            const int z_end = kb_end << 5;
#pragma loop_unroll(1)
            for (int k = z_beg; k < z_end; ++k) {
                o0[1] = k; o1[1] = k;
                v_bf16_st_tnsr(o0, out, z128);
                v_bf16_st_tnsr(o1, out, z128);
            }
        }
    }
}
