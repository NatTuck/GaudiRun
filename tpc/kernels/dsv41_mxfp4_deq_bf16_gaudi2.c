// Exact 24-TPC SRAM-targeted MXFP4 (packed E2M1 + OCP E8M0 block-32) -> BF16 dequantizer for Routed MoE Direct MME!
// Absorbs the 2^+6 unpack shift directly into the E8M0 BF16 exponent ((e8m0 + 6) << 7) -> 100% bit-exact, zero F32 overhead!
// Supports dynamic expert lookup from exp_list[slot_idx] (immediate exit when e < 0!) or static expert (slot_idx < 0).
//
// Tensors (TPC dim 0 fastest):
//   w        u8   [N_total, K/2, E_loc]   (256-col interleaved, lo nibble = even k, hi nibble = odd k)
//   bs       u8   [N_total, K/32, E_loc]  (OCP E8M0, 256-col interleaved)
//   exp_list i32  [G_max]                 (expert id 0..E_loc-1 or -1 if inactive; ignored if slot_idx < 0)
//   out      bf16 [N_tile, K]             (SRAM or HBM, natural [0..N_tile-1] for w2 or [gate128|up128] blocks for w13)
// Index space: [(N_tile / 256) * k_splits] split across 24 TPCs.
// Params: n_off (col offset in w, mult of 256), slot_idx (>=0 reads exp_list[slot_idx]; <0 uses fixed e = -(slot_idx+1)), k_splits.
#include "g2m_math_gaudi2.h"

void main(tensor w, tensor bs, tensor exp_list, tensor out, int n_off, int slot_idx, int k_splits)
{
    int e = 0;
    if (slot_idx >= 0) {
        int5 ec = {slot_idx, 0, 0, 0, 0};
        e = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_list));
        if (e < 0) return;
    } else {
        e = -(slot_idx + 1);
    }

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int KB = get_dim_size(bs, 1);
    const int KS = (k_splits > 1) ? k_splits : 1;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int n_blk = pp / KS;
        const int ks = pp - n_blk * KS;
        const int kb_beg = (KB * ks) / KS;
        const int kb_end = (KB * (ks + 1)) / KS;
        if (kb_beg >= kb_end) continue;

        const int out_n0 = n_blk << 8;
        const int w_n0 = n_off + out_n0;

        int5 bc = {w_n0, kb_beg, e, 0, 0};
        int5 wc = {w_n0, kb_beg << 4, e, 0, 0};
        int5 o0 = {out_n0, 0, 0, 0, 0};
        int5 o1 = {out_n0 + 128, 0, 0, 0, 0};

        uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
#pragma loop_unroll(1)
        for (int kb = kb_beg; kb < kb_end; ++kb) {
            const ushort128_pair_t su = v_convert_u8_to_u16_all_b(bs_cur);
            if (kb + 1 < kb_end) {
                bc[1] = kb + 1;
                bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            }
            // Absorb 2^+6 shift from G2M_MXFP4_UNPACK_ASH directly into E8M0 exponent!
            const ushort128 s1u = (su.v1 + (ushort128)6) << 7;
            const ushort128 s2u = (su.v2 + (ushort128)6) << 7;
            const bfloat128 s0 = *((bfloat128*)&s1u);
            const bfloat128 s1 = *((bfloat128*)&s2u);
            const int rbase = kb << 4;
            const int kbase = kb << 5;
#pragma loop_unroll(1)
            for (int h = 0; h < 16; h += 4) {
                wc[1] = rbase + h;     const uchar256 b0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = rbase + h + 1; const uchar256 b1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = rbase + h + 2; const uchar256 b2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = rbase + h + 3; const uchar256 b3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
#define DEQ4_PAIR(B, KOFF) do { \
                    uchar256 lo_, hi_; \
                    G2M_MXFP4_UNPACK_ASH((B), lo_, hi_); \
                    const bfloat128_pair_t pl_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&lo_)); \
                    const bfloat128_pair_t ph_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&hi_)); \
                    o0[1] = kbase + (KOFF);     o1[1] = kbase + (KOFF); \
                    v_bf16_st_tnsr(o0, out, pl_.v1 * s0); \
                    v_bf16_st_tnsr(o1, out, pl_.v2 * s1); \
                    o0[1] = kbase + (KOFF) + 1; o1[1] = kbase + (KOFF) + 1; \
                    v_bf16_st_tnsr(o0, out, ph_.v1 * s0); \
                    v_bf16_st_tnsr(o1, out, ph_.v2 * s1); \
                } while (0)
                DEQ4_PAIR(b0, (h << 1));
                DEQ4_PAIR(b1, (h << 1) + 2);
                DEQ4_PAIR(b2, (h << 1) + 4);
                DEQ4_PAIR(b3, (h << 1) + 6);
#undef DEQ4_PAIR
            }
        }
    }
}
