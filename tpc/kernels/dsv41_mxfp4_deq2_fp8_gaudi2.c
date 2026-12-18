// 2-Expert Paired 24-TPC Lossless MXFP4 (E2M1 + OCP E8M0) -> FP8_152 (E5M2) SRAM Dequantizer!
// Dequantizes a pair (e0, e1) from global slot_base into out[N_total, K, 2] in SRAM (halves w2 TPC launches & fences!).
// If e1 < 0 (odd tail active expert), all 24 TPCs cooperate seamlessly on e0 into slice side=0.
//
// Tensors (TPC dim 0 fastest):
//   w        u8   [N_total, K/2, E_all]   (256-col interleaved packed E2M1 nibbles)
//   bs       u8   [N_total, K/32, E_all]  (OCP E8M0 block-32 scales)
//   exp_list i32  [E_loc]                 (global expert id in [0..E_all-1] or -1 if inactive)
//   out      u8   [N_total, K, 2]         (FP8_152 pair in SRAM: slice 0 = e0, slice 1 = e1)
// Index space: [(N_total / 256) * k_splits * 2] = [20 * 3 * 2 = 120] split across 24 TPCs.
// Params: slot_base, k_splits (3), e_sub (113 -> exact 1.0x unscaled FP8_152).
#include "g2m_math_gaudi2.h"

void main(tensor w, tensor bs, tensor exp_list, tensor out, int slot_base, int k_splits, int e_sub)
{
    int5 ec0 = {slot_base, 0, 0, 0, 0};
    const int e0 = s_i32_ld_g((__global__ int*)gen_addr(ec0, exp_list));
    if (e0 < 0) return;

    int e1 = -1;
    if (slot_base + 1 < get_dim_size(exp_list, 0)) {
        int5 ec1 = {slot_base + 1, 0, 0, 0, 0};
        e1 = s_i32_ld_g((__global__ int*)gen_addr(ec1, exp_list));
    }

    const int64 l4 = (int64)read_lane_id_4b_b() & 3;
    uint64 lut32 = v_u32_sel_eq_i32_b(l4, 0, 0x72706c00u, (uint64)0xfaf8f6f4u);
    lut32 = v_u32_sel_eq_i32_b(l4, 1, 0x7a787674u, lut32);
    lut32 = v_u32_sel_eq_i32_b(l4, 2, 0xf2f0ec00u, lut32);
    const uchar256 lut = *((uchar256*)&lut32);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(w, 0) >> 8;
    const int KB = get_dim_size(bs, 1);
    const int KS = (k_splits > 1) ? k_splits : 1;
    const int per_e = NG * KS;
    const unsigned char etop_u8 = (unsigned char)(e_sub + 27);

    for (int pp = start[0]; pp < end[0]; ++pp) {
        int side = 0;
        int e = e0;
        int kb_beg = 0;
        int kb_end = 0;
        int n_blk = 0;

        if (KS == 3) {
            if (e1 >= 0) {
                side = (pp >= per_e) ? 1 : 0;
                const int rem = side ? (pp - per_e) : pp;
                if (rem >= per_e) continue;
                e = side ? e1 : e0;
                n_blk = (rem * 0x5556) >> 16;
                const int ks = rem - n_blk * 3;
                const int step = (KB * 0x5556) >> 16;
                kb_beg = ks * step;
                kb_end = (ks == 2) ? KB : (kb_beg + step);
            } else {
                n_blk = (pp * 0x2AAB) >> 16;
                if (n_blk >= NG) continue;
                const int ks = pp - n_blk * 6;
                const int step = (KB * 0x2AAB) >> 16;
                kb_beg = ks * step;
                kb_end = (ks == 5) ? KB : (kb_beg + step);
            }
        } else {
            int ks = 0;
            int ks_tot = KS;
            if (e1 >= 0) {
                side = (pp >= per_e) ? 1 : 0;
                const int rem = side ? (pp - per_e) : pp;
                if (rem >= per_e) continue;
                e = side ? e1 : e0;
                n_blk = rem / KS;
                ks = rem - n_blk * KS;
            } else {
                ks_tot = KS * 2;
                n_blk = pp / ks_tot;
                if (n_blk >= NG) continue;
                ks = pp - n_blk * ks_tot;
            }
            kb_beg = (KB * ks) / ks_tot;
            kb_end = (KB * (ks + 1)) / ks_tot;
        }
        if (kb_beg >= kb_end) continue;

        const int n0 = n_blk << 8;
        const int kb_last = kb_end - 1;
        int5 bc = {n0, kb_beg, e, 0, 0};
        int5 wc = {n0, kb_beg << 4, e, 0, 0};
        int5 oc = {n0, 0, side, 0, 0};

        const uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
        uchar256 e_neg = v_u8_min_b(v_u8_sub_b((uchar256)etop_u8, bs_cur, SW_SAT), (unsigned char)27) << 2;
        bc[1] = s_i32_min(kb_beg + 1, kb_last);
        uchar256 bs_nxt = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);

#pragma loop_unroll(1)
        for (int kb = kb_beg; kb < kb_end; ++kb) {
            const int rbase = kb << 4;
            const int kbase = kb << 5;
#define DEQ2_QUAD(H) do { \
                wc[1] = rbase + (H) + 0; const uchar256 b0_ = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                wc[1] = rbase + (H) + 1; const uchar256 b1_ = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                wc[1] = rbase + (H) + 2; const uchar256 b2_ = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                wc[1] = rbase + (H) + 3; const uchar256 b3_ = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                const uchar256 l0_ = b0_ | (unsigned char)0x80; \
                const uchar256 l1_ = b1_ | (unsigned char)0x80; \
                const uchar256 l2_ = b2_ | (unsigned char)0x80; \
                const uchar256 l3_ = b3_ | (unsigned char)0x80; \
                const uchar256 h0_ = (b0_ >> 4) | (unsigned char)0x80; \
                const uchar256 h1_ = (b1_ >> 4) | (unsigned char)0x80; \
                const uchar256 h2_ = (b2_ >> 4) | (unsigned char)0x80; \
                const uchar256 h3_ = (b3_ >> 4) | (unsigned char)0x80; \
                const uchar256 vl0_ = v_u8_shuffle_b(lut, l0_, 0, l0_); \
                const uchar256 vh0_ = v_u8_shuffle_b(lut, h0_, 0, h0_); \
                const uchar256 vl1_ = v_u8_shuffle_b(lut, l1_, 0, l1_); \
                const uchar256 vh1_ = v_u8_shuffle_b(lut, h1_, 0, h1_); \
                const uchar256 vl2_ = v_u8_shuffle_b(lut, l2_, 0, l2_); \
                const uchar256 vh2_ = v_u8_shuffle_b(lut, h2_, 0, h2_); \
                const uchar256 vl3_ = v_u8_shuffle_b(lut, l3_, 0, l3_); \
                const uchar256 vh3_ = v_u8_shuffle_b(lut, h3_, 0, h3_); \
                const int ko_ = kbase + ((H) << 1); \
                oc[1] = ko_ + 0; v_u8_st_tnsr(oc, out, v_u8_sub_b(vl0_, e_neg, SW_SAT)); \
                oc[1] = ko_ + 1; v_u8_st_tnsr(oc, out, v_u8_sub_b(vh0_, e_neg, SW_SAT)); \
                oc[1] = ko_ + 2; v_u8_st_tnsr(oc, out, v_u8_sub_b(vl1_, e_neg, SW_SAT)); \
                oc[1] = ko_ + 3; v_u8_st_tnsr(oc, out, v_u8_sub_b(vh1_, e_neg, SW_SAT)); \
                oc[1] = ko_ + 4; v_u8_st_tnsr(oc, out, v_u8_sub_b(vl2_, e_neg, SW_SAT)); \
                oc[1] = ko_ + 5; v_u8_st_tnsr(oc, out, v_u8_sub_b(vh2_, e_neg, SW_SAT)); \
                oc[1] = ko_ + 6; v_u8_st_tnsr(oc, out, v_u8_sub_b(vl3_, e_neg, SW_SAT)); \
                oc[1] = ko_ + 7; v_u8_st_tnsr(oc, out, v_u8_sub_b(vh3_, e_neg, SW_SAT)); \
            } while (0)
            DEQ2_QUAD(0);
            const uchar256 d_nxt = v_u8_sub_b((uchar256)etop_u8, bs_nxt, SW_SAT);
            DEQ2_QUAD(4);
            const uchar256 m_nxt = v_u8_min_b(d_nxt, (unsigned char)27);
            DEQ2_QUAD(8);
            const uchar256 e_nxt = m_nxt << 2;
            bc[1] = s_i32_min(kb + 2, kb_last);
            bs_nxt = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            DEQ2_QUAD(12);
            e_neg = e_nxt;
#undef DEQ2_QUAD
        }
    }
}
