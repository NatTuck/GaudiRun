// DSV4.1f Phase 8 W3.2 Dynamic-Batch 24-TPC Lossless MXFP4 -> FP8_143 SRAM Dequantizer for 4c Full TP4-MoE!
// Dequantizes up to B active experts (B=4 for W13 [1152, 5120, 4] = 22.5 MiB; B=8 for W2 [5120, 576, 8] = 22.5 MiB)
// from exp_list[slot_base .. slot_base + B - 1] directly into SRAM with ZERO transpose and 0 VLM spills!
// Dynamically distributes ALL (n_valid * NG * KS) tiles across all 24 TPCs; exits in ~0.3 us when n_valid == 0.
//
// Tensors (TPC dim 0 fastest):
//   0: w        u8  [N_total, K/2, E_all]   (1152x2560 for W13, 5120x288 for W2)
//   1: bs       u8  [N_total, K/32, E_all]  (OCP E8M0 block-32 scales)
//   2: c_code_t u8  [N_total, E_all]        (per-channel E8M0 code from dsv41_mxfp4_chan_scale)
//   3: exp_list i32 [E_meta]                (global expert id >= 0 or -1 if inactive)
//   4: out      u8  [N_total, K, B]         (FP8_143 batch in SRAM ping-pong half)
// Index space: [24] (1 work-item per TPC; dynamic work-sharing over n_valid * NG * KS).
// Params: slot_base, batch_B (<= 8), k_splits (>= 1).
#include "g2m_math_gaudi2.h"

void main(tensor w, tensor bs, tensor c_code_t, tensor exp_list, tensor out,
          int slot_base, int batch_B, int k_splits)
{
    const int meta_lim = get_dim_size(exp_list, 0);
    const int B = (batch_B > 8) ? 8 : ((batch_B < 1) ? 1 : batch_B);
    int e_tab[8];
    int s_tab[8];
    int n_valid = 0;
#pragma loop_unroll(1)
    for (int b = 0; b < B; ++b) {
        const int idx = slot_base + b;
        if (idx >= meta_lim) break;
        int5 ec = {idx, 0, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_list));
        if (e >= 0) {
            e_tab[n_valid] = e;
            s_tab[n_valid] = b;
            ++n_valid;
        }
    }
    if (n_valid == 0) return;

    const int64 l4 = (int64)read_lane_id_4b_b() & 3;
    uint64 lut32 = v_u32_sel_eq_i32_b(l4, 0, 0x6c686000u, (uint64)0xfcf8f4f0u);
    lut32 = v_u32_sel_eq_i32_b(l4, 1, 0x7c787470u, lut32);
    lut32 = v_u32_sel_eq_i32_b(l4, 2, 0xece8e000u, lut32);
    const uchar256 lut = *((uchar256*)&lut32);

    const int5 st = get_index_space_offset();
    const int5 en = st + get_index_space_size();
    const int N_tot = get_dim_size(out, 0);
    const int NG = (N_tot + 255) >> 8;
    const int KB = get_dim_size(bs, 1);

    // Dynamic exact-24-balanced k-split for TP4 W13 (NG=5, KB=160) & W2 (NG=20, KB=18):
    //   - W13 (NG=5): 4e->KS=6 (120=5*24), 3e->KS=8 (120), 2e->KS=12 (120), 1e->KS=24 (120) -> 0% tail skew!
    //   - W2 (NG=20, KB=18): >=4e->KS=1 (18 kb/item, minimal cold prologues), 3e->KS=2 (120), 1..2e->KS=3.
    int KS = (k_splits > 1) ? k_splits : 1;
    if (NG == 5 && KB >= 96) {
        KS = (n_valid == 4) ? 6 : ((n_valid == 3) ? 8 : ((n_valid == 2) ? 12 : ((n_valid == 1) ? 24 : KS)));
    } else if (NG == 20 && KB <= 24) {
        KS = (n_valid >= 4) ? 1 : ((n_valid == 3) ? 2 : 3);
    }
    if (KS > 24) KS = 24;

    // Precompute exact KB partition table with ZERO software integer divisions!
    int kb_tab[25];
    kb_tab[0] = 0;
    {
        int acc = 0;
        int q = 0;
#pragma loop_unroll(1)
        for (int s = 1; s <= KS; ++s) {
            acc += KB;
            while (acc >= KS) {
                acc -= KS;
                ++q;
            }
            kb_tab[s] = q;
        }
    }

    for (int tid = st[0]; tid < en[0]; ++tid) {
        int vi = 0;
        int n_blk = 0;
        int ks = tid;
        while (ks >= KS) { ks -= KS; ++n_blk; }
        while (n_blk >= NG) { n_blk -= NG; ++vi; }

        for (; vi < n_valid; ) {
            const int kb_beg = kb_tab[ks];
            const int kb_end = kb_tab[ks + 1];
            if (kb_beg < kb_end) {
                const int e = e_tab[vi];
                const int side = s_tab[vi];
                const int n0 = n_blk << 8;
                const int kb_last = kb_end - 1;

                int5 cc = {n0, e, 0, 0, 0};
                const uchar256 c_code = v_u8_ld_tnsr_b(cc, c_code_t, SW_L0CS);

                int5 bc = {n0, kb_beg, e, 0, 0};
                int5 wc = {n0, kb_beg << 4, e, 0, 0};
                int5 oc = {n0, 0, side, 0, 0};

                const uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
                const uchar256 d_cur = v_u8_sub_b(c_code, bs_cur, SW_SAT);
                uchar256 e_neg = v_u8_sel_grt_u8_b(d_cur, (uchar256)12, (uchar256)0xff, d_cur << 3);
                bc[1] = s_i32_min(kb_beg + 1, kb_last);
                uchar256 bs_nxt = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);

                // Branchless inner loop: Gaudi2 HW clips v_u8_st_tnsr at dim0=N_tot (1152 or 5120) automatically!
#pragma loop_unroll(1)
                for (int kb = kb_beg; kb < kb_end; ++kb) {
                    const int rbase = kb << 4;
                    const int kbase = kb << 5;
#define DEQ_TP4_EMIT_PAIR(BA, BB, KO) do { \
                        const uchar256 la_ = (BA) | (unsigned char)0x80; \
                        const uchar256 lb_ = (BB) | (unsigned char)0x80; \
                        const uchar256 ha_ = ((BA) >> 4) | (unsigned char)0x80; \
                        const uchar256 hb_ = ((BB) >> 4) | (unsigned char)0x80; \
                        const uchar256 vla_ = v_u8_shuffle_b(lut, la_, 0, la_); \
                        const uchar256 vha_ = v_u8_shuffle_b(lut, ha_, 0, ha_); \
                        const uchar256 vlb_ = v_u8_shuffle_b(lut, lb_, 0, lb_); \
                        const uchar256 vhb_ = v_u8_shuffle_b(lut, hb_, 0, hb_); \
                        oc[1] = (KO) + 0; v_u8_st_tnsr(oc, out, v_u8_sub_b(vla_, e_neg, SW_SAT)); \
                        oc[1] = (KO) + 1; v_u8_st_tnsr(oc, out, v_u8_sub_b(vha_, e_neg, SW_SAT)); \
                        oc[1] = (KO) + 2; v_u8_st_tnsr(oc, out, v_u8_sub_b(vlb_, e_neg, SW_SAT)); \
                        oc[1] = (KO) + 3; v_u8_st_tnsr(oc, out, v_u8_sub_b(vhb_, e_neg, SW_SAT)); \
                    } while (0)
                    wc[1] = rbase + 0; const uchar256 b0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = rbase + 1; const uchar256 b1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = rbase + 2; const uchar256 b2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = rbase + 3; const uchar256 b3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = rbase + 4; const uchar256 b4 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = rbase + 5; const uchar256 b5 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = rbase + 6; const uchar256 b6 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = rbase + 7; const uchar256 b7 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);

                    DEQ_TP4_EMIT_PAIR(b0, b1, kbase + 0);
                    wc[1] = rbase + 8;  const uchar256 b8  = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = rbase + 9;  const uchar256 b9  = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    const uchar256 d_nxt = v_u8_sub_b(c_code, bs_nxt, SW_SAT);
                    DEQ_TP4_EMIT_PAIR(b2, b3, kbase + 4);
                    wc[1] = rbase + 10; const uchar256 b10 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = rbase + 11; const uchar256 b11 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);

                    DEQ_TP4_EMIT_PAIR(b4, b5, kbase + 8);
                    wc[1] = rbase + 12; const uchar256 b12 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = rbase + 13; const uchar256 b13 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    const uchar256 e_nxt = v_u8_sel_grt_u8_b(d_nxt, (uchar256)12, (uchar256)0xff, d_nxt << 3);
                    DEQ_TP4_EMIT_PAIR(b6, b7, kbase + 12);
                    wc[1] = rbase + 14; const uchar256 b14 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = rbase + 15; const uchar256 b15 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);

                    DEQ_TP4_EMIT_PAIR(b8, b9, kbase + 16);
                    bc[1] = s_i32_min(kb + 2, kb_last);
                    bs_nxt = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
                    DEQ_TP4_EMIT_PAIR(b10, b11, kbase + 20);

                    DEQ_TP4_EMIT_PAIR(b12, b13, kbase + 24);
                    DEQ_TP4_EMIT_PAIR(b14, b15, kbase + 28);
                    e_neg = e_nxt;
#undef DEQ_TP4_EMIT_PAIR
                }
            }
            ks += 24;
            while (ks >= KS) { ks -= KS; ++n_blk; }
            while (n_blk >= NG) { n_blk -= NG; ++vi; }
        }
    }
}
