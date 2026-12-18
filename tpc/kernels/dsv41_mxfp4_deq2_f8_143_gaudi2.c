// 2-Expert Paired 24-TPC Lossless MXFP4 (E2M1 + OCP E8M0) -> Per-Channel FP8_143 (E4M3) SRAM Dequantizer!
// Dequantizes a pair (e0, e1) from global slot_base into out[N_total, K, 2] in SRAM (halves w2 TPC launches & fences!).
// If e1 < 0 (odd tail active expert), all 24 TPCs cooperate seamlessly on e0 into slice side=0.
//
// Tensors (TPC dim 0 fastest):
//   w        u8   [N_total, K/2, E_all]   (256-col interleaved packed E2M1 nibbles)
//   bs       u8   [N_total, K/32, E_all]  (OCP E8M0 block-32 scales)
//   c_code_t u8   [N_total, E_all]        (per-channel E8M0 code from dsv41_mxfp4_chan_scale)
//   exp_list i32  [E_loc]                 (global expert id in [0..E_all-1] or -1 if inactive)
//   out      u8   [N_total, K, 2]         (FP8_143 pair in SRAM: slice 0 = e0, slice 1 = e1)
// Index space: [(N_total / 256) * k_splits * 2] = [20 * 3 * 2 = 120] split across 24 TPCs.
// Params: slot_base, k_splits (3).
#include "g2m_math_gaudi2.h"

void main(tensor w, tensor bs, tensor c_code_t, tensor exp_list, tensor out, int slot_base, int k_splits)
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
    uint64 lut32 = v_u32_sel_eq_i32_b(l4, 0, 0x6c686000u, (uint64)0xfcf8f4f0u);
    lut32 = v_u32_sel_eq_i32_b(l4, 1, 0x7c787470u, lut32);
    lut32 = v_u32_sel_eq_i32_b(l4, 2, 0xece8e000u, lut32);
    const uchar256 lut = *((uchar256*)&lut32);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(w, 0) >> 8;
    const int KB = get_dim_size(bs, 1);
    const int KS = (k_splits > 1) ? k_splits : 1;
    const int per_e = NG * KS;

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

#pragma loop_unroll(1)
        for (int kb = kb_beg; kb < kb_end; ++kb) {
            const int rbase = kb << 4;
            const int kbase = kb << 5;
            // Strata 1-tile + 8 in-flight HBM loads (2 KB/TPC) with rolling quad prefetch & immediate store interleave:
            // Keeps LOAD, VPU (shuffle+sat_sub), and STORE slots simultaneously active with 0 VLM spills!
#define DEQ2_F8_EMIT_PAIR(BA, BB, KO) do { \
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

            DEQ2_F8_EMIT_PAIR(b0, b1, kbase + 0);
            wc[1] = rbase + 8;  const uchar256 b8  = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = rbase + 9;  const uchar256 b9  = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            const uchar256 d_nxt = v_u8_sub_b(c_code, bs_nxt, SW_SAT);
            DEQ2_F8_EMIT_PAIR(b2, b3, kbase + 4);
            wc[1] = rbase + 10; const uchar256 b10 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = rbase + 11; const uchar256 b11 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);

            DEQ2_F8_EMIT_PAIR(b4, b5, kbase + 8);
            wc[1] = rbase + 12; const uchar256 b12 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = rbase + 13; const uchar256 b13 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            const uchar256 e_nxt = v_u8_sel_grt_u8_b(d_nxt, (uchar256)12, (uchar256)0xff, d_nxt << 3);
            DEQ2_F8_EMIT_PAIR(b6, b7, kbase + 12);
            wc[1] = rbase + 14; const uchar256 b14 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = rbase + 15; const uchar256 b15 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);

            DEQ2_F8_EMIT_PAIR(b8, b9, kbase + 16);
            bc[1] = s_i32_min(kb + 2, kb_last);
            bs_nxt = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            DEQ2_F8_EMIT_PAIR(b10, b11, kbase + 20);

            DEQ2_F8_EMIT_PAIR(b12, b13, kbase + 24);
            DEQ2_F8_EMIT_PAIR(b14, b15, kbase + 28);
            e_neg = e_nxt;
#undef DEQ2_F8_EMIT_PAIR
        }
    }
}
