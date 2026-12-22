// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Zero-Spill Grouped Multi-Stream Routed MXFP4 Down GEMV with Split-K.
// Thue-Morse paired-snake 24-TPC dynamic mapping + LUT-free 5-op M5_FP4_UNPACK_ASH -> FP8_143
// + 2-op UE8M0+6 M5_SCALE_ACC (zero inv_4096, 2-deep prefetch in cnt>=3).
// Tensors (TPC dim 0 fastest):
//   act  bf16 [mi_loc, J=10, T]
//   grp  i32  [G_max, 4]         (0=e, 1=cnt, 2=tj0|(tj1<<16), 3=tj2|(tj3<<16); tj=(t<<4)|j)
//   meta i32  [64]               (meta[0] = num_groups)
//   w    u8   [768, mi_loc/2, E=512]
//   bs   u8   [768, mi_loc/32, E=512]
//   ys   bf16 [768, J*KS, T]
// Index space: [24]. Params: none.
#include "m5_math_gaudi2.h"

#define M5_FP4_UNPACK_ASH(WW, LO, HI) do { \
        const char256 ws_ = *((char256*)&(WW)); \
        const char256 w4_ = ws_ << 4; \
        const char256 ah_ = v_i8_ash_b(ws_, (char)-2, 0); \
        const char256 al_ = v_i8_ash_b(w4_, (char)-2, 0); \
        (LO) = *((uchar256*)&al_) & (uchar256)0x9c; \
        (HI) = *((uchar256*)&ah_) & (uchar256)0x9c; \
    } while (0)

#define M5_SCALE_ACC(BS_U8, BA, BB, A0, B0) do { \
        const ushort128 bu_ = *((ushort128*)&(BS_U8)); \
        const ushort128 b0_ = (bu_ & (unsigned short)0x00ff) << 7; \
        const ushort128 b1_ = (bu_ & (unsigned short)0xff00) >> 1; \
        const float64_pair_t s0_ = v_convert_bf16_to_f32_all_b(*((bfloat128*)&b0_)); \
        const float64_pair_t s1_ = v_convert_bf16_to_f32_all_b(*((bfloat128*)&b1_)); \
        (A0) = v_f32_mac_x2_b((BA), s0_.v1, s0_.v2, (A0), 0); \
        (B0) = v_f32_mac_x2_b((BB), s1_.v1, s1_.v2, (B0), 0); \
    } while (0)

static inline void m5_store_dn_tile(int n0, int col, int t, float128 a0, float128 b0, tensor ys) {
    float64_pair_t o1, o2;
    o1.v1 = a0.v1; o1.v2 = a0.v2;
    o2.v1 = b0.v1; o2.v2 = b0.v2;
    int5 oc1 = {n0,       col, t, 0, 0};
    int5 oc2 = {n0 + 128, col, t, 0, 0};
    v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b(o1));
    v_bf16_st_tnsr(oc2, ys, v_convert_f32_to_bf16_all_b(o2));
}

void main(tensor act, tensor grp, tensor meta, tensor w, tensor bs, tensor ys)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(ys, 0) >> 8;
    const int NB = get_dim_size(bs, 1);
    const int J = get_dim_size(act, 1);
    const int KS = get_dim_size(ys, 1) / J;

    int5 mc = {0, 0, 0, 0, 0};
    const int nu = s_i32_ld_g((__global__ int*)gen_addr(mc, meta));
    const int total = nu * NG * KS;
    if (total <= 0) return;
    const int waves = (total + 23) / 24;

    for (int tpc_p = start[0]; tpc_p < end[0]; ++tpc_p) {
        for (int wv = 0; wv < waves; ++wv) {
            const int rev = (wv ^ (wv >> 1)) & 1;
            const int wi = wv * 24 + (rev ? (23 - tpc_p) : tpc_p);
            if (wi >= total) continue;

            const int ng = wi % NG;
            const int tmp = wi / NG;
            const int ks = tmp % KS;
            const int gid = tmp / KS;
            const int n0 = ng << 8;
            const int kb0 = (NB * ks) / KS;
            const int kb1 = (NB * (ks + 1)) / KS;
            if (kb1 <= kb0) continue;

            int5 gc = {gid, 0, 0, 0, 0};
            const int e   = s_i32_ld_g((__global__ int*)gen_addr(gc, grp)); gc[1] = 1;
            const int cnt = s_i32_ld_g((__global__ int*)gen_addr(gc, grp)); gc[1] = 2;
            const int p0  = s_i32_ld_g((__global__ int*)gen_addr(gc, grp)); gc[1] = 3;
            const int p1  = s_i32_ld_g((__global__ int*)gen_addr(gc, grp));
            if (e < 0 || cnt <= 0) continue;

            const int c0 = p0 & 0xffff, c1 = (p0 >> 16) & 0xffff;
            const int c2 = p1 & 0xffff, c3 = (p1 >> 16) & 0xffff;
            const int t0 = c0 >> 4, j0 = c0 & 15;
            const int r_init = kb0 << 4;
            const int k_init = kb0 << 5;

            int5 wc = {n0, 0, e, 0, 0};
            int5 bc = {n0, 0, e, 0, 0};

            if (cnt == 1) {
                float128 a0 = {0}, b0 = {0};
                int5 xc = {0, j0, t0, 0, 0};
                wc[1] = r_init + 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = r_init + 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = r_init + 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = r_init + 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                bc[1] = kb0;        uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
                xc[0] = k_init + 0; bfloat128 xa = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
                xc[0] = k_init + 1; bfloat128 xb = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
                xc[0] = k_init + 2; bfloat128 xd = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
                xc[0] = k_init + 3; bfloat128 xe = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));

                #define M5_VD1(WW, XA, XB, RN, KN, DW, DX) do { \
                    uchar256 lo_, hi_; \
                    M5_FP4_UNPACK_ASH((WW), lo_, hi_); \
                    if (DW) { wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
                    const bfloat128_pair_t pl_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&lo_)); \
                    const bfloat128_pair_t ph_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&hi_)); \
                    ba = v_bf16_mac_acc32_b(pl_.v1, (XA), ba, 0); bb = v_bf16_mac_acc32_b(pl_.v2, (XA), bb, 0); \
                    if (DX) { xc[0] = (KN); (XA) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); } \
                    ba = v_bf16_mac_acc32_b(ph_.v1, (XB), ba, 0); bb = v_bf16_mac_acc32_b(ph_.v2, (XB), bb, 0); \
                    if (DX) { xc[0] = (KN) + 1; (XB) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); } \
                } while (0)

                #pragma loop_unroll(1)
                for (int kb = kb0; kb < kb1 - 1; ++kb) {
                    const int r = kb << 4, k = kb << 5;
                    float128 ba = {0}, bb = {0};
                    #pragma loop_unroll(1)
                    for (int sb = 0; sb < 3; ++sb) {
                        const int rs = r + (sb << 2), ks = k + (sb << 3);
                        M5_VD1(w0, xa, xb, rs + 4, ks + 4, 1, 1); M5_VD1(w1, xd, xe, rs + 5, ks + 6, 1, 1);
                        M5_VD1(w2, xa, xb, rs + 6, ks + 8, 1, 1); M5_VD1(w3, xd, xe, rs + 7, ks + 10, 1, 1);
                    }
                    M5_VD1(w0, xa, xb, r + 16, k + 28, 1, 1); M5_VD1(w1, xd, xe, r + 17, k + 30, 1, 1);
                    const uchar256 bs_use = bs_cur;
                    bc[1] = kb + 1; bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
                    M5_VD1(w2, xa, xb, r + 18, k + 32, 1, 1); M5_VD1(w3, xd, xe, r + 19, k + 34, 1, 1);
                    M5_SCALE_ACC(bs_use, ba, bb, a0, b0);
                }
                {
                    const int kb = kb1 - 1, r = kb << 4, k = kb << 5;
                    float128 ba = {0}, bb = {0};
                    #pragma loop_unroll(1)
                    for (int sb = 0; sb < 3; ++sb) {
                        const int rs = r + (sb << 2), ks = k + (sb << 3);
                        M5_VD1(w0, xa, xb, rs + 4, ks + 4, 1, 1); M5_VD1(w1, xd, xe, rs + 5, ks + 6, 1, 1);
                        M5_VD1(w2, xa, xb, rs + 6, ks + 8, 1, 1); M5_VD1(w3, xd, xe, rs + 7, ks + 10, 1, 1);
                    }
                    M5_VD1(w0, xa, xb, 0, k + 28, 0, 1); M5_VD1(w1, xd, xe, 0, k + 30, 0, 1);
                    M5_VD1(w2, xa, xb, 0, 0, 0, 0); M5_VD1(w3, xd, xe, 0, 0, 0, 0);
                    M5_SCALE_ACC(bs_cur, ba, bb, a0, b0);
                }
                #undef M5_VD1
                m5_store_dn_tile(n0, j0 * KS + ks, t0, a0, b0, ys);
            } else {
                const int n_pass = (cnt >= 3) ? 2 : 1;
                #pragma loop_unroll(1)
                for (int pass = 0; pass < n_pass; ++pass) {
                    const int ca = (pass == 0) ? c0 : c2;
                    const int cb = (pass == 0) ? c1 : ((cnt >= 4) ? c3 : c2);
                    const int store_b = (pass == 0) ? 1 : ((cnt >= 4) ? 1 : 0);
                    const int ta = ca >> 4, ja = ca & 15;
                    const int tb = cb >> 4, jb = cb & 15;

                    float128 a0 = {0}, b0 = {0}, a1 = {0}, b1 = {0};
                    int5 xc0 = {0, ja, ta, 0, 0}, xc1 = {0, jb, tb, 0, 0};
                    wc[1] = r_init + 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = r_init + 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    bc[1] = kb0;        uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);

                    #define M5_VD2(WW, KC, RN, DW) do { \
                        uchar256 lo_, hi_; \
                        M5_FP4_UNPACK_ASH((WW), lo_, hi_); \
                        if (DW) { wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
                        const bfloat128_pair_t pl_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&lo_)); \
                        xc0[0] = (KC); const bfloat128 x0_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, act)); \
                        xc1[0] = (KC); const bfloat128 x1_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, act)); \
                        pa0 = v_bf16_mac_acc32_b(pl_.v1, x0_, pa0, 0); pb0 = v_bf16_mac_acc32_b(pl_.v2, x0_, pb0, 0); \
                        pa1 = v_bf16_mac_acc32_b(pl_.v1, x1_, pa1, 0); pb1 = v_bf16_mac_acc32_b(pl_.v2, x1_, pb1, 0); \
                        const bfloat128_pair_t ph_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&hi_)); \
                        xc0[0] = (KC) + 1; const bfloat128 d0_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, act)); \
                        xc1[0] = (KC) + 1; const bfloat128 d1_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, act)); \
                        pa0 = v_bf16_mac_acc32_b(ph_.v1, d0_, pa0, 0); pb0 = v_bf16_mac_acc32_b(ph_.v2, d0_, pb0, 0); \
                        pa1 = v_bf16_mac_acc32_b(ph_.v1, d1_, pa1, 0); pb1 = v_bf16_mac_acc32_b(ph_.v2, d1_, pb1, 0); \
                    } while (0)

                    #pragma loop_unroll(1)
                    for (int kb = kb0; kb < kb1; ++kb) {
                        const int r = kb << 4, k = kb << 5;
                        const int has_next = (kb + 1 < kb1) ? 1 : 0;
                        float128 pa0 = {0}, pb0 = {0}, pa1 = {0}, pb1 = {0};
                        #pragma loop_unroll(1)
                        for (int sb = 0; sb < 7; ++sb) {
                            const int rs = r + (sb << 1), ks = k + (sb << 2);
                            M5_VD2(w0, ks, rs + 2, 1); M5_VD2(w1, ks + 2, rs + 3, 1);
                        }
                        M5_VD2(w0, k + 28, r + 16, has_next);
                        M5_VD2(w1, k + 30, r + 17, has_next);
                        M5_SCALE_ACC(bs_cur, pa0, pb0, a0, b0);
                        M5_SCALE_ACC(bs_cur, pa1, pb1, a1, b1);
                        if (has_next) { bc[1] = kb + 1; bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS); }
                    }
                    #undef M5_VD2
                    m5_store_dn_tile(n0, ja * KS + ks, ta, a0, b0, ys);
                    if (store_b) m5_store_dn_tile(n0, jb * KS + ks, tb, a1, b1, ys);
                }
            }
        }
    }
}
#undef M5_FP4_UNPACK_ASH
#undef M5_SCALE_ACC
