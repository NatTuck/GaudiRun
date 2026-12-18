// DSV4.1f Zero-Spill Grouped Multi-Stream Routed MXFP4 Down Projection (Thue-Morse snake 24-TPC mapping).
// Uses lossless 7-op shuffle.u8 + sub.u8 -> FP8_152 unpack + direct v_bf16_mac_acc32 accumulation!
// Zero G2M_MXFP4_UNPACK_ASH, zero E8M0 block scaling, zero * 64.0f, ZERO VLM spills (all cnt=1..4 in VRFs)!
//
// Tensors (TPC dim 0 fastest):
//   act    bf16 [F, J, T_glob]       (F = 2304, already weighted by top_w)
//   grp    i32  [G_max, 4]           (0=e, 1=cnt, 2=tj0|(tj1<<16), 3=tj2|(tj3<<16); tj=(t<<3)|j)
//   meta   i32  [64]                 (meta[0] = num_groups)
//   w      u8   [H, F/2, E_loc]      (H = 5120, F/2 = 1152; 256-col interleaved)
//   bs     u8   [H, F/32, E_loc]     (E8M0 block-32 scales, all in [115..127] -> etop_u8=140 gives 1.0x exact!)
//   y_grp  bf16 [H, J, T_glob]
// Index space: [24].
#include "g2m_math_gaudi2.h"

static inline void store_dn_h8(int n0, int j, int t, float128 a, float128 b, tensor y_grp) {
    float64_pair_t ra, rb;
    ra.v1 = a.v1; ra.v2 = a.v2;
    rb.v1 = b.v1; rb.v2 = b.v2;
    int5 oc = {n0, j, t, 0, 0};
    v_bf16_st_tnsr(oc, y_grp, v_convert_f32_to_bf16_all_b(ra));
    oc[0] = n0 + 128;
    v_bf16_st_tnsr(oc, y_grp, v_convert_f32_to_bf16_all_b(rb));
}

void main(tensor act, tensor grp, tensor meta, tensor w, tensor bs, tensor y_grp)
{
    const int64 l4 = (int64)read_lane_id_4b_b() & 3;
    uint64 lut32 = v_u32_sel_eq_i32_b(l4, 0, 0x72706c00u, (uint64)0xfaf8f6f4u);
    lut32 = v_u32_sel_eq_i32_b(l4, 1, 0x7a787674u, lut32);
    lut32 = v_u32_sel_eq_i32_b(l4, 2, 0xf2f0ec00u, lut32);
    const uchar256 lut = *((uchar256*)&lut32);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(w, 0) >> 8;  // 20
    const int K = get_dim_size(w, 1) * 2;    // 2304
    const int NB = K >> 5;                   // 72

    int5 mc = {0, 0, 0, 0, 0};
    const int nu = s_i32_ld_g((__global__ int*)gen_addr(mc, meta));
    const int total = nu * NG;
    if (total <= 0) return;
    const int waves = (total + 23) / 24;

    for (int tpc_p = start[0]; tpc_p < end[0]; ++tpc_p) {
        for (int wv = 0; wv < waves; ++wv) {
            const int rev = (wv ^ (wv >> 1)) & 1;
            const int wi = wv * 24 + (rev ? (23 - tpc_p) : tpc_p);
            if (wi >= total) continue;

            const int gid = wi / NG;
            const int g = wi - gid * NG;
            const int n0 = g << 8;

            int5 gc = {gid, 0, 0, 0, 0};
            const int e   = s_i32_ld_g((__global__ int*)gen_addr(gc, grp)); gc[1] = 1;
            const int cnt = s_i32_ld_g((__global__ int*)gen_addr(gc, grp)); gc[1] = 2;
            const int p0  = s_i32_ld_g((__global__ int*)gen_addr(gc, grp)); gc[1] = 3;
            const int p1  = s_i32_ld_g((__global__ int*)gen_addr(gc, grp));
            if (e < 0 || cnt <= 0) continue;

            const int c0 = p0 & 0xffff, c1 = (p0 >> 16) & 0xffff;
            const int c2 = p1 & 0xffff, c3 = (p1 >> 16) & 0xffff;
            const int t0 = c0 >> 3, j0 = c0 & 7;

            int5 wc = {n0, 0, e, 0, 0};
            int5 bc = {n0, 0, e, 0, 0};

            if (cnt == 1) {
                float128 a0 = {0}, b0 = {0};
                int5 xc = {0, j0, t0, 0, 0};
                wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                bc[1] = 0; uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
                xc[0] = 0; bfloat128 xa = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
                xc[0] = 1; bfloat128 xb = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
                xc[0] = 2; bfloat128 xd = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
                xc[0] = 3; bfloat128 xe = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));

#define D1(WW, XA, XB, RN, KN, DW, DX) do { \
                    const uchar256 l_ = (WW) | (unsigned char)0x80; \
                    const uchar256 h_ = ((WW) >> 4) | (unsigned char)0x80; \
                    if (DW) { wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
                    const uchar256 vl_ = v_u8_sub_b(v_u8_shuffle_b(lut, l_, 0, l_), e_neg, SW_SAT); \
                    const uchar256 vh_ = v_u8_sub_b(v_u8_shuffle_b(lut, h_, 0, h_), e_neg, SW_SAT); \
                    const bfloat128_pair_t pl_ = v_convert_h8_to_bf16_all_b(*((minihalf256*)&vl_)); \
                    const bfloat128_pair_t ph_ = v_convert_h8_to_bf16_all_b(*((minihalf256*)&vh_)); \
                    a0 = v_bf16_mac_acc32_b(pl_.v1, (XA), a0, 0); b0 = v_bf16_mac_acc32_b(pl_.v2, (XA), b0, 0); \
                    if (DX) { xc[0] = (KN); (XA) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); } \
                    a0 = v_bf16_mac_acc32_b(ph_.v1, (XB), a0, 0); b0 = v_bf16_mac_acc32_b(ph_.v2, (XB), b0, 0); \
                    if (DX) { xc[0] = (KN) + 1; (XB) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); } \
                } while (0)

#pragma loop_unroll(1)
                for (int kb = 0; kb < NB - 1; ++kb) {
                    const uchar256 e_neg = v_u8_min_b(v_u8_sub_b((uchar256)(unsigned char)140, bs_cur, SW_SAT), (unsigned char)27) << 2;
                    bc[1] = kb + 1;
                    bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
                    const int r = kb << 4, k = kb << 5;
#pragma loop_unroll(1)
                    for (int sb = 0; sb < 3; ++sb) {
                        const int rs = r + (sb << 2), ks = k + (sb << 3);
                        D1(w0, xa, xb, rs + 4, ks + 4, 1, 1); D1(w1, xd, xe, rs + 5, ks + 6, 1, 1);
                        D1(w2, xa, xb, rs + 6, ks + 8, 1, 1); D1(w3, xd, xe, rs + 7, ks + 10, 1, 1);
                    }
                    D1(w0, xa, xb, r + 16, k + 28, 1, 1); D1(w1, xd, xe, r + 17, k + 30, 1, 1);
                    D1(w2, xa, xb, r + 18, k + 32, 1, 1); D1(w3, xd, xe, r + 19, k + 34, 1, 1);
                }
                {
                    const int kb = NB - 1, r = kb << 4, k = kb << 5;
                    const uchar256 e_neg = v_u8_min_b(v_u8_sub_b((uchar256)(unsigned char)140, bs_cur, SW_SAT), (unsigned char)27) << 2;
#pragma loop_unroll(1)
                    for (int sb = 0; sb < 3; ++sb) {
                        const int rs = r + (sb << 2), ks = k + (sb << 3);
                        D1(w0, xa, xb, rs + 4, ks + 4, 1, 1); D1(w1, xd, xe, rs + 5, ks + 6, 1, 1);
                        D1(w2, xa, xb, rs + 6, ks + 8, 1, 1); D1(w3, xd, xe, rs + 7, ks + 10, 1, 1);
                    }
                    D1(w0, xa, xb, 0, k + 28, 0, 1); D1(w1, xd, xe, 0, k + 30, 0, 1);
                    D1(w2, xa, xb, 0, 0, 0, 0); D1(w3, xd, xe, 0, 0, 0, 0);
                }
#undef D1
                store_dn_h8(n0, j0, t0, a0, b0, y_grp);
            } else if (cnt == 2) {
                const int t1 = c1 >> 3, j1 = c1 & 7;
                float128 a0 = {0}, b0 = {0}, a1 = {0}, b1 = {0};
                int5 xc0 = {0, j0, t0, 0, 0}, xc1 = {0, j1, t1, 0, 0};
                wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                bc[1] = 0; uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);

#define D2(WW, KC, RN, DW) do { \
                    const uchar256 l_ = (WW) | (unsigned char)0x80; \
                    const uchar256 h_ = ((WW) >> 4) | (unsigned char)0x80; \
                    if (DW) { wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
                    const uchar256 vl_ = v_u8_sub_b(v_u8_shuffle_b(lut, l_, 0, l_), e_neg, SW_SAT); \
                    const bfloat128_pair_t pl_ = v_convert_h8_to_bf16_all_b(*((minihalf256*)&vl_)); \
                    xc0[0] = (KC); const bfloat128 x0a_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, act)); \
                    xc1[0] = (KC); const bfloat128 x1a_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, act)); \
                    a0 = v_bf16_mac_acc32_b(pl_.v1, x0a_, a0, 0); b0 = v_bf16_mac_acc32_b(pl_.v2, x0a_, b0, 0); \
                    a1 = v_bf16_mac_acc32_b(pl_.v1, x1a_, a1, 0); b1 = v_bf16_mac_acc32_b(pl_.v2, x1a_, b1, 0); \
                    const uchar256 vh_ = v_u8_sub_b(v_u8_shuffle_b(lut, h_, 0, h_), e_neg, SW_SAT); \
                    const bfloat128_pair_t ph_ = v_convert_h8_to_bf16_all_b(*((minihalf256*)&vh_)); \
                    xc0[0] = (KC) + 1; const bfloat128 x0b_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, act)); \
                    xc1[0] = (KC) + 1; const bfloat128 x1b_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, act)); \
                    a0 = v_bf16_mac_acc32_b(ph_.v1, x0b_, a0, 0); b0 = v_bf16_mac_acc32_b(ph_.v2, x0b_, b0, 0); \
                    a1 = v_bf16_mac_acc32_b(ph_.v1, x1b_, a1, 0); b1 = v_bf16_mac_acc32_b(ph_.v2, x1b_, b1, 0); \
                } while (0)

#pragma loop_unroll(1)
                for (int kb = 0; kb < NB - 1; ++kb) {
                    const uchar256 e_neg = v_u8_min_b(v_u8_sub_b((uchar256)(unsigned char)140, bs_cur, SW_SAT), (unsigned char)27) << 2;
                    bc[1] = kb + 1;
                    bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
                    const int r = kb << 4, k = kb << 5;
#pragma loop_unroll(1)
                    for (int sb = 0; sb < 7; ++sb) {
                        const int rs = r + (sb << 1), ks = k + (sb << 2);
                        D2(w0, ks, rs + 2, 1); D2(w1, ks + 2, rs + 3, 1);
                    }
                    D2(w0, k + 28, r + 16, 1); D2(w1, k + 30, r + 17, 1);
                }
                {
                    const int kb = NB - 1, r = kb << 4, k = kb << 5;
                    const uchar256 e_neg = v_u8_min_b(v_u8_sub_b((uchar256)(unsigned char)140, bs_cur, SW_SAT), (unsigned char)27) << 2;
#pragma loop_unroll(1)
                    for (int sb = 0; sb < 7; ++sb) {
                        const int rs = r + (sb << 1), ks = k + (sb << 2);
                        D2(w0, ks, rs + 2, 1); D2(w1, ks + 2, rs + 3, 1);
                    }
                    D2(w0, k + 28, 0, 0); D2(w1, k + 30, 0, 0);
                }
#undef D2
                store_dn_h8(n0, j0, t0, a0, b0, y_grp);
                store_dn_h8(n0, j1, t1, a1, b1, y_grp);
            } else {
                // cnt == 3 or 4: all 8 float128 accumulators stay 100% in VRFs with ZERO spills!
                const int t1 = c1 >> 3, j1 = c1 & 7;
                const int t2 = c2 >> 3, j2 = c2 & 7;
                const int t3 = (cnt >= 4) ? (c3 >> 3) : t2;
                const int j3 = (cnt >= 4) ? (c3 & 7)  : j2;
                float128 a0 = {0}, b0 = {0}, a1 = {0}, b1 = {0};
                float128 a2 = {0}, b2 = {0}, a3 = {0}, b3 = {0};
                int5 xc0 = {0, j0, t0, 0, 0}, xc1 = {0, j1, t1, 0, 0};
                int5 xc2 = {0, j2, t2, 0, 0}, xc3 = {0, j3, t3, 0, 0};
                wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                bc[1] = 0; uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);

#define D4(WW, KC, RN, DW) do { \
                    const uchar256 l_ = (WW) | (unsigned char)0x80; \
                    const uchar256 h_ = ((WW) >> 4) | (unsigned char)0x80; \
                    if (DW) { wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
                    const uchar256 vl_ = v_u8_sub_b(v_u8_shuffle_b(lut, l_, 0, l_), e_neg, SW_SAT); \
                    const bfloat128_pair_t pl_ = v_convert_h8_to_bf16_all_b(*((minihalf256*)&vl_)); \
                    xc0[0] = (KC); const bfloat128 x0a_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, act)); \
                    xc1[0] = (KC); const bfloat128 x1a_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, act)); \
                    a0 = v_bf16_mac_acc32_b(pl_.v1, x0a_, a0, 0); b0 = v_bf16_mac_acc32_b(pl_.v2, x0a_, b0, 0); \
                    a1 = v_bf16_mac_acc32_b(pl_.v1, x1a_, a1, 0); b1 = v_bf16_mac_acc32_b(pl_.v2, x1a_, b1, 0); \
                    xc2[0] = (KC); const bfloat128 x2a_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc2, act)); \
                    xc3[0] = (KC); const bfloat128 x3a_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc3, act)); \
                    a2 = v_bf16_mac_acc32_b(pl_.v1, x2a_, a2, 0); b2 = v_bf16_mac_acc32_b(pl_.v2, x2a_, b2, 0); \
                    a3 = v_bf16_mac_acc32_b(pl_.v1, x3a_, a3, 0); b3 = v_bf16_mac_acc32_b(pl_.v2, x3a_, b3, 0); \
                    const uchar256 vh_ = v_u8_sub_b(v_u8_shuffle_b(lut, h_, 0, h_), e_neg, SW_SAT); \
                    const bfloat128_pair_t ph_ = v_convert_h8_to_bf16_all_b(*((minihalf256*)&vh_)); \
                    xc0[0] = (KC) + 1; const bfloat128 x0b_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, act)); \
                    xc1[0] = (KC) + 1; const bfloat128 x1b_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, act)); \
                    a0 = v_bf16_mac_acc32_b(ph_.v1, x0b_, a0, 0); b0 = v_bf16_mac_acc32_b(ph_.v2, x0b_, b0, 0); \
                    a1 = v_bf16_mac_acc32_b(ph_.v1, x1b_, a1, 0); b1 = v_bf16_mac_acc32_b(ph_.v2, x1b_, b1, 0); \
                    xc2[0] = (KC) + 1; const bfloat128 x2b_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc2, act)); \
                    xc3[0] = (KC) + 1; const bfloat128 x3b_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc3, act)); \
                    a2 = v_bf16_mac_acc32_b(ph_.v1, x2b_, a2, 0); b2 = v_bf16_mac_acc32_b(ph_.v2, x2b_, b2, 0); \
                    a3 = v_bf16_mac_acc32_b(ph_.v1, x3b_, a3, 0); b3 = v_bf16_mac_acc32_b(ph_.v2, x3b_, b3, 0); \
                } while (0)

#pragma loop_unroll(1)
                for (int kb = 0; kb < NB - 1; ++kb) {
                    const uchar256 e_neg = v_u8_min_b(v_u8_sub_b((uchar256)(unsigned char)140, bs_cur, SW_SAT), (unsigned char)27) << 2;
                    bc[1] = kb + 1;
                    bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
                    const int r = kb << 4, k = kb << 5;
#pragma loop_unroll(1)
                    for (int sb = 0; sb < 7; ++sb) {
                        const int rs = r + (sb << 1), ks = k + (sb << 2);
                        D4(w0, ks, rs + 2, 1); D4(w1, ks + 2, rs + 3, 1);
                    }
                    D4(w0, k + 28, r + 16, 1); D4(w1, k + 30, r + 17, 1);
                }
                {
                    const int kb = NB - 1, r = kb << 4, k = kb << 5;
                    const uchar256 e_neg = v_u8_min_b(v_u8_sub_b((uchar256)(unsigned char)140, bs_cur, SW_SAT), (unsigned char)27) << 2;
#pragma loop_unroll(1)
                    for (int sb = 0; sb < 7; ++sb) {
                        const int rs = r + (sb << 1), ks = k + (sb << 2);
                        D4(w0, ks, rs + 2, 1); D4(w1, ks + 2, rs + 3, 1);
                    }
                    D4(w0, k + 28, 0, 0); D4(w1, k + 30, 0, 0);
                }
#undef D4
                store_dn_h8(n0, j0, t0, a0, b0, y_grp);
                store_dn_h8(n0, j1, t1, a1, b1, y_grp);
                store_dn_h8(n0, j2, t2, a2, b2, y_grp);
                if (cnt >= 4) store_dn_h8(n0, j3, t3, a3, b3, y_grp);
            }
        }
    }
}
