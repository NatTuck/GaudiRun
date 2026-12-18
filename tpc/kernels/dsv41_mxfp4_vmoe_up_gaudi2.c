// DSV4.1f Zero-Spill Grouped Multi-Stream Routed MXFP4 Gate+Up + Clamped SwiGLU * top_w.
// Uses Thue-Morse paired-snake 24-TPC dynamic mapping and lossless 7-op shuffle.u8 + sub.u8 -> FP8_152 unpack!
// Zero G2M_MXFP4_UNPACK_ASH, zero E8M0 block scaling, zero * 64.0f, ZERO VLM spills (all cnt=1..4 in VRFs)!
//
// Tensors (TPC dim 0 fastest):
//   x      bf16 [K, T_glob]          (K = 5120)
//   grp    i32  [G_max, 4]           (0=e, 1=cnt, 2=tj0|(tj1<<16), 3=tj2|(tj3<<16); tj=(t<<3)|j)
//   meta   i32  [64]                 (meta[0] = num_groups)
//   top_w  f32  [J, T_glob]          (routing weights)
//   w      u8   [2F, K/2, E_loc]     (2F = 4608, K/2 = 2560; even=gate, odd=up)
//   bs     u8   [2F, K/32, E_loc]    (E8M0 block-32 scales, all in [115..127] -> etop_u8=140 gives 1.0x exact!)
//   act    bf16 [F, J, T_glob]       (F = 2304)
// Index space: [24]. Params: limit (10.0f).
#include "g2m_math_gaudi2.h"

static inline bfloat128 fp4_swiglu_h8(float128 g, float128 u, float limit, float tw_s) {
    const float64 ge = v_f32_min_b(g.v1, limit);
    const float64 go = v_f32_min_b(g.v2, limit);
    const float64 ue = v_f32_min_b(v_f32_max_b(u.v1, -limit), limit);
    const float64 uo = v_f32_min_b(v_f32_max_b(u.v2, -limit), limit);
    float64_pair_t p;
    p.v1 = ((ge * g2m_sigmoid(ge)) * ue) * tw_s;
    p.v2 = ((go * g2m_sigmoid(go)) * uo) * tw_s;
    return v_convert_f32_to_bf16_all_b(p);
}

void main(tensor x, tensor grp, tensor meta, tensor top_w, tensor w, tensor bs, tensor act, float limit)
{
    const int64 l4 = (int64)read_lane_id_4b_b() & 3;
    uint64 lut32 = v_u32_sel_eq_i32_b(l4, 0, 0x72706c00u, (uint64)0xfaf8f6f4u);
    lut32 = v_u32_sel_eq_i32_b(l4, 1, 0x7a787674u, lut32);
    lut32 = v_u32_sel_eq_i32_b(l4, 2, 0xf2f0ec00u, lut32);
    const uchar256 lut = *((uchar256*)&lut32);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(w, 0) >> 8;  // 18
    const int K = get_dim_size(w, 1) * 2;    // 5120
    const int NB = K >> 5;                   // 160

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
                int5 twc = {j0, t0, 0, 0, 0};
                const float tw0 = s_f32_ld_g((__global__ float*)gen_addr(twc, top_w));
                float128 g0 = {0}, u0 = {0};
                int5 xc = {0, t0, 0, 0, 0};
                wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                bc[1] = 0; uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
                xc[0] = 0; bfloat128 xa = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
                xc[0] = 1; bfloat128 xb = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
                xc[0] = 2; bfloat128 xd = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
                xc[0] = 3; bfloat128 xe = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));

#define U1(WW, XA, XB, RN, KN, DW, DX) do { \
                    const uchar256 l_ = (WW) | (unsigned char)0x80; \
                    const uchar256 h_ = ((WW) >> 4) | (unsigned char)0x80; \
                    if (DW) { wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
                    const uchar256 vl_ = v_u8_sub_b(v_u8_shuffle_b(lut, l_, 0, l_), e_neg, SW_SAT); \
                    const uchar256 vh_ = v_u8_sub_b(v_u8_shuffle_b(lut, h_, 0, h_), e_neg, SW_SAT); \
                    const bfloat128_pair_t pl_ = v_convert_h8_to_bf16_all_b(*((minihalf256*)&vl_)); \
                    const bfloat128_pair_t ph_ = v_convert_h8_to_bf16_all_b(*((minihalf256*)&vh_)); \
                    g0 = v_bf16_mac_acc32_b(pl_.v1, (XA), g0, 0); u0 = v_bf16_mac_acc32_b(pl_.v2, (XA), u0, 0); \
                    if (DX) { xc[0] = (KN); (XA) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); } \
                    g0 = v_bf16_mac_acc32_b(ph_.v1, (XB), g0, 0); u0 = v_bf16_mac_acc32_b(ph_.v2, (XB), u0, 0); \
                    if (DX) { xc[0] = (KN) + 1; (XB) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); } \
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
                        U1(w0, xa, xb, rs + 4, ks + 4, 1, 1); U1(w1, xd, xe, rs + 5, ks + 6, 1, 1);
                        U1(w2, xa, xb, rs + 6, ks + 8, 1, 1); U1(w3, xd, xe, rs + 7, ks + 10, 1, 1);
                    }
                    U1(w0, xa, xb, r + 16, k + 28, 1, 1); U1(w1, xd, xe, r + 17, k + 30, 1, 1);
                    U1(w2, xa, xb, r + 18, k + 32, 1, 1); U1(w3, xd, xe, r + 19, k + 34, 1, 1);
                }
                {
                    const int kb = NB - 1, r = kb << 4, k = kb << 5;
                    const uchar256 e_neg = v_u8_min_b(v_u8_sub_b((uchar256)(unsigned char)140, bs_cur, SW_SAT), (unsigned char)27) << 2;
#pragma loop_unroll(1)
                    for (int sb = 0; sb < 3; ++sb) {
                        const int rs = r + (sb << 2), ks = k + (sb << 3);
                        U1(w0, xa, xb, rs + 4, ks + 4, 1, 1); U1(w1, xd, xe, rs + 5, ks + 6, 1, 1);
                        U1(w2, xa, xb, rs + 6, ks + 8, 1, 1); U1(w3, xd, xe, rs + 7, ks + 10, 1, 1);
                    }
                    U1(w0, xa, xb, 0, k + 28, 0, 1); U1(w1, xd, xe, 0, k + 30, 0, 1);
                    U1(w2, xa, xb, 0, 0, 0, 0); U1(w3, xd, xe, 0, 0, 0, 0);
                }
#undef U1
                int5 oc = {n0 >> 1, j0, t0, 0, 0};
                v_bf16_st_tnsr(oc, act, fp4_swiglu_h8(g0, u0, limit, tw0));
            } else if (cnt == 2) {
                const int t1 = c1 >> 3, j1 = c1 & 7;
                int5 twc0 = {j0, t0, 0, 0, 0}, twc1 = {j1, t1, 0, 0, 0};
                const float tw0 = s_f32_ld_g((__global__ float*)gen_addr(twc0, top_w));
                const float tw1 = s_f32_ld_g((__global__ float*)gen_addr(twc1, top_w));
                float128 g0 = {0}, u0 = {0}, g1 = {0}, u1 = {0};
                int5 xc0 = {0, t0, 0, 0, 0}, xc1 = {0, t1, 0, 0, 0};
                wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                bc[1] = 0; uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);

#define U2(WW, KC, RN, DW) do { \
                    const uchar256 l_ = (WW) | (unsigned char)0x80; \
                    const uchar256 h_ = ((WW) >> 4) | (unsigned char)0x80; \
                    if (DW) { wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
                    const uchar256 vl_ = v_u8_sub_b(v_u8_shuffle_b(lut, l_, 0, l_), e_neg, SW_SAT); \
                    const bfloat128_pair_t pl_ = v_convert_h8_to_bf16_all_b(*((minihalf256*)&vl_)); \
                    xc0[0] = (KC); const bfloat128 a0_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x)); \
                    xc1[0] = (KC); const bfloat128 a1_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x)); \
                    g0 = v_bf16_mac_acc32_b(pl_.v1, a0_, g0, 0); u0 = v_bf16_mac_acc32_b(pl_.v2, a0_, u0, 0); \
                    g1 = v_bf16_mac_acc32_b(pl_.v1, a1_, g1, 0); u1 = v_bf16_mac_acc32_b(pl_.v2, a1_, u1, 0); \
                    const uchar256 vh_ = v_u8_sub_b(v_u8_shuffle_b(lut, h_, 0, h_), e_neg, SW_SAT); \
                    const bfloat128_pair_t ph_ = v_convert_h8_to_bf16_all_b(*((minihalf256*)&vh_)); \
                    xc0[0] = (KC) + 1; const bfloat128 b0_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x)); \
                    xc1[0] = (KC) + 1; const bfloat128 b1_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x)); \
                    g0 = v_bf16_mac_acc32_b(ph_.v1, b0_, g0, 0); u0 = v_bf16_mac_acc32_b(ph_.v2, b0_, u0, 0); \
                    g1 = v_bf16_mac_acc32_b(ph_.v1, b1_, g1, 0); u1 = v_bf16_mac_acc32_b(ph_.v2, b1_, u1, 0); \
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
                        U2(w0, ks, rs + 2, 1); U2(w1, ks + 2, rs + 3, 1);
                    }
                    U2(w0, k + 28, r + 16, 1); U2(w1, k + 30, r + 17, 1);
                }
                {
                    const int kb = NB - 1, r = kb << 4, k = kb << 5;
                    const uchar256 e_neg = v_u8_min_b(v_u8_sub_b((uchar256)(unsigned char)140, bs_cur, SW_SAT), (unsigned char)27) << 2;
#pragma loop_unroll(1)
                    for (int sb = 0; sb < 7; ++sb) {
                        const int rs = r + (sb << 1), ks = k + (sb << 2);
                        U2(w0, ks, rs + 2, 1); U2(w1, ks + 2, rs + 3, 1);
                    }
                    U2(w0, k + 28, 0, 0); U2(w1, k + 30, 0, 0);
                }
#undef U2
                int5 oc = {n0 >> 1, j0, t0, 0, 0};
                v_bf16_st_tnsr(oc, act, fp4_swiglu_h8(g0, u0, limit, tw0));
                oc[1] = j1; oc[2] = t1;
                v_bf16_st_tnsr(oc, act, fp4_swiglu_h8(g1, u1, limit, tw1));
            } else {
                // cnt == 3 or 4: all 8 float128 accumulators stay 100% in VRFs with ZERO spills!
                const int t1 = c1 >> 3, j1 = c1 & 7;
                const int t2 = c2 >> 3, j2 = c2 & 7;
                const int t3 = (cnt >= 4) ? (c3 >> 3) : t2;
                const int j3 = (cnt >= 4) ? (c3 & 7)  : j2;
                int5 twc0 = {j0, t0, 0, 0, 0}, twc1 = {j1, t1, 0, 0, 0};
                int5 twc2 = {j2, t2, 0, 0, 0}, twc3 = {j3, t3, 0, 0, 0};
                const float tw0 = s_f32_ld_g((__global__ float*)gen_addr(twc0, top_w));
                const float tw1 = s_f32_ld_g((__global__ float*)gen_addr(twc1, top_w));
                const float tw2 = s_f32_ld_g((__global__ float*)gen_addr(twc2, top_w));
                const float tw3 = s_f32_ld_g((__global__ float*)gen_addr(twc3, top_w));
                float128 g0 = {0}, u0 = {0}, g1 = {0}, u1 = {0};
                float128 g2 = {0}, u2 = {0}, g3 = {0}, u3 = {0};
                int5 xc0 = {0, t0, 0, 0, 0}, xc1 = {0, t1, 0, 0, 0};
                int5 xc2 = {0, t2, 0, 0, 0}, xc3 = {0, t3, 0, 0, 0};
                wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                bc[1] = 0; uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);

#define U4(WW, KC, RN, DW) do { \
                    const uchar256 l_ = (WW) | (unsigned char)0x80; \
                    const uchar256 h_ = ((WW) >> 4) | (unsigned char)0x80; \
                    if (DW) { wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
                    const uchar256 vl_ = v_u8_sub_b(v_u8_shuffle_b(lut, l_, 0, l_), e_neg, SW_SAT); \
                    const bfloat128_pair_t pl_ = v_convert_h8_to_bf16_all_b(*((minihalf256*)&vl_)); \
                    xc0[0] = (KC); const bfloat128 a0_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x)); \
                    xc1[0] = (KC); const bfloat128 a1_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x)); \
                    g0 = v_bf16_mac_acc32_b(pl_.v1, a0_, g0, 0); u0 = v_bf16_mac_acc32_b(pl_.v2, a0_, u0, 0); \
                    g1 = v_bf16_mac_acc32_b(pl_.v1, a1_, g1, 0); u1 = v_bf16_mac_acc32_b(pl_.v2, a1_, u1, 0); \
                    xc2[0] = (KC); const bfloat128 a2_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc2, x)); \
                    xc3[0] = (KC); const bfloat128 a3_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc3, x)); \
                    g2 = v_bf16_mac_acc32_b(pl_.v1, a2_, g2, 0); u2 = v_bf16_mac_acc32_b(pl_.v2, a2_, u2, 0); \
                    g3 = v_bf16_mac_acc32_b(pl_.v1, a3_, g3, 0); u3 = v_bf16_mac_acc32_b(pl_.v2, a3_, u3, 0); \
                    const uchar256 vh_ = v_u8_sub_b(v_u8_shuffle_b(lut, h_, 0, h_), e_neg, SW_SAT); \
                    const bfloat128_pair_t ph_ = v_convert_h8_to_bf16_all_b(*((minihalf256*)&vh_)); \
                    xc0[0] = (KC) + 1; const bfloat128 b0_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x)); \
                    xc1[0] = (KC) + 1; const bfloat128 b1_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x)); \
                    g0 = v_bf16_mac_acc32_b(ph_.v1, b0_, g0, 0); u0 = v_bf16_mac_acc32_b(ph_.v2, b0_, u0, 0); \
                    g1 = v_bf16_mac_acc32_b(ph_.v1, b1_, g1, 0); u1 = v_bf16_mac_acc32_b(ph_.v2, b1_, u1, 0); \
                    xc2[0] = (KC) + 1; const bfloat128 b2_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc2, x)); \
                    xc3[0] = (KC) + 1; const bfloat128 b3_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc3, x)); \
                    g2 = v_bf16_mac_acc32_b(ph_.v1, b2_, g2, 0); u2 = v_bf16_mac_acc32_b(ph_.v2, b2_, u2, 0); \
                    g3 = v_bf16_mac_acc32_b(ph_.v1, b3_, g3, 0); u3 = v_bf16_mac_acc32_b(ph_.v2, b3_, u3, 0); \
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
                        U4(w0, ks, rs + 2, 1); U4(w1, ks + 2, rs + 3, 1);
                    }
                    U4(w0, k + 28, r + 16, 1); U4(w1, k + 30, r + 17, 1);
                }
                {
                    const int kb = NB - 1, r = kb << 4, k = kb << 5;
                    const uchar256 e_neg = v_u8_min_b(v_u8_sub_b((uchar256)(unsigned char)140, bs_cur, SW_SAT), (unsigned char)27) << 2;
#pragma loop_unroll(1)
                    for (int sb = 0; sb < 7; ++sb) {
                        const int rs = r + (sb << 1), ks = k + (sb << 2);
                        U4(w0, ks, rs + 2, 1); U4(w1, ks + 2, rs + 3, 1);
                    }
                    U4(w0, k + 28, 0, 0); U4(w1, k + 30, 0, 0);
                }
#undef U4
                int5 oc = {n0 >> 1, j0, t0, 0, 0};
                v_bf16_st_tnsr(oc, act, fp4_swiglu_h8(g0, u0, limit, tw0));
                oc[1] = j1; oc[2] = t1;
                v_bf16_st_tnsr(oc, act, fp4_swiglu_h8(g1, u1, limit, tw1));
                oc[1] = j2; oc[2] = t2;
                v_bf16_st_tnsr(oc, act, fp4_swiglu_h8(g2, u2, limit, tw2));
                if (cnt >= 4) {
                    oc[1] = j3; oc[2] = t3;
                    v_bf16_st_tnsr(oc, act, fp4_swiglu_h8(g3, u3, limit, tw3));
                }
            }
        }
    }
}
