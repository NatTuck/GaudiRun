// DSV4.1f Zero-Spill Grouped Routed Per-Channel FP8_143 Down Projection.
// For promoted HBM FP8_143 layers when dispatched via grouped TPC fallback (zero VLM spills).
//
// Tensors (TPC dim 0 fastest):
//   act     bf16 [F, J, T_glob]
//   grp     i32  [G_max, 4]
//   meta    i32  [64]
//   w       u8   [H, F, E_loc]    (FP8_143, 256-col interleaved)
//   c_scale bf16 [H, E_loc]       (256-col interleaved per-channel scale from mxfp4_chan_scale)
//   y_grp   bf16 [H, J, T_glob]
// Index space: [24].
#include "g2m_math_gaudi2.h"

static inline void store_f8_dn(int n0, int j, int t, float128 a, float128 b,
                               float64_pair_t cs_a, float64_pair_t cs_b, tensor y_grp) {
    float64_pair_t ra, rb;
    ra.v1 = a.v1 * cs_a.v1; ra.v2 = a.v2 * cs_a.v2;
    rb.v1 = b.v1 * cs_b.v1; rb.v2 = b.v2 * cs_b.v2;
    int5 oc = {n0, j, t, 0, 0};
    v_bf16_st_tnsr(oc, y_grp, v_convert_f32_to_bf16_all_b(ra));
    oc[0] = n0 + 128;
    v_bf16_st_tnsr(oc, y_grp, v_convert_f32_to_bf16_all_b(rb));
}

void main(tensor act, tensor grp, tensor meta, tensor w, tensor c_scale, tensor y_grp)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(w, 0) >> 8;  // 20
    const int K = get_dim_size(w, 1);        // 2304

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

            int5 csc = {n0, e, 0, 0, 0};
            const float64_pair_t sa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(csc, c_scale, SW_L0CS));
            csc[0] = n0 + 128;
            const float64_pair_t sb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(csc, c_scale, SW_L0CS));
            const float64_pair_t cs_a = g2m_nat_to_eo(sa.v1, sb.v1);
            const float64_pair_t cs_b = g2m_nat_to_eo(sa.v2, sb.v2);

            const int c0 = p0 & 0xffff, c1 = (p0 >> 16) & 0xffff;
            const int c2 = p1 & 0xffff, c3 = (p1 >> 16) & 0xffff;
            const int t0 = c0 >> 3, j0 = c0 & 7;
            int5 wc = {n0, 0, e, 0, 0};

            if (cnt == 1) {
                float128 a0 = {0}, b0 = {0};
                int5 xc = {0, j0, t0, 0, 0};
                wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                xc[0] = 0; bfloat128 x0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
                xc[0] = 1; bfloat128 x1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
                xc[0] = 2; bfloat128 x2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
                xc[0] = 3; bfloat128 x3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
#define FVD1_STEP4(KB, DL) do { \
                    const bfloat128_pair_t p0_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w0)); \
                    const bfloat128_pair_t p1_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w1)); \
                    const bfloat128_pair_t p2_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w2)); \
                    const bfloat128_pair_t p3_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w3)); \
                    if (DL) { \
                        wc[1] = (KB) + 4; w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                        wc[1] = (KB) + 5; w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                        wc[1] = (KB) + 6; w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                        wc[1] = (KB) + 7; w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                    } \
                    a0 = v_bf16_mac_acc32_b(p0_.v1, x0, a0, 0); b0 = v_bf16_mac_acc32_b(p0_.v2, x0, b0, 0); \
                    if (DL) { xc[0] = (KB) + 4; x0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); } \
                    a0 = v_bf16_mac_acc32_b(p1_.v1, x1, a0, 0); b0 = v_bf16_mac_acc32_b(p1_.v2, x1, b0, 0); \
                    if (DL) { xc[0] = (KB) + 5; x1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); } \
                    a0 = v_bf16_mac_acc32_b(p2_.v1, x2, a0, 0); b0 = v_bf16_mac_acc32_b(p2_.v2, x2, b0, 0); \
                    if (DL) { xc[0] = (KB) + 6; x2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); } \
                    a0 = v_bf16_mac_acc32_b(p3_.v1, x3, a0, 0); b0 = v_bf16_mac_acc32_b(p3_.v2, x3, b0, 0); \
                    if (DL) { xc[0] = (KB) + 7; x3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); } \
                } while (0)
#pragma loop_unroll(1)
                for (int k = 0; k < K - 4; k += 4) {
                    FVD1_STEP4(k, 1);
                }
                FVD1_STEP4(0, 0);
#undef FVD1_STEP4
                store_f8_dn(n0, j0, t0, a0, b0, cs_a, cs_b, y_grp);
            } else if (cnt == 2) {
                const int t1 = c1 >> 3, j1 = c1 & 7;
                float128 a0 = {0}, b0 = {0}, a1 = {0}, b1 = {0};
                int5 xc0 = {0, j0, t0, 0, 0}, xc1 = {0, j1, t1, 0, 0};
                wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                xc0[0] = 0; bfloat128 x00 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, act));
                xc0[0] = 1; bfloat128 x01 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, act));
                xc0[0] = 2; bfloat128 x02 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, act));
                xc0[0] = 3; bfloat128 x03 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, act));
                xc1[0] = 0; bfloat128 x10 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, act));
                xc1[0] = 1; bfloat128 x11 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, act));
                xc1[0] = 2; bfloat128 x12 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, act));
                xc1[0] = 3; bfloat128 x13 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, act));
#define FVD2_STEP2(WA, WB, XA0, XA1, XB0, XB1, KNA, KNB, DL) do { \
                    const bfloat128_pair_t pa_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&(WA))); \
                    const bfloat128_pair_t pb_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&(WB))); \
                    if (DL) { \
                        wc[1] = (KNA); (WA) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                        wc[1] = (KNB); (WB) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                    } \
                    a0 = v_bf16_mac_acc32_b(pa_.v1, (XA0), a0, 0); b0 = v_bf16_mac_acc32_b(pa_.v2, (XA0), b0, 0); \
                    if (DL) { xc0[0] = (KNA); (XA0) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, act)); } \
                    a1 = v_bf16_mac_acc32_b(pa_.v1, (XA1), a1, 0); b1 = v_bf16_mac_acc32_b(pa_.v2, (XA1), b1, 0); \
                    if (DL) { xc1[0] = (KNA); (XA1) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, act)); } \
                    a0 = v_bf16_mac_acc32_b(pb_.v1, (XB0), a0, 0); b0 = v_bf16_mac_acc32_b(pb_.v2, (XB0), b0, 0); \
                    if (DL) { xc0[0] = (KNB); (XB0) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, act)); } \
                    a1 = v_bf16_mac_acc32_b(pb_.v1, (XB1), a1, 0); b1 = v_bf16_mac_acc32_b(pb_.v2, (XB1), b1, 0); \
                    if (DL) { xc1[0] = (KNB); (XB1) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, act)); } \
                } while (0)
#pragma loop_unroll(1)
                for (int k = 0; k < K - 4; k += 4) {
                    FVD2_STEP2(w0, w1, x00, x10, x01, x11, k + 4, k + 5, 1);
                    FVD2_STEP2(w2, w3, x02, x12, x03, x13, k + 6, k + 7, 1);
                }
                FVD2_STEP2(w0, w1, x00, x10, x01, x11, 0, 0, 0);
                FVD2_STEP2(w2, w3, x02, x12, x03, x13, 0, 0, 0);
#undef FVD2_STEP2
                store_f8_dn(n0, j0, t0, a0, b0, cs_a, cs_b, y_grp);
                store_f8_dn(n0, j1, t1, a1, b1, cs_a, cs_b, y_grp);
            } else {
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
                wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                bfloat128 x0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, act));
                bfloat128 x1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, act));
                bfloat128 x2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc2, act));
                bfloat128 x3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc3, act));
#define FVD4_STEP2(WA, WB, KX1, KX2, KWA, KWB, DLW, DLX1, DLX2) do { \
                    const bfloat128_pair_t pa_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&(WA))); \
                    const bfloat128_pair_t pb_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&(WB))); \
                    if (DLW) { \
                        wc[1] = (KWA); (WA) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                        wc[1] = (KWB); (WB) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                    } \
                    a0 = v_bf16_mac_acc32_b(pa_.v1, x0, a0, 0); b0 = v_bf16_mac_acc32_b(pa_.v2, x0, b0, 0); \
                    if (DLX1) { xc0[0] = (KX1); x0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, act)); } \
                    a1 = v_bf16_mac_acc32_b(pa_.v1, x1, a1, 0); b1 = v_bf16_mac_acc32_b(pa_.v2, x1, b1, 0); \
                    if (DLX1) { xc1[0] = (KX1); x1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, act)); } \
                    a2 = v_bf16_mac_acc32_b(pa_.v1, x2, a2, 0); b2 = v_bf16_mac_acc32_b(pa_.v2, x2, b2, 0); \
                    if (DLX1) { xc2[0] = (KX1); x2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc2, act)); } \
                    a3 = v_bf16_mac_acc32_b(pa_.v1, x3, a3, 0); b3 = v_bf16_mac_acc32_b(pa_.v2, x3, b3, 0); \
                    if (DLX1) { xc3[0] = (KX1); x3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc3, act)); } \
                    a0 = v_bf16_mac_acc32_b(pb_.v1, x0, a0, 0); b0 = v_bf16_mac_acc32_b(pb_.v2, x0, b0, 0); \
                    if (DLX2) { xc0[0] = (KX2); x0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, act)); } \
                    a1 = v_bf16_mac_acc32_b(pb_.v1, x1, a1, 0); b1 = v_bf16_mac_acc32_b(pb_.v2, x1, b1, 0); \
                    if (DLX2) { xc1[0] = (KX2); x1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, act)); } \
                    a2 = v_bf16_mac_acc32_b(pb_.v1, x2, a2, 0); b2 = v_bf16_mac_acc32_b(pb_.v2, x2, b2, 0); \
                    if (DLX2) { xc2[0] = (KX2); x2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc2, act)); } \
                    a3 = v_bf16_mac_acc32_b(pb_.v1, x3, a3, 0); b3 = v_bf16_mac_acc32_b(pb_.v2, x3, b3, 0); \
                    if (DLX2) { xc3[0] = (KX2); x3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc3, act)); } \
                } while (0)
#pragma loop_unroll(1)
                for (int k = 0; k < K - 4; k += 4) {
                    FVD4_STEP2(w0, w1, k + 1, k + 2, k + 4, k + 5, 1, 1, 1);
                    FVD4_STEP2(w2, w3, k + 3, k + 4, k + 6, k + 7, 1, 1, 1);
                }
                FVD4_STEP2(w0, w1, K - 3, K - 2, 0, 0, 0, 1, 1);
                FVD4_STEP2(w2, w3, K - 1, 0, 0, 0, 0, 1, 0);
#undef FVD4_STEP2
                store_f8_dn(n0, j0, t0, a0, b0, cs_a, cs_b, y_grp);
                store_f8_dn(n0, j1, t1, a1, b1, cs_a, cs_b, y_grp);
                store_f8_dn(n0, j2, t2, a2, b2, cs_a, cs_b, y_grp);
                if (cnt >= 4) store_f8_dn(n0, j3, t3, a3, b3, cs_a, cs_b, y_grp);
            }
        }
    }
}
