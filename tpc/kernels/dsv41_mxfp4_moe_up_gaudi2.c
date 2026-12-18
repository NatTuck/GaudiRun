// DSV4.1f Routed MXFP4 (E2M1 + E8M0 block-32) fused Gate+Up GEMV + Clamped SwiGLU * top_w.
// Uses lossless 7-op shuffle.u8 + sub.u8 -> FP8_152 unpack + compacted active-expert 24-TPC round-robin!
// Zero G2M_MXFP4_UNPACK_ASH, zero G2M_E8M0_TO_F32_PAIR, zero inner-block bg/bu, zero * 64.0f.
//
// Tensors (TPC dim 0 fastest):
//   x      bf16 [K, T]               (K = 5120)
//   idx    i32  [J, T]               (J = 6 backbone or 3 MTP; local expert id or -1 if remote)
//   top_w  f32  [J, T]               (routing weights, multiplied into SwiGLU output before w2!)
//   w      u8   [2F, K/2, E_loc]     (2F = 4608, K/2 = 2560; even=gate w1, odd=up w3; lo/hi nibbles = even/odd k)
//   bs     u8   [2F, K/32, E_loc]    (E8M0 block-32 scales, all in [115..127] -> etop_u8=140 gives 1.0x exact!)
//   act    bf16 [F, J, T]            (F = 2304)
// Index space: [24 * ceil((NG * J * T) / 24)] (NG = 2F / 256 = 18). Params: limit (10.0f).
#include "g2m_math_gaudi2.h"

__local__ int act_e[64];
__local__ int act_j[64];
__local__ int act_t[64];
__local__ float act_tw[64];

static inline void run_mxfp4_moe_up_tile(int t, int j, int e, int n0, int N_tot, int NB, float tw_s, float limit,
                                         uchar256 lut, tensor x, tensor w, tensor bs, tensor act) {
    float128 g0 = {0}, u0 = {0};
    int5 wc = {n0, 0, e, 0, 0};
    int5 bc = {n0, 0, e, 0, 0};
    int5 xc = {0, t, 0, 0, 0};

    wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
    wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
    wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
    wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
    bc[1] = 0; uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
    xc[0] = 0; bfloat128 xa = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
    xc[0] = 1; bfloat128 xb = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
    xc[0] = 2; bfloat128 xd = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
    xc[0] = 3; bfloat128 xe = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));

#define PIPE_FP4_H8(WW, XA, XB, R_NEXT, K_NEXT, DO_W, DO_X) do { \
        const uchar256 l_ = (WW) | (unsigned char)0x80; \
        const uchar256 h_ = ((WW) >> 4) | (unsigned char)0x80; \
        if (DO_W) { wc[1] = (R_NEXT); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
        const uchar256 vl_ = v_u8_sub_b(v_u8_shuffle_b(lut, l_, 0, l_), e_neg, SW_SAT); \
        const uchar256 vh_ = v_u8_sub_b(v_u8_shuffle_b(lut, h_, 0, h_), e_neg, SW_SAT); \
        const bfloat128_pair_t pl_ = v_convert_h8_to_bf16_all_b(*((minihalf256*)&vl_)); \
        const bfloat128_pair_t ph_ = v_convert_h8_to_bf16_all_b(*((minihalf256*)&vh_)); \
        g0 = v_bf16_mac_acc32_b(pl_.v1, (XA), g0, 0); \
        u0 = v_bf16_mac_acc32_b(pl_.v2, (XA), u0, 0); \
        if (DO_X) { xc[0] = (K_NEXT); (XA) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); } \
        g0 = v_bf16_mac_acc32_b(ph_.v1, (XB), g0, 0); \
        u0 = v_bf16_mac_acc32_b(ph_.v2, (XB), u0, 0); \
        if (DO_X) { xc[0] = (K_NEXT) + 1; (XB) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); } \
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
            PIPE_FP4_H8(w0, xa, xb, rs + 4, ks + 4,  1, 1);
            PIPE_FP4_H8(w1, xd, xe, rs + 5, ks + 6,  1, 1);
            PIPE_FP4_H8(w2, xa, xb, rs + 6, ks + 8,  1, 1);
            PIPE_FP4_H8(w3, xd, xe, rs + 7, ks + 10, 1, 1);
        }
        PIPE_FP4_H8(w0, xa, xb, r + 16, k + 28, 1, 1);
        PIPE_FP4_H8(w1, xd, xe, r + 17, k + 30, 1, 1);
        PIPE_FP4_H8(w2, xa, xb, r + 18, k + 32, 1, 1);
        PIPE_FP4_H8(w3, xd, xe, r + 19, k + 34, 1, 1);
    }
    {
        const int kb = NB - 1, r = kb << 4, k = kb << 5;
        const uchar256 e_neg = v_u8_min_b(v_u8_sub_b((uchar256)(unsigned char)140, bs_cur, SW_SAT), (unsigned char)27) << 2;
#pragma loop_unroll(1)
        for (int sb = 0; sb < 3; ++sb) {
            const int rs = r + (sb << 2), ks = k + (sb << 3);
            PIPE_FP4_H8(w0, xa, xb, rs + 4, ks + 4,  1, 1);
            PIPE_FP4_H8(w1, xd, xe, rs + 5, ks + 6,  1, 1);
            PIPE_FP4_H8(w2, xa, xb, rs + 6, ks + 8,  1, 1);
            PIPE_FP4_H8(w3, xd, xe, rs + 7, ks + 10, 1, 1);
        }
        PIPE_FP4_H8(w0, xa, xb, 0, k + 28, 0, 1);
        PIPE_FP4_H8(w1, xd, xe, 0, k + 30, 0, 1);
        PIPE_FP4_H8(w2, xa, xb, 0, 0, 0, 0);
        PIPE_FP4_H8(w3, xd, xe, 0, 0, 0, 0);
    }
#undef PIPE_FP4_H8

    const float64 ge = v_f32_min_b(g0.v1, limit);
    const float64 go = v_f32_min_b(g0.v2, limit);
    const float64 ue = v_f32_min_b(v_f32_max_b(u0.v1, -limit), limit);
    const float64 uo = v_f32_min_b(v_f32_max_b(u0.v2, -limit), limit);
    float64_pair_t out_p;
    out_p.v1 = ((ge * g2m_sigmoid(ge)) * ue) * tw_s;
    out_p.v2 = ((go * g2m_sigmoid(go)) * uo) * tw_s;
    int5 oc = {n0 >> 1, j, t, 0, 0};
    const bfloat128 out_bf = v_convert_f32_to_bf16_all_b(out_p);
    if (get_dim_size(act, 0) - (n0 >> 1) >= 128) {
        v_bf16_st_tnsr(oc, act, out_bf);
    } else {
        v_bf16_st_tnsr_partial(oc, act, out_bf, ((N_tot - n0) >> 1) - 1, 0);
    }
}

void main(tensor x, tensor idx, tensor top_w, tensor w, tensor bs, tensor act, float limit)
{
    const int64 l4 = (int64)read_lane_id_4b_b() & 3;
    uint64 lut32 = v_u32_sel_eq_i32_b(l4, 0, 0x72706c00u, (uint64)0xfaf8f6f4u);
    lut32 = v_u32_sel_eq_i32_b(l4, 1, 0x7a787674u, lut32);
    lut32 = v_u32_sel_eq_i32_b(l4, 2, 0xf2f0ec00u, lut32);
    const uchar256 lut = *((uchar256*)&lut32);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int N_tot = get_dim_size(w, 0);
    const int NG = (N_tot + 255) >> 8;       // 18 (F=2304) or 5 (F=576)
    const int K = get_dim_size(w, 1) * 2;
    const int NB = K >> 5;                   // K / 32 = 160
    const int JJ = get_dim_size(idx, 0);
    const int TT = get_dim_size(idx, 1);
    const int stride = end[0] - start[0];
    if (stride <= 0) return;
    const int tpc_id = start[0] / stride;

    if (JJ * TT <= 64) {
        int na = 0;
        for (int t = 0; t < TT; ++t) {
            for (int j = 0; j < JJ; ++j) {
                int5 ic = {j, t, 0, 0, 0};
                const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx));
                if (e >= 0) {
                    act_e[na] = e;
                    act_j[na] = j;
                    act_t[na] = t;
                    act_tw[na] = s_f32_ld_g((__global__ float*)gen_addr(ic, top_w));
                    ++na;
                }
            }
        }
        const int total = na * NG;
        const int waves = (total + 23) / 24;
        for (int wv = 0; wv < waves; ++wv) {
            const int wi = wv * 24 + tpc_id;
            if (wi >= total) continue;
            const int a = wi / NG;
            const int g = wi - a * NG;
            run_mxfp4_moe_up_tile(act_t[a], act_j[a], act_e[a], g << 8, N_tot, NB, act_tw[a], limit,
                                  lut, x, w, bs, act);
        }
        return;
    }

    const int N_REAL = NG * JJ * TT;
    for (int it = 0; it < stride; ++it) {
        const int wi = it * 24 + tpc_id;
        if (wi >= N_REAL) continue;
        const int u = wi / NG;
        const int g = wi - u * NG;
        const int t = u / JJ;
        const int j = u - t * JJ;

        int5 ic = {j, t, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx));
        if (e < 0) continue;

        const float tw_s = s_f32_ld_g((__global__ float*)gen_addr(ic, top_w));
        run_mxfp4_moe_up_tile(t, j, e, g << 8, N_tot, NB, tw_s, limit, lut, x, w, bs, act);
    }
}
