// DSV4.1f Routed MXFP4 (E2M1 + E8M0 block-32) Down GEMV directly accumulating all local experts into y_moe.
// Uses lossless 7-op shuffle.u8 + sub.u8 -> FP8_152 unpack + direct v_bf16_mac_acc32 accumulation!
// Zero G2M_MXFP4_UNPACK_ASH, zero G2M_E8M0_TO_F32_PAIR, zero inner-block ba/bb, zero * 64.0f.
//
// Tensors (TPC dim 0 fastest):
//   act    bf16 [F, J, T]            (F = 2304, already weighted by top_w)
//   idx    i32  [J, T]               (local expert id or -1 if remote)
//   w      u8   [H, F/2, E_loc]      (H = 5120, F/2 = 1152; 256-col interleaved)
//   bs     u8   [H, F/32, E_loc]     (E8M0 block-32 scales; 256-col interleaved)
//   y_moe  bf16 [H, T]               (sum of local active experts, zero if none active on this rank)
// Index space: [(H / 256) * T] = [20 * T].
#include "g2m_math_gaudi2.h"

void main(tensor act, tensor idx, tensor w, tensor bs, tensor y_moe, int f32_out)
{
    const int64 l4 = (int64)read_lane_id_4b_b() & 3;
    uint64 lut32 = v_u32_sel_eq_i32_b(l4, 0, 0x72706c00u, (uint64)0xfaf8f6f4u);
    lut32 = v_u32_sel_eq_i32_b(l4, 1, 0x7a787674u, lut32);
    lut32 = v_u32_sel_eq_i32_b(l4, 2, 0xf2f0ec00u, lut32);
    const uchar256 lut = *((uchar256*)&lut32);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(w, 0) >> 8;  // 5120 / 256 = 20
    const int K = get_dim_size(w, 1) * 2;    // 2304
    const int NB = K >> 5;                   // 72
    const int JJ = get_dim_size(idx, 0);     // 6 (or 3 for MTP)

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp / NG;
        const int g = pp - t * NG;
        const int n0 = g << 8;

        float128 a0 = {0}, b0 = {0};

        for (int j = 0; j < JJ; ++j) {
            int5 ic = {j, t, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx));
            if (e < 0) continue;

            int5 wc = {n0, 0, e, 0, 0};
            int5 bc = {n0, 0, e, 0, 0};
            int5 xc = {0, j, t, 0, 0};

            wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            bc[1] = 0; uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            xc[0] = 0; bfloat128 xa = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
            xc[0] = 1; bfloat128 xb = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
            xc[0] = 2; bfloat128 xd = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
            xc[0] = 3; bfloat128 xe = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));

#define PIPE_DN4_H8(WW, XA, XB, R_NEXT, K_NEXT, DO_W, DO_X) do { \
                const uchar256 l_ = (WW) | (unsigned char)0x80; \
                const uchar256 h_ = ((WW) >> 4) | (unsigned char)0x80; \
                if (DO_W) { wc[1] = (R_NEXT); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
                const uchar256 vl_ = v_u8_sub_b(v_u8_shuffle_b(lut, l_, 0, l_), e_neg, SW_SAT); \
                const uchar256 vh_ = v_u8_sub_b(v_u8_shuffle_b(lut, h_, 0, h_), e_neg, SW_SAT); \
                const bfloat128_pair_t pl_ = v_convert_h8_to_bf16_all_b(*((minihalf256*)&vl_)); \
                const bfloat128_pair_t ph_ = v_convert_h8_to_bf16_all_b(*((minihalf256*)&vh_)); \
                a0 = v_bf16_mac_acc32_b(pl_.v1, (XA), a0, 0); \
                b0 = v_bf16_mac_acc32_b(pl_.v2, (XA), b0, 0); \
                if (DO_X) { xc[0] = (K_NEXT); (XA) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); } \
                a0 = v_bf16_mac_acc32_b(ph_.v1, (XB), a0, 0); \
                b0 = v_bf16_mac_acc32_b(ph_.v2, (XB), b0, 0); \
                if (DO_X) { xc[0] = (K_NEXT) + 1; (XB) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); } \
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
                    PIPE_DN4_H8(w0, xa, xb, rs + 4, ks + 4,  1, 1);
                    PIPE_DN4_H8(w1, xd, xe, rs + 5, ks + 6,  1, 1);
                    PIPE_DN4_H8(w2, xa, xb, rs + 6, ks + 8,  1, 1);
                    PIPE_DN4_H8(w3, xd, xe, rs + 7, ks + 10, 1, 1);
                }
                PIPE_DN4_H8(w0, xa, xb, r + 16, k + 28, 1, 1);
                PIPE_DN4_H8(w1, xd, xe, r + 17, k + 30, 1, 1);
                PIPE_DN4_H8(w2, xa, xb, r + 18, k + 32, 1, 1);
                PIPE_DN4_H8(w3, xd, xe, r + 19, k + 34, 1, 1);
            }
            {
                const int kb = NB - 1, r = kb << 4, k = kb << 5;
                const uchar256 e_neg = v_u8_min_b(v_u8_sub_b((uchar256)(unsigned char)140, bs_cur, SW_SAT), (unsigned char)27) << 2;
#pragma loop_unroll(1)
                for (int sb = 0; sb < 3; ++sb) {
                    const int rs = r + (sb << 2), ks = k + (sb << 3);
                    PIPE_DN4_H8(w0, xa, xb, rs + 4, ks + 4,  1, 1);
                    PIPE_DN4_H8(w1, xd, xe, rs + 5, ks + 6,  1, 1);
                    PIPE_DN4_H8(w2, xa, xb, rs + 6, ks + 8,  1, 1);
                    PIPE_DN4_H8(w3, xd, xe, rs + 7, ks + 10, 1, 1);
                }
                PIPE_DN4_H8(w0, xa, xb, 0, k + 28, 0, 1);
                PIPE_DN4_H8(w1, xd, xe, 0, k + 30, 0, 1);
                PIPE_DN4_H8(w2, xa, xb, 0, 0, 0, 0);
                PIPE_DN4_H8(w3, xd, xe, 0, 0, 0, 0);
            }
#undef PIPE_DN4_H8
        }

        if (f32_out) {
            int5 oc = {n0, t, 0, 0, 0};
            v_f32_st_tnsr(oc, y_moe, a0.v1);
            oc[0] = n0 + 64;  v_f32_st_tnsr(oc, y_moe, a0.v2);
            oc[0] = n0 + 128; v_f32_st_tnsr(oc, y_moe, b0.v1);
            oc[0] = n0 + 192; v_f32_st_tnsr(oc, y_moe, b0.v2);
        } else {
            float64_pair_t ra, rb;
            ra.v1 = a0.v1; ra.v2 = a0.v2;
            rb.v1 = b0.v1; rb.v2 = b0.v2;
            int5 oc = {n0, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, y_moe, v_convert_f32_to_bf16_all_b(ra));
            oc[0] = n0 + 128;
            v_bf16_st_tnsr(oc, y_moe, v_convert_f32_to_bf16_all_b(rb));
        }
    }
}
