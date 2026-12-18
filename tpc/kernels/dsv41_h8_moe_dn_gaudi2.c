// DSV4.1f Ultra-Fast Single/Small-Batch Routed FP8_152 Down Projection (accumulates all local experts in F32).
// Reads lossless pre-dequantized FP8_152 expert weights directly (zero MXFP4 unpack, zero E8M0 block scaling!).
//
// Tensors (TPC dim 0 fastest):
//   act        bf16 [F, J, T]          (F = 2304, already weighted by top_w)
//   idx_local  i32  [J, T]             (J = 6; local expert id 0..E_loc-1 or -1 if remote)
//   w          u8   [H, F, E_loc]      (FP8_152, H = 5120, 256-col interleaved)
//   y_out      bf16/f32 [H, T]         (writes 0 if no local expert active for token t; F32 [even64, odd64] when f32_out!=0)
// Index space: [(H / 256) * T] = [20 * T]. Param: f32_out (0=BF16, 1=F32 [even64, odd64]).
#include "g2m_math_gaudi2.h"

void main(tensor act, tensor idx_local, tensor w, tensor y_out, int f32_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(w, 0) >> 8;     // 20
    const int K = get_dim_size(w, 1);           // 2304
    const int JJ = get_dim_size(idx_local, 0);  // 6

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp / NG;
        const int g = pp - t * NG;
        const int n0 = g << 8;

        float128 a0 = {0}, b0 = {0};

        for (int j = 0; j < JJ; ++j) {
            int5 ic = {j, t, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx_local));
            if (e < 0) continue;

            int5 wc = {n0, 0, e, 0, 0};
            int5 xc = {0, j, t, 0, 0};

            wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            xc[0] = 0; bfloat128 x0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
            xc[0] = 1; bfloat128 x1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
            xc[0] = 2; bfloat128 x2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
            xc[0] = 3; bfloat128 x3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));

#define H8_D4(KB, DO_LD) do { \
                const bfloat128_pair_t p0_ = v_convert_h8_to_bf16_all_b(*((minihalf256*)&w0)); \
                const bfloat128_pair_t p1_ = v_convert_h8_to_bf16_all_b(*((minihalf256*)&w1)); \
                const bfloat128_pair_t p2_ = v_convert_h8_to_bf16_all_b(*((minihalf256*)&w2)); \
                const bfloat128_pair_t p3_ = v_convert_h8_to_bf16_all_b(*((minihalf256*)&w3)); \
                if (DO_LD) { \
                    wc[1] = (KB) + 4; w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                    wc[1] = (KB) + 5; w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                    wc[1] = (KB) + 6; w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                    wc[1] = (KB) + 7; w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                } \
                a0 = v_bf16_mac_acc32_b(p0_.v1, x0, a0, 0); b0 = v_bf16_mac_acc32_b(p0_.v2, x0, b0, 0); \
                if (DO_LD) { xc[0] = (KB) + 4; x0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); } \
                a0 = v_bf16_mac_acc32_b(p1_.v1, x1, a0, 0); b0 = v_bf16_mac_acc32_b(p1_.v2, x1, b0, 0); \
                if (DO_LD) { xc[0] = (KB) + 5; x1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); } \
                a0 = v_bf16_mac_acc32_b(p2_.v1, x2, a0, 0); b0 = v_bf16_mac_acc32_b(p2_.v2, x2, b0, 0); \
                if (DO_LD) { xc[0] = (KB) + 6; x2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); } \
                a0 = v_bf16_mac_acc32_b(p3_.v1, x3, a0, 0); b0 = v_bf16_mac_acc32_b(p3_.v2, x3, b0, 0); \
                if (DO_LD) { xc[0] = (KB) + 7; x3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); } \
            } while (0)

#pragma loop_unroll(1)
            for (int k = 0; k < K - 4; k += 4) {
                H8_D4(k, 1);
            }
            H8_D4(0, 0);
#undef H8_D4
        }

        int5 oc = {n0, t, 0, 0, 0};
        if (f32_out) {
            v_f32_st_tnsr(oc, y_out, a0.v1);
            oc[0] = n0 + 64;  v_f32_st_tnsr(oc, y_out, a0.v2);
            oc[0] = n0 + 128; v_f32_st_tnsr(oc, y_out, b0.v1);
            oc[0] = n0 + 192; v_f32_st_tnsr(oc, y_out, b0.v2);
        } else {
            float64_pair_t ra, rb;
            ra.v1 = a0.v1; ra.v2 = a0.v2;
            rb.v1 = b0.v1; rb.v2 = b0.v2;
            v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(ra));
            oc[0] = n0 + 128;
            v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(rb));
        }
    }
}
