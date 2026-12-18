// DSV4.1f general & grouped BF16 column-major GEMM (reads natural [N, K, G] BF16 weights from shared_bf16_arena_).
// Supports arbitrary T >= 1 (BM = min(4, T - t0) weight reuse) and grouped projections (G=1 or G=8 for wo_a).
// Table-free, zero-shuffle, 100% Direct-safe — allows eliminating duplicate MXFP8 dense weights on 4-card DP4xEP4!
//
// Tensors (TPC dim 0 fastest):
//   x   bf16 [K, G, T]       (K multiple of 4)
//   w   bf16 [N, K, G]       (N multiple of 128, natural column order [0..N-1])
//   y   bf16 [N, G, T]
// Index space: [(N / 128) * G * ceil(T / 4)] split along dim 0 across 24 TPCs.
#include "g2m_math_gaudi2.h"

void main(tensor x, tensor w, tensor y)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int N = get_dim_size(w, 0);
    const int K = get_dim_size(w, 1);
    const int G = get_dim_size(w, 2);
    const int T = get_dim_size(x, 2);
    const int NG = N >> 7;  // N / 128
    const int NGG = NG * G;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int tb = pp / NGG;
        const int rem = pp - tb * NGG;
        const int gr = rem / NG;
        const int n_blk = rem - gr * NG;
        const int n0 = n_blk << 7;
        const int t0 = tb << 2;
        const int bm = ((T - t0) >= 4) ? 4 : (T - t0);
        if (bm <= 0) continue;

        int5 wc = {n0, 0, gr, 0, 0};

        if (bm == 1) {
            float128 a0 = {0};
            int5 xc0 = {0, gr, t0, 0, 0};
#pragma loop_unroll(1)
            for (int k = 0; k < K; k += 4) {
                wc[1] = k;     const bfloat128 w0 = v_bf16_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = k + 1; const bfloat128 w1 = v_bf16_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = k + 2; const bfloat128 w2 = v_bf16_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = k + 3; const bfloat128 w3 = v_bf16_ld_tnsr_b(wc, w, SW_L0CS);
                xc0[0] = k;     a0 = v_bf16_mac_acc32_b(w0, v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x)), a0, 0);
                xc0[0] = k + 1; a0 = v_bf16_mac_acc32_b(w1, v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x)), a0, 0);
                xc0[0] = k + 2; a0 = v_bf16_mac_acc32_b(w2, v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x)), a0, 0);
                xc0[0] = k + 3; a0 = v_bf16_mac_acc32_b(w3, v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x)), a0, 0);
            }
            float64_pair_t r0; r0.v1 = a0.v1; r0.v2 = a0.v2;
            int5 oc = {n0, gr, t0, 0, 0};
            v_bf16_st_tnsr(oc, y, v_convert_f32_to_bf16_all_b(r0));
        } else if (bm == 2) {
            float128 a0 = {0}, a1 = {0};
            int5 xc0 = {0, gr, t0, 0, 0};
            int5 xc1 = {0, gr, t0 + 1, 0, 0};
#pragma loop_unroll(1)
            for (int k = 0; k < K; k += 2) {
                wc[1] = k;     const bfloat128 w0 = v_bf16_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = k + 1; const bfloat128 w1 = v_bf16_ld_tnsr_b(wc, w, SW_L0CS);
                xc0[0] = k;     a0 = v_bf16_mac_acc32_b(w0, v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x)), a0, 0);
                xc1[0] = k;     a1 = v_bf16_mac_acc32_b(w0, v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x)), a1, 0);
                xc0[0] = k + 1; a0 = v_bf16_mac_acc32_b(w1, v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x)), a0, 0);
                xc1[0] = k + 1; a1 = v_bf16_mac_acc32_b(w1, v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x)), a1, 0);
            }
            float64_pair_t r0; r0.v1 = a0.v1; r0.v2 = a0.v2;
            float64_pair_t r1; r1.v1 = a1.v1; r1.v2 = a1.v2;
            int5 oc = {n0, gr, t0, 0, 0};
            v_bf16_st_tnsr(oc, y, v_convert_f32_to_bf16_all_b(r0));
            oc[2] = t0 + 1;
            v_bf16_st_tnsr(oc, y, v_convert_f32_to_bf16_all_b(r1));
        } else {
            float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
            int5 xc0 = {0, gr, t0, 0, 0};
            int5 xc1 = {0, gr, t0 + 1, 0, 0};
            int5 xc2 = {0, gr, t0 + 2, 0, 0};
            int5 xc3 = {0, gr, (bm == 4) ? (t0 + 3) : (t0 + 2), 0, 0};
#pragma loop_unroll(1)
            for (int k = 0; k < K; ++k) {
                wc[1] = k;
                const bfloat128 wv = v_bf16_ld_tnsr_b(wc, w, SW_L0CS);
                xc0[0] = k; a0 = v_bf16_mac_acc32_b(wv, v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x)), a0, 0);
                xc1[0] = k; a1 = v_bf16_mac_acc32_b(wv, v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x)), a1, 0);
                xc2[0] = k; a2 = v_bf16_mac_acc32_b(wv, v_bf16_ld_g((__global__ bf16*)gen_addr(xc2, x)), a2, 0);
                if (bm == 4) {
                    xc3[0] = k;
                    a3 = v_bf16_mac_acc32_b(wv, v_bf16_ld_g((__global__ bf16*)gen_addr(xc3, x)), a3, 0);
                }
            }
            float64_pair_t r0; r0.v1 = a0.v1; r0.v2 = a0.v2;
            float64_pair_t r1; r1.v1 = a1.v1; r1.v2 = a1.v2;
            float64_pair_t r2; r2.v1 = a2.v1; r2.v2 = a2.v2;
            int5 oc = {n0, gr, t0, 0, 0};
            v_bf16_st_tnsr(oc, y, v_convert_f32_to_bf16_all_b(r0));
            oc[2] = t0 + 1; v_bf16_st_tnsr(oc, y, v_convert_f32_to_bf16_all_b(r1));
            oc[2] = t0 + 2; v_bf16_st_tnsr(oc, y, v_convert_f32_to_bf16_all_b(r2));
            if (bm == 4) {
                float64_pair_t r3; r3.v1 = a3.v1; r3.v2 = a3.v2;
                oc[2] = t0 + 3; v_bf16_st_tnsr(oc, y, v_convert_f32_to_bf16_all_b(r3));
            }
        }
    }
}
