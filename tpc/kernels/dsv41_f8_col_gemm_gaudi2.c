// DSV4.1f General & Grouped FP8_143 Column-Major GEMM (reads natural [N, K, G] FP8_143 weights).
// Supports arbitrary T >= 1 (BM = min(4, T - t0) weight reuse) and grouped projections (G=1 or G=8 for wo_a).
// Used for prefill tails T in [2..127] and DP B=2 wo_a fallback when dense weights are stored in HBM FP8_143.
// Table-free, 0 inner-loop spills.
//
// Tensors (TPC dim 0 fastest):
//   x       bf16 [K, G, T]       (K multiple of 4)
//   w       u8   [N, K, G]       (N multiple of 256, natural column order [0..N-1])
//   c_scale f32  [N, G]          (128-col pre-interleaved F32 [even 64, odd 64] from dsv41_mxfp8_deq_f8_pc)
//   y       bf16 [N, G, T]
// Index space: [(N / 256) * G * ceil(T / 4)] split along dim 0 across 24 TPCs.
// Params: float inv_scale (0.0625f = 2^-4 cancels bias_shift=4 folded into c_scale).
#include "g2m_math_gaudi2.h"

void main(tensor x, tensor w, tensor c_scale, tensor y, float inv_scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int N = get_dim_size(w, 0);
    const int K = get_dim_size(w, 1);
    const int G = get_dim_size(w, 2);
    const int T = get_dim_size(x, 2);
    const int NG = N >> 8;  // N / 256
    const int NGG = NG * G;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int tb = pp / NGG;
        const int rem = pp - tb * NGG;
        const int gr = rem / NG;
        const int n_blk = rem - gr * NG;
        const int n0 = n_blk << 8;
        const int t0 = tb << 2;
        const int bm = ((T - t0) >= 4) ? 4 : (T - t0);
        if (bm <= 0) continue;

        int5 wc = {n0, 0, gr, 0, 0};
        int5 csc0 = {n0, gr, 0, 0, 0};
        int5 csc1 = {n0 + 64, gr, 0, 0, 0};
        int5 csc2 = {n0 + 128, gr, 0, 0, 0};
        int5 csc3 = {n0 + 192, gr, 0, 0, 0};
        const float64 cs0_e = v_f32_ld_tnsr_b(csc0, c_scale, SW_L0CS);
        const float64 cs0_o = v_f32_ld_tnsr_b(csc1, c_scale, SW_L0CS);
        const float64 cs1_e = v_f32_ld_tnsr_b(csc2, c_scale, SW_L0CS);
        const float64 cs1_o = v_f32_ld_tnsr_b(csc3, c_scale, SW_L0CS);

#define EMIT_OUT(T_IDX, AE, AO) do { \
            const float64_pair_t ev_ = g2m_eo_to_nat((AE).v1 * inv_scale, (AE).v2 * inv_scale); \
            const float64_pair_t od_ = g2m_eo_to_nat((AO).v1 * inv_scale, (AO).v2 * inv_scale); \
            float64_pair_t r0_, r1_; \
            r0_.v1 = ev_.v1 * cs0_e; r0_.v2 = od_.v1 * cs0_o; \
            r1_.v1 = ev_.v2 * cs1_e; r1_.v2 = od_.v2 * cs1_o; \
            int5 oc_ = {n0, gr, (T_IDX), 0, 0}; \
            v_bf16_st_tnsr(oc_, y, v_convert_f32_to_bf16_all_b(r0_)); \
            oc_[0] = n0 + 128; \
            v_bf16_st_tnsr(oc_, y, v_convert_f32_to_bf16_all_b(r1_)); \
        } while (0)

        if (bm == 1) {
            float128 ae0 = {0}, ao0 = {0};
            int5 xc0 = {0, gr, t0, 0, 0};
#pragma loop_unroll(1)
            for (int k = 0; k < K; k += 4) {
                wc[1] = k;     const uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = k + 1; const uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = k + 2; const uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = k + 3; const uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                const bfloat128_pair_t p0 = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w0));
                const bfloat128_pair_t p1 = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w1));
                const bfloat128_pair_t p2 = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w2));
                const bfloat128_pair_t p3 = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w3));
                xc0[0] = k;     const bfloat128 x0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x));
                xc0[0] = k + 1; const bfloat128 x1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x));
                xc0[0] = k + 2; const bfloat128 x2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x));
                xc0[0] = k + 3; const bfloat128 x3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x));
                ae0 = v_bf16_mac_acc32_b(p0.v1, x0, ae0, 0); ao0 = v_bf16_mac_acc32_b(p0.v2, x0, ao0, 0);
                ae0 = v_bf16_mac_acc32_b(p1.v1, x1, ae0, 0); ao0 = v_bf16_mac_acc32_b(p1.v2, x1, ao0, 0);
                ae0 = v_bf16_mac_acc32_b(p2.v1, x2, ae0, 0); ao0 = v_bf16_mac_acc32_b(p2.v2, x2, ao0, 0);
                ae0 = v_bf16_mac_acc32_b(p3.v1, x3, ae0, 0); ao0 = v_bf16_mac_acc32_b(p3.v2, x3, ao0, 0);
            }
            EMIT_OUT(t0, ae0, ao0);
        } else if (bm == 2) {
            float128 ae0 = {0}, ao0 = {0}, ae1 = {0}, ao1 = {0};
            int5 xc0 = {0, gr, t0, 0, 0};
            int5 xc1 = {0, gr, t0 + 1, 0, 0};
#pragma loop_unroll(1)
            for (int k = 0; k < K; k += 2) {
                wc[1] = k;     const uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = k + 1; const uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                const bfloat128_pair_t p0 = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w0));
                const bfloat128_pair_t p1 = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w1));
                xc0[0] = k;     const bfloat128 x00 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x));
                xc1[0] = k;     const bfloat128 x10 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x));
                xc0[0] = k + 1; const bfloat128 x01 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x));
                xc1[0] = k + 1; const bfloat128 x11 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x));
                ae0 = v_bf16_mac_acc32_b(p0.v1, x00, ae0, 0); ao0 = v_bf16_mac_acc32_b(p0.v2, x00, ao0, 0);
                ae1 = v_bf16_mac_acc32_b(p0.v1, x10, ae1, 0); ao1 = v_bf16_mac_acc32_b(p0.v2, x10, ao1, 0);
                ae0 = v_bf16_mac_acc32_b(p1.v1, x01, ae0, 0); ao0 = v_bf16_mac_acc32_b(p1.v2, x01, ao0, 0);
                ae1 = v_bf16_mac_acc32_b(p1.v1, x11, ae1, 0); ao1 = v_bf16_mac_acc32_b(p1.v2, x11, ao1, 0);
            }
            EMIT_OUT(t0,     ae0, ao0);
            EMIT_OUT(t0 + 1, ae1, ao1);
        } else {
            float128 ae0 = {0}, ao0 = {0}, ae1 = {0}, ao1 = {0};
            float128 ae2 = {0}, ao2 = {0}, ae3 = {0}, ao3 = {0};
            int5 xc0 = {0, gr, t0, 0, 0};
            int5 xc1 = {0, gr, t0 + 1, 0, 0};
            int5 xc2 = {0, gr, t0 + 2, 0, 0};
            int5 xc3 = {0, gr, (bm == 4) ? (t0 + 3) : (t0 + 2), 0, 0};
#pragma loop_unroll(1)
            for (int k = 0; k < K; ++k) {
                wc[1] = k;
                const uchar256 wv = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                const bfloat128_pair_t p = v_convert_f8_to_bf16_all_b(*((minifloat256*)&wv));
                xc0[0] = k; const bfloat128 x0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x));
                xc1[0] = k; const bfloat128 x1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x));
                xc2[0] = k; const bfloat128 x2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc2, x));
                ae0 = v_bf16_mac_acc32_b(p.v1, x0, ae0, 0); ao0 = v_bf16_mac_acc32_b(p.v2, x0, ao0, 0);
                ae1 = v_bf16_mac_acc32_b(p.v1, x1, ae1, 0); ao1 = v_bf16_mac_acc32_b(p.v2, x1, ao1, 0);
                ae2 = v_bf16_mac_acc32_b(p.v1, x2, ae2, 0); ao2 = v_bf16_mac_acc32_b(p.v2, x2, ao2, 0);
                if (bm == 4) {
                    xc3[0] = k;
                    const bfloat128 x3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc3, x));
                    ae3 = v_bf16_mac_acc32_b(p.v1, x3, ae3, 0);
                    ao3 = v_bf16_mac_acc32_b(p.v2, x3, ao3, 0);
                }
            }
            EMIT_OUT(t0,     ae0, ao0);
            EMIT_OUT(t0 + 1, ae1, ao1);
            EMIT_OUT(t0 + 2, ae2, ao2);
            if (bm == 4) {
                EMIT_OUT(t0 + 3, ae3, ao3);
            }
        }
#undef EMIT_OUT
    }
}
