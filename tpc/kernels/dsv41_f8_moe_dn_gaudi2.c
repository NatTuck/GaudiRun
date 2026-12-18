// DSV4.1f Single/Small-Batch Routed Per-Channel FP8_143 Down Projection (accumulates in F32).
// Reads promoted HBM per-channel FP8_143 expert weights + c_scale directly (for decode_step on hbm_fp8_layers_).
//
// Tensors (TPC dim 0 fastest):
//   act        bf16 [F, J, T]
//   idx_local  i32  [J, T]
//   w          u8   [H, F, E_loc]      (FP8_143, 256-col interleaved)
//   c_scale    bf16 [H, E_loc]         (256-col interleaved per-channel scale from mxfp4_chan_scale)
//   y_out      bf16 [H, T]
// Index space: [(H / 256) * T] = [20 * T].
#include "g2m_math_gaudi2.h"

void main(tensor act, tensor idx_local, tensor w, tensor c_scale, tensor y_out, int f32_out)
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

        float64 a_v1 = 0.0f, a_v2 = 0.0f;
        float64 b_v1 = 0.0f, b_v2 = 0.0f;

        for (int j = 0; j < JJ; ++j) {
            int5 ic = {j, t, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx_local));
            if (e < 0) continue;

            float128 ae = {0}, be = {0};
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

#define F8_D4(KB, DO_LD) do { \
                const bfloat128_pair_t p0_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w0)); \
                const bfloat128_pair_t p1_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w1)); \
                const bfloat128_pair_t p2_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w2)); \
                const bfloat128_pair_t p3_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w3)); \
                if (DO_LD) { \
                    wc[1] = (KB) + 4; w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                    wc[1] = (KB) + 5; w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                    wc[1] = (KB) + 6; w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                    wc[1] = (KB) + 7; w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                } \
                ae = v_bf16_mac_acc32_b(p0_.v1, x0, ae, 0); be = v_bf16_mac_acc32_b(p0_.v2, x0, be, 0); \
                if (DO_LD) { xc[0] = (KB) + 4; x0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); } \
                ae = v_bf16_mac_acc32_b(p1_.v1, x1, ae, 0); be = v_bf16_mac_acc32_b(p1_.v2, x1, be, 0); \
                if (DO_LD) { xc[0] = (KB) + 5; x1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); } \
                ae = v_bf16_mac_acc32_b(p2_.v1, x2, ae, 0); be = v_bf16_mac_acc32_b(p2_.v2, x2, be, 0); \
                if (DO_LD) { xc[0] = (KB) + 6; x2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); } \
                ae = v_bf16_mac_acc32_b(p3_.v1, x3, ae, 0); be = v_bf16_mac_acc32_b(p3_.v2, x3, be, 0); \
                if (DO_LD) { xc[0] = (KB) + 7; x3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); } \
            } while (0)

#pragma loop_unroll(1)
            for (int k = 0; k < K - 4; k += 4) {
                F8_D4(k, 1);
            }
            F8_D4(0, 0);
#undef F8_D4

            int5 csc = {n0, e, 0, 0, 0};
            const float64_pair_t sa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(csc, c_scale, SW_L0CS));
            csc[0] = n0 + 128;
            const float64_pair_t sb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(csc, c_scale, SW_L0CS));
            const float64_pair_t cs_a = g2m_nat_to_eo(sa.v1, sb.v1);
            const float64_pair_t cs_b = g2m_nat_to_eo(sa.v2, sb.v2);
            a_v1 = v_f32_mac_b(ae.v1, cs_a.v1, a_v1);
            a_v2 = v_f32_mac_b(ae.v2, cs_a.v2, a_v2);
            b_v1 = v_f32_mac_b(be.v1, cs_b.v1, b_v1);
            b_v2 = v_f32_mac_b(be.v2, cs_b.v2, b_v2);
        }

        if (f32_out) {
            int5 oc = {n0, t, 0, 0, 0};
            v_f32_st_tnsr(oc, y_out, a_v1);
            oc[0] = n0 + 64;  v_f32_st_tnsr(oc, y_out, a_v2);
            oc[0] = n0 + 128; v_f32_st_tnsr(oc, y_out, b_v1);
            oc[0] = n0 + 192; v_f32_st_tnsr(oc, y_out, b_v2);
        } else {
            float64_pair_t ra, rb;
            ra.v1 = a_v1; ra.v2 = a_v2;
            rb.v1 = b_v1; rb.v2 = b_v2;
            int5 oc = {n0, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(ra));
            oc[0] = n0 + 128;
            v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(rb));
        }
    }
}
