// SPDX-License-Identifier: Apache-2.0
// Mistral 5 GDP causal depthwise conv1d (k=4, no bias) + SiLU fused with FP8_143 scale-restore.
// 2D T-tiling across all 24 TPCs + zero-spill BF16-cached weights + 2-way interleaved M5_SILU2.
// Tensors (dim 0 fastest):
//   qkvg     bf16 [gqkvg_loc, T]
//   x_sc     f32  [T]
//   w_sc     bf16 [gqkvg_loc]
//   conv_in  bf16 [gconv_loc, 3]
//   conv_w   bf16 [gconv_loc, 4]
//   qkv_out  bf16 [gconv_loc, T]
//   conv_out bf16 [gconv_loc, 3] or [gconv_loc, 3, T]
// Scalar params:
//   SRF 0: int n_valid   (<= 0 or >= T processes all T tokens; else stops at n_valid for partial chunks)
//   SRF 1: int n_t_tiles (<= 1 disables T-tiling; else splits [0..N) across n_t_tiles along wi / n_blk)
// Index space: [n_blk * n_t_tiles] where n_blk = gconv_loc / 128.
#include "m5_math_gaudi2.h"

// 2-way lockstep interleaved LUT-free SiLU matching g2m_math_gaudi2.h (0x7ef311c3, 3 NR steps).
#define M5_SILU2(X0, X1, O0, O1) do { \
    const float64 _ax0 = -v_f32_abs_b((X0)), _ax1 = -v_f32_abs_b((X1)); \
    const float64 _xc0 = v_f32_max_b(_ax0, -87.0f), _xc1 = v_f32_max_b(_ax1, -87.0f); \
    const float64 _t0 = _xc0 * 1.4426950408889634f, _t1 = _xc1 * 1.4426950408889634f; \
    const int64 _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE); \
    const int64 _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE); \
    const float64 _f0 = _t0 - v_convert_i32_to_f32_b(_n0, 0); \
    const float64 _f1 = _t1 - v_convert_i32_to_f32_b(_n1, 0); \
    float64 _p0 = 0.0013333558f, _p1 = 0.0013333558f; \
    _p0 = v_f32_mac_b(_p0, _f0, 0.0096181291f); _p1 = v_f32_mac_b(_p1, _f1, 0.0096181291f); \
    _p0 = v_f32_mac_b(_p0, _f0, 0.0555041087f); _p1 = v_f32_mac_b(_p1, _f1, 0.0555041087f); \
    _p0 = v_f32_mac_b(_p0, _f0, 0.2402265070f); _p1 = v_f32_mac_b(_p1, _f1, 0.2402265070f); \
    _p0 = v_f32_mac_b(_p0, _f0, 0.6931471806f); _p1 = v_f32_mac_b(_p1, _f1, 0.6931471806f); \
    _p0 = v_f32_mac_b(_p0, _f0, 1.0f);          _p1 = v_f32_mac_b(_p1, _f1, 1.0f); \
    const float64 _e0 = _p0 * as_float64((_n0 + 127) << 23); \
    const float64 _e1 = _p1 * as_float64((_n1 + 127) << 23); \
    const float64 _d0 = 1.0f + _e0, _d1 = 1.0f + _e1; \
    float64 _r0 = as_float64((int64)0x7ef311c3 - as_int64(_d0)); \
    float64 _r1 = as_float64((int64)0x7ef311c3 - as_int64(_d1)); \
    _r0 = _r0 * (2.0f - _d0 * _r0); _r1 = _r1 * (2.0f - _d1 * _r1); \
    _r0 = _r0 * (2.0f - _d0 * _r0); _r1 = _r1 * (2.0f - _d1 * _r1); \
    _r0 = _r0 * (2.0f - _d0 * _r0); _r1 = _r1 * (2.0f - _d1 * _r1); \
    (O0) = (X0) * v_f32_sel_less_f32_b((X0), 0.0f, _e0 * _r0, _r0); \
    (O1) = (X1) * v_f32_sel_less_f32_b((X1), 0.0f, _e1 * _r1, _r1); \
} while (0)

void main(tensor qkvg, tensor x_sc, tensor w_sc, tensor conv_in, tensor conv_w,
          tensor qkv_out, tensor conv_out, int n_valid, int n_t_tiles)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T = get_dim_size(qkvg, 1);
    const int N = (n_valid > 0 && n_valid < T) ? n_valid : T;
    const int n_blk = get_dim_size(qkv_out, 0) >> 7;
    const int nt = (n_t_tiles > 1) ? n_t_tiles : 1;
    const int save_snaps = (get_dim_size(conv_out, 2) == T && T > 1) ? 1 : 0;
    if (N <= 0 || n_blk <= 0) return;

    const int t_per = (N + nt - 1) / nt;

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int ti = wi / n_blk;
        const int blk = wi - ti * n_blk;
        if (ti >= nt) continue;

        const int t0 = save_snaps ? 0 : (ti * t_per);
        int t1 = save_snaps ? N : (t0 + t_per);
        if (t1 > N) t1 = N;
        if (t0 >= t1) continue;

        const int c = blk << 7;
        int5 wsc_c = {c, 0, 0, 0, 0};
        const bfloat128 ws_b = v_bf16_ld_tnsr_b(wsc_c, w_sc, SW_L0CS);

        int5 wc = {c, 0, 0, 0, 0};
        const bfloat128 wb0 = v_bf16_ld_tnsr_b(wc, conv_w, SW_L0CS); wc[1] = 1;
        const bfloat128 wb1 = v_bf16_ld_tnsr_b(wc, conv_w, SW_L0CS); wc[1] = 2;
        const bfloat128 wb2 = v_bf16_ld_tnsr_b(wc, conv_w, SW_L0CS); wc[1] = 3;
        const bfloat128 wb3 = v_bf16_ld_tnsr_b(wc, conv_w, SW_L0CS);

        bfloat128 b0, b1, b2;
        if (t0 == 0) {
            int5 sc = {c, 0, 0, 0, 0};
            b0 = v_bf16_ld_tnsr_b(sc, conv_in, SW_L0CS); sc[1] = 1;
            b1 = v_bf16_ld_tnsr_b(sc, conv_in, SW_L0CS); sc[1] = 2;
            b2 = v_bf16_ld_tnsr_b(sc, conv_in, SW_L0CS);
        } else {
            const float64_pair_t ws = v_convert_bf16_to_f32_all_b(ws_b);
            #define M5_LOAD_HIST_TAP(ST, DST) do { \
                const int _st = (ST); \
                if (_st < 0) { \
                    int5 _sc = {c, 3 + _st, 0, 0, 0}; \
                    (DST) = v_bf16_ld_tnsr_b(_sc, conv_in, SW_L0CS); \
                } else { \
                    int5 _ic = {c, _st, 0, 0, 0}; \
                    int5 _xc = {_st, 0, 0, 0, 0}; \
                    const float _xsc = s_f32_ld_g((__global__ float*)gen_addr(_xc, x_sc)); \
                    float64_pair_t _rf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(_ic, qkvg, SW_L0CS)); \
                    _rf.v1 *= ws.v1 * _xsc; \
                    _rf.v2 *= ws.v2 * _xsc; \
                    (DST) = v_convert_f32_to_bf16_all_b(_rf); \
                } \
            } while (0)
            M5_LOAD_HIST_TAP(t0 - 3, b0);
            M5_LOAD_HIST_TAP(t0 - 2, b1);
            M5_LOAD_HIST_TAP(t0 - 1, b2);
            #undef M5_LOAD_HIST_TAP
        }

        int5 xc = {c, t0, 0, 0, 0};
        bfloat128 bx = v_bf16_ld_tnsr_b(xc, qkvg, SW_L0CS);

        #pragma loop_unroll(1)
        for (int t = t0; t < t1; ++t) {
            const int nt_idx = (t + 1 < t1) ? (t + 1) : t;
            int5 nc = {c, nt_idx, 0, 0, 0};
            const bfloat128 bx_next = v_bf16_ld_tnsr_b(nc, qkvg, SW_L0CS);
            int5 sc_t = {t, 0, 0, 0, 0};
            const float xsc = s_f32_ld_g((__global__ float*)gen_addr(sc_t, x_sc));
            const float64_pair_t ws = v_convert_bf16_to_f32_all_b(ws_b);
            float64_pair_t fx = v_convert_bf16_to_f32_all_b(bx);
            fx.v1 *= ws.v1 * xsc;
            fx.v2 *= ws.v2 * xsc;
            const bfloat128 bx_true = v_convert_f32_to_bf16_all_b(fx);

            float64_pair_t acc;
            {
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(b0);
                const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(wb0);
                acc.v1 = f0.v1 * w0.v1;
                acc.v2 = f0.v2 * w0.v2;
            }
            {
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(b1);
                const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(wb1);
                acc.v1 = v_f32_mac_b(f1.v1, w1.v1, acc.v1);
                acc.v2 = v_f32_mac_b(f1.v2, w1.v2, acc.v2);
            }
            {
                const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(b2);
                const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(wb2);
                acc.v1 = v_f32_mac_b(f2.v1, w2.v1, acc.v1);
                acc.v2 = v_f32_mac_b(f2.v2, w2.v2, acc.v2);
            }
            {
                const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(bx_true);
                const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(wb3);
                acc.v1 = v_f32_mac_b(f3.v1, w3.v1, acc.v1);
                acc.v2 = v_f32_mac_b(f3.v2, w3.v2, acc.v2);
            }

            float64_pair_t op;
            M5_SILU2(acc.v1, acc.v2, op.v1, op.v2);
            int5 oc_q = {c, t, 0, 0, 0};
            v_bf16_st_tnsr(oc_q, qkv_out, v_convert_f32_to_bf16_all_b(op));

            b0 = b1; b1 = b2; b2 = bx_true;
            bx = bx_next;

            if (save_snaps) {
                int5 oc = {c, 0, t, 0, 0};
                v_bf16_st_tnsr(oc, conv_out, b0); oc[1] = 1;
                v_bf16_st_tnsr(oc, conv_out, b1); oc[1] = 2;
                v_bf16_st_tnsr(oc, conv_out, b2);
            }
        }
        if (!save_snaps && t1 == N) {
            int5 oc = {c, 0, 0, 0, 0};
            v_bf16_st_tnsr(oc, conv_out, b0); oc[1] = 1;
            v_bf16_st_tnsr(oc, conv_out, b1); oc[1] = 2;
            v_bf16_st_tnsr(oc, conv_out, b2);
        }
    }
}
#undef M5_SILU2
