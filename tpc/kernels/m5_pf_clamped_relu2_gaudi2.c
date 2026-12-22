// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct Prefill 24-TPC Clamped Squared-ReLU over flat rows [0..r_tot).
// Pure 128-wide bfloat128 2-piece BF16-ULP-tuned polynomial (zero F32 conversions,
// zero reciprocals, zero LUTs, 0/0 VLM spills) + double-buffered 512-elem HBM prefetch.
// Tensors (dim 0 fastest):
//   act_in   bf16 [F, R_flat]
//   act_out  bf16 [F, R_flat]  (may alias act_in for in-place execution)
// Scalar params:
//   SRF 0: clamp_scale (float, 16.0f)
//   SRF 1: r_tot       (int, active padded rows <= R_flat)
// Index space: [24].
#include "m5_math_gaudi2.h"

void main(tensor act_in, tensor act_out, float clamp_scale, int r_tot)
{
    if (r_tot <= 0) return;

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int F = get_dim_size(act_in, 0);
    const int per = (r_tot + 23) / 24;

    const bf16 inv_s   = (bf16)ink_srecip(clamp_scale);
    const bf16 scale_b = (bf16)clamp_scale;
    const bf16 umax_s  = (bf16)(3.875f * clamp_scale);
    const bf16 sb0_s   = (bf16)(0.98828125f        * clamp_scale);
    const bf16 sb1_s   = (bf16)(0.0257568359375f   * clamp_scale);
    const bf16 sb2_s   = (bf16)(-0.0279541015625f  * clamp_scale);
    const bf16 sb3_s   = (bf16)(0.0216064453125f   * clamp_scale);
    const bf16 sb4_s   = (bf16)(-0.00799560546875f * clamp_scale);

#define M5_PF_RELU2_ONE(X, SD, SR) do { \
        const bfloat128 _y = v_bf16_min_b(v_bf16_max_b((X), (bf16)0.0f), umax_s); \
        const bfloat128 _u = _y * inv_s; \
        const bfloat128 _q = _u * _u; \
        bfloat128 _p0 = v_bf16_mac_b(_q, (bf16)(-0.01708984375f), (bfloat128)(bf16)0.1044921875f); \
        _p0 = v_bf16_mac_b(_p0, _q, (bfloat128)(bf16)(-0.326171875f)); \
        _p0 = v_bf16_mac_b(_p0, _q, (bfloat128)(bf16)1.0f); \
        _p0 = _p0 * _y; \
        const bfloat128 _t = _u - (bf16)2.5f; \
        bfloat128 _p1 = v_bf16_mac_b(_t, sb4_s, (bfloat128)sb3_s); \
        _p1 = v_bf16_mac_b(_p1, _t, (bfloat128)sb2_s); \
        _p1 = v_bf16_mac_b(_p1, _t, (bfloat128)sb1_s); \
        _p1 = v_bf16_min_b(v_bf16_mac_b(_p1, _t, (bfloat128)sb0_s), scale_b); \
        const bfloat128 _th = v_bf16_sel_less_bf16_b(_u, (bf16)1.375f, _p0, _p1); \
        int5 _sc = {(SD), (SR), 0, 0, 0}; \
        v_bf16_st_tnsr(_sc, act_out, _th * _th); \
    } while (0)

    for (int tid = start[0]; tid < end[0]; ++tid) {
        const int r0 = tid * per;
        int r1 = r0 + per;
        if (r1 > r_tot) r1 = r_tot;
        if (r0 >= r1) continue;

        int5 lc0 = {0,   r0, 0, 0, 0};
        int5 lc1 = {128, r0, 0, 0, 0};
        int5 lc2 = {256, r0, 0, 0, 0};
        int5 lc3 = {384, r0, 0, 0, 0};
        bfloat128 x0 = v_bf16_ld_tnsr_b(lc0, act_in, SW_L0CS);
        bfloat128 x1 = v_bf16_ld_tnsr_b(lc1, act_in, SW_L0CS);
        bfloat128 x2 = v_bf16_ld_tnsr_b(lc2, act_in, SW_L0CS);
        bfloat128 x3 = v_bf16_ld_tnsr_b(lc3, act_in, SW_L0CS);

        #pragma loop_unroll(1)
        for (int r = r0; r < r1; ++r) {
            #pragma loop_unroll(1)
            for (int d = 0; d < F - 512; d += 512) {
                int5 pc0 = {d + 512, r, 0, 0, 0};
                int5 pc1 = {d + 640, r, 0, 0, 0};
                int5 pc2 = {d + 768, r, 0, 0, 0};
                int5 pc3 = {d + 896, r, 0, 0, 0};
                const bfloat128 nx0 = v_bf16_ld_tnsr_b(pc0, act_in, SW_L0CS);
                const bfloat128 nx1 = v_bf16_ld_tnsr_b(pc1, act_in, SW_L0CS);
                const bfloat128 nx2 = v_bf16_ld_tnsr_b(pc2, act_in, SW_L0CS);
                const bfloat128 nx3 = v_bf16_ld_tnsr_b(pc3, act_in, SW_L0CS);
                M5_PF_RELU2_ONE(x0, d,       r);
                M5_PF_RELU2_ONE(x1, d + 128, r);
                M5_PF_RELU2_ONE(x2, d + 256, r);
                M5_PF_RELU2_ONE(x3, d + 384, r);
                x0 = nx0; x1 = nx1; x2 = nx2; x3 = nx3;
            }
            const int nr = (r + 1 < r1) ? (r + 1) : r;
            int5 pc0 = {0,   nr, 0, 0, 0};
            int5 pc1 = {128, nr, 0, 0, 0};
            int5 pc2 = {256, nr, 0, 0, 0};
            int5 pc3 = {384, nr, 0, 0, 0};
            const bfloat128 nx0 = v_bf16_ld_tnsr_b(pc0, act_in, SW_L0CS);
            const bfloat128 nx1 = v_bf16_ld_tnsr_b(pc1, act_in, SW_L0CS);
            const bfloat128 nx2 = v_bf16_ld_tnsr_b(pc2, act_in, SW_L0CS);
            const bfloat128 nx3 = v_bf16_ld_tnsr_b(pc3, act_in, SW_L0CS);
            M5_PF_RELU2_ONE(x0, F - 512, r);
            M5_PF_RELU2_ONE(x1, F - 384, r);
            M5_PF_RELU2_ONE(x2, F - 256, r);
            M5_PF_RELU2_ONE(x3, F - 128, r);
            x0 = nx0; x1 = nx1; x2 = nx2; x3 = nx3;
        }
    }
#undef M5_PF_RELU2_ONE
}
