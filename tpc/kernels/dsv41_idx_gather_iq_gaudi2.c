// DSV4.1f 24-TPC Batched Shared-Page Indexer Query Gather (HBM iq -> SRAM s_iq[128, 32, 16]).
// Phase 6 W2.1 (Topic 2A): Gathers up to 16 token queries sharing a physical idx_k page into contiguous
// 128 KiB SRAM input for exact F32 Direct MME `p_idx_dot_t16_8192`.
//   - Token indices t[0..15] packed into 4 scalar int32 params tmap0..tmap3 (0xff = unused -> zeroed).
//   - Power-of-2 index-space decomposition (grid = {64}: w = idx >> 2, h0 = (idx & 3) << 3) -> 0 udiv_4step.
//   - Zero VLM spills (0 st_l_v, 0 ld_l_v), zero st_g, zero special-function ops.
//
// Tensors (TPC dim 0 fastest):
//   iq_hbm   bf16 [128, 32, T_full]  (HBM input)
//   sram_iq  bf16 [128, 32, 16]      (SRAM output, 128 KiB)
// Index space: [64].
// Params: tmap0, tmap1, tmap2, tmap3 (packed 16x uint8 token indices; 0xff = inactive).
#include "g2m_math_gaudi2.h"

void main(tensor iq_hbm, tensor sram_iq, int tmap0, int tmap1, int tmap2, int tmap3)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T_full = get_dim_size(iq_hbm, 2);
    const bfloat128 z = (bfloat128)0;

    for (int idx = start[0]; idx < end[0]; ++idx) {
        const int w = idx >> 2;
        const int h0 = (idx & 3) << 3;
        const int grp = w >> 2;
        const int sh = (w & 3) << 3;
        const int word = (grp == 0) ? tmap0 : ((grp == 1) ? tmap1 : ((grp == 2) ? tmap2 : tmap3));
        const int t = (word >> sh) & 0xff;

        if (t < T_full) {
#pragma loop_unroll(1)
            for (int h = 0; h < 8; ++h) {
                int5 ic = {0, h0 + h, t, 0, 0};
                int5 oc = {0, h0 + h, w, 0, 0};
                const bfloat128 v = v_bf16_ld_tnsr_b(ic, iq_hbm);
                v_bf16_st_tnsr(oc, sram_iq, v);
            }
        } else {
#pragma loop_unroll(1)
            for (int h = 0; h < 8; ++h) {
                int5 oc = {0, h0 + h, w, 0, 0};
                v_bf16_st_tnsr(oc, sram_iq, z);
            }
        }
    }
}
