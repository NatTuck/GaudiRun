// DSV4.1f Direct MME Batched Shared-Page ReLU*iw Head Reduction (24-TPC, 4-way FMA unrolled, TW=16).
// Phase 6 W2.1 (Topic 2A): Stage 3 of Shared-Page Batched F32 Direct MME Indexer (`p_idx_dot_t16_8192`).
//   - Bit-exact FMA reduction parity (0.000000 max abs diff) with `dsv41_indexer_mme_reduce_paged_gaudi2.c`.
//   - Scatters up to 16 tokens from SRAM `dots_f32[8192, 32, 16]` directly into HBM `scores[stride, T_full]`
//     using packed token-index map `tmap0..tmap3` (byte w = t_idx in [0..T_full-1] or 0xff = unused).
//   - P0 C-7 Fail-Closed: single scalar page-table check against representative `rep_slot` at entry.
//   - Zero VLM spills (0 st_l_v, 0 ld_l_v), zero udiv_4step, zero st_g.
//
// Tensors (TPC dim 0 fastest):
//   dots_f32  f32 [8192, 32, 16]    (SRAM output of Direct MME p_idx_dot_t16_8192)
//   iw        f32 [32, T_full]      (HBM)
//   pos_buf   i32 [T_full]          (HBM; < 0 => inactive token skipped)
//   scores    f32 [stride, T_full]  (HBM; stride == 65536 or flags&0x100 => 64K ring wrap)
//   idx_pt    i32 [129, N_phys]     (HBM page table; dims {1,1} => unpaged linear)
// Index space: [2048] = 128 * 16.
// Params:
//   k_base:          starting compressed key index (multiple of 8192)
//   rep_slot_ratio:  (rep_slot << 8) | (ratio & 0xff)
//   flags:           bit 8 (0x100) = stream_seg (64K ring wrap)
//   tmap0..tmap3:    16 packed uint8 token indices (0xff = inactive)
#include "g2m_math_gaudi2.h"

__local__ float iw_loc[32];

void main(tensor dots_f32, tensor iw, tensor pos_buf, tensor scores, tensor idx_pt,
          int k_base, int rep_slot_ratio, int flags, int tmap0, int tmap1, int tmap2, int tmap3)
{
    if (k_base < 0) return;

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T_full = get_dim_size(iw, 1);

    const int rep_slot = (rep_slot_ratio >> 8) & 0xffff;
    const int ratio = rep_slot_ratio & 0xff;
    const int stream_seg = ((flags & 0x100) != 0);
    const int wrap_64k = stream_seg || (get_dim_size(scores, 0) == 65536);
    const int k_seg_end = (k_base & ~65535) + 65536;

    const int pt_pages = get_dim_size(idx_pt, 0);
    const int use_pt = (pt_pages > 1);
    int page_mapped = 1;
    if (use_pt) {
        const int pg_idx = k_base >> 13;
        if (pg_idx >= pt_pages) {
            page_mapped = 0;
        } else {
            int5 ptc = {pg_idx, rep_slot, 0, 0, 0};
            const int pg_b = s_i32_ld_g((__global__ int*)gen_addr(ptc, idx_pt));
            page_mapped = (pg_b >= 0);
        }
    }

    const int64 lane_id = (int64)read_lane_id_4b_b();
    int cached_wt = -1;
    int cached_t = 0xff;
    int cached_N_eff = 0;

    int wt = start[0] >> 7;
    int v = start[0] & 127;
    for (int idx = start[0]; idx < end[0]; ++idx) {
        if (wt != cached_wt) {
            cached_wt = wt;
            const int grp = wt >> 2;
            const int sh = (wt & 3) << 3;
            const int word = (grp == 0) ? tmap0 : ((grp == 1) ? tmap1 : ((grp == 2) ? tmap2 : tmap3));
            const int t = (word >> sh) & 0xff;
            cached_t = t;
            int N_eff = 0;
            if (t < T_full) {
                int5 ptc = {t, 0, 0, 0, 0};
                const int raw_p = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf));
                if (raw_p >= 0) {
                    const int pt = raw_p + 1;
                    N_eff = (ratio == 2) ? (pt >> 1) : pt;
                }
            }
            if (stream_seg && N_eff > k_seg_end) N_eff = k_seg_end;
            cached_N_eff = N_eff;
            if (N_eff > k_base && page_mapped) {
                for (int h = 0; h < 32; ++h) {
                    int5 wc = {h, t, 0, 0, 0};
                    iw_loc[h] = s_f32_ld_g((__global__ float*)gen_addr(wc, iw));
                }
            }
        }

        const int N_eff = cached_N_eff;
        const int j0 = k_base + (v << 6);
        if (j0 < N_eff) {
            float64 acc;
            if (!page_mapped) {
                acc = (float64)(-1.0e30f);
            } else {
                const int dv = v << 6;
                float64 acc0 = (float64)0.0f;
                float64 acc1 = (float64)0.0f;
                float64 acc2 = (float64)0.0f;
                float64 acc3 = (float64)0.0f;
#pragma loop_unroll(1)
                for (int h = 0; h < 32; h += 4) {
                    int5 dc0 = {dv, h + 0, wt, 0, 0};
                    int5 dc1 = {dv, h + 1, wt, 0, 0};
                    int5 dc2 = {dv, h + 2, wt, 0, 0};
                    int5 dc3 = {dv, h + 3, wt, 0, 0};
                    const float64 d0 = v_f32_ld_tnsr_b(dc0, dots_f32, SW_L0CS);
                    const float64 d1 = v_f32_ld_tnsr_b(dc1, dots_f32, SW_L0CS);
                    const float64 d2 = v_f32_ld_tnsr_b(dc2, dots_f32, SW_L0CS);
                    const float64 d3 = v_f32_ld_tnsr_b(dc3, dots_f32, SW_L0CS);
                    acc0 = v_f32_mac_b(v_f32_max_b(d0, 0.0f), iw_loc[h + 0], acc0);
                    acc1 = v_f32_mac_b(v_f32_max_b(d1, 0.0f), iw_loc[h + 1], acc1);
                    acc2 = v_f32_mac_b(v_f32_max_b(d2, 0.0f), iw_loc[h + 2], acc2);
                    acc3 = v_f32_mac_b(v_f32_max_b(d3, 0.0f), iw_loc[h + 3], acc3);
                }
                acc = (acc0 + acc1) + (acc2 + acc3);
                const int64 j_v = lane_id + j0;
                acc = v_f32_sel_less_i32_b(j_v, N_eff, acc, (float64)(-1.0e30f));
            }

            const int j_loc = wrap_64k ? (j0 & 65535) : j0;
            int5 sc = {j_loc, cached_t, 0, 0, 0};
            v_f32_st_tnsr(sc, scores, acc);
        }

        if (++v == 128) {
            v = 0;
            ++wt;
        }
    }
}
