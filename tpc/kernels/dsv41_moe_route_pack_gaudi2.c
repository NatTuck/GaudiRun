// DSV4.1f Stage-1 24-TPC SRAM Route Packer for Large-Batch Direct MME Routed MoE (e.g. TG=1024).
// Each of 24 TPCs scans only TG/24 tokens (24x fewer scalar HBM loads than per-expert scanning!),
// counts hits in 1-cycle SLM cnt[48], and writes compact per-TPC hit lists to on-chip SRAM (~294 KiB).
//
// Tensors (TPC dim 0 fastest):
//   idx_local  i32 [J * TG]             (1D flattened [J, TG]; J = 6)
//   sram_cnt   i32 [64, 24]             (SRAM: hits per (expert e, tpc p))
//   sram_hits  i32 [64, E_loc, 24]      (SRAM: packed (t << 4) | j hits in ascending (t, j) order!)
//   hbm_cnt    i32 [64, 24]             (HBM mirror of sram_cnt for overlapped PDMA_RX -> Host!)
//   tok_active i32 [TG]                 (optional per-token active mask when (e_loc >> 17) & 1)
// Index space: [24]. Params: jj (top_k, e.g. 6), e_loc (bits 0..15=E_loc, bit 16=skip_hits, bit 17=use_tok_active).
#include "g2m_math_gaudi2.h"

__local__ int loc_cnt[384];

void main(tensor idx_local, tensor sram_cnt, tensor sram_hits, tensor hbm_cnt, tensor tok_active, int jj, int e_loc)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int tot = get_dim_size(idx_local, 0);
    const int TG = tot / jj;
    const int max_per_tpc = get_dim_size(sram_hits, 0);
    const int skip_hits = (e_loc >> 16) & 1;
    const int use_tok_active = (e_loc >> 17) & 1;
    e_loc = e_loc & 0xffff;

    for (int p = start[0]; p < end[0]; ++p) {
        for (int e = 0; e < e_loc; ++e) loc_cnt[e] = 0;

        const int t0 = (TG * p) / 24;
        const int t1 = (TG * (p + 1)) / 24;
        int idx_p = t0 * jj;

#pragma loop_unroll(1)
        for (int t = t0; t < t1; ++t) {
            if (use_tok_active) {
                int5 ac = {t, 0, 0, 0, 0};
                if (s_i32_ld_g((__global__ int*)gen_addr(ac, tok_active)) == 0) {
                    int5 ic = {idx_p, 0, 0, 0, 0};
                    v_i32_st_tnsr_partial(ic, idx_local, (int64)(-1), jj - 1, 0);
                    idx_p += jj;
                    continue;
                }
            }
            for (int j = 0; j < jj; ++j, ++idx_p) {
                int5 ic = {idx_p, 0, 0, 0, 0};
                const int le = s_i32_ld_g((__global__ int*)gen_addr(ic, idx_local));
                if (le >= 0 && le < e_loc) {
                    const int pos = loc_cnt[le];
                    if (!skip_hits && pos < max_per_tpc) {
                        int5 hc = {pos, le, p, 0, 0};
                        v_i32_st_tnsr_partial(hc, sram_hits, (int64)((t << 4) | j), 0, 0);
                    }
                    loc_cnt[le] = pos + 1;
                }
            }
        }

        for (int e = 0; e < e_loc; ++e) {
            int5 cc = {e, p, 0, 0, 0};
            const int c = loc_cnt[e];
            v_i32_st_tnsr_partial(cc, sram_cnt, (int64)c, 0, 0);
            v_i32_st_tnsr_partial(cc, hbm_cnt, (int64)c, 0, 0);
        }
    }
}
