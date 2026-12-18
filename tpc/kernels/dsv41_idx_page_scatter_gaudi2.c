// DSV4.1f Phase 4A Wave 3 Paged idx_k SP4 Cross-Page Scatter (0 VLM spills, 0 st_g, 100% table-free!).
// Scatters contiguous SP4 all_gather compact idx_k payload (`src_data u8[64, N]`, `src_sc u8[4, N]`)
// into paged 544 KiB unified frames (`cache_data u8[64, 8192, P]`, `cache_sc u8[4, 8192, P]`,
// `strides[2] = 557056`) starting at logical row `row0` for `slot_b` via `idx_pt i32[129, N_phys]`.
//
// Partitioned across up to 24 TPCs on 64-row physical boundaries (`64 * 4 B = 256 B` scale cacheline):
//   - Strictly disjoint 256 B HBM lines per TPC (ZERO false sharing!)
//   - Each 64-row block lies strictly inside one 8192-row page (`128 * 64 = 8192`) -> 1 pt lookup per 64 rows
//   - Unmapped / poisoned (`phys_pg < 0`) pages skip fail-closed
//
// Tensors (TPC dim 0 fastest):
//   src_data   u8  [64, N]
//   src_sc     u8  [4,  N]
//   cache_data u8  [64, 8192, P] (strides[2] = 557056)
//   cache_sc   u8  [4,  8192, P] (strides[2] = 557056)
//   idx_pt     i32 [129, N_phys]
// Index space: [24]. Params: row0 (int), n_rows (int), slot_b (int).
#include "g2m_math_gaudi2.h"

void main(tensor src_data, tensor src_sc, tensor cache_data, tensor cache_sc, tensor idx_pt,
          int row0, int n_rows, int slot_b)
{
    if (n_rows <= 0 || row0 < 0) return;

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int row_end = row0 + n_rows;
    const int b0 = row0 >> 6;
    const int b1 = (row_end - 1) >> 6;
    const int n_blks = b1 - b0 + 1;
    const int max_pg = get_dim_size(idx_pt, 0);

    for (int tid = start[0]; tid < end[0]; ++tid) {
        for (int bi = tid; bi < n_blks; bi += 24) {
            const int blk = b0 + bi;
            const int lpg = blk >> 7;  // 128 x 64-row blocks = 8192 rows/page
            if (lpg < 0 || lpg >= max_pg) continue;
            int5 ptc = {lpg, slot_b, 0, 0, 0};
            const int phys_pg = s_i32_ld_g((__global__ int*)gen_addr(ptc, idx_pt));
            if (phys_pg < 0) continue;

            int r_lo = blk << 6;
            if (r_lo < row0) r_lo = row0;
            int r_hi = (blk + 1) << 6;
            if (r_hi > row_end) r_hi = row_end;

            for (int r = r_lo; r < r_hi; ++r) {
                const int src_r = r - row0;
                const int dst_r = r & (G2M_KV_PAGE_ROWS - 1);
                int5 ic = {0, src_r, 0, 0, 0};
                int5 oc = {0, dst_r, phys_pg, 0, 0};
                const uchar256 vd = v_u8_ld_tnsr_b(ic, src_data, SW_L0CS);
                v_u8_st_tnsr_partial(oc, cache_data, vd, 63, 0);
                const uchar256 vs = v_u8_ld_tnsr_b(ic, src_sc, SW_L0CS);
                v_u8_st_tnsr_partial(oc, cache_sc, vs, 3, 0);
            }
        }
    }
}
