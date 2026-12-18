// DSV4.1f 24-TPC Physical MXFP4 (68 B/row) idx_k -> BF16 Unpacker (for >32K index_mirror sync & seed_long_ctx).
// Unpacks 4 keys per iteration with zero VLM spills and 0 LOOKUP/CALC_FP_SPECIAL.
//
// Tensors (TPC dim 0 fastest):
//   ik_f4    u8   [256, max_cmp/4]
//   ik_sc    u8   [16,  max_cmp/4]
//   ik_bf16  bf16 [128, max_cmp]
//   pos_buf  i32  [1]
//   idx_pt   i32  [129, N_phys] page table; dims {1,1} => legacy unpaged (never dereferenced, slot_b unused).
//            Paged: ik_f4 u8 [256, 2048, P] / ik_sc u8 [16, 2048, P], strides[2] = 557056; frame = idx_pt[q >> 11, slot_b],
//            < 0 => writes zero BF16 keys (fail-closed).
// Index space: [n_quads] where n_quads = (n_rows + 3) / 4, OR [24] when (ratio & 0x200) != 0 (balanced 24-TPC).
// Params: start_quad (if <0, read pos_buf[0] >> (2 + (r_val==2?1:0))), n_rows,
//         ratio: bits[0..7]=1|2, bit 8 (0x100)=zero_base_dst (write dst row iq<<2), bit 9 (0x200)=balanced 24-TPC grid,
//         slot_b (logical slot column of idx_pt; paged mode only).
#include "g2m_math_gaudi2.h"
#include "dsv41_compact_kv_unpack_gaudi2.h"

void main(tensor ik_f4, tensor ik_sc, tensor ik_bf16, tensor pos_buf, tensor idx_pt,
          int start_quad, int n_rows, int ratio, int slot_b)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    const int r_val = ratio & 0xff;
    const int zero_base_dst = ((ratio & 0x100) != 0);
    const int balanced = ((ratio & 0x200) != 0);

    int q0 = start_quad;
    if (q0 < 0) {
        int5 pc = {0, 0, 0, 0, 0};
        const int p = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
        q0 = (r_val == 2) ? (p >> 3) : (p >> 2);
    }
    const int row_base = q0 << 2;
    const int row_lim = row_base + n_rows;

    const uint64 g4_u = read_lane_id_4b_b() >> 4;
    const uint64 uk0 = (g4_u | 0x80u) * 0x01010101u;
    const uint64 uk1 = ((g4_u + 4u) | 0x80u) * 0x01010101u;
    const uint64 uk2 = (g4_u | 0x20u | 0x80u) * 0x01010101u;
    const uint64 uk3 = ((g4_u + 4u) | 0x20u | 0x80u) * 0x01010101u;
    const uchar256 sh_k0 = *((const uchar256*)&uk0);
    const uchar256 sh_k1 = *((const uchar256*)&uk1);
    const uchar256 sh_k2 = *((const uchar256*)&uk2);
    const uchar256 sh_k3 = *((const uchar256*)&uk3);

    const int use_pt = (get_dim_size(idx_pt, 0) > 1);
    int iq_beg = start[0];
    int iq_end = end[0];
    if (balanced) {
        const int n_quads = (n_rows + 3) >> 2;
        iq_beg = (n_quads * start[0]) / 24;
        iq_end = (n_quads * end[0]) / 24;
    }

    int cached_lpg = -1;
    int cached_pg_b = 0;
    const int full_quad_end = (row_lim - row_base) >> 2;  // every iq < full_quad_end has all 4 rows < row_lim
    int iq = iq_beg;
#pragma loop_unroll(1)
    for (; iq < iq_end; ) {
        const int q = q0 + iq;
        const int r = q << 2;
        if (r >= row_lim) break;
        int qrow = q, pg_b = 0;
        if (use_pt) {
            const int lpg = q >> 11;
            if (lpg != cached_lpg) {
                int5 ptc = {lpg, slot_b, 0, 0, 0};
                cached_pg_b = s_i32_ld_g((__global__ int*)gen_addr(ptc, idx_pt));
                cached_lpg = lpg;
            }
            pg_b = cached_pg_b;
            qrow = q & (G2M_KV_PAGE_QUADS - 1);
        }
        int run_end = (iq_end < full_quad_end) ? iq_end : full_quad_end;
        if (use_pt) {
            const int pg_lim = iq + (G2M_KV_PAGE_QUADS - qrow);
            if (pg_lim < run_end) run_end = pg_lim;
        }
        if (pg_b >= 0 && run_end - iq >= 2) {
            // Post-9C L4-3: 1-quad ping-pong software pipeline (4 live uchar256 regs -> 0 VLM spills + HBM MLP!)
            int5 dc = {0, qrow, pg_b, 0, 0};
            uchar256 pk_cur = v_u8_ld_tnsr_b(dc, ik_f4, SW_L0CS);
            uchar256 sc_cur = v_u8_ld_tnsr_b(dc, ik_sc, SW_L0CS);
            dc[1] = qrow + 1;
            uchar256 pk_nxt = v_u8_ld_tnsr_b(dc, ik_f4, SW_L0CS);
            uchar256 sc_nxt = v_u8_ld_tnsr_b(dc, ik_sc, SW_L0CS);
            const int dst0 = zero_base_dst ? (iq << 2) : r;
            const int n_run = run_end - iq;
#pragma loop_unroll(1)
            for (int k = 0; k < n_run - 2; ++k) {
                bfloat128 k0, k1, k2, k3;
                G2M_UNPACK_IDX_F4_X4_LOADED(pk_cur, sc_cur, sh_k0, sh_k1, sh_k2, sh_k3, k0, k1, k2, k3);
                const int rd = dst0 + (k << 2);
                int5 oc = {0, rd, 0, 0, 0};
                v_bf16_st_tnsr(oc, ik_bf16, k0); oc[1] = rd + 1;
                v_bf16_st_tnsr(oc, ik_bf16, k1); oc[1] = rd + 2;
                v_bf16_st_tnsr(oc, ik_bf16, k2); oc[1] = rd + 3;
                v_bf16_st_tnsr(oc, ik_bf16, k3);
                pk_cur = pk_nxt;
                sc_cur = sc_nxt;
                dc[1] = qrow + k + 2;
                pk_nxt = v_u8_ld_tnsr_b(dc, ik_f4, SW_L0CS);
                sc_nxt = v_u8_ld_tnsr_b(dc, ik_sc, SW_L0CS);
            }
            {
                bfloat128 k0, k1, k2, k3;
                G2M_UNPACK_IDX_F4_X4_LOADED(pk_cur, sc_cur, sh_k0, sh_k1, sh_k2, sh_k3, k0, k1, k2, k3);
                const int rd = dst0 + ((n_run - 2) << 2);
                int5 oc = {0, rd, 0, 0, 0};
                v_bf16_st_tnsr(oc, ik_bf16, k0); oc[1] = rd + 1;
                v_bf16_st_tnsr(oc, ik_bf16, k1); oc[1] = rd + 2;
                v_bf16_st_tnsr(oc, ik_bf16, k2); oc[1] = rd + 3;
                v_bf16_st_tnsr(oc, ik_bf16, k3);
                G2M_UNPACK_IDX_F4_X4_LOADED(pk_nxt, sc_nxt, sh_k0, sh_k1, sh_k2, sh_k3, k0, k1, k2, k3);
                oc[1] = rd + 4; v_bf16_st_tnsr(oc, ik_bf16, k0);
                oc[1] = rd + 5; v_bf16_st_tnsr(oc, ik_bf16, k1);
                oc[1] = rd + 6; v_bf16_st_tnsr(oc, ik_bf16, k2);
                oc[1] = rd + 7; v_bf16_st_tnsr(oc, ik_bf16, k3);
            }
            iq = run_end;
            continue;
        }
        const int r_dst = zero_base_dst ? (iq << 2) : r;
        bfloat128 k0 = (bfloat128)0, k1 = (bfloat128)0, k2 = (bfloat128)0, k3 = (bfloat128)0;
        if (pg_b >= 0) {
            G2M_UNPACK_IDX_F4_X4_TO_BF16(ik_f4, ik_sc, qrow, pg_b, sh_k0, sh_k1, sh_k2, sh_k3, k0, k1, k2, k3);
        }
        int5 oc = {0, r_dst, 0, 0, 0};
        v_bf16_st_tnsr(oc, ik_bf16, k0);
        if (r + 1 < row_lim) { oc[1] = r_dst + 1; v_bf16_st_tnsr(oc, ik_bf16, k1); }
        if (r + 2 < row_lim) { oc[1] = r_dst + 2; v_bf16_st_tnsr(oc, ik_bf16, k2); }
        if (r + 3 < row_lim) { oc[1] = r_dst + 3; v_bf16_st_tnsr(oc, ik_bf16, k3); }
        ++iq;
    }
}
