// DSV4.1f 24-TPC Paged/Linear MXFP4 (68 B/row) Single-Page (<=8192 keys) -> SRAM BF16 Unpacker.
// Phase 4B W2 (#3): Stage 1 of multi-slot B>=2 SRAM-direct Direct MME Indexer.
//   - Single scalar page-table lookup outside the quad loop (paged_idx==1); skips HBM reads when pg_b < 0
//     (Stage 3 fail-closed emits -1.0e30f) or when all k_cnt tokens in [t_base..t_base+k_cnt-1] are
//     inactive (pos_buf < 0) or shorter than k_base.
//   - Compatible with unpaged linear mode when idx_pt dims == {1, 1} (pg_b = 0, caller patches base).
//   - Zero VLM spills (0 st_l_v, 0 ld_l_v), zero udiv_4step (compile-time constant / 24), zero st_g.
//
// Tensors (TPC dim 0 fastest):
//   ik_f4   u8   [256, 2048, P] (paged, stride[2]=557056) OR [256, max_cmp/4] (linear single-slot)
//   ik_sc   u8   [16,  2048, P] (paged, stride[2]=557056) OR [16,  max_cmp/4] (linear single-slot)
//   sram_k  bf16 [128, 8192]    (SRAM destination s_k[buf], 2.0 MiB)
//   pos_buf i32  [T_full]       (HBM positions; < 0 => inactive token)
//   idx_pt  i32  [129, N_phys]  (page table; dims {1,1} => unpaged linear, never dereferenced)
// Index space: [24].
// Params:
//   k_base:   starting compressed key index (multiple of 8192 in paged mode; multiple of 4 in general)
//   slot_tok: (slot_b << 16) | (t_base & 0xffff)
//   ratio_k:  (k_cnt << 8) | (ratio & 0xff)  (k_cnt in 1..6; k_cnt==0 => unconditional 8192 rows)
//   flags:    bit 0 = force_full_page (unpack 8192 rows when active)
#include "g2m_math_gaudi2.h"
#include "dsv41_compact_kv_unpack_gaudi2.h"

void main(tensor ik_f4, tensor ik_sc, tensor sram_k, tensor pos_buf, tensor idx_pt,
          int k_base, int slot_tok, int ratio_k, int flags)
{
    if (k_base < 0) return;

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    const int slot_b = (slot_tok >> 16) & 0xffff;
    const int t_base = slot_tok & 0xffff;
    const int ratio = ratio_k & 0xff;
    const int k_cnt = (ratio_k >> 8) & 0xff;
    const int pos_dim = get_dim_size(pos_buf, 0);

    int clen_max = 0;
    if (k_cnt == 0) {
        clen_max = k_base + 8192;
    } else {
        for (int ki = 0; ki < k_cnt; ++ki) {
            const int tk = t_base + ki;
            if (tk >= pos_dim) break;
            int5 pc = {tk, 0, 0, 0, 0};
            const int p = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            if (p < 0) continue;
            const int pt = p + 1;
            const int c = (ratio == 2) ? (pt >> 1) : pt;
            if (c > clen_max) clen_max = c;
        }
        if (t_base == 0 && g2m_pos_is_gen_tree(pos_buf)) {
            int5 c17 = {17, 0, 0, 0, 0}, c18 = {18, 0, 0, 0, 0};
            const int m17 = s_i32_ld_g((__global__ int*)gen_addr(c17, pos_buf));
            const int p0 = s_i32_ld_g((__global__ int*)gen_addr(c18, pos_buf));
            const int gen_N = m17 & 0xff;
            const int gen_nr2 = (m17 >> 8) & 0xff;
            const int c_tree = (ratio == 2) ? ((p0 >> 1) + gen_nr2) : (p0 + gen_N);
            if (c_tree > clen_max) clen_max = c_tree;
        } else if (g2m_pos_is_multi_tree(pos_buf)) {
            const int bm = g2m_div_k_fold(t_base, 6);
            const int mh = g2m_mtree_hdr(pos_buf, bm);
            if ((mh & 1) != 0) {
                const int p0 = g2m_mtree_pos0(pos_buf, bm);
                const int gen_N = (mh >> 1) & 0x7f;
                const int gen_nr2 = (mh >> 8) & 0xff;
                const int c_tree = (ratio == 2) ? ((p0 >> 1) + gen_nr2) : (p0 + gen_N);
                if (c_tree > clen_max) clen_max = c_tree;
            }
        } else if (k_cnt == 6 && pos_dim == 6 && t_base == 0) {
            int5 p0c = {0, 0, 0, 0, 0}, p1c = {1, 0, 0, 0, 0}, p4c = {4, 0, 0, 0, 0};
            const int p0 = s_i32_ld_g((__global__ int*)gen_addr(p0c, pos_buf));
            if (p0 >= 0 &&
                s_i32_ld_g((__global__ int*)gen_addr(p1c, pos_buf)) == p0 + 1 &&
                s_i32_ld_g((__global__ int*)gen_addr(p4c, pos_buf)) == p0 + 1) {
                const int c_tree = (ratio == 2) ? ((p0 >> 1) + 3) : (p0 + 6);
                if (c_tree > clen_max) clen_max = c_tree;
            }
        }
    }
    if (clen_max <= k_base) return;

    int n_rows = ((flags & 1) != 0) ? 8192 : (clen_max - k_base);
    if (n_rows > 8192) n_rows = 8192;

    const int pt_pages = get_dim_size(idx_pt, 0);
    const int use_pt = (pt_pages > 1);
    int pg_b = 0;
    int q_base = k_base >> 2;
    if (use_pt) {
        const int pg_idx = k_base >> 13;
        if (pg_idx >= pt_pages) return;
        int5 ptc = {pg_idx, slot_b, 0, 0, 0};
        pg_b = s_i32_ld_g((__global__ int*)gen_addr(ptc, idx_pt));
        if (pg_b < 0) return;
        q_base = (k_base >> 2) & (G2M_KV_PAGE_QUADS - 1);
    }

    const int n_quads = (n_rows + 3) >> 2;
    const int iq_beg = (n_quads * start[0]) / 24;
    const int iq_end = (n_quads * end[0]) / 24;
    if (iq_beg >= iq_end) return;

    // Phase 9C-4B: Zero-SW_LINEAR BF16-native dual-quad MXFP4 -> natural BF16 unpack (exact UE8M0 (e+6)<<7, 0 VLM spills!)
    const ushort128 l16 = (ushort128)read_lane_id_2b_b();
    const ushort128 s_idx = l16 >> 2;
    const ushort128 sh_zip_lo = (s_idx & (ushort128)15) | ((s_idx & (ushort128)16) << 1);
    const ushort128 sh_zip_u16 = (sh_zip_lo | (sh_zip_lo << 8)) | (ushort128)0x8080;
    const uchar256 sh_zip = *((const uchar256*)&sh_zip_u16);

    const ushort128 sh_sc_lo = l16 >> 4;
    const ushort128 sh_sc_u16 = (sh_sc_lo | (sh_sc_lo << 8)) | (ushort128)0x8080;
    const uchar256 sh_sc = *((const uchar256*)&sh_sc_u16);

    const ushort128 rem = l16 & (ushort128)3;
    const bool128 m1 = v_u16_cmp_eq_b(rem, (unsigned short)1);
    const bool128 m2 = v_u16_cmp_eq_b(rem, (unsigned short)2);
    const bool128 m3 = v_u16_cmp_eq_b(rem, (unsigned short)3);
    const bool128 ms_odd = v_u16_cmp_neq_b(l16 & (ushort128)8, (unsigned short)0);

#define UNPACK_IDX_BF16_QUAD(PK_IN, SC_IN, K0_OUT, K1_OUT, K2_OUT, K3_OUT) do { \
        const ushort128_pair_t su_ = v_convert_u8_to_u16_all_b((SC_IN)); \
        const ushort128 s1a_ = v_u16_min_b(su_.v1 + (ushort128)6, (unsigned short)255) << 7; \
        const ushort128 s2a_ = v_u16_min_b(su_.v2 + (ushort128)6, (unsigned short)255) << 7; \
        const ushort128 s1u_ = v_u16_sel_eq_u16_b(su_.v1, (unsigned short)0, (ushort128)0, s1a_); \
        const ushort128 s2u_ = v_u16_sel_eq_u16_b(su_.v2, (unsigned short)0, (ushort128)0, s2a_); \
        const bfloat128 d1_ = v_bf16_mov_dual_group_all_b(*((const bfloat128*)&s1u_), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0); \
        const bfloat128 d2_ = v_bf16_mov_dual_group_all_b(*((const bfloat128*)&s2u_), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0); \
        const bfloat128 sc_bf_ = v_bf16_shuffle_vb(d2_, sh_sc, 0, v_bf16_shuffle_b(d1_, sh_sc, 0, d1_), ms_odd, 0); \
        uchar256 lo_u8_, hi_u8_; \
        G2M_MXFP4_UNPACK_ASH((PK_IN), lo_u8_, hi_u8_); \
        const bfloat128_pair_t lp_ = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&lo_u8_)); \
        const bfloat128_pair_t hp_ = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&hi_u8_)); \
        const bfloat128 a0_ = lp_.v1 * sc_bf_; \
        const bfloat128 a1_ = hp_.v1 * sc_bf_; \
        const bfloat128 a2_ = lp_.v2 * sc_bf_; \
        const bfloat128 a3_ = hp_.v2 * sc_bf_; \
        bfloat128 v0_ = v_bf16_shuffle_b(v_bf16_mov_dual_group_all_b(a0_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, a0_); \
        bfloat128 v1_ = v_bf16_shuffle_b(v_bf16_mov_dual_group_all_b(a0_, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, a0_); \
        bfloat128 v2_ = v_bf16_shuffle_b(v_bf16_mov_dual_group_all_b(a0_, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, a0_); \
        bfloat128 v3_ = v_bf16_shuffle_b(v_bf16_mov_dual_group_all_b(a0_, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, a0_); \
        v0_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a1_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v0_, m1, 0); \
        v1_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a1_, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v1_, m1, 0); \
        v2_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a1_, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v2_, m1, 0); \
        v3_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a1_, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v3_, m1, 0); \
        v0_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a2_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v0_, m2, 0); \
        v1_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a2_, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v1_, m2, 0); \
        v2_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a2_, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v2_, m2, 0); \
        v3_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a2_, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v3_, m2, 0); \
        (K0_OUT) = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a3_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v0_, m3, 0); \
        (K1_OUT) = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a3_, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v1_, m3, 0); \
        (K2_OUT) = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a3_, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v2_, m3, 0); \
        (K3_OUT) = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a3_, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v3_, m3, 0); \
    } while (0)

    const int iq_full = ((n_rows >> 2) < iq_end) ? (n_rows >> 2) : iq_end;
    int iq = iq_beg;
    if (iq + 2 <= iq_full) {
        int5 dca = {0, q_base + iq,     pg_b, 0, 0};
        int5 dcb = {0, q_base + iq + 1, pg_b, 0, 0};
        uchar256 pka = v_u8_ld_tnsr_b(dca, ik_f4, SW_L0CS);
        uchar256 sca = v_u8_ld_tnsr_b(dca, ik_sc, SW_L0CS);
        uchar256 pkb = v_u8_ld_tnsr_b(dcb, ik_f4, SW_L0CS);
        uchar256 scb = v_u8_ld_tnsr_b(dcb, ik_sc, SW_L0CS);
#pragma loop_unroll(1)
        for (; iq + 2 <= iq_full; iq += 2) {
            uchar256 npka = pka, nsca = sca, npkb = pkb, nscb = scb;
            if (iq + 4 <= iq_full) {
                dca[1] = q_base + iq + 2;
                dcb[1] = q_base + iq + 3;
                npka = v_u8_ld_tnsr_b(dca, ik_f4, SW_L0CS);
                nsca = v_u8_ld_tnsr_b(dca, ik_sc, SW_L0CS);
                npkb = v_u8_ld_tnsr_b(dcb, ik_f4, SW_L0CS);
                nscb = v_u8_ld_tnsr_b(dcb, ik_sc, SW_L0CS);
            }
            bfloat128 k0, k1, k2, k3;
            UNPACK_IDX_BF16_QUAD(pka, sca, k0, k1, k2, k3);
            const int r = iq << 2;
            int5 oc = {0, r, 0, 0, 0};
            v_bf16_st_tnsr(oc, sram_k, k0);
            oc[1] = r + 1; v_bf16_st_tnsr(oc, sram_k, k1);
            oc[1] = r + 2; v_bf16_st_tnsr(oc, sram_k, k2);
            oc[1] = r + 3; v_bf16_st_tnsr(oc, sram_k, k3);
            UNPACK_IDX_BF16_QUAD(pkb, scb, k0, k1, k2, k3);
            oc[1] = r + 4; v_bf16_st_tnsr(oc, sram_k, k0);
            oc[1] = r + 5; v_bf16_st_tnsr(oc, sram_k, k1);
            oc[1] = r + 6; v_bf16_st_tnsr(oc, sram_k, k2);
            oc[1] = r + 7; v_bf16_st_tnsr(oc, sram_k, k3);
            pka = npka; sca = nsca; pkb = npkb; scb = nscb;
        }
    }
    for (; iq < iq_end; ++iq) {
        int5 dc = {0, q_base + iq, pg_b, 0, 0};
        const uchar256 pk = v_u8_ld_tnsr_b(dc, ik_f4, SW_L0CS);
        const uchar256 sc = v_u8_ld_tnsr_b(dc, ik_sc, SW_L0CS);
        bfloat128 k0, k1, k2, k3;
        UNPACK_IDX_BF16_QUAD(pk, sc, k0, k1, k2, k3);
        const int r = iq << 2;
        int5 oc = {0, r, 0, 0, 0};
        v_bf16_st_tnsr(oc, sram_k, k0);
        if (r + 1 < n_rows) { oc[1] = r + 1; v_bf16_st_tnsr(oc, sram_k, k1); }
        if (r + 2 < n_rows) { oc[1] = r + 2; v_bf16_st_tnsr(oc, sram_k, k2); }
        if (r + 3 < n_rows) { oc[1] = r + 3; v_bf16_st_tnsr(oc, sram_k, k3); }
    }
#undef UNPACK_IDX_BF16_QUAD
}
