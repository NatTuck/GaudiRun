// DSV4.1f 24-TPC Physical MXFP4 (68 B/row) idx_k -> FP8_143 + per-row F32 PoT k_scale Unpacker.
// Unpacks 4 keys per iteration (2-sub-iteration loop -> 0 VLM spills) into FP8_143 [256, cap/2] + k_scale f32 [cap].
// Table-free (0 LOOKUP, 0 CALC_FP_SPECIAL), 0 VLM spills.
//
// Tensors (TPC dim 0 fastest):
//   0: ik_f4     u8   [256, max_cmp/4]
//   1: ik_sc     u8   [16,  max_cmp/4]
//   2: ik_f8     u8   [256, cap_out/2]  (2 keys x 128 FP8_143 bytes per row = [128, cap_out])
//   3: ik_kscale f32  [cap_out]         (per-key F32 PoT scale)
//   4: pos_buf   i32  [1]
//   5: idx_pt    i32  [129, N_phys] page table; dims {1,1} => legacy unpaged (never dereferenced, slot_b unused).
//      Paged: ik_f4 / ik_sc frames as idx_unpack_f4; < 0 => zero FP8 rows + k_scale 1.0f (fail-closed).
// Index space: [n_quads] or [24] when (ratio & 0x200) != 0 (balanced 24-TPC).
// Params: start_quad, n_rows, ratio (bits[0..7]=1|2, 0x100=zero_base_dst, 0x200=balanced 24-TPC), slot_b.
#include "g2m_math_gaudi2.h"

static inline g2m_pot_scale_t bf16_row128_scale_nospill(bfloat128 x) {
    const float64_pair_t xf = v_convert_bf16_to_f32_all_b(x);
    float64 v = v_f32_max_b(v_f32_abs_b(xf.v1), v_f32_abs_b(xf.v2));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    v = v_f32_max_b(v, v_f32_mov_group_b(v, 0xffffffff, 63, 0));
    float64 amax = (float64)0.0f;
#pragma loop_unroll(1)
    for (int lane = 0; lane < 8; ++lane) {
        const uchar256 bc = (unsigned char)(0x80 | lane);
        amax = v_f32_max_b(amax, v_f32_shuffle_b(v, bc, 0, v));
    }
    return g2m_pot_scale_from_amax(amax);
}

void main(tensor ik_f4, tensor ik_sc, tensor ik_f8, tensor ik_kscale, tensor pos_buf, tensor idx_pt,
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

    const uint64 lanes_u = read_lane_id_4b_b();
    const int64 lane_id = (int64)lanes_u;
    const uint64 g4_u = lanes_u >> 4;

    const int use_pt = (get_dim_size(idx_pt, 0) > 1);
    int iq_beg = start[0];
    int iq_end = end[0];
    if (balanced) {
        const int n_quads = (n_rows + 3) >> 2;
        iq_beg = (n_quads * start[0]) / 24;
        iq_end = (n_quads * end[0]) / 24;
    }

#pragma loop_unroll(1)
    for (int iq = iq_beg; iq < iq_end; ++iq) {
        const int q = q0 + iq;
        const int r = q << 2;
        if (r >= row_lim) break;
        const int r_dst = zero_base_dst ? (iq << 2) : r;

        int qrow = q, pg_b = 0;
        if (use_pt) {
            int5 ptc = {q >> 11, slot_b, 0, 0, 0};
            pg_b = s_i32_ld_g((__global__ int*)gen_addr(ptc, idx_pt));
            qrow = q & (G2M_KV_PAGE_QUADS - 1);
        }
        if (pg_b < 0) {  // unmapped page: zero FP8 rows, k_scale = 1.0f (fail-closed)
            int5 oz = {0, r_dst >> 1, 0, 0, 0};
            v_u8_st_tnsr(oz, ik_f8, (uchar256)0);
            if (r + 2 < row_lim) { oz[1] = (r_dst >> 1) + 1; v_u8_st_tnsr(oz, ik_f8, (uchar256)0); }
            int5 ksz = {r_dst, 0, 0, 0, 0};
            v_f32_st_tnsr_partial(ksz, ik_kscale, (float64)1.0f, 3, 0);
            continue;
        }
        int5 dc = {0, qrow, pg_b, 0, 0};
        const uchar256 pk4 = v_u8_ld_tnsr_b(dc, ik_f4, SW_L0CS);
        const uchar256 sc_raw = v_u8_ld_tnsr_b(dc, ik_sc, SW_L0CS);
        const ushort256 sc_u16 = convert_uchar256_to_ushort256(sc_raw, SW_LINEAR);
        const uint128 sc_u32 = convert_ushort128_to_uint128(sc_u16.v1, SW_LINEAR);
        const float64 sc16 = as_float64(((int64)sc_u32.v1) << 23);
        const float64 d0 = v_f32_mov_dual_group_all_b(sc16, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);

        uchar256 lo_u8, hi_u8;
        G2M_MXFP4_UNPACK_ASH(pk4, lo_u8, hi_u8);
        const bfloat256 lo_bf = convert_minifloat256_to_bfloat256(*((minifloat256*)&lo_u8), SW_LINEAR);
        const bfloat256 hi_bf = convert_minifloat256_to_bfloat256(*((minifloat256*)&hi_u8), SW_LINEAR);

        float64 sc4 = (float64)1.0f;
#pragma loop_unroll(1)
        for (int sub = 0; sub < 2; ++sub) {
            if (sub == 1 && (r + 2 >= row_lim)) break;
            const unsigned int g1 = sub ? 0x20u : 0u;
            const uint64 uka = (g4_u | g1 | 0x80u) * 0x01010101u;
            const uint64 ukb = ((g4_u + 4u) | g1 | 0x80u) * 0x01010101u;
            const float64 sa = v_f32_shuffle_b(d0, *((const uchar256*)&uka), 0, d0);
            const float64 sb = v_f32_shuffle_b(d0, *((const uchar256*)&ukb), 0, d0);
            const bfloat128 lb = sub ? lo_bf.v2 : lo_bf.v1;
            const bfloat128 hb = sub ? hi_bf.v2 : hi_bf.v1;
            const float128 lf = convert_bfloat128_to_float128(lb, SW_LINEAR);
            const float128 hf = convert_bfloat128_to_float128(hb, SW_LINEAR);
            float64_pair_t fa = {(lf.v1 * 64.0f) * sa, (hf.v1 * 64.0f) * sa};
            float64_pair_t fb = {(lf.v2 * 64.0f) * sb, (hf.v2 * 64.0f) * sb};
            const bfloat128 ka = v_convert_f32_to_bf16_all_b(fa);
            const bfloat128 kb = v_convert_f32_to_bf16_all_b(fb);
            const g2m_pot_scale_t psa = bf16_row128_scale_nospill(ka);
            const g2m_pot_scale_t psb = bf16_row128_scale_nospill(kb);
            sc4 = v_f32_sel_eq_i32_b(lane_id, (sub << 1),     psa.scale, sc4);
            sc4 = v_f32_sel_eq_i32_b(lane_id, (sub << 1) + 1, psb.scale, sc4);
            int5 oc = {0, (r_dst >> 1) + sub, 0, 0, 0};
            v_u8_st_tnsr(oc, ik_f8, g2m_bf16_pair_to_f8_143_fast_sub(ka * psa.inv_bf16, kb * psb.inv_bf16));
        }
        int5 ksc = {r_dst, 0, 0, 0, 0};
        v_f32_st_tnsr_partial(ksc, ik_kscale, sc4, 3, 0);
    }
}
