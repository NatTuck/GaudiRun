// DSV4.1f Physical Compact MXFP8/MXFP4 KV-Cache Commit (bit-exact E4M3FN/E2M1 + UE8M0/E4M3FN pack, 0 VLM spills!).
// Compacts BF16 latent/key rows straight into physical SoA payloads + scales:
//   qmode = 1: win_kv (D=512, group-32 E4M3FN + UE8M0 scales) -> cache_data u8[512, CAP, S], cache_sc u8[16, CAP, S]
//   qmode = 2: cmp_kv (D=512, group-16 E2M1 + E4M3FN scales) -> cache_data u8[256, CAP, S], cache_sc u8[32, CAP, S]
//   qmode = 3: idx_k  (D=128, group-32 E2M1 + UE8M0  scales) -> cache_data u8[64,  CAP, S], cache_sc u8[4,  CAP, S]
//
// Tensors (TPC dim 0 fastest):
//   src        bf16 [D, T]
//   cache_data u8   [D or D/2, CAP, S]
//   cache_sc   u8   [D/32 or D/16, CAP, S]
//   pos_buf    i32  [1 or T]
//   idx_pt     i32  [129, N_phys] page table (qmode 3 only; dims {1,1} => legacy unpaged, never dereferenced).
//              Paged qmode 3: cache_data u8 [64, 8192, P] / cache_sc u8 [4, 8192, P], strides[2] = 557056
//              (544 KiB frame, sc at +524288); phys page = idx_pt[row >> 13, kv_b], < 0 => fail-closed skip.
// Index space: [T].
// Params: qmode (1, 2 or 3), mod_cap (0 for linear cache), slot_mode (0=use pos_buf, 1=use pos_buf/2, 2=direct t),
//         slot_fold (KV-ABI v2).
// KV-ABI v2: slot_fold = K | (slot_base << 8) | (t0 << 16). 0 = legacy dims-derived slot (bit-identical to v1);
//   != 0 -> kv_b = slot_base + (K > 0 ? (t0 + t) / K : 0); tree detection only for legacy single-slot or K == 6 && t0 == 0.
#include "g2m_math_gaudi2.h"

static inline int64 q_e4m3fn_signed_code(float64 x) {
    const float64 ax = v_f32_min_b(v_f32_abs_b(x), 448.0f);
    const int64 ab = as_int64(ax);
    const int64 lsb = (ab >> 20) & 1;
    const int64 norm_c = ((ab + 0x0007ffff + lsb) >> 20) - 960;
    const int64 sub_c = v_convert_f32_to_i32_b(ax * 512.0f, SW_RHNE);
    int64 mag = v_i32_sel_grt_f32_b((float64)0.015625f, ax, sub_c, norm_c);
    mag = v_i32_min_b(v_i32_max_b(mag, 0), 126);
    const int64 sgn = (as_int64(x) >> 24) & 0x80;
    return v_i32_sel_eq_i32_b(mag, 0, 0, mag | sgn);
}

static inline int64 q_e2m1_code_scaled(float64 x, float64 sc) {
    const float64 a = v_f32_abs_b(x);
    int64 c = 0;
    c = v_i32_sel_grt_f32_b(a, sc * 0.25f, 1, c);
    c = v_i32_sel_geq_f32_b(a, sc * 0.75f, 2, c);
    c = v_i32_sel_grt_f32_b(a, sc * 1.25f, 3, c);
    c = v_i32_sel_geq_f32_b(a, sc * 1.75f, 4, c);
    c = v_i32_sel_grt_f32_b(a, sc * 2.5f,  5, c);
    c = v_i32_sel_geq_f32_b(a, sc * 3.5f,  6, c);
    c = v_i32_sel_grt_f32_b(a, sc * 5.0f,  7, c);
    const int64 sgn = v_i32_sel_less_f32_b(x, 0.0f, 8, 0);
    return c | sgn;
}

static inline int64 fast_e8m0_exp(float64 raw) {
    const int64 bits = as_int64(raw);
    const int64 exp = (bits >> 23) & 0xff;
    const int64 man = bits & 0x7fffff;
    const int64 bump = v_i32_sel_neq_i32_b(man, 0, 1, 0);
    return v_i32_min_b(v_i32_max_b(exp + bump, 1), 254);
}

static inline float64 e4m3fn_decode_pos(int64 code) {
    const int64 exp = (code >> 3) & 15;
    const int64 man = code & 7;
    const float64 f_norm = as_float64(((exp + 120) << 23) | (man << 20));
    const float64 f_sub = v_convert_i32_to_f32_b(man, 0) * (1.0f / 512.0f);
    return v_f32_sel_eq_i32_b(exp, 0, f_sub, f_norm);
}

static inline int64 qdq_e4m3fn_div6_code(float64 amax) {
    const float64 q = v_f32_min_b(amax * (1.0f / 6.0f), 448.0f);
    const int64 ab = as_int64(q);
    const int64 lsb = (ab >> 20) & 1;
    const int64 norm_c = ((ab + 0x0007ffff + lsb) >> 20) - 960;
    const int64 sub_c = v_convert_f32_to_i32_b(q * 512.0f, SW_RHNE);
    int64 code = v_i32_sel_grt_f32_b((float64)0.015625f, q, sub_c, norm_c);
    code = v_i32_min_b(v_i32_max_b(code, 0), 126);

    const int64 nxt_c = v_i32_min_b(code + 1, 126);
    const int64 prv_c = v_i32_max_b(code - 1, 0);
    const float64 c = e4m3fn_decode_pos(code);
    const float64 nxt = e4m3fn_decode_pos(nxt_c);
    const float64 prv = e4m3fn_decode_pos(prv_c);
    const float64 hi = (c + nxt) * 3.0f;
    const float64 lo = (prv + c) * 3.0f;
    const int64 odd_up = v_i32_sel_neq_i32_b(code & 1, 0, nxt_c, code);
    const int64 odd_dn = v_i32_sel_neq_i32_b(code & 1, 0, prv_c, code);
    const int64 up_eq = v_i32_sel_eq_f32_b(amax, hi, odd_up, code);
    const int64 dn_eq = v_i32_sel_eq_f32_b(amax, lo, odd_dn, up_eq);
    const int64 after_dn = v_i32_sel_grt_f32_b(lo, amax, prv_c, dn_eq);
    return v_i32_sel_grt_f32_b(amax, hi, nxt_c, after_dn);
}

static inline float64 max_group8(float64 v, uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    v = v_f32_max_b(v, v_f32_shuffle_b(v, sh1, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, sh2, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, sh4, 0, v));
    return v;
}

static inline float64 max_group16(float64 v, uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    v = max_group8(v, sh1, sh2, sh4);
    v = v_f32_max_b(v, v_f32_mov_group_b(v, 0xffffffff, 63, 0));
    return v;
}

static inline uchar256 pack_even_u8(uchar256 x) {
    uchar256 pk = v_u8_pack_b(x, SW_GROUP_0 | SW_STRIDE_2, (uchar256)0);
    pk = v_u8_pack_b(x, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_u8_mov_dual_group_pack_b(pk, SW_PACK21, (uchar256)0);
}

void main(tensor src, tensor cache_data, tensor cache_sc, tensor pos_buf, tensor idx_pt,
          int qmode, int mod_cap, int slot_mode, int slot_fold)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    const uint64 lanes = read_lane_id_4b_b();
    const uint64 ul = lanes & 7;
    const uint64 g1_bit = (lanes & 8) << 2;
    const uint64 u1 = ((ul ^ 1) | g1_bit | 0x80) * 0x01010101;
    const uint64 u2 = ((ul ^ 2) | g1_bit | 0x80) * 0x01010101;
    const uint64 u4 = ((ul ^ 4) | g1_bit | 0x80) * 0x01010101;
    const uchar256 sh1 = *((uchar256*)&u1);
    const uchar256 sh2 = *((uchar256*)&u2);
    const uchar256 sh4 = *((uchar256*)&u4);

    const int multi_pos = (get_dim_size(pos_buf, 0) > 1);
    const int use_pt = (qmode == 3) && (get_dim_size(idx_pt, 0) > 1);
    // Paged: dim 2 of the cache tensors counts 544 KiB page frames; logical slots = idx_pt columns.
    const int n_kv_slots = use_pt ? get_dim_size(idx_pt, 1) : get_dim_size(cache_data, 2);
    const int multi_kv = (slot_fold == 0) && (n_kv_slots > 1);
    const int src_T = get_dim_size(src, 1);
    const int k_per_slot = multi_kv ? g2m_legacy_k_per_slot(src_T, n_kv_slots) : 1;
    const int tree_ok = (slot_fold == 0) ? !multi_kv : (((unsigned int)slot_fold & 0xffff00ffu) == 6u);
    int5 pc = {0, 0, 0, 0, 0};
    int slot_base = 0;
    int is_tree = 0;
    int is_gen_tree = 0;
    int is_mtree = 0;
    int pos0 = 0;
    if (!multi_pos) {
        if (slot_mode == 0) slot_base = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
        else if (slot_mode == 1) slot_base = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf)) >> 1;
    } else if (slot_mode != 2 && g2m_pos_is_gen_tree(pos_buf)) {
        is_gen_tree = 1;
        is_tree = 1;
        pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
    } else if (slot_mode != 2 && g2m_pos_is_multi_tree(pos_buf)) {
        is_mtree = 1;
    } else if (tree_ok && slot_mode != 2 && src_T == 6) {
        pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
        int5 p1c = {1, 0, 0, 0, 0}, p4c = {4, 0, 0, 0, 0};
        is_tree = (s_i32_ld_g((__global__ int*)gen_addr(p1c, pos_buf)) == pos0 + 1) &&
                  (s_i32_ld_g((__global__ int*)gen_addr(p4c, pos_buf)) == pos0 + 1);
    }

    for (int t = start[0]; t < end[0]; ++t) {
        int slot;
        if (slot_mode == 2) {
            slot = t;
        } else if (multi_pos) {
            int5 ptc = {t, 0, 0, 0, 0};
            const int pt = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf));
            if (pt < 0) continue;
            if (slot_mode == 1) {
                if ((pt & 1) == 0) continue;
                if (is_gen_tree) {
                    int5 prc = {21 + t, 0, 0, 0, 0};
                    const int r2o = (int)((signed char)((s_i32_ld_g((__global__ int*)gen_addr(prc, pos_buf)) >> 8) & 0xff));
                    if (r2o < 0) continue;
                    slot = (pos0 >> 1) + r2o;
                } else if (is_mtree) {
                    const int bm = g2m_div_k_fold(t, 6);
                    if ((g2m_mtree_hdr(pos_buf, bm) & 1) != 0) {
                        const int kk = t - bm * 6;
                        const int r2o = (int)((signed char)((g2m_mtree_par_r2(pos_buf, bm, kk) >> 8) & 0xff));
                        if (r2o < 0) continue;
                        slot = (g2m_mtree_pos0(pos_buf, bm) >> 1) + r2o;
                    } else {
                        slot = pt >> 1;
                    }
                } else {
                    slot = (is_tree && t >= 4) ? ((pos0 >> 1) + 2) : (pt >> 1);
                }
            } else {
                if (is_mtree) {
                    const int bm = g2m_div_k_fold(t, 6);
                    slot = ((g2m_mtree_hdr(pos_buf, bm) & 1) != 0)
                               ? (g2m_mtree_pos0(pos_buf, bm) + (t - bm * 6))
                               : pt;
                } else {
                    slot = is_tree ? (pos0 + t) : pt;
                }
            }
        } else {
            slot = slot_base + t;
        }
        slot = g2m_mod_cap(slot, mod_cap);
        int kv_b = (slot_mode != 2) ? g2m_resolve_kv_b(t, multi_kv, k_per_slot, slot_fold) : 0;
        if (use_pt) {
            int5 ptc = {slot >> 13, kv_b, 0, 0, 0};
            const int phys_pg = s_i32_ld_g((__global__ int*)gen_addr(ptc, idx_pt));
            if (phys_pg < 0) continue;  // unmapped / poisoned page: fail-closed, never write
            slot &= (G2M_KV_PAGE_ROWS - 1);
            kv_b = phys_pg;
        }

        int5 oc = {0, slot, kv_b, 0, 0};
        if (qmode == 1) {
            int64 eb0, eb1, eb2, eb3;
            int64 pr0, pr1, pr2, pr3;
            int5 ic = {0, t, 0, 0, 0};
#define PACK_SWA_TILE(OFF, EB_OUT, PR_OUT) do { \
                ic[0] = (OFF); \
                const float64_pair_t xf_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, src, SW_L0CS)); \
                const float64 ab_ = v_f32_max_b(v_f32_abs_b(xf_.v1), v_f32_abs_b(xf_.v2)); \
                const float64 amax_ = v_f32_max_b(max_group16(ab_, sh1, sh2, sh4), 1.0e-4f); \
                (EB_OUT) = fast_e8m0_exp(amax_ * (1.0f / 448.0f)); \
                const float64 isc_ = as_float64((254 - (EB_OUT)) << 23); \
                const int64 ev_ = q_e4m3fn_signed_code(xf_.v1 * isc_); \
                const int64 od_ = q_e4m3fn_signed_code(xf_.v2 * isc_); \
                (PR_OUT) = (ev_ & 0xff) | ((od_ & 0xff) << 8); \
            } while (0)
            PACK_SWA_TILE(0,   eb0, pr0);
            PACK_SWA_TILE(128, eb1, pr1);
            PACK_SWA_TILE(256, eb2, pr2);
            PACK_SWA_TILE(384, eb3, pr3);
#undef PACK_SWA_TILE
            const uint128 pair01 = {as_uint64(pr0), as_uint64(pr1)};
            const ushort128 u01 = convert_uint128_to_ushort128(pair01, SW_LINEAR);
            v_u8_st_tnsr(oc, cache_data, *((const uchar256*)&u01));
            oc[0] = 256;
            const uint128 pair23 = {as_uint64(pr2), as_uint64(pr3)};
            const ushort128 u23 = convert_uint128_to_ushort128(pair23, SW_LINEAR);
            v_u8_st_tnsr(oc, cache_data, *((const uchar256*)&u23));
            oc[0] = 0;

            const uint256 sw = {as_uint64(eb0), as_uint64(eb1), as_uint64(eb2), as_uint64(eb3)};
            const uchar256 s16 = pack_even_u8(pack_even_u8(pack_even_u8(pack_even_u8(convert_uint256_to_uchar256(sw, SW_LINEAR)))));
            v_u8_st_tnsr_partial(oc, cache_sc, s16, 15, 0);
        } else if (qmode == 2) {
            int64 sc0, sc1, sc2, sc3;
            int64 pk0, pk1, pk2, pk3;
            int5 ic = {0, t, 0, 0, 0};
#define PACK_CMP_TILE(OFF, SC_OUT, PK_OUT) do { \
                ic[0] = (OFF); \
                const float64_pair_t xf_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, src, SW_L0CS)); \
                const float64 ab_ = v_f32_max_b(v_f32_abs_b(xf_.v1), v_f32_abs_b(xf_.v2)); \
                const float64 amax_ = v_f32_max_b(max_group8(ab_, sh1, sh2, sh4), 6.0f * (1.0f / 512.0f)); \
                (SC_OUT) = qdq_e4m3fn_div6_code(amax_); \
                const float64 scv_ = e4m3fn_decode_pos((SC_OUT)); \
                (PK_OUT) = q_e2m1_code_scaled(xf_.v1, scv_) | (q_e2m1_code_scaled(xf_.v2, scv_) << 4); \
            } while (0)
            PACK_CMP_TILE(0,   sc0, pk0);
            PACK_CMP_TILE(128, sc1, pk1);
            PACK_CMP_TILE(256, sc2, pk2);
            PACK_CMP_TILE(384, sc3, pk3);
#undef PACK_CMP_TILE
            const uint256 dw = {as_uint64(pk0), as_uint64(pk1), as_uint64(pk2), as_uint64(pk3)};
            v_u8_st_tnsr(oc, cache_data, convert_uint256_to_uchar256(dw, SW_LINEAR));

            const uint256 sw = {as_uint64(sc0), as_uint64(sc1), as_uint64(sc2), as_uint64(sc3)};
            const uchar256 s32 = pack_even_u8(pack_even_u8(pack_even_u8(convert_uint256_to_uchar256(sw, SW_LINEAR))));
            v_u8_st_tnsr_partial(oc, cache_sc, s32, 31, 0);
        } else {
            int5 ic = {0, t, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, src, SW_L0CS));
            const float64 ab = v_f32_max_b(v_f32_abs_b(xf.v1), v_f32_abs_b(xf.v2));
            const float64 amax = v_f32_max_b(max_group16(ab, sh1, sh2, sh4), 6.0f * 1.17549435e-38f);
            const int64 eb = fast_e8m0_exp(amax * (1.0f / 6.0f));
            const float64 scv = as_float64(eb << 23);
            const int64 pk0 = q_e2m1_code_scaled(xf.v1, scv) | (q_e2m1_code_scaled(xf.v2, scv) << 4);

            const uint256 dw = {as_uint64(pk0), (uint64)0, (uint64)0, (uint64)0};
            v_u8_st_tnsr_partial(oc, cache_data, convert_uint256_to_uchar256(dw, SW_LINEAR), 63, 0);

            const uint256 sw = {as_uint64(eb), (uint64)0, (uint64)0, (uint64)0};
            const uchar256 s4 = pack_even_u8(pack_even_u8(pack_even_u8(pack_even_u8(convert_uint256_to_uchar256(sw, SW_LINEAR)))));
            v_u8_st_tnsr_partial(oc, cache_sc, s4, 3, 0);
        }
    }
}
