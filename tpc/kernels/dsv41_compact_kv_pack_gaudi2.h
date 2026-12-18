// Table-free Gaudi2 branchless pack helper for physical compact MXFP8 win_kv (528 B/row):
//   cache_data: u8 [512, mod_cap, S]  (512 signed E4M3FN elements per row)
//   cache_sc:   u8 [16,  mod_cap, S]  (16 UE8M0 E8M0 scale bytes per group of 32 elements)
// Exact bit-for-bit match to dsv41_kv_commit_f4(qmode=1) and dsv41_kv_norm_rope_commit(qmode=1).
#pragma once

#define G2M_PACK_SWA_TILE_BF16(Y_BF16, SH1, SH2, SH4, EB_OUT, PR_OUT) do { \
    const float64_pair_t xf_ = v_convert_bf16_to_f32_all_b((Y_BF16)); \
    const float64 ab_ = v_f32_max_b(v_f32_abs_b(xf_.v1), v_f32_abs_b(xf_.v2)); \
    float64 mg_ = ab_; \
    mg_ = v_f32_max_b(mg_, v_f32_shuffle_b(mg_, (SH1), 0, mg_)); \
    mg_ = v_f32_max_b(mg_, v_f32_shuffle_b(mg_, (SH2), 0, mg_)); \
    mg_ = v_f32_max_b(mg_, v_f32_shuffle_b(mg_, (SH4), 0, mg_)); \
    mg_ = v_f32_max_b(mg_, v_f32_mov_group_b(mg_, 0xffffffff, 63, 0)); \
    const float64 amax_ = v_f32_max_b(mg_, 1.0e-4f); \
    const int64 bits_ = as_int64(amax_ * (1.0f / 448.0f)); \
    const int64 bump_ = v_i32_sel_neq_i32_b(bits_ & 0x7fffff, 0, 1, 0); \
    (EB_OUT) = v_i32_min_b(v_i32_max_b(((bits_ >> 23) & 0xff) + bump_, 1), 254); \
    const float64 isc_ = as_float64((254 - (EB_OUT)) << 23); \
    int64 ev_, od_; \
    { \
        const float64 x_ = xf_.v1 * isc_; \
        const float64 ax_ = v_f32_min_b(v_f32_abs_b(x_), 448.0f); \
        const int64 abi_ = as_int64(ax_); \
        const int64 nc_ = ((abi_ + 0x0007ffff + ((abi_ >> 20) & 1)) >> 20) - 960; \
        const int64 sc_ = v_convert_f32_to_i32_b(ax_ * 512.0f, SW_RHNE); \
        const int64 mg0_ = v_i32_min_b(v_i32_max_b(v_i32_sel_grt_f32_b((float64)0.015625f, ax_, sc_, nc_), 0), 126); \
        const int64 sg_ = (as_int64(x_) >> 24) & 0x80; \
        ev_ = v_i32_sel_eq_i32_b(mg0_, 0, 0, mg0_ | sg_); \
    } \
    { \
        const float64 x_ = xf_.v2 * isc_; \
        const float64 ax_ = v_f32_min_b(v_f32_abs_b(x_), 448.0f); \
        const int64 abi_ = as_int64(ax_); \
        const int64 nc_ = ((abi_ + 0x0007ffff + ((abi_ >> 20) & 1)) >> 20) - 960; \
        const int64 sc_ = v_convert_f32_to_i32_b(ax_ * 512.0f, SW_RHNE); \
        const int64 mg0_ = v_i32_min_b(v_i32_max_b(v_i32_sel_grt_f32_b((float64)0.015625f, ax_, sc_, nc_), 0), 126); \
        const int64 sg_ = (as_int64(x_) >> 24) & 0x80; \
        od_ = v_i32_sel_eq_i32_b(mg0_, 0, 0, mg0_ | sg_); \
    } \
    (PR_OUT) = (ev_ & 0xff) | ((od_ & 0xff) << 8); \
} while (0)

#define G2M_STORE_SWA_PAIR_U8(OC, CACHE_DATA, PR_A, PR_B) do { \
    const uint128 pair_ = {as_uint64((PR_A)), as_uint64((PR_B))}; \
    const ushort128 u16_ = convert_uint128_to_ushort128(pair_, SW_LINEAR); \
    v_u8_st_tnsr((OC), (CACHE_DATA), *((const uchar256*)&u16_)); \
} while (0)

#define G2M_STORE_SWA_SC16_U8(OC, CACHE_SC, EB0, EB1, EB2, EB3) do { \
    const uint256 sw_ = {as_uint64((EB0)), as_uint64((EB1)), as_uint64((EB2)), as_uint64((EB3))}; \
    uchar256 x_ = convert_uint256_to_uchar256(sw_, SW_LINEAR); \
    for (int st_ = 0; st_ < 4; ++st_) { \
        uchar256 pk_ = v_u8_pack_b(x_, SW_GROUP_0 | SW_STRIDE_2, (uchar256)0); \
        pk_ = v_u8_pack_b(x_, SW_GROUP_1 | SW_STRIDE_2, pk_); \
        x_ = v_u8_mov_dual_group_pack_b(pk_, SW_PACK21, (uchar256)0); \
    } \
    v_u8_st_tnsr_partial((OC), (CACHE_SC), x_, 15, 0); \
} while (0)
