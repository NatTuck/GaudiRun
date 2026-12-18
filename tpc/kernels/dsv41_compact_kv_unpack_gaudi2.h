// Table-free Gaudi2 branchless unpack helper for physical compact MXFP4 cmp_kv:
//   cmp_kv: u8 [256, max_cmp, slots]  (256 packed E2M1 nibble bytes = 512 elements per row)
//   cmp_sc: u8 [32,  max_cmp, slots]  (32 unsigned E4M3FN scales per group of 16 elements)
// Exact bit-for-bit match to dsv41_kv_commit(qmode=2) BF16 round-trip.
#pragma once

typedef struct {
    uchar256 pk;
    float64 sc_t0;
    float64 sc_t1;
    float64 sc_t2;
    float64 sc_t3;
} g2m_cmp_f4_row_t;

// Unsigned E4M3FN code [0..126] scaled by 2^+6 to cancel G2M_MXFP4_UNPACK_ASH's 2^-6 shift.
static inline float64 g2m_e4m3fn_decode_pos_x64(int64 code) {
    const int64 exp = (code >> 3) & 15;
    const int64 man = code & 7;
    const float64 f_norm = as_float64(((exp + 126) << 23) | (man << 20));
    const float64 f_sub = v_convert_i32_to_f32_b(man, 0) * 0.125f;
    return v_f32_sel_eq_i32_b(exp, 0, f_sub, f_norm);
}

static inline g2m_cmp_f4_row_t g2m_load_cmp_f4_row(tensor cmp_kv, tensor cmp_sc, int slot, int kv_b,
                                                   uchar256 sh_exp_g0, uchar256 sh_exp_g1) {
    g2m_cmp_f4_row_t row;
    int5 dc = {0, slot, kv_b, 0, 0};
    row.pk = v_u8_ld_tnsr_b(dc, cmp_kv, SW_L0CS);
    const uchar256 sc_raw = v_u8_ld_tnsr_b(dc, cmp_sc, SW_L0CS);
    const ushort256 sc_u16 = convert_uchar256_to_ushort256(sc_raw, SW_LINEAR);
    const uint128 sc_u32 = convert_ushort128_to_uint128(sc_u16.v1, SW_LINEAR);
    const float64 sc32 = g2m_e4m3fn_decode_pos_x64((int64)sc_u32.v1);
    const float64 d0 = v_f32_mov_dual_group_all_b(sc32, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    const float64 d1 = v_f32_mov_dual_group_all_b(sc32, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    row.sc_t0 = v_f32_shuffle_b(d0, sh_exp_g0, 0, d0);
    row.sc_t1 = v_f32_shuffle_b(d0, sh_exp_g1, 0, d0);
    row.sc_t2 = v_f32_shuffle_b(d1, sh_exp_g0, 0, d1);
    row.sc_t3 = v_f32_shuffle_b(d1, sh_exp_g1, 0, d1);
    return row;
}

#define G2M_UNPACK_CMP_F4_TO_BF16(CMP_KV, CMP_SC, SLOT, KVB, SH_G0, SH_G1, K0, K1, K2, K3) do { \
    const g2m_cmp_f4_row_t r_ = g2m_load_cmp_f4_row((CMP_KV), (CMP_SC), (SLOT), (KVB), (SH_G0), (SH_G1)); \
    uchar256 lo_u8_, hi_u8_; \
    G2M_MXFP4_UNPACK_ASH(r_.pk, lo_u8_, hi_u8_); \
    const bfloat256 lo_bf_ = convert_minifloat256_to_bfloat256(*((minifloat256*)&lo_u8_), SW_LINEAR); \
    const bfloat256 hi_bf_ = convert_minifloat256_to_bfloat256(*((minifloat256*)&hi_u8_), SW_LINEAR); \
    { \
        const float128 lo_f0_ = convert_bfloat128_to_float128(lo_bf_.v1, SW_LINEAR); \
        const float128 hi_f0_ = convert_bfloat128_to_float128(hi_bf_.v1, SW_LINEAR); \
        float64_pair_t f0_ = { lo_f0_.v1 * r_.sc_t0, hi_f0_.v1 * r_.sc_t0 }; \
        float64_pair_t f1_ = { lo_f0_.v2 * r_.sc_t1, hi_f0_.v2 * r_.sc_t1 }; \
        (K0) = v_convert_f32_to_bf16_all_b(f0_); \
        (K1) = v_convert_f32_to_bf16_all_b(f1_); \
    } \
    { \
        const float128 lo_f1_ = convert_bfloat128_to_float128(lo_bf_.v2, SW_LINEAR); \
        const float128 hi_f1_ = convert_bfloat128_to_float128(hi_bf_.v2, SW_LINEAR); \
        float64_pair_t f2_ = { lo_f1_.v1 * r_.sc_t2, hi_f1_.v1 * r_.sc_t2 }; \
        float64_pair_t f3_ = { lo_f1_.v2 * r_.sc_t3, hi_f1_.v2 * r_.sc_t3 }; \
        (K2) = v_convert_f32_to_bf16_all_b(f2_); \
        (K3) = v_convert_f32_to_bf16_all_b(f3_); \
    } \
} while (0)

// Unpack 4 consecutive physical MXFP4 idx_k rows [4*Q .. 4*Q+3] (68 B/row: 64B nibbles + 4B UE8M0 scales)
// into 4 natural bfloat128 keys (K0..K3). Exact bit-for-bit match to dsv41_kv_commit(qmode=3) BF16 round-trip.
//   IDX_K4:  u8 [256, max_cmp/4, slots]
//   IDX_SC4: u8 [16,  max_cmp/4, slots]
//   SH_K0..SH_K3: (g4_u | 0x80), ((g4_u + 4u) | 0x80), (g4_u | 0x20u | 0x80), ((g4_u + 4u) | 0x20u | 0x80) (bit 5 = Group 1)
#define G2M_UNPACK_IDX_F4_X4_LOADED(PK4, SC_RAW, SH_K0, SH_K1, SH_K2, SH_K3, K0, K1, K2, K3) do { \
    const ushort256 sc_u16_ = convert_uchar256_to_ushort256((SC_RAW), SW_LINEAR); \
    const uint128 sc_u32_ = convert_ushort128_to_uint128(sc_u16_.v1, SW_LINEAR); \
    const float64 sc16_ = as_float64(((int64)sc_u32_.v1) << 23) * 64.0f; \
    const float64 d0_ = v_f32_mov_dual_group_all_b(sc16_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0); \
    const float64 s0_ = v_f32_shuffle_b(d0_, (SH_K0), 0, d0_); \
    const float64 s1_ = v_f32_shuffle_b(d0_, (SH_K1), 0, d0_); \
    const float64 s2_ = v_f32_shuffle_b(d0_, (SH_K2), 0, d0_); \
    const float64 s3_ = v_f32_shuffle_b(d0_, (SH_K3), 0, d0_); \
    uchar256 lo_u8_, hi_u8_; \
    G2M_MXFP4_UNPACK_ASH((PK4), lo_u8_, hi_u8_); \
    const bfloat256 lo_bf_ = convert_minifloat256_to_bfloat256(*((minifloat256*)&lo_u8_), SW_LINEAR); \
    const bfloat256 hi_bf_ = convert_minifloat256_to_bfloat256(*((minifloat256*)&hi_u8_), SW_LINEAR); \
    { \
        const float128 lo_f0_ = convert_bfloat128_to_float128(lo_bf_.v1, SW_LINEAR); \
        const float128 hi_f0_ = convert_bfloat128_to_float128(hi_bf_.v1, SW_LINEAR); \
        float64_pair_t f0_ = { lo_f0_.v1 * s0_, hi_f0_.v1 * s0_ }; \
        float64_pair_t f1_ = { lo_f0_.v2 * s1_, hi_f0_.v2 * s1_ }; \
        (K0) = v_convert_f32_to_bf16_all_b(f0_); \
        (K1) = v_convert_f32_to_bf16_all_b(f1_); \
    } \
    { \
        const float128 lo_f1_ = convert_bfloat128_to_float128(lo_bf_.v2, SW_LINEAR); \
        const float128 hi_f1_ = convert_bfloat128_to_float128(hi_bf_.v2, SW_LINEAR); \
        float64_pair_t f2_ = { lo_f1_.v1 * s2_, hi_f1_.v1 * s2_ }; \
        float64_pair_t f3_ = { lo_f1_.v2 * s3_, hi_f1_.v2 * s3_ }; \
        (K2) = v_convert_f32_to_bf16_all_b(f2_); \
        (K3) = v_convert_f32_to_bf16_all_b(f3_); \
    } \
} while (0)

#define G2M_UNPACK_IDX_F4_X4_TO_BF16(IDX_K4, IDX_SC4, Q, KVB, SH_K0, SH_K1, SH_K2, SH_K3, K0, K1, K2, K3) do { \
    int5 dc_ = {0, (Q), (KVB), 0, 0}; \
    const uchar256 pk4_ = v_u8_ld_tnsr_b(dc_, (IDX_K4), SW_L0CS); \
    const uchar256 sc_raw_ = v_u8_ld_tnsr_b(dc_, (IDX_SC4), SW_L0CS); \
    G2M_UNPACK_IDX_F4_X4_LOADED(pk4_, sc_raw_, (SH_K0), (SH_K1), (SH_K2), (SH_K3), (K0), (K1), (K2), (K3)); \
} while (0)

// Unpack 1 physical MXFP8 win_kv row (528 B/row: 512B OCP E4M3FN + 16B UE8M0 g32 scales) into K0..K3.
//   WIN_KV: u8 [512, win_cap, slots]
//   WIN_SC: u8 [16,  win_cap, slots]
#define G2M_UNPACK_SWA_F8_TO_BF16(WIN_KV, WIN_SC, SLOT, KVB, SH_K0, SH_K1, SH_K2, SH_K3, K0, K1, K2, K3) do { \
    int5 dc_ = {0, (SLOT), (KVB), 0, 0}; \
    const uchar256 w0_ = v_u8_ld_tnsr_b(dc_, (WIN_KV), SW_L0CS); dc_[0] = 256; \
    const uchar256 w1_ = v_u8_ld_tnsr_b(dc_, (WIN_KV), SW_L0CS); dc_[0] = 0; \
    const uchar256 sc_raw_ = v_u8_ld_tnsr_b(dc_, (WIN_SC), SW_L0CS); \
    const ushort256 sc_u16_ = convert_uchar256_to_ushort256(sc_raw_, SW_LINEAR); \
    const uint128 sc_u32_ = convert_ushort128_to_uint128(sc_u16_.v1, SW_LINEAR); \
    const float64 sc16_ = as_float64(((int64)sc_u32_.v1) << 23); \
    const float64 d0_ = v_f32_mov_dual_group_all_b(sc16_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0); \
    const float64 s0_ = v_f32_shuffle_b(d0_, (SH_K0), 0, d0_); \
    const float64 s1_ = v_f32_shuffle_b(d0_, (SH_K1), 0, d0_); \
    const float64 s2_ = v_f32_shuffle_b(d0_, (SH_K2), 0, d0_); \
    const float64 s3_ = v_f32_shuffle_b(d0_, (SH_K3), 0, d0_); \
    { \
        const uchar256 e_ = w0_ & (uchar256)0x78; \
        const uchar256 d8_ = v_u8_sub_b(e_, (unsigned char)0x70, SW_SAT); \
        const uchar256 wa_ = w0_ - d8_; \
        const uchar256 d80_ = d8_ << 4; \
        const bfloat256 p_ = convert_minifloat256_to_bfloat256(*((minifloat256*)&wa_), SW_LINEAR); \
        const ushort256 ds_ = convert_uchar256_to_ushort256(d80_, SW_LINEAR); \
        const ushort128 r0_ = *((ushort128*)&p_.v1) + ds_.v1; \
        const ushort128 r1_ = *((ushort128*)&p_.v2) + ds_.v2; \
        const float64_pair_t f0_ = v_convert_bf16_to_f32_all_b(*((bfloat128*)&r0_)); \
        const float64_pair_t f1_ = v_convert_bf16_to_f32_all_b(*((bfloat128*)&r1_)); \
        float64_pair_t o0_ = { f0_.v1 * s0_, f0_.v2 * s0_ }; \
        float64_pair_t o1_ = { f1_.v1 * s1_, f1_.v2 * s1_ }; \
        (K0) = v_convert_f32_to_bf16_all_b(o0_); \
        (K1) = v_convert_f32_to_bf16_all_b(o1_); \
    } \
    { \
        const uchar256 e_ = w1_ & (uchar256)0x78; \
        const uchar256 d8_ = v_u8_sub_b(e_, (unsigned char)0x70, SW_SAT); \
        const uchar256 wa_ = w1_ - d8_; \
        const uchar256 d80_ = d8_ << 4; \
        const bfloat256 p_ = convert_minifloat256_to_bfloat256(*((minifloat256*)&wa_), SW_LINEAR); \
        const ushort256 ds_ = convert_uchar256_to_ushort256(d80_, SW_LINEAR); \
        const ushort128 r2_ = *((ushort128*)&p_.v1) + ds_.v1; \
        const ushort128 r3_ = *((ushort128*)&p_.v2) + ds_.v2; \
        const float64_pair_t f2_ = v_convert_bf16_to_f32_all_b(*((bfloat128*)&r2_)); \
        const float64_pair_t f3_ = v_convert_bf16_to_f32_all_b(*((bfloat128*)&r3_)); \
        float64_pair_t o2_ = { f2_.v1 * s2_, f2_.v2 * s2_ }; \
        float64_pair_t o3_ = { f3_.v1 * s3_, f3_.v2 * s3_ }; \
        (K2) = v_convert_f32_to_bf16_all_b(o2_); \
        (K3) = v_convert_f32_to_bf16_all_b(o3_); \
    } \
} while (0)
