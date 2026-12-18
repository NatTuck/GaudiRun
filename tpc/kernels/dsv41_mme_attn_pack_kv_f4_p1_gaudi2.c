// DSV4.1f Phase 6 W1.1 Path 1: Cross-Layer Sequential BF16 Compressed-KV + Private SWA-128 Packer!
// Merged into ONE single SRAM kv_out [512, 640, G] for ONE single MME (0.000000 bit-exact, 0 VLM spills!).
//   - p1_mode == 0 (8 Index-Source Group Heads L2,8,14,20,24,28,32,36):
//       j in [0..127]   : copy layer-private win_kv -> SRAM kv_out[0..511, j, g]
//       j in [128..639] : gather & MXFP4-unpack cmp_kv/cmp_sc[c_idxs[j-128, g], b] ONCE ->
//                         dual-store to SRAM kv_out[0..511, j, g] AND HBM cmp_bf16[0..511, j-128, g]!
//   - p1_mode == 1 (30 Follower Layers sharing group head's cmp_kv & c_idxs):
//       j in [0..127]   : copy layer-private win_kv -> SRAM kv_out[0..511, j, g]
//       j in [128..639] : stream sequential BF16 HBM cmp_bf16[0..511, j-128, g] -> SRAM kv_out[0..511, j, g]!
//
// Tensors (TPC dim 0 fastest):
//   win_kv   bf16 [512, win_cap, B]
//   cmp_kv   u8   [256, cmp_cap, B]  (only read when p1_mode == 0)
//   cmp_sc   u8   [32,  cmp_cap, B]  (only read when p1_mode == 0)
//   c_idxs   i32  [512, G]           (only read when p1_mode == 0)
//   pos_buf  i32  [G]
//   kv_out   bf16 [512, 640, G]
//   cmp_bf16 bf16 [512, 512, G]      (HBM sequential BF16 cache; written in p1_mode==0, read in p1_mode==1)
// Index space: [640 * G] split across 24 TPCs.
// Params: p1_mode (0=head, 1=follower), win_size (128), slot_fold (KV-ABI v2; 0 = legacy).
#include "g2m_math_gaudi2.h"
#include "dsv41_compact_kv_unpack_gaudi2.h"

#define STORE_SRAM_ZERO(J_OUT, G_OUT) do { \
    int5 ocz_ = {0, (J_OUT), (G_OUT), 0, 0}; \
    v_bf16_st_tnsr(ocz_, kv_out, zero); ocz_[0] = 128; \
    v_bf16_st_tnsr(ocz_, kv_out, zero); ocz_[0] = 256; \
    v_bf16_st_tnsr(ocz_, kv_out, zero); ocz_[0] = 384; \
    v_bf16_st_tnsr(ocz_, kv_out, zero); \
} while (0)

#define STORE_DUAL_ZERO(J_OUT, G_OUT) do { \
    int5 ocz_ = {0, (J_OUT), (G_OUT), 0, 0}; \
    int5 hcz_ = {0, (J_OUT) - 128, (G_OUT), 0, 0}; \
    v_bf16_st_tnsr(ocz_, kv_out, zero); v_bf16_st_tnsr(hcz_, cmp_bf16, zero); ocz_[0] = 128; hcz_[0] = 128; \
    v_bf16_st_tnsr(ocz_, kv_out, zero); v_bf16_st_tnsr(hcz_, cmp_bf16, zero); ocz_[0] = 256; hcz_[0] = 256; \
    v_bf16_st_tnsr(ocz_, kv_out, zero); v_bf16_st_tnsr(hcz_, cmp_bf16, zero); ocz_[0] = 384; hcz_[0] = 384; \
    v_bf16_st_tnsr(ocz_, kv_out, zero); v_bf16_st_tnsr(hcz_, cmp_bf16, zero); \
} while (0)

#define UNPACK_F4_BF16_STORE2(PK, SC, J_OUT, G_OUT) do { \
    const ushort128_pair_t su_ = v_convert_u8_to_u16_all_b((SC)); \
    const ushort128 n1_ = (su_.v1 << 4) + (ushort128)0x3f00; \
    const ushort128 n2_ = (su_.v2 << 4) + (ushort128)0x3f00; \
    const bfloat128 sb1_ = v_convert_i16_to_bf16_b((short128)(su_.v1 & (ushort128)7), 0) * (bf16)0.125f; \
    const bfloat128 sb2_ = v_convert_i16_to_bf16_b((short128)(su_.v2 & (ushort128)7), 0) * (bf16)0.125f; \
    const ushort128 b1_ = v_u16_sel_less_u16_b(su_.v1, (unsigned short)8, *((const ushort128*)&sb1_), n1_); \
    const ushort128 b2_ = v_u16_sel_less_u16_b(su_.v2, (unsigned short)8, *((const ushort128*)&sb2_), n2_); \
    const bfloat128 d1_ = v_bf16_mov_dual_group_all_b(*((const bfloat128*)&b1_), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0); \
    const bfloat128 d2_ = v_bf16_mov_dual_group_all_b(*((const bfloat128*)&b2_), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0); \
    const bfloat128 sc_bf_ = v_bf16_shuffle_vb(d2_, sh_sc, 0, v_bf16_shuffle_b(d1_, sh_sc, 0, d1_), ms_odd, 0); \
    const uchar256 pkv_ = (PK); \
    uchar256 lo_u8_, hi_u8_; \
    G2M_MXFP4_UNPACK_ASH(pkv_, lo_u8_, hi_u8_); \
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
    v0_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a3_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v0_, m3, 0); \
    v1_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a3_, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v1_, m3, 0); \
    v2_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a3_, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v2_, m3, 0); \
    v3_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a3_, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v3_, m3, 0); \
    int5 oc_ = {0, (J_OUT), (G_OUT), 0, 0}; \
    int5 hc_ = {0, (J_OUT) - 128, (G_OUT), 0, 0}; \
    v_bf16_st_tnsr(oc_, kv_out, v0_); v_bf16_st_tnsr(hc_, cmp_bf16, v0_); oc_[0] = 128; hc_[0] = 128; \
    v_bf16_st_tnsr(oc_, kv_out, v1_); v_bf16_st_tnsr(hc_, cmp_bf16, v1_); oc_[0] = 256; hc_[0] = 256; \
    v_bf16_st_tnsr(oc_, kv_out, v2_); v_bf16_st_tnsr(hc_, cmp_bf16, v2_); oc_[0] = 384; hc_[0] = 384; \
    v_bf16_st_tnsr(oc_, kv_out, v3_); v_bf16_st_tnsr(hc_, cmp_bf16, v3_); \
} while (0)

#define UNPACK_F4_BF16_STORE2_PAIR(PKA, SCA, JA, GA, PKB, SCB, JB, GB) do { \
    const ushort128_pair_t sua_ = v_convert_u8_to_u16_all_b((SCA)); \
    const ushort128_pair_t sub_ = v_convert_u8_to_u16_all_b((SCB)); \
    const ushort128 n1a_ = (sua_.v1 << 4) + (ushort128)0x3f00; \
    const ushort128 n2a_ = (sua_.v2 << 4) + (ushort128)0x3f00; \
    const ushort128 n1b_ = (sub_.v1 << 4) + (ushort128)0x3f00; \
    const ushort128 n2b_ = (sub_.v2 << 4) + (ushort128)0x3f00; \
    const bfloat128 sb1a_ = v_convert_i16_to_bf16_b((short128)(sua_.v1 & (ushort128)7), 0) * (bf16)0.125f; \
    const bfloat128 sb2a_ = v_convert_i16_to_bf16_b((short128)(sua_.v2 & (ushort128)7), 0) * (bf16)0.125f; \
    const bfloat128 sb1b_ = v_convert_i16_to_bf16_b((short128)(sub_.v1 & (ushort128)7), 0) * (bf16)0.125f; \
    const bfloat128 sb2b_ = v_convert_i16_to_bf16_b((short128)(sub_.v2 & (ushort128)7), 0) * (bf16)0.125f; \
    const ushort128 b1a_ = v_u16_sel_less_u16_b(sua_.v1, (unsigned short)8, *((const ushort128*)&sb1a_), n1a_); \
    const ushort128 b2a_ = v_u16_sel_less_u16_b(sua_.v2, (unsigned short)8, *((const ushort128*)&sb2a_), n2a_); \
    const ushort128 b1b_ = v_u16_sel_less_u16_b(sub_.v1, (unsigned short)8, *((const ushort128*)&sb1b_), n1b_); \
    const ushort128 b2b_ = v_u16_sel_less_u16_b(sub_.v2, (unsigned short)8, *((const ushort128*)&sb2b_), n2b_); \
    const bfloat128 d1a_ = v_bf16_mov_dual_group_all_b(*((const bfloat128*)&b1a_), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0); \
    const bfloat128 d2a_ = v_bf16_mov_dual_group_all_b(*((const bfloat128*)&b2a_), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0); \
    const bfloat128 d1b_ = v_bf16_mov_dual_group_all_b(*((const bfloat128*)&b1b_), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0); \
    const bfloat128 d2b_ = v_bf16_mov_dual_group_all_b(*((const bfloat128*)&b2b_), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0); \
    const bfloat128 s1a_ = v_bf16_shuffle_b(d1a_, sh_sc, 0, d1a_); \
    const bfloat128 s1b_ = v_bf16_shuffle_b(d1b_, sh_sc, 0, d1b_); \
    const bfloat128 sca_bf_ = v_bf16_shuffle_vb(d2a_, sh_sc, 0, s1a_, ms_odd, 0); \
    const bfloat128 scb_bf_ = v_bf16_shuffle_vb(d2b_, sh_sc, 0, s1b_, ms_odd, 0); \
    { \
        uchar256 loa_, hia_; \
        G2M_MXFP4_UNPACK_ASH((PKA), loa_, hia_); \
        const bfloat128_pair_t lpa_ = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&loa_)); \
        const bfloat128_pair_t hpa_ = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&hia_)); \
        const bfloat128 a0_ = lpa_.v1 * sca_bf_; \
        const bfloat128 a1_ = hpa_.v1 * sca_bf_; \
        const bfloat128 a2_ = lpa_.v2 * sca_bf_; \
        const bfloat128 a3_ = hpa_.v2 * sca_bf_; \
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
        v0_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a3_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v0_, m3, 0); \
        v1_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a3_, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v1_, m3, 0); \
        v2_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a3_, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v2_, m3, 0); \
        v3_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a3_, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v3_, m3, 0); \
        int5 oc_ = {0, (JA), (GA), 0, 0}; \
        int5 hc_ = {0, (JA) - 128, (GA), 0, 0}; \
        v_bf16_st_tnsr(oc_, kv_out, v0_); v_bf16_st_tnsr(hc_, cmp_bf16, v0_); oc_[0] = 128; hc_[0] = 128; \
        v_bf16_st_tnsr(oc_, kv_out, v1_); v_bf16_st_tnsr(hc_, cmp_bf16, v1_); oc_[0] = 256; hc_[0] = 256; \
        v_bf16_st_tnsr(oc_, kv_out, v2_); v_bf16_st_tnsr(hc_, cmp_bf16, v2_); oc_[0] = 384; hc_[0] = 384; \
        v_bf16_st_tnsr(oc_, kv_out, v3_); v_bf16_st_tnsr(hc_, cmp_bf16, v3_); \
    } \
    { \
        uchar256 lob_, hib_; \
        G2M_MXFP4_UNPACK_ASH((PKB), lob_, hib_); \
        const bfloat128_pair_t lpb_ = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&lob_)); \
        const bfloat128_pair_t hpb_ = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&hib_)); \
        const bfloat128 b0_ = lpb_.v1 * scb_bf_; \
        const bfloat128 b1_ = hpb_.v1 * scb_bf_; \
        const bfloat128 b2_ = lpb_.v2 * scb_bf_; \
        const bfloat128 b3_ = hpb_.v2 * scb_bf_; \
        bfloat128 v0_ = v_bf16_shuffle_b(v_bf16_mov_dual_group_all_b(b0_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, b0_); \
        bfloat128 v1_ = v_bf16_shuffle_b(v_bf16_mov_dual_group_all_b(b0_, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, b0_); \
        bfloat128 v2_ = v_bf16_shuffle_b(v_bf16_mov_dual_group_all_b(b0_, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, b0_); \
        bfloat128 v3_ = v_bf16_shuffle_b(v_bf16_mov_dual_group_all_b(b0_, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, b0_); \
        v0_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b1_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v0_, m1, 0); \
        v1_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b1_, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v1_, m1, 0); \
        v2_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b1_, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v2_, m1, 0); \
        v3_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b1_, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v3_, m1, 0); \
        v0_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b2_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v0_, m2, 0); \
        v1_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b2_, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v1_, m2, 0); \
        v2_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b2_, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v2_, m2, 0); \
        v3_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b2_, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v3_, m2, 0); \
        v0_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b3_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v0_, m3, 0); \
        v1_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b3_, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v1_, m3, 0); \
        v2_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b3_, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v2_, m3, 0); \
        v3_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b3_, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v3_, m3, 0); \
        int5 oc_ = {0, (JB), (GB), 0, 0}; \
        int5 hc_ = {0, (JB) - 128, (GB), 0, 0}; \
        v_bf16_st_tnsr(oc_, kv_out, v0_); v_bf16_st_tnsr(hc_, cmp_bf16, v0_); oc_[0] = 128; hc_[0] = 128; \
        v_bf16_st_tnsr(oc_, kv_out, v1_); v_bf16_st_tnsr(hc_, cmp_bf16, v1_); oc_[0] = 256; hc_[0] = 256; \
        v_bf16_st_tnsr(oc_, kv_out, v2_); v_bf16_st_tnsr(hc_, cmp_bf16, v2_); oc_[0] = 384; hc_[0] = 384; \
        v_bf16_st_tnsr(oc_, kv_out, v3_); v_bf16_st_tnsr(hc_, cmp_bf16, v3_); \
    } \
} while (0)

void main(tensor win_kv, tensor cmp_kv, tensor cmp_sc, tensor c_idxs, tensor pos_buf,
          tensor kv_out, tensor cmp_bf16,
          int p1_mode, int win_size, int slot_fold)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int sf_sb = (slot_fold >> 8) & 0xff;
    const int win_cap = get_dim_size(win_kv, 1);
    const int mask = win_cap - 1;
    const int is_pow2 = (win_cap > 0) && ((win_cap & mask) == 0);
    const bfloat128 zero = (bfloat128)0;

    const int sf_t0 = (slot_fold >> 16) & 0xffff;
    const int kv_g = get_dim_size(kv_out, 2);
    const int pos_n = get_dim_size(pos_buf, 0);
    const int is_gen_tree = g2m_pos_is_gen_tree(pos_buf);
    const int is_mtree = (!is_gen_tree) ? g2m_pos_is_multi_tree(pos_buf) : 0;
    const int unoffset_pos = (pos_n > kv_g);
    const int w3_tree = (kv_g == 3 && (pos_n == 6 || pos_n == 64) && ((slot_fold & 0xff) == 6) && (sf_t0 == 0 || sf_t0 == 3));
    int is_tree = is_gen_tree;
    int tree_pos0 = 0;
    if (is_gen_tree) {
        int5 p0c = {18, 0, 0, 0, 0};
        tree_pos0 = s_i32_ld_g((__global__ int*)gen_addr(p0c, pos_buf));
    } else if (!is_mtree && ((kv_g == 6 &&
         (slot_fold == 0 || (((unsigned int)slot_fold & 0xffff00ffu) == 6u))) ||
        w3_tree)) {
        int5 p0c = {0, 0, 0, 0, 0}, p1c = {1, 0, 0, 0, 0}, p4c = {4, 0, 0, 0, 0};
        tree_pos0 = s_i32_ld_g((__global__ int*)gen_addr(p0c, pos_buf));
        is_tree = (s_i32_ld_g((__global__ int*)gen_addr(p1c, pos_buf)) == tree_pos0 + 1) &&
                  (s_i32_ld_g((__global__ int*)gen_addr(p4c, pos_buf)) == tree_pos0 + 1);
    }

    // Fast Path 1 Follower (p1_mode != 0): stream sequential BF16 cmp_bf16 + layer-private win_kv into kv_out!
    if (p1_mode != 0) {
        int g = 0, j = start[0];
        while (j >= 640) { j -= 640; ++g; }
        int pp = start[0];
        const int pp_end = end[0];

        while (pp < pp_end) {
            const int g_rem = 640 - j;
            const int rem_tot = pp_end - pp;
            const int n_take = (rem_tot < g_rem) ? rem_tot : g_rem;
            const int j_end = j + n_take;

            if (j < 128) {
                const int g_abs = (is_gen_tree || is_mtree || unoffset_pos) ? (sf_t0 + g) : g;
                int5 pc = {g_abs, 0, 0, 0, 0};
                const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
                const int b = (slot_fold != 0)
                                  ? (sf_sb + g2m_div_k_fold(sf_t0 + g, slot_fold & 0xff))
                                  : (g / 6);
                const int w_lo = (pos >= win_size - 1) ? (pos - (win_size - 1)) : 0;
                const int n_win = pos - w_lo + 1;
                const int tree_g = (!is_gen_tree && !is_mtree && is_tree && g_abs >= 4) ? 1 : 0;
                int gt_act = is_gen_tree;
                int gt_p0 = tree_pos0;
                int anc_vis = is_gen_tree ? g2m_gen_tree_anc_mask(pos_buf, g_abs) : 0;
                if (is_mtree) {
                    const int bm = g2m_div_k_fold(g_abs, 6);
                    if ((g2m_mtree_hdr(pos_buf, bm) & 1) != 0) {
                        gt_act = 1;
                        gt_p0 = g2m_mtree_pos0(pos_buf, bm);
                        anc_vis = g2m_mtree_vis(pos_buf, bm, g_abs - bm * 6) & 0xffff;
                    }
                }

                const int j_w_end = (j_end < 128) ? j_end : 128;
                const int j_wv_end = (j_w_end < n_win) ? j_w_end : n_win;
#pragma loop_unroll(1)
                for (; j < j_wv_end; ++j) {
                    int p = w_lo + j;
                    if (gt_act && p >= gt_p0) p = gt_p0 + g2m_gen_tree_nth_anc(anc_vis, p - gt_p0);
                    else if (tree_g && p > tree_pos0) p += 3;
                    const int src_slot = is_pow2 ? (p & mask) : (p % win_cap);
                    int5 ic = {0, src_slot, b, 0, 0};
                    const bfloat128 v0 = v_bf16_ld_tnsr_b(ic, win_kv); ic[0] = 128;
                    const bfloat128 v1 = v_bf16_ld_tnsr_b(ic, win_kv); ic[0] = 256;
                    const bfloat128 v2 = v_bf16_ld_tnsr_b(ic, win_kv); ic[0] = 384;
                    const bfloat128 v3 = v_bf16_ld_tnsr_b(ic, win_kv);
                    int5 oc = {0, j, g, 0, 0};
                    v_bf16_st_tnsr(oc, kv_out, v0); oc[0] = 128;
                    v_bf16_st_tnsr(oc, kv_out, v1); oc[0] = 256;
                    v_bf16_st_tnsr(oc, kv_out, v2); oc[0] = 384;
                    v_bf16_st_tnsr(oc, kv_out, v3);
                }
                for (; j < j_w_end; ++j) {
                    STORE_SRAM_ZERO(j, g);
                }
            }

            // Sequential BF16 stream: 2-row upfront prefetch from HBM cmp_bf16 -> SRAM kv_out
#pragma loop_unroll(1)
            for (; j + 2 <= j_end; j += 2) {
                int5 ha = {0, j - 128, g, 0, 0};
                int5 hb = {0, j - 127, g, 0, 0};
                const bfloat128 a0 = v_bf16_ld_tnsr_b(ha, cmp_bf16, SW_L0CS); ha[0] = 128;
                const bfloat128 a1 = v_bf16_ld_tnsr_b(ha, cmp_bf16, SW_L0CS); ha[0] = 256;
                const bfloat128 a2 = v_bf16_ld_tnsr_b(ha, cmp_bf16, SW_L0CS); ha[0] = 384;
                const bfloat128 a3 = v_bf16_ld_tnsr_b(ha, cmp_bf16, SW_L0CS);
                const bfloat128 b0 = v_bf16_ld_tnsr_b(hb, cmp_bf16, SW_L0CS); hb[0] = 128;
                const bfloat128 b1 = v_bf16_ld_tnsr_b(hb, cmp_bf16, SW_L0CS); hb[0] = 256;
                const bfloat128 b2 = v_bf16_ld_tnsr_b(hb, cmp_bf16, SW_L0CS); hb[0] = 384;
                const bfloat128 b3 = v_bf16_ld_tnsr_b(hb, cmp_bf16, SW_L0CS);
                int5 oa = {0, j, g, 0, 0};
                int5 ob = {0, j + 1, g, 0, 0};
                v_bf16_st_tnsr(oa, kv_out, a0); oa[0] = 128;
                v_bf16_st_tnsr(oa, kv_out, a1); oa[0] = 256;
                v_bf16_st_tnsr(oa, kv_out, a2); oa[0] = 384;
                v_bf16_st_tnsr(oa, kv_out, a3);
                v_bf16_st_tnsr(ob, kv_out, b0); ob[0] = 128;
                v_bf16_st_tnsr(ob, kv_out, b1); ob[0] = 256;
                v_bf16_st_tnsr(ob, kv_out, b2); ob[0] = 384;
                v_bf16_st_tnsr(ob, kv_out, b3);
            }
            for (; j < j_end; ++j) {
                int5 ha = {0, j - 128, g, 0, 0};
                const bfloat128 a0 = v_bf16_ld_tnsr_b(ha, cmp_bf16, SW_L0CS); ha[0] = 128;
                const bfloat128 a1 = v_bf16_ld_tnsr_b(ha, cmp_bf16, SW_L0CS); ha[0] = 256;
                const bfloat128 a2 = v_bf16_ld_tnsr_b(ha, cmp_bf16, SW_L0CS); ha[0] = 384;
                const bfloat128 a3 = v_bf16_ld_tnsr_b(ha, cmp_bf16, SW_L0CS);
                int5 oa = {0, j, g, 0, 0};
                v_bf16_st_tnsr(oa, kv_out, a0); oa[0] = 128;
                v_bf16_st_tnsr(oa, kv_out, a1); oa[0] = 256;
                v_bf16_st_tnsr(oa, kv_out, a2); oa[0] = 384;
                v_bf16_st_tnsr(oa, kv_out, a3);
            }
            pp += n_take;
            j = 0;
            ++g;
        }
        return;
    }

    // Path 1 Head (p1_mode == 0): unpack MXFP4 cmp_kv -> dual store to SRAM kv_out + HBM cmp_bf16!
    const ushort128 l16 = (ushort128)read_lane_id_2b_b();
    const ushort128 s_idx = l16 >> 2;
    const ushort128 sh_zip_lo = (s_idx & (ushort128)15) | ((s_idx & (ushort128)16) << 1);
    const ushort128 sh_zip_u16 = (sh_zip_lo | (sh_zip_lo << 8)) | (ushort128)0x8080;
    const uchar256 sh_zip = *((const uchar256*)&sh_zip_u16);

    const ushort128 sh_sc_lo = s_idx >> 1;
    const ushort128 sh_sc_u16 = (sh_sc_lo | (sh_sc_lo << 8)) | (ushort128)0x8080;
    const uchar256 sh_sc = *((const uchar256*)&sh_sc_u16);

    const ushort128 rem = l16 & (ushort128)3;
    const bool128 m1 = v_u16_cmp_eq_b(rem, (unsigned short)1);
    const bool128 m2 = v_u16_cmp_eq_b(rem, (unsigned short)2);
    const bool128 m3 = v_u16_cmp_eq_b(rem, (unsigned short)3);
    const bool128 ms_odd = v_u16_cmp_eq_b(s_idx & (ushort128)1, (unsigned short)1);

    int g = 0, j = start[0];
    while (j >= 640) { j -= 640; ++g; }
    int pp = start[0];
    const int pp_end = end[0];

    while (pp < pp_end) {
        const int g_rem = 640 - j;
        const int rem_tot = pp_end - pp;
        const int n_take = (rem_tot < g_rem) ? rem_tot : g_rem;
        const int j_end = j + n_take;

        const int g_abs = (is_gen_tree || is_mtree || unoffset_pos) ? (sf_t0 + g) : g;
        int5 pc = {g_abs, 0, 0, 0, 0};
        const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
        const int b = (slot_fold != 0)
                          ? (sf_sb + g2m_div_k_fold(sf_t0 + g, slot_fold & 0xff))
                          : (g / 6);
        const int w_lo = (pos >= win_size - 1) ? (pos - (win_size - 1)) : 0;
        const int n_win = pos - w_lo + 1;
        const int tree_g = (!is_gen_tree && !is_mtree && is_tree && g_abs >= 4) ? 1 : 0;
        int gt_act = is_gen_tree;
        int gt_p0 = tree_pos0;
        int anc_vis = is_gen_tree ? g2m_gen_tree_anc_mask(pos_buf, g_abs) : 0;
        if (is_mtree) {
            const int bm = g2m_div_k_fold(g_abs, 6);
            if ((g2m_mtree_hdr(pos_buf, bm) & 1) != 0) {
                gt_act = 1;
                gt_p0 = g2m_mtree_pos0(pos_buf, bm);
                anc_vis = g2m_mtree_vis(pos_buf, bm, g_abs - bm * 6) & 0xffff;
            }
        }

        // Part A: SWA window [0..127] -> SRAM kv_out ONLY
        const int j_w_end = (j_end < 128) ? j_end : 128;
        const int j_wv_end = (j_w_end < n_win) ? j_w_end : n_win;
#pragma loop_unroll(1)
        for (; j < j_wv_end; ++j) {
            int p = w_lo + j;
            if (gt_act && p >= gt_p0) p = gt_p0 + g2m_gen_tree_nth_anc(anc_vis, p - gt_p0);
            else if (tree_g && p > tree_pos0) p += 3;
            const int src_slot = is_pow2 ? (p & mask) : (p % win_cap);
            int5 ic = {0, src_slot, b, 0, 0};
            const bfloat128 v0 = v_bf16_ld_tnsr_b(ic, win_kv); ic[0] = 128;
            const bfloat128 v1 = v_bf16_ld_tnsr_b(ic, win_kv); ic[0] = 256;
            const bfloat128 v2 = v_bf16_ld_tnsr_b(ic, win_kv); ic[0] = 384;
            const bfloat128 v3 = v_bf16_ld_tnsr_b(ic, win_kv);
            int5 oc = {0, j, g, 0, 0};
            v_bf16_st_tnsr(oc, kv_out, v0); oc[0] = 128;
            v_bf16_st_tnsr(oc, kv_out, v1); oc[0] = 256;
            v_bf16_st_tnsr(oc, kv_out, v2); oc[0] = 384;
            v_bf16_st_tnsr(oc, kv_out, v3);
        }
        for (; j < j_w_end; ++j) {
            STORE_SRAM_ZERO(j, g);
        }

        // Part B: Compressed KV [128..639] -> 2-row prefetch + paired unpack + dual store (0 VLM spills!)
#pragma loop_unroll(1)
        for (; j + 2 <= j_end; j += 2) {
            int5 ic0 = {j - 128, g, 0, 0, 0};
            int5 ic1 = {j - 127, g, 0, 0, 0};
            const int cs0 = s_i32_ld_g((__global__ int*)gen_addr(ic0, c_idxs));
            const int cs1 = s_i32_ld_g((__global__ int*)gen_addr(ic1, c_idxs));
            if ((cs0 | cs1) >= 0) {
                int5 dc0 = {0, cs0, b, 0, 0}, dc1 = {0, cs1, b, 0, 0};
                const uchar256 pk0 = v_u8_ld_tnsr_b(dc0, cmp_kv), sc0 = v_u8_ld_tnsr_b(dc0, cmp_sc);
                const uchar256 pk1 = v_u8_ld_tnsr_b(dc1, cmp_kv), sc1 = v_u8_ld_tnsr_b(dc1, cmp_sc);
                UNPACK_F4_BF16_STORE2_PAIR(pk0, sc0, j + 0, g, pk1, sc1, j + 1, g);
            } else {
                if (cs0 >= 0) {
                    int5 dc = {0, cs0, b, 0, 0};
                    UNPACK_F4_BF16_STORE2(v_u8_ld_tnsr_b(dc, cmp_kv), v_u8_ld_tnsr_b(dc, cmp_sc), j + 0, g);
                } else { STORE_DUAL_ZERO(j + 0, g); }
                if (cs1 >= 0) {
                    int5 dc = {0, cs1, b, 0, 0};
                    UNPACK_F4_BF16_STORE2(v_u8_ld_tnsr_b(dc, cmp_kv), v_u8_ld_tnsr_b(dc, cmp_sc), j + 1, g);
                } else { STORE_DUAL_ZERO(j + 1, g); }
            }
        }
        for (; j < j_end; ++j) {
            int5 ic = {j - 128, g, 0, 0, 0};
            const int cs = s_i32_ld_g((__global__ int*)gen_addr(ic, c_idxs));
            if (cs >= 0) {
                int5 dc = {0, cs, b, 0, 0};
                UNPACK_F4_BF16_STORE2(v_u8_ld_tnsr_b(dc, cmp_kv), v_u8_ld_tnsr_b(dc, cmp_sc), j, g);
            } else {
                STORE_DUAL_ZERO(j, g);
            }
        }
        pp += n_take;
        j = 0;
        ++g;
    }
}
