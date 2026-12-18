// DSV4.1f CSA2 Indexer Top-K Stage 2 Merge (Regime-1 Zero-Merge Direct Concat + Regime-2 Pigeonhole + 8-Way Zero-Spill bmax!).
// Table-free (0 LOOKUP, 0 CALC_FP_SPECIAL), 100% deterministic ascending tie-break.
//
// Two phases separated by a hardware SOB barrier:
//   phase == 0:
//     - If clen <= topk, returns immediately.
//     - If cand_mode == 1 && num_blocks > cand_topk_blocks:
//         * Fits VLM (nt16 <= 252, <=258K keys): 16-pass 128-wide VPU binary search.
//         * Larger (>258K, e.g. 512K L20): uses 24-TPC Pigeonhole bounds [T_lb_b, T_ub_b] from tmp_cnt[13..14] +
//           8-way (7-probe, 3 bits/pass) 128-wide VPU search (1-2 HBM passes instead of 16 -> ~10x faster!).
//         * Packs interleaved [gt0..3, eq0..3] bitmaps into cand_bmax[ti*8..ti*8+7].
//     - If mode == 2 (Regime 1, N_eff <= 32,896): SKIPS Top-512 merge 100%!
//     - Else (Regime 2, N_eff > 32,896): merges only the ~650-900 Pigeonhole survivors (~24 vecs instead of 192!)
//       with exact F32 32-bit tie-breaking and packs per-lane bitmasks into tmp_cnt[16..31 & 48..63, p, t].
//   phase == 1:
//     - If clen <= topk: emits [0..clen-1, -1..] into c_idxs via 8 vector stores.
//     - Optional L20 cand_blocks collection from cand_bmax bitmaps (0 float loads!).
//     - If mode == 2: concatenates 24 short winner arrays tmp_idx[0..cnt_p-1, p, t] directly into c_idxs (~3 us!).
//     - Else: collects exact ascending top-512 c_idxs from bitmasks.
//
// Tensors (TPC dim 0 fastest):
//   pos_buf     i32 [1 or T]
//   cand_blocks i32 [2048, T]
//   cand_cnt    i32 [64, T]
//   cand_bmax   f32 [max_blocks_pad, T]
//   tmp_val     f32 [512, 24, T]
//   tmp_idx     i32 [512, 24, T]
//   tmp_cnt     i32 [64, 24, T]
//   c_idxs      i32 [512, T]
// Index space: [T].
// Params: ratio (2 or 1), is_prefill (0 or 1), cand_mode (0/1/2), topk (512), cand_topk_blocks (2048), phase (0 or 1).
#include "g2m_math_gaudi2.h"

#define NEG_INF_KEY (-2147483640)
#define POS_INF_KEY ( 2147483640)
#define INT_MIN_KEY (-2147483647 - 1)
#define MAX_MERGE_VECS 252  // 252 * 256 B = 64,512 B VLM (128-wide u16 up to 32,256 blocks = 258K keys!)

__local__ int64 mk_buf[MAX_MERGE_VECS];
__local__ int cnt_slm[24];
__local__ volatile int z_slm[1];  // 4 B SLM LICM barrier: keeps phase==1 shift masks out of phase==0 VRF!

static inline int g2m_popcnt32(unsigned int x) {
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    x = (x + (x >> 4)) & 0x0f0f0f0fu;
    x = x + (x >> 8);
    x = x + (x >> 16);
    return (int)(x & 0x3fu);
}

static inline uchar256 g2m_shuf8_rot(uint64 l16_u, unsigned int add8) {
    const uint64 l8 = l16_u & 7u;
    const uint64 g1_bit = (l16_u & 8u) << 2;
    const uint64 u = (((l8 + add8) & 7u) | g1_bit | 0x80u) * 0x01010101u;
    return *((const uchar256*)&u);
}

static inline int64 pull_plus_16_raw(int64 x) {
    return v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

static inline int64 pull_minus_16_raw(int64 x) {
    return v_i32_mov_dual_group_all_b(x, 0xffffffff, 0, 0, 1, 2, MkWrA(3, 3, 3, 3), 0);
}

static inline int64 pull_plus_8_raw(int64 x, int64 l16_i, int swap_g) {
    const int64 sw = v_i32_mov_group_b(x, 0xffffffff, swap_g, x);
    const int64 sw_n = v_i32_mov_dual_group_all_b(sw, 0xffffffff, 1, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
    return v_i32_sel_less_i32_b(l16_i, 8, sw, sw_n);
}

static inline int64 pull_minus_8_raw(int64 x, int64 l16_i, int swap_g) {
    const int64 sw = v_i32_mov_group_b(x, 0xffffffff, swap_g, x);
    const int64 sw_p = v_i32_mov_dual_group_all_b(sw, 0xffffffff, 0, 0, 1, 2, MkWrA(3, 3, 3, 3), 0);
    return v_i32_sel_geq_i32_b(l16_i, 8, sw, sw_p);
}

static inline int64 pull_plus_small_raw(int64 x, uchar256 sh_p, int64 l16_i, int64 l8_i, int swap_g, int lim8) {
    const int64 x8 = pull_plus_8_raw(x, l16_i, swap_g);
    const int64 a = v_i32_shuffle_b(x, sh_p, 0, x);
    const int64 b = v_i32_shuffle_b(x8, sh_p, 0, x8);
    return v_i32_sel_less_i32_b(l8_i, lim8, a, b);
}

static inline int64 pull_minus_small_raw(int64 x, uchar256 sh_m, int64 l16_i, int64 l8_i, int swap_g, int d) {
    const int64 x8 = pull_minus_8_raw(x, l16_i, swap_g);
    const int64 a = v_i32_shuffle_b(x, sh_m, 0, x);
    const int64 b = v_i32_shuffle_b(x8, sh_m, 0, x8);
    return v_i32_sel_geq_i32_b(l8_i, d, a, b);
}

static inline int64 shift_right_k64(int64 x, int k, int64 lane_id, uint64 l16_u, int64 l16_i, int64 l8_i, int swap_g) {
    if (k & 1)  x = v_i32_sel_geq_i32_b(lane_id, 1,  pull_minus_small_raw(x, g2m_shuf8_rot(l16_u, 7u), l16_i, l8_i, swap_g, 1), 0);
    if (k & 2)  x = v_i32_sel_geq_i32_b(lane_id, 2,  pull_minus_small_raw(x, g2m_shuf8_rot(l16_u, 6u), l16_i, l8_i, swap_g, 2), 0);
    if (k & 4)  x = v_i32_sel_geq_i32_b(lane_id, 4,  pull_minus_small_raw(x, g2m_shuf8_rot(l16_u, 4u), l16_i, l8_i, swap_g, 4), 0);
    if (k & 8)  x = v_i32_sel_geq_i32_b(lane_id, 8,  pull_minus_8_raw(x, l16_i, swap_g), 0);
    if (k & 16) x = v_i32_sel_geq_i32_b(lane_id, 16, pull_minus_16_raw(x), 0);
    if (k & 32) x = v_i32_sel_geq_i32_b(lane_id, 32, v_i32_mov_dual_group_all_b(x, 0xffffffff, 0, 0, 0, 1, MkWrA(3, 3, 3, 3), 0), 0);
    return x;
}

static inline int64 shift_left_k64(int64 x, int k, int64 lane_id, uint64 l16_u, int64 l16_i, int64 l8_i, int swap_g) {
    if (k & 1)  x = v_i32_sel_less_i32_b(lane_id, 63, pull_plus_small_raw(x, g2m_shuf8_rot(l16_u, 1u), l16_i, l8_i, swap_g, 7), 0);
    if (k & 2)  x = v_i32_sel_less_i32_b(lane_id, 62, pull_plus_small_raw(x, g2m_shuf8_rot(l16_u, 2u), l16_i, l8_i, swap_g, 6), 0);
    if (k & 4)  x = v_i32_sel_less_i32_b(lane_id, 60, pull_plus_small_raw(x, g2m_shuf8_rot(l16_u, 4u), l16_i, l8_i, swap_g, 4), 0);
    if (k & 8)  x = v_i32_sel_less_i32_b(lane_id, 56, pull_plus_8_raw(x, l16_i, swap_g), 0);
    if (k & 16) x = v_i32_sel_less_i32_b(lane_id, 48, pull_plus_16_raw(x), 0);
    if (k & 32) x = v_i32_sel_less_i32_b(lane_id, 32, v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 2, 3, MkWrA(3, 3, 3, 3), 0), 0);
    return x;
}

#define SELECT_TIES_MASK64(GT0, GT1, EQ0, EQ1, TIES, M0, M1) do { \
    unsigned int te0_ = 0u, te1_ = 0u; \
    if ((TIES) > 0 && ((EQ0) | (EQ1)) != 0u) { \
        if ((EQ0) != 0u) { \
            const int c0_ = g2m_popcnt32((EQ0)); \
            if ((TIES) >= c0_) { te0_ = (EQ0); (TIES) -= c0_; } \
            else { \
                unsigned int e_ = (EQ0); \
                while ((TIES) > 0 && e_ != 0u) { \
                    const unsigned int b_ = e_ & (0u - e_); \
                    te0_ |= b_; e_ ^= b_; --(TIES); \
                } \
            } \
        } \
        if ((TIES) > 0 && (EQ1) != 0u) { \
            const int c1_ = g2m_popcnt32((EQ1)); \
            if ((TIES) >= c1_) { te1_ = (EQ1); (TIES) -= c1_; } \
            else { \
                unsigned int e_ = (EQ1); \
                while ((TIES) > 0 && e_ != 0u) { \
                    const unsigned int b_ = e_ & (0u - e_); \
                    te1_ |= b_; e_ ^= b_; --(TIES); \
                } \
            } \
        } \
    } \
    (M0) = (GT0) | te0_; \
    (M1) = (GT1) | te1_; \
} while (0)

#define COMPACT64_PAIR(M0, M1, V_IO, I_IO, DO_V) do { \
    if (!((M0) == 0xffffffffu && (M1) == 0xffffffffu)) { \
        const uint64 wm_ = v_u32_sel_less_i32_b(lane_id, 32, (uint64)(M0), (uint64)(M1)); \
        const bool64 act_ = v_u32_cmp_neq_b(wm_ & bit32_u, 0u); \
        int64 pz_ = v_i32_mov_vb((int64)0, 0, (int64)1, act_, 0); \
        pz_ += v_i32_sel_geq_i32_b(lane_id, 1,  pull_minus_small_raw(pz_, g2m_shuf8_rot(l16_u, 7u), l16_i, l8_i, swap_g, 1), 0); \
        pz_ += v_i32_sel_geq_i32_b(lane_id, 2,  pull_minus_small_raw(pz_, g2m_shuf8_rot(l16_u, 6u), l16_i, l8_i, swap_g, 2), 0); \
        pz_ += v_i32_sel_geq_i32_b(lane_id, 4,  pull_minus_small_raw(pz_, g2m_shuf8_rot(l16_u, 4u), l16_i, l8_i, swap_g, 4), 0); \
        pz_ += v_i32_sel_geq_i32_b(lane_id, 8,  pull_minus_8_raw(pz_, l16_i, swap_g), 0); \
        pz_ += v_i32_sel_geq_i32_b(lane_id, 16, pull_minus_16_raw(pz_), 0); \
        pz_ += v_i32_sel_geq_i32_b(lane_id, 32, v_i32_mov_dual_group_all_b(pz_, 0xffffffff, 0, 0, 0, 1, MkWrA(3, 3, 3, 3), 0), 0); \
        int64 sh_ = v_i32_mov_vb(pz_, 0, (int64)0, act_, 0); \
        { \
            const uchar256 sp_ = g2m_shuf8_rot(l16_u, 1u); \
            const int64 sr_ = v_i32_sel_less_i32_b(lane_id, 63, pull_plus_small_raw(sh_, sp_, l16_i, l8_i, swap_g, 7), 0); \
            const bool64 mv_ = v_i32_cmp_neq_b(sr_ & 1, 0); \
            sh_ = v_i32_mov_vb(sr_, 0, v_i32_sel_eq_i32_b(sh_ & 1, 0, sh_, 0), mv_, 0); \
            if (DO_V) (V_IO) = v_f32_mov_vb(as_float64(pull_plus_small_raw(as_int64((V_IO)), sp_, l16_i, l8_i, swap_g, 7)), 0, (V_IO), mv_, 0); \
            (I_IO) = v_i32_mov_vb(pull_plus_small_raw((I_IO), sp_, l16_i, l8_i, swap_g, 7), 0, (I_IO), mv_, 0); \
        } \
        { \
            const uchar256 sp_ = g2m_shuf8_rot(l16_u, 2u); \
            const int64 sr_ = v_i32_sel_less_i32_b(lane_id, 62, pull_plus_small_raw(sh_, sp_, l16_i, l8_i, swap_g, 6), 0); \
            const bool64 mv_ = v_i32_cmp_neq_b(sr_ & 2, 0); \
            sh_ = v_i32_mov_vb(sr_, 0, v_i32_sel_eq_i32_b(sh_ & 2, 0, sh_, 0), mv_, 0); \
            if (DO_V) (V_IO) = v_f32_mov_vb(as_float64(pull_plus_small_raw(as_int64((V_IO)), sp_, l16_i, l8_i, swap_g, 6)), 0, (V_IO), mv_, 0); \
            (I_IO) = v_i32_mov_vb(pull_plus_small_raw((I_IO), sp_, l16_i, l8_i, swap_g, 6), 0, (I_IO), mv_, 0); \
        } \
        { \
            const uchar256 sp_ = g2m_shuf8_rot(l16_u, 4u); \
            const int64 sr_ = v_i32_sel_less_i32_b(lane_id, 60, pull_plus_small_raw(sh_, sp_, l16_i, l8_i, swap_g, 4), 0); \
            const bool64 mv_ = v_i32_cmp_neq_b(sr_ & 4, 0); \
            sh_ = v_i32_mov_vb(sr_, 0, v_i32_sel_eq_i32_b(sh_ & 4, 0, sh_, 0), mv_, 0); \
            if (DO_V) (V_IO) = v_f32_mov_vb(as_float64(pull_plus_small_raw(as_int64((V_IO)), sp_, l16_i, l8_i, swap_g, 4)), 0, (V_IO), mv_, 0); \
            (I_IO) = v_i32_mov_vb(pull_plus_small_raw((I_IO), sp_, l16_i, l8_i, swap_g, 4), 0, (I_IO), mv_, 0); \
        } \
        { \
            const int64 sr_ = v_i32_sel_less_i32_b(lane_id, 56, pull_plus_8_raw(sh_, l16_i, swap_g), 0); \
            const bool64 mv_ = v_i32_cmp_neq_b(sr_ & 8, 0); \
            sh_ = v_i32_mov_vb(sr_, 0, v_i32_sel_eq_i32_b(sh_ & 8, 0, sh_, 0), mv_, 0); \
            if (DO_V) (V_IO) = v_f32_mov_vb(as_float64(pull_plus_8_raw(as_int64((V_IO)), l16_i, swap_g)), 0, (V_IO), mv_, 0); \
            (I_IO) = v_i32_mov_vb(pull_plus_8_raw((I_IO), l16_i, swap_g), 0, (I_IO), mv_, 0); \
        } \
        { \
            const int64 sr_ = v_i32_sel_less_i32_b(lane_id, 48, pull_plus_16_raw(sh_), 0); \
            const bool64 mv_ = v_i32_cmp_neq_b(sr_ & 16, 0); \
            sh_ = v_i32_mov_vb(sr_, 0, v_i32_sel_eq_i32_b(sh_ & 16, 0, sh_, 0), mv_, 0); \
            if (DO_V) (V_IO) = v_f32_mov_vb(as_float64(pull_plus_16_raw(as_int64((V_IO)))), 0, (V_IO), mv_, 0); \
            (I_IO) = v_i32_mov_vb(pull_plus_16_raw((I_IO)), 0, (I_IO), mv_, 0); \
        } \
        { \
            const int64 sr_ = v_i32_sel_less_i32_b(lane_id, 32, v_i32_mov_dual_group_all_b(sh_, 0xffffffff, 2, 3, 2, 3, MkWrA(3, 3, 3, 3), 0), 0); \
            const bool64 mv_ = v_i32_cmp_neq_b(sr_ & 32, 0); \
            if (DO_V) (V_IO) = v_f32_mov_vb(as_float64(v_i32_mov_dual_group_all_b(as_int64((V_IO)), 0xffffffff, 2, 3, 2, 3, MkWrA(3, 3, 3, 3), 0)), 0, (V_IO), mv_, 0); \
            (I_IO) = v_i32_mov_vb(v_i32_mov_dual_group_all_b((I_IO), 0xffffffff, 2, 3, 2, 3, MkWrA(3, 3, 3, 3), 0), 0, (I_IO), mv_, 0); \
        } \
    } \
} while (0)

#define APPEND_COMPACTED_MKBUF(CV, CI, RAW_CNT, LIM, OUT_N, OB_V, OB_I, IDX_OFF) do { \
    int cnt_ = (RAW_CNT); \
    const int rem_lim_ = (LIM) - (OUT_N); \
    if (cnt_ > rem_lim_) cnt_ = rem_lim_; \
    if (cnt_ > 0) { \
        const int sl_ = (OUT_N) & 63; \
        const int rem_s_ = 64 - sl_; \
        const int tk1_ = (cnt_ < rem_s_) ? cnt_ : rem_s_; \
        const float64 rvs_ = (sl_ > 0) ? as_float64(shift_right_k64(as_int64((CV)), sl_, lane_id, l16_u, l16_i, l8_i, swap_g)) : (CV); \
        const int64   ris_ = (sl_ > 0) ? shift_right_k64((CI), sl_, lane_id, l16_u, l16_i, l8_i, swap_g) : (CI); \
        const bool64 m1_ = v_i32_cmp_geq_b(lane_id, sl_) & v_i32_cmp_less_b(lane_id, sl_ + tk1_); \
        (OB_V) = v_f32_mov_vb(rvs_, 0, (OB_V), m1_, 0); \
        (OB_I) = v_i32_mov_vb(ris_, 0, (OB_I), m1_, 0); \
        if (sl_ + tk1_ == 64) { \
            const int ovi_ = (OUT_N) >> 6; \
            mk_buf[ovi_]             = *((const int64*)&(OB_V)); \
            mk_buf[(IDX_OFF) + ovi_] = (OB_I); \
            const int sp_ = cnt_ - rem_s_; \
            if (sp_ > 0) { \
                const float64 lvs_ = as_float64(shift_left_k64(as_int64((CV)), rem_s_, lane_id, l16_u, l16_i, l8_i, swap_g)); \
                const int64   lis_ = shift_left_k64((CI), rem_s_, lane_id, l16_u, l16_i, l8_i, swap_g); \
                const bool64 m2_ = v_i32_cmp_less_b(lane_id, sp_); \
                (OB_V) = v_f32_mov_vb(lvs_, 0, (float64)(-1.0e30f), m2_, 0); \
                (OB_I) = v_i32_mov_vb(lis_, 0, (int64)(-1), m2_, 0); \
            } else { \
                (OB_V) = (float64)(-1.0e30f); \
                (OB_I) = (int64)(-1); \
            } \
        } \
        (OUT_N) += cnt_; \
    } \
} while (0)

void main(tensor pos_buf, tensor cand_blocks, tensor cand_cnt, tensor cand_bmax,
          tensor tmp_val, tensor tmp_idx, tensor tmp_cnt, tensor c_idxs,
          tensor stream_topk_val, tensor stream_cand_val,
          int ratio, int is_prefill, int cand_mode, int topk, int cand_topk_blocks, int phase)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T = get_dim_size(c_idxs, 1);

    const int multi = (!is_prefill) && (get_dim_size(pos_buf, 0) > 1);
    int5 pc = {0, 0, 0, 0, 0};
    const int pos0_raw = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
    const int start_pos = multi ? 0 : pos0_raw;
    const int end_pos = start_pos + T;
    const int cmp_len_base = (ratio == 2) ? (end_pos >> 1) : end_pos;
    const int is_gen_tree = (multi && g2m_pos_is_gen_tree(pos_buf)) ? 1 : 0;
    const int is_mtree = (!is_gen_tree && multi && g2m_pos_is_multi_tree(pos_buf)) ? 1 : 0;
    int gt_N = 0, gt_nr2 = 0, gt_pos0 = pos0_raw;
    if (is_gen_tree) {
        int5 c17 = {17, 0, 0, 0, 0}, c18 = {18, 0, 0, 0, 0};
        const int m17 = s_i32_ld_g((__global__ int*)gen_addr(c17, pos_buf));
        gt_N = m17 & 0xff;
        gt_nr2 = (m17 >> 8) & 0xff;
        gt_pos0 = s_i32_ld_g((__global__ int*)gen_addr(c18, pos_buf));
    }
    int is_tree = 0;
    if (!is_gen_tree && !is_mtree && multi && T == 6) {
        int5 p1c = {1, 0, 0, 0, 0}, p4c = {4, 0, 0, 0, 0};
        is_tree = (s_i32_ld_g((__global__ int*)gen_addr(p1c, pos_buf)) == pos0_raw + 1) &&
                  (s_i32_ld_g((__global__ int*)gen_addr(p4c, pos_buf)) == pos0_raw + 1);
    }

    const uint64 lanes_u = read_lane_id_4b_b();
    const int64 lane_id = (int64)lanes_u;
    const int64 l32 = lane_id & 31;
    const uint64 bit32_u = ((uint64)1u) << (lanes_u & 31u);
    const int64 bit32 = *((const int64*)&bit32_u);
    const int swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                       SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    z_slm[0] = 0;

    for (int t = start[0]; t < end[0]; ++t) {
        int cmp_len = cmp_len_base;
        int cmp_act = cmp_len_base;
        int skip_lo = 0, skip_hi = 0;
        int gt_vis = 0;
        int gt_act = is_gen_tree;
        int gt_p0_t = gt_pos0;
        int gt_N_t = gt_N;
        int gt_nr2_t = gt_nr2;
        if (multi) {
            int5 ptc = {t, 0, 0, 0, 0};
            const int raw_p = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf));
            const int pt = (raw_p < 0) ? 0 : (raw_p + 1);
            cmp_act = (ratio == 2) ? (pt >> 1) : pt;
            if (is_gen_tree) {
                int5 vc = {37 + t, 0, 0, 0, 0};
                const int vis = s_i32_ld_g((__global__ int*)gen_addr(vc, pos_buf));
                gt_vis = (ratio == 2) ? ((vis >> 16) & 0xffff) : (vis & 0xffff);
                if (ratio == 2) {
                    int5 prc = {21 + t, 0, 0, 0, 0};
                    const int d_r2 = (s_i32_ld_g((__global__ int*)gen_addr(prc, pos_buf)) >> 24) & 0xff;
                    cmp_len = (gt_pos0 >> 1) + d_r2;
                } else {
                    cmp_len = gt_pos0 + t + 1;
                }
            } else if (is_mtree) {
                const int bm = g2m_div_k_fold(t, 6);
                const int mh = g2m_mtree_hdr(pos_buf, bm);
                if (raw_p >= 0 && ((mh & 1) != 0)) {
                    gt_act = 1;
                    const int kk = t - bm * 6;
                    gt_N_t = (mh >> 1) & 0x7f;
                    gt_nr2_t = (mh >> 8) & 0xff;
                    gt_p0_t = g2m_mtree_pos0(pos_buf, bm);
                    const int vis = g2m_mtree_vis(pos_buf, bm, kk);
                    gt_vis = (ratio == 2) ? ((vis >> 16) & 0xffff) : (vis & 0xffff);
                    if (ratio == 2) {
                        const int d_r2 = (g2m_mtree_par_r2(pos_buf, bm, kk) >> 24) & 0xff;
                        cmp_len = (gt_p0_t >> 1) + d_r2;
                    } else {
                        cmp_len = gt_p0_t + kk + 1;
                    }
                } else {
                    cmp_len = cmp_act;
                }
            } else if (is_tree && t >= 4) {
                if (ratio == 1) {
                    cmp_len = pos0_raw + t + 1;
                    skip_lo = pos0_raw + 1;
                    skip_hi = pos0_raw + 4;
                } else {
                    const int m = pos0_raw >> 1;
                    if ((pos0_raw & 1) == 0) {
                        cmp_len = m + 3;
                        skip_lo = m;
                        skip_hi = m + 2;
                    } else if (t == 4) {
                        cmp_len = m + 1;
                    } else {
                        cmp_len = m + 3;
                        skip_lo = m + 1;
                        skip_hi = m + 2;
                    }
                }
            } else {
                cmp_len = cmp_act;
            }
        }
        const int clen = is_prefill ? ((ratio == 2) ? ((start_pos + t + 1) >> 1) : (start_pos + t + 1)) : cmp_len;
        const int clen_act = is_prefill ? clen : cmp_act;
        const int cm = cand_mode & 0xff;
        const int stream_mode = ((cand_mode & 0x200) != 0);

        // =========================================================================================
        // STREAMING 64K-SEGMENT ONLINE MERGE (G2M_PF_STREAM_IDX=1, clen > 65536 up to 16M keys!)
        //   cand_bmax layout [8960, T]:
        //     [0..8191]    = segment raw f32 block maxes (preserved for phase==1!)
        //     [8192..8703] = S block [gt0..3, eq0..3] bitmaps (<=64 tiles)
        //     [8704..8705] = S 2-word tnz summary
        //     [8768..8895] = R block [gt0..3, eq0..3] bitmaps (<=16 tiles)
        //   cand_cnt layout [64, T]:
        //     [0]      = prev_b / out_b (L20 candidate block count)
        //     [16..20] = lo_k, gt_k, lo_b, gt_b, b_use_bm
        //     [24..39] = R Top-512 [gt_lo, eq_lo] bitmaps (8 vecs)
        //     [40..55] = R Top-512 [gt_hi, eq_hi] bitmaps (8 vecs)
        // =========================================================================================
        if (stream_mode) {
            const int seg_idx = (cand_mode >> 16) & 0xff;
            const int k_seg = seg_idx << 16;
            const int b_seg = seg_idx << 13;
            int5 mdc_s = {5, 0, t, 0, 0};
            const int smode = s_i32_ld_g((__global__ int*)gen_addr(mdc_s, tmp_cnt));
            if (smode == 4) continue;  // SEG_EMPTY: token t has no keys in this segment

            const int clen_blk = (gt_act && ratio == 1) ? clen_act : clen;
            const int rem_k = clen_blk - k_seg;
            const int seg_len = (rem_k <= 0) ? 0 : ((rem_k < 65536) ? rem_k : 65536);
            const int num_blocks = (clen_blk + 7) >> 3;
            const int nb_seg = (seg_len + 7) >> 3;  // 0..8192
            const int last_blk = (clen_blk - 1) >> 3;
            const int has_last = (nb_seg > 0) && (last_blk >= b_seg) && (last_blk < b_seg + nb_seg);
            const int loc_last = has_last ? (last_blk - b_seg) : -1;

            if (phase == 0) {
                // 1. Optional L20 Streaming Top-2048 Candidate Block Search (R <= 2048 + S <= 8192 in VLM!)
                int64 lo_b = (int64)INT_MIN_KEY;
                int64 gt_b = (int64)0;
                int b_use_bm = 0;
                if (cm == 1 && num_blocks > cand_topk_blocks && nb_seg > 0) {
                    int prev_b = 0;
                    if (seg_idx > 0) {
                        int5 cc0 = {0, t, 0, 0, 0};
                        prev_b = s_i32_ld_g((__global__ int*)gen_addr(cc0, cand_cnt));
                        if (prev_b < 0) prev_b = 0;
                        if (prev_b > cand_topk_blocks) prev_b = cand_topk_blocks;
                    }
                    const int nb_vec_r = (prev_b + 63) >> 6;
                    const int nt16_r = (nb_vec_r + 1) >> 1;  // <= 16
                    const int nb_vec_s = (nb_seg + 63) >> 6;
                    const int nt16_s = (nb_vec_s + 1) >> 1;  // <= 64
                    const int need_b = has_last ? (cand_topk_blocks - 1) : cand_topk_blocks;

                    if (prev_b + nb_seg <= cand_topk_blocks) {
                        b_use_bm = 3;  // COPY_ALL (R + S fit inside cand_topk_blocks!)
                    } else {
                        b_use_bm = 2;
                        // Load R (<= 16 tiles) -> mk_buf[0..nt16_r-1]
                        for (int ti = 0; ti < nt16_r; ++ti) {
                            const int v0 = ti << 1;
                            uint64 k0 = (uint64)0u, k1 = (uint64)0u;
                            for (int hf = 0; hf < 2; ++hf) {
                                const int v = v0 + hf;
                                if (v >= nb_vec_r) break;
                                const int b_base = v << 6;
                                int5 bc = {b_base, t, 0, 0, 0};
                                const float64 bv = v_f32_ld_tnsr_b(bc, stream_cand_val, SW_L0CS);
                                const bool64 valid = v_i32_cmp_less_b(lane_id + b_base, prev_b);
                                const uint64 ku = v_u32_mov_vb(g2m_f32_to_ord_u16(bv), 0, (uint64)0u, valid, 0);
                                if (hf == 0) k0 = ku;
                                else         k1 = ku;
                            }
                            const ushort128 kv16 = convert_uint128_to_ushort128((uint128){k0, k1}, SW_LINEAR);
                            mk_buf[ti] = *((const int64*)&kv16);
                        }
                        // Load S (<= 64 tiles) -> mk_buf[16 .. 16+nt16_s-1]
                        for (int ti = 0; ti < nt16_s; ++ti) {
                            const int v0 = ti << 1;
                            uint64 k0 = (uint64)0u, k1 = (uint64)0u;
                            for (int hf = 0; hf < 2; ++hf) {
                                const int v = v0 + hf;
                                if (v >= nb_vec_s) break;
                                const int b_base = v << 6;
                                int5 bc = {b_base, t, 0, 0, 0};
                                const float64 bv = v_f32_ld_tnsr_b(bc, cand_bmax, SW_L0CS);
                                const int64 b_idx = lane_id + b_base;
                                bool64 valid = v_i32_cmp_less_b(b_idx, nb_seg);
                                if (has_last) valid = valid & v_i32_cmp_neq_b(b_idx, loc_last);
                                const uint64 ku = v_u32_mov_vb(g2m_f32_to_ord_u16(bv), 0, (uint64)0u, valid, 0);
                                if (hf == 0) k0 = ku;
                                else         k1 = ku;
                            }
                            const ushort128 kv16 = convert_uint128_to_ushort128((uint128){k0, k1}, SW_LINEAR);
                            mk_buf[16 + ti] = *((const int64*)&kv16);
                        }

                        // 16-pass 128-wide VPU binary search across R + S!
                        ushort128 thr16_b = (ushort128)0;
#pragma loop_unroll(1)
                        for (int bit = 15; bit >= 0; --bit) {
                            const ushort128 trial = thr16_b | (ushort128)(1u << bit);
                            short128 c0 = 0, c1 = 0;
                            for (int ti = 0; ti < nt16_r; ++ti) {
                                const ushort128 u = *((const ushort128*)&mk_buf[ti]);
                                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(u, trial), 0);
                            }
                            int ti = 0;
#pragma loop_unroll(1)
                            for (; ti + 2 <= nt16_s; ti += 2) {
                                const ushort128 u0 = *((const ushort128*)&mk_buf[16 + ti + 0]);
                                const ushort128 u1 = *((const ushort128*)&mk_buf[16 + ti + 1]);
                                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(u0, trial), 0);
                                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(u1, trial), 0);
                            }
                            if (ti < nt16_s) {
                                const ushort128 u = *((const ushort128*)&mk_buf[16 + ti]);
                                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(u, trial), 0);
                            }
                            const uint64 cnt_u = as_uint64(g2m_sum128_i16(c0 + c1));
                            const ushort128 cnt16 = convert_uint128_to_ushort128((uint128){cnt_u, cnt_u}, SW_LINEAR);
                            thr16_b = v_u16_sel_geq_u16_b(cnt16, (unsigned short)need_b, trial, thr16_b);
                        }

                        // Pack R bitmaps into cand_bmax[8768 + ti*8 .. +7, t]
                        int64 gt_acc = (int64)0;
                        for (int ti = 0; ti < nt16_r; ++ti) {
                            const ushort128 kv16 = *((const ushort128*)&mk_buf[ti]);
                            const bool128 live = v_u16_cmp_grt_b(kv16, (unsigned short)0);
                            const bool128 gp = live & v_u16_cmp_grt_b(kv16, thr16_b);
                            const bool128 ep = live & v_u16_cmp_eq_b(kv16, thr16_b);
                            gt_acc = gt_acc + g2m_sum128_i16(v_i16_mov_vb((short128)1, 0, (short128)0, gp, 0));
                            const uint64 gw_u = g2m_pack128_u32(gp, lanes_u);
                            const uint64 ew_u = g2m_pack128_u32(ep, lanes_u);
                            int5 bc = {8768 + (ti << 3), t, 0, 0, 0};
                            v_f32_st_tnsr_partial(bc, cand_bmax, as_float64(gw_u), 3, 0);
                            bc[0] = 8768 + (ti << 3) + 4;
                            v_f32_st_tnsr_partial(bc, cand_bmax, as_float64(ew_u), 3, 0);
                        }

                        // Pack S bitmaps into cand_bmax[8192 + ti*8 .. +7, t] + 2-word tnz at [8704..8705, t]
                        int64 tnz_vec = (int64)0;
                        int64 tnz_w = (int64)0;
                        const int lb_ti = has_last ? (loc_last >> 7) : -1;
                        const int lb_w = has_last ? ((loc_last >> 5) & 3) : 0;
                        const unsigned int lb_bit = has_last ? (1u << (loc_last & 31)) : 0u;
#pragma loop_unroll(1)
                        for (int ti = 0; ti < nt16_s; ++ti) {
                            const ushort128 kv16 = *((const ushort128*)&mk_buf[16 + ti]);
                            const bool128 live = v_u16_cmp_grt_b(kv16, (unsigned short)0);
                            const bool128 gp = live & v_u16_cmp_grt_b(kv16, thr16_b);
                            const bool128 ep = live & v_u16_cmp_eq_b(kv16, thr16_b);
                            gt_acc = gt_acc + g2m_sum128_i16(v_i16_mov_vb((short128)1, 0, (short128)0, gp, 0));

                            const int t32 = ti & 31;
                            const int bit_s = (int)(1u << t32);
                            const int64 any_c = g2m_sum128_i16(v_i16_mov_vb((short128)1, 0, (short128)0, gp | ep, 0));
                            const int64 bit_v = (has_last && ti == lb_ti)
                                                    ? (int64)bit_s
                                                    : v_i32_sel_grt_i32_b(any_c, 0, (int64)bit_s, (int64)0);
                            tnz_w = tnz_w | bit_v;
                            if (t32 == 31 || ti + 1 == nt16_s) {
                                tnz_vec = v_i32_sel_eq_i32_b(lane_id, ti >> 5, tnz_w, tnz_vec);
                                tnz_w = (int64)0;
                            }

                            uint64 gw_u = g2m_pack128_u32(gp, lanes_u);
                            const uint64 ew_u = g2m_pack128_u32(ep, lanes_u);
                            if (has_last && ti == lb_ti) {
                                const int64 gw_i = *((const int64*)&gw_u);
                                const int64 gw_p = v_i32_sel_eq_i32_b(lane_id, lb_w, gw_i | (int64)((int)lb_bit), gw_i);
                                gw_u = as_uint64(gw_p);
                            }
                            int5 bc = {8192 + (ti << 3), t, 0, 0, 0};
                            v_f32_st_tnsr_partial(bc, cand_bmax, as_float64(gw_u), 3, 0);
                            bc[0] = 8192 + (ti << 3) + 4;
                            v_f32_st_tnsr_partial(bc, cand_bmax, as_float64(ew_u), 3, 0);
                        }
                        int5 tc_s = {8704, t, 0, 0, 0};
                        v_f32_st_tnsr_partial(tc_s, cand_bmax, as_float64(tnz_vec), 1, 0);

                        const uint128 thr32_b = convert_ushort128_to_uint128(thr16_b, SW_LINEAR);
                        lo_b = *((const int64*)&thr32_b.v1);
                        gt_b = gt_acc;
                    }
                }

                // 2. Streaming Top-512 Merge Search (seg_idx == 0 with Regime-1/TAIL_ALL skips search -> direct splice;
                //    seg_idx == 0 with Regime-2 smode == 0 merges S slices with n_r_vec = 0!)
                if (seg_idx == 0 && smode != 0) {
                    int64 cvec = (int64)0;
                    cvec = v_i32_sel_eq_i32_b(lane_id, 1, (int64)(-1), cvec);
                    cvec = v_i32_sel_eq_i32_b(lane_id, 2, lo_b, cvec);
                    cvec = v_i32_sel_eq_i32_b(lane_id, 3, gt_b, cvec);
                    cvec = v_i32_sel_eq_i32_b(lane_id, 4, (int64)b_use_bm, cvec);
                    int5 oc = {16, t, 0, 0, 0};
                    v_i32_st_tnsr_partial(oc, cand_cnt, cvec, 4, 0);
                    continue;
                }

                // seg_idx > 0: check S counts first (4-way MLP) so tot_s == 0 skips loading R completely!
                int tot_s = 0;
#pragma loop_unroll(1)
                for (int p = 0; p < 24; p += 4) {
                    int5 m0 = {0, p + 0, t, 0, 0};
                    int5 m1 = {0, p + 1, t, 0, 0};
                    int5 m2 = {0, p + 2, t, 0, 0};
                    int5 m3 = {0, p + 3, t, 0, 0};
                    const int c0 = s_i32_ld_g((__global__ int*)gen_addr(m0, tmp_cnt));
                    const int c1 = s_i32_ld_g((__global__ int*)gen_addr(m1, tmp_cnt));
                    const int c2 = s_i32_ld_g((__global__ int*)gen_addr(m2, tmp_cnt));
                    const int c3 = s_i32_ld_g((__global__ int*)gen_addr(m3, tmp_cnt));
                    cnt_slm[p + 0] = c0;
                    cnt_slm[p + 1] = c1;
                    cnt_slm[p + 2] = c2;
                    cnt_slm[p + 3] = c3;
                    if (c0 > 0) tot_s += c0;
                    if (c1 > 0) tot_s += c1;
                    if (c2 > 0) tot_s += c2;
                    if (c3 > 0) tot_s += c3;
                }

                if (tot_s == 0) {
                    int64 cvec = (int64)0;
                    cvec = v_i32_sel_eq_i32_b(lane_id, 1, (int64)(-2), cvec);  // keep R & cand_cnt[21] untouched
                    cvec = v_i32_sel_eq_i32_b(lane_id, 2, lo_b, cvec);
                    cvec = v_i32_sel_eq_i32_b(lane_id, 3, gt_b, cvec);
                    cvec = v_i32_sel_eq_i32_b(lane_id, 4, (int64)b_use_bm, cvec);
                    int5 oc = {16, t, 0, 0, 0};
                    v_i32_st_tnsr_partial(oc, cand_cnt, cvec, 4, 0);
                    continue;
                }

                // Load R (8 vecs from stream_topk_val when seg_idx > 0) + non-empty S slices from tmp_val into mk_buf!
                const int n_r_vec = (seg_idx > 0) ? ((topk + 63) >> 6) : 0;  // 8 or 0
                int tot_vec = 0;
                int64 kmin = (int64)POS_INF_KEY;
                int64 kmax = (int64)NEG_INF_KEY;

                for (int v = 0; v < n_r_vec; ++v) {
                    const int c_base = v << 6;
                    int5 vc = {c_base, t, 0, 0, 0};
                    const float64 sv = v_f32_ld_tnsr_b(vc, stream_topk_val, SW_L0CS);
                    const int64 oid = v_i32_ld_tnsr_b(vc, c_idxs, SW_L0CS);
                    const bool64 valid = v_i32_cmp_geq_b(oid, 0) & v_i32_cmp_less_b(lane_id + c_base, topk);
                    const int64 kv_raw = g2m_f32_to_ord_i32(sv);
                    const int64 kv_lo = v_i32_mov_vb(kv_raw, 0, (int64)POS_INF_KEY, valid, 0);
                    const int64 kv_hi = v_i32_mov_vb(kv_raw, 0, (int64)NEG_INF_KEY, valid, 0);
                    kmin = v_i32_min_b(kmin, kv_lo);
                    kmax = v_i32_max_b(kmax, kv_hi);
                    mk_buf[tot_vec++] = kv_hi;
                }
                for (int p = 0; p < 24; ++p) {
                    const int cnt_p = cnt_slm[p];
                    if (cnt_p <= 0) continue;
                    const int nv_p = (cnt_p + 63) >> 6;
                    for (int v = 0; v < nv_p; ++v) {
                        const int c_base = v << 6;
                        int5 vc = {c_base, p, t, 0, 0};
                        const float64 sv = v_f32_ld_tnsr_b(vc, tmp_val, SW_L0CS);
                        const int64 c_idx = lane_id + c_base;
                        const int64 kv_raw = g2m_f32_to_ord_i32(sv);
                        const int64 kv_lo = v_i32_sel_less_i32_b(c_idx, cnt_p, kv_raw, (int64)POS_INF_KEY);
                        const int64 kv_hi = v_i32_sel_less_i32_b(c_idx, cnt_p, kv_raw, (int64)NEG_INF_KEY);
                        kmin = v_i32_min_b(kmin, kv_lo);
                        kmax = v_i32_max_b(kmax, kv_hi);
                        mk_buf[tot_vec++] = kv_hi;
                    }
                }

                int64 lo_k = g2m_min64_i32(kmin);
                int64 hi_k = g2m_max64_i32(kmax);
#pragma loop_unroll(1)
                for (int it = 0; it < 32; ++it) {
                    const int64 mid_k = (lo_k >> 1) + (hi_k >> 1) + ((lo_k | hi_k) & (int64)1);
                    int64 c0 = (int64)0, c1 = (int64)0;
                    int i = 0;
#pragma loop_unroll(1)
                    for (; i + 2 <= tot_vec; i += 2) {
                        c0 = c0 + v_i32_sel_geq_i32_b(mk_buf[i + 0], mid_k, 1, 0);
                        c1 = c1 + v_i32_sel_geq_i32_b(mk_buf[i + 1], mid_k, 1, 0);
                    }
                    for (; i < tot_vec; ++i) {
                        c0 = c0 + v_i32_sel_geq_i32_b(mk_buf[i], mid_k, 1, 0);
                    }
                    const int64 cnt_v = g2m_sum64_i32(c0 + c1);
                    lo_k = v_i32_sel_geq_i32_b(cnt_v, topk, mid_k, lo_k);
                    hi_k = v_i32_sel_geq_i32_b(cnt_v, topk, hi_k, mid_k - 1);
                }

                // Pack R bitmasks -> cand_cnt[24..39, t] (lo32) & cand_cnt[40..55, t] (hi32)
                int64 gt0 = (int64)0;
                if (n_r_vec > 0) {
                    int64 r_bm_lo = (int64)0;
                    int64 r_bm_hi = (int64)0;
                    for (int k = 0; k < n_r_vec; ++k) {
                        const int64 ki = mk_buf[k];
                        const bool64 live = v_i32_cmp_grt_b(ki, (int64)NEG_INF_KEY);
                        const int64 g_one = v_i32_mov_vb(v_i32_sel_grt_i32_b(ki, lo_k, 1, 0), 0, (int64)0, live, 0);
                        const int64 g_bit = v_i32_mov_vb(v_i32_sel_grt_i32_b(ki, lo_k, bit32, 0), 0, (int64)0, live, 0);
                        const int64 e_bit = v_i32_mov_vb(v_i32_sel_eq_i32_b(ki, lo_k, bit32, 0), 0, (int64)0, live, 0);
                        gt0 = gt0 + g_one;
                        const int64 g_m = g2m_or32_pair_i32(g_bit);
                        const int64 e_m = g2m_or32_pair_i32(e_bit);
                        const int64 g_m_hi = v_i32_mov_dual_group_all_b(g_m, 0xffffffff, 2, 3, 2, 3, MkWrA(3, 3, 3, 3), 0);
                        const int64 e_m_hi = v_i32_mov_dual_group_all_b(e_m, 0xffffffff, 2, 3, 2, 3, MkWrA(3, 3, 3, 3), 0);
                        r_bm_lo = v_i32_sel_eq_i32_b(lane_id, (k << 1),     g_m,    r_bm_lo);
                        r_bm_lo = v_i32_sel_eq_i32_b(lane_id, (k << 1) + 1, e_m,    r_bm_lo);
                        r_bm_hi = v_i32_sel_eq_i32_b(lane_id, (k << 1),     g_m_hi, r_bm_hi);
                        r_bm_hi = v_i32_sel_eq_i32_b(lane_id, (k << 1) + 1, e_m_hi, r_bm_hi);
                    }
                    int5 rbc = {24, t, 0, 0, 0};
                    v_i32_st_tnsr_partial(rbc, cand_cnt, r_bm_lo, 15, 0);
                    rbc[0] = 40;
                    v_i32_st_tnsr_partial(rbc, cand_cnt, r_bm_hi, 15, 0);
                }

                // Pack S bitmasks -> tmp_cnt[16..31 & 48..63, p, t]
                int v_off = n_r_vec;
                for (int p = 0; p < 24; ++p) {
                    const int cnt_p = cnt_slm[p];
                    if (cnt_p <= 0) continue;
                    const int nv_p = (cnt_p + 63) >> 6;
                    int5 tc = {0, p, t, 0, 0};
                    int64 mvec = v_i32_ld_tnsr_b(tc, tmp_cnt);
#pragma loop_unroll(1)
                    for (int k = 0; k < nv_p; ++k) {
                        const int64 ki = mk_buf[v_off + k];
                        const int64 c_idx = lane_id + (k << 6);
                        gt0 = gt0 + v_i32_sel_less_i32_b(c_idx, cnt_p, v_i32_sel_grt_i32_b(ki, lo_k, 1, 0), 0);
                        const int64 g_bit = v_i32_sel_less_i32_b(c_idx, cnt_p, v_i32_sel_grt_i32_b(ki, lo_k, bit32, 0), 0);
                        const int64 e_bit = v_i32_sel_less_i32_b(c_idx, cnt_p, v_i32_sel_eq_i32_b(ki, lo_k, bit32, 0), 0);
                        const int64 g_m = g2m_or32_pair_i32(g_bit);
                        const int64 e_m = g2m_or32_pair_i32(e_bit);
                        mvec = v_i32_sel_eq_i32_b(l32, 16 + (k << 1), g_m, mvec);
                        mvec = v_i32_sel_eq_i32_b(l32, 16 + (k << 1) + 1, e_m, mvec);
                    }
                    v_i32_st_tnsr(tc, tmp_cnt, mvec);
                    v_off += nv_p;
                }
                const int64 gt_k = g2m_sum64_i32(gt0);

                const float64 trun_f = (seg_idx > 0 || tot_s >= topk) ? g2m_ord_i32_to_f32(lo_k) : (float64)(-1.0e30f);
                int64 cvec = lo_k;
                cvec = v_i32_sel_eq_i32_b(lane_id, 1, gt_k, cvec);
                cvec = v_i32_sel_eq_i32_b(lane_id, 2, lo_b, cvec);
                cvec = v_i32_sel_eq_i32_b(lane_id, 3, gt_b, cvec);
                cvec = v_i32_sel_eq_i32_b(lane_id, 4, (int64)b_use_bm, cvec);
                cvec = v_i32_sel_eq_i32_b(lane_id, 5, as_int64(trun_f), cvec);  // cand_cnt[21] = T_run_new (f32)
                int5 oc = {16, t, 0, 0, 0};
                v_i32_st_tnsr_partial(oc, cand_cnt, cvec, 5, 0);
            } else {
                // PHASE 1 (stream_mode == 1): hazard-free buffered merge emission!
                const uint64 l16_u = (lanes_u + (unsigned int)z_slm[0]) & 15u;
                const int64 l16_i = (int64)l16_u;
                const int64 l8_i = l16_i & 7;
                // 1. Optional L20 Streaming Candidate Blocks Collection
                if (cm == 1 && num_blocks > cand_topk_blocks && nb_seg > 0) {
                    int5 mc = {19, t, 0, 0, 0};
                    const int gt_b = s_i32_ld_g((__global__ int*)gen_addr(mc, cand_cnt));
                    mc[0] = 20;
                    const int b_use_bm = s_i32_ld_g((__global__ int*)gen_addr(mc, cand_cnt));
                    int prev_b = 0;
                    if (seg_idx > 0) {
                        mc[0] = 0;
                        prev_b = s_i32_ld_g((__global__ int*)gen_addr(mc, cand_cnt));
                        if (prev_b < 0) prev_b = 0;
                        if (prev_b > cand_topk_blocks) prev_b = cand_topk_blocks;
                    }
                    const int need_b = has_last ? (cand_topk_blocks - 1) : cand_topk_blocks;
                    int ties_b = (gt_b < need_b) ? (need_b - gt_b) : 0;

                    int out_b = 0;
                    float64 ob_v = (float64)(-1.0e30f);
                    int64 ob_i = (int64)(-1);

                    if (b_use_bm == 3) {
                        // COPY_ALL: R [0..prev_b-1] + S [0..nb_seg-1]
                        for (int r = 0; r < prev_b && out_b < cand_topk_blocks; ++r) {
                            int5 rc = {r, t, 0, 0, 0};
                            const float bv = s_f32_ld_g((__global__ float*)gen_addr(rc, stream_cand_val));
                            const int bid = s_i32_ld_g((__global__ int*)gen_addr(rc, cand_blocks));
                            const int slot = out_b & 63;
                            ob_v = v_f32_sel_eq_i32_b(lane_id, slot, bv, ob_v);
                            ob_i = v_i32_sel_eq_i32_b(lane_id, slot, bid, ob_i);
                            ++out_b;
                            if ((out_b & 63) == 0) {
                                const int ov_idx = (out_b >> 6) - 1;
                                mk_buf[ov_idx]      = *((const int64*)&ob_v);
                                mk_buf[32 + ov_idx] = ob_i;
                                ob_v = (float64)(-1.0e30f);
                                ob_i = (int64)(-1);
                            }
                        }
                        for (int b_loc = 0; b_loc < nb_seg && out_b < cand_topk_blocks; ++b_loc) {
                            int5 bc = {b_loc, t, 0, 0, 0};
                            const float bv = s_f32_ld_g((__global__ float*)gen_addr(bc, cand_bmax));
                            const int bid = b_seg + b_loc;
                            const int slot = out_b & 63;
                            ob_v = v_f32_sel_eq_i32_b(lane_id, slot, bv, ob_v);
                            ob_i = v_i32_sel_eq_i32_b(lane_id, slot, bid, ob_i);
                            ++out_b;
                            if ((out_b & 63) == 0) {
                                const int ov_idx = (out_b >> 6) - 1;
                                mk_buf[ov_idx]      = *((const int64*)&ob_v);
                                mk_buf[32 + ov_idx] = ob_i;
                                ob_v = (float64)(-1.0e30f);
                                ob_i = (int64)(-1);
                            }
                        }
                    } else if (b_use_bm == 2) {
                        // Post-9C L4-2: 64-lane SIMD Butterfly Left-Pack Stream Compaction for L20 cand_blocks!
                        const int nb_vec_r = (prev_b + 63) >> 6;
                        const int nt16_r = (nb_vec_r + 1) >> 1;
#pragma loop_unroll(1)
                        for (int ti = 0; ti < nt16_r && out_b < cand_topk_blocks; ++ti) {
                            const int t_base = ti << 7;
                            const int w_off = 8768 + (ti << 3);
                            for (int hf = 0; hf < 2 && out_b < cand_topk_blocks; ++hf) {
                                const int w0 = hf << 1;
                                int5 bc = {w_off + w0, t, 0, 0, 0};
                                const unsigned int gt_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(bc, cand_bmax));
                                bc[0] = w_off + w0 + 1;
                                const unsigned int gt_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(bc, cand_bmax));
                                unsigned int eq_w0 = 0u, eq_w1 = 0u;
                                if (ties_b > 0) {
                                    bc[0] = w_off + 4 + w0;
                                    eq_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(bc, cand_bmax));
                                    bc[0] = w_off + 4 + w0 + 1;
                                    eq_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(bc, cand_bmax));
                                }
                                unsigned int m0 = 0u, m1 = 0u;
                                SELECT_TIES_MASK64(gt_w0, gt_w1, eq_w0, eq_w1, ties_b, m0, m1);
                                if ((m0 | m1) == 0u) continue;
                                const int v_base = t_base + (hf << 6);
                                int5 rc = {v_base, t, 0, 0, 0};
                                float64 rv = v_f32_ld_tnsr_b(rc, stream_cand_val, SW_L0CS);
                                int64   ri = v_i32_ld_tnsr_b(rc, cand_blocks, SW_L0CS);
                                const int cnt = g2m_popcnt32(m0) + g2m_popcnt32(m1);
                                COMPACT64_PAIR(m0, m1, rv, ri, 1);
                                APPEND_COMPACTED_MKBUF(rv, ri, cnt, cand_topk_blocks, out_b, ob_v, ob_i, 32);
                            }
                        }

                        // Scan S bitmaps using 2-word tnz summary at cand_bmax[8704..8705, t]
                        const int nb_vec_s = (nb_seg + 63) >> 6;
                        const int nt16_s = (nb_vec_s + 1) >> 1;
                        const int n_tnz = (nt16_s + 31) >> 5;
#pragma loop_unroll(1)
                        for (int m = 0; m < n_tnz && out_b < cand_topk_blocks; ++m) {
                            int5 nc = {8704 + m, t, 0, 0, 0};
                            unsigned int tmask = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(nc, cand_bmax));
                            while (tmask != 0u && out_b < cand_topk_blocks) {
                                const int tb = s_u32_find_first(tmask, SW_FIND_ONE | SW_LSB);
                                tmask &= (tmask - 1u);
                                const int ti = (m << 5) + tb;
                                const int t_base = ti << 7;
                                const int w_off = 8192 + (ti << 3);
                                for (int hf = 0; hf < 2 && out_b < cand_topk_blocks; ++hf) {
                                    const int w0 = hf << 1;
                                    int5 bc = {w_off + w0, t, 0, 0, 0};
                                    const unsigned int gt_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(bc, cand_bmax));
                                    bc[0] = w_off + w0 + 1;
                                    const unsigned int gt_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(bc, cand_bmax));
                                    unsigned int eq_w0 = 0u, eq_w1 = 0u;
                                    if (ties_b > 0) {
                                        bc[0] = w_off + 4 + w0;
                                        eq_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(bc, cand_bmax));
                                        bc[0] = w_off + 4 + w0 + 1;
                                        eq_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(bc, cand_bmax));
                                    }
                                    unsigned int m0 = 0u, m1 = 0u;
                                    SELECT_TIES_MASK64(gt_w0, gt_w1, eq_w0, eq_w1, ties_b, m0, m1);
                                    if ((m0 | m1) == 0u) continue;
                                    const int v_base = t_base + (hf << 6);
                                    int5 vc = {v_base, t, 0, 0, 0};
                                    float64 bv = v_f32_ld_tnsr_b(vc, cand_bmax, SW_L0CS);
                                    int64   bi = lane_id + (b_seg + v_base);
                                    const int cnt = g2m_popcnt32(m0) + g2m_popcnt32(m1);
                                    COMPACT64_PAIR(m0, m1, bv, bi, 1);
                                    APPEND_COMPACTED_MKBUF(bv, bi, cnt, cand_topk_blocks, out_b, ob_v, ob_i, 32);
                                }
                            }
                        }
                    }

                    if ((out_b & 63) != 0) {
                        const int ov_idx = out_b >> 6;
                        mk_buf[ov_idx]      = *((const int64*)&ob_v);
                        mk_buf[32 + ov_idx] = ob_i;
                    }
                    const int n_out_bv = (out_b + 63) >> 6;
                    for (int ov_idx = 0; ov_idx < n_out_bv; ++ov_idx) {
                        int5 oc = {ov_idx << 6, t, 0, 0, 0};
                        v_f32_st_tnsr(oc, stream_cand_val, *((const float64*)&mk_buf[ov_idx]));
                        v_i32_st_tnsr(oc, cand_blocks, mk_buf[32 + ov_idx]);
                    }
                    mc[0] = 0;
                    v_i32_st_tnsr_partial(mc, cand_cnt, (int64)out_b, 0, 0);
                }

                // 2. Streaming Top-512 Emission
                if (seg_idx == 0 && smode != 0) {
                    int out_k = 0;
                    float64 ov_f = (float64)(-1.0e30f);
                    int64 ov_i = (int64)(-1);
                    float64 min_r = (float64)(1.0e30f);
#pragma loop_unroll(1)
                    for (int p = 0; p < 24 && out_k < topk; ++p) {
                        int5 tc = {0, p, t, 0, 0};
                        const int cnt_p = s_i32_ld_g((__global__ int*)gen_addr(tc, tmp_cnt));
                        if (cnt_p <= 0) continue;
                        int c = 0;
                        while (c < cnt_p && out_k < topk) {
                            const int slot = out_k & 63;
                            const int rem_p = cnt_p - c;
                            const int rem_k2 = topk - out_k;
                            int take = (rem_p < rem_k2) ? rem_p : rem_k2;
                            const int rem_s = 64 - slot;
                            if (take > rem_s) take = rem_s;
                            int5 vc = {c - slot, p, t, 0, 0};
                            const float64 vf = v_f32_ld_tnsr_b(vc, tmp_val, SW_L0CS);
                            const int64 vi = v_i32_ld_tnsr_b(vc, tmp_idx, SW_L0CS);
                            if (slot == 0 && take == 64) {
                                int5 oc = {out_k, t, 0, 0, 0};
                                v_f32_st_tnsr(oc, stream_topk_val, vf);
                                v_i32_st_tnsr(oc, c_idxs, vi);
                                min_r = v_f32_min_b(min_r, vf);
                            } else {
                                const bool64 m = v_i32_cmp_geq_b(lane_id, slot) & v_i32_cmp_less_b(lane_id, slot + take);
                                ov_f = v_f32_mov_vb(vf, 0, ov_f, m, 0);
                                ov_i = v_i32_mov_vb(vi, 0, ov_i, m, 0);
                                if (slot + take == 64) {
                                    int5 oc = {out_k & ~63, t, 0, 0, 0};
                                    v_f32_st_tnsr(oc, stream_topk_val, ov_f);
                                    v_i32_st_tnsr(oc, c_idxs, ov_i);
                                    min_r = v_f32_min_b(min_r, ov_f);
                                    ov_f = (float64)(-1.0e30f);
                                    ov_i = (int64)(-1);
                                }
                            }
                            c += take;
                            out_k += take;
                        }
                    }
                    const int valid_k = out_k;
                    if ((out_k & 63) != 0) {
                        int5 oc = {out_k & ~63, t, 0, 0, 0};
                        v_f32_st_tnsr(oc, stream_topk_val, ov_f);
                        v_i32_st_tnsr(oc, c_idxs, ov_i);
                        out_k = (out_k + 63) & ~63;
                    }
                    for (; out_k < topk; out_k += 64) {
                        int5 oc = {out_k, t, 0, 0, 0};
                        v_f32_st_tnsr(oc, stream_topk_val, (float64)(-1.0e30f));
                        v_i32_st_tnsr(oc, c_idxs, (int64)(-1));
                    }
                    const float64 trun_v = (valid_k >= topk) ? g2m_min64(min_r) : (float64)(-1.0e30f);
                    int5 trc = {21, t, 0, 0, 0};
                    v_i32_st_tnsr_partial(trc, cand_cnt, as_int64(trun_v), 0, 0);
                } else {
                    int5 mc = {17, t, 0, 0, 0};
                    const int gt_k = s_i32_ld_g((__global__ int*)gen_addr(mc, cand_cnt));
                    if (gt_k == -2) continue;  // tot_s == 0 -> keep R & cand_cnt[21] untouched!

                    int ties_k = (gt_k < topk) ? (topk - gt_k) : 0;
                    int out_k = 0;
                    float64 ov_f = (float64)(-1.0e30f);
                    int64 ov_i = (int64)(-1);

                    // Post-9C L4-2: 64-lane SIMD Butterfly Left-Pack Streaming Top-512 Emit!
                    const int n_r_vec = (seg_idx > 0) ? ((topk + 63) >> 6) : 0;
#pragma loop_unroll(1)
                    for (int k = 0; k < n_r_vec && out_k < topk; ++k) {
                        const int k2 = k << 1;
                        int5 tc = {24 + k2, t, 0, 0, 0};
                        const unsigned int gt_lo = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(tc, cand_cnt));
                        tc[0] = 40 + k2;
                        const unsigned int gt_hi = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(tc, cand_cnt));
                        unsigned int eq_lo = 0u, eq_hi = 0u;
                        if (ties_k > 0) {
                            tc[0] = 25 + k2;
                            eq_lo = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(tc, cand_cnt));
                            tc[0] = 41 + k2;
                            eq_hi = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(tc, cand_cnt));
                        }
                        unsigned int m0 = 0u, m1 = 0u;
                        SELECT_TIES_MASK64(gt_lo, gt_hi, eq_lo, eq_hi, ties_k, m0, m1);
                        if ((m0 | m1) == 0u) continue;
                        int5 rc = {k << 6, t, 0, 0, 0};
                        float64 rv = v_f32_ld_tnsr_b(rc, stream_topk_val, SW_L0CS);
                        int64   ri = v_i32_ld_tnsr_b(rc, c_idxs, SW_L0CS);
                        const int cnt = g2m_popcnt32(m0) + g2m_popcnt32(m1);
                        COMPACT64_PAIR(m0, m1, rv, ri, 1);
                        APPEND_COMPACTED_MKBUF(rv, ri, cnt, topk, out_k, ov_f, ov_i, 8);
                    }

#pragma loop_unroll(1)
                    for (int p = 0; p < 24 && out_k < topk; ++p) {
                        int5 tc = {0, p, t, 0, 0};
                        const int cnt_p = s_i32_ld_g((__global__ int*)gen_addr(tc, tmp_cnt));
                        if (cnt_p <= 0) continue;
                        const int nv_p = (cnt_p + 63) >> 6;
                        for (int k = 0; k < nv_p && out_k < topk; ++k) {
                            const int k2 = k << 1;
                            tc[0] = 16 + k2;
                            const unsigned int gt_lo = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(tc, tmp_cnt));
                            tc[0] = 48 + k2;
                            const unsigned int gt_hi = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(tc, tmp_cnt));
                            unsigned int eq_lo = 0u, eq_hi = 0u;
                            if (ties_k > 0) {
                                tc[0] = 17 + k2;
                                eq_lo = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(tc, tmp_cnt));
                                tc[0] = 49 + k2;
                                eq_hi = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(tc, tmp_cnt));
                            }
                            unsigned int m0 = 0u, m1 = 0u;
                            SELECT_TIES_MASK64(gt_lo, gt_hi, eq_lo, eq_hi, ties_k, m0, m1);
                            if ((m0 | m1) == 0u) continue;
                            int5 vc = {k << 6, p, t, 0, 0};
                            float64 sv = v_f32_ld_tnsr_b(vc, tmp_val, SW_L0CS);
                            int64   si = v_i32_ld_tnsr_b(vc, tmp_idx, SW_L0CS);
                            const int cnt = g2m_popcnt32(m0) + g2m_popcnt32(m1);
                            COMPACT64_PAIR(m0, m1, sv, si, 1);
                            APPEND_COMPACTED_MKBUF(sv, si, cnt, topk, out_k, ov_f, ov_i, 8);
                        }
                    }

                    if ((out_k & 63) != 0) {
                        const int ov_idx = out_k >> 6;
                        mk_buf[ov_idx]     = *((const int64*)&ov_f);
                        mk_buf[8 + ov_idx] = ov_i;
                        out_k = (out_k + 63) & ~63;
                    }
                    const int n_written = out_k >> 6;
                    for (int ov_idx = 0; ov_idx < n_written; ++ov_idx) {
                        int5 oc = {ov_idx << 6, t, 0, 0, 0};
                        v_f32_st_tnsr(oc, stream_topk_val, *((const float64*)&mk_buf[ov_idx]));
                        v_i32_st_tnsr(oc, c_idxs, mk_buf[8 + ov_idx]);
                    }
                    for (; out_k < topk; out_k += 64) {
                        int5 oc = {out_k, t, 0, 0, 0};
                        v_f32_st_tnsr(oc, stream_topk_val, (float64)(-1.0e30f));
                        v_i32_st_tnsr(oc, c_idxs, (int64)(-1));
                    }
                }
            }
            continue;
        }

        if (phase == 0) {
            if (clen_act <= topk) continue;

            // 1. Optional L20 candidate block threshold search
            int64 lo_b = (int64)INT_MIN_KEY;
            int64 gt_b = (int64)0;
            int b_use_bm = 0;
            if (cm == 1) {
                const int clen_blk = (gt_act && ratio == 1) ? clen_act : clen;
                const int num_blocks = (clen_blk + 7) >> 3;
                if (num_blocks > cand_topk_blocks) {
                    const int last_blk = (clen_blk - 1) >> 3;
                    const int need = cand_topk_blocks - 1;
                    const int nb_vec = (num_blocks + 63) >> 6;
                    const int nt16 = (nb_vec + 1) >> 1;
                    const int b_use_vlm = (nt16 <= MAX_MERGE_VECS + 5);  // 257 tiles = 32,896 blocks -> zero spill @ 256K!
                    int b_vlm_cached = 0;
                    ushort128 b_ex0 = (ushort128)0, b_ex1 = (ushort128)0, b_ex2 = (ushort128)0;
                    ushort128 b_ex3 = (ushort128)0, b_ex4 = (ushort128)0;

                    ushort128 thr16_b = (ushort128)0;
                    if (b_use_vlm) {
                        const int n_vlm = (nt16 < MAX_MERGE_VECS) ? nt16 : MAX_MERGE_VECS;
                        for (int ti = 0; ti < nt16; ++ti) {
                            const int v0 = ti << 1;
                            uint64 k0 = (uint64)0u, k1 = (uint64)0u;
                            for (int hf = 0; hf < 2; ++hf) {
                                const int v = v0 + hf;
                                if (v >= nb_vec) break;
                                const int b_base = v << 6;
                                int5 bc = {b_base, t, 0, 0, 0};
                                const float64 bv = v_f32_ld_tnsr_b(bc, cand_bmax, SW_L0CS);
                                const int64 b_idx = lane_id + b_base;
                                const bool64 valid = v_i32_cmp_less_b(b_idx, num_blocks) & v_i32_cmp_neq_b(b_idx, last_blk);
                                const uint64 ku = v_u32_mov_vb(g2m_f32_to_ord_u16(bv), 0, (uint64)0u, valid, 0);
                                if (hf == 0) k0 = ku;
                                else         k1 = ku;
                            }
                            const ushort128 kv16 = convert_uint128_to_ushort128((uint128){k0, k1}, SW_LINEAR);
                            if (ti < MAX_MERGE_VECS) {
                                mk_buf[ti] = *((const int64*)&kv16);
                            } else {
                                const int e = ti - MAX_MERGE_VECS;
                                if (e == 0) b_ex0 = kv16;
                                else if (e == 1) b_ex1 = kv16;
                                else if (e == 2) b_ex2 = kv16;
                                else if (e == 3) b_ex3 = kv16;
                                else             b_ex4 = kv16;
                            }
                        }
#pragma loop_unroll(1)
                        for (int bit = 15; bit >= 0; --bit) {
                            const ushort128 trial = thr16_b | (ushort128)(1u << bit);
                            short128 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                            int ti = 0;
#pragma loop_unroll(1)
                            for (; ti + 4 <= n_vlm; ti += 4) {
                                const ushort128 u0 = *((const ushort128*)&mk_buf[ti + 0]);
                                const ushort128 u1 = *((const ushort128*)&mk_buf[ti + 1]);
                                const ushort128 u2 = *((const ushort128*)&mk_buf[ti + 2]);
                                const ushort128 u3 = *((const ushort128*)&mk_buf[ti + 3]);
                                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(u0, trial), 0);
                                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(u1, trial), 0);
                                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(u2, trial), 0);
                                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(u3, trial), 0);
                            }
                            short128 c = (c0 + c1) + (c2 + c3);
                            for (; ti < n_vlm; ++ti) {
                                const ushort128 u = *((const ushort128*)&mk_buf[ti]);
                                c = v_i16_add_vb(c, 1, 0, c, v_u16_cmp_geq_b(u, trial), 0);
                            }
                            if (nt16 > MAX_MERGE_VECS) {
                                c = v_i16_add_vb(c, 1, 0, c, v_u16_cmp_geq_b(b_ex0, trial), 0);
                                if (nt16 > MAX_MERGE_VECS + 1) c = v_i16_add_vb(c, 1, 0, c, v_u16_cmp_geq_b(b_ex1, trial), 0);
                                if (nt16 > MAX_MERGE_VECS + 2) c = v_i16_add_vb(c, 1, 0, c, v_u16_cmp_geq_b(b_ex2, trial), 0);
                                if (nt16 > MAX_MERGE_VECS + 3) c = v_i16_add_vb(c, 1, 0, c, v_u16_cmp_geq_b(b_ex3, trial), 0);
                                if (nt16 > MAX_MERGE_VECS + 4) c = v_i16_add_vb(c, 1, 0, c, v_u16_cmp_geq_b(b_ex4, trial), 0);
                            }
                            const uint64 cnt_u = as_uint64(g2m_sum128_i16(c));
                            const ushort128 cnt16 = convert_uint128_to_ushort128((uint128){cnt_u, cnt_u}, SW_LINEAR);
                            thr16_b = v_u16_sel_geq_u16_b(cnt16, (unsigned short)need, trial, thr16_b);
                        }
                    } else {
                        // >263K keys (e.g. 512K L20): 24-TPC Pigeonhole bounds [T_lb_b, T_ub_b] + 8-way (3 bits/pass) search + 50% VLM cache!
                        int5 bbc = {6, 0, t, 0, 0};
                        const int b_bounds_ok = s_i32_ld_g((__global__ int*)gen_addr(bbc, tmp_cnt));
                        unsigned int T_lb_b = 0u;
                        unsigned int T_ub_b = 65535u;
                        if (b_bounds_ok != 0) {
                            unsigned int min_86 = 65535u;
                            unsigned int max_86 = 0u;
                            unsigned int t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u, t4 = 0u, t5 = 0u, t6 = 0u, t7 = 0u;
#pragma loop_unroll(1)
                            for (int q = 0; q < 24; ++q) {
                                int5 qc = {13, q, t, 0, 0};
                                const unsigned int v86 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(qc, tmp_cnt));
                                qc[0] = 14;
                                const unsigned int v256 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(qc, tmp_cnt));
                                if (v86 < min_86) min_86 = v86;
                                if (v86 > max_86) max_86 = v86;
                                if (v256 > t7) {
                                    t7 = v256;
                                    if (t7 > t6) { unsigned int x = t6; t6 = t7; t7 = x; }
                                    if (t6 > t5) { unsigned int x = t5; t5 = t6; t6 = x; }
                                    if (t5 > t4) { unsigned int x = t4; t4 = t5; t5 = x; }
                                    if (t4 > t3) { unsigned int x = t3; t3 = t4; t4 = x; }
                                    if (t3 > t2) { unsigned int x = t2; t2 = t3; t3 = x; }
                                    if (t2 > t1) { unsigned int x = t1; t1 = t2; t2 = x; }
                                    if (t1 > t0) { unsigned int x = t0; t0 = t1; t1 = x; }
                                }
                            }
                            T_lb_b = (min_86 > t7) ? min_86 : t7;
                            T_ub_b = (max_86 >= T_lb_b) ? max_86 : T_lb_b;
                        }

                        const unsigned int init_span = (T_ub_b > T_lb_b) ? (T_ub_b - T_lb_b) : 0u;
                        int n_passes = 0;
                        if (init_span == 0u)          n_passes = 0;
                        else if (init_span <= 3u)     n_passes = 1;
                        else if (init_span <= 15u)    n_passes = 2;
                        else if (init_span <= 63u)    n_passes = 3;
                        else if (init_span <= 255u)   n_passes = 4;
                        else if (init_span <= 1023u)  n_passes = 5;
                        else if (init_span <= 4095u)  n_passes = 6;
                        else if (init_span <= 16383u) n_passes = 7;
                        else                          n_passes = 8;

                        // 4-way (3-probe, 2 bits/pass) search: only 9 live vectors -> 0 VLM spills!
                        int64 lo_v = (int64)((int)T_lb_b);
                        int64 hi_v = (int64)((int)T_ub_b);
#pragma loop_unroll(1)
                        for (int pass = 0; pass < n_passes; ++pass) {
                            const int64 step = (hi_v - lo_v + (int64)3) >> 2;
                            const int64 p0 = v_i32_min_b(hi_v, lo_v + step);
                            const int64 p1 = v_i32_min_b(hi_v, lo_v + (step << 1));
                            const int64 p2 = v_i32_min_b(hi_v, p1 + step);

                            const ushort128 tr0 = convert_uint128_to_ushort128((uint128){as_uint64(p0), as_uint64(p0)}, SW_LINEAR);
                            const ushort128 tr1 = convert_uint128_to_ushort128((uint128){as_uint64(p1), as_uint64(p1)}, SW_LINEAR);
                            const ushort128 tr2 = convert_uint128_to_ushort128((uint128){as_uint64(p2), as_uint64(p2)}, SW_LINEAR);

                            short128 c0 = 0, c1 = 0, c2 = 0;
#pragma loop_unroll(1)
                            for (int ti = 0; ti < nt16; ++ti) {
                                ushort128 kv16;
                                if (b_vlm_cached && ti < MAX_MERGE_VECS) {
                                    kv16 = *((const ushort128*)&mk_buf[ti]);
                                } else {
                                    const int v0 = ti << 1;
                                    uint64 k0 = (uint64)0u, k1 = (uint64)0u;
                                    {
                                        const int b_base = v0 << 6;
                                        int5 bc = {b_base, t, 0, 0, 0};
                                        const float64 bv = v_f32_ld_tnsr_b(bc, cand_bmax, SW_L0CS);
                                        const int64 b_idx = lane_id + b_base;
                                        const bool64 valid = v_i32_cmp_less_b(b_idx, num_blocks) & v_i32_cmp_neq_b(b_idx, last_blk);
                                        k0 = v_u32_mov_vb(g2m_f32_to_ord_u16(bv), 0, (uint64)0u, valid, 0);
                                    }
                                    if (v0 + 1 < nb_vec) {
                                        const int b_base = (v0 + 1) << 6;
                                        int5 bc = {b_base, t, 0, 0, 0};
                                        const float64 bv = v_f32_ld_tnsr_b(bc, cand_bmax, SW_L0CS);
                                        const int64 b_idx = lane_id + b_base;
                                        const bool64 valid = v_i32_cmp_less_b(b_idx, num_blocks) & v_i32_cmp_neq_b(b_idx, last_blk);
                                        k1 = v_u32_mov_vb(g2m_f32_to_ord_u16(bv), 0, (uint64)0u, valid, 0);
                                    }
                                    kv16 = convert_uint128_to_ushort128((uint128){k0, k1}, SW_LINEAR);
                                    if (ti < MAX_MERGE_VECS) mk_buf[ti] = *((const int64*)&kv16);
                                }
                                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(kv16, tr0), 0);
                                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(kv16, tr1), 0);
                                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(kv16, tr2), 0);
                            }
                            b_vlm_cached = 1;

                            const int64 n0 = g2m_sum128_i16(c0);
                            const int64 n1 = g2m_sum128_i16(c1);
                            const int64 n2 = g2m_sum128_i16(c2);

                            int64 nlo = lo_v;
                            int64 nhi = hi_v;
                            nlo = v_i32_sel_geq_i32_b(n0, need, v_i32_max_b(nlo, p0), nlo);
                            nhi = v_i32_sel_geq_i32_b(n0, need, nhi, v_i32_min_b(nhi, p0 - 1));
                            nlo = v_i32_sel_geq_i32_b(n1, need, v_i32_max_b(nlo, p1), nlo);
                            nhi = v_i32_sel_geq_i32_b(n1, need, nhi, v_i32_min_b(nhi, p1 - 1));
                            nlo = v_i32_sel_geq_i32_b(n2, need, v_i32_max_b(nlo, p2), nlo);
                            nhi = v_i32_sel_geq_i32_b(n2, need, nhi, v_i32_min_b(nhi, p2 - 1));
                            lo_v = nlo;
                            hi_v = nhi;
                        }
                        const uint64 lo_u = as_uint64(lo_v);
                        thr16_b = convert_uint128_to_ushort128((uint128){lo_u, lo_u}, SW_LINEAR);
                    }

                    // Pack interleaved [gt0..3, eq0..3] at cand_bmax[ti*8..ti*8+7] + 1-bit-per-tile summary at cand_bmax[nt16*8..]!
                    const int use_tnz = (nt16 <= 1024);
                    b_use_bm = use_tnz ? 2 : 1;
                    int64 gt_acc = (int64)0;
                    int64 tnz_vec = (int64)0;
                    int64 tnz_w = (int64)0;
                    const int lb_ti = last_blk >> 7;
                    const int lb_w = (last_blk >> 5) & 3;
                    const unsigned int lb_bit = 1u << (last_blk & 31);
#pragma loop_unroll(1)
                    for (int ti = 0; ti < nt16; ++ti) {
                        ushort128 kv16;
                        if (b_use_vlm) {
                            if (ti < MAX_MERGE_VECS) {
                                kv16 = *((const ushort128*)&mk_buf[ti]);
                            } else {
                                const int e = ti - MAX_MERGE_VECS;
                                kv16 = (e == 0) ? b_ex0 : ((e == 1) ? b_ex1 : ((e == 2) ? b_ex2 : ((e == 3) ? b_ex3 : b_ex4)));
                            }
                        } else if (b_vlm_cached && ti < MAX_MERGE_VECS) {
                            kv16 = *((const ushort128*)&mk_buf[ti]);
                        } else {
                            const int v0 = ti << 1;
                            uint64 k0 = (uint64)0u, k1 = (uint64)0u;
                            {
                                const int b_base = v0 << 6;
                                int5 bc = {b_base, t, 0, 0, 0};
                                const float64 bv = v_f32_ld_tnsr_b(bc, cand_bmax, SW_L0CS);
                                const int64 b_idx = lane_id + b_base;
                                const bool64 valid = v_i32_cmp_less_b(b_idx, num_blocks) & v_i32_cmp_neq_b(b_idx, last_blk);
                                k0 = v_u32_mov_vb(g2m_f32_to_ord_u16(bv), 0, (uint64)0u, valid, 0);
                            }
                            if (v0 + 1 < nb_vec) {
                                const int b_base = (v0 + 1) << 6;
                                int5 bc = {b_base, t, 0, 0, 0};
                                const float64 bv = v_f32_ld_tnsr_b(bc, cand_bmax, SW_L0CS);
                                const int64 b_idx = lane_id + b_base;
                                const bool64 valid = v_i32_cmp_less_b(b_idx, num_blocks) & v_i32_cmp_neq_b(b_idx, last_blk);
                                k1 = v_u32_mov_vb(g2m_f32_to_ord_u16(bv), 0, (uint64)0u, valid, 0);
                            }
                            kv16 = convert_uint128_to_ushort128((uint128){k0, k1}, SW_LINEAR);
                        }
                        const bool128 gp = v_u16_cmp_grt_b(kv16, thr16_b);
                        const bool128 ep = v_u16_cmp_eq_b(kv16, thr16_b);
                        const short128 gc = v_i16_mov_vb((short128)1, 0, (short128)0, gp, 0);
                        gt_acc = gt_acc + g2m_sum128_i16(gc);

                        if (use_tnz) {
                            const int t32 = ti & 31;
                            const int bit_s = (int)(1u << t32);
                            const int64 any_c = g2m_sum128_i16(v_i16_mov_vb((short128)1, 0, (short128)0, gp | ep, 0));
                            const int64 bit_v = (ti == lb_ti) ? (int64)bit_s
                                                              : v_i32_sel_grt_i32_b(any_c, 0, (int64)bit_s, (int64)0);
                            tnz_w = tnz_w | bit_v;
                            if (t32 == 31 || ti + 1 == nt16) {
                                tnz_vec = v_i32_sel_eq_i32_b(lane_id, ti >> 5, tnz_w, tnz_vec);
                                tnz_w = (int64)0;
                            }
                        }

                        uint64 gw_u = g2m_pack128_u32(gp, lanes_u);
                        const uint64 ew_u = g2m_pack128_u32(ep, lanes_u);
                        if (ti == lb_ti) {
                            const int64 gw_i = *((const int64*)&gw_u);
                            const int64 gw_p = v_i32_sel_eq_i32_b(lane_id, lb_w, gw_i | (int64)((int)lb_bit), gw_i);
                            gw_u = as_uint64(gw_p);
                        }
                        int5 bc = {ti << 3, t, 0, 0, 0};
                        v_f32_st_tnsr_partial(bc, cand_bmax, as_float64(gw_u), 3, 0);
                        bc[0] = (ti << 3) + 4;
                        v_f32_st_tnsr_partial(bc, cand_bmax, as_float64(ew_u), 3, 0);
                    }
                    if (use_tnz) {
                        int5 tc = {nt16 << 3, t, 0, 0, 0};
                        v_f32_st_tnsr_partial(tc, cand_bmax, as_float64(tnz_vec), 31, 0);
                    }
                    const uint128 thr32_b = convert_ushort128_to_uint128(thr16_b, SW_LINEAR);
                    lo_b = *((const int64*)&thr32_b.v1);
                    gt_b = gt_acc;
                }
            }

            // Check Regime 1 (mode == 2): SKIP Top-512 merge 100%!
            int5 mdc = {5, 0, t, 0, 0};
            const int mode = s_i32_ld_g((__global__ int*)gen_addr(mdc, tmp_cnt));
            if (mode == 2) {
                int64 cvec = (int64)0;
                cvec = v_i32_sel_eq_i32_b(lane_id, 2, lo_b, cvec);
                cvec = v_i32_sel_eq_i32_b(lane_id, 3, gt_b, cvec);
                cvec = v_i32_sel_eq_i32_b(lane_id, 4, (int64)b_use_bm, cvec);
                int5 oc = {16, t, 0, 0, 0};
                v_i32_st_tnsr_partial(oc, cand_cnt, cvec, 4, 0);
                continue;
            }

            // 2. Regime 2: Load 24 slices' Pigeonhole-filtered survivors (~24 vecs instead of 192!) into mk_buf!
            int tot_vec = 0;
            int tot_cand = 0;
            int64 kmin = (int64)POS_INF_KEY;
            int64 kmax = (int64)NEG_INF_KEY;

            for (int p = 0; p < 24; ++p) {
                int5 mc = {0, p, t, 0, 0};
                const int cnt_p = s_i32_ld_g((__global__ int*)gen_addr(mc, tmp_cnt));
                cnt_slm[p] = cnt_p;
                if (cnt_p <= 0) continue;
                tot_cand += cnt_p;
                const int nv_p = (cnt_p + 63) >> 6;
                for (int v = 0; v < nv_p; ++v) {
                    const int c_base = v << 6;
                    int5 vc = {c_base, p, t, 0, 0};
                    const float64 sv = v_f32_ld_tnsr_b(vc, tmp_val, SW_L0CS);
                    const int64 c_idx = lane_id + c_base;
                    const int64 kv_raw = g2m_f32_to_ord_i32(sv);
                    const int64 kv_lo = v_i32_sel_less_i32_b(c_idx, cnt_p, kv_raw, (int64)POS_INF_KEY);
                    const int64 kv_hi = v_i32_sel_less_i32_b(c_idx, cnt_p, kv_raw, (int64)NEG_INF_KEY);
                    kmin = v_i32_min_b(kmin, kv_lo);
                    kmax = v_i32_max_b(kmax, kv_hi);
                    mk_buf[tot_vec++] = kv_hi;
                }
            }

            int64 lo_k = (int64)INT_MIN_KEY;
            int64 gt_k = (int64)tot_cand;
            if (tot_cand > topk) {
                lo_k = g2m_min64_i32(kmin);
                int64 hi_k = g2m_max64_i32(kmax);
#pragma loop_unroll(1)
                for (int it = 0; it < 32; ++it) {
                    const int64 mid_k = (lo_k >> 1) + (hi_k >> 1) + ((lo_k | hi_k) & (int64)1);
                    int64 c0 = (int64)0, c1 = (int64)0;
                    int i = 0;
#pragma loop_unroll(1)
                    for (; i + 2 <= tot_vec; i += 2) {
                        c0 = c0 + v_i32_sel_geq_i32_b(mk_buf[i + 0], mid_k, 1, 0);
                        c1 = c1 + v_i32_sel_geq_i32_b(mk_buf[i + 1], mid_k, 1, 0);
                    }
                    for (; i < tot_vec; ++i) {
                        c0 = c0 + v_i32_sel_geq_i32_b(mk_buf[i], mid_k, 1, 0);
                    }
                    const int64 cnt_v = g2m_sum64_i32(c0 + c1);
                    lo_k = v_i32_sel_geq_i32_b(cnt_v, topk, mid_k, lo_k);
                    hi_k = v_i32_sel_geq_i32_b(cnt_v, topk, hi_k, mid_k - 1);
                }
            }

            int64 gt0 = (int64)0;
            int v_off = 0;
            for (int p = 0; p < 24; ++p) {
                const int cnt_p = cnt_slm[p];
                if (cnt_p <= 0) continue;
                const int nv_p = (cnt_p + 63) >> 6;
                int5 tc = {0, p, t, 0, 0};
                int64 mvec = v_i32_ld_tnsr_b(tc, tmp_cnt);
#pragma loop_unroll(1)
                for (int k = 0; k < nv_p; ++k) {
                    const int64 ki = mk_buf[v_off + k];
                    const int64 c_idx = lane_id + (k << 6);
                    int64 g_bit, e_bit;
                    if (tot_cand > topk) {
                        gt0 = gt0 + v_i32_sel_less_i32_b(c_idx, cnt_p, v_i32_sel_grt_i32_b(ki, lo_k, 1, 0), 0);
                        g_bit = v_i32_sel_less_i32_b(c_idx, cnt_p, v_i32_sel_grt_i32_b(ki, lo_k, bit32, 0), 0);
                        e_bit = v_i32_sel_less_i32_b(c_idx, cnt_p, v_i32_sel_eq_i32_b(ki, lo_k, bit32, 0), 0);
                    } else {
                        g_bit = v_i32_sel_less_i32_b(c_idx, cnt_p, bit32, 0);
                        e_bit = (int64)0;
                    }
                    const int64 g_m = g2m_or32_pair_i32(g_bit);
                    const int64 e_m = g2m_or32_pair_i32(e_bit);
                    mvec = v_i32_sel_eq_i32_b(l32, 16 + (k << 1), g_m, mvec);
                    mvec = v_i32_sel_eq_i32_b(l32, 16 + (k << 1) + 1, e_m, mvec);
                }
                v_i32_st_tnsr(tc, tmp_cnt, mvec);
                v_off += nv_p;
            }
            if (tot_cand > topk) {
                gt_k = g2m_sum64_i32(gt0);
            }

            int64 cvec = lo_k;
            cvec = v_i32_sel_eq_i32_b(lane_id, 1, gt_k, cvec);
            cvec = v_i32_sel_eq_i32_b(lane_id, 2, lo_b, cvec);
            cvec = v_i32_sel_eq_i32_b(lane_id, 3, gt_b, cvec);
            cvec = v_i32_sel_eq_i32_b(lane_id, 4, (int64)b_use_bm, cvec);
            int5 oc = {16, t, 0, 0, 0};
            v_i32_st_tnsr_partial(oc, cand_cnt, cvec, 4, 0);
        } else {
            // phase == 1: collect sorted cand_blocks (L20) and exact ascending top-512 c_idxs!
            if (clen_act <= topk) {
                const int n_out_v = (topk + 63) >> 6;
                if (gt_act) {
                    const int gt_base = (ratio == 2) ? (gt_p0_t >> 1) : gt_p0_t;
                    const int gt_n = (ratio == 2) ? gt_nr2_t : gt_N_t;
                    int spec_p[16];
                    int n_sp = 0;
                    for (int b = 0; b < gt_n && n_sp < 16; ++b) {
                        if ((gt_vis >> b) & 1) spec_p[n_sp++] = gt_base + b;
                    }
                    const int act_tot = gt_base + n_sp;
                    for (int v = 0; v < n_out_v; ++v) {
                        const int k_base = v << 6;
                        const int64 idx_v = lane_id + k_base;
                        int64 phys_v = idx_v;
                        if (k_base + 64 > gt_base && k_base < act_tot) {
                            for (int s = 0; s < n_sp; ++s) {
                                phys_v = v_i32_sel_eq_i32_b(idx_v, gt_base + s, spec_p[s], phys_v);
                            }
                        }
                        const int64 val_v = v_i32_sel_less_i32_b(idx_v, act_tot, phys_v, (int64)(-1));
                        int5 oc = {k_base, t, 0, 0, 0};
                        v_i32_st_tnsr(oc, c_idxs, val_v);
                    }
                    continue;
                }
                const int skip_gap = (skip_hi > skip_lo) ? (skip_hi - skip_lo) : 0;
                for (int v = 0; v < n_out_v; ++v) {
                    const int k_base = v << 6;
                    const int64 idx_v = lane_id + k_base;
                    const int64 phys_v = (skip_gap > 0)
                        ? v_i32_sel_geq_i32_b(idx_v, skip_lo, idx_v + skip_gap, idx_v)
                        : idx_v;
                    const int64 val_v = v_i32_sel_less_i32_b(idx_v, clen_act, phys_v, (int64)(-1));
                    int5 oc = {k_base, t, 0, 0, 0};
                    v_i32_st_tnsr(oc, c_idxs, val_v);
                }
                continue;
            }

            // 1. Optional L20 candidate blocks collection (ZERO cand_bmax float loads!)
            if (cm == 1) {
                const int clen_blk = (gt_act && ratio == 1) ? clen_act : clen;
                const int num_blocks = (clen_blk + 7) >> 3;
                if (num_blocks > cand_topk_blocks) {
                    int5 mc = {18, t, 0, 0, 0};
                    const int lo_b = s_i32_ld_g((__global__ int*)gen_addr(mc, cand_cnt));
                    mc[0] = 19;
                    const int gt_b = s_i32_ld_g((__global__ int*)gen_addr(mc, cand_cnt));
                    mc[0] = 20;
                    const int b_use_bm = s_i32_ld_g((__global__ int*)gen_addr(mc, cand_cnt));
                    const int last_blk = (clen_blk - 1) >> 3;
                    const int nb_vec = (num_blocks + 63) >> 6;
                    const int need = cand_topk_blocks - 1;
                    int ties_b = (gt_b < need) ? (need - gt_b) : 0;

                    int out_b = 0;
                    int64 ob = (int64)(-1);
                    if (b_use_bm == 2) {
                        // 2-level tile-nonzero summary scan (<= 17 scalar loads @ 512K L20 instead of 2,052..4,104!)
                        const int nt16 = (nb_vec + 1) >> 1;
                        const int n_tnz = (nt16 + 31) >> 5;
                        const int tnz_base = nt16 << 3;
#pragma loop_unroll(1)
                        for (int m = 0; m < n_tnz && out_b < cand_topk_blocks; ++m) {
                            int5 nc = {tnz_base + m, t, 0, 0, 0};
                            unsigned int tmask = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(nc, cand_bmax));
                            while (tmask != 0u && out_b < cand_topk_blocks) {
                                const int tb = s_u32_find_first(tmask, SW_FIND_ONE | SW_LSB);
                                tmask &= (tmask - 1u);
                                const int ti = (m << 5) + tb;
                                const int t_base = ti << 7;
                                const int w_off = ti << 3;
                                for (int w = 0; w < 4 && out_b < cand_topk_blocks; ++w) {
                                    int5 bc = {w_off + w, t, 0, 0, 0};
                                    const unsigned int gt_w = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(bc, cand_bmax));
                                    unsigned int eq_w = 0u;
                                    if (ties_b > 0) {
                                        bc[0] = w_off + 4 + w;
                                        eq_w = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(bc, cand_bmax));
                                    }
                                    unsigned int active = gt_w | eq_w;
                                    if (active == 0u) continue;
                                    const int b_base = t_base + (w << 5);
                                    while (active != 0u && out_b < cand_topk_blocks) {
                                        const int bit = s_u32_find_first(active, SW_FIND_ONE | SW_LSB);
                                        const unsigned int bm = 1u << bit;
                                        active ^= bm;
                                        if ((gt_w & bm) == 0u) {
                                            if (ties_b <= 0) { active &= gt_w; continue; }
                                            --ties_b;
                                            if (ties_b == 0) active &= gt_w;
                                        }
                                        const int b = b_base + bit;
                                        const int slot = out_b & 63;
                                        ob = v_i32_sel_eq_i32_b(lane_id, slot, b, ob);
                                        ++out_b;
                                        if ((out_b & 63) == 0) {
                                            int5 oc = {out_b - 64, t, 0, 0, 0};
                                            v_i32_st_tnsr(oc, cand_blocks, ob);
                                            ob = (int64)(-1);
                                        }
                                    }
                                }
                            }
                        }
                    } else if (b_use_bm != 0) {
                        const int nt16 = (nb_vec + 1) >> 1;
#pragma loop_unroll(1)
                        for (int ti = 0; ti < nt16 && out_b < cand_topk_blocks; ++ti) {
                            const int t_base = ti << 7;
                            const int w_off = ti << 3;
                            for (int w = 0; w < 4 && out_b < cand_topk_blocks; ++w) {
                                int5 bc = {w_off + w, t, 0, 0, 0};
                                const unsigned int gt_w = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(bc, cand_bmax));
                                unsigned int eq_w = 0u;
                                if (ties_b > 0) {
                                    bc[0] = w_off + 4 + w;
                                    eq_w = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(bc, cand_bmax));
                                }
                                unsigned int active = gt_w | eq_w;
                                if (active == 0u) continue;
                                const int b_base = t_base + (w << 5);
                                while (active != 0u && out_b < cand_topk_blocks) {
                                    const int bit = s_u32_find_first(active, SW_FIND_ONE | SW_LSB);
                                    const unsigned int bm = 1u << bit;
                                    active ^= bm;
                                    if ((gt_w & bm) == 0u) {
                                        if (ties_b <= 0) { active &= gt_w; continue; }
                                        --ties_b;
                                        if (ties_b == 0) active &= gt_w;
                                    }
                                    const int b = b_base + bit;
                                    const int slot = out_b & 63;
                                    ob = v_i32_sel_eq_i32_b(lane_id, slot, b, ob);
                                    ++out_b;
                                    if ((out_b & 63) == 0) {
                                        int5 oc = {out_b - 64, t, 0, 0, 0};
                                        v_i32_st_tnsr(oc, cand_blocks, ob);
                                        ob = (int64)(-1);
                                    }
                                }
                            }
                        }
                    } else {
                        for (int b = 0; b < num_blocks && out_b < cand_topk_blocks; ++b) {
                            int take = 0;
                            if (b == last_blk) {
                                take = 1;
                            } else {
                                int5 bc = {b, t, 0, 0, 0};
                                const float bv = s_f32_ld_g((__global__ float*)gen_addr(bc, cand_bmax));
                                const int kb = g2m_s_f32_to_ord_i32(bv);
                                if (kb > lo_b) {
                                    take = 1;
                                } else if (kb == lo_b && ties_b > 0) {
                                    --ties_b;
                                    take = 1;
                                }
                            }
                            if (take) {
                                const int slot = out_b & 63;
                                ob = v_i32_sel_eq_i32_b(lane_id, slot, b, ob);
                                ++out_b;
                                if ((out_b & 63) == 0) {
                                    int5 oc = {out_b - 64, t, 0, 0, 0};
                                    v_i32_st_tnsr(oc, cand_blocks, ob);
                                    ob = (int64)(-1);
                                }
                            }
                        }
                    }
                    if ((out_b & 63) != 0) {
                        int5 oc = {out_b & ~63, t, 0, 0, 0};
                        v_i32_st_tnsr(oc, cand_blocks, ob);
                    }
                    mc[0] = 0;
                    v_i32_st_tnsr_partial(mc, cand_cnt, (int64)out_b, 0, 0);
                } else if (gt_act && ratio == 1 && ((clen + 7) >> 3) > cand_topk_blocks) {
                    // Straddling 16384 (clen_act <= 16384 < clen): emit exact identity logical blocks [0..num_blocks-1]
                    // so L24..36 folds all ancestors into <= 16384 SRAM without truncation!
                    for (int b = 0; b < num_blocks; b += 64) {
                        int5 oc = {b, t, 0, 0, 0};
                        v_i32_st_tnsr(oc, cand_blocks, lane_id + b);
                    }
                    int5 mc = {0, t, 0, 0, 0};
                    v_i32_st_tnsr_partial(mc, cand_cnt, (int64)num_blocks, 0, 0);
                }
            }

            // 2. Collect exact ascending top-512 c_idxs!
            int5 mdc = {5, 0, t, 0, 0};
            const int mode = s_i32_ld_g((__global__ int*)gen_addr(mdc, tmp_cnt));
            int out_k = 0;
            int64 ov = (int64)(-1);

            if (mode == 2) {
                // Regime 1 Vector Splice: concatenate 24 short winner arrays via 64-lane vector ld_tnsr (18x fewer HBM loads!)
#pragma loop_unroll(1)
                for (int p = 0; p < 24 && out_k < topk; ++p) {
                    int5 tc = {0, p, t, 0, 0};
                    const int cnt_p = s_i32_ld_g((__global__ int*)gen_addr(tc, tmp_cnt));
                    if (cnt_p <= 0) continue;
                    int c = 0;
                    while (c < cnt_p && out_k < topk) {
                        const int slot = out_k & 63;
                        const int rem_p = cnt_p - c;
                        const int rem_k = topk - out_k;
                        int take = (rem_p < rem_k) ? rem_p : rem_k;
                        const int rem_s = 64 - slot;
                        if (take > rem_s) take = rem_s;
                        int5 vc = {c - slot, p, t, 0, 0};
                        const int64 v = v_i32_ld_tnsr_b(vc, tmp_idx, SW_L0CS);
                        if (slot == 0 && take == 64) {
                            int5 oc = {out_k, t, 0, 0, 0};
                            v_i32_st_tnsr(oc, c_idxs, v);
                        } else {
                            const bool64 m = v_i32_cmp_geq_b(lane_id, slot) & v_i32_cmp_less_b(lane_id, slot + take);
                            ov = v_i32_mov_vb(v, 0, ov, m, 0);
                            if (slot + take == 64) {
                                int5 oc = {out_k & ~63, t, 0, 0, 0};
                                v_i32_st_tnsr(oc, c_idxs, ov);
                                ov = (int64)(-1);
                            }
                        }
                        c += take;
                        out_k += take;
                    }
                }
            } else {
                // Post-9C L4-2: Regime 2 64-lane SIMD Butterfly Left-Pack exact ascending top-512 collect!
                const uint64 l16_u = (lanes_u + (unsigned int)z_slm[0]) & 15u;
                const int64 l16_i = (int64)l16_u;
                const int64 l8_i = l16_i & 7;
                int5 mc = {17, t, 0, 0, 0};
                const int gt_k = s_i32_ld_g((__global__ int*)gen_addr(mc, cand_cnt));
                int ties_k = (gt_k < topk) ? (topk - gt_k) : 0;

#pragma loop_unroll(1)
                for (int p = 0; p < 24 && out_k < topk; ++p) {
                    int5 tc = {0, p, t, 0, 0};
                    const int cnt_p = s_i32_ld_g((__global__ int*)gen_addr(tc, tmp_cnt));
                    if (cnt_p <= 0) continue;
                    const int nv_p = (cnt_p + 63) >> 6;
                    for (int k = 0; k < nv_p && out_k < topk; ++k) {
                        const int k2 = k << 1;
                        tc[0] = 16 + k2;
                        const unsigned int gt_lo = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(tc, tmp_cnt));
                        tc[0] = 48 + k2;
                        const unsigned int gt_hi = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(tc, tmp_cnt));
                        unsigned int eq_lo = 0u, eq_hi = 0u;
                        if (ties_k > 0) {
                            tc[0] = 17 + k2;
                            eq_lo = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(tc, tmp_cnt));
                            tc[0] = 49 + k2;
                            eq_hi = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(tc, tmp_cnt));
                        }
                        unsigned int m0 = 0u, m1 = 0u;
                        SELECT_TIES_MASK64(gt_lo, gt_hi, eq_lo, eq_hi, ties_k, m0, m1);
                        if ((m0 | m1) == 0u) continue;
                        int5 vc = {k << 6, p, t, 0, 0};
                        int64 vi = v_i32_ld_tnsr_b(vc, tmp_idx, SW_L0CS);
                        float64 dummy_v = (float64)0.0f;
                        int cnt = g2m_popcnt32(m0) + g2m_popcnt32(m1);
                        const int rem_lim = topk - out_k;
                        if (cnt > rem_lim) cnt = rem_lim;
                        COMPACT64_PAIR(m0, m1, dummy_v, vi, 0);
                        const int sl = out_k & 63;
                        if (sl == 0) {
                            if (cnt == 64) {
                                int5 oc = {out_k, t, 0, 0, 0};
                                v_i32_st_tnsr(oc, c_idxs, vi);
                            } else {
                                const bool64 m_ = v_i32_cmp_less_b(lane_id, cnt);
                                ov = v_i32_mov_vb(vi, 0, (int64)(-1), m_, 0);
                            }
                        } else {
                            const int rem_s = 64 - sl;
                            const int tk1 = (cnt < rem_s) ? cnt : rem_s;
                            const int64 ris = shift_right_k64(vi, sl, lane_id, l16_u, l16_i, l8_i, swap_g);
                            const bool64 m1_ = v_i32_cmp_geq_b(lane_id, sl) & v_i32_cmp_less_b(lane_id, sl + tk1);
                            ov = v_i32_mov_vb(ris, 0, ov, m1_, 0);
                            if (sl + tk1 == 64) {
                                int5 oc = {out_k & ~63, t, 0, 0, 0};
                                v_i32_st_tnsr(oc, c_idxs, ov);
                                const int sp = cnt - rem_s;
                                if (sp > 0) {
                                    const int64 lis = shift_left_k64(vi, rem_s, lane_id, l16_u, l16_i, l8_i, swap_g);
                                    const bool64 m2_ = v_i32_cmp_less_b(lane_id, sp);
                                    ov = v_i32_mov_vb(lis, 0, (int64)(-1), m2_, 0);
                                } else {
                                    ov = (int64)(-1);
                                }
                            }
                        }
                        out_k += cnt;
                    }
                }
            }

            if ((out_k & 63) != 0) {
                int5 oc = {out_k & ~63, t, 0, 0, 0};
                v_i32_st_tnsr(oc, c_idxs, ov);
                out_k = (out_k + 63) & ~63;
            }
            for (; out_k < topk; out_k += 64) {
                int5 oc = {out_k, t, 0, 0, 0};
                v_i32_st_tnsr(oc, c_idxs, (int64)(-1));
            }
        }
    }
}
