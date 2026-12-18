// DSV4.1f Hyper-Connections 20-iter Sinkhorn-Only (single-load vector rrms, fused pre/post sigmoid, 2-NR/3-NR FMA, 0 VLM spills!).
// Bit-exact (<= 0.5 ULP) with sequential Sinkhorn pass inside dsv41_hc_sinkhorn_pre_norm_gaudi2.c, using 100% VPU lanes on T>=4.
//
// Tensors (TPC dim 0 fastest):
//   mixes    f32 [24 or 32, T]   (when dim0 > 24, lane 24 holds precomputed rrms[t]!)
//   hc_scale f32 [3]
//   hc_base  f32 [24]
//   pre_out  f32 [4, T]
//   post_out f32 [4, T]
//   comb_out f32 [16, T]
// Index space: [T]. Params: hc_eps (1e-6f), sinkhorn_iters (20).
#include "g2m_math_gaudi2.h"

static inline float64 sinkhorn_bcast_dg0(float64 v) {
    v = v_f32_mov_dual_group_b(v, 0xffffffff, 0, 1, MkWr(1, 1), v);
    v = v_f32_mov_dual_group_b(v, 0xffffffff, 0, 2, MkWr(1, 1), v);
    return v_f32_mov_dual_group_b(v, 0xffffffff, 0, 3, MkWr(1, 1), v);
}

static inline float64 sinkhorn_pack4_f32(float64 a0, float64 a1, float64 a2, float64 a3) {
    float64 r = v_f32_mov_dual_group_b(a1, 0xffffffff, 0, 1, MkWr(1, 1), a0);
    r = v_f32_mov_dual_group_b(a2, 0xffffffff, 0, 2, MkWr(1, 1), r);
    return v_f32_mov_dual_group_b(a3, 0xffffffff, 0, 3, MkWr(1, 1), r);
}

// Extract lane 24 (DG1 group 1 lane 0) from mixes[0..31, t] and broadcast across ALL 64 lanes (0 scalar stalls!).
static inline float64 sinkhorn_extract_rrms(float64 v0) {
    const int g1_to_g0 = SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    const float64 dg1 = v_f32_mov_dual_group_all_b(v0, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    const float64 both_g1 = v_f32_mov_group_b(dg1, 0xffffffff, g1_to_g0, dg1);
    return v_f32_shuffle_b(both_g1, (uchar256)0x80, 0, both_g1);
}

static inline float64 sinkhorn_run_4x4(float64 comb, float hc_eps, int sinkhorn_iters,
                                       uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    float64 rmax = v_f32_max_b(comb, v_f32_shuffle_b(comb, sh1, 0, comb));
    rmax = v_f32_max_b(rmax, v_f32_shuffle_b(rmax, sh2, 0, rmax));
    comb = g2m_exp(comb - rmax);
    float64 rsum = comb + v_f32_shuffle_b(comb, sh1, 0, comb);
    rsum = rsum + v_f32_shuffle_b(rsum, sh2, 0, rsum);
    comb = comb * g2m_recip(rsum) + hc_eps;

    float64 csum = comb + v_f32_shuffle_b(comb, sh4, 0, comb);
    csum = csum + v_f32_mov_group_b(csum, 0xffffffff, 63, 0);
    comb = comb * g2m_recip(csum + hc_eps);

    for (int it = 1; it < sinkhorn_iters; ++it) {
        rsum = comb + v_f32_shuffle_b(comb, sh1, 0, comb);
        rsum = rsum + v_f32_shuffle_b(rsum, sh2, 0, rsum);
        comb = comb * g2m_recip(rsum + hc_eps);

        csum = comb + v_f32_shuffle_b(comb, sh4, 0, comb);
        csum = csum + v_f32_mov_group_b(csum, 0xffffffff, 63, 0);
        comb = comb * g2m_recip(csum + hc_eps);
    }
    return comb;
}

static inline void sinkhorn_store_token(int t, tensor pre_out, tensor post_out, tensor comb_out,
                                        float64 pre_v, float64 post_v, float64 comb) {
    int5 oc = {0, t, 0, 0, 0};
    v_f32_st_tnsr_partial(oc, pre_out, pre_v, 3, 0);
    v_f32_st_tnsr_partial(oc, post_out, post_v, 3, 0);
    v_f32_st_tnsr_partial(oc, comb_out, comb, 15, 0);
}

void main(tensor mixes, tensor hc_scale, tensor hc_base, tensor pre_out, tensor post_out, tensor comb_out,
          float hc_eps, int sinkhorn_iters)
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

    // Vector-load + broadcast scales: merge s0 (lanes 0..3) and s1 (lanes 4..7) for single-sigmoid pre+post!
    int5 sc0 = {0, 0, 0, 0, 0};
    const float64 sv = v_f32_ld_tnsr_b(sc0, hc_scale);
    const float64 s0 = sinkhorn_bcast_dg0(v_f32_shuffle_b(sv, (uchar256)0x80, 0, sv));
    const float64 s1 = sinkhorn_bcast_dg0(v_f32_shuffle_b(sv, (uchar256)0x81, 0, sv));
    const float64 s2 = sinkhorn_bcast_dg0(v_f32_shuffle_b(sv, (uchar256)0x82, 0, sv));
    const float64 s01 = v_f32_sel_less_i32_b((int64)ul, 4, s0, s1);

    // Load hc_base[0..7] (bp+bq packed!) and hc_base[8..23] (bm) from a single L0 cache line!
    int5 bc = {0, 0, 0, 0, 0};
    const float64 bpq = sinkhorn_bcast_dg0(v_f32_ld_tnsr_b(bc, hc_base)); bc[0] = 8;
    const float64 bm  = sinkhorn_bcast_dg0(v_f32_ld_tnsr_b(bc, hc_base));

    const int has_rrms = (get_dim_size(mixes, 0) > 24);
    int t = start[0];
    for (; t + 3 < end[0]; t += 4) {
        int5 mc0 = {0, t + 0, 0, 0, 0};
        int5 mc1 = {0, t + 1, 0, 0, 0};
        int5 mc2 = {0, t + 2, 0, 0, 0};
        int5 mc3 = {0, t + 3, 0, 0, 0};

        // Load full row [0..31] once per token (holds mp[0..3], mq[4..7], rrms[24]); mc={8} hits L0!
        const float64 v0 = v_f32_ld_tnsr_b(mc0, mixes); mc0[0] = 8;
        const float64 v1 = v_f32_ld_tnsr_b(mc1, mixes); mc1[0] = 8;
        const float64 v2 = v_f32_ld_tnsr_b(mc2, mixes); mc2[0] = 8;
        const float64 v3 = v_f32_ld_tnsr_b(mc3, mixes); mc3[0] = 8;
        float64 mpq = sinkhorn_pack4_f32(v0, v1, v2, v3);

        const float64 mm0 = v_f32_ld_tnsr_b(mc0, mixes);
        const float64 mm1 = v_f32_ld_tnsr_b(mc1, mixes);
        const float64 mm2 = v_f32_ld_tnsr_b(mc2, mixes);
        const float64 mm3 = v_f32_ld_tnsr_b(mc3, mixes);
        float64 mm = sinkhorn_pack4_f32(mm0, mm1, mm2, mm3);

        if (has_rrms) {
            const float64 rr = sinkhorn_pack4_f32(sinkhorn_extract_rrms(v0), sinkhorn_extract_rrms(v1),
                                                  sinkhorn_extract_rrms(v2), sinkhorn_extract_rrms(v3));
            mpq = mpq * rr;
            mm  = mm  * rr;
        }

        const float64 pq = g2m_sigmoid(mpq * s01 + bpq);
        const float64 pre_v  = pq + hc_eps;
        const float64 post_v = 2.0f * v_f32_shuffle_b(pq, sh4, 0, pq);
        const float64 comb   = sinkhorn_run_4x4(mm * s2 + bm, hc_eps, sinkhorn_iters, sh1, sh2, sh4);

        sinkhorn_store_token(t + 0, pre_out, post_out, comb_out, pre_v, post_v, comb);
        sinkhorn_store_token(t + 1, pre_out, post_out, comb_out,
                             v_f32_mov_dual_group_b(pre_v, 0xffffffff, 1, 0, MkWr(1, 1), pre_v),
                             v_f32_mov_dual_group_b(post_v, 0xffffffff, 1, 0, MkWr(1, 1), post_v),
                             v_f32_mov_dual_group_b(comb, 0xffffffff, 1, 0, MkWr(1, 1), comb));
        sinkhorn_store_token(t + 2, pre_out, post_out, comb_out,
                             v_f32_mov_dual_group_b(pre_v, 0xffffffff, 2, 0, MkWr(1, 1), pre_v),
                             v_f32_mov_dual_group_b(post_v, 0xffffffff, 2, 0, MkWr(1, 1), post_v),
                             v_f32_mov_dual_group_b(comb, 0xffffffff, 2, 0, MkWr(1, 1), comb));
        sinkhorn_store_token(t + 3, pre_out, post_out, comb_out,
                             v_f32_mov_dual_group_b(pre_v, 0xffffffff, 3, 0, MkWr(1, 1), pre_v),
                             v_f32_mov_dual_group_b(post_v, 0xffffffff, 3, 0, MkWr(1, 1), post_v),
                             v_f32_mov_dual_group_b(comb, 0xffffffff, 3, 0, MkWr(1, 1), comb));
    }

    for (; t < end[0]; ++t) {
        int5 mc = {0, t, 0, 0, 0};
        float64 mpq = v_f32_ld_tnsr_b(mc, mixes); mc[0] = 8;
        float64 mm  = v_f32_ld_tnsr_b(mc, mixes);
        if (has_rrms) {
            const float64 rr = sinkhorn_extract_rrms(mpq);
            mpq = mpq * rr;
            mm  = mm  * rr;
        }

        const float64 pq = g2m_sigmoid(mpq * s01 + bpq);
        const float64 pre_v  = pq + hc_eps;
        const float64 post_v = 2.0f * v_f32_shuffle_b(pq, sh4, 0, pq);
        const float64 comb   = sinkhorn_run_4x4(mm * s2 + bm, hc_eps, sinkhorn_iters, sh1, sh2, sh4);

        sinkhorn_store_token(t, pre_out, post_out, comb_out, pre_v, post_v, comb);
    }
}
