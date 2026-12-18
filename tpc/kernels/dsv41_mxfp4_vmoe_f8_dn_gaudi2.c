// DSV4.1f L0C-Cached Zero-Spill Grouped Routed MXFP4 Down Projection consuming Per-128-Tile FP8_143 (FP8 MACs!).
// Uses v_f8_ld_g (L0C vector cache broadcast, zero ld_g %S scalar stalls) and 2-acc interleaved c1!
//
// Tensors (TPC dim 0 fastest):
//   act_f8    u8   [F, J, T_glob]      (act_f8; F = 2304)
//   act_sc    f32  [32, J, T_glob]     (per-128-tile PoT scale act_sc[kt, j, t], kt in 0..17)
//   grp       i32  [G_max, 4]          (0=e, 1=cnt, 2=tj0|(tj1<<16), 3=tj2|(tj3<<16); tj=(t<<3)|j)
//   meta      i32  [64]                (meta[0] = num_groups)
//   w         u8   [H, F/2, E_loc]     (H = 5120, F/2 = 1152; 256-col interleaved)
//   bs        u8   [H, F/32, E_loc]    (OCP E8M0 block-32 scales)
//   c_code_t  u8   [H, E_loc]          (per-channel E8M0 code from dsv41_mxfp4_chan_scale)
//   c_scale_t bf16 [H, E_loc]          (per-channel BF16 scale from dsv41_mxfp4_chan_scale)
//   y_grp     bf16 [H, J, T_glob]      (natural BF16 output)
// Index space: [24].
#include "g2m_math_gaudi2.h"

static inline void store_dn_f8_tile(int n0, int j, int t, int e, float256 acc,
                                    tensor c_scale_t, tensor y_grp) {
    int5 csc = {n0, e, 0, 0, 0};
    const float64_pair_t sa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(csc, c_scale_t, SW_L0CS));
    csc[0] = n0 + 128;
    const float64_pair_t sb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(csc, c_scale_t, SW_L0CS));
    const float64_pair_t cs_a = g2m_nat_to_eo(sa.v1, sb.v1);
    const float64_pair_t cs_b = g2m_nat_to_eo(sa.v2, sb.v2);

    float64_pair_t ra, rb;
    ra.v1 = acc.v1 * cs_a.v1;
    ra.v2 = acc.v3 * cs_a.v2;
    rb.v1 = acc.v2 * cs_b.v1;
    rb.v2 = acc.v4 * cs_b.v2;

    int5 oc = {n0, j, t, 0, 0};
    v_bf16_st_tnsr(oc, y_grp, v_convert_f32_to_bf16_all_b(ra));
    oc[0] = n0 + 128;
    v_bf16_st_tnsr(oc, y_grp, v_convert_f32_to_bf16_all_b(rb));
}

static inline float256 run_dn_mxfp4_c1(int n0, int e, int j0, int t0, int nt128,
                                       const uchar256 lut, const uchar256 c_code,
                                       tensor act_f8, tensor act_sc, tensor w, tensor bs) {
    float256 acc = {0};
    int5 wc = {n0, 0, e, 0, 0};
    int5 bc = {n0, 0, e, 0, 0};
    int5 xc = {0, j0, t0, 0, 0};
    int5 asc = {0, j0, t0, 0, 0};

#pragma loop_unroll(1)
    for (int kt = 0; kt < nt128; ++kt) {
        const int kb_base = kt << 2;
        const int r_base = kb_base << 4;
        const int k_base = kt << 7;
        float256 sub0 = {0}, sub1 = {0};

        wc[1] = r_base + 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = r_base + 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = r_base + 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = r_base + 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        bc[1] = kb_base; uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
        xc[0] = k_base + 0; minifloat256 x0 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
        xc[0] = k_base + 1; minifloat256 x1 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
        xc[0] = k_base + 2; minifloat256 x2 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
        xc[0] = k_base + 3; minifloat256 x3 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));

#define D1_MAC2(W0, W1, XA, XB, RN0, RN1, KN, DW, DX) do { \
            const uchar256 l0_ = (W0) | (unsigned char)0x80; \
            const uchar256 h0_ = ((W0) >> 4) | (unsigned char)0x80; \
            const uchar256 l1_ = (W1) | (unsigned char)0x80; \
            const uchar256 h1_ = ((W1) >> 4) | (unsigned char)0x80; \
            if (DW) { \
                wc[1] = (RN0); (W0) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                wc[1] = (RN1); (W1) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
            } \
            const uchar256 vl0_ = v_u8_sub_b(v_u8_shuffle_b(lut, l0_, 0, l0_), e_neg, SW_SAT); \
            const uchar256 vh0_ = v_u8_sub_b(v_u8_shuffle_b(lut, h0_, 0, h0_), e_neg, SW_SAT); \
            const uchar256 vl1_ = v_u8_sub_b(v_u8_shuffle_b(lut, l1_, 0, l1_), e_neg, SW_SAT); \
            const uchar256 vh1_ = v_u8_sub_b(v_u8_shuffle_b(lut, h1_, 0, h1_), e_neg, SW_SAT); \
            sub0 = v_f8_mac_acc32_b(*((const minifloat256*)&vl0_), (XA), sub0, SW_FP8_BIAS7); \
            if (DX) { xc[0] = (KN); (XA) = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8)); } \
            sub1 = v_f8_mac_acc32_b(*((const minifloat256*)&vh0_), (XB), sub1, SW_FP8_BIAS7); \
            if (DX) { xc[0] = (KN) + 1; (XB) = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8)); } \
            sub0 = v_f8_mac_acc32_b(*((const minifloat256*)&vl1_), x2, sub0, SW_FP8_BIAS7); \
            if (DX) { xc[0] = (KN) + 2; x2 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8)); } \
            sub1 = v_f8_mac_acc32_b(*((const minifloat256*)&vh1_), x3, sub1, SW_FP8_BIAS7); \
            if (DX) { xc[0] = (KN) + 3; x3 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8)); } \
        } while (0)

        for (int s4 = 0; s4 < 4; ++s4) {
            const int kb = kb_base + s4;
            const int r = kb << 4, k = kb << 5;
            const uchar256 d_cur = v_u8_sub_b(c_code, bs_cur, SW_SAT);
            const uchar256 e_neg = v_u8_sel_grt_u8_b(d_cur, (uchar256)12, (uchar256)0xff, d_cur << 3);
            if (s4 < 3) {
                bc[1] = kb + 1;
                bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            }
#pragma loop_unroll(1)
            for (int sb = 0; sb < 3; ++sb) {
                const int rs = r + (sb << 2), ks = k + (sb << 3);
                D1_MAC2(w0, w1, x0, x1, rs + 4, rs + 5, ks + 4, 1, 1);
                D1_MAC2(w2, w3, x0, x1, rs + 6, rs + 7, ks + 8, 1, 1);
            }
            if (s4 < 3) {
                D1_MAC2(w0, w1, x0, x1, r + 16, r + 17, k + 28, 1, 1);
                D1_MAC2(w2, w3, x0, x1, r + 18, r + 19, k + 32, 1, 1);
            } else {
                D1_MAC2(w0, w1, x0, x1, 0, 0, k + 28, 0, 1);
                D1_MAC2(w2, w3, x0, x1, 0, 0, 0, 0, 0);
            }
        }
#undef D1_MAC2

        asc[0] = kt;
        const float s_kt = s_f32_ld_g((__global__ float*)gen_addr(asc, act_sc));
        acc.v1 = v_f32_mac_b(sub0.v1 + sub1.v1, s_kt, acc.v1);
        acc.v2 = v_f32_mac_b(sub0.v2 + sub1.v2, s_kt, acc.v2);
        acc.v3 = v_f32_mac_b(sub0.v3 + sub1.v3, s_kt, acc.v3);
        acc.v4 = v_f32_mac_b(sub0.v4 + sub1.v4, s_kt, acc.v4);
    }
    return acc;
}

static inline void run_dn_mxfp4_c2(int n0, int e, int j0, int t0, int j1, int t1, int do_c1, int nt128,
                                   const uchar256 lut, const uchar256 c_code,
                                   tensor act_f8, tensor act_sc, tensor c_scale_t, tensor w, tensor bs, tensor y_grp) {
    float256 acc0 = {0}, acc1 = {0};
    int5 wc = {n0, 0, e, 0, 0};
    int5 bc = {n0, 0, e, 0, 0};
    int5 xc0 = {0, j0, t0, 0, 0}, xc1 = {0, j1, t1, 0, 0};
    int5 asc0 = {0, j0, t0, 0, 0}, asc1 = {0, j1, t1, 0, 0};

#pragma loop_unroll(1)
    for (int kt = 0; kt < nt128; ++kt) {
        const int kb_base = kt << 2;
        const int r_base = kb_base << 4;
        float256 sub0 = {0}, sub1 = {0};

        wc[1] = r_base + 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = r_base + 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        bc[1] = kb_base; uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);

#define D2_MAC(WW, KC, RN, DW) do { \
            const uchar256 l_ = (WW) | (unsigned char)0x80; \
            const uchar256 h_ = ((WW) >> 4) | (unsigned char)0x80; \
            if (DW) { wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
            const uchar256 vl_ = v_u8_sub_b(v_u8_shuffle_b(lut, l_, 0, l_), e_neg, SW_SAT); \
            xc0[0] = (KC); const minifloat256 x0a_ = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8)); \
            xc1[0] = (KC); const minifloat256 x1a_ = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8)); \
            sub0 = v_f8_mac_acc32_b(*((const minifloat256*)&vl_), x0a_, sub0, SW_FP8_BIAS7); \
            sub1 = v_f8_mac_acc32_b(*((const minifloat256*)&vl_), x1a_, sub1, SW_FP8_BIAS7); \
            const uchar256 vh_ = v_u8_sub_b(v_u8_shuffle_b(lut, h_, 0, h_), e_neg, SW_SAT); \
            xc0[0] = (KC) + 1; const minifloat256 x0b_ = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8)); \
            xc1[0] = (KC) + 1; const minifloat256 x1b_ = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8)); \
            sub0 = v_f8_mac_acc32_b(*((const minifloat256*)&vh_), x0b_, sub0, SW_FP8_BIAS7); \
            sub1 = v_f8_mac_acc32_b(*((const minifloat256*)&vh_), x1b_, sub1, SW_FP8_BIAS7); \
        } while (0)

        for (int s4 = 0; s4 < 4; ++s4) {
            const int kb = kb_base + s4;
            const int r = kb << 4, k = kb << 5;
            const uchar256 d_cur = v_u8_sub_b(c_code, bs_cur, SW_SAT);
            const uchar256 e_neg = v_u8_sel_grt_u8_b(d_cur, (uchar256)12, (uchar256)0xff, d_cur << 3);
            if (s4 < 3) {
                bc[1] = kb + 1;
                bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            }
#pragma loop_unroll(1)
            for (int sb = 0; sb < 7; ++sb) {
                const int rs = r + (sb << 1), ks = k + (sb << 2);
                D2_MAC(w0, ks,     rs + 2, 1);
                D2_MAC(w1, ks + 2, rs + 3, 1);
            }
            if (s4 < 3) {
                D2_MAC(w0, k + 28, r + 16, 1);
                D2_MAC(w1, k + 30, r + 17, 1);
            } else {
                D2_MAC(w0, k + 28, 0, 0);
                D2_MAC(w1, k + 30, 0, 0);
            }
        }
#undef D2_MAC

        asc0[0] = kt; asc1[0] = kt;
        const float s0_kt = s_f32_ld_g((__global__ float*)gen_addr(asc0, act_sc));
        const float s1_kt = s_f32_ld_g((__global__ float*)gen_addr(asc1, act_sc));
        acc0.v1 = v_f32_mac_b(sub0.v1, s0_kt, acc0.v1);
        acc0.v2 = v_f32_mac_b(sub0.v2, s0_kt, acc0.v2);
        acc0.v3 = v_f32_mac_b(sub0.v3, s0_kt, acc0.v3);
        acc0.v4 = v_f32_mac_b(sub0.v4, s0_kt, acc0.v4);
        acc1.v1 = v_f32_mac_b(sub1.v1, s1_kt, acc1.v1);
        acc1.v2 = v_f32_mac_b(sub1.v2, s1_kt, acc1.v2);
        acc1.v3 = v_f32_mac_b(sub1.v3, s1_kt, acc1.v3);
        acc1.v4 = v_f32_mac_b(sub1.v4, s1_kt, acc1.v4);
    }
    store_dn_f8_tile(n0, j0, t0, e, acc0, c_scale_t, y_grp);
    if (do_c1) store_dn_f8_tile(n0, j1, t1, e, acc1, c_scale_t, y_grp);
}

void main(tensor act_f8, tensor act_sc, tensor grp, tensor meta,
          tensor w, tensor bs, tensor c_code_t, tensor c_scale_t, tensor y_grp)
{
    const int64 l4 = (int64)read_lane_id_4b_b() & 3;
    uint64 lut32 = v_u32_sel_eq_i32_b(l4, 0, 0x6c686000u, (uint64)0xfcf8f4f0u);
    lut32 = v_u32_sel_eq_i32_b(l4, 1, 0x7c787470u, lut32);
    lut32 = v_u32_sel_eq_i32_b(l4, 2, 0xece8e000u, lut32);
    const uchar256 lut = *((uchar256*)&lut32);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(w, 0) >> 8;     // 20
    const int NT128 = get_dim_size(w, 1) >> 6;  // 18

    int5 mc = {0, 0, 0, 0, 0};
    const int nu = s_i32_ld_g((__global__ int*)gen_addr(mc, meta));
    const int total = nu * NG;
    if (total <= 0) return;
    const int waves = (total + 23) / 24;

    for (int tpc_p = start[0]; tpc_p < end[0]; ++tpc_p) {
        for (int wv = 0; wv < waves; ++wv) {
            const int rev = (wv ^ (wv >> 1)) & 1;
            const int wi = wv * 24 + (rev ? (23 - tpc_p) : tpc_p);
            if (wi >= total) continue;

            const int gid = wi / NG;
            const int g = wi - gid * NG;
            const int n0 = g << 8;

            int5 gc = {gid, 0, 0, 0, 0};
            const int e   = s_i32_ld_g((__global__ int*)gen_addr(gc, grp)); gc[1] = 1;
            const int cnt = s_i32_ld_g((__global__ int*)gen_addr(gc, grp)); gc[1] = 2;
            const int p0  = s_i32_ld_g((__global__ int*)gen_addr(gc, grp)); gc[1] = 3;
            const int p1  = s_i32_ld_g((__global__ int*)gen_addr(gc, grp));
            if (e < 0 || cnt <= 0) continue;

            const int c0 = p0 & 0xffff, c1 = (p0 >> 16) & 0xffff;
            const int c2 = p1 & 0xffff, c3 = (p1 >> 16) & 0xffff;
            const int t0 = c0 >> 3, j0 = c0 & 7;

            int5 cc = {n0, e, 0, 0, 0};
            const uchar256 c_code = v_u8_ld_tnsr_b(cc, c_code_t, SW_L0CS);

            if (cnt == 1) {
                const float256 a0 = run_dn_mxfp4_c1(n0, e, j0, t0, NT128, lut, c_code, act_f8, act_sc, w, bs);
                store_dn_f8_tile(n0, j0, t0, e, a0, c_scale_t, y_grp);
            } else {
                const int n_pass = (cnt >= 3) ? 2 : 1;
#pragma loop_unroll(1)
                for (int ps = 0; ps < n_pass; ++ps) {
                    const int ca = (ps == 0) ? c0 : c2;
                    const int cb = (ps == 0) ? c1 : c3;
                    const int has_b = (ps == 0) ? 1 : ((cnt >= 4) ? 1 : 0);
                    const int ta = ca >> 3, ja = ca & 7;
                    const int tb = has_b ? (cb >> 3) : ta;
                    const int jb = has_b ? (cb & 7)  : ja;
                    run_dn_mxfp4_c2(n0, e, ja, ta, jb, tb, has_b, NT128, lut, c_code,
                                    act_f8, act_sc, c_scale_t, w, bs, y_grp);
                }
            }
        }
    }
}
