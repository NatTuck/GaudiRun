// DSV4.1f L0C-Cached Zero-Spill Grouped Routed Per-Channel FP8_143 Down Projection consuming Per-128-Tile FP8_143 (FP8 MACs!).
// Uses v_f8_ld_g (L0C vector cache broadcast, zero ld_g %S scalar stalls) and 2-acc interleaved c1!
//
// Tensors (TPC dim 0 fastest):
//   act_f8    u8   [F, J, T_glob]     (act_f8; F = 2304)
//   act_sc    f32  [32, J, T_glob]    (per-128-tile PoT scale act_sc[kt, j, t], kt in 0..17)
//   grp       i32  [G_max, 4]
//   meta      i32  [64]
//   w         u8   [H, F, E_loc]      (FP8_143, 256-col interleaved)
//   c_scale_t bf16 [H, E_loc]         (256-col interleaved per-channel scale from mxfp4_chan_scale)
//   y_grp     bf16 [H, J, T_glob]     (natural BF16 output)
// Index space: [24].
#include "g2m_math_gaudi2.h"

static inline void store_f8_dn_tile(int n0, int j, int t, int e, float256 acc,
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

static inline float256 run_dn_f8_c1(int n0, int e, int j0, int t0, int nt128,
                                    tensor act_f8, tensor act_sc, tensor w) {
    float256 acc = {0};
    int5 wc = {n0, 0, e, 0, 0};
    int5 xc = {0, j0, t0, 0, 0};
    int5 asc = {0, j0, t0, 0, 0};

#pragma loop_unroll(1)
    for (int kt = 0; kt < nt128; ++kt) {
        const int k_base = kt << 7;
        float256 sub0 = {0}, sub1 = {0};

        wc[1] = k_base + 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = k_base + 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = k_base + 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = k_base + 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        xc[0] = k_base + 0; minifloat256 x0 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
        xc[0] = k_base + 1; minifloat256 x1 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
        xc[0] = k_base + 2; minifloat256 x2 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
        xc[0] = k_base + 3; minifloat256 x3 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));

#define FD1_STEP4(KB, DL) do { \
            const minifloat256 m0_ = *((const minifloat256*)&w0); \
            const minifloat256 m1_ = *((const minifloat256*)&w1); \
            const minifloat256 m2_ = *((const minifloat256*)&w2); \
            const minifloat256 m3_ = *((const minifloat256*)&w3); \
            if (DL) { \
                wc[1] = (KB) + 4; w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                wc[1] = (KB) + 5; w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                wc[1] = (KB) + 6; w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                wc[1] = (KB) + 7; w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
            } \
            sub0 = v_f8_mac_acc32_b(m0_, x0, sub0, SW_FP8_BIAS7); \
            if (DL) { xc[0] = (KB) + 4; x0 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8)); } \
            sub1 = v_f8_mac_acc32_b(m1_, x1, sub1, SW_FP8_BIAS7); \
            if (DL) { xc[0] = (KB) + 5; x1 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8)); } \
            sub0 = v_f8_mac_acc32_b(m2_, x2, sub0, SW_FP8_BIAS7); \
            if (DL) { xc[0] = (KB) + 6; x2 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8)); } \
            sub1 = v_f8_mac_acc32_b(m3_, x3, sub1, SW_FP8_BIAS7); \
            if (DL) { xc[0] = (KB) + 7; x3 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8)); } \
        } while (0)
#pragma loop_unroll(1)
        for (int ks = 0; ks < 124; ks += 4) {
            FD1_STEP4(k_base + ks, 1);
        }
        FD1_STEP4(0, 0);
#undef FD1_STEP4

        asc[0] = kt;
        const float s_kt = s_f32_ld_g((__global__ float*)gen_addr(asc, act_sc));
        acc.v1 = v_f32_mac_b(sub0.v1 + sub1.v1, s_kt, acc.v1);
        acc.v2 = v_f32_mac_b(sub0.v2 + sub1.v2, s_kt, acc.v2);
        acc.v3 = v_f32_mac_b(sub0.v3 + sub1.v3, s_kt, acc.v3);
        acc.v4 = v_f32_mac_b(sub0.v4 + sub1.v4, s_kt, acc.v4);
    }
    return acc;
}

static inline void run_dn_f8_c2(int n0, int e, int j0, int t0, int j1, int t1, int do_c1, int nt128,
                                tensor act_f8, tensor act_sc, tensor c_scale_t, tensor w, tensor y_grp) {
    float256 acc0 = {0}, acc1 = {0};
    int5 wc = {n0, 0, e, 0, 0};
    int5 xc0 = {0, j0, t0, 0, 0}, xc1 = {0, j1, t1, 0, 0};
    int5 asc0 = {0, j0, t0, 0, 0}, asc1 = {0, j1, t1, 0, 0};

#pragma loop_unroll(1)
    for (int kt = 0; kt < nt128; ++kt) {
        const int k_base = kt << 7;
        float256 sub0 = {0}, sub1 = {0};

        wc[1] = k_base + 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = k_base + 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        xc0[0] = k_base + 0; minifloat256 x00 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
        xc1[0] = k_base + 0; minifloat256 x10 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8));
        xc0[0] = k_base + 1; minifloat256 x01 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
        xc1[0] = k_base + 1; minifloat256 x11 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8));

#define FD2_STEP2(KB, DL) do { \
            const minifloat256 m0_ = *((const minifloat256*)&w0); \
            const minifloat256 m1_ = *((const minifloat256*)&w1); \
            if (DL) { \
                wc[1] = (KB) + 2; w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                wc[1] = (KB) + 3; w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
            } \
            sub0 = v_f8_mac_acc32_b(m0_, x00, sub0, SW_FP8_BIAS7); \
            sub1 = v_f8_mac_acc32_b(m0_, x10, sub1, SW_FP8_BIAS7); \
            if (DL) { \
                xc0[0] = (KB) + 2; x00 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8)); \
                xc1[0] = (KB) + 2; x10 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8)); \
            } \
            sub0 = v_f8_mac_acc32_b(m1_, x01, sub0, SW_FP8_BIAS7); \
            sub1 = v_f8_mac_acc32_b(m1_, x11, sub1, SW_FP8_BIAS7); \
            if (DL) { \
                xc0[0] = (KB) + 3; x01 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8)); \
                xc1[0] = (KB) + 3; x11 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8)); \
            } \
        } while (0)
#pragma loop_unroll(1)
        for (int ks = 0; ks < 126; ks += 2) {
            FD2_STEP2(k_base + ks, 1);
        }
        FD2_STEP2(0, 0);
#undef FD2_STEP2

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
    store_f8_dn_tile(n0, j0, t0, e, acc0, c_scale_t, y_grp);
    if (do_c1) store_f8_dn_tile(n0, j1, t1, e, acc1, c_scale_t, y_grp);
}

void main(tensor act_f8, tensor act_sc, tensor grp, tensor meta,
          tensor w, tensor c_scale_t, tensor y_grp)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(w, 0) >> 8;     // 20
    const int NT128 = get_dim_size(w, 1) >> 7;  // 18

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

            if (cnt == 1) {
                const float256 a0 = run_dn_f8_c1(n0, e, j0, t0, NT128, act_f8, act_sc, w);
                store_f8_dn_tile(n0, j0, t0, e, a0, c_scale_t, y_grp);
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
                    run_dn_f8_c2(n0, e, ja, ta, jb, tb, has_b, NT128,
                                 act_f8, act_sc, c_scale_t, w, y_grp);
                }
            }
        }
    }
}
