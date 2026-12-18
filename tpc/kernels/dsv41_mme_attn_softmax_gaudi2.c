// DSV4.1f 64-Wide Vectorized SRAM Softmax + Attention Sink for Direct MME Attention!
// Processes N_kv in {192, 256, 640} (exact multiples of 64 -> 3, 4, or 10 float64 chunks) with ZERO HBM traffic!
// Computes exact model.py attention probabilities:
//   s_j = (valid(j) ? S[j] * scale : -1e30f)
//   m = max_j(s_j);  inv_l = 1.0f / (sum_j exp(s_j - m) + exp(sink[h] - m))
//   P[j] = bf16(valid(j) ? exp(s_j - m) * inv_l : 0.0f)
//
// Tensors (TPC dim 0 fastest):
//   scores    f32  [N_kv, 64, T]     (S_sram from QK MME!)
//   attn_sink f32  [64]
//   c_idxs    i32  [512, T]          (used only when mode == 2)
//   pos_buf   i32  [T]               (pos_buf[6*B] for mode 0/2, next_pos_buf[B] for mode 1)
//   probs     bf16 [N_kv, 64, T]     (P_sram for PV MME!)
// Index space: [64 * T] split across 24 TPCs (384 items at C1/C8, 3072 at C64 -> 100% utilization!).
// Params: mode (0=verify stream, 1=draft stream, 2=verify token sparse), has_cmp, ratio, win_size, scale.
#include "g2m_math_gaudi2.h"

__local__ float64 s_loc[12];

void main(tensor scores, tensor attn_sink, tensor c_idxs, tensor pos_buf, tensor probs,
          int mode, int has_cmp, int ratio, int win_size, float scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int N_kv = get_dim_size(scores, 0);  // 192, 256, 640, or 768 (mult of 64, <= 768)
    const int H = get_dim_size(scores, 1);     // 64 (DP4) or 16 (TP4)
    const int NC = N_kv >> 6;                  // 3, 4, 10, or 12
    const int64 lane = (int64)read_lane_id_4b_b();
    const int ws = win_size & 1023;
    const int w_min = win_size >> 10;
    const int T_sc = get_dim_size(scores, 2);
    const int has_t0_enc = ((mode & 0x70000000) == 0x20000000);
    const int sm_t0 = has_t0_enc ? ((mode >> 16) & 0xff) : 0;
    const int eff_mode = has_t0_enc ? (mode & 0xffff) : mode;
    const int is_gen_tree = (eff_mode == 0 || eff_mode == -12) ? g2m_pos_is_gen_tree(pos_buf) : 0;
    const int is_mtree = (!is_gen_tree && eff_mode == 0) ? g2m_pos_is_multi_tree(pos_buf) : 0;
    int is_tree = is_gen_tree;
    if (!is_tree && !is_mtree && eff_mode == 0 && T_sc == 6) {
        int5 p0c = {0, 0, 0, 0, 0}, p1c = {1, 0, 0, 0, 0}, p4c = {4, 0, 0, 0, 0};
        const int p0 = s_i32_ld_g((__global__ int*)gen_addr(p0c, pos_buf));
        is_tree = (s_i32_ld_g((__global__ int*)gen_addr(p1c, pos_buf)) == p0 + 1) &&
                  (s_i32_ld_g((__global__ int*)gen_addr(p4c, pos_buf)) == p0 + 1);
    }

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = (H == 64) ? (pp >> 6) : (pp >> 4);
        const int h = (H == 64) ? (pp & 63) : (pp & 15);

        int w_valid_lo = 0, w_valid_hi = 0;
        int c_valid_lo = N_kv, c_valid_hi = N_kv;
        int w_skip_lo = 0, w_skip_hi = 0;
        int c_skip_lo = 0, c_skip_hi = 0;
        int gt_w_base = 0, gt_w_n = 0, gt_w_mask = 0;
        int gt_c_base = 0, gt_c_n = 0, gt_c_mask = 0;
        int use_gt_mask = is_gen_tree;
        int is_mode2 = (eff_mode == 2);
        int cidx_t = t;

        if (is_gen_tree) {
            int5 c17 = {17, 0, 0, 0, 0}, c18 = {18, 0, 0, 0, 0}, ptc = {t, 0, 0, 0, 0}, vc = {37 + t, 0, 0, 0, 0};
            const int m17 = s_i32_ld_g((__global__ int*)gen_addr(c17, pos_buf));
            const int gen_N = m17 & 0xff;
            const int gen_nr2 = (m17 >> 8) & 0xff;
            const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(c18, pos_buf));
            const int pos = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf));
            const int vis = s_i32_ld_g((__global__ int*)gen_addr(vc, pos_buf));
            const int w_lo = (pos0 >= ws - 1) ? (pos0 - (ws - 1)) : 0;
            const int n_win = (pos0 + gen_N - 1) - w_lo + 1;
            const int my_w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
            w_valid_lo = my_w_lo - w_lo;
            w_valid_hi = n_win;
            gt_w_base = pos0 - w_lo;
            gt_w_n = gen_N;
            gt_w_mask = vis & 0xffff;
            if (has_cmp) {
                const int base_c = (ratio == 2) ? (pos0 >> 1) : pos0;
                const int n_c = (ratio == 2) ? gen_nr2 : gen_N;
                c_valid_lo = n_win;
                c_valid_hi = n_win + base_c + n_c;
                gt_c_base = n_win + base_c;
                gt_c_n = n_c;
                gt_c_mask = (ratio == 2) ? ((vis >> 16) & 0xffff) : (vis & 0xffff);
            }
        } else if (eff_mode == 0) {
            const int t_abs = sm_t0 + t;
            const int b = g2m_div_k_fold(t_abs, 6);
            const int k = t_abs - b * 6;
            const int mh = is_mtree ? g2m_mtree_hdr(pos_buf, b) : 0;
            if (is_mtree && ((mh & 1) != 0)) {
                use_gt_mask = 1;
                const int gen_N = (mh >> 1) & 0x7f;
                const int gen_nr2 = (mh >> 8) & 0xff;
                const int pos0 = g2m_mtree_pos0(pos_buf, b);
                int5 ptc = {t_abs, 0, 0, 0, 0};
                const int pos = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf));
                const int vis = g2m_mtree_vis(pos_buf, b, k);
                const int w_lo = (pos0 >= ws - 1) ? (pos0 - (ws - 1)) : 0;
                const int n_win = (pos0 + gen_N - 1) - w_lo + 1;
                const int my_w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
                w_valid_lo = my_w_lo - w_lo;
                w_valid_hi = n_win;
                gt_w_base = pos0 - w_lo;
                gt_w_n = gen_N;
                gt_w_mask = vis & 0xffff;
                if (has_cmp) {
                    const int base_c = (ratio == 2) ? (pos0 >> 1) : pos0;
                    const int n_c = (ratio == 2) ? gen_nr2 : gen_N;
                    c_valid_lo = n_win;
                    c_valid_hi = n_win + base_c + n_c;
                    gt_c_base = n_win + base_c;
                    gt_c_n = n_c;
                    gt_c_mask = (ratio == 2) ? ((vis >> 16) & 0xffff) : (vis & 0xffff);
                }
            } else {
                int5 pc = {b * 6, 0, 0, 0, 0};
                const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
                const int w_lo = (pos0 >= ws - 1) ? (pos0 - (ws - 1)) : 0;
                const int n_win = (pos0 + 5) - w_lo + 1;
                if (is_tree && k >= 4) {
                    const int pos = pos0 + (k - 3);
                    const int my_w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
                    w_valid_lo = my_w_lo - w_lo;
                    w_valid_hi = (pos0 + k) - w_lo + 1;
                    w_skip_lo = (pos0 - w_lo) + 1;
                    w_skip_hi = (pos0 - w_lo) + 4;
                    if (has_cmp) {
                        c_valid_lo = n_win;
                        if (ratio == 1) {
                            c_valid_hi = n_win + (pos0 + k + 1);
                            c_skip_lo = n_win + pos0 + 1;
                            c_skip_hi = n_win + pos0 + 4;
                        } else {
                            const int m = pos0 >> 1;
                            if ((pos0 & 1) == 0) {
                                c_valid_hi = n_win + m + 3;
                                c_skip_lo = n_win + m;
                                c_skip_hi = n_win + m + 2;
                            } else if (k == 4) {
                                c_valid_hi = n_win + m + 1;
                            } else {
                                c_valid_hi = n_win + m + 3;
                                c_skip_lo = n_win + m + 1;
                                c_skip_hi = n_win + m + 2;
                            }
                        }
                    }
                } else {
                    const int pos = pos0 + k;
                    const int my_w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
                    w_valid_lo = my_w_lo - w_lo;
                    w_valid_hi = pos - w_lo + 1;
                    if (has_cmp) {
                        const int clen = (ratio == 2) ? ((pos + 1) >> 1) : (pos + 1);
                        c_valid_lo = n_win;
                        c_valid_hi = n_win + clen;
                    }
                }
            }
        } else if (eff_mode == 1) {
            const int b = t / 5;
            int5 pc = {b, 0, 0, 0, 0};
            const int npos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int p_start = (npos > ws) ? (npos - ws) : 0;
            w_valid_lo = 0;
            w_valid_hi = (npos - p_start) + 5;
        } else if (mode == 2) {
            int5 pc = {t, 0, 0, 0, 0};
            const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
            w_valid_lo = 0;
            w_valid_hi = pos - w_lo + 1;
        } else if (mode >= 1000) {
            // Prefill shared KV (t_base = mode - 1000, [0..255]=win, [256..767]=cmp)
            const int t_glob = (mode - 1000) + t;
            int5 pc = {0, 0, 0, 0, 0};
            const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int pos = pos0 + t_glob;
            const int w_lo = (pos0 >= ws - 1) ? (pos0 - (ws - 1)) : 0;
            int my_w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
            if (my_w_lo < w_min) my_w_lo = w_min;
            w_valid_lo = my_w_lo - w_lo;
            w_valid_hi = pos - w_lo + 1;
            if (has_cmp) {
                const int clen = (ratio == 2) ? ((pos + 1) >> 1) : (pos + 1);
                c_valid_lo = 256;
                c_valid_hi = 256 + clen;
            }
        } else if (mode == -12) {
            // mode == -12: Single-slot K=12 shared KV (b=0, t in [0..11])
            int5 pc = {0, 0, 0, 0, 0};
            const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int pos = pos0 + t;
            const int w_lo = (pos0 >= ws - 1) ? (pos0 - (ws - 1)) : 0;
            const int n_win = (pos0 + 11) - w_lo + 1;
            const int my_w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
            w_valid_lo = my_w_lo - w_lo;
            w_valid_hi = pos - w_lo + 1;
            if (has_cmp) {
                const int clen = (ratio == 2) ? ((pos + 1) >> 1) : (pos + 1);
                c_valid_lo = n_win;
                c_valid_hi = n_win + clen;
            }
        } else if (mode < 0) {
            // mode == -1: T=1 single-token dense/short-ctx (N_kv = 256)
            int5 pc = {0, 0, 0, 0, 0};
            const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
            const int n_win = pos - w_lo + 1;
            w_valid_lo = 0;
            w_valid_hi = n_win;
            if (has_cmp) {
                const int clen = (ratio == 2) ? ((pos + 1) >> 1) : (pos + 1);
                c_valid_lo = n_win;
                c_valid_hi = n_win + clen;
            }
        } else {
            // mode >= 4 && mode < 1000: Prefill per-token sparse wave (t_base = mode - 4, N_kv = 640)
            is_mode2 = 1;
            cidx_t = (mode - 4) + t;
            int5 pc = {0, 0, 0, 0, 0};
            const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf)) + cidx_t;
            const int w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
            int my_w_lo = (w_min > w_lo) ? w_min : w_lo;
            w_valid_lo = my_w_lo - w_lo;
            w_valid_hi = pos - w_lo + 1;
        }

        // Pass 1: load scaled scores, apply exact validity mask, track row max
        float64 vmax = (float64)(-1.0e30f);
        for (int c = 0; c < NC; ++c) {
            const int j0 = c << 6;
            const int64 idx = lane + j0;
            int5 sc = {j0, h, t, 0, 0};
            const float64 raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS) * scale;
            float64 masked = (float64)(-1.0e30f);

            if (!is_mode2) {
                // Valid if (idx >= w_valid_lo && idx < w_valid_hi) || (idx >= c_valid_lo && idx < c_valid_hi),
                // excluding [w_skip_lo, w_skip_hi) and [c_skip_lo, c_skip_hi) (empty [0,0) for linear).
                const float64 neg_inf = masked;
                const float64 w_ok = v_f32_sel_geq_i32_b(idx, w_valid_lo,
                                     v_f32_sel_less_i32_b(idx, w_valid_hi, raw, neg_inf), neg_inf);
                masked = v_f32_sel_geq_i32_b(idx, c_valid_lo,
                         v_f32_sel_less_i32_b(idx, c_valid_hi, raw, w_ok), w_ok);
                if (use_gt_mask) {
                    masked = g2m_mask_gen_tree_scores(masked, idx, gt_w_base, gt_w_n, gt_w_mask);
                    if (gt_c_n > 0) masked = g2m_mask_gen_tree_scores(masked, idx, gt_c_base, gt_c_n, gt_c_mask);
                } else {
                    masked = v_f32_sel_geq_i32_b(idx, w_skip_lo,
                             v_f32_sel_less_i32_b(idx, w_skip_hi, neg_inf, masked), masked);
                    masked = v_f32_sel_geq_i32_b(idx, c_skip_lo,
                             v_f32_sel_less_i32_b(idx, c_skip_hi, neg_inf, masked), masked);
                }
            } else if (j0 < 128) {
                masked = v_f32_sel_geq_i32_b(idx, w_valid_lo,
                         v_f32_sel_less_i32_b(idx, w_valid_hi, raw, masked), masked);
            } else if (has_cmp) {
                int5 cc = {j0 - 128, cidx_t, 0, 0, 0};
                const int64 ci = v_i32_ld_tnsr_b(cc, c_idxs, SW_L0CS);
                masked = v_f32_sel_geq_i32_b(ci, 0, raw, masked);
            }
            s_loc[c] = masked;
            vmax = v_f32_max_b(vmax, masked);
        }

        const float64 m = g2m_max64(vmax);

#define EXP_F32_QUAD(E0, E1, E2, E3, X0, X1, X2, X3) do {                                   \
    const float64 xc0_ = v_f32_min_b(v_f32_max_b((X0), -87.0f), 88.0f);                      \
    const float64 xc1_ = v_f32_min_b(v_f32_max_b((X1), -87.0f), 88.0f);                      \
    const float64 xc2_ = v_f32_min_b(v_f32_max_b((X2), -87.0f), 88.0f);                      \
    const float64 xc3_ = v_f32_min_b(v_f32_max_b((X3), -87.0f), 88.0f);                      \
    const float64 t0_ = xc0_ * 1.4426950408889634f;                                           \
    const float64 t1_ = xc1_ * 1.4426950408889634f;                                           \
    const float64 t2_ = xc2_ * 1.4426950408889634f;                                           \
    const float64 t3_ = xc3_ * 1.4426950408889634f;                                           \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                   \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                   \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                   \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                   \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                 \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                 \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                 \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                 \
    float64 p0_ = v_f32_mac_b((float64)0.0013333558f, f0_, 0.0096181291f);                    \
    float64 p1_ = v_f32_mac_b((float64)0.0013333558f, f1_, 0.0096181291f);                    \
    float64 p2_ = v_f32_mac_b((float64)0.0013333558f, f2_, 0.0096181291f);                    \
    float64 p3_ = v_f32_mac_b((float64)0.0013333558f, f3_, 0.0096181291f);                    \
    p0_ = v_f32_mac_b(p0_, f0_, 0.0555041087f); p1_ = v_f32_mac_b(p1_, f1_, 0.0555041087f);  \
    p2_ = v_f32_mac_b(p2_, f2_, 0.0555041087f); p3_ = v_f32_mac_b(p3_, f3_, 0.0555041087f);  \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);  \
    p2_ = v_f32_mac_b(p2_, f2_, 0.2402265070f); p3_ = v_f32_mac_b(p3_, f3_, 0.2402265070f);  \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);  \
    p2_ = v_f32_mac_b(p2_, f2_, 0.6931471806f); p3_ = v_f32_mac_b(p3_, f3_, 0.6931471806f);  \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);           \
    p2_ = v_f32_mac_b(p2_, f2_, 1.0f);          p3_ = v_f32_mac_b(p3_, f3_, 1.0f);           \
    const int64 b0_ = (n0_ + 127) << 23; const int64 b1_ = (n1_ + 127) << 23;                 \
    const int64 b2_ = (n2_ + 127) << 23; const int64 b3_ = (n3_ + 127) << 23;                 \
    (E0) = p0_ * as_float64(b0_); (E1) = p1_ * as_float64(b1_);                               \
    (E2) = p2_ * as_float64(b2_); (E3) = p3_ * as_float64(b3_);                               \
} while (0)

        // Pass 2: 4-way VPU-interleaved exact degree-5 exp(s - m) and sum (zero 4-cycle FMA stalls!)
        float64 vsum0 = (float64)0.0f, vsum1 = (float64)0.0f;
        int c = 0;
#pragma loop_unroll(1)
        for (; c + 4 <= NC; c += 4) {
            const float64 s0 = s_loc[c + 0], s1 = s_loc[c + 1], s2 = s_loc[c + 2], s3 = s_loc[c + 3];
            float64 e0, e1, e2, e3;
            EXP_F32_QUAD(e0, e1, e2, e3, s0 - m, s1 - m, s2 - m, s3 - m);
            e0 = v_f32_sel_grt_f32_b(s0, -1.0e20f, e0, (float64)0.0f);
            e1 = v_f32_sel_grt_f32_b(s1, -1.0e20f, e1, (float64)0.0f);
            e2 = v_f32_sel_grt_f32_b(s2, -1.0e20f, e2, (float64)0.0f);
            e3 = v_f32_sel_grt_f32_b(s3, -1.0e20f, e3, (float64)0.0f);
            s_loc[c + 0] = e0; s_loc[c + 1] = e1; s_loc[c + 2] = e2; s_loc[c + 3] = e3;
            vsum0 += (e0 + e1);
            vsum1 += (e2 + e3);
        }
        for (; c < NC; ++c) {
            const float64 sv = s_loc[c];
            const float64 ev = v_f32_sel_grt_f32_b(sv, -1.0e20f, g2m_exp(sv - m), (float64)0.0f);
            s_loc[c] = ev;
            vsum0 += ev;
        }
        const float64 vsum = vsum0 + vsum1;

        int5 skc = {h, 0, 0, 0, 0};
        const float sk = s_f32_ld_g((__global__ float*)gen_addr(skc, attn_sink));
        const float64 inv_l = g2m_recip(g2m_sum64(vsum) + g2m_exp((float64)sk - m));

        // Pass 3: normalize and 10-op fast linear BF16 pack into probs SRAM!
        for (int c2 = 0; c2 < NC; c2 += 2) {
            const float64 p0 = s_loc[c2] * inv_l;
            const float64 p1 = s_loc[c2 + 1] * inv_l;
            int5 oc = {c2 << 6, h, t, 0, 0};
            v_bf16_st_tnsr(oc, probs, g2m_f32_pair_to_bf16_fast(p0, p1));
        }
    }
}
