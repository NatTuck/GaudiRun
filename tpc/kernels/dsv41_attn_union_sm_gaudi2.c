// DSV4.1f 24-TPC Vectorized Online FlashAttention Softmax for Q=16/32/64 Union-Gather (M=1024, N_tile=512)!
// Loads 1 KiB u_bmask[0..255, tile, sg, b] ONCE per subgroup via 4 vector loads into VLM -> ZERO scalar HBM mask loads!
// Precomputes 8 chunk mask vectors ONCE per query (1/64 rows) via 1-cycle dual-group broadcast + VPU shuffle!
// Tile 0 (init): exact joint softmax over 256 shared window + 512 masked union keys + attn_sink -> p_win, p_cmp, ml_buf.
// Tile >= 1 (update): exact online FlashAttention update over 512 masked union keys + running SRAM (m, l) -> p_cmp, ml_buf.
//
// Tensors (TPC dim 0 fastest):
//   s_win     f32  [256, 1024, n_sg]       (used only when tile_idx == 0; dim1 = q_in_sg*64 + h)
//   s_cmp     f32  [512, 1024, n_sg]       (from p_att_qk_1024_512)
//   attn_sink f32  [64]
//   u_bmask   i32  [256, 24, n_sg, B]      (dim0 = q_in_sg*16 + w_in_tile)
//   u_cnt     i32  [64, B]                 (lanes 2..5 = sg_tmask[0..3])
//   pos_buf   i32  [1]                     (pos_sl of the 128-token slice)
//   p_win     bf16 [256, 1024, n_sg]       (written only when tile_idx == 0)
//   p_cmp     bf16 [512, 1024, n_sg]       (for p_att_pv_1024_512)
//   ml_buf    f32  [64,  1024, n_sg]       (persistent in SRAM! lane 0=m, lane 1=l, lane 2=alpha)
// Index space: [1024 * n_sg]. Params: b_idx, t_in_sl, win_size, tile_idx (0..23), scale (kAttnScale).
#include "g2m_math_gaudi2.h"

__local__ float64 s_loc[12];
__local__ int64 sg_bm[4];
__local__ int64 q_w[8];
__local__ float loc_sink[64];

// 2-wide lockstep exp(X) for X <= 0; -127.0f base-2 clamp maps masked (-1e30f) lanes to exact +0.0f with 0 spills!
#define EXP_F32_PAIR_UZ(E0, E1, X0, X1) do {                                                   \
    const float64 t0_ = v_f32_max_b((X0) * 1.4426950408889634f, -127.0f);                      \
    const float64 t1_ = v_f32_max_b((X1) * 1.4426950408889634f, -127.0f);                      \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                    \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                    \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                  \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                  \
    float64 p0_ = v_f32_mac_b((float64)0.0013333558f, f0_, 0.0096181291f);                     \
    float64 p1_ = v_f32_mac_b((float64)0.0013333558f, f1_, 0.0096181291f);                     \
    p0_ = v_f32_mac_b(p0_, f0_, 0.0555041087f); p1_ = v_f32_mac_b(p1_, f1_, 0.0555041087f);    \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);    \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);    \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);             \
    (E0) = p0_ * as_float64((n0_ + 127) << 23);                                                \
    (E1) = p1_ * as_float64((n1_ + 127) << 23);                                                \
} while (0)

void main(tensor s_win, tensor s_cmp, tensor attn_sink, tensor u_bmask, tensor u_cnt, tensor pos_buf,
          tensor p_win, tensor p_cmp, tensor ml_buf,
          int b_idx, int t_in_sl, int win_size, int tile_idx, float scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const float64 neg = (float64)(-1.0e30f);
    const bfloat128 zero_bf = (bfloat128)0;

    const int ws = win_size & 1023;
    const int w_min = win_size >> 10;
    const int n_win_c = get_dim_size(s_win, 0) >> 6;  // 4 (runtime bound prevents over-unrolling spills!)
    const int n_cmp_c = get_dim_size(s_cmp, 0) >> 6;  // 8 (runtime bound prevents over-unrolling spills!)
    int pos_sl = 0;
    int w_lo = 0;
    if (tile_idx == 0) {
        pos_sl = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, pos_buf));
        w_lo = (pos_sl >= ws - 1) ? (pos_sl - (ws - 1)) : 0;
        for (int h = 0; h < 64; ++h) {
            int5 skc = {h, 0, 0, 0, 0};
            loc_sink[h] = s_f32_ld_g((__global__ float*)gen_addr(skc, attn_sink));
        }
    }

    int cached_sg = -1;
    int cached_q = -1;
    int sg_active = 0;
    int w_valid_lo = 0;
    int w_valid_hi = 0;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int sg = pp >> 10;
        const int qh = pp & 1023;
        const int q_in_sg = qh >> 6;
        const int h = qh & 63;

        if (sg != cached_sg) {
            cached_sg = sg;
            cached_q = -1;
            int5 uc = {2 + sg, b_idx, 0, 0, 0};
            const unsigned int sg_tm = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(uc, u_cnt));
            sg_active = (int)((sg_tm >> tile_idx) & 1u);
            if (sg_active) {
                int5 bc = {0, tile_idx, sg, b_idx, 0};
                sg_bm[0] = v_i32_ld_tnsr_b(bc, u_bmask); bc[0] = 64;
                sg_bm[1] = v_i32_ld_tnsr_b(bc, u_bmask); bc[0] = 128;
                sg_bm[2] = v_i32_ld_tnsr_b(bc, u_bmask); bc[0] = 192;
                sg_bm[3] = v_i32_ld_tnsr_b(bc, u_bmask);
            }
        }

        // Fast skip for inactive subgroup on tile >= 1
        if (tile_idx > 0 && !sg_active) {
            int5 oc = {0, qh, sg, 0, 0};
            v_bf16_st_tnsr(oc, p_cmp, zero_bf); oc[0] = 128;
            v_bf16_st_tnsr(oc, p_cmp, zero_bf); oc[0] = 256;
            v_bf16_st_tnsr(oc, p_cmp, zero_bf); oc[0] = 384;
            v_bf16_st_tnsr(oc, p_cmp, zero_bf);
            int5 mc2 = {2, qh, sg, 0, 0};
            v_f32_st_tnsr_partial(mc2, ml_buf, (float64)1.0f, 0, 0);
            continue;
        }

        if (q_in_sg != cached_q) {
            cached_q = q_in_sg;
            if (tile_idx == 0) {
                const int pos = pos_sl + t_in_sl + (sg << 4) + q_in_sg;
                int my_w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
                if (my_w_lo < w_min) my_w_lo = w_min;
                w_valid_lo = my_w_lo - w_lo;
                w_valid_hi = pos - w_lo + 1;
            }
            if (sg_active) {
                const uint64 lane_u = read_lane_id_4b_b();
                const int64 qv = sg_bm[q_in_sg >> 2];
                const int q4 = q_in_sg & 3;
                int64 m16;
                if (q4 == 0)      m16 = v_i32_mov_dual_group_all_b(qv, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), qv);
                else if (q4 == 1) m16 = v_i32_mov_dual_group_all_b(qv, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), qv);
                else if (q4 == 2) m16 = v_i32_mov_dual_group_all_b(qv, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), qv);
                else              m16 = v_i32_mov_dual_group_all_b(qv, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), qv);
#pragma loop_unroll(1)
                for (int c = 0; c < n_cmp_c; ++c) {
                    const unsigned int w0 = (unsigned int)(c << 1);
                    const unsigned int w1 = w0 + 1u;
                    const unsigned int sel0 = 0x80u | ((w0 & 8u) << 2) | (w0 & 7u);
                    const unsigned int sel1 = 0x80u | ((w1 & 8u) << 2) | (w1 & 7u);
                    const uint64 sh_u = v_u32_sel_less_u32_b(lane_u, 32u, (uint64)sel0, (uint64)sel1) * 0x01010101u;
                    q_w[c] = v_i32_shuffle_b(m16, *((const uchar256*)&sh_u), 0, m16);
                }
            }
        }

        float64 vmax = neg;
        float m_old = -1.0e30f;
        float l_old = 0.0f;
        float sk = 0.0f;

        if (tile_idx == 0) {
            sk = loc_sink[h];
            vmax = (float64)sk;
            const int64 lane_w = (int64)read_lane_id_4b_b();
#pragma loop_unroll(1)
            for (int c = 0; c < n_win_c; ++c) {
                const int j0 = c << 6;
                int5 sc = {j0, qh, sg, 0, 0};
                const float64 raw = v_f32_mul_b(v_f32_ld_tnsr_b(sc, s_win, SW_L0CS), scale);
                const float64 masked = v_f32_sel_geq_i32_b(lane_w, w_valid_lo - j0,
                                       v_f32_sel_less_i32_b(lane_w, w_valid_hi - j0, raw, neg), neg);
                s_loc[c] = masked;
                vmax = v_f32_max_b(vmax, masked);
            }
        } else {
            int5 mc0 = {0, qh, sg, 0, 0};
            m_old = s_f32_ld_g((__global__ float*)gen_addr(mc0, ml_buf));
            mc0[0] = 1;
            l_old = s_f32_ld_g((__global__ float*)gen_addr(mc0, ml_buf));
            vmax = (float64)m_old;
        }

        if (sg_active) {
            const int64 bit_mask = (int64)(((uint64)1u) << (read_lane_id_4b_b() & 31u));
#pragma loop_unroll(1)
            for (int c = 0; c < n_cmp_c; ++c) {
                int5 sc = {c << 6, qh, sg, 0, 0};
                const float64 raw = v_f32_mul_b(v_f32_ld_tnsr_b(sc, s_cmp, SW_L0CS), scale);
                const int64 is_valid = q_w[c] & bit_mask;
                const float64 masked = v_f32_sel_eq_i32_b(is_valid, 0, neg, raw);
                s_loc[4 + c] = masked;
                vmax = v_f32_max_b(vmax, masked);
            }
        }

        const float64 m = g2m_max64(vmax);
        float64 vsum = (float64)0.0f;

        if (tile_idx == 0) {
#pragma loop_unroll(1)
            for (int c = 0; c < n_win_c; c += 2) {
                float64 e0, e1;
                EXP_F32_PAIR_UZ(e0, e1, s_loc[c + 0] - m, s_loc[c + 1] - m);
                s_loc[c + 0] = e0; s_loc[c + 1] = e1;
                vsum += (e0 + e1);
            }
        }

        if (sg_active) {
#pragma loop_unroll(1)
            for (int c = 0; c < n_cmp_c; c += 2) {
                float64 e0, e1;
                EXP_F32_PAIR_UZ(e0, e1, s_loc[4 + c + 0] - m, s_loc[4 + c + 1] - m);
                s_loc[4 + c + 0] = e0; s_loc[4 + c + 1] = e1;
                vsum += (e0 + e1);
            }
        }

        const float64 sum_tile = g2m_sum64(vsum);
        float64 l_new_v;
        float64 alpha_v;
        if (tile_idx == 0) {
            l_new_v = sum_tile + g2m_exp((float64)sk - m);
            alpha_v = (float64)0.0f;
        } else {
            const float64 l_old_scaled = (float64)l_old * g2m_exp((float64)m_old - m);
            l_new_v = l_old_scaled + sum_tile;
            alpha_v = l_old_scaled * g2m_recip(l_new_v);
        }
        const float64 inv_l = g2m_recip(l_new_v);

        const int64 lane_out = (int64)read_lane_id_4b_b();
        float64 ml_out = v_f32_sel_eq_i32_b(lane_out, 0, m, (float64)0.0f);
        ml_out = v_f32_sel_eq_i32_b(lane_out, 1, l_new_v, ml_out);
        ml_out = v_f32_sel_eq_i32_b(lane_out, 2, alpha_v, ml_out);
        int5 mc = {0, qh, sg, 0, 0};
        v_f32_st_tnsr(mc, ml_buf, ml_out);

        if (tile_idx == 0) {
            int5 oc = {0, qh, sg, 0, 0};
            v_bf16_st_tnsr(oc, p_win, g2m_f32_pair_to_bf16_fast(s_loc[0] * inv_l, s_loc[1] * inv_l)); oc[0] = 128;
            v_bf16_st_tnsr(oc, p_win, g2m_f32_pair_to_bf16_fast(s_loc[2] * inv_l, s_loc[3] * inv_l));
        }
        if (sg_active) {
            int5 oc = {0, qh, sg, 0, 0};
            v_bf16_st_tnsr(oc, p_cmp, g2m_f32_pair_to_bf16_fast(s_loc[4]  * inv_l, s_loc[5]  * inv_l)); oc[0] = 128;
            v_bf16_st_tnsr(oc, p_cmp, g2m_f32_pair_to_bf16_fast(s_loc[6]  * inv_l, s_loc[7]  * inv_l)); oc[0] = 256;
            v_bf16_st_tnsr(oc, p_cmp, g2m_f32_pair_to_bf16_fast(s_loc[8]  * inv_l, s_loc[9]  * inv_l)); oc[0] = 384;
            v_bf16_st_tnsr(oc, p_cmp, g2m_f32_pair_to_bf16_fast(s_loc[10] * inv_l, s_loc[11] * inv_l));
        } else {
            int5 oc = {0, qh, sg, 0, 0};
            v_bf16_st_tnsr(oc, p_cmp, zero_bf); oc[0] = 128;
            v_bf16_st_tnsr(oc, p_cmp, zero_bf); oc[0] = 256;
            v_bf16_st_tnsr(oc, p_cmp, zero_bf); oc[0] = 384;
            v_bf16_st_tnsr(oc, p_cmp, zero_bf);
        }
    }
}
