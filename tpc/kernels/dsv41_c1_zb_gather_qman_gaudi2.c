// DSV4.1f Phase 7 W2.1-C + Phase 8 W2.3: Fused 24-TPC Gather + Vectorized Zero-Spill QMAN ECB Patcher!
// Replaces 1-TPC moe_plan + slow TPC f8_vmoe_up/dn with Zero-Bounce 4-stage MME W13_f8_t8 + W2_f8_t16 (w2_hilo)!
// Runs strictly in parallel with sh_swiglu -> mme_sh2 inside static/DB verify_post_attn (0 host patches, 0 flush_patches!).
// When cfg_u32[24] != 0 (grid = [E_loc / 2] = 24 TPCs on 8c, 50 items on 4c):
//   - wi < n_grp : is_w2=0 (W13 QMAN + exp_cnt/tw/sx + tok_em + even m rows of moe_x_exp)
//   - wi >= n_grp: is_w2=1 (W2  QMAN + odd m rows of moe_x_exp)
// All stores are strictly 256B-aligned and disjoint across TPCs (0 cacheline sharing, 0 VLM spills!).
//
// Tensors (TPC dim 0 fastest):
//   0: x_fp8       u8  [H=2560, 2*T]          (Hi+Lo FP8_143 from mega_mhc_f8)
//   1: x_scale     f32 [64, T]                (lane 0 = input scale)
//   2: idx_local   i32 [J=6, T]               (local expert id 0..E_loc-1, or <0 if remote)
//   3: top_w       f32 [J=6, T]               (routing weight)
//   4: moe_x_exp   u8  [H=2560, m_cap, E_loc] (per-expert gathered FP8_143 activations)
//   5: exp_cnt     i32 [64, E_loc]            (lane 0..63 = active hit count for local expert e)
//   6: exp_tw      f32 [256, E_loc]           (lane m = top_w for hit m)
//   7: exp_sx      f32 [256, E_loc]           (lane m = x_scale for hit m)
//   8: tok_em      i32 [64, J=6, T]           (lane 0..63 = (e << 8) | m for local hits)
//   9: code_u32    i32 [total_u32]            (256B-aligned RW HBM holding 4-stage w13_a, w13_b, w2_a, w2_b ECBs)
//  10: cfg_u32     i32 [32]                   ([0..7]=off_{w13a0..w2b1}, [8..19]=a/c/act/y2 base+stride,
//                                              [20]=w13_stride, [21]=w2_stride, [22]=e_half, [23]=e_loc, [24]=split2)
//  11: layer_w_u32 i32 [4, 40]                ({w13_lo, w13_hi, w2_lo, w2_hi} for layer l=0..39)
//  12: exp_meta    i32 [384]                  (writes e_base = layer_idx * e_loc at [256..319])
// Index space: [E_loc / 2] (when cfg_u32[24]!=0) or [E_loc / 4] (legacy). Param: layer_idx (0..39).
#include "g2m_math_gaudi2.h"

__local__ int gq_idx[96];         // <= 12 * 6 = 72 ints in SLM (loaded once per TPC!)
__local__ int gq_slot_orig[128];  // Phase 8 W3: compact slot -> original expert id (0..383) when cfg_u32[25] > 0 (e_loc <= 128 incl. EP4+EPLB=100!)
__local__ int gq_e2s[384];        // Phase 8 W3: O(1) direct map orig_e -> compact slot (only touched entries cleared!)
__local__ int gq_u_slot[128];     // Phase 8 W3: dense unique compact slot ids (<= n_uniq <= 128)
__local__ int gq_scnt[128];       // O(N) per-slot hit counter for exp_meta worklist packing (e_loc <= 128 incl. EP4+EPLB=100!)

static inline void copy_hilo_row(tensor x_fp8, tensor moe_x_exp, int H, int T, int t, int m, int idx) {
    int5 xch = {0, t, 0, 0, 0};
    int5 xcl = {0, T + t, 0, 0, 0};
    int5 och = {0, m << 1, idx, 0, 0};
    int5 ocl = {0, (m << 1) + 1, idx, 0, 0};
    int c = 0;
#pragma loop_unroll(1)
    for (; c + 512 <= H; c += 512) {
        xch[0] = c;       const uchar256 h0 = v_u8_ld_tnsr_b(xch, x_fp8);
        xcl[0] = c;       const uchar256 l0 = v_u8_ld_tnsr_b(xcl, x_fp8);
        xch[0] = c + 256; const uchar256 h1 = v_u8_ld_tnsr_b(xch, x_fp8);
        xcl[0] = c + 256; const uchar256 l1 = v_u8_ld_tnsr_b(xcl, x_fp8);
        och[0] = c;       v_u8_st_tnsr(och, moe_x_exp, h0);
        ocl[0] = c;       v_u8_st_tnsr(ocl, moe_x_exp, l0);
        och[0] = c + 256; v_u8_st_tnsr(och, moe_x_exp, h1);
        ocl[0] = c + 256; v_u8_st_tnsr(ocl, moe_x_exp, l1);
    }
    for (; c < H; c += 256) {
        xch[0] = c; xcl[0] = c;
        och[0] = c; ocl[0] = c;
        v_u8_st_tnsr(och, moe_x_exp, v_u8_ld_tnsr_b(xch, x_fp8));
        v_u8_st_tnsr(ocl, moe_x_exp, v_u8_ld_tnsr_b(xcl, x_fp8));
    }
}

void main(tensor x_fp8, tensor x_scale, tensor idx_local, tensor top_w,
          tensor moe_x_exp, tensor exp_cnt, tensor exp_tw, tensor exp_sx, tensor tok_em,
          tensor code_u32, tensor cfg_u32, tensor layer_w_u32, tensor exp_meta,
          int layer_idx)
{
    const int5 st = get_index_space_offset();
    const int5 en = st + get_index_space_size();
    if (st[0] >= en[0]) return;

    int5 cc = {22, 0, 0, 0, 0};
    const int e_half = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
    cc[0] = 23;
    const int e_loc_cfg = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
    const int e_loc = (e_loc_cfg > 0) ? e_loc_cfg : (e_half << 1);
    cc[0] = 24;
    const int split2 = (s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32)) != 0) ? 1 : 0;
    cc[0] = 25;
    const int tp_orig_eloc = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
    const int n_hg = e_half >> 2;
    const int n_grp = e_loc >> 2;
    const int H = get_dim_size(x_fp8, 0);
    const int J = get_dim_size(idx_local, 0);
    const int T = get_dim_size(idx_local, 1);
    const int m_cap_half = get_dim_size(moe_x_exp, 1) >> 1;

    // Cache idx_local[J, T] once in SLM (only <= 72 ints)
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < J; ++k) {
            int5 ic = {k, t, 0, 0, 0};
            gq_idx[t * J + k] = s_i32_ld_g((__global__ int*)gen_addr(ic, idx_local));
        }
    }

    // Phase 8 W3: O(N) deterministic round-robin compact-slot remapping across ALL n_hg groups in A & B!
    // Clears only the <=72 touched entries in gq_e2s[384] -> strictly O(N) with zero nested search loops!
    int n_uniq = 0;
    if (tp_orig_eloc > 0) {
        const int n_tot_tp = T * J;
#pragma loop_unroll(1)
        for (int i = 0; i < n_tot_tp; ++i) {
            const int o = gq_idx[i];
            if (o >= 0 && o < 384) gq_e2s[o] = -1;
        }
        int ga = 0, sa = 0, gb = 0, sb = 0;
#pragma loop_unroll(1)
        for (int i = 0; i < n_tot_tp; ++i) {
            const int orig = gq_idx[i];
            if (orig < 0 || orig >= tp_orig_eloc) {
                gq_idx[i] = -1;
                continue;
            }
            int found = gq_e2s[orig];
            if (found < 0 && n_uniq < e_loc) {
                const int u = n_uniq++;
                if ((u & 1) == 0) {
                    found = (ga << 2) + sa;
                    if (++ga == n_hg) { ga = 0; ++sa; }
                } else {
                    found = e_half + (gb << 2) + sb;
                    if (++gb == n_hg) { gb = 0; ++sb; }
                }
                gq_e2s[orig] = found;
                gq_u_slot[u] = found;
                gq_slot_orig[found] = orig;
            }
            gq_idx[i] = found;
        }
    }

    const int64 lanes = (int64)read_lane_id_4b_b();
    const int wi_lim = split2 ? (n_grp << 1) : n_grp;
    const int meta_wi_a = wi_lim - 1;  // Lightest TPC packs exp_meta[0..255]
    const int meta_wi_b = (wi_lim >= 2) ? (wi_lim - 2) : 0;  // 2nd lightest TPC packs exp_meta[256..447] in parallel!

    if (st[0] <= meta_wi_b && meta_wi_b < en[0]) {
        int5 mc = {256, 0, 0, 0, 0};
        const int eb_orig = (tp_orig_eloc > 0) ? (layer_idx * tp_orig_eloc) : (layer_idx * e_loc);
        v_i32_st_tnsr(mc, exp_meta, (int64)eb_orig);
        if (tp_orig_eloc > 0) {
            int64 vg0 = (int64)0;
            int64 vg1 = (int64)0;
#pragma loop_unroll(1)
            for (int u = 0; u < n_uniq; ++u) {
                const int s = gq_u_slot[u];
                const int ge = eb_orig + gq_slot_orig[s];
                if (s < 64) vg0 = v_i32_sel_eq_i32_b(lanes, s, ge, vg0);
                else        vg1 = v_i32_sel_eq_i32_b(lanes, s - 64, ge, vg1);
            }
            mc[0] = 320; v_i32_st_tnsr(mc, exp_meta, vg0);
            if (e_loc > 64) {
                mc[0] = 384; v_i32_st_tnsr(mc, exp_meta, vg1);
            }
        }
    }

    if (st[0] <= meta_wi_a && meta_wi_a < en[0]) {
        // Phase 8 W2.2: O(N) compact active (e_sub << 8 | m) worklists into exp_meta[0..127] & [128..255]!
        for (int s = 0; s < e_loc; ++s) gq_scnt[s] = 0;
        int64 va0 = (int64)(-1), va1 = (int64)(-1), vb0 = (int64)(-1), vb1 = (int64)(-1);
        int na = 0, nb = 0;
        const int n_tot = T * J;
#pragma loop_unroll(1)
        for (int i = 0; i < n_tot; ++i) {
            const int idx = gq_idx[i];
            if (idx < 0 || idx >= e_loc) continue;
            const int m = gq_scnt[idx]++;
            if (m >= m_cap_half) continue;
            if (idx < e_half) {
                const int val = (idx << 8) | m;
                if (na < 64) va0 = v_i32_sel_eq_i32_b(lanes, na, val, va0);
                else if (na < 128) va1 = v_i32_sel_eq_i32_b(lanes, na - 64, val, va1);
                ++na;
            } else {
                const int val = ((idx - e_half) << 8) | m;
                if (nb < 64) vb0 = v_i32_sel_eq_i32_b(lanes, nb, val, vb0);
                else if (nb < 128) vb1 = v_i32_sel_eq_i32_b(lanes, nb - 64, val, vb1);
                ++nb;
            }
        }
        int5 mc = {0, 0, 0, 0, 0};
        v_i32_st_tnsr(mc, exp_meta, va0);
        mc[0] = 64;  v_i32_st_tnsr(mc, exp_meta, va1);
        mc[0] = 128; v_i32_st_tnsr(mc, exp_meta, vb0);
        mc[0] = 192; v_i32_st_tnsr(mc, exp_meta, vb1);
    }

    const int kNopW0  = 0;
    const int kNopW1  = (int)0x8a000000u;
    const int kBulkW0 = 4;
    const int kBulkW1 = (int)0x82b00800u;
    const int kExecW0 = 0x3ff;
    const int kExecW1 = (int)0x81b00400u;

    const int64 lane_mod16 = lanes & 15;
    const int64 lane_slot  = lanes >> 4;
    const int64 v_nop = v_i32_sel_eq_i32_b(lanes & 1, 0, kNopW0, kNopW1);

    for (int wi = st[0]; wi < en[0]; ++wi) {
        if (wi >= wi_lim) continue;
        const int role = split2 ? ((wi >= n_grp) ? 1 : 0) : -1;  // -1=both, 0=W13+meta+even, 1=W2+odd
        const int grp  = (role == 1) ? (wi - n_grp) : wi;
        const int e0 = grp << 2;
        const int h_idx = (grp >= n_hg) ? 1 : 0;
        const int g_in_h = h_idx ? (grp - n_hg) : grp;

        int cnt0 = 0, cnt1 = 0, cnt2 = 0, cnt3 = 0;
        float64 v_tw0 = 0.0f, v_tw1 = 0.0f, v_tw2 = 0.0f, v_tw3 = 0.0f;
        float64 v_sx0 = 0.0f, v_sx1 = 0.0f, v_sx2 = 0.0f, v_sx3 = 0.0f;

        for (int t = 0; t < T; ++t) {
            int5 sxc = {0, t, 0, 0, 0};
            float sx_t = 0.0f;
            int loaded_sx = 0;
            const int tb = t * J;
            for (int k = 0; k < J; ++k) {
                const int idx = gq_idx[tb + k];
                if (idx < e0 || idx >= e0 + 4) continue;
                const int s = idx - e0;
                int m = 0;
                if (s == 0)      m = cnt0++;
                else if (s == 1) m = cnt1++;
                else if (s == 2) m = cnt2++;
                else             m = cnt3++;
                if (m >= m_cap_half) continue;

                // Split moe_x_exp copy 50/50 across role 0 and role 1 using (s + m) & 1 so cnt==1 rows balance!
                if (role < 0 || (((s + m) & 1) == role)) {
                    copy_hilo_row(x_fp8, moe_x_exp, H, T, t, m, idx);
                }

                if (role <= 0) {
                    if (!loaded_sx) {
                        sx_t = s_f32_ld_g((__global__ float*)gen_addr(sxc, x_scale));
                        loaded_sx = 1;
                    }
                    int5 ic = {k, t, 0, 0, 0};
                    const float tw = s_f32_ld_g((__global__ float*)gen_addr(ic, top_w));

                    int5 tmc = {0, k, t, 0, 0};
                    v_i32_st_tnsr(tmc, tok_em, (int64)((idx << 8) | m));

                    if (s == 0) {
                        v_tw0 = v_f32_sel_eq_i32_b(lanes, m, tw, v_tw0);
                        v_sx0 = v_f32_sel_eq_i32_b(lanes, m, sx_t, v_sx0);
                    } else if (s == 1) {
                        v_tw1 = v_f32_sel_eq_i32_b(lanes, m, tw, v_tw1);
                        v_sx1 = v_f32_sel_eq_i32_b(lanes, m, sx_t, v_sx1);
                    } else if (s == 2) {
                        v_tw2 = v_f32_sel_eq_i32_b(lanes, m, tw, v_tw2);
                        v_sx2 = v_f32_sel_eq_i32_b(lanes, m, sx_t, v_sx2);
                    } else {
                        v_tw3 = v_f32_sel_eq_i32_b(lanes, m, tw, v_tw3);
                        v_sx3 = v_f32_sel_eq_i32_b(lanes, m, sx_t, v_sx3);
                    }
                }
            }
        }

        if (role <= 0) {
            int5 ec = {0, e0, 0, 0, 0};
            ec[1] = e0 + 0; v_i32_st_tnsr(ec, exp_cnt, (int64)cnt0);
            if (cnt0 > 0) { v_f32_st_tnsr(ec, exp_tw, v_tw0); v_f32_st_tnsr(ec, exp_sx, v_sx0); }
            ec[1] = e0 + 1; v_i32_st_tnsr(ec, exp_cnt, (int64)cnt1);
            if (cnt1 > 0) { v_f32_st_tnsr(ec, exp_tw, v_tw1); v_f32_st_tnsr(ec, exp_sx, v_sx1); }
            ec[1] = e0 + 2; v_i32_st_tnsr(ec, exp_cnt, (int64)cnt2);
            if (cnt2 > 0) { v_f32_st_tnsr(ec, exp_tw, v_tw2); v_f32_st_tnsr(ec, exp_sx, v_sx2); }
            ec[1] = e0 + 3; v_i32_st_tnsr(ec, exp_cnt, (int64)cnt3);
            if (cnt3 > 0) { v_f32_st_tnsr(ec, exp_tw, v_tw3); v_f32_st_tnsr(ec, exp_sx, v_sx3); }
        }

        const int grp_off = g_in_h << 6;
        const int w2_beg = (role == 1) ? 1 : 0;
        const int w2_end = (role == 0) ? 1 : 2;
        for (int is_w2 = w2_beg; is_w2 < w2_end; ++is_w2) {
            const int cfg_a = is_w2 ? 14 : 8;
            const int cfg_c = is_w2 ? 17 : 11;
            const int cfg_b_st = is_w2 ? 21 : 20;
            const int lw_off = is_w2 ? 2 : 0;
            const int off_idx = ((is_w2 << 1) | h_idx) << 1;

            cc[0] = cfg_a + 0; const unsigned int ua_lo = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
            cc[0] = cfg_a + 1; const unsigned int ua_hi = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
            cc[0] = cfg_a + 2; const unsigned int a_str = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
            cc[0] = cfg_c + 0; const unsigned int uc_lo = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
            cc[0] = cfg_c + 1; const unsigned int uc_hi = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
            cc[0] = cfg_c + 2; const unsigned int c_str = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
            cc[0] = cfg_b_st;  const unsigned int b_str = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));

            int5 lwc = {lw_off + 0, layer_idx, 0, 0, 0};
            const unsigned int ub_lo = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(lwc, layer_w_u32));
            lwc[0] = lw_off + 1;
            const unsigned int ub_hi = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(lwc, layer_w_u32));

            cc[0] = off_idx + 0; const int off0 = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
            cc[0] = off_idx + 1; const int off1 = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));

            int64 vout = v_nop;
            for (int s = 0; s < 4; ++s) {
                const int cnt = (s == 0) ? cnt0 : ((s == 1) ? cnt1 : ((s == 2) ? cnt2 : cnt3));
                if (cnt <= 0) continue;
                const int e = e0 + s;
                const int w_e = (tp_orig_eloc > 0) ? gq_slot_orig[e] : e;
                const unsigned int da = (unsigned int)e * a_str;
                const unsigned int db = (unsigned int)w_e * b_str;
                const unsigned int dc = (unsigned int)e * c_str;
                const unsigned int ra_lo = ua_lo + da;
                const unsigned int ra_hi = ua_hi + ((ra_lo < ua_lo) ? 1u : 0u);
                const unsigned int rb_lo = ub_lo + db;
                const unsigned int rb_hi = ub_hi + ((rb_lo < ub_lo) ? 1u : 0u);
                const unsigned int rc_lo = uc_lo + dc;
                const unsigned int rc_hi = uc_hi + ((rc_lo < uc_lo) ? 1u : 0u);

                int64 vs = v_nop;
                vs = v_i32_sel_eq_i32_b(lane_mod16, 0,  kBulkW0, vs);
                vs = v_i32_sel_eq_i32_b(lane_mod16, 1,  kBulkW1, vs);
                vs = v_i32_sel_eq_i32_b(lane_mod16, 2,  0, vs);
                vs = v_i32_sel_eq_i32_b(lane_mod16, 3,  0, vs);
                vs = v_i32_sel_eq_i32_b(lane_mod16, 4,  (int)rc_lo, vs);
                vs = v_i32_sel_eq_i32_b(lane_mod16, 5,  (int)rc_hi, vs);
                vs = v_i32_sel_eq_i32_b(lane_mod16, 6,  (int)ra_lo, vs);
                vs = v_i32_sel_eq_i32_b(lane_mod16, 7,  (int)ra_hi, vs);
                vs = v_i32_sel_eq_i32_b(lane_mod16, 8,  (int)rb_lo, vs);
                vs = v_i32_sel_eq_i32_b(lane_mod16, 9,  (int)rb_hi, vs);
                vs = v_i32_sel_eq_i32_b(lane_mod16, 12, kExecW0, vs);
                vs = v_i32_sel_eq_i32_b(lane_mod16, 13, kExecW1, vs);
                vout = v_i32_sel_eq_i32_b(lane_slot, s, vs, vout);
            }

            int5 qoc = {off0 + grp_off, 0, 0, 0, 0};
            v_i32_st_tnsr(qoc, code_u32, vout);
            qoc[0] = off1 + grp_off;
            v_i32_st_tnsr(qoc, code_u32, vout);
        }
    }
}
