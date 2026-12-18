// DSV4.1f Phase 8 W3.2 24-TPC Zero-Bounce C1 Full TP4-MoE SRAM Pack + Gather + QMAN Batch Writer!
// Eliminates ALL host round-trips AND ALL overflow on 4c 128K C1 (k_sram=36 for K=6, 48 for K=8 -> 0% overflow!):
//   - O(1) SLM dedup of idx_local[6, T] over 384 experts -> deterministic compact slots k = 0..n_act-1.
//   - All 24 TPCs copy FP8 x_exp rows, write exp_cnt/tw/sx/tok_em, and emit MME W13 (4e/batch) & W2 (8e/batch)
//     QMAN execute packets (real GEMM for k < n_act, QMAN NOP for k >= n_act -> 0 us wasted on empty slots!).
//   - 0 VLM spills, 0 scalar st_g, 100% 256B-cacheline-disjoint stores across all 24 TPCs!
//
// Tensors (TPC dim 0 fastest):
//   0:  x_glob_fp8 u8  [5120, T]
//   1:  idx_local  i32 [6, T]
//   2:  top_w      f32 [6, T]
//   3:  x_scale    f32 [64, T]
//   4:  tok_active i32 [T]
//   5:  x_exp      u8  [5120, 8, k_sram]
//   6:  exp_cnt    i32 [64, k_sram]
//   7:  exp_tw     f32 [256, k_sram]
//   8:  exp_sx     f32 [256, k_sram]
//   9:  tok_em     i32 [64, 6, T]
//   10: exp_meta   i32 [128, 2]           (row 0: l_off + e_k or -1; row 1: k or -1)
//   11: code_u32   i32 [QMAN_U32]         (QMAN code buffer initialized by DirectDynMmeSet::init_device_stage)
//   12: cfg_u32    i32 [64]               (static stage offsets & base addresses)
// Index space: [24]. Params: l_off ((l - c1_sram_l0) * 384), use_tok_active (0 or 1).
#include "g2m_math_gaudi2.h"

__local__ int tp4_e2s[384];
__local__ int tp4_uniq_e[64];
__local__ int tp4_uniq_cnt[64];
__local__ int tp4_hit_k[64];
__local__ int tp4_hit_m[64];
__local__ int tp4_hit_t[64];
__local__ int tp4_hit_j[64];
__local__ int tp4_slot_tj[64 * 8];

static inline void copy_fp8_row_tp4(int t, int m, int k, int nk, tensor x_glob_fp8, tensor x_exp) {
    int5 xc = {0, t, 0, 0, 0};
    int5 oc = {0, m, k, 0, 0};
#pragma loop_unroll(1)
    for (int kb = 0; kb < nk; kb += 4) {
        const int k0 = kb << 8;
        xc[0] = k0;       const uchar256 v0 = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
        xc[0] = k0 + 256; const uchar256 v1 = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
        xc[0] = k0 + 512; const uchar256 v2 = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
        xc[0] = k0 + 768; const uchar256 v3 = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
        oc[0] = k0;       v_u8_st_tnsr(oc, x_exp, v0);
        oc[0] = k0 + 256; v_u8_st_tnsr(oc, x_exp, v1);
        oc[0] = k0 + 512; v_u8_st_tnsr(oc, x_exp, v2);
        oc[0] = k0 + 768; v_u8_st_tnsr(oc, x_exp, v3);
    }
}

void main(tensor x_glob_fp8, tensor idx_local, tensor top_w, tensor x_scale, tensor tok_active,
          tensor x_exp, tensor exp_cnt, tensor exp_tw, tensor exp_sx, tensor tok_em,
          tensor exp_meta, tensor code_u32, tensor cfg_u32,
          int l_off, int use_tok_active)
{
    const int5 st = get_index_space_offset();
    const int5 en = st + get_index_space_size();
    const int J = get_dim_size(idx_local, 0);         // 6
    const int T = get_dim_size(idx_local, 1);         // 6 or 8
    const int NK = get_dim_size(x_glob_fp8, 0) >> 8;  // 20

    int5 cc = {60, 0, 0, 0, 0};
    const int k_sram = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));  // 36 or 48
    cc[0] = 53; const int n_b13 = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));  // 9 or 12
    cc[0] = 59; const int n_b2  = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));  // 5 or 6

    // 1. O(1) SLM dedup over 384 experts (all 24 TPCs build identical compact list k = 0..n_act-1).
    for (int e = 0; e < 384; ++e) tp4_e2s[e] = -1;
    int n_act = 0;
    int n_hits = 0;
#pragma loop_unroll(1)
    for (int t = 0; t < T; ++t) {
        if (use_tok_active) {
            int5 tac = {t, 0, 0, 0, 0};
            if (s_i32_ld_g((__global__ int*)gen_addr(tac, tok_active)) == 0) continue;
        }
        for (int j = 0; j < J; ++j) {
            int5 ic = {j, t, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx_local));
            if (e < 0 || e >= 384) continue;
            int k = tp4_e2s[e];
            if (k < 0) {
                if (n_act >= k_sram) continue;
                k = n_act++;
                tp4_e2s[e] = k;
                tp4_uniq_e[k] = e;
                tp4_uniq_cnt[k] = 0;
            }
            const int m = tp4_uniq_cnt[k];
            if (m < 8 && n_hits < 64) {
                tp4_uniq_cnt[k] = m + 1;
                tp4_slot_tj[(k << 3) + m] = (t << 3) | j;
                tp4_hit_k[n_hits] = k;
                tp4_hit_m[n_hits] = m;
                tp4_hit_t[n_hits] = t;
                tp4_hit_j[n_hits] = j;
                ++n_hits;
            }
        }
    }

    const int64 lanes = (int64)read_lane_id_4b_b();
    const int64 neg1_v = (int64)(-1);
    const int kNopW0  = 0;
    const int kNopW1  = (int)0x8a000000u;
    const int kBulkW0 = 4;
    const int kBulkW1 = (int)0x82b00800u;
    const int kExecW0 = 0x3ff;
    const int kExecW1 = (int)0x81b00400u;
    const int64 lane_mod16 = lanes & 15;
    const int64 lane_slot  = lanes >> 4;
    const int64 v_nop = v_i32_sel_eq_i32_b(lanes & 1, 0, kNopW0, kNopW1);

    for (int tid = st[0]; tid < en[0]; ++tid) {
        // 2. TPC 0 writes compact exp_meta[0..63, 0/1] in 2 vector stores (0 cacheline contention!).
        if (tid == 0) {
            int64 vm0 = neg1_v;
            int64 vm1 = neg1_v;
            for (int k = 0; k < n_act; ++k) {
                vm0 = v_i32_sel_eq_i32_b(lanes, k, l_off + tp4_uniq_e[k], vm0);
                vm1 = v_i32_sel_eq_i32_b(lanes, k, k, vm1);
            }
            int5 mc0 = {0, 0, 0, 0, 0};
            int5 mc1 = {0, 1, 0, 0, 0};
            v_i32_st_tnsr(mc0, exp_meta, vm0);
            v_i32_st_tnsr(mc1, exp_meta, vm1);
        }

        // 3. Zero tok_em for any inactive/padded tokens.
        if (use_tok_active && tid < T) {
            int5 tac = {tid, 0, 0, 0, 0};
            if (s_i32_ld_g((__global__ int*)gen_addr(tac, tok_active)) == 0) {
                for (int j = 0; j < J; ++j) {
                    int5 tmc = {0, j, tid, 0, 0};
                    v_i32_st_tnsr(tmc, tok_em, neg1_v);
                }
            }
        }

        // 4. Parallel across all 24 TPCs: copy FP8 x_exp rows & write tok_em (100% cacheline-disjoint!).
        for (int h = tid; h < n_hits; h += 24) {
            const int k = tp4_hit_k[h];
            const int m = tp4_hit_m[h];
            const int t = tp4_hit_t[h];
            const int j = tp4_hit_j[h];
            int5 tmc = {0, j, t, 0, 0};
            v_i32_st_tnsr(tmc, tok_em, (int64)((k << 8) | m));
            copy_fp8_row_tp4(t, m, k, NK, x_glob_fp8, x_exp);
        }

        // 5. Parallel across all 24 TPCs: exp_cnt, exp_tw, exp_sx per compact slot k (256B/1024B disjoint!).
        for (int k = tid; k < k_sram; k += 24) {
            int5 ec = {0, k, 0, 0, 0};
            if (k >= n_act) {
                v_i32_st_tnsr(ec, exp_cnt, (int64)0);
            } else {
                const int cnt = tp4_uniq_cnt[k];
                v_i32_st_tnsr(ec, exp_cnt, (int64)cnt);
                float64 v_tw = (float64)0.0f;
                float64 v_sx = (float64)0.0f;
                for (int m = 0; m < cnt; ++m) {
                    const int tj = tp4_slot_tj[(k << 3) + m];
                    const int t = tj >> 3;
                    const int j = tj & 7;
                    int5 wc = {j, t, 0, 0, 0};
                    const float tw = s_f32_ld_g((__global__ float*)gen_addr(wc, top_w));
                    int5 sxc = {0, t, 0, 0, 0};
                    const float sx = s_f32_ld_g((__global__ float*)gen_addr(sxc, x_scale));
                    v_tw = v_f32_sel_eq_i32_b(lanes, m, tw, v_tw);
                    v_sx = v_f32_sel_eq_i32_b(lanes, m, sx, v_sx);
                }
                v_f32_st_tnsr(ec, exp_tw, v_tw);
                v_f32_st_tnsr(ec, exp_sx, v_sx);
            }
        }

        // 6. Parallel QMAN write for W13 batches (b = 0..n_b13-1, 4 slots per batch -> 1x 256B store/engine!).
        cc[0] = 36; const unsigned int x_lo   = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
        cc[0] = 37; const unsigned int x_hi   = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
        cc[0] = 38; const unsigned int x_str  = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
        cc[0] = 39; const unsigned int y13_lo = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
        cc[0] = 40; const unsigned int y13_hi = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
        cc[0] = 41; const unsigned int y13_st = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
        cc[0] = 50; const unsigned int w13_st = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));

        for (int b = tid; b < n_b13; b += 24) {
            const int buf = b & 1;
            cc[0] = buf ? 51 : 48; const unsigned int sb_lo = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
            cc[0] = buf ? 52 : 49; const unsigned int sb_hi = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
            int64 vout = v_nop;
            for (int s = 0; s < 4; ++s) {
                const int k = (b << 2) + s;
                if (k >= n_act) continue;
                const unsigned int da = (unsigned int)k * x_str;
                const unsigned int db = (unsigned int)s * w13_st;
                const unsigned int dc = (unsigned int)k * y13_st;
                const unsigned int ra_lo = x_lo + da;   const unsigned int ra_hi = x_hi + ((ra_lo < x_lo) ? 1u : 0u);
                const unsigned int rb_lo = sb_lo + db;  const unsigned int rb_hi = sb_hi + ((rb_lo < sb_lo) ? 1u : 0u);
                const unsigned int rc_lo = y13_lo + dc; const unsigned int rc_hi = y13_hi + ((rc_lo < y13_lo) ? 1u : 0u);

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
            cc[0] = b;      const int off0 = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
            cc[0] = 12 + b; const int off1 = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
            int5 qoc = {off0, 0, 0, 0, 0}; v_i32_st_tnsr(qoc, code_u32, vout);
            qoc[0] = off1;                 v_i32_st_tnsr(qoc, code_u32, vout);
        }

        // 7. Parallel QMAN write for W2 batches (p = 0..n_b2-1, 8 slots = 2x 4-slot 256B stores/engine!).
        cc[0] = 42; const unsigned int a_lo  = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
        cc[0] = 43; const unsigned int a_hi  = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
        cc[0] = 44; const unsigned int a_str = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
        cc[0] = 45; const unsigned int y2_lo = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
        cc[0] = 46; const unsigned int y2_hi = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
        cc[0] = 47; const unsigned int y2_st = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
        cc[0] = 56; const unsigned int w2_st = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));

        const int n_w2_grp = n_b2 << 1;
        for (int g = tid; g < n_w2_grp; g += 24) {
            const int p = g >> 1;
            const int hi4 = g & 1;
            const int buf = p & 1;
            cc[0] = buf ? 57 : 54; const unsigned int sb_lo = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
            cc[0] = buf ? 58 : 55; const unsigned int sb_hi = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
            int64 vout = v_nop;
            for (int s = 0; s < 4; ++s) {
                const int s8 = (hi4 << 2) + s;
                const int k = (p << 3) + s8;
                if (k >= n_act) continue;
                const unsigned int da = (unsigned int)k * a_str;
                const unsigned int db = (unsigned int)s8 * w2_st;
                const unsigned int dc = (unsigned int)k * y2_st;
                const unsigned int ra_lo = a_lo + da;  const unsigned int ra_hi = a_hi + ((ra_lo < a_lo) ? 1u : 0u);
                const unsigned int rb_lo = sb_lo + db; const unsigned int rb_hi = sb_hi + ((rb_lo < sb_lo) ? 1u : 0u);
                const unsigned int rc_lo = y2_lo + dc; const unsigned int rc_hi = y2_hi + ((rc_lo < y2_lo) ? 1u : 0u);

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
            cc[0] = 24 + p; const int off0 = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
            cc[0] = 30 + p; const int off1 = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
            const int h_off = hi4 << 6;
            int5 qoc = {off0 + h_off, 0, 0, 0, 0}; v_i32_st_tnsr(qoc, code_u32, vout);
            qoc[0] = off1 + h_off;                 v_i32_st_tnsr(qoc, code_u32, vout);
        }
    }
}
