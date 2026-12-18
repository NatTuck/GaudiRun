// DSV4.1f Ultra-Fast 24-TPC 2-Phase SLM-Buffered Pair-Expert Gather for Zero-Dequant Direct MME Routed MoE (m_cap <= 256!).
// Phase 1: Tiny L0 I-cache-resident branchless-skip scan of idx_local into 2 KiB SLM hit_tj0/hit_tj1 arrays
//          (eliminates 12x inlined copy_fp8_row code bloat that thrashed the 32 KiB TPC I-cache!).
// Phase 2: Single non-duplicated copy_fp8_row loop over only the matched tokens (~1.5% of entries!).
// Stores capped cnt (<= m_cap) in exp_cnt lane 0 and true uncapped raw_cnt in exp_cnt lane 1 for overflow detection!
//
// Tensors (TPC dim 0 fastest):
//   x_glob_fp8 u8   [K, TG]              (K = 5120, already natural FP8_152!)
//   idx_local  i32  [J * TG]             (1D flattened [J, TG]; J = 6 or 3)
//   top_w      f32  [J * TG]             (1D flattened [J, TG])
//   x_exp      u8   [K, M_cap, E_slice]  (natural FP8_152 rows for Direct MME)
//   exp_cnt    i32  [64, E_slice]        (lane 0 = min(raw_cnt, m_cap), lane 1 = raw_cnt)
//   exp_tw     f32  [256, E_slice]       (lane m = top_w for expert e slot m; M_cap <= 256)
//   tok_em     i32  [64, J, TG]          (lane 0..63 = (e_glob << 8) | m for active local (j, t), -1 on overflow)
// Index space: [E_slice] split across 24 TPCs. Params: m_cap_cfg (m_cap | (e_offset << 16)).
#include "g2m_math_gaudi2.h"

__local__ int hit_tj0[256];
__local__ int hit_tj1[256];

static inline void copy_fp8_row(int t, int cnt, int e, int NK, tensor x_glob_fp8, tensor x_exp) {
    int5 xc = {0, t, 0, 0, 0};
    int5 oc = {0, cnt, e, 0, 0};
    int kb = 0;
#pragma loop_unroll(1)
    for (; kb + 4 <= NK; kb += 4) {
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
    for (; kb < NK; ++kb) {
        const int k0 = kb << 8;
        xc[0] = k0;
        oc[0] = k0;
        v_u8_st_tnsr(oc, x_exp, v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS));
    }
}

#define SCAN_HIT(LE_VAL, J_IDX) do { \
    const int _le = (LE_VAL); \
    if (_le == e0g) { \
        if (raw_cnt0 < m_cap) { \
            hit_tj0[raw_cnt0] = (t << 4) | (J_IDX); \
        } else { \
            int5 _tmc = {0, (J_IDX), t, 0, 0}; \
            v_i32_st_tnsr(_tmc, tok_em, (int64)(-1)); \
        } \
        ++raw_cnt0; \
    } else if (_le == e1g) { \
        if (raw_cnt1 < m_cap) { \
            hit_tj1[raw_cnt1] = (t << 4) | (J_IDX); \
        } else { \
            int5 _tmc = {0, (J_IDX), t, 0, 0}; \
            v_i32_st_tnsr(_tmc, tok_em, (int64)(-1)); \
        } \
        ++raw_cnt1; \
    } \
} while (0)

void main(tensor x_glob_fp8, tensor idx_local, tensor top_w, tensor x_exp, tensor exp_cnt, tensor exp_tw, tensor tok_em, int m_cap_cfg)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;
    const int m_cap = m_cap_cfg & 0xffff;
    const int e_off = (m_cap_cfg >> 16) & 0xffff;
    const int K = get_dim_size(x_glob_fp8, 0);
    const int TG = get_dim_size(x_glob_fp8, 1);
    const int tot = get_dim_size(idx_local, 0);
    const int JJ = tot / TG;
    const int NK = K >> 8;
    const int64 lanes0 = (int64)read_lane_id_4b_b();
    const int64 lanes1 = lanes0 + 64;
    const int64 lanes2 = lanes0 + 128;
    const int64 lanes3 = lanes0 + 192;

    for (int e0 = start[0]; e0 < end[0]; e0 += 2) {
        const int has_e1 = (e0 + 1 < end[0]);
        const int e0g = e_off + e0;
        const int e1 = e0 + 1;
        const int e1g = has_e1 ? (e_off + e1) : -2;
        int raw_cnt0 = 0, raw_cnt1 = 0;

        // Phase 1: Tiny L0 I-cache-resident branchless-skip scan into SLM hit lists!
        if (JJ == 6) {
            int p = 0;
#pragma loop_unroll(1)
            for (int t = 0; t < TG; ++t, p += 6) {
                int5 c0 = {p + 0, 0, 0, 0, 0};
                int5 c1 = {p + 1, 0, 0, 0, 0};
                int5 c2 = {p + 2, 0, 0, 0, 0};
                int5 c3 = {p + 3, 0, 0, 0, 0};
                int5 c4 = {p + 4, 0, 0, 0, 0};
                int5 c5 = {p + 5, 0, 0, 0, 0};
                const int l0 = s_i32_ld_g((__global__ int*)gen_addr(c0, idx_local));
                const int l1 = s_i32_ld_g((__global__ int*)gen_addr(c1, idx_local));
                const int l2 = s_i32_ld_g((__global__ int*)gen_addr(c2, idx_local));
                const int l3 = s_i32_ld_g((__global__ int*)gen_addr(c3, idx_local));
                const int l4 = s_i32_ld_g((__global__ int*)gen_addr(c4, idx_local));
                const int l5 = s_i32_ld_g((__global__ int*)gen_addr(c5, idx_local));
                if ((l0 & l1 & l2 & l3 & l4 & l5) < 0) continue;
                const int any = (l0 == e0g) | (l0 == e1g) | (l1 == e0g) | (l1 == e1g) |
                                (l2 == e0g) | (l2 == e1g) | (l3 == e0g) | (l3 == e1g) |
                                (l4 == e0g) | (l4 == e1g) | (l5 == e0g) | (l5 == e1g);
                if (!any) continue;
                SCAN_HIT(l0, 0);
                SCAN_HIT(l1, 1);
                SCAN_HIT(l2, 2);
                SCAN_HIT(l3, 3);
                SCAN_HIT(l4, 4);
                SCAN_HIT(l5, 5);
            }
        } else if (JJ == 4) {
            int p = 0;
#pragma loop_unroll(1)
            for (int t = 0; t < TG; ++t, p += 4) {
                int5 c0 = {p + 0, 0, 0, 0, 0};
                int5 c1 = {p + 1, 0, 0, 0, 0};
                int5 c2 = {p + 2, 0, 0, 0, 0};
                int5 c3 = {p + 3, 0, 0, 0, 0};
                const int l0 = s_i32_ld_g((__global__ int*)gen_addr(c0, idx_local));
                const int l1 = s_i32_ld_g((__global__ int*)gen_addr(c1, idx_local));
                const int l2 = s_i32_ld_g((__global__ int*)gen_addr(c2, idx_local));
                const int l3 = s_i32_ld_g((__global__ int*)gen_addr(c3, idx_local));
                if ((l0 & l1 & l2 & l3) < 0) continue;
                const int any = (l0 == e0g) | (l0 == e1g) | (l1 == e0g) | (l1 == e1g) |
                                (l2 == e0g) | (l2 == e1g) | (l3 == e0g) | (l3 == e1g);
                if (!any) continue;
                SCAN_HIT(l0, 0);
                SCAN_HIT(l1, 1);
                SCAN_HIT(l2, 2);
                SCAN_HIT(l3, 3);
            }
        } else if (JJ == 3) {
            int p = 0;
#pragma loop_unroll(1)
            for (int t = 0; t < TG; ++t, p += 3) {
                int5 c0 = {p + 0, 0, 0, 0, 0};
                int5 c1 = {p + 1, 0, 0, 0, 0};
                int5 c2 = {p + 2, 0, 0, 0, 0};
                const int l0 = s_i32_ld_g((__global__ int*)gen_addr(c0, idx_local));
                const int l1 = s_i32_ld_g((__global__ int*)gen_addr(c1, idx_local));
                const int l2 = s_i32_ld_g((__global__ int*)gen_addr(c2, idx_local));
                if ((l0 & l1 & l2) < 0) continue;
                const int any = (l0 == e0g) | (l0 == e1g) | (l1 == e0g) | (l1 == e1g) |
                                (l2 == e0g) | (l2 == e1g);
                if (!any) continue;
                SCAN_HIT(l0, 0);
                SCAN_HIT(l1, 1);
                SCAN_HIT(l2, 2);
            }
        } else {
            int p = 0;
#pragma loop_unroll(1)
            for (int t = 0; t < TG; ++t) {
                for (int j = 0; j < JJ; ++j, ++p) {
                    int5 ic = {p, 0, 0, 0, 0};
                    const int le = s_i32_ld_g((__global__ int*)gen_addr(ic, idx_local));
                    SCAN_HIT(le, j);
                }
            }
        }

        // Phase 2: Single-copy emit loop for e0 (and e1 if present) — ZERO code duplication!
        const int n_pair = has_e1 ? 2 : 1;
        for (int pe = 0; pe < n_pair; ++pe) {
            const int el = (pe == 0) ? e0 : e1;
            const int eg = (pe == 0) ? e0g : e1g;
            const int rcnt = (pe == 0) ? raw_cnt0 : raw_cnt1;
            const int cnt = (rcnt < m_cap) ? rcnt : m_cap;
            float64 twa = (float64)0.0f, twb = (float64)0.0f, twc = (float64)0.0f, twd = (float64)0.0f;

#pragma loop_unroll(1)
            for (int m = 0; m < cnt; ++m) {
                const int tj = (pe == 0) ? hit_tj0[m] : hit_tj1[m];
                const int t = tj >> 4;
                const int j = tj & 15;
                int5 wc = {t * JJ + j, 0, 0, 0, 0};
                const float tw = s_f32_ld_g((__global__ float*)gen_addr(wc, top_w));
                twa = v_f32_sel_eq_i32_b(lanes0, m, tw, twa);
                if (m_cap > 64)  twb = v_f32_sel_eq_i32_b(lanes1, m, tw, twb);
                if (m_cap > 128) {
                    twc = v_f32_sel_eq_i32_b(lanes2, m, tw, twc);
                    twd = v_f32_sel_eq_i32_b(lanes3, m, tw, twd);
                }
                int5 tmc = {0, j, t, 0, 0};
                v_i32_st_tnsr(tmc, tok_em, (int64)((eg << 8) | m));
                copy_fp8_row(t, m, el, NK, x_glob_fp8, x_exp);
            }

            int5 cc = {0, el, 0, 0, 0};
            const int64 cv = v_i32_sel_eq_i32_b(lanes0, 1, rcnt, (int64)cnt);
            v_i32_st_tnsr(cc, exp_cnt, cv);
            v_f32_st_tnsr(cc, exp_tw, twa);
            if (m_cap > 64)  { cc[0] = 64;  v_f32_st_tnsr(cc, exp_tw, twb); }
            if (m_cap > 128) { cc[0] = 128; v_f32_st_tnsr(cc, exp_tw, twc); cc[0] = 192; v_f32_st_tnsr(cc, exp_tw, twd); }
        }
    }
}
