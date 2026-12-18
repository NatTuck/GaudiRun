// DSV4.1f Pre-AG Packet Packer & Post-AG Unpacker with DeepInfer EPLB (+R pow2 redundant experts)!
// Vectorized 256B tail pack (mode 0/2) & vectorized unpack (mode 1/3, mode 3 omits unused sram_hits for flat gather)!
//
// Tensors (TPC dim 0 fastest):
//   pkt_i32     i32 [1344, T]              (stride[0]=1, stride[1]=1344)
//   idx_glob    i32 [J, T]                 (mode 0/2 input; unused in mode 1/3)
//   idx_local   i32 [J, T]                 (mode 1/3 output)
//   top_w       i32 [J, T]                 (mode 0/2 input; mode 1/3 output; raw f32 bits)
//   sram_cnt    i32 [cnt_stride, 24]       (mode 1/3 output)
//   sram_hits   i32 [max_per_tpc, E_loc, 24] (mode 1 output; unused in mode 3)
//   hbm_cnt     i32 [cnt_stride, 24]       (mode 1/3 output for PDMA_RX -> Host)
//   x_scale_i32 i32 [64, T]                (mode 0/2 input lane 0; mode 1/3 output all lanes)
//   tok_active  i32 [T]                    (mode 0 active mask; unused in mode 1/2/3)
//   eplb_lut    i32 [384]                  (mode 1/3 rank-local packed EPLB LUT for this layer)
// Index space:
//   mode == 0 or 2: [T_loc]
//   mode == 1 or 3: [24]
// Params: mode (0, 1, 2, 3), jj (6), e_start (<0: decode-coalesce onto balanced (ge + (-e_start-1)) & rmask), e_loc.
#include "g2m_math_gaudi2.h"

__local__ int loc_cnt[128];
__local__ int loc_lut[384];

void main(tensor pkt_i32, tensor idx_glob, tensor idx_local, tensor top_w,
          tensor sram_cnt, tensor sram_hits, tensor hbm_cnt, tensor x_scale_i32,
          tensor tok_active, tensor eplb_lut, int mode, int jj, int e_start, int e_loc)
{
    const int identity_freeze = (e_start <= -1000000);
    const int home_base = identity_freeze ? (-1000000 - e_start) : 0;
    const int home_cnt = (e_loc >= 96) ? 96 : ((e_loc >= 48) ? 48 : 16);
    const int decode_coalesce = (!identity_freeze && e_start < 0);
    const int coal_bias = decode_coalesce ? (-e_start - 1) : 0;
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int64 lanes = (int64)read_lane_id_4b_b();

    if (mode == 0 || mode == 2) {
        const int check_act = (mode == 0);
        for (int t = start[0]; t < end[0]; ++t) {
            int act = 1;
            if (check_act) {
                int5 ac = {t, 0, 0, 0, 0};
                act = s_i32_ld_g((__global__ int*)gen_addr(ac, tok_active));
            }
            int5 ic = {0, t, 0, 0, 0};
            const int64 g_v = act ? v_i32_ld_tnsr_b(ic, idx_glob) : (int64)(-1);
            const int64 w_v = v_i32_ld_tnsr_b(ic, top_w);
            const int64 w_hi = v_i32_mov_group_b(w_v, 0xffffffff, 63, w_v);
            const int sb = s_i32_ld_g((__global__ int*)gen_addr(ic, x_scale_i32));
            int64 out_v = v_i32_sel_less_i32_b(lanes, 8, g_v, w_hi);
            out_v = v_i32_sel_eq_i32_b(lanes, 14, (int64)sb, out_v);
            int5 pc = {1280, t, 0, 0, 0};
            v_i32_st_tnsr(pc, pkt_i32, out_v);
        }
        return;
    }

    // Mode 1 or 3: preload eplb_lut[384] into 1-cycle SLM once per TPC (skip when identity_freeze!)
    if (!identity_freeze) {
#pragma loop_unroll(4)
        for (int i = 0; i < 384; ++i) {
            int5 lc = {i, 0, 0, 0, 0};
            loc_lut[i] = s_i32_ld_g((__global__ int*)gen_addr(lc, eplb_lut));
        }
    }

    const int write_hits = (mode == 1);
    const int TG = get_dim_size(pkt_i32, 1);
    const int max_per_tpc = write_hits ? get_dim_size(sram_hits, 0) : 0;

    for (int p = start[0]; p < end[0]; ++p) {
        for (int e = 0; e < e_loc; ++e) loc_cnt[e] = 0;

        const int t0 = (TG * p) / 24;
        const int t1 = (TG * (p + 1)) / 24;
        int t = t0;

        if (jj == 6 && !write_hits) {
            // Fast 2-token batched mode-3 path: 2 vector + 12 scalar HBM loads in flight before any branch (0 spills)!
#define G2M_ROUTE_EPLB_LOOKUP(GE, J, T_IDX, LE_V) do { \
            int le_ = -1; \
            if (identity_freeze) { \
                const int rel_ = (GE) - home_base; \
                if (rel_ >= 0 && rel_ < home_cnt) { \
                    le_ = rel_; \
                    loc_cnt[le_] = loc_cnt[le_] + 1; \
                } \
            } else if ((GE) >= 0 && (GE) < 384) { \
                const int ent_ = loc_lut[(GE)]; \
                const int t_sel_ = decode_coalesce ? ((GE) + coal_bias) : (T_IDX); \
                if (ent_ >= 0 && (((t_sel_) & ((ent_ >> 8) & 3)) == ((ent_ >> 12) & 3))) { \
                    le_ = ent_ & 0xff; \
                    loc_cnt[le_] = loc_cnt[le_] + 1; \
                } \
            } \
            (LE_V) = v_i32_sel_eq_i32_b(lanes, (J), le_, (LE_V)); \
        } while (0)
#pragma loop_unroll(1)
            for (; t + 1 < t1; t += 2) {
                int5 pc0 = {1280, t,     0, 0, 0};
                int5 pc1 = {1280, t + 1, 0, 0, 0};
                const int64 pkt0 = v_i32_ld_tnsr_b(pc0, pkt_i32, SW_L0CS);
                const int64 pkt1 = v_i32_ld_tnsr_b(pc1, pkt_i32, SW_L0CS);
                int5 a0 = {1280, t, 0, 0, 0}, a1 = {1281, t, 0, 0, 0}, a2 = {1282, t, 0, 0, 0};
                int5 a3 = {1283, t, 0, 0, 0}, a4 = {1284, t, 0, 0, 0}, a5 = {1285, t, 0, 0, 0};
                int5 b0 = {1280, t + 1, 0, 0, 0}, b1 = {1281, t + 1, 0, 0, 0}, b2 = {1282, t + 1, 0, 0, 0};
                int5 b3 = {1283, t + 1, 0, 0, 0}, b4 = {1284, t + 1, 0, 0, 0}, b5 = {1285, t + 1, 0, 0, 0};
                const int g0 = s_i32_ld_g((__global__ int*)gen_addr(a0, pkt_i32));
                const int g1 = s_i32_ld_g((__global__ int*)gen_addr(a1, pkt_i32));
                const int g2 = s_i32_ld_g((__global__ int*)gen_addr(a2, pkt_i32));
                const int g3 = s_i32_ld_g((__global__ int*)gen_addr(a3, pkt_i32));
                const int g4 = s_i32_ld_g((__global__ int*)gen_addr(a4, pkt_i32));
                const int g5 = s_i32_ld_g((__global__ int*)gen_addr(a5, pkt_i32));
                const int h0 = s_i32_ld_g((__global__ int*)gen_addr(b0, pkt_i32));
                const int h1 = s_i32_ld_g((__global__ int*)gen_addr(b1, pkt_i32));
                const int h2 = s_i32_ld_g((__global__ int*)gen_addr(b2, pkt_i32));
                const int h3 = s_i32_ld_g((__global__ int*)gen_addr(b3, pkt_i32));
                const int h4 = s_i32_ld_g((__global__ int*)gen_addr(b4, pkt_i32));
                const int h5 = s_i32_ld_g((__global__ int*)gen_addr(b5, pkt_i32));

                {
                    const int64 wb_v = v_i32_mov_group_b(pkt0, 0xffffffff, 63, pkt0);
                    const int64 sc_g0 = v_i32_shuffle_b(pkt0, (uchar256)0xa6, 0, pkt0);
                    const int64 sc_v = v_i32_mov_dual_group_all_b(sc_g0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), sc_g0);
                    int5 oc = {0, t, 0, 0, 0};
                    v_i32_st_tnsr(oc, x_scale_i32, sc_v);
                    v_i32_st_tnsr_partial(oc, top_w, wb_v, 5, 0);
                    int64 le_v = (int64)(-1);
                    G2M_ROUTE_EPLB_LOOKUP(g0, 0, t, le_v);
                    G2M_ROUTE_EPLB_LOOKUP(g1, 1, t, le_v);
                    G2M_ROUTE_EPLB_LOOKUP(g2, 2, t, le_v);
                    G2M_ROUTE_EPLB_LOOKUP(g3, 3, t, le_v);
                    G2M_ROUTE_EPLB_LOOKUP(g4, 4, t, le_v);
                    G2M_ROUTE_EPLB_LOOKUP(g5, 5, t, le_v);
                    v_i32_st_tnsr_partial(oc, idx_local, le_v, 5, 0);
                }
                {
                    const int64 wb_v = v_i32_mov_group_b(pkt1, 0xffffffff, 63, pkt1);
                    const int64 sc_g0 = v_i32_shuffle_b(pkt1, (uchar256)0xa6, 0, pkt1);
                    const int64 sc_v = v_i32_mov_dual_group_all_b(sc_g0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), sc_g0);
                    int5 oc = {0, t + 1, 0, 0, 0};
                    v_i32_st_tnsr(oc, x_scale_i32, sc_v);
                    v_i32_st_tnsr_partial(oc, top_w, wb_v, 5, 0);
                    int64 le_v = (int64)(-1);
                    G2M_ROUTE_EPLB_LOOKUP(h0, 0, t + 1, le_v);
                    G2M_ROUTE_EPLB_LOOKUP(h1, 1, t + 1, le_v);
                    G2M_ROUTE_EPLB_LOOKUP(h2, 2, t + 1, le_v);
                    G2M_ROUTE_EPLB_LOOKUP(h3, 3, t + 1, le_v);
                    G2M_ROUTE_EPLB_LOOKUP(h4, 4, t + 1, le_v);
                    G2M_ROUTE_EPLB_LOOKUP(h5, 5, t + 1, le_v);
                    v_i32_st_tnsr_partial(oc, idx_local, le_v, 5, 0);
                }
            }
#undef G2M_ROUTE_EPLB_LOOKUP
        }

#pragma loop_unroll(1)
        for (; t < t1; ++t) {
            int5 pc = {1280, t, 0, 0, 0};
            const int64 pkt_v = v_i32_ld_tnsr_b(pc, pkt_i32, SW_L0CS);
            const int64 wb_v = v_i32_mov_group_b(pkt_v, 0xffffffff, 63, pkt_v);
            const int64 sc_g0 = v_i32_shuffle_b(pkt_v, (uchar256)0xa6, 0, pkt_v);
            const int64 sc_v = v_i32_mov_dual_group_all_b(sc_g0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), sc_g0);

            int5 oc = {0, t, 0, 0, 0};
            v_i32_st_tnsr(oc, x_scale_i32, sc_v);
            v_i32_st_tnsr_partial(oc, top_w, wb_v, jj - 1, 0);

            int64 le_v = (int64)(-1);
            for (int j = 0; j < jj; ++j) {
                int5 pg = {1280 + j, t, 0, 0, 0};
                const int ge = s_i32_ld_g((__global__ int*)gen_addr(pg, pkt_i32));
                int le = -1;
                if (identity_freeze) {
                    const int rel = ge - home_base;
                    if (rel >= 0 && rel < home_cnt) le = rel;
                } else if (ge >= 0 && ge < 384) {
                    const int entry = loc_lut[ge];
                    const int t_sel = decode_coalesce ? (ge + coal_bias) : t;
                    if (entry >= 0 && ((t_sel & ((entry >> 8) & 3)) == ((entry >> 12) & 3))) {
                        le = entry & 0xff;
                    }
                }
                le_v = v_i32_sel_eq_i32_b(lanes, j, le, le_v);
                if (le >= 0) {
                    const int pos = loc_cnt[le];
                    if (write_hits && pos < max_per_tpc) {
                        int5 hc = {pos, le, p, 0, 0};
                        v_i32_st_tnsr_partial(hc, sram_hits, (int64)((t << 4) | j), 0, 0);
                    }
                    loc_cnt[le] = pos + 1;
                }
            }
            v_i32_st_tnsr_partial(oc, idx_local, le_v, jj - 1, 0);
        }

        for (int e = 0; e < e_loc; ++e) {
            int5 cc = {e, p, 0, 0, 0};
            const int c = loc_cnt[e];
            v_i32_st_tnsr_partial(cc, sram_cnt, (int64)c, 0, 0);
            v_i32_st_tnsr_partial(cc, hbm_cnt, (int64)c, 0, 0);
        }
    }
}
