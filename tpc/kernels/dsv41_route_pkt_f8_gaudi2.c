// DSV4.1f Pre-AG Packet Packer & Post-AG Unpacker for Per-Channel FP8_143 MoE (100% table-free, 0 VLM spills!).
// Vectorized 256B tail pack (mode 0/2) & vectorized unpack (mode 1/3, mode 3 omits unused sram_hits for flat gather)!
//
// Packet layout per token (5376 bytes = 1344 i32s):
//   bytes [0..5119]    : FP8_143 activation [5120] (written by bf16_to_f8_dyn with stride 5376)
//   i32   [1280..1285] : idx_glob [0..J-1] (global expert id 0..383)
//   i32   [1288..1293] : top_w [0..J-1] (f32 bit pattern)
//   i32   [1294]       : x_scale (f32 bit pattern from dsv41_bf16_to_f8_dyn)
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
//   tok_active  i32 [T]                    (mode 0 active mask: 0 skips routing on idle DP rank)
// Index space:
//   mode == 0 or 2: [T_loc]
//   mode == 1 or 3: [24]
// Params: mode (0, 1, 2, 3), jj (6), e_start, e_loc.
#include "g2m_math_gaudi2.h"

__local__ int loc_cnt[384];

void main(tensor pkt_i32, tensor idx_glob, tensor idx_local, tensor top_w,
          tensor sram_cnt, tensor sram_hits, tensor hbm_cnt, tensor x_scale_i32,
          tensor tok_active, int mode, int jj, int e_start, int e_loc)
{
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

    const int write_hits = (mode == 1);
    const int TG = get_dim_size(pkt_i32, 1);
    const int max_per_tpc = write_hits ? get_dim_size(sram_hits, 0) : 0;

    for (int p = start[0]; p < end[0]; ++p) {
        for (int e = 0; e < e_loc; ++e) loc_cnt[e] = 0;

        const int t0 = (TG * p) / 24;
        const int t1 = (TG * (p + 1)) / 24;

#pragma loop_unroll(1)
        for (int t = t0; t < t1; ++t) {
            int5 pc = {1280, t, 0, 0, 0};
            const int64 pkt_v = v_i32_ld_tnsr_b(pc, pkt_i32);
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
                const int d = ge - e_start;
                const int le = (d >= 0 && d < e_loc) ? d : -1;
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
