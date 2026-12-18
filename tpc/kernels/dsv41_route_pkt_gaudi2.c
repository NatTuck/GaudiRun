// DSV4.1f Pre-AG Packet Packer & Post-AG Unpacker (100% table-free, 0 VLM spills!).
// Fuses local gate routing metadata into the same 5376-byte packet as FP8_152 activations
// so DP4xEP4 AllGather shrinks from 10240 B/tok (BF16) to 5376 B/tok (47.5% less HCL traffic!)
// AND folds gate GEMM + bf16_to_h8 + route_gate into verify_pre (parallel with HCL on prior layer!).
//
// Packet layout per token (5376 bytes = 1344 i32s):
//   bytes [0..5119]    : FP8_152 activation [5120] (written by bf16_to_h8 with stride 5376)
//   i32   [1280..1285] : idx_glob [0..J-1] (global expert id 0..383)
//   i32   [1288..1293] : top_w [0..J-1] (f32 bit pattern)
//
// Tensors (TPC dim 0 fastest):
//   pkt_i32   i32 [1344, T]              (stride[0]=1, stride[1]=1344)
//   idx_glob  i32 [J, T]                 (mode 0 input; unused in mode 1)
//   idx_local i32 [J, T]                 (mode 1 output)
//   top_w     i32 [J, T]                 (mode 0 input; mode 1 output; raw f32 bits)
//   sram_cnt  i32 [cnt_stride, 24]       (mode 1 output)
//   sram_hits i32 [max_per_tpc, E_loc, 24] (mode 1 output)
//   hbm_cnt    i32 [cnt_stride, 24]       (mode 1 output for PDMA_RX -> Host)
//   tok_active i32 [T]                    (mode 0 active mask: 0 skips routing on idle DP rank)
// Index space:
//   mode == 0: [T_loc]
//   mode == 1: [24]
// Params: mode (0 or 1), jj (6), e_start, e_loc.
#include "g2m_math_gaudi2.h"

__local__ int loc_cnt[128];

void main(tensor pkt_i32, tensor idx_glob, tensor idx_local, tensor top_w,
          tensor sram_cnt, tensor sram_hits, tensor hbm_cnt,
          tensor tok_active, int mode, int jj, int e_start, int e_loc)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    if (mode == 0) {
        for (int t = start[0]; t < end[0]; ++t) {
            int5 ac = {t, 0, 0, 0, 0};
            const int act = s_i32_ld_g((__global__ int*)gen_addr(ac, tok_active));
            for (int j = 0; j < jj; ++j) {
                int5 ic = {j, t, 0, 0, 0};
                const int ge = act ? s_i32_ld_g((__global__ int*)gen_addr(ic, idx_glob)) : -1;
                const int wb = s_i32_ld_g((__global__ int*)gen_addr(ic, top_w));
                int5 pc_g = {1280 + j, t, 0, 0, 0};
                int5 pc_w = {1288 + j, t, 0, 0, 0};
                v_i32_st_tnsr_partial(pc_g, pkt_i32, (int64)ge, 0, 0);
                v_i32_st_tnsr_partial(pc_w, pkt_i32, (int64)wb, 0, 0);
            }
        }
        return;
    }

    const int TG = get_dim_size(pkt_i32, 1);
    const int max_per_tpc = get_dim_size(sram_hits, 0);

    for (int p = start[0]; p < end[0]; ++p) {
        for (int e = 0; e < e_loc; ++e) loc_cnt[e] = 0;

        const int t0 = (TG * p) / 24;
        const int t1 = (TG * (p + 1)) / 24;

#pragma loop_unroll(1)
        for (int t = t0; t < t1; ++t) {
            for (int j = 0; j < jj; ++j) {
                int5 pg = {1280 + j, t, 0, 0, 0};
                int5 pw = {1288 + j, t, 0, 0, 0};
                int5 oc = {j, t, 0, 0, 0};
                const int ge = s_i32_ld_g((__global__ int*)gen_addr(pg, pkt_i32));
                const int wb = s_i32_ld_g((__global__ int*)gen_addr(pw, pkt_i32));
                const int d = ge - e_start;
                const int le = (d >= 0 && d < e_loc) ? d : -1;
                v_i32_st_tnsr_partial(oc, idx_local, (int64)le, 0, 0);
                v_i32_st_tnsr_partial(oc, top_w, (int64)wb, 0, 0);
                if (le >= 0) {
                    const int pos = loc_cnt[le];
                    if (pos < max_per_tpc) {
                        int5 hc = {pos, le, p, 0, 0};
                        v_i32_st_tnsr_partial(hc, sram_hits, (int64)((t << 4) | j), 0, 0);
                    }
                    loc_cnt[le] = pos + 1;
                }
            }
        }

        for (int e = 0; e < e_loc; ++e) {
            int5 cc = {e, p, 0, 0, 0};
            const int c = loc_cnt[e];
            v_i32_st_tnsr_partial(cc, sram_cnt, (int64)c, 0, 0);
            v_i32_st_tnsr_partial(cc, hbm_cnt, (int64)c, 0, 0);
        }
    }
}
