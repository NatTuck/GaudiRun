// DFly2-B6 24-TPC KV Packer for Direct SRAM MME Attention reading BOTH physical MXFP8 win_kv (528 B) AND MXFP4 cmp_kv (288 B)!
//
// Tensors (TPC dim 0 fastest):
//   win_kv   u8   [512, win_cap, B]
//   win_sc   u8   [16,  win_cap, B]
//   cmp_kv   u8   [256, cmp_cap, B]
//   cmp_sc   u8   [32,  cmp_cap, B]
//   draft_kv bf16 [512, 6 * B]
//   c_idxs   i32  [512, B]
//   next_pos i32  [B]
//   kv_out   bf16 [512, N_kv, B]
// Index space: [N_kv * B]. Params: mode (0/1), use_sparse (0/1), include_block (0/1), win_size (128).
#include "g2m_math_gaudi2.h"
#include "dsv41_compact_kv_unpack_gaudi2.h"

void main(tensor win_kv, tensor win_sc, tensor cmp_kv, tensor cmp_sc, tensor draft_kv,
          tensor c_idxs, tensor next_pos, tensor kv_out,
          int mode, int use_sparse, int include_block, int win_size)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int N_kv = get_dim_size(kv_out, 1);
    const int win_cap = get_dim_size(win_kv, 1);
    const int mask = win_cap - 1;
    const int is_pow2 = (win_cap > 0) && ((win_cap & mask) == 0);
    const bfloat128 zero = (bfloat128)0;

    const uint64 lanes = read_lane_id_4b_b();
    const uint64 g4_u = lanes >> 4;
    const uint64 uk0 = (g4_u | 0x80u) * 0x01010101u;
    const uint64 uk1 = ((g4_u + 4u) | 0x80u) * 0x01010101u;
    const uint64 uk2 = (g4_u | 0x20u | 0x80u) * 0x01010101u;
    const uint64 uk3 = ((g4_u + 4u) | 0x20u | 0x80u) * 0x01010101u;
    const uchar256 sh_k0 = *((const uchar256*)&uk0);
    const uchar256 sh_k1 = *((const uchar256*)&uk1);
    const uchar256 sh_k2 = *((const uchar256*)&uk2);
    const uchar256 sh_k3 = *((const uchar256*)&uk3);

    const uint64 g8_u = lanes >> 3;
    const uint64 ug0 = (g8_u | 0x80u) * 0x01010101u;
    const uint64 ug1 = (g8_u | 0x20u | 0x80u) * 0x01010101u;
    const uchar256 sh_g0 = *((const uchar256*)&ug0);
    const uchar256 sh_g1 = *((const uchar256*)&ug1);

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int b = pp / N_kv;
        const int j = pp - b * N_kv;
        int5 pc = {b, 0, 0, 0, 0};
        const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, next_pos));

        int src_kind = 0;
        int src_slot = 0;

        if (mode == 0) {
            if (j < pos) {
                src_kind = 1;
                src_slot = is_pow2 ? (j & mask) : (j % win_cap);
            } else if (j < 2 * pos) {
                src_kind = 2;
                src_slot = j - pos;
            } else if (include_block && j < 2 * pos + 6) {
                src_kind = 3;
                src_slot = b * 6 + (j - 2 * pos);
            }
        } else {
            const int w_lo = (pos > win_size) ? (pos - win_size) : 0;
            const int n_win = pos - w_lo;
            if (j < 128) {
                if (j < n_win) {
                    const int p = w_lo + j;
                    src_kind = 1;
                    src_slot = is_pow2 ? (p & mask) : (p % win_cap);
                }
            } else if (j < 640) {
                const int cj = j - 128;
                if (!use_sparse || pos <= 512) {
                    if (cj < pos) {
                        src_kind = 2;
                        src_slot = cj;
                    }
                } else {
                    int5 ic = {cj, b, 0, 0, 0};
                    const int cs = s_i32_ld_g((__global__ int*)gen_addr(ic, c_idxs));
                    if (cs >= 0 && cs < pos) {
                        src_kind = 2;
                        src_slot = cs;
                    }
                }
            } else if (include_block && j < 646) {
                src_kind = 3;
                src_slot = b * 6 + (j - 640);
            }
        }

        int5 oc = {0, j, b, 0, 0};
        if (src_kind == 0) {
            v_bf16_st_tnsr(oc, kv_out, zero); oc[0] = 128;
            v_bf16_st_tnsr(oc, kv_out, zero); oc[0] = 256;
            v_bf16_st_tnsr(oc, kv_out, zero); oc[0] = 384;
            v_bf16_st_tnsr(oc, kv_out, zero);
        } else if (src_kind == 1) {
            bfloat128 v0, v1, v2, v3;
            G2M_UNPACK_SWA_F8_TO_BF16(win_kv, win_sc, src_slot, b, sh_k0, sh_k1, sh_k2, sh_k3, v0, v1, v2, v3);
            v_bf16_st_tnsr(oc, kv_out, v0); oc[0] = 128;
            v_bf16_st_tnsr(oc, kv_out, v1); oc[0] = 256;
            v_bf16_st_tnsr(oc, kv_out, v2); oc[0] = 384;
            v_bf16_st_tnsr(oc, kv_out, v3);
        } else if (src_kind == 2) {
            bfloat128 v0, v1, v2, v3;
            G2M_UNPACK_CMP_F4_TO_BF16(cmp_kv, cmp_sc, src_slot, b, sh_g0, sh_g1, v0, v1, v2, v3);
            v_bf16_st_tnsr(oc, kv_out, v0); oc[0] = 128;
            v_bf16_st_tnsr(oc, kv_out, v1); oc[0] = 256;
            v_bf16_st_tnsr(oc, kv_out, v2); oc[0] = 384;
            v_bf16_st_tnsr(oc, kv_out, v3);
        } else {
            int5 ic = {0, src_slot, 0, 0, 0};
            const bfloat128 v0 = v_bf16_ld_tnsr_b(ic, draft_kv, SW_L0CS); ic[0] = 128;
            const bfloat128 v1 = v_bf16_ld_tnsr_b(ic, draft_kv, SW_L0CS); ic[0] = 256;
            const bfloat128 v2 = v_bf16_ld_tnsr_b(ic, draft_kv, SW_L0CS); ic[0] = 384;
            const bfloat128 v3 = v_bf16_ld_tnsr_b(ic, draft_kv, SW_L0CS);
            v_bf16_st_tnsr(oc, kv_out, v0); oc[0] = 128;
            v_bf16_st_tnsr(oc, kv_out, v1); oc[0] = 256;
            v_bf16_st_tnsr(oc, kv_out, v2); oc[0] = 384;
            v_bf16_st_tnsr(oc, kv_out, v3);
        }
    }
}
