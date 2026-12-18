// DFly2-B6 24-TPC KV Packer for Direct SRAM MME Attention (Two-Segment Target KV + Index Reuse!).
// Packs [win_kv[tgt_l] (<=128) | cmp_kv[L20][c_idxs] (<=512) | optional draft_kv (6)] into SRAM kv_out [512, N_kv, B]:
//   mode == 0 (short ctx pos <= 116, N_kv = 256):
//     j in [0 .. pos-1]            -> win_kv[j % win_cap, b]
//     j in [pos .. 2*pos-1]        -> cmp_kv[j - pos, b]
//     if include_block: j in [2*pos .. 2*pos+5] -> draft_kv[b*6 + (j - 2*pos)]
//     else                         -> 0.0
//   mode == 1 (general ctx 0..1M, N_kv = 768 if include_block else 640):
//     w_lo = max(0, pos - win_size), n_win = pos - w_lo (<= 128)
//     j in [0 .. 127]              -> win_kv[(w_lo + j) % win_cap, b] if j < n_win else 0.0
//     j in [128 .. 639] (cj=j-128) -> if !use_sparse: cmp_kv[cj, b] if cj < pos else 0.0
//                                     if  use_sparse: cs=c_idxs[cj, b]; cmp_kv[cs, b] if (cs>=0 && cs<pos) else 0.0
//     if include_block: j in [640..645] -> draft_kv[b*6 + (j - 640)]
//     else                         -> 0.0
//
// Tensors (TPC dim 0 fastest):
//   win_kv   bf16 [512, win_cap, B]
//   cmp_kv   bf16 [512, cmp_cap, B]
//   draft_kv bf16 [512, 6 * B]
//   c_idxs   i32  [512, B]           (saved target top-512 indices for row anchor-1)
//   next_pos i32  [B]                (anchor position pos for each stream b)
//   kv_out   bf16 [512, N_kv, B]     (in 48 MiB SRAM!)
// Index space: [N_kv * B] split across 24 TPCs. Params: mode (0/1), use_sparse (0/1), include_block (0/1), win_size (128).
#include "g2m_math_gaudi2.h"

void main(tensor win_kv, tensor cmp_kv, tensor draft_kv, tensor c_idxs, tensor next_pos, tensor kv_out,
          int mode, int use_sparse, int include_block, int win_size)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int N_kv = get_dim_size(kv_out, 1);
    const int win_cap = get_dim_size(win_kv, 1);
    const int mask = win_cap - 1;
    const int is_pow2 = (win_cap > 0) && ((win_cap & mask) == 0);
    const bfloat128 zero = (bfloat128)0;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int b = pp / N_kv;
        const int j = pp - b * N_kv;
        int5 pc = {b, 0, 0, 0, 0};
        const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, next_pos));

        int src_kind = 0;  // 0=zero, 1=win_kv, 2=cmp_kv, 3=draft_kv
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
            int5 ic = {0, src_slot, b, 0, 0};
            const bfloat128 v0 = v_bf16_ld_tnsr_b(ic, win_kv, SW_L0CS); ic[0] = 128;
            const bfloat128 v1 = v_bf16_ld_tnsr_b(ic, win_kv, SW_L0CS); ic[0] = 256;
            const bfloat128 v2 = v_bf16_ld_tnsr_b(ic, win_kv, SW_L0CS); ic[0] = 384;
            const bfloat128 v3 = v_bf16_ld_tnsr_b(ic, win_kv, SW_L0CS);
            v_bf16_st_tnsr(oc, kv_out, v0); oc[0] = 128;
            v_bf16_st_tnsr(oc, kv_out, v1); oc[0] = 256;
            v_bf16_st_tnsr(oc, kv_out, v2); oc[0] = 384;
            v_bf16_st_tnsr(oc, kv_out, v3);
        } else if (src_kind == 2) {
            int5 ic = {0, src_slot, b, 0, 0};
            const bfloat128 v0 = v_bf16_ld_tnsr_b(ic, cmp_kv, SW_L0CS); ic[0] = 128;
            const bfloat128 v1 = v_bf16_ld_tnsr_b(ic, cmp_kv, SW_L0CS); ic[0] = 256;
            const bfloat128 v2 = v_bf16_ld_tnsr_b(ic, cmp_kv, SW_L0CS); ic[0] = 384;
            const bfloat128 v3 = v_bf16_ld_tnsr_b(ic, cmp_kv, SW_L0CS);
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
