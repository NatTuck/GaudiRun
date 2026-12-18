// DSV4.1f 24-TPC Unified Q=16/32/64 Query-Block Union Builder for Big-M (M=1024, N_tile=512) Sparse Attention!
// Deduplicates c_idxs[512, Q] for each query block b (Q in {16, 32, 64}, n_sg = Q/16) via a 32768-slot open-addressing
// hash table in 48 MiB SRAM (load factor <= 37.5%, 1.5 KiB SLM, 0 VLM spills, 0 table ops!) and emits:
//   - u_keys  i32 [12288, B]              unique compressed KV indices (padded with -1 to n_tiles * 512)
//   - u_bmask i32 [256, 24, n_sg, B]      exact per-subgroup per-tile bitmask (1 KiB contiguous per (tile, sg, b)!)
//                                         dim0 = q_in_sg * 16 + w_in_tile (4 vector loads in union_sm -> 0 scalar loads!)
//   - u_cnt   i32 [64, B]                 256B-isolated per-block metadata:
//                                         lane 0 = cnt, lane 1 = n_tiles (>= 1), lanes 2..5 = sg_tmask[0..3], lane 6 = overflow
// Runs ONCE per Indexer source layer (L2, L8, L14) and reused across all 6 layers in each segment!
//
// Index space: [B] where B = T / q_blk. Params: q_blk (16, 32, or 64), max_tiles (<= 24).
#include "g2m_math_gaudi2.h"

__local__ unsigned int q_mask[384];  // 12288 bits = 1.5 KiB SLM (<< 16 KiB SLM!)

void main(tensor c_idxs, tensor s_ht, tensor u_keys, tensor u_bmask, tensor u_cnt,
          int q_blk, int max_tiles)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int64 neg1 = (int64)(-1);
    const int64 zero_v = (int64)0;
    const int n_sg = q_blk >> 4;
    const int max_u = max_tiles << 9;  // max_tiles * 512 <= 12288

    for (int b = start[0]; b < end[0]; ++b) {
        // 1. Clear 32768-slot SRAM hash table for block b (512 x 64-wide vector stores)
        for (int i = 0; i < 32768; i += 64) {
            int5 hc = {i, b, 0, 0, 0};
            v_i32_st_tnsr(hc, s_ht, neg1);
        }

        // 2. Zero u_bmask[0..255, 0..max_tiles-1, 0..n_sg-1, b] via 256B vector stores
        for (int sg = 0; sg < n_sg; ++sg) {
            for (int tile = 0; tile < max_tiles; ++tile) {
                int5 mc = {0, tile, sg, b, 0};
                v_i32_st_tnsr(mc, u_bmask, zero_v); mc[0] = 64;
                v_i32_st_tnsr(mc, u_bmask, zero_v); mc[0] = 128;
                v_i32_st_tnsr(mc, u_bmask, zero_v); mc[0] = 192;
                v_i32_st_tnsr(mc, u_bmask, zero_v);
            }
        }

        // 3. Deduplicate Q x 512 keys via SRAM hash table: entry = (ukey << 14) | pos (supports ukey <= 262143!)
        int cnt = 0;
        int overflow = 0;
        unsigned int sg_tmask[4];
        sg_tmask[0] = 0u; sg_tmask[1] = 0u; sg_tmask[2] = 0u; sg_tmask[3] = 0u;
        const int t0 = b * q_blk;

        for (int sg = 0; sg < n_sg; ++sg) {
            unsigned int cur_sg_tm = 0u;
            for (int q_in = 0; q_in < 16; ++q_in) {
                const int t = t0 + (sg << 4) + q_in;
                const int w_lim = (cnt > 0) ? (((cnt + 511) >> 9) << 4) : 16;
                const int clr_lim = (w_lim + 16 < 384) ? (w_lim + 16) : 384;
                for (int w = 0; w < clr_lim; ++w) q_mask[w] = 0u;
                // Ensure any new words beyond clr_lim are also cleared if cnt grows in this query
                for (int w = clr_lim; w < (max_tiles << 4); ++w) q_mask[w] = 0u;

                unsigned int q_tm = 0u;
#pragma loop_unroll(1)
                for (int k = 0; k < 512; ++k) {
                    int5 cc = {k, t, 0, 0, 0};
                    const int key = s_i32_ld_g((__global__ int*)gen_addr(cc, c_idxs));
                    if (key < 0) continue;

                    const unsigned int ukey = (unsigned int)key;
                    unsigned int h = (ukey * 2654435761u) >> 17;  // 15 bits -> 0..32767
                    int pos = -1;
#pragma loop_unroll(1)
                    for (int probe = 0; probe < 32768; ++probe) {
                        int5 hc = {(int)h, b, 0, 0, 0};
                        __global__ unsigned int* hp = (__global__ unsigned int*)gen_addr(hc, s_ht);
                        const unsigned int entry = (unsigned int)s_i32_ld_g((__global__ int*)hp);
                        if (entry == 0xFFFFFFFFu) {
                            if (cnt >= max_u) {
                                overflow = 1;
                                break;
                            }
                            pos = cnt;
                            cnt = cnt + 1;
                            v_i32_st_tnsr_partial(hc, s_ht, (int64)((ukey << 14) | (unsigned int)pos), 0, 0);
                            int5 kc = {pos, b, 0, 0, 0};
                            v_i32_st_tnsr_partial(kc, u_keys, (int64)key, 0, 0);
                            break;
                        }
                        if ((entry >> 14) == ukey) {
                            pos = (int)(entry & 0x3FFFu);
                            break;
                        }
                        h = (h + 1u) & 32767u;
                    }
                    if (pos >= 0) {
                        q_mask[pos >> 5] |= (1u << (pos & 31));
                        q_tm |= (1u << (pos >> 9));
                    }
                }

                cur_sg_tm |= q_tm;
                unsigned int rem_tm = q_tm;
                const int q_base = q_in << 4;
                while (rem_tm != 0u) {
                    const int tile = s_u32_find_first(rem_tm, SW_FIND_ONE | SW_LSB);
                    rem_tm &= (rem_tm - 1u);
                    const int w0 = tile << 4;
                    for (int w = 0; w < 16; ++w) {
                        int5 mc = {q_base + w, tile, sg, b, 0};
                        v_i32_st_tnsr_partial(mc, u_bmask, (int64)q_mask[w0 + w], 0, 0);
                    }
                }
            }
            sg_tmask[sg] = cur_sg_tm;
        }

        // 4. Pad remaining u_keys up to n_tiles * 512 with -1
        int n_tiles = (cnt > 0) ? ((cnt + 511) >> 9) : 1;
        if (n_tiles > max_tiles) n_tiles = max_tiles;
        const int pad_end = n_tiles << 9;
        for (int p = cnt; p < pad_end; ++p) {
            int5 kc = {p, b, 0, 0, 0};
            v_i32_st_tnsr_partial(kc, u_keys, neg1, 0, 0);
        }

        // 5. Store 256B-isolated u_cnt[64, b]
        const int64 lanes = (int64)read_lane_id_4b_b();
        int64 cv = v_i32_sel_eq_i32_b(lanes, 0, cnt, 0);
        cv = v_i32_sel_eq_i32_b(lanes, 1, n_tiles, cv);
        cv = v_i32_sel_eq_i32_b(lanes, 2, (int)sg_tmask[0], cv);
        cv = v_i32_sel_eq_i32_b(lanes, 3, (int)sg_tmask[1], cv);
        cv = v_i32_sel_eq_i32_b(lanes, 4, (int)sg_tmask[2], cv);
        cv = v_i32_sel_eq_i32_b(lanes, 5, (int)sg_tmask[3], cv);
        cv = v_i32_sel_eq_i32_b(lanes, 6, overflow, cv);
        int5 uc = {0, b, 0, 0, 0};
        v_i32_st_tnsr(uc, u_cnt, cv);
    }
}
