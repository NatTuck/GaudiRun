// DSV4.1f 24-TPC KV Packer for Direct SRAM MME Attention reading physical MXFP8 win_kv (528 B) + MXFP4 cmp_kv (288 B)!
// Mirrors dsv41_mme_attn_pack_kv_f4_gaudi2.c modes 0, 2, 3, -1, >=4.
//
// Tensors (TPC dim 0 fastest):
//   win_kv  u8   [512, win_cap, B]
//   win_sc  u8   [16,  win_cap, B]
//   cmp_kv  u8   [256, cmp_cap, B]
//   cmp_sc  u8   [32,  cmp_cap, B]
//   c_idxs  i32  [512, T]
//   pos_buf i32  [T]
//   kv_out  bf16 [512, N_kv, G]
// Index space: [N_kv * G]. Params: mode (0,2,3,-1,>=4), has_cmp (0,1,2,3), ratio (0,1,2), win_size,
//              slot_fold (KV-ABI v2; 0 = legacy).
#include "g2m_math_gaudi2.h"
#include "dsv41_compact_kv_unpack_gaudi2.h"

void main(tensor win_kv, tensor win_sc, tensor cmp_kv, tensor cmp_sc,
          tensor c_idxs, tensor pos_buf, tensor kv_out,
          int mode, int has_cmp, int ratio, int win_size, int slot_fold)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int N_kv = get_dim_size(kv_out, 1);
    const int win_only = (mode == 2 && has_cmp == 2);
    // KV-ABI v2: slot_fold = K | (slot_base << 8) | (t0 << 16). 0 = legacy (sf_sb = 0 -> v1 slots).
    //   mode 2: b = sf ? slot_base + (t0 + g) / K : g / 6 (g stays the wave-local token for pos/c_idxs/kv_out);
    //   mode 0: b = slot_base + g; single-slot modes: b = slot_base.
    const int sf_sb = (slot_fold >> 8) & 0xff;
    const int linear_win = (win_size >> 16) & 1;
    const int ws = win_size & 1023;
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
    const int sf_t0 = (slot_fold >> 16) & 0xffff;
    const int kv_g = get_dim_size(kv_out, 2);
    const int pos_n = get_dim_size(pos_buf, 0);
    const int is_gen_tree = g2m_pos_is_gen_tree(pos_buf);
    const int is_mtree = (!is_gen_tree) ? g2m_pos_is_multi_tree(pos_buf) : 0;
    const int unoffset_pos = (pos_n > kv_g);
    const int w3_tree = (mode == 2 && kv_g == 3 && (pos_n == 6 || pos_n == 64) && ((slot_fold & 0xff) == 6) && (sf_t0 == 0 || sf_t0 == 3));
    int is_tree = is_gen_tree;
    int tree_pos0 = 0;
    if (is_gen_tree) {
        int5 p0c = {18, 0, 0, 0, 0};
        tree_pos0 = s_i32_ld_g((__global__ int*)gen_addr(p0c, pos_buf));
    } else if (!is_mtree && ((mode == 2 && kv_g == 6 &&
         (slot_fold == 0 || (((unsigned int)slot_fold & 0xffff00ffu) == 6u))) ||
        w3_tree)) {
        int5 p0c = {0, 0, 0, 0, 0}, p1c = {1, 0, 0, 0, 0}, p4c = {4, 0, 0, 0, 0};
        tree_pos0 = s_i32_ld_g((__global__ int*)gen_addr(p0c, pos_buf));
        is_tree = (s_i32_ld_g((__global__ int*)gen_addr(p1c, pos_buf)) == tree_pos0 + 1) &&
                  (s_i32_ld_g((__global__ int*)gen_addr(p4c, pos_buf)) == tree_pos0 + 1);
    }

    // Row-major (g, j) walk without a per-item udiv_4step (j advances by 1 and wraps at n_row; exact).
    const int n_row = win_only ? 128 : N_kv;
    int g = 0, j = start[0];
    while (j >= n_row) { j -= n_row; ++g; }
    for (int pp = start[0]; pp < end[0]; ++pp, ++j) {
        if (j == n_row) { j = 0; ++g; }

        int src_kind = 0;
        int src_slot = 0;
        int src_b = sf_sb;

        if (mode == 0) {
            const int g_pos = (sf_t0 > 0) ? (g2m_div_k_fold(sf_t0, 6) + g) : g;
            int gt_act = is_gen_tree;
            int pos0 = 0;
            int gen_N = 6, gen_nr2 = 0;
            if (is_gen_tree) {
                int5 c18 = {18, 0, 0, 0, 0};
                int5 c17 = {17, 0, 0, 0, 0};
                pos0 = s_i32_ld_g((__global__ int*)gen_addr(c18, pos_buf));
                const int m17 = s_i32_ld_g((__global__ int*)gen_addr(c17, pos_buf));
                gen_N = m17 & 0xff;
                gen_nr2 = (m17 >> 8) & 0xff;
            } else if (is_mtree) {
                const int mh = g2m_mtree_hdr(pos_buf, g_pos);
                if ((mh & 1) != 0) {
                    gt_act = 1;
                    pos0 = g2m_mtree_pos0(pos_buf, g_pos);
                    gen_N = (mh >> 1) & 0x7f;
                    gen_nr2 = (mh >> 8) & 0xff;
                } else {
                    int5 pc = {g_pos * 6, 0, 0, 0, 0};
                    pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
                }
            } else {
                int5 pc = {g_pos * 6, 0, 0, 0, 0};
                pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            }
            const int w_lo = (pos0 >= win_size - 1) ? (pos0 - (win_size - 1)) : 0;
            const int n_win = (pos0 + gen_N - 1) - w_lo + 1;
            if (j < n_win) {
                const int p = w_lo + j;
                src_kind = 1;
                src_slot = is_pow2 ? (p & mask) : (p % win_cap);
                src_b = sf_sb + g;
            } else if (has_cmp) {
                const int clen_max = gt_act
                    ? ((ratio == 2) ? ((pos0 >> 1) + gen_nr2) : (pos0 + gen_N))
                    : ((ratio == 2) ? ((pos0 + 6) >> 1) : (pos0 + 6));
                const int cj = j - n_win;
                if (cj < clen_max) {
                    src_kind = 2;
                    src_slot = cj;
                    src_b = sf_sb + g;
                }
            }
        } else if (mode == 2) {
            const int g_abs = (is_gen_tree || is_mtree || unoffset_pos) ? (sf_t0 + g) : g;
            int5 pc = {g_abs, 0, 0, 0, 0};
            const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int b = (slot_fold != 0) ? (sf_sb + g2m_div_k_fold(sf_t0 + g, slot_fold & 0xff))
                                           : (g / 6);
            const int w_lo = (pos >= win_size - 1) ? (pos - (win_size - 1)) : 0;
            const int n_win = pos - w_lo + 1;
            if (j < 128) {
                if (j < n_win) {
                    int p = w_lo + j;
                    if (is_gen_tree && p >= tree_pos0) {
                        const int anc_vis = g2m_gen_tree_anc_mask(pos_buf, g_abs);
                        p = tree_pos0 + g2m_gen_tree_nth_anc(anc_vis, p - tree_pos0);
                    } else if (is_mtree) {
                        const int bm = g2m_div_k_fold(g_abs, 6);
                        if ((g2m_mtree_hdr(pos_buf, bm) & 1) != 0) {
                            const int mp0 = g2m_mtree_pos0(pos_buf, bm);
                            if (p >= mp0) {
                                const int anc_vis = g2m_mtree_vis(pos_buf, bm, g_abs - bm * 6) & 0xffff;
                                p = mp0 + g2m_gen_tree_nth_anc(anc_vis, p - mp0);
                            }
                        }
                    } else if (!is_gen_tree && is_tree && g_abs >= 4 && p > tree_pos0) {
                        p += 3;
                    }
                    src_kind = 1;
                    src_slot = is_pow2 ? (p & mask) : (p % win_cap);
                    src_b = b;
                }
            } else if (has_cmp) {
                int5 ic = {j - 128, g, 0, 0, 0};
                const int cs = s_i32_ld_g((__global__ int*)gen_addr(ic, c_idxs));
                if (cs >= 0) {
                    src_kind = 2;
                    src_slot = cs;
                    src_b = b;
                }
            }
        } else if (mode == 3) {
            int5 pc = {0, 0, 0, 0, 0};
            const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int w_lo = (pos0 >= ws - 1) ? (pos0 - (ws - 1)) : 0;
            const int n_win = (pos0 + 127) - w_lo + 1;
            if (j < 256) {
                if (j < n_win) {
                    const int p = w_lo + j;
                    src_kind = 1;
                    src_slot = linear_win ? (ws + p - pos0) : (is_pow2 ? (p & mask) : (p % win_cap));
                    src_b = linear_win ? 0 : sf_sb;
                }
            } else if (has_cmp) {
                const int clen_max = (ratio == 2) ? ((pos0 + 128) >> 1) : (pos0 + 128);
                const int cj = j - 256;
                if (cj < clen_max) {
                    src_kind = 2;
                    src_slot = cj;
                    src_b = sf_sb;
                }
            }
        } else if (mode == -12) {
            int5 pc = {0, 0, 0, 0, 0};
            const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int w_lo = (pos0 >= ws - 1) ? (pos0 - (ws - 1)) : 0;
            const int n_win = (pos0 + 11) - w_lo + 1;
            if (j < n_win) {
                const int p = w_lo + j;
                src_kind = 1;
                src_slot = is_pow2 ? (p & mask) : (p % win_cap);
                src_b = sf_sb;
            } else if (has_cmp) {
                const int clen_max = (ratio == 2) ? ((pos0 + 12) >> 1) : (pos0 + 12);
                const int cj = j - n_win;
                if (cj < clen_max) {
                    src_kind = 2;
                    src_slot = cj;
                    src_b = sf_sb;
                }
            }
        } else if (mode == -13) {
            int5 pc = {g, 0, 0, 0, 0};
            const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
            const int n_win = pos - w_lo + 1;
            if (j < 128) {
                if (j < n_win) {
                    const int p = w_lo + j;
                    src_kind = 1;
                    src_slot = is_pow2 ? (p & mask) : (p % win_cap);
                    src_b = sf_sb;
                }
            } else if (has_cmp) {
                int5 ic = {j - 128, g, 0, 0, 0};
                const int cs = s_i32_ld_g((__global__ int*)gen_addr(ic, c_idxs));
                if (cs >= 0) {
                    src_kind = 2;
                    src_slot = cs;
                    src_b = sf_sb;
                }
            }
        } else if (mode < 0) {
            int5 pc = {0, 0, 0, 0, 0};
            const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
            const int n_win = pos - w_lo + 1;
            if (j < n_win) {
                const int p = w_lo + j;
                src_kind = 1;
                src_slot = is_pow2 ? (p & mask) : (p % win_cap);
                src_b = sf_sb;
            } else if (has_cmp) {
                const int clen = (ratio == 2) ? ((pos + 1) >> 1) : (pos + 1);
                const int cj = j - n_win;
                if (cj < clen) {
                    src_kind = 2;
                    src_slot = cj;
                    src_b = sf_sb;
                }
            }
        } else {
            const int t_glob = (mode - 4) + g;
            if (has_cmp == 3) {
                int5 ic = {j, t_glob, 0, 0, 0};
                const int cs = s_i32_ld_g((__global__ int*)gen_addr(ic, c_idxs));
                if (cs >= 0) {
                    src_kind = 2;
                    src_slot = cs;
                    src_b = sf_sb;
                }
            } else {
                int5 pc = {0, 0, 0, 0, 0};
                const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
                const int pos = pos0 + t_glob;
                const int w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
                const int n_win = pos - w_lo + 1;
                if (j < 128) {
                    if (j < n_win) {
                        const int p = w_lo + j;
                        src_kind = 1;
                        src_slot = linear_win ? (ws + p - pos0) : (is_pow2 ? (p & mask) : (p % win_cap));
                        src_b = linear_win ? 0 : sf_sb;
                    }
                } else if (has_cmp) {
                    int5 ic = {j - 128, t_glob, 0, 0, 0};
                    const int cs = s_i32_ld_g((__global__ int*)gen_addr(ic, c_idxs));
                    if (cs >= 0) {
                        src_kind = 2;
                        src_slot = cs;
                        src_b = sf_sb;
                    }
                }
            }
        }

        int5 oc = {0, j, g, 0, 0};
        if (src_kind == 0) {
            v_bf16_st_tnsr(oc, kv_out, zero); oc[0] = 128;
            v_bf16_st_tnsr(oc, kv_out, zero); oc[0] = 256;
            v_bf16_st_tnsr(oc, kv_out, zero); oc[0] = 384;
            v_bf16_st_tnsr(oc, kv_out, zero);
        } else if (src_kind == 1) {
            bfloat128 v0, v1, v2, v3;
            G2M_UNPACK_SWA_F8_TO_BF16(win_kv, win_sc, src_slot, src_b, sh_k0, sh_k1, sh_k2, sh_k3, v0, v1, v2, v3);
            v_bf16_st_tnsr(oc, kv_out, v0); oc[0] = 128;
            v_bf16_st_tnsr(oc, kv_out, v1); oc[0] = 256;
            v_bf16_st_tnsr(oc, kv_out, v2); oc[0] = 384;
            v_bf16_st_tnsr(oc, kv_out, v3);
        } else {
            bfloat128 v0, v1, v2, v3;
            G2M_UNPACK_CMP_F4_TO_BF16(cmp_kv, cmp_sc, src_slot, src_b, sh_g0, sh_g1, v0, v1, v2, v3);
            v_bf16_st_tnsr(oc, kv_out, v0); oc[0] = 128;
            v_bf16_st_tnsr(oc, kv_out, v1); oc[0] = 256;
            v_bf16_st_tnsr(oc, kv_out, v2); oc[0] = 384;
            v_bf16_st_tnsr(oc, kv_out, v3);
        }
    }
}
