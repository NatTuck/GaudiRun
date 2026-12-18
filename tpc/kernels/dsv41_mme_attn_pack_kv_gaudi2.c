// DSV4.1f Ultra-Fast 24-TPC KV Packer for Direct SRAM MME Attention (Verify K=6 & Draft K=5!).
// Gathers [win_kv, cmp_kv] (or [mtp_win_kv, draft_kv]) into contiguous SRAM kv_out [512, N_kv, G]:
//   mode == 0 (Verify per-stream, G = B):
//     pos0 = pos_buf[b * 6]; w_lo = max(0, pos0 - (win_size - 1)); n_win = (pos0 + 5) - w_lo + 1 (<= 133).
//     j in [0 .. n_win-1]               -> win_kv[(w_lo + j) % win_cap, b]
//     j in [n_win .. n_win+clen_max-1]  -> cmp_kv[j - n_win, b] (if has_cmp != 0, clen_max = (ratio==2)?((pos0+6)>>1):(pos0+6))
//     remaining j < N_kv                -> 0.0 (safe against NaN in MME matmul!)
//   mode == 1 (Draft per-stream, G = B):
//     npos = pos_buf[b] (next_pos_buf); p_start = max(0, npos - win_size); n_win = npos - p_start (<= 128).
//     j in [0 .. n_win-1]               -> win_kv[(p_start + j) % win_cap, b]
//     j in [n_win .. n_win+4]           -> cmp_kv[b * 5 + (j - n_win), 0] (alias for draft_kv!)
//     remaining j < N_kv                -> 0.0
//   mode == 2 (Verify per-token general sparse 1M-ctx, G = 6*B, N_kv = 640):
//     pos = pos_buf[t]; b = t / 6; w_lo = max(0, pos - (win_size - 1)); n_win = pos - w_lo + 1 (<= 128).
//     j in [0 .. n_win-1]               -> win_kv[(w_lo + j) % win_cap, b]
//     j in [128 .. 128+topk-1]          -> cmp_kv[c_idxs[j-128, t], b] if c_idxs >= 0 else 0.0
//     remaining j < N_kv                -> 0.0
//
// Tensors (TPC dim 0 fastest):
//   win_kv  bf16 [512, win_cap, B]
//   cmp_kv  bf16 [512, cmp_cap, B]   (or draft_kv [512, 5*B, 1] when mode==1)
//   c_idxs  i32  [512, T]            (used only in mode==2)
//   pos_buf i32  [T]                 (pos_buf[6*B] for mode 0/2, next_pos_buf[B] for mode 1)
//   kv_out  bf16 [512, N_kv, G]      (contiguous in 48 MiB SRAM!)
// Index space: [N_kv * G] split across 24 TPCs (100% utilization!).
// Params: mode (0,1,2), has_cmp (0,1), ratio (0,1,2), win_size (128).
#include "g2m_math_gaudi2.h"

void main(tensor win_kv, tensor cmp_kv, tensor c_idxs, tensor pos_buf, tensor kv_out,
          int mode, int has_cmp, int ratio, int win_size)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int N_kv = get_dim_size(kv_out, 1);
    const int win_only = (mode == 2 && has_cmp == 2);
    const int linear_win = (win_size >> 16) & 1;
    const int ws = win_size & 1023;
    const int win_cap = get_dim_size(win_kv, 1);
    const int mask = win_cap - 1;
    const int is_pow2 = (win_cap > 0) && ((win_cap & mask) == 0);
    const bfloat128 zero = (bfloat128)0;
    const int is_gen_tree = g2m_pos_is_gen_tree(pos_buf);
    int is_tree = is_gen_tree;
    int tree_pos0 = 0;
    int gen_N = 6, gen_nr2 = 0;
    if (is_gen_tree) {
        int5 m17c = {17, 0, 0, 0, 0}, p0c = {18, 0, 0, 0, 0};
        const int m17 = s_i32_ld_g((__global__ int*)gen_addr(m17c, pos_buf));
        gen_N = m17 & 0xff;
        gen_nr2 = (m17 >> 8) & 0xff;
        tree_pos0 = s_i32_ld_g((__global__ int*)gen_addr(p0c, pos_buf));
    } else if (mode == 2 && get_dim_size(kv_out, 2) == 6) {
        int5 p0c = {0, 0, 0, 0, 0}, p1c = {1, 0, 0, 0, 0}, p4c = {4, 0, 0, 0, 0};
        tree_pos0 = s_i32_ld_g((__global__ int*)gen_addr(p0c, pos_buf));
        is_tree = (s_i32_ld_g((__global__ int*)gen_addr(p1c, pos_buf)) == tree_pos0 + 1) &&
                  (s_i32_ld_g((__global__ int*)gen_addr(p4c, pos_buf)) == tree_pos0 + 1);
    }

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int g = win_only ? (pp >> 7) : (pp / N_kv);
        const int j = win_only ? (pp & 127) : (pp - g * N_kv);

        int src_kind = 0;  // 0=zero, 1=win_kv, 2=cmp_kv
        int src_slot = 0;
        int src_b = 0;

        if (mode == 0) {
            int5 pc = {g * 6, 0, 0, 0, 0};
            const int pos0 = is_gen_tree ? tree_pos0 : s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int w_lo = (pos0 >= win_size - 1) ? (pos0 - (win_size - 1)) : 0;
            const int span_n = is_gen_tree ? gen_N : 6;
            const int n_win = (pos0 + span_n - 1) - w_lo + 1;
            if (j < n_win) {
                const int p = w_lo + j;
                src_kind = 1;
                src_slot = is_pow2 ? (p & mask) : (p % win_cap);
                src_b = g;
            } else if (has_cmp) {
                const int clen_max = is_gen_tree
                    ? ((ratio == 2) ? ((pos0 >> 1) + gen_nr2) : (pos0 + gen_N))
                    : ((ratio == 2) ? ((pos0 + 6) >> 1) : (pos0 + 6));
                const int cj = j - n_win;
                if (cj < clen_max) {
                    src_kind = 2;
                    src_slot = cj;
                    src_b = g;
                }
            }
        } else if (mode == 1) {
            int5 pc = {g, 0, 0, 0, 0};
            const int npos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int p_start = (npos > win_size) ? (npos - win_size) : 0;
            const int n_win = npos - p_start;
            if (j < n_win) {
                const int p = p_start + j;
                src_kind = 1;
                src_slot = is_pow2 ? (p & mask) : (p % win_cap);
                src_b = g;
            } else if (j < n_win + 5) {
                src_kind = 2;
                src_slot = g * 5 + (j - n_win);
                src_b = 0;
            }
        } else if (mode == 2) {
            // mode == 2: general per-token sparse (g = t = b*6 + k), fixed layout: [0..127]=win, [128..639]=cmp!
            int5 pc = {g, 0, 0, 0, 0};
            const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int b = is_gen_tree ? 0 : (g / 6);
            const int w_lo = (pos >= win_size - 1) ? (pos - (win_size - 1)) : 0;
            const int n_win = pos - w_lo + 1;
            if (j < 128) {
                if (j < n_win) {
                    int p = w_lo + j;
                    if (is_gen_tree && p >= tree_pos0) {
                        const int anc_vis = g2m_gen_tree_anc_mask(pos_buf, g);
                        p = tree_pos0 + g2m_gen_tree_nth_anc(anc_vis, p - tree_pos0);
                    } else if (!is_gen_tree && is_tree && g >= 4 && p > tree_pos0) {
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
            // mode == 3: T=128 prefill shared KV (G = 1, N_kv = 256 or 768): [0..255]=win, [256..767]=cmp!
            int5 pc = {0, 0, 0, 0, 0};
            const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int w_lo = (pos0 >= ws - 1) ? (pos0 - (ws - 1)) : 0;
            const int n_win = (pos0 + 127) - w_lo + 1;
            if (j < 256) {
                if (j < n_win) {
                    const int p = w_lo + j;
                    src_kind = 1;
                    src_slot = linear_win ? (ws + p - pos0) : (is_pow2 ? (p & mask) : (p % win_cap));
                    src_b = 0;
                }
            } else if (has_cmp) {
                const int clen_max = (ratio == 2) ? ((pos0 + 128) >> 1) : (pos0 + 128);
                const int cj = j - 256;
                if (cj < clen_max) {
                    src_kind = 2;
                    src_slot = cj;
                    src_b = 0;
                }
            }
        } else if (mode == -12) {
            // mode == -12: Single-slot K=12 dense/short-ctx (G=1, b=0)
            int5 pc = {0, 0, 0, 0, 0};
            const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int w_lo = (pos0 >= ws - 1) ? (pos0 - (ws - 1)) : 0;
            const int n_win = (pos0 + 11) - w_lo + 1;
            if (j < n_win) {
                const int p = w_lo + j;
                src_kind = 1;
                src_slot = is_pow2 ? (p & mask) : (p % win_cap);
                src_b = 0;
            } else if (has_cmp) {
                const int clen_max = (ratio == 2) ? ((pos0 + 12) >> 1) : (pos0 + 12);
                const int cj = j - n_win;
                if (cj < clen_max) {
                    src_kind = 2;
                    src_slot = cj;
                    src_b = 0;
                }
            }
        } else if (mode == -13) {
            // mode == -13: Single-slot K=12 per-token sparse (G=12, b=0)
            int5 pc = {g, 0, 0, 0, 0};
            const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
            const int n_win = pos - w_lo + 1;
            if (j < 128) {
                if (j < n_win) {
                    const int p = w_lo + j;
                    src_kind = 1;
                    src_slot = is_pow2 ? (p & mask) : (p % win_cap);
                    src_b = 0;
                }
            } else if (has_cmp) {
                int5 ic = {j - 128, g, 0, 0, 0};
                const int cs = s_i32_ld_g((__global__ int*)gen_addr(ic, c_idxs));
                if (cs >= 0) {
                    src_kind = 2;
                    src_slot = cs;
                    src_b = 0;
                }
            }
        } else if (mode < 0) {
            // mode == -1: T=1 single-token dense/short-ctx (G=1, N_kv=256): [0..n_win-1]=win, [n_win..n_win+clen-1]=cmp!
            int5 pc = {0, 0, 0, 0, 0};
            const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
            const int n_win = pos - w_lo + 1;
            if (j < n_win) {
                const int p = w_lo + j;
                src_kind = 1;
                src_slot = is_pow2 ? (p & mask) : (p % win_cap);
                src_b = 0;
            } else if (has_cmp) {
                const int clen = (ratio == 2) ? ((pos + 1) >> 1) : (pos + 1);
                const int cj = j - n_win;
                if (cj < clen) {
                    src_kind = 2;
                    src_slot = cj;
                    src_b = 0;
                }
            }
        } else {
            // mode >= 4: T=128 prefill per-token sparse wave (t_base = mode - 4; N_kv=512 if has_cmp==3 else 640)!
            const int t_glob = (mode - 4) + g;
            if (has_cmp == 3) {
                int5 ic = {j, t_glob, 0, 0, 0};
                const int cs = s_i32_ld_g((__global__ int*)gen_addr(ic, c_idxs));
                if (cs >= 0) {
                    src_kind = 2;
                    src_slot = cs;
                    src_b = 0;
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
                        src_b = 0;
                    }
                } else if (has_cmp) {
                    int5 ic = {j - 128, t_glob, 0, 0, 0};
                    const int cs = s_i32_ld_g((__global__ int*)gen_addr(ic, c_idxs));
                    if (cs >= 0) {
                        src_kind = 2;
                        src_slot = cs;
                        src_b = 0;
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
            int5 ic = {0, src_slot, src_b, 0, 0};
            const bfloat128 v0 = v_bf16_ld_tnsr_b(ic, win_kv, SW_L0CS); ic[0] = 128;
            const bfloat128 v1 = v_bf16_ld_tnsr_b(ic, win_kv, SW_L0CS); ic[0] = 256;
            const bfloat128 v2 = v_bf16_ld_tnsr_b(ic, win_kv, SW_L0CS); ic[0] = 384;
            const bfloat128 v3 = v_bf16_ld_tnsr_b(ic, win_kv, SW_L0CS);
            v_bf16_st_tnsr(oc, kv_out, v0); oc[0] = 128;
            v_bf16_st_tnsr(oc, kv_out, v1); oc[0] = 256;
            v_bf16_st_tnsr(oc, kv_out, v2); oc[0] = 384;
            v_bf16_st_tnsr(oc, kv_out, v3);
        } else {
            int5 ic = {0, src_slot, src_b, 0, 0};
            const bfloat128 v0 = v_bf16_ld_tnsr_b(ic, cmp_kv, SW_L0CS); ic[0] = 128;
            const bfloat128 v1 = v_bf16_ld_tnsr_b(ic, cmp_kv, SW_L0CS); ic[0] = 256;
            const bfloat128 v2 = v_bf16_ld_tnsr_b(ic, cmp_kv, SW_L0CS); ic[0] = 384;
            const bfloat128 v3 = v_bf16_ld_tnsr_b(ic, cmp_kv, SW_L0CS);
            v_bf16_st_tnsr(oc, kv_out, v0); oc[0] = 128;
            v_bf16_st_tnsr(oc, kv_out, v1); oc[0] = 256;
            v_bf16_st_tnsr(oc, kv_out, v2); oc[0] = 384;
            v_bf16_st_tnsr(oc, kv_out, v3);
        }
    }
}
