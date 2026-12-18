// DSV4.1f Phase 9C W9C-4A: Multi-Stream Width-2 0Tr-FGCB-Tree (N=6) Parallel Depth-Step Merger & Assembler!
// Theorem: Every rooted tree with N=6 nodes has <=2 parents with children at any depth d>=1 (1+3+3=7>6),
// so width-2 expansion (B_in=1 at depth 0, B_in=2 at depths 1..4 -> 9 total pool entries/stream) is 100% lossless!
// Runs B_local in {4, 8} streams 100% IN PARALLEL on B_local TPCs with 256B-cacheline-disjoint per-stream outputs!
// Supports BOTH T == 0.0 (Greedy exact Top-16 probs + Best-First N=6) AND T > 0 (Lossless Eq. 11 Top-64 WoR)!
//
// Zero VLM spills (pure SPU merge + vector pack-store only), zero st_g, zero Pitfall #23.1/#24A/#24B/#25:
//   - step_idx < 4 : strict Phase-1 READ(tree_state) -> Phase-2 COMPUTE(SLM) -> Phase-3 WRITE(tree_state, next_prev)
//   - step_idx == 4: tree_state is strictly READ-ONLY; writes ONLY to out_buf!
//
// Tensors (TPC dim 0 fastest):
//   in_recv    f32 [64, B_rows, 4]   (4 chunks x 16 sorted candidates per row; row = s at step 0, 2*s+w at step 1..4)
//   tree_state f32 [64, 32, B_local] (per-stream state in sc_.dfly_cand_ids[0..64K): r0=cfg, r1=u64, r2..3=pool, r4=pre, r6..14=qp, r15..23=qi)
//   next_prev  i32 [64, B_local]     (sc_.dfly_cand_ids + 81920: full 256B row/stream -> 0 Pitfall #25!)
//   out_buf    f32 [64, 96]          (sc_.draft_stoch_out: rows 0..B-1 = 256B headers; rows 8+s*10..+9 = compact q_table for T>0)
// Index space: [B_local]. Param: step_idx (0..4).
#include "g2m_math_gaudi2.h"

// All arrays placed in file-scope scalar SLM (~2.5 KiB total, << 16 KiB Gaudi2 SLM, 0 stack alloca, 0 VLM spills!)
__local__ float cur_q_p[128];
__local__ int   cur_q_i[128];
__local__ float r_vals[64];
__local__ int   r_ids[64];
__local__ float r_m[4];
__local__ float r_z[4];
__local__ int   r_ptr[4];
__local__ int   pool_tok[9];
__local__ int   pool_par[9];
__local__ int   pool_dep[9];
__local__ float pool_path_p[9];
__local__ int   pool_child_r[9];
__local__ int   pool_valid[9];
__local__ int   predrawn_idx[36];
__local__ float u_loc[8];
__local__ int   next_tok2[2];
__local__ int   b_nr[2];
__local__ unsigned int b_ulo[2];
__local__ unsigned int b_uhi[2];
__local__ int   t_tok[8];
__local__ int   t_par[8];
__local__ int   t_dep[8];
__local__ float t_path_p[8];
__local__ int   t_pidx[8];
__local__ int   t_done[8];
__local__ int   t_nr[8];
__local__ int   t_has_child[8];
__local__ unsigned int t_ulo[8];
__local__ unsigned int t_uhi[8];
__local__ int   node_qslot[6];
__local__ int   qslot_pidx[6];

static inline float g2m_sexp_tbb(float x) {
    float xc = (x < -87.0f) ? -87.0f : ((x > 88.0f) ? 88.0f : x);
    float t = xc * 1.4426950408889634f;
    int n = (t >= 0.0f) ? (int)(t + 0.5f) : (int)(t - 0.5f);
    float f = t - (float)n;
    float p = 0.0013333558f;
    p = p * f + 0.0096181291f;
    p = p * f + 0.0555041087f;
    p = p * f + 0.2402265070f;
    p = p * f + 0.6931471806f;
    p = p * f + 1.0f;
    return p * as_float((n + 127) << 23);
}

static inline void tbb_merge_parent(tensor in_recv, int recv_row, int b, int is_stoch,
                                    float inv_temp, int top_k_raw, float top_p, float cut_n) {
    const int b64 = b << 6;
    float m_glob = -1.0e30f;
    for (int r = 0; r < 4; ++r) {
        int5 zc = {32, recv_row, r, 0, 0};
        int5 mc = {33, recv_row, r, 0, 0};
        r_z[r] = s_f32_ld_g((__global__ float*)gen_addr(zc, in_recv));
        r_m[r] = s_f32_ld_g((__global__ float*)gen_addr(mc, in_recv));
        if (r_m[r] > m_glob) m_glob = r_m[r];
        const int r16 = r << 4;
        for (int k = 0; k < 16; ++k) {
            int5 vc = {k,      recv_row, r, 0, 0};
            int5 ic = {16 + k, recv_row, r, 0, 0};
            r_vals[r16 + k] = s_f32_ld_g((__global__ float*)gen_addr(vc, in_recv));
            r_ids[r16 + k]  = s_i32_ld_g((__global__ int*)gen_addr(ic, in_recv));
        }
        r_ptr[r] = 0;
    }

    for (int j = 0; j < 64; ++j) {
        cur_q_p[b64 + j] = 0.0f;
        cur_q_i[b64 + j] = -1;
    }

    const int k_lim = is_stoch ? ((top_k_raw > 0 && top_k_raw < 64) ? top_k_raw : 64) : 16;
    int n_out = 0;
    float max_merged = -1.0e30f;
#pragma loop_unroll(1)
    for (int k = 0; k < k_lim; ++k) {
        int best_r = -1;
        float best_v = -1.0e30f;
        int best_id = 0x7fffffff;
        for (int r = 0; r < 4; ++r) {
            const int pr = r_ptr[r];
            if (pr >= 16) continue;
            const int idx_r = (r << 4) + pr;
            const int id = r_ids[idx_r];
            if (id < 0 || id >= 0x7ffffd) { r_ptr[r] = 16; continue; }
            const float v = r_vals[idx_r];
            if (best_r < 0 || v > best_v || (v == best_v && id < best_id)) {
                best_r = r;
                best_v = v;
                best_id = id;
            }
        }
        if (best_r < 0 || best_v < -1.0e29f) break;
        r_ptr[best_r] = r_ptr[best_r] + 1;
        if (n_out == 0) max_merged = best_v;
        cur_q_p[b64 + n_out] = best_v;
        cur_q_i[b64 + n_out] = best_id;
        ++n_out;
    }

    if (!is_stoch) {
        float z_glob = 0.0f;
        for (int r = 0; r < 4; ++r) {
            if (r_z[r] > 0.0f) z_glob += r_z[r] * g2m_sexp_tbb(r_m[r] - m_glob);
        }
        const float inv_z = (z_glob > 1.0e-38f) ? g2m_srecip(z_glob) : 1.0f;
        for (int j = 0; j < n_out; ++j) {
            cur_q_p[b64 + j] = g2m_sexp_tbb(cur_q_p[b64 + j] - m_glob) * inv_z;
        }
        return;
    }

    float sum_k = 0.0f;
    int lim = 0;
    for (int j = 0; j < n_out; ++j) {
        const float d = (cur_q_p[b64 + j] - max_merged) * inv_temp;
        if (d < -cut_n) {
            cur_q_p[b64 + j] = 0.0f;
            cur_q_i[b64 + j] = -1;
            continue;
        }
        const float w = g2m_sexp_tbb(d);
        cur_q_p[b64 + j] = w;
        sum_k += w;
        lim = j + 1;
    }
    int keep = lim;
    float final_sum = sum_k;
    if (top_p > 0.0f && top_p < 1.0f && lim > 1 && sum_k > 0.0f) {
        const float thr = top_p * sum_k;
        float cum = 0.0f;
        for (int j = 0; j < lim; ++j) {
            cum += cur_q_p[b64 + j];
            if (cum >= thr) {
                keep = j + 1;
                final_sum = cum;
                break;
            }
        }
    }
    const float inv_s = (final_sum > 1.0e-38f) ? g2m_srecip(final_sum) : 0.0f;
    for (int j = 0; j < 64; ++j) {
        if (j < keep && inv_s > 0.0f) {
            cur_q_p[b64 + j] *= inv_s;
        } else {
            cur_q_p[b64 + j] = 0.0f;
            cur_q_i[b64 + j] = -1;
        }
    }
}

static inline int tbb_draw_wor_slm(int b, unsigned int used_lo, unsigned int used_hi, float u_val) {
    const int b64 = b << 6;
    float rem = 0.0f;
    int first_avail = -1;
    for (int j = 0; j < 64; ++j) {
        const unsigned int bit = 1u << (j & 31);
        const int used = (j < 32) ? ((used_lo & bit) != 0u) : ((used_hi & bit) != 0u);
        if (used) continue;
        const float p = cur_q_p[b64 + j];
        if (p <= 0.0f || cur_q_i[b64 + j] < 0) continue;
        if (first_avail < 0) first_avail = j;
        rem += p;
    }
    if (first_avail < 0 || rem <= 1.0e-12f) return -1;
    float target = u_val * rem;
    int picked = first_avail;
    for (int j = first_avail; j < 64; ++j) {
        const unsigned int bit = 1u << (j & 31);
        const int used = (j < 32) ? ((used_lo & bit) != 0u) : ((used_hi & bit) != 0u);
        if (used) continue;
        const float p = cur_q_p[b64 + j];
        if (p <= 0.0f || cur_q_i[b64 + j] < 0) continue;
        picked = j;
        target -= p;
        if (target <= 0.0f) break;
    }
    return picked;
}

static inline float tbb_get_qp_ro(tensor tree_state, int s, int p_idx, int j) {
    if (p_idx >= 7) return cur_q_p[((p_idx - 7) << 6) + j];
    int5 pc = {j, 6 + p_idx, s, 0, 0};
    return s_f32_ld_g((__global__ float*)gen_addr(pc, tree_state));
}

static inline int tbb_get_qi_ro(tensor tree_state, int s, int p_idx, int j) {
    if (p_idx >= 7) return cur_q_i[((p_idx - 7) << 6) + j];
    int5 ic = {j, 15 + p_idx, s, 0, 0};
    return s_i32_ld_g((__global__ int*)gen_addr(ic, tree_state));
}

static inline int tbb_draw_wor_ro(tensor tree_state, int s, int p_idx,
                                  unsigned int used_lo, unsigned int used_hi, float u_val) {
    float rem = 0.0f;
    int first_avail = -1;
    for (int j = 0; j < 64; ++j) {
        const unsigned int bit = 1u << (j & 31);
        const int used = (j < 32) ? ((used_lo & bit) != 0u) : ((used_hi & bit) != 0u);
        if (used) continue;
        const float p = tbb_get_qp_ro(tree_state, s, p_idx, j);
        const int id = tbb_get_qi_ro(tree_state, s, p_idx, j);
        if (p <= 0.0f || id < 0) continue;
        if (first_avail < 0) first_avail = j;
        rem += p;
    }
    if (first_avail < 0 || rem <= 1.0e-12f) return -1;
    float target = u_val * rem;
    int picked = first_avail;
    for (int j = first_avail; j < 64; ++j) {
        const unsigned int bit = 1u << (j & 31);
        const int used = (j < 32) ? ((used_lo & bit) != 0u) : ((used_hi & bit) != 0u);
        if (used) continue;
        const float p = tbb_get_qp_ro(tree_state, s, p_idx, j);
        const int id = tbb_get_qi_ro(tree_state, s, p_idx, j);
        if (p <= 0.0f || id < 0) continue;
        picked = j;
        target -= p;
        if (target <= 0.0f) break;
    }
    return picked;
}

void main(tensor in_recv, tensor tree_state, tensor next_prev, tensor out_buf, int step_idx)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int64 pos0 = (int64)read_lane_id_4b_b();
    const int B_in = (step_idx == 0) ? 1 : 2;
    const int p_base = (step_idx == 0) ? 0 : (1 + ((step_idx - 1) << 1));

    for (int s = start[0]; s < end[0]; ++s) {
        // =========================================================================
        // PHASE 1: READ ALL NEEDED INPUTS FROM tree_state[:, :, s] BEFORE ANY WRITE!
        // =========================================================================
        int5 c0 = {0, 0, s, 0, 0};
        const int target_N_raw = s_i32_ld_g((__global__ int*)gen_addr(c0, tree_state));
        const int target_N = (target_N_raw >= 1 && target_N_raw <= 6) ? target_N_raw : 6;
        c0[0] = 1; const int mode_flags = s_i32_ld_g((__global__ int*)gen_addr(c0, tree_state));
        c0[0] = 2; const float inv_temp = s_f32_ld_g((__global__ float*)gen_addr(c0, tree_state));
        c0[0] = 3; const int top_k_raw  = s_i32_ld_g((__global__ int*)gen_addr(c0, tree_state));
        c0[0] = 4; const float top_p    = s_f32_ld_g((__global__ float*)gen_addr(c0, tree_state));
        c0[0] = 5; const float cut_n    = s_f32_ld_g((__global__ float*)gen_addr(c0, tree_state));
        c0[0] = 6; const int anchor_tok = s_i32_ld_g((__global__ int*)gen_addr(c0, tree_state));

        const int is_stoch     = (mode_flags & 1) != 0;
        const int force_linear = (mode_flags & 2) != 0;
        const int allow_tree   = (mode_flags & 4) != 0;
        const int use_tree     = allow_tree && !force_linear;

        if (step_idx == 0) {
            for (int p = 0; p < 9; ++p) {
                pool_tok[p] = anchor_tok;
                pool_par[p] = -1;
                pool_dep[p] = 0;
                pool_path_p[p] = 0.0f;
                pool_child_r[p] = 0;
                pool_valid[p] = 0;
            }
            pool_path_p[0] = 1.0f;
            pool_valid[0] = 1;
            for (int k = 0; k < 36; ++k) predrawn_idx[k] = -1;
        } else {
            for (int p = 0; p < 9; ++p) {
                int5 r2a = {p,      2, s, 0, 0};
                int5 r2b = {16 + p, 2, s, 0, 0};
                int5 r2c = {32 + p, 2, s, 0, 0};
                int5 r3a = {p,      3, s, 0, 0};
                int5 r3b = {16 + p, 3, s, 0, 0};
                int5 r3c = {32 + p, 3, s, 0, 0};
                pool_tok[p]     = s_i32_ld_g((__global__ int*)gen_addr(r2a, tree_state));
                pool_par[p]     = s_i32_ld_g((__global__ int*)gen_addr(r2b, tree_state));
                pool_dep[p]     = s_i32_ld_g((__global__ int*)gen_addr(r2c, tree_state));
                pool_path_p[p]  = s_f32_ld_g((__global__ float*)gen_addr(r3a, tree_state));
                pool_child_r[p] = s_i32_ld_g((__global__ int*)gen_addr(r3b, tree_state));
                pool_valid[p]   = s_i32_ld_g((__global__ int*)gen_addr(r3c, tree_state));
            }
            if (is_stoch) {
                for (int k = 0; k < 36; ++k) {
                    int5 r4 = {k, 4, s, 0, 0};
                    predrawn_idx[k] = s_i32_ld_g((__global__ int*)gen_addr(r4, tree_state));
                }
            }
        }

        if (is_stoch) {
            for (int b = 0; b < B_in; ++b) {
                const int pi = p_base + b;
                for (int r = 0; r < 4; ++r) {
                    int5 uc = {pi * 4 + r, 1, s, 0, 0};
                    u_loc[b * 4 + r] = s_f32_ld_g((__global__ float*)gen_addr(uc, tree_state));
                }
            }
        }

        // =========================================================================
        // PHASE 2: 4-WAY MERGE FOR B_in (1 or 2) PARENTS OF THIS STREAM
        // =========================================================================
        for (int b = 0; b < B_in; ++b) {
            const int pi = p_base + b;
            const int b64 = b << 6;
            if (!pool_valid[pi]) {
                for (int j = 0; j < 64; ++j) {
                    cur_q_p[b64 + j] = 0.0f;
                    cur_q_i[b64 + j] = -1;
                }
                if (is_stoch) {
                    for (int r = 0; r < 4; ++r) predrawn_idx[pi * 4 + r] = -1;
                }
                continue;
            }
            const int recv_row = (step_idx == 0) ? s : ((s << 1) + b);
            tbb_merge_parent(in_recv, recv_row, b, is_stoch, inv_temp, top_k_raw, top_p, cut_n);
            if (is_stoch) {
                unsigned int ulo = 0u, uhi = 0u;
                for (int r = 0; r < 4; ++r) {
                    const int idx_r = tbb_draw_wor_slm(b, ulo, uhi, u_loc[b * 4 + r]);
                    predrawn_idx[pi * 4 + r] = idx_r;
                    if (idx_r >= 0) {
                        if (idx_r < 32) ulo |= (1u << idx_r);
                        else uhi |= (1u << (idx_r - 32));
                    }
                }
            }
        }

        // =========================================================================
        // CASE A: step_idx < 4 -> SELECT NEXT 2 PARENTS P_{step_idx+1}[0..1] & WRITE
        // =========================================================================
        if (step_idx < 4) {
            const int dst_base = 1 + (step_idx << 1);
            for (int k = 0; k < 2; ++k) {
                next_tok2[k] = anchor_tok;
                pool_tok[dst_base + k] = anchor_tok;
                pool_par[dst_base + k] = -1;
                pool_dep[dst_base + k] = step_idx + 1;
                pool_path_p[dst_base + k] = 0.0f;
                pool_child_r[dst_base + k] = 0;
                pool_valid[dst_base + k] = 0;
            }

            if (!use_tree) {
                const int pi0 = p_base;
                const int idx0 = is_stoch ? predrawn_idx[pi0 * 4 + 0] : 0;
                if (idx0 >= 0 && cur_q_i[idx0] >= 0) {
                    const int tk = cur_q_i[idx0];
                    const float pr = cur_q_p[idx0];
                    pool_tok[dst_base] = tk;
                    pool_par[dst_base] = pi0;
                    pool_dep[dst_base] = step_idx + 1;
                    pool_path_p[dst_base] = pool_path_p[pi0] * pr;
                    pool_child_r[dst_base] = 0;
                    pool_valid[dst_base] = 1;
                    next_tok2[0] = tk;
                    next_tok2[1] = tk;
                }
            } else {
                for (int b = 0; b < 2; ++b) {
                    b_nr[b] = 0;
                    b_ulo[b] = 0u;
                    b_uhi[b] = 0u;
                }
                for (int k = 0; k < 2; ++k) {
                    int best_b = -1;
                    float best_sc = -1.0f;
                    float best_edge = 0.0f;
                    for (int b = 0; b < B_in; ++b) {
                        const int pi = p_base + b;
                        if (!pool_valid[pi]) continue;
                        const int r = b_nr[b];
                        if (r >= 2) continue;
                        const int b64 = b << 6;
                        float edge_sc = 0.0f;
                        if (!is_stoch) {
                            if (cur_q_i[b64 + r] < 0) continue;
                            edge_sc = cur_q_p[b64 + r];
                        } else {
                            const float q0 = cur_q_p[b64 + 0];
                            if (q0 <= 0.0f || cur_q_i[b64 + 0] < 0) continue;
                            const float alpha0 = 0.45f + 0.42f * q0;
                            if (r == 0) {
                                edge_sc = alpha0;
                            } else {
                                float rem_m = 0.0f;
                                for (int j = 0; j < 64; ++j) {
                                    const unsigned int bit = 1u << (j & 31);
                                    const int used = (j < 32) ? ((b_ulo[b] & bit) != 0u) : ((b_uhi[b] & bit) != 0u);
                                    if (!used && cur_q_i[b64 + j] >= 0) rem_m += cur_q_p[b64 + j];
                                }
                                if (rem_m <= 1.0e-6f) continue;
                                edge_sc = (1.0f - alpha0) * rem_m;
                            }
                        }
                        if (edge_sc <= 0.0f) continue;
                        const float sc = pool_path_p[pi] * edge_sc;
                        if (sc > best_sc) {
                            best_sc = sc;
                            best_b = b;
                            best_edge = edge_sc;
                        }
                    }
                    if (best_b < 0) break;
                    const int pi = p_base + best_b;
                    const int b64 = best_b << 6;
                    const int r = b_nr[best_b];
                    b_nr[best_b] = r + 1;
                    const int idx_c = is_stoch ? predrawn_idx[pi * 4 + r] : r;
                    if (idx_c < 0 || cur_q_i[b64 + idx_c] < 0) {
                        --k;
                        b_nr[best_b] = 2;
                        continue;
                    }
                    if (is_stoch) {
                        if (idx_c < 32) b_ulo[best_b] |= (1u << idx_c);
                        else b_uhi[best_b] |= (1u << (idx_c - 32));
                    }
                    const int tk = cur_q_i[b64 + idx_c];
                    const float pr = cur_q_p[b64 + idx_c];
                    pool_tok[dst_base + k] = tk;
                    pool_par[dst_base + k] = pi;
                    pool_dep[dst_base + k] = step_idx + 1;
                    pool_path_p[dst_base + k] = pool_path_p[pi] * (is_stoch ? best_edge : pr);
                    pool_child_r[dst_base + k] = r;
                    pool_valid[dst_base + k] = 1;
                    next_tok2[k] = tk;
                }
                if (!pool_valid[dst_base + 1]) next_tok2[1] = next_tok2[0];
            }

            // PHASE 3 (WRITE ONLY to tree_state[:, :, s] & next_prev[:, s] — 100% 256B-disjoint!)
            for (int b = 0; b < B_in; ++b) {
                const int pi = p_base + b;
                const int b64 = b << 6;
                float64 vp = (float64)0.0f;
                int64   vi = (int64)(-1);
                for (int j = 0; j < 64; ++j) {
                    vp = v_f32_sel_eq_i32_b(pos0, j, (float64)cur_q_p[b64 + j], vp);
                    vi = v_i32_sel_eq_i32_b(pos0, j, (int64)cur_q_i[b64 + j], vi);
                }
                int5 pc = {0, 6 + pi, s, 0, 0};
                int5 ic = {0, 15 + pi, s, 0, 0};
                v_f32_st_tnsr(pc, tree_state, vp);
                v_i32_st_tnsr(ic, tree_state, vi);
            }
            {
                int64 r2 = (int64)0;
                int64 r3 = (int64)0;
                for (int p = 0; p < 9; ++p) {
                    r2 = v_i32_sel_eq_i32_b(pos0, p,      (int64)pool_tok[p], r2);
                    r2 = v_i32_sel_eq_i32_b(pos0, 16 + p, (int64)pool_par[p], r2);
                    r2 = v_i32_sel_eq_i32_b(pos0, 32 + p, (int64)pool_dep[p], r2);
                    r3 = v_i32_sel_eq_i32_b(pos0, p,      (int64)as_int(pool_path_p[p]), r3);
                    r3 = v_i32_sel_eq_i32_b(pos0, 16 + p, (int64)pool_child_r[p], r3);
                    r3 = v_i32_sel_eq_i32_b(pos0, 32 + p, (int64)pool_valid[p], r3);
                }
                int5 o2 = {0, 2, s, 0, 0};
                int5 o3 = {0, 3, s, 0, 0};
                v_i32_st_tnsr(o2, tree_state, r2);
                v_i32_st_tnsr(o3, tree_state, r3);
            }
            if (is_stoch) {
                int64 r4 = (int64)(-1);
                for (int k = 0; k < 36; ++k) {
                    r4 = v_i32_sel_eq_i32_b(pos0, k, (int64)predrawn_idx[k], r4);
                }
                int5 o4 = {0, 4, s, 0, 0};
                v_i32_st_tnsr(o4, tree_state, r4);
            }
            {
                int64 np = (int64)next_tok2[0];
                np = v_i32_sel_eq_i32_b(pos0, 1, (int64)next_tok2[1], np);
                int5 nc = {0, s, 0, 0, 0};
                v_i32_st_tnsr(nc, next_prev, np);
            }
            continue;
        }

        // =========================================================================
        // CASE B: step_idx == 4 -> FINAL GLOBAL BEST-FIRST N=6 TREE ASSEMBLY!
        //         tree_state is STRICTLY READ-ONLY here; writes ONLY to out_buf!
        // =========================================================================
        for (int i = 0; i < 8; ++i) {
            t_tok[i] = anchor_tok;
            t_par[i] = 0;
            t_dep[i] = 1;
            t_path_p[i] = 0.0f;
            t_pidx[i] = -1;
            t_done[i] = 0;
            t_nr[i] = 0;
            t_has_child[i] = 0;
            t_ulo[i] = 0u;
            t_uhi[i] = 0u;
        }
        t_tok[0] = anchor_tok;
        t_par[0] = -1;
        t_dep[0] = 0;
        t_path_p[0] = 1.0f;
        t_pidx[0] = 0;

        int actual_N = 1;
        int extra_u_cnt = 0;

        if (!use_tree) {
            for (int t = 1; t < target_N; ++t) {
                const int u = t - 1;
                const int pi_u = t_pidx[u];
                if (pi_u < 0) break;
                const int idx_c = is_stoch ? predrawn_idx[pi_u * 4 + 0] : 0;
                if (idx_c < 0) break;
                const int tk = tbb_get_qi_ro(tree_state, s, pi_u, idx_c);
                if (tk < 0) break;
                t_tok[t] = tk;
                t_par[t] = u;
                t_dep[t] = t;
                t_has_child[u] = 1;
                int child_pi = -1;
                for (int p = 1; p < 9; ++p) {
                    if (pool_valid[p] && pool_par[p] == pi_u && pool_child_r[p] == 0) {
                        child_pi = p;
                        break;
                    }
                }
                t_pidx[t] = child_pi;
                actual_N = t + 1;
            }
        } else {
            for (int iter = 0; iter < 16 && actual_N < target_N; ++iter) {
                int best_u = -1;
                float best_sc = -1.0f;
                float best_edge = 0.0f;
                for (int u = 0; u < actual_N; ++u) {
                    const int pi_u = t_pidx[u];
                    if (pi_u < 0 || t_done[u] || t_dep[u] >= 5) continue;
                    const int r = t_nr[u];
                    float edge_sc = 0.0f;
                    if (!is_stoch) {
                        if (r >= 16) continue;
                        if (tbb_get_qi_ro(tree_state, s, pi_u, r) < 0) continue;
                        edge_sc = tbb_get_qp_ro(tree_state, s, pi_u, r);
                    } else {
                        const float q0 = tbb_get_qp_ro(tree_state, s, pi_u, 0);
                        if (q0 <= 0.0f || tbb_get_qi_ro(tree_state, s, pi_u, 0) < 0) continue;
                        const float alpha0 = 0.45f + 0.42f * q0;
                        if (r == 0) {
                            edge_sc = alpha0;
                        } else {
                            float rem_m = 0.0f;
                            for (int j = 0; j < 64; ++j) {
                                const unsigned int bit = 1u << (j & 31);
                                const int used = (j < 32) ? ((t_ulo[u] & bit) != 0u) : ((t_uhi[u] & bit) != 0u);
                                if (!used && tbb_get_qi_ro(tree_state, s, pi_u, j) >= 0) {
                                    rem_m += tbb_get_qp_ro(tree_state, s, pi_u, j);
                                }
                            }
                            if (rem_m <= 1.0e-6f) continue;
                            const float decay = (r == 1) ? 1.0f : ((r == 2) ? 0.55f : ((r == 3) ? 0.30f : 0.15f));
                            edge_sc = (1.0f - alpha0) * rem_m * decay;
                        }
                    }
                    if (edge_sc <= 0.0f) continue;
                    const float sc = t_path_p[u] * edge_sc;
                    if (sc > best_sc) {
                        best_sc = sc;
                        best_u = u;
                        best_edge = edge_sc;
                    }
                }
                if (best_u < 0) break;
                const int pi_u = t_pidx[best_u];
                const int r = t_nr[best_u];
                t_nr[best_u] = r + 1;
                int idx_c = -1;
                if (!is_stoch) {
                    idx_c = r;
                } else if (r < 4) {
                    idx_c = predrawn_idx[pi_u * 4 + r];
                } else {
                    const int u_idx = 36 + extra_u_cnt;
                    ++extra_u_cnt;
                    int5 uc = {u_idx, 1, s, 0, 0};
                    const float u_ex = (u_idx < 64) ? s_f32_ld_g((__global__ float*)gen_addr(uc, tree_state)) : 0.5f;
                    idx_c = tbb_draw_wor_ro(tree_state, s, pi_u, t_ulo[best_u], t_uhi[best_u], u_ex);
                }
                if (idx_c < 0) {
                    t_done[best_u] = 1;
                    continue;
                }
                const int tk = tbb_get_qi_ro(tree_state, s, pi_u, idx_c);
                const float pr = tbb_get_qp_ro(tree_state, s, pi_u, idx_c);
                if (tk < 0 || pr <= 0.0f) {
                    t_done[best_u] = 1;
                    continue;
                }
                if (is_stoch) {
                    if (idx_c < 32) t_ulo[best_u] |= (1u << idx_c);
                    else t_uhi[best_u] |= (1u << (idx_c - 32));
                }
                const int t = actual_N++;
                t_tok[t] = tk;
                t_par[t] = best_u;
                t_dep[t] = t_dep[best_u] + 1;
                t_path_p[t] = t_path_p[best_u] * (is_stoch ? best_edge : pr);
                t_has_child[best_u] = 1;
                int child_pi = -1;
                if (t_dep[t] < 5 && r < 2) {
                    for (int p = 1; p < 9; ++p) {
                        if (pool_valid[p] && pool_par[p] == pi_u && pool_child_r[p] == r) {
                            child_pi = p;
                            break;
                        }
                    }
                }
                t_pidx[t] = child_pi;
            }
        }

        int n_qslots = 0;
        for (int i = 0; i < 6; ++i) node_qslot[i] = -1;
        if (is_stoch) {
            for (int u = 0; u < actual_N && u < 6; ++u) {
                if (t_has_child[u] && t_pidx[u] >= 0 && n_qslots < 5) {
                    node_qslot[u] = n_qslots;
                    qslot_pidx[n_qslots] = t_pidx[u];
                    ++n_qslots;
                }
            }
        }

        // Emit 256B Header into out_buf row s (contiguous headers across streams -> 1 tiny D2H!)
        {
            int64 hdr = (int64)0;
            for (int i = 0; i < 6; ++i) {
                hdr = v_i32_sel_eq_i32_b(pos0, i,      (int64)t_tok[i], hdr);
                hdr = v_i32_sel_eq_i32_b(pos0, 16 + i, (int64)t_par[i], hdr);
                hdr = v_i32_sel_eq_i32_b(pos0, 32 + i, (int64)t_dep[i], hdr);
                hdr = v_i32_sel_eq_i32_b(pos0, 50 + i, (int64)node_qslot[i], hdr);
            }
            hdr = v_i32_sel_eq_i32_b(pos0, 48, (int64)actual_N, hdr);
            hdr = v_i32_sel_eq_i32_b(pos0, 49, (int64)(use_tree ? 1 : 0), hdr);
            hdr = v_i32_sel_eq_i32_b(pos0, 62, (int64)n_qslots, hdr);
            int5 oc0 = {0, s, 0, 0, 0};
            v_i32_st_tnsr(oc0, out_buf, hdr);
        }

        // For T > 0, emit compact q_table into out_buf rows (8 + s*10 .. 8 + s*10 + 9)
        if (is_stoch) {
            const int q_base_row = 8 + s * 10;
            for (int qs = 0; qs < n_qslots; ++qs) {
                const int pi = qslot_pidx[qs];
                float64 vp;
                int64   vi;
                if (pi >= 7) {
                    const int b64 = (pi - 7) << 6;
                    vp = (float64)0.0f;
                    vi = (int64)(-1);
                    for (int j = 0; j < 64; ++j) {
                        vp = v_f32_sel_eq_i32_b(pos0, j, (float64)cur_q_p[b64 + j], vp);
                        vi = v_i32_sel_eq_i32_b(pos0, j, (int64)cur_q_i[b64 + j], vi);
                    }
                } else {
                    int5 pc = {0, 6 + pi, s, 0, 0};
                    int5 ic = {0, 15 + pi, s, 0, 0};
                    vp = v_f32_ld_tnsr_b(pc, tree_state);
                    vi = v_i32_ld_tnsr_b(ic, tree_state);
                }
                int5 op = {0, q_base_row + qs * 2,     0, 0, 0};
                int5 oi = {0, q_base_row + qs * 2 + 1, 0, 0, 0};
                v_f32_st_tnsr(op, out_buf, vp);
                v_i32_st_tnsr(oi, out_buf, vi);
            }
        }
    }
}
