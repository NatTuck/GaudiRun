// DSV4.1f Ratio-2 Softmax Pooling Compressor + RMSNorm (layers 2, 8, 14; exact match to model.py:458-485).
// Uses exact 2-way softmax identity: p0 = sigmoid(s0 - s1), pooled = p0 * kv0 + (1 - p0) * kv1!
// Handles BOTH:
//   - Prefill (is_prefill=1, S tokens): pools pairs (0,1), (2,3), ... -> latent_out[0..S/2-1];
//     if S is odd, saves trailing token S-1 into kv_state[:, 0] & sc_state[:, 0].
//   - Decode (is_prefill=0, S=1, start_pos read from pos_buf):
//     writes ckv[:, 0], csc[:, 0] into kv_state/sc_state at slot = pos & 1;
//     when (pos & 1) == 1, pools slot 0 & slot 1 + RMSNorm into latent_out[:, 0]!
//
// Tensors (TPC dim 0 fastest):
//   ckv        f32  [512, S]
//   csc        f32  [512, S]
//   kv_state   f32  [512, 2]
//   sc_state   f32  [512, 2]
//   norm_w     bf16 [512]
//   pos_buf    i32  [1]
//   latent_out bf16 [512, max(1, S/2)]
// Index space: [max(1, S/2)] for prefill (or [B] for decode). Params: eps (1e-20f), is_prefill (0/1), slot_fold.
// KV-ABI v2 decode: slot_fold == 0 -> legacy (one stream per work item, kv_state slots from dims);
//   slot_fold != 0 -> K = sf & 0xff, slot_base = (sf >> 8) & 0xff, B_act = S / K streams; fixed grid of 24
//   work items walks b = gid, gid + 24, ... < B_act (nested loop => no slot skipped for ANY TPC count), kv_b = slot_base + b.
//   Prefill odd tail writes kv_state/sc_state slot = (slot_fold >> 8) & 0xff (0 when legacy).
#include "g2m_math_gaudi2.h"

void main(tensor ckv, tensor csc, tensor kv_state, tensor sc_state, tensor norm_w,
          tensor pos_buf, tensor latent_out, float eps, int is_prefill, int slot_fold)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(ckv, 0);   // 512
    const int S = get_dim_size(ckv, 1);
    const int NT = D >> 7;                // 4 chunks of 128
    const float inv_d = g2m_srecip((float)D);

    if (!is_prefill) {
        const int multi_pos = (get_dim_size(pos_buf, 0) > 1);
        const int n_kv_slots = get_dim_size(kv_state, 2);
        const int multi_kv = (n_kv_slots > 1);
        const int B_streams = multi_kv ? n_kv_slots : 1;
        const int fold = (slot_fold != 0);
        const int K_per = fold ? (slot_fold & 0xff) : g2m_legacy_k_per_slot(S, B_streams);
        const int sf_sb = (slot_fold >> 8) & 0xff;
        const int B_act = fold ? g2m_div_k_fold(S, K_per) : 0;
        const int tree_ok = fold ? ((((unsigned int)slot_fold & 0xffff00ffu) == 6u) && S == 6)
                                 : (!multi_kv && K_per == 6 && S == 6);
        const int is_gen_tree = (multi_pos && g2m_pos_is_gen_tree(pos_buf)) ? 1 : 0;
        const int is_mtree = (!is_gen_tree && multi_pos && g2m_pos_is_multi_tree(pos_buf)) ? 1 : 0;
        int is_tree = is_gen_tree;
        if (!is_tree && !is_mtree && multi_pos && tree_ok) {
            int5 p0c = {0, 0, 0, 0, 0}, p1c = {1, 0, 0, 0, 0}, p4c = {4, 0, 0, 0, 0};
            const int p0 = s_i32_ld_g((__global__ int*)gen_addr(p0c, pos_buf));
            is_tree = (s_i32_ld_g((__global__ int*)gen_addr(p1c, pos_buf)) == p0 + 1) &&
                      (s_i32_ld_g((__global__ int*)gen_addr(p4c, pos_buf)) == p0 + 1);
        }
        for (int gid = start[0]; gid < end[0]; ++gid) {
        if (fold && gid >= 24) break;
        const int b_end = fold ? B_act : (gid + 1);
        for (int b = gid; b < b_end; b += 24) {
            const int kv_b = fold ? (sf_sb + b) : (multi_kv ? b : 0);
            const int b_mtree = (is_mtree && ((g2m_mtree_hdr(pos_buf, b) & 1) != 0)) ? 1 : 0;
            int pending_t = -1;
            for (int kk = 0; kk < K_per; ++kk) {
                const int t = b * K_per + kk;
                int5 pc = {multi_pos ? t : 0, 0, 0, 0, 0};
                const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf)) + (multi_pos ? 0 : kk);
                if (pos < 0) continue;
                const int slot = pos & 1;
                if (slot == 0) {
                    pending_t = t;
                    if (kk == K_per - 1 && !is_tree && !b_mtree) {
                        for (int ch = 0; ch < (D >> 6); ++ch) {
                            int5 ic = {ch << 6, t, 0, 0, 0};
                            int5 stc = {ch << 6, 0, kv_b, 0, 0};
                            v_f32_st_tnsr(stc, kv_state, v_f32_ld_tnsr_b(ic, ckv, SW_L0CS));
                            v_f32_st_tnsr(stc, sc_state, v_f32_ld_tnsr_b(ic, csc, SW_L0CS));
                        }
                    }
                    continue;
                }
                if (is_gen_tree) {
                    int5 prc = {21 + t, 0, 0, 0, 0};
                    pending_t = (int)((signed char)(s_i32_ld_g((__global__ int*)gen_addr(prc, pos_buf)) & 0xff));
                } else if (b_mtree) {
                    const int par_loc = (int)((signed char)(g2m_mtree_par_r2(pos_buf, b, kk) & 0xff));
                    pending_t = (par_loc >= 0) ? (b * 6 + par_loc) : -1;
                } else if (is_tree && kk == 4) {
                    pending_t = 0;
                }

                // Odd token: pool slot 0 (from pending_t in ckv/csc if available, else kv_state/sc_state) with t!
                float64 ss0 = 0.0f, ss1 = 0.0f;
                bfloat128 buf[4];
                for (int tile = 0; tile < NT; ++tile) {
                    const int d0 = tile << 7;
                    float64 k0a, k0b, s0a, s0b;
                    if (pending_t >= 0) {
                        int5 p0a = {d0, pending_t, 0, 0, 0}, p0b = {d0 + 64, pending_t, 0, 0, 0};
                        k0a = v_f32_ld_tnsr_b(p0a, ckv, SW_L0CS); k0b = v_f32_ld_tnsr_b(p0b, ckv, SW_L0CS);
                        s0a = v_f32_ld_tnsr_b(p0a, csc, SW_L0CS); s0b = v_f32_ld_tnsr_b(p0b, csc, SW_L0CS);
                    } else {
                        int5 s0a_c = {d0, 0, kv_b, 0, 0}, s0b_c = {d0 + 64, 0, kv_b, 0, 0};
                        k0a = v_f32_ld_tnsr_b(s0a_c, kv_state, SW_L0CS); k0b = v_f32_ld_tnsr_b(s0b_c, kv_state, SW_L0CS);
                        s0a = v_f32_ld_tnsr_b(s0a_c, sc_state, SW_L0CS); s0b = v_f32_ld_tnsr_b(s0b_c, sc_state, SW_L0CS);
                    }
                    int5 c1a_c = {d0, t, 0, 0, 0}, c1b_c = {d0 + 64, t, 0, 0, 0};
                    const float64 k1a = v_f32_ld_tnsr_b(c1a_c, ckv, SW_L0CS), k1b = v_f32_ld_tnsr_b(c1b_c, ckv, SW_L0CS);
                    const float64 s1a = v_f32_ld_tnsr_b(c1a_c, csc, SW_L0CS), s1b = v_f32_ld_tnsr_b(c1b_c, csc, SW_L0CS);
                    const float64 p0a = g2m_sigmoid(s0a - s1a);
                    const float64 p0b = g2m_sigmoid(s0b - s1b);
                    const float64 pa = v_f32_mac_b(k0a, p0a, k1a * (1.0f - p0a));
                    const float64 pb = v_f32_mac_b(k0b, p0b, k1b * (1.0f - p0b));
                    const float64_pair_t eo = g2m_nat_to_eo(pa, pb);
                    buf[tile] = v_convert_f32_to_bf16_all_b(eo);
                    const float64_pair_t xf = v_convert_bf16_to_f32_all_b(buf[tile]);
                    ss0 = v_f32_mac_b(xf.v1, xf.v1, ss0);
                    ss1 = v_f32_mac_b(xf.v2, xf.v2, ss1);
                }
                const float64 r = g2m_rsqrt(g2m_sum64(ss0 + ss1) * inv_d + eps);
                for (int tile = 0; tile < NT; ++tile) {
                    const int d0 = tile << 7;
                    int5 wc = {d0, 0, 0, 0, 0};
                    int5 oc = {d0, t, 0, 0, 0};
                    const float64_pair_t xf = v_convert_bf16_to_f32_all_b(buf[tile]);
                    const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w));
                    float64_pair_t y;
                    y.v1 = (xf.v1 * r) * wf.v1;
                    y.v2 = (xf.v2 * r) * wf.v2;
                    v_bf16_st_tnsr(oc, latent_out, v_convert_f32_to_bf16_all_b(y));
                }
                pending_t = -1;
            }
        }
        }
        return;
    }

    // Prefill path
    const int n_pairs = S >> 1;
    if ((S & 1) && start[0] == 0) {
        // Save trailing odd token S-1 into slot sf_sb of kv_state / sc_state
        const int sf_sb = (slot_fold >> 8) & 0xff;
        for (int ch = 0; ch < (D >> 6); ++ch) {
            int5 ic = {ch << 6, S - 1, 0, 0, 0};
            int5 stc = {ch << 6, 0, sf_sb, 0, 0};
            v_f32_st_tnsr(stc, kv_state, v_f32_ld_tnsr_b(ic, ckv));
            v_f32_st_tnsr(stc, sc_state, v_f32_ld_tnsr_b(ic, csc));
        }
    }
    for (int g = start[0]; g < end[0] && g < n_pairs; ++g) {
        const int t0 = g << 1;
        const int t1 = t0 + 1;
        float64 ss0 = 0.0f, ss1 = 0.0f;
        bfloat128 buf[4];
        for (int tile = 0; tile < NT; ++tile) {
            const int d0 = tile << 7;
            int5 c0a = {d0, t0, 0, 0, 0}, c0b = {d0 + 64, t0, 0, 0, 0};
            int5 c1a = {d0, t1, 0, 0, 0}, c1b = {d0 + 64, t1, 0, 0, 0};
            const float64 k0a = v_f32_ld_tnsr_b(c0a, ckv), k0b = v_f32_ld_tnsr_b(c0b, ckv);
            const float64 k1a = v_f32_ld_tnsr_b(c1a, ckv), k1b = v_f32_ld_tnsr_b(c1b, ckv);
            const float64 s0a = v_f32_ld_tnsr_b(c0a, csc), s0b = v_f32_ld_tnsr_b(c0b, csc);
            const float64 s1a = v_f32_ld_tnsr_b(c1a, csc), s1b = v_f32_ld_tnsr_b(c1b, csc);
            const float64 p0a = g2m_sigmoid(s0a - s1a);
            const float64 p0b = g2m_sigmoid(s0b - s1b);
            const float64 pa = v_f32_mac_b(k0a, p0a, k1a * (1.0f - p0a));
            const float64 pb = v_f32_mac_b(k0b, p0b, k1b * (1.0f - p0b));
            const float64_pair_t eo = g2m_nat_to_eo(pa, pb);
            buf[tile] = v_convert_f32_to_bf16_all_b(eo);
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(buf[tile]);
            ss0 = v_f32_mac_b(xf.v1, xf.v1, ss0);
            ss1 = v_f32_mac_b(xf.v2, xf.v2, ss1);
        }
        const float64 r = g2m_rsqrt(g2m_sum64(ss0 + ss1) * inv_d + eps);
        for (int tile = 0; tile < NT; ++tile) {
            const int d0 = tile << 7;
            int5 wc = {d0, 0, 0, 0, 0};
            int5 oc = {d0, g, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(buf[tile]);
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w));
            float64_pair_t y;
            y.v1 = (xf.v1 * r) * wf.v1;
            y.v2 = (xf.v2 * r) * wf.v2;
            v_bf16_st_tnsr(oc, latent_out, v_convert_f32_to_bf16_all_b(y));
        }
    }
}
