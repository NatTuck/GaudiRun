// DSV4.1f CSA2 Sparse Attention (64 heads x 512 dim) + Online Softmax + attn_sink + Fused Inverse RoPE!
// Exact match to model.py:774-782 and sparse_attn_kernel:
//   - Attends to sliding window KV (<= 128) + optional compressed KV (<= 512 via c_idxs)
//   - Numerically stable running max (initialized to -1e30f) + attn_sink in softmax denominator
//   - Applies inverse RoPE on the last 64 dims [448..511] in registers before writing o!
//
// Tensors (TPC dim 0 fastest):
//   q         bf16 [512, 64, T]
//   win_kv    bf16 [512, win_cap]     (prefill: linear [512, S]; decode: ring [512, 128])
//   cmp_kv    bf16 [512, max_cmp]     (dummy win_kv when has_cmp == 0)
//   attn_sink f32  [64]
//   c_idxs    i32  [512, T]           (compressed KV slot indices, -1 = invalid)
//   cos_tab   f32  [64, max_pos]      (lanes 0..31 = 1.0, lanes 32..63 = cos)
//   sin_tab   f32  [64, max_pos]      (lanes 0..31 = 0.0, lanes 32..63 = sin)
//   pos_buf   i32  [1]                (start_pos read dynamically from HBM!)
//   o         bf16 [512, 64, T]
// Index space: [64 * T] (1 head per point -> 24 TPCs!).
// Params: is_prefill (0/1), has_cmp (0/1), win_size (128), topk (512), scale (512^-0.5).
#include "g2m_math_gaudi2.h"

void main(tensor q, tensor win_kv, tensor cmp_kv, tensor attn_sink, tensor c_idxs,
          tensor cos_tab, tensor sin_tab, tensor pos_buf, tensor o,
          int is_prefill, int has_cmp, int win_size, int topk, float scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T = get_dim_size(q, 2);
    const int H = get_dim_size(q, 1);
    const int n_win_slots = get_dim_size(win_kv, 2);
    const int n_cmp_slots = get_dim_size(cmp_kv, 2);
    const int win_cap = get_dim_size(win_kv, 1);
    const int multi = (!is_prefill) && (get_dim_size(pos_buf, 0) > 1);
    const int multi_win = (!is_prefill) && (n_win_slots > 1);
    const int multi_cmp = (!is_prefill) && (n_cmp_slots > 1);
    const int k_win = (multi_win && T > n_win_slots) ? (T / n_win_slots) : 1;
    const int k_cmp = (multi_cmp && T > n_cmp_slots) ? (T / n_cmp_slots) : 1;
    int5 pc = {0, 0, 0, 0, 0};
    const int start_pos = multi ? 0 : s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));

    const float128 zero128 = {0};

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = (H == 64) ? (pp >> 6) : (pp >> 4);
        const int h = (H == 64) ? (pp & 63) : (pp & 15);
        int pos;
        if (multi) {
            int5 ptc = {t, 0, 0, 0, 0};
            pos = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf));
        } else {
            pos = start_pos + t;
        }
        const int win_b = multi_win ? (t / k_win) : 0;
        const int cmp_b = multi_cmp ? (t / k_cmp) : 0;

        // Load Q head h (512 bf16 = 4 VRFs, stays resident across entire KV scan!)
        int5 qc = {0, h, t, 0, 0};
        const bfloat128 q0 = v_bf16_ld_tnsr_b(qc, q); qc[0] = 128;
        const bfloat128 q1 = v_bf16_ld_tnsr_b(qc, q); qc[0] = 256;
        const bfloat128 q2 = v_bf16_ld_tnsr_b(qc, q); qc[0] = 384;
        const bfloat128 q3 = v_bf16_ld_tnsr_b(qc, q);

        float64_pair_t o0 = {0}, o1 = {0}, o2 = {0}, o3 = {0};
        float64 m_vec = -1.0e30f;
        float64 l_vec = 0.0f;

#define ATTN_STEP(KV_TNSR, SLOT, KVB) do { \
            int5 kc_ = {0, (SLOT), (KVB), 0, 0}; \
            const bfloat128 k0_ = v_bf16_ld_tnsr_b(kc_, (KV_TNSR), SW_L0CS); kc_[0] = 128; \
            const bfloat128 k1_ = v_bf16_ld_tnsr_b(kc_, (KV_TNSR), SW_L0CS); kc_[0] = 256; \
            const bfloat128 k2_ = v_bf16_ld_tnsr_b(kc_, (KV_TNSR), SW_L0CS); kc_[0] = 384; \
            const bfloat128 k3_ = v_bf16_ld_tnsr_b(kc_, (KV_TNSR), SW_L0CS); \
            float128 d0_ = v_bf16_mac_acc32_b(q0, k0_, zero128, 0); \
            float128 d1_ = v_bf16_mac_acc32_b(q1, k1_, zero128, 0); \
            d0_ = v_bf16_mac_acc32_b(q2, k2_, d0_, 0); \
            d1_ = v_bf16_mac_acc32_b(q3, k3_, d1_, 0); \
            const float64 sc_ = g2m_sum64((d0_.v1 + d1_.v1) + (d0_.v2 + d1_.v2)) * scale; \
            const float64 mn_ = v_f32_max_b(m_vec, sc_); \
            const float64 alpha_ = g2m_exp(m_vec - mn_); \
            const float64 p_ = g2m_exp(sc_ - mn_); \
            m_vec = mn_; \
            l_vec = v_f32_mac_b(l_vec, alpha_, p_); \
            const float64_pair_t f0_ = v_convert_bf16_to_f32_all_b(k0_); \
            const float64_pair_t f1_ = v_convert_bf16_to_f32_all_b(k1_); \
            const float64_pair_t f2_ = v_convert_bf16_to_f32_all_b(k2_); \
            const float64_pair_t f3_ = v_convert_bf16_to_f32_all_b(k3_); \
            o0.v1 = v_f32_mac_b(f0_.v1, p_, o0.v1 * alpha_); \
            o0.v2 = v_f32_mac_b(f0_.v2, p_, o0.v2 * alpha_); \
            o1.v1 = v_f32_mac_b(f1_.v1, p_, o1.v1 * alpha_); \
            o1.v2 = v_f32_mac_b(f1_.v2, p_, o1.v2 * alpha_); \
            o2.v1 = v_f32_mac_b(f2_.v1, p_, o2.v1 * alpha_); \
            o2.v2 = v_f32_mac_b(f2_.v2, p_, o2.v2 * alpha_); \
            o3.v1 = v_f32_mac_b(f3_.v1, p_, o3.v1 * alpha_); \
            o3.v2 = v_f32_mac_b(f3_.v2, p_, o3.v2 * alpha_); \
        } while (0)

        // 1. Sliding-window KV (strictly causal [max(w_min, max(0, pos - win_size + 1)) .. pos] modulo win_cap!)
        const int ws = win_size & 1023;
        const int w_min = win_size >> 10;
        if (is_prefill) {
            const int w_start = (t >= ws - 1) ? (t - ws + 1) : 0;
            for (int s = w_start; s <= t; ++s) {
                ATTN_STEP(win_kv, s, 0);
            }
        } else {
            int p_start = (pos >= ws - 1) ? (pos - ws + 1) : 0;
            if (p_start < w_min) p_start = w_min;
            const int mask = win_cap - 1;
            const int is_pow2 = (win_cap > 0) && ((win_cap & mask) == 0);
            for (int p = p_start; p <= pos; ++p) {
                const int slot = is_pow2 ? (p & mask) : (p % win_cap);
                ATTN_STEP(win_kv, slot, win_b);
            }
        }

        // 2. Compressed sparse KV (if compress_ratio > 0; c_idxs is dense-packed valid-first, -1 terminated!)
        if (has_cmp) {
            for (int k = 0; k < topk; ++k) {
                int5 ic = {k, t, 0, 0, 0};
                const int slot = s_i32_ld_g((__global__ int*)gen_addr(ic, c_idxs));
                if (slot < 0) break;
                ATTN_STEP(cmp_kv, slot, cmp_b);
            }
        }
#undef ATTN_STEP

        // 3. Add attn_sink to denominator and normalize
        int5 skc = {h, 0, 0, 0, 0};
        const float sink_h = s_f32_ld_g((__global__ float*)gen_addr(skc, attn_sink));
        l_vec = l_vec + g2m_exp((float64)sink_h - m_vec);
        const float64 inv_l = g2m_recip(l_vec);

        o0.v1 *= inv_l; o0.v2 *= inv_l;
        o1.v1 *= inv_l; o1.v2 *= inv_l;
        o2.v1 *= inv_l; o2.v2 *= inv_l;
        o3.v1 *= inv_l; o3.v2 *= inv_l;

        // 4. Fused Inverse RoPE on last 64 dims (lanes 32..63 of o3; lanes 0..31 have cos=1, sin=0!)
        float64 c, s;
        G2M_LOAD_ROPE_CS(cos_tab, sin_tab, pos, c, s);
        const float64 o3_re = v_f32_mac_b(o3.v2, s, o3.v1 * c);
        const float64 o3_im = v_f32_mac_b(-o3.v1, s, o3.v2 * c);
        o3.v1 = o3_re;
        o3.v2 = o3_im;

        int5 oc = {0, h, t, 0, 0};
        v_bf16_st_tnsr(oc, o, v_convert_f32_to_bf16_all_b(o0)); oc[0] = 128;
        v_bf16_st_tnsr(oc, o, v_convert_f32_to_bf16_all_b(o1)); oc[0] = 256;
        v_bf16_st_tnsr(oc, o, v_convert_f32_to_bf16_all_b(o2)); oc[0] = 384;
        v_bf16_st_tnsr(oc, o, v_convert_f32_to_bf16_all_b(o3));
    }
}
