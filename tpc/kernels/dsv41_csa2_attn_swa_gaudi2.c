// DSV4.1f CSA2 Sparse Attention reading BOTH physical MXFP8 win_kv (528 B/row) AND MXFP4 cmp_kv (288 B/row).
//
// Tensors (TPC dim 0 fastest):
//   q         bf16 [512, 64, T]
//   win_kv    u8   [512, win_cap, B]
//   win_sc    u8   [16,  win_cap, B]
//   cmp_kv    u8   [256, max_cmp, B]
//   cmp_sc    u8   [32,  max_cmp, B]
//   attn_sink f32  [64]
//   c_idxs    i32  [512, T]
//   cos_tab   f32  [64, max_pos]
//   sin_tab   f32  [64, max_pos]
//   pos_buf   i32  [1 or T]
//   o         bf16 [512, 64, T]
// Index space: [64 * T]. Params: is_prefill (0/1), has_cmp (0/1), win_size (128), topk (512), scale (512^-0.5).
// KV-ABI v2: slot_fold = K | (slot_base << 8) | (t0 << 16); 0 = legacy dims-derived slot
//   (bit-identical to v1), != 0 -> win/cmp slot = slot_base + (t0 + t) / K (tensors declare N_phys slots).
#include "g2m_math_gaudi2.h"
#include "dsv41_compact_kv_unpack_gaudi2.h"

void main(tensor q, tensor win_kv, tensor win_sc, tensor cmp_kv, tensor cmp_sc,
          tensor attn_sink, tensor c_idxs, tensor cos_tab, tensor sin_tab, tensor pos_buf, tensor o,
          int is_prefill, int has_cmp, int win_size, int topk, float scale, int slot_fold)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T = get_dim_size(q, 2);
    const int H = get_dim_size(q, 1);
    const int n_win_slots = get_dim_size(win_kv, 2);
    const int n_cmp_slots = get_dim_size(cmp_kv, 2);
    const int win_cap = get_dim_size(win_kv, 1);
    const int multi = (!is_prefill) && (get_dim_size(pos_buf, 0) > 1);
    const int multi_win = (slot_fold == 0) && (!is_prefill) && (n_win_slots > 1);
    const int multi_cmp = (slot_fold == 0) && (!is_prefill) && (n_cmp_slots > 1);
    const int k_win = multi_win ? g2m_legacy_k_per_slot(T, n_win_slots) : 1;
    const int k_cmp = (n_cmp_slots == n_win_slots) ? k_win
                                                   : (multi_cmp ? g2m_legacy_k_per_slot(T, n_cmp_slots) : 1);
    int5 pc = {0, 0, 0, 0, 0};
    const int start_pos = multi ? 0 : s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));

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
        const int win_b = is_prefill ? 0 : g2m_resolve_kv_b(t, multi_win, k_win, slot_fold);
        const int cmp_b = is_prefill ? ((slot_fold >> 8) & 0xff)
                                     : ((slot_fold != 0 || (multi_cmp == multi_win && k_cmp == k_win))
                                            ? win_b
                                            : g2m_resolve_kv_b(t, multi_cmp, k_cmp, 0));

        int5 qc = {0, h, t, 0, 0};
        const bfloat128 q0 = v_bf16_ld_tnsr_b(qc, q); qc[0] = 128;
        const bfloat128 q1 = v_bf16_ld_tnsr_b(qc, q); qc[0] = 256;
        const bfloat128 q2 = v_bf16_ld_tnsr_b(qc, q); qc[0] = 384;
        const bfloat128 q3 = v_bf16_ld_tnsr_b(qc, q);

        float64_pair_t o0 = {0}, o1 = {0}, o2 = {0}, o3 = {0};
        float64 m_vec = -1.0e30f;
        float64 l_vec = 0.0f;

#define ATTN_ACC(K0, K1, K2, K3) do { \
            float128 d0_ = v_bf16_mac_acc32_b(q0, (K0), zero128, 0); \
            float128 d1_ = v_bf16_mac_acc32_b(q1, (K1), zero128, 0); \
            d0_ = v_bf16_mac_acc32_b(q2, (K2), d0_, 0); \
            d1_ = v_bf16_mac_acc32_b(q3, (K3), d1_, 0); \
            const float64 sc_ = g2m_sum64((d0_.v1 + d1_.v1) + (d0_.v2 + d1_.v2)) * scale; \
            const float64 mn_ = v_f32_max_b(m_vec, sc_); \
            const float64 alpha_ = g2m_exp(m_vec - mn_); \
            const float64 p_ = g2m_exp(sc_ - mn_); \
            m_vec = mn_; \
            l_vec = v_f32_mac_b(l_vec, alpha_, p_); \
            const float64_pair_t f0_ = v_convert_bf16_to_f32_all_b((K0)); \
            const float64_pair_t f1_ = v_convert_bf16_to_f32_all_b((K1)); \
            const float64_pair_t f2_ = v_convert_bf16_to_f32_all_b((K2)); \
            const float64_pair_t f3_ = v_convert_bf16_to_f32_all_b((K3)); \
            o0.v1 = v_f32_mac_b(f0_.v1, p_, o0.v1 * alpha_); o0.v2 = v_f32_mac_b(f0_.v2, p_, o0.v2 * alpha_); \
            o1.v1 = v_f32_mac_b(f1_.v1, p_, o1.v1 * alpha_); o1.v2 = v_f32_mac_b(f1_.v2, p_, o1.v2 * alpha_); \
            o2.v1 = v_f32_mac_b(f2_.v1, p_, o2.v1 * alpha_); o2.v2 = v_f32_mac_b(f2_.v2, p_, o2.v2 * alpha_); \
            o3.v1 = v_f32_mac_b(f3_.v1, p_, o3.v1 * alpha_); o3.v2 = v_f32_mac_b(f3_.v2, p_, o3.v2 * alpha_); \
        } while (0)

        const int ws = win_size & 1023;
        const int w_min = win_size >> 10;
        if (is_prefill) {
            const int w_start = (t >= ws - 1) ? (t - ws + 1) : 0;
#pragma loop_unroll(1)
            for (int s = w_start; s <= t; ++s) {
                bfloat128 k0_, k1_, k2_, k3_;
                G2M_UNPACK_SWA_F8_TO_BF16(win_kv, win_sc, s, 0, sh_k0, sh_k1, sh_k2, sh_k3, k0_, k1_, k2_, k3_);
                ATTN_ACC(k0_, k1_, k2_, k3_);
            }
        } else {
            int p_start = (pos >= ws - 1) ? (pos - ws + 1) : 0;
            if (p_start < w_min) p_start = w_min;
            const int mask = win_cap - 1;
            const int is_pow2 = (win_cap > 0) && ((win_cap & mask) == 0);
#pragma loop_unroll(1)
            for (int p = p_start; p <= pos; ++p) {
                const int slot = is_pow2 ? (p & mask) : (p % win_cap);
                bfloat128 k0_, k1_, k2_, k3_;
                G2M_UNPACK_SWA_F8_TO_BF16(win_kv, win_sc, slot, win_b, sh_k0, sh_k1, sh_k2, sh_k3, k0_, k1_, k2_, k3_);
                ATTN_ACC(k0_, k1_, k2_, k3_);
            }
        }

        if (has_cmp) {
#pragma loop_unroll(1)
            for (int k = 0; k < topk; ++k) {
                int5 ic = {k, t, 0, 0, 0};
                const int slot = s_i32_ld_g((__global__ int*)gen_addr(ic, c_idxs));
                if (slot < 0) break;
                bfloat128 k0_, k1_, k2_, k3_;
                G2M_UNPACK_CMP_F4_TO_BF16(cmp_kv, cmp_sc, slot, cmp_b, sh_g0, sh_g1, k0_, k1_, k2_, k3_);
                ATTN_ACC(k0_, k1_, k2_, k3_);
            }
        }
#undef ATTN_ACC

        int5 skc = {h, 0, 0, 0, 0};
        const float sink_h = s_f32_ld_g((__global__ float*)gen_addr(skc, attn_sink));
        l_vec = l_vec + g2m_exp((float64)sink_h - m_vec);
        const float64 inv_l = g2m_recip(l_vec);

        o0.v1 *= inv_l; o0.v2 *= inv_l;
        o1.v1 *= inv_l; o1.v2 *= inv_l;
        o2.v1 *= inv_l; o2.v2 *= inv_l;
        o3.v1 *= inv_l; o3.v2 *= inv_l;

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
