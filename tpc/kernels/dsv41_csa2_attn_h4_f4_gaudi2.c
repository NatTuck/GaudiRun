// DSV4.1f 4-Head Fused CSA2 Sparse Attention with Physical Compact MXFP4 cmp_kv (0 VLM spills!).
// Unpacks physical cmp_kv (u8[256] + u8[32] E4M3FN scales) once per 4-head group into kv_tmp[4] VLM (1 KiB)
// so the 40-VRF online softmax accumulators remain 100% spill-free!
//
// Tensors (TPC dim 0 fastest):
//   q         bf16 [512, 64, T]
//   win_kv    bf16 [512, win_cap, B]
//   cmp_kv    u8   [256, max_cmp, B]
//   cmp_sc    u8   [32,  max_cmp, B]
//   attn_sink f32  [64]
//   c_idxs    i32  [512, T]
//   cos_tab   f32  [64, max_pos]
//   sin_tab   f32  [64, max_pos]
//   pos_buf   i32  [T] (or [1])
//   o         bf16 [512, 64, T]
// Index space: [16 * T]. Params: is_prefill, has_cmp, win_size, topk, scale.
// KV-ABI v2: slot_fold = K | (slot_base << 8) | (t0 << 16); 0 = legacy dims-derived slot
//   (bit-identical to v1), != 0 -> win/cmp slot = slot_base + (t0 + t) / K (tensors declare N_phys slots).
#include "g2m_math_gaudi2.h"
#include "dsv41_compact_kv_unpack_gaudi2.h"

__local__ bfloat128 q_loc[4][4];
__local__ bfloat128 kv_tmp[4];

void main(tensor q, tensor win_kv, tensor cmp_kv, tensor cmp_sc, tensor attn_sink, tensor c_idxs,
          tensor cos_tab, tensor sin_tab, tensor pos_buf, tensor o,
          int is_prefill, int has_cmp, int win_size, int topk, float scale, int slot_fold)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T = get_dim_size(q, 2);
    const int HQ = get_dim_size(q, 1) >> 2;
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

    const uint64 grp_id = read_lane_id_4b_b() >> 3;
    const uint64 sh_g0_u = (grp_id | 0x80) * 0x01010101;
    const uint64 sh_g1_u = (grp_id | 0x20 | 0x80) * 0x01010101;
    const uchar256 sh_exp_g0 = *((uchar256*)&sh_g0_u);
    const uchar256 sh_exp_g1 = *((uchar256*)&sh_g1_u);

    const float128 zero128 = {0};

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = (HQ == 16) ? (pp >> 4) : (pp >> 2);
        const int h0 = ((HQ == 16) ? (pp & 15) : (pp & 3)) << 2;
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

        for (int hh = 0; hh < 4; ++hh) {
            int5 qc = {0, h0 + hh, t, 0, 0};
            q_loc[hh][0] = v_bf16_ld_tnsr_b(qc, q, SW_L0CS); qc[0] = 128;
            q_loc[hh][1] = v_bf16_ld_tnsr_b(qc, q, SW_L0CS); qc[0] = 256;
            q_loc[hh][2] = v_bf16_ld_tnsr_b(qc, q, SW_L0CS); qc[0] = 384;
            q_loc[hh][3] = v_bf16_ld_tnsr_b(qc, q, SW_L0CS);
        }

        float64_pair_t o00 = {0}, o01 = {0}, o02 = {0}, o03 = {0};
        float64_pair_t o10 = {0}, o11 = {0}, o12 = {0}, o13 = {0};
        float64_pair_t o20 = {0}, o21 = {0}, o22 = {0}, o23 = {0};
        float64_pair_t o30 = {0}, o31 = {0}, o32 = {0}, o33 = {0};
        float64 m0 = -1.0e30f, l0 = 0.0f;
        float64 m1 = -1.0e30f, l1 = 0.0f;
        float64 m2 = -1.0e30f, l2 = 0.0f;
        float64 m3 = -1.0e30f, l3 = 0.0f;

#define H4_UPD(HH, M, L, O0, O1, O2, O3) do { \
            float128 d0_ = v_bf16_mac_acc32_b(q_loc[HH][0], k0_, zero128, 0); \
            float128 d1_ = v_bf16_mac_acc32_b(q_loc[HH][1], k1_, zero128, 0); \
            d0_ = v_bf16_mac_acc32_b(q_loc[HH][2], k2_, d0_, 0); \
            d1_ = v_bf16_mac_acc32_b(q_loc[HH][3], k3_, d1_, 0); \
            const float64 sc_ = g2m_sum64((d0_.v1 + d1_.v1) + (d0_.v2 + d1_.v2)) * scale; \
            const float64 mn_ = v_f32_max_b((M), sc_); \
            const float64 al_ = g2m_exp((M) - mn_); \
            const float64 p_  = g2m_exp(sc_ - mn_); \
            (M) = mn_; \
            (L) = v_f32_mac_b((L), al_, p_); \
            (O0).v1 = v_f32_mac_b(f0_.v1, p_, (O0).v1 * al_); (O0).v2 = v_f32_mac_b(f0_.v2, p_, (O0).v2 * al_); \
            (O1).v1 = v_f32_mac_b(f1_.v1, p_, (O1).v1 * al_); (O1).v2 = v_f32_mac_b(f1_.v2, p_, (O1).v2 * al_); \
            (O2).v1 = v_f32_mac_b(f2_.v1, p_, (O2).v1 * al_); (O2).v2 = v_f32_mac_b(f2_.v2, p_, (O2).v2 * al_); \
            (O3).v1 = v_f32_mac_b(f3_.v1, p_, (O3).v1 * al_); (O3).v2 = v_f32_mac_b(f3_.v2, p_, (O3).v2 * al_); \
        } while (0)

#define H4_ACCUM_REGS(K0, K1, K2, K3) do { \
            const float64_pair_t f0_ = v_convert_bf16_to_f32_all_b((K0)); \
            const float64_pair_t f1_ = v_convert_bf16_to_f32_all_b((K1)); \
            const float64_pair_t f2_ = v_convert_bf16_to_f32_all_b((K2)); \
            const float64_pair_t f3_ = v_convert_bf16_to_f32_all_b((K3)); \
            const bfloat128 k0_ = (K0), k1_ = (K1), k2_ = (K2), k3_ = (K3); \
            H4_UPD(0, m0, l0, o00, o01, o02, o03); \
            H4_UPD(1, m1, l1, o10, o11, o12, o13); \
            H4_UPD(2, m2, l2, o20, o21, o22, o23); \
            H4_UPD(3, m3, l3, o30, o31, o32, o33); \
        } while (0)

#define H4_WIN_STEP(SLOT, KVB) do { \
            int5 kc_ = {0, (SLOT), (KVB), 0, 0}; \
            const bfloat128 k0w_ = v_bf16_ld_tnsr_b(kc_, win_kv, SW_L0CS); kc_[0] = 128; \
            const bfloat128 k1w_ = v_bf16_ld_tnsr_b(kc_, win_kv, SW_L0CS); kc_[0] = 256; \
            const bfloat128 k2w_ = v_bf16_ld_tnsr_b(kc_, win_kv, SW_L0CS); kc_[0] = 384; \
            const bfloat128 k3w_ = v_bf16_ld_tnsr_b(kc_, win_kv, SW_L0CS); \
            H4_ACCUM_REGS(k0w_, k1w_, k2w_, k3w_); \
        } while (0)

        const int ws = win_size & 1023;
        const int w_min = win_size >> 10;
        if (is_prefill) {
            const int w_start = (t >= ws - 1) ? (t - ws + 1) : 0;
#pragma loop_unroll(1)
            for (int s = w_start; s <= t; ++s) {
                H4_WIN_STEP(s, 0);
            }
        } else {
            int p_start = (pos >= ws - 1) ? (pos - ws + 1) : 0;
            if (p_start < w_min) p_start = w_min;
            const int mask = win_cap - 1;
            const int is_pow2 = (win_cap > 0) && ((win_cap & mask) == 0);
#pragma loop_unroll(1)
            for (int p = p_start; p <= pos; ++p) {
                const int slot = is_pow2 ? (p & mask) : (p % win_cap);
                H4_WIN_STEP(slot, win_b);
            }
        }
#undef H4_WIN_STEP

        if (has_cmp) {
#pragma loop_unroll(1)
            for (int k = 0; k < topk; ++k) {
                int5 ic = {k, t, 0, 0, 0};
                const int slot = s_i32_ld_g((__global__ int*)gen_addr(ic, c_idxs));
                if (slot < 0) break;
                {
                    bfloat128 u0_, u1_, u2_, u3_;
                    G2M_UNPACK_CMP_F4_TO_BF16(cmp_kv, cmp_sc, slot, cmp_b, sh_exp_g0, sh_exp_g1, u0_, u1_, u2_, u3_);
                    kv_tmp[0] = u0_;
                    kv_tmp[1] = u1_;
                    kv_tmp[2] = u2_;
                    kv_tmp[3] = u3_;
                }
                H4_ACCUM_REGS(kv_tmp[0], kv_tmp[1], kv_tmp[2], kv_tmp[3]);
            }
        }
#undef H4_ACCUM_REGS
#undef H4_UPD

        float64 c, s;
        G2M_LOAD_ROPE_CS(cos_tab, sin_tab, pos, c, s);

#define H4_FIN(HH, M, L, O0, O1, O2, O3) do { \
            int5 skc_ = {h0 + (HH), 0, 0, 0, 0}; \
            const float sk_ = s_f32_ld_g((__global__ float*)gen_addr(skc_, attn_sink)); \
            const float64 inv_ = g2m_recip((L) + g2m_exp((float64)sk_ - (M))); \
            (O0).v1 *= inv_; (O0).v2 *= inv_; \
            (O1).v1 *= inv_; (O1).v2 *= inv_; \
            (O2).v1 *= inv_; (O2).v2 *= inv_; \
            (O3).v1 *= inv_; (O3).v2 *= inv_; \
            const float64 re_ = v_f32_mac_b((O3).v2, s, (O3).v1 * c); \
            const float64 im_ = v_f32_mac_b(-(O3).v1, s, (O3).v2 * c); \
            (O3).v1 = re_; (O3).v2 = im_; \
            int5 oc_ = {0, h0 + (HH), t, 0, 0}; \
            v_bf16_st_tnsr(oc_, o, v_convert_f32_to_bf16_all_b((O0))); oc_[0] = 128; \
            v_bf16_st_tnsr(oc_, o, v_convert_f32_to_bf16_all_b((O1))); oc_[0] = 256; \
            v_bf16_st_tnsr(oc_, o, v_convert_f32_to_bf16_all_b((O2))); oc_[0] = 384; \
            v_bf16_st_tnsr(oc_, o, v_convert_f32_to_bf16_all_b((O3))); \
        } while (0)
        H4_FIN(0, m0, l0, o00, o01, o02, o03);
        H4_FIN(1, m1, l1, o10, o11, o12, o13);
        H4_FIN(2, m2, l2, o20, o21, o22, o23);
        H4_FIN(3, m3, l3, o30, o31, o32, o33);
#undef H4_FIN
    }
}
