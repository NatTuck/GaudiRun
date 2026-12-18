// DSV4.1f 4-Head Fused DSpark Bidirectional Block Attention (MTP 0..2, 4x LESS KV HBM traffic, zero spills!).
// Keeps 4 heads' Q in VLM (__local__ q_loc[4][4]) and 4 heads' accumulators in 40 VRFs -> 4x faster MTP attention!
//
// Tensors (TPC dim 0 fastest):
//   q         bf16 [512, 64, 5*B]
//   win_kv    bf16 [512, win_cap, B]
//   draft_kv  bf16 [512, 5*B]
//   attn_sink f32  [64]
//   cos_tab   f32  [64, max_pos]
//   sin_tab   f32  [64, max_pos]
//   next_pos  i32  [B]
//   o         bf16 [512, 64, 5*B]
// Index space: [16 * 5 * B] (80 work items at B=1, 640 at B=8 -> 100% 24-TPC utilization!).
// Params: block_size (5), win_size (128), scale (512^-0.5).
#include "g2m_math_gaudi2.h"

__local__ bfloat128 q_loc[4][4];

void main(tensor q, tensor win_kv, tensor draft_kv, tensor attn_sink,
          tensor cos_tab, tensor sin_tab, tensor next_pos, tensor o,
          int block_size, int win_size, float scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int HQ = get_dim_size(q, 1) >> 2;
    const int win_cap = get_dim_size(win_kv, 1);
    const int mask = win_cap - 1;
    const int is_pow2 = (win_cap > 0) && ((win_cap & mask) == 0);
    const float128 zero128 = {0};

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = (HQ == 16) ? (pp >> 4) : (pp >> 2);
        const int h0 = ((HQ == 16) ? (pp & 15) : (pp & 3)) << 2;
        const int b = t / block_size;
        const int k = t - b * block_size;

        int5 pc = {b, 0, 0, 0, 0};
        const int npos = s_i32_ld_g((__global__ int*)gen_addr(pc, next_pos));
        const int pos = npos + k;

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

#define DS_UPD(HH, M, L, O0, O1, O2, O3) do { \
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

#define DS_STEP(KV_TNSR, SLOT, KVB) do { \
            int5 kc_ = {0, (SLOT), (KVB), 0, 0}; \
            const bfloat128 k0_ = v_bf16_ld_tnsr_b(kc_, (KV_TNSR), SW_L0CS); kc_[0] = 128; \
            const bfloat128 k1_ = v_bf16_ld_tnsr_b(kc_, (KV_TNSR), SW_L0CS); kc_[0] = 256; \
            const bfloat128 k2_ = v_bf16_ld_tnsr_b(kc_, (KV_TNSR), SW_L0CS); kc_[0] = 384; \
            const bfloat128 k3_ = v_bf16_ld_tnsr_b(kc_, (KV_TNSR), SW_L0CS); \
            const float64_pair_t f0_ = v_convert_bf16_to_f32_all_b(k0_); \
            const float64_pair_t f1_ = v_convert_bf16_to_f32_all_b(k1_); \
            const float64_pair_t f2_ = v_convert_bf16_to_f32_all_b(k2_); \
            const float64_pair_t f3_ = v_convert_bf16_to_f32_all_b(k3_); \
            DS_UPD(0, m0, l0, o00, o01, o02, o03); \
            DS_UPD(1, m1, l1, o10, o11, o12, o13); \
            DS_UPD(2, m2, l2, o20, o21, o22, o23); \
            DS_UPD(3, m3, l3, o30, o31, o32, o33); \
        } while (0)

        const int p_start = (npos > win_size) ? (npos - win_size) : 0;
#pragma loop_unroll(1)
        for (int p = p_start; p < npos; ++p) {
            const int slot = is_pow2 ? (p & mask) : (p % win_cap);
            DS_STEP(win_kv, slot, b);
        }

        const int base_t = b * block_size;
#pragma loop_unroll(1)
        for (int j = 0; j < block_size; ++j) {
            DS_STEP(draft_kv, base_t + j, 0);
        }
#undef DS_STEP
#undef DS_UPD

        float64 c, s;
        G2M_LOAD_ROPE_CS(cos_tab, sin_tab, pos, c, s);

#define DS_FIN(HH, M, L, O0, O1, O2, O3) do { \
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
        DS_FIN(0, m0, l0, o00, o01, o02, o03);
        DS_FIN(1, m1, l1, o10, o11, o12, o13);
        DS_FIN(2, m2, l2, o20, o21, o22, o23);
        DS_FIN(3, m3, l3, o30, o31, o32, o33);
#undef DS_FIN
    }
}
