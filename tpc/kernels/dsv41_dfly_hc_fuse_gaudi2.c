// DFly2-B6 Fused Hidden+Attentive Correction Split/Norm/RoPE/Gate Kernel (runs per slot k = 0..5).
// Combines precomputed hc_h [12096, 6*B] (row b*6+k) + current step hc_e [12096, B] (row b) in ONE launch:
//   [0..5119] + [5120..10239] -> unclamped SwiGLU act [5120, B] BF16 (when slot_k > 0)
//   [10240..11519]            -> q_norm(q_h + q_e) -> qr [1280, B] BF16 (when slot_k > 0)
//   [11520..12031]            -> apply_rope(kv_norm(kv_h + kv_e), pos_k) -> k_blk [512, 6, B] BF16 at slot_k (ALL k=0..5!)
//   [12032..12095]            -> tanh((bg_h + bg_e) + bg_bias[:, slot_k]) -> bg_gate [64, B] F32 (when slot_k > 0)
//
// Tensors (TPC dim 0 fastest):
//   hc_h     bf16 [12096, 6 * B]
//   hc_e     bf16 [12096, B]
//   q_norm_w bf16 [1280]
//   kv_norm_w bf16 [512]
//   bg_bias  f32  [64, 16]         (transposed [16, 64] in C -> dim0=64 heads, dim1=16 slots!)
//   cos_tab  f32  [64, max_pos]
//   sin_tab  f32  [64, max_pos]
//   pos_buf  i32  [6 * B]
//   mlp_act  bf16 [5120, B]
//   qr_out   bf16 [1280, B]
//   k_blk    bf16 [512, 6, B]      (in SRAM!)
//   bg_out   f32  [64, B]
// Index space: [43 * B] (0..40*B-1: SwiGLU, 40*B..41*B-1: q_norm, 41*B..42*B-1: kv_norm+RoPE, 42*B..43*B-1: block_gate).
// Params: slot_k (0..5), eps (f32).
#include "g2m_math_gaudi2.h"

__local__ float64 qv_e[10];
__local__ float64 qv_o[10];

void main(tensor hc_h, tensor hc_e, tensor q_norm_w, tensor kv_norm_w, tensor bg_bias,
          tensor cos_tab, tensor sin_tab, tensor pos_buf,
          tensor mlp_act, tensor qr_out, tensor k_blk, tensor bg_out,
          int slot_k, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int B = get_dim_size(hc_e, 1);
    const int b40 = 40 * B;
    const int b41 = 41 * B;
    const int b42 = 42 * B;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        if (pp < b40) {
            if (slot_k == 0) continue;
            const int b = pp / 40;
            const int g = pp - b * 40;
            const int d0 = g << 7;
            const int row_h = b * 6 + slot_k;

            int5 gh = {d0, row_h, 0, 0, 0};
            int5 ge = {d0, b, 0, 0, 0};
            int5 uh = {5120 + d0, row_h, 0, 0, 0};
            int5 ue = {5120 + d0, b, 0, 0, 0};
            const float64_pair_t g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(gh, hc_h, SW_L0CS));
            const float64_pair_t g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ge, hc_e, SW_L0CS));
            const float64_pair_t u0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uh, hc_h, SW_L0CS));
            const float64_pair_t u1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ue, hc_e, SW_L0CS));
            const float64 gv1 = g0.v1 + g1.v1;
            const float64 gv2 = g0.v2 + g1.v2;
            const float64 uv1 = u0.v1 + u1.v1;
            const float64 uv2 = u0.v2 + u1.v2;
            float64_pair_t o;
            o.v1 = (gv1 * g2m_sigmoid(gv1)) * uv1;
            o.v2 = (gv2 * g2m_sigmoid(gv2)) * uv2;
            int5 oc = {d0, b, 0, 0, 0};
            v_bf16_st_tnsr(oc, mlp_act, v_convert_f32_to_bf16_all_b(o));
        } else if (pp < b41) {
            if (slot_k == 0) continue;
            const int b = pp - b40;
            const int row_h = b * 6 + slot_k;
            float64 ssq = (float64)0.0f;
            for (int c = 0; c < 10; ++c) {
                int5 ih = {10240 + (c << 7), row_h, 0, 0, 0};
                int5 ie = {10240 + (c << 7), b, 0, 0, 0};
                const float64_pair_t a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ih, hc_h, SW_L0CS));
                const float64_pair_t e = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ie, hc_e, SW_L0CS));
                const float64 s1 = a.v1 + e.v1;
                const float64 s2 = a.v2 + e.v2;
                qv_e[c] = s1;
                qv_o[c] = s2;
                ssq = v_f32_mac_b(s1, s1, ssq);
                ssq = v_f32_mac_b(s2, s2, ssq);
            }
            const float64 inv_rms = g2m_rsqrt(g2m_sum64(ssq) * (1.0f / 1280.0f) + eps);
            for (int c = 0; c < 10; ++c) {
                const int c0 = c << 7;
                int5 wc = {c0, 0, 0, 0, 0};
                int5 oc = {c0, b, 0, 0, 0};
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, q_norm_w, SW_L0CS));
                float64_pair_t o;
                o.v1 = qv_e[c] * inv_rms * wf.v1;
                o.v2 = qv_o[c] * inv_rms * wf.v2;
                v_bf16_st_tnsr(oc, qr_out, v_convert_f32_to_bf16_all_b(o));
            }
        } else if (pp < b42) {
            // kv_norm(kv_h + kv_e) + forward RoPE on last 64 dims -> k_blk[512, slot_k, b] (ALL k=0..5!)
            const int b = pp - b41;
            const int row_h = b * 6 + slot_k;
            int5 pc = {row_h, 0, 0, 0, 0};
            const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));

            float64 ssq = (float64)0.0f;
            for (int c = 0; c < 4; ++c) {
                int5 ih = {11520 + (c << 7), row_h, 0, 0, 0};
                int5 ie = {11520 + (c << 7), b, 0, 0, 0};
                const float64_pair_t a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ih, hc_h, SW_L0CS));
                const float64_pair_t e = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ie, hc_e, SW_L0CS));
                const float64 s1 = a.v1 + e.v1;
                const float64 s2 = a.v2 + e.v2;
                qv_e[c] = s1;
                qv_o[c] = s2;
                ssq = v_f32_mac_b(s1, s1, ssq);
                ssq = v_f32_mac_b(s2, s2, ssq);
            }
            const float64 inv_rms = g2m_rsqrt(g2m_sum64(ssq) * (1.0f / 512.0f) + eps);
            for (int c = 0; c < 4; ++c) {
                const int c0 = c << 7;
                int5 wc = {c0, 0, 0, 0, 0};
                int5 oc = {c0, slot_k, b, 0, 0};
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, kv_norm_w, SW_L0CS));
                float64_pair_t o;
                o.v1 = qv_e[c] * inv_rms * wf.v1;
                o.v2 = qv_o[c] * inv_rms * wf.v2;
                if (c == 3) {
                    // Forward RoPE on last 64 dims (lanes 32..63; lanes 0..31 have cos=1, sin=0!)
                    float64 cs, sn;
                    G2M_LOAD_ROPE_CS(cos_tab, sin_tab, pos, cs, sn);
                    const float64 r1 = v_f32_mac_b(-o.v2, sn, o.v1 * cs);
                    const float64 r2 = v_f32_mac_b(o.v1, sn, o.v2 * cs);
                    o.v1 = r1;
                    o.v2 = r2;
                }
                v_bf16_st_tnsr(oc, k_blk, v_convert_f32_to_bf16_all_b(o));
            }
        } else {
            if (slot_k == 0) continue;
            const int b = pp - b42;
            const int row_h = b * 6 + slot_k;
            // Use exact proven v_convert_bf16_to_f32_all_b + g2m_nat_to_eo:
            //   .v1 lanes 0..31 = even heads [0, 2, ..., 62], .v2 lanes 0..31 = odd heads [1, 3, ..., 63].
            // Store bg_out[0..31, b] = even heads, bg_out[32..63, b] = odd heads (matched by blk_attn_invrope!).
            int5 ih = {12032, row_h, 0, 0, 0};
            int5 ie = {12032, b, 0, 0, 0};
            int5 bc = {0, slot_k, 0, 0, 0};
            const float64_pair_t gh = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ih, hc_h, SW_L0CS));
            const float64_pair_t ge = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ie, hc_e, SW_L0CS));
            const float64_pair_t bb = g2m_nat_to_eo(v_f32_ld_tnsr_b(bc, bg_bias, SW_L0CS), (float64)0.0f);
            const float64 ev = 2.0f * g2m_sigmoid(2.0f * (gh.v1 + ge.v1 + bb.v1)) - 1.0f;
            const float64 od = 2.0f * g2m_sigmoid(2.0f * (gh.v2 + ge.v2 + bb.v2)) - 1.0f;
            int5 oc0 = {0, b, 0, 0, 0};
            int5 oc1 = {32, b, 0, 0, 0};
            v_f32_st_tnsr_partial(oc0, bg_out, ev, 31, 0);
            v_f32_st_tnsr_partial(oc1, bg_out, od, 31, 0);
        }
    }
}
