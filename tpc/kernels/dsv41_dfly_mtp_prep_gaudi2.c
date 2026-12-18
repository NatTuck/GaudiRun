// DFly2-B6 MTP Fusion Prep: computes [enorm(embed(anchor_tok)) ; hnorm(prev_h)] -> eh_in [10240, B] BF16.
// Feeds Direct MME d_dfly_eh_t{1,2,4,8} ([B, 10240] @ [10240, 5120] -> [B, 5120]).
// Tensors (TPC dim 0 fastest):
//   tok_ids  i32  [6 * B]        (anchor token of stream b is at index b*6)
//   embed_w  bf16 [5120, V]
//   prev_h   bf16 [5120, B]      (target final_norm output at pos - 1)
//   enorm_w  bf16 [5120]
//   hnorm_w  bf16 [5120]
//   eh_in    bf16 [10240, B]     ([0..5119]=enorm(E(anchor)), [5120..10239]=hnorm(prev_h))
// Index space: [2 * B] (2*b -> anchor enorm, 2*b+1 -> prev_h hnorm). Params: eps (f32).
#include "g2m_math_gaudi2.h"

__local__ bfloat128 x_loc[40];

void main(tensor tok_ids, tensor embed_w, tensor prev_h, tensor enorm_w, tensor hnorm_w, tensor eh_in, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(prev_h, 0);
    const int NB = D >> 7;
    const float inv_d = g2m_srecip((float)D);

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int b = pp >> 1;
        const int is_h = pp & 1;

        float64 ssq = (float64)0.0f;
        if (!is_h) {
            int5 tc = {b * 6, 0, 0, 0, 0};
            const int tid = s_i32_ld_g((__global__ int*)gen_addr(tc, tok_ids));
            int5 ec = {0, tid, 0, 0, 0};
            for (int k = 0; k < NB; ++k) {
                ec[0] = k << 7;
                const bfloat128 xb = v_bf16_ld_tnsr_b(ec, embed_w, SW_L0CS);
                x_loc[k] = xb;
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb);
                ssq = v_f32_mac_b(xf.v1, xf.v1, ssq);
                ssq = v_f32_mac_b(xf.v2, xf.v2, ssq);
            }
        } else {
            int5 hc = {0, b, 0, 0, 0};
            for (int k = 0; k < NB; ++k) {
                hc[0] = k << 7;
                const bfloat128 xb = v_bf16_ld_tnsr_b(hc, prev_h, SW_L0CS);
                x_loc[k] = xb;
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb);
                ssq = v_f32_mac_b(xf.v1, xf.v1, ssq);
                ssq = v_f32_mac_b(xf.v2, xf.v2, ssq);
            }
        }

        const float64 inv_rms = g2m_rsqrt(g2m_sum64(ssq) * inv_d + eps);
        const int out_off = is_h ? D : 0;
        int5 oc = {out_off, b, 0, 0, 0};
        int5 wc = {0, 0, 0, 0, 0};
        for (int k = 0; k < NB; ++k) {
            const int k0 = k << 7;
            wc[0] = k0;
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(x_loc[k]);
            const bfloat128 wb = is_h ? v_bf16_ld_tnsr_b(wc, hnorm_w, SW_L0CS)
                                      : v_bf16_ld_tnsr_b(wc, enorm_w, SW_L0CS);
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(wb);
            float64_pair_t o;
            o.v1 = xf.v1 * inv_rms * wf.v1;
            o.v2 = xf.v2 * inv_rms * wf.v2;
            oc[0] = out_off + k0;
            v_bf16_st_tnsr(oc, eh_in, v_convert_f32_to_bf16_all_b(o));
        }
    }
}
