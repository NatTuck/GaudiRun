// DFly2-B6 Embed Lookup + RMSNorm for previous token in HiddenStatesCorrection (e_norm = rms_norm(E(prev_tok))).
// Tensors (TPC dim 0 fastest):
//   prev_tok i32  [B]
//   embed_w  bf16 [5120, V]
//   norm_w   bf16 [5120]
//   out      bf16 [5120, B]
// Index space: [B]. Params: eps (f32).
#include "g2m_math_gaudi2.h"

__local__ bfloat128 x_loc[40];

void main(tensor prev_tok, tensor embed_w, tensor norm_w, tensor out, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(out, 0);
    const int NB = D >> 7;
    const float inv_d = g2m_srecip((float)D);

    for (int b = start[0]; b < end[0]; ++b) {
        int5 tc = {b, 0, 0, 0, 0};
        const int tid = s_i32_ld_g((__global__ int*)gen_addr(tc, prev_tok));
        int5 ec = {0, tid, 0, 0, 0};
        float64 ssq = (float64)0.0f;
        for (int k = 0; k < NB; ++k) {
            ec[0] = k << 7;
            const bfloat128 xb = v_bf16_ld_tnsr_b(ec, embed_w, SW_L0CS);
            x_loc[k] = xb;
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb);
            ssq = v_f32_mac_b(xf.v1, xf.v1, ssq);
            ssq = v_f32_mac_b(xf.v2, xf.v2, ssq);
        }
        const float64 inv_rms = g2m_rsqrt(g2m_sum64(ssq) * inv_d + eps);
        int5 wc = {0, 0, 0, 0, 0};
        int5 oc = {0, b, 0, 0, 0};
        for (int k = 0; k < NB; ++k) {
            const int k0 = k << 7;
            wc[0] = k0;
            oc[0] = k0;
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(x_loc[k]);
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w, SW_L0CS));
            float64_pair_t o;
            o.v1 = xf.v1 * inv_rms * wf.v1;
            o.v2 = xf.v2 * inv_rms * wf.v2;
            v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(o));
        }
    }
}
