// DSV4.1f 24-TPC Indexer Query BF16 -> Per-(Token,Head) Exact FP8_143 + Fused iw_eff = iw * q_scale.
// Table-free (0 LOOKUP, 0 CALC_FP_SPECIAL), 0 VLM spills.
//
// Tensors (TPC dim 0 fastest):
//   0: iq_bf16 bf16 [128, 32, T]
//   1: iw_in   f32  [32, T]
//   2: iq_f8   u8   [256, 16, T]  (2 heads x 128 FP8_143 bytes per row = [128, 32, T])
//   3: iw_eff  f32  [32, T]       (iw_in * q_scale)
// Index space: [T].
#include "g2m_math_gaudi2.h"

static inline g2m_pot_scale_t bf16_row128_scale(bfloat128 x) {
    const float64_pair_t xf = v_convert_bf16_to_f32_all_b(x);
    const float64 amax = g2m_max64(v_f32_max_b(v_f32_abs_b(xf.v1), v_f32_abs_b(xf.v2)));
    return g2m_exact_scale_from_amax(amax);
}

void main(tensor iq_bf16, tensor iw_in, tensor iq_f8, tensor iw_eff)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int64 lane_id = (int64)read_lane_id_4b_b();

    for (int t = start[0]; t < end[0]; ++t) {
        float64 qsc_v = (float64)1.0f;
#pragma loop_unroll(1)
        for (int hp = 0; hp < 16; ++hp) {
            const int h = hp << 1;
            int5 c0 = {0, h, t, 0, 0};
            int5 c1 = {0, h + 1, t, 0, 0};
            const bfloat128 q0 = v_bf16_ld_tnsr_b(c0, iq_bf16, SW_L0CS);
            const bfloat128 q1 = v_bf16_ld_tnsr_b(c1, iq_bf16, SW_L0CS);
            const g2m_pot_scale_t ps0 = bf16_row128_scale(q0);
            const g2m_pot_scale_t ps1 = bf16_row128_scale(q1);
            int5 oc = {0, hp, t, 0, 0};
            v_u8_st_tnsr(oc, iq_f8, g2m_bf16_pair_to_f8_143_fast_sub(q0 * ps0.inv_bf16, q1 * ps1.inv_bf16));
            qsc_v = v_f32_sel_eq_i32_b(lane_id, h,     ps0.scale, qsc_v);
            qsc_v = v_f32_sel_eq_i32_b(lane_id, h + 1, ps1.scale, qsc_v);
        }
        int5 wc = {0, t, 0, 0, 0};
        const float64 iw_v = v_f32_ld_tnsr_b(wc, iw_in, SW_L0CS);
        v_f32_st_tnsr_partial(wc, iw_eff, iw_v * qsc_v, 31, 0);
    }
}
