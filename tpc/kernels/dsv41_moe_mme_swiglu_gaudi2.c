// DSV4.1f 24-TPC Clamped SwiGLU * top_w + Natural FP8_152 Cast for Direct MME Routed MoE!
// Splits each expert's 2304 outputs into 3 chunks of 768 cols -> index space [3 * E_loc] = [144] for 3x better
// load balance across 24 TPCs when routing skews to hot experts!
//
// Tensors (TPC dim 0 fastest):
//   y_w13    bf16 [2F, M_cap, E_loc]   (2F = 4608, interleaved [g, u] pairs per 256-col block)
//   exp_cnt  i32  [64, E_loc]
//   exp_tw   f32  [64, E_loc]
//   act_exp  u8   [F, M_cap, E_loc]    (F = 2304, natural FP8_152)
// Index space: [3 * E_loc] = [144] split across 24 TPCs. Params: limit (10.0f).
#include "g2m_math_gaudi2.h"

static inline float64 swiglu64(float64 g, float64 u, float limit, float tw) {
    const float64 gc = v_f32_min_b(g, limit);
    const float64 uc = v_f32_min_b(v_f32_max_b(u, -limit), limit);
    return ((gc * g2m_sigmoid(gc)) * uc) * tw;
}

void main(tensor y_w13, tensor exp_cnt, tensor exp_tw, tensor act_exp, float limit)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int E_LOC = get_dim_size(act_exp, 2);

    // Round-robin over [3 * E_loc] so each TPC gets diverse experts + slices (anti-straggler!)
    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int ch = pp / E_LOC;      // 0, 1, 2
        const int e = pp - ch * E_LOC;  // 0..E_loc-1

        int5 cc = {0, e, 0, 0, 0};
        const int cnt = s_i32_ld_g((__global__ int*)gen_addr(cc, exp_cnt));
        if (cnt <= 0) continue;

        const int b_beg = ch * 3;
        const int b_end = b_beg + 3;

        for (int m = 0; m < cnt; ++m) {
            int5 twc = {m, e, 0, 0, 0};
            const float tw = s_f32_ld_g((__global__ float*)gen_addr(twc, exp_tw));

            for (int b = b_beg; b < b_end; ++b) {
                const int in0 = b << 9;   // 512 inputs -> 256 outputs
                const int out0 = b << 8;

                int5 ic = {in0, m, e, 0, 0};
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, y_w13, SW_L0CS));
                ic[0] = in0 + 128;
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, y_w13, SW_L0CS));
                ic[0] = in0 + 256;
                const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, y_w13, SW_L0CS));
                ic[0] = in0 + 384;
                const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, y_w13, SW_L0CS));

                const float64 o0 = swiglu64(f0.v1, f0.v2, limit, tw);
                const float64 o1 = swiglu64(f1.v1, f1.v2, limit, tw);
                const float64 o2 = swiglu64(f2.v1, f2.v2, limit, tw);
                const float64 o3 = swiglu64(f3.v1, f3.v2, limit, tw);

                int5 oc = {out0, m, e, 0, 0};
                v_u8_st_tnsr(oc, act_exp, g2m_f32_quad_to_h8_fast(o0, o1, o2, o3));
            }
        }
    }
}
