// DSV4.1f 24-TPC Indirect-Indexed Clamped SwiGLU * top_w + Natural FP8_152 Cast for Active-Only SRAM Ping-Pong MoE!
// Reads compacted 24-slot w13 output y_w13[k] (k=0..23), looks up local expert e = exp_list[k] (-1 => skip),
// fetches exp_cnt[e] & exp_tw[e], and writes act_exp[e] (natural FP8_152) for Direct MME w2!
//
// Tensors (TPC dim 0 fastest):
//   y_w13    bf16 [2F, M_cap, K_CHUNK]  (2F = 4608, interleaved [g, u] pairs per 256-col block)
//   exp_cnt  i32  [64, E_loc]
//   exp_tw   f32  [256, E_loc]
//   exp_list i32  [K_CHUNK]             (local expert id 0..E_loc-1 or -1 if inactive)
//   act_exp  u8   [F, M_cap, E_loc]     (F = 2304, natural FP8_152)
// Index space: [9 * 2 * K_CHUNK] = [864] (for K_CHUNK=48): 9 col blocks x 2 m-parities per active expert!
// Params: limit (10.0f), par_shift (1 => 2 parities, 2 => 4 parities).
#include "g2m_math_gaudi2.h"

static inline float64 swiglu64(float64 g, float64 u, float limit, float tw) {
    const float64 gc = v_f32_min_b(g, limit);
    const float64 uc = v_f32_min_b(v_f32_max_b(u, -limit), limit);
    return ((gc * g2m_sigmoid(gc)) * uc) * tw;
}

void main(tensor y_w13, tensor exp_cnt, tensor exp_tw, tensor exp_list, tensor act_exp, float limit, int par_shift)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int K_CHUNK = get_dim_size(exp_list, 0);
    const int p_sh = (par_shift > 0) ? par_shift : 1;
    const int p_step = 1 << p_sh;
    const int p_mask = p_step - 1;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int slice = pp / K_CHUNK;      // 0..(9*p_step - 1)
        const int k = pp - slice * K_CHUNK;  // 0..K_CHUNK-1
        const int b = slice >> p_sh;         // 0..8 (256-col block)
        const int par = slice & p_mask;      // 0..(p_step - 1)

        int5 elc = {k, 0, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(elc, exp_list));
        if (e < 0) continue;

        int5 cc = {0, e, 0, 0, 0};
        const int cnt = s_i32_ld_g((__global__ int*)gen_addr(cc, exp_cnt));
        if (cnt <= par) continue;

        const int in0 = b << 9;   // 512 inputs -> 256 outputs
        const int out0 = b << 8;

        for (int m = par; m < cnt; m += p_step) {
            int5 twc = {m, e, 0, 0, 0};
            const float tw = s_f32_ld_g((__global__ float*)gen_addr(twc, exp_tw));

            int5 ic = {in0, m, k, 0, 0};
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
