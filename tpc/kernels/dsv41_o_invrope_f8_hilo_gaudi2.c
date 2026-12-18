// DSV4.1f Fused SRAM Inverse RoPE + Grouped Transpose + Dynamic FP8_143 Quantizer (Hi+Lo Stacked OR Dyn, 0 spills!).
// Reads PV output o_src [512, 64, W] directly from 48 MiB SRAM, applies exact Inverse RoPE on [384..511]
// into 8 KiB VLM og_buf[32], tracks group amax across 8 heads (4096 dims), and writes act_f8[4096, hm*T_tot, 8] +
// x_scale[0, t_off + t, grp]. Eliminates BOTH sc_.o_grp HBM round-trip AND standalone bf16_to_f8_hilo!
//
// Tensors (TPC dim 0 fastest):
//   o_src   bf16 [512, 64, W]            (SRAM PV output for current wave!)
//   cos_tab f32  [64, max_pos]
//   sin_tab f32  [64, max_pos]
//   pos_buf i32  [W or 1]                (per-token pos for current wave)
//   act_f8  u8   [4096, hm * T_tot, 8]   (natural FP8_143 grouped by 8 heads for wo_a MME)
//   x_scale f32  [64, T_tot, 8]          (scalar F32 scale at lane 0 of (t_off + t, grp))
// Index space: [8 * W]. Params: T_tot, t_off (wave token offset), hilo_mode (0=dyn, 1=Hi+Lo).
#include "g2m_math_gaudi2.h"

__local__ bfloat128 og_buf[32];

void main(tensor o_src, tensor cos_tab, tensor sin_tab, tensor pos_buf, tensor act_f8, tensor x_scale,
          int T_tot, int t_off, int hilo_mode)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int G = get_dim_size(act_f8, 2);
    const int multi_pos = (get_dim_size(pos_buf, 0) > 1);
    int5 p0c = {0, 0, 0, 0, 0};
    const int base_pos = multi_pos ? 0 : s_i32_ld_g((__global__ int*)gen_addr(p0c, pos_buf));

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = (G == 8) ? (pp >> 3) : (pp >> 1);
        const int grp = (G == 8) ? (pp & 7) : (pp & 1);

        int pos;
        if (multi_pos) {
            int5 pc = {t, 0, 0, 0, 0};
            pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
        } else {
            pos = base_pos + t;
        }
        float64 c, s;
        G2M_LOAD_ROPE_CS(cos_tab, sin_tab, pos, c, s);

        float64 vmax0 = 0.0f, vmax1 = 0.0f;
#pragma loop_unroll(1)
        for (int h_in = 0; h_in < 8; ++h_in) {
            const int h = (grp << 3) + h_in;
            const int b = h_in << 2;
            int5 ic = {0, h, t, 0, 0};
            const bfloat128 v0 = v_bf16_ld_tnsr_b(ic, o_src, SW_L0CS); ic[0] = 128;
            const bfloat128 v1 = v_bf16_ld_tnsr_b(ic, o_src, SW_L0CS); ic[0] = 256;
            const bfloat128 v2 = v_bf16_ld_tnsr_b(ic, o_src, SW_L0CS); ic[0] = 384;
            const float64_pair_t v3f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, o_src, SW_L0CS));

            float64_pair_t rot;
            rot.v1 = v_f32_mac_b(v3f.v2, s, v3f.v1 * c);
            rot.v2 = v_f32_mac_b(-v3f.v1, s, v3f.v2 * c);
            const bfloat128 v3 = v_convert_f32_to_bf16_all_b(rot);

            og_buf[b + 0] = v0;
            og_buf[b + 1] = v1;
            og_buf[b + 2] = v2;
            og_buf[b + 3] = v3;

            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v0);
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v1);
            const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(v2);
            const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(v3);
            vmax0 = v_f32_max_b(vmax0, v_f32_max_b(v_f32_max_b(v_f32_abs_b(f0.v1), v_f32_abs_b(f1.v1)),
                                                   v_f32_max_b(v_f32_abs_b(f2.v1), v_f32_abs_b(f3.v1))));
            vmax1 = v_f32_max_b(vmax1, v_f32_max_b(v_f32_max_b(v_f32_abs_b(f0.v2), v_f32_abs_b(f1.v2)),
                                                   v_f32_max_b(v_f32_abs_b(f2.v2), v_f32_abs_b(f3.v2))));
        }

        const int t_dst = t_off + t;
        const float64 amax = g2m_max64(v_f32_max_b(vmax0, vmax1));
        if (hilo_mode) {
            const float64 scale_raw = v_f32_max_b(amax, 1.0e-30f) * (1.0f / 240.0f);
            const float64 inv = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 0.0f, g2m_recip(scale_raw));
            const float64 scale = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 1.0f, scale_raw);
            int5 sc = {0, t_dst, grp, 0, 0};
            v_f32_st_tnsr(sc, x_scale, scale);

            int5 oc_hi = {0, t_dst, grp, 0, 0};
            int5 oc_lo = {0, T_tot + t_dst, grp, 0, 0};
#pragma loop_unroll(1)
            for (int kb = 0; kb < 16; ++kb) {
                const int k0 = kb << 8;
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(og_buf[(kb << 1) + 0]);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(og_buf[(kb << 1) + 1]);
                const g2m_u8_pair_t hl = g2m_f32_quad_to_f8_143_hilo(f0.v1 * inv, f0.v2 * inv, f1.v1 * inv, f1.v2 * inv);
                oc_hi[0] = k0;
                oc_lo[0] = k0;
                v_u8_st_tnsr(oc_hi, act_f8, hl.hi);
                v_u8_st_tnsr(oc_lo, act_f8, hl.lo);
            }
        } else {
            const g2m_pot_scale_t ps = g2m_exact_scale_from_amax(amax);
            int5 sc = {0, t_dst, grp, 0, 0};
            v_f32_st_tnsr(sc, x_scale, ps.scale);

            int5 oc = {0, t_dst, grp, 0, 0};
#pragma loop_unroll(1)
            for (int kb = 0; kb < 16; ++kb) {
                oc[0] = kb << 8;
                const bfloat128 x0 = og_buf[(kb << 1) + 0] * ps.inv_bf16;
                const bfloat128 x1 = og_buf[(kb << 1) + 1] * ps.inv_bf16;
                v_u8_st_tnsr(oc, act_f8, g2m_bf16_pair_to_f8_143_fast_sub(x0, x1));
            }
        }
    }
}
