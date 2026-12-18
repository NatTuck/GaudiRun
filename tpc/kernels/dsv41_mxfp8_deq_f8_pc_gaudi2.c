// Startup 24-TPC Exact MXFP8 (256-col interleaved normalized E4M3FN + E8M0) -> Natural [N, K] Per-Channel FP8_143 Converter.
// Tight Power-of-Two (2^ceil(log2(peak/240.0))) per-channel scaling + subnormal preservation + pre-interleaved [even 64, odd 64] F32 scales:
//   Pass 1: Exact F32 max|w * 2^(bs - 127)| per output column across all blocks -> power = tight PoT exponent so |w|/2^power <= 240.0.
//           Tight PoT shifts exponent bits losslessly (zero 3-bit MXFP8 mantissa scrambling -> rel_l2 ~2e-5 vs ~2.2e-2 non-PoT!)
//           and writes pre-interleaved F32 c_scale = 2^(power + bias_shift) (zero runtime shuffle / zero BF16 rounding!).
//   Pass 2: Scales weights in F32 by 2^(bs - 127 - power) and encodes via g2m_f32_quad_to_f8_143_sub (subnormals preserved).
//
// Tensors (TPC dim 0 fastest):
//   w       u8   [N, K, G]      (MXFP8 E4M3FN normalized exp<=14, 256-col interleaved)
//   bs      u8   [N, K/32, G]   (OCP E8M0, 256-col interleaved)
//   out     u8   [N, K]         (natural column order [0..N-1] IEEE FP8_143, bias 7, max <= 240.0)
//   c_scale f32  [N]            (128-col pre-interleaved [even 64, odd 64], 2^(power + bias_shift))
// Index space: [N / 256]. Params: g_idx (0..G-1), bias_shift (4 for bias_b=11 MME descriptors).
//   n_off_blks: source col-block offset in units of 256 cols (0 for full / K-sharded)
//   kb_off:     source K-block offset in units of 32 rows (0 for full / N-sharded)
//   valid_n_blks: non-zero valid col-blocks (< end zero-padded, c_scale=1.0f*2^bs, e.g. sh13_tp4 5/4 out of 6)
//   valid_kb:     non-zero valid K-blocks (< KB zero-padded, e.g. sh2_tp4 20/16 out of 24)
#include "g2m_math_gaudi2.h"

// Compute tight power-of-two exponent p in [-64, 64] such that peak / 2^p <= 240.0f.
static inline int64 g2m_pot_exp_240(float64 peak) {
    const int64 bits = as_int64(peak);
    const int64 exp = (bits >> 23) & 0xff;
    const int64 man = bits & 0x7fffff;
    // 240.0f = 1.875 * 2^7 = 0x43700000 (exp=134, man=0x700000)
    int64 power = exp - 134 + v_i32_sel_grt_i32_b(man, 0x700000, 1, 0);
    return v_i32_min_b(v_i32_max_b(power, -64), 64);
}

void main(tensor w, tensor bs, tensor out, tensor c_scale,
          int g_idx, int bias_shift, int n_off_blks, int kb_off, int valid_n_blks, int valid_kb)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int KB = get_dim_size(out, 1) >> 5;
    const int KB_act = (valid_kb > 0 && valid_kb < KB) ? valid_kb : KB;
    const float64 shift_mul = (float64)as_float((127 + bias_shift) << 23);

    for (int n_blk = start[0]; n_blk < end[0]; ++n_blk) {
        const int n0 = n_blk << 8;
        if (valid_n_blks > 0 && n_blk >= valid_n_blks) {
            int5 csc = {n0, 0, 0, 0, 0};
            v_f32_st_tnsr(csc, c_scale, shift_mul); csc[0] = n0 + 64;
            v_f32_st_tnsr(csc, c_scale, shift_mul); csc[0] = n0 + 128;
            v_f32_st_tnsr(csc, c_scale, shift_mul); csc[0] = n0 + 192;
            v_f32_st_tnsr(csc, c_scale, shift_mul);
            int5 oc_z = {n0, 0, 0, 0, 0};
            const uchar256 zero_u8 = (uchar256)0;
            const int K_tot = KB << 5;
#pragma loop_unroll(1)
            for (int k = 0; k < K_tot; ++k) {
                oc_z[1] = k;
                v_u8_st_tnsr(oc_z, out, zero_u8);
            }
            continue;
        }
        const int w_n0 = (n_off_blks << 8) + n0;

        float64 peak0a = 0.0f, peak0b = 0.0f;
        float64 peak1a = 0.0f, peak1b = 0.0f;
        int5 bc = {w_n0, 0, g_idx, 0, 0};
        int5 wc = {w_n0, 0, g_idx, 0, 0};

#pragma loop_unroll(1)
        for (int kb = 0; kb < KB_act; ++kb) {
            bc[1] = kb_off + kb;
            const uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            const ushort128_pair_t bs_u = v_convert_u8_to_u16_all_b(bs_cur);
            const ushort128 s0_u = bs_u.v1 << 7;
            const ushort128 s1_u = bs_u.v2 << 7;
            const float64_pair_t fs0 = v_convert_bf16_to_f32_all_b(*((const bfloat128*)&s0_u));
            const float64_pair_t fs1 = v_convert_bf16_to_f32_all_b(*((const bfloat128*)&s1_u));
            const int kbase = (kb_off + kb) << 5;

            bfloat128 bm0 = (bfloat128)0;
            bfloat128 bm1 = (bfloat128)0;
#pragma loop_unroll(4)
            for (int h = 0; h < 32; ++h) {
                wc[1] = kbase + h;
                const uchar256 b = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                const bfloat128_pair_t p = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&b));
                bm0 = v_bf16_max_b(bm0, v_bf16_abs_b(p.v1));
                bm1 = v_bf16_max_b(bm1, v_bf16_abs_b(p.v2));
            }

            const float64_pair_t fm0 = v_convert_bf16_to_f32_all_b(bm0);
            const float64_pair_t fm1 = v_convert_bf16_to_f32_all_b(bm1);
            peak0a = v_f32_max_b(peak0a, fm0.v1 * fs0.v1);
            peak0b = v_f32_max_b(peak0b, fm0.v2 * fs0.v2);
            peak1a = v_f32_max_b(peak1a, fm1.v1 * fs1.v1);
            peak1b = v_f32_max_b(peak1b, fm1.v2 * fs1.v2);
        }

        const int64 pow0a = g2m_pot_exp_240(peak0a);
        const int64 pow0b = g2m_pot_exp_240(peak0b);
        const int64 pow1a = g2m_pot_exp_240(peak1a);
        const int64 pow1b = g2m_pot_exp_240(peak1b);

        const float64 inv0a = v_f32_sel_leq_f32_b(peak0a, 1.0e-30f, 0.0f, as_float64((127 - pow0a) << 23));
        const float64 inv0b = v_f32_sel_leq_f32_b(peak0b, 1.0e-30f, 0.0f, as_float64((127 - pow0b) << 23));
        const float64 inv1a = v_f32_sel_leq_f32_b(peak1a, 1.0e-30f, 0.0f, as_float64((127 - pow1a) << 23));
        const float64 inv1b = v_f32_sel_leq_f32_b(peak1b, 1.0e-30f, 0.0f, as_float64((127 - pow1b) << 23));

        const int64 sh_base = 127 + bias_shift;
        int5 csc = {n0, 0, 0, 0, 0};
        v_f32_st_tnsr(csc, c_scale, v_f32_sel_leq_f32_b(peak0a, 1.0e-30f, shift_mul, as_float64((sh_base + pow0a) << 23)));
        csc[0] = n0 + 64;
        v_f32_st_tnsr(csc, c_scale, v_f32_sel_leq_f32_b(peak0b, 1.0e-30f, shift_mul, as_float64((sh_base + pow0b) << 23)));
        csc[0] = n0 + 128;
        v_f32_st_tnsr(csc, c_scale, v_f32_sel_leq_f32_b(peak1a, 1.0e-30f, shift_mul, as_float64((sh_base + pow1a) << 23)));
        csc[0] = n0 + 192;
        v_f32_st_tnsr(csc, c_scale, v_f32_sel_leq_f32_b(peak1b, 1.0e-30f, shift_mul, as_float64((sh_base + pow1b) << 23)));

        int5 oc = {n0, 0, 0, 0, 0};
        bc[1] = kb_off;
        uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
#pragma loop_unroll(1)
        for (int kb = 0; kb < KB_act; ++kb) {
            const ushort128_pair_t bs_u = v_convert_u8_to_u16_all_b(bs_cur);
            if (kb + 1 < KB_act) {
                bc[1] = kb_off + kb + 1;
                bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            }
            const ushort128 s0_u = bs_u.v1 << 7;
            const ushort128 s1_u = bs_u.v2 << 7;
            const float64_pair_t fs0 = v_convert_bf16_to_f32_all_b(*((const bfloat128*)&s0_u));
            const float64_pair_t fs1 = v_convert_bf16_to_f32_all_b(*((const bfloat128*)&s1_u));
            const float64 r0a = fs0.v1 * inv0a;
            const float64 r0b = fs0.v2 * inv0b;
            const float64 r1a = fs1.v1 * inv1a;
            const float64 r1b = fs1.v2 * inv1b;
            const int w_kbase = (kb_off + kb) << 5;
            const int o_kbase = kb << 5;
#pragma loop_unroll(1)
            for (int h = 0; h < 32; ++h) {
                wc[1] = w_kbase + h;
                const uchar256 b0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                const bfloat128_pair_t p0 = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&b0));
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(p0.v1);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(p0.v2);
                const float64 lo_c = -240.0f, hi_c = 240.0f;
                const float64 a0 = v_f32_min_b(v_f32_max_b(f0.v1 * r0a, lo_c), hi_c);
                const float64 a1 = v_f32_min_b(v_f32_max_b(f0.v2 * r0b, lo_c), hi_c);
                const float64 a2 = v_f32_min_b(v_f32_max_b(f1.v1 * r1a, lo_c), hi_c);
                const float64 a3 = v_f32_min_b(v_f32_max_b(f1.v2 * r1b, lo_c), hi_c);
                oc[1] = o_kbase + h;
                v_u8_st_tnsr(oc, out, g2m_f32_quad_to_f8_143_sub(a0, a1, a2, a3));
            }
        }
        if (KB_act < KB) {
            const uchar256 zero_u8 = (uchar256)0;
#pragma loop_unroll(1)
            for (int kb = KB_act; kb < KB; ++kb) {
                const int o_kbase = kb << 5;
#pragma loop_unroll(1)
                for (int h = 0; h < 32; ++h) {
                    oc[1] = o_kbase + h;
                    v_u8_st_tnsr(oc, out, zero_u8);
                }
            }
        }
    }
}
