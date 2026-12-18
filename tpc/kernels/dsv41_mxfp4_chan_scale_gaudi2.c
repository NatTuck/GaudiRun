// DSV4.1f Startup 24-TPC Per-Channel PoT Scale Extractor for MXFP4 -> Lossless FP8_143 MoE Weights!
// Scans packed MXFP4 nibbles (w) & block-32 OCP E8M0 exponents (bs) in existing 256-col interleave (zero .g2w repack!):
//   - Any block with E2M1 magnitude >= 6 (4.0 or 6.0) bumps candidate exponent by +1 so decoded weights <= 240.0 (never Inf/NaN).
//   - All-zero channel defaults to c_code = 133 (c_scale = 2^(133-133) = 1.0); nonzero channels clamp c_code >= 7.
//   - Outputs c_code u8 [N_total, E_all] and exact BF16 c_scale = ((c_code - 6) << 7) in matching 256-col interleave!
//
// Tensors (TPC dim 0 fastest):
//   w           u8   [N_total, K/2, E_all]   (256-col interleaved packed E2M1 nibbles)
//   bs          u8   [N_total, K/32, E_all]  (256-col interleaved OCP E8M0 exponents)
//   c_code_out  u8   [N_total, E_all]        (per-channel E8M0 code for mxfp4_deq*_f8_143)
//   c_scale_out bf16 [N_total, E_all]        (exact BF16 2^(c_code - 133) for moe_sram_swiglu_f8 / moe_reduce_f8)
// Index space: [(N_total / 256) * E_all].
#include "g2m_math_gaudi2.h"

void main(tensor w, tensor bs, tensor c_code_out, tensor c_scale_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int N_tot = get_dim_size(w, 0);
    const int NG = (N_tot + 255) >> 8;
    const int KB = get_dim_size(bs, 1);

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int e = pp / NG;
        const int n_blk = pp - e * NG;
        const int n0 = n_blk << 8;

        uchar256 c_max = (uchar256)0;
        int5 bc = {n0, 0, e, 0, 0};
        int5 wc = {n0, 0, e, 0, 0};

#pragma loop_unroll(1)
        for (int kb = 0; kb < KB; ++kb) {
            bc[1] = kb;
            const uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            const int rbase = kb << 4;

            uchar256 max_mag = (uchar256)0;
#pragma loop_unroll(4)
            for (int h = 0; h < 16; ++h) {
                wc[1] = rbase + h;
                const uchar256 b = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                max_mag = v_u8_max_b(max_mag, b & (uchar256)0x07);
                max_mag = v_u8_max_b(max_mag, (b >> 4) & (uchar256)0x07);
            }

            const uchar256 bump = v_u8_sel_geq_u8_b(max_mag, (uchar256)6, (uchar256)1, (uchar256)0);
            const uchar256 shifted = v_u8_add_b(bs_cur, bump, SW_SAT);
            const uchar256 cand = v_u8_sel_eq_u8_b(max_mag, (uchar256)0, (uchar256)0, shifted);
            c_max = v_u8_max_b(c_max, cand);
        }

        const uchar256 c_clamped = v_u8_max_b(c_max, (uchar256)7);
        const uchar256 c_code = v_u8_sel_eq_u8_b(c_max, (uchar256)0, (uchar256)133, c_clamped);

        const int rem = N_tot - n0;
        int5 oc = {n0, e, 0, 0, 0};
        const ushort256 cs_lin = convert_uchar256_to_ushort256(c_code, SW_LINEAR);
        const ushort128 s0u = (cs_lin.v1 - (ushort128)6) << 7;
        const ushort128 s1u = (cs_lin.v2 - (ushort128)6) << 7;
        if (rem >= 256) {
            v_u8_st_tnsr(oc, c_code_out, c_code);
            v_bf16_st_tnsr(oc, c_scale_out, *((const bfloat128*)&s0u));
            oc[0] = n0 + 128;
            v_bf16_st_tnsr(oc, c_scale_out, *((const bfloat128*)&s1u));
        } else {
            v_u8_st_tnsr_partial(oc, c_code_out, c_code, rem - 1, 0);
            if (rem >= 128) {
                v_bf16_st_tnsr(oc, c_scale_out, *((const bfloat128*)&s0u));
                if (rem > 128) {
                    oc[0] = n0 + 128;
                    v_bf16_st_tnsr_partial(oc, c_scale_out, *((const bfloat128*)&s1u), rem - 129, 0);
                }
            } else {
                v_bf16_st_tnsr_partial(oc, c_scale_out, *((const bfloat128*)&s0u), rem - 1, 0);
            }
        }
    }
}
