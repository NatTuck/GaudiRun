// DSV4.1f Phase 8 W3 Startup-Only FP8 W13 Deinterleave + Transpose + c_scale Split (0 VLM spills, 0 st_g!).
// Converts 1 expert's dequantized FP8_143 W13 [N_pad, K] (even cols = Gate, odd cols = Up)
// into plane-split transposed W13_T [K, 2*F_loc] viewed as i32 [K/4, 2*F_loc] where:
//   rows [0 .. F_loc-1]       = Gate[F_loc, K] (row-major, K=5120 contiguous -> 2 TB/s MME trans_b=true!)
//   rows [F_loc .. 2*F_loc-1] = Up  [F_loc, K]
// Also deinterleaves BF16 c_scale_in [N_pad, E_all] row exp_idx -> c_scale_out [2*F_loc, E_all] row exp_idx:
//   [0 .. F_loc-1] = Gate scale, [F_loc .. 2*F_loc-1] = Up scale.
//
// Tensors (TPC dim 0 fastest):
//   0: src         u8   [N_pad, K]          (in SRAM or HBM; cols 0..2*F_loc-1 valid)
//   1: dst         i32  [K / 4, 2 * F_loc]  (in HBM: fp8_w13_addr_[l] + e * (2*F_loc*K))
//   2: cs_in       bf16 [N_pad, E_all]      (raw interleaved c_scale from mxfp4_chan_scale)
//   3: cs_out      bf16 [2 * F_loc, E_all]  (plane-split [Gate[F_loc], Up[F_loc]])
// Index space: [(F_loc / 32) * (K / 64)] split across 24 TPCs.
// Params: f_loc (288 or 576; multiple of 32), exp_idx (0..E_all-1 for cs_in/cs_out).
#include "g2m_math_gaudi2.h"

__local__ unsigned int dt_g[32][16];  // 32 Gate rows x 64 bytes = 2 KiB SLM (0 VLM spills!)
__local__ unsigned int dt_u[32][16];  // 32 Up   rows x 64 bytes = 2 KiB SLM

void main(tensor src, tensor dst, tensor cs_in, tensor cs_out, int f_loc, int exp_idx)
{
    const int5 st = get_index_space_offset();
    const int5 en = st + get_index_space_size();
    const int K_i32 = get_dim_size(dst, 0);  // K / 4 (1280 for K=5120)
    const int n_kb = K_i32 >> 4;             // K / 64 (80 for K=5120)
    const int64 lanes = (int64)read_lane_id_4b_b();

    if (st[0] == 0) {
        // Deinterleave BF16 c_scale: 64 pairs per step via vector BF16->F32 even/odd split (0 st_g, 0 spills!).
#pragma loop_unroll(1)
        for (int j0 = 0; j0 < f_loc; j0 += 64) {
            const int rem = f_loc - j0;
            const int take = (rem < 64) ? rem : 64;
            int5 sic = {j0 << 1, exp_idx, 0, 0, 0};
            const float64_pair_t p = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sic, cs_in, SW_L0CS));
            const bfloat128 gv = g2m_f32_to_bf16_lo64(p.v1);
            const bfloat128 uv = g2m_f32_to_bf16_lo64(p.v2);
            int5 doc_g = {j0, exp_idx, 0, 0, 0};
            int5 doc_u = {f_loc + j0, exp_idx, 0, 0, 0};
            v_bf16_st_tnsr_partial(doc_g, cs_out, gv, take - 1, 0);
            v_bf16_st_tnsr_partial(doc_u, cs_out, uv, take - 1, 0);
        }
    }

    for (int wi = st[0]; wi < en[0]; ++wi) {
        const int pb = wi / n_kb;
        const int kb = wi - pb * n_kb;
        const int p0 = pb << 5;   // 32 pairs
        const int k0 = kb << 6;   // 64 k-rows

        for (int r = 0; r < 32; ++r) {
            for (int q = 0; q < 16; ++q) {
                dt_g[r][q] = 0u;
                dt_u[r][q] = 0u;
            }
        }

#pragma loop_unroll(1)
        for (int dk = 0; dk < 64; ++dk) {
            const int qk = dk >> 2;
            const int sh = (dk & 3) << 3;
            int5 sc = {p0 << 1, k0 + dk, 0, 0, 0};
#pragma loop_unroll(1)
            for (int q = 0; q < 16; ++q) {
                sc[0] = (p0 << 1) + (q << 2);
                const unsigned int w = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(sc, src));
                const int r0 = q << 1;
                dt_g[r0 + 0][qk] |= ((w & 0xffu) << sh);
                dt_u[r0 + 0][qk] |= (((w >> 8) & 0xffu) << sh);
                dt_g[r0 + 1][qk] |= (((w >> 16) & 0xffu) << sh);
                dt_u[r0 + 1][qk] |= ((w >> 24) << sh);
            }
        }

#pragma loop_unroll(1)
        for (int r = 0; r < 32; ++r) {
            int64 vg = (int64)0;
            int64 vu = (int64)0;
#pragma loop_unroll(1)
            for (int q = 0; q < 16; ++q) {
                vg = v_i32_sel_eq_i32_b(lanes, q, (int)dt_g[r][q], vg);
                vu = v_i32_sel_eq_i32_b(lanes, q, (int)dt_u[r][q], vu);
            }
            int5 gc = {k0 >> 2, p0 + r, 0, 0, 0};
            int5 uc = {k0 >> 2, f_loc + p0 + r, 0, 0, 0};
            v_i32_st_tnsr_partial(gc, dst, vg, 15, 0);
            v_i32_st_tnsr_partial(uc, dst, vu, 15, 0);
        }
    }
}
