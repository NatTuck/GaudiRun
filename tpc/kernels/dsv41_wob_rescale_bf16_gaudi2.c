// DSV4.1f Compact TP4 Post-MME Rescale (+ Optional Hi+Lo Recombine & Accumulate/Add) -> BF16 [5120, T].
// Supports:
//   - Rescaling FP8_143 wo_b_tp4 / sh2_tp4 output BEFORE HCL AllGather/AllReduce (when ranks hold rank-local c_scale/x_scale).
//   - flags bit 0 (1): in_hilo (y_raw is [5120, 2*T], recomposes hi + 0.0625f * lo matching mega_mhc_f8).
//   - flags bit 1 (2): accum_dst (loads existing out[d0, t] and adds into it before BF16 store).
//   - flags bit 2 (4): pure_add (y_raw is already rescaled BF16; skips c_scale/x_scale and computes out += y_raw).
//   - flags bit 3 (8): out_f32_eo (out is F32 [5120, T] in [even64, odd64] layout, matching moe_mme_reduce_f8 / hc_post).
//   - flags bit 4 (16): in_f32_eo (y_raw is F32 [5120, T] in [even64, odd64] layout; converts directly to natural BF16 out).
//   - flags bit 5 (32): sum_j6_f32_eo (y_raw is F32 [5120, 6*T] canonical j=0..5 EO slots; sums in exact j=0..5 order -> BF16;
//                       when combined with accum_dst (bit 1), rounds routed sum to BF16 first then F32-adds onto BF16 out).
//   - flags bit 6 (64): copy_bf16 (pure natural BF16 copy out = y_raw).
//
// Tensors (TPC dim 0 fastest):
//   y_raw    bf16/f32 [5120, T_or_2T_or_6T]
//   c_scale  f32  [5120]   (pre-interleaved [even 64, odd 64] per 128 cols; dummy allowed if flags & 116)
//   x_scale  f32  [64, T]  (lane 0 = per-token dynamic scale; dummy allowed if flags & 116)
//   out      bf16/f32 [5120, T]
// Index space: [40 * T]. Param: flags.
#include "g2m_math_gaudi2.h"

void main(tensor y_raw, tensor c_scale, tensor x_scale, tensor out, int flags)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NT = get_dim_size(out, 0) >> 7;  // 40
    const int T = get_dim_size(out, 1);
    const int in_hilo = flags & 1;
    const int accum_dst = (flags >> 1) & 1;
    const int pure_add = (flags >> 2) & 1;
    const int out_f32_eo = (flags >> 3) & 1;
    const int in_f32_eo = (flags >> 4) & 1;
    const int sum_j6_f32_eo = (flags >> 5) & 1;
    const int copy_bf16 = (flags >> 6) & 1;

    int cached_t = -1;
    float64 sx = (float64)1.0f;

    int t = start[0] / NT;
    int tile = start[0] - t * NT;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int d0 = tile << 7;
        if (copy_bf16) {
            int5 sc = {d0, t, 0, 0, 0};
            v_bf16_st_tnsr(sc, out, v_bf16_ld_tnsr_b(sc, y_raw, SW_L0CS));
            if (++tile == NT) {
                tile = 0;
                ++t;
            }
            continue;
        }
        float64_pair_t x;

        if (sum_j6_f32_eo) {
            x.v1 = (float64)0.0f;
            x.v2 = (float64)0.0f;
            const int base_j = t * 6;
#pragma loop_unroll(1)
            for (int j = 0; j < 6; ++j) {
                int5 sc = {d0, base_j + j, 0, 0, 0};
                int5 sc1 = {d0 + 64, base_j + j, 0, 0, 0};
                x.v1 += v_f32_ld_tnsr_b(sc, y_raw, SW_L0CS);
                x.v2 += v_f32_ld_tnsr_b(sc1, y_raw, SW_L0CS);
            }
            if (accum_dst) {
                const float64_pair_t rbf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(x));
                int5 sc = {d0, t, 0, 0, 0};
                const float64_pair_t prev = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, out, SW_L0CS));
                x.v1 = rbf.v1 + prev.v1;
                x.v2 = rbf.v2 + prev.v2;
            }
        } else if (in_f32_eo) {
            int5 sc = {d0, t, 0, 0, 0};
            int5 sc1 = {d0 + 64, t, 0, 0, 0};
            x.v1 = v_f32_ld_tnsr_b(sc, y_raw, SW_L0CS);
            x.v2 = v_f32_ld_tnsr_b(sc1, y_raw, SW_L0CS);
        } else if (pure_add) {
            int5 sc = {d0, t, 0, 0, 0};
            x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, y_raw, SW_L0CS));
            if (out_f32_eo) {
                int5 sc1 = {d0 + 64, t, 0, 0, 0};
                x.v1 += v_f32_ld_tnsr_b(sc, out, SW_L0CS);
                x.v2 += v_f32_ld_tnsr_b(sc1, out, SW_L0CS);
            } else {
                const float64_pair_t prev = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, out, SW_L0CS));
                x.v1 += prev.v1;
                x.v2 += prev.v2;
            }
        } else {
            if (t != cached_t) {
                cached_t = t;
                int5 sxc = {0, t, 0, 0, 0};
                sx = (float64)s_f32_ld_g((__global__ float*)gen_addr(sxc, x_scale));
            }
            int5 sc = {d0, t, 0, 0, 0};
            const bfloat128 bhi = v_bf16_ld_tnsr_b(sc, y_raw, SW_L0CS);
            bfloat128 blo = (bfloat128)0;
            if (in_hilo) {
                int5 slc = {d0, T + t, 0, 0, 0};
                blo = v_bf16_ld_tnsr_b(slc, y_raw, SW_L0CS);
            }
            int5 c0 = {d0, 0, 0, 0, 0};
            int5 c1 = {d0 + 64, 0, 0, 0, 0};
            const float64 fc0 = v_f32_ld_tnsr_b(c0, c_scale, SW_L0CS);
            const float64 fc1 = v_f32_ld_tnsr_b(c1, c_scale, SW_L0CS);
            x = v_convert_bf16_to_f32_all_b(bhi);
            if (in_hilo) {
                const float64_pair_t xl = v_convert_bf16_to_f32_all_b(blo);
                x.v1 = v_f32_mac_b(xl.v1, 0.0625f, x.v1);
                x.v2 = v_f32_mac_b(xl.v2, 0.0625f, x.v2);
            }
            x.v1 = x.v1 * (fc0 * sx);
            x.v2 = x.v2 * (fc1 * sx);
            if (accum_dst) {
                if (out_f32_eo) {
                    int5 sc1 = {d0 + 64, t, 0, 0, 0};
                    x.v1 += v_f32_ld_tnsr_b(sc, out, SW_L0CS);
                    x.v2 += v_f32_ld_tnsr_b(sc1, out, SW_L0CS);
                } else {
                    const float64_pair_t prev = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, out, SW_L0CS));
                    x.v1 += prev.v1;
                    x.v2 += prev.v2;
                }
            }
        }

        int5 oc = {d0, t, 0, 0, 0};
        if (out_f32_eo) {
            int5 oc1 = {d0 + 64, t, 0, 0, 0};
            v_f32_st_tnsr(oc, out, x.v1);
            v_f32_st_tnsr(oc1, out, x.v2);
        } else {
            v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(x));
        }

        if (++tile == NT) {
            tile = 0;
            ++t;
        }
    }
}
