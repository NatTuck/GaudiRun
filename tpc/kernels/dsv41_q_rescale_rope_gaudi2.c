// DSV4.1f Fused 24-TPC Per-Channel + Per-Token Rescale (with optional Hi+Lo recombination) + Complex RoPE-64 on q (in-place).
// Zero extra kernel launches after wq_b FP8_143 MME: rescales all 512 dims of q[512, h, t] by
// (c_scale_preinterleaved_f32 * x_scale[0, t]) in F32 and applies RoPE-64 on the last 128 dims [384..511].
// When use_hilo != 0, q has [512, 64, 2*T_real] and recomposes q = hi + lo * 0.0625f before rescaling in-place into [0..T_real-1].
//
// Tensors (TPC dim 0 fastest):
//   q       bf16 [512, 64, T_or_2T]
//   c_scale f32  [512, 64]          (pre-interleaved [even 64, odd 64] per 128 cols from dsv41_mxfp8_deq_f8_pc)
//   x_scale f32  [64, T_real]       (lane 0 = dynamic scale from dsv41_bf16_to_f8_hilo / dyn on qr)
//   cos_tab f32  [64, max_pos]
//   sin_tab f32  [64, max_pos]
//   pos_buf i32  [1 or T_real]
// Index space: [64 * T_real]. Params: inv (0=forward), pos_stride, pos_offset, use_hilo (0 or 1).
#include "g2m_math_gaudi2.h"

void main(tensor q, tensor c_scale, tensor x_scale, tensor cos_tab, tensor sin_tab, tensor pos_buf,
          int inv, int pos_stride, int pos_offset, int use_hilo)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(q, 1);
    const int T_dim = get_dim_size(q, 2);
    const int T_real = use_hilo ? (T_dim >> 1) : T_dim;

    const int multi_pos = (get_dim_size(pos_buf, 0) > 1);
    int5 pc = {0, 0, 0, 0, 0};
    const int base_pos = multi_pos ? 0 : (s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf)) + pos_offset);

    const int h64 = (H == 64);
    int t = h64 ? (start[0] >> 6) : (start[0] / H);
    int h = h64 ? (start[0] & 63) : (start[0] - t * H);
    int cached_t = -1;
    int skip_t = 0;
    float64 sx = 1.0f;
    float64 c_v = 1.0f;
    float64 s_v = 0.0f;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        if (t != cached_t) {
            cached_t = t;
            int pos;
            if (multi_pos) {
                int5 ptc = {t, 0, 0, 0, 0};
                pos = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf)) + pos_offset;
                skip_t = (pos < 0);
            } else {
                pos = base_pos + t * pos_stride;
                skip_t = 0;
            }
            if (!skip_t) {
                int5 sxc = {0, t, 0, 0, 0};
                sx = (float64)s_f32_ld_g((__global__ float*)gen_addr(sxc, x_scale));
                G2M_LOAD_ROPE_CS(cos_tab, sin_tab, pos, c_v, s_v);
            }
        }
        if (!skip_t) {
            int5 qc = {0, h, t, 0, 0};
            int5 cc0 = {0, h, 0, 0, 0};
            int5 cc1 = {64, h, 0, 0, 0};
            if (!use_hilo) {
                // Fast single-pass path: issue all 4 streaming q loads upfront (4x MLP) + L0/L2-cached c_scale!
                int5 qc1 = {128, h, t, 0, 0};
                int5 qc2 = {256, h, t, 0, 0};
                int5 qc3 = {384, h, t, 0, 0};
                const bfloat128 bq0 = v_bf16_ld_tnsr_b(qc, q, SW_L0CS);
                const bfloat128 bq1 = v_bf16_ld_tnsr_b(qc1, q, SW_L0CS);
                const bfloat128 bq2 = v_bf16_ld_tnsr_b(qc2, q, SW_L0CS);
                const bfloat128 bq3 = v_bf16_ld_tnsr_b(qc3, q, SW_L0CS);

                {
                    const float64_pair_t fq = v_convert_bf16_to_f32_all_b(bq0);
                    const float64 fc0 = v_f32_ld_tnsr_b(cc0, c_scale);
                    const float64 fc1 = v_f32_ld_tnsr_b(cc1, c_scale);
                    float64_pair_t fo = {fq.v1 * (fc0 * sx), fq.v2 * (fc1 * sx)};
                    v_bf16_st_tnsr(qc, q, v_convert_f32_to_bf16_all_b(fo));
                }
                {
                    cc0[0] = 128; cc1[0] = 192;
                    const float64_pair_t fq = v_convert_bf16_to_f32_all_b(bq1);
                    const float64 fc0 = v_f32_ld_tnsr_b(cc0, c_scale);
                    const float64 fc1 = v_f32_ld_tnsr_b(cc1, c_scale);
                    float64_pair_t fo = {fq.v1 * (fc0 * sx), fq.v2 * (fc1 * sx)};
                    v_bf16_st_tnsr(qc1, q, v_convert_f32_to_bf16_all_b(fo));
                }
                {
                    cc0[0] = 256; cc1[0] = 320;
                    const float64_pair_t fq = v_convert_bf16_to_f32_all_b(bq2);
                    const float64 fc0 = v_f32_ld_tnsr_b(cc0, c_scale);
                    const float64 fc1 = v_f32_ld_tnsr_b(cc1, c_scale);
                    float64_pair_t fo = {fq.v1 * (fc0 * sx), fq.v2 * (fc1 * sx)};
                    v_bf16_st_tnsr(qc2, q, v_convert_f32_to_bf16_all_b(fo));
                }
                {
                    cc0[0] = 384; cc1[0] = 448;
                    const float64_pair_t fq = v_convert_bf16_to_f32_all_b(bq3);
                    const float64 fc0 = v_f32_ld_tnsr_b(cc0, c_scale);
                    const float64 fc1 = v_f32_ld_tnsr_b(cc1, c_scale);
                    const float64 p1 = fq.v1 * (fc0 * sx);
                    const float64 p2 = fq.v2 * (fc1 * sx);
                    float64_pair_t yr;
                    if (inv) {
                        yr.v1 = v_f32_mac_b(p2, s_v, p1 * c_v);
                        yr.v2 = v_f32_mac_b(-p1, s_v, p2 * c_v);
                    } else {
                        yr.v1 = v_f32_mac_b(-p2, s_v, p1 * c_v);
                        yr.v2 = v_f32_mac_b(p1, s_v, p2 * c_v);
                    }
                    v_bf16_st_tnsr(qc3, q, v_convert_f32_to_bf16_all_b(yr));
                }
            } else {
                // Fast Hi+Lo path: two 4-load upfront streaming blocks (4x MLP, 0 spills!) + upfront L0 c_scale!
                int5 qc1 = {128, h, t, 0, 0};
                int5 ql0 = {0, h, T_real + t, 0, 0};
                int5 ql1 = {128, h, T_real + t, 0, 0};
                int5 cc2 = {128, h, 0, 0, 0};
                int5 cc3 = {192, h, 0, 0, 0};
                {
                    const bfloat128 bq0 = v_bf16_ld_tnsr_b(qc,  q, SW_L0CS);
                    const bfloat128 bl0 = v_bf16_ld_tnsr_b(ql0, q, SW_L0CS);
                    const bfloat128 bq1 = v_bf16_ld_tnsr_b(qc1, q, SW_L0CS);
                    const bfloat128 bl1 = v_bf16_ld_tnsr_b(ql1, q, SW_L0CS);
                    const float64 fc0 = v_f32_ld_tnsr_b(cc0, c_scale);
                    const float64 fc1 = v_f32_ld_tnsr_b(cc1, c_scale);
                    const float64 fc2 = v_f32_ld_tnsr_b(cc2, c_scale);
                    const float64 fc3 = v_f32_ld_tnsr_b(cc3, c_scale);
                    {
                        float64_pair_t fq = v_convert_bf16_to_f32_all_b(bq0);
                        const float64_pair_t ql = v_convert_bf16_to_f32_all_b(bl0);
                        fq.v1 = v_f32_mac_b(ql.v1, 0.0625f, fq.v1);
                        fq.v2 = v_f32_mac_b(ql.v2, 0.0625f, fq.v2);
                        float64_pair_t fo = {fq.v1 * (fc0 * sx), fq.v2 * (fc1 * sx)};
                        v_bf16_st_tnsr(qc, q, v_convert_f32_to_bf16_all_b(fo));
                    }
                    {
                        float64_pair_t fq = v_convert_bf16_to_f32_all_b(bq1);
                        const float64_pair_t ql = v_convert_bf16_to_f32_all_b(bl1);
                        fq.v1 = v_f32_mac_b(ql.v1, 0.0625f, fq.v1);
                        fq.v2 = v_f32_mac_b(ql.v2, 0.0625f, fq.v2);
                        float64_pair_t fo = {fq.v1 * (fc2 * sx), fq.v2 * (fc3 * sx)};
                        v_bf16_st_tnsr(qc1, q, v_convert_f32_to_bf16_all_b(fo));
                    }
                }
                int5 qc2 = {256, h, t, 0, 0};
                int5 qc3 = {384, h, t, 0, 0};
                int5 ql2 = {256, h, T_real + t, 0, 0};
                int5 ql3 = {384, h, T_real + t, 0, 0};
                {
                    cc0[0] = 256; cc1[0] = 320; cc2[0] = 384; cc3[0] = 448;
                    const bfloat128 bq2 = v_bf16_ld_tnsr_b(qc2, q, SW_L0CS);
                    const bfloat128 bl2 = v_bf16_ld_tnsr_b(ql2, q, SW_L0CS);
                    const bfloat128 bq3 = v_bf16_ld_tnsr_b(qc3, q, SW_L0CS);
                    const bfloat128 bl3 = v_bf16_ld_tnsr_b(ql3, q, SW_L0CS);
                    const float64 fc0 = v_f32_ld_tnsr_b(cc0, c_scale);
                    const float64 fc1 = v_f32_ld_tnsr_b(cc1, c_scale);
                    const float64 fc2 = v_f32_ld_tnsr_b(cc2, c_scale);
                    const float64 fc3 = v_f32_ld_tnsr_b(cc3, c_scale);
                    {
                        float64_pair_t fq = v_convert_bf16_to_f32_all_b(bq2);
                        const float64_pair_t ql = v_convert_bf16_to_f32_all_b(bl2);
                        fq.v1 = v_f32_mac_b(ql.v1, 0.0625f, fq.v1);
                        fq.v2 = v_f32_mac_b(ql.v2, 0.0625f, fq.v2);
                        float64_pair_t fo = {fq.v1 * (fc0 * sx), fq.v2 * (fc1 * sx)};
                        v_bf16_st_tnsr(qc2, q, v_convert_f32_to_bf16_all_b(fo));
                    }
                    {
                        float64_pair_t fq = v_convert_bf16_to_f32_all_b(bq3);
                        const float64_pair_t ql = v_convert_bf16_to_f32_all_b(bl3);
                        fq.v1 = v_f32_mac_b(ql.v1, 0.0625f, fq.v1);
                        fq.v2 = v_f32_mac_b(ql.v2, 0.0625f, fq.v2);
                        const float64 p1 = fq.v1 * (fc2 * sx);
                        const float64 p2 = fq.v2 * (fc3 * sx);
                        float64_pair_t yr;
                        if (inv) {
                            yr.v1 = v_f32_mac_b(p2, s_v, p1 * c_v);
                            yr.v2 = v_f32_mac_b(-p1, s_v, p2 * c_v);
                        } else {
                            yr.v1 = v_f32_mac_b(-p2, s_v, p1 * c_v);
                            yr.v2 = v_f32_mac_b(p1, s_v, p2 * c_v);
                        }
                        v_bf16_st_tnsr(qc3, q, v_convert_f32_to_bf16_all_b(yr));
                    }
                }
            }
        }
        if (++h == H) { h = 0; ++t; }
    }
}
