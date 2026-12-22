// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Batched / R-Split / Fused-Multi-Step GDP F32 Recurrence (table-free, literal 0/0 VLM spill).
// 4-row M5_SUM64_X4 batched butterfly reductions + precomputed shuffle masks + single Q/K load per 4 rows.
// Uses unified layer-outermost banked SSM pool with separate ssm_in / ssm_out handles (Pitfall #24A safe).
// Supports:
//   - k_steps == 1: batched decode B in [1..8], 24-TPC R-split over v_dim=64 (rows in {16,32,64}).
//   - k_steps == 4: MTP verify B in [1..5] slots x 4 sequential tokens; loads SSM row ONCE from HBM,
//                   writes all 4 rollback banks to ssm_out (O(1) ring rollback preserved!).
// Tensors (dim 0 fastest):
//   ssm_in   f32  [128, 64, H_loc, num_sb]
//   qkv      bf16 [H_loc*704, B*k_steps]
//   db       bf16 [128, B*k_steps]         (padded stride=128; decay: 0..H_loc-1, beta: H_loc..4*H_loc-1)
//   a_log    f32  [H_loc]
//   dt_bias  f32  [H_loc]
//   in_sb    i32  [B*k_steps]
//   out_sb   i32  [B*k_steps]
//   ssm_out  f32  [128, 64, H_loc, num_sb]
//   y_out    f32  [64, H_loc, B*k_steps]
// Scalars: k_steps (1, 2, or 4), r_splits (1, 2, or 4).
// Index space: [B * H_loc * r_splits] (1D, split_dim=0, tpcs=min(grid, 24)).
#include "m5_math_gaudi2.h"

__local__ float g_dec[4];
__local__ float g_b[12];
__local__ int   g_ob[4];
__local__ float g_ns[16];  // 4 steps x 4 vectors (k0, k1, k2, q)

static inline float m5_s_rsqrt(float x) {
    float y = as_float(0x5f3759df - (as_int(x) >> 1));
    const float hx = 0.5f * x;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y;
}

static inline float m5_scalar_l2_scale_128(int5 coord, tensor qkv, float extra_scale) {
    __global__ bf16* p = (__global__ bf16*)gen_addr(coord, qkv);
    float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float x0 = (float)s_bf16_ld_g_inc(&p);
        const float x1 = (float)s_bf16_ld_g_inc(&p);
        const float x2 = (float)s_bf16_ld_g_inc(&p);
        const float x3 = (float)s_bf16_ld_g_inc(&p);
        sq0 += x0 * x0;
        sq1 += x1 * x1;
        sq2 += x2 * x2;
        sq3 += x3 * x3;
    }
    const float sq = (sq0 + sq1) + (sq2 + sq3);
    return m5_s_rsqrt(sq + 1.0e-6f) * extra_scale;
}

static inline float64_pair_t m5_vec_l2_norm_128(int5 coord, tensor qkv, float extra_scale) {
    float64_pair_t v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(coord, qkv, SW_L0CS));
    const float64 sq = m5_r_sum64(v_f32_mac_b(v.v2, v.v2, v.v1 * v.v1));
    const float64 sc = m5_rsqrt64(sq + 1.0e-6f) * extra_scale;
    v.v1 = v.v1 * sc;
    v.v2 = v.v2 * sc;
    return v;
}

void main(tensor ssm_in, tensor qkv, tensor db, tensor a_log, tensor dt_bias,
          tensor in_sb, tensor out_sb, tensor ssm_out, tensor y_out,
          int k_steps, int r_splits)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const float q_scale = 0.08838834764831845f;
    const int H_loc = get_dim_size(a_log, 0);
    const int q_dim = H_loc << 7;
    const int v_off = q_dim + H_loc * 384;
    const int rows = 64 / r_splits;

    const uint64 lu  = read_lane_id_4b_b();
    const uint64 l8  = lu & 7u;
    const uint64 g1b = (lu & 8u) << 2;
    const uint64 c4u = ((l8 ^ 4u) | g1b | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | g1b | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | g1b | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    for (int gid = start[0]; gid < end[0]; ++gid) {
        const int rc = gid % r_splits;
        const int tmp = gid / r_splits;
        const int h = tmp % H_loc;
        const int b = tmp / H_loc;
        const int r0 = rc * rows;

        int5 pc = {h, 0, 0, 0, 0};
        const float neg_a = -m5_s_exp(s_f32_ld_g((__global__ float*)gen_addr(pc, a_log)));
        const float dtb = s_f32_ld_g((__global__ float*)gen_addr(pc, dt_bias));

        if (k_steps == 1) {
            const int t = b;
            int5 sbc = {t, 0, 0, 0, 0};
            const int in_b = s_i32_ld_g((__global__ int*)gen_addr(sbc, in_sb));
            const int out_b = s_i32_ld_g((__global__ int*)gen_addr(sbc, out_sb));

            int5 dc = {h, t, 0, 0, 0};
            const float d_raw = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(dc, db));
            const float dec = m5_s_exp(neg_a * m5_s_softplus(d_raw + dtb));
            dc[0] = H_loc + h * 3 + 0; const float b0 = m5_s_sigmoid((float)s_bf16_ld_g((__global__ bf16*)gen_addr(dc, db)));
            dc[0] = H_loc + h * 3 + 1; const float b1 = m5_s_sigmoid((float)s_bf16_ld_g((__global__ bf16*)gen_addr(dc, db)));
            dc[0] = H_loc + h * 3 + 2; const float b2 = m5_s_sigmoid((float)s_bf16_ld_g((__global__ bf16*)gen_addr(dc, db)));

            int5 qc  = {h * 128,               t, 0, 0, 0};
            int5 k0c = {q_dim + h * 384,       t, 0, 0, 0};
            int5 k1c = {q_dim + h * 384 + 128, t, 0, 0, 0};
            int5 k2c = {q_dim + h * 384 + 256, t, 0, 0, 0};
            const float64_pair_t qn  = m5_vec_l2_norm_128(qc,  qkv, q_scale);
            const float64_pair_t k0n = m5_vec_l2_norm_128(k0c, qkv, 1.0f);
            const float64_pair_t k1n = m5_vec_l2_norm_128(k1c, qkv, 1.0f);
            const float64_pair_t k2n = m5_vec_l2_norm_128(k2c, qkv, 1.0f);

            int5 vc0 = {v_off + h * 192 + r0,       t, 0, 0, 0};
            int5 vc1 = {v_off + h * 192 + 64 + r0,  t, 0, 0, 0};
            int5 vc2 = {v_off + h * 192 + 128 + r0, t, 0, 0, 0};
            __global__ bf16* vp0 = (__global__ bf16*)gen_addr(vc0, qkv);
            __global__ bf16* vp1 = (__global__ bf16*)gen_addr(vc1, qkv);
            __global__ bf16* vp2 = (__global__ bf16*)gen_addr(vc2, qkv);

            #pragma loop_unroll(1)
            for (int ri = 0; ri < rows; ri += 4) {
                const int rb = r0 + ri;
                int5 si = {0, rb, h, in_b, 0};
                float64 sl0 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS) * dec; si[0] = 64;
                float64 sh0 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS) * dec; si[0] = 0; si[1] = rb + 1;
                float64 sl1 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS) * dec; si[0] = 64;
                float64 sh1 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS) * dec; si[0] = 0; si[1] = rb + 2;
                float64 sl2 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS) * dec; si[0] = 64;
                float64 sh2 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS) * dec; si[0] = 0; si[1] = rb + 3;
                float64 sl3 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS) * dec; si[0] = 64;
                float64 sh3 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS) * dec;

                #define M5_R1_UPD(KN, VP, BETA) do { \
                    const float _v0 = (float)s_bf16_ld_g_inc(&(VP)); \
                    const float _v1 = (float)s_bf16_ld_g_inc(&(VP)); \
                    const float _v2 = (float)s_bf16_ld_g_inc(&(VP)); \
                    const float _v3 = (float)s_bf16_ld_g_inc(&(VP)); \
                    float64 _p0 = v_f32_mac_b(sh0, (KN).v2, sl0 * (KN).v1); \
                    float64 _p1 = v_f32_mac_b(sh1, (KN).v2, sl1 * (KN).v1); \
                    float64 _p2 = v_f32_mac_b(sh2, (KN).v2, sl2 * (KN).v1); \
                    float64 _p3 = v_f32_mac_b(sh3, (KN).v2, sl3 * (KN).v1); \
                    M5_SUM64_X4(_p0, _p1, _p2, _p3, c4, c2, c1); \
                    const float64 _d0 = (_v0 - _p0) * (BETA); \
                    const float64 _d1 = (_v1 - _p1) * (BETA); \
                    const float64 _d2 = (_v2 - _p2) * (BETA); \
                    const float64 _d3 = (_v3 - _p3) * (BETA); \
                    sl0 = v_f32_mac_b((KN).v1, _d0, sl0); sh0 = v_f32_mac_b((KN).v2, _d0, sh0); \
                    sl1 = v_f32_mac_b((KN).v1, _d1, sl1); sh1 = v_f32_mac_b((KN).v2, _d1, sh1); \
                    sl2 = v_f32_mac_b((KN).v1, _d2, sl2); sh2 = v_f32_mac_b((KN).v2, _d2, sh2); \
                    sl3 = v_f32_mac_b((KN).v1, _d3, sl3); sh3 = v_f32_mac_b((KN).v2, _d3, sh3); \
                } while (0)

                M5_R1_UPD(k0n, vp0, b0);
                M5_R1_UPD(k1n, vp1, b1);
                M5_R1_UPD(k2n, vp2, b2);
                #undef M5_R1_UPD

                {
                    float64 y0 = v_f32_mac_b(sh0, qn.v2, sl0 * qn.v1);
                    float64 y1 = v_f32_mac_b(sh1, qn.v2, sl1 * qn.v1);
                    float64 y2 = v_f32_mac_b(sh2, qn.v2, sl2 * qn.v1);
                    float64 y3 = v_f32_mac_b(sh3, qn.v2, sl3 * qn.v1);
                    M5_SUM64_X4(y0, y1, y2, y3, c4, c2, c1);
                    int5 yc = {rb, h, t, 0, 0};
                    v_f32_st_tnsr_partial(yc, y_out, y0, 0, 0); yc[0] = rb + 1;
                    v_f32_st_tnsr_partial(yc, y_out, y1, 0, 0); yc[0] = rb + 2;
                    v_f32_st_tnsr_partial(yc, y_out, y2, 0, 0); yc[0] = rb + 3;
                    v_f32_st_tnsr_partial(yc, y_out, y3, 0, 0);
                }

                int5 so = {0, rb, h, out_b, 0};
                v_f32_st_tnsr(so, ssm_out, sl0); so[0] = 64;
                v_f32_st_tnsr(so, ssm_out, sh0); so[0] = 0; so[1] = rb + 1;
                v_f32_st_tnsr(so, ssm_out, sl1); so[0] = 64;
                v_f32_st_tnsr(so, ssm_out, sh1); so[0] = 0; so[1] = rb + 2;
                v_f32_st_tnsr(so, ssm_out, sl2); so[0] = 64;
                v_f32_st_tnsr(so, ssm_out, sh2); so[0] = 0; so[1] = rb + 3;
                v_f32_st_tnsr(so, ssm_out, sl3); so[0] = 64;
                v_f32_st_tnsr(so, ssm_out, sh3);
            }
        } else {
            // k_steps == 4 (MTP verify): load 4 SSM rows ONCE from HBM, keep hot in regs across 4 tokens!
            const int t0 = b * k_steps;
            int5 sbc0 = {t0, 0, 0, 0, 0};
            const int in_b0 = s_i32_ld_g((__global__ int*)gen_addr(sbc0, in_sb));
            for (int s = 0; s < k_steps; ++s) {
                const int t = t0 + s;
                int5 sbc = {t, 0, 0, 0, 0};
                g_ob[s] = s_i32_ld_g((__global__ int*)gen_addr(sbc, out_sb));
                int5 dc = {h, t, 0, 0, 0};
                const float d_raw = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(dc, db));
                g_dec[s] = m5_s_exp(neg_a * m5_s_softplus(d_raw + dtb));
                dc[0] = H_loc + h * 3 + 0; g_b[s * 3 + 0] = m5_s_sigmoid((float)s_bf16_ld_g((__global__ bf16*)gen_addr(dc, db)));
                dc[0] = H_loc + h * 3 + 1; g_b[s * 3 + 1] = m5_s_sigmoid((float)s_bf16_ld_g((__global__ bf16*)gen_addr(dc, db)));
                dc[0] = H_loc + h * 3 + 2; g_b[s * 3 + 2] = m5_s_sigmoid((float)s_bf16_ld_g((__global__ bf16*)gen_addr(dc, db)));
                for (int j = 0; j < 3; ++j) {
                    int5 kc = {q_dim + h * 384 + (j << 7), t, 0, 0, 0};
                    g_ns[s * 4 + j] = m5_scalar_l2_scale_128(kc, qkv, 1.0f);
                }
                int5 qc = {h * 128, t, 0, 0, 0};
                g_ns[s * 4 + 3] = m5_scalar_l2_scale_128(qc, qkv, q_scale);
            }

            #pragma loop_unroll(1)
            for (int ri = 0; ri < rows; ri += 4) {
                const int rb = r0 + ri;
                int5 si = {0, rb, h, in_b0, 0};
                float64 sl0 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS); si[0] = 64;
                float64 sh0 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS); si[0] = 0; si[1] = rb + 1;
                float64 sl1 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS); si[0] = 64;
                float64 sh1 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS); si[0] = 0; si[1] = rb + 2;
                float64 sl2 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS); si[0] = 64;
                float64 sh2 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS); si[0] = 0; si[1] = rb + 3;
                float64 sl3 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS); si[0] = 64;
                float64 sh3 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS);

                #pragma loop_unroll(1)
                for (int s = 0; s < k_steps; ++s) {
                    const int t = t0 + s;
                    const float dec = g_dec[s];
                    sl0 *= dec; sh0 *= dec;
                    sl1 *= dec; sh1 *= dec;
                    sl2 *= dec; sh2 *= dec;
                    sl3 *= dec; sh3 *= dec;

                    #pragma loop_unroll(1)
                    for (int j = 0; j < 3; ++j) {
                        int5 kc = {q_dim + h * 384 + (j << 7), t, 0, 0, 0};
                        int5 vc = {v_off + h * 192 + (j << 6) + rb, t, 0, 0, 0};
                        __global__ bf16* vp = (__global__ bf16*)gen_addr(vc, qkv);
                        const float ksc = g_ns[s * 4 + j];
                        const float bsc = g_b[s * 3 + j] * ksc;
                        const float64_pair_t kv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(kc, qkv, SW_L0CS));
                        const float v0 = (float)s_bf16_ld_g_inc(&vp);
                        const float v1 = (float)s_bf16_ld_g_inc(&vp);
                        const float v2 = (float)s_bf16_ld_g_inc(&vp);
                        const float v3 = (float)s_bf16_ld_g_inc(&vp);
                        float64 p0 = v_f32_mac_b(sh0, kv.v2, sl0 * kv.v1);
                        float64 p1 = v_f32_mac_b(sh1, kv.v2, sl1 * kv.v1);
                        float64 p2 = v_f32_mac_b(sh2, kv.v2, sl2 * kv.v1);
                        float64 p3 = v_f32_mac_b(sh3, kv.v2, sl3 * kv.v1);
                        M5_SUM64_X4(p0, p1, p2, p3, c4, c2, c1);
                        const float64 d0 = (v0 - p0 * ksc) * bsc;
                        const float64 d1 = (v1 - p1 * ksc) * bsc;
                        const float64 d2 = (v2 - p2 * ksc) * bsc;
                        const float64 d3 = (v3 - p3 * ksc) * bsc;
                        sl0 = v_f32_mac_b(kv.v1, d0, sl0); sh0 = v_f32_mac_b(kv.v2, d0, sh0);
                        sl1 = v_f32_mac_b(kv.v1, d1, sl1); sh1 = v_f32_mac_b(kv.v2, d1, sh1);
                        sl2 = v_f32_mac_b(kv.v1, d2, sl2); sh2 = v_f32_mac_b(kv.v2, d2, sh2);
                        sl3 = v_f32_mac_b(kv.v1, d3, sl3); sh3 = v_f32_mac_b(kv.v2, d3, sh3);
                    }
                    {
                        int5 qc = {h * 128, t, 0, 0, 0};
                        const float qsc = g_ns[s * 4 + 3];
                        const float64_pair_t qv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(qc, qkv, SW_L0CS));
                        float64 y0 = v_f32_mac_b(sh0, qv.v2, sl0 * qv.v1);
                        float64 y1 = v_f32_mac_b(sh1, qv.v2, sl1 * qv.v1);
                        float64 y2 = v_f32_mac_b(sh2, qv.v2, sl2 * qv.v1);
                        float64 y3 = v_f32_mac_b(sh3, qv.v2, sl3 * qv.v1);
                        M5_SUM64_X4(y0, y1, y2, y3, c4, c2, c1);
                        int5 yc = {rb, h, t, 0, 0};
                        v_f32_st_tnsr_partial(yc, y_out, y0 * qsc, 0, 0); yc[0] = rb + 1;
                        v_f32_st_tnsr_partial(yc, y_out, y1 * qsc, 0, 0); yc[0] = rb + 2;
                        v_f32_st_tnsr_partial(yc, y_out, y2 * qsc, 0, 0); yc[0] = rb + 3;
                        v_f32_st_tnsr_partial(yc, y_out, y3 * qsc, 0, 0);
                    }

                    const int ob = g_ob[s];
                    int5 so = {0, rb, h, ob, 0};
                    v_f32_st_tnsr(so, ssm_out, sl0); so[0] = 64;
                    v_f32_st_tnsr(so, ssm_out, sh0); so[0] = 0; so[1] = rb + 1;
                    v_f32_st_tnsr(so, ssm_out, sl1); so[0] = 64;
                    v_f32_st_tnsr(so, ssm_out, sh1); so[0] = 0; so[1] = rb + 2;
                    v_f32_st_tnsr(so, ssm_out, sl2); so[0] = 64;
                    v_f32_st_tnsr(so, ssm_out, sh2); so[0] = 0; so[1] = rb + 3;
                    v_f32_st_tnsr(so, ssm_out, sl3); so[0] = 64;
                    v_f32_st_tnsr(so, ssm_out, sh3);
                }
            }
        }
    }
}
