// DSV4.1f Ultra-Fast 24-TPC F32 Reduce + 256-Col De-Interleave for Direct MME Routed MoE Down Output!
// Index space is [TG] (one token per work item): loads idx_local & tok_em ONCE per token (20x fewer scalar loads!),
// with zero-load fast path for 0 active local experts and single-load fast path for 1 active local expert!
//
// Tensors (TPC dim 0 fastest):
//   y_w2       bf16 [H, M_cap, E_loc]   (H = 5120, 256-col interleaved)
//   idx_local  i32  [J, TG]
//   tok_em     i32  [64, J, TG]         (lane 0 = (e << 8) | m)
//   y_out      bf16 [H, TG]             (natural order [0..H-1])
// Index space: [TG] (32 or 64 tokens across 24 TPCs!).
#include "g2m_math_gaudi2.h"

static inline bfloat128 pack_bf16_even64(bfloat128 sp) {
    bfloat128 pk = v_bf16_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);
    pk = v_bf16_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_bf16_mov_dual_group_pack_b(pk, SW_PACK21, (bfloat128)0);
}

static inline bfloat128 pack_bf16_pair_even(bfloat128 x0, bfloat128 x1) {
    bfloat128 p0 = pack_bf16_even64(x0);
    const bfloat128 p1 = pack_bf16_even64(x1);
    p0 = v_bf16_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p0 = v_bf16_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    return p0;
}

static inline bfloat128 bf16_shift_odd_to_even(bfloat128 x) {
    const uint64 u = (*((uint64*)&x)) >> 16;
    return *((bfloat128*)&u);
}

void main(tensor y_w2, tensor idx_local, tensor tok_em, tensor y_out, int g_shift)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(y_out, 0) >> 8;  // 20
    const int JJ = get_dim_size(idx_local, 0);   // 6
    const int f32_out = (g_shift >> 10) & 1;
    const int gs_raw = g_shift & 0xff;
    const int g_sh = (gs_raw > 0) ? gs_raw : 0;
    const int n_gsl = 1 << g_sh;
    const int g_mask = n_gsl - 1;
    const int g_blk = (NG + n_gsl - 1) >> g_sh;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp >> g_sh;
        const int sl = pp & g_mask;
        const int g_beg = sl * g_blk;
        const int g_end_raw = g_beg + g_blk;
        const int g_end = (g_end_raw < NG) ? g_end_raw : NG;
        if (g_beg >= g_end) continue;

        int e_act[6];
        int m_act[6];
        int n_act = 0;

        for (int j = 0; j < JJ; ++j) {
            int5 ic = {j, t, 0, 0, 0};
            if (s_i32_ld_g((__global__ int*)gen_addr(ic, idx_local)) < 0) continue;
            int5 tmc = {0, j, t, 0, 0};
            const int em = s_i32_ld_g((__global__ int*)gen_addr(tmc, tok_em));
            if (em < 0) continue;
            e_act[n_act] = em >> 8;
            m_act[n_act] = em & 0xff;
            ++n_act;
        }

        if (n_act == 0) {
            int5 oc = {0, t, 0, 0, 0};
            if (f32_out) {
                const float64 zf = (float64)0.0f;
                for (int g = g_beg; g < g_end; ++g) {
                    const int n0 = g << 8;
                    oc[0] = n0;       v_f32_st_tnsr(oc, y_out, zf);
                    oc[0] = n0 + 64;  v_f32_st_tnsr(oc, y_out, zf);
                    oc[0] = n0 + 128; v_f32_st_tnsr(oc, y_out, zf);
                    oc[0] = n0 + 192; v_f32_st_tnsr(oc, y_out, zf);
                }
            } else {
                const bfloat128 z = (bfloat128)0;
                for (int g = g_beg; g < g_end; ++g) {
                    const int n0 = g << 8;
                    oc[0] = n0;       v_bf16_st_tnsr(oc, y_out, z);
                    oc[0] = n0 + 128; v_bf16_st_tnsr(oc, y_out, z);
                }
            }
        } else if (n_act == 1) {
            int5 yc = {g_beg << 8, m_act[0], e_act[0], 0, 0};
            int5 oc = {0, t, 0, 0, 0};
            bfloat128 xa = v_bf16_ld_tnsr_b(yc, y_w2, SW_L0CS);
            yc[0] = (g_beg << 8) + 128;
            bfloat128 xb = v_bf16_ld_tnsr_b(yc, y_w2, SW_L0CS);
#pragma loop_unroll(1)
            for (int g = g_beg; g < g_end; ++g) {
                bfloat128 nxa = xa, nxb = xb;
                if (g + 1 < g_end) {
                    const int n1 = (g + 1) << 8;
                    yc[0] = n1;       nxa = v_bf16_ld_tnsr_b(yc, y_w2, SW_L0CS);
                    yc[0] = n1 + 128; nxb = v_bf16_ld_tnsr_b(yc, y_w2, SW_L0CS);
                }
                const int n0 = g << 8;
                if (f32_out) {
                    const float64_pair_t f0a = v_convert_bf16_to_f32_all_b(xa);
                    const float64_pair_t f0b = v_convert_bf16_to_f32_all_b(xb);
                    const float64_pair_t out0 = g2m_nat_to_eo(f0a.v1, f0b.v1);
                    const float64_pair_t out1 = g2m_nat_to_eo(f0a.v2, f0b.v2);
                    oc[0] = n0;       v_f32_st_tnsr(oc, y_out, out0.v1);
                    oc[0] = n0 + 64;  v_f32_st_tnsr(oc, y_out, out0.v2);
                    oc[0] = n0 + 128; v_f32_st_tnsr(oc, y_out, out1.v1);
                    oc[0] = n0 + 192; v_f32_st_tnsr(oc, y_out, out1.v2);
                } else {
                    oc[0] = n0;       v_bf16_st_tnsr(oc, y_out, pack_bf16_pair_even(xa, xb));
                    oc[0] = n0 + 128; v_bf16_st_tnsr(oc, y_out, pack_bf16_pair_even(bf16_shift_odd_to_even(xa), bf16_shift_odd_to_even(xb)));
                }
                xa = nxa;
                xb = nxb;
            }
        } else if (n_act == 2) {
            int5 yc0 = {g_beg << 8, m_act[0], e_act[0], 0, 0};
            int5 yc1 = {g_beg << 8, m_act[1], e_act[1], 0, 0};
            int5 oc = {0, t, 0, 0, 0};
            bfloat128 x0a = v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS);
            yc0[0] = (g_beg << 8) + 128;
            bfloat128 x0b = v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS);
            bfloat128 x1a = v_bf16_ld_tnsr_b(yc1, y_w2, SW_L0CS);
            yc1[0] = (g_beg << 8) + 128;
            bfloat128 x1b = v_bf16_ld_tnsr_b(yc1, y_w2, SW_L0CS);
#pragma loop_unroll(1)
            for (int g = g_beg; g < g_end; ++g) {
                bfloat128 nx0a = x0a, nx0b = x0b, nx1a = x1a, nx1b = x1b;
                if (g + 1 < g_end) {
                    const int n1 = (g + 1) << 8;
                    yc0[0] = n1;       nx0a = v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS);
                    yc0[0] = n1 + 128; nx0b = v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS);
                    yc1[0] = n1;       nx1a = v_bf16_ld_tnsr_b(yc1, y_w2, SW_L0CS);
                    yc1[0] = n1 + 128; nx1b = v_bf16_ld_tnsr_b(yc1, y_w2, SW_L0CS);
                }
                const float64_pair_t f0a = v_convert_bf16_to_f32_all_b(x0a);
                const float64_pair_t f0b = v_convert_bf16_to_f32_all_b(x0b);
                const float64_pair_t f1a = v_convert_bf16_to_f32_all_b(x1a);
                const float64_pair_t f1b = v_convert_bf16_to_f32_all_b(x1b);
                const int n0 = g << 8;
                if (f32_out) {
                    const float64_pair_t out0 = g2m_nat_to_eo(f0a.v1 + f1a.v1, f0b.v1 + f1b.v1);
                    const float64_pair_t out1 = g2m_nat_to_eo(f0a.v2 + f1a.v2, f0b.v2 + f1b.v2);
                    oc[0] = n0;       v_f32_st_tnsr(oc, y_out, out0.v1);
                    oc[0] = n0 + 64;  v_f32_st_tnsr(oc, y_out, out0.v2);
                    oc[0] = n0 + 128; v_f32_st_tnsr(oc, y_out, out1.v1);
                    oc[0] = n0 + 192; v_f32_st_tnsr(oc, y_out, out1.v2);
                } else {
                    oc[0] = n0;       v_bf16_st_tnsr(oc, y_out, g2m_f32_pair_to_bf16_fast(f0a.v1 + f1a.v1, f0b.v1 + f1b.v1));
                    oc[0] = n0 + 128; v_bf16_st_tnsr(oc, y_out, g2m_f32_pair_to_bf16_fast(f0a.v2 + f1a.v2, f0b.v2 + f1b.v2));
                }
                x0a = nx0a; x0b = nx0b;
                x1a = nx1a; x1b = nx1b;
            }
        } else {
            int5 oc = {0, t, 0, 0, 0};
            int5 yc0 = {g_beg << 8, m_act[0], e_act[0], 0, 0};
            bfloat128 p0a = v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS);
            yc0[0] = (g_beg << 8) + 128;
            bfloat128 p0b = v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS);
#pragma loop_unroll(1)
            for (int g = g_beg; g < g_end; ++g) {
                const int n0 = g << 8;
                const float64_pair_t f0a = v_convert_bf16_to_f32_all_b(p0a);
                const float64_pair_t f0b = v_convert_bf16_to_f32_all_b(p0b);
                float64 sa0 = f0a.v1, sb0 = f0a.v2, sa1 = f0b.v1, sb1 = f0b.v2;

                for (int a = 1; a < n_act; ++a) {
                    int5 yc = {n0, m_act[a], e_act[a], 0, 0};
                    const float64_pair_t fa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y_w2, SW_L0CS));
                    yc[0] = n0 + 128;
                    const float64_pair_t fb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y_w2, SW_L0CS));
                    sa0 += fa.v1; sb0 += fa.v2;
                    sa1 += fb.v1; sb1 += fb.v2;
                }
                if (g + 1 < g_end) {
                    const int n1 = (g + 1) << 8;
                    yc0[0] = n1;       p0a = v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS);
                    yc0[0] = n1 + 128; p0b = v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS);
                }
                if (f32_out) {
                    const float64_pair_t out0 = g2m_nat_to_eo(sa0, sa1);
                    const float64_pair_t out1 = g2m_nat_to_eo(sb0, sb1);
                    oc[0] = n0;       v_f32_st_tnsr(oc, y_out, out0.v1);
                    oc[0] = n0 + 64;  v_f32_st_tnsr(oc, y_out, out0.v2);
                    oc[0] = n0 + 128; v_f32_st_tnsr(oc, y_out, out1.v1);
                    oc[0] = n0 + 192; v_f32_st_tnsr(oc, y_out, out1.v2);
                } else {
                    oc[0] = n0;       v_bf16_st_tnsr(oc, y_out, g2m_f32_pair_to_bf16_fast(sa0, sa1));
                    oc[0] = n0 + 128; v_bf16_st_tnsr(oc, y_out, g2m_f32_pair_to_bf16_fast(sb0, sb1));
                }
            }
        }
    }
}
