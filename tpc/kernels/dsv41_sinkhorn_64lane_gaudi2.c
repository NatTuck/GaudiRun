// Direct-engine-safe 64-lane zero-shuffle Sinkhorn-Knopp kernel (inspired by gaudi-cookbook dsv41_sinkhorn.c).
// Processes 64 independent 4x4 matrices in parallel per vector pass at 100% VPU utilization (0 LOOKUP, 0 CALC_FP_SPECIAL).
//
// Tensors (TPC dim 0 fastest):
//   cin  f32 [N, 16]  (matrix entry i*4 + j at dim1, N matrices along dim0; already softmaxed + hc_eps)
//   cout f32 [N, 16]
// Index space dim 0: 64-matrix chunks (ceil(N / 64)).
// Params: iters (20), eps (1e-6f).
#include "g2m_math_gaudi2.h"

__local__ float64 m_loc[16];

void main(tensor cin, tensor cout, int iters, float eps)
{
    const int5 s = get_index_space_offset();
    const int5 e = s + get_index_space_size();
    const int n16 = get_dim_size(cin, 1);   // 16 (runtime bound prevents unrolling spills!)
    const int n4 = n16 >> 2;                // 4
    int5 c = {0, 0, 0, 0, 0};

    for (int d = s[0]; d < e[0]; ++d) {
        c[0] = d << 6;
#pragma loop_unroll(1)
        for (int k = 0; k < n16; ++k) {
            c[1] = k;
            m_loc[k] = v_f32_ld_tnsr_b(c, cin);
        }

#pragma loop_unroll(1)
        for (int j = 0; j < n4; ++j) {
            const float64 a0 = m_loc[j], a1 = m_loc[4 + j], a2 = m_loc[8 + j], a3 = m_loc[12 + j];
            const float64 inv = g2m_recip(((a0 + a1) + (a2 + a3)) + eps);
            m_loc[j] = a0 * inv;
            m_loc[4 + j] = a1 * inv;
            m_loc[8 + j] = a2 * inv;
            m_loc[12 + j] = a3 * inv;
        }

#pragma loop_unroll(1)
        for (int it = 1; it < iters; ++it) {
#pragma loop_unroll(1)
            for (int i = 0; i < n4; ++i) {
                const int b = i << 2;
                const float64 a0 = m_loc[b], a1 = m_loc[b + 1], a2 = m_loc[b + 2], a3 = m_loc[b + 3];
                const float64 inv = g2m_recip(((a0 + a1) + (a2 + a3)) + eps);
                m_loc[b] = a0 * inv;
                m_loc[b + 1] = a1 * inv;
                m_loc[b + 2] = a2 * inv;
                m_loc[b + 3] = a3 * inv;
            }
#pragma loop_unroll(1)
            for (int j = 0; j < n4; ++j) {
                const float64 a0 = m_loc[j], a1 = m_loc[4 + j], a2 = m_loc[8 + j], a3 = m_loc[12 + j];
                const float64 inv = g2m_recip(((a0 + a1) + (a2 + a3)) + eps);
                m_loc[j] = a0 * inv;
                m_loc[4 + j] = a1 * inv;
                m_loc[8 + j] = a2 * inv;
                m_loc[12 + j] = a3 * inv;
            }
        }

#pragma loop_unroll(1)
        for (int k = 0; k < n16; ++k) {
            c[1] = k;
            v_f32_st_tnsr(c, cout, m_loc[k]);
        }
    }
}
