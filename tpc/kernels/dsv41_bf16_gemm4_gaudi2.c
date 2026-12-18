// DSV4.1f Batched BM=4 row-major BF16->F32 GEMM (4x weight reuse for gate.w [384,5120] at T_glob=8..64!).
// Tensors (TPC dim 0 fastest):
//   x    bf16 [K, T]     (K multiple of 128)
//   w    bf16 [K, N]     (raw checkpoint row-major [N, K])
//   y    f32  [N, T]
// Index space: [N * ((T + 3) / 4)]. Params: scale (1.0f).
#include "g2m_math_gaudi2.h"

void main(tensor x, tensor w, tensor y, float scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int K = get_dim_size(w, 0);
    const int N = get_dim_size(w, 1);
    const int T = get_dim_size(x, 1);
    const int NT = K >> 7;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int tb = pp / N;
        const int n = pp - tb * N;
        const int t0 = tb << 2;
        const int m_cnt = (T - t0 >= 4) ? 4 : (T - t0);
        if (m_cnt <= 0) continue;
        const int t1 = (m_cnt >= 2) ? (t0 + 1) : t0;
        const int t2 = (m_cnt >= 3) ? (t0 + 2) : t0;
        const int t3 = (m_cnt >= 4) ? (t0 + 3) : t0;

        float128 acc0 = {0}, acc1 = {0}, acc2 = {0}, acc3 = {0};
        for (int tile = 0; tile < NT; ++tile) {
            const int d0 = tile << 7;
            int5 wc = {d0, n, 0, 0, 0};
            const bfloat128 wv = v_bf16_ld_tnsr_b(wc, w, SW_L0CS);
            int5 c0 = {d0, t0, 0, 0, 0}, c1 = {d0, t1, 0, 0, 0};
            int5 c2 = {d0, t2, 0, 0, 0}, c3 = {d0, t3, 0, 0, 0};
            acc0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(c0, x), wv, acc0, 0);
            acc1 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(c1, x), wv, acc1, 0);
            acc2 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(c2, x), wv, acc2, 0);
            acc3 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(c3, x), wv, acc3, 0);
        }
        int5 oc = {n, t0, 0, 0, 0};
        v_f32_st_tnsr_partial(oc, y, g2m_sum64(acc0.v1 + acc0.v2) * scale, 0, 0);
        if (m_cnt >= 2) { oc[1] = t1; v_f32_st_tnsr_partial(oc, y, g2m_sum64(acc1.v1 + acc1.v2) * scale, 0, 0); }
        if (m_cnt >= 3) { oc[1] = t2; v_f32_st_tnsr_partial(oc, y, g2m_sum64(acc2.v1 + acc2.v2) * scale, 0, 0); }
        if (m_cnt >= 4) { oc[1] = t3; v_f32_st_tnsr_partial(oc, y, g2m_sum64(acc3.v1 + acc3.v2) * scale, 0, 0); }
    }
}
