// DSV4.1f row-major BF16 GEMV (handles gate.w [384,5120], comp.wkv/wgate [512,5120], idx.wk [128,512], idx.wproj [32,5120]).
// Compiles to F32 output (default) or BF16 output (#define OUT_BF16).
//
// Tensors (TPC dim 0 fastest):
//   x    bf16 [K, T]     (K must be multiple of 128)
//   w    bf16 [K, N]     (raw checkpoint row-major [N, K])
//   y    f32 or bf16 [N, T]
// Index space: [N * T]. Params: scale (1.0f normally, or (128^-0.5 * 32^-0.5) for idx.wproj!).
#include "g2m_math_gaudi2.h"

void main(tensor x, tensor w, tensor y, float scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int K = get_dim_size(w, 0);
    const int N = get_dim_size(w, 1);
    const int NT = K >> 7;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp / N;
        const int n = pp - t * N;

        float128 acc0 = {0}, acc1 = {0};
        int tile = 0;
        for (; tile + 1 < NT; tile += 2) {
            int5 xc0 = {tile << 7, t, 0, 0, 0};
            int5 wc0 = {tile << 7, n, 0, 0, 0};
            int5 xc1 = {(tile + 1) << 7, t, 0, 0, 0};
            int5 wc1 = {(tile + 1) << 7, n, 0, 0, 0};
            const bfloat128 x0 = v_bf16_ld_tnsr_b(xc0, x);
            const bfloat128 w0 = v_bf16_ld_tnsr_b(wc0, w, SW_L0CS);
            const bfloat128 x1 = v_bf16_ld_tnsr_b(xc1, x);
            const bfloat128 w1 = v_bf16_ld_tnsr_b(wc1, w, SW_L0CS);
            acc0 = v_bf16_mac_acc32_b(x0, w0, acc0, 0);
            acc1 = v_bf16_mac_acc32_b(x1, w1, acc1, 0);
        }
        if (tile < NT) {
            int5 xc0 = {tile << 7, t, 0, 0, 0};
            int5 wc0 = {tile << 7, n, 0, 0, 0};
            acc0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(xc0, x), v_bf16_ld_tnsr_b(wc0, w, SW_L0CS), acc0, 0);
        }
        const float64 tot = g2m_sum64((acc0.v1 + acc1.v1) + (acc0.v2 + acc1.v2)) * scale;
        int5 oc = {n, t, 0, 0, 0};
#ifdef OUT_BF16
        float64_pair_t p;
        p.v1 = tot; p.v2 = tot;
        v_bf16_st_tnsr_partial(oc, y, v_convert_f32_to_bf16_all_b(p), 0, 0);
#else
        v_f32_st_tnsr_partial(oc, y, tot, 0, 0);
#endif
    }
}
