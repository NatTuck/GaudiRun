// Phase 3B FSDP-Prefetch SP4=8192: Unpack 4-rank AllGathered wq_b [8192, 1280, 4] -> [32768, 1280] BF16.
// Zero integer division (`k = rk >> 2`, `r = rk & 3`, `n_base = r << 13`), pure VPU 256B loads/stores.
// Tensors (TPC dim 0 fastest):
//   src  bf16 [8192, 1280, 4]
//   dst  bf16 [32768, 1280]
// Index space: [5120] (1280 * 4).
#include "g2m_math_gaudi2.h"

void main(tensor src, tensor dst)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    for (int rk = start[0]; rk < end[0]; ++rk) {
        const int k = rk >> 2;
        const int r = rk & 3;
        const int n_base = r << 13;  // r * 8192
        for (int n = 0; n < 8192; n += 512) {
            int5 s0 = {n,       k, r, 0, 0};
            int5 s1 = {n + 128, k, r, 0, 0};
            int5 s2 = {n + 256, k, r, 0, 0};
            int5 s3 = {n + 384, k, r, 0, 0};
            bfloat128 v0 = v_bf16_ld_tnsr_b(s0, src, SW_L0CS);
            bfloat128 v1 = v_bf16_ld_tnsr_b(s1, src, SW_L0CS);
            bfloat128 v2 = v_bf16_ld_tnsr_b(s2, src, SW_L0CS);
            bfloat128 v3 = v_bf16_ld_tnsr_b(s3, src, SW_L0CS);
            int5 d0 = {n_base + n,       k, 0, 0, 0};
            int5 d1 = {n_base + n + 128, k, 0, 0, 0};
            int5 d2 = {n_base + n + 256, k, 0, 0, 0};
            int5 d3 = {n_base + n + 384, k, 0, 0, 0};
            v_bf16_st_tnsr(d0, dst, v0);
            v_bf16_st_tnsr(d1, dst, v1);
            v_bf16_st_tnsr(d2, dst, v2);
            v_bf16_st_tnsr(d3, dst, v3);
        }
    }
}
