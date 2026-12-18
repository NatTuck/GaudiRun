// DSV4.1f Phase 9B W9B.2: 24-TPC 3D-Strided HBM Zeroing Kernel (0 VLM spills, 0 scalar st_g, 0 lookup!).
// Replaces 50+ sequential host synMemsetD32Async / synMemsetD8Async calls in Dsv41KvCache::reset_slot and
// restore_kv_radix with a single Direct-SCAL launch saturating Gaudi2 HBM2e write bandwidth (~2.2 TB/s).
//
// Tensors (TPC dim 0 fastest):
//   0: dst  u8 [256, N_vec, N_planes]  (256B vectors per plane, arbitrary strides[2] across layers/slots!)
// Index space: [24] (24 TPCs evenly partitioned across N_vec * N_planes).
#include "g2m_math_gaudi2.h"

void main(tensor dst)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int n_vec = get_dim_size(dst, 1);
    const int n_planes = get_dim_size(dst, 2);
    const int total = n_vec * n_planes;
    if (total <= 0) return;

    const uchar256 z = (uchar256)0;
    const int q24 = total / 24;
    const int r24 = total - q24 * 24;
    for (int p = start[0]; p < end[0]; ++p) {
        const int idx0 = q24 * p + (r24 * p) / 24;
        const int idx1 = q24 * (p + 1) + (r24 * (p + 1)) / 24;
        int pl = idx0 / n_vec;
        int v  = idx0 - pl * n_vec;
        int cur = idx0;
#pragma loop_unroll(1)
        for (; cur < idx1; ) {
            const int rem_in_plane = n_vec - v;
            const int rem_total = idx1 - cur;
            const int run = (rem_in_plane < rem_total) ? rem_in_plane : rem_total;
            int5 oc = {0, v, pl, 0, 0};
            int i = 0;
#pragma loop_unroll(1)
            for (; i + 4 <= run; i += 4) {
                oc[1] = v + i;     v_u8_st_tnsr(oc, dst, z);
                oc[1] = v + i + 1; v_u8_st_tnsr(oc, dst, z);
                oc[1] = v + i + 2; v_u8_st_tnsr(oc, dst, z);
                oc[1] = v + i + 3; v_u8_st_tnsr(oc, dst, z);
            }
            for (; i < run; ++i) {
                oc[1] = v + i;
                v_u8_st_tnsr(oc, dst, z);
            }
            cur += run;
            v += run;
            if (v >= n_vec) {
                v = 0;
                ++pl;
            }
        }
    }
}
