// DSV4.1f 24-TPC Physical MXFP8 (528 B/row) win_kv -> BF16 Unpacker (for SP4 linear_win head copy).
// Unpacks [start_src .. start_src + count) rows from win_kv u8[512, win_cap] + win_sc u8[16, win_cap] -> dst bf16[512, count].
// Index space: [count].
#include "g2m_math_gaudi2.h"
#include "dsv41_compact_kv_unpack_gaudi2.h"

void main(tensor win_kv, tensor win_sc, tensor dst_bf16, int start_src)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    const uint64 g4_u = read_lane_id_4b_b() >> 4;
    const uint64 uk0 = (g4_u | 0x80u) * 0x01010101u;
    const uint64 uk1 = ((g4_u + 4u) | 0x80u) * 0x01010101u;
    const uint64 uk2 = (g4_u | 0x20u | 0x80u) * 0x01010101u;
    const uint64 uk3 = ((g4_u + 4u) | 0x20u | 0x80u) * 0x01010101u;
    const uchar256 sh_k0 = *((const uchar256*)&uk0);
    const uchar256 sh_k1 = *((const uchar256*)&uk1);
    const uchar256 sh_k2 = *((const uchar256*)&uk2);
    const uchar256 sh_k3 = *((const uchar256*)&uk3);

    for (int t = start[0]; t < end[0]; ++t) {
        bfloat128 k0, k1, k2, k3;
        G2M_UNPACK_SWA_F8_TO_BF16(win_kv, win_sc, start_src + t, 0, sh_k0, sh_k1, sh_k2, sh_k3, k0, k1, k2, k3);
        int5 oc = {0, t, 0, 0, 0};
        v_bf16_st_tnsr(oc, dst_bf16, k0); oc[0] = 128;
        v_bf16_st_tnsr(oc, dst_bf16, k1); oc[0] = 256;
        v_bf16_st_tnsr(oc, dst_bf16, k2); oc[0] = 384;
        v_bf16_st_tnsr(oc, dst_bf16, k3);
    }
}
