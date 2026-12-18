// DSV4.1f 24-TPC Union-Gather MXFP4 KV Unpacker for Big-M (M=1024, N_tile=512) SRAM MME Attention!
// Unpacks 1 tile of 512 unique compressed KV rows from u_keys[tile*512 + j, b_idx] directly into 0.5 MiB SRAM kv_out!
// Zero VLM spills, zero table ops, hoisted u_cnt read!
//
// Tensors (TPC dim 0 fastest):
//   cmp_kv  u8   [256, cmp_cap, 1]
//   cmp_sc  u8   [32,  cmp_cap, 1]
//   u_keys  i32  [12288, B]
//   u_cnt   i32  [64, B]
//   kv_out  bf16 [512, 512, 1]
// Index space: [512]. Params: b_idx, tile_idx (0..23).
#include "g2m_math_gaudi2.h"
#include "dsv41_compact_kv_unpack_gaudi2.h"

void main(tensor cmp_kv, tensor cmp_sc, tensor u_keys, tensor u_cnt, tensor kv_out,
          int b_idx, int tile_idx)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const bfloat128 zero = (bfloat128)0;
    const int pos_base = tile_idx << 9;

    int5 uc = {0, b_idx, 0, 0, 0};
    const int cnt = s_i32_ld_g((__global__ int*)gen_addr(uc, u_cnt));

    const uint64 grp_id = read_lane_id_4b_b() >> 3;
    const uint64 sh_g0_u = (grp_id | 0x80) * 0x01010101;
    const uint64 sh_g1_u = (grp_id | 0x20 | 0x80) * 0x01010101;
    const uchar256 sh_exp_g0 = *((uchar256*)&sh_g0_u);
    const uchar256 sh_exp_g1 = *((uchar256*)&sh_g1_u);

    for (int j = start[0]; j < end[0]; ++j) {
        const int pos = pos_base + j;
        int cs = -1;
        if (pos < cnt) {
            int5 kc = {pos, b_idx, 0, 0, 0};
            cs = s_i32_ld_g((__global__ int*)gen_addr(kc, u_keys));
        }

        int5 oc = {0, j, 0, 0, 0};
        if (cs >= 0) {
            bfloat128 v0, v1, v2, v3;
            G2M_UNPACK_CMP_F4_TO_BF16(cmp_kv, cmp_sc, cs, 0, sh_exp_g0, sh_exp_g1, v0, v1, v2, v3);
            v_bf16_st_tnsr(oc, kv_out, v0); oc[0] = 128;
            v_bf16_st_tnsr(oc, kv_out, v1); oc[0] = 256;
            v_bf16_st_tnsr(oc, kv_out, v2); oc[0] = 384;
            v_bf16_st_tnsr(oc, kv_out, v3);
        } else {
            v_bf16_st_tnsr(oc, kv_out, zero); oc[0] = 128;
            v_bf16_st_tnsr(oc, kv_out, zero); oc[0] = 256;
            v_bf16_st_tnsr(oc, kv_out, zero); oc[0] = 384;
            v_bf16_st_tnsr(oc, kv_out, zero);
        }
    }
}
