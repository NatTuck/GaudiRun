// SPDX-License-Identifier: Apache-2.0
// Mistral 5 GDP Wave P5.2c Variant S block-doubling step (pure 16-bit ushort128, zero F32/ld_g/st_g/VLM spill).
// Computes R = I - Z (skipping zero even-block loads of Z) and extracts next off-diag block mask O_next from A.
// Tensors (dim 0 fastest):
//   z_bf16      bf16 [48, 48, B_tot]  (read-only: O_k @ T_k)
//   a_bf16      bf16 [48, 48, B_tot]  (read-only: strictly lower-triangular A)
//   r_bf16      bf16 [48, 48, B_tot]  (write-only: I - Z)
//   o_next_bf16 bf16 [48, 48, B_tot]  (write-only: off-diag blocks of size 2*cur_k when cur_k < 24)
// Index space: {48, B_tot, 1, 1, 1} (split_dim=1, tpcs=24). Params: int cur_k (3, 6, 12, or 24).
#include "m5_math_gaudi2.h"

void main(tensor z_bf16, tensor a_bf16, tensor r_bf16, tensor o_next_bf16, int cur_k)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const ushort128 u16_lanes = (ushort128)read_lane_id_2b_b();

    #pragma loop_unroll(1)
    for (int b = start[1]; b < end[1]; ++b) {
        #pragma loop_unroll(1)
        for (int i = start[0]; i < end[0]; ++i) {
            const int cur_bi = (cur_k == 3)  ? (int)(((unsigned int)i * 43691u) >> 17)
                             : ((cur_k == 6) ? (int)(((unsigned int)i * 43691u) >> 18)
                             : ((cur_k == 12) ? (int)(((unsigned int)i * 43691u) >> 19)
                             : ((i >= 24) ? 1 : 0)));
            int5 c = {0, i, b, 0, 0};

            // Z_k = O_k @ T_k is identically zero on even cur_k blocks.
            if (cur_bi & 1) {
                const bfloat128 zb = v_bf16_ld_tnsr_b(c, z_bf16, SW_L0CS);
                const ushort128 neg_z = (*((const ushort128*)&zb)) ^ (ushort128)0x8000u;
                const ushort128 ru = v_u16_sel_eq_u16_b(u16_lanes, (unsigned short)i, (unsigned short)0x3f80u, neg_z);
                v_bf16_st_tnsr(c, r_bf16, *((const bfloat128*)&ru));
            } else {
                const ushort128 ru = v_u16_sel_eq_u16_b(u16_lanes, (unsigned short)i, (unsigned short)0x3f80u, (ushort128)0);
                v_bf16_st_tnsr(c, r_bf16, *((const bfloat128*)&ru));
            }

            if (cur_k < 24) {
                const int next_k = cur_k << 1;
                const int next_bi = cur_bi >> 1;
                if (next_bi & 1) {
                    const unsigned short j_lo = (unsigned short)((next_bi - 1) * next_k);
                    const unsigned short j_hi = (unsigned short)(next_bi * next_k);
                    const bfloat128 ab = v_bf16_ld_tnsr_b(c, a_bf16, SW_L0CS);
                    ushort128 ou = *((const ushort128*)&ab);
                    ou = v_u16_sel_less_u16_b(u16_lanes, j_lo, (ushort128)0, ou);
                    ou = v_u16_sel_less_u16_b(u16_lanes, j_hi, ou, (ushort128)0);
                    v_bf16_st_tnsr(c, o_next_bf16, *((const bfloat128*)&ou));
                } else {
                    v_bf16_st_tnsr(c, o_next_bf16, (bfloat128)0);
                }
            }
        }
    }
}
