// DFly2-B6 Target State Capture Kernel (runs inside commit_plan & after prefill_head):
// mode == 0: copy h_norm[5120, src_row] -> dst_h[5120, dst_slot]
//   - if use_comm != 0: src_row = b * 6 + (committed[b] - 1), dst_slot = b (skipped if committed[b] <= 0!)
//   - if use_comm == 0: src_row = fixed_src_row, dst_slot = fixed_dst_slot (for prefill_slot!)
// mode == 1: copy c_idxs[512, src_row] -> dst_cidx[512, m_idx, dst_slot] (same src_row/dst_slot logic!)
//   - when saving during verify (before commit), saves ALL 6 rows of sc_.c_idxs into tmp_cidx[512, 6*B, m_idx],
//     then mode == 1 inside commit picks row b*6 + (committed[b] - 1) into persistent dfly_c_idxs[512, m_idx, b]!
//
// Tensors (TPC dim 0 fastest):
//   src_h    bf16 [5120, T_src]
//   dst_h    bf16 [5120, B_max]
//   src_ci   i32  [512, T_src, 3]
//   dst_ci   i32  [512, B_max, 3]    (3 contiguous [512, B_max] planes for m=0,1,2!)
//   comm_buf i32  [B]
// Index space:
//   mode == 0 (commit both h_norm and 3x c_idxs): [40 * B] (each b copies 5120 bf16 + 3x512 i32!)
//   mode == 1 (prefill single slot h_norm only):  [40]
//   mode == 2 (verify layer save c_idxs[512, T] -> src_ci[512, T, m_idx]): [8 * T] (8 chunks of 64 i32!)
//   mode == 3 (prefill single slot c_idxs[512, T] row fixed_src -> dst_ci[512, B_max, 3] at (slot, m)): [8]
// Params: mode, arg0 (m_idx or fixed_src), arg1 (fixed_dst).
#include "g2m_math_gaudi2.h"

void main(tensor src_h, tensor dst_h, tensor src_ci, tensor dst_ci, tensor comm_buf,
          int mode, int arg0, int arg1)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    if (mode == 0) {
        // Commit: copy h_norm[b*6 + comm[b]-1] -> dst_h[b] AND src_ci[b*6 + comm[b]-1, 0..2] -> dst_ci[b, 0..2]
        for (int pp = start[0]; pp < end[0]; ++pp) {
            const int b = pp / 40;
            const int g = pp - b * 40;
            int5 cc = {b, 0, 0, 0, 0};
            const int cm = s_i32_ld_g((__global__ int*)gen_addr(cc, comm_buf));
            if (cm <= 0) continue;
            const int sr = b * 6 + (cm - 1);
            int5 ih = {g << 7, sr, 0, 0, 0};
            int5 oh = {g << 7, b, 0, 0, 0};
            v_bf16_st_tnsr(oh, dst_h, v_bf16_ld_tnsr_b(ih, src_h, SW_L0CS));

            // Also copy 3x512 i32 c_idxs using work items g in 0..23 (3 layers x 8 chunks of 64 i32 = 24!)
            if (g < 24 && arg0 != 0) {
                const int m = g >> 3;
                const int ch = g & 7;
                int5 ic = {ch << 6, sr, m, 0, 0};
                int5 oc = {ch << 6, b, m, 0, 0};
                v_i32_st_tnsr(oc, dst_ci, v_i32_ld_tnsr_b(ic, src_ci, SW_L0CS));
            }
        }
    } else if (mode == 1) {
        // Prefill: copy src_h[arg0] -> dst_h[arg1]
        for (int g = start[0]; g < end[0]; ++g) {
            int5 ih = {g << 7, arg0, 0, 0, 0};
            int5 oh = {g << 7, arg1, 0, 0, 0};
            v_bf16_st_tnsr(oh, dst_h, v_bf16_ld_tnsr_b(ih, src_h, SW_L0CS));
        }
    } else if (mode == 2) {
        // Verify layer 28/32/36: save src_ci(alias sc_.c_idxs [512, T, 1]) -> dst_ci(alias tmp_cidx [512, T, 3]) at m = arg0
        for (int pp = start[0]; pp < end[0]; ++pp) {
            const int t = pp >> 3;
            const int ch = pp & 7;
            int5 ic = {ch << 6, t, 0, 0, 0};
            int5 oc = {ch << 6, t, arg0, 0, 0};
            v_i32_st_tnsr(oc, dst_ci, v_i32_ld_tnsr_b(ic, src_ci, SW_L0CS));
        }
    } else if (mode == 3) {
        // Prefill layer 28/32/36: copy row arg0 (plen-1) of src_ci([512, T, 1]) -> dst_ci([512, B_max, 3]) at (slot, m)
        const int m = arg1 & 3;
        const int slot = arg1 >> 2;
        for (int ch = start[0]; ch < end[0]; ++ch) {
            int5 ic = {ch << 6, arg0, 0, 0, 0};
            int5 oc = {ch << 6, slot, m, 0, 0};
            v_i32_st_tnsr(oc, dst_ci, v_i32_ld_tnsr_b(ic, src_ci, SW_L0CS));
        }
    }
}
