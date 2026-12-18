// DSV4.1f DSpark Exact Ratio-2 Compressor Rollback (L2, L8, L14) after multi-token K=6 verification!
// After accepting committed[b] in [1..6] tokens starting at start_pos[b]:
//   - If (start_pos[b] + committed[b]) is EVEN: next step starts a fresh pair -> no state needed.
//   - If (start_pos[b] + committed[b]) is ODD : pending pair element 0 is ALWAYS verify token k = committed[b] - 1!
// Copies ckv_save[:, b*6 + k] -> kv_state[:, 0, b] and csc_save[:, b*6 + k] -> sc_state[:, 0, b] (< 5 us!).
//
// Tensors (TPC dim 0 fastest):
//   ckv_save  f32 [512, 6*B]
//   csc_save  f32 [512, 6*B]
//   kv_state  f32 [512, 2, B]
//   sc_state  f32 [512, 2, B]
//   next_pos  i32 [B]          (start_pos[b] + committed[b])
//   committed i32 [B]          (1..6)
// Index space: [B]. Params: k_verify (6), slot_fold.
// KV-ABI v2: slot_fold == 0 -> legacy (b = work item, K = k_verify, kv_state slot b);
//   slot_fold != 0 -> K = sf & 0xff, slot_base = (sf >> 8) & 0xff, B_act = T / K (T = ckv_save dim 1); fixed grid of 24
//   work items walks b = gid, gid + 24, ... < B_act; next_pos/committed/ckv_save stay plan-local (b), kv_state slot = slot_base + b.
#include "g2m_math_gaudi2.h"

void main(tensor ckv_save, tensor csc_save, tensor kv_state, tensor sc_state, tensor next_pos, tensor committed,
          int k_verify, int slot_fold)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(ckv_save, 0);  // 512
    const int fold = (slot_fold != 0);
    const int Kv = fold ? (slot_fold & 0xff) : k_verify;
    const int sf_sb = (slot_fold >> 8) & 0xff;
    const int B_act = fold ? g2m_div_k_fold(get_dim_size(ckv_save, 1), Kv) : 0;

    for (int gid = start[0]; gid < end[0]; ++gid) {
    if (fold && gid >= 24) break;
    const int b_end = fold ? B_act : (gid + 1);
    for (int b = gid; b < b_end; b += 24) {
        int5 pc = {b, 0, 0, 0, 0};
        const int npos = s_i32_ld_g((__global__ int*)gen_addr(pc, next_pos));
        if ((npos & 1) == 0) continue;
        const int comm = s_i32_ld_g((__global__ int*)gen_addr(pc, committed));
        if (comm <= 0 || comm > Kv) continue;
        const int t = b * Kv + (comm - 1);
        for (int ch = 0; ch < (D >> 6); ++ch) {
            int5 ic = {ch << 6, t, 0, 0, 0};
            int5 oc = {ch << 6, 0, sf_sb + b, 0, 0};
            v_f32_st_tnsr(oc, kv_state, v_f32_ld_tnsr_b(ic, ckv_save, SW_L0CS));
            v_f32_st_tnsr(oc, sc_state, v_f32_ld_tnsr_b(ic, csc_save, SW_L0CS));
        }
    }
    }
}
