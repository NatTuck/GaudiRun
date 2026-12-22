// SPDX-License-Identifier: Apache-2.0
// Deterministic FP32-accumulated 1-RTT Direct-Inbox BF16 AllReduce reduction (2..8 ranks).
// Tensors:
//   in_send:  BF16 [cols, 1] (dim 0 fastest = element count)
//   in_inbox: BF16 [32768, num_slots * (world_size - 1)]
//   out_recv: BF16 [cols, 1]
// SRFs:
//   world_size: rank count in [2, 8]
//   rank:       local rank in [0, world_size)
//   slot_base:  row offset inside in_inbox = slot * (world_size - 1)
// Grid: {ceil(cols / 128), 1, 1, 1, 1}, split along dim 0 across up to 24 TPCs.
// Note: sums strictly in canonical ascending rank order 0..world_size-1 in FP32 VRF
// before rounding once to BF16 -> 0-bit diff across all ranks.
// All tensor loads finish strictly before st_tnsr to out_recv.
void main(tensor in_send, tensor in_inbox, tensor out_recv,
          int world_size, int rank, int slot_base) {
    const int5 idx_start = get_index_space_offset();
    const int5 idx_end   = idx_start + get_index_space_size();
    const int cols       = get_dim_size(in_send, 0);

    for (int tile = idx_start[0]; tile < idx_end[0]; ++tile) {
        const int c = tile * 128;
        if (c >= cols) break;

        float64 acc_lo = v_f32_mov_b(0.0f);
        float64 acc_hi = v_f32_mov_b(0.0f);
        const int5 send_coord = {c, 0, 0, 0, 0};

        for (int r = 0; r < world_size; ++r) {
            bfloat128 x_bf;
            if (r == rank) {
                x_bf = v_bf16_ld_tnsr_b(send_coord, in_send);
            } else {
                const int ps = (r < rank) ? r : (r - 1);
                const int5 in_coord = {c, slot_base + ps, 0, 0, 0};
                x_bf = v_bf16_ld_tnsr_b(in_coord, in_inbox);
            }
            const float128 x_f = v_convert_bf16_to_f32_all_b(x_bf);
            acc_lo = v_f32_add_b(acc_lo, x_f.v1);
            acc_hi = v_f32_add_b(acc_hi, x_f.v2);
        }

        const bfloat128 y_bf = v_convert_f32_to_bf16_all_b((float128){acc_lo, acc_hi});
        v_bf16_st_tnsr(send_coord, out_recv, y_bf);
    }
}
