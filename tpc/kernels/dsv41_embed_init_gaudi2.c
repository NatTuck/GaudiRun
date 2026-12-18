// DSV4.1f token embedding lookup + 4x Hyper-Connections stream replication + identity pre_mix init.
// Tensors (TPC dim 0 fastest):
//   tok_ids  i32  [T]
//   embed_w  bf16 [5120, vocab_size]
//   h_out    bf16 [5120, 4, T]
//   pre_out  f32  [4, T]
// Index space: [40 * T] (40 tiles of 128 dims = 5120).
void main(tensor tok_ids, tensor embed_w, tensor h_out, tensor pre_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NT = get_dim_size(embed_w, 0) >> 7;  // 5120 / 128 = 40
    const int64 lanes = (int64)read_lane_id_4b_b();
    const float64 pre_init = v_f32_sel_eq_i32_b(lanes, 0, 1.0f, 0.0f);

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp / NT;
        const int tile = pp - t * NT;
        const int d0 = tile << 7;

        int5 tc = {t, 0, 0, 0, 0};
        const int tid = s_i32_ld_g((__global__ int*)gen_addr(tc, tok_ids));

        int5 ec = {d0, tid, 0, 0, 0};
        const bfloat128 v = v_bf16_ld_tnsr_b(ec, embed_w);

        int5 hc = {d0, 0, t, 0, 0};
        v_bf16_st_tnsr(hc, h_out, v); hc[1] = 1;
        v_bf16_st_tnsr(hc, h_out, v); hc[1] = 2;
        v_bf16_st_tnsr(hc, h_out, v); hc[1] = 3;
        v_bf16_st_tnsr(hc, h_out, v);

        if (tile == 0) {
            int5 pc = {0, t, 0, 0, 0};
            v_f32_st_tnsr_partial(pc, pre_out, pre_init, 3, 0);
        }
    }
}
