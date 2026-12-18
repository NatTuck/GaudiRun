// DSV4.1f DSpark Markov Embedding Lookup (mtp2.markov.embed [256, 129280]) -> markov_emb [256, B].
// Also optionally writes the previous token into draft_out[step_idx, b] if write_prev != 0.
//
// Tensors (TPC dim 0 fastest):
//   prev_ids   i32  [B]
//   m_embed    bf16 [256, 129280]
//   out_emb    bf16 [256, B]
// Index space: [2 * B] (2 chunks of 128 BF16s per stream).
void main(tensor prev_ids, tensor m_embed, tensor out_emb)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int is_2d = (get_dim_size(prev_ids, 1) > 1);

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int b = pp >> 1;
        const int ch = pp & 1;
        int5 tc = {is_2d ? (b & 1) : b, is_2d ? (b >> 1) : 0, 0, 0, 0};
        const int tid = s_i32_ld_g((__global__ int*)gen_addr(tc, prev_ids));
        int5 ec = {ch << 7, tid, 0, 0, 0};
        int5 oc = {ch << 7, b, 0, 0, 0};
        v_bf16_st_tnsr(oc, out_emb, v_bf16_ld_tnsr_b(ec, m_embed, SW_L0CS));
    }
}
