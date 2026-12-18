// Table-free Gaudi2 Direct TPC kernel: out[row, col] = bf16(f32(in[row, col]) + bias)
// Tensor shape: [cols, rows] (dim 0 fastest = cols, multiple of 128; dim 1 = rows).
// SRF[0]: float bias (passed as uint32 bit-pattern).
// Index space: grid = {1, rows, 1, 1, 1}, split along dim 1 across up to 24 TPCs.
void main(tensor in0, tensor out0, float bias) {
    const int5 idx_start = get_index_space_offset();
    const int5 idx_end   = idx_start + get_index_space_size();
    const int cols       = get_dim_size(in0, 0);
    const float64 vbias  = v_f32_mov_b(bias);

    for (int r = idx_start[1]; r < idx_end[1]; ++r) {
        for (int c = 0; c < cols; c += 128) {
            int5 coord = {c, r, 0, 0, 0};
            bfloat128 x_bf = v_bf16_ld_tnsr_b(coord, in0);
            float128  x_f  = v_convert_bf16_to_f32_all_b(x_bf);
            float64   lo   = v_f32_add_b(x_f.v1, vbias);
            float64   hi   = v_f32_add_b(x_f.v2, vbias);
            bfloat128 y_bf = v_convert_f32_to_bf16_all_b((float128){lo, hi});
            v_bf16_st_tnsr(coord, out0, y_bf);
        }
    }
}
