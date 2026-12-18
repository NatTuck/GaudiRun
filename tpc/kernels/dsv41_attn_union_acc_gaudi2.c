// DSV4.1f 24-TPC 100%-SRAM Online FlashAttention O-Accumulate + Fused InvRoPE + Transpose [4096, Q, 8]!
// Zero HBM accumulator spills up to 24 tiles (12,288 unique keys)!
// Zero-shuffle even/odd F32 accumulator layout matching v_convert_bf16_to_f32_all_b / v_convert_f32_to_bf16_all_b!
//   tile_idx == 0:        s_new = f32(o_win) + f32(o_tmp)
//   tile_idx >= 1:        s_new = alpha * s_o_acc + f32(o_tmp)  (skips inactive subgroups completely!)
//   tile_idx+1 < n_tiles: store s_new -> s_o_acc (in SRAM!)
//   tile_idx+1 == n_tiles: apply InvRoPE (cached cos/sin per query -> 64x fewer loads!) -> write o_grp directly!
//
// Tensors (TPC dim 0 fastest):
//   o_tmp    bf16 [512, 1024, n_sg]   (SRAM PV output of current tile; dim1 = q_in_sg*64 + h)
//   o_win    bf16 [512, 1024, n_sg]   (SRAM window PV output; used on tile_idx == 0 only)
//   s_o_acc  f32  [512, 1024, n_sg]   (persistent SRAM F32 accumulator in eo-pair layout)
//   s_ml     f32  [64,  1024, n_sg]   (persistent SRAM ml_buf: lane 0=m, 1=l, 2=alpha)
//   u_cnt    i32  [64,  B]            (lane 1=n_tiles, lanes 2..5=sg_tmask[0..3])
//   cos_tab  f32  [64,  max_pos]
//   sin_tab  f32  [64,  max_pos]
//   pos_buf  i32  [Q]                 (per-token positions for this block)
//   o_grp    bf16 [4096, Q, 8]        (transposed output for wo_a MME)
// Index space: [1024 * n_sg]. Params: b_idx, tile_idx (0..23).
#include "g2m_math_gaudi2.h"

void main(tensor o_tmp, tensor o_win, tensor s_o_acc, tensor s_ml, tensor u_cnt,
          tensor cos_tab, tensor sin_tab, tensor pos_buf, tensor o_grp,
          int b_idx, int tile_idx)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    int5 uc1 = {1, b_idx, 0, 0, 0};
    const int n_tiles = s_i32_ld_g((__global__ int*)gen_addr(uc1, u_cnt));
    if (tile_idx >= n_tiles) return;

    const int is_first = (tile_idx == 0);
    const int is_last  = (tile_idx + 1 >= n_tiles);

    int cached_sg = -1;
    int sg_active = 1;
    int cached_q = -1;
    float64 c_rot = (float64)1.0f;
    float64 s_rot = (float64)0.0f;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int sg = pp >> 10;
        const int qh = pp & 1023;
        const int q_in_sg = qh >> 6;
        const int h = qh & 63;
        const int q_blk = (sg << 4) + q_in_sg;

        if (sg != cached_sg) {
            cached_sg = sg;
            int5 ucs = {2 + sg, b_idx, 0, 0, 0};
            const unsigned int sg_tm = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(ucs, u_cnt));
            sg_active = (int)((sg_tm >> tile_idx) & 1u);
        }

        if (!is_first && !is_last && !sg_active) continue;

        float64_pair_t s0, s1, s2, s3;
        if (is_first) {
            int5 tc = {0, qh, sg, 0, 0};
            const float64_pair_t c0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(tc, o_tmp, SW_L0CS)); tc[0] = 128;
            const float64_pair_t c1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(tc, o_tmp, SW_L0CS)); tc[0] = 256;
            const float64_pair_t c2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(tc, o_tmp, SW_L0CS)); tc[0] = 384;
            const float64_pair_t c3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(tc, o_tmp, SW_L0CS));
            int5 wc = {0, qh, sg, 0, 0};
            const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, o_win, SW_L0CS)); wc[0] = 128;
            const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, o_win, SW_L0CS)); wc[0] = 256;
            const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, o_win, SW_L0CS)); wc[0] = 384;
            const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, o_win, SW_L0CS));
            s0.v1 = c0.v1 + w0.v1; s0.v2 = c0.v2 + w0.v2;
            s1.v1 = c1.v1 + w1.v1; s1.v2 = c1.v2 + w1.v2;
            s2.v1 = c2.v1 + w2.v1; s2.v2 = c2.v2 + w2.v2;
            s3.v1 = c3.v1 + w3.v1; s3.v2 = c3.v2 + w3.v2;
        } else if (!sg_active) {
            int5 ac = {0, qh, sg, 0, 0};
            s0.v1 = v_f32_ld_tnsr_b(ac, s_o_acc, SW_L0CS); ac[0] = 64;
            s0.v2 = v_f32_ld_tnsr_b(ac, s_o_acc, SW_L0CS); ac[0] = 128;
            s1.v1 = v_f32_ld_tnsr_b(ac, s_o_acc, SW_L0CS); ac[0] = 192;
            s1.v2 = v_f32_ld_tnsr_b(ac, s_o_acc, SW_L0CS); ac[0] = 256;
            s2.v1 = v_f32_ld_tnsr_b(ac, s_o_acc, SW_L0CS); ac[0] = 320;
            s2.v2 = v_f32_ld_tnsr_b(ac, s_o_acc, SW_L0CS); ac[0] = 384;
            s3.v1 = v_f32_ld_tnsr_b(ac, s_o_acc, SW_L0CS); ac[0] = 448;
            s3.v2 = v_f32_ld_tnsr_b(ac, s_o_acc, SW_L0CS);
        } else {
            int5 tc = {0, qh, sg, 0, 0};
            const float64_pair_t c0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(tc, o_tmp, SW_L0CS)); tc[0] = 128;
            const float64_pair_t c1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(tc, o_tmp, SW_L0CS)); tc[0] = 256;
            const float64_pair_t c2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(tc, o_tmp, SW_L0CS)); tc[0] = 384;
            const float64_pair_t c3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(tc, o_tmp, SW_L0CS));
            int5 mc = {2, qh, sg, 0, 0};
            const float64 av = (float64)s_f32_ld_g((__global__ float*)gen_addr(mc, s_ml));
            int5 ac = {0, qh, sg, 0, 0};
            s0.v1 = v_f32_mac_b(v_f32_ld_tnsr_b(ac, s_o_acc, SW_L0CS), av, c0.v1); ac[0] = 64;
            s0.v2 = v_f32_mac_b(v_f32_ld_tnsr_b(ac, s_o_acc, SW_L0CS), av, c0.v2); ac[0] = 128;
            s1.v1 = v_f32_mac_b(v_f32_ld_tnsr_b(ac, s_o_acc, SW_L0CS), av, c1.v1); ac[0] = 192;
            s1.v2 = v_f32_mac_b(v_f32_ld_tnsr_b(ac, s_o_acc, SW_L0CS), av, c1.v2); ac[0] = 256;
            s2.v1 = v_f32_mac_b(v_f32_ld_tnsr_b(ac, s_o_acc, SW_L0CS), av, c2.v1); ac[0] = 320;
            s2.v2 = v_f32_mac_b(v_f32_ld_tnsr_b(ac, s_o_acc, SW_L0CS), av, c2.v2); ac[0] = 384;
            s3.v1 = v_f32_mac_b(v_f32_ld_tnsr_b(ac, s_o_acc, SW_L0CS), av, c3.v1); ac[0] = 448;
            s3.v2 = v_f32_mac_b(v_f32_ld_tnsr_b(ac, s_o_acc, SW_L0CS), av, c3.v2);
        }

        if (is_last) {
            if (q_blk != cached_q) {
                cached_q = q_blk;
                int5 pc = {q_blk, 0, 0, 0, 0};
                const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
                G2M_LOAD_ROPE_CS(cos_tab, sin_tab, pos, c_rot, s_rot);
            }
            const int grp = h >> 3;
            const int h_in = h & 7;
            const int d_off = h_in << 9;
            float64_pair_t rot;
            rot.v1 = v_f32_mac_b(s3.v2, s_rot, s3.v1 * c_rot);
            rot.v2 = v_f32_mac_b(-s3.v1, s_rot, s3.v2 * c_rot);

            int5 oc = {d_off, q_blk, grp, 0, 0};
            v_bf16_st_tnsr(oc, o_grp, v_convert_f32_to_bf16_all_b(s0)); oc[0] = d_off + 128;
            v_bf16_st_tnsr(oc, o_grp, v_convert_f32_to_bf16_all_b(s1)); oc[0] = d_off + 256;
            v_bf16_st_tnsr(oc, o_grp, v_convert_f32_to_bf16_all_b(s2)); oc[0] = d_off + 384;
            v_bf16_st_tnsr(oc, o_grp, v_convert_f32_to_bf16_all_b(rot));
        } else {
            int5 ac = {0, qh, sg, 0, 0};
            v_f32_st_tnsr(ac, s_o_acc, s0.v1); ac[0] = 64;
            v_f32_st_tnsr(ac, s_o_acc, s0.v2); ac[0] = 128;
            v_f32_st_tnsr(ac, s_o_acc, s1.v1); ac[0] = 192;
            v_f32_st_tnsr(ac, s_o_acc, s1.v2); ac[0] = 256;
            v_f32_st_tnsr(ac, s_o_acc, s2.v1); ac[0] = 320;
            v_f32_st_tnsr(ac, s_o_acc, s2.v2); ac[0] = 384;
            v_f32_st_tnsr(ac, s_o_acc, s3.v1); ac[0] = 448;
            v_f32_st_tnsr(ac, s_o_acc, s3.v2);
        }
    }
}
