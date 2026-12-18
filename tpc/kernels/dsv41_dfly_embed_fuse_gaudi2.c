// DFly2-B6 Embed Init + Slot-0 MTP Fusion Gate:
// Initializes mHC 4-copy state h [5120, 4, 6*B] = E(tok_ids[t]) (+ gate * eh_out[b] on slot 0 when pos > 0!),
// and pre_mix_a [4, 6*B] = [1, 0, 0, 0].
// Tensors (TPC dim 0 fastest):
//   tok_ids   i32  [6 * B]
//   pos_buf   i32  [6 * B]
//   embed_w   bf16 [5120, V]
//   eh_out    bf16 [5120, B]     (output of MME eh_proj)
//   mtp_gate  bf16 [5120]
//   h         bf16 [5120, 4, 6 * B]
//   pre_mix_a f32  [4, 6 * B]
// Index space: [40 * 6 * B] (40 chunks of 128 dims per token).
#include "g2m_math_gaudi2.h"

void main(tensor tok_ids, tensor pos_buf, tensor embed_w, tensor eh_out, tensor mtp_gate, tensor h, tensor pre_mix_a)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(embed_w, 0);
    const int NB = D >> 7;
    const int64 lanes = (int64)read_lane_id_4b_b();
    const float64 pre_init = v_f32_sel_eq_i32_b(lanes, 0, 1.0f, 0.0f);

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp / NB;
        const int k = pp - t * NB;
        const int k0 = k << 7;
        const int b = (t * 10923) >> 16;  // exact t / 6 for t < 32760
        const int slot = t - b * 6;

        int5 tc = {t, 0, 0, 0, 0};
        const int tid = s_i32_ld_g((__global__ int*)gen_addr(tc, tok_ids));
        int5 ec = {k0, tid, 0, 0, 0};
        bfloat128 x = v_bf16_ld_tnsr_b(ec, embed_w, SW_L0CS);

        if (slot == 0) {
            const int pos = s_i32_ld_g((__global__ int*)gen_addr(tc, pos_buf));
            if (pos > 0) {
                int5 fc = {k0, b, 0, 0, 0};
                int5 gc = {k0, 0, 0, 0, 0};
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(x);
                const float64_pair_t ff = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(fc, eh_out, SW_L0CS));
                const float64_pair_t gf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(gc, mtp_gate, SW_L0CS));
                float64_pair_t o;
                o.v1 = v_f32_mac_b(gf.v1, ff.v1, xf.v1);
                o.v2 = v_f32_mac_b(gf.v2, ff.v2, xf.v2);
                x = v_convert_f32_to_bf16_all_b(o);
            }
        }

        int5 hc = {k0, 0, t, 0, 0};
        v_bf16_st_tnsr(hc, h, x); hc[1] = 1;
        v_bf16_st_tnsr(hc, h, x); hc[1] = 2;
        v_bf16_st_tnsr(hc, h, x); hc[1] = 3;
        v_bf16_st_tnsr(hc, h, x);

        if (k == 0) {
            int5 pc = {0, t, 0, 0, 0};
            v_f32_st_tnsr_partial(pc, pre_mix_a, pre_init, 3, 0);
        }
    }
}
