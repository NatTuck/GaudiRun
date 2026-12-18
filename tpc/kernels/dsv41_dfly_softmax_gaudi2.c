// DFly2-B6 64-Wide Vectorized SRAM Softmax + Attention Sink for Direct MME Attention!
// Matches dsv41_dfly_pack_kv_gaudi2.c layouts (N_kv in {256, 640, 768} -> NC in {4, 10, 12} even!).
//   include_block == 1 (DFly2 backbone layers 0..2): T = 6 * B (q_per_stream = 6), includes 6 bidirectional block keys.
//   include_block == 0 (DFly2 attentive_correction): T = B     (q_per_stream = 1), context only; pos==0 -> probs=0 (alive=False).
// Tensors (TPC dim 0 fastest):
//   scores    f32  [N_kv, 64, T]
//   attn_sink f32  [64]
//   c_idxs    i32  [512, B]
//   next_pos  i32  [B]
//   probs     bf16 [N_kv, 64, T]
// Index space: [64 * T]. Params: mode (0/1), use_sparse (0/1), include_block (0/1), win_size (128), scale (f32).
#include "g2m_math_gaudi2.h"

__local__ float64 s_loc[12];

void main(tensor scores, tensor attn_sink, tensor c_idxs, tensor next_pos, tensor probs,
          int mode, int use_sparse, int include_block, int win_size, float scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int N_kv = get_dim_size(scores, 0);
    const int NC = N_kv >> 6;
    const int64 lane = (int64)read_lane_id_4b_b();

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp >> 6;
        const int h = pp & 63;
        const int b = include_block ? ((t * 10923) >> 16) : t;
        int5 pc = {b, 0, 0, 0, 0};
        const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, next_pos));

        if (!include_block && pos <= 0) {
            const bfloat128 zero = (bfloat128)0;
            for (int c = 0; c < NC; c += 2) {
                int5 oc = {c << 6, h, t, 0, 0};
                v_bf16_st_tnsr(oc, probs, zero);
            }
            continue;
        }

        const int w_lo = (pos > win_size) ? (pos - win_size) : 0;
        const int n_win = pos - w_lo;
        const int m0_hi = (2 * pos) + (include_block ? 6 : 0);

        float64 vmax = (float64)(-1.0e30f);
        for (int c = 0; c < NC; ++c) {
            const int j0 = c << 6;
            const int64 idx = lane + j0;
            int5 sc = {j0, h, t, 0, 0};
            const float64 raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS) * scale;
            float64 masked = (float64)(-1.0e30f);

            if (mode == 0) {
                masked = v_f32_sel_less_i32_b(idx, m0_hi, raw, masked);
            } else if (j0 < 128) {
                masked = v_f32_sel_less_i32_b(idx, n_win, raw, masked);
            } else if (j0 < 640) {
                if (!use_sparse || pos <= 512) {
                    masked = v_f32_sel_less_i32_b(idx, 128 + pos, raw, masked);
                } else {
                    int5 ic = {j0 - 128, b, 0, 0, 0};
                    const int64 cs = v_i32_ld_tnsr_b(ic, c_idxs, SW_L0CS);
                    const float64 ok_lo = v_f32_sel_geq_i32_b(cs, 0, raw, masked);
                    masked = v_f32_sel_less_i32_b(cs, pos, ok_lo, masked);
                }
            } else if (include_block) {
                masked = v_f32_sel_less_i32_b(idx, 646, raw, masked);
            }
            s_loc[c] = masked;
            vmax = v_f32_max_b(vmax, masked);
        }

        int5 skc = {h, 0, 0, 0, 0};
        const float sk = s_f32_ld_g((__global__ float*)gen_addr(skc, attn_sink));
        const float64 m = v_f32_max_b(g2m_max64(vmax), (float64)sk);
        float64 vsum = (float64)0.0f;
        for (int c = 0; c < NC; ++c) {
            const float64 sv = s_loc[c];
            const float64 ev = v_f32_sel_grt_f32_b(sv, -1.0e20f, g2m_exp(sv - m), (float64)0.0f);
            s_loc[c] = ev;
            vsum += ev;
        }

        const float64 inv_l = g2m_recip(g2m_sum64(vsum) + g2m_exp((float64)sk - m));

        for (int c = 0; c < NC; c += 2) {
            const float64 p0 = s_loc[c] * inv_l;
            const float64 p1 = s_loc[c + 1] * inv_l;
            const float64_pair_t eo = g2m_nat_to_eo(p0, p1);
            int5 oc = {c << 6, h, t, 0, 0};
            v_bf16_st_tnsr(oc, probs, v_convert_f32_to_bf16_all_b(eo));
        }
    }
}
