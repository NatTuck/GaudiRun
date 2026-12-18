// DFly2-B6 Fused Gated Block Prefix Attention + Context Sum + Inverse RoPE + 3D Transpose [4096, B, 8]!
// Computes exact DSV41AttentiveCorrection::_attend_block_gated for slot_k in 1..5 (2..6 block keys in SRAM!):
//   s_j = (q_k . K_blk[j]) * scale + rel_bias[h, slot_k - j]   for j = 0..slot_k
//   total = logaddexp(logsumexp_j(s_j), block_sink[h])
//   blk_read = sum_j exp(s_j - total) * K_blk[j]
//   read = bf16(ctx_o[h, b] + bg_gate[h, b] * blk_read)
//   o_grp[d_off, b, grp] = inv_rope(read, pos_k)
//
// Tensors (TPC dim 0 fastest):
//   q_k      bf16 [512, 64, B]
//   k_blk    bf16 [512, 6, B]       (SRAM!)
//   ctx_o    bf16 [512, 64, B]      (SRAM PV output!)
//   bg_gate  f32  [64, B]
//   rel_bias f32  [64, 16]          (dim0=64 heads, dim1=16 back-distance 0..15!)
//   blk_sink f32  [64]
//   cos_tab  f32  [64, max_pos]
//   sin_tab  f32  [64, max_pos]
//   pos_buf  i32  [6 * B]
//   o_grp    bf16 [4096, B, 8]      (ready for 8x Direct MME wo_a!)
// Index space: [64 * B]. Params: slot_k (1..5), scale (f32 = 1/sqrt(512)).
#include "g2m_math_gaudi2.h"

__local__ float64 q_e[4];
__local__ float64 q_o[4];
__local__ float64 acc_e[4];
__local__ float64 acc_o[4];
__local__ float64 sc_v[6];

void main(tensor q_k, tensor k_blk, tensor ctx_o, tensor bg_gate, tensor rel_bias, tensor blk_sink,
          tensor cos_tab, tensor sin_tab, tensor pos_buf, tensor o_grp,
          int slot_k, float scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int b = pp >> 6;
        const int h = pp & 63;
        const int grp = h >> 3;
        const int h_in = h & 7;
        const int d_off = h_in << 9;

        int5 pc = {b * 6 + slot_k, 0, 0, 0, 0};
        const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));

        // Load Q[h, b] into VLM once (4 x 128 bf16 -> 8 float64)
        for (int c = 0; c < 4; ++c) {
            int5 qc = {c << 7, h, b, 0, 0};
            const float64_pair_t qf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(qc, q_k, SW_L0CS));
            q_e[c] = qf.v1;
            q_o[c] = qf.v2;
            acc_e[c] = (float64)0.0f;
            acc_o[c] = (float64)0.0f;
        }

        int5 skc = {h, 0, 0, 0, 0};
        const float64 sink_v = (float64)s_f32_ld_g((__global__ float*)gen_addr(skc, blk_sink));
        float64 mmax = sink_v;

        // Pass 1: dot products with K_blk[0..slot_k] + block_rel_bias[h, slot_k - j]
        for (int j = 0; j <= slot_k; ++j) {
            float64 dot = (float64)0.0f;
            for (int c = 0; c < 4; ++c) {
                int5 kc = {c << 7, j, b, 0, 0};
                const float64_pair_t kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(kc, k_blk, SW_L0CS));
                dot = v_f32_mac_b(q_e[c], kf.v1, dot);
                dot = v_f32_mac_b(q_o[c], kf.v2, dot);
            }
            int5 rbc = {h, slot_k - j, 0, 0, 0};
            const float rb = s_f32_ld_g((__global__ float*)gen_addr(rbc, rel_bias));
            const float64 sj = g2m_sum64(dot) * scale + rb;
            sc_v[j] = sj;
            mmax = v_f32_max_b(mmax, sj);
        }

        // Exact logaddexp denominator: inv_Z = 1 / (sum_j exp(s_j - m) + exp(sink - m))
        float64 denom = g2m_exp(sink_v - mmax);
        for (int j = 0; j <= slot_k; ++j) {
            const float64 ej = g2m_exp(sc_v[j] - mmax);
            sc_v[j] = ej;
            denom = denom + ej;
        }
        const float64 inv_z = g2m_recip(denom);

        // Pass 2: weighted sum of K_blk[0..slot_k]
        for (int j = 0; j <= slot_k; ++j) {
            const float64 pj = sc_v[j] * inv_z;
            for (int c = 0; c < 4; ++c) {
                int5 kc = {c << 7, j, b, 0, 0};
                const float64_pair_t kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(kc, k_blk, SW_L0CS));
                acc_e[c] = v_f32_mac_b(pj, kf.v1, acc_e[c]);
                acc_o[c] = v_f32_mac_b(pj, kf.v2, acc_o[c]);
            }
        }

        // bg_gate[b] holds even heads [0,2..62] in [0..31] and odd heads [1,3..63] in [32..63].
        const int g_idx = ((h & 1) << 5) | (h >> 1);
        int5 gc = {g_idx, b, 0, 0, 0};
        const float64 gate = (float64)s_f32_ld_g((__global__ float*)gen_addr(gc, bg_gate));

        // Combine ctx_o + gate * blk_read -> round BF16 -> Inverse RoPE on chunk 3 -> store o_grp!
        int5 oc = {d_off, b, grp, 0, 0};
        for (int c = 0; c < 4; ++c) {
            int5 cc = {c << 7, h, b, 0, 0};
            const float64_pair_t cf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc, ctx_o, SW_L0CS));
            float64_pair_t comb;
            comb.v1 = v_f32_mac_b(gate, acc_e[c], cf.v1);
            comb.v2 = v_f32_mac_b(gate, acc_o[c], cf.v2);
            bfloat128 out_b = v_convert_f32_to_bf16_all_b(comb);
            if (c == 3) {
                const float64_pair_t v3 = v_convert_bf16_to_f32_all_b(out_b);
                float64 cs, sn;
                G2M_LOAD_ROPE_CS(cos_tab, sin_tab, pos, cs, sn);
                float64_pair_t rot;
                rot.v1 = v_f32_mac_b(v3.v2, sn, v3.v1 * cs);
                rot.v2 = v_f32_mac_b(-v3.v1, sn, v3.v2 * cs);
                out_b = v_convert_f32_to_bf16_all_b(rot);
            }
            oc[0] = d_off + (c << 7);
            v_bf16_st_tnsr(oc, o_grp, out_b);
        }
    }
}
