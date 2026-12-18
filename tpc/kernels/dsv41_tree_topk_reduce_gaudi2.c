// DSV4.1f Phase 8 W1.1: Stage-1B Pure-VPU 24-TPC -> Top-16/rank (TP4) or Top-64 (DP8/1c) + Exact Z_rank Reducer!
// Packs 24x8=192 per-TPC candidates into 3 float64 + 3 int64 VRF registers (0 VLM spills, 0 st_g, ~4 us/step!).
// Output row format per (b, chunk) in out_row f32 [64, B, R_out]:
//   lanes 0..15  : Top-16 logit values (f32, descending; exact tie-break by smallest token ID)
//   lanes 16..31 : Top-16 global token IDs (i32 bitcast into f32; -1 if invalid)
//   lane 32      : Z_rank = sum_{v in slice} exp(val[v] - m_rank) for chunk == 0, else 0.0f
//   lane 33      : m_rank = max_{v in slice} val[v] for chunk == 0, else -1.0e30f
//
// Tensors (TPC dim 0 fastest):
//   part_val f32 [64, 24, B]
//   part_idx i32 [64, 24, B]
//   out_row  f32 [64, B, R_out]   (R_out == 1 for TP4 AllGather, R_out == 4 for DP8/single-rank)
// Index space: [B]. Param: n_chunks (1 for TP4, 4 for DP8/1c).
#include "g2m_math_gaudi2.h"

static inline float g2m_sexp_tr(float x) {
    float xc = (x < -87.0f) ? -87.0f : ((x > 88.0f) ? 88.0f : x);
    float t = xc * 1.4426950408889634f;
    int n = (t >= 0.0f) ? (int)(t + 0.5f) : (int)(t - 0.5f);
    float f = t - (float)n;
    float p = 0.0013333558f;
    p = p * f + 0.0096181291f;
    p = p * f + 0.0555041087f;
    p = p * f + 0.2402265070f;
    p = p * f + 0.6931471806f;
    p = p * f + 1.0f;
    return p * as_float((n + 127) << 23);
}

void main(tensor part_val, tensor part_idx, tensor out_row, int n_chunks)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int64 pos0 = (int64)read_lane_id_4b_b();
    const int64 pos1 = pos0 + 64;
    const int64 pos2 = pos0 + 128;
    const float64 neg_inf = as_float64((int64)0xff800000);

    for (int b = start[0]; b < end[0]; ++b) {
        // 1. Exact full-slice Z_rank = sum_{p=0..23} l_p * exp(m_p - m_rank) in pure SPU!
        float p_m[24];
        float p_l[24];
        float m_rank = -1.0e30f;
#pragma loop_unroll(1)
        for (int p = 0; p < 24; ++p) {
            int5 c0 = {0, p, b, 0, 0};
            int5 c8 = {8, p, b, 0, 0};
            const float mp = s_f32_ld_g((__global__ float*)gen_addr(c0, part_val));
            const float lp = s_f32_ld_g((__global__ float*)gen_addr(c8, part_val));
            p_m[p] = mp;
            p_l[p] = lp;
            if (mp > m_rank) m_rank = mp;
        }
        float z_rank = 0.0f;
#pragma loop_unroll(1)
        for (int p = 0; p < 24; ++p) {
            z_rank += p_l[p] * g2m_sexp_tr(p_m[p] - m_rank);
        }

        // 2. Pack 24 rows x 8 lanes into 3 float64 + 3 int64 VRF registers (0 VLM spills!)
        float64 v0, v1, v2;
        int64 i0, i1, i2;
#define TR_PACK_F32(PBASE, VOUT) do { \
            int5 c_ = {0, (PBASE), b, 0, 0}; \
            float64 a_ = v_f32_ld_tnsr_b(c_, part_val); c_[1] = (PBASE) + 1; \
            float64 b_ = v_f32_ld_tnsr_b(c_, part_val); \
            float64 acc_ = v_f32_sel_less_i32_b(pos0, 8, a_, v_f32_mov_group_b(b_, 0xffffffff, 63, 0)); \
            c_[1] = (PBASE) + 2; a_ = v_f32_ld_tnsr_b(c_, part_val); \
            c_[1] = (PBASE) + 3; b_ = v_f32_ld_tnsr_b(c_, part_val); \
            acc_ = v_f32_mov_dual_group_b(v_f32_sel_less_i32_b(pos0, 8, a_, v_f32_mov_group_b(b_, 0xffffffff, 63, 0)), 0xffffffff, 0, 1, MkWr(1, 1), acc_); \
            c_[1] = (PBASE) + 4; a_ = v_f32_ld_tnsr_b(c_, part_val); \
            c_[1] = (PBASE) + 5; b_ = v_f32_ld_tnsr_b(c_, part_val); \
            acc_ = v_f32_mov_dual_group_b(v_f32_sel_less_i32_b(pos0, 8, a_, v_f32_mov_group_b(b_, 0xffffffff, 63, 0)), 0xffffffff, 0, 2, MkWr(1, 1), acc_); \
            c_[1] = (PBASE) + 6; a_ = v_f32_ld_tnsr_b(c_, part_val); \
            c_[1] = (PBASE) + 7; b_ = v_f32_ld_tnsr_b(c_, part_val); \
            (VOUT) = v_f32_mov_dual_group_b(v_f32_sel_less_i32_b(pos0, 8, a_, v_f32_mov_group_b(b_, 0xffffffff, 63, 0)), 0xffffffff, 0, 3, MkWr(1, 1), acc_); \
        } while (0)
#define TR_PACK_I32(PBASE, IOUT) do { \
            int5 c_ = {0, (PBASE), b, 0, 0}; \
            int64 a_ = v_i32_ld_tnsr_b(c_, part_idx); c_[1] = (PBASE) + 1; \
            int64 b_ = v_i32_ld_tnsr_b(c_, part_idx); \
            int64 acc_ = v_i32_sel_less_i32_b(pos0, 8, a_, v_i32_mov_group_b(b_, 0xffffffff, 63, 0)); \
            c_[1] = (PBASE) + 2; a_ = v_i32_ld_tnsr_b(c_, part_idx); \
            c_[1] = (PBASE) + 3; b_ = v_i32_ld_tnsr_b(c_, part_idx); \
            acc_ = v_i32_mov_dual_group_b(v_i32_sel_less_i32_b(pos0, 8, a_, v_i32_mov_group_b(b_, 0xffffffff, 63, 0)), 0xffffffff, 0, 1, MkWr(1, 1), acc_); \
            c_[1] = (PBASE) + 4; a_ = v_i32_ld_tnsr_b(c_, part_idx); \
            c_[1] = (PBASE) + 5; b_ = v_i32_ld_tnsr_b(c_, part_idx); \
            acc_ = v_i32_mov_dual_group_b(v_i32_sel_less_i32_b(pos0, 8, a_, v_i32_mov_group_b(b_, 0xffffffff, 63, 0)), 0xffffffff, 0, 2, MkWr(1, 1), acc_); \
            c_[1] = (PBASE) + 6; a_ = v_i32_ld_tnsr_b(c_, part_idx); \
            c_[1] = (PBASE) + 7; b_ = v_i32_ld_tnsr_b(c_, part_idx); \
            (IOUT) = v_i32_mov_dual_group_b(v_i32_sel_less_i32_b(pos0, 8, a_, v_i32_mov_group_b(b_, 0xffffffff, 63, 0)), 0xffffffff, 0, 3, MkWr(1, 1), acc_); \
        } while (0)
        TR_PACK_F32(0,  v0);
        TR_PACK_F32(8,  v1);
        TR_PACK_F32(16, v2);
        TR_PACK_I32(0,  i0);
        TR_PACK_I32(8,  i1);
        TR_PACK_I32(16, i2);
#undef TR_PACK_F32
#undef TR_PACK_I32

        const int64 ok0 = v_i32_sel_geq_i32_b(i0, 0, v_i32_sel_less_i32_b(i0, 0x7ffffd, 1, 0), 0);
        const int64 ok1 = v_i32_sel_geq_i32_b(i1, 0, v_i32_sel_less_i32_b(i1, 0x7ffffd, 1, 0), 0);
        const int64 ok2 = v_i32_sel_geq_i32_b(i2, 0, v_i32_sel_less_i32_b(i2, 0x7ffffd, 1, 0), 0);
        int64 k0 = v_i32_sel_neq_i32_b(ok0, 0, ((i0 + 2) << 8) | pos0, (int64)0x7fffff00 | pos0);
        int64 k1 = v_i32_sel_neq_i32_b(ok1, 0, ((i1 + 2) << 8) | pos1, (int64)0x7fffff00 | pos1);
        int64 k2 = v_i32_sel_neq_i32_b(ok2, 0, ((i2 + 2) << 8) | pos2, (int64)0x7fffff00 | pos2);

        // 3. Peel n_chunks x 16 global-order winners and emit packed 64-lane row per chunk!
#pragma loop_unroll(1)
        for (int ch = 0; ch < n_chunks; ++ch) {
            float64 row_v = (float64)(-1.0e30f);
            int64 row_i = (int64)(-1);
#pragma loop_unroll(1)
            for (int k_out = 0; k_out < 16; ++k_out) {
                const float64 mx = g2m_max64(v_f32_max_b(v_f32_max_b(v0, v1), v2));
                const int64 e0 = v_i32_sel_eq_f32_b(v0, mx, k0, 0x7fffffff);
                const int64 e1 = v_i32_sel_eq_f32_b(v1, mx, k1, 0x7fffffff);
                const int64 e2 = v_i32_sel_eq_f32_b(v2, mx, k2, 0x7fffffff);
                const int64 bk = g2m_min64_i32(v_i32_min_b(v_i32_min_b(e0, e1), e2));
                const int64 raw_id = v_i32_sel_less_i32_b(bk, 0x7fffff00, (bk >> 8) - 2, -1);
                v0 = v_f32_sel_eq_i32_b(k0, bk, neg_inf, v0);
                v1 = v_f32_sel_eq_i32_b(k1, bk, neg_inf, v1);
                v2 = v_f32_sel_eq_i32_b(k2, bk, neg_inf, v2);
                k0 = v_i32_sel_eq_i32_b(k0, bk, 0x7fffffff, k0);
                k1 = v_i32_sel_eq_i32_b(k1, bk, 0x7fffffff, k1);
                k2 = v_i32_sel_eq_i32_b(k2, bk, 0x7fffffff, k2);
                row_v = v_f32_sel_eq_i32_b(pos0, k_out, mx, row_v);
                row_i = v_i32_sel_eq_i32_b(pos0, 16 + k_out, raw_id, row_i);
            }
            const float zv = (ch == 0) ? z_rank : 0.0f;
            const float mv = (ch == 0) ? m_rank : -1.0e30f;
            row_v = v_f32_sel_eq_i32_b(pos0, 32, (float64)zv, row_v);
            row_v = v_f32_sel_eq_i32_b(pos0, 33, (float64)mv, row_v);
            const int64 is_id_lane = v_i32_sel_geq_i32_b(pos0, 16, v_i32_sel_less_i32_b(pos0, 32, 1, 0), 0);
            const int64 row_out = v_i32_sel_neq_i32_b(is_id_lane, 0, row_i, as_int64(row_v));
            int5 oc = {0, b, ch, 0, 0};
            v_i32_st_tnsr(oc, out_row, row_out);
        }
    }
}
