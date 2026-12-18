// DFly2-B6 24-TPC Sparse Candidate LM Head Rescoring + On-Device Argmax -> prev_tok / out_toks!
// Replaces 580 us full-vocab MME lm_head per slot with ~15-30 us exact F32 dot product over K_cand in {256, 512}!
// Also provides mode == 1 (1 TPC/stream, ~2 us) to reduce 24 partial argmaxes ON DEVICE and write directly into
// prev_tok[b] (feeding next slot with ZERO host sync!) AND out_toks[b*5 + slot_s] (works for full lm_head too!).
//
// Tensors (TPC dim 0 fastest):
//   h_corr   bf16 [5120, B]
//   head_w   bf16 [5120, 129280]
//   cand_ids i32  [K_cand, 5, B]
//   part_val f32  [64, 24, B]
//   part_idx i32  [64, 24, B]
//   prev_tok i32  [B]
//   out_toks i32  [5 * B]
// Index space:
//   mode == 0 (rescore + local argmax): [24 * B]
//   mode == 1 (24-way reduce on device): [B]
// Params: slot_s (0..4), mode (0 or 1).
#include "g2m_math_gaudi2.h"

__local__ bfloat128 h_loc[40];
__local__ float loc_v[192];
__local__ int loc_i[192];

static inline float g2m_sexp_lm(float x) {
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

void main(tensor h_corr, tensor head_w, tensor cand_ids, tensor part_val, tensor part_idx,
          tensor prev_tok, tensor out_toks, int slot_s, int mode)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    if (mode == 1) {
        for (int b = start[0]; b < end[0]; ++b) {
            float best_v = -1.0e30f;
            int best_i = 0;
            for (int p = 0; p < 24; ++p) {
                int5 vc = {0, p, b, 0, 0};
                const float v = s_f32_ld_g((__global__ float*)gen_addr(vc, part_val));
                const int id = s_i32_ld_g((__global__ int*)gen_addr(vc, part_idx));
                if (v > best_v || (v == best_v && id < best_i)) {
                    best_v = v;
                    best_i = id;
                }
            }
            int5 pc = {b, 0, 0, 0, 0};
            v_i32_st_tnsr_partial(pc, prev_tok, (int64)best_i, 0, 0);
            int5 oc = {b * 5 + slot_s, 0, 0, 0, 0};
            v_i32_st_tnsr_partial(oc, out_toks, (int64)best_i, 0, 0);
        }
        return;
    }

    // TP4 Mode 3: 24->1 local reduction per token b -> writes (best_v, best_i) to out[0..1, b] in F32[64, T]
    // (Uses out_toks as tp4_ag_part f32[64, T] so a single 256B*T HCL AllGather carries both val and idx!)
    if (mode == 3) {
        for (int b = start[0]; b < end[0]; ++b) {
            float best_v = -1.0e30f;
            int best_i = 0x7fffffff;
            for (int p = 0; p < 24; ++p) {
                int5 vc = {0, p, b, 0, 0};
                const float v = s_f32_ld_g((__global__ float*)gen_addr(vc, part_val));
                const int id = s_i32_ld_g((__global__ int*)gen_addr(vc, part_idx));
                if (v > best_v || (v == best_v && id < best_i)) {
                    best_v = v;
                    best_i = id;
                }
            }
            int5 o0 = {0, b, 0, 0, 0};
            int5 o1 = {1, b, 0, 0, 0};
            v_f32_st_tnsr_partial(o0, out_toks, (float64)best_v, 0, 0);
            v_i32_st_tnsr_partial(o1, out_toks, (int64)best_i, 0, 0);
        }
        return;
    }

    // TP4 Mode 4: 4->1 global reduction over gathered tp4_ag_recv f32[64, T_stride, 4] (passed via part_val).
    // If slot_s >= 0: Markov mode (T_loc=1, slot=slot_s): writes prev_tok[b] AND out_toks[b*5 + slot_s] (B = end/start).
    // Wait: if batched or T tokens: T_stride = get_dim_size(part_val, 1), and when slot_s < 0: out_toks[b] = best_i.
    if (mode == 4) {
        for (int b = start[0]; b < end[0]; ++b) {
            float best_v = -1.0e30f;
            int best_i = 0x7fffffff;
            for (int r = 0; r < 4; ++r) {
                int5 c0 = {0, b, r, 0, 0};
                int5 c1 = {1, b, r, 0, 0};
                const float v = s_f32_ld_g((__global__ float*)gen_addr(c0, part_val));
                const int id = s_i32_ld_g((__global__ int*)gen_addr(c1, part_val));
                if (v > best_v || (v == best_v && id < best_i)) {
                    best_v = v;
                    best_i = id;
                }
            }
            if (slot_s >= 0) {
                int5 pc = {b, 0, 0, 0, 0};
                v_i32_st_tnsr_partial(pc, prev_tok, (int64)best_i, 0, 0);
                int5 oc = {b * 5 + slot_s, 0, 0, 0, 0};
                v_i32_st_tnsr_partial(oc, out_toks, (int64)best_i, 0, 0);
            } else {
                int5 oc = {b, 0, 0, 0, 0};
                v_i32_st_tnsr_partial(oc, out_toks, (int64)best_i, 0, 0);
            }
        }
        return;
    }

    // TP4 Mode 5 (Phase 6 W1.2 Topic 6A): Pure-VPU 3-register Top-48 selection from 24*8=192 candidates!
    // Exact bit-for-bit match to selection sort (largest value, smallest id tie-break), ~4 us vs 174 us!
    // Writes 48 values to out_toks[0..7, p=0..5] and 48 IDs to out_toks[32..39, p=0..5] (1536 B contiguous!).
    if (mode == 5) {
        const int64 pos0 = (int64)read_lane_id_4b_b();
        const int64 pos1 = pos0 + 64;
        const int64 pos2 = pos0 + 128;

        // Pack 24 rows x 8 lanes into 3 float64 + 3 int64 registers (0 VLM spills!)
        float64 v0, v1, v2;
        int64 i0, i1, i2;
#define M5_PACK8(PBASE, VOUT, IOUT) do { \
            int5 c_ = {0, (PBASE), 0, 0, 0}; \
            const float64 r0_ = v_f32_ld_tnsr_b(c_, part_val); const int64 j0_ = v_i32_ld_tnsr_b(c_, part_idx); c_[1] = (PBASE) + 1; \
            const float64 r1_ = v_f32_ld_tnsr_b(c_, part_val); const int64 j1_ = v_i32_ld_tnsr_b(c_, part_idx); c_[1] = (PBASE) + 2; \
            const float64 r2_ = v_f32_ld_tnsr_b(c_, part_val); const int64 j2_ = v_i32_ld_tnsr_b(c_, part_idx); c_[1] = (PBASE) + 3; \
            const float64 r3_ = v_f32_ld_tnsr_b(c_, part_val); const int64 j3_ = v_i32_ld_tnsr_b(c_, part_idx); c_[1] = (PBASE) + 4; \
            const float64 r4_ = v_f32_ld_tnsr_b(c_, part_val); const int64 j4_ = v_i32_ld_tnsr_b(c_, part_idx); c_[1] = (PBASE) + 5; \
            const float64 r5_ = v_f32_ld_tnsr_b(c_, part_val); const int64 j5_ = v_i32_ld_tnsr_b(c_, part_idx); c_[1] = (PBASE) + 6; \
            const float64 r6_ = v_f32_ld_tnsr_b(c_, part_val); const int64 j6_ = v_i32_ld_tnsr_b(c_, part_idx); c_[1] = (PBASE) + 7; \
            const float64 r7_ = v_f32_ld_tnsr_b(c_, part_val); const int64 j7_ = v_i32_ld_tnsr_b(c_, part_idx); \
            const float64 vd0_ = v_f32_sel_less_i32_b(pos0, 8, r0_, v_f32_mov_group_b(r1_, 0xffffffff, 63, 0)); \
            const float64 vd1_ = v_f32_sel_less_i32_b(pos0, 8, r2_, v_f32_mov_group_b(r3_, 0xffffffff, 63, 0)); \
            const float64 vd2_ = v_f32_sel_less_i32_b(pos0, 8, r4_, v_f32_mov_group_b(r5_, 0xffffffff, 63, 0)); \
            const float64 vd3_ = v_f32_sel_less_i32_b(pos0, 8, r6_, v_f32_mov_group_b(r7_, 0xffffffff, 63, 0)); \
            float64 va_ = v_f32_mov_dual_group_b(vd1_, 0xffffffff, 0, 1, MkWr(1, 1), vd0_); \
            va_ = v_f32_mov_dual_group_b(vd2_, 0xffffffff, 0, 2, MkWr(1, 1), va_); \
            (VOUT) = v_f32_mov_dual_group_b(vd3_, 0xffffffff, 0, 3, MkWr(1, 1), va_); \
            const int64 id0_ = v_i32_sel_less_i32_b(pos0, 8, j0_, v_i32_mov_group_b(j1_, 0xffffffff, 63, 0)); \
            const int64 id1_ = v_i32_sel_less_i32_b(pos0, 8, j2_, v_i32_mov_group_b(j3_, 0xffffffff, 63, 0)); \
            const int64 id2_ = v_i32_sel_less_i32_b(pos0, 8, j4_, v_i32_mov_group_b(j5_, 0xffffffff, 63, 0)); \
            const int64 id3_ = v_i32_sel_less_i32_b(pos0, 8, j6_, v_i32_mov_group_b(j7_, 0xffffffff, 63, 0)); \
            int64 ia_ = v_i32_mov_dual_group_b(id1_, 0xffffffff, 0, 1, MkWr(1, 1), id0_); \
            ia_ = v_i32_mov_dual_group_b(id2_, 0xffffffff, 0, 2, MkWr(1, 1), ia_); \
            (IOUT) = v_i32_mov_dual_group_b(id3_, 0xffffffff, 0, 3, MkWr(1, 1), ia_); \
        } while (0)
        M5_PACK8(0,  v0, i0);
        M5_PACK8(8,  v1, i1);
        M5_PACK8(16, v2, i2);
#undef M5_PACK8

        // Unique tie-break keys preserving signed `ij < bi` for id in [-1, 0x7ffffd); clamp out-of-range
        // sentinels (e.g. 0x7fffffff) to 0x7fffff00|pos so `(id + 2) << 8` never overflows signed int32.
        const int64 ok0 = v_i32_sel_geq_i32_b(i0, -1, v_i32_sel_less_i32_b(i0, 0x7ffffd, 1, 0), 0);
        const int64 ok1 = v_i32_sel_geq_i32_b(i1, -1, v_i32_sel_less_i32_b(i1, 0x7ffffd, 1, 0), 0);
        const int64 ok2 = v_i32_sel_geq_i32_b(i2, -1, v_i32_sel_less_i32_b(i2, 0x7ffffd, 1, 0), 0);
        int64 k0 = v_i32_sel_neq_i32_b(ok0, 0, ((i0 + 2) << 8) | pos0, (int64)0x7fffff00 | pos0);
        int64 k1 = v_i32_sel_neq_i32_b(ok1, 0, ((i1 + 2) << 8) | pos1, (int64)0x7fffff00 | pos1);
        int64 k2 = v_i32_sel_neq_i32_b(ok2, 0, ((i2 + 2) << 8) | pos2, (int64)0x7fffff00 | pos2);
        const float64 neg_inf = as_float64((int64)0xff800000);

#pragma loop_unroll(1)
        for (int p_out = 0; p_out < 6; ++p_out) {
            float64 row_v = (float64)0.0f;
            int64 row_i = (int64)0;
#pragma loop_unroll(1)
            for (int k_out = 0; k_out < 8; ++k_out) {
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
                row_i = v_i32_sel_eq_i32_b(pos0, 32 + k_out, raw_id, row_i);
            }
            const int64 row_out = v_i32_sel_less_i32_b(pos0, 32, as_int64(row_v), row_i);
            int5 oc = {0, p_out, 0, 0, 0};
            v_i32_st_tnsr(oc, out_toks, row_out);
        }
        return;
    }

    // TP4 Mode 6: 24->1 local top-2 + exact rescaled Z_rank reduction for Adaptive Tree Step 0!
    // Writes [bv1, bi1, bv2, bi2, Z_rank] into out_toks[0..4, b] (tp4_ag_part, same 256B AllGather!).
    if (mode == 6) {
        for (int b = start[0]; b < end[0]; ++b) {
            float bv1 = -1.0e30f, bv2 = -1.0e30f;
            int bi1 = 0x7fffffff, bi2 = 0x7fffffff;
            for (int p = 0; p < 24; ++p) {
                int5 c0 = {0, p, b, 0, 0}, c1 = {1, p, b, 0, 0}, c2 = {2, p, b, 0, 0};
                const float v1 = s_f32_ld_g((__global__ float*)gen_addr(c0, part_val));
                const int   i1 = s_i32_ld_g((__global__ int*)gen_addr(c0, part_idx));
                const float v2 = s_f32_ld_g((__global__ float*)gen_addr(c1, part_val));
                const int   i2 = s_i32_ld_g((__global__ int*)gen_addr(c1, part_idx));
                const float lp = s_f32_ld_g((__global__ float*)gen_addr(c2, part_val));
                loc_v[p] = v1;
                loc_v[24 + p] = lp;
                if (v1 > bv1 || (v1 == bv1 && i1 < bi1)) {
                    bv2 = bv1; bi2 = bi1;
                    bv1 = v1;  bi1 = i1;
                } else if (i1 != bi1 && (v1 > bv2 || (v1 == bv2 && i1 < bi2))) {
                    bv2 = v1;  bi2 = i1;
                }
                if (i2 != bi1 && (v2 > bv2 || (v2 == bv2 && i2 < bi2))) {
                    bv2 = v2;  bi2 = i2;
                }
            }
            float z_rank = 0.0f;
            for (int p = 0; p < 24; ++p) {
                z_rank += loc_v[24 + p] * g2m_sexp_lm(loc_v[p] - bv1);
            }
            int5 o0 = {0, b, 0, 0, 0}, o1 = {1, b, 0, 0, 0}, o2 = {2, b, 0, 0, 0};
            int5 o3 = {3, b, 0, 0, 0}, o4 = {4, b, 0, 0, 0};
            v_f32_st_tnsr_partial(o0, out_toks, (float64)bv1, 0, 0);
            v_i32_st_tnsr_partial(o1, out_toks, (int64)bi1, 0, 0);
            v_f32_st_tnsr_partial(o2, out_toks, (float64)bv2, 0, 0);
            v_i32_st_tnsr_partial(o3, out_toks, (int64)bi2, 0, 0);
            v_f32_st_tnsr_partial(o4, out_toks, (float64)z_rank, 0, 0);
        }
        return;
    }

    // TP4 Mode 7: Tree-aware 4->1 global reduction over tp4_ag_recv f32[64, 1, 4] (C1 B=1).
    //   slot_s == 0: global top-2 + exact p1/p2 -> adaptive is_tree decision -> out_toks[0]=rA, [3]=rB, [5]=is_tree.
    //   slot_s == 1: linear/branch-A a1 -> out_toks[1], prev_tok[0]=a1.
    //   slot_s == 2: linear/branch-A a2 -> out_toks[2]; if is_tree, prev_tok[0]=rB & part_idx[63,0,0]=1!
    //   slot_s == 3: if is_tree -> b1 written to out_toks[4] (keeping out_toks[3]=rB); else a3 -> out_toks[3].
    //   slot_s == 4: if is_tree -> no-op (keeps out_toks[4]=b1); else a4 -> out_toks[4].
    if (mode == 7) {
        const int nr_raw = get_dim_size(part_val, 2);
        const int nr = (nr_raw > 4) ? 4 : nr_raw;
        if (slot_s == 0) {
            float gv1 = -1.0e30f, gv2 = -1.0e30f;
            int gi1 = 0x7fffffff, gi2 = 0x7fffffff;
            float rv1[4], rz[4];
            for (int r = 0; r < nr; ++r) {
                int5 c0 = {0, 0, r, 0, 0}, c1 = {1, 0, r, 0, 0}, c2 = {2, 0, r, 0, 0};
                int5 c3 = {3, 0, r, 0, 0}, c4 = {4, 0, r, 0, 0};
                const float v1 = s_f32_ld_g((__global__ float*)gen_addr(c0, part_val));
                const int   i1 = s_i32_ld_g((__global__ int*)gen_addr(c1, part_val));
                const float v2 = s_f32_ld_g((__global__ float*)gen_addr(c2, part_val));
                const int   i2 = s_i32_ld_g((__global__ int*)gen_addr(c3, part_val));
                rv1[r] = v1;
                rz[r] = s_f32_ld_g((__global__ float*)gen_addr(c4, part_val));
                if (v1 > gv1 || (v1 == gv1 && i1 < gi1)) {
                    gv2 = gv1; gi2 = gi1;
                    gv1 = v1;  gi1 = i1;
                } else if (i1 != gi1 && (v1 > gv2 || (v1 == gv2 && i1 < gi2))) {
                    gv2 = v1;  gi2 = i1;
                }
                if (i2 != gi1 && (v2 > gv2 || (v2 == gv2 && i2 < gi2))) {
                    gv2 = v2;  gi2 = i2;
                }
            }
            float z_tot = 0.0f;
            for (int r = 0; r < nr; ++r) z_tot += rz[r] * g2m_sexp_lm(rv1[r] - gv1);
            const float p1 = (z_tot > 0.0f) ? g2m_srecip(z_tot) : 1.0f;
            const float p2 = g2m_sexp_lm(gv2 - gv1) * p1;

            int5 oc6 = {6, 0, 0, 0, 0}, oc7 = {7, 0, 0, 0, 0}, oc8 = {8, 0, 0, 0, 0}, oc9 = {9, 0, 0, 0, 0};
            const int allow_tree = s_i32_ld_g((__global__ int*)gen_addr(oc6, out_toks));
            const float max_p1 = s_f32_ld_g((__global__ float*)gen_addr(oc7, out_toks));
            const float min_p2 = s_f32_ld_g((__global__ float*)gen_addr(oc8, out_toks));
            const float min_rat = s_f32_ld_g((__global__ float*)gen_addr(oc9, out_toks));
            int is_tree = 0;
            if (gi2 >= 0 && gi2 != gi1 && gi2 != 0x7fffffff) {
                if (allow_tree == 2) {
                    is_tree = 1;
                } else if (allow_tree == 1) {
                    is_tree = (p1 < max_p1) && (p2 >= min_p2) && (p2 > min_rat * p1);
                }
            }
            int5 pc = {0, 0, 0, 0, 0}, oc0 = {0, 0, 0, 0, 0}, oc3 = {3, 0, 0, 0, 0}, oc5 = {5, 0, 0, 0, 0};
            int5 fc = {63, 0, 0, 0, 0};
            v_i32_st_tnsr_partial(pc, prev_tok, (int64)gi1, 0, 0);
            v_i32_st_tnsr_partial(oc0, out_toks, (int64)gi1, 0, 0);
            v_i32_st_tnsr_partial(oc3, out_toks, (int64)gi2, 0, 0);
            v_i32_st_tnsr_partial(oc5, out_toks, (int64)is_tree, 0, 0);
            v_i32_st_tnsr_partial(fc, part_idx, (int64)is_tree, 0, 0);
            return;
        }
        int5 oc5 = {5, 0, 0, 0, 0};
        const int is_tree = s_i32_ld_g((__global__ int*)gen_addr(oc5, out_toks));
        if (slot_s == 4 && is_tree != 0) return;

        float best_v = -1.0e30f;
        int best_i = 0x7fffffff;
        for (int r = 0; r < nr; ++r) {
            int5 c0 = {0, 0, r, 0, 0}, c1 = {1, 0, r, 0, 0};
            const float v = s_f32_ld_g((__global__ float*)gen_addr(c0, part_val));
            const int id = s_i32_ld_g((__global__ int*)gen_addr(c1, part_val));
            if (v > best_v || (v == best_v && id < best_i)) {
                best_v = v;
                best_i = id;
            }
        }
        const int dst_slot = (slot_s == 3 && is_tree != 0) ? 4 : slot_s;
        int5 oc = {dst_slot, 0, 0, 0, 0};
        v_i32_st_tnsr_partial(oc, out_toks, (int64)best_i, 0, 0);
        int next_prev = best_i;
        if (slot_s == 2 && is_tree != 0) {
            int5 oc3 = {3, 0, 0, 0, 0};
            next_prev = s_i32_ld_g((__global__ int*)gen_addr(oc3, out_toks));
        }
        int5 pc = {0, 0, 0, 0, 0};
        v_i32_st_tnsr_partial(pc, prev_tok, (int64)next_prev, 0, 0);
        if (slot_s == 2) {
            int5 fc = {63, 0, 0, 0, 0};
            v_i32_st_tnsr_partial(fc, part_idx, (int64)is_tree, 0, 0);
        }
        return;
    }

    const int K_cand = get_dim_size(cand_ids, 0);
    int loaded_b = -1;

    if (mode == 2) {
        // FP8_143 (U8, uniform positive scale=32) candidate rescoring: 2x fewer HBM bytes & loads!
        for (int pp = start[0]; pp < end[0]; ++pp) {
            const int b = pp / 24;
            const int p = pp - b * 24;
            if (b != loaded_b) {
                int5 hc0 = {0, b, 0, 0, 0};
                int5 hc1 = {128, b, 0, 0, 0};
                for (int k = 0; k < 20; ++k) {
                    const int d0 = k << 8;
                    hc0[0] = d0;
                    hc1[0] = d0 + 128;
                    const float64_pair_t ha = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc0, h_corr, SW_L0CS));
                    const float64_pair_t hb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc1, h_corr, SW_L0CS));
                    h_loc[2 * k]     = v_convert_f32_to_bf16_all_b(g2m_nat_to_eo(ha.v1, hb.v1));
                    h_loc[2 * k + 1] = v_convert_f32_to_bf16_all_b(g2m_nat_to_eo(ha.v2, hb.v2));
                }
                loaded_b = b;
            }

            const int c_beg = (K_cand * p) / 24;
            const int c_end = (K_cand * (p + 1)) / 24;
            float64 bv = (float64)(-1.0e30f);
            int64 bi = (int64)0x7fffffff;

#pragma loop_unroll(1)
            for (int c = c_beg; c < c_end; ++c) {
                int5 cc = {c, slot_s, b, 0, 0};
                const int tid = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_ids));
                float128 a0 = {0}, a1 = {0};
                int5 wc = {0, tid, 0, 0, 0};
                wc[0] = 0;   uchar256 w0 = v_u8_ld_tnsr_b(wc, head_w, SW_L0CS);
                wc[0] = 256; uchar256 w1 = v_u8_ld_tnsr_b(wc, head_w, SW_L0CS);
#pragma loop_unroll(1)
                for (int k = 0; k < 18; k += 2) {
                    wc[0] = (k + 2) << 8; const uchar256 wn0 = v_u8_ld_tnsr_b(wc, head_w, SW_L0CS);
                    wc[0] = (k + 3) << 8; const uchar256 wn1 = v_u8_ld_tnsr_b(wc, head_w, SW_L0CS);
                    const bfloat128_pair_t p0 = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w0));
                    const bfloat128_pair_t p1 = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w1));
                    a0 = v_bf16_mac_acc32_b(h_loc[2 * k],     p0.v1, a0, 0);
                    a1 = v_bf16_mac_acc32_b(h_loc[2 * k + 1], p0.v2, a1, 0);
                    a0 = v_bf16_mac_acc32_b(h_loc[2 * k + 2], p1.v1, a0, 0);
                    a1 = v_bf16_mac_acc32_b(h_loc[2 * k + 3], p1.v2, a1, 0);
                    w0 = wn0;
                    w1 = wn1;
                }
                const bfloat128_pair_t p0 = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w0));
                const bfloat128_pair_t p1 = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w1));
                a0 = v_bf16_mac_acc32_b(h_loc[36], p0.v1, a0, 0);
                a1 = v_bf16_mac_acc32_b(h_loc[37], p0.v2, a1, 0);
                a0 = v_bf16_mac_acc32_b(h_loc[38], p1.v1, a0, 0);
                a1 = v_bf16_mac_acc32_b(h_loc[39], p1.v2, a1, 0);

                const float64 sc = g2m_sum64((a0.v1 + a1.v1) + (a0.v2 + a1.v2));
                const int64 tid_v = (int64)tid;
                const float64 ov = bv;
                bv = v_f32_sel_grt_f32_b(sc, ov, sc, ov);
                bi = v_i32_sel_grt_f32_b(sc, ov, tid_v, bi);
            }

            int5 oc = {0, p, b, 0, 0};
            v_f32_st_tnsr(oc, part_val, bv);
            v_i32_st_tnsr(oc, part_idx, bi);
        }
        return;
    }

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int b = pp / 24;
        const int p = pp - b * 24;
        if (b != loaded_b) {
            int5 hc = {0, b, 0, 0, 0};
            for (int k = 0; k < 40; ++k) {
                hc[0] = k << 7;
                h_loc[k] = v_bf16_ld_tnsr_b(hc, h_corr, SW_L0CS);
            }
            loaded_b = b;
        }

        const int c_beg = (K_cand * p) / 24;
        const int c_end = (K_cand * (p + 1)) / 24;
        float64 bv = (float64)(-1.0e30f);
        int64 bi = (int64)0x7fffffff;

#pragma loop_unroll(1)
        for (int c = c_beg; c < c_end; ++c) {
            int5 cc = {c, slot_s, b, 0, 0};
            const int tid = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_ids));
            float128 a0 = {0}, a1 = {0};
            int5 wc = {0, tid, 0, 0, 0};
            wc[0] = 0;   bfloat128 w0 = v_bf16_ld_tnsr_b(wc, head_w, SW_L0CS);
            wc[0] = 128; bfloat128 w1 = v_bf16_ld_tnsr_b(wc, head_w, SW_L0CS);
#pragma loop_unroll(1)
            for (int k = 0; k < 38; k += 2) {
                wc[0] = (k + 2) << 7; const bfloat128 wn0 = v_bf16_ld_tnsr_b(wc, head_w, SW_L0CS);
                wc[0] = (k + 3) << 7; const bfloat128 wn1 = v_bf16_ld_tnsr_b(wc, head_w, SW_L0CS);
                a0 = v_bf16_mac_acc32_b(h_loc[k],     w0, a0, 0);
                a1 = v_bf16_mac_acc32_b(h_loc[k + 1], w1, a1, 0);
                w0 = wn0;
                w1 = wn1;
            }
            a0 = v_bf16_mac_acc32_b(h_loc[38], w0, a0, 0);
            a1 = v_bf16_mac_acc32_b(h_loc[39], w1, a1, 0);

            const float64 sc = g2m_sum64((a0.v1 + a1.v1) + (a0.v2 + a1.v2));
            const int64 tid_v = (int64)tid;
            const float64 ov = bv;
            bv = v_f32_sel_grt_f32_b(sc, ov, sc, ov);
            bi = v_i32_sel_grt_f32_b(sc, ov, tid_v, bi);
        }

        int5 oc = {0, p, b, 0, 0};
        v_f32_st_tnsr(oc, part_val, bv);
        v_i32_st_tnsr(oc, part_idx, bi);
    }
}
