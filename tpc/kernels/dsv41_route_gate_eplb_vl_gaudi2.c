// DSV4.1f Prefill VL MoE Router with DeepInfer EPLB (E=384 top-6, streaming 0 VLM spills, exact bias_vl select!).
//   Matches official DeepSeek-V4.1-Flash model.py:820-829 + dsv41_route_gate_eplb_gaudi2.c bit-faithfully:
//     s = sqrt(softplus(logits));
//     bias_eff = (vl_mask[t] != 0) ? bias_vl : bias;   // torch.where(image_mask, bias_vl, bias)
//     pick K largest (s + bias_eff) (ties: lower index);
//     w = s[pick] / (sum + 1e-20) * route_scale (1.5)
//     idx_local = EPLB rank-local lookup matching dsv41_route_gate_eplb_gaudi2.c
//
// Tensors (TPC dim 0 fastest):
//   logits    f32 [384, T]
//   bias      f32 [384]
//   bias_vl   f32 [384]
//   vl_mask   i32 [T]          (0 = text token, non-zero = image span token)
//   eplb_lut  i32 [384]        (rank-local packed EPLB mapping for this layer)
//   idx_local i32 [K_top, T]
//   top_w     f32 [K_top, T]
//   idx_glob  i32 [K_top, T]
// Index space: [T]. Params: route_scale (1.5f), k_top (6), e_start, e_count.
#include "g2m_math_gaudi2.h"

#define RGE_ARGMAX_STEP(VA, IA, SA, LA, VB, IB, SB, LB) do { \
    const bool64 wb_ = v_f32_cmp_grt_b((VB), (VA)) | (v_f32_cmp_eq_b((VB), (VA)) & v_i32_cmp_less_b((IB), (IA))); \
    (VA) = v_f32_mov_vb((VB), 0, (VA), wb_, 0); \
    (IA) = v_i32_mov_vb((IB), 0, (IA), wb_, 0); \
    (SA) = v_f32_mov_vb((SB), 0, (SA), wb_, 0); \
    (LA) = v_i32_mov_vb((LB), 0, (LA), wb_, 0); \
} while (0)

void main(tensor logits, tensor bias, tensor bias_vl, tensor vl_mask, tensor eplb_lut,
          tensor idx_local, tensor top_w, tensor idx_glob,
          float route_scale, int k_top, int e_start, int e_count)
{
    const int identity_freeze = (e_start <= -1000000);
    const int home_base = identity_freeze ? (-1000000 - e_start) : 0;
    const int home_cnt = (e_count >= 96) ? 96 : ((e_count >= 48) ? 48 : 16);
    const int decode_coalesce = (!identity_freeze && e_start < 0);
    const int coal_bias = decode_coalesce ? (-e_start - 1) : 0;
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int E = get_dim_size(logits, 0);
    const int NV = E >> 6;
    const int64 lane_i = (int64)read_lane_id_4b_b();

    for (int t = start[0]; t < end[0]; ++t) {
        int5 mc = {t, 0, 0, 0, 0};
        const int is_vl = s_i32_ld_g((__global__ int*)gen_addr(mc, vl_mask));

        int64 out_e = (int64)0, out_lut = (int64)(-1);
        float64 out_w = 0.0f;
        int64 p0 = (int64)(-1), p1 = (int64)(-1), p2 = (int64)(-1), p3 = (int64)(-1), p4 = (int64)(-1);

#pragma loop_unroll(1)
        for (int k = 0; k < k_top; ++k) {
            float64 mv = -3.4e38f;
            int64 mi = (int64)0;
            float64 ms = 0.0f;
            int64 ml = (int64)(-1);

#pragma loop_unroll(1)
            for (int v = 0; v < NV; ++v) {
                const int64 iv = lane_i + (v << 6);
                int5 lc = {v << 6, t, 0, 0, 0};
                int5 bc = {v << 6, 0, 0, 0, 0};
                const float64 lv = v_f32_ld_tnsr_b(lc, logits);
                const float64 sv = g2m_sqrt(g2m_softplus(lv));
                const float64 bv = is_vl ? v_f32_ld_tnsr_b(bc, bias_vl) : v_f32_ld_tnsr_b(bc, bias);
                const int64   lutv = v_i32_ld_tnsr_b(bc, eplb_lut);
                float64 vv = sv + bv;
                if (k > 0) {
                    const bool64 used = v_i32_cmp_eq_b(iv, p0) | v_i32_cmp_eq_b(iv, p1) |
                                        v_i32_cmp_eq_b(iv, p2) | v_i32_cmp_eq_b(iv, p3) |
                                        v_i32_cmp_eq_b(iv, p4);
                    vv = v_f32_mov_vb(-1.0e30f, 0, vv, used, 0);
                }
                const bool64 gt = v_f32_cmp_grt_b(vv, mv);
                mv = v_f32_mov_vb(vv, 0, mv, gt, 0);
                mi = v_i32_mov_vb(iv, 0, mi, gt, 0);
                ms = v_f32_mov_vb(sv, 0, ms, gt, 0);
                ml = v_i32_mov_vb(lutv, 0, ml, gt, 0);
            }

            {
                const float64 vb = v_f32_mov_dual_group_all_b(mv, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
                const int64   ib = v_i32_mov_dual_group_all_b(mi, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
                const float64 sb = v_f32_mov_dual_group_all_b(ms, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
                const int64   lb = v_i32_mov_dual_group_all_b(ml, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
                RGE_ARGMAX_STEP(mv, mi, ms, ml, vb, ib, sb, lb);
            }
            {
                const float64 vb = v_f32_mov_dual_group_all_b(mv, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
                const int64   ib = v_i32_mov_dual_group_all_b(mi, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
                const float64 sb = v_f32_mov_dual_group_all_b(ms, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
                const int64   lb = v_i32_mov_dual_group_all_b(ml, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
                RGE_ARGMAX_STEP(mv, mi, ms, ml, vb, ib, sb, lb);
            }
            {
                const float64 vb = v_f32_mov_group_b(mv, 0xffffffff, 63, 0);
                const int64   ib = v_i32_mov_group_b(mi, 0xffffffff, 63, 0);
                const float64 sb = v_f32_mov_group_b(ms, 0xffffffff, 63, 0);
                const int64   lb = v_i32_mov_group_b(ml, 0xffffffff, 63, 0);
                RGE_ARGMAX_STEP(mv, mi, ms, ml, vb, ib, sb, lb);
            }
            float64 rv = v_f32_shuffle_b(mv, (uchar256)0x80, 0, mv);
            int64   ri = as_int64(v_f32_shuffle_b(as_float64(mi), (uchar256)0x80, 0, as_float64(mi)));
            float64 rs = v_f32_shuffle_b(ms, (uchar256)0x80, 0, ms);
            int64   rl = as_int64(v_f32_shuffle_b(as_float64(ml), (uchar256)0x80, 0, as_float64(ml)));
#pragma loop_unroll(7)
            for (int l = 1; l < 8; ++l) {
                const uchar256 bc = (unsigned char)(0x80 | l);
                const float64 vb = v_f32_shuffle_b(mv, bc, 0, mv);
                const int64   ib = as_int64(v_f32_shuffle_b(as_float64(mi), bc, 0, as_float64(mi)));
                const float64 sb = v_f32_shuffle_b(ms, bc, 0, ms);
                const int64   lb = as_int64(v_f32_shuffle_b(as_float64(ml), bc, 0, as_float64(ml)));
                RGE_ARGMAX_STEP(rv, ri, rs, rl, vb, ib, sb, lb);
            }

            if (k == 0) p0 = ri;
            else if (k == 1) p1 = ri;
            else if (k == 2) p2 = ri;
            else if (k == 3) p3 = ri;
            else if (k == 4) p4 = ri;

            out_e   = v_i32_sel_eq_i32_b(lane_i, k, ri, out_e);
            out_w   = v_f32_sel_eq_i32_b(lane_i, k, rs, out_w);
            out_lut = v_i32_sel_eq_i32_b(lane_i, k, rl, out_lut);
        }

        const float64 wsum = g2m_sum64(v_f32_mov_vb(out_w, 0, 0.0f, v_i32_cmp_less_b(lane_i, k_top), 0)) + 1.0e-20f;
        const float64 wn = out_w * (route_scale * g2m_recip(wsum));
        const int64 ge = out_e;

        int64 loc_final;
        if (identity_freeze) {
            const int64 rel = ge - home_base;
            const bool64 in_home = v_i32_cmp_geq_b(rel, 0) & v_i32_cmp_less_b(rel, home_cnt);
            loc_final = v_i32_mov_vb(rel, 0, -1, in_home, 0);
        } else {
            const int64 entry = out_lut;
            const int64 le    = entry & 0xff;
            const int64 rmask = (entry >> 8) & 3;
            const int64 rord  = (entry >> 12) & 3;
            const int64 t_sel = decode_coalesce ? (ge + coal_bias) : ((int64)t);
            const int64 my_t  = t_sel & rmask;
            const int64 ok_ord = v_i32_sel_eq_i32_b(my_t, rord, le, -1);
            loc_final = v_i32_sel_geq_i32_b(entry, 0, ok_ord, -1);
        }

        int5 oc = {0, t, 0, 0, 0};
        v_i32_st_tnsr_partial(oc, idx_local, loc_final, k_top - 1, 0);
        v_f32_st_tnsr_partial(oc, top_w, wn, k_top - 1, 0);
        v_i32_st_tnsr_partial(oc, idx_glob, ge, k_top - 1, 0);
    }
#undef RGE_ARGMAX_STEP
}
