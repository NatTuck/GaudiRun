// DSV4.1f Fused wkv FP8_143 Rescale (optional Hi+Lo) + Window KV RMSNorm + Forward RoPE [384..511]
// + Physical MXFP8 (528 B/row: 512B E4M3FN + 16B UE8M0) Commit (0 VLM spills!).
//
// Tensors (TPC dim 0 fastest):
//   kv_cur     bf16 [512, hm * T]
//   c_scale    f32  [512]
//   x_scale    f32  [64, T]
//   norm_w     bf16 [512]
//   cos_tab    f32  [64, max_pos]
//   sin_tab    f32  [64, max_pos]
//   pos_buf    i32  [1 or T]
//   cache_data u8   [512, mod_cap, UB]
//   cache_sc   u8   [16,  mod_cap, UB]
// Index space: [T]. Params: eps (1e-20f), mod_cap (kWinCap), use_hilo (0 or 1).
// KV-ABI v2: slot_fold = K | (slot_base << 8) | (t0 << 16). 0 = legacy dims-derived slot (bit-identical to v1);
//   != 0 -> kv_b = slot_base + (K > 0 ? (t0 + t) / K : 0); tree detection only for legacy single-slot or K == 6 && t0 == 0.
#include "g2m_math_gaudi2.h"
#include "dsv41_compact_kv_pack_gaudi2.h"

void main(tensor kv_cur, tensor c_scale, tensor x_scale, tensor norm_w,
          tensor cos_tab, tensor sin_tab, tensor pos_buf, tensor cache_data, tensor cache_sc,
          float eps, int mod_cap, int use_hilo, int slot_fold)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const float inv_d = 1.0f / 512.0f;

    const uint64 lanes = read_lane_id_4b_b();
    const uint64 ul = lanes & 7;
    const uint64 g1_bit = (lanes & 8) << 2;
    const uint64 u1 = ((ul ^ 1) | g1_bit | 0x80) * 0x01010101;
    const uint64 u2 = ((ul ^ 2) | g1_bit | 0x80) * 0x01010101;
    const uint64 u4 = ((ul ^ 4) | g1_bit | 0x80) * 0x01010101;
    const uchar256 sh1 = *((uchar256*)&u1);
    const uchar256 sh2 = *((uchar256*)&u2);
    const uchar256 sh4 = *((uchar256*)&u4);

    const int multi_pos = (get_dim_size(pos_buf, 0) > 1);
    const int n_kv_slots = get_dim_size(cache_data, 2);
    const int multi_kv = (slot_fold == 0) && (n_kv_slots > 1);
    const int src_T = get_dim_size(kv_cur, 1);
    const int T = use_hilo ? (src_T >> 1) : src_T;
    const int k_per_slot = multi_kv ? g2m_legacy_k_per_slot(T, n_kv_slots) : 1;
    const int tree_ok = (slot_fold == 0) ? !multi_kv : (((unsigned int)slot_fold & 0xffff00ffu) == 6u);
    int5 p0c = {0, 0, 0, 0, 0};
    const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(p0c, pos_buf));
    const int base_pos = multi_pos ? 0 : pos0;
    int is_tree = (multi_pos && g2m_pos_is_gen_tree(pos_buf)) ? 1 : 0;
    const int is_mtree = (!is_tree && multi_pos && g2m_pos_is_multi_tree(pos_buf)) ? 1 : 0;
    if (!is_tree && !is_mtree && multi_pos && tree_ok && T == 6) {
        int5 p1c = {1, 0, 0, 0, 0};
        int5 p4c = {4, 0, 0, 0, 0};
        is_tree = (s_i32_ld_g((__global__ int*)gen_addr(p1c, pos_buf)) == pos0 + 1) &&
                  (s_i32_ld_g((__global__ int*)gen_addr(p4c, pos_buf)) == pos0 + 1);
    }

    int5 wc = {0, 0, 0, 0, 0};
    const bfloat128 w0 = v_bf16_ld_tnsr_b(wc, norm_w); wc[0] = 128;
    const bfloat128 w1 = v_bf16_ld_tnsr_b(wc, norm_w); wc[0] = 256;
    const bfloat128 w2 = v_bf16_ld_tnsr_b(wc, norm_w); wc[0] = 384;
    const bfloat128 w3 = v_bf16_ld_tnsr_b(wc, norm_w);

    for (int t = start[0]; t < end[0]; ++t) {
        int pos;
        if (multi_pos) {
            int5 pc = {t, 0, 0, 0, 0};
            pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            if (pos < 0) continue;
        } else {
            pos = base_pos + t;
        }

        int5 sxc = {0, t, 0, 0, 0};
        const float64 sx = (float64)s_f32_ld_g((__global__ float*)gen_addr(sxc, x_scale));

#define LOAD_KV_TILE(D0, DST) do { \
            int5 ic_ = {(D0), t, 0, 0, 0}; \
            float64_pair_t f_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic_, kv_cur, SW_L0CS)); \
            if (use_hilo) { \
                int5 il_ = {(D0), T + t, 0, 0, 0}; \
                const float64_pair_t fl_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(il_, kv_cur, SW_L0CS)); \
                f_.v1 = v_f32_mac_b(fl_.v1, 0.0625f, f_.v1); \
                f_.v2 = v_f32_mac_b(fl_.v2, 0.0625f, f_.v2); \
            } \
            int5 cs0_ = {(D0), 0, 0, 0, 0}; \
            int5 cs1_ = {(D0) + 64, 0, 0, 0, 0}; \
            f_.v1 *= (v_f32_ld_tnsr_b(cs0_, c_scale, SW_L0CS) * sx); \
            f_.v2 *= (v_f32_ld_tnsr_b(cs1_, c_scale, SW_L0CS) * sx); \
            (DST) = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(f_)); \
        } while (0)

        float64_pair_t f0, f1, f2, f3;
        LOAD_KV_TILE(0,   f0);
        LOAD_KV_TILE(128, f1);
        LOAD_KV_TILE(256, f2);
        LOAD_KV_TILE(384, f3);
#undef LOAD_KV_TILE

        float64 ss0 = f0.v1 * f0.v1;
        float64 ss1 = f0.v2 * f0.v2;
        ss0 = v_f32_mac_b(f1.v1, f1.v1, ss0); ss1 = v_f32_mac_b(f1.v2, f1.v2, ss1);
        ss0 = v_f32_mac_b(f2.v1, f2.v1, ss0); ss1 = v_f32_mac_b(f2.v2, f2.v2, ss1);
        ss0 = v_f32_mac_b(f3.v1, f3.v1, ss0); ss1 = v_f32_mac_b(f3.v2, f3.v2, ss1);
        const float64 r = g2m_rsqrt(g2m_sum64(ss0 + ss1) * inv_d + eps);

        int wpos = is_tree ? (pos0 + t) : pos;
        if (is_mtree) {
            const int bm = g2m_div_k_fold(t, 6);
            if ((g2m_mtree_hdr(pos_buf, bm) & 1) != 0) {
                wpos = g2m_mtree_pos0(pos_buf, bm) + (t - bm * 6);
            }
        }
        const int slot = g2m_mod_cap(wpos, mod_cap);
        const int kv_b = g2m_resolve_kv_b(t, multi_kv, k_per_slot, slot_fold);
        int5 oc = {0, slot, kv_b, 0, 0};

        int64 eb0, eb1, eb2, eb3;
        {
            int64 pr0, pr1;
            {
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(w0);
                float64_pair_t op; op.v1 = (f0.v1 * r) * wf.v1; op.v2 = (f0.v2 * r) * wf.v2;
                const bfloat128 y0 = v_convert_f32_to_bf16_all_b(op);
                G2M_PACK_SWA_TILE_BF16(y0, sh1, sh2, sh4, eb0, pr0);
            }
            {
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(w1);
                float64_pair_t op; op.v1 = (f1.v1 * r) * wf.v1; op.v2 = (f1.v2 * r) * wf.v2;
                const bfloat128 y1 = v_convert_f32_to_bf16_all_b(op);
                G2M_PACK_SWA_TILE_BF16(y1, sh1, sh2, sh4, eb1, pr1);
            }
            G2M_STORE_SWA_PAIR_U8(oc, cache_data, pr0, pr1);
        }
        {
            int64 pr2, pr3;
            {
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(w2);
                float64_pair_t op; op.v1 = (f2.v1 * r) * wf.v1; op.v2 = (f2.v2 * r) * wf.v2;
                const bfloat128 y2 = v_convert_f32_to_bf16_all_b(op);
                G2M_PACK_SWA_TILE_BF16(y2, sh1, sh2, sh4, eb2, pr2);
            }
            {
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(w3);
                float64_pair_t op; op.v1 = (f3.v1 * r) * wf.v1; op.v2 = (f3.v2 * r) * wf.v2;
                const float64_pair_t p = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(op));
                float64 c, s;
                G2M_LOAD_ROPE_CS(cos_tab, sin_tab, pos, c, s);
                float64_pair_t yr;
                yr.v1 = v_f32_mac_b(-p.v2, s, p.v1 * c);
                yr.v2 = v_f32_mac_b(p.v1, s, p.v2 * c);
                const bfloat128 y3 = v_convert_f32_to_bf16_all_b(yr);
                G2M_PACK_SWA_TILE_BF16(y3, sh1, sh2, sh4, eb3, pr3);
            }
            oc[0] = 256;
            G2M_STORE_SWA_PAIR_U8(oc, cache_data, pr2, pr3);
        }
        oc[0] = 0;
        G2M_STORE_SWA_SC16_U8(oc, cache_sc, eb0, eb1, eb2, eb3);
    }
}
