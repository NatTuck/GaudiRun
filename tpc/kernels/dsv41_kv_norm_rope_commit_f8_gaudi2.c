// DSV4.1f Fused wkv FP8_143 Rescale (optional Hi+Lo) + Window KV RMSNorm + Forward RoPE [384..511] + Circular KV Commit (0 spills!).
// Keeps all 512 BF16 dims on-chip from FP8_143 wkv MME output straight into win_kv ring buffer with zero extra kernel launches!
//
// Tensors (TPC dim 0 fastest):
//   kv_cur  bf16 [512, hm * T]
//   c_scale f32  [512]          (pre-interleaved [even 64, odd 64] per 128 cols from dsv41_mxfp8_deq_f8_pc)
//   x_scale f32  [64, T]        (lane 0 = dynamic scale of x_norm)
//   norm_w  bf16 [512]
//   cos_tab f32  [64, max_pos]
//   sin_tab f32  [64, max_pos]
//   pos_buf i32  [1 or T]
//   cache   bf16 [512, mod_cap, UB]
// Index space: [T]. Params: eps (1e-20f), qmode (0=BF16, 1=FP8 E4M3FN b32 E8M0 QDQ), mod_cap (kWinCap), use_hilo (0 or 1).
// KV-ABI v2: slot_fold = K | (slot_base << 8) | (t0 << 16). 0 = legacy dims-derived slot (bit-identical to v1);
//   != 0 -> kv_b = slot_base + (K > 0 ? (t0 + t) / K : 0); tree detection only for legacy single-slot or K == 6 && t0 == 0.
#include "g2m_math_gaudi2.h"

static inline int64 fast_e8m0_exp(float64 raw) {
    const int64 bits = as_int64(raw);
    const int64 exp = (bits >> 23) & 0xff;
    const int64 man = bits & 0x7fffff;
    const int64 bump = v_i32_sel_neq_i32_b(man, 0, 1, 0);
    return v_i32_min_b(v_i32_max_b(exp + bump, 1), 254);
}

static inline float64 qdq_e4m3fn(float64 x) {
    const float64 xc = v_f32_min_b(v_f32_max_b(x, -448.0f), 448.0f);
    const float64 ax = v_f32_abs_b(xc);
    const int64 bi = as_int64(xc);
    const int64 sgn = bi & (int64)0x80000000;
    const int64 ab = bi & 0x7fffffff;
    const int64 lsb = (ab >> 20) & 1;
    const int64 nr = (ab + 0x0007ffff + lsb) & (int64)0xfff00000;
    const float64 f_norm = as_float64(sgn | nr);
    const float64 f_sub = v_convert_i32_to_f32_b(v_convert_f32_to_i32_b(xc * 512.0f, SW_RHNE), 0) * (1.0f / 512.0f);
    return v_f32_sel_geq_f32_b(ax, 0.015625f, f_norm, f_sub);
}

static inline float64 max_group8(float64 v, uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    v = v_f32_max_b(v, v_f32_shuffle_b(v, sh1, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, sh2, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, sh4, 0, v));
    return v;
}

static inline float64 max_group16(float64 v, uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    v = max_group8(v, sh1, sh2, sh4);
    v = v_f32_max_b(v, v_f32_mov_group_b(v, 0xffffffff, 63, 0));
    return v;
}

static inline bfloat128 quant_f8_b32(bfloat128 y, uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    const float64_pair_t xf = v_convert_bf16_to_f32_all_b(y);
    const float64 ab = v_f32_max_b(v_f32_abs_b(xf.v1), v_f32_abs_b(xf.v2));
    const float64 amax = v_f32_max_b(max_group16(ab, sh1, sh2, sh4), 1.0e-4f);
    const int64 eb = fast_e8m0_exp(amax * (1.0f / 448.0f));
    const float64 sc = as_float64(eb << 23);
    const float64 isc = as_float64((254 - eb) << 23);
    float64_pair_t yf;
    yf.v1 = qdq_e4m3fn(xf.v1 * isc) * sc;
    yf.v2 = qdq_e4m3fn(xf.v2 * isc) * sc;
    return v_convert_f32_to_bf16_all_b(yf);
}

__local__ bfloat128 nw_loc[4];
__local__ float64   cs_loc[8];
__local__ uchar256  sh_loc[3];

void main(tensor kv_cur, tensor c_scale, tensor x_scale, tensor norm_w,
          tensor cos_tab, tensor sin_tab, tensor pos_buf, tensor cache,
          float eps, int qmode, int mod_cap, int use_hilo, int slot_fold)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const float inv_d = 1.0f / 512.0f;

    if (qmode == 1) {
        const uint64 lanes = read_lane_id_4b_b();
        const uint64 ul = lanes & 7;
        const uint64 g1_bit = (lanes & 8) << 2;
        const uint64 u1 = ((ul ^ 1) | g1_bit | 0x80) * 0x01010101;
        const uint64 u2 = ((ul ^ 2) | g1_bit | 0x80) * 0x01010101;
        const uint64 u4 = ((ul ^ 4) | g1_bit | 0x80) * 0x01010101;
        sh_loc[0] = *((uchar256*)&u1);
        sh_loc[1] = *((uchar256*)&u2);
        sh_loc[2] = *((uchar256*)&u4);
    }

    const int multi_pos = (get_dim_size(pos_buf, 0) > 1);
    const int n_kv_slots = get_dim_size(cache, 2);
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

    for (int i = 0; i < 4; ++i) {
        int5 wc = {i << 7, 0, 0, 0, 0};
        nw_loc[i] = v_bf16_ld_tnsr_b(wc, norm_w);
    }
    for (int i = 0; i < 8; ++i) {
        int5 cc = {i << 6, 0, 0, 0, 0};
        cs_loc[i] = v_f32_ld_tnsr_b(cc, c_scale);
    }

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

        float64 ss0 = 0.0f, ss1 = 0.0f;
#define LOAD_KV_TILE(IDX, DST_B) do { \
            int5 ic_ = {(IDX) << 7, t, 0, 0, 0}; \
            float64_pair_t f_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic_, kv_cur, SW_L0CS)); \
            if (use_hilo) { \
                int5 il_ = {(IDX) << 7, T + t, 0, 0, 0}; \
                const float64_pair_t fl_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(il_, kv_cur, SW_L0CS)); \
                f_.v1 = v_f32_mac_b(fl_.v1, 0.0625f, f_.v1); \
                f_.v2 = v_f32_mac_b(fl_.v2, 0.0625f, f_.v2); \
            } \
            f_.v1 *= (cs_loc[((IDX) << 1)] * sx); \
            f_.v2 *= (cs_loc[((IDX) << 1) + 1] * sx); \
            const bfloat128 b_ = v_convert_f32_to_bf16_all_b(f_); \
            const float64_pair_t fq_ = v_convert_bf16_to_f32_all_b(b_); \
            ss0 = v_f32_mac_b(fq_.v1, fq_.v1, ss0); \
            ss1 = v_f32_mac_b(fq_.v2, fq_.v2, ss1); \
            (DST_B) = b_; \
        } while (0)

        bfloat128 b0, b1, b2, b3;
        LOAD_KV_TILE(0, b0);
        LOAD_KV_TILE(1, b1);
        LOAD_KV_TILE(2, b2);
        LOAD_KV_TILE(3, b3);
#undef LOAD_KV_TILE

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

        {
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(b0);
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(nw_loc[0]);
            float64_pair_t op; op.v1 = (f0.v1 * r) * wf.v1; op.v2 = (f0.v2 * r) * wf.v2;
            bfloat128 y0 = v_convert_f32_to_bf16_all_b(op);
            if (qmode == 1) y0 = quant_f8_b32(y0, sh_loc[0], sh_loc[1], sh_loc[2]);
            int5 oc = {0, slot, kv_b, 0, 0};
            v_bf16_st_tnsr(oc, cache, y0);
        }
        {
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(b1);
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(nw_loc[1]);
            float64_pair_t op; op.v1 = (f1.v1 * r) * wf.v1; op.v2 = (f1.v2 * r) * wf.v2;
            bfloat128 y1 = v_convert_f32_to_bf16_all_b(op);
            if (qmode == 1) y1 = quant_f8_b32(y1, sh_loc[0], sh_loc[1], sh_loc[2]);
            int5 oc = {128, slot, kv_b, 0, 0};
            v_bf16_st_tnsr(oc, cache, y1);
        }
        {
            const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(b2);
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(nw_loc[2]);
            float64_pair_t op; op.v1 = (f2.v1 * r) * wf.v1; op.v2 = (f2.v2 * r) * wf.v2;
            bfloat128 y2 = v_convert_f32_to_bf16_all_b(op);
            if (qmode == 1) y2 = quant_f8_b32(y2, sh_loc[0], sh_loc[1], sh_loc[2]);
            int5 oc = {256, slot, kv_b, 0, 0};
            v_bf16_st_tnsr(oc, cache, y2);
        }
        {
            const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(b3);
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(nw_loc[3]);
            float64_pair_t op; op.v1 = (f3.v1 * r) * wf.v1; op.v2 = (f3.v2 * r) * wf.v2;
            const float64_pair_t p = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(op));
            float64 c, s;
            G2M_LOAD_ROPE_CS(cos_tab, sin_tab, pos, c, s);
            float64_pair_t yr;
            yr.v1 = v_f32_mac_b(-p.v2, s, p.v1 * c);
            yr.v2 = v_f32_mac_b(p.v1, s, p.v2 * c);
            bfloat128 y3 = v_convert_f32_to_bf16_all_b(yr);
            if (qmode == 1) y3 = quant_f8_b32(y3, sh_loc[0], sh_loc[1], sh_loc[2]);
            int5 oc = {384, slot, kv_b, 0, 0};
            v_bf16_st_tnsr(oc, cache, y3);
        }
    }
}
