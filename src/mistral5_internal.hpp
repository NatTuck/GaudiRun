// SPDX-License-Identifier: Apache-2.0
// Internal shared helpers for Mistral 5 Nano engine translation units.
// ZERO dependencies on g2m_dsv41 or g2m_tpc_dsv41.
#pragma once

#include "g2m/mistral5_engine.hpp"
#include "g2m/plan_builder.hpp"
#include "g2m/sram_layout.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace g2m::m5_detail {

inline uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline std::string m5_mme_name(uint32_t T, const char* op) {
    return "m5_t" + std::to_string(T) + "_" + op;
}

inline std::string m5_mme_sharded(int tp_world, uint32_t T, const char* op) {
    if (tp_world == 1) return "m5_t" + std::to_string(T) + "_" + op;
    return "m5_tp" + std::to_string(tp_world) + "_t" + std::to_string(T) + "_" + op;
}

inline std::string m5_mme_mqa_attn(int tp_world, const char* kind, uint32_t Sb) {
    if (tp_world == 1) return std::string("m5_d1_mqa_") + kind + "_" + std::to_string(Sb);
    return "m5_tp" + std::to_string(tp_world) + "_d1_mqa_" + kind + "_" + std::to_string(Sb);
}

// Wave V2.1b: 3D batched MQA QK/PV template names (B tokens in one MME activation).
inline std::string m5_mme_mqa_attn_batched(int tp_world, uint32_t B, const char* kind, uint32_t Sb) {
    if (tp_world == 1) return "m5_d" + std::to_string(B) + "_mqa_" + kind + "_" + std::to_string(Sb);
    return "m5_tp" + std::to_string(tp_world) + "_d" + std::to_string(B) + "_mqa_" + kind + "_" + std::to_string(Sb);
}

inline std::string m5_mme_mqa_pf_attn(int tp_world, const char* kind, uint32_t Sb) {
    if (tp_world == 1) return std::string("m5_t32_mqa_") + kind + "_" + std::to_string(Sb);
    return "m5_tp" + std::to_string(tp_world) + "_t32_mqa_" + kind + "_" + std::to_string(Sb);
}

inline std::string m5_mme_wy(uint32_t B, const char* op) {
    return "m5_wy_b" + std::to_string(B) + "_" + op;
}

struct M5GdpWySramLayout {
    uint64_t g_beta_f32 = 0;
    uint64_t q_gam_bf16 = 0;
    uint64_t m_qk_bf16 = 0;
    uint64_t w_bf16 = 0;
    uint64_t u0_f32 = 0;
    uint64_t u_t_bf16 = 0;
    uint64_t y_inter_f32 = 0;
    uint64_t k_end_bf16 = 0;
    uint64_t y_intra_f32 = 0;
    std::array<uint64_t, 2> s_f32{};
    uint64_t s_bf16 = 0;
    uint64_t p_f32 = 0;
    uint64_t ds_f32 = 0;
    // Wave P5.2b Variant S overlays (strictly lifetime-disjoint, +0 B SRAM).
    uint64_t db_act_f32 = 0;
    uint64_t wy_t_a = 0;
    uint64_t wy_t_b = 0;
    uint64_t wy_mat_a = 0;
    uint64_t wy_mat_o = 0;
    uint64_t wy_mat_z = 0;
    uint64_t wy_mat_r = 0;
    uint64_t peak_bytes = 0;
};

inline M5GdpWySramLayout compute_m5_gdp_wy_sram(uint32_t H_loc, uint32_t T,
                                                uint64_t sram_base, uint64_t sram_limit) {
    if (T == 0u || (T % 16u) != 0u) {
        throw std::invalid_argument("m5_gdp_wy: T must be a positive multiple of 16");
    }
    const uint64_t N_c = uint64_t(T / 16u);
    const uint64_t H = uint64_t(H_loc);
    const uint64_t B_tot = N_c * H;
    SramBumpAllocator sram(sram_limit);
    M5GdpWySramLayout l{};
    l.g_beta_f32  = sram.alloc("wy_g_beta_f32",  B_tot * 768ull,   4096ull);
    l.q_gam_bf16  = sram.alloc("wy_q_gam_bf16",  B_tot * 4096ull,  4096ull);
    l.m_qk_bf16   = sram.alloc("wy_m_qk_bf16",   B_tot * 1536ull,  4096ull);
    l.w_bf16      = sram.alloc("wy_w_bf16",      B_tot * 12288ull, 4096ull);
    l.u0_f32      = sram.alloc("wy_u0_f32",      B_tot * 12288ull, 4096ull);
    l.u_t_bf16    = sram.alloc("wy_u_t_bf16",    B_tot * 6144ull,  4096ull);
    l.y_inter_f32 = sram.alloc("wy_y_inter_f32", B_tot * 4096ull,  4096ull);
    l.k_end_bf16  = sram.alloc("wy_k_end_bf16",  B_tot * 12288ull, 4096ull);
    l.y_intra_f32 = sram.alloc("wy_y_intra_f32", B_tot * 4096ull,  4096ull);
    l.s_f32[0]    = sram.alloc("wy_s_f32_0",     H * 32768ull,     4096ull);
    l.s_f32[1]    = sram.alloc("wy_s_f32_1",     H * 32768ull,     4096ull);
    l.s_bf16      = sram.alloc("wy_s_bf16",      H * 16384ull,     4096ull);
    l.p_f32       = sram.alloc("wy_p_f32",       H * 12288ull,     4096ull);
    l.ds_f32      = sram.alloc("wy_ds_f32",      H * 32768ull,     4096ull);
    sram.assert_no_overlap("m5_gdp_wy");
    l.peak_bytes = sram.peak();

    const uint64_t mat_bytes = B_tot * 4608ull;  // [48, 48, B_tot] BF16
    if (l.u0_f32 != l.w_bf16 + B_tot * 12288ull ||
        5ull * mat_bytes > 2ull * B_tot * 12288ull ||
        mat_bytes > B_tot * 6144ull ||
        N_c * 8192ull > B_tot * 4096ull) {
        throw std::logic_error("m5_gdp_wy: Variant S overlay bounds mismatch");
    }
    l.db_act_f32  = sram_base + l.y_inter_f32;
    l.wy_t_a      = sram_base + l.u_t_bf16;
    l.wy_t_b      = sram_base + l.w_bf16 + 0ull * mat_bytes;
    l.wy_mat_a    = sram_base + l.w_bf16 + 1ull * mat_bytes;
    l.wy_mat_o    = sram_base + l.w_bf16 + 2ull * mat_bytes;
    l.wy_mat_z    = sram_base + l.w_bf16 + 3ull * mat_bytes;
    l.wy_mat_r    = sram_base + l.w_bf16 + 4ull * mat_bytes;
    l.g_beta_f32  += sram_base;
    l.q_gam_bf16  += sram_base;
    l.m_qk_bf16   += sram_base;
    l.w_bf16      += sram_base;
    l.u0_f32      += sram_base;
    l.u_t_bf16    += sram_base;
    l.y_inter_f32 += sram_base;
    l.k_end_bf16  += sram_base;
    l.y_intra_f32 += sram_base;
    l.s_f32[0]    += sram_base;
    l.s_f32[1]    += sram_base;
    l.s_bf16      += sram_base;
    l.p_f32       += sram_base;
    l.ds_f32      += sram_base;
    return l;
}

inline uint32_t idx_tnz_stride(uint32_t S_cap) noexcept {
    const uint32_t tw = (S_cap + 4095u) >> 12;
    return tw < 64u ? 64u : ((tw + 63u) & ~63u);
}

inline std::string m5_mme_lmhead(int tp_world, uint32_t T) {
    if (tp_world <= 2) return "m5_t" + std::to_string(T) + "_lmhead_h";
    return "m5_tp4_t" + std::to_string(T) + "_lmhead";
}

inline uint32_t pad_decode_batch(uint32_t B) {
    if (B <= 1u) return 1u;
    if (B <= 2u) return 2u;
    if (B <= 4u) return 4u;
    return 8u;
}

inline uint32_t decode_bucket_idx(uint32_t T) {
    switch (T) {
        case 1u: return 0u;
        case 2u: return 1u;
        case 4u: return 2u;
        case 8u: return 3u;
        default: throw std::invalid_argument("mistral5: unsupported decode T (expected 1/2/4/8)");
    }
}

inline uint32_t mqa_bkt_idx(uint32_t Sb) {
    switch (Sb) {
        case 256u: return 0u;
        case 512u: return 1u;
        case 1024u: return 2u;
        case 2048u: return 3u;
        default: throw std::invalid_argument("mistral5: unsupported MQA bucket");
    }
}

}  // namespace g2m::m5_detail
