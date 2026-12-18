// Physical Compact MXFP4/MXFP8 KV Cache Layouts & Bit-Exact CPU Reference Codec for DeepSeek-V4.1-Flash.
// Cross-verified against:
//   - 1Cat-vLLM-Gaudi: deepseek_v41_fp4_pack.h / deepseek_v41_swa_pack.h / deepseek_v41_selected_kv_codecs.h
//   - gaudi-cookbook: dsv41_hpu/numerics.py (round_e4m3fn_ratio midpoint RNE)
//
// Byte budgets per token row:
//   - cmp_kv (512 elems, group-16, E4M3FN scales): 256 packed nibble bytes + 32 scale bytes = 288 B/row
//   - idx_k  (128 elems, group-32, UE8M0 scales):   64 packed nibble bytes +  4 scale bytes =  68 B/row
//   - Logical average (3 x ratio-2 + 1 x ratio-1 = 2.5x weight per token): 2.5 * (288 + 68) = 890 B/tok
//   - Optional swa (512 elems, group-32, E4M3FN + UE8M0): 512 value bytes + 16 scale bytes = 528 B/row
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace g2m::compact_kv {

inline constexpr int kCmpDim = 512;
inline constexpr int kCmpGroup = 16;
inline constexpr int kCmpScaleGroups = kCmpDim / kCmpGroup;  // 32
inline constexpr int kCmpDataBytes = kCmpDim / 2;            // 256
inline constexpr int kCmpRowBytes = kCmpDataBytes + kCmpScaleGroups;  // 288

inline constexpr int kIdxDim = 128;
inline constexpr int kIdxGroup = 32;
inline constexpr int kIdxScaleGroups = kIdxDim / kIdxGroup;  // 4
inline constexpr int kIdxDataBytes = kIdxDim / 2;            // 64
inline constexpr int kIdxRowBytes = kIdxDataBytes + kIdxScaleGroups;  // 68

inline constexpr int kSwaDim = 512;
inline constexpr int kSwaGroup = 32;
inline constexpr int kSwaScaleGroups = kSwaDim / kSwaGroup;  // 16
inline constexpr int kSwaRowBytes = kSwaDim + kSwaScaleGroups;  // 528

inline constexpr int kCompactKvBytesPerTok = 890;

inline float f32_from_bits(uint32_t b) {
    float v;
    std::memcpy(&v, &b, sizeof(v));
    return v;
}

inline uint32_t bits_from_f32(float v) {
    uint32_t b;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

inline float bf16_to_f32(uint16_t h) {
    return f32_from_bits(uint32_t(h) << 16);
}

inline uint16_t f32_to_bf16_rne(float v) {
    const uint32_t b = bits_from_f32(v);
    if ((b & 0x7fffffffu) > 0x7f800000u) return uint16_t((b >> 16) | 0x0040u);
    const uint32_t lsb = (b >> 16) & 1u;
    return uint16_t((b + 0x7fffu + lsb) >> 16);
}

// Unsigned E4M3FN code [0..126] -> exact FP32 value (exponent bias 7, subnormals k/512).
inline float e4m3fn_decode_pos_u7(uint8_t code) {
    code &= 0x7fu;
    if (code == 127u) return f32_from_bits(0x7fc00000u);
    const uint32_t exp = (code >> 3) & 0xfu;
    const uint32_t man = code & 0x7u;
    if (exp == 0u) return float(man) * (1.0f / 512.0f);
    return f32_from_bits(((exp + 120u) << 23) | (man << 20));
}

// Full signed E4M3FN byte -> exact FP32 value (matching Gaudi2 branchless hardware repair codec).
inline float e4m3fn_decode_u8(uint8_t code) {
    const uint8_t mag = code & 0x7fu;
    if (mag == 127u) return f32_from_bits(0x7fc00000u);
    if (mag == 0u) return 0.0f;
    const float v = e4m3fn_decode_pos_u7(mag);
    return (code & 0x80u) ? -v : v;
}

// Branchless BF16 codec mirrors of 1Cat deepseek_v41_selected_kv_codecs.h (bit-exact BF16 output).
inline uint16_t selected_e4m3fn_to_bf16(uint8_t code) {
    const uint16_t mag = uint16_t(code & 0x7fu);
    if (mag == 0u) return 0u;
    if (mag == 127u) return 0x7fffu;
    const uint16_t exp = (mag >> 3) & 0xfu;
    const uint16_t man = mag & 0x7u;
    uint16_t bits;
    if (exp == 0u) {
        if (man == 1u) bits = 0x3b00u;
        else if (man < 4u) bits = uint16_t((man << 6) + 0x3b00u);
        else bits = uint16_t((man << 5) + 0x3b80u);
    } else {
        bits = uint16_t(((exp + 120u) << 7) | (man << 4));
    }
    return uint16_t(bits | (uint16_t(code & 0x80u) << 8));
}

inline uint16_t selected_ue8m0_to_bf16(uint8_t code) {
    if (code == 0u) return 0u;
    if (code == 255u) return 0x7fffu;
    return uint16_t(uint16_t(code) << 7);
}

inline uint16_t selected_fp4_to_bf16(uint8_t nibble) {
    const uint16_t mag = uint16_t(nibble & 0x7u);
    uint16_t bits;
    if (mag == 0u) bits = 0u;
    else if (mag == 1u) bits = 0x3f00u;
    else bits = uint16_t((mag << 6) + 0x3f00u);
    return uint16_t(bits | (uint16_t(nibble & 0x8u) << 12));
}

// Quantize non-negative finite float -> E4M3FN code in [0..126] (RNE).
inline uint8_t e4m3fn_encode_pos_u7(float mag) {
    if (!(mag > 0.0f)) return 0u;
    const float clamped = std::min(mag, 448.0f);
    if (clamped < 0.015625f) {
        const int c = int(std::nearbyint(clamped * 512.0f));
        return uint8_t(std::clamp(c, 0, 7));
    }
    const uint32_t ab = bits_from_f32(clamped);
    const uint32_t lsb = (ab >> 20) & 1u;
    const int c = int((ab + 0x0007ffffu + lsb) >> 20) - 960;
    return uint8_t(std::clamp(c, 0, 126));
}

// Quantize signed float -> E4M3FN byte (RNE, clamp to [-448, 448], canonical +0).
inline uint8_t e4m3fn_encode_signed_u8(float x) {
    const uint8_t mag = e4m3fn_encode_pos_u7(std::fabs(x));
    if (mag == 0u) return 0u;
    return uint8_t(mag | ((bits_from_f32(x) >> 24) & 0x80u));
}

// Exact RNE e4m3fn(amax / 6.0) for amax >= 0 using exact 0.5*(c + nxt)*6.0 = (c + nxt)*3.0 midpoints.
inline uint8_t e4m3fn_encode_div6_u7(float amax) {
    int code = int(e4m3fn_encode_pos_u7(amax * (1.0f / 6.0f)));
    const int nxt_c = std::min(code + 1, 126);
    const int prv_c = std::max(code - 1, 0);
    const float c = e4m3fn_decode_pos_u7(uint8_t(code));
    const float nxt = e4m3fn_decode_pos_u7(uint8_t(nxt_c));
    const float prv = e4m3fn_decode_pos_u7(uint8_t(prv_c));
    const float hi = (c + nxt) * 3.0f;
    const float lo = (prv + c) * 3.0f;
    if (amax > hi || (amax == hi && (code & 1) != 0)) {
        code = nxt_c;
    } else if (amax < lo || (amax == lo && (code & 1) != 0)) {
        code = prv_c;
    }
    return uint8_t(code);
}

// Exact ceil(log2(raw)) + 127 clamped to [1..254] (matching dsv41_kv_commit_gaudi2.c fast_e8m0_exp).
inline uint8_t ue8m0_encode_ceil_u8(float raw) {
    const uint32_t bits = bits_from_f32(raw);
    const uint32_t exp = (bits >> 23) & 0xffu;
    const uint32_t man = bits & 0x7fffffu;
    const int eb = int(exp) + ((man != 0u) ? 1 : 0);
    return uint8_t(std::clamp(eb, 1, 254));
}

inline uint8_t e2m1_encode_scaled_u4(float x, float sc) {
    const float a = std::fabs(x);
    uint8_t code = 0u;
    if (a > sc * 0.25f) code = 1u;
    if (a >= sc * 0.75f) code = 2u;
    if (a > sc * 1.25f) code = 3u;
    if (a >= sc * 1.75f) code = 4u;
    if (a > sc * 2.5f) code = 5u;
    if (a >= sc * 3.5f) code = 6u;
    if (a > sc * 5.0f) code = 7u;
    if (a == 0.0f) code = 0u;
    return uint8_t(code | ((bits_from_f32(x) >> 28) & 8u));
}

inline float e2m1_decode_u4(uint8_t nibble) {
    static constexpr float kLevels[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kLevels[nibble & 7u];
    return (nibble & 8u) ? -v : v;
}

// Pack 512 BF16 values -> 288 B physical cmp_kv row (group-16 E2M1 + E4M3FN scales).
inline void pack_cmp_row_g16(const uint16_t src[kCmpDim], uint8_t dst[kCmpRowBytes]) {
    std::memset(dst, 0, kCmpRowBytes);
    for (int g = 0; g < kCmpScaleGroups; ++g) {
        const int base = g * kCmpGroup;
        float amax = 6.0f * (1.0f / 512.0f);
        for (int i = 0; i < kCmpGroup; ++i) {
            amax = std::max(amax, std::fabs(bf16_to_f32(src[base + i])));
        }
        const uint8_t sc_code = e4m3fn_encode_div6_u7(amax);
        const float sc = e4m3fn_decode_pos_u7(sc_code);
        dst[kCmpDataBytes + g] = sc_code;
        for (int i = 0; i < kCmpGroup; i += 2) {
            const uint8_t lo = e2m1_encode_scaled_u4(bf16_to_f32(src[base + i]), sc);
            const uint8_t hi = e2m1_encode_scaled_u4(bf16_to_f32(src[base + i + 1]), sc);
            dst[(base + i) / 2] = uint8_t((lo & 0xfu) | ((hi & 0xfu) << 4));
        }
    }
}

inline void unpack_cmp_row_g16(const uint8_t src[kCmpRowBytes], uint16_t dst[kCmpDim]) {
    for (int g = 0; g < kCmpScaleGroups; ++g) {
        const int base = g * kCmpGroup;
        const float sc = bf16_to_f32(selected_e4m3fn_to_bf16(src[kCmpDataBytes + g]));
        for (int i = 0; i < kCmpGroup; i += 2) {
            const uint8_t pk = src[(base + i) / 2];
            const float x0 = bf16_to_f32(selected_fp4_to_bf16(uint8_t(pk & 0xfu))) * sc;
            const float x1 = bf16_to_f32(selected_fp4_to_bf16(uint8_t((pk >> 4) & 0xfu))) * sc;
            dst[base + i] = f32_to_bf16_rne(x0);
            dst[base + i + 1] = f32_to_bf16_rne(x1);
        }
    }
}

// Pack 128 BF16 values -> 68 B physical idx_k row (group-32 E2M1 + UE8M0 scales).
inline void pack_idx_row_g32(const uint16_t src[kIdxDim], uint8_t dst[kIdxRowBytes]) {
    std::memset(dst, 0, kIdxRowBytes);
    for (int g = 0; g < kIdxScaleGroups; ++g) {
        const int base = g * kIdxGroup;
        float amax = 6.0f * 1.17549435e-38f;
        for (int i = 0; i < kIdxGroup; ++i) {
            amax = std::max(amax, std::fabs(bf16_to_f32(src[base + i])));
        }
        const uint8_t eb = ue8m0_encode_ceil_u8(amax * (1.0f / 6.0f));
        const float sc = f32_from_bits(uint32_t(eb) << 23);
        dst[kIdxDataBytes + g] = eb;
        for (int i = 0; i < kIdxGroup; i += 2) {
            const uint8_t lo = e2m1_encode_scaled_u4(bf16_to_f32(src[base + i]), sc);
            const uint8_t hi = e2m1_encode_scaled_u4(bf16_to_f32(src[base + i + 1]), sc);
            dst[(base + i) / 2] = uint8_t((lo & 0xfu) | ((hi & 0xfu) << 4));
        }
    }
}

inline void unpack_idx_row_g32(const uint8_t src[kIdxRowBytes], uint16_t dst[kIdxDim]) {
    for (int g = 0; g < kIdxScaleGroups; ++g) {
        const int base = g * kIdxGroup;
        const float sc = bf16_to_f32(selected_ue8m0_to_bf16(src[kIdxDataBytes + g]));
        for (int i = 0; i < kIdxGroup; i += 2) {
            const uint8_t pk = src[(base + i) / 2];
            const float x0 = bf16_to_f32(selected_fp4_to_bf16(uint8_t(pk & 0xfu))) * sc;
            const float x1 = bf16_to_f32(selected_fp4_to_bf16(uint8_t((pk >> 4) & 0xfu))) * sc;
            dst[base + i] = f32_to_bf16_rne(x0);
            dst[base + i + 1] = f32_to_bf16_rne(x1);
        }
    }
}

// Pack 512 BF16 values -> 528 B optional compact swa row (group-32 E4M3FN + UE8M0 scales).
inline void pack_swa_row_g32(const uint16_t src[kSwaDim], uint8_t dst[kSwaRowBytes]) {
    constexpr uint32_t kMinAmaxBits = 0x38d1b717u;  // bits_from_f32(1.0e-4f)
    for (int g = 0; g < kSwaScaleGroups; ++g) {
        const int base = g * kSwaGroup;
        uint32_t amax_bits = kMinAmaxBits;
        for (int i = 0; i < kSwaGroup; ++i) {
            const uint32_t ab = (uint32_t(src[base + i]) << 16) & 0x7fffffffu;
            if (ab <= 0x7f800000u && ab > amax_bits) amax_bits = ab;
        }
        const float amax = f32_from_bits(amax_bits);
        const uint8_t eb = ue8m0_encode_ceil_u8(amax * (1.0f / 448.0f));
        const float isc = f32_from_bits(uint32_t(254 - int(eb)) << 23);
        dst[kSwaDim + g] = eb;
        for (int i = 0; i < kSwaGroup; ++i) {
            dst[base + i] = e4m3fn_encode_signed_u8(bf16_to_f32(src[base + i]) * isc);
        }
    }
}

inline const std::array<float, 256>& selected_e4m3fn_f32_lut() {
    static const std::array<float, 256> kLut = []() {
        std::array<float, 256> t{};
        for (int i = 0; i < 256; ++i) {
            t[size_t(i)] = bf16_to_f32(selected_e4m3fn_to_bf16(uint8_t(i)));
        }
        return t;
    }();
    return kLut;
}

inline void unpack_swa_row_g32(const uint8_t src[kSwaRowBytes], uint16_t dst[kSwaDim]) {
    const auto& lut = selected_e4m3fn_f32_lut();
    for (int g = 0; g < kSwaScaleGroups; ++g) {
        const int base = g * kSwaGroup;
        const float sc = bf16_to_f32(selected_ue8m0_to_bf16(src[kSwaDim + g]));
        for (int i = 0; i < kSwaGroup; ++i) {
            const float x = lut[src[base + i]] * sc;
            dst[base + i] = f32_to_bf16_rne(x);
        }
    }
}

// Phase 4A W2: Transitional three-region HBM pool sizing helper (PrefillStage + SoloRegion).
// Allocates strictly 0 B when `!offload || max_seq <= 16384`.
inline void calc_stage_solo_caps(int max_seq, bool offload,
                                 int& stage_max_seq, int& stage_r2, int& stage_r1, int& solo_rows) {
    if (!offload || max_seq <= 16384) {
        stage_max_seq = 0;
        stage_r2 = 0;
        stage_r1 = 0;
        solo_rows = 0;
        return;
    }
    stage_max_seq = (max_seq < 131072) ? max_seq : 131072;
    const int r2_raw = (((stage_max_seq + 1) / 2 + 4 + 4095) & ~4095);
    const int r1_raw = ((stage_max_seq + 4 + 4095) & ~4095);
    stage_r2 = (r2_raw > 4096) ? r2_raw : 4096;
    stage_r1 = (r1_raw > 4096) ? r1_raw : 4096;
    solo_rows = 16384;
}

// Pure C++ KV-cache arena byte estimator (shared with Dsv41KvCache::estimate_arena_bytes and CPU unit tests).
// When `paged_idx_en == true` (Wave 3), static idx_k, static PrefillStage, and static SoloRegion are 0 B
// in the fixed KV arena; `pool_frames` unified 544 KiB frames + 4x [129, S] page tables live in IdxPagePool.
inline uint64_t estimate_kv_arena_bytes_v2(int max_seq, int slots, bool compact_cmp_en, int host_offload_hbm_rows,
                                           bool compact_idx_en, bool index_mirror_en, bool compact_win_en,
                                           bool stream_idx_mirror_en = false, bool paged_idx_en = false,
                                           int pool_frames = 0) {
    auto align_up = [](uint64_t x) -> uint64_t { return (x + 255ull) & ~255ull; };
    const int S = (slots > 1) ? slots : 1;
    const int r2_raw = (((max_seq + 1) / 2 + 4 + 4095) & ~4095);
    const int r2 = (r2_raw > 4096) ? r2_raw : 4096;
    const int r1_raw = ((max_seq + 4 + 4095) & ~4095);
    const int r1 = (r1_raw > 4096) ? r1_raw : 4096;
    const bool offload = (host_offload_hbm_rows > 0) && compact_cmp_en;
    const bool paged = paged_idx_en && compact_idx_en && offload;
    int hr2 = r2, hr1 = r1;
    if (offload) {
        int cap = 1024;
        while (cap < host_offload_hbm_rows && cap < r1) cap <<= 1;
        hr2 = (r2 < cap) ? r2 : cap;
        hr1 = (r1 < cap) ? r1 : cap;
    }
    int stage_max_seq = 0, stage_r2 = 0, stage_r1 = 0, solo_rows = 0;
    if (!paged) {
        calc_stage_solo_caps(max_seq, offload, stage_max_seq, stage_r2, stage_r1, solo_rows);
        if (hr1 >= 16384) solo_rows = 0;
    }
    uint64_t off = 0;
    auto add = [&](uint64_t b) { off = align_up(off) + b; };
    constexpr int kNumLayers = 40;
    constexpr int kNumMtpLayers = 3;
    constexpr int kWinCap = 256;
    constexpr int kHeadDim = 512;
    const uint64_t win_sb = uint64_t(kWinCap) * (compact_win_en ? 512ull : uint64_t(kHeadDim) * 2ull);
    const uint64_t win_sc_sb = uint64_t(kWinCap) * (compact_win_en ? 16ull : 0ull);
    for (int l = 0; l < kNumLayers; ++l) {
        add(uint64_t(S) * win_sb);
        if (compact_win_en) add(uint64_t(S) * win_sc_sb);
    }
    for (int m = 0; m < kNumMtpLayers; ++m) add(uint64_t(S) * uint64_t(kWinCap) * kHeadDim * 2ull);
    const bool stream_mir = compact_idx_en && index_mirror_en && stream_idx_mirror_en;
    for (int s = 0; s < 4; ++s) {
        const uint64_t hc = uint64_t((s < 3) ? hr2 : hr1);
        const uint64_t lc = uint64_t((s < 3) ? r2 : r1);
        add(uint64_t(S) * hc * (compact_cmp_en ? 256ull : uint64_t(kHeadDim) * 2ull));
        if (compact_cmp_en) add(uint64_t(S) * hc * 32ull);
        if (!paged) {
            add(uint64_t(S) * lc * (compact_idx_en ? 64ull : uint64_t(kIdxDim) * 2ull));
            if (compact_idx_en) {
                add(uint64_t(S) * lc * 4ull);
                if (index_mirror_en && !stream_mir) add(lc * uint64_t(kIdxDim) * 2ull);
            }
        } else if (index_mirror_en && !stream_mir) {
            add(lc * uint64_t(kIdxDim) * 2ull);
        }
    }
    if (stage_r1 > 0) {
        for (int s = 0; s < 4; ++s) {
            const uint64_t sc = uint64_t((s < 3) ? stage_r2 : stage_r1);
            add(sc * 256ull);
            add(sc * 32ull);
        }
    }
    if (solo_rows > 0) {
        for (int s = 0; s < 4; ++s) {
            add(uint64_t(solo_rows) * 256ull);
            add(uint64_t(solo_rows) * 32ull);
        }
    }
    if (stream_mir) {
        add(65536ull * uint64_t(kIdxDim) * 2ull);  // Single 16 MiB streaming 64K-key BF16 mirror window!
    }
    for (int s = 0; s < 3; ++s) {
        add(uint64_t(S) * 2ull * kHeadDim * 4ull);
        add(uint64_t(S) * 2ull * kHeadDim * 4ull);
    }
    uint64_t total = align_up(off);
    if (paged && pool_frames > 0) {
        const uint64_t pt_src = align_up(uint64_t(S) * 129ull * 4ull);
        total += 4ull * pt_src + uint64_t(pool_frames) * 557056ull;
    }
    return total;
}

inline uint64_t estimate_kv_arena_bytes(int max_seq, int slots, bool compact_cmp_en, int host_offload_hbm_rows,
                                        bool compact_idx_en, bool index_mirror_en, bool compact_win_en,
                                        bool stream_idx_mirror_en = false) {
    return estimate_kv_arena_bytes_v2(max_seq, slots, compact_cmp_en, host_offload_hbm_rows,
                                      compact_idx_en, index_mirror_en, compact_win_en,
                                      stream_idx_mirror_en, /*paged_idx_en=*/false, /*pool_frames=*/0);
}

inline constexpr int kStreamMirSliceRows = 16384;  // 4 slices x 4 MiB = 16 MiB zero-HBM split of stream_idx_mirror
inline constexpr uint64_t kStreamMirSliceBytes = uint64_t(kStreamMirSliceRows) * 128ull * 2ull;

inline constexpr uint64_t idx_mirror_slice_addr(bool index_mirror, bool stream_idx_mirror,
                                                const uint64_t idx_mirror_addr[4], int s) noexcept {
    if (!index_mirror || !idx_mirror_addr || s < 0 || s >= 4) return 0ull;
    return stream_idx_mirror ? (idx_mirror_addr[0] + uint64_t(s) * kStreamMirSliceBytes) : idx_mirror_addr[s];
}

}  // namespace g2m::compact_kv
