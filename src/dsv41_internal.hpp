#pragma once

#include "g2m/dsv41_engine.hpp"
#include "g2m/compact_kv_codec.hpp"
#include "g2m/mme_selector_guards.hpp"
#include "g2m/numeric.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace g2m::dsv41_detail {

inline constexpr uint64_t kAlign = 256;
inline constexpr int kDim = 5120;
inline constexpr int kInterDim = 2304;
inline constexpr int kNumHeads = 64;
inline constexpr int kHeadDim = 512;
inline constexpr int kQLora = 1280;
inline constexpr int kOGroups = 8;
inline constexpr int kOLora = 1024;
inline constexpr int kIdxHeads = 32;
inline constexpr int kIdxDim = 128;
inline constexpr int kIdxTopK = 512;
inline constexpr int kWinSize = 128;
inline constexpr int kWinCap = 256;
inline constexpr int kVocab = 129280;
inline constexpr int kNumExperts = 384;
inline constexpr int kTopK = 6;
inline constexpr int kMtpExperts = 128;
inline constexpr int kMtpTopK = 3;
inline constexpr int kBlockSize = 5;
inline constexpr int kVerifyK = Dsv41Engine::kVerifyBlockK;
inline constexpr int kMaxVerifyBatch = Dsv41Engine::kVerifyBatchMax;
inline constexpr int kMaxVerifyTokens = Dsv41Engine::kMaxVerifyTokens;
static_assert(kMaxVerifyTokens >= 16 * kVerifyK && kMaxVerifyTokens >= 32 * 3 && kMaxVerifyTokens >= 64 * 2,
              "kMaxVerifyTokens under-sized for Constant-T folding");
inline constexpr int32_t kNoiseTokenId = 128799;
inline constexpr float kNormEps = 1.0e-20f;
inline constexpr float kHcEps = 1.0e-6f;
inline constexpr float kRouteScale = 1.5f;
inline constexpr float kSwigluLimit = 10.0f;
inline constexpr float kAttnScale = 0.04419417382415922f;  // 512^-0.5
inline constexpr float kIdxWeightScale = 0.015625f;        // 128^-0.5 * 32^-0.5 = 1/64

// Phase 6 W1.1: Double-buffer Ping-Pong Attention wave width W (independent of N_kv so L0/L1 and L2..39
// share identical wave counts & KV-ABI v2 SRF patch tags; SRAM <= 44.75 MiB <= 45.5 MiB usable budget!).
//   - H_loc <= 16 (4-card TP4, 716 KiB/tok @ N_kv=640): UT=128->32 (4w), 96->32 (3w), 48->24 (2w), 24->12 (2w), 12->6 (2w)
//   - H_loc == 64 (8-card DP8, 944 KiB/tok @ N_kv=640): UT=128->16 (8w), 96->24 (4w), 48->24 (2w), 24->12 (2w), 12->6 (2w)
inline constexpr uint32_t attn_pingpong_wave_w(uint32_t UT, uint32_t H_loc) {
    if (UT < 12u) return UT;
    const uint32_t max_w = (H_loc <= 16u) ? 32u : 24u;
    if (UT <= 2u * max_w && (UT % 2u) == 0u) return UT / 2u;
    for (uint32_t w = max_w; w >= 6u; w -= 2u) {
        if ((UT % w) == 0u && (UT / w) >= 2u) return w;
    }
    return std::min(UT, max_w);
}

inline uint64_t align_up(uint64_t x) { return (x + kAlign - 1) & ~(kAlign - 1); }

inline uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

inline int env_int_or(const char* k, int def) {
    const char* v = std::getenv(k);
    return (v && *v) ? std::atoi(v) : def;
}

inline double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

inline DirectTpcTensor t1(uint64_t addr, DType dt, uint32_t d0) {
    return {addr, dt, 1, {d0, 1, 1, 1, 1}, {0, 0, 0, 0, 0}, 0};
}
inline DirectTpcTensor t2(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t pad = 0u) {
    return {addr, dt, 2, {d0, d1, 1, 1, 1}, {0, 0, 0, 0, 0}, pad};
}
inline DirectTpcTensor t3(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
    return {addr, dt, 3, {d0, d1, d2, 1, 1}, {0, 0, 0, 0, 0}, 0};
}
inline DirectTpcTensor t4(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
    return {addr, dt, 4, {d0, d1, d2, d3, 1}, {0, 0, 0, 0, 0}, 0};
}

// KV-ABI v2 (Phase 4A W2/W3): legacy & paged bindings.
//   slot_fold == 0 -> legacy v1 dims-derived slot addressing (bit-identical to v1).
//   slot_fold != 0, K == 0 -> constant slot kv_b = slot_base ((slot << 8) | (1u << 16)), 0 udiv!
//   idx_pt dims {1,1} -> skip page table (never dereferenced); dims {129, N_phys} -> 544 KiB paged frames!
inline constexpr uint32_t kSlotFoldLegacy = 0u;
inline constexpr uint32_t slot_fold_const(int slot) {
    return (uint32_t(slot & 0xff) << 8) | (1u << 16);
}
inline DirectTpcTensor t_idx_pt_legacy(uint64_t valid_dummy_addr) { return t2(valid_dummy_addr, DType::I32, 1u, 1u); }

inline DirectTpcTensor t_idx_pt(const Dsv41KvCache& kv, int s, uint64_t fallback_dummy_addr) {
    if (kv.paged_idx) {
        return t2(kv.idx_pool.pt_dev_addr(s), DType::I32, uint32_t(KvGeometry::kMaxPages), uint32_t(kv.max_slots));
    }
    return t_idx_pt_legacy(fallback_dummy_addr);
}

inline DirectTpcTensor t_idx_data_commit(const Dsv41KvCache& kv, int s, int slot, uint32_t UB = 1u) {
    if (kv.paged_idx) {
        return {kv.idx_pool.base_addr(), DType::U8, 3,
                {64u, uint32_t(KvGeometry::kPageRows), uint32_t(kv.idx_pool.num_frames()), 1u, 1u},
                {1u, 64u, KvGeometry::kFrameB, 0u, 0u}, 0u};
    }
    const uint32_t max_cmp = uint32_t(kv.cmp_logical_cap(s));
    if (UB > 1u) return t3(kv.idx_k_addr[s], DType::U8, 64u, max_cmp, UB);
    return t2(kv.idx_addr(s, slot), DType::U8, 64u, max_cmp);
}

inline DirectTpcTensor t_idx_sc_commit(const Dsv41KvCache& kv, int s, int slot, uint32_t UB = 1u) {
    if (kv.paged_idx) {
        return {kv.idx_pool.sc_base_addr(), DType::U8, 3,
                {4u, uint32_t(KvGeometry::kPageRows), uint32_t(kv.idx_pool.num_frames()), 1u, 1u},
                {1u, 4u, KvGeometry::kFrameB, 0u, 0u}, 0u};
    }
    const uint32_t max_cmp = uint32_t(kv.cmp_logical_cap(s));
    if (UB > 1u) return t3(kv.idx_k_sc_addr[s], DType::U8, 4u, max_cmp, UB);
    return t2(kv.idx_sc_addr(s, slot), DType::U8, 4u, max_cmp);
}

inline DirectTpcTensor t_idx_data_quad(const Dsv41KvCache& kv, int s, int slot, uint32_t UB = 1u) {
    if (kv.paged_idx) {
        return {kv.idx_pool.base_addr(), DType::U8, 3,
                {256u, uint32_t(KvGeometry::kPageQuads), uint32_t(kv.idx_pool.num_frames()), 1u, 1u},
                {1u, 256u, KvGeometry::kFrameB, 0u, 0u}, 0u};
    }
    const uint32_t max_cmp = uint32_t(kv.cmp_logical_cap(s));
    if (UB > 1u) return t3(kv.idx_k_addr[s], DType::U8, 256u, max_cmp / 4u, UB);
    return t2(kv.idx_addr(s, slot), DType::U8, 256u, max_cmp / 4u);
}

inline DirectTpcTensor t_idx_sc_quad(const Dsv41KvCache& kv, int s, int slot, uint32_t UB = 1u) {
    if (kv.paged_idx) {
        return {kv.idx_pool.sc_base_addr(), DType::U8, 3,
                {16u, uint32_t(KvGeometry::kPageQuads), uint32_t(kv.idx_pool.num_frames()), 1u, 1u},
                {1u, 16u, KvGeometry::kFrameB, 0u, 0u}, 0u};
    }
    const uint32_t max_cmp = uint32_t(kv.cmp_logical_cap(s));
    if (UB > 1u) return t3(kv.idx_k_sc_addr[s], DType::U8, 16u, max_cmp / 4u, UB);
    return t2(kv.idx_sc_addr(s, slot), DType::U8, 16u, max_cmp / 4u);
}

struct SobTracker {
    int next_sob = 0;
    int last_sob = -1;
    uint32_t last_credits = 0;

    uint32_t add_tpc(DirectPlan& pl, uint64_t isa, std::span<const DirectTpcTensor> ts,
                     std::span<const uint32_t> srfs, uint32_t rows, bool is_final = false,
                     int wait_sob_override = -2, uint32_t wait_tgt_override = 0, uint32_t tpcs = 24,
                     std::span<const int> t_tags = {}, std::span<const int> s_tags = {}) {
        const int wsob = (wait_sob_override == -2) ? last_sob : wait_sob_override;
        const uint32_t wtgt = (wait_sob_override == -2) ? last_credits : wait_tgt_override;
        const int ssob = is_final ? -1 : next_sob++;
        const uint32_t active = std::min(tpcs, rows);
        pl.add_tpc_grid(isa, ts, srfs, {rows, 1, 1, 1, 1}, /*split_dim=*/0, tpcs, wsob, wtgt, ssob,
                        0xa, t_tags, 0, s_tags);
        if (!is_final) {
            last_sob = ssob;
            last_credits = active;
        }
        return active;
    }

    uint32_t add_tpc_into(DirectPlan& pl, uint64_t isa, std::span<const DirectTpcTensor> ts,
                          std::span<const uint32_t> srfs, uint32_t rows, int wsob, uint32_t wtgt,
                          int ssob, uint32_t tpcs = 24,
                          std::span<const int> t_tags = {}, std::span<const int> s_tags = {},
                          int override_fence = -1, uint32_t tpc_start = 0) {
        const uint32_t active = std::min(std::min(tpcs, 24u - tpc_start), rows);
        pl.add_tpc_grid(isa, ts, srfs, {rows, 1, 1, 1, 1}, /*split_dim=*/0, tpcs, wsob, wtgt, ssob,
                        0xa, t_tags, 0, s_tags, override_fence, tpc_start);
        return active;
    }

    uint32_t add_mme(DirectPlan& pl, const MmeTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c0,
                     bool is_final = false, int wait_sob_override = -2, uint32_t wait_tgt_override = 0,
                     std::array<int, 4> ptags = {-1, -1, -1, -1}) {
        const int wsob = (wait_sob_override == -2) ? last_sob : wait_sob_override;
        const uint32_t wtgt = (wait_sob_override == -2) ? last_credits : wait_tgt_override;
        const int ssob = is_final ? -1 : next_sob++;
        pl.add_mme(tmpl, a, b, c0, 0, wsob, wtgt, ssob, ptags);
        if (!is_final) {
            last_sob = ssob;
            last_credits = tmpl.signal_count;
        }
        return tmpl.signal_count;
    }

    uint32_t add_mme_into(DirectPlan& pl, const MmeTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c0,
                          int wsob, uint32_t wtgt, int ssob, std::array<int, 4> ptags = {-1, -1, -1, -1}) {
        pl.add_mme(tmpl, a, b, c0, 0, wsob, wtgt, ssob, ptags);
        return tmpl.signal_count;
    }
};

inline void finish_draft_conf(DirectRuntime& rt,
                              uint64_t mtp_conf_addr,
                              bool want_conf,
                              bool has_conf_head,
                              bool conf_debug,
                              int rank,
                              int B_local,
                              std::vector<float>& out_probs) {
    if (!want_conf && !conf_debug) return;
    const size_t n = size_t(B_local) * 5;
    if (has_conf_head) {
        std::vector<float> raw(n * 64u);
        rt.pdma_d2h_sync(mtp_conf_addr, raw.data(), uint32_t(raw.size() * sizeof(float)));
        out_probs.resize(n);
        for (size_t i = 0; i < n; ++i) {
            out_probs[i] = raw[i * 64u];
        }
    } else {
        out_probs.assign(n, 1.0f);
    }
    if (conf_debug && rank == 0 && B_local > 0) {
        double step_sum[5]{};
        float p_min = 1.0f, p_max = 0.0f;
        for (int b = 0; b < B_local; ++b) {
            for (int k = 0; k < 5; ++k) {
                const float p = out_probs[size_t(b) * 5 + size_t(k)];
                step_sum[k] += double(p);
                p_min = std::min(p_min, p);
                p_max = std::max(p_max, p);
            }
        }
        const double inv_b = 1.0 / double(B_local);
        std::fprintf(stderr,
                     "[g2m-conf] rank=%d B=%d mean_p=[%.3f,%.3f,%.3f,%.3f,%.3f] range=[%.3f,%.3f]\n",
                     rank, B_local,
                     step_sum[0] * inv_b, step_sum[1] * inv_b, step_sum[2] * inv_b,
                     step_sum[3] * inv_b, step_sum[4] * inv_b,
                     p_min, p_max);
    }
}

}  // namespace g2m::dsv41_detail
