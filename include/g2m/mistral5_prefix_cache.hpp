// SPDX-License-Identifier: Apache-2.0
// Layer 3b: Mistral 5 Nano Content-Hashed Prefix Cache — thin adapter over Layer-2 UnifiedRadixPrefixCache.
// Synapse-free header: preserves 100% existing public API.
#pragma once

#include "g2m/prefix_radix_cache.hpp"
#include "g2m/unified_prefix_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace g2m {

struct M5PrefixLayout {
    static constexpr uint32_t kBlockTokens = 256u;
    uint32_t n_mqa = 8u;
    uint32_t has_mtp = 0u;
    uint32_t n_gdp = 32u;
    uint32_t head_dim = 256u;
    uint32_t index_head_dim = 128u;
    uint32_t hidden = 3072u;
    uint32_t gdp_conv_layer_bytes = 0u;  // (conv_k - 1) * gdp_conv_dim_loc * 2
    uint32_t gdp_ssm_layer_bytes = 0u;   // gdp_heads_loc * 64 * 128 * 4
    uint32_t tp_rank = 0u;
    uint32_t tp_world = 1u;

    uint32_t n_mqa_tot() const noexcept { return n_mqa + (has_mtp ? 1u : 0u); }
    uint64_t row_bytes_per_mqa() const noexcept {
        return uint64_t(head_dim) * 2ull + uint64_t(head_dim) * 2ull + uint64_t(index_head_dim) * 2ull;
    }
    uint64_t layer_block_bytes() const noexcept { return uint64_t(kBlockTokens) * row_bytes_per_mqa(); }
    uint64_t block_bytes() const noexcept { return uint64_t(n_mqa_tot()) * layer_block_bytes(); }
    uint32_t tail_mtp_rows(uint32_t prefix_len) const noexcept {
        const uint32_t nb = prefix_len / kBlockTokens;
        const uint32_t tail = prefix_len % kBlockTokens;
        if (!has_mtp || tail == 0u) return 0u;
        return (nb == 0u) ? (tail > 0u ? tail - 1u : 0u) : tail;
    }
    uint64_t tail_kv_bytes(uint32_t prefix_len) const noexcept {
        const uint32_t tail = prefix_len % kBlockTokens;
        if (tail == 0u) return 0ull;
        const uint64_t main_b = uint64_t(n_mqa) * uint64_t(tail) * row_bytes_per_mqa();
        const uint64_t mtp_b = uint64_t(tail_mtp_rows(prefix_len)) * row_bytes_per_mqa();
        return main_b + mtp_b;
    }
    uint64_t gdp_conv_bytes() const noexcept { return uint64_t(n_gdp) * uint64_t(gdp_conv_layer_bytes); }
    uint64_t gdp_ssm_bytes() const noexcept { return uint64_t(n_gdp) * uint64_t(gdp_ssm_layer_bytes); }
    uint64_t last_h_bytes() const noexcept { return has_mtp ? uint64_t(hidden) * 2ull : 0ull; }
    uint64_t layout_hash() const noexcept;
};

struct M5BoundarySnapshot {
    uint32_t prefix_len = 0u;
    std::vector<uint8_t> tail_kv;
    std::vector<uint8_t> gdp_conv;
    std::vector<uint8_t> gdp_ssm;
    std::vector<uint16_t> last_h;
    uint64_t byte_size() const noexcept {
        return tail_kv.size() + gdp_conv.size() + gdp_ssm.size() + last_h.size() * sizeof(uint16_t);
    }
};

struct M5PrefixKeys {
    uint32_t prefix_len = 0u;
    std::vector<PrefixHash128> block_keys;
    PrefixHash128 anchor_key{};
    PrefixHash128 full_key{};
};

PrefixHash128 compute_m5_model_fingerprint(const std::string& g2w_path,
                                           const M5PrefixLayout& layout,
                                           const std::string& salt,
                                           bool include_rank) noexcept;

M5PrefixKeys compute_m5_prefix_keys(const int32_t* tokens,
                                    size_t prefix_len,
                                    const std::vector<VlPrefixSpan>* vl_spans = nullptr) noexcept;

struct M5PrefixCacheConfig {
    uint64_t ram_budget_bytes = 2048ull << 20;
    std::string disk_dir;
    uint64_t disk_max_bytes = 16384ull << 20;
    PrefixHash128 model_fp{};
    PrefixHash128 block_fp{};
    bool write_shared_blocks_to_disk = true;
    std::function<uint64_t(void*, size_t)> map_host_pcie;
    std::function<void(uint64_t)> unmap_host_pcie;
};

struct M5BlockSlotBuf {
    uint8_t* host_ptr = nullptr;
    uint64_t dev_va = 0u;
    uint32_t slab_idx = 0u;
    uint32_t slot_idx = 0u;
};

struct M5PrefixMatch {
    uint32_t prefix_len = 0u;
    PrefixHash128 full_key{};
    std::vector<PrefixHash128> block_keys;
};

struct M5RestoreBundle {
    std::vector<const uint8_t*> block_ptrs;
    std::vector<uint64_t> block_dev_vas;
    std::shared_ptr<const M5BoundarySnapshot> snap;
};

struct M5PrefixCacheStats {
    uint64_t budget_bytes = 0u;
    uint64_t used_bytes = 0u;
    uint64_t num_blocks = 0u;
    uint64_t num_ckpts = 0u;
    uint64_t hits = 0u;
    uint64_t misses = 0u;
    uint64_t cached_tokens_total = 0u;
    uint64_t disk_hits = 0u;
    uint64_t disk_writes = 0u;
    uint64_t disk_corrupt_rejects = 0u;
};

class Mistral5PrefixCache {
public:
    Mistral5PrefixCache(const M5PrefixLayout& layout, const M5PrefixCacheConfig& cfg);
    ~Mistral5PrefixCache();

    Mistral5PrefixCache(const Mistral5PrefixCache&) = delete;
    Mistral5PrefixCache& operator=(const Mistral5PrefixCache&) = delete;

    const M5PrefixLayout& layout() const noexcept { return layout_; }
    const M5PrefixCacheConfig& config() const noexcept { return cfg_; }
    UnifiedRadixPrefixCache& unified_cache() noexcept { return *core_; }

    bool match_longest(const int32_t* tokens,
                       size_t max_len,
                       const std::vector<VlPrefixSpan>* vl_spans,
                       M5PrefixMatch& out) const;

    bool has_checkpoint(PrefixHash128 full_key) const;
    std::vector<uint32_t> missing_block_indices(const M5PrefixKeys& keys) const;
    bool prepare_restore(const M5PrefixKeys& keys, M5RestoreBundle& out);

    // Zero-copy slab staging API for PCIe DevVA PDMA scatter.
    std::vector<M5BlockSlotBuf> acquire_missing_blocks(const M5PrefixKeys& keys,
                                                       std::vector<uint32_t>& out_missing_indices);
    void release_uncommitted_blocks(const std::vector<M5BlockSlotBuf>& bufs);
    void commit_checkpoint(const M5PrefixKeys& keys,
                           const std::vector<uint32_t>& new_blk_indices,
                           std::vector<M5BlockSlotBuf>&& new_blks,
                           M5BoundarySnapshot&& snap);

    // Host-vector convenience wrapper (delegates through UnifiedRadixPrefixCache slab pool).
    void insert_checkpoint(const M5PrefixKeys& keys,
                           const std::vector<uint32_t>& new_blk_indices,
                           std::vector<std::vector<uint8_t>>&& new_blk_data,
                           M5BoundarySnapshot&& snap);

    void record_hit(uint32_t cached_tokens) noexcept;
    void record_miss() noexcept;
    M5PrefixCacheStats stats() const noexcept;

private:
    struct HashKey {
        uint64_t h1 = 0u;
        uint64_t h2 = 0u;
        bool operator==(const HashKey& o) const noexcept { return h1 == o.h1 && h2 == o.h2; }
    };
    struct HashKeyHasher {
        size_t operator()(const HashKey& k) const noexcept {
            uint64_t x = k.h1 ^ (k.h2 * 0x9e3779b97f4a7c15ull);
            x ^= x >> 30;
            x *= 0xbf58476d1ce4e5b9ull;
            x ^= x >> 27;
            x *= 0x94d049bb133111ebull;
            x ^= x >> 31;
            return size_t(x);
        }
    };

    M5PrefixLayout layout_{};
    M5PrefixCacheConfig cfg_{};
    std::unique_ptr<UnifiedRadixPrefixCache> core_;
    mutable std::mutex snap_mu_;
    std::unordered_map<HashKey, std::shared_ptr<const M5BoundarySnapshot>, HashKeyHasher> decoded_snaps_;
};

}  // namespace g2m
