// Host-mmap read-only Engram table reader + exact n-gram hashing (layers 1 & 14 of DeepSeek-V4.1-Flash).
// Zero duplication of the 203 GiB safetensors shards (model-00047/00048); gathers 24x256 E4M3FN+E8M0 rows
// directly on CPU into pinned BF16 staging buffers (< 15 us/token) for Direct PDMA upload.
#pragma once

#include "g2m/numeric.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace g2m {

struct EngramMeta {
    uint32_t vocab_size = 0;
    uint32_t compressed_vocab_size = 0;
    uint32_t pad_id = 0;
    uint32_t n_layers = 0;
    uint32_t max_ngram_size = 0;
    uint32_t n_heads = 0;
    uint32_t layer_ids[2] = {1, 14};
    uint64_t num_embeddings[2] = {0, 0};
    std::vector<int32_t> token_map;          // [vocab_size]
    int64_t primes[2][3][8]{};               // [2][max_ngram-1][8]
    int64_t offsets[2][24]{};                // [2][24]
    int64_t multipliers[2][4]{};             // [2][max_ngram]
};

class EngramTable {
public:
    EngramTable(const std::string& meta_bin_path, const std::string& ckpt_dir);
    ~EngramTable();
    EngramTable(const EngramTable&) = delete;
    EngramTable& operator=(const EngramTable&) = delete;

    static constexpr int32_t kImageTokenId = 129264;
    static constexpr int32_t kDeadToken = -1;

    const EngramMeta& meta() const { return meta_; }

    // Compress a single raw token id; image spans (129264) map to DEAD (-1) per official engram.py.
    int32_t compress_token(int32_t tid) const {
        if (tid == kImageTokenId) return kDeadToken;
        return (tid >= 0 && uint32_t(tid) < meta_.vocab_size)
                   ? meta_.token_map[size_t(tid)]
                   : int32_t(meta_.pad_id);
    }

    // Compute exact 24 n-gram hash IDs for each layer_idx (0=layer 1, 1=layer 14) given full sequence compressed
    // token history `comp_hist` (length >= start_pos + seqlen) and output `hashes_out` of size seqlen * 24.
    void compute_hashes(int layer_idx,
                        const std::vector<int32_t>& comp_hist,
                        int start_pos,
                        int seqlen,
                        int64_t* hashes_out) const;

    // Append raw token_ids to compressed history starting at start_pos (resizing if needed).
    void push_tokens(std::vector<int32_t>& comp_hist, int start_pos, const int32_t* token_ids, int seqlen) const;

    // Issue async NVMe readahead (MADV_WILLNEED) for all (seqlen * 24) rows without faulting yet.
    void prefetch_bf16(int layer_idx, const int64_t* hashes, int seqlen) const;

    // Dequantize (seqlen * 24) rows of 256 dims -> BF16 [seqlen, 6144] (call after prefetch_bf16).
    void gather_bf16(int layer_idx, const int64_t* hashes, int seqlen, uint16_t* dst_bf16) const;

    // Gather & dequantize (seqlen * 24) rows of 256 dims -> BF16 [seqlen, 6144] directly into dst_bf16.
    void lookup_bf16(int layer_idx, const int64_t* hashes, int seqlen, uint16_t* dst_bf16) const;

    // Convenience: compute_hashes + lookup_bf16 in one call.
    void lookup_tokens_bf16(int layer_idx,
                            const std::vector<int32_t>& comp_hist,
                            int start_pos,
                            int seqlen,
                            uint16_t* dst_bf16,
                            int64_t* optional_hashes_out = nullptr) const;

    // Persistent zero-spawn async L1+L14 gather for C1 decode (eliminates per-step pthread_create!).
    void start_async_pair(const int64_t* h_l1, uint16_t* dst_l1,
                          const int64_t* h_l14, uint16_t* dst_l14, int seqlen) const;
    void wait_async_l1() const;
    void wait_async_l14() const;

private:
    struct MmapShard {
        int fd = -1;
        void* map = nullptr;
        size_t size = 0;
        uint64_t w_off = 0;              // file byte offset of embed.weight
        uint64_t s_off = 0;              // file byte offset of embed.scale
        const uint8_t* w_ptr = nullptr;  // [num_embeddings, 256] E4M3FN
        const uint8_t* s_ptr = nullptr;  // [num_embeddings, 8]   E8M0
    };

    static constexpr size_t kCacheEntries = 65536;  // 32 MiB host RAM per shard (read-only weight cache)
    static constexpr size_t kCacheMask = kCacheEntries - 1;
    static constexpr size_t kLockStripes = 1024;
    struct RowCacheEntry {
        uint64_t rid = ~uint64_t(0);
        uint16_t bf16[256]{};
    };

    EngramMeta meta_;
    MmapShard shards_[2];
    float e4m3_lut_[256]{};
    float e8m0_lut_[256]{};
    bool use_madvise_ = true;
    bool use_pread_ = true;
    mutable std::vector<RowCacheEntry> cache_[2];
    mutable std::unique_ptr<std::atomic<uint64_t>[]> cache_hint_[2];
    mutable std::array<std::atomic_flag, kLockStripes> cache_locks_[2];

    static size_t cache_slot(uint64_t rid) {
        return size_t((rid * 11400714819323198485ull) >> 48) & kCacheMask;
    }

    // Persistent lightweight 8-thread pool (zero per-step pthread_create + zero mmap_lock!)
    mutable std::mutex pool_call_mu_;
    mutable std::mutex pool_mu_;
    mutable std::condition_variable pool_cv_;
    mutable std::condition_variable pool_done_cv_;
    std::vector<std::thread> pool_workers_;
    mutable std::function<void(int, int)> pool_fn_;
    mutable int pool_gen_ = 0;
    mutable int pool_active_ = 0;
    bool pool_stop_ = false;

    // Persistent 1-thread async dispatcher for overlapped C1 L1->L14 Engram gathers (0 pthread_create/step)
    mutable std::mutex async_mu_;
    mutable std::condition_variable async_cv_;
    mutable std::condition_variable async_done_cv_;
    std::thread async_worker_;
    mutable const int64_t* async_h_l1_ = nullptr;
    mutable uint16_t* async_dst_l1_ = nullptr;
    mutable const int64_t* async_h_l14_ = nullptr;
    mutable uint16_t* async_dst_l14_ = nullptr;
    mutable int async_seqlen_ = 0;
    mutable uint64_t async_gen_ = 0;
    mutable uint64_t async_l1_done_gen_ = 0;
    mutable uint64_t async_l14_done_gen_ = 0;
    bool async_stop_ = false;

    void open_shard(int idx, const std::string& path, int layer_id);
    void run_parallel(int n_tasks, const std::function<void(int, int)>& fn) const;
};

}  // namespace g2m
