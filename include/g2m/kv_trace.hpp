#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace g2m {

// Exact binary ABI mirror of mflashkv_sim/trace_io.py (G2MKVT v1).
inline constexpr uint32_t kKvTraceFlagCandBlocks = 1u << 0;
inline constexpr uint32_t kKvTraceFlagCandScores = 1u << 1;
inline constexpr uint32_t kKvTraceFlagMultiSlot  = 1u << 2;

inline constexpr uint8_t kKvTracePhaseDecode     = 0;
inline constexpr uint8_t kKvTracePhaseVerify     = 1;
inline constexpr uint8_t kKvTracePhasePrefill    = 2;
inline constexpr uint8_t kKvTracePhaseSlotReset  = 3;
inline constexpr uint8_t kKvTracePhaseSlotPause  = 4;
inline constexpr uint8_t kKvTracePhaseSlotResume = 5;

struct alignas(8) G2mKvTraceHeader {
    char     magic[8];
    uint32_t flags;
    uint16_t max_slots;
    uint16_t topk;
    uint16_t cand_blocks_k;
    uint16_t reserved0;
    uint32_t max_seq_len;
    uint64_t record_count;
};
static_assert(sizeof(G2mKvTraceHeader) == 32, "G2mKvTraceHeader must be exactly 32 bytes");

struct alignas(8) G2mKvTraceRecordHeader {
    uint32_t step_id;
    uint8_t  phase;
    uint8_t  layer_id;
    uint8_t  kv_owner;
    uint8_t  ratio;
    uint16_t num_tokens;
    uint16_t num_cand_blocks;
    uint8_t  has_cand_scores;
    uint8_t  pad[3];
    uint16_t num_committed_rows;
    uint16_t pad2;
    uint32_t reserved_u32;
    uint64_t timestamp_us;
};
static_assert(sizeof(G2mKvTraceRecordHeader) == 32, "G2mKvTraceRecordHeader must be exactly 32 bytes");

// Phase 4A -> 4B zero-cost seam (ICD-4 §1 / SE-7):
// Per-layer local routed-expert frequency & activation histogram (40 layers x up to 128 local experts).
struct MoeRoutingHistogram {
    static constexpr int kNumLayers = 40;
    static constexpr int kMaxLocalExperts = 128;

    int rank = 0;
    int world_size = 4;
    int e_loc = 96;

    std::array<uint64_t, kNumLayers> decode_steps{};
    std::array<uint64_t, kNumLayers> decode_tokens{};
    std::array<std::array<uint64_t, kMaxLocalExperts>, kNumLayers> decode_token_hits{};
    std::array<std::array<uint64_t, kMaxLocalExperts>, kNumLayers> decode_active_steps{};

    std::array<uint64_t, kNumLayers> prefill_steps{};
    std::array<uint64_t, kNumLayers> prefill_tokens{};
    std::array<std::array<uint64_t, kMaxLocalExperts>, kNumLayers> prefill_token_hits{};
    std::array<std::array<uint64_t, kMaxLocalExperts>, kNumLayers> prefill_active_steps{};

    void reset(int rank_id, int ws, int local_experts);
    void record(int layer_id, const int32_t* raw_cnt, int n_experts, int num_tokens, bool is_decode);
    bool write_json(const std::string& path) const;
};

class KvTraceWriter {
public:
    KvTraceWriter() = default;
    ~KvTraceWriter();

    KvTraceWriter(const KvTraceWriter&) = delete;
    KvTraceWriter& operator=(const KvTraceWriter&) = delete;

    // Opens G2MKVT v1 binary trace (if write_kv_file=true, typically rank 0) and enables
    // MoE expert routing histogram capture (all ranks write `<path>.r<rank>.moe_hist.json` on close).
    void open(const std::string& path,
              int rank,
              int world_size,
              int e_loc,
              uint16_t max_slots,
              uint32_t max_seq_len,
              bool write_kv_file = true,
              uint16_t topk = 512,
              uint16_t cand_blocks_k = 2048);

    void close();

    bool enabled() const { return enabled_; }
    bool kv_file_open() const { return fp_ != nullptr; }
    uint64_t record_count() const { return record_count_; }
    uint32_t next_step_id() { return ++step_counter_; }
    uint32_t cur_step_id() const { return step_counter_; }

    void write_record(uint32_t step_id,
                      uint8_t phase,
                      uint8_t layer_id,
                      uint8_t kv_owner,
                      uint8_t ratio,
                      const int32_t* tok_slots,
                      const int32_t* tok_pos,
                      uint16_t num_tokens,
                      const int32_t* c_idxs,
                      const int32_t* committed_slots = nullptr,
                      const int32_t* committed_lrows = nullptr,
                      uint16_t num_committed_rows = 0,
                      const int32_t* cand_blocks = nullptr,
                      uint16_t num_cand_blocks = 0,
                      const float* cand_scores = nullptr);

    void write_slot_event(uint8_t phase, int slot);

    void record_moe_counts(int layer_id, const int32_t* raw_cnt, int n_experts, int num_tokens, bool is_decode) {
        if (!enabled_) return;
        moe_hist_.record(layer_id, raw_cnt, n_experts, num_tokens, is_decode);
    }

    const MoeRoutingHistogram& moe_histogram() const { return moe_hist_; }
    void flush_moe_histogram() const;

    static int layer_to_idx_group(int layer_id) {
        switch (layer_id) {
            case 2:  return 0;
            case 8:  return 1;
            case 14: return 2;
            case 20: return 3;
            case 24: return 4;
            case 28: return 5;
            case 32: return 6;
            case 36: return 7;
            default: return -1;
        }
    }

private:
    bool enabled_ = false;
    std::string base_path_;
    std::string moe_hist_path_;
    std::FILE* fp_ = nullptr;
    G2mKvTraceHeader hdr_{};
    uint64_t record_count_ = 0;
    uint32_t step_counter_ = 0;
    uint64_t start_us_ = 0;
    MoeRoutingHistogram moe_hist_{};
};

}  // namespace g2m
