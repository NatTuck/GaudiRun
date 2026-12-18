#pragma once

// Model-agnostic inference backend contract separating the generic Direct-SCAL foundation
// (g2m_runtime + g2m_serving) from model-specific engines (e.g., g2m_dsv41, future Qwen/GLM/DeepSeek-V5).
//
// Design rule: control-plane & lifecycle calls cross this lightweight virtual boundary; inner QMAN
// descriptor submission stays devirtualized inside each concrete backend (zero hot-path tax).

#include <cstdint>
#include <string>

namespace g2m {

struct ModelCapabilities {
    std::string model_family;
    std::string architecture_tag;
    int world_size = 1;
    int tp_size = 1;
    int dp_groups = 1;
    int ep_size = 1;
    int max_seq_len = 0;
    int max_slots_per_rank = 1;
    int vocab_size = 0;
    bool supports_paged_kv = false;
    bool supports_speculative_decode = false;
    bool supports_vision = false;
    bool supports_nvme_prefix_l2 = false;
    bool supports_guided_decoding = false;
};

struct HbmBudgetSnapshot {
    int rank = 0;
    uint64_t synapse_total_bytes = 0;
    uint64_t synapse_free_bytes = 0;
    uint64_t weights_bytes = 0;
    uint64_t kv_fix_bytes = 0;
    uint64_t kv_pool_bytes = 0;
    uint64_t scratch_bytes = 0;
    uint64_t code_pool_used_bytes = 0;
    uint64_t code_pool_cap_bytes = 0;
    uint64_t code_pool_evictions = 0;
    uint64_t kv_pages_used = 0;
    uint64_t kv_pages_total = 0;
    uint64_t host_kv_bytes = 0;
};

struct DecodeStepRequest {
    int slot = 0;
    int32_t token_id = 0;
    int32_t position = 0;
    int32_t target_k = 1;
    bool copy_logits = false;
};

struct DecodeStepResult {
    static constexpr int kMaxTokensPerStep = 12;
    int accepted_count = 0;
    int32_t tokens[kMaxTokensPerStep]{};
    float logprobs[kMaxTokensPerStep]{};
    double step_ms = 0.0;
};

class ModelBackend {
public:
    virtual ~ModelBackend() = default;

    virtual const ModelCapabilities& capabilities() const noexcept = 0;
    virtual HbmBudgetSnapshot hbm_budget_snapshot() const = 0;
    virtual DecodeStepResult decode_step(const DecodeStepRequest& req) = 0;
    virtual void release_slot(int slot) = 0;
    virtual void shutdown() = 0;
};

}  // namespace g2m
