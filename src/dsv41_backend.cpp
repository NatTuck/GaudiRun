#include "g2m/dsv41_backend.hpp"

#include <algorithm>
#include <chrono>

namespace g2m {

Dsv41ModelBackend::Dsv41ModelBackend(Dsv41Engine& engine, int rank, int world_size, int max_slots_per_rank,
                                     int vocab_size)
    : engine_(engine), rank_(rank) {
    caps_.model_family = "deepseek-v4.1-flash";
    caps_.architecture_tag = engine_.is_dp2_tp4()
                                 ? "DP2xTP4xEP8"
                                 : (engine_.tp4_dense_enabled()
                                        ? ("TP" + std::to_string(engine_.tp_size()) + "xEP" + std::to_string(world_size))
                                        : ("DP" + std::to_string(world_size) + "xEP" + std::to_string(world_size)));
    caps_.world_size = world_size;
    caps_.tp_size = engine_.tp_size();
    caps_.dp_groups = engine_.dp_groups();
    caps_.ep_size = world_size;
    caps_.max_seq_len = engine_.kv_max_pos();
    caps_.max_slots_per_rank = max_slots_per_rank;
    caps_.vocab_size = vocab_size;
    caps_.supports_paged_kv = engine_.kv_paged_enabled();
    caps_.supports_speculative_decode = engine_.dspark_enabled();
    caps_.supports_vision = engine_.bias_vl_loaded();
    caps_.supports_nvme_prefix_l2 = true;
    caps_.supports_guided_decoding = true;
}

HbmBudgetSnapshot Dsv41ModelBackend::hbm_budget_snapshot() const {
    const auto hb = engine_.hbm_breakdown();
    const auto kb = engine_.kv_budget();
    HbmBudgetSnapshot out;
    out.rank = rank_;
    out.synapse_total_bytes = hb.synapse_total_bytes;
    out.synapse_free_bytes = hb.synapse_free_bytes;
    out.weights_bytes = hb.weights_bytes;
    out.kv_fix_bytes = hb.kv_fix_bytes;
    out.kv_pool_bytes = hb.kv_pool_bytes;
    out.scratch_bytes = hb.scratch_bytes;
    out.code_pool_used_bytes = hb.code_pool_used_bytes;
    out.code_pool_cap_bytes = hb.code_pool_cap_bytes;
    out.code_pool_evictions = engine_.code_pool_eviction_count();
    out.kv_pages_total = uint64_t(std::max(0, kb.total_frames));
    out.kv_pages_used = uint64_t(std::max(0, kb.total_frames - kb.free_frames));
    out.host_kv_bytes = kb.host_private_bytes;
    return out;
}

DecodeStepResult Dsv41ModelBackend::decode_step(const DecodeStepRequest& req) {
    const auto t0 = std::chrono::steady_clock::now();
    const Dsv41StepResult step = engine_.decode_step(req.token_id, req.position, req.copy_logits, nullptr);
    const auto t1 = std::chrono::steady_clock::now();
    DecodeStepResult out;
    out.accepted_count = 1;
    out.tokens[0] = step.next_token;
    out.logprobs[0] = 0.0f;
    out.step_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

void Dsv41ModelBackend::release_slot(int slot) {
    engine_.kv_release(slot);
    engine_.reset_slot(slot);
}

void Dsv41ModelBackend::shutdown() {
    engine_.flush_kv_trace();
}

}  // namespace g2m
