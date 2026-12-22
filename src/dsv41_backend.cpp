// SPDX-License-Identifier: Apache-2.0
#include "g2m/dsv41_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <vector>

namespace g2m {

Dsv41ModelBackend::Dsv41ModelBackend(Dsv41Engine& engine,
                                     int rank,
                                     int world_size,
                                     int max_slots_per_rank,
                                     int vocab_size,
                                     PrefixShmPool* prefix_pool,
                                     VisionSidecarClient* vision_client)
    : engine_(engine),
      rank_(rank),
      prefix_pool_(prefix_pool),
      vision_client_(vision_client) {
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
    caps_.supports_vision = engine_.bias_vl_loaded() || (vision_client_ != nullptr && vision_client_->enabled());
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

size_t Dsv41ModelBackend::slot_position(int slot) const noexcept {
    (void)slot;
    return 0u;
}

bool Dsv41ModelBackend::can_admit_slot_tokens(size_t est_tokens) const noexcept {
    if (!engine_.kv_paged_enabled()) return true;
    const auto kb = engine_.kv_budget();
    if (kb.total_frames <= 0) return true;
    const int64_t est_pages = int64_t((est_tokens + 255u) / 256u);
    return int64_t(kb.admission_free_pages) >= est_pages;
}

void Dsv41ModelBackend::prefill_chunk(const PrefillChunkRequest& req, PrefillChunkResult& out) {
    const auto t0 = std::chrono::steady_clock::now();
    out = PrefillChunkResult{};
    if (!req.tokens || req.n_tokens == 0u) return;
    if (req.reset_slot_first) engine_.reset_slot(req.slot);

    std::vector<VlSpan> vl_spans;
    if (req.vl_spans && req.n_vl_spans > 0u) {
        vl_spans.reserve(req.n_vl_spans);
        for (size_t i = 0; i < req.n_vl_spans; ++i) {
            VlSpan vs{};
            vs.start_pos = req.vl_spans[i].start_pos;
            vs.n_tokens = req.vl_spans[i].n_tokens;
            vs.bf16_data = req.vl_spans[i].bf16_data;
            std::memcpy(vs.sha256.data(), req.vl_spans[i].sha256, 32u);
            vl_spans.push_back(vs);
        }
        engine_.set_active_vl_spans(&vl_spans);
    }

    const std::vector<int32_t> toks(req.tokens, req.tokens + req.n_tokens);
    Dsv41StepResult step{};
    try {
        step = engine_.prefill_slot(req.slot, toks, /*dp_mode=*/false, req.want_logits, nullptr,
                                    req.want_prompt_logprobs ? &out.prompt_lps : nullptr, false);
    } catch (...) {
        if (!vl_spans.empty()) engine_.set_active_vl_spans(nullptr);
        throw;
    }
    if (!vl_spans.empty()) engine_.set_active_vl_spans(nullptr);

    out.next_token = step.next_token;
    if (req.want_logits) out.logits = std::move(step.logits);
    out.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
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

int Dsv41ModelBackend::spec_depth() const noexcept {
    return engine_.dspark_enabled() ? 5 : 0;
}

void Dsv41ModelBackend::prefix_capture_restore(const PrefixTransferRequest& req, PrefixTransferResult& out) {
    (void)req;
    out = PrefixTransferResult{};
    if (!prefix_pool_ || !prefix_pool_->active()) return;
    // Full Track C radix + DevVA slab restore runs via Dsv41Engine::restore_kv_radix in the dedicated RPC path.
}

bool Dsv41ModelBackend::encode_vision(const VisionEncodeRequest& req, VisionEncodeResult& out) {
    out = VisionEncodeResult{};
    if (!vision_client_ || !vision_client_->enabled() || !req.specs) {
        out.err = "Vision sidecar is not configured";
        out.http_status = 400;
        return false;
    }
    std::vector<VisionImageReqSpec> specs(req.specs, req.specs + req.n_specs);
    out.ok = vision_client_->encode_images(specs, out.spans, out.err, out.http_status, out.used_endpoint);
    return out.ok;
}

void Dsv41ModelBackend::release_slot(int slot) {
    engine_.kv_release(slot);
    engine_.reset_slot(slot);
}

void Dsv41ModelBackend::shutdown() {
    engine_.flush_kv_trace();
}

}  // namespace g2m
