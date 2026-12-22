// SPDX-License-Identifier: Apache-2.0
// Layer 2: Model-agnostic unified ServingEngine (chunked prefill, short-batch prefill,
// batched decode + speculative hysteresis + Leviathan T>0, Guided JSON FSM, prefix cache,
// flight recorder, HPU vision draining, immediate release_slot, graceful drain).
#pragma once

#include "g2m/guided_decoding.hpp"
#include "g2m/model_backend.hpp"
#include "g2m/serving_control_laws.hpp"
#include "g2m/serving_frontend.hpp"
#include "g2m/vision_encoder.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace g2m {

struct DpReplicaStats;

// Shared CPU sampling helpers (supports optional GuidedDecoder bitset masking).
int32_t serving_argmax(const float* v, size_t n);
float serving_log_softmax_prob(const float* logits, size_t n, int32_t tok);
int32_t serving_sample_logits(float* logits, size_t n, const SamplingParams& sp,
                              const std::vector<int32_t>& prompt_ids,
                              const std::vector<int32_t>& gen_ids,
                              uint64_t seed, float* out_lp,
                              const GuidedDecoder* guided = nullptr,
                              GuidedMaskStats* guided_stats = nullptr);

struct ServingEngineConfig {
    FrontendConfig frontend{};
    std::string arch_name = "generic";
    std::string topology_label = "TP1";
    std::string profile_name = "interactive";
    int dp_size = 1;
    int tp_size = 1;
    int max_slots = 8;
    int kv_cap = 2048;
    size_t prompt_logprobs_cap = 8192;
    size_t idle_slice_toks = 2048;
    size_t active_slice_toks = 128;
    int prefill_share_pct = 50;
    size_t short_batch_max_prompt = 64;
    size_t short_batch_max_slots = 8;
    size_t max_rpc_tokens_cap = 0;  // 0 = unlimited
    bool enable_prefix_cache_save = true;
    std::string flight_recorder_path;
};

class ServingEngine final : public ServingBackend {
public:
    ServingEngine(ModelBackend& backend,
                  const Tokenizer& tok,
                  const ChatCodec& codec,
                  std::shared_ptr<VisionPipeline> vision,
                  const GuidedVocabIndex* guided_vocab,
                  const ServingEngineConfig& cfg);
    ~ServingEngine() override;

    ServingEngine(const ServingEngine&) = delete;
    ServingEngine& operator=(const ServingEngine&) = delete;

    const Tokenizer& tokenizer() const override { return tok_; }
    const ChatCodec& chat_codec() const override { return codec_; }
    const FrontendConfig& config() const override { return cfg_.frontend; }
    std::shared_ptr<VisionSidecarClient> vision_client() const override { return vision_client_; }
    FlightRecorder* flight_recorder() override { return &flight_recorder_; }
    FrontendCounters& counters() override { return counters_; }
    const GuidedVocabIndex* guided_vocab() const override { return guided_vocab_; }
    bool is_draining() const override { return draining_.load(std::memory_order_acquire); }
    bool supports_prompt_logprobs() const override { return true; }
    bool is_prompt_logprobs_over_cap(size_t n_tokens) const override {
        return n_tokens > cfg_.prompt_logprobs_cap;
    }
    bool validate_guided_spec(const std::string& wire_spec, std::string& err_msg) override;
    bool submit_request(std::shared_ptr<FrontendRequest> req, std::string& err_msg, int& http_status) override;
    ModelsMetadata models_metadata() const override;
    void populate_health(ojson& j) const override;
    void append_prometheus_metrics(std::string& out) const override;

    void export_dp_stats(DpReplicaStats& out) const;
    void wake_scheduler();
    void begin_drain();
    void shutdown();

    bool encode_vision_rpc(const std::vector<VisionImageReqSpec>& specs,
                           std::vector<VisionEncodedSpan>& out_spans,
                           std::string& err, int& out_http_status,
                           std::string& used_endpoint, bool& allow_sidecar_fallback);

private:
    struct ActiveSlot {
        std::shared_ptr<FrontendRequest> req;
        std::vector<int32_t> gen_ids;
        int32_t cur_tok = -1;
        bool active = false;
        bool prefilling = false;
        bool prefill_reset_done = false;
        size_t prefill_off = 0;
        size_t prefix_restored_len = 0;
        std::unique_ptr<MmappedVlSpans> vl_mm;
        size_t prompt_len = 0;
        int max_tokens = 0;
        int gen_count = 0;
        size_t max_stop_len = 0;
        std::string decoded_tail;
        std::unique_ptr<Detokenizer> detok;
        GuidedDecoder guided;
        bool guided_active = false;
    };

    void finish_slot(int s, int32_t tok, const char* reason, float lp);
    void deliver_token(int s, int32_t tok, float lp);
    bool admit_slot(int s, std::shared_ptr<FrontendRequest> req);
    double step_prefill_slice(int s, size_t max_slice_toks);
    double step_prefill_short_batch(const std::vector<int>& short_slots);
    void decode_step_all();
    void abort_pending();
    void sched_loop();

    ModelBackend& backend_;
    const Tokenizer& tok_;
    const ChatCodec& codec_;
    std::shared_ptr<VisionPipeline> vision_;
    std::shared_ptr<VisionSidecarClient> vision_client_;
    const GuidedVocabIndex* guided_vocab_ = nullptr;
    GuidedGrammarCache grammar_cache_{64};
    GuidedMaskStats guided_stats_{};
    ServingEngineConfig cfg_{};
    FrontendCounters counters_{};
    FlightRecorder flight_recorder_{};

    std::atomic<bool> draining_{false};
    std::atomic<bool> stop_sched_{false};
    std::atomic<bool> shutdown_done_{false};

    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::deque<std::shared_ptr<FrontendRequest>> pending_q_;
    bool aux_wake_ = false;

    std::atomic<uint64_t> gen_tokens_total_{0};
    std::atomic<uint64_t> decode_steps_total_{0};
    std::atomic<uint64_t> spec_steps_total_{0};
    std::atomic<uint64_t> spec_drafted_total_{0};
    std::atomic<uint64_t> spec_accepted_total_{0};
    std::atomic<uint64_t> spec_emitted_tokens_total_{0};

    double pf_credit_ms_ = 0.0;
    int pf_rr_ = 0;
    SpecBatchHysteresis spec_hyst_{};
    std::vector<float> logits_batch_;
    std::vector<ActiveSlot> slots_;
    std::thread sched_thread_;
};

}  // namespace g2m
