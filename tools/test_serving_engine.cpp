// SPDX-License-Identifier: Apache-2.0
// L0 Pure-CPU Unit Test for Layer-2 ServingEngine + ICD-V2-4 5-Primitive ModelBackend
// (HTTP round-trip, Guided JSON FSM override, Leviathan T>0 speculative bursts,
//  prefix cache Match/Restore/Save, cancel + immediate release_slot, graceful drain).
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "g2m/ep_comm.hpp"
#include "g2m/guided_decoding.hpp"
#include "g2m/mistral_chat_codec.hpp"
#include "g2m/model_backend.hpp"
#include "g2m/serving_dp_router.hpp"
#include "g2m/serving_engine.hpp"
#include "g2m/tokenizer.hpp"
#include "httplib/httplib.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace g2m;

namespace {

constexpr int32_t kEosId = 2;
constexpr int32_t kThinkCloseId = 6;
constexpr int32_t kByteBase = 16;   // token = 16 + byte_value for bytes 0..255
constexpr int32_t kVocabSize = 272; // 16 specials + 256 single-byte tokens

class TestChatParser final : public ChatStreamParser {
public:
    explicit TestChatParser(ChatStreamCallbacks cb) : cb_(std::move(cb)) {}
    void push(std::string_view chunk) override {
        if (alive_ && cb_.on_content) alive_ = cb_.on_content(std::string(chunk));
    }
    void finish() override {}
    bool alive() const noexcept override { return alive_; }
    bool calls_closed() const noexcept override { return false; }
    bool saw_tool_calls() const noexcept override { return false; }

private:
    ChatStreamCallbacks cb_;
    bool alive_ = true;
};

class TestChatCodec final : public ChatCodec {
public:
    std::string format_chat(const ojson& messages, const ojson*, const ojson*, const Tokenizer&,
                            bool enable_thinking, int, const std::string&, const std::string&,
                            bool) const override {
        std::string s;
        for (const auto& m : messages) {
            if (m.contains("content") && m["content"].is_string()) {
                s += m["content"].get<std::string>();
            }
        }
        if (enable_thinking) s += "[THINK]";
        return s;
    }
    FrontendVlEncodedChat format_chat_vl(const ojson& messages, const ojson* tools, const ojson* rf,
                                         const Tokenizer& tok, bool enable_thinking, int effort,
                                         const std::string& tc_mode, const std::string& forced,
                                         bool parallel) const override {
        FrontendVlEncodedChat out;
        out.text_parts.push_back(format_chat(messages, tools, rf, tok, enable_thinking, effort, tc_mode, forced, parallel));
        return out;
    }
    bool messages_have_tool_history(const ojson&) const override { return false; }
    bool has_calls_close_marker(std::string_view) const override { return false; }
    bool supports_dsml_guided_tools() const noexcept override { return false; }
    int32_t image_token_id() const noexcept override { return 10; }
    std::string_view think_end_marker() const noexcept override { return "</think>"; }
    int32_t think_end_token_id() const noexcept override { return kThinkCloseId; }
    ParsedChatCompletion parse_completion(std::string_view text, bool enable_thinking, bool, uint64_t, size_t) const override {
        ParsedChatCompletion out;
        if (enable_thinking) {
            const size_t p = text.find("</think>");
            if (p != std::string_view::npos) {
                out.reasoning_content = std::string(text.substr(0, p));
                out.content = std::string(text.substr(p + 8));
                return out;
            }
        }
        out.content = std::string(text);
        return out;
    }
    std::unique_ptr<ChatStreamParser> make_stream_parser(bool, bool, uint64_t, ChatStreamCallbacks cb,
                                                         size_t) const override {
        return std::make_unique<TestChatParser>(std::move(cb));
    }
};

// Mock backend implementing all 5 ICD-V2-4 primitives.
// Emits programmable byte sequences via logits or greedy argmax, tracks prefix/spec/release calls.
class MockModelBackend final : public ModelBackend {
public:
    MockModelBackend() {
        caps_.model_family = "mock-v24";
        caps_.architecture_tag = "Mock-ICD-V2-4";
        caps_.world_size = 1;
        caps_.tp_size = 1;
        caps_.dp_groups = 1;
        caps_.ep_size = 1;
        caps_.max_seq_len = 4096;
        caps_.max_slots_per_rank = 4;
        caps_.vocab_size = kVocabSize;
        caps_.supports_paged_kv = true;
        caps_.supports_speculative_decode = true;
        caps_.supports_guided_decoding = true;
    }

    const ModelCapabilities& capabilities() const noexcept override { return caps_; }
    HbmBudgetSnapshot hbm_budget_snapshot() const override {
        HbmBudgetSnapshot hb{};
        hb.kv_pages_total = 1024;
        hb.kv_pages_used = active_slots_held.load();
        hb.synapse_free_bytes = 8ull << 30;
        hb.code_pool_cap_bytes = 75ull << 20;
        return hb;
    }
    size_t slot_position(int slot) const noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        return (slot >= 0 && slot < 4) ? slot_pos_[slot] : 0u;
    }
    bool can_admit_slot_tokens(size_t) const noexcept override { return true; }
    void release_slot(int slot) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot >= 0 && slot < 4) {
            slot_pos_[slot] = 0u;
            slot_seq_idx_[slot] = 0u;
        }
        release_calls.fetch_add(1);
    }
    void poll_auxiliary_work() override { aux_polls.fetch_add(1); }
    void shutdown() override { shutdown_calls.fetch_add(1); }

    void set_scripted_bytes(const std::string& s, bool include_eos = true) {
        std::lock_guard<std::mutex> lk(mu_);
        scripted_.clear();
        for (unsigned char c : s) scripted_.push_back(kByteBase + int32_t(c));
        if (include_eos) scripted_.push_back(kEosId);
    }

    void prefill_chunk(const PrefillChunkRequest& req, PrefillChunkResult& out) override {
        out = PrefillChunkResult{};
        std::lock_guard<std::mutex> lk(mu_);
        if (req.reset_slot_first) {
            slot_pos_[req.slot] = 0u;
            slot_seq_idx_[req.slot] = 0u;
        }
        slot_pos_[req.slot] += req.n_tokens;
        prefill_calls.fetch_add(1);
        if (!req.want_logits && !req.want_argmax) {
            return;
        }
        const int32_t tok = next_scripted_locked(req.slot);
        if (req.want_logits) {
            out.logits.assign(size_t(kVocabSize), -10.0f);
            if (force_illegal_first_tok) {
                // Make 'X' highest logit, valid '{' second-highest so Guided JSON must override argmax!
                out.logits[size_t(kByteBase + 'X')] = 50.0f;
                out.logits[size_t(kByteBase + '{')] = 40.0f;
            } else if (penalty_probe_mode) {
                // Prompt contains 'a' (kByteBase+'a'): make 'a' slightly higher than 'b' so
                // repetition_penalty > 1.2 flips argmax from 'a' to 'b', while penalty == 1.0 keeps 'a'.
                out.logits[size_t(kByteBase + 'a')] = 10.0f;
                out.logits[size_t(kByteBase + 'b')] = 9.0f;
            } else {
                out.logits[size_t(tok)] = 50.0f;
            }
        } else {
            out.next_token = tok;
        }
    }

    DecodeStepResult decode_step(const DecodeStepRequest& req) override {
        DecodeStepResult r{};
        std::lock_guard<std::mutex> lk(mu_);
        slot_pos_[req.slot] += 1u;
        r.accepted_count = 1;
        r.tokens[0] = next_scripted_locked(req.slot);
        return r;
    }

    void decode_batch(const DecodeBatchRequest& req, DecodeBatchResult& out) override {
        out = DecodeBatchResult{};
        std::lock_guard<std::mutex> lk(mu_);
        if (req.spec_gamma > 0 && !req.want_logits) {
            spec_calls.fetch_add(1);
            if (!req.sampling.empty()) {
                last_spec_temp.store(req.sampling[0].temperature);
                last_spec_top_p.store(req.sampling[0].top_p);
                last_spec_min_p.store(req.sampling[0].min_p);
                if (req.sampling[0].temperature > 0.1f) {
                    saw_nonzero_temp_spec.store(true);
                }
            }
            out.used_spec = true;
            out.drafted = uint32_t(req.slots.size() * size_t(req.spec_gamma));
            out.accepted = uint32_t(req.slots.size());
            out.bursts.resize(req.slots.size());
            for (size_t i = 0; i < req.slots.size(); ++i) {
                const int s = req.slots[i];
                const int32_t t0 = next_scripted_locked(s);
                out.bursts[i].push_back(t0);
                slot_pos_[s] += 1u;
                if (t0 != kEosId && req.rem_tokens[i] >= 2u) {
                    const int32_t t1 = next_scripted_locked(s);
                    out.bursts[i].push_back(t1);
                    slot_pos_[s] += 1u;
                }
            }
            return;
        }
        out.next_tokens.resize(req.slots.size(), kEosId);
        if (req.want_logits) out.logits.assign(req.slots.size() * size_t(kVocabSize), -10.0f);
        for (size_t i = 0; i < req.slots.size(); ++i) {
            const int s = req.slots[i];
            slot_pos_[s] += 1u;
            const int32_t tok = next_scripted_locked(s);
            out.next_tokens[i] = tok;
            if (req.want_logits) {
                float* row = out.logits.data() + i * size_t(kVocabSize);
                if (force_illegal_first_tok && tok == kByteBase + '{') {
                    row[size_t(kByteBase + 'X')] = 50.0f;
                    row[size_t(tok)] = 40.0f;
                } else {
                    row[size_t(tok)] = 50.0f;
                }
            }
        }
    }

    bool slot_spec_ready(int) const noexcept override { return true; }
    int spec_depth() const noexcept override { return 3; }

    void prefix_capture_restore(const PrefixTransferRequest& req, PrefixTransferResult& out) override {
        out = PrefixTransferResult{};
        if (req.mode == PrefixTransferMode::Match && req.n_prompt_ids >= 32u && cached_prefix_len_ > 0u) {
            out.ok = true;
            out.matched_len = std::min(cached_prefix_len_, req.n_prompt_ids);
            out.elapsed_ms = 0.4;
            if (req.record_telemetry) saw_record_telemetry.store(true);
            prefix_matches.fetch_add(1);
        } else if (req.mode == PrefixTransferMode::Restore && cached_prefix_len_ > 0u) {
            out.ok = true;
            out.matched_len = req.prefix_len;
            out.elapsed_ms = 12.3;
            prefix_restores.fetch_add(1);
        } else if (req.mode == PrefixTransferMode::Save) {
            cached_prefix_len_ = req.prefix_len;
            out.ok = true;
            out.matched_len = req.prefix_len;
            prefix_saves.fetch_add(1);
        }
    }

    std::atomic<uint64_t> active_slots_held{0};
    std::atomic<uint64_t> release_calls{0};
    std::atomic<uint64_t> aux_polls{0};
    std::atomic<uint64_t> shutdown_calls{0};
    std::atomic<uint64_t> prefill_calls{0};
    std::atomic<uint64_t> spec_calls{0};
    std::atomic<bool> saw_nonzero_temp_spec{false};
    std::atomic<float> last_spec_temp{-1.0f};
    std::atomic<float> last_spec_top_p{-1.0f};
    std::atomic<float> last_spec_min_p{-1.0f};
    std::atomic<uint64_t> prefix_matches{0};
    std::atomic<uint64_t> prefix_restores{0};
    std::atomic<uint64_t> prefix_saves{0};
    std::atomic<bool> saw_record_telemetry{false};
    bool force_illegal_first_tok = false;
    bool penalty_probe_mode = false;

private:
    int32_t next_scripted_locked(int slot) {
        if (slow_delay_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(slow_delay_ms));
        }
        if (scripted_.empty()) return kEosId;
        const size_t idx = slot_seq_idx_[slot];
        if (idx >= scripted_.size()) return kEosId;
        slot_seq_idx_[slot] = idx + 1u;
        return scripted_[idx];
    }

    mutable std::mutex mu_;
    ModelCapabilities caps_{};
    size_t slot_pos_[4]{};
    size_t slot_seq_idx_[4]{};
    size_t cached_prefix_len_ = 0u;
    std::vector<int32_t> scripted_;
public:
    int slow_delay_ms = 0;
};

std::string write_mock_tekken() {
    const std::string path = "/tmp/g2m_serving_eng_mock_tekken.json";
    static const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    auto b64_1 = [&](uint8_t b) {
        std::string s;
        s.push_back(kB64[b >> 2]);
        s.push_back(kB64[(b & 3) << 4]);
        s.append("==");
        return s;
    };
    ojson j;
    j["config"] = {
        {"pattern", "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|\\s+|."},
        {"default_vocab_size", kVocabSize},
        {"default_num_special_tokens", kByteBase},
    };
    ojson vocab = ojson::array();
    for (int b = 0; b < 256; ++b) {
        vocab.push_back({{"rank", b}, {"token_bytes", b64_1(uint8_t(b))}});
    }
    j["vocab"] = std::move(vocab);
    j["special_tokens"] = ojson::array({
        {{"rank", 0}, {"token_str", "<unk>"}, {"is_control", true}},
        {{"rank", 1}, {"token_str", "<s>"}, {"is_control", true}},
        {{"rank", 2}, {"token_str", "</s>"}, {"is_control", true}},
        {{"rank", 6}, {"token_str", "</think>"}, {"is_control", true}},
        {{"rank", 10}, {"token_str", "[IMG]"}, {"is_control", true}},
    });
    std::FILE* f = std::fopen(path.c_str(), "wb");
    assert(f != nullptr);
    const std::string d = j.dump();
    assert(std::fwrite(d.data(), 1, d.size(), f) == d.size());
    std::fclose(f);
    return path;
}

}  // namespace

int main() {
    const std::string tok_path = write_mock_tekken();
    Tokenizer tok(tok_path);
    GuidedVocabIndex gv(tok, kEosId, kThinkCloseId);
    assert(gv.ready() && gv.vocab_size() == size_t(kVocabSize));

    TestChatCodec codec;
    MockModelBackend backend;
    auto vp = std::make_shared<VisionPipeline>();
    vp->init_sidecar("", "", 5000, 3072u);

    ServingEngineConfig cfg;
    cfg.arch_name = "mock";
    cfg.topology_label = "TP1";
    cfg.profile_name = "interactive";
    cfg.max_slots = 4;
    cfg.kv_cap = 4096;
    cfg.frontend.served_name = "mock-v24";
    cfg.frontend.max_seq_len = 4096;
    cfg.frontend.gen_seq_cap = 4096;
    cfg.frontend.max_conc = 4;
    cfg.frontend.max_queue = 16;
    cfg.frontend.default_max_tokens = 64;
    cfg.frontend.log_requests = false;
    cfg.enable_prefix_cache_save = true;

    ServingEngine engine(backend, tok, codec, vp, &gv, cfg);
    httplib::Server svr;
    register_frontend_routes(svr, engine);
    const int port = svr.bind_to_any_port("127.0.0.1");
    assert(port > 0);
    std::thread http_thr([&]() { svr.listen_after_bind(); });
    httplib::Client cli("127.0.0.1", port);

    // 1. Basic health/metrics/models + default_temperature=1.0 / default_top_p=1.0
    assert(cfg.frontend.default_temperature == 1.0f);
    assert(cfg.frontend.default_top_p == 1.0f);
    auto r_h = cli.Get("/health");
    assert(r_h && r_h->status == 200 && r_h->body.find("\"guided_decoding\":true") != std::string::npos);
    {
        auto jh = nlohmann::json::parse(r_h->body);
        assert(jh["default_temperature"].get<double>() == 1.0);
        assert(jh["default_top_p"].get<double>() == 1.0);
    }
    auto r_mod = cli.Get("/v1/models");
    assert(r_mod && r_mod->status == 200);
    {
        auto jm = nlohmann::json::parse(r_mod->body);
        assert(jm["data"][0]["default_temperature"].get<double>() == 1.0);
        assert(jm["data"][0]["default_top_p"].get<double>() == 1.0);
    }
    auto r_m = cli.Get("/metrics");
    assert(r_m && r_m->status == 200 && r_m->body.find("g2m_requests_total") != std::string::npos);

    // 2. Greedy chat + immediate release_slot + EOS not inflated in completion_tokens / logprobs + single-counted metrics
    backend.set_scripted_bytes("OK!");
    const uint64_t rel_before = backend.release_calls.load();
    auto r1 = cli.Post("/v1/chat/completions",
                       R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"max_tokens":16,"temperature":0.0,"logprobs":true})",
                       "application/json");
    assert(r1 && r1->status == 200 && r1->body.find("\"OK!\"") != std::string::npos);
    {
        auto j1 = nlohmann::json::parse(r1->body);
        assert(j1["usage"]["completion_tokens"].get<int>() == 3);
        assert(j1["choices"][0]["logprobs"]["token_ids"].size() == 3u);
        assert(engine.counters().wall_count.load() == 1u);
        assert(engine.counters().req_done_stop.load() == 1u);
    }
    assert(backend.release_calls.load() > rel_before);
    std::printf("[PASS] (1) HTTP /health + /metrics + greedy chat + EOS non-inflation + single-counted metrics\n");

    // 2b. Malformed JSON field types MUST return HTTP 400 (never 500) + make_comm_options mask check
    {
        for (const char* bad_body : {
                 R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"stream":"yes"})",
                 R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"ignore_eos":123})",
                 R"({"model":123,"messages":[{"role":"user","content":"hi"}]})",
                 R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"return_tokens_as_token_ids":"yes"})",
                 R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"stream_options":"bad"})",
                 R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"max_tokens":5000000000})",
                 R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"logprobs":5000000000})",
                 R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"repeat_penalty":0.0})",
                 R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"repeat_penalty":-1.0})",
                 R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"repeat_penalty":"1.1"})",
                 R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"repeat_penalty":true})",
                 R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"min_p":-0.01})",
                 R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"min_p":1.01})",
                 R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"min_p":"0.1"})",
                 R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"min_p":true})",
             }) {
            auto rb = cli.Post("/v1/chat/completions", bad_body, "application/json");
            assert(rb && rb->status == 400);
        }
        // null stream/ignore_eos/model must gracefully fall back to defaults (HTTP 200)
        backend.set_scripted_bytes("OK");
        auto rnull = cli.Post("/v1/chat/completions",
                              R"({"model":null,"messages":[{"role":"user","content":"hi"}],"stream":null,"ignore_eos":null,"max_tokens":8,"temperature":0.0})",
                              "application/json");
        assert(rnull && rnull->status == 200);
        // P0-7: make_comm_options dynamic card mask for modules 4..7 and 0..7
        const auto co47 = make_comm_options(CommBackendKind::Native, {4, 5, 6, 7});
        assert(co47.allowed_card_mask == 0xF0u && co47.allow_all_modules);
        const auto co07 = make_comm_options(CommBackendKind::Native, {0, 1, 2, 3, 4, 5, 6, 7});
        assert(co07.allowed_card_mask == 0xFFu && co07.allow_all_modules);
        std::printf("[PASS] (1b) Malformed JSON/64-bit-overflow->400, null defaults->200, make_comm_options 4..7/0..7 masks\n");
    }

    // 3. Guided JSON schema overrides illegal greedy first token 'X' -> '{' -> valid JSON!
    backend.force_illegal_first_tok = true;
    backend.set_scripted_bytes(R"({"answer":42})");
    auto r2 = cli.Post(
        "/v1/chat/completions",
        R"({"model":"mock-v24","messages":[{"role":"user","content":"json"}],"max_tokens":32,"temperature":0.0,"response_format":{"type":"json_schema","json_schema":{"name":"ans","schema":{"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"],"additionalProperties":false}}}})",
        "application/json");
    assert(r2 && r2->status == 200);
    auto j2 = nlohmann::json::parse(r2->body);
    const std::string c2 = j2["choices"][0]["message"]["content"].get<std::string>();
    auto parsed_c2 = nlohmann::json::parse(c2);
    assert(parsed_c2["answer"].get<int>() == 42);
    backend.force_illegal_first_tok = false;
    std::printf("[PASS] (2) Guided JSON Schema overrides illegal argmax -> %s\n", c2.c_str());

    // 4. Leviathan T>0 speculative decode path + omitted temperature uses default 1.0 + min_p propagation
    backend.set_scripted_bytes("DEF_OK");
    auto r_def = cli.Post("/v1/chat/completions",
                          R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"max_tokens":16})",
                          "application/json");
    assert(r_def && r_def->status == 200);
    assert(backend.last_spec_temp.load() == 1.0f);
    assert(backend.last_spec_top_p.load() == 1.0f);
    assert(backend.last_spec_min_p.load() == 0.0f);

    backend.set_scripted_bytes("SPEC_OK");
    auto r3 = cli.Post("/v1/chat/completions",
                       R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"max_tokens":16,"temperature":0.7,"top_p":0.95,"min_p":0.15})",
                       "application/json");
    assert(r3 && r3->status == 200);
    assert(backend.spec_calls.load() > 0u && backend.saw_nonzero_temp_spec.load());
    assert(backend.last_spec_min_p.load() > 0.14f && backend.last_spec_min_p.load() < 0.16f);

    // 4b. repeat_penalty alias + repetition_penalty precedence over repeat_penalty
    backend.penalty_probe_mode = true;
    backend.set_scripted_bytes("a");
    auto r_rp_alias = cli.Post(
        "/v1/chat/completions",
        R"({"model":"mock-v24","messages":[{"role":"user","content":"aaa"}],"max_tokens":1,"temperature":0.0,"repeat_penalty":2.0})",
        "application/json");
    assert(r_rp_alias && r_rp_alias->status == 200);
    {
        auto j_rp = nlohmann::json::parse(r_rp_alias->body);
        assert(j_rp["choices"][0]["message"]["content"].get<std::string>() == "b");
    }
    auto r_rp_prec_cpu = cli.Post(
        "/v1/chat/completions",
        R"({"model":"mock-v24","messages":[{"role":"user","content":"aaa"}],"max_tokens":1,"temperature":0.0,"repeat_penalty":2.0,"repetition_penalty":1.05})",
        "application/json");
    assert(r_rp_prec_cpu && r_rp_prec_cpu->status == 200);
    {
        auto j_rp_cpu = nlohmann::json::parse(r_rp_prec_cpu->body);
        assert(j_rp_cpu["choices"][0]["message"]["content"].get<std::string>() == "a");
    }
    auto r_rp_prec = cli.Post(
        "/v1/chat/completions",
        R"({"model":"mock-v24","messages":[{"role":"user","content":"aaa"}],"max_tokens":1,"temperature":0.0,"repeat_penalty":2.0,"repetition_penalty":1.0})",
        "application/json");
    assert(r_rp_prec && r_rp_prec->status == 200);
    {
        auto j_rp2 = nlohmann::json::parse(r_rp_prec->body);
        assert(j_rp2["choices"][0]["message"]["content"].get<std::string>() == "a");
    }
    backend.penalty_probe_mode = false;
    // 4c. serving_sample_logits min_p math (min_p=1.0 forces argmax; min_p=0.1 drops tail < 0.1*max)
    {
        const std::vector<int32_t> empty_ids;
        SamplingParams sp{};
        sp.temperature = 1.0f;
        sp.top_p = 1.0f;
        sp.min_p = 1.0f;
        for (uint64_t seed = 1; seed <= 64; ++seed) {
            float lcopy[4] = {2.0f, 4.0f, 0.0f, -1.0f};
            assert(serving_sample_logits(lcopy, 4, sp, empty_ids, empty_ids, seed, nullptr) == 1);
        }
        sp.min_p = 0.1f;
        for (uint64_t seed = 1; seed <= 128; ++seed) {
            float lcopy[4] = {2.0f, 4.0f, 0.0f, -1.0f};
            const int32_t tok = serving_sample_logits(lcopy, 4, sp, empty_ids, empty_ids, seed, nullptr);
            assert(tok == 1 || tok == 0);
        }
    }
    std::printf("[PASS] (3) Default T=1.0, min_p propagation/math, repeat_penalty alias/precedence & Leviathan T>0 spec (spec_calls=%llu)\n",
                static_cast<unsigned long long>(backend.spec_calls.load()));

    // 5. Prefix cache Save -> Match -> Restore lifecycle (>32 tokens)
    const std::string long_prompt(48, 'A');
    backend.set_scripted_bytes("P1");
    auto rp1 = cli.Post("/v1/chat/completions",
                        std::string(R"({"model":"mock-v24","messages":[{"role":"user","content":")") + long_prompt +
                            R"("}],"max_tokens":8,"temperature":0.0})",
                        "application/json");
    assert(rp1 && rp1->status == 200);
    assert(backend.prefix_saves.load() >= 1u);
    backend.set_scripted_bytes("P2");
    auto rp2 = cli.Post("/v1/chat/completions",
                        std::string(R"({"model":"mock-v24","messages":[{"role":"user","content":")") + long_prompt +
                            R"("}],"max_tokens":8,"temperature":0.0})",
                        "application/json");
    assert(rp2 && rp2->status == 200);
    assert(backend.prefix_restores.load() >= 1u);
    assert(backend.saw_record_telemetry.load());
    {
        auto jp2 = nlohmann::json::parse(rp2->body);
        const double rst_ms = jp2["usage"]["prompt_cache_timing"]["restore_ms"].get<double>();
        assert(rst_ms >= 12.0 && rst_ms <= 12.6);  // rres.elapsed_ms (12.3), NOT mres.elapsed_ms (0.4)!
    }
    std::printf("[PASS] (4) Prefix cache Save/Match/Restore lifecycle + restore_ms=rres.elapsed_ms (saves=%llu, restores=%llu)\n",
                static_cast<unsigned long long>(backend.prefix_saves.load()),
                static_cast<unsigned long long>(backend.prefix_restores.load()));

    // 6. Mid-flight cancellation + immediate release_slot
    backend.slow_delay_ms = 10;
    backend.set_scripted_bytes(std::string(20, 'Z'), /*include_eos=*/false);
    auto creq = std::make_shared<FrontendRequest>();
    creq->prompt_ids = {1, kByteBase + 'a', kByteBase + 'b'};
    creq->max_tokens = 20;
    creq->t_enqueued = std::chrono::steady_clock::now();
    std::string cerr;
    int cst = 0;
    const uint64_t rel_c0 = backend.release_calls.load();
    assert(engine.submit_request(creq, cerr, cst) && cst == 200);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    creq->cancelled.store(true, std::memory_order_release);
    {
        std::unique_lock<std::mutex> ul(creq->mu);
        const bool done = creq->cv.wait_for(ul, std::chrono::seconds(5), [&]() { return creq->finished; });
        assert(done && creq->finish_reason == "abort");
    }
    assert(backend.release_calls.load() > rel_c0);
    backend.slow_delay_ms = 0;
    std::printf("[PASS] (5) Mid-flight cancel -> abort + immediate release_slot\n");

    // 7. Graceful drain rejects new requests with HTTP 503
    engine.begin_drain();
    auto r_drain = cli.Post("/v1/chat/completions",
                            R"({"model":"mock-v24","messages":[{"role":"user","content":"bye"}],"max_tokens":4})",
                            "application/json");
    assert(r_drain && r_drain->status == 503);
    engine.shutdown();
    assert(backend.shutdown_calls.load() == 1u);

    // 8. DpRouterServingBackend HPU vision RPC timeout must close vis_fd_ (no stream desync on req #2!)
    {
        int data_sv[2] = {-1, -1};
        int vis_sv[2] = {-1, -1};
        assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, data_sv) == 0);
        assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, vis_sv) == 0);
        DpSharedBoard board{};
        board.replicas[0].ready.store(1u, std::memory_order_release);
        DpRouterConfig rc{};
        rc.arch_name = "mock";
        rc.topo.dp_size = 1;
        rc.topo.tp_size = 1;
        rc.topo.label = "TP1";
        rc.use_hpu_vision_rpc = true;
        rc.vision_timeout_ms = 200;
        rc.vision_hidden_dim = 3072u;
        DpRouterServingBackend router(rc, tok, codec, &gv, std::vector<int>{data_sv[0]}, vis_sv[0], &board);
        auto vc = router.vision_client();
        assert(vc != nullptr && vc->enabled());

        // Peer sleeps past 200ms timeout, then writes huge garbage elen=0x7FFFFFFF to catch any unclosed socket!
        std::thread slow_peer([&]() {
            uint8_t sink[256];
            const ssize_t rn = ::read(vis_sv[1], sink, sizeof(sink));
            (void)rn;
            std::this_thread::sleep_for(std::chrono::milliseconds(320));
            const uint8_t bogus[10] = {1u, 0u, 0xC8, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0x7F};
            const ssize_t wn = ::send(vis_sv[1], bogus, sizeof(bogus), MSG_NOSIGNAL);
            (void)wn;
            ::close(vis_sv[1]);
        });

        std::vector<VisionImageReqSpec> specs = {{"data:image/png;base64,AA==", 256}};
        std::vector<VisionEncodedSpan> spans;
        std::string verr, uep;
        int vcode = 0;
        const bool ok1 = vc->encode_images(specs, spans, verr, vcode, uep);
        assert(!ok1 && vcode == 504);

        slow_peer.join();
        spans.clear();
        verr.clear();
        vcode = 0;
        const auto t2_0 = std::chrono::steady_clock::now();
        const bool ok2 = vc->encode_images(specs, spans, verr, vcode, uep);
        const double t2_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2_0).count();
        assert(!ok2 && vcode == 503 && t2_ms < 100.0);

        ::close(data_sv[1]);
        router.shutdown();
        std::printf("[PASS] (6) DpRouter HPU vision RPC timeout closes vis_fd_ (req1=504, req2=503 in %.1f ms, 0 desync)\n",
                    t2_ms);
    }

    svr.stop();
    http_thr.join();
    std::remove(tok_path.c_str());
    std::printf("[PASS] ALL test_serving_engine checks succeeded.\n");
    return 0;
}
