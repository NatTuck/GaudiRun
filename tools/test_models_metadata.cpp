// CPU-only contract test for GET /v1/models capability metadata (Olla / Nest / Wright parity).
#include "g2m_models_metadata.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

using g2m::srv_detail::ModelsMetadata;
using g2m::srv_detail::build_models_response;
using ojson = nlohmann::ordered_json;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    } else {
        std::printf("[PASS] %s\n", msg);
    }
}

// Mirror Nest.LLM.Discover.extract_limit_from_model/1 priority:
// max_model_len -> context_length -> context_window -> olla.max_context_length -> meta.n_ctx.
int nest_extract_limit(const ojson& m) {
    for (const char* key : {"max_model_len", "context_length", "context_window"}) {
        if (m.contains(key) && m[key].is_number_integer() && m[key].get<int64_t>() > 0) {
            return m[key].get<int>();
        }
    }
    return 0;
}

// Mirror Nest.LLM.Discover.extract_multi_modal_from_model/1: image_input present iff
// "image" is in the published modality list.
bool nest_supports_image_input(const ojson& m) {
    if (m.contains("input_modalities") && m["input_modalities"].is_array()) {
        for (const auto& v : m["input_modalities"]) {
            if (v.is_string() && v.get<std::string>() == "image") return true;
        }
        return false;
    }
    return false;
}

// Mirror Olla's openAIParser / vllmParser / sglangParser: max_model_len > 0 populates
// Details.MaxContextLength. Also check the SGLang wire-schema fields supports_vision
// and spec_decoding (note: Olla's sglangParser itself only propagates MaxModelLen,
// Created, OwnedBy, and Parent into domain.ModelInfo, not SupportsVision/SpecDecoding).
bool olla_wire_context_and_sglang_fields(const ojson& m, int& ctx_len, bool& vision, bool& spec) {
    ctx_len = (m.contains("max_model_len") && m["max_model_len"].is_number_integer())
                  ? m["max_model_len"].get<int>() : 0;
    vision = m.value("supports_vision", false);
    spec = m.value("spec_decoding", false);
    return ctx_len > 0;
}

void test_full_multimodal_serving() {
    ModelsMetadata meta;
    meta.served_name = "DeepSeek-V4.1-Flash";
    meta.ckpt_dir = "/models/DeepSeek-V4.1-Flash-1214";
    meta.max_seq_len = 524288;
    meta.default_max_tokens = 32768;
    meta.supports_vision = true;
    meta.supports_reasoning = true;
    meta.supports_prompt_caching = true;
    meta.supports_function_calling = true;
    meta.supports_prompt_logprobs = true;
    meta.spec_decoding = true;
    meta.default_temperature = 0.0;
    meta.default_top_p = 1.0;

    const ojson resp = build_models_response(meta, 1700000000);
    check(resp.value("object", "") == "list", "top-level object is list");
    check(resp.contains("data") && resp["data"].is_array() && resp["data"].size() == 1,
          "data contains one model entry");
    const ojson m = resp["data"][0];

    check(m.value("id", "") == "DeepSeek-V4.1-Flash", "id matches served name");
    check(m.value("object", "") == "model", "entry object is model");
    check(m.value("created", int64_t(0)) == 1700000000, "created timestamp preserved");
    check(m.value("owned_by", "") == "g2m", "owned_by is g2m");
    check(m.value("root", "") == "/models/DeepSeek-V4.1-Flash-1214", "root preserved");

    check(m.value("max_model_len", 0) == 524288, "max_model_len is 524288");
    check(m.value("max_context_tokens", 0) == 524288, "max_context_tokens matches max_model_len");
    check(m.value("default_max_tokens", 0) == 32768, "default_max_tokens is 32768");
    check(!m.contains("max_output_tokens"), "max_output_tokens omitted (requests may exceed default)");
    check(nest_extract_limit(m) == 524288, "Nest discovers 512k context limit");
    int olla_ctx = 0; bool olla_vis = false, olla_spec = false;
    check(olla_wire_context_and_sglang_fields(m, olla_ctx, olla_vis, olla_spec) && olla_ctx == 524288,
          "Olla discovers 512k context limit");

    check(m.value("supports_vision", false), "supports_vision is true when VL enabled");
    check(nest_supports_image_input(m), "Nest detects image input modality");
    check(olla_vis, "SGLang wire field supports_vision is true");
    check(m["input_modalities"] == ojson::array({"text", "image", "video"}),
          "input_modalities advertises text, image, video");
    check(m["output_modalities"] == ojson::array({"text"}), "output_modalities is text");

    check(m.value("supports_prompt_caching", false), "supports_prompt_caching is true");
    check(m.value("supports_function_calling", false), "supports_function_calling is true");
    check(m.value("supports_reasoning", false), "supports_reasoning is true");
    check(m["thinking_levels"] == ojson::array({"low", "medium", "high", "xhigh", "max"}),
          "thinking_levels lists all accepted reasoning_effort levels");
    check(m.value("supports_prompt_logprobs", false), "supports_prompt_logprobs is true");
    check(olla_spec, "SGLang wire field spec_decoding is true");
    check(m.value("supports_speculative_decoding", false), "supports_speculative_decoding is true");
    check(m.value("default_temperature", -1.0) == 0.0, "default_temperature is 0.0");
    check(m.value("default_top_p", 0.0) == 1.0, "default_top_p is 1.0");

    // Round-trip through JSON text to verify wire serialization.
    const ojson reparsed = ojson::parse(resp.dump());
    check(reparsed == resp, "JSON round-trip preserves metadata");
}

void test_text_only_serving() {
    ModelsMetadata meta;
    meta.served_name = "DeepSeek-V4.1-Flash";
    meta.max_seq_len = 32768;
    meta.default_max_tokens = 4096;
    meta.supports_vision = false;
    meta.supports_reasoning = true;
    meta.supports_prompt_caching = false;
    meta.spec_decoding = false;

    const ojson resp = build_models_response(meta, 1700000001);
    const ojson m = resp["data"][0];
    check(!m.value("supports_vision", true), "supports_vision is false in text-only mode");
    check(!nest_supports_image_input(m), "Nest does not detect image input in text-only mode");
    check(m["input_modalities"] == ojson::array({"text"}), "input_modalities is [text] only");
    check(!m.value("supports_prompt_caching", true), "supports_prompt_caching is false when disabled");
    check(!m.value("spec_decoding", true), "spec_decoding is false when drafter disabled");
    check(nest_extract_limit(m) == 32768, "Nest still discovers 32k context limit");
}

void test_non_reasoning_serving() {
    ModelsMetadata meta;
    meta.served_name = "text-only-model";
    meta.max_seq_len = 8192;
    meta.default_max_tokens = 1024;
    meta.supports_vision = false;
    meta.supports_reasoning = false;

    const ojson resp = build_models_response(meta, 1700000002);
    const ojson m = resp["data"][0];
    check(!m.value("supports_reasoning", true), "supports_reasoning is false when unsupported");
    check(m.contains("thinking_levels") && m["thinking_levels"].is_array() && m["thinking_levels"].empty(),
          "thinking_levels serializes as [] when reasoning unsupported");
    const ojson reparsed = ojson::parse(resp.dump());
    check(reparsed["data"][0]["thinking_levels"] == ojson::array(),
          "thinking_levels [] survives JSON wire round-trip");
}

}  // namespace

int main() {
    test_full_multimodal_serving();
    test_text_only_serving();
    test_non_reasoning_serving();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL PASS: models metadata contract verified\n");
    return 0;
}
