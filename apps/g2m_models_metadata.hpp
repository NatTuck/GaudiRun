#pragma once

// Pure OpenAI /v1/models capability metadata contract, decoupled from Dsv41Engine
// so CPU-only unit tests can verify the exact JSON shape without accelerator hardware.
//
// Client field conventions:
//   - Nest (`Nest.LLM.Discover`): reads `max_model_len` for context limit,
//     `input_modalities` (list containing "image") for multimodal support,
//     and `thinking_levels` for reasoning-effort levels.
//   - Olla: OpenAI-compatible / vLLM profiles read `max_model_len`; the SGLang
//     wire profile also defines `supports_vision` and `spec_decoding`.
//   - Wright (`ModelMetadata`): publishes `max_context_tokens`,
//     `supports_function_calling`, `supports_reasoning`, `supports_prompt_caching`,
//     `supports_prompt_logprobs`, `output_modalities`, `default_temperature`, `default_top_p`.
//   - GaudiRun omits `max_output_tokens` (requests may raise `max_tokens` above the
//     server default up to `max_seq_len - prompt_len`) and publishes `default_max_tokens` instead.

#include <nlohmann/json.hpp>

#include <cstdint>
#include <string>
#include <utility>

namespace g2m {
namespace srv_detail {

using ojson = nlohmann::ordered_json;

struct ModelsMetadata {
    std::string served_name;
    std::string ckpt_dir;
    int max_seq_len = 0;
    int default_max_tokens = 0;  // Server default when request omits max_tokens (requests may request more)
    bool supports_vision = false;
    bool supports_reasoning = false;
    bool supports_prompt_caching = false;
    bool supports_function_calling = true;
    bool supports_prompt_logprobs = true;
    bool spec_decoding = false;
    double default_temperature = 0.0;
    double default_top_p = 1.0;
};

inline ojson build_models_response(const ModelsMetadata& meta, int64_t created_unix) {
    ojson m;
    m["id"] = meta.served_name;
    m["object"] = "model";
    m["created"] = created_unix;
    m["owned_by"] = "g2m";
    m["max_model_len"] = meta.max_seq_len;
    m["max_context_tokens"] = meta.max_seq_len;
    m["default_max_tokens"] = meta.default_max_tokens;
    m["root"] = meta.ckpt_dir;
    m["supports_vision"] = meta.supports_vision;
    m["input_modalities"] = meta.supports_vision
                                ? ojson::array({"text", "image", "video"})
                                : ojson::array({"text"});
    m["output_modalities"] = ojson::array({"text"});
    m["supports_prompt_caching"] = meta.supports_prompt_caching;
    m["supports_function_calling"] = meta.supports_function_calling;
    m["supports_reasoning"] = meta.supports_reasoning;
    m["thinking_levels"] = meta.supports_reasoning
                               ? ojson::array({"low", "medium", "high", "xhigh", "max"})
                               : ojson::array();
    m["supports_prompt_logprobs"] = meta.supports_prompt_logprobs;
    m["spec_decoding"] = meta.spec_decoding;
    m["supports_speculative_decoding"] = meta.spec_decoding;
    m["default_temperature"] = meta.default_temperature;
    m["default_top_p"] = meta.default_top_p;

    ojson j;
    j["object"] = "list";
    j["data"] = ojson::array({std::move(m)});
    return j;
}

}  // namespace srv_detail
}  // namespace g2m
