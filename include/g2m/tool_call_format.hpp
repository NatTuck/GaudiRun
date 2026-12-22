#pragma once

// Model-agnostic OpenAI tool schema normalization & DSML structured tool-call tag markers.
// Shared by g2m_text (GuidedDecoder) and model-specific chat codecs without coupling g2m_text to any model engine.

#include <nlohmann/json.hpp>

#include <string>
#include <string_view>
#include <utility>

namespace g2m::tool_format {

using ojson = nlohmann::ordered_json;

inline constexpr std::string_view kDsmlToken = "｜DSML｜";
inline constexpr std::string_view kCallsOpen = "<｜DSML｜ calls>";
inline constexpr std::string_view kCallsClose = "</｜DSML｜ calls>";
inline constexpr std::string_view kInvokePrefix = "<｜DSML｜ invoke";
inline constexpr std::string_view kInvokeClose = "</｜DSML｜ invoke>";
inline constexpr std::string_view kParamPrefix = "<｜DSML｜ parameter";
inline constexpr std::string_view kParamClose = "</｜DSML｜ parameter>";

// Back off split point so we never slice in the middle of a UTF-8 multi-byte character.
inline size_t utf8_safe_prefix_len(std::string_view s, size_t max_len) {
    if (max_len >= s.size()) return s.size();
    size_t n = max_len;
    while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0u) == 0x80u) {
        --n;
    }
    return n;
}

inline std::pair<std::string, std::string> split_tool_name(const std::string& raw_name,
                                                           const std::string& explicit_ns = {}) {
    const size_t pos = raw_name.find("::");
    if (pos != std::string::npos) {
        return {raw_name.substr(0, pos), raw_name.substr(pos + 2)};
    }
    return {explicit_ns, raw_name};
}

inline std::string tool_name_for_encoding(const ojson& fn_obj, const std::string& fallback_ns = {}) {
    std::string ns = fallback_ns;
    if (fn_obj.contains("namespace")) {
        const auto& nsv = fn_obj["namespace"];
        if (nsv.is_string()) {
            ns = nsv.get<std::string>();
        } else if (nsv.is_object() && nsv.contains("name") && nsv["name"].is_string()) {
            ns = nsv["name"].get<std::string>();
        }
    }
    const std::string raw = (fn_obj.contains("name") && fn_obj["name"].is_string())
                                ? fn_obj["name"].get<std::string>()
                                : std::string{};
    auto [final_ns, bare] = split_tool_name(raw, ns);
    return final_ns.empty() ? bare : (final_ns + "::" + bare);
}

inline ojson tools_from_openai_format(const ojson& tools_arr) {
    ojson functions = ojson::array();
    if (!tools_arr.is_array()) return functions;
    for (const auto& tool : tools_arr) {
        if (!tool.is_object()) continue;
        ojson fn;
        if (tool.contains("function") && tool["function"].is_object()) {
            fn = tool["function"];
        } else if (tool.contains("custom") && tool["custom"].is_object()) {
            fn = tool["custom"];
        } else if (tool.contains("name") && tool["name"].is_string()) {
            fn = tool;
        } else {
            continue;
        }
        if (tool.contains("namespace") && !tool["namespace"].is_null()) {
            fn["namespace"] = tool["namespace"];
        }
        fn["name"] = tool_name_for_encoding(fn);
        if (fn.contains("namespace")) {
            const auto ns_val = fn["namespace"];
            fn.erase("namespace");
            if (ns_val.is_object() && ns_val.contains("description") && ns_val["description"].is_string() &&
                !ns_val["description"].get<std::string>().empty()) {
                const std::string prev_desc = (fn.contains("description") && fn["description"].is_string())
                                                  ? fn["description"].get<std::string>()
                                                  : std::string{};
                fn["description"] = ns_val["description"].get<std::string>() + "\n" + prev_desc;
            }
        }
        functions.push_back(std::move(fn));
    }
    return functions;
}

}  // namespace g2m::tool_format
