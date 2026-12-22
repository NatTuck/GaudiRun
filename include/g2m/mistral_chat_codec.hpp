#pragma once

// Mistral Tekken v15 Chat, Thinking ([THINK]/[/THINK]), and Tool-Call Codec
// Matches tekken.json v15 special tokens verified on NemoChonk-Nano-95B-A7B-Preview:
//   <s> (1), </s> (2), [INST] (3), [/INST] (4),
//   [AVAILABLE_TOOLS] (5), [/AVAILABLE_TOOLS] (6),
//   [TOOL_RESULTS] (7), [/TOOL_RESULTS] (8), [TOOL_CALLS] (9),
//   [SYSTEM_PROMPT] (17), [/SYSTEM_PROMPT] (18),
//   [ARGS] (32), [CALL_ID] (33), [THINK] (34), [/THINK] (35)

#include "g2m/tool_call_format.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace g2m::mistral_codec {

using ojson = nlohmann::ordered_json;

inline constexpr std::string_view kBosToken = "<s>";
inline constexpr std::string_view kEosToken = "</s>";
inline constexpr std::string_view kInstOpen = "[INST]";
inline constexpr std::string_view kInstClose = "[/INST]";
inline constexpr std::string_view kSysOpen = "[SYSTEM_PROMPT]";
inline constexpr std::string_view kSysClose = "[/SYSTEM_PROMPT]";
inline constexpr std::string_view kToolsOpen = "[AVAILABLE_TOOLS]";
inline constexpr std::string_view kToolsClose = "[/AVAILABLE_TOOLS]";
inline constexpr std::string_view kToolResultsOpen = "[TOOL_RESULTS]";
inline constexpr std::string_view kToolResultsClose = "[/TOOL_RESULTS]";
inline constexpr std::string_view kToolCalls = "[TOOL_CALLS]";
inline constexpr std::string_view kCallId = "[CALL_ID]";
inline constexpr std::string_view kArgs = "[ARGS]";
inline constexpr std::string_view kThinkOpen = "[THINK]";
inline constexpr std::string_view kThinkClose = "[/THINK]";

inline constexpr int32_t kBosId = 1;
inline constexpr int32_t kEosId = 2;
inline constexpr int32_t kInstOpenId = 3;
inline constexpr int32_t kInstCloseId = 4;
inline constexpr int32_t kToolCallsId = 9;
inline constexpr int32_t kArgsId = 32;
inline constexpr int32_t kCallIdId = 33;
inline constexpr int32_t kThinkOpenId = 34;
inline constexpr int32_t kThinkCloseId = 35;

struct ChatEncodeOptions {
    bool add_bos = true;
    bool enable_thinking = false;
    bool parallel_tool_calls = true;
    std::string tool_choice_mode = "auto";
    std::string forced_tool_name;
};

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ParsedCompletion {
    std::string reasoning_content;
    std::string content;
    std::vector<ParsedToolCall> tool_calls;
    bool calls_closed = false;
};

inline std::string json_str_or(const ojson& obj, const char* key, const std::string& def = {}) {
    if (!obj.is_object() || !obj.contains(key) || !obj[key].is_string()) return def;
    return obj[key].get<std::string>();
}

inline std::string extract_message_text(const ojson& msg) {
    if (!msg.contains("content") || msg["content"].is_null()) return {};
    const auto& c = msg["content"];
    if (c.is_string()) return c.get<std::string>();
    if (c.is_array()) {
        std::string out;
        for (const auto& part : c) {
            if (part.is_object() && json_str_or(part, "type") == "text" && part.contains("text") &&
                part["text"].is_string()) {
                out += part["text"].get<std::string>();
            }
        }
        return out;
    }
    return c.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

inline bool messages_have_tool_history(const ojson& messages) {
    if (!messages.is_array()) return false;
    for (const auto& m : messages) {
        if (!m.is_object()) continue;
        const std::string role = json_str_or(m, "role");
        if (role == "tool") return true;
        if (role == "assistant" && m.contains("tool_calls") && m["tool_calls"].is_array() &&
            !m["tool_calls"].empty()) {
            return true;
        }
    }
    return false;
}

inline ojson filter_mistral_tools(const ojson* tools, const ChatEncodeOptions& opt) {
    if (!tools || !tools->is_array() || tools->empty() || opt.tool_choice_mode == "none") {
        return ojson::array();
    }
    if (opt.tool_choice_mode == "function" && !opt.forced_tool_name.empty()) {
        ojson filtered = ojson::array();
        for (const auto& t : *tools) {
            if (!t.is_object()) continue;
            std::string nm;
            if (t.contains("function") && t["function"].is_object()) {
                nm = json_str_or(t["function"], "name");
            } else {
                nm = json_str_or(t, "name");
            }
            if (nm == opt.forced_tool_name) filtered.push_back(t);
        }
        if (!filtered.empty()) return filtered;
    }
    return *tools;
}

inline void append_mistral_tool_choice_guidance(std::string& system_text, bool has_tools,
                                                const ChatEncodeOptions& opt) {
    if (!has_tools || opt.tool_choice_mode == "none") return;
    auto add_line = [&](const std::string& line) {
        if (!system_text.empty()) system_text.append("\n\n");
        system_text.append(line);
    };
    if (opt.tool_choice_mode == "function" && !opt.forced_tool_name.empty()) {
        add_line("You must call the function '" + opt.forced_tool_name + "' using [TOOL_CALLS].");
    } else if (opt.tool_choice_mode == "required") {
        add_line("You must call at least one of the available tools using [TOOL_CALLS].");
    }
    if (!opt.parallel_tool_calls) {
        add_line("Call at most one tool per turn.");
    }
}

inline std::string encode_mistral_chat(const ojson& messages, const ojson* tools,
                                       const ojson* response_format, const ChatEncodeOptions& opt) {
    std::string out;
    if (opt.add_bos) out.append(kBosToken);

    std::string system_text;
    size_t idx = 0;
    if (messages.is_array()) {
        while (idx < messages.size() && messages[idx].is_object()) {
            const std::string role = json_str_or(messages[idx], "role");
            if (role != "system" && role != "developer") break;
            if (!system_text.empty()) system_text.push_back('\n');
            system_text += extract_message_text(messages[idx]);
            ++idx;
        }
    }

    if (response_format && response_format->is_object() && !response_format->empty()) {
        const std::string rtype = json_str_or(*response_format, "type");
        if (rtype == "json_object") {
            if (!system_text.empty()) system_text.append("\n\n");
            system_text.append("Respond with a valid JSON object only.");
        } else if (rtype == "json_schema" && response_format->contains("json_schema")) {
            if (!system_text.empty()) system_text.append("\n\n");
            system_text.append("Respond with valid JSON matching this schema:\n");
            system_text.append((*response_format)["json_schema"].dump(-1, ' ', false));
        }
    }

    const ojson effective_tools = filter_mistral_tools(tools, opt);
    append_mistral_tool_choice_guidance(system_text, !effective_tools.empty(), opt);

    if (!system_text.empty()) {
        out.append(kSysOpen);
        out.append(system_text);
        out.append(kSysClose);
    }

    if (!effective_tools.empty()) {
        out.append(kToolsOpen);
        out.append(effective_tools.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
        out.append(kToolsClose);
    }

    if (messages.is_array()) {
        for (; idx < messages.size(); ++idx) {
            const auto& m = messages[idx];
            if (!m.is_object()) continue;
            const std::string role = json_str_or(m, "role");
            if (role == "user") {
                out.append(kInstOpen);
                out.append(extract_message_text(m));
                out.append(kInstClose);
            } else if (role == "assistant") {
                if (m.contains("reasoning_content") && m["reasoning_content"].is_string() &&
                    !m["reasoning_content"].get<std::string>().empty()) {
                    out.append(kThinkOpen);
                    out.append(m["reasoning_content"].get<std::string>());
                    out.append(kThinkClose);
                }
                const std::string txt = extract_message_text(m);
                if (!txt.empty()) out.append(txt);
                if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                    for (const auto& tc : m["tool_calls"]) {
                        if (!tc.is_object()) continue;
                        const std::string cid = json_str_or(tc, "id", "call_0");
                        std::string fname;
                        std::string fargs = "{}";
                        if (tc.contains("function") && tc["function"].is_object()) {
                            fname = json_str_or(tc["function"], "name");
                            const auto& a = tc["function"].contains("arguments") ? tc["function"]["arguments"] : ojson("{}");
                            fargs = a.is_string() ? a.get<std::string>() : a.dump(-1, ' ', false);
                        }
                        out.append(kToolCalls);
                        out.append(fname);
                        out.append(kCallId);
                        out.append(cid);
                        out.append(kArgs);
                        out.append(fargs);
                    }
                }
                out.append(kEosToken);
            } else if (role == "tool") {
                out.append(kToolResultsOpen);
                out.append(extract_message_text(m));
                out.append(kToolResultsClose);
            } else if (role == "system" || role == "developer") {
                out.append(kSysOpen);
                out.append(extract_message_text(m));
                out.append(kSysClose);
            }
        }
    }

    if (opt.enable_thinking) {
        out.append(kThinkOpen);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Stage M4: Mistral 5 VL chat encoding (OpenAI image_url / Anthropic image / video_url)
// ---------------------------------------------------------------------------

struct VlMediaItem {
    enum class Kind { Image, Video };
    Kind kind = Kind::Image;
    std::string url;
    int max_n_token = 1024;
    int max_frames = 20;
    int target_total_tokens = 0;  // 0 -> auto
};

struct VlEncodedChat {
    // text_parts.size() == media_items.size() + 1;
    // media_items[i] is placed strictly between text_parts[i] and text_parts[i+1].
    std::vector<std::string> text_parts;
    std::vector<VlMediaItem> media_items;
    std::string error;  // non-empty on invalid media block or forbidden literal placeholder injection
};

inline bool vl_check_no_placeholder(const std::string& s, const char* where, std::string& err) {
    static constexpr std::string_view kForbidden[] = {"[IMG]", "[IMG_BREAK]", "[IMG_END]"};
    for (const std::string_view ph : kForbidden) {
        if (s.find(ph) != std::string::npos) {
            err = std::string(where) + " contains forbidden image placeholder '" + std::string(ph) +
                  "'. Provide images via image_url/image/video_url content blocks.";
            return false;
        }
    }
    return true;
}

inline bool parse_vl_media_block(const ojson& b, VlMediaItem& item, std::string& err) {
    const std::string bt = b.value("type", std::string{});
    auto str_or = [](const ojson& obj, const char* key, const char* def_val) -> std::string {
        if (obj.contains(key) && obj[key].is_string()) {
            const std::string v = obj[key].get<std::string>();
            if (!v.empty()) return v;
        }
        return std::string(def_val);
    };
    auto trim_ascii = [](const std::string& s) -> std::string {
        size_t lo = 0, hi = s.size();
        while (lo < hi && std::isspace(static_cast<unsigned char>(s[lo]))) ++lo;
        while (hi > lo && std::isspace(static_cast<unsigned char>(s[hi - 1]))) --hi;
        return s.substr(lo, hi - lo);
    };
    auto starts_with_icase = [](const std::string& s, std::string_view pfx) -> bool {
        if (s.size() < pfx.size()) return false;
        for (size_t i = 0; i < pfx.size(); ++i) {
            if (std::tolower(static_cast<unsigned char>(s[i])) !=
                std::tolower(static_cast<unsigned char>(pfx[i]))) return false;
        }
        return true;
    };
    if (bt == "image_url") {
        item.kind = VlMediaItem::Kind::Image;
        if (!b.contains("image_url") || b["image_url"].is_null()) {
            err = "image_url block missing 'image_url' field";
            return false;
        }
        const auto& iu = b["image_url"];
        if (iu.is_string()) {
            item.url = iu.get<std::string>();
        } else if (iu.is_object()) {
            item.url = str_or(iu, "url", "");
            if (iu.contains("detail") && iu["detail"].is_string()) {
                const std::string det = iu["detail"].get<std::string>();
                if (det == "low") item.max_n_token = 256;
                else if (det == "high") item.max_n_token = 1024;
            }
            if (iu.contains("max_n_token") && iu["max_n_token"].is_number_integer()) {
                item.max_n_token = std::clamp(iu["max_n_token"].get<int>(), 64, 2048);
            }
        } else {
            err = "image_url must be a string or object";
            return false;
        }
        if (b.contains("max_n_token") && b["max_n_token"].is_number_integer()) {
            item.max_n_token = std::clamp(b["max_n_token"].get<int>(), 64, 2048);
        }
        if (item.url.empty()) {
            err = "image_url block contains empty URL";
            return false;
        }
        return true;
    }
    if (bt == "image") {
        item.kind = VlMediaItem::Kind::Image;
        if (b.contains("source") && b["source"].is_object()) {
            const auto& src = b["source"];
            const std::string st = str_or(src, "type", "");
            if (st == "base64" && src.contains("data") && src["data"].is_string()) {
                const std::string sdata = trim_ascii(src["data"].get<std::string>());
                if (!sdata.empty()) {
                    const std::string mime = str_or(src, "media_type", "image/png");
                    item.url = "data:" + mime + ";base64," + sdata;
                }
            } else if (src.contains("url") && src["url"].is_string()) {
                item.url = src["url"].get<std::string>();
            }
        } else if (b.contains("url") && b["url"].is_string()) {
            item.url = b["url"].get<std::string>();
        } else if (b.contains("data") && b["data"].is_string()) {
            const std::string data = trim_ascii(b["data"].get<std::string>());
            if (!data.empty()) {
                if (starts_with_icase(data, "data:") || starts_with_icase(data, "http://") ||
                    starts_with_icase(data, "https://")) {
                    item.url = data;
                } else {
                    const std::string mime = str_or(b, "media_type", "image/png");
                    item.url = "data:" + mime + ";base64," + data;
                }
            }
        }
        if (b.contains("max_n_token") && b["max_n_token"].is_number_integer()) {
            item.max_n_token = std::clamp(b["max_n_token"].get<int>(), 64, 2048);
        }
        if (item.url.empty()) {
            err = "image block does not contain a valid source/url";
            return false;
        }
        return true;
    }
    if (bt == "video_url") {
        item.kind = VlMediaItem::Kind::Video;
        if (!b.contains("video_url") || b["video_url"].is_null()) {
            err = "video_url block missing 'video_url' field";
            return false;
        }
        const auto& vu = b["video_url"];
        if (vu.is_string()) {
            item.url = vu.get<std::string>();
        } else if (vu.is_object()) {
            item.url = str_or(vu, "url", "");
            if (vu.contains("max_frames") && vu["max_frames"].is_number_integer()) {
                item.max_frames = std::clamp(vu["max_frames"].get<int>(), 1, 32);
            }
            if (vu.contains("target_total_tokens") && vu["target_total_tokens"].is_number_integer()) {
                item.target_total_tokens = std::clamp(vu["target_total_tokens"].get<int>(), 4096, 16384);
            }
        } else {
            err = "video_url must be a string or object";
            return false;
        }
        if (b.contains("max_frames") && b["max_frames"].is_number_integer()) {
            item.max_frames = std::clamp(b["max_frames"].get<int>(), 1, 32);
        }
        if (b.contains("target_total_tokens") && b["target_total_tokens"].is_number_integer()) {
            item.target_total_tokens = std::clamp(b["target_total_tokens"].get<int>(), 4096, 16384);
        }
        if (item.url.empty()) {
            err = "video_url block contains empty URL";
            return false;
        }
        return true;
    }
    return false;
}

inline VlEncodedChat encode_mistral_chat_vl(const ojson& messages, const ojson* tools,
                                            const ojson* response_format, const ChatEncodeOptions& opt) {
    VlEncodedChat res;
    std::string out;
    if (opt.add_bos) out.append(kBosToken);

    auto fail = [&]() -> VlEncodedChat {
        res.text_parts.clear();
        res.media_items.clear();
        return res;
    };
    auto emit_media = [&](VlMediaItem item) {
        res.text_parts.push_back(std::move(out));
        out.clear();
        res.media_items.push_back(std::move(item));
    };
    auto append_checked = [&](const std::string& s, const char* where) -> bool {
        if (!vl_check_no_placeholder(s, where, res.error)) return false;
        out.append(s);
        return true;
    };
    // Emit a message's content (string or array of parts), splitting text_parts around media blocks.
    auto append_content = [&](const ojson& m, const char* where) -> bool {
        if (!m.contains("content") || m["content"].is_null()) return true;
        const auto& c = m["content"];
        if (c.is_string()) return append_checked(c.get<std::string>(), where);
        if (c.is_array()) {
            for (const auto& part : c) {
                if (!part.is_object()) continue;
                const std::string pt = json_str_or(part, "type");
                if (pt == "text") {
                    if (part.contains("text") && part["text"].is_string()) {
                        if (!append_checked(part["text"].get<std::string>(), where)) return false;
                    }
                } else if (pt == "image_url" || pt == "image" || pt == "video_url") {
                    VlMediaItem mi;
                    if (!parse_vl_media_block(part, mi, res.error)) return false;
                    emit_media(std::move(mi));
                }
            }
            return true;
        }
        return append_checked(extract_message_text(m), where);
    };

    std::string system_text;
    size_t idx = 0;
    if (messages.is_array()) {
        while (idx < messages.size() && messages[idx].is_object()) {
            const std::string role = json_str_or(messages[idx], "role");
            if (role != "system" && role != "developer") break;
            if (!system_text.empty()) system_text.push_back('\n');
            const std::string st = extract_message_text(messages[idx]);
            if (!vl_check_no_placeholder(st, "system content", res.error)) return fail();
            system_text += st;
            ++idx;
        }
    }

    if (response_format && response_format->is_object() && !response_format->empty()) {
        const std::string rtype = json_str_or(*response_format, "type");
        if (rtype == "json_object") {
            if (!system_text.empty()) system_text.append("\n\n");
            system_text.append("Respond with a valid JSON object only.");
        } else if (rtype == "json_schema" && response_format->contains("json_schema")) {
            if (!system_text.empty()) system_text.append("\n\n");
            system_text.append("Respond with valid JSON matching this schema:\n");
            system_text.append((*response_format)["json_schema"].dump(-1, ' ', false));
        }
    }

    const ojson effective_tools = filter_mistral_tools(tools, opt);
    append_mistral_tool_choice_guidance(system_text, !effective_tools.empty(), opt);

    if (!system_text.empty()) {
        out.append(kSysOpen);
        out.append(system_text);
        out.append(kSysClose);
    }

    if (!effective_tools.empty()) {
        out.append(kToolsOpen);
        out.append(effective_tools.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
        out.append(kToolsClose);
    }

    if (messages.is_array()) {
        for (; idx < messages.size(); ++idx) {
            const auto& m = messages[idx];
            if (!m.is_object()) continue;
            const std::string role = json_str_or(m, "role");
            if (role == "user") {
                out.append(kInstOpen);
                if (!append_content(m, "user content")) return fail();
                out.append(kInstClose);
            } else if (role == "assistant") {
                if (m.contains("reasoning_content") && m["reasoning_content"].is_string() &&
                    !m["reasoning_content"].get<std::string>().empty()) {
                    const std::string rc = m["reasoning_content"].get<std::string>();
                    if (!vl_check_no_placeholder(rc, "reasoning_content", res.error)) return fail();
                    out.append(kThinkOpen);
                    out.append(rc);
                    out.append(kThinkClose);
                }
                const std::string txt = extract_message_text(m);
                if (!vl_check_no_placeholder(txt, "assistant content", res.error)) return fail();
                if (!txt.empty()) out.append(txt);
                if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                    for (const auto& tc : m["tool_calls"]) {
                        if (!tc.is_object()) continue;
                        const std::string cid = json_str_or(tc, "id", "call_0");
                        std::string fname;
                        std::string fargs = "{}";
                        if (tc.contains("function") && tc["function"].is_object()) {
                            fname = json_str_or(tc["function"], "name");
                            const auto& a = tc["function"].contains("arguments") ? tc["function"]["arguments"] : ojson("{}");
                            fargs = a.is_string() ? a.get<std::string>() : a.dump(-1, ' ', false);
                        }
                        out.append(kToolCalls);
                        out.append(fname);
                        out.append(kCallId);
                        out.append(cid);
                        out.append(kArgs);
                        out.append(fargs);
                    }
                }
                out.append(kEosToken);
            } else if (role == "tool") {
                out.append(kToolResultsOpen);
                if (!append_content(m, "tool content")) return fail();
                out.append(kToolResultsClose);
            } else if (role == "system" || role == "developer") {
                out.append(kSysOpen);
                const std::string st = extract_message_text(m);
                if (!vl_check_no_placeholder(st, "system content", res.error)) return fail();
                out.append(st);
                out.append(kSysClose);
            }
        }
    }

    if (opt.enable_thinking) {
        out.append(kThinkOpen);
    }
    res.text_parts.push_back(std::move(out));
    return res;
}

inline ParsedCompletion parse_mistral_completion(std::string_view raw, bool enable_thinking,
                                                 bool parse_tools, uint64_t req_id = 0,
                                                 size_t max_tool_calls = 0) {
    ParsedCompletion out;
    std::string_view rest = raw;

    // Strip leading/trailing EOS marker if present
    while (rest.size() >= kEosToken.size() &&
           rest.substr(rest.size() - kEosToken.size()) == kEosToken) {
        rest.remove_suffix(kEosToken.size());
    }

    if (enable_thinking) {
        const size_t open_pos = rest.find(kThinkOpen);
        const size_t close_pos = rest.find(kThinkClose);
        if (open_pos == 0 && close_pos != std::string_view::npos) {
            out.reasoning_content.assign(rest.substr(kThinkOpen.size(), close_pos - kThinkOpen.size()));
            rest.remove_prefix(close_pos + kThinkClose.size());
        } else if (close_pos != std::string_view::npos) {
            out.reasoning_content.assign(rest.substr(0, close_pos));
            rest.remove_prefix(close_pos + kThinkClose.size());
        } else if (open_pos == 0) {
            out.reasoning_content.assign(rest.substr(kThinkOpen.size()));
            rest = {};
        } else {
            out.reasoning_content.assign(rest);
            rest = {};
        }
    }

    if (parse_tools) {
        const size_t tc_pos = rest.find(kToolCalls);
        if (tc_pos != std::string_view::npos) {
            out.content.assign(rest.substr(0, tc_pos));
            std::string_view cur = rest.substr(tc_pos);
            size_t tc_idx = 0;
            while (!cur.empty()) {
                if (max_tool_calls > 0 && tc_idx >= max_tool_calls) break;
                const size_t start = cur.find(kToolCalls);
                if (start == std::string_view::npos) break;
                cur.remove_prefix(start + kToolCalls.size());
                const size_t next_tc = cur.find(kToolCalls);
                std::string_view seg = (next_tc == std::string_view::npos) ? cur : cur.substr(0, next_tc);
                const size_t cid_pos = seg.find(kCallId);
                const size_t args_pos = seg.find(kArgs);
                if (args_pos == std::string_view::npos) break;
                ParsedToolCall tc;
                if (cid_pos != std::string_view::npos && cid_pos < args_pos) {
                    tc.name.assign(seg.substr(0, cid_pos));
                    tc.id.assign(seg.substr(cid_pos + kCallId.size(), args_pos - (cid_pos + kCallId.size())));
                } else {
                    tc.name.assign(seg.substr(0, args_pos));
                    tc.id = "call_" + std::to_string(req_id) + "_" + std::to_string(tc_idx);
                }
                tc.arguments_json.assign(seg.substr(args_pos + kArgs.size()));
                // Trim whitespace
                while (!tc.name.empty() && (tc.name.back() == ' ' || tc.name.back() == '\n' || tc.name.back() == '\r'))
                    tc.name.pop_back();
                while (!tc.id.empty() && (tc.id.back() == ' ' || tc.id.back() == '\n' || tc.id.back() == '\r'))
                    tc.id.pop_back();
                while (!tc.arguments_json.empty() &&
                       (tc.arguments_json.back() == ' ' || tc.arguments_json.back() == '\n' || tc.arguments_json.back() == '\r'))
                    tc.arguments_json.pop_back();
                if (!tc.name.empty()) {
                    out.tool_calls.push_back(std::move(tc));
                    ++tc_idx;
                }
                if (next_tc == std::string_view::npos) break;
                cur.remove_prefix(next_tc);
            }
            out.calls_closed = !out.tool_calls.empty();
            return out;
        }
    }

    out.content.assign(rest);
    return out;
}

class MistralStreamParser {
public:
    struct Callbacks {
        std::function<bool(const std::string&)> on_reasoning;
        std::function<bool(const std::string&)> on_content;
        std::function<bool(size_t, const std::string&, const std::string&)> on_tool_call_start;
        std::function<bool(size_t, const std::string&)> on_tool_call_args;
    };

    MistralStreamParser(bool enable_thinking, bool parse_tools, uint64_t req_id,
                        Callbacks cb, size_t max_tool_calls = 0)
        : enable_thinking_(enable_thinking),
          parse_tools_(parse_tools),
          in_think_(enable_thinking),
          req_id_(req_id),
          max_tool_calls_(max_tool_calls),
          cb_(std::move(cb)) {}

    void push(std::string_view chunk) {
        if (!alive_ || chunk.empty()) return;
        buf_.append(chunk);
        drain(false);
    }

    void finish() {
        if (!alive_) return;
        drain(true);
    }

    bool alive() const noexcept { return alive_; }
    bool calls_closed() const noexcept { return calls_closed_; }
    bool saw_tool_calls() const noexcept { return tc_emitted_ > 0 || calls_closed_; }

private:
    static size_t partial_tag_hold(std::string_view s, std::string_view tag) noexcept {
        const size_t lim = std::min(s.size(), tag.size() - 1);
        for (size_t k = lim; k > 0; --k) {
            if (s.substr(s.size() - k) == tag.substr(0, k)) return k;
        }
        return 0;
    }

    void drain(bool eof) {
        while (alive_ && !buf_.empty()) {
            if (in_think_) {
                if (!think_started_) {
                    if (buf_.size() < kThinkOpen.size()) {
                        if (kThinkOpen.substr(0, buf_.size()) == buf_ && !eof) break;
                        think_started_ = true;
                    } else {
                        if (buf_.compare(0, kThinkOpen.size(), kThinkOpen) == 0) {
                            buf_.erase(0, kThinkOpen.size());
                        }
                        think_started_ = true;
                        continue;
                    }
                }
                const size_t pos = buf_.find(kThinkClose);
                if (pos != std::string::npos) {
                    if (pos > 0 && cb_.on_reasoning) alive_ = cb_.on_reasoning(buf_.substr(0, pos));
                    buf_.erase(0, pos + kThinkClose.size());
                    in_think_ = false;
                    continue;
                }
                const size_t hold = eof ? 0 : partial_tag_hold(buf_, kThinkClose);
                if (buf_.size() > hold) {
                    const size_t emit_n = tool_format::utf8_safe_prefix_len(buf_, buf_.size() - hold);
                    if (emit_n > 0 && cb_.on_reasoning) alive_ = cb_.on_reasoning(buf_.substr(0, emit_n));
                    buf_.erase(0, emit_n);
                }
                break;
            }
            if (in_tools_) {
                if (eof) {
                    const auto parsed = parse_mistral_completion(buf_, false, true, req_id_, max_tool_calls_);
                    for (size_t i = 0; i < parsed.tool_calls.size(); ++i) {
                        if (cb_.on_tool_call_start) {
                            alive_ = cb_.on_tool_call_start(tc_emitted_ + i, parsed.tool_calls[i].id,
                                                             parsed.tool_calls[i].name);
                        }
                        if (alive_ && cb_.on_tool_call_args) {
                            alive_ = cb_.on_tool_call_args(tc_emitted_ + i, parsed.tool_calls[i].arguments_json);
                        }
                    }
                    tc_emitted_ += parsed.tool_calls.size();
                    calls_closed_ = !parsed.tool_calls.empty();
                    buf_.clear();
                }
                break;
            }
            if (parse_tools_) {
                const size_t pos = buf_.find(kToolCalls);
                if (pos != std::string::npos) {
                    if (pos > 0 && cb_.on_content) alive_ = cb_.on_content(buf_.substr(0, pos));
                    in_tools_ = true;
                    continue;
                }
                const size_t hold = eof ? 0 : partial_tag_hold(buf_, kToolCalls);
                if (buf_.size() > hold) {
                    const size_t emit_n = tool_format::utf8_safe_prefix_len(buf_, buf_.size() - hold);
                    if (emit_n > 0 && cb_.on_content) alive_ = cb_.on_content(buf_.substr(0, emit_n));
                    buf_.erase(0, emit_n);
                }
                break;
            }
            // Plain content mode
            const size_t hold = eof ? 0 : partial_tag_hold(buf_, kEosToken);
            if (buf_.size() > hold) {
                const size_t emit_n = tool_format::utf8_safe_prefix_len(buf_, buf_.size() - hold);
                if (emit_n > 0 && cb_.on_content) alive_ = cb_.on_content(buf_.substr(0, emit_n));
                buf_.erase(0, emit_n);
            }
            break;
        }
    }

    bool enable_thinking_ = false;
    bool parse_tools_ = false;
    bool in_think_ = false;
    bool think_started_ = false;
    bool in_tools_ = false;
    bool alive_ = true;
    bool calls_closed_ = false;
    uint64_t req_id_ = 0;
    size_t max_tool_calls_ = 0;
    size_t tc_emitted_ = 0;
    std::string buf_;
    Callbacks cb_;
};

}  // namespace g2m::mistral_codec
