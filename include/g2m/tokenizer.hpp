// Native C++20 Byte-level BPE tokenizer (DeepSeek-V4.1 multi-Split pre-tokenizer + HuggingFace tokenizer.json)
// + Jinja2 chat template renderer powered by vendored llama.cpp unicode & jinja modules.
#pragma once

#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace g2m {

class Tokenizer {
public:
    explicit Tokenizer(const std::string& tokenizer_json);

    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;
    std::string decode(std::span<const int32_t> ids, bool skip_special = false) const;
    const std::string& token_bytes(int32_t id) const { return bytes_.at(size_t(id)); }
    bool is_special(int32_t id) const { return id >= 0 && size_t(id) < special_.size() && special_[size_t(id)]; }
    int32_t token_id(const std::string& text) const;
    size_t vocab_size() const { return bytes_.size(); }

    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    bool is_tekken() const { return tekken_; }

private:
    void bpe(const std::string& word, std::vector<int32_t>& out) const;
    void bpe_tekken(const std::string& word, std::vector<int32_t>& out) const;

    std::unordered_map<std::string, int32_t> vocab_;
    std::unordered_map<std::string, int32_t> ranks_;
    std::unordered_map<std::string, int32_t> raw_bytes_to_id_;
    std::vector<std::string> bytes_;
    std::vector<bool> special_;
    std::vector<std::pair<std::string, int32_t>> added_;
    std::array<std::vector<std::pair<std::string, int32_t>>, 256> added_by_first_;
    std::vector<std::string> regexes_;
    bool tekken_ = false;
    int32_t tekken_offset_ = 0;
    bool ignore_merges_ = false;
    int32_t bos_id_ = 0;
    int32_t eos_id_ = 1;
    mutable std::mutex cache_mutex_;
    mutable std::unordered_map<std::string, std::vector<int32_t>> cache_;
};

class Detokenizer {
public:
    explicit Detokenizer(const Tokenizer& tok, bool skip_special = false) : tok_(tok), skip_(skip_special) {}
    std::string push(int32_t id, bool force_keep = false);
    std::string flush();

private:
    const Tokenizer& tok_;
    bool skip_;
    std::string pending_;
};

class ChatTemplate {
public:
    explicit ChatTemplate(const std::string& source);
    ~ChatTemplate();
    std::string render(const nlohmann::ordered_json& vars) const;
    const std::string& source() const { return source_; }

private:
    struct Impl;
    std::string source_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace g2m
