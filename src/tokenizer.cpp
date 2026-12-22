#include "g2m/tokenizer.hpp"

#include "llama/unicode.h"
#include "llama/json.h"
#include "llama/jinja/lexer.h"
#include "llama/jinja/parser.h"
#include "llama/jinja/runtime.h"
#include "llama/jinja/value.h"

#include <algorithm>
#include <climits>
#include <fstream>
#include <queue>
#include <stdexcept>

namespace g2m {

namespace {
std::string normalize_llama_regex(const std::string& pattern) {
    const std::string ci = "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])";
    const std::string group = "(?i:'s|'t|'re|'ve|'m|'ll|'d)";
    std::string out = pattern;
    for (size_t at = out.find(group); at != std::string::npos; at = out.find(group, at + ci.size())) {
        out.replace(at, group.size(), ci);
    }
    return out;
}

size_t utf8_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c >> 5) == 0x6) return 2;
    if ((c >> 4) == 0xE) return 3;
    if ((c >> 3) == 0x1E) return 4;
    return 1;
}

std::string base64_decode(const std::string& in) {
    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    std::string out;
    out.reserve((in.size() * 3) / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char c : in) {
        if (c == '=') break;
        const int8_t v = kDec[c];
        if (v < 0) continue;
        acc = (acc << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(char((acc >> bits) & 0xFFu));
        }
    }
    return out;
}
}  // namespace

Tokenizer::Tokenizer(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("tokenizer: cannot open " + path);
    const auto j = nlohmann::json::parse(f);

    // Auto-detect Mistral Tekken JSON (e.g. tekken.json v15)
    if (j.contains("config") && j.contains("vocab") && j.at("vocab").is_array()) {
        tekken_ = true;
        const auto& cfg = j.at("config");
        tekken_offset_ = cfg.value("default_num_special_tokens", 1000);
        int32_t vocab_sz = cfg.value("default_vocab_size", 0);
        if (vocab_sz <= 0) vocab_sz = cfg.value("num_vocab_tokens", 0);
        if (vocab_sz <= tekken_offset_) {
            vocab_sz = tekken_offset_ + int32_t(j.at("vocab").size());
        }
        bytes_.assign(size_t(vocab_sz), std::string());
        special_.assign(size_t(vocab_sz), false);
        raw_bytes_to_id_.reserve(j.at("vocab").size() * 2);
        for (const auto& entry : j.at("vocab")) {
            const int32_t rank = entry.at("rank").get<int32_t>();
            const int32_t id = tekken_offset_ + rank;
            if (id < 0 || size_t(id) >= bytes_.size()) continue;
            std::string raw = base64_decode(entry.at("token_bytes").get<std::string>());
            bytes_[size_t(id)] = raw;
            raw_bytes_to_id_.emplace(std::move(raw), id);
        }
        if (j.contains("special_tokens") && j.at("special_tokens").is_array()) {
            for (const auto& s : j.at("special_tokens")) {
                const int32_t id = s.at("rank").get<int32_t>();
                if (id < 0 || size_t(id) >= bytes_.size()) continue;
                const std::string content = s.value("token_str", std::string{});
                bytes_[size_t(id)] = content;
                special_[size_t(id)] = s.value("is_control", true);
                if (!content.empty()) added_.push_back({content, id});
                if (content == "<s>") bos_id_ = id;
                if (content == "</s>") eos_id_ = id;
            }
        }
        std::sort(added_.begin(), added_.end(), [](const auto& x, const auto& y) { return x.first.size() > y.first.size(); });
        for (const auto& entry : added_) {
            if (!entry.first.empty()) {
                added_by_first_[static_cast<unsigned char>(entry.first[0])].push_back(entry);
            }
        }
        if (cfg.contains("pattern") && cfg.at("pattern").is_string()) {
            regexes_.push_back(cfg.at("pattern").get<std::string>());
        } else {
            throw std::runtime_error("tokenizer: tekken.json missing config.pattern");
        }
        return;
    }

    const auto& model = j.at("model");
    if (model.at("type") != "BPE") throw std::runtime_error("tokenizer: only BPE models are supported");

    int32_t max_id = -1;
    for (const auto& [tok, id] : model.at("vocab").items()) {
        const auto tid = id.get<int32_t>();
        vocab_[tok] = tid;
        max_id = std::max(max_id, tid);
    }
    for (const auto& a : j.at("added_tokens")) {
        max_id = std::max(max_id, a.at("id").get<int32_t>());
    }
    bytes_.assign(size_t(max_id) + 1, std::string());
    special_.assign(size_t(max_id) + 1, false);
    for (const auto& [tok, id] : vocab_) {
        std::string raw;
        bool ok = true;
        for (size_t i = 0; i < tok.size();) {
            const size_t n = utf8_len(static_cast<unsigned char>(tok[i]));
            try {
                raw.push_back(char(unicode_utf8_to_byte(tok.substr(i, n))));
            } catch (const std::out_of_range&) {
                ok = false;
                break;
            }
            i += n;
        }
        bytes_[size_t(id)] = ok ? std::move(raw) : tok;
    }
    ignore_merges_ = model.value("ignore_merges", false);
    int32_t rank = 0;
    for (const auto& m : model.at("merges")) {
        std::string key = m.is_array()
                              ? (m[0].get<std::string>() + " " + m[1].get<std::string>())
                              : m.get<std::string>();
        ranks_.emplace(std::move(key), rank++);
    }
    for (const auto& a : j.at("added_tokens")) {
        const auto id = a.at("id").get<int32_t>();
        const auto content = a.at("content").get<std::string>();
        bytes_[size_t(id)] = content;
        special_[size_t(id)] = a.value("special", false);
        added_.push_back({content, id});
        if (content.find("begin") != std::string::npos && content.find("sentence") != std::string::npos) bos_id_ = id;
        if (content.find("end") != std::string::npos && content.find("sentence") != std::string::npos) eos_id_ = id;
    }
    std::sort(added_.begin(), added_.end(), [](const auto& x, const auto& y) { return x.first.size() > y.first.size(); });
    for (const auto& entry : added_) {
        if (!entry.first.empty()) {
            added_by_first_[static_cast<unsigned char>(entry.first[0])].push_back(entry);
        }
    }

    // Collect ALL sequential Split pre-tokenizer regexes (DeepSeek-V4.1 has 3 sequential Split stages!)
    const auto& pre = j.at("pre_tokenizer");
    auto push_split = [&](const nlohmann::json& p) {
        if (p.value("type", "") == "Split" && p.contains("pattern") && p.at("pattern").contains("Regex")) {
            regexes_.push_back(normalize_llama_regex(p.at("pattern").at("Regex").get<std::string>()));
        }
    };
    if (pre.value("type", "") == "Sequence") {
        for (const auto& p : pre.at("pretokenizers")) push_split(p);
    } else {
        push_split(pre);
    }
    if (regexes_.empty()) throw std::runtime_error("tokenizer: no Split pre-tokenizer regex found");
}

int32_t Tokenizer::token_id(const std::string& text) const {
    for (const auto& [content, id] : added_)
        if (content == text) return id;
    if (tekken_) {
        const auto it = raw_bytes_to_id_.find(text);
        return it == raw_bytes_to_id_.end() ? -1 : it->second;
    }
    std::string spelled;
    for (unsigned char c : text) spelled += unicode_byte_to_utf8(c);
    const auto it = vocab_.find(spelled);
    return it == vocab_.end() ? -1 : it->second;
}

void Tokenizer::bpe_tekken(const std::string& word, std::vector<int32_t>& out) const {
    if (word.empty()) return;
    if (word.size() <= 256) {
        std::lock_guard lock(cache_mutex_);
        if (auto it = cache_.find(word); it != cache_.end()) {
            out.insert(out.end(), it->second.begin(), it->second.end());
            return;
        }
    }

    const size_t n_bytes = word.size();
    std::vector<int32_t> ids;
    if (n_bytes == 1) {
        const auto it = raw_bytes_to_id_.find(word);
        if (it == raw_bytes_to_id_.end()) throw std::runtime_error("tokenizer(tekken): unknown byte piece");
        ids.push_back(it->second);
    } else {
        struct TekkenNode {
            size_t start = 0;
            size_t end = 0;
            int prev = -1;
            int next = -1;
            uint32_t ver = 0;
            bool alive = true;
        };
        struct TekkenPair {
            int32_t rank;
            int left;
            int right;
            uint32_t l_ver;
            uint32_t r_ver;
            bool operator>(const TekkenPair& o) const {
                if (rank != o.rank) return rank > o.rank;
                return left > o.left;
            }
        };

        const int n = int(n_bytes);
        std::vector<TekkenNode> nodes(n_bytes);
        for (int i = 0; i < n; ++i) {
            nodes[size_t(i)].start = size_t(i);
            nodes[size_t(i)].end = size_t(i + 1);
            nodes[size_t(i)].prev = i - 1;
            nodes[size_t(i)].next = (i + 1 < n) ? (i + 1) : -1;
        }

        std::priority_queue<TekkenPair, std::vector<TekkenPair>, std::greater<TekkenPair>> pq;
        std::string key_buf;
        auto push_pair = [&](int l, int r) {
            if (l < 0 || r < 0) return;
            const auto& nl = nodes[size_t(l)];
            const auto& nr = nodes[size_t(r)];
            if (!nl.alive || !nr.alive || nl.next != r) return;
            key_buf.assign(word.data() + nl.start, nr.end - nl.start);
            const auto it = raw_bytes_to_id_.find(key_buf);
            if (it != raw_bytes_to_id_.end()) {
                pq.push(TekkenPair{it->second - tekken_offset_, l, r, nl.ver, nr.ver});
            }
        };

        for (int i = 0; i + 1 < n; ++i) {
            push_pair(i, i + 1);
        }

        while (!pq.empty()) {
            const TekkenPair e = pq.top();
            pq.pop();
            auto& nl = nodes[size_t(e.left)];
            auto& nr = nodes[size_t(e.right)];
            if (!nl.alive || !nr.alive || nl.next != e.right ||
                nl.ver != e.l_ver || nr.ver != e.r_ver) {
                continue;
            }
            nl.end = nr.end;
            ++nl.ver;
            nr.alive = false;
            const int nxt = nr.next;
            nl.next = nxt;
            if (nxt >= 0) nodes[size_t(nxt)].prev = e.left;
            if (nl.prev >= 0) push_pair(nl.prev, e.left);
            if (nxt >= 0) push_pair(e.left, nxt);
        }

        ids.reserve(std::min<size_t>(n_bytes, 64));
        for (int cur = 0; cur >= 0; cur = nodes[size_t(cur)].next) {
            const auto& nd = nodes[size_t(cur)];
            if (!nd.alive) continue;
            key_buf.assign(word.data() + nd.start, nd.end - nd.start);
            const auto it = raw_bytes_to_id_.find(key_buf);
            if (it == raw_bytes_to_id_.end()) throw std::runtime_error("tokenizer(tekken): unknown byte piece");
            ids.push_back(it->second);
        }
    }

    out.insert(out.end(), ids.begin(), ids.end());
    if (word.size() <= 256) {
        std::lock_guard lock(cache_mutex_);
        if (cache_.size() > 200000) cache_.clear();
        cache_.emplace(word, std::move(ids));
    }
}

void Tokenizer::bpe(const std::string& word, std::vector<int32_t>& out) const {
    {
        std::lock_guard lock(cache_mutex_);
        if (auto it = cache_.find(word); it != cache_.end()) {
            out.insert(out.end(), it->second.begin(), it->second.end());
            return;
        }
    }
    if (ignore_merges_) {
        if (const auto it = vocab_.find(word); it != vocab_.end()) {
            out.push_back(it->second);
            return;
        }
    }
    std::vector<std::string> sym;
    for (size_t i = 0; i < word.size();) {
        const size_t n = utf8_len(static_cast<unsigned char>(word[i]));
        sym.push_back(word.substr(i, n));
        i += n;
    }
    if (sym.size() > 1) {
        struct BpeNode {
            std::string tok;
            int prev = -1;
            int next = -1;
            uint32_t ver = 0;
            bool alive = true;
        };
        struct BpePair {
            int rank;
            int left;
            int right;
            uint32_t l_ver;
            uint32_t r_ver;
            bool operator>(const BpePair& o) const {
                if (rank != o.rank) return rank > o.rank;
                return left > o.left;
            }
        };

        const int n_sym = int(sym.size());
        std::vector<BpeNode> nodes(static_cast<size_t>(n_sym));
        for (int i = 0; i < n_sym; ++i) {
            nodes[size_t(i)].tok = std::move(sym[size_t(i)]);
            nodes[size_t(i)].prev = i - 1;
            nodes[size_t(i)].next = (i + 1 < n_sym) ? (i + 1) : -1;
        }
        std::priority_queue<BpePair, std::vector<BpePair>, std::greater<BpePair>> pq;
        std::string key_buf;
        auto push_pair = [&](int l, int r) {
            if (l < 0 || r < 0) return;
            const auto& nl = nodes[size_t(l)];
            const auto& nr = nodes[size_t(r)];
            if (!nl.alive || !nr.alive || nl.next != r) return;
            key_buf.clear();
            key_buf.reserve(nl.tok.size() + 1 + nr.tok.size());
            key_buf.append(nl.tok);
            key_buf.push_back(' ');
            key_buf.append(nr.tok);
            const auto it = ranks_.find(key_buf);
            if (it != ranks_.end()) {
                pq.push(BpePair{it->second, l, r, nl.ver, nr.ver});
            }
        };
        for (int i = 0; i + 1 < n_sym; ++i) {
            push_pair(i, i + 1);
        }

        std::vector<BpePair> wave;
        std::vector<std::pair<int, int>> touched;
        while (!pq.empty()) {
            const int best_rank = pq.top().rank;
            wave.clear();
            while (!pq.empty() && pq.top().rank == best_rank) {
                wave.push_back(pq.top());
                pq.pop();
            }
            touched.clear();
            // Wave entries are already ordered by ascending `left` from the min-heap.
            for (const auto& e : wave) {
                auto& nl = nodes[size_t(e.left)];
                auto& nr = nodes[size_t(e.right)];
                if (!nl.alive || !nr.alive || nl.next != e.right ||
                    nl.ver != e.l_ver || nr.ver != e.r_ver) {
                    continue;
                }
                nl.tok.append(nr.tok);
                ++nl.ver;
                nr.alive = false;
                const int nxt = nr.next;
                nl.next = nxt;
                if (nxt >= 0) nodes[size_t(nxt)].prev = e.left;
                if (nl.prev >= 0) touched.emplace_back(nl.prev, e.left);
                if (nxt >= 0) touched.emplace_back(e.left, nxt);
            }
            // Defer neighbor re-scoring until the entire best_rank wave finishes
            // (matches original loop exact merge order, e.g., "aaaa" -> ["aa","aa"]).
            std::sort(touched.begin(), touched.end());
            touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
            for (const auto& [l, r] : touched) {
                push_pair(l, r);
            }
        }

        sym.clear();
        for (int cur = 0; cur >= 0; cur = nodes[size_t(cur)].next) {
            if (nodes[size_t(cur)].alive) {
                sym.push_back(std::move(nodes[size_t(cur)].tok));
            }
        }
    }
    std::vector<int32_t> ids;
    for (const auto& s : sym) {
        const auto it = vocab_.find(s);
        if (it != vocab_.end()) {
            ids.push_back(it->second);
        } else {
            for (size_t i = 0; i < s.size();) {
                const size_t n = utf8_len(static_cast<unsigned char>(s[i]));
                const auto b = vocab_.find(s.substr(i, n));
                if (b == vocab_.end()) throw std::runtime_error("tokenizer: unknown symbol");
                ids.push_back(b->second);
                i += n;
            }
        }
    }
    out.insert(out.end(), ids.begin(), ids.end());
    if (word.size() <= 256) {
        std::lock_guard lock(cache_mutex_);
        if (cache_.size() > 200000) cache_.clear();
        cache_.emplace(word, std::move(ids));
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int32_t> out;
    auto plain = [&](const std::string& piece) {
        if (piece.empty()) return;
        for (const auto& word : unicode_regex_split(piece, regexes_, !tekken_)) {
            if (tekken_) bpe_tekken(word, out);
            else bpe(word, out);
        }
    };
    if (!parse_special) {
        plain(text);
        return out;
    }
    size_t start = 0, i = 0;
    while (i < text.size()) {
        bool matched = false;
        const auto& bucket = added_by_first_[static_cast<unsigned char>(text[i])];
        if (!bucket.empty()) {
            for (const auto& [content, id] : bucket) {
                if (text.compare(i, content.size(), content) == 0) {
                    plain(text.substr(start, i - start));
                    out.push_back(id);
                    i += content.size();
                    start = i;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) ++i;
    }
    plain(text.substr(start));
    return out;
}

std::string Tokenizer::decode(std::span<const int32_t> ids, bool skip_special) const {
    std::string s;
    for (auto id : ids) {
        if (id < 0 || size_t(id) >= bytes_.size()) continue;
        if (skip_special && special_[size_t(id)]) continue;
        s += bytes_[size_t(id)];
    }
    return s;
}

std::string Detokenizer::push(int32_t id, bool force_keep) {
    if ((force_keep || !(skip_ && tok_.is_special(id))) && id >= 0 && size_t(id) < tok_.vocab_size())
        pending_ += tok_.token_bytes(id);
    size_t cut = pending_.size();
    for (size_t back = 1; back <= 4 && back <= pending_.size(); ++back) {
        const unsigned char c = static_cast<unsigned char>(pending_[pending_.size() - back]);
        if ((c & 0xC0) == 0x80) continue;
        if (utf8_len(c) > back) cut = pending_.size() - back;
        break;
    }
    std::string out = pending_.substr(0, cut);
    pending_.erase(0, cut);
    return out;
}

std::string Detokenizer::flush() {
    std::string out;
    out.swap(pending_);
    return out;
}

struct ChatTemplate::Impl {
    jinja::program prog;
};

ChatTemplate::ChatTemplate(const std::string& source) : source_(source), impl_(std::make_unique<Impl>()) {
    jinja::lexer lexer;
    const auto tokens = lexer.tokenize(source_);
    impl_->prog = jinja::parse_from_tokens(tokens);
}
ChatTemplate::~ChatTemplate() = default;

std::string ChatTemplate::render(const nlohmann::ordered_json& vars) const {
    jinja::context ctx(source_);
    jinja::global_from_json(ctx, common_json::parse(vars.dump()), false);
    jinja::runtime runtime(ctx);
    const jinja::value result = runtime.execute(impl_->prog);
    return jinja::runtime::gather_string_parts(result)->as_string().str();
}

}  // namespace g2m
