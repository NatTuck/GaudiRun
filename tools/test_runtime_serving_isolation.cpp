// S2 Architectural Isolation & L6 Telemetry Unit Test
// Links ONLY g2m_serving + g2m_runtime + g2m_text with ZERO dsv41_* headers or symbols!

#include "g2m/circuit_breaker.hpp"
#include "g2m/flight_recorder.hpp"
#include "g2m/guided_decoding.hpp"
#include "g2m/kv_pages.hpp"
#include "g2m/model_backend.hpp"
#include "g2m/phase4a_control_laws.hpp"
#include "g2m/prefix_radix_cache.hpp"
#include "g2m/telemetry.hpp"
#include "g2m/tokenizer.hpp"
#include "g2m/tool_call_format.hpp"
#include "llama/unicode.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <unistd.h>
#include <unordered_set>
#include <vector>

using namespace g2m;

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                                     \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

#define EXPECT_NEAR(a, b, eps, msg)                                                                \
    do {                                                                                           \
        if (std::fabs(double(a) - double(b)) > double(eps)) {                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (got %.6f, expected %.6f)\n", __FILE__,         \
                         __LINE__, (msg), double(a), double(b));                                   \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

class MockModelBackend final : public ModelBackend {
public:
    MockModelBackend() {
        caps_.model_family = "mock-generic-v1";
        caps_.architecture_tag = "TP4xEP4";
        caps_.world_size = 4;
        caps_.tp_size = 4;
        caps_.dp_groups = 1;
        caps_.ep_size = 4;
        caps_.max_seq_len = 131072;
        caps_.max_slots_per_rank = 64;
        caps_.vocab_size = 32000;
        caps_.supports_paged_kv = true;
        caps_.supports_speculative_decode = true;
        caps_.supports_nvme_prefix_l2 = true;
        caps_.supports_guided_decoding = true;
    }

    const ModelCapabilities& capabilities() const noexcept override { return caps_; }

    HbmBudgetSnapshot hbm_budget_snapshot() const override {
        HbmBudgetSnapshot snap;
        snap.rank = 0;
        snap.synapse_total_bytes = 96ull << 30;
        snap.synapse_free_bytes = 1644550176ull;
        snap.code_pool_used_bytes = 42ull << 20;
        snap.code_pool_cap_bytes = 85ull << 20;
        snap.code_pool_evictions = 0;
        snap.kv_pages_used = 128;
        snap.kv_pages_total = 1024;
        return snap;
    }

    DecodeStepResult decode_step(const DecodeStepRequest& req) override {
        DecodeStepResult out;
        out.accepted_count = 1;
        out.tokens[0] = (req.token_id + 1) % caps_.vocab_size;
        out.logprobs[0] = -0.125f;
        out.step_ms = 12.5;
        last_pos_ = req.position;
        return out;
    }

    void release_slot(int slot) override { released_slots_.push_back(slot); }
    void shutdown() override { shutdown_called_ = true; }

    int last_pos_ = -1;
    std::vector<int> released_slots_;
    bool shutdown_called_ = false;

private:
    ModelCapabilities caps_{};
};

void write_u64_file(const std::filesystem::path& p, uint64_t val) {
    std::filesystem::create_directories(p.parent_path());
    std::ofstream ofs(p, std::ios::trunc);
    ofs << val << "\n";
}

void test_model_backend_contract() {
    auto mock = std::make_unique<MockModelBackend>();
    ModelBackend* base = mock.get();
    EXPECT_TRUE(base->capabilities().model_family == "mock-generic-v1", "capabilities model_family");
    EXPECT_TRUE(base->capabilities().supports_paged_kv, "capabilities paged_kv");
    const auto hbm = base->hbm_budget_snapshot();
    EXPECT_TRUE(hbm.synapse_free_bytes == 1644550176ull, "hbm snapshot synapse_free_bytes");
    EXPECT_TRUE(hbm.code_pool_evictions == 0, "hbm snapshot evictions");

    DecodeStepRequest req;
    req.slot = 3;
    req.token_id = 41;
    req.position = 100;
    const auto res = base->decode_step(req);
    EXPECT_TRUE(res.accepted_count == 1 && res.tokens[0] == 42, "decode_step token");
    EXPECT_TRUE(mock->last_pos_ == 100, "decode_step position");

    base->release_slot(3);
    EXPECT_TRUE(mock->released_slots_.size() == 1 && mock->released_slots_[0] == 3, "release_slot");
    base->shutdown();
    EXPECT_TRUE(mock->shutdown_called_, "shutdown called");
}

void test_rolling_itl_tracker() {
    RollingItlTracker empty_tr(8);
    const auto s0 = empty_tr.snapshot();
    EXPECT_TRUE(s0.sample_count == 0 && s0.total_samples == 0, "empty tracker counts");
    EXPECT_NEAR(s0.itl_p99_ms, 0.0, 1e-9, "empty tracker p99");

    // Ignore negative and NaN values
    empty_tr.record(-5.0);
    empty_tr.record(std::nan(""));
    EXPECT_TRUE(empty_tr.snapshot().sample_count == 0, "rejects invalid samples");

    // Single sample
    empty_tr.record(17.5);
    const auto s1 = empty_tr.snapshot();
    EXPECT_TRUE(s1.sample_count == 1 && s1.total_samples == 1, "single sample count");
    EXPECT_NEAR(s1.itl_p50_ms, 17.5, 1e-6, "single p50");
    EXPECT_NEAR(s1.itl_p99_ms, 17.5, 1e-6, "single p99");
    EXPECT_NEAR(s1.itl_max_ms, 17.5, 1e-6, "single max");

    // 100 samples [1.0 .. 100.0] in window of 100
    RollingItlTracker tr100(100);
    for (int i = 1; i <= 100; ++i) tr100.record(double(i));
    const auto s100 = tr100.snapshot();
    EXPECT_TRUE(s100.sample_count == 100 && s100.total_samples == 100, "100 samples");
    EXPECT_NEAR(s100.itl_p50_ms, 50.5, 1e-6, "100 p50");
    EXPECT_NEAR(s100.itl_p95_ms, 95.05, 1e-6, "100 p95");
    EXPECT_NEAR(s100.itl_p99_ms, 99.01, 1e-6, "100 p99");
    EXPECT_NEAR(s100.itl_max_ms, 100.0, 1e-6, "100 max");

    // Ring wrap-around: push 10 more values [201..210] into window of 10 -> old [1..100] evicted!
    RollingItlTracker wrap_tr(10);
    for (int i = 1; i <= 100; ++i) wrap_tr.record(double(i));
    for (int i = 201; i <= 210; ++i) wrap_tr.record(double(i));
    const auto sw = wrap_tr.snapshot();
    EXPECT_TRUE(sw.sample_count == 10 && sw.total_samples == 110, "wrap counts");
    EXPECT_NEAR(sw.itl_p50_ms, 205.5, 1e-6, "wrap p50");
    EXPECT_NEAR(sw.itl_max_ms, 210.0, 1e-6, "wrap max");
}

void test_roce_health_monitor() {
    // 1. Absent sysfs directory -> available=false, degraded=false
    const std::string missing_dir = "/tmp/g2m_nonexistent_sysfs_" + std::to_string(::getpid());
    {
        RoceHealthMonitor mon(missing_dir);
        const auto s = mon.snapshot();
        EXPECT_TRUE(!s.available, "absent sysfs available=false");
        EXPECT_TRUE(!s.degraded, "absent sysfs degraded=false");
        EXPECT_TRUE(s.ports_scanned == 0 && s.uncorrectable_delta == 0, "absent sysfs zero counts");
    }

    // 2. Mock sysfs tree with 2 devices x 2 ports
    const std::filesystem::path mock_root =
        std::filesystem::path("/tmp") / ("g2m_mock_roce_" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(mock_root, ec);

    const auto p0_1 = mock_root / "hbl_0/ports/1/hw_counters";
    const auto p0_2 = mock_root / "hbl_0/ports/2/hw_counters";
    const auto p1_1 = mock_root / "hbl_1/ports/1/hw_counters";
    const auto non_hbl = mock_root / "mlx5_0/ports/1/hw_counters";  // must be ignored

    write_u64_file(p0_1 / "cw_uncorrect_accum", 10);
    write_u64_file(p0_1 / "cw_corrected_accum", 1000);
    write_u64_file(p0_1 / "pcs_link_toggles", 2);

    write_u64_file(p0_2 / "cw_uncorrect_accum", 5);
    write_u64_file(p0_2 / "cw_corrected_accum", 500);
    write_u64_file(p0_2 / "pcs_link_toggles", 0);

    write_u64_file(p1_1 / "cw_uncorrect_accum", 0);
    write_u64_file(p1_1 / "cw_corrected_accum", 250);
    write_u64_file(p1_1 / "pcs_link_toggles", 1);

    write_u64_file(non_hbl / "cw_uncorrect_accum", 99999);

    {
        RoceHealthMonitor mon(mock_root.string());
        const auto s0 = mon.snapshot();
        EXPECT_TRUE(s0.available, "mock sysfs available=true");
        EXPECT_TRUE(!s0.degraded, "initial baseline not degraded");
        EXPECT_TRUE(s0.devices_scanned == 2 && s0.ports_scanned == 3, "scanned 2 hbl devices, 3 ports");
        EXPECT_TRUE(s0.baseline_uncorrectable == 15 && s0.uncorrectable_delta == 0, "baseline unc=15 delta=0");
        EXPECT_TRUE(s0.baseline_corrected == 1750 && s0.corrected_delta == 0, "baseline cor=1750 delta=0");
        EXPECT_TRUE(s0.baseline_link_toggles == 3 && s0.link_toggles_delta == 0, "baseline tog=3 delta=0");

        // Corrected FEC increase alone does NOT trigger degraded
        write_u64_file(p0_1 / "cw_corrected_accum", 1200);
        const auto s1 = mon.refresh_now();
        EXPECT_TRUE(s1.corrected_delta == 200, "corrected delta=200");
        EXPECT_TRUE(!s1.degraded, "corrected-only is not degraded");

        // Uncorrectable error increment MUST trigger degraded
        write_u64_file(p0_2 / "cw_uncorrect_accum", 7);
        const auto s2 = mon.refresh_now();
        EXPECT_TRUE(s2.current_uncorrectable == 17 && s2.uncorrectable_delta == 2, "unc delta=2");
        EXPECT_TRUE(s2.degraded, "unc delta>0 triggers degraded");

        // Link toggle increment also keeps degraded=true
        write_u64_file(p0_2 / "cw_uncorrect_accum", 5);
        write_u64_file(p1_1 / "pcs_link_toggles", 2);
        const auto s3 = mon.refresh_now();
        EXPECT_TRUE(s3.uncorrectable_delta == 0 && s3.link_toggles_delta == 1, "toggle delta=1");
        EXPECT_TRUE(s3.degraded, "link toggle delta>0 triggers degraded");

        // Background thread start/stop lifecycle check
        mon.start_background();
        const auto s_bg = mon.snapshot();
        EXPECT_TRUE(s_bg.available && s_bg.ports_scanned == 3, "background snapshot valid");
        mon.stop_background();
    }

    std::filesystem::remove_all(mock_root, ec);
}

void test_prometheus_and_serving_primitives() {
    std::vector<PerRankHbmTelemetry> ranks(2);
    ranks[0].rank = 0;
    ranks[0].valid = true;
    ranks[0].synapse_total_bytes = 96ull << 30;
    ranks[0].synapse_free_bytes = 1644550176ull;
    ranks[0].code_pool_used_bytes = 35ull << 20;
    ranks[0].code_pool_cap_bytes = 85ull << 20;
    ranks[0].kv_pool_used_frames = 64;
    ranks[0].kv_pool_total_frames = 256;
    ranks[1] = ranks[0];
    ranks[1].rank = 1;

    ItlQuantilesSnapshot itl;
    itl.itl_p50_ms = 14.5;
    itl.itl_p95_ms = 21.0;
    itl.itl_p99_ms = 25.0;
    itl.itl_max_ms = 32.0;
    itl.sample_count = 42;
    itl.total_samples = 42;

    RoceHealthSnapshot roce;
    roce.available = true;
    roce.degraded = false;
    roce.devices_scanned = 8;
    roce.ports_scanned = 192;

    std::string prom;
    append_l6_prometheus_telemetry(prom, ranks, itl, roce);
    EXPECT_TRUE(prom.find("g2m_hbm_synapse_free_bytes{rank=\"0\"} 1644550176") != std::string::npos, "prom rank0 hbm");
    EXPECT_TRUE(prom.find("g2m_hbm_synapse_free_bytes{rank=\"1\"} 1644550176") != std::string::npos, "prom rank1 hbm");
    EXPECT_TRUE(prom.find("g2m_itl_ms{quantile=\"0.99\"} 25.000000") != std::string::npos, "prom itl p99");
    EXPECT_TRUE(prom.find("g2m_roce_ports_scanned 192") != std::string::npos, "prom roce ports");
    EXPECT_TRUE(prom.find("g2m_roce_uncorrectable_delta 0") != std::string::npos, "prom roce delta");

    // Validate strict Prometheus 0.0.4 contiguous metric-family grouping (no stacked # TYPE, no interleaved ranks)
    {
        std::istringstream iss(prom);
        std::string line;
        std::unordered_set<std::string> closed_families;
        std::string cur_family;
        std::string pending_type_family;
        int pending_types = 0;
        while (std::getline(iss, line)) {
            if (line.empty()) continue;
            if (line.rfind("# TYPE ", 0) == 0) {
                ++pending_types;
                EXPECT_TRUE(pending_types == 1, "prom no stacked # TYPE headers");
                const size_t sp = line.find(' ', 7);
                pending_type_family = (sp != std::string::npos) ? line.substr(7, sp - 7) : "";
            } else if (line[0] == '#') {
                continue;
            } else {
                const size_t sep = line.find_first_of("{ ");
                const std::string name = (sep != std::string::npos) ? line.substr(0, sep) : line;
                if (name != cur_family) {
                    EXPECT_TRUE(closed_families.find(name) == closed_families.end(),
                                "prom metric family must be contiguous");
                    if (!cur_family.empty()) closed_families.insert(cur_family);
                    cur_family = name;
                    if (pending_types > 0) {
                        EXPECT_TRUE(pending_type_family == name, "prom # TYPE matches following family");
                    }
                }
                pending_types = 0;
            }
        }
        EXPECT_TRUE(pending_types == 0, "prom no trailing orphan # TYPE");
    }

    // All-invalid ranks must NOT emit orphan # TYPE lines
    {
        std::vector<PerRankHbmTelemetry> invalid_ranks(2);
        invalid_ranks[0].valid = false;
        invalid_ranks[1].valid = false;
        std::string prom_inv;
        append_l6_prometheus_telemetry(prom_inv, invalid_ranks, itl, roce);
        EXPECT_TRUE(prom_inv.find("g2m_hbm_synapse_free_bytes") == std::string::npos,
                    "invalid ranks emit no orphan hbm # TYPE");
    }

    // Verify g2m_serving + g2m_text primitives instantiate cleanly with zero dsv41 linkage
    SmartDynKController dyn_k;
    dyn_k.configure(DynKTopology::TrackB_8c, DynKMode::Auto);
    EXPECT_TRUE(dyn_k.mode() == DynKMode::Auto, "SmartDynKController active");

    SpecTreeAdaptiveController tree_ctl{};
    tree_ctl.configure(false, true, true);
    EXPECT_TRUE(tree_ctl.current_n == 6 && tree_ctl.max_n_cap == 12, "SpecTreeAdaptiveController active");

    IdxPageAllocator pool;
    pool.init(4, 64, 0x10000000ull);
    EXPECT_TRUE(pool.num_frames() == 64 && pool.stats().free_frames == 64, "IdxPageAllocator active");

    FlightRecorder fr;
    FlightRecorderConfig fcfg;
    fcfg.enabled = true;
    fr.configure(fcfg);
    fr.record(FlightKind::DecodeC1, 1, 1, 15000u, 32.0, 0u);
    EXPECT_TRUE(fr.total_recorded() == 1, "FlightRecorder active");

    EXPECT_TRUE(!tool_format::kCallsOpen.empty(), "tool_call_format header active");
}

// GPT-2 byte-level BPE spelling (exact inverse of llama.cpp unicode_utf8_to_byte used by Tokenizer).
std::string byte_to_gpt2_utf8(uint8_t b) {
    auto direct = [](int c) {
        return (c >= 0x21 && c <= 0x7E) || (c >= 0xA1 && c <= 0xAC) || (c >= 0xAE && c <= 0xFF);
    };
    uint32_t cp = 0;
    if (direct(int(b))) {
        cp = uint32_t(b);
    } else {
        uint32_t n = 0;
        for (int c = 0; c < int(b); ++c) {
            if (!direct(c)) ++n;
        }
        cp = 256u + n;
    }
    std::string out;
    if (cp < 0x80u) {
        out.push_back(char(cp));
    } else if (cp < 0x800u) {
        out.push_back(char(0xC0u | (cp >> 6)));
        out.push_back(char(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(char(0xE0u | (cp >> 12)));
        out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(char(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(char(0xF0u | (cp >> 18)));
        out.push_back(char(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(char(0x80u | (cp & 0x3Fu)));
    }
    return out;
}

std::string utf8_encode_cpt(uint32_t cp) {
    std::string out;
    if (cp < 0x80u) {
        out.push_back(char(cp));
    } else if (cp < 0x800u) {
        out.push_back(char(0xC0u | (cp >> 6)));
        out.push_back(char(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(char(0xE0u | (cp >> 12)));
        out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(char(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(char(0xF0u | (cp >> 18)));
        out.push_back(char(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(char(0x80u | (cp & 0x3Fu)));
    }
    return out;
}

std::string repeat_str(const std::string& unit, size_t n) {
    std::string out;
    out.reserve(unit.size() * n);
    for (size_t i = 0; i < n; ++i) out += unit;
    return out;
}

// Synthetic BPE tokenizer.json carrying the 3 exact sequential Split pre-tokenizers.
// `custom_regex_only` writes a single un-accelerated "[a-z]+" Split regex (hits unicode_regex_split_stl()).
void write_synthetic_bpe_tokenizer(const std::string& path, bool custom_regex_only) {
    nlohmann::ordered_json vocab = nlohmann::ordered_json::object();
    int32_t next_id = 0;
    for (int b = 0; b < 256; ++b) {
        vocab[byte_to_gpt2_utf8(uint8_t(b))] = next_id++;
    }
    const std::string sa = byte_to_gpt2_utf8(uint8_t('a'));
    // "aa" / "aaa" exist in vocab; no ["aa","aa"] merge so strict wave-order BPE must emit
    // "aaaa" -> ["aa","aa"] (never the naive greedy ["aaa","a"]).
    vocab[sa + sa] = next_id++;
    vocab[sa + sa + sa] = next_id++;
    // Boundary probe: spelled(0xA5) + spelled(0xE9) spans U+9FA5|U+9FA6 (E9 BE A5 | E9 BE A6),
    // so the rank-2 merge fires ONLY if both codepoints share a pre-tokenizer word.
    const std::string s_a5 = byte_to_gpt2_utf8(0xA5);
    const std::string s_e9 = byte_to_gpt2_utf8(0xE9);
    vocab[s_a5 + s_e9] = next_id++;

    nlohmann::ordered_json merges = nlohmann::ordered_json::array();
    merges.push_back(nlohmann::ordered_json::array({"a", "a"}));    // rank 0
    merges.push_back(nlohmann::ordered_json::array({"aa", "a"}));   // rank 1
    merges.push_back(nlohmann::ordered_json::array({s_a5, s_e9}));  // rank 2 (CJK boundary probe)

    nlohmann::ordered_json j;
    j["model"] = {
        {"type", "BPE"},
        {"vocab", vocab},
        {"merges", merges},
        {"ignore_merges", false},
    };
    j["added_tokens"] = nlohmann::ordered_json::array();

    auto make_split = [](const std::string& regex) {
        nlohmann::ordered_json p = nlohmann::ordered_json::object();
        p["type"] = "Split";
        p["pattern"] = nlohmann::ordered_json::object();
        p["pattern"]["Regex"] = regex;
        p["behavior"] = "Isolated";
        return p;
    };
    const std::string kRegexNum = "\\p{N}{1,3}";
    const std::string kRegexCjk =
        "\x5B\xE4\xB8\x80-\xE9\xBE\xA5\xE3\x81\x80-\xE3\x82\x9F\xE3\x82\xA0-\xE3\x83\xBF\x5D+";
    const std::string kRegexMain =
        R"([!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    if (custom_regex_only) {
        j["pre_tokenizer"] = make_split("[a-z]+");
    } else {
        nlohmann::ordered_json seq = nlohmann::ordered_json::array();
        seq.push_back(make_split(kRegexNum));
        seq.push_back(make_split(kRegexCjk));
        seq.push_back(make_split(kRegexMain));
        j["pre_tokenizer"] = nlohmann::ordered_json::object();
        j["pre_tokenizer"]["type"] = "Sequence";
        j["pre_tokenizer"]["pretokenizers"] = seq;
    }
    std::FILE* f = std::fopen(path.c_str(), "wb");
    EXPECT_TRUE(f != nullptr, "synthetic tokenizer file opened for write");
    if (!f) return;
    const std::string s = j.dump();
    EXPECT_TRUE(std::fwrite(s.data(), 1, s.size(), f) == s.size(), "synthetic tokenizer JSON written");
    std::fclose(f);
}

void test_tokenizer_linear_bpe_and_stl_fallback() {
    const std::string tk = "/tmp/g2m_iso_bpe_tok_" + std::to_string(::getpid()) + ".json";
    write_synthetic_bpe_tokenizer(tk, /*custom_regex_only=*/false);
    {
        Tokenizer tok(tk);

        // (a) Strict wave-order BPE: rank-0 ("a","a") merges across the whole word first, so
        //     "aaaa" -> ["aa","aa"] (2 tokens), NEVER the naive left-to-right greedy ["aaa","a"].
        const auto ids_aaaa = tok.encode("aaaa", /*parse_special=*/false);
        EXPECT_TRUE(ids_aaaa.size() == 2 && tok.token_bytes(ids_aaaa[0]) == "aa" &&
                    tok.token_bytes(ids_aaaa[1]) == "aa",
                    "strict wave-order BPE: \"aaaa\" -> [aa][aa]");
        EXPECT_TRUE(tok.decode(ids_aaaa, /*skip_special=*/false) == "aaaa",
                    "strict wave-order BPE round-trip \"aaaa\"");

        // (b) CJK range boundary: U+9FA5 (in-range) vs U+9FA6 (out-of-range) split cleanly.
        const std::string cjk_in = "\xE9\xBE\xA5";   // U+9FA5 (inside [U+4E00..U+9FA5])
        const std::string cjk_out = "\xE9\xBE\xA6";  // U+9FA6 (outside)
        const std::string kRegexCjk =
            "\x5B\xE4\xB8\x80-\xE9\xBE\xA5\xE3\x81\x80-\xE3\x82\x9F\xE3\x82\xA0-\xE3\x83\xBF\x5D+";
        const auto split_words = unicode_regex_split(cjk_in + cjk_out, {kRegexCjk}, /*byte_encode=*/false);
        EXPECT_TRUE(split_words.size() == 2 && split_words[0] == cjk_in && split_words[1] == cjk_out,
                    "unicode_regex_split splits U+9FA5|U+9FA6 CJK boundary");
        const auto ids_in = tok.encode(cjk_in, /*parse_special=*/false);
        const auto ids_out = tok.encode(cjk_out, /*parse_special=*/false);
        const auto ids_pair = tok.encode(cjk_in + cjk_out, /*parse_special=*/false);
        EXPECT_TRUE(tok.decode(ids_in, false) == cjk_in && tok.decode(ids_out, false) == cjk_out &&
                    tok.decode(ids_pair, false) == cjk_in + cjk_out,
                    "U+9FA5|U+9FA6 tokenizer round-trip");
        EXPECT_TRUE(ids_in.size() == 3 && ids_out.size() == 3 &&
                    ids_pair.size() == ids_in.size() + ids_out.size(),
                    "U+9FA5|U+9FA6 boundary prevents cross-boundary BPE merge");

        // (c) 32K/64K/128K contiguous runs: no crash under an 8 MiB stack, each < 1000 ms, exact round-trip.
        struct StressCase { std::string name; std::string text; };
        std::vector<StressCase> stress;
        stress.push_back({"cjk_32k", repeat_str("\xE5\xAD\x97", 32768)});          // 字 x32768
        stress.push_back({"cjk_64k", repeat_str("\xE5\xAD\x97", 65536)});
        stress.push_back({"cjk_128k", repeat_str("\xE5\xAD\x97", 131072)});
        stress.push_back({"cjk_phrase_8192x", repeat_str("测试文本内容示例", 8192)});
        stress.push_back({"ascii_a_64k", std::string(65536, 'a')});
        stress.push_back({"space_64k", std::string(65536, ' ')});
        stress.push_back({"punct_64k", std::string(65536, '!')});
        stress.push_back({"digit_64k", std::string(65536, '9')});
        std::string cjk_cycle;
        cjk_cycle.reserve(32768u * 3u);
        for (int i = 0; i < 32768; ++i) {
            cjk_cycle += utf8_encode_cpt(0x4E00u + uint32_t(i % (0x9FA5 - 0x4E00 + 1)));
        }
        stress.push_back({"cjk_cycle_32k", cjk_cycle});

        for (const auto& c : stress) {
            const auto t0 = std::chrono::steady_clock::now();
            const auto ids = tok.encode(c.text, /*parse_special=*/false);
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const std::string back = tok.decode(ids, /*skip_special=*/false);
            EXPECT_TRUE(back == c.text, ("tokenizer stress round-trip " + c.name).c_str());
            EXPECT_TRUE(ms < 1000.0, ("tokenizer stress latency < 1000 ms " + c.name).c_str());
            std::printf("[PASS] tokenizer stress %-18s %7zu B -> %7zu tokens in %7.1f ms\n",
                        c.name.c_str(), c.text.size(), ids.size(), ms);
        }
    }

    // (d) Un-accelerated regex "[a-z]+" hits unicode_regex_split_stl() std::regex fallback.
    const std::string tk_stl = "/tmp/g2m_iso_bpe_tok_stl_" + std::to_string(::getpid()) + ".json";
    write_synthetic_bpe_tokenizer(tk_stl, /*custom_regex_only=*/true);
    {
        Tokenizer tok_stl(tk_stl);
        const std::string a64k(65536, 'a');
        const auto t0 = std::chrono::steady_clock::now();
        const auto ids = tok_stl.encode(a64k, /*parse_special=*/false);
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        EXPECT_TRUE(!ids.empty(), "STL fallback \"[a-z]+\" produces tokens for 'a'*65536");
        EXPECT_TRUE(tok_stl.decode(ids, /*skip_special=*/false) == a64k,
                    "STL fallback \"[a-z]+\" round-trip 'a'*65536");
        std::printf("[PASS] tokenizer un-accelerated regex \"[a-z]+\" (stl fallback): 'a'*65536 -> %zu tokens in %.1f ms\n",
                    ids.size(), ms);
    }
    std::remove(tk.c_str());
    std::remove(tk_stl.c_str());
}

}  // namespace

int main() {
    test_model_backend_contract();
    test_rolling_itl_tracker();
    test_roce_health_monitor();
    test_prometheus_and_serving_primitives();
    test_tokenizer_linear_bpe_and_stl_fallback();

    if (g_failures > 0) {
        std::fprintf(stderr, "[FAIL] test_runtime_serving_isolation: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("[PASS] test_runtime_serving_isolation: all S2 isolation + L6 telemetry tests passed (0 dsv41 symbols linked).\n");
    return 0;
}
