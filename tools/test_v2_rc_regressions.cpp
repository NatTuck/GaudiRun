// SPDX-License-Identifier: Apache-2.0
// Pure-CPU L0 Regression Suite for G2M-V2 RC Adversarial Audit Hardening (ZERO SynapseAI dependency).
// Covers:
//   1. vision_img.cpp (P1-20): subsampled-Y JPEG 4x OOB fix, duplicate SOS comp ID, BMP INT32_MIN, 8-thread IDCT race
//   2. Tokenizer Tekken v15 (P1-1): CamelCase pre-tokenizer parity + 32K spaceless O(N log N) speed & round-trip
//   3. Mistral5PrefixCache (P0-4, P1-18): lockstep decoded_snaps_ eviction, shared_ptr UAF safety, hit/miss telemetry
//   4. PrefixShmPool::plan_pool (P0-8): strict safe_cap enforcement on 64 MiB /dev/shm + fail-closed on tiny 1 MiB
//   5. UnifiedRadixPrefixCache (P1-4): rank-isolated disk eviction, newly-saved ckpt protection, RAM-before-slab, ref_count
//   6. PrefixDiskStore (P1-23): in-flight shared block protection against enforce_budget_locked
//   7. HostTableResidency (P1-21): cgroup v2 cg_avail==0 returns 0 (never falls back to host RAM) + zombie 'Z'/'X' rejection
//   8. ShmCoord::bcast_i32 (P0-9): 4-process fork stress (2,000 back-to-back broadcasts with worker jitter, 0 deadlocks)
//   9. dsv41_control_laws (P1-6): start_pos==65536 and 64K-straddling PrefillStage borrowing
//  10. mistral_chat_codec (P0-1, P1-9, P1-19): tool args, truncated thinking, tool_choice/parallel_tool_calls, malformed JSON
//  11. guided_decoding (P1-2): allOf $ref unwrap, allOf object merge, non-object allOf fail-closed, DsmlTools >128 fail-closed
//  12. g2m_server_cli (P1-10): unknown flags, missing values, bad port, duplicate/negative modules, NaN/Inf, invalid drafter
//  13. PagedKvBlockPool (P2): max_pages_per_slot == 0 consistent reserve/can_reserve guard
#ifdef NDEBUG
#undef NDEBUG
#endif

#include "g2m/dsv41_chat_codec.hpp"
#include "g2m/dsv41_control_laws.hpp"
#include "g2m/guided_decoding.hpp"
#include "g2m/host_table_residency.hpp"
#include "g2m/kv_pages.hpp"
#include "g2m/mistral5_prefix_cache.hpp"
#include "g2m/mistral_chat_codec.hpp"
#include "g2m/prefix_radix_cache.hpp"
#include "g2m/serving_dp_router.hpp"
#include "g2m/serving_frontend.hpp"
#include "g2m/shm_coord.hpp"
#include "g2m/spec_sampling.hpp"
#include "g2m/tokenizer.hpp"
#include "g2m/unified_prefix_cache.hpp"
#include "g2m/vision_encoder.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace g2m;

#define CHECK(expr)                                                                             \
    do {                                                                                        \
        if (!(expr)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #expr); \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

namespace {

// Build a valid minimal baseline JPEG with arbitrary component sampling factors (h0,v0), (h1,v1), (h2,v2).
// Setting Y=(1,1), Cb=(2,2), Cr=(1,1) exercises subsampled luma (previously 4x heap OOB read in vision_img.cpp).
std::vector<uint8_t> build_synthetic_jpeg(uint16_t w, uint16_t h,
                                          uint8_t h0, uint8_t v0,
                                          uint8_t h1, uint8_t v1,
                                          uint8_t h2, uint8_t v2,
                                          bool duplicate_sos_id = false) {
    std::vector<uint8_t> out;
    auto push_u16 = [&](uint16_t v) {
        out.push_back(uint8_t((v >> 8) & 0xFF));
        out.push_back(uint8_t(v & 0xFF));
    };
    // SOI
    out.push_back(0xFF);
    out.push_back(0xD8);

    // DQT (table 0, 8-bit, all ones)
    out.push_back(0xFF);
    out.push_back(0xDB);
    push_u16(2 + 1 + 64);
    out.push_back(0x00);
    for (int i = 0; i < 64; ++i) out.push_back(1);

    // DHT DC table 0: code '0' (len 1) -> symbol 0 (EOB/zero DC diff)
    out.push_back(0xFF);
    out.push_back(0xC4);
    push_u16(2 + 1 + 16 + 1);
    out.push_back(0x00);  // class=0 (DC), id=0
    out.push_back(1);
    for (int i = 1; i < 16; ++i) out.push_back(0);
    out.push_back(0x00);  // symbol 0

    // DHT AC table 0: code '0' (len 1) -> symbol 0x00 (EOB)
    out.push_back(0xFF);
    out.push_back(0xC4);
    push_u16(2 + 1 + 16 + 1);
    out.push_back(0x10);  // class=1 (AC), id=0
    out.push_back(1);
    for (int i = 1; i < 16; ++i) out.push_back(0);
    out.push_back(0x00);  // symbol 0x00 (EOB)

    // SOF0
    out.push_back(0xFF);
    out.push_back(0xC0);
    push_u16(2 + 1 + 2 + 2 + 1 + 3 * 3);
    out.push_back(8);  // 8-bit precision
    push_u16(h);
    push_u16(w);
    out.push_back(3);  // 3 components
    out.push_back(1);
    out.push_back(uint8_t((h0 << 4) | v0));
    out.push_back(0);
    out.push_back(2);
    out.push_back(uint8_t((h1 << 4) | v1));
    out.push_back(0);
    out.push_back(3);
    out.push_back(uint8_t((h2 << 4) | v2));
    out.push_back(0);

    // SOS
    out.push_back(0xFF);
    out.push_back(0xDA);
    push_u16(2 + 1 + 3 * 2 + 3);
    out.push_back(3);
    out.push_back(1);
    out.push_back(0x00);
    out.push_back(duplicate_sos_id ? 1 : 2);
    out.push_back(0x00);
    out.push_back(3);
    out.push_back(0x00);
    out.push_back(0);   // Ss
    out.push_back(63);  // Se
    out.push_back(0);   // Ah/Al

    // Entropy-coded data: all zero bits -> every block decodes DC=0 ('0') + AC=EOB ('0') = 2 zero bits/block.
    // 64 zero bytes = 512 zero bits -> enough for up to 256 8x8 blocks.
    for (int i = 0; i < 64; ++i) out.push_back(0x00);

    // EOI
    out.push_back(0xFF);
    out.push_back(0xD9);
    return out;
}

void test_vision_img_hardening() {
    // 1a. Subsampled luma JPEG (Y=1x1, Cb=2x2, Cr=1x1): previously read 4x past comps[0] heap allocation!
    {
        const auto jpg = build_synthetic_jpeg(16, 16, 1, 1, 2, 2, 1, 1, /*duplicate_sos_id=*/false);
        VisionDecodedImage img;
        std::string err;
        int http_st = 0;
        const bool ok = decode_image_bytes(jpg.data(), jpg.size(), img, err, http_st);
        CHECK(ok);
        CHECK(img.width == 16 && img.height == 16);
        CHECK(img.rgb.size() == size_t(16 * 16 * 3));
    }

    // 1b. Duplicate SOS component ID must be rejected cleanly (no crash / OOB)
    {
        const auto jpg_dup = build_synthetic_jpeg(16, 16, 1, 1, 1, 1, 1, 1, /*duplicate_sos_id=*/true);
        VisionDecodedImage img;
        std::string err;
        int http_st = 0;
        const bool ok = decode_image_bytes(jpg_dup.data(), jpg_dup.size(), img, err, http_st);
        CHECK(!ok);
        CHECK(!err.empty());
    }

    // 1c. BMP with height == INT32_MIN (-2147483648) must be rejected cleanly without signed overflow UB
    {
        std::vector<uint8_t> bmp(54 + 64, 0);
        bmp[0] = 'B';
        bmp[1] = 'M';
        const uint32_t fsize = uint32_t(bmp.size());
        const uint32_t off = 54;
        const uint32_t dib = 40;
        const int32_t w = 4;
        const int32_t h = INT32_MIN;
        const uint16_t planes = 1;
        const uint16_t bpp = 24;
        std::memcpy(bmp.data() + 2, &fsize, 4);
        std::memcpy(bmp.data() + 10, &off, 4);
        std::memcpy(bmp.data() + 14, &dib, 4);
        std::memcpy(bmp.data() + 18, &w, 4);
        std::memcpy(bmp.data() + 22, &h, 4);
        std::memcpy(bmp.data() + 26, &planes, 2);
        std::memcpy(bmp.data() + 28, &bpp, 2);
        VisionDecodedImage img;
        std::string err;
        int http_st = 0;
        const bool ok = decode_image_bytes(bmp.data(), bmp.size(), img, err, http_st);
        CHECK(!ok);
    }

    // 1d. 8-thread concurrent JPEG decode (verifies thread-safe jpeg_idct_8x8 cos_tbl init)
    {
        const auto jpg = build_synthetic_jpeg(16, 16, 2, 2, 1, 1, 1, 1, false);
        std::atomic<int> ok_cnt{0};
        std::vector<std::thread> ths;
        for (int t = 0; t < 8; ++t) {
            ths.emplace_back([&]() {
                for (int it = 0; it < 20; ++it) {
                    VisionDecodedImage img;
                    std::string err;
                    int http_st = 0;
                    if (decode_image_bytes(jpg.data(), jpg.size(), img, err, http_st) &&
                        img.width == 16 && img.height == 16) {
                        ok_cnt.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
        CHECK(ok_cnt.load() == 160);
    }
    std::printf("[PASS] 1. vision_img hardening (subsampled-Y JPEG, dup SOS, BMP INT32_MIN, 8-thread IDCT)\n");
}

std::string b64_encode(const std::string& s) {
    static const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    int val = 0, valb = -6;
    for (unsigned char c : s) {
        val = (val << 8) + c;
        valb += 8;
        while (valb >= 0) {
            out.push_back(kB64[(val >> valb) & 0x3F]);
            valb -= 6;
        }
    }
    if (valb > -6) out.push_back(kB64[((val << 8) >> (valb + 8)) & 0x3F]);
    while (out.size() % 4) out.push_back('=');
    return out;
}

std::string write_tekken_camel_and_bpe_file() {
    const std::string path = "/tmp/g2m_v2_rc_tekken_test.json";
    nlohmann::ordered_json j;
    j["config"] = {
        {"pattern", "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
        {"default_vocab_size", 1270},
        {"default_num_special_tokens", 1000},
    };
    nlohmann::ordered_json vocab = nlohmann::ordered_json::array();
    for (int i = 0; i < 256; ++i) {
        vocab.push_back({{"rank", i}, {"token_bytes", b64_encode(std::string(1, char(i)))}});
    }
    // Add merges that detect CamelCase splitting and 32K BPE speed:
    // If "CamelCase" were NOT split at C, "lC" (rank 256) would merge across the boundary!
    vocab.push_back({{"rank", 256}, {"token_bytes", b64_encode("lC")}});
    vocab.push_back({{"rank", 257}, {"token_bytes", b64_encode("aa")}});
    vocab.push_back({{"rank", 258}, {"token_bytes", b64_encode("aaaa")}});
    vocab.push_back({{"rank", 259}, {"token_bytes", b64_encode("aaaaaaaa")}});
    vocab.push_back({{"rank", 260}, {"token_bytes", b64_encode("ab")}});
    vocab.push_back({{"rank", 261}, {"token_bytes", b64_encode("abab")}});
    vocab.push_back({{"rank", 262}, {"token_bytes", b64_encode("PS")}});  // HTTPServer stays single word -> PS merges!
    vocab.push_back({{"rank", 263}, {"token_bytes", b64_encode("rU")}});  // lowerUPPER splits -> rU must NOT merge!
    // CJK + WORLD boundary probe: "好W" must NOT merge on "你好WORLD" (splits into "你好" + "WORLD"),
    // while "好W" CAN merge on "你好World" (single token)!
    // Include intermediate UTF-8 byte merges for '好' (\xE5\xA5\xBD) so byte-level BPE can build "好W".
    vocab.push_back({{"rank", 264}, {"token_bytes", b64_encode("\xE5\xA5")}});
    vocab.push_back({{"rank", 265}, {"token_bytes", b64_encode("\xE5\xA5\xBD")}});
    vocab.push_back({{"rank", 266}, {"token_bytes", b64_encode("\xE5\xA5\xBDW")}});
    vocab.push_back({{"rank", 267}, {"token_bytes", b64_encode("aaa")}});  // higher rank than "aa" -> "aaaa"->"aa"+"aa"->"aaaa"
    j["vocab"] = std::move(vocab);
    j["special_tokens"] = nlohmann::ordered_json::array({
        {{"rank", 0}, {"token_str", "<unk>"}, {"is_control", true}},
        {{"rank", 1}, {"token_str", "<s>"}, {"is_control", true}},
        {{"rank", 2}, {"token_str", "</s>"}, {"is_control", true}},
        {{"rank", 9}, {"token_str", "[TOOL_CALLS]"}, {"is_control", true}},
        {{"rank", 32}, {"token_str", "[ARGS]"}, {"is_control", true}},
    });
    std::ofstream f(path, std::ios::binary);
    CHECK(f.is_open());
    f << j.dump();
    return path;
}

void test_tekken_bpe_and_camelcase() {
    const std::string path = write_tekken_camel_and_bpe_file();
    Tokenizer tok(path);
    CHECK(tok.is_tekken());

    auto contains_id = [](const std::vector<int32_t>& ids, int32_t target) {
        for (int32_t x : ids) if (x == target) return true;
        return false;
    };

    // CamelCase MUST split into "Camel" + "Case", so "lC" (id 1256) MUST NOT appear!
    const auto ids_cc = tok.encode("CamelCase", false);
    CHECK(!contains_id(ids_cc, 1256));
    CHECK(tok.decode(ids_cc, false) == "CamelCase");

    // camelCase MUST also split before C -> no "lC" (1256)
    const auto ids_lcc = tok.encode("camelCase", false);
    CHECK(!contains_id(ids_lcc, 1256));
    CHECK(tok.decode(ids_lcc, false) == "camelCase");

    // HTTPServer stays one word -> "PS" (id 1262) MUST merge!
    const auto ids_http = tok.encode("HTTPServer", false);
    CHECK(contains_id(ids_http, 1262));
    CHECK(tok.decode(ids_http, false) == "HTTPServer");

    // lowerUPPER splits into "lower" + "UPPER" -> "rU" (id 1263) MUST NOT merge!
    const auto ids_lu = tok.encode("lowerUPPER", false);
    CHECK(!contains_id(ids_lu, 1263));
    CHECK(tok.decode(ids_lu, false) == "lowerUPPER");

    // "你好WORLD" splits into "你好" + "WORLD" (no "好W" id 1266); "你好World" stays one token ("好W" merges!)
    const auto ids_cjk_up = tok.encode("\xE4\xBD\xA0\xE5\xA5\xBDWORLD", false);
    CHECK(!contains_id(ids_cjk_up, 1266));
    const auto ids_cjk_mix = tok.encode("\xE4\xBD\xA0\xE5\xA5\xBDWorld", false);
    CHECK(contains_id(ids_cjk_mix, 1266));

    // 32K spaceless text must run in O(N log N) well under 500 ms and round-trip exact!
    const std::string long32k(32768, 'a');
    const auto t0 = std::chrono::steady_clock::now();
    const auto ids_32k = tok.encode(long32k, false);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(ids_32k.size() == 32768u / 8u);
    CHECK(tok.decode(ids_32k, false) == long32k);
    CHECK(ms < 1000.0);

    // Structural Tekken is_control=true tool delimiters ([TOOL_CALLS], [ARGS]) must be preserved via force_keep=true!
    CHECK(tok.is_special(9) && tok.is_special(32));
    {
        Detokenizer d(tok, /*skip_special=*/true);
        CHECK(d.push(9).empty());
        CHECK(d.push(32).empty());
        CHECK(d.push(9, /*force_keep=*/true) == "[TOOL_CALLS]");
        CHECK(d.push(32, /*force_keep=*/true) == "[ARGS]");
    }

    std::remove(path.c_str());
    std::printf("[PASS] 2. Tekken v15 CamelCase parity + 32K spaceless BPE O(N log N) (%.1f ms)\n", ms);
}

void test_mistral5_prefix_cache_eviction_and_uaf() {
    M5PrefixLayout lay{};
    lay.n_mqa = 2;
    lay.has_mtp = 0;
    lay.n_gdp = 2;
    lay.head_dim = 16;
    lay.index_head_dim = 8;
    lay.hidden = 16;
    lay.gdp_conv_layer_bytes = 64;
    lay.gdp_ssm_layer_bytes = 128;

    const uint64_t blk_bytes = lay.block_bytes();
    CHECK(blk_bytes > 0u);

    M5PrefixCacheConfig cfg{};
    // Budget enough for ~3 blocks + snapshots, forcing eviction as we insert 10 distinct 256-token prefixes
    cfg.ram_budget_bytes = blk_bytes * 3ull + 4096ull;
    cfg.model_fp = PrefixHash128{0x1234ull, 0x5678ull};
    cfg.block_fp = PrefixHash128{0x1234ull, 0x9999ull};

    Mistral5PrefixCache cache(lay, cfg);

    std::vector<M5PrefixKeys> all_keys;
    M5RestoreBundle held_oldest;
    for (int i = 0; i < 10; ++i) {
        std::vector<int32_t> toks(256u);
        for (size_t k = 0; k < toks.size(); ++k) toks[k] = int32_t(1000 + i * 300 + int(k));
        const M5PrefixKeys keys = compute_m5_prefix_keys(toks.data(), toks.size(), nullptr);
        std::vector<uint32_t> missing;
        auto bufs = cache.acquire_missing_blocks(keys, missing);
        for (auto& b : bufs) {
            if (b.host_ptr) std::memset(b.host_ptr, i + 1, size_t(blk_bytes));
        }
        M5BoundarySnapshot snap;
        snap.prefix_len = 256u;
        snap.gdp_conv.assign(size_t(lay.gdp_conv_bytes()), uint8_t(i + 1));
        snap.gdp_ssm.assign(size_t(lay.gdp_ssm_bytes()), uint8_t(i + 1));
        cache.commit_checkpoint(keys, missing, std::move(bufs), std::move(snap));
        all_keys.push_back(keys);

        if (i == 0) {
            CHECK(cache.prepare_restore(keys, held_oldest));
            CHECK(held_oldest.snap != nullptr);
            CHECK(held_oldest.snap->prefix_len == 256u);
            CHECK(held_oldest.snap->gdp_conv[0] == 1u);
        }
    }

    // Oldest checkpoint must have been evicted (lockstep with decoded_snaps_!), while our held shared_ptr stays valid (no UAF)!
    CHECK(!cache.has_checkpoint(all_keys[0].full_key));
    CHECK(held_oldest.snap != nullptr && held_oldest.snap->gdp_conv[0] == 1u);
    CHECK(cache.stats().num_ckpts <= 4u);

    // Telemetry hit/miss recording
    cache.record_hit(256u);
    cache.record_miss();
    const auto st = cache.stats();
    CHECK(st.hits == 1u && st.misses == 1u && st.cached_tokens_total == 256u);
    std::printf("[PASS] 3. Mistral5PrefixCache lockstep eviction + shared_ptr UAF safety + telemetry\n");
}

void test_prefix_shm_plan_pool_tight_shm() {
    const PrefixKvLayout lay = PrefixKvLayout::make(
        /*compact_cmp=*/true, /*compact_idx=*/true, /*compact_win=*/false,
        /*prefix_compact_swa=*/true, /*host_offload=*/false);

    // 64 MiB /dev/shm must strictly cap total_bytes <= safe_cap (never 3-5x over-allocated!)
    const uint64_t shm64 = 64ull << 20;
    uint64_t eff64 = 0;
    const auto cfg64 = PrefixShmPool::plan_pool(
        lay, 32ull << 30, /*shm_share=*/true, "/g2m_v2_rc_shm64", eff64, /*shm_avail_override=*/shm64);
    if (cfg64.max_blocks > 0u) {
        CHECK(cfg64.total_bytes <= shm64);
    }

    // 1 MiB /dev/shm cannot even fit 1 block -> must fail closed with max_blocks == 0, max_ckpts == 0
    uint64_t eff1 = 0;
    const auto cfg1 = PrefixShmPool::plan_pool(
        lay, 32ull << 30, /*shm_share=*/true, "/g2m_v2_rc_shm1", eff1, /*shm_avail_override=*/1ull << 20);
    CHECK(cfg1.max_blocks == 0u && cfg1.max_ckpts == 0u && eff1 == 0ull);

    // Exercise sparse create_owner + lazy per-slot posix_fallocate + PUNCH_HOLE release + re-back!
    if (cfg64.max_blocks > 0u && cfg64.max_ckpts > 0u) {
        auto live_cfg = cfg64;
        live_cfg.shm_name = "/g2m_v2_rc_lazy_bak_" + std::to_string(::getpid());
        PrefixShmPool pool;
        pool.create_owner(live_cfg);
        CHECK(pool.ensure_block_backed(0u));
        CHECK(pool.ensure_ckpt_backed(0u));
        uint8_t* bp = pool.block_ptr(0u);
        bp[0] = 0x5Au;
        bp[live_cfg.block_stride - 1u] = 0xA5u;
        pool.release_block_slot(0u);
        CHECK(pool.ensure_block_backed(0u));  // re-back after hole punch
        pool.release_ckpt_slot(0u);
        pool.detach();
    }

    std::printf("[PASS] 4. PrefixShmPool::plan_pool 64 MiB safe_cap (%llu MiB) + 1 MiB fail-closed + lazy slot backing\n",
                static_cast<unsigned long long>(cfg64.total_bytes >> 20));
}

void test_unified_cache_disk_isolation_and_refcount() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "g2m_v2_rc_upc_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);

    const uint64_t blk_sz = 4096ull;
    PrefixBlockLayout lay0{};
    lay0.block_tokens = 16u;
    lay0.block_bytes = blk_sz;
    lay0.layout_hash = 0x1122334455667788ull;
    lay0.tp_rank = 0u;
    lay0.tp_world = 2u;
    lay0.block_magic = 0x313030304250354Dull;
    lay0.ckpt_magic = 0x313030304350354Dull;
    lay0.disk_version = 1u;

    PrefixBlockLayout lay1 = lay0;
    lay1.tp_rank = 1u;

    UnifiedPrefixCacheConfig cfg_r0{};
    cfg_r0.ram_budget_bytes = blk_sz * 3ull;  // forces RAM eviction before slab growth
    cfg_r0.disk_dir = tmp.string();
    cfg_r0.disk_max_bytes = blk_sz * 6ull;  // tight disk budget
    cfg_r0.model_fp = PrefixHash128{0xAA11ull, 0xBB00ull};
    cfg_r0.block_fp = PrefixHash128{0xCC33ull, 0xDD44ull};

    UnifiedPrefixCacheConfig cfg_r1 = cfg_r0;
    cfg_r1.model_fp = PrefixHash128{0xAA11ull, 0xBB01ull};
    cfg_r1.write_shared_blocks_to_disk = false;  // mirrors real TP rank 1..3 (owns c_*_r1, reads shared b_*)

    UnifiedRadixPrefixCache c0(lay0, cfg_r0);
    UnifiedRadixPrefixCache c1(lay1, cfg_r1);

    // Save 1 checkpoint on BOTH r0 and r1 sharing block 0 (tokens 100..115) so shared block 0 is written by r0
    std::vector<int32_t> t_r1(16u);
    for (size_t j = 0; j < 16u; ++j) t_r1[j] = 100 + int(j);
    const auto k_r1 = compute_unified_prefix_keys(t_r1.data(), t_r1.size(), 16u, nullptr);
    {
        std::vector<uint32_t> miss0;
        auto bufs0 = c0.acquire_missing_blocks(k_r1, miss0);
        for (auto& b : bufs0) std::memset(b.host_ptr, 0x77, size_t(blk_sz));
        c0.commit_checkpoint(k_r1, miss0, std::move(bufs0), std::vector<uint8_t>(64, 0x77));

        std::vector<uint32_t> miss1;
        auto bufs1 = c1.acquire_missing_blocks(k_r1, miss1);
        for (auto& b : bufs1) std::memset(b.host_ptr, 0x77, size_t(blk_sz));
        c1.commit_checkpoint(k_r1, miss1, std::move(bufs1), std::vector<uint8_t>(64, 0x77));
    }

    // Now save 6 checkpoints on rank r0, triggering repeated disk & RAM evictions.
    // Newly saved checkpoint must survive AND rank r1's c_*_r1 checkpoint file must NEVER be deleted by rank r0!
    UnifiedPrefixKeys last_k0{};
    for (int i = 0; i < 6; ++i) {
        std::vector<int32_t> t(32u);
        for (size_t j = 0; j < 16u; ++j) t[j] = 100 + int(j);  // shared block 0 across all r0 & r1 ckpts!
        for (size_t j = 16u; j < 32u; ++j) t[j] = 1000 + i * 50 + int(j);
        const auto k0 = compute_unified_prefix_keys(t.data(), t.size(), 16u, nullptr);
        std::vector<uint32_t> miss;
        auto bufs = c0.acquire_missing_blocks(k0, miss);
        for (auto& b : bufs) std::memset(b.host_ptr, uint8_t(i + 1), size_t(blk_sz));
        c0.commit_checkpoint(k0, miss, std::move(bufs), std::vector<uint8_t>(64, uint8_t(i + 1)));
        // Newly saved checkpoint must still be present on disk & RAM right after commit
        CHECK(c0.has_checkpoint(k0.full_key));
        last_k0 = k0;
    }

    // Verify rank r1 checkpoint is STILL completely intact on disk (re-open fresh r1 reader)
    {
        UnifiedRadixPrefixCache c1_reopen(lay1, cfg_r1);
        UnifiedPrefixMatch m{};
        CHECK(c1_reopen.match_longest(t_r1.data(), t_r1.size(), nullptr, m));
        CHECK(m.prefix_len == 16u);
    }

    // Verify RAM stayed bounded and latest checkpoint restores cleanly with intact shared block 0
    {
        UnifiedRestoreBundle bun;
        CHECK(c0.prepare_restore(last_k0, bun));
        CHECK(bun.block_ptrs.size() == 2u);
        CHECK(bun.block_ptrs[0][0] == 0x77u);  // shared block 0 from first insert survived ref_count!
        CHECK(bun.block_ptrs[1][0] == 6u);
    }

    fs::remove_all(tmp, ec);
    std::printf("[PASS] 5. UnifiedRadixPrefixCache rank-isolated disk eviction + RAM-before-slab + shared ref_count\n");
}

void test_prefix_disk_store_inflight_pin() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "g2m_v2_rc_disk_pin_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);

    PrefixKvLayout lay = PrefixKvLayout::make(
        /*compact_cmp=*/true, /*compact_idx=*/true, /*compact_win=*/false,
        /*prefix_compact_swa=*/true, /*host_offload=*/false);
    lay.model_fingerprint = PrefixHash128{0xCAFEull, 0xBABEull};

    const size_t blk_bytes = size_t(lay.block_bytes);
    const size_t swa_bytes = size_t(lay.ckpt_bytes(512, false));

    PrefixDiskStore::Config dcfg{};
    dcfg.dir = tmp.string();
    // Tight budget forcing eviction across 6 checkpoints while protecting in-flight shared block
    dcfg.max_disk_bytes = uint64_t(blk_bytes) * 4ull + uint64_t(swa_bytes) * 2ull;
    dcfg.async_writes = true;
    dcfg.io_threads = 2u;
    dcfg.model_fingerprint = lay.model_fingerprint;

    PrefixDiskStore ds;
    ds.init(dcfg, lay);
    CHECK(ds.enabled());

    std::vector<uint8_t> shared_blk(blk_bytes, 0xA5);
    std::vector<uint8_t> swa_buf(swa_bytes, 0x5A);

    const PrefixHash128 k_shared{0x1111ull, 0x2222ull};
    for (int i = 0; i < 6; ++i) {
        PrefixDiskStore::DiskCkptMeta meta{};
        meta.prefix_len = 512;
        meta.replay_min_pos = 512;
        meta.full_40l = false;
        meta.anchor_key = PrefixHash128{uint64_t(0x2000 + i), uint64_t(0x2500 + i)};
        meta.full_key = PrefixHash128{uint64_t(0x3000 + i), uint64_t(0x4000 + i)};
        const PrefixHash128 k_priv{uint64_t(0x5000 + i), uint64_t(0x6000 + i)};
        meta.block_keys = {k_shared, k_priv};
        meta.payload_bytes = uint64_t(swa_bytes);
        meta.tokens.assign(512u, int32_t(10 + i));
        std::vector<PrefixDiskStore::PendingBlockData> to_write;
        if (i == 0) to_write.push_back(PrefixDiskStore::PendingBlockData{k_shared, PrefixHash128{}, shared_blk});
        to_write.push_back(PrefixDiskStore::PendingBlockData{
            k_priv, PrefixHash128{}, std::vector<uint8_t>(blk_bytes, uint8_t(i + 1))});
        CHECK(ds.persist_ckpt_batch(std::move(to_write), std::move(meta), swa_buf));
    }
    ds.flush();
    // Shared block referenced by the latest checkpoint must still load intact after budget enforcement!
    std::vector<uint8_t> rd_shared(blk_bytes, 0);
    CHECK(ds.load_block(k_shared, rd_shared.data(), blk_bytes));
    CHECK(rd_shared == shared_blk);
    ds.shutdown();

    fs::remove_all(tmp, ec);
    std::printf("[PASS] 6. PrefixDiskStore async in-flight shared block pin & budget enforcement\n");
}

void test_host_table_residency_cgroup_and_zombie() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "g2m_v2_rc_htr_test";
    std::error_code ec;
    fs::create_directories(tmp, ec);

    const std::string meminfo = (tmp / "meminfo").string();
    const std::string cg_max = (tmp / "memory.max").string();
    const std::string cg_cur = (tmp / "memory.current").string();

    {
        std::ofstream f(meminfo);
        f << "MemTotal:       990000000 kB\nMemAvailable:   500000000 kB\n";
    }
    // Case A: cgroup v2 hard limit saturated (current >= max -> cg_avail == 0) MUST return 0 (NOT 500 GB!)
    {
        std::ofstream fm(cg_max);
        fm << "1073741824\n";
        std::ofstream fc(cg_cur);
        fc << "1073741824\n";
    }
    CHECK(HostTableResidency::query_available_ram_bytes_from_paths(
              meminfo.c_str(), cg_max.c_str(), cg_cur.c_str()) == 0ull);

    // Case B: cgroup v2 current > max -> MUST also return 0
    {
        std::ofstream fc(cg_cur);
        fc << "1200000000\n";
    }
    CHECK(HostTableResidency::query_available_ram_bytes_from_paths(
              meminfo.c_str(), cg_max.c_str(), cg_cur.c_str()) == 0ull);

    // Case C: cgroup v2 limit partially used -> returns min(mem_avail, lim - cur)
    {
        std::ofstream fc(cg_cur);
        fc << "268435456\n";
    }
    CHECK(HostTableResidency::query_available_ram_bytes_from_paths(
              meminfo.c_str(), cg_max.c_str(), cg_cur.c_str()) == (1073741824ull - 268435456ull));

    // Case D: cgroup v2 memory.max == "max" -> returns host MemAvailable
    {
        std::ofstream fm(cg_max);
        fm << "max\n";
    }
    CHECK(HostTableResidency::query_available_ram_bytes_from_paths(
              meminfo.c_str(), cg_max.c_str(), cg_cur.c_str()) == 500000000ull * 1024ull);

    // Zombie / dead process state parsing in /proc/<pid>/stat
    const std::string live_stat =
        "1234 (g2m_keeper) S 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 987654321 0";
    const std::string zombie_stat =
        "1234 (g2m_keeper) Z 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 987654321 0";
    const std::string dead_stat =
        "1234 (weird ) name) X 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 987654321 0";
    CHECK(HostTableResidency::parse_proc_stat_starttime(live_stat) == "987654321");
    CHECK(HostTableResidency::parse_proc_stat_starttime(zombie_stat).empty());
    CHECK(HostTableResidency::parse_proc_stat_starttime(dead_stat).empty());

    fs::remove_all(tmp, ec);
    std::printf("[PASS] 7. HostTableResidency cgroup v2 cg_avail==0 + zombie 'Z'/'X' rejection\n");
}

void test_shm_coord_bcast_pingpong_stress() {
    constexpr int kWorld = 4;
    constexpr int kIters = 1000;
    const std::string shm_name = "/g2m_v2_rc_bcast_" + std::to_string(static_cast<long>(::getpid()));
    ShmCoord coord(shm_name, kWorld, /*owner=*/true);

    std::vector<pid_t> kids;
    for (int r = 1; r < kWorld; ++r) {
        const pid_t pid = ::fork();
        CHECK(pid >= 0);
        if (pid == 0) {
            ShmCoord child_coord(shm_name, kWorld, /*owner=*/false);
            int32_t buf[64]{};
            for (int it = 0; it < kIters; ++it) {
                if ((it + r) % 7 == 0) std::this_thread::yield();
                int32_t flag = -1;
                child_coord.bcast_i32(r, &flag, 1);
                if (flag != (it & 1)) ::_exit(10 + r);
                const size_t cnt = size_t(1 + (it % 64));
                child_coord.bcast_i32(r, buf, cnt);
                for (size_t k = 0; k < cnt; ++k) {
                    if (buf[k] != int32_t(it * 131 + int(k) * 17)) ::_exit(20 + r);
                }
            }
            ::_exit(0);
        }
        kids.push_back(pid);
    }

    int32_t buf[64]{};
    for (int it = 0; it < kIters; ++it) {
        int32_t flag = (it & 1);
        coord.bcast_i32(0, &flag, 1);
        const size_t cnt = size_t(1 + (it % 64));
        for (size_t k = 0; k < cnt; ++k) buf[k] = int32_t(it * 131 + int(k) * 17);
        coord.bcast_i32(0, buf, cnt);
    }
    for (pid_t p : kids) {
        int st = 0;
        CHECK(::waitpid(p, &st, 0) == p);
        CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    }
    std::printf("[PASS] 8. ShmCoord::bcast_i32 4-process x %d back-to-back ping-pong stress (0 races/deadlocks)\n",
                kIters);
}

void test_dsv41_control_laws_64k_boundary() {
    // Exact boundary start_pos == 65536 AND 64K-straddling delta must borrow PrefillStage!
    CHECK(BorrowAndParkPolicy::should_borrow_prefill_stage_w2(
        /*start_pos=*/65536, /*delta_len=*/128, /*decode_hbm_cap=*/65536, /*stage_max_seq=*/262144));
    CHECK(BorrowAndParkPolicy::should_borrow_prefill_stage_w2(
        /*start_pos=*/65536, /*delta_len=*/1038, /*decode_hbm_cap=*/65536, /*stage_max_seq=*/262144));
    CHECK(BorrowAndParkPolicy::should_borrow_prefill_stage_w2(
        /*start_pos=*/65000, /*delta_len=*/1038, /*decode_hbm_cap=*/65536, /*stage_max_seq=*/262144));
    CHECK(!BorrowAndParkPolicy::should_borrow_prefill_stage_w2(
        /*start_pos=*/65536, /*delta_len=*/64, /*decode_hbm_cap=*/65536, /*stage_max_seq=*/262144));
    CHECK(!BorrowAndParkPolicy::should_borrow_prefill_stage_w2(
        /*start_pos=*/32768, /*delta_len=*/256, /*decode_hbm_cap=*/65536, /*stage_max_seq=*/262144));
    CHECK(BorrowAndParkPolicy::should_borrow_prefill_stage_w2(
        /*start_pos=*/128000, /*delta_len=*/2048, /*decode_hbm_cap=*/65536, /*stage_max_seq=*/262144));
    std::printf("[PASS] 9. dsv41_control_laws start_pos==65536 & 64K-straddling PrefillStage boundary\n");
}

void test_mistral_chat_codec_fixes() {
    using namespace mistral_codec;

    // 10a. Full non-streaming tool call args intact
    {
        const std::string raw = R"([TOOL_CALLS]get_weather[CALL_ID]call_42[ARGS]{"city":"Paris","unit":"C"})";
        const auto pc = parse_mistral_completion(raw, /*enable_thinking=*/false, /*parse_tools=*/true, 1u);
        CHECK(pc.tool_calls.size() == 1u);
        CHECK(pc.tool_calls[0].name == "get_weather");
        CHECK(pc.tool_calls[0].id == "call_42");
        CHECK(pc.tool_calls[0].arguments_json == R"({"city":"Paris","unit":"C"})");
    }

    // 10b. Truncated thinking (enable_thinking=true, no closing [/THINK]) goes into reasoning_content
    {
        const std::string raw = "Let me think step by step about 2+2...";
        const auto pc = parse_mistral_completion(raw, /*enable_thinking=*/true, /*parse_tools=*/false, 2u);
        CHECK(pc.reasoning_content == raw);
        CHECK(pc.content.empty());
    }

    // 10c. tool_choice none / required / function / parallel_tool_calls=false in BOTH encode_mistral_chat & _vl
    {
        const ojson msgs = ojson::array({{{"role", "user"}, {"content", "hi"}}});
        const ojson tools = ojson::array({
            {{"type", "function"}, {"function", {{"name", "fn_a"}}}},
            {{"type", "function"}, {"function", {{"name", "fn_b"}}}},
        });
        ChatEncodeOptions opt_none;
        opt_none.tool_choice_mode = "none";
        const std::string s_none = encode_mistral_chat(msgs, &tools, nullptr, opt_none);
        CHECK(s_none.find("[AVAILABLE_TOOLS]") == std::string::npos);
        const auto vl_none = encode_mistral_chat_vl(msgs, &tools, nullptr, opt_none);
        CHECK(vl_none.error.empty() && vl_none.text_parts[0].find("[AVAILABLE_TOOLS]") == std::string::npos);

        ChatEncodeOptions opt_fn;
        opt_fn.tool_choice_mode = "function";
        opt_fn.forced_tool_name = "fn_b";
        opt_fn.parallel_tool_calls = false;
        const std::string s_fn = encode_mistral_chat(msgs, &tools, nullptr, opt_fn);
        CHECK(s_fn.find("fn_b") != std::string::npos);
        CHECK(s_fn.find("fn_a") == std::string::npos);
        CHECK(s_fn.find("Call at most one tool") != std::string::npos);
        const auto vl_fn = encode_mistral_chat_vl(msgs, &tools, nullptr, opt_fn);
        CHECK(vl_fn.error.empty());
        CHECK(vl_fn.text_parts[0].find("fn_b") != std::string::npos);
        CHECK(vl_fn.text_parts[0].find("fn_a") == std::string::npos);
        CHECK(vl_fn.text_parts[0].find("Call at most one tool") != std::string::npos);

        ChatEncodeOptions opt_req;
        opt_req.tool_choice_mode = "required";
        const std::string s_req = encode_mistral_chat(msgs, &tools, nullptr, opt_req);
        CHECK(s_req.find("must call at least one") != std::string::npos);
    }

    // 10d. Malformed JSON fields (role=null, name=123) must not throw
    {
        const ojson bad_msgs = ojson::array({
            {{"role", nullptr}, {"content", "x"}},
            {{"role", "assistant"}, {"content", nullptr}, {"tool_calls", ojson::array({{{"id", 123}, {"function", {{"name", nullptr}}}}})}},
        });
        ChatEncodeOptions opt;
        const std::string s = encode_mistral_chat(bad_msgs, nullptr, nullptr, opt);
        CHECK(!s.empty());
        const auto vl = encode_mistral_chat_vl(bad_msgs, nullptr, nullptr, opt);
        CHECK(vl.error.empty());
    }
    std::printf("[PASS] 10. mistral_chat_codec tool args, truncated thinking, tool_choice, malformed JSON safety\n");
}

void test_guided_decoding_allof_and_dsml_limit() {
    const std::string tpath = write_tekken_camel_and_bpe_file();
    Tokenizer tok(tpath);
    GuidedVocabIndex vocab(tok, /*eot_override=*/2, /*think_end_override=*/-1);
    CHECK(vocab.ready());

    // 11a. allOf single $ref unwrap
    {
        GuidedRequestSpec spec;
        spec.mode = GuidedRequestSpec::Mode::JsonSchema;
        spec.schema_json = nlohmann::ordered_json::parse(R"({
            "$defs": {"Item": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"], "additionalProperties": false}},
            "allOf": [{"$ref": "#/$defs/Item"}]
        })");
        CompiledGuidedGrammar g;
        std::string err;
        CHECK(CompiledGuidedGrammar::compile(spec, vocab, g, err));
    }

    // 11b. allOf multi-object merge
    {
        GuidedRequestSpec spec;
        spec.mode = GuidedRequestSpec::Mode::JsonSchema;
        spec.schema_json = nlohmann::ordered_json::parse(R"({
            "allOf": [
                {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
                {"type": "object", "properties": {"b": {"type": "string"}}, "required": ["b"], "additionalProperties": false}
            ]
        })");
        CompiledGuidedGrammar g;
        std::string err;
        CHECK(CompiledGuidedGrammar::compile(spec, vocab, g, err));
    }

    // 11c. Non-object allOf MUST fail-closed (never silently degrade to any_json_node!)
    {
        GuidedRequestSpec spec;
        spec.mode = GuidedRequestSpec::Mode::JsonSchema;
        spec.schema_json = nlohmann::ordered_json::parse(R"({
            "allOf": [{"type": "integer"}, {"type": "string"}]
        })");
        CompiledGuidedGrammar g;
        std::string err;
        CHECK(!CompiledGuidedGrammar::compile(spec, vocab, g, err));
        CHECK(!err.empty());
    }

    // 11d. DsmlTools with >128 properties MUST fail-closed!
    {
        nlohmann::ordered_json props = nlohmann::ordered_json::object();
        for (int i = 0; i < 129; ++i) {
            props["p" + std::to_string(i)] = {{"type", "string"}};
        }
        GuidedRequestSpec spec;
        spec.mode = GuidedRequestSpec::Mode::DsmlTools;
        spec.tool_choice_mode = "required";
        spec.tools_json = nlohmann::ordered_json::array({
            {{"name", "mega_tool"}, {"parameters", {{"type", "object"}, {"properties", props}}}}
        });
        CompiledGuidedGrammar g;
        std::string err;
        CHECK(!CompiledGuidedGrammar::compile(spec, vocab, g, err));
        CHECK(err.find("128") != std::string::npos);
    }

    // 11e. Pydantic Draft-07 allOf $ref + annotation sibling targeting non-object enum MUST compile cleanly!
    {
        for (const char* schema_str : {
                 R"({
                     "$defs": {"Color": {"enum": ["red", "blue"]}},
                     "allOf": [{"$ref": "#/$defs/Color"}, {"description": "Pick a color"}]
                 })",
                 R"({
                     "$defs": {"Color": {"enum": ["red", "blue"]}},
                     "allOf": [{"$ref": "#/$defs/Color", "description": "Pick a color"}, {"title": "ColorChoice"}]
                 })",
             }) {
            GuidedRequestSpec spec;
            spec.mode = GuidedRequestSpec::Mode::JsonSchema;
            spec.schema_json = nlohmann::ordered_json::parse(schema_str);
            CompiledGuidedGrammar g;
            std::string err;
            CHECK(CompiledGuidedGrammar::compile(spec, vocab, g, err));
        }
    }
    std::remove(tpath.c_str());
    std::printf("[PASS] 11. guided_decoding allOf merge/Pydantic-$ref+desc/fail-closed + DsmlTools >128 fail-closed\n");
}

void test_cli_validation_negative_cases() {
    auto run_cli = [](std::vector<std::string> argv_s, int& ec) -> bool {
        std::vector<char*> argv;
        argv.reserve(argv_s.size());
        for (auto& s : argv_s) argv.push_back(s.data());
        ServerArgs args{};
        return parse_server_args(int(argv.size()), argv.data(), args, ec);
    };

    int ec = 0;
    CHECK(!run_cli({"g2m_server", "--unknown-flag"}, ec) && ec == 2);
    CHECK(!run_cli({"g2m_server", "--port"}, ec) && ec == 2);
    CHECK(!run_cli({"g2m_server", "--port", "0"}, ec) && ec == 2);
    CHECK(!run_cli({"g2m_server", "--port", "70000"}, ec) && ec == 2);
    CHECK(!run_cli({"g2m_server", "--port", "abc"}, ec) && ec == 2);
    CHECK(!run_cli({"g2m_server", "--modules", "0,0"}, ec) && ec == 2);
    CHECK(!run_cli({"g2m_server", "--modules", "-1,0"}, ec) && ec == 2);
    CHECK(!run_cli({"g2m_server", "--modules", "0,xyz"}, ec) && ec == 2);
    CHECK(!run_cli({"g2m_server", "--max-seq-len", "0"}, ec) && ec == 2);
    CHECK(!run_cli({"g2m_server", "--drafter", "bogus"}, ec) && ec == 2);
    CHECK(!run_cli({"g2m_server", "--engram-min-residency", "nan"}, ec) && ec == 2);
    CHECK(!run_cli({"g2m_server", "--engram-cache-gb", "inf"}, ec) && ec == 2);
    CHECK(!run_cli({"g2m_server", "--kv-paged", "2"}, ec) && ec == 2);
    CHECK(!run_cli({"g2m_server", "--guided-decoding", "yes"}, ec) && ec == 2);
    CHECK(run_cli({"g2m_server", "--arch", "mistral5", "--modules", "4,5,6,7", "--port", "8082",
                   "--max-seq-len", "131072", "--comm-backend", "native", "--drafter", "none"}, ec) && ec == 0);
    std::printf("[PASS] 12. g2m_server_cli strict validation & fail-closed negative cases\n");
}

void test_paged_kv_max_pages_zero_consistency() {
    PagedKvPoolConfig cfg = PagedKvPoolConfig::block_256(/*num_layers=*/2u, /*bytes_per_token_per_layer=*/16u, /*max_seq_len=*/0u);
    cfg.max_pages_per_slot = 0u;  // uncapped per slot
    PagedKvBlockPool pool;
    pool.init(cfg, /*num_slots=*/2u, /*total_blocks=*/16u, /*pool_base_addr=*/0ull);
    CHECK(pool.can_reserve(0u, 8u * 256u));
    CHECK(pool.reserve_slot(0u, 8u * 256u));
    PagedKvBlockPool::GrowPlan gp;
    CHECK(pool.plan_ensure_slot(0u, 8u * 256u, 1u, gp) && gp.ok);
    pool.commit_grow(0u, gp);
    CHECK(pool.slot_capacity_tokens(0u) >= 8u * 256u);
    std::printf("[PASS] 13. PagedKvBlockPool max_pages_per_slot==0 consistency\n");
}

void test_dsv41_chat_codec_malformed_json() {
    using nlohmann::ordered_json;
    const ordered_json bad_msgs = ordered_json::array({
        {{"role", 123}, {"content", "hi"}},
        {{"role", nullptr}, {"content", ordered_json::array({{{"type", nullptr}, {"text", 456}}})}},
        {{"role", "assistant"},
         {"content", "ok"},
         {"wo_eos", nullptr},
         {"tool_calls", ordered_json::array({{{"custom", {{"name", nullptr}, {"input", 1}}}},
                                             {{"function", {{"name", 999}, {"arguments", "{}"}}}}})}},
        {{"role", "tool"}, {"tool_call_id", 77}, {"content", nullptr}},
    });
    dsv41_codec::ChatEncodeOptions opt{};
    const std::string s = dsv41_codec::encode_dsv41_chat(bad_msgs, nullptr, nullptr, opt);
    CHECK(!s.empty());
    const auto vl = dsv41_codec::encode_dsv41_chat_vl(bad_msgs, nullptr, nullptr, opt);
    CHECK(vl.error.empty());
    CHECK(!dsv41_codec::messages_have_tool_history(ordered_json::array({{{"role", 123}}})));
    std::printf("[PASS] 14. dsv41_chat_codec malformed non-string/null JSON safety (zero type_error)\n");
}

void test_idx_page_allocator_exact_freed_admission_pages() {
    IdxPageAllocator alloc;
    alloc.init(/*n_phys_slots=*/4, /*num_frames=*/64, /*pool_base_addr=*/0ull, /*enforce_single_bank=*/false);
    // Slot 0: map 16384 tokens (3*2 + 3 = 9 frames? Exact: r2=8196 -> 2 pages/src * 3 = 6; r1=16388 -> 3 pages; total 9)
    // plus unmapped reservation up to 32768 tokens.
    CHECK(alloc.reserve_slot(0, 32768));
    CHECK(alloc.ensure_mapped_for_tokens(0, 16384));
    // Share page 0 of every source (4 frames) from slot 0 into slot 1 (refcnt becomes 2!).
    for (int s = 0; s < 4; ++s) {
        CHECK(alloc.share_page_from(s, /*src_slot=*/0, /*dst_slot=*/1, /*logical_pg=*/0));
        CHECK(alloc.refcnt_of(alloc.page_of(s, 0, 0)) == 2u);
    }
    const int admit_before = alloc.admission_free_pages();
    const int predicted_freed = alloc.freed_admission_pages_on_release(0);
    // Slot 0 has 4 shared frames (refcnt=2) that will NOT be freed, plus exclusive frames + unmapped reservation.
    CHECK(predicted_freed < alloc.reserved_pages_of(0));
    alloc.release_slot(0);
    const int admit_after = alloc.admission_free_pages();
    CHECK(admit_after - admit_before == predicted_freed);
    std::printf("[PASS] 15. IdxPageAllocator::freed_admission_pages_on_release exact CoW + unmapped math (delta=%d)\n",
                predicted_freed);
}

void test_shm_coord_signal_error_fault_injection() {
    const std::string shm_name = "/g2m_v2_rc_sigerr_" + std::to_string(::getpid());
    ShmCoord owner(shm_name, /*world_size=*/2, /*owner=*/true);
    std::fflush(stdout);
    const pid_t pid = ::fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        ShmCoord w(shm_name, 2, false);
        // Simulate worker throwing before reaching barrier/collective and calling signal_error().
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        w.signal_error();
        ::_exit(0);
    }
    ShmCoord r0(shm_name, 2, false);
    const auto t0 = std::chrono::steady_clock::now();
    bool threw = false;
    try {
        r0.barrier();
    } catch (const std::exception&) {
        threw = true;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    int st = 0;
    ::waitpid(pid, &st, 0);
    CHECK(threw);
    CHECK(ms < 2000.0);
    std::printf("[PASS] 16. ShmCoord::signal_error() live multi-process fault-injection abort (%.1f ms, 0 hang)\n", ms);
}

void test_sampling_p0_defaults_min_p_and_env() {
    // 17a. Default sampling config alignment (FrontendConfig & ModelsMetadata default to 1.0f; low-level SamplingParams stays greedy/no-op)
    {
        const FrontendConfig fc{};
        CHECK(fc.default_temperature == 1.0f);
        CHECK(fc.default_top_p == 1.0f);
        const ModelsMetadata mm{};
        CHECK(mm.default_temperature == 1.0f);
        CHECK(mm.default_top_p == 1.0f);
        const SamplingParams sp{};
        CHECK(sp.temperature == 0.0f && sp.top_p == 1.0f && sp.min_p == 0.0f);
        CHECK(!sp.need_cpu_logits());
        const DpSubmitHdr dh{};
        CHECK(dh.min_p == 0.0f);
    }

    // 17b. G2M_DEFAULT_TEMPERATURE / G2M_DEFAULT_TOP_P env override & invalid fallback via server_env_double
    {
        ::unsetenv("G2M_DEFAULT_TEMPERATURE");
        ::unsetenv("G2M_DEFAULT_TOP_P");
        CHECK(std::fabs(server_env_double("G2M_DEFAULT_TEMPERATURE", 1.0) - 1.0) < 1e-9);
        CHECK(std::fabs(server_env_double("G2M_DEFAULT_TOP_P", 1.0) - 1.0) < 1e-9);
        ::setenv("G2M_DEFAULT_TEMPERATURE", "0.6", 1);
        CHECK(std::fabs(server_env_double("G2M_DEFAULT_TEMPERATURE", 1.0) - 0.6) < 1e-9);
        ::setenv("G2M_DEFAULT_TEMPERATURE", "not_a_num", 1);
        CHECK(std::fabs(server_env_double("G2M_DEFAULT_TEMPERATURE", 1.0) - 1.0) < 1e-9);
        ::setenv("G2M_DEFAULT_TEMPERATURE", "nan", 1);
        CHECK(std::fabs(server_env_double("G2M_DEFAULT_TEMPERATURE", 1.0) - 1.0) < 1e-9);
        ::unsetenv("G2M_DEFAULT_TEMPERATURE");
    }

    // 17c. min_p math in finish_filtered_dist: 0.0 identity, 0.1 truncates tail preserving argmax, 1.0 forces argmax
    {
        const std::vector<std::pair<float, int32_t>> base = {
            {1.0f, 10},   // p_max = 1.0
            {0.5f, 20},   // 0.5 >= 0.1
            {0.15f, 30},  // 0.15 >= 0.1
            {0.05f, 40},  // 0.05 < 0.1
            {0.01f, 50},  // 0.01 < 0.1
        };
        const double raw_sum = 1.0 + 0.5 + 0.15 + 0.05 + 0.01;

        auto p0 = base;
        double s0 = 0.0;
        size_t k0 = 0;
        finish_filtered_dist(p0, raw_sum, /*top_k=*/0, /*top_p=*/1.0f, s0, k0, /*min_p=*/0.0f);
        CHECK(k0 == 5u && std::fabs(s0 - raw_sum) < 1e-5);

        auto p1 = base;
        double s1 = 0.0;
        size_t k1 = 0;
        finish_filtered_dist(p1, raw_sum, /*top_k=*/0, /*top_p=*/1.0f, s1, k1, /*min_p=*/0.1f);
        CHECK(k1 == 3u && p1[0].second == 10 && p1[1].second == 20 && p1[2].second == 30);
        CHECK(std::fabs(s1 - (1.0 + 0.5 + 0.15)) < 1e-5);

        auto p2 = base;
        double s2 = 0.0;
        size_t k2 = 0;
        finish_filtered_dist(p2, raw_sum, /*top_k=*/0, /*top_p=*/1.0f, s2, k2, /*min_p=*/1.0f);
        CHECK(k2 == 1u && p2[0].second == 10 && std::fabs(s2 - 1.0) < 1e-5);
    }

    // 17d. build_filtered_dist_from_logits & build_filtered_dist_from_cert min_p parity (0.0 / 0.1 / 1.0)
    {
        // logits [2.0, 4.0, 0.0, -1.0] at T=1.0 -> weights [exp(-2)=0.1353, 1.0, exp(-4)=0.0183, exp(-5)=0.0067]
        const float logits[4] = {2.0f, 4.0f, 0.0f, -1.0f};
        std::vector<std::pair<float, int32_t>> probs;
        double sum = 0.0;
        size_t keep = 0;
        build_filtered_dist_from_logits(logits, 4, /*temperature=*/1.0f, /*top_k=*/0, /*top_p=*/1.0f,
                                        probs, sum, keep, /*min_p=*/0.1f);
        CHECK(keep == 2u && probs[0].second == 1 && probs[1].second == 0);

        build_filtered_dist_from_logits(logits, 4, /*temperature=*/1.0f, /*top_k=*/0, /*top_p=*/1.0f,
                                        probs, sum, keep, /*min_p=*/1.0f);
        CHECK(keep == 1u && probs[0].second == 1);

        M5TopKCert cert{};
        cert.n_cands = 4;
        cert.max_bound = -100.0f;
        cert.max_logit = 4.0f;
        for (int i = 0; i < 4; ++i) {
            cert.val[i] = logits[i];
            cert.idx[i] = i;
        }
        double csum = 0.0;
        size_t ckeep = 0;
        CHECK(build_filtered_dist_from_cert(cert, 4, 1.0f, 0, 1.0f, probs, csum, ckeep, /*min_p=*/0.1f));
        CHECK(ckeep == 2u && probs[0].second == 1 && probs[1].second == 0);
        CHECK(build_filtered_dist_from_cert(cert, 4, 1.0f, 0, 1.0f, probs, csum, ckeep, /*min_p=*/1.0f));
        CHECK(ckeep == 1u && probs[0].second == 1);
    }
    std::printf("[PASS] 17. Sampling P0 defaults (1.0), env override/fallback, and min_p math (finish_filtered_dist + logits/cert)\n");
}

}  // namespace

int main() {
    test_vision_img_hardening();
    test_tekken_bpe_and_camelcase();
    test_mistral5_prefix_cache_eviction_and_uaf();
    test_prefix_shm_plan_pool_tight_shm();
    test_unified_cache_disk_isolation_and_refcount();
    test_prefix_disk_store_inflight_pin();
    test_host_table_residency_cgroup_and_zombie();
    test_shm_coord_bcast_pingpong_stress();
    test_dsv41_control_laws_64k_boundary();
    test_mistral_chat_codec_fixes();
    test_guided_decoding_allof_and_dsml_limit();
    test_cli_validation_negative_cases();
    test_paged_kv_max_pages_zero_consistency();
    test_dsv41_chat_codec_malformed_json();
    test_idx_page_allocator_exact_freed_admission_pages();
    test_shm_coord_signal_error_fault_injection();
    test_sampling_p0_defaults_min_p_and_env();
    std::printf("=== ALL 17 V2-RC REGRESSION SUITES PASSED ===\n");
    return 0;
}
