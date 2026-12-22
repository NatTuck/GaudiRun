// SPDX-License-Identifier: Apache-2.0
// L0 offline unit test for Mistral5PrefixCache (7 invariants, ZERO Synapse dependency).
#include "g2m/mistral5_prefix_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

using namespace g2m;

#define CHECK(expr)                                                                        \
    do {                                                                                   \
        if (!(expr)) {                                                                     \
            std::fprintf(stderr, "[FAIL] %s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #expr); \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

namespace {

M5PrefixLayout make_tiny_layout(uint32_t tp_rank = 0u, uint32_t has_mtp = 1u) {
    M5PrefixLayout l;
    l.n_mqa = 2u;
    l.has_mtp = has_mtp;
    l.n_gdp = 2u;
    l.head_dim = 8u;
    l.index_head_dim = 4u;
    l.hidden = 16u;
    l.gdp_conv_layer_bytes = 64u;
    l.gdp_ssm_layer_bytes = 128u;
    l.tp_rank = tp_rank;
    l.tp_world = 4u;
    return l;
}

std::vector<int32_t> make_tokens(size_t n, int32_t seed) {
    std::vector<int32_t> v(n);
    for (size_t i = 0u; i < n; ++i) v[i] = int32_t((i * 131u + uint32_t(seed) * 17u) % 50000u + 100u);
    return v;
}

std::vector<uint8_t> fill_pattern(size_t bytes, uint8_t tag) {
    std::vector<uint8_t> out(bytes);
    for (size_t i = 0u; i < bytes; ++i) out[i] = uint8_t((i * 37u + tag * 13u) & 0xFFu);
    return out;
}

M5BoundarySnapshot make_snap(const M5PrefixLayout& l, uint32_t plen, uint8_t tag) {
    M5BoundarySnapshot s;
    s.prefix_len = plen;
    s.tail_kv = fill_pattern(size_t(l.tail_kv_bytes(plen)), uint8_t(tag + 1));
    s.gdp_conv = fill_pattern(size_t(l.gdp_conv_bytes()), uint8_t(tag + 2));
    s.gdp_ssm = fill_pattern(size_t(l.gdp_ssm_bytes()), uint8_t(tag + 3));
    if (l.has_mtp) {
        s.last_h.resize(l.hidden);
        for (uint32_t i = 0u; i < l.hidden; ++i) s.last_h[i] = uint16_t(0x3C00u + (i + tag) * 7u);
    }
    return s;
}

void flip_one_byte(const std::string& path, size_t offset) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    CHECK(f.is_open());
    f.seekg(std::streamoff(offset));
    char c = 0;
    f.read(&c, 1);
    c ^= 0x55;
    f.seekp(std::streamoff(offset));
    f.write(&c, 1);
    f.close();
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "test_m5_prefix_cache_l0";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);

    // 3. Verify MTP row-count math on real Mistral 5 layout (block 0 = 255, block >= 1 = 256).
    {
        M5PrefixLayout real;
        real.n_mqa = 8u;
        real.has_mtp = 1u;
        real.head_dim = 256u;
        real.index_head_dim = 128u;
        CHECK(real.row_bytes_per_mqa() == 1280ull);
        CHECK(real.layer_block_bytes() == 256ull * 1280ull);
        CHECK(real.block_bytes() == 9ull * 256ull * 1280ull);
        CHECK(real.tail_mtp_rows(0u) == 0u);
        CHECK(real.tail_mtp_rows(1u) == 0u);
        CHECK(real.tail_mtp_rows(255u) == 254u);
        CHECK(real.tail_mtp_rows(256u) == 0u);
        CHECK(real.tail_mtp_rows(257u) == 1u);
        CHECK(real.tail_mtp_rows(511u) == 255u);
        std::cout << "[PASS] 3. MTP block/tail row count math\n";
    }

    // 1. Exact & partial prefix match + incremental missing block reuse.
    const M5PrefixLayout lay = make_tiny_layout();
    {
        M5PrefixCacheConfig cfg;
        cfg.ram_budget_bytes = 64ull << 20;
        Mistral5PrefixCache pc(lay, cfg);

        auto toks = make_tokens(600u, 7);
        auto k317 = compute_m5_prefix_keys(toks.data(), 317u);
        auto miss317 = pc.missing_block_indices(k317);
        CHECK(miss317.size() == 1u && miss317[0] == 0u);
        std::vector<std::vector<uint8_t>> b317 = {fill_pattern(size_t(lay.block_bytes()), 1)};
        pc.insert_checkpoint(k317, miss317, std::move(b317), make_snap(lay, 317u, 11));

        M5PrefixMatch m;
        CHECK(pc.match_longest(toks.data(), 599u, nullptr, m));
        CHECK(m.prefix_len == 317u && m.block_keys.size() == 1u);

        auto k549 = compute_m5_prefix_keys(toks.data(), 549u);
        auto miss549 = pc.missing_block_indices(k549);
        CHECK(miss549.size() == 1u && miss549[0] == 1u);  // block 0 reused!
        std::vector<std::vector<uint8_t>> b549 = {fill_pattern(size_t(lay.block_bytes()), 2)};
        pc.insert_checkpoint(k549, miss549, std::move(b549), make_snap(lay, 549u, 22));

        CHECK(pc.match_longest(toks.data(), 599u, nullptr, m));
        CHECK(m.prefix_len == 549u && m.block_keys.size() == 2u);
        CHECK(pc.match_longest(toks.data(), 400u, nullptr, m));
        CHECK(m.prefix_len == 317u);
        std::cout << "[PASS] 1. Text exact/partial match & zero re-export of shared blocks\n";
    }

    // 2. Multimodal VL SHA-256 salt isolation (identical token IDs, different image hash).
    {
        M5PrefixCacheConfig cfg;
        cfg.ram_budget_bytes = 64ull << 20;
        Mistral5PrefixCache pc(lay, cfg);

        std::vector<int32_t> vl_toks(320u, 10);
        vl_toks[0] = 1;
        for (size_t i = 280u; i < 320u; ++i) vl_toks[i] = int32_t(500 + i);

        VlPrefixSpan img_a;
        img_a.start_pos = 10;
        img_a.n_tokens = 256;
        img_a.sha256.fill(0xAAu);

        VlPrefixSpan img_b = img_a;
        img_b.sha256.fill(0xBBu);

        std::vector<VlPrefixSpan> va = {img_a}, vb = {img_b};
        auto ka = compute_m5_prefix_keys(vl_toks.data(), 319u, &va);
        auto kb = compute_m5_prefix_keys(vl_toks.data(), 319u, &vb);
        CHECK(ka.block_keys[0] != kb.block_keys[0]);
        CHECK(ka.full_key != kb.full_key);

        auto miss_a = pc.missing_block_indices(ka);
        pc.insert_checkpoint(ka, miss_a, {fill_pattern(size_t(lay.block_bytes()), 3)}, make_snap(lay, 319u, 33));

        M5PrefixMatch m;
        CHECK(pc.match_longest(vl_toks.data(), 319u, &va, m) && m.prefix_len == 319u);
        CHECK(!pc.match_longest(vl_toks.data(), 319u, &vb, m));
        CHECK(!pc.match_longest(vl_toks.data(), 319u, nullptr, m));
        std::cout << "[PASS] 2. Multimodal VL SHA-256 salt isolation\n";
    }

    // 4. Exact byte-budget LRU eviction.
    {
        auto toks1 = make_tokens(300u, 1);
        auto toks2 = make_tokens(300u, 2);
        auto k1 = compute_m5_prefix_keys(toks1.data(), 290u);
        auto k2 = compute_m5_prefix_keys(toks2.data(), 290u);
        auto s1 = make_snap(lay, 290u, 1);
        const uint64_t one_entry = lay.block_bytes() + s1.byte_size();

        M5PrefixCacheConfig cfg;
        cfg.ram_budget_bytes = one_entry + 1024u;
        Mistral5PrefixCache pc(lay, cfg);

        pc.insert_checkpoint(k1, {0u}, {fill_pattern(size_t(lay.block_bytes()), 10)}, std::move(s1));
        pc.insert_checkpoint(k2, {0u}, {fill_pattern(size_t(lay.block_bytes()), 20)}, make_snap(lay, 290u, 2));

        const auto st = pc.stats();
        CHECK(st.used_bytes <= cfg.ram_budget_bytes);
        CHECK(st.num_ckpts == 1u && st.num_blocks == 1u);
        M5PrefixMatch m;
        CHECK(!pc.match_longest(toks1.data(), 299u, nullptr, m));
        CHECK(pc.match_longest(toks2.data(), 299u, nullptr, m) && m.prefix_len == 290u);
        std::cout << "[PASS] 4. Exact byte-budget LRU eviction\n";
    }

    // 5, 6, 7. NVMe L2 persistence, reload, fingerprint/salt/rank/mtp reject, and bit-flip reject.
    {
        auto toks = make_tokens(560u, 99);
        auto k520 = compute_m5_prefix_keys(toks.data(), 520u);
        auto blk0_ref = fill_pattern(size_t(lay.block_bytes()), 41);
        auto blk1_ref = fill_pattern(size_t(lay.block_bytes()), 42);
        auto snap_ref = make_snap(lay, 520u, 43);

        M5PrefixCacheConfig wcfg;
        wcfg.ram_budget_bytes = 64ull << 20;
        wcfg.disk_dir = tmp_dir.string();
        wcfg.model_fp = compute_m5_model_fingerprint("fake_model.g2w", lay, "salt_v1", true);
        wcfg.block_fp = compute_m5_model_fingerprint("fake_model.g2w", lay, "salt_v1", false);
        wcfg.write_shared_blocks_to_disk = true;
        {
            Mistral5PrefixCache writer(lay, wcfg);
            auto s_copy = snap_ref;
            writer.insert_checkpoint(k520, {0u, 1u}, {blk0_ref, blk1_ref}, std::move(s_copy));
            CHECK(writer.stats().disk_writes == 1u);
        }

        // 5. Cold-RAM reload with matching fingerprint.
        {
            Mistral5PrefixCache reader(lay, wcfg);
            M5PrefixMatch m;
            CHECK(reader.match_longest(toks.data(), 559u, nullptr, m));
            CHECK(m.prefix_len == 520u);
            M5RestoreBundle rb;
            CHECK(reader.prepare_restore(k520, rb));
            CHECK(reader.stats().disk_hits == 1u);
            CHECK(rb.block_ptrs.size() == 2u);
            CHECK(std::memcmp(rb.block_ptrs[0], blk0_ref.data(), blk0_ref.size()) == 0);
            CHECK(std::memcmp(rb.block_ptrs[1], blk1_ref.data(), blk1_ref.size()) == 0);
            CHECK(rb.snap && rb.snap->tail_kv == snap_ref.tail_kv);
            CHECK(rb.snap->gdp_conv == snap_ref.gdp_conv);
            CHECK(rb.snap->gdp_ssm == snap_ref.gdp_ssm);
            CHECK(rb.snap->last_h == snap_ref.last_h);
            std::cout << "[PASS] 5. NVMe L2 persistence & bit-exact reload\n";
        }

        // 6. Fail-closed reject on salt, tp_rank, and has_mtp mismatches.
        {
            auto bad_salt = wcfg;
            bad_salt.model_fp = compute_m5_model_fingerprint("fake_model.g2w", lay, "salt_v2", true);
            bad_salt.block_fp = compute_m5_model_fingerprint("fake_model.g2w", lay, "salt_v2", false);
            Mistral5PrefixCache r_salt(lay, bad_salt);
            M5PrefixMatch m;
            CHECK(!r_salt.match_longest(toks.data(), 559u, nullptr, m));

            auto lay_r1 = make_tiny_layout(1u, 1u);
            auto bad_rank = wcfg;
            bad_rank.model_fp = compute_m5_model_fingerprint("fake_model.g2w", lay_r1, "salt_v1", true);
            Mistral5PrefixCache r_rank(lay_r1, bad_rank);
            CHECK(!r_rank.match_longest(toks.data(), 559u, nullptr, m));

            auto lay_nomtp = make_tiny_layout(0u, 0u);
            auto bad_mtp = wcfg;
            bad_mtp.model_fp = compute_m5_model_fingerprint("fake_model.g2w", lay_nomtp, "salt_v1", true);
            bad_mtp.block_fp = compute_m5_model_fingerprint("fake_model.g2w", lay_nomtp, "salt_v1", false);
            Mistral5PrefixCache r_mtp(lay_nomtp, bad_mtp);
            CHECK(!r_mtp.match_longest(toks.data(), 559u, nullptr, m));
            std::cout << "[PASS] 6. Fail-closed salt / tp_rank / has_mtp mismatch rejection\n";
        }

        // 7a. Bit-flip corruption in .m5b block file.
        {
            const std::string blk_file = tmp_dir.string() + "/b_" + k520.block_keys[1].hex() + ".m5b";
            flip_one_byte(blk_file, 80u);
            Mistral5PrefixCache reader(lay, wcfg);
            M5RestoreBundle rb;
            CHECK(!reader.prepare_restore(k520, rb));
            CHECK(reader.stats().disk_corrupt_rejects >= 1u);
        }

        // 7b. Bit-flip corruption in .m5c checkpoint file.
        {
            const std::string ckpt_file = tmp_dir.string() + "/c_" + k520.full_key.hex() + "_r0.m5c";
            flip_one_byte(ckpt_file, 140u);
            Mistral5PrefixCache reader(lay, wcfg);
            M5RestoreBundle rb;
            CHECK(!reader.prepare_restore(k520, rb));
            CHECK(reader.stats().disk_corrupt_rejects >= 1u);
            std::cout << "[PASS] 7. Fail-closed CRC32 bit-flip corruption rejection (.m5b & .m5c)\n";
        }
    }

    // 8. Zero-copy PCIe slab DevVA staging + balanced map/unmap lifecycle.
    {
        int map_calls = 0;
        int unmap_calls = 0;
        uint64_t next_va = 0x100000000ull;
        M5PrefixCacheConfig zcfg;
        zcfg.ram_budget_bytes = 64ull << 20;
        zcfg.map_host_pcie = [&](void*, size_t bytes) -> uint64_t {
            ++map_calls;
            const uint64_t va = next_va;
            next_va += uint64_t(bytes);
            return va;
        };
        zcfg.unmap_host_pcie = [&](uint64_t va) {
            CHECK(va >= 0x100000000ull);
            ++unmap_calls;
        };
        {
            Mistral5PrefixCache zpc(lay, zcfg);
            auto toks = make_tokens(560u, 77);
            auto k520 = compute_m5_prefix_keys(toks.data(), 520u);
            std::vector<uint32_t> miss;
            auto bufs = zpc.acquire_missing_blocks(k520, miss);
            CHECK(miss.size() == 2u && bufs.size() == 2u);
            CHECK(bufs[0].dev_va != 0ull && bufs[1].dev_va != 0ull && bufs[0].dev_va != bufs[1].dev_va);
            auto ref0 = fill_pattern(size_t(lay.block_bytes()), 81);
            auto ref1 = fill_pattern(size_t(lay.block_bytes()), 82);
            std::memcpy(bufs[0].host_ptr, ref0.data(), ref0.size());
            std::memcpy(bufs[1].host_ptr, ref1.data(), ref1.size());
            zpc.commit_checkpoint(k520, miss, std::move(bufs), make_snap(lay, 520u, 83));

            M5RestoreBundle rb;
            CHECK(zpc.prepare_restore(k520, rb));
            CHECK(rb.block_dev_vas.size() == 2u);
            CHECK(rb.block_dev_vas[0] != 0ull && rb.block_dev_vas[1] != 0ull);
            CHECK(std::memcmp(rb.block_ptrs[0], ref0.data(), ref0.size()) == 0);
            CHECK(std::memcmp(rb.block_ptrs[1], ref1.data(), ref1.size()) == 0);

            // Verify uncommitted release returns slots cleanly (no leak/extra map).
            auto toks2 = make_tokens(560u, 88);
            auto k2 = compute_m5_prefix_keys(toks2.data(), 520u);
            std::vector<uint32_t> miss2;
            auto bufs2 = zpc.acquire_missing_blocks(k2, miss2);
            CHECK(bufs2.size() == 2u);
            zpc.release_uncommitted_blocks(bufs2);
            CHECK(map_calls == 1);
        }
        CHECK(map_calls >= 1 && map_calls == unmap_calls);
        std::cout << "[PASS] 8. Zero-copy PCIe slab DevVA staging & balanced map/unmap\n";
    }

    fs::remove_all(tmp_dir, ec);
    std::cout << "[PASS] test_mistral5_prefix_cache: all 8 invariants passed.\n";
    return 0;
}
