// SPDX-License-Identifier: Apache-2.0
// Pure-CPU L0 unit tests for Layer-2 PrefixDevVaSlabPool, UnifiedRadixPrefixCache, and PrefixShmPool DevVA mode.
#include "g2m/prefix_radix_cache.hpp"
#include "g2m/unified_prefix_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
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

std::vector<int32_t> make_tokens(size_t n, int32_t seed) {
    std::vector<int32_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = int32_t((i * 173u + uint32_t(seed) * 29u) % 60000u + 1u);
    return out;
}

std::vector<uint8_t> make_pattern(size_t n, uint8_t tag) {
    std::vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = uint8_t((i * 41u + tag * 17u) & 0xFFu);
    return out;
}

void flip_byte(const std::string& path, size_t off) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    CHECK(f.is_open());
    f.seekg(std::streamoff(off));
    char c = 0;
    f.read(&c, 1);
    c ^= 0x5A;
    f.seekp(std::streamoff(off));
    f.write(&c, 1);
    f.close();
}

void test_devva_slab_pool() {
    int maps = 0, unmaps = 0;
    uint64_t next_va = 0x400000000ull;
    {
        PrefixDevVaSlabPool pool;
        PrefixDevVaSlabPool::Config cfg;
        cfg.block_bytes = 65536ull;
        cfg.ram_budget_bytes = 16ull << 20;
        cfg.max_slots_per_slab = 8u;
        cfg.map_host_pcie = [&](void* p, size_t n) -> uint64_t {
            CHECK((uintptr_t(p) & 4095u) == 0u);
            CHECK((n & ((2ull << 20) - 1ull)) == 0ull);
            ++maps;
            const uint64_t va = next_va;
            next_va += uint64_t(n);
            return va;
        };
        cfg.unmap_host_pcie = [&](uint64_t) { ++unmaps; };
        pool.init(cfg);
        CHECK(pool.initialized());

        auto s0 = pool.acquire_slot();
        auto s1 = pool.acquire_slot();
        CHECK(s0.dev_va != 0ull && s1.dev_va != 0ull && s0.dev_va != s1.dev_va);
        CHECK(maps == 1 && pool.mapped_slab_count() == 1u);
        pool.release_slot(s0);
        auto s2 = pool.acquire_slot();
        CHECK(s2.host_ptr == s0.host_ptr && s2.dev_va == s0.dev_va);
        CHECK(maps == 1);

        auto fx = pool.acquire_fixed_slab(16ull << 20);
        CHECK(fx.host_ptr != nullptr && fx.dev_va != 0ull);
        CHECK(maps == 2 && pool.slab_count() == 2u);
    }
    CHECK(maps == 2 && unmaps == 2);
    std::cout << "[PASS] 1. PrefixDevVaSlabPool 2 MiB alignment, slot reuse, balanced map/unmap\n";
}

void test_unified_cache_two_geometries() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "test_unified_prefix_cache_l0";
    std::error_code ec;
    fs::remove_all(tmp, ec);

    const uint64_t block_sizes[2] = {16384ull, 65536ull};
    for (int g = 0; g < 2; ++g) {
        PrefixBlockLayout lay;
        lay.block_tokens = 256u;
        lay.block_bytes = block_sizes[g];
        lay.layout_hash = 0xABC000ull + uint64_t(g);
        lay.tp_rank = 0u;
        lay.tp_world = 4u;

        UnifiedPrefixCacheConfig cfg;
        cfg.ram_budget_bytes = 256ull * 1024ull;  // tight budget to test LRU eviction
        cfg.disk_dir = (tmp / ("geom_" + std::to_string(g))).string();
        cfg.disk_max_bytes = 16ull << 20;
        cfg.model_fp = compute_unified_model_fingerprint("m.g2w", lay.layout_hash, 0u, 4u, "s1", true);
        cfg.block_fp = compute_unified_model_fingerprint("m.g2w", lay.layout_hash, 0u, 4u, "s1", false);

        auto toks = make_tokens(560u, 10 + g);
        auto keys = compute_unified_prefix_keys(toks.data(), 520u, lay.block_tokens);
        auto b0 = make_pattern(size_t(lay.block_bytes), 1);
        auto b1 = make_pattern(size_t(lay.block_bytes), 2);
        auto payload = make_pattern(512u, 3);
        {
            UnifiedRadixPrefixCache c(lay, cfg);
            c.insert_checkpoint(keys, {0u, 1u}, {b0, b1}, std::vector<uint8_t>(payload));
            CHECK(c.stats().disk_writes == 1u);
            UnifiedPrefixMatch m;
            CHECK(c.match_longest(toks.data(), 559u, nullptr, m) && m.prefix_len == 520u);

            // VL salt anti-collision
            VlPrefixSpan vs;
            vs.start_pos = 16;
            vs.n_tokens = 256;
            vs.sha256.fill(0x55u);
            std::vector<VlPrefixSpan> vls = {vs};
            CHECK(!c.match_longest(toks.data(), 559u, &vls, m));
        }

        // Cold NVMe L2 reload + bit-exact verify
        {
            UnifiedRadixPrefixCache r(lay, cfg);
            UnifiedRestoreBundle rb;
            CHECK(r.prepare_restore(keys, rb));
            CHECK(r.stats().disk_hits == 1u);
            CHECK(std::memcmp(rb.block_ptrs[0], b0.data(), b0.size()) == 0);
            CHECK(std::memcmp(rb.block_ptrs[1], b1.data(), b1.size()) == 0);
            CHECK(rb.boundary_payload && *rb.boundary_payload == payload);
        }

        // Fingerprint mismatch rejected
        {
            auto bad = cfg;
            bad.model_fp = compute_unified_model_fingerprint("m.g2w", lay.layout_hash, 0u, 4u, "s2", true);
            UnifiedRadixPrefixCache r(lay, bad);
            UnifiedPrefixMatch m;
            CHECK(!r.match_longest(toks.data(), 559u, nullptr, m));
        }

        // Bit-flip corruption rejected
        {
            const std::string cpath = cfg.disk_dir + "/c_" + keys.full_key.hex() + "_r0.g2c";
            flip_byte(cpath, 120u);
            UnifiedRadixPrefixCache r(lay, cfg);
            UnifiedRestoreBundle rb;
            CHECK(!r.prepare_restore(keys, rb));
            CHECK(r.stats().disk_corrupt_rejects >= 1u);
        }
    }

    // LRU eviction + refcount check
    {
        PrefixBlockLayout lay;
        lay.block_tokens = 256u;
        lay.block_bytes = 32768ull;
        lay.layout_hash = 0x777ull;
        UnifiedPrefixCacheConfig cfg;
        cfg.ram_budget_bytes = 40000ull;  // fits 1 block + tiny payload, forces eviction of older ckpt
        UnifiedRadixPrefixCache c(lay, cfg);
        auto t1 = make_tokens(300u, 1);
        auto t2 = make_tokens(300u, 2);
        auto k1 = compute_unified_prefix_keys(t1.data(), 260u, 256u);
        auto k2 = compute_unified_prefix_keys(t2.data(), 260u, 256u);
        c.insert_checkpoint(k1, {0u}, {make_pattern(32768u, 1)}, make_pattern(64u, 2));
        c.insert_checkpoint(k2, {0u}, {make_pattern(32768u, 3)}, make_pattern(64u, 4));
        CHECK(c.stats().used_bytes <= cfg.ram_budget_bytes);
        CHECK(c.stats().num_ckpts == 1u && c.stats().num_blocks == 1u);
    }

    fs::remove_all(tmp, ec);
    std::cout << "[PASS] 2. UnifiedRadixPrefixCache dual-geometry, VL salt, NVMe L2, LRU eviction\n";
}

void test_prefix_shm_pool_devva_isolation() {
    PrefixKvLayout lay{};
    lay.block_bytes = 65536ull;
    lay.max_ckpt_bytes = 65536ull;

    // Non-shared DevVA slab mode
    int maps = 0, unmaps = 0;
    uint64_t next_va = 0x800000000ull;
    {
        uint64_t eff = 0;
        auto cfg = PrefixShmPool::plan_pool(lay, 16ull << 20, /*shm_share=*/false, "g2m_pfx_test_local", eff);
        cfg.map_host_pcie = [&](void*, size_t n) -> uint64_t {
            ++maps;
            const uint64_t va = next_va;
            next_va += uint64_t(n);
            return va;
        };
        cfg.unmap_host_pcie = [&](uint64_t) { ++unmaps; };
        PrefixShmPool pool;
        pool.create_owner(cfg);
        uint8_t* p0 = pool.block_ptr(0u);
        CHECK(p0 != nullptr);
        const uint64_t va0 = pool.block_dev_va(0u);
        CHECK(va0 != 0ull);
        p0[0] = 0x3C;
        CHECK(pool.block_ptr_const(0u)[0] == 0x3C);
        pool.release_block_slot(0u);
        CHECK(pool.block_dev_va(0u) == 0ull);
        pool.detach();
    }
    CHECK(maps == 1 && unmaps == 1);

    // Shared /dev/shm mode: MUST NEVER PCIe-map (block_dev_va == 0)
    int shm_maps = 0;
    {
        uint64_t eff = 0;
        auto cfg = PrefixShmPool::plan_pool(lay, 16ull << 20, /*shm_share=*/true, "/g2m_pfx_test_unpinned", eff);
        cfg.map_host_pcie = [&](void*, size_t) -> uint64_t {
            ++shm_maps;
            return 0xDEADBEEFull;
        };
        PrefixShmPool pool;
        pool.create_owner(cfg);
        uint8_t* p0 = pool.block_ptr(0u);
        CHECK(p0 != nullptr);
        CHECK(pool.block_dev_va(0u) == 0ull);
        CHECK(shm_maps == 0);
        pool.detach();
    }
    std::cout << "[PASS] 3. PrefixShmPool DevVA non-shared slab vs unpinned /dev/shm isolation\n";
}

}  // namespace

int main() {
    test_devva_slab_pool();
    test_unified_cache_two_geometries();
    test_prefix_shm_pool_devva_isolation();
    std::cout << "[PASS] test_prefix_cache all tests passed\n";
    return 0;
}
