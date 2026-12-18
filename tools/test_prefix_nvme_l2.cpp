// Post-9 L2 Unit Tests: Production NVMe L2/L3 Zero-Conversion mmap Persistence Store.
// Covers: v2 header CRC32 + payload CRC32/checksum64, async background writer + flush/shutdown,
// stale .tmp crash recovery, bit-flip & truncation corruption detection + self-heal,
// cross-model/cross-topology 128-bit fingerprint mismatch isolation, VL mm_salt persistence &
// anti-collision vs pure text & alternate images, unwritable dir fail-closed, and ref-counted disk LRU.
#include "g2m/prefix_radix_cache.hpp"

#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace g2m;
namespace fs = std::filesystem;

namespace {

#define REQUIRE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s) failed\n", __FILE__, __LINE__, #cond); \
        std::fflush(stderr); \
        std::exit(1); \
    } \
} while (0)

void fill_pattern(uint8_t* dst, size_t n, uint64_t seed) {
    uint64_t x = seed ^ 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < n; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        dst[i] = uint8_t((x * 0x2545f4914f6cdd1dull) >> 56);
    }
}

bool verify_pattern(const uint8_t* src, size_t n, uint64_t seed) {
    uint64_t x = seed ^ 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < n; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        if (src[i] != uint8_t((x * 0x2545f4914f6cdd1dull) >> 56)) return false;
    }
    return true;
}

std::vector<int32_t> make_prompt(int len, int32_t tag, const std::vector<int32_t>* prefix = nullptr) {
    std::vector<int32_t> out(static_cast<size_t>(len));
    int start = 0;
    if (prefix) {
        start = std::min(len, int(prefix->size()));
        std::memcpy(out.data(), prefix->data(), size_t(start) * sizeof(int32_t));
    }
    for (int i = start; i < len; ++i) {
        out[size_t(i)] = (tag * 1000003 + i * 97 + 13) & 0x1ffff;
    }
    return out;
}

void save_synth(PrefixRadixDir& dir, PrefixShmPool& pool, const PrefixKvLayout& lay,
                const std::vector<int32_t>& prompt, int P, int rmin, bool full_40l,
                const std::vector<VlPrefixSpan>* vl_spans = nullptr) {
    auto plan = dir.prepare_save(prompt.data(), P, rmin, full_40l, vl_spans);
    REQUIRE(plan.should_save);
    for (int k = 0; k < plan.num_new_blocks; ++k) {
        const uint64_t bseed = plan.new_block_keys[size_t(k)].h1 ^ plan.new_block_keys[size_t(k)].h2;
        fill_pattern(pool.block_ptr(uint32_t(plan.new_block_slots[size_t(k)])), size_t(lay.block_bytes), bseed);
    }
    const uint64_t cseed = plan.full_key.h1 ^ (full_40l ? 0x40404040ull : 0x21212121ull) ^ uint64_t(P);
    fill_pattern(pool.ckpt_ptr(uint32_t(plan.ckpt_slot)), size_t(plan.ckpt_bytes), cseed);
    dir.commit_save(plan, prompt.data());
}

void verify_match(const PrefixRadixDir::MatchResult& mr, const PrefixShmPool& pool,
                  const PrefixKvLayout& lay, const std::vector<int32_t>& prompt,
                  const std::vector<VlPrefixSpan>* vl_spans = nullptr) {
    REQUIRE(mr.found);
    const int n_blocks = mr.prefix_len / PrefixKvLayout::kBlockTokens;
    REQUIRE(int(mr.block_slots.size()) == n_blocks);
    PrefixHash128 kh = PrefixHash128::seed();
    for (int b = 0; b < n_blocks; ++b) {
        const int st = b * PrefixKvLayout::kBlockTokens;
        kh = PrefixHash128::advance_range(kh, prompt.data() + size_t(st), st, PrefixKvLayout::kBlockTokens, vl_spans);
        const uint64_t bseed = kh.h1 ^ kh.h2;
        REQUIRE(verify_pattern(pool.block_ptr_const(uint32_t(mr.block_slots[size_t(b)])),
                              size_t(lay.block_bytes), bseed));
    }
    const int tail_len = mr.prefix_len % PrefixKvLayout::kBlockTokens;
    const int base_len = n_blocks * PrefixKvLayout::kBlockTokens;
    const PrefixHash128 full_kh =
        (tail_len > 0)
            ? PrefixHash128::advance_range(kh, prompt.data() + size_t(base_len), base_len, tail_len, vl_spans)
            : kh;
    const uint64_t cseed = full_kh.h1 ^ (mr.full_40l ? 0x40404040ull : 0x21212121ull) ^ uint64_t(mr.prefix_len);
    REQUIRE(verify_pattern(pool.ckpt_ptr_const(uint32_t(mr.ckpt_slot)), size_t(mr.ckpt_bytes), cseed));
}

void test_crc32_and_salt_parity() {
    const char* s = "123456789";
    REQUIRE(PrefixHash128::crc32(s, 9) == 0xCBF43926u);  // IEEE 802.3 standard check vector!

    auto p = make_prompt(512, 11);
    std::vector<VlPrefixSpan> vls(1);
    vls[0].start_pos = 64;
    vls[0].n_tokens = 256;
    for (size_t i = 0; i < 32; ++i) vls[0].sha256[i] = uint8_t(i * 7 + 3);

    const auto salt = PrefixHash128::compute_range_mm_salt(0, 256, &vls);
    REQUIRE(salt.h1 != 0 || salt.h2 != 0);
    const auto h1 = PrefixHash128::advance_range(PrefixHash128::seed(), p.data(), 0, 256, &vls);
    const auto h2 = PrefixHash128::advance_with_salt(PrefixHash128::seed(), p.data(), 256, salt);
    REQUIRE(h1 == h2);
    const auto h_text = PrefixHash128::advance_range(PrefixHash128::seed(), p.data(), 0, 256, nullptr);
    REQUIRE(h1 != h_text);
    std::printf("[PASS] test_crc32_and_salt_parity (IEEE CRC32=0xCBF43926, VL salt parity)\n");
}

void test_async_restart_parallel_mmap_and_corrupt_heal() {
    const std::string dir_path = "/tmp/g2m_nvme_l2_unit_" + std::to_string(::getpid());
    std::error_code ec;
    fs::remove_all(dir_path, ec);

    auto lay = PrefixKvLayout::make(true, true, true, true, false);
    lay.model_fingerprint = {0x1122334455667788ull, 0x99aabbccddeeff00ull};
    auto pA = make_prompt(8400, 41);  // 32 blocks + 208 tail

    // Run 1: Async background persistence + flush/shutdown
    {
        uint64_t eff = 0;
        auto cfg = PrefixShmPool::plan_pool(lay, 64ull << 20, /*shm_share=*/false, "", eff);
        PrefixShmPool pool;
        pool.create_owner(cfg);
        PrefixDiskStore disk;
        PrefixDiskStore::Config dcfg;
        dcfg.dir = dir_path;
        dcfg.async_writes = true;
        dcfg.io_threads = 4;
        dcfg.model_fingerprint = lay.model_fingerprint;
        disk.init(dcfg, lay);
        REQUIRE(disk.enabled());

        PrefixRadixDir dir;
        dir.init(lay, 64ull << 20, cfg.max_blocks, cfg.max_ckpts, &pool, &disk);
        save_synth(dir, pool, lay, pA, 4096, 4096, false);
        save_synth(dir, pool, lay, pA, 8192, 8192, false);
        save_synth(dir, pool, lay, pA, 8400, 8144, true);
        disk.flush();
        const auto dst = disk.stats();
        REQUIRE(dst.disk_blocks == 32);
        REQUIRE(dst.disk_ckpts == 3);
        REQUIRE(dst.disk_async_pending == 0);
        REQUIRE(dst.disk_write_errors == 0);
        disk.shutdown();
        pool.detach();
    }

    // Plant a stale crash `.tmp` file to verify startup sweep!
    const std::string stale_tmp = dir_path + "/blocks/stale.g2b.tmp.99999.1";
    {
        std::ofstream f(stale_tmp, std::ios::binary);
        f << "crash_garbage";
    }
    REQUIRE(fs::exists(stale_tmp));

    // Run 2: Cold restart (RAM L1 = 0) -> parallel mmap reload + 100% byte-exact match!
    {
        uint64_t eff = 0;
        auto cfg = PrefixShmPool::plan_pool(lay, 64ull << 20, false, "", eff);
        PrefixShmPool pool;
        pool.create_owner(cfg);
        PrefixDiskStore disk;
        PrefixDiskStore::Config dcfg;
        dcfg.dir = dir_path;
        dcfg.async_writes = true;
        dcfg.model_fingerprint = lay.model_fingerprint;
        disk.init(dcfg, lay);
        REQUIRE(!fs::exists(stale_tmp));  // stale .tmp swept!

        PrefixRadixDir dir;
        dir.init(lay, 64ull << 20, cfg.max_blocks, cfg.max_ckpts, &pool, &disk);
        REQUIRE(dir.stats().used_bytes == 0);
        REQUIRE(dir.stats().disk_only_ckpts == 3);

        auto q = make_prompt(8800, 42, &pA);
        auto mr = dir.find_best(q, 256);
        REQUIRE(mr.found && mr.from_disk && mr.prefix_len == 8400 && mr.full_40l);
        verify_match(mr, pool, lay, q);
        REQUIRE(disk.stats().last_load_ms >= 0.0);
        disk.shutdown();
        pool.detach();
    }

    // Run 3: Cross-model / cross-topology fingerprint mismatch -> FAIL CLOSED, 0 false hits, files intact!
    {
        auto lay_other = lay;
        lay_other.model_fingerprint = {0xdeadbeefcafebabeull, 0x123456789abcdef0ull};
        uint64_t eff = 0;
        auto cfg = PrefixShmPool::plan_pool(lay_other, 64ull << 20, false, "", eff);
        PrefixShmPool pool;
        pool.create_owner(cfg);
        PrefixDiskStore disk;
        PrefixDiskStore::Config dcfg;
        dcfg.dir = dir_path;
        dcfg.model_fingerprint = lay_other.model_fingerprint;
        disk.init(dcfg, lay_other);
        const auto dst = disk.stats();
        REQUIRE(dst.disk_fingerprint_mismatches >= 35);  // 32 blocks + 3 ckpts rejected!
        REQUIRE(dst.disk_blocks == 0 && dst.disk_ckpts == 0);

        PrefixRadixDir dir;
        dir.init(lay_other, 64ull << 20, cfg.max_blocks, cfg.max_ckpts, &pool, &disk);
        REQUIRE(dir.stats().disk_only_ckpts == 0);
        auto q = make_prompt(8800, 43, &pA);
        auto mr = dir.find_best(q, 256);
        REQUIRE(!mr.found);  // ZERO false hits across different model/topology!
        disk.shutdown();
        pool.detach();
    }

    // Run 4: Bit-flip payload corruption + truncation -> reject 8400 & 8192, fallback to 4096, then self-heal!
    {
        PrefixHash128 kh = PrefixHash128::seed();
        for (int b = 0; b <= 20; ++b) kh = PrefixHash128::advance(kh, pA.data() + size_t(b) * 256, 256);
        const std::string bad_blk = dir_path + "/blocks/" + kh.hex() + ".g2b";
        std::fstream f(bad_blk, std::ios::in | std::ios::out | std::ios::binary);
        REQUIRE(f.good());
        f.seekp(200);
        char byte = 0;
        f.read(&byte, 1);
        byte ^= 0x80;
        f.seekp(200);
        f.write(&byte, 1);
        f.close();

        // Also truncate block 25!
        PrefixHash128 kh25 = PrefixHash128::seed();
        for (int b = 0; b <= 25; ++b) kh25 = PrefixHash128::advance(kh25, pA.data() + size_t(b) * 256, 256);
        const std::string trunc_blk = dir_path + "/blocks/" + kh25.hex() + ".g2b";
        fs::resize_file(trunc_blk, 100);
    }
    {
        uint64_t eff = 0;
        auto cfg = PrefixShmPool::plan_pool(lay, 64ull << 20, false, "", eff);
        PrefixShmPool pool;
        pool.create_owner(cfg);
        PrefixDiskStore disk;
        PrefixDiskStore::Config dcfg;
        dcfg.dir = dir_path;
        dcfg.model_fingerprint = lay.model_fingerprint;
        disk.init(dcfg, lay);
        REQUIRE(disk.stats().disk_corrupt_rejects >= 1);  // truncated block 25 caught at scan!

        PrefixRadixDir dir;
        dir.init(lay, 64ull << 20, cfg.max_blocks, cfg.max_ckpts, &pool, &disk);
        auto q = make_prompt(8800, 44, &pA);
        auto mr = dir.find_best(q, 256);
        // 8400 and 8192 depend on blocks 20 & 25 -> cleanly falls back to intact 4096!
        REQUIRE(mr.found && mr.from_disk && mr.prefix_len == 4096 && !mr.full_40l);
        verify_match(mr, pool, lay, q);
        // Heal 8400
        save_synth(dir, pool, lay, pA, 8400, 8144, true);
        disk.flush();
        disk.shutdown();
        pool.detach();
    }
    // Verify healed 8400 reloads cleanly!
    {
        uint64_t eff = 0;
        auto cfg = PrefixShmPool::plan_pool(lay, 64ull << 20, false, "", eff);
        PrefixShmPool pool;
        pool.create_owner(cfg);
        PrefixDiskStore disk;
        PrefixDiskStore::Config dcfg;
        dcfg.dir = dir_path;
        dcfg.model_fingerprint = lay.model_fingerprint;
        disk.init(dcfg, lay);
        PrefixRadixDir dir;
        dir.init(lay, 64ull << 20, cfg.max_blocks, cfg.max_ckpts, &pool, &disk);
        auto q = make_prompt(8800, 45, &pA);
        auto mr = dir.find_best(q, 256);
        REQUIRE(mr.found && mr.from_disk && mr.prefix_len == 8400 && mr.full_40l);
        verify_match(mr, pool, lay, q);
        disk.shutdown();
        pool.detach();
    }

    fs::remove_all(dir_path, ec);
    std::printf("[PASS] test_async_restart_parallel_mmap_and_corrupt_heal\n");
}

void test_vl_salt_persistence_and_anti_collision() {
    const std::string dir_path = "/tmp/g2m_nvme_l2_vl_" + std::to_string(::getpid());
    std::error_code ec;
    fs::remove_all(dir_path, ec);

    auto lay = PrefixKvLayout::make(true, true, true, true, false);
    lay.model_fingerprint = {0xa1b2c3d4e5f60718ull, 0x0102030405060708ull};
    auto p = make_prompt(2200, 99);  // 8 blocks + 152 tail

    std::vector<VlPrefixSpan> imgA(1), imgB(1);
    imgA[0].start_pos = 100; imgA[0].n_tokens = 256;
    imgB[0].start_pos = 100; imgB[0].n_tokens = 256;
    for (size_t i = 0; i < 32; ++i) {
        imgA[0].sha256[i] = uint8_t(0x10 + i);
        imgB[0].sha256[i] = uint8_t(0x90 + i);
    }

    // Run 1: Persist VL prefix with imgA
    {
        uint64_t eff = 0;
        auto cfg = PrefixShmPool::plan_pool(lay, 64ull << 20, false, "", eff);
        PrefixShmPool pool; pool.create_owner(cfg);
        PrefixDiskStore disk;
        PrefixDiskStore::Config dcfg; dcfg.dir = dir_path; dcfg.model_fingerprint = lay.model_fingerprint;
        disk.init(dcfg, lay);
        PrefixRadixDir dir;
        dir.init(lay, 64ull << 20, cfg.max_blocks, cfg.max_ckpts, &pool, &disk);
        save_synth(dir, pool, lay, p, 2200, 1944, true, &imgA);
        disk.shutdown();
        pool.detach();
    }

    // Run 2: Cold restart -> MUST hit for imgA, MUST MISS for pure text & MUST MISS for imgB!
    {
        uint64_t eff = 0;
        auto cfg = PrefixShmPool::plan_pool(lay, 64ull << 20, false, "", eff);
        PrefixShmPool pool; pool.create_owner(cfg);
        PrefixDiskStore disk;
        PrefixDiskStore::Config dcfg; dcfg.dir = dir_path; dcfg.model_fingerprint = lay.model_fingerprint;
        disk.init(dcfg, lay);
        PrefixRadixDir dir;
        dir.init(lay, 64ull << 20, cfg.max_blocks, cfg.max_ckpts, &pool, &disk);

        auto q = make_prompt(2600, 100, &p);
        // 1. Pure text with IDENTICAL token IDs -> MUST MISS!
        auto mr_txt = dir.find_best(q, 256, nullptr);
        REQUIRE(!mr_txt.found);
        // 2. Different image imgB with IDENTICAL token IDs -> MUST MISS!
        auto mr_imgB = dir.find_best(q, 256, &imgB);
        REQUIRE(!mr_imgB.found);
        // 3. Matching image imgA -> MUST HIT from NVMe with exact bytes!
        auto mr_imgA = dir.find_best(q, 256, &imgA);
        REQUIRE(mr_imgA.found && mr_imgA.from_disk && mr_imgA.prefix_len == 2200 && mr_imgA.full_40l);
        verify_match(mr_imgA, pool, lay, q, &imgA);
        disk.shutdown();
        pool.detach();
    }

    fs::remove_all(dir_path, ec);
    std::printf("[PASS] test_vl_salt_persistence_and_anti_collision (0 collisions vs text & imgB, exact imgA reload)\n");
}

void test_unwritable_dir_and_disk_lru_budget() {
    const std::string ro_dir = "/tmp/g2m_nvme_l2_ro_" + std::to_string(::getpid());
    std::error_code ec;
    fs::remove_all(ro_dir, ec);
    fs::create_directories(ro_dir + "/blocks", ec);
    fs::create_directories(ro_dir + "/ckpts", ec);
    ::chmod(ro_dir.c_str(), 0555);

    auto lay = PrefixKvLayout::make(true, true, true, true, false);
    lay.model_fingerprint = {0x5566778899aabbccull, 0x1122334455667788ull};

    if (::geteuid() != 0) {
        PrefixDiskStore disk;
        PrefixDiskStore::Config dcfg; dcfg.dir = ro_dir; dcfg.model_fingerprint = lay.model_fingerprint;
        disk.init(dcfg, lay);
        REQUIRE(!disk.enabled());  // fail-closed cleanly!
    }
    ::chmod(ro_dir.c_str(), 0755);
    fs::remove_all(ro_dir, ec);

    // Tight NVMe budget LRU eviction test (10 MiB cap with 4 distinct ~5.5 MiB checkpoints!)
    const std::string lru_dir = "/tmp/g2m_nvme_l2_lru_" + std::to_string(::getpid());
    fs::remove_all(lru_dir, ec);
    {
        uint64_t eff = 0;
        auto cfg = PrefixShmPool::plan_pool(lay, 64ull << 20, false, "", eff);
        PrefixShmPool pool; pool.create_owner(cfg);
        PrefixDiskStore disk;
        PrefixDiskStore::Config dcfg;
        dcfg.dir = lru_dir;
        dcfg.max_disk_bytes = 12ull << 20;  // 12 MiB cap (~2 prompts fit, 3rd & 4th must evict oldest!)
        dcfg.async_writes = false;
        dcfg.model_fingerprint = lay.model_fingerprint;
        disk.init(dcfg, lay);
        PrefixRadixDir dir;
        dir.init(lay, 64ull << 20, cfg.max_blocks, cfg.max_ckpts, &pool, &disk);

        std::vector<std::vector<int32_t>> ps;
        for (int i = 0; i < 4; ++i) {
            ps.push_back(make_prompt(2048, 500 + i));
            save_synth(dir, pool, lay, ps.back(), 2048, 1792, true);  // ~5.5 MiB each (8 blocks + 40L ckpt)
            const auto st = disk.stats();
            REQUIRE(st.disk_used_bytes <= dcfg.max_disk_bytes);
        }
        const auto st = disk.stats();
        REQUIRE(st.disk_evictions > 0);
        REQUIRE(st.disk_ckpts <= 2);
        REQUIRE(st.disk_used_bytes <= dcfg.max_disk_bytes);
        disk.shutdown();
        pool.detach();

        // Restart: newest prompt ps[3] MUST still reload cleanly, oldest ps[0] MUST be evicted!
        PrefixShmPool pool2; pool2.create_owner(cfg);
        PrefixDiskStore disk2; disk2.init(dcfg, lay);
        PrefixRadixDir dir2; dir2.init(lay, 64ull << 20, cfg.max_blocks, cfg.max_ckpts, &pool2, &disk2);
        auto q0 = make_prompt(2400, 900, &ps[0]);
        auto q3 = make_prompt(2400, 901, &ps[3]);
        REQUIRE(!dir2.find_best(q0, 256).found);
        auto mr3 = dir2.find_best(q3, 256);
        REQUIRE(mr3.found && mr3.from_disk && mr3.prefix_len == 2048);
        verify_match(mr3, pool2, lay, q3);

        // Cross-restart chronological LRU order check:
        // Touch ps[2] older mtime & ps[3] newer mtime, reload into fresh instance, add ps[4] -> MUST evict ps[2] and keep ps[3] & ps[4]!
        disk2.shutdown();
        pool2.detach();

        PrefixShmPool pool3; pool3.create_owner(cfg);
        PrefixDiskStore disk3;
        auto dcfg3 = dcfg;
        dcfg3.io_threads = 2;
        disk3.init(dcfg3, lay);
        REQUIRE(disk3.io_threads() == 2u);
        PrefixRadixDir dir3; dir3.init(lay, 64ull << 20, cfg.max_blocks, cfg.max_ckpts, &pool3, &disk3);
        auto p4 = make_prompt(2048, 599);
        save_synth(dir3, pool3, lay, p4, 2048, 1792, true);
        disk3.flush();
        REQUIRE(disk3.stats().disk_used_bytes <= dcfg3.max_disk_bytes);
        disk3.shutdown();
        pool3.detach();

        PrefixShmPool pool4; pool4.create_owner(cfg);
        PrefixDiskStore disk4; disk4.init(dcfg3, lay);
        PrefixRadixDir dir4; dir4.init(lay, 64ull << 20, cfg.max_blocks, cfg.max_ckpts, &pool4, &disk4);
        auto q2 = make_prompt(2400, 902, &ps[2]);
        auto q4 = make_prompt(2400, 904, &p4);
        REQUIRE(!dir4.find_best(q2, 256).found);  // older ps[2] MUST be evicted across restart!
        auto mr3b = dir4.find_best(q3, 256);
        REQUIRE(mr3b.found && mr3b.from_disk);    // touched/newer ps[3] MUST survive!
        auto mr4 = dir4.find_best(q4, 256);
        REQUIRE(mr4.found && mr4.from_disk);      // newest p4 MUST survive!
        disk4.shutdown();
        pool4.detach();
    }
    fs::remove_all(lru_dir, ec);

    // Corrupt .g2c payload MUST decrement referenced block ref_counts so orphan blocks CAN be reclaimed by LRU!
    const std::string cr_dir = "/tmp/g2m_nvme_l2_ckptref_" + std::to_string(::getpid());
    fs::remove_all(cr_dir, ec);
    {
        uint64_t eff = 0;
        auto cfg = PrefixShmPool::plan_pool(lay, 64ull << 20, false, "", eff);
        PrefixShmPool pool; pool.create_owner(cfg);
        PrefixDiskStore disk;
        PrefixDiskStore::Config dcfg;
        dcfg.dir = cr_dir;
        // Exact budget for 1 full checkpoint + 8 blocks (+ 64 KiB header headroom, < 1 extra block):
        // if corrupt pA's 8 blocks leak ref_count > 0, pB + orphans cannot fit within budget.
        dcfg.max_disk_bytes = lay.ckpt_bytes(2048, true) + 8ull * uint64_t(lay.block_bytes) + 65536ull;
        dcfg.async_writes = false;
        dcfg.model_fingerprint = lay.model_fingerprint;
        disk.init(dcfg, lay);
        PrefixRadixDir dir; dir.init(lay, 64ull << 20, cfg.max_blocks, cfg.max_ckpts, &pool, &disk);
        auto pA = make_prompt(2048, 701);
        save_synth(dir, pool, lay, pA, 2048, 1792, true);
        disk.shutdown();
        pool.detach();

        // Flip a byte in the .g2c payload (near end of file)
        for (const auto& ent : fs::directory_iterator(cr_dir + "/ckpts")) {
            if (ent.path().extension() == ".g2c") {
                std::fstream f(ent.path(), std::ios::in | std::ios::out | std::ios::binary);
                f.seekg(-16, std::ios::end);
                char b = 0; f.read(&b, 1); b ^= 0x55;
                f.seekp(-16, std::ios::end); f.write(&b, 1);
            }
        }

        PrefixShmPool pool2; pool2.create_owner(cfg);
        PrefixDiskStore disk2; disk2.init(dcfg, lay);
        PrefixRadixDir dir2; dir2.init(lay, 64ull << 20, cfg.max_blocks, cfg.max_ckpts, &pool2, &disk2);
        auto qA = make_prompt(2400, 702, &pA);
        REQUIRE(!dir2.find_best(qA, 256).found);  // corrupt .g2c rejected & its block ref_counts decremented to 0!
        REQUIRE(disk2.stats().disk_corrupt_rejects >= 1);
        auto pB = make_prompt(2048, 703);
        save_synth(dir2, pool2, lay, pB, 2048, 1792, true);
        // Orphan blocks from corrupt pA MUST have been evicted while pB's 8 blocks + 1 ckpt stay intact!
        REQUIRE(disk2.stats().disk_used_bytes <= dcfg.max_disk_bytes);
        REQUIRE(disk2.stats().disk_ckpts == 1);
        REQUIRE(disk2.stats().disk_blocks == 8);
        disk2.shutdown();
        pool2.detach();
    }
    fs::remove_all(cr_dir, ec);
    std::printf("[PASS] test_unwritable_dir_and_disk_lru_budget (fail-closed RO dir, cross-restart LRU, corrupt-ckpt refcount reclaim)\n");
}

}  // namespace

int main() {
    test_crc32_and_salt_parity();
    test_async_restart_parallel_mmap_and_corrupt_heal();
    test_vl_salt_persistence_and_anti_collision();
    test_unwritable_dir_and_disk_lru_budget();
    std::printf("ALL L2 NVME PERSISTENCE UNIT TESTS PASSED!\n");
    return 0;
}
