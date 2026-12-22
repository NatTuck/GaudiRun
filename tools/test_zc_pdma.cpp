// Phase 4A W1.2 L1 Hardware Test: Zero-Copy PDMA DevVA Scatter (sync + async + >4 MiB + >512 + fail-closed VA).
// Run on single Gaudi2 module (e.g. Module 0 on g2m_4a): ./build/test_zc_pdma [module_id]
#include "g2m/direct_mme.hpp"
#include "g2m/graph.hpp"
#include "g2m/runtime.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <sys/mman.h>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    } else {
        std::printf("[PASS] %s\n", msg);
    }
}

uint8_t pattern(size_t idx, uint8_t seed) {
    return uint8_t(((idx * 131u) ^ (idx >> 7) ^ seed) & 0xFFu);
}

}  // namespace

int main(int argc, char** argv) {
    const int mod_id = (argc > 1) ? std::atoi(argv[1]) : 0;
    if (!g2m::DirectRuntime::ensure_scal_config()) {
        std::fprintf(stderr, "[FAIL] cannot locate scal-g2m.json\n");
        return 1;
    }
    g2m::Device dev(mod_id);
    g2m::Stream syn_st(dev);
    g2m::run_direct_anchor(dev, syn_st);
    g2m::DirectRuntime rt(dev);

    constexpr size_t kBufBytes = 16ull << 20;  // 16 MiB (matches W1.2 stage_raw_)
    g2m::DeviceBuffer dev_buf(dev, kBufBytes);
    const uint64_t dev_addr = dev_buf.address();

    void* tx_ptr = ::mmap(nullptr, kBufBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    void* rx_ptr = ::mmap(nullptr, kBufBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (tx_ptr == MAP_FAILED || rx_ptr == MAP_FAILED) {
        std::fprintf(stderr, "[FAIL] mmap failed\n");
        return 1;
    }
#ifdef MADV_HUGEPAGE
    (void)::madvise(tx_ptr, kBufBytes, MADV_HUGEPAGE);
    (void)::madvise(rx_ptr, kBufBytes, MADV_HUGEPAGE);
#endif
    auto* tx = static_cast<uint8_t*>(tx_ptr);
    auto* rx = static_cast<uint8_t*>(rx_ptr);
    std::memset(tx, 0, kBufBytes);
    std::memset(rx, 0, kBufBytes);

    const uint64_t tx_va = rt.map_host_pcie(tx, kBufBytes);
    const uint64_t rx_va = rt.map_host_pcie(rx, kBufBytes);
    check(tx_va != 0ull && rx_va != 0ull, "map_host_pcie returns non-zero PCIe VAs for 16 MiB mmap buffers");

    // 1. Fail-closed null VA checks (must throw std::invalid_argument without touching hardware)
    {
        bool h2d_threw = false, d2h_threw = false, async_threw = false;
        g2m::DirectRuntime::PdmaDevVaXfer bad1{0ull, dev_addr, 256u};
        g2m::DirectRuntime::PdmaDevVaXfer bad2{dev_addr, 0ull, 256u};
        try { rt.pdma_h2d_devva_scatter_sync(std::span<const g2m::DirectRuntime::PdmaDevVaXfer>(&bad1, 1)); }
        catch (const std::invalid_argument&) { h2d_threw = true; }
        try { rt.pdma_d2h_devva_scatter_sync(std::span<const g2m::DirectRuntime::PdmaDevVaXfer>(&bad2, 1)); }
        catch (const std::invalid_argument&) { d2h_threw = true; }
        try { (void)rt.submit_pdma_d2h_devva_scatter(std::span<const g2m::DirectRuntime::PdmaDevVaXfer>(&bad2, 1)); }
        catch (const std::invalid_argument&) { async_threw = true; }
        check(h2d_threw && d2h_threw && async_threw, "all 3 devva scatter APIs fail-closed on null VA");
    }

    // 2. Empty & 0-byte transfer no-op handling
    {
        g2m::DirectRuntime::PdmaDevVaXfer z{0ull, 0ull, 0u};
        rt.pdma_h2d_devva_scatter_sync({});
        rt.pdma_d2h_devva_scatter_sync({});
        rt.pdma_h2d_devva_scatter_sync(std::span<const g2m::DirectRuntime::PdmaDevVaXfer>(&z, 1));
        rt.pdma_d2h_devva_scatter_sync(std::span<const g2m::DirectRuntime::PdmaDevVaXfer>(&z, 1));
        const uint32_t c0 = rt.submit_pdma_d2h_devva_scatter({});
        const uint32_t c1 = rt.submit_pdma_d2h_devva_scatter(std::span<const g2m::DirectRuntime::PdmaDevVaXfer>(&z, 1));
        check(c0 == 0u && c1 == 0u, "empty and 0-byte devva scatter transfers return 0 credits without hanging");
    }

    // 3. Large single transfer (> 4 MiB chunk split: 6.5 MiB H2D sync + D2H sync + async D2H)
    {
        constexpr size_t kBigBytes = (6ull << 20) + 512ull * 1024ull;  // 6.5 MiB -> splits into 4 MiB + 2.5 MiB
        for (size_t i = 0; i < kBigBytes; ++i) tx[i] = pattern(i, 0x3Au);
        std::memset(rx, 0xCC, kBigBytes);
        g2m::DirectRuntime::PdmaDevVaXfer h2d{tx_va, dev_addr, uint32_t(kBigBytes)};
        rt.pdma_h2d_devva_scatter_sync(std::span<const g2m::DirectRuntime::PdmaDevVaXfer>(&h2d, 1));
        g2m::DirectRuntime::PdmaDevVaXfer d2h{dev_addr, rx_va, uint32_t(kBigBytes)};
        rt.pdma_d2h_devva_scatter_sync(std::span<const g2m::DirectRuntime::PdmaDevVaXfer>(&d2h, 1));
        check(std::memcmp(tx, rx, kBigBytes) == 0, "6.5 MiB (>4 MiB split) sync H2D + sync D2H round-trip bit-exact");

        // Re-verify via submit_pdma_d2h_devva_scatter + wait_host_credits
        std::memset(rx, 0x55, kBigBytes);
        const uint32_t creds = rt.submit_pdma_d2h_devva_scatter(std::span<const g2m::DirectRuntime::PdmaDevVaXfer>(&d2h, 1));
        check(creds == 1u, "6.5 MiB async D2H (2 descriptors -> 1 Cmd2 batch) returns 1 credit");
        rt.wait_host_credits(creds);
        check(std::memcmp(tx, rx, kBigBytes) == 0, "6.5 MiB async submit_pdma_d2h_devva_scatter round-trip bit-exact");
    }

    // 4. >512 non-contiguous scatter transfers (640 transfers: crosses kMaxBatchXfers=512 boundary!)
    {
        constexpr size_t kNumXfers = 640u;
        constexpr uint32_t kStride = 4096u;
        constexpr uint32_t kChunkD = 256u;
        constexpr uint32_t kChunkS = 32u;
        std::vector<g2m::DirectRuntime::PdmaDevVaXfer> h2ds;
        std::vector<g2m::DirectRuntime::PdmaDevVaXfer> d2hs;
        h2ds.reserve(kNumXfers + 2);
        d2hs.reserve(kNumXfers + 2);
        h2ds.push_back({0ull, 0ull, 0u});  // mixed 0-byte entry
        d2hs.push_back({0ull, 0ull, 0u});
        for (size_t i = 0; i < kNumXfers; ++i) {
            const uint32_t sz = (i & 1u) ? kChunkS : kChunkD;
            const size_t h_off = i * kStride;
            const size_t d_off = (kNumXfers - 1u - i) * kStride;  // reverse order on device!
            for (uint32_t b = 0; b < sz; ++b) tx[h_off + b] = pattern(h_off + b, 0xA7u);
            std::memset(rx + h_off, 0xEE, sz);
            h2ds.push_back({tx_va + h_off, dev_addr + d_off, sz});
            d2hs.push_back({dev_addr + d_off, rx_va + h_off, sz});
        }
        rt.pdma_h2d_devva_scatter_sync(h2ds);
        rt.pdma_d2h_devva_scatter_sync(d2hs);
        bool sync_ok = true;
        for (size_t i = 0; i < kNumXfers; ++i) {
            const uint32_t sz = (i & 1u) ? kChunkS : kChunkD;
            const size_t h_off = i * kStride;
            if (std::memcmp(tx + h_off, rx + h_off, sz) != 0) { sync_ok = false; break; }
        }
        check(sync_ok, "640 (>512 batch boundary) reverse-mapped sync H2D + sync D2H scatter bit-exact");

        // Now exercise submit_pdma_d2h_devva_scatter >512 sync-drain + 512 async tail!
        for (size_t i = 0; i < kNumXfers; ++i) {
            const uint32_t sz = (i & 1u) ? kChunkS : kChunkD;
            std::memset(rx + i * kStride, 0x11, sz);
        }
        const uint32_t creds = rt.submit_pdma_d2h_devva_scatter(d2hs);
        check(creds == 256u, "640 (>512) async D2H drains 128 sync and returns 256 credits for final 512 xfers");
        rt.wait_host_credits(creds);
        bool async_ok = true;
        for (size_t i = 0; i < kNumXfers; ++i) {
            const uint32_t sz = (i & 1u) ? kChunkS : kChunkD;
            const size_t h_off = i * kStride;
            if (std::memcmp(tx + h_off, rx + h_off, sz) != 0) { async_ok = false; break; }
        }
        check(async_ok, "640 (>512 batch boundary) async submit_pdma_d2h_devva_scatter bit-exact");
    }

    rt.unmap_host_pcie(tx_va);
    rt.unmap_host_pcie(rx_va);
    ::munmap(tx_ptr, kBufBytes);
    ::munmap(rx_ptr, kBufBytes);

    std::printf("test_zc_pdma summary: failures=%d\n", g_failures);
    return (g_failures == 0) ? 0 : 1;
}
