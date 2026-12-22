// SPDX-License-Identifier: Apache-2.0
// Pure-CPU L0 unit tests for DirectCodePoolAllocator & PlanCache (zero Synapse/HW deps).
#include "g2m/direct_plan_cache.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr uint64_t MiB = 1ull << 20;

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] %s\n", msg.c_str());
    }
}

struct FakePlan {
    std::shared_ptr<g2m::DirectCodePoolAllocator> alloc;
    uint64_t bytes = 0;
    int id = 0;
    std::atomic<bool> inflight{false};

    FakePlan(std::shared_ptr<g2m::DirectCodePoolAllocator> a, uint64_t b, int i)
        : alloc(std::move(a)), bytes(b), id(i) {
        if (alloc) alloc->on_alloc(bytes, true);
    }
    ~FakePlan() {
        if (alloc) alloc->on_free(bytes, true);
    }
};

using FakeCache = g2m::PlanCache<int, FakePlan>;

void test_basic_lru_and_pin() {
    auto alloc = std::make_shared<g2m::DirectCodePoolAllocator>();
    FakeCache cache;
    cache.attach(alloc, "lru_basic");

    {
        auto p1 = cache.insert_pinned(1, std::make_shared<FakePlan>(alloc, 10 * MiB, 1), 10 * MiB);
        auto p2 = cache.insert_pinned(2, std::make_shared<FakePlan>(alloc, 10 * MiB, 2), 10 * MiB);
        auto p3 = cache.insert_pinned(3, std::make_shared<FakePlan>(alloc, 10 * MiB, 3), 10 * MiB);
        check(cache.size() == 3 && cache.pinned_count() == 3, "basic: 3 pinned entries");
        p1.release();
        p2.release();
        p3.release();
    }
    check(cache.pinned_count() == 0, "basic: 0 pinned after release");

    // Promote key 1 to MRU so key 2 becomes LRU tail.
    {
        auto hit = cache.get_pinned(1);
        check(static_cast<bool>(hit) && hit->id == 1, "basic: get_pinned(1) hits");
    }
    uint64_t evicted = 0;
    const uint64_t freed = cache.evict_bytes(10 * MiB, false, &evicted);
    check(freed == 10 * MiB && evicted == 1, "basic: evicted exactly 1 entry (10 MiB)");
    check(!cache.get_pinned(2), "basic: LRU key 2 was evicted");
    check(static_cast<bool>(cache.get_pinned(1)), "basic: promoted key 1 survived");
    check(static_cast<bool>(cache.get_pinned(3)), "basic: key 3 survived");
}

void test_soft_watermark_smooth_trim() {
    auto alloc = std::make_shared<g2m::DirectCodePoolAllocator>();
    FakeCache cache;
    cache.attach(alloc, "soft_wm");

    for (int i = 0; i < 6; ++i) {
        const uint64_t sz = 10 * MiB;
        check(alloc->ensure_headroom(sz), "soft: headroom ok under 65 MiB");
        auto p = cache.insert_pinned(i, std::make_shared<FakePlan>(alloc, sz, i), sz);
        p.release();
    }
    auto st0 = alloc->stats();
    check(st0.used_bytes == 60 * MiB && st0.soft_triggers == 0 && st0.total_evictions == 0,
          "soft: fast path <= 65 MiB has 0 triggers/evictions");

    // Allocating 10 MiB at 60 MiB crosses soft (65 MiB) but not hard (75 MiB).
    check(alloc->ensure_headroom(10 * MiB), "soft: ensure_headroom(10 MiB) succeeds");
    auto p6 = cache.insert_pinned(6, std::make_shared<FakePlan>(alloc, 10 * MiB, 6), 10 * MiB);
    auto st1 = alloc->stats();
    check(st1.soft_triggers == 1 && st1.hard_triggers == 0, "soft: triggered soft once, hard zero");
    check(st1.total_evictions >= 1 && st1.used_bytes <= 65 * MiB, "soft: smoothly trimmed under soft watermark");
    p6.release();
}

void test_hard_watermark_hysteresis() {
    auto alloc = std::make_shared<g2m::DirectCodePoolAllocator>();
    FakeCache cache;
    cache.attach(alloc, "hard_wm");

    for (int i = 0; i < 6; ++i) {
        auto p = cache.insert_pinned(i, std::make_shared<FakePlan>(alloc, 10 * MiB, i), 10 * MiB);
        p.release();
    }
    // Request 20 MiB at 60 MiB -> 80 MiB > 75 MiB hard watermark -> must reclaim to <= target (58 MiB) & hard - 20 (55 MiB).
    check(alloc->ensure_headroom(20 * MiB), "hard: ensure_headroom(20 MiB) reclaimed headroom");
    const uint64_t after_reclaim = alloc->used_bytes();
    check(after_reclaim <= 55 * MiB, "hard: hysteresis reclaimed to <= 55 MiB before 20 MiB alloc");
    auto p = cache.insert_pinned(100, std::make_shared<FakePlan>(alloc, 20 * MiB, 100), 20 * MiB);
    auto st = alloc->stats();
    check(st.hard_triggers == 1 && st.used_bytes <= 75 * MiB && st.total_evictions >= 1,
          "hard: hard_triggers==1 and used <= 75 MiB after alloc");
    p.release();
}

void test_pinned_and_inflight_never_evicted() {
    auto alloc = std::make_shared<g2m::DirectCodePoolAllocator>();
    FakeCache cache;
    cache.set_inflight_predicate([](const FakePlan& p) { return p.inflight.load(std::memory_order_acquire); });
    cache.attach(alloc, "pin_inflight");

    auto p_pin = cache.insert_pinned(1, std::make_shared<FakePlan>(alloc, 30 * MiB, 1), 30 * MiB);
    auto p_fly = cache.insert_pinned(2, std::make_shared<FakePlan>(alloc, 30 * MiB, 2), 30 * MiB);
    p_fly->inflight.store(true, std::memory_order_release);
    p_fly.release();  // unpinned handle, but marked in-flight!
    auto p_free = cache.insert_pinned(3, std::make_shared<FakePlan>(alloc, 10 * MiB, 3), 10 * MiB);
    p_free.release();

    // Trigger hard reclaim requiring 50 MiB; ONLY key 3 (10 MiB) may be evicted.
    const bool ok = alloc->ensure_headroom(30 * MiB);
    check(!ok, "pin_inflight: returns false when pinned+inflight prevent reaching hard limit");
    check(static_cast<bool>(cache.get_pinned(1)), "pin_inflight: pinned key 1 survived");
    check(static_cast<bool>(cache.get_pinned(2)), "pin_inflight: in-flight key 2 survived");
    check(!cache.get_pinned(3), "pin_inflight: idle key 3 was evicted");

    auto hit2 = cache.get_pinned(2);
    hit2->inflight.store(false, std::memory_order_release);
    hit2.release();
    p_pin.release();
}

void test_all_pinned_saturation() {
    auto alloc = std::make_shared<g2m::DirectCodePoolAllocator>();
    FakeCache cache;
    cache.attach(alloc, "all_pinned");

    auto p1 = cache.insert_pinned(1, std::make_shared<FakePlan>(alloc, 40 * MiB, 1), 40 * MiB);
    auto p2 = cache.insert_pinned(2, std::make_shared<FakePlan>(alloc, 30 * MiB, 2), 30 * MiB);
    check(!alloc->ensure_headroom(20 * MiB), "all_pinned: returns false cleanly without hanging");
    check(alloc->used_bytes() == 70 * MiB && cache.size() == 2, "all_pinned: 0 pinned entries evicted");
    p1.release();
    p2.release();
}

void test_multi_cache_and_unregister() {
    auto alloc = std::make_shared<g2m::DirectCodePoolAllocator>();
    {
        FakeCache c1;
        c1.attach(alloc, "c1");
        auto p = c1.insert_pinned(1, std::make_shared<FakePlan>(alloc, 35 * MiB, 1), 35 * MiB);
        p.release();
        {
            FakeCache c2;
            c2.attach(alloc, "c2");
            auto q = c2.insert_pinned(2, std::make_shared<FakePlan>(alloc, 30 * MiB, 2), 30 * MiB);
            q.release();
            check(alloc->used_bytes() == 65 * MiB, "multi: combined 65 MiB");
            // c2 destructs here and auto-unregisters via ReclaimerGuard.
        }
        check(alloc->used_bytes() == 35 * MiB, "multi: c2 freed cleanly on teardown");
        // Headroom check must work safely with c2 unregistered.
        check(alloc->ensure_headroom(40 * MiB), "multi: c1 reclaimed cleanly after c2 destroyed");
    }
    check(alloc->used_bytes() == 0 && alloc->stats().live_plans == 0, "multi: zero leaks after teardown");
}

void test_concurrent_stress() {
    auto alloc = std::make_shared<g2m::DirectCodePoolAllocator>();
    FakeCache cache;
    cache.attach(alloc, "concurrent");

    std::atomic<bool> ok{true};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t]() {
            for (int iter = 0; iter < 60; ++iter) {
                const int key = (t * 17 + iter) % 32;
                const uint64_t sz = 4 * MiB;
                auto entry = cache.get_or_create_pinned(key, [&]() {
                    (void)alloc->ensure_headroom(sz);
                    return std::make_pair(std::make_shared<FakePlan>(alloc, sz, key), sz);
                });
                if (!entry || entry->id != key) ok.store(false);
            }
        });
    }
    for (auto& th : threads) th.join();
    check(ok.load(), "concurrent: all 4-thread get_or_create_pinned lookups valid");
    cache.clear_unpinned();
    check(alloc->used_bytes() == 0 && alloc->stats().live_plans == 0,
          "concurrent: zero leaked bytes/plans after clear_unpinned");
}

void test_realistic_m5_churn() {
    auto alloc = std::make_shared<g2m::DirectCodePoolAllocator>();
    FakeCache cache;
    cache.attach(alloc, "m5_churn");

    // Simulate >180 MiB cumulative plan churn across prefill/decode/MTP/verify buckets.
    uint64_t cumulative_alloc = 0;
    const uint64_t shapes_mib[] = {8, 6, 12, 4, 9, 7, 11, 5, 10, 6, 8, 9, 12, 7, 6, 10, 8, 9, 11, 6, 8, 7};
    for (int i = 0; i < static_cast<int>(sizeof(shapes_mib) / sizeof(shapes_mib[0])); ++i) {
        const uint64_t sz = shapes_mib[i] * MiB;
        cumulative_alloc += sz;
        check(alloc->ensure_headroom(sz), "churn: headroom below 75 MiB hard ceiling");
        auto p = cache.insert_pinned(i, std::make_shared<FakePlan>(alloc, sz, i), sz);
        p.release();
    }
    auto st = alloc->stats();
    check(cumulative_alloc >= 150 * MiB, "churn: >= 150 MiB cumulative allocations");
    check(st.peak_bytes < 75 * MiB, "churn: peak_bytes strictly < 75 MiB");
    check(st.total_evictions > 0, "churn: evictions recorded");
    cache.clear_unpinned();
    check(alloc->used_bytes() == 0, "churn: used_bytes == 0 after release");
    std::printf("[test_plan_cache] churn: cumulative=%.1f MiB peak=%.2f MiB evictions=%llu evicted=%.1f MiB\n",
                double(cumulative_alloc) / double(MiB),
                double(st.peak_bytes) / double(MiB),
                static_cast<unsigned long long>(st.total_evictions),
                double(st.evicted_bytes) / double(MiB));
}

}  // namespace

int main() {
    test_basic_lru_and_pin();
    test_soft_watermark_smooth_trim();
    test_hard_watermark_hysteresis();
    test_pinned_and_inflight_never_evicted();
    test_all_pinned_saturation();
    test_multi_cache_and_unregister();
    test_concurrent_stress();
    test_realistic_m5_churn();

    std::printf("[test_plan_cache] checks=%d failures=%d -> %s\n",
                g_checks, g_failures, (g_failures == 0) ? "PASS" : "FAIL");
    return (g_failures == 0) ? 0 : 1;
}
