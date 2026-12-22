// SPDX-License-Identifier: Apache-2.0
// Pure-host Layer-1 SCAL code_pool watermark allocator implementation.
// Zero Synapse/SCAL/HW dependencies.
#include "g2m/direct_plan_cache.hpp"

#include <algorithm>
#include <stdexcept>

namespace g2m {

namespace {
void validate_watermarks(const CodePoolWatermarks& wm) {
    if (wm.hard_bytes == 0u || wm.soft_bytes > wm.hard_bytes || wm.target_bytes > wm.soft_bytes) {
        throw std::invalid_argument(
            "DirectCodePoolAllocator: require 0 < hard_bytes and target_bytes <= soft_bytes <= hard_bytes");
    }
}
}  // namespace

DirectCodePoolAllocator::DirectCodePoolAllocator(CodePoolWatermarks wm) {
    set_watermarks(wm);
}

void DirectCodePoolAllocator::set_watermarks(CodePoolWatermarks wm) {
    validate_watermarks(wm);
    soft_bytes_.store(wm.soft_bytes, std::memory_order_relaxed);
    hard_bytes_.store(wm.hard_bytes, std::memory_order_relaxed);
    target_bytes_.store(wm.target_bytes, std::memory_order_relaxed);
}

CodePoolWatermarks DirectCodePoolAllocator::watermarks() const noexcept {
    return CodePoolWatermarks{
        soft_bytes_.load(std::memory_order_relaxed),
        hard_bytes_.load(std::memory_order_relaxed),
        target_bytes_.load(std::memory_order_relaxed),
    };
}

uint64_t DirectCodePoolAllocator::register_reclaimer(std::string name, ReclaimFn fn) {
    if (!fn) return 0ull;
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t id = next_id_++;
    reclaimers_.push_back(ReclaimerEntry{id, std::move(name), std::move(fn)});
    return id;
}

DirectCodePoolAllocator::ReclaimerGuard DirectCodePoolAllocator::register_reclaimer_guard(
    std::string name, ReclaimFn fn) {
    const uint64_t id = register_reclaimer(std::move(name), std::move(fn));
    if (id == 0ull) return {};
    return ReclaimerGuard(weak_from_this(), id);
}

void DirectCodePoolAllocator::unregister_reclaimer(uint64_t id) noexcept {
    if (id == 0ull) return;
    std::lock_guard<std::mutex> lk(mu_);
    reclaimers_.erase(
        std::remove_if(reclaimers_.begin(), reclaimers_.end(),
                       [id](const ReclaimerEntry& e) { return e.id == id; }),
        reclaimers_.end());
}

bool DirectCodePoolAllocator::ensure_headroom(uint64_t incoming_bytes) {
    const uint64_t soft = soft_bytes_.load(std::memory_order_relaxed);
    const uint64_t hard = hard_bytes_.load(std::memory_order_relaxed);
    const uint64_t target = target_bytes_.load(std::memory_order_relaxed);
    uint64_t cur = used_bytes_.load(std::memory_order_acquire);

    // Lock-free zero-overhead fast path when comfortably under soft watermark.
    if (cur <= soft && incoming_bytes <= (soft - cur)) {
        return true;
    }

    // Re-entrancy guard prevents recursive reclamation when a reclaimer frees/allocates internally.
    thread_local bool in_reclaim = false;
    if (in_reclaim) {
        return (cur <= hard) && (incoming_bytes <= (hard - cur));
    }

    struct ScopedFlag {
        bool& f;
        explicit ScopedFlag(bool& flag) : f(flag) { f = true; }
        ~ScopedFlag() { f = false; }
    } guard(in_reclaim);

    const bool is_hard = (cur > hard) || (incoming_bytes > (hard - cur));
    if (is_hard) {
        hard_triggers_.fetch_add(1u, std::memory_order_relaxed);
    } else {
        soft_triggers_.fetch_add(1u, std::memory_order_relaxed);
    }

    // Snapshot registered reclaimers and release `mu_` BEFORE invoking any callback.
    std::vector<ReclaimFn> fns;
    {
        std::lock_guard<std::mutex> lk(mu_);
        fns.reserve(reclaimers_.size());
        for (const auto& e : reclaimers_) {
            if (e.fn) fns.push_back(e.fn);
        }
    }
    if (fns.empty()) {
        cur = used_bytes_.load(std::memory_order_acquire);
        return (cur <= hard) && (incoming_bytes <= (hard - cur));
    }

    uint64_t goal = is_hard ? target : soft;
    if (is_hard) {
        const uint64_t hard_fit = (hard > incoming_bytes) ? (hard - incoming_bytes) : 0ull;
        goal = std::min(goal, hard_fit);
    } else {
        const uint64_t soft_fit = (soft > incoming_bytes) ? (soft - incoming_bytes) : 0ull;
        goal = std::min(goal, soft_fit);
    }

    for (int pass = 0; pass < 4; ++pass) {
        cur = used_bytes_.load(std::memory_order_acquire);
        if (cur <= goal) break;
        const uint64_t need = cur - goal;
        uint64_t pass_freed = 0ull;
        uint64_t pass_evicted = 0ull;

        for (const auto& fn : fns) {
            cur = used_bytes_.load(std::memory_order_acquire);
            if (cur <= goal) break;
            const uint64_t rem = cur - goal;
            uint64_t ev_one = 0ull;
            const uint64_t before = cur;
            const uint64_t reported = fn(rem, is_hard, &ev_one);
            const uint64_t after = used_bytes_.load(std::memory_order_acquire);
            const uint64_t actual = (before > after) ? (before - after) : reported;
            pass_freed += std::max(reported, actual);
            pass_evicted += ev_one;
        }

        if (pass_evicted > 0ull) {
            total_evictions_.fetch_add(pass_evicted, std::memory_order_relaxed);
        }
        if (pass_freed > 0ull) {
            evicted_bytes_.fetch_add(pass_freed, std::memory_order_relaxed);
        }
        if (pass_freed == 0ull || pass_freed >= need) {
            // Stop immediately if nothing could be reclaimed (e.g. all entries pinned).
            if (pass_freed == 0ull) break;
        }
    }

    cur = used_bytes_.load(std::memory_order_acquire);
    return (cur <= hard) && (incoming_bytes <= (hard - cur));
}

void DirectCodePoolAllocator::on_alloc(uint64_t bytes, bool is_plan) noexcept {
    if (bytes > 0ull) {
        const uint64_t after = used_bytes_.fetch_add(bytes, std::memory_order_acq_rel) + bytes;
        uint64_t prev = peak_bytes_.load(std::memory_order_relaxed);
        while (after > prev &&
               !peak_bytes_.compare_exchange_weak(prev, after, std::memory_order_relaxed, std::memory_order_relaxed)) {
        }
        total_allocs_.fetch_add(1u, std::memory_order_relaxed);
    }
    if (is_plan) {
        live_plans_.fetch_add(1u, std::memory_order_relaxed);
    }
}

void DirectCodePoolAllocator::on_free(uint64_t bytes, bool is_plan) noexcept {
    if (bytes > 0ull) {
        uint64_t prev = used_bytes_.load(std::memory_order_relaxed);
        while (true) {
            const uint64_t next = (prev >= bytes) ? (prev - bytes) : 0ull;
            if (used_bytes_.compare_exchange_weak(prev, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                break;
            }
        }
        total_frees_.fetch_add(1u, std::memory_order_relaxed);
    }
    if (is_plan) {
        uint64_t prev = live_plans_.load(std::memory_order_relaxed);
        while (prev > 0ull &&
               !live_plans_.compare_exchange_weak(prev, prev - 1u, std::memory_order_relaxed, std::memory_order_relaxed)) {
        }
    }
}

CodePoolStats DirectCodePoolAllocator::stats() const noexcept {
    CodePoolStats st{};
    st.used_bytes = used_bytes_.load(std::memory_order_acquire);
    st.peak_bytes = peak_bytes_.load(std::memory_order_acquire);
    st.soft_bytes = soft_bytes_.load(std::memory_order_relaxed);
    st.hard_bytes = hard_bytes_.load(std::memory_order_relaxed);
    st.target_bytes = target_bytes_.load(std::memory_order_relaxed);
    st.total_allocs = total_allocs_.load(std::memory_order_relaxed);
    st.total_frees = total_frees_.load(std::memory_order_relaxed);
    st.soft_triggers = soft_triggers_.load(std::memory_order_relaxed);
    st.hard_triggers = hard_triggers_.load(std::memory_order_relaxed);
    st.total_evictions = total_evictions_.load(std::memory_order_relaxed);
    st.evicted_bytes = evicted_bytes_.load(std::memory_order_relaxed);
    st.live_plans = live_plans_.load(std::memory_order_relaxed);
    return st;
}

}  // namespace g2m
