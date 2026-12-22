// SPDX-License-Identifier: Apache-2.0
// Pure-host Layer-1 SCAL code_pool watermark allocator & refcount-pinned LRU PlanCache.
// Zero Synapse/SCAL/HW dependencies so unit tests run directly on CPU.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace g2m {

struct CodePoolWatermarks {
    uint64_t soft_bytes = 65ull << 20;    // 65 MiB: smooth LRU trim
    uint64_t hard_bytes = 75ull << 20;    // 75 MiB: synchronous hysteresis reclaim
    uint64_t target_bytes = 58ull << 20;  // 58 MiB: 7 MiB hysteresis low watermark
};

struct CodePoolStats {
    uint64_t used_bytes = 0;
    uint64_t peak_bytes = 0;
    uint64_t soft_bytes = 0;
    uint64_t hard_bytes = 0;
    uint64_t target_bytes = 0;
    uint64_t total_allocs = 0;
    uint64_t total_frees = 0;
    uint64_t soft_triggers = 0;
    uint64_t hard_triggers = 0;
    uint64_t total_evictions = 0;
    uint64_t evicted_bytes = 0;
    uint64_t live_plans = 0;
};

class DirectCodePoolAllocator : public std::enable_shared_from_this<DirectCodePoolAllocator> {
public:
    // Reclaimer callback: free up to `bytes_needed` bytes of unpinned/non-inflight entries.
    // Returns bytes freed; optionally adds count of evicted logical entries to `*out_evicted_entries`.
    using ReclaimFn = std::function<uint64_t(uint64_t bytes_needed, bool hard, uint64_t* out_evicted_entries)>;

    class ReclaimerGuard {
    public:
        ReclaimerGuard() = default;
        ReclaimerGuard(std::weak_ptr<DirectCodePoolAllocator> owner, uint64_t id) noexcept
            : owner_(std::move(owner)), id_(id) {}
        ~ReclaimerGuard() { reset(); }

        ReclaimerGuard(const ReclaimerGuard&) = delete;
        ReclaimerGuard& operator=(const ReclaimerGuard&) = delete;

        ReclaimerGuard(ReclaimerGuard&& o) noexcept : owner_(std::move(o.owner_)), id_(o.id_) {
            o.id_ = 0;
        }
        ReclaimerGuard& operator=(ReclaimerGuard&& o) noexcept {
            if (this != &o) {
                reset();
                owner_ = std::move(o.owner_);
                id_ = o.id_;
                o.id_ = 0;
            }
            return *this;
        }

        void reset() noexcept {
            if (id_ != 0) {
                if (auto sp = owner_.lock()) {
                    sp->unregister_reclaimer(id_);
                }
                owner_.reset();
                id_ = 0;
            }
        }

        explicit operator bool() const noexcept { return id_ != 0; }

    private:
        std::weak_ptr<DirectCodePoolAllocator> owner_;
        uint64_t id_ = 0;
    };

    explicit DirectCodePoolAllocator(CodePoolWatermarks wm = {});
    ~DirectCodePoolAllocator() = default;

    DirectCodePoolAllocator(const DirectCodePoolAllocator&) = delete;
    DirectCodePoolAllocator& operator=(const DirectCodePoolAllocator&) = delete;

    void set_watermarks(CodePoolWatermarks wm);
    CodePoolWatermarks watermarks() const noexcept;

    uint64_t register_reclaimer(std::string name, ReclaimFn fn);
    ReclaimerGuard register_reclaimer_guard(std::string name, ReclaimFn fn);
    void unregister_reclaimer(uint64_t id) noexcept;

    // Ensure room for `incoming_bytes` against soft/hard watermarks.
    // Fast path is a single lock-free atomic load when `used + incoming <= soft_bytes`.
    // Returns true iff `used + incoming <= hard_bytes` after any reclamation attempt.
    bool ensure_headroom(uint64_t incoming_bytes);

    void on_alloc(uint64_t bytes, bool is_plan = true) noexcept;
    void on_free(uint64_t bytes, bool is_plan = true) noexcept;

    CodePoolStats stats() const noexcept;
    uint64_t used_bytes() const noexcept { return used_bytes_.load(std::memory_order_acquire); }
    uint64_t peak_bytes() const noexcept { return peak_bytes_.load(std::memory_order_acquire); }
    uint64_t eviction_count() const noexcept { return total_evictions_.load(std::memory_order_acquire); }

private:
    struct ReclaimerEntry {
        uint64_t id = 0;
        std::string name;
        ReclaimFn fn;
    };

    std::atomic<uint64_t> soft_bytes_{65ull << 20};
    std::atomic<uint64_t> hard_bytes_{75ull << 20};
    std::atomic<uint64_t> target_bytes_{58ull << 20};

    std::atomic<uint64_t> used_bytes_{0};
    std::atomic<uint64_t> peak_bytes_{0};
    std::atomic<uint64_t> total_allocs_{0};
    std::atomic<uint64_t> total_frees_{0};
    std::atomic<uint64_t> soft_triggers_{0};
    std::atomic<uint64_t> hard_triggers_{0};
    std::atomic<uint64_t> total_evictions_{0};
    std::atomic<uint64_t> evicted_bytes_{0};
    std::atomic<uint64_t> live_plans_{0};

    mutable std::mutex mu_;
    uint64_t next_id_ = 1;
    std::vector<ReclaimerEntry> reclaimers_;
};

// Thread-safe LRU plan cache with RAII pin refcounting and optional in-flight predicate.
// Lock-ordering discipline: factory calls and evicted Entry destruction ALWAYS happen
// outside `state_->mu` to eliminate lock inversion and re-entrancy deadlocks.
template <typename Key, typename Entry, typename Hash = std::hash<Key>>
class PlanCache {
public:
    using InflightFn = std::function<bool(const Entry&)>;

private:
    struct Node {
        Key key;
        std::shared_ptr<Entry> value;
        uint64_t code_bytes = 0;
        uint32_t pin_count = 0;
    };

    using List = std::list<Node>;
    using Iter = typename List::iterator;

    struct State {
        mutable std::mutex mu;
        List lru;  // front = MRU, back = LRU
        std::unordered_map<Key, Iter, Hash> map;
        uint64_t total_bytes = 0;
        size_t pinned_entries = 0;
        InflightFn inflight_fn;

        void unpin(const Key& k) noexcept {
            std::lock_guard<std::mutex> lk(mu);
            auto it = map.find(k);
            if (it == map.end()) return;
            auto& node = *it->second;
            if (node.pin_count > 0u) {
                --node.pin_count;
                if (node.pin_count == 0u && pinned_entries > 0u) {
                    --pinned_entries;
                }
            }
        }
    };

public:
    class PinnedEntry {
    public:
        PinnedEntry() = default;
        PinnedEntry(std::shared_ptr<State> st, Key k, std::shared_ptr<Entry> val) noexcept
            : st_(std::move(st)), key_(std::move(k)), val_(std::move(val)), pinned_(val_ != nullptr) {}
        ~PinnedEntry() { release(); }

        PinnedEntry(const PinnedEntry&) = delete;
        PinnedEntry& operator=(const PinnedEntry&) = delete;

        PinnedEntry(PinnedEntry&& o) noexcept
            : st_(std::move(o.st_)), key_(std::move(o.key_)), val_(std::move(o.val_)), pinned_(o.pinned_) {
            o.pinned_ = false;
        }
        PinnedEntry& operator=(PinnedEntry&& o) noexcept {
            if (this != &o) {
                release();
                st_ = std::move(o.st_);
                key_ = std::move(o.key_);
                val_ = std::move(o.val_);
                pinned_ = o.pinned_;
                o.pinned_ = false;
            }
            return *this;
        }

        void release() noexcept {
            if (pinned_) {
                if (st_) st_->unpin(key_);
                pinned_ = false;
            }
            val_.reset();
            st_.reset();
        }

        Entry* get() const noexcept { return val_.get(); }
        Entry& operator*() const noexcept { return *val_; }
        Entry* operator->() const noexcept { return val_.get(); }
        explicit operator bool() const noexcept { return val_ != nullptr; }

    private:
        std::shared_ptr<State> st_;
        Key key_{};
        std::shared_ptr<Entry> val_;
        bool pinned_ = false;
    };

    PlanCache() : state_(std::make_shared<State>()) {}
    ~PlanCache() {
        reclaimer_.reset();
        std::vector<std::shared_ptr<Entry>> doomed;
        {
            std::lock_guard<std::mutex> lk(state_->mu);
            doomed.reserve(state_->lru.size());
            for (auto& n : state_->lru) doomed.push_back(std::move(n.value));
            state_->lru.clear();
            state_->map.clear();
            state_->total_bytes = 0;
            state_->pinned_entries = 0;
        }
        doomed.clear();
    }

    PlanCache(const PlanCache&) = delete;
    PlanCache& operator=(const PlanCache&) = delete;

    void set_inflight_predicate(InflightFn fn) {
        std::lock_guard<std::mutex> lk(state_->mu);
        state_->inflight_fn = std::move(fn);
    }

    void attach(std::shared_ptr<DirectCodePoolAllocator> alloc, std::string name) {
        reclaimer_.reset();
        if (!alloc) return;
        std::weak_ptr<State> wk = state_;
        reclaimer_ = alloc->register_reclaimer_guard(
            std::move(name),
            [wk](uint64_t bytes_needed, bool hard, uint64_t* out_evicted) -> uint64_t {
                auto st = wk.lock();
                if (!st) return 0ull;
                return evict_from_state(*st, bytes_needed, hard, out_evicted);
            });
    }

    PinnedEntry get_pinned(const Key& k) {
        std::lock_guard<std::mutex> lk(state_->mu);
        auto it = state_->map.find(k);
        if (it == state_->map.end()) return {};
        state_->lru.splice(state_->lru.begin(), state_->lru, it->second);
        auto& node = *it->second;
        if (node.pin_count == 0u) ++state_->pinned_entries;
        ++node.pin_count;
        return PinnedEntry(state_, k, node.value);
    }

    PinnedEntry insert_pinned(const Key& k, std::shared_ptr<Entry> val, uint64_t code_bytes) {
        if (!val) return {};
        std::shared_ptr<Entry> replaced;
        {
            std::lock_guard<std::mutex> lk(state_->mu);
            auto it = state_->map.find(k);
            if (it != state_->map.end()) {
                auto& existing = *it->second;
                state_->lru.splice(state_->lru.begin(), state_->lru, it->second);
                // Preserve pinned/in-flight entry rather than clobbering it.
                if (existing.pin_count > 0u ||
                    (state_->inflight_fn && existing.value && state_->inflight_fn(*existing.value))) {
                    if (existing.pin_count == 0u) ++state_->pinned_entries;
                    ++existing.pin_count;
                    return PinnedEntry(state_, k, existing.value);
                }
                if (state_->total_bytes >= existing.code_bytes) {
                    state_->total_bytes -= existing.code_bytes;
                } else {
                    state_->total_bytes = 0;
                }
                replaced = std::move(existing.value);
                existing.value = std::move(val);
                existing.code_bytes = code_bytes;
                existing.pin_count = 1u;
                ++state_->pinned_entries;
                state_->total_bytes += code_bytes;
                return PinnedEntry(state_, k, existing.value);
            }
            state_->lru.push_front(Node{k, std::move(val), code_bytes, 1u});
            auto lit = state_->lru.begin();
            state_->map.emplace(k, lit);
            ++state_->pinned_entries;
            state_->total_bytes += code_bytes;
            return PinnedEntry(state_, k, lit->value);
        }
        // `replaced` destroyed here after releasing `state_->mu`.
    }

    template <typename Factory>
    PinnedEntry get_or_create_pinned(const Key& k, Factory&& fn) {
        if (auto hit = get_pinned(k)) return hit;
        using Ret = std::invoke_result_t<Factory&>;
        std::shared_ptr<Entry> val;
        uint64_t bytes = 0;
        if constexpr (std::is_same_v<Ret, std::pair<std::shared_ptr<Entry>, uint64_t>>) {
            auto created = fn();
            val = std::move(created.first);
            bytes = created.second;
        } else {
            val = fn();
        }
        return insert_pinned(k, std::move(val), bytes);
    }

    uint64_t evict_bytes(uint64_t bytes_needed, bool hard, uint64_t* out_evicted_entries = nullptr) {
        return evict_from_state(*state_, bytes_needed, hard, out_evicted_entries);
    }

    void clear_unpinned() {
        std::vector<std::shared_ptr<Entry>> doomed;
        {
            std::lock_guard<std::mutex> lk(state_->mu);
            for (auto it = state_->lru.begin(); it != state_->lru.end();) {
                const bool busy = (it->pin_count > 0u) ||
                                  (state_->inflight_fn && it->value && state_->inflight_fn(*it->value));
                if (busy) {
                    ++it;
                    continue;
                }
                if (state_->total_bytes >= it->code_bytes) state_->total_bytes -= it->code_bytes;
                else state_->total_bytes = 0;
                doomed.push_back(std::move(it->value));
                state_->map.erase(it->key);
                it = state_->lru.erase(it);
            }
        }
        doomed.clear();
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(state_->mu);
        return state_->map.size();
    }

    uint64_t total_bytes() const {
        std::lock_guard<std::mutex> lk(state_->mu);
        return state_->total_bytes;
    }

    size_t pinned_count() const {
        std::lock_guard<std::mutex> lk(state_->mu);
        return state_->pinned_entries;
    }

private:
    static uint64_t evict_from_state(State& st, uint64_t bytes_needed, bool /*hard*/, uint64_t* out_evicted_entries) {
        std::vector<std::shared_ptr<Entry>> doomed;
        uint64_t freed = 0;
        uint64_t count = 0;
        {
            std::lock_guard<std::mutex> lk(st.mu);
            if (bytes_needed == 0 || st.lru.empty()) return 0ull;
            // Walk LRU tail -> head so oldest unpinned entries are evicted first.
            for (auto rit = st.lru.rbegin(); rit != st.lru.rend() && freed < bytes_needed;) {
                const bool busy = (rit->pin_count > 0u) ||
                                  (st.inflight_fn && rit->value && st.inflight_fn(*rit->value));
                if (busy) {
                    ++rit;
                    continue;
                }
                auto base_it = std::next(rit).base();
                const uint64_t b = base_it->code_bytes;
                freed += b;
                ++count;
                if (st.total_bytes >= b) st.total_bytes -= b;
                else st.total_bytes = 0;
                doomed.push_back(std::move(base_it->value));
                st.map.erase(base_it->key);
                auto erased_next = st.lru.erase(base_it);
                rit = std::make_reverse_iterator(erased_next);
            }
        }
        // Destroy evicted entries AFTER releasing `st.mu` to avoid lock inversion.
        doomed.clear();
        if (out_evicted_entries) *out_evicted_entries += count;
        return freed;
    }

    std::shared_ptr<State> state_;
    DirectCodePoolAllocator::ReclaimerGuard reclaimer_;
};

}  // namespace g2m
