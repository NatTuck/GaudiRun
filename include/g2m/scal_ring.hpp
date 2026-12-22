// Gaudi2 SCAL 64 KiB command-ring sliding window and stream-wide credit/wrap-around guard.
// Model-agnostic Layer 1 (g2m_runtime) header: zero dependencies on KV layouts or model engines.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace g2m {

// Phase 4B Hardening: SCAL 64 KiB command-ring sliding window guard.
// Tracks exact submitted-but-unawaited chunk byte lengths in FIFO order (+ optional prior caller-owned
// host_sob credits that arrive ahead of this call's chunks) so multi-chunk submitters NEVER overwrite live
// Scheduler ARC bytes in the 64 KiB ring AND gracefully flush an open chunk if dynamic mon_cfg misses cause
// cur_chunk + need_bytes + margin > kRingBudget.
struct ScalRingWindow {
    static constexpr uint32_t kRingSize = 65536u;
    static constexpr uint32_t kRingBudget = kRingSize - 512u;
    static constexpr uint32_t kSafetyMargin = 2048u;

    std::vector<uint32_t> flight;
    uint32_t flight_bytes = 0u;
    uint64_t prior_credits = 0u;

    explicit ScalRingWindow(uint64_t prior_host_credits = 0u) : prior_credits(prior_host_credits) {}

    bool empty() const noexcept { return flight.empty(); }
    size_t in_flight_count() const noexcept { return flight.size(); }

    void push_chunk(uint32_t chunk_bytes) {
        flight.push_back(chunk_bytes);
        flight_bytes += chunk_bytes;
    }

    template <class DrainFn>
    void drain_oldest(DrainFn&& drain_cb) {
        if (flight.empty()) return;
        if (prior_credits > 0u) {
            const uint64_t p = prior_credits;
            prior_credits = 0u;
            drain_cb(p);
        }
        drain_cb(1u);
        flight_bytes -= flight.front();
        flight.erase(flight.begin());
    }

    // Ensure at most `max_queued` submitted chunks remain unawaited before starting the next chunk.
    template <class DrainFn>
    void cap_in_flight(size_t max_queued, DrainFn&& drain_cb) {
        while (flight.size() > max_queued) {
            drain_oldest(drain_cb);
        }
    }

    // Ensure appending `need_bytes` (plus kSafetyMargin) into the open chunk [chunk_start_pi, pi)
    // neither exceeds kRingBudget in a single submission nor wraps onto any unawaited chunk in `flight`.
    // Returns updated `cur_chunk` (0 if the open chunk was flushed via `flush_open_cb`, else unchanged).
    template <class DrainFn, class FlushOpenFn>
    uint32_t ensure_room(uint32_t cur_chunk, uint32_t need_bytes, DrainFn&& drain_cb, FlushOpenFn&& flush_open_cb) {
        if (cur_chunk > 0u &&
            uint64_t(cur_chunk) + uint64_t(need_bytes) + uint64_t(kSafetyMargin) > uint64_t(kRingBudget)) {
            while (!flight.empty() && uint64_t(flight_bytes) + uint64_t(cur_chunk) + 128ull > uint64_t(kRingBudget)) {
                drain_oldest(drain_cb);
            }
            const uint32_t flushed = flush_open_cb();
            push_chunk(flushed);
            cur_chunk = 0u;
        }
        while (!flight.empty() &&
               uint64_t(flight_bytes) + uint64_t(cur_chunk) + uint64_t(need_bytes) + uint64_t(kSafetyMargin) >
                   uint64_t(kRingBudget)) {
            drain_oldest(drain_cb);
        }
        return cur_chunk;
    }

    template <class DrainFn>
    void drain_all(DrainFn&& drain_cb) {
        const uint64_t tot = prior_credits + uint64_t(flight.size());
        prior_credits = 0u;
        flight.clear();
        flight_bytes = 0u;
        if (tot > 0u) drain_cb(tot);
    }
};

// Phase 4B Hardening: Stream-wide SCAL 64 KiB command-ring tracker across ALL sync & async calls.
// Closes TWO structural gaps that a stack-local ScalRingWindow alone cannot cover:
//   (1) Cross-call wrap-around overwrite when consecutive async submissions collectively exceed kRingBudget
//       before the next wait_host_credits().
//   (2) Caller-owned host_sob credit hijacking when an internal sync helper runs while caller-owned host_sob
//       credits are still in flight.
struct ScalStreamRingTracker {
    static constexpr uint32_t kRingSize = 65536u;
    static constexpr uint32_t kRingBudget = kRingSize - 512u;
    static constexpr uint32_t kSafetyMargin = 2048u;

    struct Mark {
        uint64_t abs_ctr = 0u;  // cumulative emitted host_sob credit count at this barrier
        uint32_t pi_end = 0u;   // monotonic stream pi at/after which Scheduler ARC consumed prior bytes
    };

    uint32_t safe_ci = 0u;
    uint64_t emitted_credits = 0u;
    uint64_t awaited_credits = 0u;
    std::vector<Mark> marks;
    uint64_t cross_call_barriers = 0u;

    void reset(uint32_t cur_pi, uint64_t cur_req_ctr = 0u) {
        safe_ci = cur_pi;
        emitted_credits = cur_req_ctr;
        awaited_credits = cur_req_ctr;
        marks.clear();
    }

    uint64_t pending_credits() const noexcept {
        return (emitted_credits > awaited_credits) ? (emitted_credits - awaited_credits) : 0u;
    }

    uint32_t live_bytes(uint32_t cur_pi) const noexcept { return cur_pi - safe_ci; }

    void record_host_signal(uint32_t pi_end, uint64_t credits = 1u) {
        if (credits == 0u) return;
        emitted_credits += credits;
        marks.push_back({emitted_credits, pi_end});
    }

    void observe_hw_counter(uint64_t hw_ctr) {
        size_t done = 0;
        while (done < marks.size() && hw_ctr >= marks[done].abs_ctr) {
            if (int32_t(marks[done].pi_end - safe_ci) > 0) safe_ci = marks[done].pi_end;
            ++done;
        }
        if (done > 0) marks.erase(marks.begin(), marks.begin() + ptrdiff_t(done));
    }

    void on_wait_complete(uint64_t credits, uint64_t hw_ctr = 0u) {
        awaited_credits += credits;
        if (awaited_credits > emitted_credits) emitted_credits = awaited_credits;
        observe_hw_counter(hw_ctr > awaited_credits ? hw_ctr : awaited_credits);
    }

    uint64_t own_sync_target_ctr(uint64_t own_credits) const noexcept {
        const uint64_t normal_tgt = awaited_credits + own_credits;
        return (emitted_credits > normal_tgt) ? emitted_credits : normal_tgt;
    }

    template <class PollHwFn, class WaitHwCtrFn, class EmitBarrierFn>
    void ensure_room(uint32_t cur_pi, uint32_t need_bytes,
                     PollHwFn&& poll_hw_fn, WaitHwCtrFn&& wait_hw_ctr_fn,
                     EmitBarrierFn&& emit_barrier_fn) {
        auto needs_drain = [&]() -> bool {
            const uint32_t live = live_bytes(cur_pi);
            return live > 0u &&
                   (uint64_t(live) + uint64_t(need_bytes) + uint64_t(kSafetyMargin) > uint64_t(kRingBudget));
        };
        if (!needs_drain()) return;
        observe_hw_counter(poll_hw_fn());
        if (!needs_drain()) return;
        while (!marks.empty() && needs_drain()) {
            const uint64_t target = marks.front().abs_ctr;
            wait_hw_ctr_fn(target);
            const uint64_t now_ctr = poll_hw_fn();
            observe_hw_counter(now_ctr > target ? now_ctr : target);
        }
        if (!needs_drain()) return;
        if (pending_credits() > 0u) {
            const uint64_t tgt = emitted_credits;
            wait_hw_ctr_fn(tgt);
            const uint64_t now_ctr = poll_hw_fn();
            observe_hw_counter(now_ctr > tgt ? now_ctr : tgt);
        }
        if (!needs_drain()) return;
        const uint32_t post_pi = emit_barrier_fn();
        if (int32_t(post_pi - safe_ci) > 0) safe_ci = post_pi;
        ++cross_call_barriers;
    }
};

}  // namespace g2m
