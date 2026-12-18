// Phase 4A W1.3: Persistent NUMA-pinned thread pool inheriting the process CPU affinity mask
// (e.g. group A -> Node 0 / CPUs 0-63; group B -> Node 1 / CPUs 64-127).
// Hot-path dispatch uses a Dekker seq_cst handshake (0 mutex / 0 syscalls during bursts) and
// sleeps on a condition variable when idle (0% idle CPU), with RAII exception safety.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#if !defined(_WIN32)
#include <sched.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#endif

namespace g2m {

class NumaThreadPool {
public:
    using TaskFn = void (*)(void*, int, int);

    explicit NumaThreadPool(int forced_threads = 0) {
        int avail_cpus = int(std::thread::hardware_concurrency());
        if (avail_cpus <= 0) avail_cpus = 1;
#if !defined(_WIN32)
        cpu_set_t mask;
        CPU_ZERO(&mask);
        const bool have_mask = (::sched_getaffinity(0, sizeof(mask), &mask) == 0);
        if (have_mask) {
            const int cnt = CPU_COUNT(&mask);
            if (cnt > 0) avail_cpus = cnt;
        }
#endif
        if (forced_threads > 0) {
            num_threads_ = std::max(1, forced_threads);
        } else {
            // Phase 6 W3.1: 8 threads/rank on 64-core NUMA node (32 threads across 4 ranks = 1:1 physical cores;
            // 64 threads across 8 ranks on 128 CPUs); 1 thread if pinned to 1 CPU.
            num_threads_ = (avail_cpus <= 1) ? 1 : std::clamp(avail_cpus / 8, 2, 8);
        }
        workers_.reserve(size_t(std::max(0, num_threads_ - 1)));
        for (int ti = 1; ti < num_threads_; ++ti) {
            workers_.emplace_back([this, ti
#if !defined(_WIN32)
                                   , have_mask, mask
#endif
            ]() {
#if !defined(_WIN32)
                if (have_mask) {
                    (void)::sched_setaffinity(0, sizeof(mask), &mask);
                }
#endif
                uint64_t my_epoch = 0;
                for (;;) {
                    uint64_t cur = epoch_.load(std::memory_order_acquire);
                    if (cur == my_epoch) {
                        for (int spin = 0; spin < 800; ++spin) {
                            cpu_relax();
                            cur = epoch_.load(std::memory_order_acquire);
                            if (cur != my_epoch || stop_.load(std::memory_order_acquire)) break;
                        }
                    }
                    if (stop_.load(std::memory_order_acquire)) break;
                    if (cur == my_epoch) {
                        std::unique_lock<std::mutex> lk(mu_);
                        sleeping_.fetch_add(1, std::memory_order_seq_cst);
                        cv_work_.wait(lk, [&]() {
                            return epoch_.load(std::memory_order_seq_cst) != my_epoch ||
                                   stop_.load(std::memory_order_acquire);
                        });
                        sleeping_.fetch_sub(1, std::memory_order_seq_cst);
                        cur = epoch_.load(std::memory_order_acquire);
                    }
                    if (stop_.load(std::memory_order_acquire)) break;
                    my_epoch = cur;
                    if (task_fn_) {
                        try {
                            task_fn_(task_ctx_, ti, num_threads_);
                        } catch (...) {
                            std::lock_guard<std::mutex> elk(exc_mu_);
                            if (!worker_exc_) worker_exc_ = std::current_exception();
                        }
                    }
                    remaining_.fetch_sub(1, std::memory_order_release);
                }
            });
        }
    }

    ~NumaThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
        }
        cv_work_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    NumaThreadPool(const NumaThreadPool&) = delete;
    NumaThreadPool& operator=(const NumaThreadPool&) = delete;

    int num_threads() const { return num_threads_; }

    template <typename Fn>
    void run(Fn&& fn) {
        if (num_threads_ <= 1) {
            fn(0, 1);
            return;
        }
        using FnType = std::decay_t<Fn>;
        worker_exc_ = nullptr;
        task_ctx_ = const_cast<void*>(static_cast<const void*>(&fn));
        task_fn_ = [](void* ctx, int tid, int nt) {
            (*static_cast<const FnType*>(ctx))(tid, nt);
        };
        remaining_.store(num_threads_ - 1, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            {
                std::lock_guard<std::mutex> lk(mu_);
            }
            cv_work_.notify_all();
        }
        struct WaitGuard {
            NumaThreadPool* self;
            ~WaitGuard() {
                while (self->remaining_.load(std::memory_order_acquire) > 0) {
                    cpu_relax();
                }
                self->task_fn_ = nullptr;
                self->task_ctx_ = nullptr;
            }
        } wait_guard{this};

        std::exception_ptr main_exc;
        try {
            fn(0, num_threads_);
        } catch (...) {
            main_exc = std::current_exception();
        }
        // Ensure all workers finish before checking worker_exc_ or unwinding caller stack frame.
        while (remaining_.load(std::memory_order_acquire) > 0) {
            cpu_relax();
        }
        task_fn_ = nullptr;
        task_ctx_ = nullptr;
        if (main_exc) std::rethrow_exception(main_exc);
        if (worker_exc_) std::rethrow_exception(worker_exc_);
    }

private:
    static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
        _mm_pause();
#endif
    }

    int num_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::atomic<uint64_t> epoch_{0};
    std::atomic<int> remaining_{0};
    std::atomic<int> sleeping_{0};
    std::atomic<bool> stop_{false};
    TaskFn task_fn_ = nullptr;
    void* task_ctx_ = nullptr;
    std::mutex exc_mu_;
    std::exception_ptr worker_exc_;
};

}  // namespace g2m
