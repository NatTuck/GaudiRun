// SPDX-License-Identifier: Apache-2.0
// Layer 2: Unified multi-rank POSIX process supervisor (fork, signal, nonblocking reap, SIGKILL escalation).
#include "g2m/serving_supervisor.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace g2m {
namespace {

std::atomic<int> g_sup_sig_num{0};
std::atomic<int> g_sup_sig_count{0};

void sup_sig_handler(int sig) {
    int expected = 0;
    g_sup_sig_num.compare_exchange_strong(expected, sig, std::memory_order_release);
    g_sup_sig_count.fetch_add(1, std::memory_order_release);
}

void install_sup_signal(int sig) {
    struct sigaction sa{};
    sa.sa_handler = sup_sig_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    ::sigaction(sig, &sa, nullptr);
}

}  // namespace

int run_multi_rank_supervisor(int world_size, int shutdown_timeout_sec, const SupervisorHooks& hooks) {
    if (world_size <= 0 || !hooks.run_child) return 2;

    g_sup_sig_num.store(0, std::memory_order_release);
    g_sup_sig_count.store(0, std::memory_order_release);
    install_sup_signal(SIGINT);
    install_sup_signal(SIGTERM);

    std::fflush(stdout);
    std::fflush(stderr);

    std::vector<pid_t> pids;
    pids.reserve(size_t(world_size));
    for (int r = 0; r < world_size; ++r) {
        const pid_t pid = ::fork();
        if (pid < 0) {
            std::perror("fork");
            if (hooks.on_fork_failed) hooks.on_fork_failed();
            for (pid_t p : pids) {
                if (p > 0) ::kill(p, SIGTERM);
            }
            for (pid_t p : pids) {
                if (p > 0) {
                    while (::waitpid(p, nullptr, 0) < 0 && errno == EINTR) {}
                }
            }
            return 1;
        }
        if (pid == 0) {
            // Reset inherited parent signal handlers before running child entrypoint.
            std::signal(SIGINT, SIG_DFL);
            std::signal(SIGTERM, SIG_DFL);
            int rc = 1;
            try {
                rc = hooks.run_child(r);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "FATAL %s [child %d]: %s\n", hooks.log_prefix.c_str(), r, e.what());
                rc = 1;
            }
            ::_exit(rc);
        }
        pids.push_back(pid);
    }

    // All children exist and the parent's signal handlers are installed: let the caller arm any
    // parent-only background threads (e.g. the host table residency watchdog) from here on.
    if (hooks.on_after_fork) hooks.on_after_fork();

    std::vector<bool> reaped(size_t(world_size), false);
    int alive = world_size;
    int worst_rc = 0;
    bool shutdown_started = false;
    bool escalated_term = false;
    int last_escalated_sig_count = 1;
    bool forced_sigkill = false;
    std::chrono::steady_clock::time_point shutdown_tp{};
    const auto timeout_ms =
        std::chrono::milliseconds(int64_t(std::clamp(shutdown_timeout_sec, 1, 120)) * 1000LL);
    const auto escalate_ms =
        std::chrono::milliseconds(int64_t(double(timeout_ms.count()) * std::clamp(hooks.escalate_ratio, 0.2, 0.9)));

    while (alive > 0) {
        for (int r = 0; r < world_size; ++r) {
            if (reaped[size_t(r)]) continue;
            int st = 0;
            const pid_t wp = ::waitpid(pids[size_t(r)], &st, WNOHANG);
            if (wp > 0) {
                reaped[size_t(r)] = true;
                --alive;
                const int rc = WIFEXITED(st) ? WEXITSTATUS(st) : (128 + WTERMSIG(st));
                if (rc != 0 && worst_rc == 0) worst_rc = rc;
                const bool was_started = shutdown_started;
                if (hooks.on_child_exit) {
                    hooks.on_child_exit(r, rc, alive > 0, shutdown_started);
                } else if ((rc != 0 || r == 0) && !shutdown_started && alive > 0) {
                    shutdown_started = true;
                }
                if (r == 0 && alive > 0) {
                    shutdown_started = true;
                }
                if (shutdown_started && !was_started) {
                    shutdown_tp = std::chrono::steady_clock::now();
                    if (!reaped[0] && pids[0] > 0) {
                        ::kill(pids[0], SIGTERM);
                    } else if (alive > 0) {
                        // Rank 0 already exited while peers are still running: broadcast SIGTERM to peers.
                        escalated_term = true;
                        for (int pr = 0; pr < world_size; ++pr) {
                            if (reaped[size_t(pr)] || pids[size_t(pr)] <= 0) continue;
                            const bool send = hooks.on_escalate_sigterm
                                                  ? hooks.on_escalate_sigterm(pr, !reaped[0])
                                                  : true;
                            if (send) ::kill(pids[size_t(pr)], SIGTERM);
                        }
                    }
                }
            }
        }
        if (alive == 0) break;

        const int sig = g_sup_sig_num.load(std::memory_order_acquire);
        if (sig != 0 && !shutdown_started) {
            shutdown_started = true;
            shutdown_tp = std::chrono::steady_clock::now();
            if (hooks.on_signal) {
                hooks.on_signal(sig, !reaped[0]);
            }
            if (!reaped[0] && pids[0] > 0) ::kill(pids[0], SIGTERM);
        }

        if (shutdown_started) {
            const auto elapsed = std::chrono::steady_clock::now() - shutdown_tp;
            const int sig_cnt = g_sup_sig_count.load(std::memory_order_acquire);
            const bool timeout_escalate = (!escalated_term && elapsed >= escalate_ms);
            const bool signal_escalate = (sig_cnt > last_escalated_sig_count);
            if (timeout_escalate || signal_escalate) {
                escalated_term = true;
                if (sig_cnt > last_escalated_sig_count) last_escalated_sig_count = sig_cnt;
                for (int r = 0; r < world_size; ++r) {
                    if (reaped[size_t(r)] || pids[size_t(r)] <= 0) continue;
                    const bool send = hooks.on_escalate_sigterm
                                          ? hooks.on_escalate_sigterm(r, !reaped[0])
                                          : true;
                    if (send) ::kill(pids[size_t(r)], SIGTERM);
                }
            }
            if (elapsed >= timeout_ms) {
                std::fprintf(stderr,
                             "%s WARNING: %d child(ren) wedged past %ds shutdown timeout; escalating SIGKILL by PID\n",
                             hooks.log_prefix.c_str(), alive, shutdown_timeout_sec);
                for (int r = 0; r < world_size; ++r) {
                    if (!reaped[size_t(r)] && pids[size_t(r)] > 0) {
                        ::kill(pids[size_t(r)], SIGKILL);
                    }
                }
                for (int r = 0; r < world_size; ++r) {
                    if (reaped[size_t(r)]) continue;
                    int st = 0;
                    while (::waitpid(pids[size_t(r)], &st, 0) < 0 && errno == EINTR) {}
                    reaped[size_t(r)] = true;
                    --alive;
                    if (WIFSIGNALED(st)) {
                        forced_sigkill = true;
                    } else if (WIFEXITED(st) && WEXITSTATUS(st) != 0 && worst_rc == 0) {
                        worst_rc = WEXITSTATUS(st);
                    }
                }
                break;
            }
        }
        if (hooks.on_tick) hooks.on_tick();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    if (shutdown_started && hooks.on_done) {
        const double teardown_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - shutdown_tp).count();
        hooks.on_done(teardown_ms, forced_sigkill, worst_rc);
    }
    if (forced_sigkill) return 137;
    return worst_rc;
}

}  // namespace g2m
