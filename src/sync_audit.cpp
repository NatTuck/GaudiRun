#include "g2m/sync_audit.hpp"

#include <algorithm>
#include <sstream>

namespace g2m {

namespace {

std::string fmt_stage(const SyncStageDesc& st) {
    std::ostringstream os;
    os << "stage#" << st.stage_idx << (st.is_mme ? "(MME" : "(TPC")
       << ",mask=" << st.engine_mask << ",wait=" << st.wait_sob << "@" << st.wait_target
       << ",fence=" << st.fence_id << ")";
    return os.str();
}

} // namespace

SyncAuditReport audit_sync_stages(std::span<const SyncStageDesc> stages, const SyncPoolLimits& limits) {
    SyncAuditReport rep;
    rep.mme_mons_used = (limits.next_mme_mon >= limits.mme_mon_begin) ? (limits.next_mme_mon - limits.mme_mon_begin) : 0;
    rep.tpc_mons_used = (limits.next_tpc_mon >= limits.tpc_mon_begin) ? (limits.next_tpc_mon - limits.tpc_mon_begin) : 0;

    auto add_err = [&](const std::string& msg) {
        rep.ok = false;
        rep.errors.push_back(msg);
    };

    // 1. Monitor pool bounds (254 SOBs / 1413 SM2 monitors in chain mode)
    if (limits.next_mme_mon > limits.mme_mon_end) {
        std::ostringstream os;
        os << "MME monitor pool overflow: next=" << limits.next_mme_mon << " > limit=" << limits.mme_mon_end;
        add_err(os.str());
    }
    if (limits.next_tpc_mon > limits.tpc_mon_end) {
        std::ostringstream os;
        os << "TPC monitor pool overflow: next=" << limits.next_tpc_mon << " > limit=" << limits.tpc_mon_end;
        add_err(os.str());
    }
    if (limits.sob_off + limits.max_sob_used > limits.sob_pool_cap) {
        std::ostringstream os;
        os << "Private SOB pool overflow: sob_off(" << limits.sob_off << ") + used(" << limits.max_sob_used
           << ") > cap(" << limits.sob_pool_cap << ")";
        add_err(os.str());
    }
    if (limits.max_sob_used > limits.max_sob_per_plan) {
        std::ostringstream os;
        os << "Per-plan/lane SOB limit overflow: used=" << limits.max_sob_used
           << " > limit=" << limits.max_sob_per_plan;
        add_err(os.str());
    }

    // Collect active stages under opt_mask
    std::vector<const SyncStageDesc*> act;
    act.reserve(stages.size());
    bool has_gather_sig = false;
    bool has_dyn_mme = false;
    for (const auto& st : stages) {
        if (st.opt_id >= 0 && ((limits.opt_mask >> st.opt_id) & 1ull) == 0) continue;
        act.push_back(&st);
        if (st.is_dyn_mme) has_dyn_mme = true;
        for (const auto& ev : st.sigs) {
            if (ev.sob_rel == -2) has_gather_sig = true;
            if (ev.sob_rel >= 0) rep.peak_sob_rel = std::max(rep.peak_sob_rel, uint32_t(ev.sob_rel) + 1u);
        }
        if (st.wait_sob >= 0) rep.peak_sob_rel = std::max(rep.peak_sob_rel, uint32_t(st.wait_sob) + 1u);
    }

    if (limits.host_credits == 0 && limits.dyn_host_credits == 0 && !has_gather_sig && !has_dyn_mme) {
        add_err("Unpaired completion: plan has no stage signaling completion SOB or gather SOB");
    }

    const size_t n = act.size();
    if (n == 0) return rep;

    // Track cumulative credits per private SOB and producer list per SOB
    const uint32_t max_sob_track = std::max(limits.max_sob_used, rep.peak_sob_rel);
    struct ProdRec {
        size_t act_idx;
        uint32_t cum_after;
        bool is_dyn;
    };
    std::vector<std::vector<ProdRec>> producers(max_sob_track);
    std::vector<uint32_t> total_static_credits(max_sob_track, 0);
    std::vector<bool> sob_has_dyn_prod(max_sob_track, false);
    std::vector<bool> sob_waited(max_sob_track, false);

    // Build prior producer snapshot per active stage (stages strictly before i + all later if cross-engine)
    for (size_t i = 0; i < n; ++i) {
        const auto& st = *act[i];
        if (st.wait_sob >= 0) {
            const uint32_t s = uint32_t(st.wait_sob);
            if (s >= limits.max_sob_per_plan || limits.sob_off + s >= limits.sob_pool_cap) {
                add_err(fmt_stage(st) + " waits on out-of-range SOB " + std::to_string(st.wait_sob));
            } else {
                sob_waited[s] = true;
            }
            if (st.fence_id != 2u && st.fence_id != 3u) {
                add_err(fmt_stage(st) + " uses invalid fence_id " + std::to_string(st.fence_id));
            }
            const uint32_t mon_end = st.mon_first + (st.is_mme ? 2u : 24u);
            if (st.is_mme && (st.mon_first < limits.mme_mon_begin || mon_end > limits.mme_mon_end)) {
                add_err(fmt_stage(st) + " MME monitor range out of bounds");
            }
            if (!st.is_mme && (st.mon_first < limits.tpc_mon_begin || mon_end > limits.tpc_mon_end)) {
                add_err(fmt_stage(st) + " TPC monitor range out of bounds");
            }
        }
        for (const auto& ev : st.sigs) {
            if (ev.sob_rel >= 0) {
                const uint32_t s = uint32_t(ev.sob_rel);
                if (s >= limits.max_sob_per_plan || limits.sob_off + s >= limits.sob_pool_cap) {
                    add_err(fmt_stage(st) + " signals out-of-range SOB " + std::to_string(ev.sob_rel));
                } else {
                    total_static_credits[s] += ev.credits;
                    if (st.is_dyn_mme) sob_has_dyn_prod[s] = true;
                    producers[s].push_back({i, total_static_credits[s], st.is_dyn_mme});
                }
            }
        }
    }

    // 2. Check barrier pairing & credit sufficiency, and determine producer sets P(i) for wait stages
    std::vector<std::vector<size_t>> wait_prods(n);
    std::vector<uint32_t> prior_static_credits(n, 0);
    std::vector<bool> prior_has_dyn(n, false);
    for (size_t i = 0; i < n; ++i) {
        const auto& st = *act[i];
        if (st.wait_sob < 0 || uint32_t(st.wait_sob) >= max_sob_track) continue;
        const uint32_t s = uint32_t(st.wait_sob);
        const auto& plist = producers[s];
        if (plist.empty()) {
            add_err(fmt_stage(st) + " unpaired barrier: wait_sob=" + std::to_string(s) + " has 0 producers");
            continue;
        }
        uint32_t prior_sum = 0;
        bool has_dyn_prior = false;
        bool has_self_sig = false;
        for (const auto& pr : plist) {
            if (pr.act_idx == i) has_self_sig = true;
            if (pr.act_idx < i) {
                prior_sum = pr.cum_after;
                if (pr.is_dyn) has_dyn_prior = true;
            }
        }
        prior_static_credits[i] = prior_sum;
        prior_has_dyn[i] = has_dyn_prior;
        if (!st.is_dyn_wait) {
            if (st.wait_target == 0) {
                add_err(fmt_stage(st) + " static wait_target == 0 with wait_sob=" + std::to_string(s));
            } else if (!sob_has_dyn_prod[s] && total_static_credits[s] < st.wait_target) {
                std::ostringstream os;
                os << fmt_stage(st) << " under-credited barrier: wait_target=" << st.wait_target
                   << " > total produced credits=" << total_static_credits[s] << " on SOB " << s;
                add_err(os.str());
            } else if (has_self_sig && !has_dyn_prior && prior_sum < st.wait_target) {
                add_err(fmt_stage(st) + " self-deadlock: waits on SOB " + std::to_string(s) + " it signals without sufficient prior credits");
            }
        }
        // Completing producers: prior producers up to wait_target (or all prior producers when dyn)
        for (const auto& pr : plist) {
            if (pr.act_idx >= i) continue;
            wait_prods[i].push_back(pr.act_idx);
            if (!st.is_dyn_wait && !has_dyn_prior && pr.cum_after >= st.wait_target) break;
        }
        if (wait_prods[i].empty()) {
            // Producer submitted later on another queue (only possible if not same-engine deadlock)
            for (const auto& pr : plist) {
                if (pr.act_idx == i) continue;
                wait_prods[i].push_back(pr.act_idx);
            }
        }
    }

    // Warn (non-fatal) on orphan private SOBs signaled but never waited on (useful diagnostic)
    for (uint32_t s = 0; s < max_sob_track; ++s) {
        if (!producers[s].empty() && !sob_waited[s]) {
            rep.warnings.push_back("Orphan private SOB " + std::to_string(s) + " signaled with 0 waiters");
        }
    }

    // 3. Causal DAG reachability over start/end events to detect monitor/fence credit-stealing races
    // Node 2*i = stage i fence/start, 2*i + 1 = stage i signal/end.
    const size_t V = 2 * n;
    std::vector<std::vector<size_t>> adj(V);
    for (size_t i = 0; i < n; ++i) {
        adj[2 * i].push_back(2 * i + 1); // start_i -> end_i
        for (size_t p : wait_prods[i]) {
            adj[2 * p + 1].push_back(2 * i); // producer end_p -> consumer start_i
        }
    }
    // Same-engine FIFO ordering
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            if (act[i]->is_mme != act[j]->is_mme) continue;
            if (act[i]->is_mme) {
                // Separate MME engines (MME0 vs MME2) only serialize when engine masks overlap!
                if ((act[i]->engine_mask & act[j]->engine_mask) != 0) {
                    adj[2 * i + 1].push_back(2 * j);     // serialized MME queue on overlapping engine(s)
                    adj[2 * i + 1].push_back(2 * j + 1);
                }
            } else {
                // All TPC stages start on core 0 FIFO; all cores 0..mi-1 also overlap j when mi <= mj
                adj[2 * i].push_back(2 * j);
                if (act[i]->engine_mask <= act[j]->engine_mask) {
                    adj[2 * i + 1].push_back(2 * j + 1);
                }
            }
        }
    }

    // Check cycle (deadlock!) & compute transitive reachability via DFS/BFS per node
    // Size V is typically <= 200 per plan so simple O(V * (V + E)) reachability takes microseconds.
    std::vector<std::vector<uint8_t>> reach(V, std::vector<uint8_t>(V, 0));
    std::vector<size_t> stack;
    for (size_t src = 0; src < V; ++src) {
        stack.clear();
        for (size_t nxt : adj[src]) {
            if (!reach[src][nxt]) {
                reach[src][nxt] = 1;
                stack.push_back(nxt);
            }
        }
        while (!stack.empty()) {
            const size_t u = stack.back();
            stack.pop_back();
            for (size_t v : adj[u]) {
                if (!reach[src][v]) {
                    reach[src][v] = 1;
                    stack.push_back(v);
                }
            }
        }
        if (reach[src][src]) {
            const size_t st_i = src / 2;
            add_err("Causal barrier cycle / deadlock involving " + fmt_stage(*act[st_i]));
            break;
        }
    }

    // 4. Fence credit-stealing race check:
    // If stage a < b on the SAME engine group both wait (wait_sob >= 0) using the SAME fence_id:
    // monitor M_b must NOT be able to increment engine fence[fence_id] before M_a has completed.
    // Sufficient safe conditions:
    //  (1) Same wait_sob & monotonic static target >= a.wait_target (SOB crosses a before or with b)
    //  (2) For ALL completing producers pa of a, and at least one completing producer qb of b:
    //      pa == qb || end_pa ->* end_qb  (or start_a ->* end_qb, meaning b's producer waits on a!)
    // Also check all minimal completing producers of b: b cannot finish strictly before a's producers!
    for (size_t a = 0; a < n; ++a) {
        if (act[a]->wait_sob < 0 || wait_prods[a].empty()) continue;
        for (size_t b = a + 1; b < n; ++b) {
            if (act[b]->is_mme != act[a]->is_mme) continue;
            if (act[b]->wait_sob < 0 || wait_prods[b].empty()) continue;
            if (act[a]->fence_id != act[b]->fence_id) continue;

            if (act[a]->wait_sob == act[b]->wait_sob &&
                !act[a]->is_dyn_wait && !act[b]->is_dyn_wait &&
                act[b]->wait_target >= act[a]->wait_target) {
                continue;
            }

            // Is there a causal guarantee that every producer of `a` finishes no later than `b`'s last producer?
            bool a_must_ready_before_b = true;
            const size_t qb_last = wait_prods[b].back();
            for (size_t pa : wait_prods[a]) {
                const bool pa_le_qb = (pa == qb_last) || (reach[2 * pa + 1][2 * qb_last + 1] != 0);
                const bool a_precedes_qb = (reach[2 * a][2 * qb_last + 1] != 0);
                if (!pa_le_qb && !a_precedes_qb) {
                    a_must_ready_before_b = false;
                    break;
                }
            }
            if (!a_must_ready_before_b) {
                std::ostringstream os;
                os << "Fence credit-stealing race: " << fmt_stage(*act[a]) << " and later "
                   << fmt_stage(*act[b]) << " share engine queue + fence_id=" << act[a]->fence_id
                   << " without causal ordering between producers (use distinct fence_id e.g. override_fence=2)";
                add_err(os.str());
            }
        }
    }

    return rep;
}

} // namespace g2m
