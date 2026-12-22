#include "g2m/sync_audit.hpp"

#include <cstdio>
#include <string>
#include <vector>

using g2m::SyncAuditReport;
using g2m::SyncPoolLimits;
using g2m::SyncSigEvent;
using g2m::SyncStageDesc;
using g2m::audit_sync_stages;

namespace {

int g_fail = 0;

void expect(bool cond, const char* name, const SyncAuditReport* rep = nullptr) {
    if (cond) {
        std::printf("[PASS] %s\n", name);
        return;
    }
    ++g_fail;
    std::printf("[FAIL] %s\n", name);
    if (rep) {
        for (const auto& e : rep->errors) std::printf("   err: %s\n", e.c_str());
    }
}

bool has_err_substr(const SyncAuditReport& rep, const std::string& sub) {
    for (const auto& e : rep.errors) {
        if (e.find(sub) != std::string::npos) return true;
    }
    return false;
}

SyncPoolLimits default_limits() {
    SyncPoolLimits l;
    l.sob_off = 0;
    l.sob_pool_cap = 254;
    l.max_sob_per_plan = 254;
    l.mme_mon_begin = 0;
    l.mme_mon_end = 112;
    l.tpc_mon_begin = 112;
    l.tpc_mon_end = 1413;
    l.next_mme_mon = 0;
    l.next_tpc_mon = 112;
    l.host_credits = 24;
    return l;
}

} // namespace

int main() {
    // 1. Valid multi-stage MME <-> TPC chain + dual-producer SOB join
    {
        auto lim = default_limits();
        lim.next_mme_mon = 2;
        lim.next_tpc_mon = 112 + 48;
        lim.max_sob_used = 3;
        std::vector<SyncStageDesc> st = {
            {0, true,  3, -1, 0, false, false, 3, 0,   -1, {{0, 2}}},
            {1, false, 24, 0, 2, false, false, 3, 112, -1, {{1, 24}}},
            {2, false, 1, -1, 0, false, false, 3, 0,   -1, {{1, 1}}},   // no wait -> no fence needed
            {3, true,  3,  1, 25,false, false, 3, 0,   -1, {{2, 4}}},
            {4, false, 24, 2, 4, false, false, 3, 136, -1, {{-1, 24}}},
        };
        const auto rep = audit_sync_stages(st, lim);
        expect(rep.ok, "valid_mme_tpc_join_chain", &rep);
    }

    // 2. Valid parallel MME stages (same queue) feeding swa & swb in matching FIFO order
    {
        auto lim = default_limits();
        lim.next_mme_mon = 4;
        lim.next_tpc_mon = 112 + 72;
        lim.max_sob_used = 5;
        std::vector<SyncStageDesc> st = {
            {0, true,  3, -1, 0, false, true, 3, 0,   -1, {{0, 0}}},
            {1, true,  3, -1, 0, false, true, 3, 0,   -1, {{1, 0}}},
            {2, false, 24, 0, 1, true,  false,3, 112, -1, {{2, 24}}},
            {3, false, 24, 1, 1, true,  false,3, 136, -1, {{3, 24}}},
            {4, true,  3,  2, 1, true,  true, 3, 0,   -1, {{4, 0}}},
            {5, true,  3,  3, 1, true,  true, 3, 2,   -1, {{4, 0}}},
            {6, false, 24, 4, 1, true,  false,3, 160, -1, {{-1, 24}}},
        };
        const auto rep = audit_sync_stages(st, lim);
        expect(rep.ok, "valid_pipelined_dyn_mme_moe", &rep);
    }

    // 3. Reject SOB pool overflow (> 254 in SM2 chain mode)
    {
        auto lim = default_limits();
        lim.max_sob_used = 255;
        std::vector<SyncStageDesc> st = {
            {0, false, 24, -1, 0, false, false, 3, 112, -1, {{254, 24}}},
            {1, false, 24, 254, 24, false, false, 3, 112, -1, {{-1, 24}}},
        };
        lim.next_tpc_mon = 112 + 24;
        const auto rep = audit_sync_stages(st, lim);
        expect(!rep.ok && has_err_substr(rep, "Private SOB pool overflow"), "reject_sob_gt_254", &rep);
    }

    // 4. Reject Monitor pool overflow (> 1413 SM2 chain monitors)
    {
        auto lim = default_limits();
        lim.next_tpc_mon = 1414;
        std::vector<SyncStageDesc> st = {
            {0, false, 24, -1, 0, false, false, 3, 112, -1, {{-1, 24}}},
        };
        const auto rep = audit_sync_stages(st, lim);
        expect(!rep.ok && has_err_substr(rep, "TPC monitor pool overflow"), "reject_mon_gt_1413", &rep);
    }

    // 5. Reject unpaired / under-credited barrier
    {
        auto lim = default_limits();
        lim.max_sob_used = 2;
        lim.next_tpc_mon = 112 + 24;
        std::vector<SyncStageDesc> st = {
            {0, true,  3, -1, 0, false, false, 3, 0, -1, {{0, 2}}},
            {1, false, 24, 0, 4, false, false, 3, 112, -1, {{-1, 24}}}, // needs 4, only 2 produced!
        };
        const auto rep = audit_sync_stages(st, lim);
        expect(!rep.ok && has_err_substr(rep, "under-credited barrier"), "reject_under_credited_barrier", &rep);

        std::vector<SyncStageDesc> st_zero = {
            {0, false, 24, 1, 1, false, false, 3, 112, -1, {{-1, 24}}}, // sob 1 has 0 producers!
        };
        const auto rep0 = audit_sync_stages(st_zero, lim);
        expect(!rep0.ok && has_err_substr(rep0, "unpaired barrier"), "reject_unpaired_zero_prod", &rep0);
    }

    // 6. Reject tpc_fence credit-stealing race (inverted consumer order on same fence_id) & accept override_fence=2
    {
        auto lim = default_limits();
        lim.max_sob_used = 2;
        lim.next_tpc_mon = 112 + 48;
        std::vector<SyncStageDesc> st_race = {
            {0, true,  3, -1, 0, false, false, 3, 0,   -1, {{1, 2}}}, // MME0 -> sob 1 FIRST
            {1, true,  3, -1, 0, false, false, 3, 0,   -1, {{0, 2}}}, // MME1 -> sob 0 SECOND
            {2, false, 24, 0, 2, false, false, 3, 112, -1, {{-1, 24}}}, // TPC_a waits sob 0 on fence 3
            {3, false, 24, 1, 2, false, false, 3, 136, -1, {{-1, 24}}}, // TPC_b waits sob 1 on SAME fence 3 -> STEALS!
        };
        const auto rep_race = audit_sync_stages(st_race, lim);
        expect(!rep_race.ok && has_err_substr(rep_race, "Fence credit-stealing race"), "reject_tpc_fence_race", &rep_race);

        st_race[2].fence_id = 2; // distinct override_fence=2 on TPC_a eliminates race!
        const auto rep_fixed = audit_sync_stages(st_race, lim);
        expect(rep_fixed.ok, "accept_override_fence2_fixes_race", &rep_fixed);
    }

    // 7. Reject disjoint MME engines (MME0 vs MME2) racing on TPC consumers with same fence_id
    {
        auto lim = default_limits();
        lim.max_sob_used = 2;
        lim.next_tpc_mon = 112 + 48;
        std::vector<SyncStageDesc> st_disj = {
            {0, true,  1, -1, 0, false, false, 3, 0,   -1, {{0, 1}}}, // MME0 only
            {1, true,  2, -1, 0, false, false, 3, 0,   -1, {{1, 1}}}, // MME2 only -> can finish before MME0!
            {2, false, 24, 0, 1, false, false, 3, 112, -1, {{-1, 24}}},
            {3, false, 24, 1, 1, false, false, 3, 136, -1, {{-1, 24}}},
        };
        const auto rep_disj = audit_sync_stages(st_disj, lim);
        expect(!rep_disj.ok && has_err_substr(rep_disj, "Fence credit-stealing race"), "reject_disjoint_mme_fence_race", &rep_disj);
    }

    // 8. Phase 4B W2 (#3): 8-tile 3-stage ping-pong DP MME Indexer (U -> M -> R, <=16 SOB, opt_mask 1..8 & ~0ull)
    {
        constexpr int kN = 8;
        constexpr uint32_t kCm = 4;
        for (int flex = 0; flex <= 1; ++flex) {
            auto lim = default_limits();
            lim.max_sob_used = 2 * kN;  // exact 16 SOBs
            uint32_t m_mon = 0;
            uint32_t t_mon = 112;
            uint32_t sid = 0;
            std::vector<SyncStageDesc> st;
            auto add_u = [&](int ti) {
                st.push_back({sid++, false, 24, -1, 0, false, false, 3, 0, flex ? ti : -1, {{2 * ti, 24}}});
            };
            auto add_m = [&](int ti) {
                const uint32_t wt = (ti < 2) ? 24u : 48u;
                const uint32_t bf = (ti & 1) ? 2u : 3u;
                st.push_back({sid++, true, 3, 2 * ti, wt, false, false, bf, m_mon, flex ? ti : -1, {{2 * ti + 1, kCm}}});
                m_mon += 2;
            };
            auto add_r = [&](int ti) {
                const uint32_t bf = (ti & 1) ? 2u : 3u;
                if (ti < kN - 2) {
                    st.push_back({sid++, false, 24, 2 * ti + 1, kCm, false, false, bf, t_mon, flex ? (kN + ti) : -1,
                                  {{2 * (ti + 2), 24}}});
                    t_mon += 24;
                    if (flex) {
                        st.push_back({sid++, false, 24, 2 * ti + 1, kCm, false, false, bf, t_mon, 2 * kN + ti, {{-1, 24}}});
                        t_mon += 24;
                    }
                } else {
                    st.push_back({sid++, false, 24, 2 * ti + 1, kCm, false, false, bf, t_mon, flex ? ti : -1, {{-1, 24}}});
                    t_mon += 24;
                }
            };
            add_u(0); add_m(0);
            add_u(1); add_m(1);
            for (int ti = 2; ti < kN; ++ti) { add_r(ti - 2); add_u(ti); add_m(ti); }
            add_r(kN - 2);
            add_r(kN - 1);
            lim.next_mme_mon = m_mon;
            lim.next_tpc_mon = t_mon;
            lim.host_credits = flex ? (8u * 24u) : (2u * 24u);

            // Prepare-time full mask (~0ull)
            lim.opt_mask = ~uint64_t(0);
            const auto rep_all = audit_sync_stages(st, lim);
            expect(rep_all.ok && rep_all.peak_sob_rel <= 16u,
                   flex ? "dp_mme_idx_8tile_flex_all_mask" : "dp_mme_idx_8tile_full_all_mask", &rep_all);
            if (flex) {
                for (int nt = 1; nt <= kN; ++nt) {
                    uint64_t mask = (1ull << nt) - 1ull;
                    const int nlim = (nt < 6) ? nt : 6;
                    for (int ti = 0; ti < nlim; ++ti) {
                        if (ti + 2 < nt) mask |= (1ull << (kN + ti));
                        else             mask |= (1ull << (2 * kN + ti));
                    }
                    lim.opt_mask = mask;
                    const auto rep_nt = audit_sync_stages(st, lim);
                    const std::string lbl = "dp_mme_idx_8tile_flex_nt" + std::to_string(nt);
                    expect(rep_nt.ok && rep_nt.peak_sob_rel <= 16u, lbl.c_str(), &rep_nt);
                }
            }
        }
    }

    // 9. Phase 4B Hardening: 4-stage pipelined HBM FP8 dyn_moe_exec_pipe parity-isolated fences (3 vs 2)
    {
        auto lim = default_limits();
        lim.next_mme_mon = 4;
        lim.next_tpc_mon = 112 + 72;
        lim.max_sob_used = 5;
        std::vector<SyncStageDesc> st = {
            {0, true,  3, -1, 0, false, true,  3, 0,   -1, {{0, 0}}},
            {1, true,  3, -1, 0, false, true,  2, 0,   -1, {{1, 0}}},
            {2, false, 24, 0, 1, true,  false, 3, 112, -1, {{2, 24}}},
            {3, false, 24, 1, 1, true,  false, 2, 136, -1, {{3, 24}}},
            {4, true,  3,  2, 1, true,  true,  3, 0,   -1, {{4, 0}}},
            {5, true,  3,  3, 1, true,  true,  2, 2,   -1, {{4, 0}}},
            {6, false, 24, 4, 1, true,  false, 3, 160, -1, {{-1, 24}}},
        };
        const auto rep = audit_sync_stages(st, lim);
        expect(rep.ok && rep.peak_sob_rel == 5u, "dyn_moe_exec_pipe_parity_isolated_3_2", &rep);
    }

    // 10. Phase 4B Hardening: dp_shared_sram_w13_core (48e) & dp_shared_sram_w2 (24p) parity-isolated fences (3 vs 2)
    {
        // A) dp_shared_sram_w13_core: 48 experts, alternating buf=k&1 -> fence=(buf?2:3), opt_mask n_c in {1,2,3,24,47,48}
        {
            constexpr uint32_t kE = 48u;
            auto lim = default_limits();
            lim.max_sob_used = 95u;  // 0..47 deq, 48..93 mme, 94 tail
            uint32_t m_mon = 0, t_mon = 112, sid = 0;
            std::vector<SyncStageDesc> st;
            for (uint32_t k = 0; k < kE; ++k) {
                const uint32_t f_buf = (k & 1u) ? 2u : 3u;
                const int s_deq = int(k);
                const int s_mme = (k + 2u < kE) ? int(48u + k) : 94;
                const int w_deq = (k < 2u) ? -1 : int(48u + (k - 2u));
                st.push_back({sid++, false, 24, w_deq, (w_deq >= 0 ? 2u : 0u), (w_deq >= 0), false, f_buf,
                              (w_deq >= 0 ? t_mon : 0u), int(k), {{s_deq, 24}}});
                if (w_deq >= 0) t_mon += 24u;
                st.push_back({sid++, true, 3, s_deq, 24u, false, true, f_buf, m_mon, int(k), {{s_mme, 0}}});
                m_mon += 2u;
            }
            lim.next_mme_mon = m_mon;
            lim.next_tpc_mon = t_mon;
            lim.host_credits = 0;
            lim.dyn_host_credits = 4;
            lim.opt_mask = ~uint64_t(0);
            const auto rep_all = audit_sync_stages(st, lim);
            expect(rep_all.ok && rep_all.peak_sob_rel <= 95u && lim.next_mme_mon == 96u && lim.next_tpc_mon == 112u + 46u * 24u,
                   "dp_shared_sram_w13_core_48e_all_mask_parity_3_2", &rep_all);
            for (uint32_t nc : {1u, 2u, 3u, 24u, 47u, 48u}) {
                lim.opt_mask = (1ull << nc) - 1ull;
                const auto rep_nc = audit_sync_stages(st, lim);
                const std::string lbl = "dp_shared_sram_w13_core_parity_3_2_nc" + std::to_string(nc);
                expect(rep_nc.ok, lbl.c_str(), &rep_nc);
            }
        }
        // B) dp_shared_sram_w2: 24 pairs, alternating buf=p&1 -> fence=(buf?2:3), opt_mask n_pairs in {1,2,3,12,23,24}
        {
            constexpr uint32_t kP = 24u;
            auto lim = default_limits();
            lim.max_sob_used = 46u;  // 0..23 deq2, 24..45 mme2
            uint32_t m_mon = 0, t_mon = 112, sid = 0;
            std::vector<SyncStageDesc> st;
            for (uint32_t p = 0; p < kP; ++p) {
                const uint32_t f_buf = (p & 1u) ? 2u : 3u;
                const int s_deq = int(p);
                const int s_mme = (p + 2u < kP) ? int(24u + p) : 45;
                const int w_deq = (p < 2u) ? -1 : int(24u + (p - 2u));
                st.push_back({sid++, false, 24, w_deq, (w_deq >= 0 ? 2u : 0u), (w_deq >= 0), false, f_buf,
                              (w_deq >= 0 ? t_mon : 0u), int(p), {{s_deq, 24}}});
                if (w_deq >= 0) t_mon += 24u;
                st.push_back({sid++, true, 3, s_deq, 24u, false, true, f_buf, m_mon, int(p), {{s_mme, 0}}});
                m_mon += 2u;
            }
            lim.next_mme_mon = m_mon;
            lim.next_tpc_mon = t_mon;
            lim.host_credits = 0;
            lim.dyn_host_credits = 4;
            lim.opt_mask = ~uint64_t(0);
            const auto rep_all = audit_sync_stages(st, lim);
            expect(rep_all.ok && rep_all.peak_sob_rel <= 46u, "dp_shared_sram_w2_24p_all_mask_parity_3_2", &rep_all);
            for (uint32_t np : {1u, 2u, 3u, 12u, 23u, 24u}) {
                lim.opt_mask = (1ull << np) - 1ull;
                const auto rep_np = audit_sync_stages(st, lim);
                const std::string lbl = "dp_shared_sram_w2_parity_3_2_np" + std::to_string(np);
                expect(rep_np.ok, lbl.c_str(), &rep_np);
            }
        }
    }

    // 11. Phase 4B Hardening: idx_mme_t6_64k 16-tile parity-isolated (3 vs 2) DAG audit across n_tiles=1..16
    {
        auto lim = default_limits();
        lim.max_sob_used = 30u;
        uint32_t m_mon = 0u, t_mon = 112u, sid = 0u;
        int next_sob = 0;
        int s_m[16], s_r[14];
        std::vector<SyncStageDesc> st;
        for (int ti = 0; ti < 16; ++ti) {
            const uint32_t f_buf = (ti & 1) ? 2u : 3u;
            s_m[ti] = next_sob++;
            const int w_mme = (ti < 2) ? -1 : s_r[ti - 2];
            st.push_back({sid++, true, 3, w_mme, (w_mme >= 0 ? 24u : 0u), false, false, f_buf,
                          (w_mme >= 0 ? m_mon : 0u), ti, {{s_m[ti], 2}}});
            if (w_mme >= 0) m_mon += 2u;
            if (ti < 14) {
                s_r[ti] = next_sob++;
                st.push_back({sid++, false, 24, s_m[ti], 2u, false, false, f_buf, t_mon, 16 + ti, {{s_r[ti], 24}}});
                t_mon += 24u;
                st.push_back({sid++, false, 24, s_m[ti], 2u, false, false, f_buf, t_mon, 32 + ti, {{-1, 24}}});
                t_mon += 24u;
            } else {
                st.push_back({sid++, false, 24, s_m[ti], 2u, false, false, f_buf, t_mon, ti, {{-1, 24}}});
                t_mon += 24u;
            }
        }
        lim.next_mme_mon = m_mon;
        lim.next_tpc_mon = t_mon;
        for (uint32_t n_tiles : {1u, 2u, 3u, 8u, 15u, 16u}) {
            uint64_t mask = (1ull << n_tiles) - 1ull;
            const uint32_t cap = (n_tiles < 14u) ? n_tiles : 14u;
            for (uint32_t ti = 0; ti < cap; ++ti) {
                if (ti + 2u < n_tiles) mask |= (1ull << (16u + ti));
                else                   mask |= (1ull << (32u + ti));
            }
            lim.opt_mask = mask;
            const auto rep = audit_sync_stages(st, lim);
            const std::string lbl = "idx_mme_t6_64k_parity_3_2_nt" + std::to_string(n_tiles);
            expect(rep.ok && rep.peak_sob_rel <= 30u, lbl.c_str(), &rep);
        }
    }

    // 12. Phase 4B Hardening: build_pf_idx_mme 16-wave & 32-wave 4-SOB parity-isolated (3 vs 2) DAG audit
    for (uint32_t nw : {16u, 32u}) {
        auto lim = default_limits();
        lim.max_sob_used = 4u;
        uint32_t m_mon = 0u, t_mon = 112u, sid = 0u;
        const int sob_m[2] = {0, 1}, sob_r[2] = {2, 3};
        uint32_t acc_m[2] = {0, 0}, acc_r[2] = {0, 0};
        std::vector<SyncStageDesc> st;
        auto emit_mme = [&](uint32_t w) {
            const uint32_t b = w & 1u;
            const uint32_t f_buf = (b == 0u) ? 3u : 2u;
            const int wsob = (w < 2u) ? -1 : sob_r[b];
            const uint32_t wtgt = (w < 2u) ? 0u : acc_r[b];
            st.push_back({sid++, true, 3, wsob, wtgt, false, false, f_buf, (wsob >= 0 ? m_mon : 0u), -1, {{sob_m[b], 2}}});
            if (wsob >= 0) m_mon += 2u;
            acc_m[b] += 2u;
        };
        auto emit_tpc = [&](uint32_t w) {
            const uint32_t b = w & 1u;
            const uint32_t f_buf = (b == 0u) ? 3u : 2u;
            const int sig = (w + 2u < nw) ? sob_r[b] : -1;
            st.push_back({sid++, false, 24, sob_m[b], acc_m[b], false, false, f_buf, t_mon, -1, {{sig, 24}}});
            t_mon += 24u;
            if (sig >= 0) acc_r[b] += 24u;
        };
        emit_mme(0);
        emit_mme(1);
        for (uint32_t w = 2u; w < nw; ++w) {
            emit_tpc(w - 2u);
            emit_mme(w);
        }
        emit_tpc(nw - 2u);
        emit_tpc(nw - 1u);
        lim.next_mme_mon = m_mon;
        lim.next_tpc_mon = t_mon;
        const auto rep = audit_sync_stages(st, lim);
        const std::string lbl = "build_pf_idx_mme_parity_3_2_nw" + std::to_string(nw);
        expect(rep.ok && rep.peak_sob_rel == 4u && lim.next_tpc_mon <= lim.tpc_mon_end, lbl.c_str(), &rep);
    }

    // 13. Phase 6 W1.1: Double-buffer Ping-Pong Attention (N_waves in {2,3,4,8}, parity-isolated fence 3 vs 2, explicit s_ir)
    for (uint32_t nw : {2u, 3u, 4u, 8u}) {
        auto lim = default_limits();
        // Per wave w: s_kv[w], s_s[w], s_p[w], s_o[w], plus s_ir[w] for w+2<nw, plus s_att_done
        uint32_t next_sob = 0u;
        const int s_att_done = int(next_sob++);
        std::vector<int> s_kv(nw), s_s(nw), s_p(nw), s_o(nw), s_ir(nw, -1);
        for (uint32_t w = 0; w < nw; ++w) {
            s_kv[w] = int(next_sob++);
            s_s[w] = int(next_sob++);
            s_p[w] = int(next_sob++);
            s_o[w] = int(next_sob++);
            if (w + 2u < nw) s_ir[w] = int(next_sob++);
        }
        lim.max_sob_used = next_sob;
        uint32_t m_mon = 0u, t_mon = 112u, sid = 0u;
        std::vector<SyncStageDesc> st;
        for (uint32_t w = 0; w < nw; ++w) {
            const uint32_t f_buf = (w & 1u) ? 2u : 3u;
            // Pack[w] waits on s_ir[w-2] (when w >= 2) using parity fence f_buf, signals s_kv[w]
            const int w_pk = (w >= 2u) ? s_ir[w - 2u] : -1;
            const uint32_t wt_pk = (w >= 2u) ? 24u : 0u;
            st.push_back({sid++, false, 24, w_pk, wt_pk, false, false, f_buf, (w_pk >= 0 ? t_mon : 0u), -1, {{s_kv[w], 24}}});
            if (w_pk >= 0) t_mon += 24u;
            // QK MME[w] waits on s_kv[w] using f_buf, signals s_s[w]
            st.push_back({sid++, true, 3, s_kv[w], 24u, false, false, f_buf, m_mon, -1, {{s_s[w], 2}}});
            m_mon += 2u;
            // Softmax[w] waits on s_s[w] using f_buf, signals s_p[w]
            st.push_back({sid++, false, 24, s_s[w], 2u, false, false, f_buf, t_mon, -1, {{s_p[w], 24}}});
            t_mon += 24u;
            // PV MME[w] waits on s_p[w] using f_buf, signals s_o[w]
            st.push_back({sid++, true, 3, s_p[w], 24u, false, false, f_buf, m_mon, -1, {{s_o[w], 2}}});
            m_mon += 2u;
            // IR[w] waits on s_o[w] using f_buf, signals s_ir[w] (when w+2<nw) OR s_att_done (final 2 waves)
            const int sig_ir = (w + 2u < nw) ? s_ir[w] : s_att_done;
            st.push_back({sid++, false, 24, s_o[w], 2u, false, false, f_buf, t_mon, -1, {{sig_ir, 24}}});
            t_mon += 24u;
        }
        // Final consumer (O-proj) waits on s_att_done (2 * 24 = 48 credits)
        st.push_back({sid++, true, 3, s_att_done, 48u, false, false, 3u, m_mon, -1, {{-1, 2}}});
        m_mon += 2u;
        lim.next_mme_mon = m_mon;
        lim.next_tpc_mon = t_mon;
        lim.host_credits = 2u;
        const auto rep = audit_sync_stages(st, lim);
        const std::string lbl = "w1_1_attn_pingpong_parity_3_2_nw" + std::to_string(nw);
        expect(rep.ok && lim.next_mme_mon <= lim.mme_mon_end && lim.next_tpc_mon <= lim.tpc_mon_end,
               lbl.c_str(), &rep);
    }

    // 14. Phase 6 W2.1 (Topic 2A): Shared-Page Indexer Plan A (multi, nt=1..8) & Plan B (reuse, nr=1..8)
    {
        constexpr int kN = 8;
        constexpr uint32_t kCm = 4;
        auto make_flex_mask = [](int nt) -> uint64_t {
            uint64_t mask = (1ull << nt) - 1ull;
            const int lim_r = (nt < 6) ? nt : 6;
            for (int ti = 0; ti < lim_r; ++ti) {
                if (ti + 2 < nt) mask |= (1ull << (kN + ti));
                else             mask |= (1ull << (2 * kN + ti));
            }
            return mask;
        };

        // Plan A: idx_mme_dp_sh_multi_ (U+G -> M -> R, double-buffered parity fence 3 vs 2, 16 SOBs)
        {
            auto lim = default_limits();
            lim.max_sob_used = 2 * kN;
            uint32_t m_mon = 0, t_mon = 112, sid = 0;
            std::vector<SyncStageDesc> st;
            auto add_ug = [&](int ti) {
                st.push_back({sid++, false, 24, -1, 0, false, false, 3, 0, ti, {{2 * ti, 24}}});
                st.push_back({sid++, false, 24, -1, 0, false, false, 3, 0, ti, {{2 * ti, 24}}});
            };
            auto add_m = [&](int ti) {
                const uint32_t wt = (ti < 2) ? 48u : 72u;
                const uint32_t bf = (ti & 1) ? 2u : 3u;
                st.push_back({sid++, true, 3, 2 * ti, wt, false, false, bf, m_mon, ti, {{2 * ti + 1, kCm}}});
                m_mon += 2u;
            };
            auto add_r = [&](int ti) {
                const uint32_t bf = (ti & 1) ? 2u : 3u;
                if (ti < kN - 2) {
                    st.push_back({sid++, false, 24, 2 * ti + 1, kCm, false, false, bf, t_mon, kN + ti,
                                  {{2 * (ti + 2), 24}}});
                    t_mon += 24u;
                    st.push_back({sid++, false, 24, 2 * ti + 1, kCm, false, false, bf, t_mon, 2 * kN + ti,
                                  {{-1, 24}}});
                    t_mon += 24u;
                } else {
                    st.push_back({sid++, false, 24, 2 * ti + 1, kCm, false, false, bf, t_mon, ti, {{-1, 24}}});
                    t_mon += 24u;
                }
            };
            add_ug(0); add_m(0);
            add_ug(1); add_m(1);
            for (int ti = 2; ti < kN; ++ti) { add_r(ti - 2); add_ug(ti); add_m(ti); }
            add_r(kN - 2);
            add_r(kN - 1);
            lim.next_mme_mon = m_mon;
            lim.next_tpc_mon = t_mon;
            lim.host_credits = 8u * 24u;
            lim.opt_mask = ~uint64_t(0);
            const auto rep_all = audit_sync_stages(st, lim);
            expect(rep_all.ok && rep_all.peak_sob_rel <= 16u, "w2_1_sh_multi_all_mask", &rep_all);
            for (int nt = 1; nt <= kN; ++nt) {
                lim.opt_mask = make_flex_mask(nt);
                lim.host_credits = (nt == 1) ? 24u : 48u;
                const auto rep_nt = audit_sync_stages(st, lim);
                const std::string lbl = "w2_1_sh_multi_nt" + std::to_string(nt);
                expect(rep_nt.ok && rep_nt.peak_sob_rel <= 16u, lbl.c_str(), &rep_nt);
            }
        }

        // Plan B: idx_mme_dp_sh_reuse_ (U_once -> double-buffered G -> M -> R reusing s_k[0], 16 SOBs)
        {
            auto lim = default_limits();
            lim.max_sob_used = 2 * kN;
            uint32_t m_mon = 0, t_mon = 112, sid = 0;
            std::vector<SyncStageDesc> st;
            st.push_back({sid++, false, 24, -1, 0, false, false, 3, 0, -1, {{0, 24}}});  // U_once
            auto add_g = [&](int ri) {
                st.push_back({sid++, false, 24, -1, 0, false, false, 3, 0, ri, {{2 * ri, 24}}});
            };
            auto add_m = [&](int ri) {
                const uint32_t wt = (ri == 1) ? 24u : 48u;
                const uint32_t bf = (ri & 1) ? 2u : 3u;
                st.push_back({sid++, true, 3, 2 * ri, wt, false, false, bf, m_mon, ri, {{2 * ri + 1, kCm}}});
                m_mon += 2u;
            };
            auto add_r = [&](int ri) {
                const uint32_t bf = (ri & 1) ? 2u : 3u;
                if (ri < kN - 2) {
                    st.push_back({sid++, false, 24, 2 * ri + 1, kCm, false, false, bf, t_mon, kN + ri,
                                  {{2 * (ri + 2), 24}}});
                    t_mon += 24u;
                    st.push_back({sid++, false, 24, 2 * ri + 1, kCm, false, false, bf, t_mon, 2 * kN + ri,
                                  {{-1, 24}}});
                    t_mon += 24u;
                } else {
                    st.push_back({sid++, false, 24, 2 * ri + 1, kCm, false, false, bf, t_mon, ri, {{-1, 24}}});
                    t_mon += 24u;
                }
            };
            add_g(0); add_m(0);
            add_g(1); add_m(1);
            for (int ri = 2; ri < kN; ++ri) { add_r(ri - 2); add_g(ri); add_m(ri); }
            add_r(kN - 2);
            add_r(kN - 1);
            lim.next_mme_mon = m_mon;
            lim.next_tpc_mon = t_mon;
            lim.host_credits = 8u * 24u;
            lim.opt_mask = ~uint64_t(0);
            const auto rep_all = audit_sync_stages(st, lim);
            expect(rep_all.ok && rep_all.peak_sob_rel <= 16u, "w2_1_sh_reuse_all_mask", &rep_all);
            for (int nr = 1; nr <= kN; ++nr) {
                lim.opt_mask = make_flex_mask(nr);
                lim.host_credits = (nr == 1) ? 24u : 48u;
                const auto rep_nr = audit_sync_stages(st, lim);
                const std::string lbl = "w2_1_sh_reuse_nr" + std::to_string(nr);
                expect(rep_nr.ok && rep_nr.peak_sob_rel <= 16u, lbl.c_str(), &rep_nr);
            }
        }
    }

    // 15. Phase 7 W1.3: DP2xTP4xEP8 Group-1 pre_g1 (Engram L1/L14 + HC_mix + Sinkhorn) & DB-patched post_attn/shared_dn DAGs
    {
        // A) verify_pre_g1 with Engram (L1/L14): MME engwkv -> TPC eng_gate -> TPC hc_mix -> TPC sinkhorn
        {
            auto lim = default_limits();
            lim.max_sob_used = 3u;
            uint32_t t_mon = 112u, sid = 0u;
            std::vector<SyncStageDesc> st;
            st.push_back({sid++, true,  3, -1, 0u,  false, false, 3, 0u,    -1, {{0, 2}}});   // mme_engwkv_t6
            st.push_back({sid++, false, 24, 0, 2u,  false, false, 3, t_mon, -1, {{1, 24}}});  // engram_gate_f32
            t_mon += 24u;
            st.push_back({sid++, false, 24, 1, 24u, false, false, 3, t_mon, -1, {{2, 24}}});  // hc_mix_proj
            t_mon += 24u;
            st.push_back({sid++, false, 24, 2, 24u, false, false, 3, t_mon, -1, {{-1, 24}}}); // hc_sinkhorn_only (final)
            t_mon += 24u;
            lim.next_mme_mon = 0u;
            lim.next_tpc_mon = t_mon;
            lim.host_credits = 24u;
            const auto rep = audit_sync_stages(st, lim);
            expect(rep.ok && rep.peak_sob_rel <= 3u, "p7_w1_verify_pre_g1_engram_dag", &rep);
        }
        // B) draft_pre_g1: MME hc_mix_t5 -> TPC hc_sinkhorn_pre_norm
        {
            auto lim = default_limits();
            lim.max_sob_used = 1u;
            std::vector<SyncStageDesc> st;
            st.push_back({0u, true,  3, -1, 0u, false, false, 3, 0u,   -1, {{0, 2}}});   // mme_hcmix_t5
            st.push_back({1u, false, 24, 0, 2u, false, false, 3, 112u, -1, {{-1, 24}}}); // hc_sinkhorn_pre_norm
            lim.next_mme_mon = 0u;
            lim.next_tpc_mon = 136u;
            lim.host_credits = 24u;
            const auto rep = audit_sync_stages(st, lim);
            expect(rep.ok && rep.peak_sob_rel <= 1u, "p7_w1_draft_pre_g1_dag", &rep);
        }
        // C) DP2xTP4 DB-patched verify_post_attn_db + shared_dn_db (wob_rescale_bf16 pure_add into y_moe_glob slice)
        {
            auto lim = default_limits();
            lim.max_sob_used = 2u;
            std::vector<SyncStageDesc> st;
            st.push_back({0u, false, 24, -1, 0u,  false, false, 3, 0u,   -1, {{0, 24}}});  // bf16_swiglu
            st.push_back({1u, true,  3,  0,  24u, false, false, 3, 0u,   -1, {{1, 2}}});   // mme_sh2_tp4
            st.push_back({2u, false, 24, 1,  2u,  false, false, 3, 112u, -1, {{-1, 24}}}); // wob_rescale_bf16 pure_add
            lim.next_mme_mon = 2u;
            lim.next_tpc_mon = 136u;
            lim.host_credits = 24u;
            const auto rep = audit_sync_stages(st, lim);
            expect(rep.ok && rep.peak_sob_rel <= 2u, "p7_w1_dp2_tp4_shared_dn_db_dag", &rep);
        }
        // D) Phase 7 W1.3: DP2xTP4 C1 fast_defer_c1 (bf16_swiglu uses fence=2 to avoid credit-steal with moe_plan fence=3!)
        {
            auto lim = default_limits();
            lim.max_sob_used = 8u;
            uint32_t m_mon = 0u, t_mon = 112u, sid = 0u;
            std::vector<SyncStageDesc> st;
            st.push_back({sid++, false, 6,  -1, 0u,  false, false, 3, 0u,    -1, {{0, 6}}});   // mega_mhc_f8 -> sob 0
            st.push_back({sid++, true,  3,  0,  6u,  false, false, 3, m_mon, -1, {{1, 2}}});   // mme_gate_t6 -> sob 1
            m_mon += 2u;
            st.push_back({sid++, true,  3,  0,  6u,  false, false, 2, m_mon, -1, {{2, 2}}});   // mme_sh13_tp4 (fence 2) -> sob 2
            m_mon += 2u;
            st.push_back({sid++, false, 6,  1,  2u,  false, false, 3, t_mon, -1, {{3, 6}}});   // route_gate -> sob 3
            t_mon += 24u;
            st.push_back({sid++, false, 24, 2,  2u,  false, false, 2, t_mon, -1, {{4, 24}}});  // bf16_swiglu (fence 2!) -> sob 4
            t_mon += 24u;
            st.push_back({sid++, true,  3,  4,  24u, false, false, 3, m_mon, -1, {{5, 2}}});   // mme_sh2_tp4 -> sob 5 (vmoe_dn_eff)
            m_mon += 2u;
            st.push_back({sid++, false, 1,  3,  6u,  false, false, 3, t_mon, -1, {{6, 1}}});   // moe_plan -> sob 6
            t_mon += 24u;
            st.push_back({sid++, false, 24, 6,  1u,  false, false, 3, t_mon, -1, {{7, 24}}});  // h8_vmoe_up -> sob 7
            t_mon += 24u;
            st.push_back({sid++, false, 24, 7,  24u, false, false, 3, t_mon, -1, {{5, 24}}});  // h8_vmoe_dn -> sob 5
            t_mon += 24u;
            st.push_back({sid++, false, 24, 5,  26u, false, false, 3, t_mon, -1, {{-1, 24}}}); // moe_reduce (final)
            t_mon += 24u;
            lim.next_mme_mon = m_mon;
            lim.next_tpc_mon = t_mon;
            lim.host_credits = 24u;
            const auto rep = audit_sync_stages(st, lim);
            expect(rep.ok && rep.peak_sob_rel <= 8u, "p7_w1_fast_defer_c1_dag", &rep);
        }
        // E) Phase 7 W1.3: DP2xTP4 C2..C64 shared_up_g_db (sh13 -> swiglu(fence=2) -> sh2 -> gather_sob)
        {
            auto lim = default_limits();
            lim.max_sob_used = 2u;
            std::vector<SyncStageDesc> st;
            st.push_back({0u, true,  3,  -1, 0u,  false, false, 3, 0u,   -1, {{0, 2}}});  // mme_sh13_tp4 -> sob 0
            st.push_back({1u, false, 24, 0,  2u,  false, false, 2, 112u, -1, {{1, 24}}}); // bf16_swiglu (fence 2) -> sob 1
            st.push_back({2u, true,  3,  1,  24u, false, false, 3, 0u,   -1, {{-2, 2}}}); // mme_sh2_tp4 -> gather_sob (-2)
            lim.next_mme_mon = 2u;
            lim.next_tpc_mon = 136u;
            lim.host_credits = 0u;
            const auto rep = audit_sync_stages(st, lim);
            expect(rep.ok && rep.peak_sob_rel <= 2u, "p7_w1_dp2_tp4_sh_gather_dag", &rep);
        }
        // F) Phase 7 W2.1-C: C1 Zero-Bounce 4-Stage MME||TPC DynMoE (static +2 SOB via PACKET_MSG_LONG, parity fences 3/2)
        {
            auto lim = default_limits();
            lim.max_sob_used = 5u;
            lim.next_mme_mon = 4u;
            lim.next_tpc_mon = 112u + 72u;
            lim.host_credits = 24u;
            std::vector<SyncStageDesc> st = {
                {0u, true,  3, -1, 0u,  false, false, 3, 0u,   -1, {{0, 2}}},   // w13[A] -> sob 0 (+2)
                {1u, true,  3, -1, 0u,  false, false, 2, 0u,   -1, {{1, 2}}},   // w13[B] -> sob 1 (+2)
                {2u, false, 24, 0, 2u,  false, false, 3, 112u, -1, {{2, 24}}},  // swiglu_f8[A] -> sob 2 (+24)
                {3u, false, 24, 1, 2u,  false, false, 2, 136u, -1, {{3, 24}}},  // swiglu_f8[B] -> sob 3 (+24)
                {4u, true,  3,  2, 24u, false, false, 3, 0u,   -1, {{4, 2}}},   // w2[A] -> sob 4 (+2)
                {5u, true,  3,  3, 24u, false, false, 2, 2u,   -1, {{4, 2}}},   // w2[B] -> sob 4 (+2)
                {6u, false, 24, 4, 4u,  false, false, 3, 160u, -1, {{-1, 24}}}, // reduce_f8 (final)
            };
            const auto rep = audit_sync_stages(st, lim);
            expect(rep.ok && rep.peak_sob_rel <= 5u, "p7_w2_c1_zb_mme_4stage_dag", &rep);
        }
    }

    // 12. Wave M5-P0.1: DirectPlan merge/lean phantom-stage DAG audit (wait + sig_events preserved)
    {
        auto lim = default_limits();
        lim.max_sob_used = 4u;
        lim.next_mme_mon = 4u;
        lim.next_tpc_mon = 112u + 48u;
        lim.host_credits = 24u;
        std::vector<SyncStageDesc> st = {
            {0u, false, 24, -1, 0u,  false, false, 3, 0u,   -1, {{0, 24}}},   // TPC merge host ECB -> sob 0
            {1u, true,  3,   0, 24u, false, false, 3, 0u,   -1, {{1, 2}}},    // MME merge host ECB -> sob 1
            {2u, false, 24,  1, 2u,  false, false, 3, 112u, -1, {{2, 24}}},   // TPC phantom stage (merged) -> sob 2
            {3u, true,  3,   2, 24u, false, false, 3, 2u,   -1, {{3, 2}}},    // MME phantom stage (merged) -> sob 3
            {4u, false, 24,  3, 2u,  false, false, 3, 136u, -1, {{-1, 24}}},  // TPC phantom final -> host
        };
        const auto rep = audit_sync_stages(st, lim);
        expect(rep.ok && rep.peak_sob_rel <= 4u, "p01_merged_phantom_mme_tpc_dag", &rep);

        std::vector<SyncStageDesc> st_bad = st;
        st_bad[3].wait_target = 25u;  // under-credited phantom MME wait (sob 2 only has 24 credits)
        const auto rep_bad = audit_sync_stages(st_bad, lim);
        expect(!rep_bad.ok && has_err_substr(rep_bad, "under-credited barrier"), "p01_merged_phantom_under_credited_rejected", &rep_bad);
    }

    std::printf("test_sync_manager summary: failures=%d\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
