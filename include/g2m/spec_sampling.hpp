#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace g2m {

struct DraftSparseDist {
    std::vector<std::pair<int32_t, float>> entries;  // normalized probs sorted by token_id

    void build_from_filtered(const std::vector<std::pair<float, int32_t>>& probs, double sum, size_t keep) {
        entries.clear();
        if (keep == 0 || sum <= 0.0) return;
        entries.reserve(keep);
        const double inv_s = 1.0 / sum;
        for (size_t i = 0; i < keep; ++i) {
            entries.emplace_back(probs[i].second, float(double(probs[i].first) * inv_s));
        }
        std::sort(entries.begin(), entries.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
    }

    double prob(int32_t tok) const {
        auto it = std::lower_bound(entries.begin(), entries.end(), tok,
                                   [](const auto& e, int32_t t) { return e.first < t; });
        return (it != entries.end() && it->first == tok) ? double(it->second) : 0.0;
    }
};

// Shared sort + top_k + top_p truncation over an unnormalized candidate list `{exp((logit-max)/T), token_id}`.
inline void finish_filtered_dist(std::vector<std::pair<float, int32_t>>& probs, double sum,
                                 int top_k, float top_p,
                                 double& out_sum, size_t& out_keep) {
    if (probs.empty() || sum <= 0.0) {
        out_sum = 0.0;
        out_keep = 0;
        return;
    }
    auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };
    if (top_k > 0 && size_t(top_k) < probs.size() && probs.size() > 256) {
        std::nth_element(probs.begin(), probs.begin() + top_k, probs.end(), cmp);
        probs.resize(size_t(top_k));
    }
    std::sort(probs.begin(), probs.end(), cmp);

    size_t keep = probs.size();
    if (top_k > 0 && size_t(top_k) <= keep) {
        keep = size_t(top_k);
        sum = 0.0;
        for (size_t i = 0; i < keep; ++i) sum += probs[i].first;
    }
    if (top_p > 0.0f && top_p < 1.0f && sum > 0.0 && keep > 1) {
        double cum = 0.0;
        const double thr = double(top_p) * sum;
        size_t new_keep = keep;
        for (size_t i = 0; i < keep; ++i) {
            cum += probs[i].first;
            if (cum >= thr) { new_keep = i + 1; break; }
        }
        keep = new_keep;
        sum = cum;
    }
    out_sum = sum;
    out_keep = keep;
}

// Exact lossless Leviathan et al. residual verification step given filtered target
// probabilities probs[0..keep-1] (unnormalized total `sum`) and proposed draft token `dk`.
// - If q_dist != nullptr: accepts dk with min(1, p(dk)/q(dk)); else samples residual ~ max(0, p(x) - q(x)).
// - If q_dist == nullptr: Dirac proposal q(dk)=1 (MTP argmax / Prompt Lookup deterministic draft).
inline bool leviathan_verify_step(const std::vector<std::pair<float, int32_t>>& probs, double sum, size_t keep,
                                  int32_t dk, const DraftSparseDist* q_dist, std::mt19937_64& rng,
                                  int32_t& out_tok) {
    if (keep == 0 || sum <= 0.0) return false;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    double p_dk = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        if (probs[i].second == dk) {
            p_dk = double(probs[i].first) / sum;
            break;
        }
    }
    const double q_dk = q_dist ? q_dist->prob(dk) : 1.0;
    const double accept_p = (q_dk > 0.0) ? std::min(1.0, p_dk / q_dk) : ((p_dk > 0.0) ? 1.0 : 0.0);
    if (u01(rng) < accept_p) {
        out_tok = dk;
        return true;
    }

    if (!q_dist) {
        const double rem = sum * std::max(0.0, 1.0 - p_dk);
        if (rem <= 1e-12) {
            out_tok = probs[0].second;
            return false;
        }
        double target = u01(rng) * rem;
        int32_t picked = probs[0].second;
        for (size_t i = 0; i < keep; ++i) {
            if (probs[i].second == dk) continue;
            picked = probs[i].second;
            target -= probs[i].first;
            if (target <= 0.0) break;
        }
        out_tok = picked;
        return false;
    }

    double rem_mass = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        const double p_i = double(probs[i].first) / sum;
        const double q_i = q_dist->prob(probs[i].second);
        if (p_i > q_i) rem_mass += (p_i - q_i);
    }
    if (rem_mass <= 1e-12) {
        double target = u01(rng) * sum;
        int32_t picked = probs[0].second;
        for (size_t i = 0; i < keep; ++i) {
            picked = probs[i].second;
            target -= probs[i].first;
            if (target <= 0.0) break;
        }
        out_tok = picked;
        return false;
    }
    double target = u01(rng) * rem_mass;
    int32_t picked = probs[0].second;
    for (size_t i = 0; i < keep; ++i) {
        const double p_i = double(probs[i].first) / sum;
        const double q_i = q_dist->prob(probs[i].second);
        const double d = p_i - q_i;
        if (d <= 0.0) continue;
        picked = probs[i].second;
        target -= d;
        if (target <= 0.0) break;
    }
    out_tok = picked;
    return false;
}

// Exact lossless 2-candidate residual verification at the root of an S=6 Top-2 Speculative Tree.
// First tests Branch A root `rA` under `q_dist` (or Dirac if null); on rejection computes exact
// residual `p_res = norm(max(0, p - q))` and tests Branch B root `rB` with Dirac proposal against
// `p_res`; on second rejection samples from `p_res` conditioned on `x != rB`.
// Returns: 0 = accepted rA, 1 = accepted rB, -1 = rejected both (out_tok set to exact residual sample).
inline int leviathan_verify_tree2_root(const std::vector<std::pair<float, int32_t>>& probs, double sum, size_t keep,
                                       int32_t rA, int32_t rB, const DraftSparseDist* q_dist, std::mt19937_64& rng,
                                       int32_t& out_tok) {
    if (keep == 0 || sum <= 0.0) return -1;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const double inv_sum = 1.0 / sum;
    double p_rA = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        if (probs[i].second == rA) {
            p_rA = double(probs[i].first) * inv_sum;
            break;
        }
    }
    const double q_rA = q_dist ? q_dist->prob(rA) : 1.0;
    const double accept_a = (q_rA > 0.0) ? std::min(1.0, p_rA / q_rA) : ((p_rA > 0.0) ? 1.0 : 0.0);
    if (u01(rng) < accept_a) {
        out_tok = rA;
        return 0;
    }

    double rem_mass = 0.0;
    double res_rB = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        const int32_t id = probs[i].second;
        const double p_i = double(probs[i].first) * inv_sum;
        const double d = q_dist ? std::max(0.0, p_i - q_dist->prob(id)) : ((id == rA) ? 0.0 : p_i);
        rem_mass += d;
        if (id == rB && rB != rA) res_rB = d;
    }
    if (rem_mass <= 1e-12) {
        double target = u01(rng) * sum;
        int32_t picked = probs[0].second;
        for (size_t i = 0; i < keep; ++i) {
            picked = probs[i].second;
            target -= probs[i].first;
            if (target <= 0.0) break;
        }
        out_tok = picked;
        return -1;
    }
    if (rB != rA && res_rB > 0.0) {
        const double accept_b = std::min(1.0, res_rB / rem_mass);
        if (u01(rng) < accept_b) {
            out_tok = rB;
            return 1;
        }
    }

    const double rem2 = rem_mass - res_rB;
    if (rem2 <= 1e-12) {
        out_tok = probs[0].second;
        return -1;
    }
    double target = u01(rng) * rem2;
    int32_t picked = probs[0].second;
    for (size_t i = 0; i < keep; ++i) {
        const int32_t id = probs[i].second;
        if (id == rB && rB != rA) continue;
        const double p_i = double(probs[i].first) * inv_sum;
        const double d = q_dist ? std::max(0.0, p_i - q_dist->prob(id)) : ((id == rA) ? 0.0 : p_i);
        if (d <= 0.0) continue;
        picked = id;
        target -= d;
        if (target <= 0.0) break;
    }
    out_tok = picked;
    return -1;
}

// Phase 8 W1.1/W1.2: General Tree Topology Descriptor (shared by 0Tr-FGCB-Tree drafter, verify kernels, and commit).
// Encodes ANY rooted topological tree of up to 16 nodes (par[0] == -1, 0 <= par[t] < t, dep[t] == dep[par[t]] + 1).
// Packs into the existing 256-byte sc_.pos_buf[0..63] scratch buffer (+0 B HBM, 0 TPC ABI changes!):
//   [0..15]  : pos[t] = pos0 + dep[t]
//   [16]     : kGenTreePosMagic (0x54524545) when general tree active, 0 for linear
//   [17]     : (verify_N & 0xff) | ((n_r2 & 0xff) << 8)
//   [18]     : pos0
//   [21..36] : par_r2[t] = (u8(par[t])) | (u8(r2_off[t]) << 8) | (u8(dep[t]) << 16) | (u8(r2_clen_delta[t]) << 24)
//   [37..52] : vis[t]    = (u16(anc_mask[t])) | (u16(r2_vis_mask[t]) << 16)
static constexpr int32_t kGenTreePosMagic = 0x54524545;

struct SpecTreeTopology {
    static constexpr int kMaxNodes = 16;

    int n_nodes = 0;           // active distinct tree nodes (1..target_n)
    int target_n = 6;          // physical verify bucket width (6, 8, or 12)
    int32_t tok[kMaxNodes] = {};
    int8_t par[kMaxNodes] = {};
    uint8_t dep[kMaxNodes] = {};
    uint16_t anc_mask[kMaxNodes] = {};
    int8_t r2_off[kMaxNodes] = {};
    uint16_t r2_vis_mask[kMaxNodes] = {};
    uint8_t r2_clen_delta[kMaxNodes] = {};
    int n_r2 = 0;
    bool is_gen_tree = false;

    void build_derived(int pos0) {
        const int active_n = std::clamp(n_nodes, 1, kMaxNodes);
        const int phys_n = std::clamp(std::max(active_n, target_n), 1, kMaxNodes);
        n_nodes = active_n;
        target_n = phys_n;
        par[0] = -1;
        dep[0] = 0;
        for (int t = active_n; t < phys_n; ++t) {
            par[t] = 0;
            dep[t] = 1;
            tok[t] = tok[0];
        }
        n_r2 = 0;
        for (int t = 0; t < phys_n; ++t) {
            if (t > 0) {
                const int p = std::clamp(int(par[t]), 0, t - 1);
                par[t] = int8_t(p);
                dep[t] = uint8_t(dep[p] + 1);
            }
            anc_mask[t] = uint16_t((t == 0 ? 0u : uint32_t(anc_mask[par[t]])) | (1u << uint32_t(t)));
            const int pt = pos0 + int(dep[t]);
            if ((pt & 1) == 1) {
                r2_off[t] = int8_t(n_r2++);
            } else {
                r2_off[t] = -1;
            }
            uint32_t r2m = (t == 0) ? 0u : uint32_t(r2_vis_mask[par[t]]);
            if (r2_off[t] >= 0) r2m |= (1u << uint32_t(r2_off[t]));
            r2_vis_mask[t] = uint16_t(r2m);
            uint8_t delta = 0;
            if (r2m != 0u) {
                int hi = 0;
                for (int b = 0; b < kMaxNodes; ++b) {
                    if ((r2m >> uint32_t(b)) & 1u) hi = b;
                }
                delta = uint8_t(hi + 1);
            }
            r2_clen_delta[t] = delta;
        }
    }

    void pack_pos_buf_desc(int pos0, int32_t out64[64]) const {
        for (int i = 0; i < 64; ++i) out64[i] = 0;
        const int phys_n = std::clamp(std::max(n_nodes, target_n), 1, kMaxNodes);
        for (int t = 0; t < phys_n; ++t) out64[t] = pos0 + int(dep[t]);
        if (!is_gen_tree) return;
        out64[16] = kGenTreePosMagic;
        out64[17] = (phys_n & 0xff) | ((n_r2 & 0xff) << 8);
        out64[18] = pos0;
        for (int t = 0; t < phys_n; ++t) {
            const uint32_t p_u = uint32_t(uint8_t(par[t]));
            const uint32_t r_u = uint32_t(uint8_t(r2_off[t]));
            const uint32_t d_u = uint32_t(dep[t]);
            const uint32_t c_u = uint32_t(r2_clen_delta[t]);
            out64[21 + t] = int32_t(p_u | (r_u << 8) | (d_u << 16) | (c_u << 24));
            out64[37 + t] = int32_t(uint32_t(anc_mask[t]) | (uint32_t(r2_vis_mask[t]) << 16));
        }
    }

    static constexpr int32_t kMultiTreePosMagic = 0x54524546;

    void pack_mtree_stream_desc(int pos0, int32_t out16[16]) const {
        for (int i = 0; i < 16; ++i) out16[i] = 0;
        if (!is_gen_tree) return;
        const int phys_n = 6;
        out16[0] = 1 | ((phys_n & 0x7f) << 1) | ((n_r2 & 0xff) << 8);
        out16[1] = pos0;
        for (int t = 0; t < phys_n; ++t) {
            const uint32_t p_u = uint32_t(uint8_t(par[t]));
            const uint32_t r_u = uint32_t(uint8_t(r2_off[t]));
            const uint32_t d_u = uint32_t(dep[t]);
            const uint32_t c_u = uint32_t(r2_clen_delta[t]);
            out16[2 + t] = int32_t(p_u | (r_u << 8) | (d_u << 16) | (c_u << 24));
            out16[8 + t] = int32_t(uint32_t(anc_mask[t]) | (uint32_t(r2_vis_mask[t]) << 16));
        }
    }

    int children_of(int u, int out_children[kMaxNodes]) const {
        int cnt = 0;
        for (int t = u + 1; t < n_nodes; ++t) {
            if (int(par[t]) == u) out_children[cnt++] = t;
        }
        return cnt;
    }

    int max_depth() const {
        int md = 0;
        for (int t = 0; t < n_nodes; ++t) {
            if (int(dep[t]) > md) md = int(dep[t]);
        }
        return md;
    }

    bool is_linear_chain() const {
        for (int t = 1; t < n_nodes; ++t) {
            if (int(par[t]) != t - 1) return false;
        }
        return true;
    }

    static SpecTreeTopology make_linear(const int32_t* toks, int n, int pos0) {
        SpecTreeTopology tr;
        tr.n_nodes = std::clamp(n, 1, kMaxNodes);
        tr.target_n = tr.n_nodes;
        tr.is_gen_tree = false;
        for (int t = 0; t < tr.n_nodes; ++t) {
            tr.tok[t] = toks[t];
            tr.par[t] = int8_t(t - 1);
            tr.dep[t] = uint8_t(t);
        }
        tr.build_derived(pos0);
        return tr;
    }

    static SpecTreeTopology make_legacy_s6_tree(const int32_t toks6[6], int pos0) {
        SpecTreeTopology tr;
        tr.n_nodes = 6;
        tr.target_n = 6;
        tr.is_gen_tree = true;
        static constexpr int8_t kPar[6] = {-1, 0, 1, 2, 0, 4};
        for (int t = 0; t < 6; ++t) {
            tr.tok[t] = toks6[t];
            tr.par[t] = kPar[t];
        }
        tr.build_derived(pos0);
        return tr;
    }
};

// Exact T=0.0 greedy tree acceptance on ANY rooted tree topology (bit-exact to linear greedy verify).
// Writes emitted tokens into `out_emitted[0..n_emit-1]` and committed verify slot indices into `out_path[0..n_emit-1]`.
inline int verify_gen_tree_greedy(const SpecTreeTopology& tree, const int32_t* target_tokens,
                                  int32_t out_emitted[SpecTreeTopology::kMaxNodes],
                                  int out_path[SpecTreeTopology::kMaxNodes]) {
    int u = 0;
    int n_emit = 0;
    while (n_emit < SpecTreeTopology::kMaxNodes) {
        out_path[n_emit] = u;
        const int32_t tgt = target_tokens[u];
        out_emitted[n_emit++] = tgt;
        int matched_child = -1;
        for (int c = u + 1; c < tree.n_nodes; ++c) {
            if (int(tree.par[c]) == u && tree.tok[c] == tgt) {
                matched_child = c;
                break;
            }
        }
        if (matched_child < 0) break;
        u = matched_child;
    }
    return n_emit;
}

// Phase 8 W1.1: Exact lossless Eq. 11 without-replacement tree rejection sampling at one node `u`.
// Given filtered target distribution `probs[0..keep-1]` (sum `sum`), `n_children` distinct candidate tokens
// `child_toks[0..n_children-1]` drawn without replacement from `q_dist` (in exact draw order; or Dirac if
// `q_dist == nullptr`), tests each child sequentially:
//   - Accept child r with prob min(1, p_r(c_r) / q_r(c_r)), where q_r = q_dist conditioned on {not in c_0..c_{r-1}}.
//   - On reject, update residual target p_{r+1}(x) = norm(max(0, p_r(x) - q_r(x))) (note: p_{r+1} does not depend
//     on c_r and automatically zeroes c_r whenever c_r is rejected!).
//   - If all children reject, sample `out_tok` from final residual p_{n_children} and return -1.
// Mathematically preserves P(out_tok = x) == p(x) identically for ALL x in V (including x outside q_dist support!).
inline int leviathan_verify_tree_node_eq11(const std::vector<std::pair<float, int32_t>>& probs,
                                           double sum, size_t keep,
                                           const int32_t* child_toks, int n_children,
                                           const DraftSparseDist* q_dist,
                                           std::mt19937_64& rng,
                                           int32_t& out_tok) {
    if (keep == 0 || sum <= 0.0) return -1;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<double> p_cur(keep);
    const double inv_sum = 1.0 / sum;
    for (size_t i = 0; i < keep; ++i) p_cur[i] = double(probs[i].first) * inv_sum;

    int32_t removed[SpecTreeTopology::kMaxNodes]{};
    int n_removed = 0;
    auto is_removed = [&](int32_t tok) -> bool {
        for (int j = 0; j < n_removed; ++j) {
            if (removed[j] == tok) return true;
        }
        return false;
    };

    for (int r = 0; r < n_children; ++r) {
        const int32_t c = child_toks[r];
        if (is_removed(c)) continue;

        double p_c = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            if (probs[i].second == c) {
                p_c = p_cur[i];
                break;
            }
        }

        if (!q_dist) {
            const double accept_p = std::min(1.0, std::max(0.0, p_c));
            if (u01(rng) < accept_p) {
                out_tok = c;
                return r;
            }
            double z = 0.0;
            for (size_t i = 0; i < keep; ++i) {
                if (probs[i].second == c) p_cur[i] = 0.0;
                z += p_cur[i];
            }
            if (z <= 1e-15) {
                out_tok = probs[0].second;
                return -1;
            }
            const double inv_z = 1.0 / z;
            for (size_t i = 0; i < keep; ++i) p_cur[i] *= inv_z;
            if (n_removed < SpecTreeTopology::kMaxNodes) removed[n_removed++] = c;
            continue;
        }

        // Exact remaining proposal mass (recomputed directly over q_dist->entries to eliminate subtraction drift).
        double q_rem = 0.0;
        for (const auto& e : q_dist->entries) {
            if (!is_removed(e.first)) q_rem += double(e.second);
        }
        const double q_base_c = q_dist->prob(c);
        if (q_rem <= 1e-15 || q_base_c <= 0.0) break;
        const double inv_q_rem = 1.0 / q_rem;
        const double q_r_c = std::min(1.0, q_base_c * inv_q_rem);

        const double accept_p = std::min(1.0, p_c / q_r_c);
        if (u01(rng) < accept_p) {
            out_tok = c;
            return r;
        }

        double z = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            const int32_t id = probs[i].second;
            const double q_r_i = is_removed(id) ? 0.0 : (q_dist->prob(id) * inv_q_rem);
            const double d = p_cur[i] - q_r_i;
            if (d > 0.0) z += d;
        }
        if (z <= 1e-15) {
            // Degenerate numerical tie (p_cur == q_r up to fp rounding): sample from pre-subtraction p_cur!
            double target = u01(rng);
            int32_t picked = probs[0].second;
            for (size_t i = 0; i < keep; ++i) {
                if (p_cur[i] <= 0.0) continue;
                picked = probs[i].second;
                target -= p_cur[i];
                if (target <= 0.0) break;
            }
            out_tok = picked;
            return -1;
        }
        const double inv_z = 1.0 / z;
        for (size_t i = 0; i < keep; ++i) {
            const int32_t id = probs[i].second;
            const double q_r_i = is_removed(id) ? 0.0 : (q_dist->prob(id) * inv_q_rem);
            const double d = p_cur[i] - q_r_i;
            p_cur[i] = (d > 0.0) ? (d * inv_z) : 0.0;
        }
        if (n_removed < SpecTreeTopology::kMaxNodes) removed[n_removed++] = c;
    }

    double target = u01(rng);
    int32_t picked = probs[0].second;
    for (size_t i = 0; i < keep; ++i) {
        if (p_cur[i] <= 0.0) continue;
        picked = probs[i].second;
        target -= p_cur[i];
        if (target <= 0.0) break;
    }
    out_tok = picked;
    return -1;
}

}  // namespace g2m
