#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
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

// Shared sort + top_k + min_p + top_p truncation over an unnormalized candidate list `{exp((logit-max)/T), token_id}`.
inline void finish_filtered_dist(std::vector<std::pair<float, int32_t>>& probs, double sum,
                                 int top_k, float top_p,
                                 double& out_sum, size_t& out_keep,
                                 float min_p = 0.0f) {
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
    if (min_p > 0.0f && sum > 0.0 && keep > 1) {
        const double min_thr = double(min_p) * double(probs[0].first);
        size_t new_keep = 1;
        double new_sum = double(probs[0].first);
        for (size_t i = 1; i < keep; ++i) {
            if (double(probs[i].first) < min_thr) break;
            new_sum += double(probs[i].first);
            new_keep = i + 1;
        }
        keep = new_keep;
        sum = new_sum;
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

// Wave P5.4: Build filtered target probability distribution directly from raw F32 logits.
// Mirrors server sampling semantics (cut = max - 20*T, exp((v - max)/T), top_k, min_p, top_p).
inline void build_filtered_dist_from_logits(const float* logits, size_t n,
                                            float temperature, int top_k, float top_p,
                                            std::vector<std::pair<float, int32_t>>& probs,
                                            double& out_sum, size_t& out_keep,
                                            float min_p = 0.0f) {
    probs.clear();
    out_sum = 0.0;
    out_keep = 0;
    if (!logits || n == 0) return;

    float mx = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (v > mx && v < std::numeric_limits<float>::infinity()) mx = v;
    }
    if (!std::isfinite(mx)) return;

    if (temperature <= 1e-4f) {
        int32_t best = 0;
        float bv = logits[0];
        for (size_t i = 1; i < n; ++i) {
            if (logits[i] > bv) { bv = logits[i]; best = int32_t(i); }
        }
        probs.emplace_back(1.0f, best);
        out_sum = 1.0;
        out_keep = 1;
        return;
    }

    const float inv_t = 1.0f / temperature;
    const float cut = mx - 12.0f * temperature;
    probs.reserve(std::min<size_t>(n, 2048u));
    for (size_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (v >= cut && v < std::numeric_limits<float>::infinity()) {
            probs.emplace_back(v, int32_t(i));
        }
    }
    auto raw_cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };
    const size_t pre_cap = (top_k > 0) ? size_t(top_k) : 2048u;
    if (probs.size() > pre_cap) {
        std::nth_element(probs.begin(), probs.begin() + ptrdiff_t(pre_cap), probs.end(), raw_cmp);
        probs.resize(pre_cap);
    }
    double sum = 0.0;
    size_t out_n = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        const float p = std::exp((probs[i].first - mx) * inv_t);
        if (p > 0.0f) {
            probs[out_n++] = {p, probs[i].second};
            sum += double(p);
        }
    }
    probs.resize(out_n);
    finish_filtered_dist(probs, sum, top_k, top_p, out_sum, out_keep, min_p);
}

// Wave M5-P0.2: Exact sampled top-K certificate produced by the on-device lm_head sampling
// stage. `val[0..n_cands-1]` / `idx[0..n_cands-1]` hold the exact raw logits and token ids of
// every token whose logit clears the per-row threshold, while `max_bound` is a proven upper
// bound on the logit of every token NOT present in the candidate list (ties at `max_bound`
// are excluded by construction, so every retained candidate is strictly greater).
struct M5TopKCert {
    static constexpr uint32_t kMaxCands = 2048u;
    uint32_t n_cands = 0u;
    float max_bound = -std::numeric_limits<float>::infinity();
    float max_logit = -std::numeric_limits<float>::infinity();
    float row_xsc = 1.0f;
    std::array<float, kMaxCands> val{};
    std::array<int32_t, kMaxCands> idx{};
};

// Unconditionally exact greedy argmax (smallest-index tie-break) from certificate candidates.
inline int32_t argmax_from_cert(const M5TopKCert& cert) {
    if (cert.n_cands == 0u) return 0;
    float best_v = cert.val[0];
    int32_t best_i = cert.idx[0];
    for (uint32_t i = 1u; i < cert.n_cands; ++i) {
        const float v = cert.val[i];
        const int32_t id = cert.idx[i];
        if (v > best_v || (v == best_v && id < best_i)) {
            best_v = v;
            best_i = id;
        }
    }
    return best_i;
}

// Build exact filtered target distribution from M5TopKCert, matching
// build_filtered_dist_from_logits semantics bit-for-bit (cut = mx - 12.0f * T,
// pre_cap = top_k > 0 ? top_k : 2048, finish_filtered_dist).
// Returns true iff the certificate mathematically guarantees exactness; returns false when the
// caller must fall back to full HBM logits.
inline bool build_filtered_dist_from_cert(const M5TopKCert& cert,
                                          size_t vocab_size,
                                          float temperature,
                                          int top_k,
                                          float top_p,
                                          std::vector<std::pair<float, int32_t>>& probs,
                                          double& out_sum,
                                          size_t& out_keep,
                                          float min_p = 0.0f) {
    probs.clear();
    out_sum = 0.0;
    out_keep = 0;
    if (temperature <= 1e-4f) {
        if (cert.n_cands == 0u) return false;
        probs.emplace_back(1.0f, argmax_from_cert(cert));
        out_sum = 1.0;
        out_keep = 1;
        return true;
    }

    // Keep only candidates strictly above `max_bound`: every other token is <= max_bound, so
    // equal ties at the bound are dropped and each retained candidate is strictly greater.
    std::vector<std::pair<float, int32_t>> items;
    const uint32_t n_cands = std::min(cert.n_cands, M5TopKCert::kMaxCands);
    items.reserve(size_t(n_cands));
    for (uint32_t i = 0u; i < n_cands; ++i) {
        const float v = cert.val[i];
        if (std::isfinite(v) && v > cert.max_bound) items.emplace_back(v, cert.idx[i]);
    }
    if (items.empty()) return false;
    std::sort(items.begin(), items.end(),
              [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                  return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
              });
    const float mx = items[0].first;
    const float cut = mx - 12.0f * temperature;
    const size_t pre_cap = (top_k > 0) ? size_t(top_k) : 2048u;

    // Exactness: either enough strictly-greater candidates were captured to fully determine
    // the top-K set (every dropped token is <= max_bound < every captured candidate), or
    // everything not captured is provably below `cut` and would be filtered out anyway.
    if (top_k > 0) {
        if (items.size() < std::min<size_t>(size_t(top_k), vocab_size) && !(cert.max_bound < cut)) {
            return false;
        }
    } else {
        if (items.size() < 2048u && !(cert.max_bound < cut)) return false;
    }

    probs.reserve(std::min(items.size(), pre_cap));
    const float inv_t = 1.0f / temperature;
    double sum = 0.0;
    for (size_t i = 0; i < items.size() && i < pre_cap; ++i) {
        if (items[i].first < cut) break;
        const float p = std::exp((items[i].first - mx) * inv_t);
        if (p > 0.0f) {
            probs.emplace_back(p, items[i].second);
            sum += double(p);
        }
    }
    finish_filtered_dist(probs, sum, top_k, top_p, out_sum, out_keep, min_p);
    return true;
}

// Wave P5.4: Exact categorical draw from filtered distribution probs[0..keep-1] with total weight `sum`.
inline int32_t sample_filtered_dist(const std::vector<std::pair<float, int32_t>>& probs,
                                    double sum, size_t keep, std::mt19937_64& rng) {
    if (keep == 0 || sum <= 0.0) return probs.empty() ? 0 : probs[0].second;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    double target = u01(rng) * sum;
    int32_t picked = probs[0].second;
    for (size_t i = 0; i < keep; ++i) {
        picked = probs[i].second;
        target -= double(probs[i].first);
        if (target <= 0.0) break;
    }
    return picked;
}

// Wave P5.4: Exact lossless Leviathan verification across a linear draft chain of length `k_drafts`.
// `target_logits` must have length `k_drafts + 1` (row j verifies draft_toks[j]; row k_drafts draws bonus token).
// If `q_dists == nullptr`, treats each draft as a deterministic Dirac proposal (e.g. argmax MTP-3).
// Appends 1..(k_drafts + 1) tokens to `out_tokens` and returns the number of emitted tokens.
inline uint32_t leviathan_verify_linear_chain(const float* const* target_logits,
                                              size_t vocab_size,
                                              const int32_t* draft_toks,
                                              size_t k_drafts,
                                              const DraftSparseDist* q_dists,
                                              float temperature,
                                              int top_k,
                                              float top_p,
                                              std::mt19937_64& rng,
                                              std::vector<int32_t>& out_tokens,
                                              float min_p = 0.0f) {
    out_tokens.clear();
    out_tokens.reserve(k_drafts + 1u);
    std::vector<std::pair<float, int32_t>> probs;

    if (temperature <= 1e-4f) {
        auto argmax_row = [vocab_size](const float* row) -> int32_t {
            int32_t best = 0;
            float bv = row[0];
            for (size_t i = 1; i < vocab_size; ++i) {
                if (row[i] > bv) { bv = row[i]; best = int32_t(i); }
            }
            return best;
        };
        for (size_t j = 0; j < k_drafts; ++j) {
            const int32_t tgt = argmax_row(target_logits[j]);
            out_tokens.push_back(tgt);
            if (draft_toks[j] != tgt) return uint32_t(j + 1u);
        }
        out_tokens.push_back(argmax_row(target_logits[k_drafts]));
        return uint32_t(k_drafts + 1u);
    }

    for (size_t j = 0; j < k_drafts; ++j) {
        double sum = 0.0;
        size_t keep = 0;
        build_filtered_dist_from_logits(target_logits[j], vocab_size, temperature, top_k, top_p,
                                        probs, sum, keep, min_p);
        if (keep == 0 || sum <= 0.0) {
            out_tokens.push_back(draft_toks[j]);
            return uint32_t(j + 1u);
        }
        int32_t picked = probs[0].second;
        const bool acc = leviathan_verify_step(probs, sum, keep, draft_toks[j],
                                               q_dists ? &q_dists[j] : nullptr, rng, picked);
        out_tokens.push_back(picked);
        if (!acc) return uint32_t(j + 1u);
    }

    double sum = 0.0;
    size_t keep = 0;
    build_filtered_dist_from_logits(target_logits[k_drafts], vocab_size, temperature, top_k, top_p,
                                    probs, sum, keep, min_p);
    out_tokens.push_back(sample_filtered_dist(probs, sum, keep, rng));
    return uint32_t(k_drafts + 1u);
}

}  // namespace g2m
