// Discrete-bucket MTPVarlen scheduler for 4-card DP4xEP4 DSpark speculative verification.
// Mirrors DeepInfer's MTPVarlen (csrc/engine/mtp_varlen.hpp & schedule_mtp_varlen.py) adapted to
// Gaudi2 discrete verify buckets {32, 48, 64, 80, 96} (K_s in {0..5} -> verify len 1..6).
#pragma once

#include "g2m/shm_coord.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace g2m {

struct MtpPerfPoint {
    int bucket_q = 0;
    float baseline_ms = 0.0f;
};

class MTPVarlenScheduler {
public:
    static constexpr int kDraftSteps = 5;
    static constexpr int kMaxVerify = 6;
    static constexpr int kMaxBuckets = 16;

    enum class DpSyncAlgo {
        Disable = 0,
        Max = 1,
        Simple = 2,
        Complex = 3,
    };

    struct RankProposal {
        int min_required_q = 0;
        int local_max_q = 0;
        int local_best_q = 0;
        int num_buckets = 0;
        double expected[kMaxBuckets]{};
        double times[kMaxBuckets]{};
        std::vector<std::pair<float, int>> cum_queue;  // (cumprod_prob, slot_idx), sorted desc
    };

    MTPVarlenScheduler() {
        set_decode_perf_curve({
            {32, 67.0f},
            {48, 74.5f},
            {64, 82.0f},
            {80, 89.5f},
            {96, 97.1f},
        });
    }

    void init_from_env() {
        // Canonical TP4 curve and dp_sync defaults are set via constructors/setters.
    }

    void set_decode_perf_curve(std::vector<MtpPerfPoint> curve) {
        if (curve.empty() || curve.size() > size_t(kMaxBuckets)) {
            throw std::invalid_argument("g2m: decode_perf_curve must have 1..16 points");
        }
        for (size_t i = 0; i < curve.size(); ++i) {
            if (curve[i].bucket_q <= 0 || !std::isfinite(curve[i].baseline_ms) || curve[i].baseline_ms <= 0.0f) {
                throw std::invalid_argument("g2m: invalid point in decode_perf_curve");
            }
            if (i > 0 && curve[i].bucket_q <= curve[i - 1].bucket_q) {
                throw std::invalid_argument("g2m: decode_perf_curve bucket_q must be strictly increasing");
            }
        }
        curve_ = std::move(curve);
    }

    void set_dp_sync_algorithm(DpSyncAlgo algo) { dp_sync_ = algo; }
    DpSyncAlgo dp_sync_algorithm() const { return dp_sync_; }
    const std::vector<MtpPerfPoint>& decode_perf_curve() const { return curve_; }

    static std::vector<MtpPerfPoint> parse_perf_curve(const std::string& spec) {
        std::vector<MtpPerfPoint> out;
        size_t pos = 0;
        while (pos < spec.size()) {
            const size_t comma = spec.find(',', pos);
            const std::string item = spec.substr(pos, (comma == std::string::npos) ? (spec.size() - pos) : (comma - pos));
            pos = (comma == std::string::npos) ? spec.size() : (comma + 1);
            if (item.empty()) continue;
            const size_t sep = item.find(':');
            if (sep == std::string::npos) {
                throw std::invalid_argument("g2m: G2M_MTP_PERF_CURVE item missing ':' -> " + item);
            }
            const int q = std::stoi(item.substr(0, sep));
            const float ms = std::stof(item.substr(sep + 1));
            out.push_back({q, ms});
        }
        return out;
    }

    static std::array<float, kDraftSteps> parse_conf_temps(const char* raw) {
        std::array<float, kDraftSteps> out{1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        if (!raw || !*raw) return out;
        std::string s(raw);
        if (s.find(',') == std::string::npos) {
            const float t = std::stof(s);
            if (!std::isfinite(t) || t <= 0.0f) {
                throw std::invalid_argument("g2m: G2M_MTP_CONF_TEMP must be > 0");
            }
            out.fill(std::max(t, 1.0e-6f));
            return out;
        }
        std::vector<float> vals;
        size_t pos = 0;
        while (pos < s.size()) {
            const size_t comma = s.find(',', pos);
            const std::string part = s.substr(pos, (comma == std::string::npos) ? (s.size() - pos) : (comma - pos));
            pos = (comma == std::string::npos) ? s.size() : (comma + 1);
            const float t = std::stof(part);
            if (!std::isfinite(t) || t <= 0.0f) {
                throw std::invalid_argument("g2m: G2M_MTP_CONF_TEMP element must be > 0");
            }
            vals.push_back(std::max(t, 1.0e-6f));
        }
        if (vals.size() != size_t(kDraftSteps)) {
            throw std::invalid_argument("g2m: G2M_MTP_CONF_TEMP tuple must have 5 elements");
        }
        for (int i = 0; i < kDraftSteps; ++i) out[size_t(i)] = vals[size_t(i)];
        return out;
    }

    RankProposal prepare_rank(int B_local,
                              const uint8_t* active_mask,
                              const uint8_t* is_prefill,
                              const int32_t* fixed_len,
                              const float* conf_probs) const {
        RankProposal prop;
        prop.num_buckets = int(curve_.size());
        prop.cum_queue.reserve(size_t(std::max(0, B_local)) * kDraftSteps);

        for (int s = 0; s < B_local; ++s) {
            if (active_mask && !active_mask[s]) continue;
            if (is_prefill && is_prefill[s]) {
                const int take = fixed_len ? std::clamp(int(fixed_len[s]), 1, kMaxVerify) : kMaxVerify;
                prop.min_required_q += take;
                continue;
            }
            prop.min_required_q += 1;
            float cum = 1.0f;
            for (int k = 0; k < kDraftSteps; ++k) {
                const float p = conf_probs ? std::clamp(conf_probs[s * kDraftSteps + k], 0.0f, 1.0f) : 1.0f;
                cum *= p;
                prop.cum_queue.emplace_back(cum, s);
            }
        }

        // Stable descending sort by cumprod probability; equal rates tie-break by lower slot index,
        // preserving contiguous prefix order k = 0..4 within each slot.
        std::stable_sort(prop.cum_queue.begin(), prop.cum_queue.end(),
                         [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                             return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                         });

        prop.local_max_q = prop.min_required_q + int(prop.cum_queue.size());
        double cur_expected = double(prop.min_required_q);
        int local_q = prop.min_required_q;
        size_t graph_idx = 0;

        for (size_t i = 0; i < curve_.size(); ++i) {
            const int target_q = curve_[i].bucket_q;
            if (prop.min_required_q == 0) {
                prop.expected[i] = 0.0;
                prop.times[i] = double(curve_[i].baseline_ms);
                continue;
            }
            if (target_q < prop.min_required_q) {
                prop.expected[i] = 0.0;
                prop.times[i] = std::numeric_limits<double>::max();
                continue;
            }
            const int capped_q = std::min(target_q, prop.local_max_q);
            while (local_q < capped_q) {
                cur_expected += double(prop.cum_queue[size_t(local_q - prop.min_required_q)].first);
                ++local_q;
            }
            while (graph_idx + 1 < curve_.size() && local_q > curve_[graph_idx].bucket_q) {
                ++graph_idx;
            }
            prop.expected[i] = cur_expected;
            prop.times[i] = double(curve_[graph_idx].baseline_ms);
        }

        prop.local_best_q = curve_[select_best_index(prop.expected, prop.times, curve_.size())].bucket_q;
        return prop;
    }

    int sync_target_q(int world_size, const RankProposal* all_ranks) const {
        if (world_size <= 1 || dp_sync_ == DpSyncAlgo::Disable) {
            return std::max(all_ranks[0].local_best_q, all_ranks[0].min_required_q);
        }
        int max_min_q = 0;
        int min_best_q = std::numeric_limits<int>::max();
        int max_best_q = 0;
        for (int r = 0; r < world_size; ++r) {
            max_min_q = std::max(max_min_q, all_ranks[r].min_required_q);
            min_best_q = std::min(min_best_q, all_ranks[r].local_best_q);
            max_best_q = std::max(max_best_q, all_ranks[r].local_best_q);
        }

        auto round_up_bucket = [&](int q) -> int {
            for (const auto& pt : curve_) {
                if (pt.bucket_q >= q) return pt.bucket_q;
            }
            return std::max(q, curve_.back().bucket_q);
        };

        if (dp_sync_ == DpSyncAlgo::Max) {
            return round_up_bucket(std::max(max_best_q, max_min_q));
        }

        if (dp_sync_ == DpSyncAlgo::Simple) {
            std::vector<int> choices;
            choices.reserve(size_t(world_size));
            for (int r = 0; r < world_size; ++r) choices.push_back(all_ranks[r].local_best_q);
            const auto mid = choices.begin() + choices.size() / 2;
            std::nth_element(choices.begin(), mid, choices.end());
            return round_up_bucket(std::max(*mid, max_min_q));
        }

        // Complex: optimize global sum(expected) / max(time) across buckets in [min_q, max_q]
        const int min_q = std::max(min_best_q, max_min_q);
        const int max_q = std::max(min_q, max_best_q);
        size_t first = 0;
        while (first < curve_.size() && curve_[first].bucket_q < min_q) ++first;
        size_t last = first;
        while (last < curve_.size() && curve_[last].bucket_q <= max_q) ++last;
        if (first >= last) {
            return round_up_bucket(std::max(max_best_q, max_min_q));
        }

        const size_t count = last - first;
        double sum_exp[kMaxBuckets]{};
        double max_t[kMaxBuckets]{};
        for (size_t j = 0; j < count; ++j) {
            const size_t idx = first + j;
            for (int r = 0; r < world_size; ++r) {
                sum_exp[j] += all_ranks[r].expected[idx];
                max_t[j] = std::max(max_t[j], all_ranks[r].times[idx]);
            }
        }
        const size_t rel = select_best_index(sum_exp, max_t, count);
        return curve_[first + rel].bucket_q;
    }

    int sync_via_shm(ShmCoord& coord, int rank, const RankProposal& local_prop) const {
        const int W = coord.world_size();
        if (W <= 1 || dp_sync_ == DpSyncAlgo::Disable) {
            return std::max(local_prop.local_best_q, local_prop.min_required_q);
        }
        auto& bd = coord.board();
        bd.mtp_best_q[rank] = local_prop.local_best_q;
        bd.mtp_min_q[rank] = local_prop.min_required_q;
        for (int i = 0; i < local_prop.num_buckets && i < kMaxBuckets; ++i) {
            bd.mtp_expected[rank][i] = local_prop.expected[i];
            bd.mtp_times[rank][i] = local_prop.times[i];
        }
        coord.barrier();

        std::array<RankProposal, kMaxRanks> all_ranks;
        for (int r = 0; r < W; ++r) {
            all_ranks[size_t(r)].local_best_q = bd.mtp_best_q[r];
            all_ranks[size_t(r)].min_required_q = bd.mtp_min_q[r];
            all_ranks[size_t(r)].num_buckets = local_prop.num_buckets;
            for (int i = 0; i < local_prop.num_buckets && i < kMaxBuckets; ++i) {
                all_ranks[size_t(r)].expected[i] = bd.mtp_expected[r][i];
                all_ranks[size_t(r)].times[i] = bd.mtp_times[r][i];
            }
        }
        return sync_target_q(W, all_ranks.data());
    }

    void assign_verify_lens(int B_local,
                            const uint8_t* active_mask,
                            const uint8_t* is_prefill,
                            const int32_t* fixed_len,
                            const RankProposal& prop,
                            int target_q,
                            int32_t* out_vlen) const {
        for (int s = 0; s < B_local; ++s) {
            if (active_mask && !active_mask[s]) {
                out_vlen[s] = 0;
            } else if (is_prefill && is_prefill[s]) {
                out_vlen[s] = fixed_len ? std::clamp(int(fixed_len[s]), 1, kMaxVerify) : kMaxVerify;
            } else {
                out_vlen[s] = 1;
            }
        }
        const int best_bsz = std::min(target_q, prop.local_max_q);
        int extra = std::clamp(best_bsz - prop.min_required_q, 0, int(prop.cum_queue.size()));
        // Tie-inclusive cutoff: never split identical-confidence streams asymmetrically by slot index.
        if (extra > 0 && extra < int(prop.cum_queue.size())) {
            const float cut_p = prop.cum_queue[size_t(extra - 1)].first;
            while (extra < int(prop.cum_queue.size()) &&
                   (cut_p - prop.cum_queue[size_t(extra)].first) <= 1e-4f) {
                ++extra;
            }
        }
        for (int i = 0; i < extra; ++i) {
            const int s = prop.cum_queue[size_t(i)].second;
            if (s >= 0 && s < B_local && out_vlen[s] < kMaxVerify) {
                out_vlen[s] += 1;
            }
        }
    }

private:
    static size_t select_best_index(const double* benefits, const double* costs, size_t n) {
        double best_tp = 0.0;
        size_t best = 0;
        for (size_t i = 0; i < n; ++i) {
            if (costs[i] <= 0.0 || !std::isfinite(costs[i])) continue;
            const double tp = benefits[i] / costs[i];
            if (tp > best_tp) {
                best_tp = tp;
                best = i;
            }
        }
        return best;
    }

    std::vector<MtpPerfPoint> curve_;
    DpSyncAlgo dp_sync_ = DpSyncAlgo::Complex;
};

}  // namespace g2m
