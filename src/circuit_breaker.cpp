#include "g2m/circuit_breaker.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

namespace g2m {

void RequestCircuitGuard::init(const CircuitBreakerConfig& cfg, uint64_t seq_id) {
    cfg_ = cfg;
    seq_id_ = seq_id;
    ended_ = false;
    nudges_used_ = 0;
    rearm_offset_ = 0;
    last_reason_.clear();
}

FloatClass RequestCircuitGuard::classify_float(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t exp = (bits >> 23) & 0xffu;
    const uint32_t mant = bits & 0x7fffffu;
    if (exp == 0xffu) {
        return (mant == 0u) ? FloatClass::Inf : FloatClass::Nan;
    }
    return FloatClass::Finite;
}

bool RequestCircuitGuard::check_logits_finite(std::span<const float> logits,
                                              FloatClass* bad_kind,
                                              size_t* bad_idx) {
    for (size_t i = 0; i < logits.size(); ++i) {
        const FloatClass fc = classify_float(logits[i]);
        if (fc != FloatClass::Finite) {
            if (bad_kind) *bad_kind = fc;
            if (bad_idx) *bad_idx = i;
            return false;
        }
    }
    return true;
}

LoopCheckResult RequestCircuitGuard::detect_repetition_loop(std::span<const int32_t> tokens,
                                                            int min_cycles,
                                                            int min_span,
                                                            int max_period) {
    LoopCheckResult res;
    if (min_cycles <= 0 || max_period <= 0 || tokens.empty()) return res;
    const int n = int(tokens.size());
    const int p_max = std::min(max_period, n / std::max(1, min_cycles));
    for (int p = 1; p <= p_max; ++p) {
        int match = p;
        while (match < n && tokens[size_t(n - 1 - match)] == tokens[size_t(n - 1 - (match % p))]) {
            ++match;
        }
        const int cycles = match / p;
        const int span = cycles * p;
        if (cycles >= min_cycles && span >= min_span) {
            res.tripped = true;
            res.period = p;
            res.cycles = cycles;
            return res;
        }
    }
    return res;
}

CircuitBreakerAction RequestCircuitGuard::on_step_logits(int step_idx, std::span<const float> logits) {
    CircuitBreakerAction act;
    if (!cfg_.enabled || ended_) return act;

    if (cfg_.test_nan_step >= 0 && step_idx == cfg_.test_nan_step) {
        ended_ = true;
        last_reason_ = "circuit breaker: synthetic NaN test hook";
        act.halt = true;
        act.reason = last_reason_;
        write_snapshot({}, last_reason_);
        return act;
    }

    if (logits.empty()) return act;
    FloatClass bad = FloatClass::Finite;
    size_t bad_idx = 0;
    if (!check_logits_finite(logits, &bad, &bad_idx)) {
        ended_ = true;
        last_reason_ = std::string("circuit breaker: non-finite logit (") +
                       (bad == FloatClass::Nan ? "NaN" : "Inf") + " at idx " + std::to_string(bad_idx) + ")";
        act.halt = true;
        act.reason = last_reason_;
        write_snapshot({}, last_reason_);
    }
    return act;
}

CircuitBreakerAction RequestCircuitGuard::on_tokens(std::span<const int32_t> all_generated_tokens) {
    CircuitBreakerAction act;
    if (!cfg_.enabled || ended_) return act;
    if (all_generated_tokens.size() <= rearm_offset_) return act;

    const auto tail = all_generated_tokens.subspan(rearm_offset_);
    const auto lp = detect_repetition_loop(tail, cfg_.max_cycles, cfg_.min_span, cfg_.max_period);
    if (!lp.tripped) return act;

    if (nudges_used_ < cfg_.max_nudges) {
        ++nudges_used_;
        rearm_offset_ = all_generated_tokens.size();
        act.nudge = true;
        act.reason = "circuit breaker: repetition loop nudge (period=" + std::to_string(lp.period) +
                     ", cycles=" + std::to_string(lp.cycles) + ")";
        last_reason_ = act.reason;
        write_snapshot(all_generated_tokens, act.reason);
        return act;
    }

    ended_ = true;
    last_reason_ = "circuit breaker: repetition loop halted (period=" + std::to_string(lp.period) +
                   ", cycles=" + std::to_string(lp.cycles) + ")";
    act.halt = true;
    act.reason = last_reason_;
    write_snapshot(all_generated_tokens, act.reason);
    return act;
}

void RequestCircuitGuard::write_snapshot(std::span<const int32_t> recent_tokens,
                                         const std::string& what) const {
    if (cfg_.snapshot_path.empty()) return;
    std::ostringstream oss;
    oss << "{\"seq\":" << seq_id_
        << ",\"tokens\":" << recent_tokens.size()
        << ",\"ended\":" << (ended_ ? "true" : "false")
        << ",\"nudges\":" << nudges_used_
        << ",\"what\":\"" << what << "\""
        << ",\"recent_tokens\":[";
    const size_t n = recent_tokens.size();
    const size_t start = (n > 8) ? (n - 8) : 0;
    for (size_t i = start; i < n; ++i) {
        if (i > start) oss << ',';
        oss << recent_tokens[i];
    }
    oss << "]}\n";
    std::ofstream out(cfg_.snapshot_path, std::ios::app);
    if (out) {
        const std::string s = oss.str();
        out.write(s.data(), std::streamsize(s.size()));
    }
}

}  // namespace g2m
