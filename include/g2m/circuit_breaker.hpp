#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace g2m {

enum class FloatClass : uint8_t {
    Finite = 0,
    Inf = 1,
    Nan = 2,
};

struct CircuitBreakerConfig {
    bool enabled = false;
    int max_cycles = 3;         // 0 disables repetition loop detection
    int min_span = 32;          // minimum repeated token span to trip
    int max_period = 64;        // max period length searched
    int max_nudges = 0;         // 0 = halt immediately on loop trip
    int test_nan_step = -1;     // G2M_CB_TEST_NAN=<n>: inject synthetic NaN at step n
    std::string snapshot_path;  // optional JSONL snapshot log path
};

struct LoopCheckResult {
    bool tripped = false;
    int period = 0;
    int cycles = 0;
};

struct CircuitBreakerAction {
    bool halt = false;
    bool nudge = false;
    std::string reason;
};

class RequestCircuitGuard {
public:
    void init(const CircuitBreakerConfig& cfg, uint64_t seq_id = 0);

    static FloatClass classify_float(float v);
    static bool check_logits_finite(std::span<const float> logits, FloatClass* bad_kind = nullptr, size_t* bad_idx = nullptr);
    static LoopCheckResult detect_repetition_loop(std::span<const int32_t> tokens,
                                                  int min_cycles,
                                                  int min_span,
                                                  int max_period = 64);

    // Inspect logits if provided (`logits` may be empty on device-argmax fast path).
    CircuitBreakerAction on_step_logits(int step_idx, std::span<const float> logits);

    // Record accepted tokens and evaluate repetition loop detector.
    CircuitBreakerAction on_tokens(std::span<const int32_t> all_generated_tokens);

    bool ended() const { return ended_; }
    int nudges_used() const { return nudges_used_; }
    const std::string& last_reason() const { return last_reason_; }

private:
    void write_snapshot(std::span<const int32_t> recent_tokens, const std::string& what) const;

    CircuitBreakerConfig cfg_{};
    uint64_t seq_id_ = 0;
    bool ended_ = false;
    int nudges_used_ = 0;
    size_t rearm_offset_ = 0;
    std::string last_reason_;
};

}  // namespace g2m
