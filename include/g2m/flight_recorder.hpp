#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace g2m {

enum class FlightKind : uint16_t {
    PrefillChunk = 1,
    DecodeC1 = 2,
    SpecDecodeC1 = 3,
    DecodeDp = 4,
    SpecDecodeDp = 5,
    ErrorEvent = 6,
};

struct FlightFrame {
    uint64_t seq_id = 0;
    uint64_t ts_ns = 0;
    uint32_t duration_us = 0;
    uint16_t kind = 0;
    uint16_t batch_size = 0;
    uint32_t tokens = 0;
    uint32_t code_pool_kib = 0;
    uint32_t status_flags = 0;
};

struct FlightRecorderConfig {
    bool enabled = false;
    std::string dump_path;
};

class FlightRecorder {
public:
    static constexpr size_t kRingCap = 1024;

    void configure(const FlightRecorderConfig& cfg);
    bool enabled() const { return cfg_.enabled; }

    void record(FlightKind kind,
                uint16_t batch_size,
                uint32_t tokens,
                uint32_t duration_us,
                double code_pool_mb,
                uint32_t status_flags = 0);

    std::vector<FlightFrame> snapshot_since(uint64_t since_seq = 0) const;
    uint64_t total_recorded() const { return total_.load(std::memory_order_relaxed); }
    uint64_t dropped_overwritten() const;
    void record_code_pool_eviction() { code_pool_evictions_.fetch_add(1, std::memory_order_relaxed); }
    void set_code_pool_evictions(uint64_t count) { code_pool_evictions_.store(count, std::memory_order_relaxed); }
    uint64_t code_pool_evictions() const { return code_pool_evictions_.load(std::memory_order_relaxed); }
    bool flush_to_file() const;
    std::string to_json(uint64_t since_seq = 0) const;

private:
    FlightRecorderConfig cfg_{};
    mutable std::mutex mu_;
    FlightFrame ring_[kRingCap]{};
    std::atomic<uint64_t> total_{0};
    std::atomic<uint64_t> code_pool_evictions_{0};
};

}  // namespace g2m
