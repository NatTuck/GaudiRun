#include "g2m/flight_recorder.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace g2m {

namespace {

uint64_t steady_now_ns() {
    using clock = std::chrono::steady_clock;
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        clock::now().time_since_epoch()).count());
}

const char* kind_name(uint16_t k) {
    switch (static_cast<FlightKind>(k)) {
        case FlightKind::PrefillChunk: return "prefill_chunk";
        case FlightKind::DecodeC1:     return "decode_c1";
        case FlightKind::DSparkC1:     return "dspark_c1";
        case FlightKind::DecodeDp:     return "decode_dp";
        case FlightKind::DSparkDp:     return "dspark_dp";
        case FlightKind::ErrorEvent:   return "error";
        default:                       return "unknown";
    }
}

}  // namespace

void FlightRecorder::configure(const FlightRecorderConfig& cfg) {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_ = cfg;
    total_.store(0, std::memory_order_relaxed);
}

void FlightRecorder::record(FlightKind kind,
                            uint16_t batch_size,
                            uint32_t tokens,
                            uint32_t duration_us,
                            double code_pool_mb,
                            uint32_t status_flags) {
    if (!cfg_.enabled) return;
    FlightFrame f;
    f.ts_ns = steady_now_ns();
    f.duration_us = duration_us;
    f.kind = static_cast<uint16_t>(kind);
    f.batch_size = batch_size;
    f.tokens = tokens;
    f.code_pool_kib = (code_pool_mb > 0.0) ? uint32_t(code_pool_mb * 1024.0 + 0.5) : 0u;
    f.status_flags = status_flags;

    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t seq = total_.fetch_add(1, std::memory_order_relaxed) + 1;
    f.seq_id = seq;
    ring_[(seq - 1) % kRingCap] = f;
}

std::vector<FlightFrame> FlightRecorder::snapshot_since(uint64_t since_seq) const {
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t n = total_.load(std::memory_order_relaxed);
    const uint64_t avail = std::min<uint64_t>(n, kRingCap);
    const uint64_t oldest_seq = (n > avail) ? (n - avail + 1) : 1;
    const uint64_t start_seq = std::max(oldest_seq, since_seq + 1);
    std::vector<FlightFrame> out;
    if (start_seq > n) return out;
    out.reserve(size_t(n - start_seq + 1));
    for (uint64_t s = start_seq; s <= n; ++s) {
        out.push_back(ring_[(s - 1) % kRingCap]);
    }
    return out;
}

uint64_t FlightRecorder::dropped_overwritten() const {
    const uint64_t n = total_.load(std::memory_order_relaxed);
    return (n > kRingCap) ? (n - kRingCap) : 0;
}

std::string FlightRecorder::to_json(uint64_t since_seq) const {
    const auto frames = snapshot_since(since_seq);
    std::ostringstream oss;
    oss << "{\"enabled\":" << (cfg_.enabled ? "true" : "false")
        << ",\"total\":" << total_.load(std::memory_order_relaxed)
        << ",\"overwritten\":" << dropped_overwritten()
        << ",\"code_pool_evictions\":" << code_pool_evictions_.load(std::memory_order_relaxed)
        << ",\"frames\":[";
    for (size_t i = 0; i < frames.size(); ++i) {
        const auto& f = frames[i];
        if (i > 0) oss << ',';
        oss << "{\"seq\":" << f.seq_id
            << ",\"ts_ns\":" << f.ts_ns
            << ",\"kind\":\"" << kind_name(f.kind) << "\""
            << ",\"batch\":" << f.batch_size
            << ",\"tokens\":" << f.tokens
            << ",\"duration_us\":" << f.duration_us
            << ",\"code_pool_mib\":" << (double(f.code_pool_kib) / 1024.0)
            << ",\"flags\":" << f.status_flags << "}";
    }
    oss << "]}";
    return oss.str();
}

bool FlightRecorder::flush_to_file() const {
    if (!cfg_.enabled || cfg_.dump_path.empty()) return false;
    const std::string payload = to_json(0);
    std::ofstream out(cfg_.dump_path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(payload.data(), std::streamsize(payload.size()));
    out.put('\n');
    return bool(out);
}

}  // namespace g2m
