#pragma once

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace g2m {

// Gaudi2 HL-225 on-chip SRAM capacity is 48 MiB.
constexpr uint64_t kGaudi2SramBytes = 48ull << 20;

struct SramRegion {
    std::string name;
    uint64_t offset = 0;  // byte offset from sram_base (4 KiB or 256 B aligned)
    uint64_t size = 0;
};

class SramBumpAllocator {
public:
    explicit SramBumpAllocator(uint64_t limit_bytes = kGaudi2SramBytes) : limit_(limit_bytes) {}

    static constexpr uint64_t align_up(uint64_t x, uint64_t a) {
        return (a > 1ull) ? ((x + a - 1ull) & ~(a - 1ull)) : x;
    }

    uint64_t alloc(const std::string& name, uint64_t bytes, uint64_t align = 4096ull) {
        const uint64_t off = align_up(cursor_, align);
        if (bytes > limit_ || off > limit_ - bytes) {
            throw std::runtime_error("SRAM overflow allocating '" + name + "': off=" + std::to_string(off) +
                                     " size=" + std::to_string(bytes) + " limit=" + std::to_string(limit_));
        }
        regions_.push_back({name, off, bytes});
        cursor_ = off + bytes;
        if (cursor_ > peak_) peak_ = cursor_;
        return off;
    }

    void reset_to(uint64_t offset) {
        if (offset > limit_) {
            throw std::runtime_error("SRAM reset_to out of bounds: " + std::to_string(offset));
        }
        cursor_ = offset;
    }

    // Reserve an explicit [offset, offset + bytes) region (for phase/reuse overlap audits).
    uint64_t reserve_at(const std::string& name, uint64_t offset, uint64_t bytes) {
        if (bytes > limit_ || offset > limit_ - bytes) {
            throw std::runtime_error("SRAM out-of-bounds region '" + name + "': end=" +
                                     std::to_string(offset + bytes) + " limit=" + std::to_string(limit_));
        }
        regions_.push_back({name, offset, bytes});
        const uint64_t end = offset + bytes;
        if (end > peak_) peak_ = end;
        return offset;
    }

    // Verify no two live regions in this phase overlap and all stay strictly <= limit_.
    void assert_no_overlap(const char* context = "sram") const {
        for (size_t i = 0; i < regions_.size(); ++i) {
            const auto& a = regions_[i];
            if (a.size > limit_ || a.offset > limit_ - a.size) {
                throw std::runtime_error(std::string(context) + ": region '" + a.name + "' exceeds 48 MiB SRAM limit");
            }
            const uint64_t a_end = a.offset + a.size;
            for (size_t j = i + 1; j < regions_.size(); ++j) {
                const auto& b = regions_[j];
                const uint64_t b_end = b.offset + b.size;
                if (a.offset < b_end && b.offset < a_end) {
                    throw std::runtime_error(
                        std::string(context) + ": SRAM overlap between '" + a.name + "' [" +
                        std::to_string(a.offset) + ", " + std::to_string(a_end) + ") and '" +
                        b.name + "' [" + std::to_string(b.offset) + ", " + std::to_string(b_end) + ")");
                }
            }
        }
    }

    uint64_t used() const { return cursor_; }
    uint64_t peak() const { return peak_; }
    uint64_t remaining() const { return (cursor_ < limit_) ? (limit_ - cursor_) : 0ull; }
    uint64_t limit() const { return limit_; }
    const std::vector<SramRegion>& regions() const { return regions_; }
    void clear() {
        cursor_ = 0;
        peak_ = 0;
        regions_.clear();
    }

private:
    uint64_t limit_ = kGaudi2SramBytes;
    uint64_t cursor_ = 0;
    uint64_t peak_ = 0;
    std::vector<SramRegion> regions_;
};

}  // namespace g2m
