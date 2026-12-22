// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "g2m/hazard_engine.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace g2m::ops::detail {

inline uint64_t checked_mul_u64(uint64_t a, uint64_t b, const char* where) {
  if (a != 0ull && b > std::numeric_limits<uint64_t>::max() / a) {
    throw std::invalid_argument(std::string(where) + ": byte span overflows uint64_t");
  }
  return a * b;
}

inline bool addrs_same_domain(const AddrRef& a, const AddrRef& b) {
  if (a.is_patched() != b.is_patched()) return false;
  if (a.is_patched()) {
    return a.patch_id == b.patch_id;
  }
  return a.addr != 0ull && b.addr != 0ull;
}

// Exact UBSan-safe half-open byte-interval overlap test [a, a + len_a) vs [b, b + len_b)
// within the same addressing domain (both fixed non-zero addresses, or both sharing the
// exact same PatchSlot (graph_id, patch_id)).
//   - Strictly adjacent ranges (a_end == b_start or b_end == a_start) return false.
//   - Distinct domains (different PatchSlots, or fixed vs patched) return false; L0's
//     launch-time alias guard validates cross-domain overlaps once addresses are bound.
//   - Zero-length ranges return false.
//   - Optional `exact_same_bounds` is set to true iff both start and length match exactly.
inline bool same_domain_ranges_overlap(const AddrRef& a, uint64_t len_a,
                                       const AddrRef& b, uint64_t len_b,
                                       bool* exact_same_bounds = nullptr) {
  if (exact_same_bounds) *exact_same_bounds = false;
  if (!addrs_same_domain(a, b) || len_a == 0ull || len_b == 0ull) return false;
  if (a.is_patched()) {
    const uint64_t ua = static_cast<uint64_t>(a.patch_offset);
    const uint64_t ub = static_cast<uint64_t>(b.patch_offset);
    const bool ov = (a.patch_offset < b.patch_offset) ? ((ub - ua) < len_a)
                                                      : ((ua - ub) < len_b);
    if (ov && exact_same_bounds) {
      *exact_same_bounds = (a.patch_offset == b.patch_offset && len_a == len_b);
    }
    return ov;
  }
  const bool ov = (a.addr < b.addr) ? ((b.addr - a.addr) < len_a)
                                    : ((a.addr - b.addr) < len_b);
  if (ov && exact_same_bounds) {
    *exact_same_bounds = (a.addr == b.addr && len_a == len_b);
  }
  return ov;
}

struct AddrSpan {
  const char* name;
  AddrRef addr;
  uint64_t bytes;
};

inline void reject_same_domain_overlap(const AddrSpan& a, const AddrSpan& b, const char* where) {
  if (same_domain_ranges_overlap(a.addr, a.bytes, b.addr, b.bytes)) {
    throw std::invalid_argument(
        std::string(where) + ": " + a.name + " and " + b.name +
        " must not overlap within the same address domain");
  }
}

}  // namespace g2m::ops::detail
