// SPDX-License-Identifier: Apache-2.0
// Pure-host Gaudi2 TPC tensor descriptor & launch grid validators (Layer 1: g2m_runtime).
#pragma once

#include "g2m/direct_mme.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace g2m {

inline size_t tpc_dtype_bytes(DType dt) {
  switch (dt) {
    case DType::I8:
    case DType::U8:
    case DType::F8:
    case DType::F8_152:
      return 1u;
    case DType::I16:
    case DType::BF16:
    case DType::F16:
      return 2u;
    case DType::I32:
    case DType::F32:
      return 4u;
    default:
      throw std::invalid_argument("tpc_validate: unsupported DirectTpcTensor dtype");
  }
}

// Validate a DirectTpcTensor descriptor and compute its exact byte span.
// Rules aligned with DirectPlan::add_tpc_grid():
//   - dims in [1, 5]
//   - ONLY active dims i < dims are checked (unused trailing dims ignored)
//   - sizes[i] > 0 for every active dim
//   - stride[i] == 0 auto-computes compact row-major stride (matching add_tpc_grid),
//     checking 32-bit Gaudi2 TPC stride register limit (<= UINT32_MAX)
//   - 64-bit max_elem and byte_span fit in size_t without overflow
//   - addr == 0 is allowed (optional disabled kernel tensor slots pass 0)
inline size_t validate_tpc_tensor_desc(const DirectTpcTensor& t) {
  if (t.dims == 0u || t.dims > 5u) {
    throw std::invalid_argument("tpc_validate: DirectTpcTensor dims must be in [1, 5]");
  }
  const size_t elem_bytes = tpc_dtype_bytes(t.dtype);
  uint64_t max_elem = 0ull;
  uint64_t prev_st = 1ull;
  for (uint32_t i = 0u; i < t.dims; ++i) {
    if (t.sizes[i] == 0u) {
      throw std::invalid_argument("tpc_validate: DirectTpcTensor active dimension size must be > 0");
    }
    uint64_t st64 = 0ull;
    if (t.strides[i] != 0u) {
      st64 = static_cast<uint64_t>(t.strides[i]);
    } else if (i == 0u) {
      st64 = 1ull;
    } else {
      const uint64_t prev_sz = static_cast<uint64_t>(t.sizes[i - 1u]);
      if (prev_st > std::numeric_limits<uint64_t>::max() / prev_sz) {
        throw std::invalid_argument("tpc_validate: DirectTpcTensor compact stride overflows uint64");
      }
      st64 = prev_st * prev_sz;
    }
    if (st64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::invalid_argument("tpc_validate: DirectTpcTensor active stride overflows uint32 TPC register");
    }
    prev_st = st64;
    const uint64_t extent = static_cast<uint64_t>(t.sizes[i] - 1u) * st64;
    if (max_elem > std::numeric_limits<uint64_t>::max() - extent) {
      throw std::invalid_argument("tpc_validate: DirectTpcTensor element span overflows uint64");
    }
    max_elem += extent;
  }
  if (max_elem == std::numeric_limits<uint64_t>::max()) {
    throw std::invalid_argument("tpc_validate: DirectTpcTensor element count overflows uint64");
  }
  const uint64_t span_elems = max_elem + 1ull;
  const uint64_t max_bytes = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
  if (span_elems > max_bytes / static_cast<uint64_t>(elem_bytes)) {
    throw std::invalid_argument("tpc_validate: DirectTpcTensor byte span overflows size_t");
  }
  return static_cast<size_t>(span_elems * static_cast<uint64_t>(elem_bytes));
}

// Validate a DirectPlan::add_tpc_grid() launch configuration.
// Note: grid[split_dim] > 24 is VALID because add_tpc_grid partitions split_dim evenly
// across active = min(min(tpcs, 24 - tpc_start), grid[split_dim]) <= 24 TPC cores.
inline void validate_tpc_grid_launch(const std::array<uint32_t, 5>& grid,
                                     uint32_t split_dim,
                                     uint32_t tpcs,
                                     uint32_t tpc_start = 0u) {
  if (split_dim >= 5u) {
    throw std::invalid_argument("tpc_validate: split_dim must be in [0, 4]");
  }
  if (tpcs == 0u || tpcs > 24u) {
    throw std::invalid_argument("tpc_validate: tpcs must be in [1, 24]");
  }
  if (tpc_start >= 24u) {
    throw std::invalid_argument("tpc_validate: tpc_start must be in [0, 23]");
  }
  for (uint32_t d = 0u; d < 5u; ++d) {
    if (grid[d] == 0u) {
      throw std::invalid_argument("tpc_validate: grid dimensions must all be > 0");
    }
  }
}

// Pure-host Gaudi2 TPC ARC 24-box work-distribution parameters.
struct TpcBoxLaunchParams {
  uint32_t grid[5] = {1, 1, 1, 1, 1};
  uint32_t box[5] = {1, 1, 1, 1, 1};
  bool enable_two_boxes = false;
  uint32_t two_box_dim = 0;
  uint32_t two_box_tpc_idx = 0;
};

// Gaudi2 TPC ARC firmware (tpc_wd_ctxt_t) dispatches at most 1 box per TPC core
// (24 boxes total per WD_FENCE_AND_EXE); excess boxes are silently skipped by HW.
inline void validate_tpc_box_launch(const TpcBoxLaunchParams& params) {
  for (int d = 0; d < 5; ++d) {
    if (params.grid[d] == 0u || params.box[d] == 0u) {
      throw std::invalid_argument(
          "TpcBoxLaunchParams: grid and box dimensions must all be > 0");
    }
  }

  if (params.enable_two_boxes) {
    if (params.two_box_dim >= 5u) {
      throw std::invalid_argument("TpcBoxLaunchParams: two_box_dim must be in [0..4]");
    }
    if (params.two_box_tpc_idx == 0u || params.two_box_tpc_idx >= 24u) {
      throw std::invalid_argument("TpcBoxLaunchParams: two_box_tpc_idx must be in [1..23]");
    }
    const uint32_t dim = params.two_box_dim;
    if (params.box[dim] < 2u) {
      throw std::invalid_argument(
          "TpcBoxLaunchParams: enable_two_boxes requires box[two_box_dim] >= 2");
    }
    for (int d = 0; d < 5; ++d) {
      if (static_cast<uint32_t>(d) == dim) continue;
      if (params.grid[d] > params.box[d]) {
        throw std::invalid_argument(
            "TpcBoxLaunchParams: enable_two_boxes requires single-dimension split "
            "(all other dims must have grid[d] <= box[d])");
      }
    }
    const uint64_t big = params.box[dim];
    const uint64_t small = big - 1ull;
    const uint64_t covered =
        static_cast<uint64_t>(params.two_box_tpc_idx) * big +
        static_cast<uint64_t>(24u - params.two_box_tpc_idx) * small;
    if (covered < static_cast<uint64_t>(params.grid[dim])) {
      throw std::invalid_argument(
          "TpcBoxLaunchParams: two-box split covers fewer elements than grid[two_box_dim]");
    }
    return;
  }

  uint64_t total_boxes = 1ull;
  for (int d = 0; d < 5; ++d) {
    const uint64_t boxes_d =
        1ull + (static_cast<uint64_t>(params.grid[d]) - 1ull) / params.box[d];
    total_boxes *= boxes_d;
    if (total_boxes > 24ull) {
      throw std::invalid_argument(
          "TpcBoxLaunchParams: total index-space boxes exceed 24 Gaudi2 TPC cores "
          "(each TPC core executes at most 1 box per WD_FENCE_AND_EXE; increase box[d])");
    }
  }
}

}  // namespace g2m
