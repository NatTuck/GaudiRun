// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "vliw_dag.hpp"
#include "vliw_program.hpp"

#include <cstdint>

namespace g2m::ops::vliw {

// =============================================================================
// Gaudi2VliwAsm Layer 2: 0-LUT Pure-VPU Math & Horizontal Reduction Primitives
// =============================================================================
// Exact single-vector SSA algorithmic mirror of `kernels/common/tpc_math_safe.h`
// and `v_f32_reduce_nolut_{add,max}` with ZERO SFU LUT usage (full 64 KiB VLM
// unlocked, specialFunctionUsed=0).
//
// Because every primitive operates on pure SSA `VId` values inside `VliwBlock`,
// calling a primitive on `{lo, hi}` or `{lo0, hi0, lo1, hi1}` automatically lets
// the Layer 1b pressure-aware list scheduler interleave independent vectors to
// saturate Gaudi2's 4-to-6-cycle VPU pipeline with zero manual wave boilerplate.

// Hoisted 0-LUT horizontal reduction shuffle index vectors (allocated once per kernel).
struct ReduceMasks {
  VReg lane_id{0};  // [0..63] int32 (also reused for tail masking!)
  VReg shuf1{0};    // intra-8 swap-1 permutation byte mask
  VReg shuf2{0};    // intra-8 swap-2 permutation byte mask
  VReg shuf4{0};    // intra-8 swap-4 permutation byte mask
  bool has_reduce_masks = false;
};

// Initialize `lane_id` (and optionally `shuf1/shuf2/shuf4` when `need_reduce` is true).
// Must be called outside the row loop; pins 1 VRF (or 4 VRFs when `need_reduce` is true).
ReduceMasks emit_reduce_masks_init(VliwProgram& p, VrfPool& pool, bool need_reduce);

// Exact 0-LUT 64-lane horizontal sum, max, or min broadcast to all 64 lanes.
VId v_reduce_nolut_add(VliwBlock& b, const ReduceMasks& m, VId src);
VId v_reduce_nolut_max(VliwBlock& b, const ReduceMasks& m, VId src);
VId v_reduce_nolut_min(VliwBlock& b, const ReduceMasks& m, VId src);

// Exact 0-LUT single-vector SSA VPU math primitives.
VId v_exp_f32_safe(VliwBlock& b, VId x);
VId v_log_f32_safe(VliwBlock& b, VId x);
VId v_rcp_nonneg_f32(VliwBlock& b, VId x);
VId v_rcp_f32_safe(VliwBlock& b, VId x);
VId v_rsqrt_f32_safe(VliwBlock& b, VId x);
VId v_sqrt_f32_safe(VliwBlock& b, VId x);
VId v_sigmoid_f32_safe(VliwBlock& b, VId x);
VId v_tanh_f32_safe(VliwBlock& b, VId x);
VId v_silu_f32_safe(VliwBlock& b, VId x);
VId v_gelu_tanh_f32_safe(VliwBlock& b, VId x);
VId v_gelu_erf_f32_safe(VliwBlock& b, VId x);
VId v_softplus_f32_safe(VliwBlock& b, VId x, float beta = 1.0f, float threshold = 20.0f);
VId v_sin_f32_safe(VliwBlock& b, VId x);
VId v_cos_f32_safe(VliwBlock& b, VId x);
VId v_round_f32_to_e4m3(VliwBlock& b, VId x, float max_val = 240.0f);

// Exact F8 (E4M3) linear load unpack & single-rounding linear store pack helpers.
// `v_fp8_unpack_to_f32`: raw `ld_tnsr(UNPCK_8_TO_16 | unpack)` vector -> linear {lo, hi}.
VPair v_fp8_unpack_to_f32(VliwBlock& b, VId raw_fp8);
// `v_f32_pair_pack_to_fp8`: linear {lo, hi} F32 -> single-rounded packed minifloat256.
VId v_f32_pair_pack_to_fp8(VliwBlock& b, VId lo, VId hi);

// Exact U8 / bool (0..255) linear load unpack & linear store pack helpers (0 new opcodes).
VPair v_u8_unpack_to_f32(VliwBlock& b, VId raw_u8);
VId v_f32_pair_pack_to_u8(VliwBlock& b, VId lo, VId hi);

}  // namespace g2m::ops::vliw
