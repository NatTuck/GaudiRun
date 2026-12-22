// SPDX-License-Identifier: Apache-2.0
#include "g2m/ops/moe_plan.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace g2m::ops {

namespace {

constexpr size_t kAlign = 256u;
constexpr uint32_t kMaxI32 = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
constexpr uint32_t kMaxGraphTpcOps = 1023u;
constexpr uint32_t kMaxGraphMmeOps = 8191u;

size_t align_up(size_t n, size_t a) {
  return (n + a - 1u) & ~(a - 1u);
}

uint32_t align_up_u32(uint32_t n, uint32_t a) {
  return ((n + a - 1u) / a) * a;
}

uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a + b - 1u) / b;
}

struct VpuLayoutResult {
  MoeWorkspaceLayout layout{};
  uint32_t scratch_elems = 0;
  bool uses_slm = false;
};

VpuLayoutResult build_vpu_layout(const MoeConfig& cfg, uint32_t local_e,
                                 uint32_t max_pairs, uint32_t max_groups,
                                 uint32_t i_pad, uint32_t h_pad) {
  const bool uses_slm =
      (local_e <= 512u && max_pairs <= 2048u && cfg.num_tokens <= 2048u && cfg.top_k <= 64u);
  const uint64_t scratch_elems64 =
      uses_slm ? 64ull : (static_cast<uint64_t>(local_e) + 3ull * max_pairs);
  if (scratch_elems64 > kMaxI32) {
    throw std::invalid_argument("MoePlan: grouping scratch exceeds INT32_MAX");
  }

  VpuLayoutResult res{};
  res.scratch_elems = static_cast<uint32_t>(scratch_elems64);
  res.uses_slm = uses_slm;

  size_t cur = 0u;
  auto place = [&](size_t bytes) -> size_t {
    cur = align_up(cur, kAlign);
    const size_t off = cur;
    cur += bytes;
    return off;
  };

  // Region A: persistent routing & grouping metadata
  res.layout.group_meta_off   = place(static_cast<size_t>(max_groups) * 64u * sizeof(int32_t));
  res.layout.pair_map_off     = place(static_cast<size_t>(max_pairs) * sizeof(int32_t));
  res.layout.topk_weights_off = place(static_cast<size_t>(max_pairs) * sizeof(float));
  res.layout.topk_ids_off     = place(static_cast<size_t>(max_pairs) * sizeof(int32_t));

  const bool is_mxfp4 = (cfg.quant_mode == MoeQuantMode::MXFP4);
  const size_t act_elem_bytes = is_mxfp4 ? 1u : sizeof(float);
  const uint32_t n_ib = div_ceil_u32(cfg.inter_dim, 256u);

  // Region B: inter_act (+ per-256-col inter_scale for zero-BF16 MXFP4) live from up_act -> down_acc.
  res.layout.inter_act_off = place(static_cast<size_t>(max_pairs) * i_pad * act_elem_bytes);
  if (is_mxfp4) {
    res.layout.inter_scale_off = place(static_cast<size_t>(max_pairs) * n_ib * sizeof(float));
  }

  // Region C: lifetime-shared between pre-down buffers {x_buf, [x_scale], logits, scratch} and pair_out.
  // MXFP4 stages quantized FP8_143 activations + FP32 row scales into SRAM so v_f8_ld_g hits SRAM!
  const size_t region_c_base = align_up(cur, kAlign);
  size_t pre_cur = region_c_base;
  auto place_pre = [&](size_t bytes) -> size_t {
    pre_cur = align_up(pre_cur, kAlign);
    const size_t off = pre_cur;
    pre_cur += bytes;
    return off;
  };
  const size_t x_pre_bytes =
      static_cast<size_t>(cfg.num_tokens) * cfg.hidden_dim * act_elem_bytes;
  res.layout.x_buf_off = place_pre(x_pre_bytes);
  if (is_mxfp4) {
    res.layout.x_scale_off = place_pre(static_cast<size_t>(cfg.num_tokens) * sizeof(float));
  }
  res.layout.logits_off        = place_pre(static_cast<size_t>(cfg.num_tokens) * cfg.num_experts * sizeof(float));
  res.layout.group_scratch_off = place_pre(static_cast<size_t>(res.scratch_elems) * sizeof(int32_t));

  res.layout.pair_out_off = region_c_base;
  const size_t post_end = region_c_base + static_cast<size_t>(max_pairs) * h_pad * sizeof(float);

  res.layout.total_bytes = align_up(std::max(pre_cur, post_end), kAlign);
  return res;
}

struct HybridSchedule {
  uint32_t chunk_experts = 1;
  uint32_t deq_w13_grp = 0;
  uint32_t deq_w2_grp = 0;
  uint32_t mme_tok_stride = 0;
  uint32_t mme_pair_stride = 0;
  uint32_t scratch_elems = 0;
  uint32_t est_tpc_ops = 0;
  uint32_t est_mme_ops = 0;
  MoeWorkspaceLayout layout{};
};

// Single source of truth for HybridMme workspace layout & GraphExec op counts.
// Candidate selection evaluates the EXACT final layout (single-domain or Hot-SRAM / Cold-HBM
// split-domain), so planner selection, fits_in_sram, and uses_split_sram never drift.
HybridSchedule build_hybrid_schedule(const MoeConfig& cfg, uint32_t local_e,
                                     uint32_t num_tiles, bool zero_overflow,
                                     bool split_sram,
                                     uint32_t max_pairs, uint32_t max_groups,
                                     uint32_t i_pad, uint32_t h_pad,
                                     uint32_t mme_cap, uint32_t chunk_e,
                                     uint32_t w13_grp, uint32_t w2_grp) {
  const bool uses_fp8_mme =
      (cfg.quant_mode == MoeQuantMode::BlockFP8_128 || cfg.quant_mode == MoeQuantMode::MXFP4);
  const bool is_mxfp4 = (cfg.quant_mode == MoeQuantMode::MXFP4);
  const bool prune_p3 = uses_fp8_mme && zero_overflow;
  const uint32_t B = std::min(chunk_e, num_tiles);
  const uint32_t num_chunks = div_ceil_u32(num_tiles, B);
  const uint32_t rows_c = B * mme_cap;

  const uint32_t e_stride = align_up_u32(local_e, 64u);
  const uint32_t t_per_core = div_ceil_u32(cfg.num_tokens, 24u);
  const uint32_t k_stride = align_up_u32(std::max(1u, t_per_core * cfg.top_k), 64u);
  const uint64_t vtile_scratch64 =
      uses_fp8_mme
          ? (3ull * e_stride * 24ull + align_up_u32(2u * local_e, 64u) +
             static_cast<uint64_t>(k_stride) * 24ull)
          : 0ull;
  const uint64_t ovf_scratch64 =
      prune_p3 ? 0ull : (static_cast<uint64_t>(local_e) + 3ull * max_pairs);
  const uint64_t scratch_elems64 = std::max<uint64_t>(
      ovf_scratch64, std::max<uint64_t>(2ull * local_e, vtile_scratch64));
  if (scratch_elems64 > kMaxI32) {
    throw std::invalid_argument("MoePlan: hybrid routing scratch exceeds INT32_MAX");
  }
  // BF16 legacy route stores per-expert counts at mme_tok[mme_cap, le]; FP8/MXFP4 vtile uses
  // separate part_cnt in group_scratch so mme_tok only stores [0..mme_cap-1].
  const uint32_t mme_tok_stride =
      uses_fp8_mme ? align_up_u32(mme_cap, 64u) : align_up_u32(mme_cap + 1u, 64u);
  const uint32_t mme_pair_stride = 64u;  // 256B per token (top_k <= 64) for 24-core disjointness

  HybridSchedule sc{};
  sc.chunk_experts = B;
  sc.deq_w13_grp = uses_fp8_mme ? w13_grp : 0u;
  sc.deq_w2_grp = uses_fp8_mme ? w2_grp : 0u;
  sc.mme_tok_stride = mme_tok_stride;
  sc.mme_pair_stride = mme_pair_stride;
  sc.scratch_elems = static_cast<uint32_t>(scratch_elems64);

  size_t hot_cur = 0u;
  auto place_hot = [&](size_t bytes) -> size_t {
    hot_cur = align_up(hot_cur, kAlign);
    const size_t off = hot_cur;
    hot_cur += bytes;
    return off;
  };
  size_t cold_cur = 0u;
  auto place_cold = [&](size_t bytes) -> size_t {
    if (!split_sram) return place_hot(bytes);
    cold_cur = align_up(cold_cur, kAlign);
    const size_t off = cold_cur;
    cold_cur += bytes;
    return off;
  };

  // Region A: persistent metadata & scales live across Phase 1 & Phase 2 (and Phase 3 when !prune_p3).
  // In split_sram mode, all small latency/scalar-load-sensitive metadata & scales stay in Hot SRAM,
  // while large T*H streaming input mme_x_fp8 stays in Cold HBM!
  if (!prune_p3) {
    sc.layout.group_meta_off  = place_hot(static_cast<size_t>(max_groups) * 64u * sizeof(int32_t));
    sc.layout.pair_map_off    = place_hot(static_cast<size_t>(cfg.num_tokens) * mme_pair_stride * sizeof(int32_t));
  }
  sc.layout.topk_weights_off  = place_hot(static_cast<size_t>(max_pairs) * sizeof(float));
  sc.layout.topk_ids_off      = place_hot(static_cast<size_t>(max_pairs) * sizeof(int32_t));
  sc.layout.mme_tok_off       = place_hot(static_cast<size_t>(num_tiles) * mme_tok_stride * sizeof(int32_t));
  sc.layout.mme_pair_slot_off = place_hot(static_cast<size_t>(cfg.num_tokens) * mme_pair_stride * sizeof(int32_t));
  if (uses_fp8_mme) {
    // [0..V_max-1] = virtual tile -> local expert id (-1 unused), [V_max] = any_ovf, [V_max+1] = v_used
    sc.layout.mme_tile_exp_off = place_hot(static_cast<size_t>(num_tiles + 2u) * sizeof(int32_t));
    // Pre-quantized FP8_143 input activations + row scales live across Phase 1/2:
    // quantized ONCE in parallel with Router GEMM. MXFP4 reuses mme_x_fp8_off as Phase 3 x_buf_off.
    sc.layout.mme_x_fp8_off = place_cold(static_cast<size_t>(cfg.num_tokens) * cfg.hidden_dim);
    sc.layout.x_scale_off   = place_hot(static_cast<size_t>(cfg.num_tokens) * sizeof(float));
    if (is_mxfp4) {
      sc.layout.x_buf_off = sc.layout.mme_x_fp8_off;
      const uint32_t f13_stride = align_up_u32(div_ceil_u32(2u * cfg.inter_dim, 256u), 64u);
      const uint32_t f2_stride  = align_up_u32(div_ceil_u32(cfg.hidden_dim, 256u), 64u);
      sc.layout.mme_mx4_flags13_off =
          place_hot(static_cast<size_t>(local_e) * f13_stride * sizeof(int32_t));
      sc.layout.mme_mx4_flags2_off =
          place_hot(static_cast<size_t>(local_e) * f2_stride * sizeof(int32_t));
    }
  }

  const size_t hot_shared_base  = align_up(hot_cur, kAlign);
  const size_t cold_shared_base = split_sram ? align_up(cold_cur, kAlign) : hot_shared_base;

  // Phase 0/1: logits + hybrid routing scratch (in Hot SRAM, dead before Phase 2 starts!)
  size_t hot_p01 = hot_shared_base;
  auto place_p01 = [&](size_t bytes) -> size_t {
    hot_p01 = align_up(hot_p01, kAlign);
    const size_t off = hot_p01;
    hot_p01 += bytes;
    return off;
  };
  sc.layout.logits_off        = place_p01(static_cast<size_t>(cfg.num_tokens) * cfg.num_experts * sizeof(float));
  sc.layout.group_scratch_off = place_p01(static_cast<size_t>(sc.scratch_elems) * sizeof(int32_t));

  // Phase 2:
  //   - Hot SRAM (`hot_p2`): 2-slot FP8 weight Ping-Pong (`w_slot0/1`) + per-chunk scales (`ce13`, `ce2`,
  //     `chunk_x_scale`, `chunk_act_scale`). Eliminates concurrent MME||TPC HBM contention & per-row/pair
  //     scale reloads while keeping large B (zero `out_acc` RMW amplification!).
  //   - Cold HBM (`cold_p2`, or unified with `hot_p2` when `!split_sram`): large linear-streaming tensors
  //     (`out_acc`, `chunk_x`, `chunk_gu`, `chunk_dn`, `chunk_act`).
  const size_t mme_elem_bytes = uses_fp8_mme ? 1u : 2u;  // FP8_143 (1B) for BlockFP8/MXFP4, BF16 (2B) for BF16
  size_t cold_p2 = cold_shared_base;
  size_t hot_p2  = hot_shared_base;
  auto place_cold_p2 = [&](size_t bytes) -> size_t {
    cold_p2 = align_up(cold_p2, kAlign);
    const size_t off = cold_p2;
    cold_p2 += bytes;
    return off;
  };
  auto place_hot_p2 = [&](size_t bytes) -> size_t {
    if (!split_sram) return place_cold_p2(bytes);
    hot_p2 = align_up(hot_p2, kAlign);
    const size_t off = hot_p2;
    hot_p2 += bytes;
    return off;
  };

  if (num_chunks > 1u) {
    sc.layout.mme_out_acc_off = place_cold_p2(static_cast<size_t>(cfg.num_tokens) * cfg.hidden_dim * sizeof(float));
  }
  const size_t io_base = align_up(cold_p2, kAlign);
  sc.layout.mme_chunk_x_off = io_base;
  const size_t chunk_x_b = static_cast<size_t>(rows_c) * cfg.hidden_dim * mme_elem_bytes;
  sc.layout.mme_chunk_gu_off = align_up(io_base + chunk_x_b, kAlign);
  const size_t gu_end = sc.layout.mme_chunk_gu_off +
                        static_cast<size_t>(rows_c) * (2u * cfg.inter_dim) * sizeof(float);
  sc.layout.mme_chunk_dn_off = io_base;
  const size_t dn_end = io_base + static_cast<size_t>(rows_c) * cfg.hidden_dim * sizeof(float);
  cold_p2 = align_up(std::max(gu_end, dn_end), kAlign);

  size_t scatter_live_end = align_up(dn_end, kAlign);
  if (uses_fp8_mme) {
    sc.layout.mme_chunk_act_scale_off = place_hot_p2(static_cast<size_t>(rows_c) * sizeof(float));
    sc.layout.mme_chunk_ce2_off       = place_hot_p2(static_cast<size_t>(B) * cfg.hidden_dim * sizeof(float));
    if (!split_sram) {
      scatter_live_end = align_up(cold_p2, kAlign);
    }
    sc.layout.mme_chunk_x_scale_off   = place_hot_p2(static_cast<size_t>(rows_c) * sizeof(float));
    sc.layout.mme_chunk_ce13_off      = place_hot_p2(static_cast<size_t>(B) * (2u * cfg.inter_dim) * sizeof(float));
  }

  sc.layout.mme_chunk_act_off = place_cold_p2(static_cast<size_t>(rows_c) * cfg.inter_dim * mme_elem_bytes);
  if (uses_fp8_mme) {
    const size_t w13_e_b = static_cast<size_t>(2u * cfg.inter_dim) * cfg.hidden_dim * mme_elem_bytes;
    const size_t w2_e_b  = static_cast<size_t>(cfg.hidden_dim) * cfg.inter_dim * mme_elem_bytes;
    const size_t slot_b = std::max(static_cast<size_t>(w13_grp) * w13_e_b,
                                   static_cast<size_t>(w2_grp) * w2_e_b);
    sc.layout.mme_w_slot0_off = place_hot_p2(slot_b);
    sc.layout.mme_w_slot1_off = place_hot_p2(slot_b);
  }
  const size_t cold_p2_end = align_up(cold_p2, kAlign);
  const size_t hot_p2_end  = align_up(hot_p2, kAlign);

  // Phase 3: Zero-Drop VPU overflow fallback (reuses cold_shared_base after Phase 2 completes!).
  // Pruned completely (0 bytes, 0 ops) when `prune_p3` proves zero overflow across all valid routes.
  size_t p3_end = cold_shared_base;
  if (!prune_p3) {
    const size_t p3_elem_bytes = is_mxfp4 ? 1u : sizeof(float);
    const uint32_t n_ib = div_ceil_u32(cfg.inter_dim, 256u);
    sc.layout.inter_act_off = cold_shared_base;
    size_t inter_cur =
        align_up(cold_shared_base + static_cast<size_t>(max_pairs) * i_pad * p3_elem_bytes, kAlign);
    if (is_mxfp4) {
      sc.layout.inter_scale_off = inter_cur;
      inter_cur = align_up(inter_cur + static_cast<size_t>(max_pairs) * n_ib * sizeof(float), kAlign);
    }
    size_t x_cur = inter_cur;
    if (!is_mxfp4) {
      sc.layout.x_buf_off = std::max(inter_cur, scatter_live_end);
      x_cur = align_up(
          sc.layout.x_buf_off + static_cast<size_t>(cfg.num_tokens) * cfg.hidden_dim * p3_elem_bytes,
          kAlign);
    }
    sc.layout.pair_out_off = inter_cur;
    const size_t pair_out_end =
        sc.layout.pair_out_off + static_cast<size_t>(max_pairs) * h_pad * sizeof(float);
    p3_end = align_up(std::max(x_cur, pair_out_end), kAlign);
  }

  if (split_sram) {
    sc.layout.sram_bytes  = align_up(std::max(hot_p01, hot_p2_end), kAlign);
    sc.layout.total_bytes = align_up(std::max(cold_p2_end, p3_end), kAlign);
  } else {
    sc.layout.total_bytes = align_up(std::max({hot_p01, cold_p2_end, p3_end}), kAlign);
    sc.layout.sram_bytes  = sc.layout.total_bytes;
  }

  // Exact GraphExec op-count estimate (router + route + chunks + dequants + optional Phase 3 ovf).
  uint32_t deq_ops = 0u;
  if (uses_fp8_mme) {
    for (uint32_t v0 = 0u; v0 < num_tiles; v0 += B) {
      const uint32_t bl = std::min(B, num_tiles - v0);
      deq_ops += div_ceil_u32(bl, w13_grp) + div_ceil_u32(bl, w2_grp);
    }
  }
  const uint32_t base_tpc_ops = uses_fp8_mme
      ? (prune_p3 ? (is_mxfp4 ? 7u : 6u) : 11u)
      : 8u;
  sc.est_tpc_ops = base_tpc_ops + 3u * num_chunks + deq_ops;
  sc.est_mme_ops = 1u + (uses_fp8_mme ? deq_ops : 2u * num_chunks);
  return sc;
}

}  // namespace

MoePlan MoePlan::plan(const MoeConfig& cfg, size_t sram_capacity_bytes) {
  if (cfg.num_tokens == 0u || cfg.num_tokens > kMaxI32) {
    throw std::invalid_argument("MoePlan: num_tokens must be in [1, INT32_MAX]");
  }
  if (cfg.hidden_dim == 0u || cfg.hidden_dim > kMaxI32 ||
      cfg.inter_dim == 0u || static_cast<uint64_t>(cfg.inter_dim) * 2ull > kMaxI32) {
    throw std::invalid_argument("MoePlan: invalid hidden_dim or inter_dim");
  }
  if (cfg.num_experts == 0u || cfg.num_experts > 2048u) {
    throw std::invalid_argument("MoePlan: num_experts must be in [1, 2048]");
  }
  if (cfg.top_k == 0u || cfg.top_k > 64u || cfg.top_k > cfg.num_experts) {
    throw std::invalid_argument("MoePlan: top_k must be in [1, min(64, num_experts)]");
  }

  const uint32_t local_e = (cfg.local_experts == 0u) ? cfg.num_experts : cfg.local_experts;
  if (local_e == 0u ||
      static_cast<uint64_t>(cfg.local_begin) + local_e > static_cast<uint64_t>(cfg.num_experts)) {
    throw std::invalid_argument("MoePlan: [local_begin, local_begin + local_experts) out of range");
  }
  if (cfg.quant_mode == MoeQuantMode::BlockFP8_128 && (cfg.inter_dim % 64u) != 0u) {
    throw std::invalid_argument(
        "MoePlan: BlockFP8_128 requires inter_dim to be a multiple of 64");
  }
  if (cfg.quant_mode == MoeQuantMode::MXFP4 &&
      ((cfg.hidden_dim % 32u) != 0u || (cfg.inter_dim % 32u) != 0u)) {
    throw std::invalid_argument(
        "MoePlan: MXFP4 requires hidden_dim and inter_dim to be multiples of 32 (OCP group-32 boundary)");
  }
  if (cfg.out_dtype != DType::BF16 && cfg.out_dtype != DType::F32) {
    throw std::invalid_argument("MoePlan: out_dtype must be DType::BF16 or DType::F32");
  }
  if (!std::isfinite(cfg.routed_scale) || !std::isfinite(cfg.clamp_limit) ||
      cfg.clamp_limit < 0.0f) {
    throw std::invalid_argument("MoePlan: routed_scale must be finite and clamp_limit >= 0");
  }

  const uint64_t max_pairs64 = static_cast<uint64_t>(cfg.num_tokens) * cfg.top_k;
  if (max_pairs64 == 0ull || max_pairs64 > kMaxI32) {
    throw std::invalid_argument("MoePlan: num_tokens * top_k exceeds INT32_MAX");
  }
  const uint32_t max_pairs = static_cast<uint32_t>(max_pairs64);
  const uint32_t max_groups = max_pairs;

  const uint32_t i_pad = align_up_u32(cfg.inter_dim, 64u);
  const uint32_t h_pad = align_up_u32(cfg.hidden_dim, 64u);

  // Guard 32-bit TPC tensor strides for 3D weight tensors & 2D intermediate buffers.
  const uint64_t w13_plane = static_cast<uint64_t>(2u * cfg.inter_dim) * cfg.hidden_dim;
  const uint64_t w2_plane = static_cast<uint64_t>(cfg.hidden_dim) * cfg.inter_dim;
  if (w13_plane > std::numeric_limits<uint32_t>::max() ||
      w2_plane > std::numeric_limits<uint32_t>::max()) {
    throw std::invalid_argument("MoePlan: single-expert weight matrix exceeds 32-bit TPC stride");
  }
  if (static_cast<uint64_t>(i_pad) * max_pairs > std::numeric_limits<uint32_t>::max() ||
      static_cast<uint64_t>(h_pad) * max_pairs > std::numeric_limits<uint32_t>::max()) {
    throw std::invalid_argument("MoePlan: intermediate buffer exceeds 32-bit TPC stride");
  }

  // Decide execution mode (VpuStreaming vs HybridMme).
  // Gaudi2 MME CD granularity: BF16 requires K % 8 == 0; FP8_143 (BlockFP8_128 & MXFP4) requires K % 16 == 0.
  // GateUp uses K = hidden_dim and Down uses K = inter_dim.
  const bool uses_fp8_mme =
      (cfg.quant_mode == MoeQuantMode::BlockFP8_128 || cfg.quant_mode == MoeQuantMode::MXFP4);
  const uint32_t mme_k_align = uses_fp8_mme ? 16u : 8u;
  const bool mme_dims_aligned =
      ((cfg.hidden_dim % mme_k_align) == 0u) && ((cfg.inter_dim % mme_k_align) == 0u);
  MoeExecMode resolved = cfg.exec_mode;
  if (resolved == MoeExecMode::HybridMme && !mme_dims_aligned) {
    throw std::invalid_argument(
        uses_fp8_mme
            ? "MoePlan: FP8 HybridMme requires hidden_dim and inter_dim to be multiples of 16"
            : "MoePlan: BF16 HybridMme requires hidden_dim and inter_dim to be multiples of 8");
  }
  if (resolved == MoeExecMode::Auto) {
    // Silicon-calibrated crossover on Gaudi2 using global expected tokens/expert
    // (T * top_k / num_experts, invariant to EP sharding under uniform routing):
    //   All 3 formats (BF16, BlockFP8_128, and fast/exact pre-scanned MXFP4) beat VpuStreaming
    //   once avg tokens/expert >= 2 (e.g. Qwen3-30B-A3B T=16 -> VPU, T=32 -> HybridMme).
    const uint64_t thresh = 2ull * cfg.num_experts;
    resolved = (mme_dims_aligned && cfg.num_tokens >= 16u && max_pairs64 >= thresh)
                   ? MoeExecMode::HybridMme
                   : MoeExecMode::VpuStreaming;
  }

  // Compute HybridMme tile height (mme_cap), virtual tile budget (mme_num_tiles), and workspace.
  uint32_t mme_cap = 0u;
  uint32_t mme_num_tiles = 0u;
  bool mme_zero_overflow = false;
  bool uses_split_sram = false;
  HybridSchedule hsched{};
  if (resolved == MoeExecMode::HybridMme) {
    if (cfg.mme_capacity > 0u) {
      mme_cap = std::min(cfg.mme_capacity, max_pairs);
    } else {
      const uint32_t avg = div_ceil_u32(max_pairs, cfg.num_experts);
      uint32_t target = 0u;
      if (uses_fp8_mme && avg > 32u) {
        // Decoupled tile_m at ~mu + 3*sqrt(mu): fits ~99% of uniform experts in 1 tile (1.00x
        // weight dequant, ~1.25x padding) while hot skewed experts split across V_max virtual tiles.
        const uint32_t sig = static_cast<uint32_t>(std::sqrt(static_cast<double>(avg)));
        const uint32_t raw = avg + 3u * sig;
        const uint32_t al  = (raw >= 128u) ? 64u : 32u;
        target = align_up_u32(raw, al);
      } else if (avg >= 64u) {
        target = std::min<uint32_t>(128u, align_up_u32((avg * 3u) / 2u, 16u));
      } else {
        target = std::clamp(align_up_u32(std::max(avg * 2u, 16u), 16u), 16u, 64u);
      }
      mme_cap = std::min(target, max_pairs);
    }

    // Tight mathematical zero-overflow tile bound for ANY routing distribution:
    //   max_{sum n_e <= P} sum ceil(n_e / tile_m) = k + floor((P - k) / tile_m), k = min(E_loc, P).
    // On FP8/MXFP4, decouple V_max = min(v_worst, graph_op_budget) from local_experts so both
    // large-batch natural and heavy Zipfian skew stay zero-overflow without inflating tile_m!
    // BF16 keeps V_max = local_experts until BF16 adopts virtual-tile weight indirection.
    const uint32_t k_act = std::min(local_e, max_pairs);
    const uint32_t v_worst = k_act + (max_pairs - k_act) / mme_cap;
    if (uses_fp8_mme) {
      const bool is_mx = (cfg.quant_mode == MoeQuantMode::MXFP4);
      const uint32_t base_ops_zero = is_mx ? 7u : 6u;
      const uint32_t base_ops_ovf  = 11u;
      auto calc_max_v = [&](uint32_t base_ops) -> uint32_t {
        // Max tiles representable by largest candidate (B=64, w13g=4, w2g=8 -> 27 TPC ops/chunk),
        // 16-bit full_v0/full_cnt packing in exp_plan (<= 32767), and 32-bit slot index.
        const uint32_t max_chunks_tpc = (kMaxGraphTpcOps - base_ops) / 27u;
        uint32_t mv = std::min<uint32_t>(32767u, max_chunks_tpc * 64u);
        if (mme_cap > 0u) {
          mv = std::min<uint32_t>(mv, static_cast<uint32_t>(kMaxI32 / mme_cap));
        }
        return mv;
      };
      // Multi-tile virtual-tile splitting runs in SLM for local_e <= 512; for local_e > 512
      // vtile_assign falls back to <= 1 tile per active expert (zero-overflow only if P <= tile_m).
      const uint32_t v_need = (local_e <= 512u) ? v_worst : k_act;
      const bool can_be_zero =
          (local_e <= 512u || max_pairs <= mme_cap) && (v_need <= calc_max_v(base_ops_zero));
      if (can_be_zero) {
        mme_num_tiles = std::max(1u, v_need);
        mme_zero_overflow = true;
      } else {
        mme_num_tiles = std::max(1u, std::min(v_need, calc_max_v(base_ops_ovf)));
        mme_zero_overflow = false;
      }
    } else {
      mme_num_tiles = local_e;
      mme_zero_overflow = false;
    }

    if (mme_cap == 0u || static_cast<uint64_t>(mme_num_tiles) * mme_cap > kMaxI32) {
      throw std::invalid_argument("MoePlan: invalid mme_capacity");
    }

    // Search largest high-throughput (chunk_experts, w13_grp, w2_grp):
    //   1) Prefer complete single-domain SRAM residency (0 HBM workspace required).
    //   2) If single-domain exceeds sram_capacity_bytes (>0), select Hot-SRAM Phase 2 +
    //      Cold-HBM T-scaling split workspace (shrinking chunk size B as needed so hot
    //      chunk_x/gu/act/dn + 2-slot FP8 weights stay in 48 MiB SRAM!).
    //   3) If sram_capacity_bytes == 0 (or even B=1 hot exceeds SRAM), fall back to pure HBM.
    struct Cand { uint32_t B, w13g, w2g; };
    const Cand fp8_mme_cands[] = {
        {64u, 4u, 8u}, {32u, 4u, 8u}, {16u, 4u, 8u}, {8u, 4u, 8u}, {4u, 4u, 4u},
        {16u, 2u, 4u}, {12u, 2u, 4u}, {8u, 2u, 4u},  {4u, 2u, 4u},
        {16u, 1u, 2u}, {8u, 1u, 2u},  {4u, 1u, 2u},  {4u, 1u, 1u},
        {2u, 1u, 1u},  {1u, 1u, 1u},
    };
    const Cand bf16_cands[] = {
        {16u, 0u, 0u}, {8u, 0u, 0u}, {4u, 0u, 0u}, {2u, 0u, 0u}, {1u, 0u, 0u},
    };

    bool found_sram = false;
    bool found_split_sram = false;
    bool found_budget = false;
    HybridSchedule split_sched{};
    HybridSchedule best_budget{};

    const Cand* list = uses_fp8_mme ? fp8_mme_cands : bf16_cands;
    const size_t n_cands = uses_fp8_mme
        ? (sizeof(fp8_mme_cands) / sizeof(fp8_mme_cands[0]))
        : (sizeof(bf16_cands) / sizeof(bf16_cands[0]));
    for (size_t ci = 0; ci < n_cands; ++ci) {
      const auto& c = list[ci];
      const uint32_t B = std::min(c.B, mme_num_tiles);
      const uint32_t w13g = uses_fp8_mme ? std::min(c.w13g, B) : 0u;
      const uint32_t w2g = uses_fp8_mme ? std::min(c.w2g, B) : 0u;
      auto sc = build_hybrid_schedule(cfg, local_e, mme_num_tiles, mme_zero_overflow,
                                      /*split_sram=*/false, max_pairs, max_groups,
                                      i_pad, h_pad, mme_cap, B, w13g, w2g);
      if (sc.est_tpc_ops <= kMaxGraphTpcOps && sc.est_mme_ops <= kMaxGraphMmeOps) {
        if (!found_budget) {
          best_budget = sc;
          found_budget = true;
        }
        if (sc.layout.total_bytes <= sram_capacity_bytes) {
          hsched = sc;
          found_sram = true;
          break;
        }
      }
    }

    if (!found_sram && sram_capacity_bytes > 0u) {
      for (size_t ci = 0; ci < n_cands; ++ci) {
        const auto& c = list[ci];
        const uint32_t B = std::min(c.B, mme_num_tiles);
        const uint32_t w13g = uses_fp8_mme ? std::min(c.w13g, B) : 0u;
        const uint32_t w2g = uses_fp8_mme ? std::min(c.w2g, B) : 0u;
        auto sc = build_hybrid_schedule(cfg, local_e, mme_num_tiles, mme_zero_overflow,
                                        /*split_sram=*/true, max_pairs, max_groups,
                                        i_pad, h_pad, mme_cap, B, w13g, w2g);
        if (sc.est_tpc_ops <= kMaxGraphTpcOps && sc.est_mme_ops <= kMaxGraphMmeOps &&
            sc.layout.sram_bytes <= sram_capacity_bytes) {
          split_sched = sc;
          found_split_sram = true;
          break;
        }
      }
    }

    if (found_sram) {
      // Selected highest-throughput schedule whose complete workspace fits in SRAM!
    } else if (cfg.exec_mode == MoeExecMode::Auto) {
      // If VpuStreaming fits completely in SRAM (0 HBM workspace) while HybridMme does not,
      // keep Auto on-chip in SRAM; otherwise prefer Split-SRAM HybridMme, then Pure-HBM HybridMme.
      const auto vpu_probe = build_vpu_layout(cfg, local_e, max_pairs, max_groups, i_pad, h_pad);
      if ((!found_split_sram && !found_budget) ||
          vpu_probe.layout.total_bytes <= sram_capacity_bytes) {
        resolved = MoeExecMode::VpuStreaming;
        mme_cap = 0u;
      } else if (found_split_sram) {
        hsched = split_sched;
        uses_split_sram = true;
      } else {
        hsched = best_budget;
      }
    } else if (found_split_sram) {
      hsched = split_sched;
      uses_split_sram = true;
    } else if (found_budget) {
      // Pure-HBM fallback (e.g. sram_capacity_bytes == 0 or extreme hot chunk > SRAM).
      hsched = best_budget;
    } else {
      throw std::invalid_argument(
          "MoePlan: HybridMme exceeds Gaudi2 single-GraphExec Virtual SOB op budget");
    }
  }

  MoePlan p{};
  p.cfg = cfg;
  p.cfg.local_experts = local_e;
  p.resolved_mode = resolved;
  p.local_experts = local_e;
  p.max_pairs = max_pairs;
  p.max_groups = max_groups;
  p.i_pad = i_pad;
  p.h_pad = h_pad;

  if (resolved == MoeExecMode::VpuStreaming) {
    const auto vpu = build_vpu_layout(cfg, local_e, max_pairs, max_groups, i_pad, h_pad);
    p.scratch_elems = vpu.scratch_elems;
    p.uses_slm_grouping = vpu.uses_slm;
    p.layout = vpu.layout;
    p.workspace_bytes = p.layout.total_bytes;
    p.fits_in_sram = (p.workspace_bytes <= sram_capacity_bytes);
    p.uses_split_sram = false;
    p.sram_workspace_bytes = p.fits_in_sram ? p.workspace_bytes : 0u;
    p.layout.sram_bytes = p.sram_workspace_bytes;
    return p;
  }

  p.scratch_elems = hsched.scratch_elems;
  p.uses_slm_grouping = true;
  p.mme_cap = mme_cap;
  p.mme_num_tiles = mme_num_tiles;
  p.mme_zero_overflow = mme_zero_overflow;
  p.mme_tok_stride = hsched.mme_tok_stride;
  p.mme_pair_stride = hsched.mme_pair_stride;
  p.mme_chunk_experts = hsched.chunk_experts;
  p.mme_deq_w13_grp = hsched.deq_w13_grp;
  p.mme_deq_w2_grp = hsched.deq_w2_grp;
  p.layout = hsched.layout;
  p.workspace_bytes = p.layout.total_bytes;
  p.uses_split_sram = uses_split_sram;
  p.fits_in_sram = (!uses_split_sram && p.workspace_bytes <= sram_capacity_bytes);
  p.sram_workspace_bytes = uses_split_sram
      ? p.layout.sram_bytes
      : (p.fits_in_sram ? p.workspace_bytes : 0u);
  p.layout.sram_bytes = p.sram_workspace_bytes;
  return p;
}

}  // namespace g2m::ops
