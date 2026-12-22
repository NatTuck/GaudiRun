// SPDX-License-Identifier: Apache-2.0
#include "g2m/ops/linear_attn_plan.hpp"
#include "g2m/direct_mme.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace g2m::ops {

namespace {

constexpr size_t kSramAlign = 256u;
constexpr size_t kMaxGraphTpcOps = 1023u;
constexpr size_t kMaxGraphMmeOps = 8191u;

size_t align_up(size_t v, size_t a = kSramAlign) {
  return (v + a - 1u) & ~(a - 1u);
}

uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a == 0u) ? 0u : (1u + (a - 1u) / b);
}

DeltaWySramLayout compute_wy_layout(uint32_t stripe_k_heads,
                                    uint32_t gqa_ratio,
                                    uint32_t stripe_chunks,
                                    uint32_t K,
                                    uint32_t V,
                                    bool use_mme_scan) {
  const size_t hv_cnt = static_cast<size_t>(stripe_k_heads) * gqa_ratio;
  const size_t B_hk = static_cast<size_t>(stripe_k_heads) * stripe_chunks;
  const size_t B_hv = B_hk * gqa_ratio;
  constexpr size_t C = kDeltaWyChunkSize;

  DeltaWySramLayout lay{};
  size_t cur = 0;

  if (use_mme_scan) {
    // Persistent SRAM-resident state across all chunk stripes (0 HBM state roundtrips!).
    lay.s_f32_off = cur;
    cur += align_up(hv_cnt * V * K * 4u);
    lay.s_bf16_off = cur;
    cur += align_up(hv_cnt * V * K * 2u);
  }

  // Region P (Stages 1..5)
  lay.q_gamma_off = cur;
  cur += align_up(B_hv * C * K * 4u);
  lay.k_tilde_off = cur;
  cur += align_up(B_hv * C * K * 4u);
  lay.gate_meta_off = cur;
  cur += align_up(B_hv * 4u * C * 4u);

  // Region Q (Stages 1..4a: v_bf16 + k_bf16 + seq_meta + l_beta + l_beta_g;
  //           Stages 4b..5: o_intra_f32 overlay)
  const size_t reg_q_base = cur;
  size_t q_phase1 = reg_q_base;
  lay.v_bf16_off = q_phase1;
  q_phase1 += align_up(B_hv * C * V * 2u);
  lay.k_bf16_off = q_phase1;
  q_phase1 += align_up(B_hk * C * K * 2u);
  lay.seq_meta_off = q_phase1;
  q_phase1 += align_up(static_cast<size_t>(stripe_chunks) * C * 4u);
  lay.l_beta_off = q_phase1;
  q_phase1 += align_up(B_hv * C * C * 2u);
  lay.l_beta_g_off = q_phase1;
  q_phase1 += align_up(B_hv * C * C * 2u);

  lay.o_intra_off = reg_q_base;
  const size_t q_phase2 = reg_q_base + align_up(B_hv * C * V * 4u);
  cur = std::max(q_phase1, q_phase2);

  // Region R (Stages 1..3: q_bf16 + kkt_f32 + qkt_f32;
  //           Stages 4a..5: w_bf16 + u_bf16 overlay)
  const size_t reg_r_base = cur;
  size_t r_phase1 = reg_r_base;
  lay.q_bf16_off = r_phase1;
  r_phase1 += align_up(B_hk * C * K * 2u);
  lay.kkt_off = r_phase1;
  r_phase1 += align_up(B_hk * C * C * 4u);
  lay.qkt_off = r_phase1;
  r_phase1 += align_up(B_hk * C * C * 4u);

  size_t r_phase2 = reg_r_base;
  lay.w_bf16_off = r_phase2;
  r_phase2 += align_up(B_hv * C * K * 2u);
  lay.u_bf16_off = r_phase2;
  r_phase2 += align_up(B_hv * C * V * 2u);
  cur = std::max(r_phase1, r_phase2);

  // Region S (Stages 3..4b: a_causal + neg_a_causal;
  //           Stage 5 MME-scan overlay: q_eff_bf16 + kt_bf16 + ws_f32 + d_t_bf16)
  const size_t reg_s_base = cur;
  size_t s_phase1 = reg_s_base;
  lay.a_causal_off = s_phase1;
  s_phase1 += align_up(B_hv * C * C * 2u);
  lay.neg_a_causal_off = s_phase1;
  s_phase1 += align_up(B_hv * C * C * 2u);

  size_t s_phase2 = reg_s_base;
  if (use_mme_scan) {
    lay.q_eff_bf16_off = s_phase2;
    s_phase2 += align_up(hv_cnt * C * K * 2u);
    lay.kt_bf16_off = s_phase2;
    s_phase2 += align_up(hv_cnt * C * K * 2u);
    lay.ws_f32_off = s_phase2;
    s_phase2 += align_up(hv_cnt * C * V * 4u);
    lay.d_t_bf16_off = s_phase2;
    s_phase2 += align_up(hv_cnt * V * C * 2u);
  }
  cur = std::max(s_phase1, s_phase2);

  lay.total_bytes = cur;
  return lay;
}

size_t count_one_gemm(uint32_t M, uint32_t N, uint32_t K_dim, uint32_t batch,
                      DType out_dt, bool trans_b, bool acc) {
  GemmParams gp{};
  gp.M = M;
  gp.N = N;
  gp.K = K_dim;
  gp.batch = batch;
  gp.dtype_in = DType::BF16;
  gp.dtype_out = out_dt;
  gp.trans_b = trans_b;
  gp.accumulate = acc;
  return MmeTemplate::count_activations(gp);
}

size_t count_stripe_intra_mme_ops(uint32_t hk_cnt, uint32_t gqa_ratio, uint32_t c_cnt,
                                  uint32_t K, uint32_t V) {
  const uint32_t B_hk = hk_cnt * c_cnt;
  const uint32_t B_hv = B_hk * gqa_ratio;
  constexpr uint32_t C = kDeltaWyChunkSize;

  size_t total = 0;
  total += count_one_gemm(C, C, K, B_hk, DType::F32, true, false);
  total += count_one_gemm(C, C, K, B_hk, DType::F32, true, false);
  total += static_cast<size_t>(gqa_ratio) * count_one_gemm(C, K, C, B_hk, DType::BF16, false, false);
  total += count_one_gemm(C, V, C, B_hv, DType::BF16, false, false);
  total += count_one_gemm(C, V, C, B_hv, DType::F32, false, false);
  total += count_one_gemm(C, K, C, B_hv, DType::F32, false, true);
  return total;
}

size_t count_mme_scan_chunk_ops(uint32_t hk_cnt, uint32_t gqa_ratio, uint32_t K, uint32_t V) {
  const uint32_t hv_cnt = hk_cnt * gqa_ratio;
  constexpr uint32_t C = kDeltaWyChunkSize;
  size_t total = 0;
  // GEMM A: o_intra[g, c] += q_eff_bf16[g] @ s_bf16[g]^T
  total += static_cast<size_t>(gqa_ratio) * count_one_gemm(C, V, K, hk_cnt, DType::F32, true, true);
  // GEMM B: ws_f32[g] = w_bf16[g, c] @ s_bf16[g]^T
  total += static_cast<size_t>(gqa_ratio) * count_one_gemm(C, V, K, hk_cnt, DType::F32, true, false);
  // GEMM C: s_f32 += d_t_bf16 @ kt_bf16 (single batched call across all hv_cnt heads)
  total += count_one_gemm(V, K, C, hv_cnt, DType::F32, false, true);
  return total;
}

}  // namespace

DeltaRulePlan DeltaRulePlan::plan(const DeltaRuleConfig& cfg,
                                  uint32_t num_tokens,
                                  uint32_t batch_size,
                                  size_t sram_capacity_bytes) {
  if (cfg.decay_mode != DeltaDecayMode::Scalar) {
    throw std::invalid_argument(
        "DeltaRulePlan: WY chunked prefill supports DeltaDecayMode::Scalar only "
        "(use delta_rule_recurrent for PerKey KDA)");
  }
  if (cfg.num_k_heads == 0u || cfg.num_v_heads == 0u ||
      (cfg.num_v_heads % cfg.num_k_heads) != 0u) {
    throw std::invalid_argument(
        "DeltaRulePlan: num_v_heads must be a positive multiple of num_k_heads");
  }
  if (cfg.head_k_dim < 8u || cfg.head_k_dim > 128u || (cfg.head_k_dim % 8u) != 0u) {
    throw std::invalid_argument(
        "DeltaRulePlan: head_k_dim must be a multiple of 8 in [8, 128] for BF16 MME");
  }
  if (cfg.head_v_dim == 0u ||
      cfg.head_v_dim > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
    throw std::invalid_argument("DeltaRulePlan: head_v_dim must be in [1, INT32_MAX]");
  }
  if (cfg.num_slots == 0u || num_tokens == 0u || batch_size == 0u) {
    throw std::invalid_argument("DeltaRulePlan: num_slots, num_tokens, batch_size must be > 0");
  }
  if (cfg.state_dtype != DType::F32 && cfg.state_dtype != DType::BF16) {
    throw std::invalid_argument("DeltaRulePlan: state_dtype must be FP32 or BF16");
  }
  if (cfg.q_scale.has_value() && !std::isfinite(*cfg.q_scale)) {
    throw std::invalid_argument("DeltaRulePlan: q_scale must be finite");
  }

  const uint32_t gqa = cfg.num_v_heads / cfg.num_k_heads;
  const uint32_t n_chunks = div_ceil_u32(num_tokens, kDeltaWyChunkSize);

  // Mode A (preferred for single-sequence prefill, batch_size == 1):
  // Keep ALL heads + persistent FP32/BF16 state in SRAM, stripe along chunks only,
  // and execute inter-chunk recurrence via 2xMME GEMMs (A, B, C) with 0 HBM state roundtrips.
  if (batch_size == 1u) {
    const DeltaWySramLayout mme_min =
        compute_wy_layout(cfg.num_k_heads, gqa, 1u, cfg.head_k_dim, cfg.head_v_dim, true);
    if (mme_min.total_bytes <= sram_capacity_bytes) {
      uint32_t lo = 1u, hi = n_chunks;
      while (lo < hi) {
        const uint32_t mid = lo + (hi - lo + 1u) / 2u;
        if (compute_wy_layout(cfg.num_k_heads, gqa, mid, cfg.head_k_dim, cfg.head_v_dim, true)
                .total_bytes <= sram_capacity_bytes) {
          lo = mid;
        } else {
          hi = mid - 1u;
        }
      }
      const uint32_t n_c_stripes = div_ceil_u32(n_chunks, lo);
      const uint32_t stripe_c = div_ceil_u32(n_chunks, n_c_stripes);

      // Exact TPC & MME op counts for Mode A:
      //   TPC: 2 (state_load + state_store) + 2 * n_c_stripes (prep + solve64)
      //        + 2 * n_chunks (mme_pre + mme_post)
      const size_t tpc_ops = 2u + static_cast<size_t>(n_c_stripes) * 2u +
                             static_cast<size_t>(n_chunks) * 2u;
      size_t mme_ops = 0u;
      for (uint32_t c0 = 0u; c0 < n_chunks; c0 += stripe_c) {
        const uint32_t c_cnt = std::min(stripe_c, n_chunks - c0);
        mme_ops += count_stripe_intra_mme_ops(cfg.num_k_heads, gqa, c_cnt,
                                              cfg.head_k_dim, cfg.head_v_dim);
      }
      mme_ops += static_cast<size_t>(n_chunks) *
                 count_mme_scan_chunk_ops(cfg.num_k_heads, gqa, cfg.head_k_dim, cfg.head_v_dim);

      if (tpc_ops <= kMaxGraphTpcOps && mme_ops <= kMaxGraphMmeOps) {
        DeltaRulePlan p{};
        p.cfg = cfg;
        p.num_tokens = num_tokens;
        p.batch_size = batch_size;
        p.gqa_ratio = gqa;
        p.num_chunks = n_chunks;
        p.use_mme_scan = true;
        p.stripe_k_heads = cfg.num_k_heads;
        p.stripe_v_heads = cfg.num_v_heads;
        p.stripe_chunks = stripe_c;
        p.num_head_stripes = 1u;
        p.num_chunk_stripes = n_c_stripes;
        p.total_stripes = n_c_stripes;
        p.layout = compute_wy_layout(cfg.num_k_heads, gqa, stripe_c,
                                     cfg.head_k_dim, cfg.head_v_dim, true);
        p.sram_workspace_bytes = p.layout.total_bytes;
        p.total_tpc_ops = tpc_ops;
        p.total_mme_ops = mme_ops;
        p.fits_graph_budget = true;
        return p;
      }
    }
  }

  // Mode B (general multi-sequence varlen batch_size > 1, or tight SRAM / very long graph budget):
  // VRF-resident TPC inter-chunk scan with head-first striping (0 HBM state roundtrips)
  // falling back to 2D (head, chunk) striping when 1 key-head x all chunks exceeds SRAM.
  const DeltaWySramLayout min_lay =
      compute_wy_layout(1u, gqa, 1u, cfg.head_k_dim, cfg.head_v_dim, false);
  if (min_lay.total_bytes > sram_capacity_bytes) {
    throw std::invalid_argument(
        "DeltaRulePlan: even a single WY chunk (1 key-head x 64 tokens) requires " +
        std::to_string(min_lay.total_bytes) + " B > sram_capacity_bytes (" +
        std::to_string(sram_capacity_bytes) + " B)");
  }

  uint32_t stripe_k = 1u;
  uint32_t stripe_c = n_chunks;
  const DeltaWySramLayout one_hk_all_c =
      compute_wy_layout(1u, gqa, n_chunks, cfg.head_k_dim, cfg.head_v_dim, false);
  if (one_hk_all_c.total_bytes <= sram_capacity_bytes) {
    uint32_t max_k = 1u;
    for (uint32_t k = cfg.num_k_heads; k >= 1u; --k) {
      if (compute_wy_layout(k, gqa, n_chunks, cfg.head_k_dim, cfg.head_v_dim, false)
              .total_bytes <= sram_capacity_bytes) {
        max_k = k;
        break;
      }
    }
    const uint32_t min_h_stripes = div_ceil_u32(cfg.num_k_heads, max_k);
    stripe_k = div_ceil_u32(cfg.num_k_heads, min_h_stripes);
  } else {
    stripe_k = 1u;
    uint32_t lo = 1u, hi = n_chunks;
    while (lo < hi) {
      const uint32_t mid = lo + (hi - lo + 1u) / 2u;
      if (compute_wy_layout(1u, gqa, mid, cfg.head_k_dim, cfg.head_v_dim, false)
              .total_bytes <= sram_capacity_bytes) {
        lo = mid;
      } else {
        hi = mid - 1u;
      }
    }
    const uint32_t min_c_stripes = div_ceil_u32(n_chunks, lo);
    stripe_c = div_ceil_u32(n_chunks, min_c_stripes);
  }

  DeltaRulePlan p{};
  p.cfg = cfg;
  p.num_tokens = num_tokens;
  p.batch_size = batch_size;
  p.gqa_ratio = gqa;
  p.num_chunks = n_chunks;
  p.use_mme_scan = false;
  p.stripe_k_heads = stripe_k;
  p.stripe_v_heads = stripe_k * gqa;
  p.stripe_chunks = stripe_c;
  p.num_head_stripes = div_ceil_u32(cfg.num_k_heads, stripe_k);
  p.num_chunk_stripes = div_ceil_u32(n_chunks, stripe_c);
  p.total_stripes = p.num_head_stripes * p.num_chunk_stripes;
  p.layout = compute_wy_layout(stripe_k, gqa, stripe_c, cfg.head_k_dim, cfg.head_v_dim, false);
  p.sram_workspace_bytes = p.layout.total_bytes;

  p.total_tpc_ops = static_cast<size_t>(p.total_stripes) * 3u;
  p.total_mme_ops = 0u;
  for (uint32_t hk0 = 0u; hk0 < cfg.num_k_heads; hk0 += stripe_k) {
    const uint32_t hk_cnt = std::min(stripe_k, cfg.num_k_heads - hk0);
    for (uint32_t c0 = 0u; c0 < n_chunks; c0 += stripe_c) {
      const uint32_t c_cnt = std::min(stripe_c, n_chunks - c0);
      p.total_mme_ops += count_stripe_intra_mme_ops(hk_cnt, gqa, c_cnt,
                                                    cfg.head_k_dim, cfg.head_v_dim);
    }
  }
  p.fits_graph_budget =
      (p.total_tpc_ops <= kMaxGraphTpcOps) && (p.total_mme_ops <= kMaxGraphMmeOps);
  return p;
}

}  // namespace g2m::ops
