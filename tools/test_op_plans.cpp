// SPDX-License-Identifier: Apache-2.0
// L0 pure-CPU unit test for parameterized g2m::ops planners (MoePlan, AttentionPlan,
// BatchAttentionPlan, ArgmaxPlan, DeltaRulePlan) + dry-build New-Model Skeleton (ICD-V2-6).

#include "g2m/direct_mme.hpp"
#include "g2m/ops/attention_plan.hpp"
#include "g2m/ops/codegen.hpp"
#include "g2m/ops/linear_attn_plan.hpp"
#include "g2m/ops/moe_plan.hpp"
#include "g2m/ops/standard_specs.hpp"
#include "g2m/plan_builder.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {

using namespace g2m;
using namespace g2m::ops;

int g_pass = 0;
int g_fail = 0;

void check_true(bool cond, const char* msg) {
  if (cond) {
    ++g_pass;
  } else {
    ++g_fail;
    std::fprintf(stderr, "[FAIL] %s\n", msg);
  }
}

void test_moe_plans() {
  // BF16 Auto decode -> VpuStreaming, fits in 48 MiB SRAM
  {
    MoeConfig c{};
    c.num_tokens = 1;
    c.hidden_dim = 2048;
    c.inter_dim = 768;
    c.num_experts = 128;
    c.top_k = 8;
    c.quant_mode = MoeQuantMode::BF16;
    c.exec_mode = MoeExecMode::Auto;
    const auto p = MoePlan::plan(c);
    check_true(p.resolved_mode == MoeExecMode::VpuStreaming, "MoePlan BF16 T=1 Auto -> VpuStreaming");
    check_true(p.fits_in_sram && p.sram_workspace_bytes <= 48ull * 1024ull * 1024ull,
               "MoePlan BF16 T=1 fits 48 MiB SRAM");
    check_true((p.layout.logits_off % 256u) == 0u && (p.layout.x_buf_off % 256u) == 0u,
               "MoePlan 256B alignment");
  }

  // BlockFP8_128 prefill HybridMme with EP shard
  {
    MoeConfig c{};
    c.num_tokens = 256;
    c.hidden_dim = 2048;
    c.inter_dim = 768;
    c.num_experts = 128;
    c.local_begin = 32;
    c.local_experts = 32;
    c.top_k = 8;
    c.quant_mode = MoeQuantMode::BlockFP8_128;
    c.exec_mode = MoeExecMode::HybridMme;
    const auto p = MoePlan::plan(c);
    check_true(p.local_experts == 32u && p.resolved_mode == MoeExecMode::HybridMme,
               "MoePlan BlockFP8_128 HybridMme EP shard");
    check_true(p.mme_cap > 0u && p.mme_num_tiles > 0u, "MoePlan BlockFP8_128 valid tiles");
    check_true((p.layout.mme_w_slot0_off % 256u) == 0u && (p.layout.mme_w_slot1_off % 256u) == 0u,
               "MoePlan BlockFP8_128 256B SRAM slots");
  }

  // MXFP4 prefill HybridMme
  {
    MoeConfig c{};
    c.num_tokens = 512;
    c.hidden_dim = 2880;
    c.inter_dim = 2880;
    c.num_experts = 32;
    c.top_k = 4;
    c.quant_mode = MoeQuantMode::MXFP4;
    c.act_mode = MoeActMode::SiLU_OAI;
    c.clamp_limit = 7.0f;
    c.exec_mode = MoeExecMode::Auto;
    const auto p = MoePlan::plan(c);
    check_true(p.resolved_mode == MoeExecMode::HybridMme, "MoePlan MXFP4 T=512 Auto -> HybridMme");
    check_true(p.mme_chunk_experts >= 1u && p.workspace_bytes > 0u, "MoePlan MXFP4 workspace valid");
    check_true(p.fits_in_sram || p.uses_split_sram || p.workspace_bytes > 0u,
               "MoePlan MXFP4 memory domain valid");
  }
}

void test_attention_plans() {
  // GQA causal + sliding window + exact graph unit budget backed by MmeTemplate::count_activations
  {
    AttentionConfig c{};
    c.num_q_heads = 32;
    c.num_kv_heads = 8;
    c.head_dim = 128;
    c.q_len = 512;
    c.kv_len = 2048;
    c.causal = true;
    c.window_size = 512;
    c.q_start_offset = 1536;
    const auto ap = AttentionPlan::plan_auto(c);
    check_true(ap.gqa_group_size == 4u && ap.fits_graph_unit_budget(),
               "AttentionPlan::plan_auto fits graph budget");
    check_true(ap.sram_bytes_required <= 48ull * 1024ull * 1024ull,
               "AttentionPlan fits 48 MiB SRAM");
    check_true(ap.active_kv_tiles_for_q_tile(0u) < ap.kv_tiles.size(),
               "AttentionPlan sliding-window culls early KV tiles");
    check_true(ap.work_unit_budget(0u).mme_acts > 0u,
               "AttentionPlan uses MmeTemplate::count_activations");

    // Paged gather NHD & HND
    const uint32_t page_size = 64u;
    const uint32_t num_pages = (c.kv_len + page_size - 1u) / page_size;
    std::vector<int32_t> pt(num_pages);
    for (uint32_t i = 0; i < num_pages; ++i) pt[i] = static_cast<int32_t>(num_pages - 1u - i);
    const auto idx_nhd = ap.build_paged_gather_indices(pt, page_size, num_pages * page_size);
    check_true(idx_nhd.size() == ap.paged_gather_index_count(),
               "AttentionPlan NHD paged gather size exact");

    c.kv_layout = KvLayout::HND;
    const auto ap_hnd = AttentionPlan::plan_auto(c);
    const auto idx_hnd = ap_hnd.build_paged_gather_indices(pt, page_size, num_pages * page_size);
    check_true(idx_hnd.size() == ap_hnd.paged_gather_index_count(),
               "AttentionPlan HND paged gather size exact");
  }

  // Ragged batch attention prefix sums
  {
    AttentionConfig shared{};
    shared.num_q_heads = 16;
    shared.num_kv_heads = 4;
    shared.head_dim = 128;
    shared.kv_layout = KvLayout::NHD;
    shared.q_layout = KvLayout::NHD;
    shared.out_layout = KvLayout::NHD;
    std::vector<BatchAttentionRequest> reqs = {
        {1u, 128u, 127u, {0, 1}},
        {64u, 256u, 192u, {2, 3, 4, 5}},
        {16u, 64u, 48u, {6}},
    };
    const auto bp = BatchAttentionPlan::plan(shared, reqs, 64u, 8u * 64u);
    check_true(bp.total_q_tokens == 81u && bp.q_token_offsets.size() == 3u &&
                   bp.q_token_offsets[0] == 0u && bp.q_token_offsets[1] == 1u &&
                   bp.q_token_offsets[2] == 65u,
               "BatchAttentionPlan ragged prefix sums exact");
    check_true(!bp.flat_gather_indices.empty(), "BatchAttentionPlan packed gather indices");
  }

  // ArgmaxPlan
  {
    const auto am = plan_argmax(4u, 131072u);
    check_true(am.total_bytes > 0u && am.total_bytes == argmax_workspace_bytes(4u, 131072u),
               "ArgmaxPlan workspace bytes consistent");
  }
}

void test_delta_rule_plans() {
  // GDN Scalar batch=1 -> MME scan
  {
    DeltaRuleConfig c{};
    c.num_k_heads = 4;
    c.num_v_heads = 8;
    c.head_k_dim = 128;
    c.head_v_dim = 128;
    c.num_slots = 8;
    c.decay_mode = DeltaDecayMode::Scalar;
    c.state_dtype = DType::F32;
    const auto p1 = DeltaRulePlan::plan(c, 512u, 1u);
    check_true(p1.use_mme_scan && p1.fits_graph_budget &&
                   p1.sram_workspace_bytes <= 48ull * 1024ull * 1024ull,
               "DeltaRulePlan GDN batch=1 -> MME scan in 48 MiB SRAM");
    check_true((p1.layout.s_f32_off % 256u) == 0u && (p1.layout.o_intra_off % 256u) == 0u,
               "DeltaRulePlan 256B SRAM layout alignment");

    // batch > 1 -> varlen TPC scan fallback
    const auto pb = DeltaRulePlan::plan(c, 256u, 4u);
    check_true(!pb.use_mme_scan && pb.num_chunks > 0u,
               "DeltaRulePlan GDN batch=4 -> varlen fallback");
  }

  // KDA PerKey is intentionally rejected by WY chunked prefill planner (Scalar only)
  {
    DeltaRuleConfig c{};
    c.num_k_heads = 4;
    c.num_v_heads = 8;
    c.head_k_dim = 128;
    c.head_v_dim = 128;
    c.num_slots = 4;
    c.decay_mode = DeltaDecayMode::PerKey;
    bool threw = false;
    try {
      (void)DeltaRulePlan::plan(c, 128u, 1u);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check_true(threw, "DeltaRulePlan rejects PerKey KDA cleanly");
  }
}

void test_new_model_skeleton_dry_build() {
  // Proves a new model can wire MmeTemplate::synthesize + PlanGraphBuilder + op plans +
  // VLIW Codegen purely from Layer-1/1b (g2m_runtime + g2m_ops) with zero Synapse/HW calls.
  GemmParams gp{};
  gp.M = 128u;
  gp.N = 1024u;
  gp.K = 2048u;
  gp.dtype_in = DType::BF16;
  gp.dtype_out = DType::BF16;
  gp.trans_b = true;
  const MmeTemplate proj = MmeTemplate::synthesize(gp);
  check_true(!proj.descs.empty() && MmeTemplate::count_activations(gp) > 0u,
             "Skeleton MmeTemplate::synthesize ok");

  const auto rms_spec = make_bf16_rmsnorm_spec();
  const auto rms_bin = compile_codegen_vliw(rms_spec);
  check_true(!rms_bin.empty(), "Skeleton VLIW rmsnorm compiled");

  const uint64_t x_addr = 0x10000000ull;
  const uint64_t w_addr = 0x10100000ull;
  const uint64_t n_addr = 0x10200000ull;
  const uint64_t y_addr = 0x10300000ull;

  DirectTpcTensor tx{}; tx.addr = x_addr; tx.dtype = DType::BF16; tx.dims = 2; tx.sizes[0] = 2048u; tx.sizes[1] = 128u;
  DirectTpcTensor tw{}; tw.addr = w_addr; tw.dtype = DType::BF16; tw.dims = 1; tw.sizes[0] = 2048u;
  DirectTpcTensor tn{}; tn.addr = n_addr; tn.dtype = DType::BF16; tn.dims = 2; tn.sizes[0] = 2048u; tn.sizes[1] = 128u;

  PlanGraphBuilder g;
  const GraphTensor rms_ts[3] = {
      graph_tensor_read(tx, AddrRef::fixed(x_addr)),
      graph_tensor_read(tw, AddrRef::fixed(w_addr)),
      graph_tensor_write(tn, AddrRef::fixed(n_addr)),
  };
  const uint32_t eps_bits = 0x3727c5acu;  // 1e-5f
  g.add_tpc(0x80000000ull, rms_ts, std::span<const uint32_t>(&eps_bits, 1u), {128u, 1, 1, 1, 1}, 0u, 24u);
  g.add_mme(proj,
            AddrRef::fixed(n_addr), 128u * 2048u * 2u,
            AddrRef::fixed(0x11000000ull), 1024u * 2048u * 2u,
            AddrRef::fixed(y_addr), 128u * 1024u * 2u);
  const auto rep = g.finalize_to_audit_stages();
  check_true(rep.ok, "Skeleton PlanGraphBuilder dual-audit PASS");
}

}  // namespace

int main() {
  try {
    test_moe_plans();
    test_attention_plans();
    test_delta_rule_plans();
    test_new_model_skeleton_dry_build();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[FATAL] test_op_plans exception: %s\n", e.what());
    return 1;
  }
  std::printf("[test_op_plans] %d passed, %d failed\n", g_pass, g_fail);
  return (g_fail == 0) ? 0 : 1;
}
