// SPDX-License-Identifier: Apache-2.0
// L0 CPU + optional L1 Silicon validation for HazardEngine, tpc_validate, and PlanGraphBuilder.
//   ./test_hazard_engine                       # Pure CPU L0 tests (zero card access)
//   ./test_hazard_engine --silicon [--module N] # L1 silicon 2-MME RAW chain + validation guard
#include "g2m/direct_mme.hpp"
#include "g2m/graph.hpp"
#include "g2m/hazard_engine.hpp"
#include "g2m/plan_builder.hpp"
#include "g2m/runtime.hpp"
#include "g2m/sync_audit.hpp"
#include "g2m/tpc_validate.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const std::string& what) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] %s\n", what.c_str());
    }
}

template <typename Fn>
void check_throws(Fn&& fn, const std::string& what) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, what);
}

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

void test_hazard_engine_core() {
    using namespace g2m;
    // 1. Same-domain RAW / WAR / WAW & disjoint non-overlap
    {
        HazardEngine he;
        auto bufA = Interval::make(AddrRef::fixed(0x1000), 256);
        auto bufB = Interval::make(AddrRef::fixed(0x2000), 256);
        auto bufC = Interval::make(AddrRef::fixed(0x3000), 256);
        auto w0 = he.add_op(EngineKind::Mme, 1, {bufA}, {bufB});
        check(w0.mme == 0 && w0.tpc == 0, "hazard: op0 has empty wait");
        auto w1 = he.add_op(EngineKind::Tpc, 1, {bufB}, {bufC});
        check(w1.mme == 1 && w1.tpc == 0, "hazard: RAW waits on MME#1");
        auto w2 = he.add_op(EngineKind::Mme, 1, {bufC}, {bufA});
        // Transitive reduction: MME#2 waits on TPC#1 (which already waited on MME#1).
        check(w2.tpc == 1 && w2.mme == 0, "hazard: transitive reduction drops MME#1");
        auto w3 = he.add_op(EngineKind::Tpc, 1, {Interval::make(AddrRef::fixed(0x8000), 64)},
                            {Interval::make(AddrRef::fixed(0x9000), 64)});
        check(w3.mme == 0 && w3.tpc == 0, "hazard: disjoint op has empty wait");
    }

    // 2. Pitfall #16 shared TPC SOB barrier insertion
    {
        HazardEngine he;
        auto x = Interval::make(AddrRef::fixed(0x1000), 128);
        auto y = Interval::make(AddrRef::fixed(0x2000), 128);
        auto z = Interval::make(AddrRef::fixed(0x3000), 128);
        he.add_op(EngineKind::Tpc, 1, {}, {x});        // TPC#1 writes x
        he.add_op(EngineKind::Tpc, 1, {}, {y});        // TPC#2 independent write y
        he.add_op(EngineKind::Mme, 1, {x}, {z});       // MME#1 waits on TPC#1
        auto fg = he.finalize_graph();
        check(fg.shared_tpc_barriers_added >= 1, "hazard: Pitfall #16 inserts barrier before TPC#2");
        check(fg.tpc_waits.size() == 2 && fg.tpc_waits[1].tpc == 1, "hazard: TPC#2 waits on TPC#1");
    }

    // 3. Cross-domain PatchSlot alias tracking + INT64_MIN / UINT64_MAX safety
    {
        HazardEngine he;
        auto p1 = Interval::make(AddrRef::patched(1, 0), 1024);
        auto p2 = Interval::make(AddrRef::patched(2, 0), 1024);
        he.add_op(EngineKind::Mme, 1, {}, {p1});
        he.add_op(EngineKind::Tpc, 1, {p2}, {});
        auto pairs = he.unique_alias_pairs();
        check(pairs.size() == 1, "alias: cross-domain unordered pair captured");
        check_throws([&]() {
            HazardEngine::validate_runtime_aliases(pairs, {0, 0x10000, 0x10200});
        }, "alias: overlapping PatchSlots throw");
        HazardEngine::validate_runtime_aliases(pairs, {0, 0x10000, 0x20000});
        check(true, "alias: disjoint PatchSlots pass");

        // Forced disjoint requirement survives barrier()
        he.barrier();
        he.add_disjoint_requirement(p1, p2);
        auto pairs2 = he.unique_alias_pairs();
        check(!pairs2.empty(), "alias: forced disjoint requirement survives barrier");

        // INT64_MIN negative offset must underflow cleanly without signed UB
        auto iv_min = Interval::make(AddrRef::patched(1, std::numeric_limits<int64_t>::min()), 8);
        uint64_t lo = 0, len = 0;
        check_throws([&]() { (void)iv_min.resolve({0, 0x10000}, lo, len); }, "alias: INT64_MIN underflow throws");
        check_throws([&]() {
            (void)Interval::make(AddrRef::fixed(std::numeric_limits<uint64_t>::max() - 4), 16);
        }, "alias: fixed VA overflow throws");
    }

    // 4. Fork-Join multi-stream race analyzer
    {
        using Step = ForkJoinStepDesc;
        auto buf = Interval::make(AddrRef::fixed(0x4000), 128);
        int comm_tok = 0;
        check_throws([&]() {
            std::vector<Step> s(3);
            s[0].kind = Step::Kind::Compute; s[0].writes = {buf};
            s[1].kind = Step::Kind::CommLaunch; s[1].comm_identity = &comm_tok; s[1].wait_steps = {0}; s[1].reads = {buf};
            s[2].kind = Step::Kind::Compute; s[2].writes = {buf};  // concurrent overwrite!
            (void)analyze_fork_join_races(s);
        }, "fork_join: catches concurrent Compute overwrite during CommLaunch");

        std::vector<Step> ok_steps(4);
        ok_steps[0].kind = Step::Kind::Compute; ok_steps[0].writes = {buf};
        ok_steps[1].kind = Step::Kind::CommLaunch; ok_steps[1].comm_identity = &comm_tok; ok_steps[1].wait_steps = {0}; ok_steps[1].reads = {buf};
        ok_steps[2].kind = Step::Kind::ComputeWaitComm; ok_steps[2].wait_comm_step = 1;
        ok_steps[3].kind = Step::Kind::Compute; ok_steps[3].writes = {buf};
        auto fj_pairs = analyze_fork_join_races(ok_steps);
        check(fj_pairs.empty(), "fork_join: joined overwrite is race-free");
    }
}

void test_tpc_validators() {
    using namespace g2m;
    // Tensor validation
    DirectTpcTensor t1 = tpc_tensor_2d(0x1000, DType::BF16, 128, 64);
    check(validate_tpc_tensor_desc(t1) == 128u * 64u * 2u, "tpc_val: 2D compact span");

    // addr == 0 allowed (optional kernel slot) & inactive dims ignored
    DirectTpcTensor t_zero{};
    t_zero.addr = 0;
    t_zero.dtype = DType::F32;
    t_zero.dims = 1;
    t_zero.sizes[0] = 16;
    t_zero.sizes[1] = 0;  // inactive dim 1 must be ignored
    check(validate_tpc_tensor_desc(t_zero) == 64u, "tpc_val: addr=0 and inactive dims ignored");

    DirectTpcTensor t_bad_dim = t1;
    t_bad_dim.dims = 6;
    check_throws([&]() { (void)validate_tpc_tensor_desc(t_bad_dim); }, "tpc_val: dims=6 throws");
    DirectTpcTensor t_bad_sz = t1;
    t_bad_sz.sizes[1] = 0;
    check_throws([&]() { (void)validate_tpc_tensor_desc(t_bad_sz); }, "tpc_val: active size=0 throws");
    DirectTpcTensor t_ov{};
    t_ov.dims = 3;
    t_ov.dtype = DType::F32;
    t_ov.sizes[0] = 100000;
    t_ov.sizes[1] = 100000;
    t_ov.sizes[2] = 2;
    check_throws([&]() { (void)validate_tpc_tensor_desc(t_ov); }, "tpc_val: compact stride > UINT32_MAX throws");

    // Grid validation: split_dim > 24 MUST be accepted!
    validate_tpc_grid_launch({1024, 512, 1, 1, 1}, 0, 24, 0);
    check(true, "tpc_val: grid[split_dim]=1024 > 24 allowed");
    check_throws([&]() { validate_tpc_grid_launch({0, 1, 1, 1, 1}, 0, 24); }, "tpc_val: grid[0]=0 throws");
    check_throws([&]() { validate_tpc_grid_launch({16, 1, 1, 1, 1}, 5, 24); }, "tpc_val: split_dim=5 throws");
    check_throws([&]() { validate_tpc_grid_launch({16, 1, 1, 1, 1}, 0, 25); }, "tpc_val: tpcs=25 throws");

    // 24-box validator
    TpcBoxLaunchParams bp{};
    bp.grid[0] = 24; bp.box[0] = 1;
    validate_tpc_box_launch(bp);
    check(true, "tpc_box: 24 boxes valid");
    bp.grid[0] = 25;
    check_throws([&]() { validate_tpc_box_launch(bp); }, "tpc_box: 25 boxes throws");
    bp.enable_two_boxes = true;
    bp.two_box_dim = 0;
    bp.box[0] = 2;
    bp.two_box_tpc_idx = 1;
    validate_tpc_box_launch(bp);
    check(true, "tpc_box: two-box split covers 25");
}

void test_plan_graph_builder_cpu() {
    using namespace g2m;
    GemmParams gp;
    gp.M = 128; gp.K = 128; gp.N = 128;
    gp.dtype_in = DType::BF16; gp.dtype_out = DType::BF16;
    const MmeTemplate tmpl = MmeTemplate::synthesize(gp);

    // 1. Linear MME -> TPC -> MME -> TPC
    {
        PlanGraphBuilder gb;
        gb.add_mme(tmpl, AddrRef::fixed(0x10000), 32768, AddrRef::fixed(0x20000), 32768, AddrRef::fixed(0x30000), 32768);
        GraphTensor t_in = graph_tensor_read(tpc_tensor_2d(0x30000, DType::BF16, 128, 128), AddrRef::fixed(0x30000));
        GraphTensor t_out = graph_tensor_write(tpc_tensor_2d(0x40000, DType::BF16, 128, 128), AddrRef::fixed(0x40000));
        GraphTensor ts0[2] = {t_in, t_out};
        gb.add_tpc(0x1000, ts0, {}, {128, 1, 1, 1, 1}, 0, 24);
        gb.add_mme(tmpl, AddrRef::fixed(0x40000), 32768, AddrRef::fixed(0x50000), 32768, AddrRef::fixed(0x60000), 32768);
        GraphTensor t_in2 = graph_tensor_read(tpc_tensor_2d(0x60000, DType::BF16, 128, 128), AddrRef::fixed(0x60000));
        GraphTensor t_out2 = graph_tensor_write(tpc_tensor_2d(0x70000, DType::BF16, 128, 128), AddrRef::fixed(0x70000));
        GraphTensor ts1[2] = {t_in2, t_out2};
        gb.add_tpc(0x2000, ts1, {}, {128, 1, 1, 1, 1}, 0, 24);
        auto rep = gb.finalize_to_audit_stages();
        check(rep.ok && rep.errors.empty() && rep.warnings.empty(), "pgb linear: dual-audit 0 errors/0 warnings");
    }

    // 2. Diamond fork-join (multi-producer MME + TPC joined by final TPC)
    {
        PlanGraphBuilder gb;
        gb.add_mme(tmpl, AddrRef::fixed(0x10000), 32768, AddrRef::fixed(0x20000), 32768, AddrRef::fixed(0x30000), 32768);
        GraphTensor tw[1] = {graph_tensor_write(tpc_tensor_2d(0x40000, DType::BF16, 128, 128), AddrRef::fixed(0x40000))};
        gb.add_tpc(0x1000, tw, {}, {128, 1, 1, 1, 1}, 0, 24);
        GraphTensor join_t[3] = {
            graph_tensor_read(tpc_tensor_2d(0x30000, DType::BF16, 128, 128), AddrRef::fixed(0x30000)),
            graph_tensor_read(tpc_tensor_2d(0x40000, DType::BF16, 128, 128), AddrRef::fixed(0x40000)),
            graph_tensor_write(tpc_tensor_2d(0x50000, DType::BF16, 128, 128), AddrRef::fixed(0x50000)),
        };
        gb.add_tpc(0x2000, join_t, {}, {128, 1, 1, 1, 1}, 0, 24);
        auto rep = gb.finalize_to_audit_stages();
        check(rep.ok && rep.errors.empty() && rep.warnings.empty(), "pgb diamond join: dual-audit 0 errors/0 warnings");
    }

    // 3. Independent parallel same-engine branches -> automatic fence 2/3 alternation
    {
        PlanGraphBuilder gb;
        // Branch A: MME0 -> TPC0
        gb.add_mme(tmpl, AddrRef::fixed(0x10000), 32768, AddrRef::fixed(0x20000), 32768, AddrRef::fixed(0x30000), 32768);
        // Branch B: MME1 -> TPC1 (disjoint buffers)
        gb.add_mme(tmpl, AddrRef::fixed(0x40000), 32768, AddrRef::fixed(0x50000), 32768, AddrRef::fixed(0x60000), 32768);
        // TPC0 waits on MME0, TPC1 waits on MME1 (independent producers -> must avoid fence credit-stealing!)
        GraphTensor ta[2] = {
            graph_tensor_read(tpc_tensor_2d(0x30000, DType::BF16, 128, 128), AddrRef::fixed(0x30000)),
            graph_tensor_write(tpc_tensor_2d(0x70000, DType::BF16, 128, 128), AddrRef::fixed(0x70000)),
        };
        GraphTensor tb[2] = {
            graph_tensor_read(tpc_tensor_2d(0x60000, DType::BF16, 128, 128), AddrRef::fixed(0x60000)),
            graph_tensor_write(tpc_tensor_2d(0x80000, DType::BF16, 128, 128), AddrRef::fixed(0x80000)),
        };
        gb.add_tpc(0x1000, ta, {}, {128, 1, 1, 1, 1}, 0, 24);
        gb.add_tpc(0x2000, tb, {}, {128, 1, 1, 1, 1}, 0, 24);
        std::vector<SyncStageDesc> stages;
        auto rep = gb.finalize_to_audit_stages(&stages);
        check(rep.ok && rep.errors.empty() && rep.warnings.empty(), "pgb parallel branches: dual-audit 0 errors/0 warnings");
    }

    // 4. Interleaved Pitfall #16 TPC + MME graph
    {
        PlanGraphBuilder gb;
        GraphTensor t0[1] = {graph_tensor_write(tpc_tensor_2d(0x10000, DType::BF16, 64, 64), AddrRef::fixed(0x10000))};
        GraphTensor t1[1] = {graph_tensor_write(tpc_tensor_2d(0x20000, DType::BF16, 64, 64), AddrRef::fixed(0x20000))};
        gb.add_tpc(0x1000, t0, {}, {64, 1, 1, 1, 1}, 0, 24);
        gb.add_tpc(0x2000, t1, {}, {64, 1, 1, 1, 1}, 0, 24);
        gb.add_mme(tmpl, AddrRef::fixed(0x10000), 8192, AddrRef::fixed(0x30000), 32768, AddrRef::fixed(0x40000), 32768);
        auto rep = gb.finalize_to_audit_stages();
        check(gb.shared_tpc_barriers_added() >= 1, "pgb pitfall16: barrier added");
        check(rep.ok && rep.errors.empty() && rep.warnings.empty(), "pgb pitfall16: dual-audit 0 errors/0 warnings");
    }

    // 5. Reject unaligned fixed MME address & invalid TPC tensor
    {
        PlanGraphBuilder gb;
        check_throws([&]() {
            gb.add_mme(tmpl, AddrRef::fixed(0x10004), 32768, AddrRef::fixed(0x20000), 32768, AddrRef::fixed(0x30000), 32768);
        }, "pgb: rejects non-128B aligned fixed MME addr");
        DirectTpcTensor bad = tpc_tensor_2d(0x1000, DType::BF16, 0, 64);
        GraphTensor bt[1] = {graph_tensor_write(bad, AddrRef::fixed(0x1000))};
        check_throws([&]() { gb.add_tpc(0x1000, bt, {}, {64, 1, 1, 1, 1}, 0, 24); }, "pgb: rejects size=0 TPC tensor");
    }
}

void run_silicon_test(int module_id) {
    using namespace g2m;
    DirectRuntime::ensure_scal_config();
    Device dev(module_id);
    Stream stream(dev);
    run_direct_anchor(dev, stream);
    DirectRuntime rt(dev);

    constexpr uint32_t M = 128, K = 128, N = 128;
    constexpr size_t kElems = size_t(M) * K;
    constexpr size_t kBytes = kElems * 2u;

    std::vector<uint16_t> hA(kElems), hB(kElems), hE(kElems), hD(kElems, 0);
    for (size_t i = 0; i < kElems; ++i) {
        hA[i] = f32_to_bf16(0.05f * std::sin(float(i) * 0.013f));
        hB[i] = f32_to_bf16(0.05f * std::cos(float(i) * 0.017f));
        hE[i] = f32_to_bf16(0.05f * std::sin(float(i) * 0.021f + 0.3f));
    }

    auto ref_matmul = [&](const std::vector<float>& X, const std::vector<float>& Y) {
        std::vector<float> Z(kElems, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < K; ++k) acc += X[size_t(m) * K + k] * Y[size_t(k) * N + n];
                Z[size_t(m) * N + n] = acc;
            }
        }
        return Z;
    };
    std::vector<float> fA(kElems), fB(kElems), fE(kElems);
    for (size_t i = 0; i < kElems; ++i) {
        fA[i] = bf16_to_f32(hA[i]);
        fB[i] = bf16_to_f32(hB[i]);
        fE[i] = bf16_to_f32(hE[i]);
    }
    auto fC = ref_matmul(fA, fB);
    // Hardware MME1 writes intermediate C as BF16 before MME2 reads it (RAW hazard).
    for (float& v : fC) v = bf16_to_f32(f32_to_bf16(v));
    auto fD = ref_matmul(fC, fE);
    for (float& v : fD) v = bf16_to_f32(f32_to_bf16(v));

    DeviceBuffer dA(dev, kBytes), dB(dev, kBytes), dC(dev, kBytes), dE(dev, kBytes), dD(dev, kBytes);
    rt.pdma_h2d_sync(hA.data(), dA.address(), kBytes);
    rt.pdma_h2d_sync(hB.data(), dB.address(), kBytes);
    rt.pdma_h2d_sync(hE.data(), dE.address(), kBytes);

    GemmParams gp;
    gp.M = M; gp.K = K; gp.N = N;
    gp.dtype_in = DType::BF16; gp.dtype_out = DType::BF16;
    const MmeTemplate tmpl = MmeTemplate::synthesize(gp);

    // 2-MME RAW chain built purely via PlanGraphBuilder (auto SOB + dual-audit).
    DirectPlan plan(rt);
    plan.set_prof_tag("hazard_raw_2mme");
    PlanGraphBuilder gb(plan);
    gb.add_mme(tmpl, AddrRef::fixed(dA.address()), kBytes,
               AddrRef::fixed(dB.address()), kBytes,
               AddrRef::fixed(dC.address()), kBytes);
    gb.add_mme(tmpl, AddrRef::fixed(dC.address()), kBytes,
               AddrRef::fixed(dE.address()), kBytes,
               AddrRef::fixed(dD.address()), kBytes);
    const auto rep = gb.audit_and_prepare();
    check(rep.ok && rep.errors.empty() && rep.warnings.empty(), "silicon: dual-audit ok (0 err, 0 warn)");

    (void)plan.run();
    rt.download_sync(dD.address(), hD.data(), kBytes);

    double dot = 0.0, n_ref = 0.0, n_got = 0.0;
    for (size_t i = 0; i < kElems; ++i) {
        const double r = fD[i];
        const double g = bf16_to_f32(hD[i]);
        dot += r * g;
        n_ref += r * r;
        n_got += g * g;
    }
    const double cos_sim = (n_ref > 0.0 && n_got > 0.0) ? (dot / std::sqrt(n_ref * n_got)) : 0.0;
    std::printf("[test_hazard_engine] silicon 2-MME RAW chain COS=%.7f\n", cos_sim);
    check(cos_sim >= 0.99999, "silicon: 2-MME RAW chain COS >= 0.99999");

    // Verify DirectPlan::add_tpc_grid rejects bad tensor/grid before touching HW.
    DirectPlan bad_plan(rt);
    DirectTpcTensor bad_t = tpc_tensor_2d(0x1000, DType::BF16, 0, 16);
    DirectTpcTensor ts[1] = {bad_t};
    check_throws([&]() {
        bad_plan.add_tpc_grid(0x1000, ts, {}, {16, 1, 1, 1, 1}, 0, 24);
    }, "silicon: add_tpc_grid rejects invalid tensor desc");
    DirectTpcTensor ok_t = tpc_tensor_2d(0x1000, DType::BF16, 16, 16);
    DirectTpcTensor ok_ts[1] = {ok_t};
    check_throws([&]() {
        bad_plan.add_tpc_grid(0x1000, ok_ts, {}, {0, 1, 1, 1, 1}, 0, 24);
    }, "silicon: add_tpc_grid rejects grid[0]==0");
}

}  // namespace

int main(int argc, char** argv) {
    bool silicon = false;
    int module_id = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--silicon") silicon = true;
        else if (a == "--module" && i + 1 < argc) module_id = std::atoi(argv[++i]);
    }

    test_hazard_engine_core();
    test_tpc_validators();
    test_plan_graph_builder_cpu();
    if (silicon) {
        run_silicon_test(module_id);
    }

    std::printf("[test_hazard_engine] mode=%s checks=%d failures=%d -> %s\n",
                silicon ? "silicon" : "cpu", g_checks, g_failures, (g_failures == 0) ? "PASS" : "FAIL");
    return (g_failures == 0) ? 0 : 1;
}
