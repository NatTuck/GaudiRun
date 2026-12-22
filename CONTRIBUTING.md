# Contributing to g2m (Guadi-dev)

Thank you for your interest in contributing to `g2m`, a pure C++20 Direct-SCAL inference engine for Intel Gaudi2 (HL-225).

## Engineering Conservation Laws

All pull requests MUST uphold the repository's six core conservation laws:

1. **Zero Accuracy Compromise**: Every kernel, scheduler, and speculative decoding change must preserve 6-digit exact PPL/logprob parity (`tools/eval_ppl_logprob.py`), BF16 Golden Oracle exactness (`tools/dsv41_golden_oracle.py`), and `C1 == C4` batch invariance (`tools/eval_batch_invariance.py --require-c1-parity`).
2. **Zero Net New `G2M_*` Environment Variables**: New runtime/server knobs MUST be exposed as CLI flags on `g2m_server` / `g2m_dsv41_test`, never as new `G2M_*` environment variables. Enforced statically by `tools/check_phase4a_static_guards.py`.
3. **Byte-Exact HBM & `code_pool` Conservation**: On the reference 4-card Track C (`1M C64 AUTO`) profile, `synapse_free_bytes` must remain unchanged (`+0 B`) and SCAL `code_pool` residency must stay strictly within budget with `ev=0`.
4. **Zero TPC VLM Spill Regressions & Zero ABI Mismatches**: Every direct TPC kernel must pass `tools/check_direct_kernels.sh build/tpc` (no `LOOKUP*`/`CALC_FP_SPECIAL`, zero VLM spill regressions) and `tools/check_tpc_abi.py` (0 tensor/scalar count mismatches).
5. **Strict Library Layering**: Keep `g2m_runtime` and `g2m_serving` (and `g2m_text`) 100% model-agnostic. `test_runtime_serving_isolation` must link with zero `dsv41_*` or `engram` symbols.
6. **Strict Clean-Room Licensing**: Contributions must be original Apache-2.0 work (or compatible MIT/BSD/Apache-2.0 dependencies properly attributed in `NOTICE`). Never submit code copied or adapted from AGPL/GPL repositories.

## Local Build & Mandatory L0 Checks

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# L0 Static Guards, ABI, Kernel Spill, and OSS Hygiene
python3 tools/check_phase4a_static_guards.py
python3 tools/check_tpc_abi.py
bash tools/check_direct_kernels.sh build/tpc
python3 tools/check_oss_hygiene.py

# L0 Unit & Architectural Isolation Tests
./build/test_runtime_serving_isolation
./build/test_sram_layout
./build/test_sync_manager
./build/test_safety_guards
./build/test_prefix_nvme_l2
./build/test_guided_decoding
python3 tools/test_mtp_varlen.py
```

## README Authoring Standards

All updates to `README.md` and `README.zh-CN.md` (including new model backends and major releases) MUST follow these seven principles:

1. **Multi-Model Positioning First**: Headline, badges, opening summary, and overview explicitly reflect the multi-model engine; every supported model follows the same narrative template.
2. **Lead with Core Differentiators**: Foreground the engine's headline strengths (cold prefill throughput, multi-tier prefix cache reuse, multi-card scaling, and HBM efficiency) above the fold.
3. **Charts-First, Table-Light**: Keep the reading flow `Hero & compact overview → Benchmark SVGs → Quick Start → Architecture ideas → Changelog`. Prefer dual-theme (`-light.svg` / `-dark.svg`) charts highlighting the **best operating points per card count** over dense benchmark tables; keep raw full matrices in `docs/` empirical reports.
4. **Card-Count-Indexed Launch Guides**: Every model in Quick Start states minimal prep plus optimal flags grouped by card count (`1c / 2c / 4c / 8c`) and ready-to-run Docker Compose commands with zero obsolete flags or mounts.
5. **Idea-Driven & Symbol-Clean Prose**: Keep secondary sections (advanced features, architecture, release notes) concise and scannable as short high-level ideas and bullets. Omit internal C++ function, struct, or macro identifiers from READMEs; link to `docs/` for deep dives and full CLI references.
6. **Impact-Ranked Changelog, Hotfixes Last**: Place release notes near the end (never displacing benchmark charts), ordered by user and architectural impact, followed by a compact trailing `Notable Hotfixes` subsection.
7. **Empirical Integrity & Bilingual Parity**: Report only real-silicon measurements with explicit workload/suite qualifiers, never claim unpublished artifacts (e.g., unpushed container registries), and keep `README.md` and `README.zh-CN.md` 100% aligned in structure, charts, flags, and numbers.

## Pull Request Checklist

- [ ] Compiles cleanly under GCC 13+ with `-Wall -Wextra` (zero new warnings).
- [ ] All L0 tests and static/ABI/spill/hygiene gates pass (`0` failures).
- [ ] Silicon verification run on Gaudi2 hardware for any runtime, kernel, or scheduler change (with exact command, workload, and `G2M_PREFIX_CACHE_MB=0` conditions reported).
- [ ] No hardcoded personal paths, private LAN IPs, or secrets introduced.
- [ ] Documentation (`docs/architecture.md`, `README.md`, `README.zh-CN.md`) updated following `README Authoring Standards` if public flags, models, or architecture changed.
