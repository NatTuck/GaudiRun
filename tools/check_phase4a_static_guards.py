#!/usr/bin/env python3
"""Phase 4A W0.1 (SE-5) L0 Static Guard & Governance Audit Gate.

Enforces fail-closed invariants and switch budgets statically on source files:
  1. ZERO silent fallback MME selectors in src/ (all pick_*_mme / pick_b sites must fail-closed).
  2. D4 fail-closed guard (`validate_dfly2_offload_compat`) active in `src/dsv41_engine.cpp`.
  3. Zero net new tuning `G2M_*` env vars vs Phase 3D sealed `2c12162` baseline (engine=16, server=18).
  4. `G2MKVT v1` 32-byte ABI static_asserts present in `include/g2m/kv_trace.hpp`.
  5. ZERO relative-ratio `speedup >=` pass gates in `tools/eval_*.py`.
  6. Prints exact baseline inventory of `cfg_.max_slots * 6` and `[16 *` sites for Wave 1.1 tracking.
"""
from __future__ import annotations

import pathlib
import re
import sys


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    failures: list[str] = []

    # 1. Check all pick_*_mme / pick_b definitions in src/ & include/
    mme_guard_hdr = root / "include" / "g2m" / "mme_selector_guards.hpp"
    if not mme_guard_hdr.is_file():
        failures.append("missing include/g2m/mme_selector_guards.hpp")
    else:
        htxt = mme_guard_hdr.read_text(encoding="utf-8")
        for fn in (
            "validate_dfly2_offload_compat",
            "pick_verify_mme_checked",
            "pick_verify_b_mme_checked",
            "pick_draft_mme_checked",
            "pick_draft_tloc_mme_checked",
            "pick_draft_m_mme_checked",
            "pick_dfly_mme_checked",
            "pick_dfly_b_mme_checked",
        ):
            if fn not in htxt:
                failures.append(f"missing fail-closed helper {fn} in mme_selector_guards.hpp")

    # Verify target source files call the checked helpers and have no raw fallback chains
    expected_calls = {
        "src/dsv41_dspark.cpp": ["pick_verify_mme_checked"],
        "src/dsv41_dspark_emit.cpp": [
            "pick_verify_mme_checked",
            "pick_draft_mme_checked",
            "pick_draft_tloc_mme_checked",
            "pick_draft_m_mme_checked",
        ],
        "src/dsv41_dspark_batch.cpp": ["pick_verify_mme_checked"],
        "src/dsv41_dspark_plans.cpp": ["pick_verify_b_mme_checked", "pick_draft_mme_checked"],
        "src/dsv41_dfly2.cpp": ["pick_dfly_mme_checked", "pick_dfly_b_mme_checked"],
        "src/dsv41_engine.cpp": ["validate_dfly2_offload_compat"],
    }
    for rel, syms in expected_calls.items():
        txt = (root / rel).read_text(encoding="utf-8")
        for s in syms:
            if s not in txt:
                failures.append(f"{rel} does not invoke {s}")

    # Scan for any new unguarded `pick_*_mme` lambda/function lacking checked/throw
    for p in list((root / "src").glob("*.cpp")) + list((root / "include" / "g2m").glob("*.hpp")):
        txt = p.read_text(encoding="utf-8", errors="replace")
        lines = txt.splitlines()
        for idx, ln in enumerate(lines):
            if re.search(r"\bauto\s+pick_[a-z0-9_]*mme\s*=", ln) or re.search(r"\bpick_[a-z0-9_]*mme\s*\(", ln):
                if "checked" in ln or "mme_selector_guards" in str(p):
                    continue
                if re.search(r"\bauto\s+pick_[a-z0-9_]*mme\s*=", ln):
                    block = "\n".join(lines[idx : idx + 12])
                    if "_checked(" not in block and "throw " not in block:
                        failures.append(f"unguarded MME selector at {p.relative_to(root)}:{idx + 1}")

    # Scan for any unguarded inline silent-fallback MME ternary chain in dspark/dfly2 paths
    inline_fallback_pat = re.compile(
        r"==\s*(?:48|40|8)\)\s*\?[^;\n]+:\s*&?mme_[a-zA-Z0-9_]+_t(?:96|80|16)_"
    )
    for p in list((root / "src").glob("dsv41_dspark*.cpp")) + [root / "src" / "dsv41_dfly2.cpp"]:
        if not p.is_file():
            continue
        for idx, ln in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if inline_fallback_pat.search(ln):
                failures.append(f"unguarded inline MME ternary fallback at {p.relative_to(root)}:{idx}: {ln.strip()}")

    # 2. Check G2M_* switch budget: ZERO net new G2M_* env vars vs sealed 2c12162 baseline
    sealed_eng_envs = {
        "G2M_C1_T12", "G2M_C1_TREE", "G2M_COMM_TIER", "G2M_DECODER_REPLAY_TAIL",
        "G2M_DFLY2_DIR", "G2M_DIRECT_VERIFY_ECB", "G2M_DSPARK", "G2M_EP4_LUT_PATH",
        "G2M_HBM_FP8_LAYERS", "G2M_HOST_KV_OFFLOAD", "G2M_MTP_CONF_TEMP",
        "G2M_MTP_VARLEN", "G2M_PF_MACRO_T", "G2M_PF_PROFILE", "G2M_RECIPE_CACHE",
        "G2M_SRAM_PROFILE",
    }
    sealed_srv_envs = {
        "G2M_API_KEY", "G2M_CB_SNAPSHOT", "G2M_CB_TEST_NAN", "G2M_CHUNKED_PREFILL_SLICE",
        "G2M_CIRCUIT_BREAKER", "G2M_DECODER_REPLAY_TAIL", "G2M_DEFAULT_MAX_TOKENS",
        "G2M_DEFAULT_TEMPERATURE", "G2M_DEFAULT_TOP_P", "G2M_FLIGHT_RECORDER",
        "G2M_FLIGHT_RECORDER_PATH", "G2M_LOG_REQUESTS", "G2M_MAX_QUEUE",
        "G2M_PREFILL_SHARE_PCT", "G2M_PREFIX_CACHE_MB", "G2M_PREFIX_DISK_DIR",
        "G2M_SERVING_PROFILE", "G2M_SSE_KEEPALIVE_SEC",
    }
    env_pat = re.compile(r'"(G2M_[A-Z0-9_]+)"')
    eng_envs: set[str] = set()
    for p in list((root / "src").glob("*.cpp")) + list((root / "src").glob("*.hpp")) + list((root / "include" / "g2m").glob("*.hpp")):
        eng_envs.update(env_pat.findall(p.read_text(encoding="utf-8", errors="replace")))
    srv_envs: set[str] = set()
    for p in (root / "apps").glob("g2m_server*.cpp"):
        srv_envs.update(env_pat.findall(p.read_text(encoding="utf-8", errors="replace")))
    new_eng = sorted(eng_envs - sealed_eng_envs)
    new_srv = sorted(srv_envs - sealed_srv_envs)
    print(f"[INFO] Unique G2M_* env symbols: engine/src={len(eng_envs)} (sealed=16, new={len(new_eng)}), "
          f"g2m_server={len(srv_envs)} (sealed=18, new={len(new_srv)})")
    if new_eng:
        failures.append(f"unauthorized new engine G2M_* env vars vs 2c12162: {new_eng}")
    if new_srv:
        failures.append(f"unauthorized new server G2M_* env vars vs 2c12162: {new_srv}")

    # 3. Check G2MKVT v1 32B ABI static_asserts
    kvt_hdr = root / "include" / "g2m" / "kv_trace.hpp"
    if not kvt_hdr.is_file():
        failures.append("missing include/g2m/kv_trace.hpp")
    else:
        ktxt = kvt_hdr.read_text(encoding="utf-8")
        if "sizeof(G2mKvTraceHeader) == 32" not in ktxt or "sizeof(G2mKvTraceRecordHeader) == 32" not in ktxt:
            failures.append("G2MKVT v1 32B static_assert missing in include/g2m/kv_trace.hpp")

    # 4. Check ZERO relative-ratio `speedup >=` pass gates in tools/eval_*.py
    for p in sorted((root / "tools").glob("eval_*.py")):
        txt = p.read_text(encoding="utf-8", errors="replace")
        for idx, ln in enumerate(txt.splitlines(), 1):
            if re.search(r"\bspeedup\s*(>=|>)\s*[0-9.]", ln) and not ln.lstrip().startswith("#"):
                failures.append(f"relative speedup pass gate found at {p.relative_to(root)}:{idx}: {ln.strip()}")

    # 5. Phase 4A W5a Constant-T folding & hardcoded-[16* 0-tolerance FAIL gate
    inv_max_slots6: list[str] = []
    inv_16_mul: list[str] = []
    scan_files = sorted(
        list((root / "src").glob("*.cpp"))
        + list((root / "include" / "g2m").glob("*.hpp"))
        + list((root / "apps").glob("g2m_server*.cpp"))
        + list((root / "apps").glob("g2m_server*.hpp"))
    )
    for p in scan_files:
        for idx, ln in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if ("max_slots * 6" in ln or "max_slots*6" in ln or
                "kMaxSlotsPerRank * 6" in ln or "kMaxSlotsPerRank*6" in ln):
                inv_max_slots6.append(f"{p.relative_to(root)}:{idx}: {ln.strip()}")
            if "[16 *" in ln or "[16*" in ln:
                inv_16_mul.append(f"{p.relative_to(root)}:{idx}: {ln.strip()}")
    print(f"[INFO] Wave 5a Constant-T static guard: max_slots*6={len(inv_max_slots6)}, [16*={len(inv_16_mul)}")
    for item in inv_max_slots6:
        print(f"  [FAIL:max_slots*6] {item}")
        failures.append(f"forbidden max_slots*6 pattern: {item}")
    for item in inv_16_mul:
        print(f"  [FAIL:[16*]        {item}")
        failures.append(f"forbidden [16* hardcoded buffer: {item}")

    if failures:
        print("\n[FAIL] Phase 4A static guard violations:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\n[PASS] Phase 4A L0 static guards & governance audit passed (0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
