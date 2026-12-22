#!/usr/bin/env python3
"""Static Archive-Level Layer Isolation Gate (Stage M0 S2 Refactoring).

Runs `nm -C` across the model-agnostic static archives:
  - libg2m_runtime.a          (Layer 1: bare-metal Direct-SCAL runtime)
  - libg2m_serving.a          (Layer 2: prefix radix cache, model-agnostic serving)
  - libg2m_vision.a           (Layer 2: dual-backend HPU/Sidecar vision encoder & pipeline)
  - libg2m_text.a             (Layer 2b: tokenizer, Tekken v15, guided FSM)
  - libg2m_server_frontend.a  (Layer 2c: OpenAI HTTP routes + CLI)

Fails closed if ANY symbol matching `dsv41|engram|mistral5` (case-insensitive) appears.
Supports `--self-test` which compiles a temporary `.o` with a fake `dsv41_fake_leak`
symbol, archives it with `ar rcs`, and verifies this checker detects and rejects it.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
import tempfile

FORBIDDEN_PAT = re.compile(r"(dsv41|engram|mistral5)", re.IGNORECASE)
ARCHIVES = (
    "libg2m_runtime.a",
    "libg2m_ops.a",
    "libg2m_serving.a",
    "libg2m_vision.a",
    "libg2m_text.a",
    "libg2m_server_frontend.a",
)


def scan_archive(ar_path: pathlib.Path) -> list[str]:
    if not ar_path.is_file():
        return [f"[MISSING] {ar_path}"]
    out = subprocess.check_output(["nm", "-C", str(ar_path)], text=True, stderr=subprocess.STDOUT)
    leaks: list[str] = []
    cur_obj = ""
    for line in out.splitlines():
        if line.endswith(":") and not line.startswith(" "):
            cur_obj = line[:-1]
            continue
        if FORBIDDEN_PAT.search(line):
            leaks.append(f"{ar_path.name}({cur_obj}): {line.strip()}")
    return leaks


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="g2m_iso_selftest_") as td:
        d = pathlib.Path(td)
        src = d / "leak.c"
        obj = d / "leak.o"
        ar = d / "libfake.a"
        src.write_text("int dsv41_fake_leak_symbol(void) { return 42; }\n", encoding="utf-8")
        subprocess.check_call(["cc", "-c", str(src), "-o", str(obj)])
        subprocess.check_call(["ar", "rcs", str(ar), str(obj)])
        leaks = scan_archive(ar)
        if not leaks:
            print("[FAIL] --self-test: checker FAILED to detect injected dsv41_fake_leak_symbol!", file=sys.stderr)
            return 1
        print(f"[PASS] --self-test: mutation detected ({len(leaks)} hit(s)): {leaks[0]}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify archive-level L1/L2/L2b/L2c layer isolation via nm -C")
    ap.add_argument("--build-dir", default="build", help="CMake build directory containing libg2m_*.a")
    ap.add_argument("--self-test", action="store_true", help="Run negative mutation self-test")
    args = ap.parse_args()

    if args.self_test:
        if run_self_test() != 0:
            return 1

    bdir = pathlib.Path(args.build_dir)
    all_leaks: list[str] = []
    for name in ARCHIVES:
        ar_path = bdir / name
        leaks = scan_archive(ar_path)
        print(f"[check_layer_isolation] {name}: {len(leaks)} leak(s)")
        all_leaks.extend(leaks)

    if all_leaks:
        print(f"\n[FAIL] {len(all_leaks)} layer-isolation leak(s) detected:", file=sys.stderr)
        for lk in all_leaks[:50]:
            print(f"  - {lk}", file=sys.stderr)
        return 1
    print("[PASS] Archive-level isolation verified: 0 dsv41|engram|mistral5 symbols across all 6 archives.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
