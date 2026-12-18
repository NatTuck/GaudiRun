#!/usr/bin/env python3
"""Open-Source Hygiene, Secret Scan, and Clean-Room License Gate.

Audits all public code, headers, CMake, TPC kernels, tools, deploy templates,
container manifests, README files, and docs/architecture.md to guarantee:
  1. ZERO secrets (API keys, Bearer tokens, private keys).
  2. ZERO hardcoded personal host paths (/home/<user>/, Windows drive paths).
  3. ZERO hardcoded private LAN IPs (192.168.*, 10.*) in public code/tools/deploy/docs.
  4. ZERO copyleft AGPL-3.0 license contamination.
  5. Presence of standard OSS root files (LICENSE, NOTICE, CONTRIBUTING.md, SECURITY.md, README.md, README.zh-CN.md).
"""
from __future__ import annotations

import pathlib
import re
import subprocess

PUBLIC_DIRS = ("apps", "src", "include", "cmake", "tpc", "tools", "deploy", "docs/images")
PUBLIC_ROOT_FILES = (
    "CMakeLists.txt",
    "Dockerfile",
    "docker-compose.yml",
    ".dockerignore",
    "LICENSE",
    "NOTICE",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "README.md",
    "README.zh-CN.md",
    "docs/architecture.md",
)

FROZEN_EXCLUSIONS = {
    "tools/dsv41_golden_oracle.py",
    "tools/tpc_vlm_spill_baseline.txt",
    "tools/check_oss_hygiene.py",
}

SECRET_PAT = re.compile(
    r"sk-[a-zA-Z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|"
    r"Authorization:\s*Bearer\s+(?!<)[a-zA-Z0-9._-]{20,}"
)
PERSONAL_PATH_PAT = re.compile(
    r"/home/(?!g2m\b)[a-zA-Z0-9._-]+/|[A-Z]:[\\/]+(?:Users|code)[\\/]",
    re.IGNORECASE,
)
PRIVATE_IP_PAT = re.compile(r"\b192\.168\.\d+\.\d+\b|\b10\.\d+\.\d+\.\d+\b")
COPYLEFT_PAT = re.compile(r"GNU AFFERO GENERAL PUBLIC LICENSE", re.IGNORECASE)


def collect_target_files(root: pathlib.Path) -> list[pathlib.Path]:
    files: set[pathlib.Path] = set()
    for d in PUBLIC_DIRS:
        pdir = root / d
        if not pdir.is_dir():
            continue
        for p in pdir.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            if "__pycache__" in rel or ".venv/" in rel or rel.endswith(".pyc") or rel.endswith(".bin"):
                continue
            if rel in FROZEN_EXCLUSIONS:
                continue
            files.add(p)
    for rel in PUBLIC_ROOT_FILES:
        p = root / rel
        if p.is_file():
            files.add(p)
    return sorted(files)


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    failures: list[str] = []

    for req in ("LICENSE", "NOTICE", "CONTRIBUTING.md", "SECURITY.md", "README.md", "README.zh-CN.md", "docs/architecture.md"):
        p = root / req
        if not p.is_file() or p.stat().st_size < 100:
            failures.append(f"missing or empty required OSS file: {req}")

    targets = collect_target_files(root)
    for p in targets:
        rel = p.relative_to(root).as_posix()
        try:
            txt = p.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            failures.append(f"unreadable file {rel}: {exc}")
            continue
        for lineno, line in enumerate(txt.splitlines(), 1):
            if SECRET_PAT.search(line):
                failures.append(f"[SECRET] {rel}:{lineno}: {line.strip()[:100]}")
            if PERSONAL_PATH_PAT.search(line):
                failures.append(f"[PERSONAL_PATH] {rel}:{lineno}: {line.strip()[:100]}")
            if PRIVATE_IP_PAT.search(line):
                failures.append(f"[PRIVATE_IP] {rel}:{lineno}: {line.strip()[:100]}")
            if COPYLEFT_PAT.search(line):
                failures.append(f"[COPYLEFT_FIREWALL] {rel}:{lineno}: {line.strip()[:100]}")

    try:
        tracked = subprocess.check_output(
            ["git", "ls-files"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).splitlines()
    except Exception:
        tracked = []
    for rel in tracked:
        if rel in FROZEN_EXCLUSIONS:
            continue
        p = root / rel
        if not p.is_file():
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        for lineno, line in enumerate(txt.splitlines(), 1):
            if SECRET_PAT.search(line):
                failures.append(f"[SECRET:TRACKED] {rel}:{lineno}: {line.strip()[:100]}")

    print(f"[check_oss_hygiene] scanned {len(targets)} public files (+ {len(tracked)} tracked files for secrets)")
    if failures:
        print(f"[FAIL] {len(failures)} OSS hygiene violation(s):")
        for f in failures[:50]:
            print(f"  - {f}")
        return 1
    print("[PASS] OSS hygiene, secret scan, private-IP/path sanitization, and clean-room license check passed (0 issues).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
