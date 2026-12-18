#!/usr/bin/env python3
"""Standardized wrapper around local gengchaogit/llm_speedtest (v3.5+) for Guadi-dev.

Runs reproducible offline benchmarks against g2m_server (default: 127.0.0.1:8081)
using a local llm_speedtest checkout (via --tool-dir or LLM_SPEEDTEST_DIR) and its
isolated .venv, archives JSON reports under <tool_dir>/reports/<timestamp>_<tag>/,
and optionally diffs against a saved baseline directory.

Never uploads to external leaderboards.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import subprocess
import sys
from typing import Any


DEFAULT_API_URL = "http://127.0.0.1:8081/v1"
DEFAULT_MODEL = "deepseek-v4.1-flash-g2m-dp4"
DEFAULT_HARDWARE = "4x Intel Gaudi2 HL-225 (DP4xEP4)"
DEFAULT_FRAMEWORK = "g2m_server (Direct-SCAL C++20)"
DEFAULT_QUANT = "MXFP4+FP8_143"


def find_tool_dir(explicit: str | None) -> pathlib.Path:
    candidates: list[pathlib.Path] = []
    if explicit:
        candidates.append(pathlib.Path(explicit))
    env_dir = os.environ.get("LLM_SPEEDTEST_DIR")
    if env_dir:
        candidates.append(pathlib.Path(env_dir))
    candidates.extend([
        pathlib.Path.cwd().parent / "llm_speedtest",
        pathlib.Path.home() / "llm_speedtest",
    ])
    for p in candidates:
        if (p / "python" / "llm_test_backend.py").is_file():
            return p
    raise FileNotFoundError(
        "Could not locate llm_speedtest repository (checked: "
        + ", ".join(str(c) for c in candidates)
        + "). Set --tool-dir or LLM_SPEEDTEST_DIR."
    )


def find_venv_python(tool_dir: pathlib.Path) -> pathlib.Path:
    if os.name == "nt":
        py = tool_dir / ".venv" / "Scripts" / "python.exe"
    else:
        py = tool_dir / ".venv" / "bin" / "python"
    if py.is_file():
        return py
    return pathlib.Path(sys.executable)


def detect_git_tag() -> str:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out or "nogit"
    except Exception:
        return "nogit"


def common_args(args: argparse.Namespace) -> list[str]:
    return [
        "--benchmark",
        "--api-url", args.api_url,
        "--api-key", args.api_key,
        "--model", args.model,
        "--timeout", str(args.timeout_ms),
        "--hardware", args.hardware,
        "--framework", args.framework,
        "--quantization", args.quantization,
    ]


def run_step(
    py: pathlib.Path,
    backend: pathlib.Path,
    label: str,
    extra: list[str],
    out_json: pathlib.Path,
) -> int:
    cmd = [str(py), "-u", str(backend), *extra, "--output", str(out_json)]
    print(f"\n================ [{label}] ================", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        print(f"ERROR: step [{label}] exited with code {proc.returncode}", file=sys.stderr, flush=True)
    return proc.returncode


def load_json(path: pathlib.Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def summarize_and_compare(cur_dir: pathlib.Path, base_dir: pathlib.Path | None) -> None:
    def fmt_delta(cur: float | None, base: float | None, lower_better: bool = False) -> str:
        if cur is None or base is None or base == 0:
            return ""
        pct = (cur - base) / abs(base) * 100.0
        sign = "+" if pct >= 0 else ""
        good = (pct <= 0) if lower_better else (pct >= 0)
        mark = "OK" if good else "REG"
        return f" ({sign}{pct:.1f}% {mark})"

    print("\n" + "=" * 88)
    print(f"Summary Archive: {cur_dir}")
    if base_dir:
        print(f"Compare Baseline: {base_dir}")
    print("=" * 88)

    for fname in [
        "run1_1d_sweep.json",
        "run1_quick_1d.json",
        "run3a_all6_c1_t07.json",
        "run3b_all6_c1_t00.json",
        "run3c_c4_general_t07.json",
        "run3c_c4_general_t00.json",
        "run3c_c4_code_t00.json",
        "run2_2d_matrix.json",
    ]:
        cur = load_json(cur_dir / fname)
        if not cur:
            continue
        base = load_json(base_dir / fname) if base_dir else None
        if base is None and base_dir and fname == "run1_quick_1d.json":
            base = load_json(base_dir / "run1_1d_sweep.json")
        mode = cur.get("benchmark_mode", "?")
        print(f"\n--- {fname} ({mode}) ---")
        if mode == "1d_sweep":
            b_map = {r["prompt_length"]: r for r in (base or {}).get("results", [])}
            for r in cur.get("results", []):
                L = r["prompt_length"]
                br = b_map.get(L, {})
                print(
                    f"  L={L:6d} | TTFT={r['ttft_p50_ms']:7.1f}ms{fmt_delta(r['ttft_p50_ms'], br.get('ttft_p50_ms'), True):<16} "
                    f"| Prefill={r['prefill_speed']:8.1f} t/s{fmt_delta(r['prefill_speed'], br.get('prefill_speed')):<16} "
                    f"| Decode={r['decode_tps']:6.1f} t/s{fmt_delta(r['decode_tps'], br.get('decode_tps')):<16} "
                    f"| ITL={r['itl_p50_ms']:5.1f}ms{fmt_delta(r['itl_p50_ms'], br.get('itl_p50_ms'), True)}"
                )
        elif mode == "sustained_decode" and cur.get("task_type") == "all":
            b_map = {r["task_type"]: r for r in (base or {}).get("all_tasks_results", [])}
            for r in cur.get("all_tasks_results", []):
                t = r["task_type"]
                br = b_map.get(t, {})
                itl = r.get("itl_stats", {}).get("p50")
                b_itl = br.get("itl_stats", {}).get("p50")
                print(
                    f"  {t:<12} | Pure={r['steady_decode_tps']:6.2f} t/s{fmt_delta(r['steady_decode_tps'], br.get('steady_decode_tps')):<16} "
                    f"| E2E={r.get('e2e_throughput_tps', 0):6.2f} t/s "
                    f"| ITL P50={itl or 0:5.1f}ms{fmt_delta(itl, b_itl, True)}"
                )
        elif mode == "sustained_decode":
            ss = cur.get("sustained_summary", {})
            bss = (base or {}).get("sustained_summary", {})
            itl = cur.get("quantiles", {}).get("itl", {}).get("p50")
            b_itl = (base or {}).get("quantiles", {}).get("itl", {}).get("p50")
            tps = cur.get("avg_decode_speed")
            b_tps = (base or {}).get("avg_decode_speed")
            print(
                f"  C={cur.get('concurrency')} {cur.get('task_type')} | Steady={tps:.2f} t/s{fmt_delta(tps, b_tps)} "
                f"| ITL P50={itl or 0:.2f}ms{fmt_delta(itl, b_itl, True)} "
                f"| Streams={ss.get('completed_streams', '?')}"
            )
        elif mode == "2d_matrix":
            for c in cur.get("results", []):
                if c.get("skipped"):
                    continue
                print(
                    f"  C={c['concurrency']:2d} L={c['context']:6d} | TTFT={c.get('ttft_ms', 0):7.1f}ms "
                    f"| Decode={c.get('decode_tps', 0):6.1f} t/s | Eff={c.get('effective_concurrency', '?')}"
                )


def main() -> int:
    ap = argparse.ArgumentParser(description="Run local gengchaogit/llm_speedtest presets against g2m_server")
    ap.add_argument(
        "--preset",
        choices=["quick", "1d", "2d", "all6", "all6_ab", "c4", "full", "web"],
        default="quick",
        help="Benchmark preset to run (or 'web' to launch local browser UI on http://127.0.0.1:<port>/)",
    )
    ap.add_argument("--api-url", default=DEFAULT_API_URL, help="Target OpenAI /v1 endpoint")
    ap.add_argument("--api-key", default="EMPTY", help="Bearer token")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Served model name")
    ap.add_argument("--max-tokens", type=int, default=256, help="Output token cap per request")
    ap.add_argument("--temperature", type=float, default=0.7, help="Default temperature for single-temp presets")
    ap.add_argument("--top-p", type=float, default=0.9, help="Default top_p for single-temp presets")
    ap.add_argument("--duration", type=float, default=12.0, help="Sustained decode window per task (sec)")
    ap.add_argument("--timeout-ms", type=int, default=180000, help="Per-request timeout (ms)")
    ap.add_argument("--port", type=int, default=18000, help="Local port for --preset web")
    ap.add_argument("--tool-dir", default=None, help="Path to local llm_speedtest repo")
    ap.add_argument("--out-dir", default=None, help="Directory to store JSON reports")
    ap.add_argument("--tag", default=None, help="Run label (default: git short HEAD)")
    ap.add_argument("--compare", default=None, help="Baseline report directory to diff against")
    ap.add_argument("--hardware", default=DEFAULT_HARDWARE)
    ap.add_argument("--framework", default=DEFAULT_FRAMEWORK)
    ap.add_argument("--quantization", default=DEFAULT_QUANT)
    args = ap.parse_args()

    tool_dir = find_tool_dir(args.tool_dir)
    py = find_venv_python(tool_dir)
    backend = tool_dir / "python" / "llm_test_backend.py"

    if args.preset == "web":
        print(f"Launching local llm_speedtest Web GUI on http://127.0.0.1:{args.port}/ ...")
        print(f"Target g2m_server: {args.api_url}  (model: {args.model}, api_key: {args.api_key})")
        return subprocess.run([str(py), str(backend), "--server", "--host", "127.0.0.1", "--port", str(args.port)]).returncode

    tag = args.tag or detect_git_tag()
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else (tool_dir / "reports" / f"{ts}_{tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = pathlib.Path(args.compare) if args.compare else None

    base_flags = common_args(args)
    rc = 0

    if args.preset == "quick":
        rc |= run_step(
            py, backend, "Quick 1D Sweep (512..64K)",
            base_flags + [
                "--benchmark-mode", "1d_sweep",
                "--concurrency", "1",
                "--contexts", "512,4096,16384,65536",
                "--max-tokens", str(min(args.max_tokens, 128)),
                "--temperature", str(args.temperature),
                "--top-p", str(args.top_p),
            ],
            out_dir / "run1_quick_1d.json",
        )
    if args.preset in ("1d", "full"):
        rc |= run_step(
            py, backend, "1D Context Sweep (512..128K)",
            base_flags + [
                "--benchmark-mode", "1d_sweep",
                "--concurrency", "1",
                "--contexts", "512,1024,2048,4096,8192,16384,32768,65536,131072",
                "--max-tokens", str(args.max_tokens),
                "--temperature", str(args.temperature),
                "--top-p", str(args.top_p),
            ],
            out_dir / "run1_1d_sweep.json",
        )
    if args.preset == "2d":
        rc |= run_step(
            py, backend, "2D Concurrency x Context Matrix",
            base_flags + [
                "--benchmark-mode", "2d_matrix",
                "--matrix-concurrency", "1,2,4",
                "--matrix-context", "512,2048,8192,32768",
                "--matrix-max-kv-tokens", "524288",
                "--max-tokens", str(args.max_tokens),
                "--temperature", str(args.temperature),
                "--top-p", str(args.top_p),
            ],
            out_dir / "run2_2d_matrix.json",
        )
    if args.preset in ("all6", "all6_ab", "full"):
        rc |= run_step(
            py, backend, f"All 6 Workloads C=1 (T={args.temperature})",
            base_flags + [
                "--benchmark-mode", "sustained_decode",
                "--task-type", "all",
                "--concurrency", "1",
                "--sustained-duration", str(args.duration),
                "--sustained-prompt-length", "256",
                "--max-tokens", str(args.max_tokens),
                "--temperature", str(args.temperature),
                "--top-p", str(args.top_p),
            ],
            out_dir / "run3a_all6_c1_t07.json",
        )
    if args.preset in ("all6_ab", "full"):
        rc |= run_step(
            py, backend, "All 6 Workloads C=1 (T=0.0 Greedy Control)",
            base_flags + [
                "--benchmark-mode", "sustained_decode",
                "--task-type", "all",
                "--concurrency", "1",
                "--sustained-duration", str(args.duration),
                "--sustained-prompt-length", "256",
                "--max-tokens", str(args.max_tokens),
                "--temperature", "0.0",
                "--top-p", "1.0",
            ],
            out_dir / "run3b_all6_c1_t00.json",
        )
    if args.preset in ("c4", "full"):
        rc |= run_step(
            py, backend, f"C=4 Sustained General (T={args.temperature})",
            base_flags + [
                "--benchmark-mode", "sustained_decode",
                "--task-type", "general",
                "--concurrency", "4",
                "--sustained-duration", str(args.duration),
                "--sustained-prompt-length", "128",
                "--max-tokens", str(args.max_tokens),
                "--temperature", str(args.temperature),
                "--top-p", str(args.top_p),
            ],
            out_dir / "run3c_c4_general_t07.json",
        )
        rc |= run_step(
            py, backend, "C=4 Sustained General (T=0.0)",
            base_flags + [
                "--benchmark-mode", "sustained_decode",
                "--task-type", "general",
                "--concurrency", "4",
                "--sustained-duration", str(args.duration),
                "--sustained-prompt-length", "128",
                "--max-tokens", str(args.max_tokens),
                "--temperature", "0.0",
                "--top-p", "1.0",
            ],
            out_dir / "run3c_c4_general_t00.json",
        )
        rc |= run_step(
            py, backend, "C=4 Sustained Code (T=0.0)",
            base_flags + [
                "--benchmark-mode", "sustained_decode",
                "--task-type", "code",
                "--concurrency", "4",
                "--sustained-duration", str(args.duration),
                "--sustained-prompt-length", "128",
                "--max-tokens", str(args.max_tokens),
                "--temperature", "0.0",
                "--top-p", "1.0",
            ],
            out_dir / "run3c_c4_code_t00.json",
        )

    summarize_and_compare(out_dir, base_dir)
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
