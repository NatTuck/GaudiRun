#!/usr/bin/env python3
"""Multi-depth 4K / 16K / 64K / 128K Needle-in-a-Haystack Recall Gate for Phase P3-3."""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from typing import Any


FILLER_PARA = (
    "In distributed systems engineering, careful scheduling of compute kernels and communication "
    "collectives minimizes pipeline bubbles and preserves memory bandwidth utilization across "
    "accelerator topologies. Hardware telemetry logs record queue occupancy, DMA burst lengths, "
    "and cache hit ratios at sub-millisecond intervals for offline capacity planning.\n"
)

NEEDLE_CASES: list[tuple[int, float, str]] = [
    (4096, 0.50, "ATLAS-QUARTZ-7391"),
    (16384, 0.50, "ORION-COBALT-4829"),
    (64000, 0.15, "VEGA-AMETHYST-6104"),
    (64000, 0.50, "SIRIUS-TOPAZ-3572"),
    (64000, 0.85, "RIGEL-SAPPHIRE-9048"),
    (120000, 0.15, "CYGNUS-EMERALD-2185"),
    (120000, 0.50, "ALTAIR-GARNET-5467"),
    (120000, 0.85, "DENEB-BERYL-8913"),
    (256000, 0.15, "POLARIS-OPAL-3142"),
    (256000, 0.50, "ANTARES-ONYX-6729"),
    (256000, 0.85, "ARCTURUS-JADE-8405"),
    (500000, 0.15, "BETELGEUSE-RUBY-1953"),
    (500000, 0.50, "ALDEBARAN-PEARL-4287"),
    (500000, 0.85, "CAPELLA-AMBER-9614"),
    (1000000, 0.15, "PROCYON-ZIRCON-2847"),
    (1000000, 0.50, "CANOPUS-SPINEL-6391"),
    (1000000, 0.85, "SPICA-PERIDOT-5174"),
]


def http_json(base_url: str, path: str, payload: dict[str, Any] | None = None,
              timeout: float = 900.0) -> tuple[int, Any, float]:
    url = base_url.rstrip("/") + path
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=("POST" if payload is not None else "GET"))
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return resp.status, json.loads(raw), time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", default="/tmp/p3_3_needle.json")
    ap.add_argument("--min-ctx", type=int, default=0, help="Skip needle cases shorter than this token count")
    ap.add_argument("--max-ctx", type=int, default=0, help="Skip needle cases longer than this token count (0=no limit)")
    ap.add_argument("--max-tokens", type=int, default=64, help="Max completion tokens per needle probe")
    ap.add_argument("--timeout", type=float, default=900.0, help="HTTP request timeout in seconds per case")
    args = ap.parse_args()

    _, models, _ = http_json(args.url, "/v1/models", timeout=30.0)
    model = models["data"][0]["id"]
    _, health, _ = http_json(args.url, "/health", timeout=30.0)
    max_seq = int(health.get("max_seq_len", 32768))

    rows = []
    all_pass = True
    for target_toks, depth, code in NEEDLE_CASES:
        if target_toks + 256 > max_seq:
            continue
        if args.min_ctx > 0 and target_toks < args.min_ctx:
            continue
        if args.max_ctx > 0 and target_toks > args.max_ctx:
            continue
        # ~60 tokens per [Section XXXX] + filler_para (measured 60.0 tok/para -> 500K fits <=524416!)
        n_paras = max(20, int(target_toks / 60))
        insert_at = int(n_paras * depth)
        chunks = []
        for idx in range(n_paras):
            if idx == insert_at:
                chunks.append(
                    f"\n[CRITICAL ARCHIVE ENTRY] The verified vault authorization code is {code}. "
                    "Remember this exact code.\n"
                )
            chunks.append(f"[Section {idx:04d}] " + FILLER_PARA)
        prompt = (
            "Read the technical archive below carefully and extract the exact verified vault "
            "authorization code. Reply with ONLY the code.\n\n"
            + "".join(chunks)
            + "\nQuestion: What is the exact verified vault authorization code? Reply with ONLY the code."
        )
        _, resp, dt = http_json(
            args.url,
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": args.max_tokens,
                "temperature": 0.0,
            },
            timeout=args.timeout,
        )
        ch = resp["choices"][0]
        text = ch["message"].get("content", "") or ""
        usage = resp.get("usage", {})
        ptoks = int(usage.get("prompt_tokens", 0))
        ctoks = int(usage.get("completion_tokens", 0))
        fin = ch.get("finish_reason")
        ok = (code in text) and (fin == "stop")
        if not ok:
            all_pass = False
        tps = ptoks / max(dt, 1e-6)
        row = {
            "target_ctx": target_toks,
            "depth": depth,
            "prompt_tokens": ptoks,
            "completion_tokens": ctoks,
            "latency_s": round(dt, 3),
            "eff_tok_s": round(tps, 1),
            "passed": ok,
            "finish_reason": fin,
            "output": text.strip()[:80],
        }
        rows.append(row)
        print(
            f"[Needle {target_toks//1000}K d={depth:.2f}] prompt={ptoks} tok wall={dt:.3f}s "
            f"({tps:.1f} tok/s) -> {'PASS' if ok else 'FAIL'} out={row['output']!r}"
        )

    out_obj = {"max_seq_len": max_seq, "passed_count": sum(1 for r in rows if r["passed"]),
               "total": len(rows), "all_pass": all_pass and len(rows) > 0, "cases": rows}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"=== NEEDLE SUMMARY: {out_obj['passed_count']}/{out_obj['total']} PASS (max_seq={max_seq}) ===")
    return 0 if out_obj["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
