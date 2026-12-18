#!/usr/bin/env python3
"""Phase P9-1 General HTTP C1 Streaming Throughput & Quality Gate (pure Python 3 stdlib).

Measures single-stream (C1) SSE generation throughput across diverse general prompts
(coding, systems architecture, algorithms, technical prose, structured explanation)
with temperature=0.0 and max_tokens=256, reporting:
  - Per-prompt & aggregate Decode tok/s (token-to-token streaming window after TTFT)
  - Per-prompt & aggregate E2E tok/s (including HTTP + prefill TTFT)
  - TTFT, ITL p50 / p95, server /health avg_tok_per_step delta, anti-repetition check.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from typing import Any


PROMPTS: list[tuple[str, str]] = [
    (
        "coding_lru",
        "Write a clean, production-grade thread-safe LRU cache in Python with O(1) get/put "
        "using a doubly linked list and hash map, including type annotations and brief usage examples.",
    ),
    (
        "systems_ring",
        "Explain how a lock-free single-producer single-consumer (SPSC) ring buffer works in C++20, "
        "covering memory_order_acquire/release semantics, cache-line padding against false sharing, "
        "and wrap-around index arithmetic.",
    ),
    (
        "algo_dijkstra",
        "Write a complete C++ implementation of Dijkstra's shortest path algorithm using a binary "
        "min-heap priority queue, explain its time and space complexity, and discuss why negative edges break it.",
    ),
    (
        "arch_kv",
        "Write a concise technical overview of paged KV cache management and speculative decoding "
        "verification in modern LLM inference engines, explaining how batching and memory bandwidth interact.",
    ),
    (
        "sql_window",
        "Provide 4 practical PostgreSQL window function query examples (ROW_NUMBER, RANK, moving average, "
        "and LAG/LEAD) on an orders table with schema (order_id, customer_id, created_at, amount_cents).",
    ),
]


def http_json(base_url: str, path: str, timeout: float = 30.0) -> dict[str, Any]:
    req = urllib.request.Request(base_url.rstrip("/") + path, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def has_severe_repetition(text: str) -> bool:
    if len(text) < 120:
        return False
    tail = text[-120:]
    for n in (12, 20):
        chunk = tail[-n:]
        if chunk.strip() and tail.count(chunk) >= 5:
            return True
    return False


def run_c1_stream(base_url: str, model: str, prompt: str, max_tokens: int, timeout: float = 180.0) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")

    h0 = http_json(base_url, "/health")
    tok0 = int(h0.get("total_gen_tokens", 0))
    step0 = int(h0.get("total_decode_steps", 0))

    t0 = time.perf_counter()
    first_t: float | None = None
    chunk_times: list[float] = []
    parts: list[str] = []
    finish_reason: str | None = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except json.JSONDecodeError:
                continue
            ch0 = (ev.get("choices") or [{}])[0]
            if ch0.get("finish_reason") is not None:
                finish_reason = str(ch0["finish_reason"])
            delta = ch0.get("delta") or {}
            txt = delta.get("content") or delta.get("reasoning_content") or ""
            now = time.perf_counter()
            if txt:
                if first_t is None:
                    first_t = now
                chunk_times.append(now)
                parts.append(txt)
    t_end = time.perf_counter()

    h1 = http_json(base_url, "/health")
    gen_toks = int(h1.get("total_gen_tokens", 0)) - tok0
    gen_steps = int(h1.get("total_decode_steps", 0)) - step0
    wall_s = t_end - t0
    ttft_s = (first_t - t0) if first_t is not None else wall_s
    decode_s = max(1e-4, (t_end - first_t) if first_t is not None else wall_s)
    # First token is produced during prefill; remaining (gen_toks - 1) tokens are decode
    dec_toks = max(1, gen_toks - 1)
    decode_tps = dec_toks / decode_s
    e2e_tps = gen_toks / max(1e-4, wall_s)
    itls_ms = [(chunk_times[i] - chunk_times[i - 1]) * 1000.0 for i in range(1, len(chunk_times))]
    text = "".join(parts)
    rep = has_severe_repetition(text)
    return {
        "gen_tokens": gen_toks,
        "decode_steps": gen_steps,
        "tok_per_step": round(gen_toks / max(1, gen_steps), 3),
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "wall_s": round(wall_s, 3),
        "decode_s": round(decode_s, 3),
        "decode_tok_s": round(decode_tps, 1),
        "e2e_tok_s": round(e2e_tps, 1),
        "itl_p50_ms": round(statistics.median(itls_ms), 2) if itls_ms else 0.0,
        "itl_p95_ms": round(sorted(itls_ms)[int(0.95 * (len(itls_ms) - 1))], 2) if itls_ms else 0.0,
        "finish_reason": finish_reason,
        "rep_loop": rep,
        "ok": gen_toks >= max(16, max_tokens // 4) and not rep and finish_reason in ("stop", "length"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase P9-1 General HTTP C1 SSE Streaming Benchmark & Gate")
    ap.add_argument("--url", required=True, help="Base URL of g2m_server, e.g. http://127.0.0.1:8082")
    ap.add_argument("--max-tokens", type=int, default=256, help="Tokens per prompt (default 256)")
    ap.add_argument("--min-tok-s", type=float, default=200.0, help="Target HTTP C1 decode tok/s threshold (default 200.0)")
    ap.add_argument("--out", default="/tmp/p9_c1_serving.json", help="Output JSON path")
    args = ap.parse_args()

    models = http_json(args.url, "/v1/models")
    model = models["data"][0]["id"]

    # 1 short warmup request so lazy C1 DSpark plans are built before timing
    _ = run_c1_stream(args.url, model, "Say hello in one sentence.", 32)

    rows = []
    tot_dec_toks = 0
    tot_dec_s = 0.0
    tot_gen_toks = 0
    tot_wall_s = 0.0
    tot_steps = 0
    for name, prompt in PROMPTS:
        r = run_c1_stream(args.url, model, prompt, args.max_tokens)
        r["name"] = name
        rows.append(r)
        tot_dec_toks += max(1, r["gen_tokens"] - 1)
        tot_dec_s += r["decode_s"]
        tot_gen_toks += r["gen_tokens"]
        tot_wall_s += r["wall_s"]
        tot_steps += r["decode_steps"]
        print(
            f"[C1 {name:14s}] tok={r['gen_tokens']:3d} steps={r['decode_steps']:2d} ({r['tok_per_step']:.2f}/step) "
            f"ttft={r['ttft_ms']:6.1f}ms | Decode={r['decode_tok_s']:6.1f} tok/s | E2E={r['e2e_tok_s']:6.1f} tok/s "
            f"| itl_p50={r['itl_p50_ms']:4.1f}ms rep={r['rep_loop']} ok={r['ok']}",
            flush=True,
        )

    agg_decode = tot_dec_toks / max(1e-4, tot_dec_s)
    agg_e2e = tot_gen_toks / max(1e-4, tot_wall_s)
    avg_tps = tot_gen_toks / max(1, tot_steps)
    all_ok = all(r["ok"] for r in rows)
    passed = all_ok and (agg_decode >= args.min_tok_s)

    report = {
        "model": model,
        "max_tokens": args.max_tokens,
        "min_tok_s": args.min_tok_s,
        "agg_decode_tok_s": round(agg_decode, 1),
        "agg_e2e_tok_s": round(agg_e2e, 1),
        "avg_tok_per_step": round(avg_tps, 3),
        "all_prompts_ok": all_ok,
        "passed": passed,
        "cases": rows,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(
        f"=== HTTP C1 SUMMARY: Decode={agg_decode:.1f} tok/s | E2E={agg_e2e:.1f} tok/s "
        f"| tok/step={avg_tps:.2f} | ok={sum(r['ok'] for r in rows)}/{len(rows)} "
        f"| GATE(>={args.min_tok_s:.0f})={'PASS' if passed else 'FAIL'} ===",
        flush=True,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
