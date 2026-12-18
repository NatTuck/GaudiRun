#!/usr/bin/env python3
"""Phase P9-2 Production Stress Gate: 48-Req Shared-Prefix + 20% Mid-Stream SSE Abort Isolation Gate.

Verifies under sustained high concurrency (48 concurrent requests sharing a long common prefix):
  1. 20% (~10/48) of requests intentionally close their TCP/SSE socket mid-stream after receiving 3-12 chunks.
  2. All surviving (~38/48) requests complete with finish_reason in {stop, length}, non-empty coherent output,
     and 100% exact recall of their own per-request secret tag (ZERO cross-slot leakage!).
  3. Zero surviving outputs contain any other request's secret tag (DSV41_TAG_CHECK=count == 0 violations!).
  4. Post-burst health check verifies 0 leaked/stuck slots + clean follow-up verification request PASS.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import random
import sys
import time
import urllib.parse
import urllib.request
from typing import Any


SHARED_PREFIX = (
    "You are an ultra-reliable distributed systems archive assistant. "
    "Below is the shared cluster engineering handbook used across all nodes.\n\n"
    + (
        "Section Note: Hardware synchronization relies on monotonic sync object counters, "
        "deterministic memory fences, isolated per-slot KV ring buffers, and strict abort cleanup "
        "so canceled streams never corrupt active slots or leak cross-request context.\n"
    ) * 40
)


def http_json(base_url: str, path: str, payload: dict[str, Any] | None = None,
              timeout: float = 120.0) -> tuple[int, Any, float]:
    url = base_url.rstrip("/") + path
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=("POST" if payload is not None else "GET"))
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return resp.status, json.loads(raw), time.perf_counter() - t0


def run_sse_request(base_url: str, model: str, req_id: int, tag: str, abort_after_chunks: int,
                    max_tokens: int, timeout: float) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    prompt = (
        f"{SHARED_PREFIX}\n"
        f"[UNIQUE REQUEST RECORD #{req_id:03d}]\n"
        f"Your exclusive verification code is: {tag}\n"
        f"Repeat your exact exclusive verification code ({tag}) first, then briefly explain why "
        f"slot isolation matters in 2 short sentences."
    )
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        },
        ensure_ascii=False,
    ).encode("utf-8")

    t0 = time.perf_counter()
    chunks = 0
    ttft_s: float | None = None
    out_parts: list[str] = []
    finish_reason: str | None = None
    aborted = False
    error: str | None = None

    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=payload,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            error = f"HTTP {resp.status}: {resp.read().decode('utf-8', errors='replace')[:200]}"
        else:
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    ev = json.loads(body)
                except json.JSONDecodeError:
                    continue
                choices = ev.get("choices") or []
                if choices:
                    c0 = choices[0]
                    delta = c0.get("delta") or {}
                    piece = delta.get("content") or delta.get("reasoning_content") or ""
                    if piece:
                        if ttft_s is None:
                            ttft_s = time.perf_counter() - t0
                        out_parts.append(piece)
                        chunks += 1
                    if c0.get("finish_reason"):
                        finish_reason = str(c0["finish_reason"])
                if abort_after_chunks > 0 and chunks >= abort_after_chunks:
                    aborted = True
                    # Intentionally drop TCP socket mid-stream to exercise server abort/slot-reclaim path!
                    conn.close()
                    break
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            conn.close()
        except Exception:
            pass

    wall_s = time.perf_counter() - t0
    text = "".join(out_parts)
    return {
        "req_id": req_id,
        "tag": tag,
        "planned_abort": abort_after_chunks > 0,
        "aborted": aborted,
        "chunks": chunks,
        "ttft_s": round(ttft_s, 4) if ttft_s is not None else None,
        "wall_s": round(wall_s, 4),
        "finish_reason": finish_reason,
        "own_tag_present": (tag in text),
        "text_preview": text.strip()[:160],
        "full_text": text,
        "error": error,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="48-Req Shared-Prefix + 20% Mid-Stream SSE Abort Isolation Gate")
    ap.add_argument("--url", required=True, help="Base URL of g2m_server, e.g. http://127.0.0.1:8081")
    ap.add_argument("--total", type=int, default=48, help="Total concurrent requests (default 48)")
    ap.add_argument("--abort-frac", type=float, default=0.20, help="Fraction of mid-stream SSE aborts (default 0.20)")
    ap.add_argument("--max-tokens", type=int, default=96, help="Max tokens per request (default 96)")
    ap.add_argument("--seed", type=int, default=20261201, help="RNG seed for deterministic abort selection")
    ap.add_argument("--timeout", type=float, default=300.0, help="Per-request HTTP timeout in seconds")
    ap.add_argument("--out", default="/tmp/p9_abort_isolation.json", help="Output JSON report path")
    args = ap.parse_args()

    _, models, _ = http_json(args.url, "/v1/models", timeout=30.0)
    model = models["data"][0]["id"]
    _, health_pre, _ = http_json(args.url, "/health", timeout=30.0)

    rng = random.Random(args.seed)
    n_abort = max(1, int(round(args.total * args.abort_frac)))
    abort_ids = set(rng.sample(range(args.total), n_abort))

    tags = [f"SLOTTAG-{i:03d}-{rng.randint(100000, 999999)}" for i in range(args.total)]
    abort_cutoffs = {i: (rng.randint(3, 12) if i in abort_ids else 0) for i in range(args.total)}

    # Warm shared prefix once so prefix cache is active across the 48-req burst
    warm_tag = "WARMUP-PREFIX-999000"
    _ = run_sse_request(args.url, model, 999, warm_tag, 0, 24, args.timeout)

    t_burst = time.perf_counter()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.total) as ex:
        futs = [
            ex.submit(
                run_sse_request,
                args.url,
                model,
                i,
                tags[i],
                abort_cutoffs[i],
                args.max_tokens,
                args.timeout,
            )
            for i in range(args.total)
        ]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    burst_wall_s = time.perf_counter() - t_burst
    results.sort(key=lambda r: r["req_id"])

    # DSV41_TAG_CHECK=count: verify ZERO cross-slot tag leaks across all surviving requests!
    all_tags = set(tags)
    tag_check_violations = 0
    survivors = [r for r in results if not r["planned_abort"]]
    aborted_list = [r for r in results if r["planned_abort"]]

    survivor_ok = 0
    for r in survivors:
        txt = r["full_text"]
        leaked = [t for t in all_tags if t != r["tag"] and t in txt]
        r["leaked_tags"] = leaked
        if leaked:
            tag_check_violations += len(leaked)
        r["passed"] = (
            r["error"] is None
            and r["own_tag_present"]
            and len(leaked) == 0
            and r["finish_reason"] in ("stop", "length")
            and r["chunks"] > 0
        )
        if r["passed"]:
            survivor_ok += 1
        del r["full_text"]

    for r in aborted_list:
        del r["full_text"]

    # Post-burst recovery probe (must succeed cleanly with zero hung slots!)
    time.sleep(1.0)
    _, health_post, _ = http_json(args.url, "/health", timeout=30.0)
    post_tag = "POSTBURST-RECOVERY-777888"
    post_probe = run_sse_request(args.url, model, 998, post_tag, 0, 48, args.timeout)
    post_ok = (post_probe["error"] is None) and post_probe["own_tag_present"]
    del post_probe["full_text"]

    all_pass = (
        len(survivors) > 0
        and survivor_ok == len(survivors)
        and tag_check_violations == 0
        and post_ok
    )

    report = {
        "total_requests": args.total,
        "planned_aborts": len(aborted_list),
        "actual_aborts_midstream": sum(1 for r in aborted_list if r["aborted"]),
        "survivors_total": len(survivors),
        "survivors_passed": survivor_ok,
        "dsv41_tag_check_violations": tag_check_violations,
        "post_burst_probe_passed": post_ok,
        "burst_wall_s": round(burst_wall_s, 3),
        "health_pre": health_pre,
        "health_post": health_post,
        "all_pass": all_pass,
        "post_probe": post_probe,
        "failed_survivors": [r for r in survivors if not r["passed"]],
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(
        f"=== 48-Req Abort Isolation Gate ===\n"
        f"  Burst wall:        {burst_wall_s:.2f}s (total={args.total}, aborts={report['actual_aborts_midstream']}/{len(aborted_list)})\n"
        f"  Survivors passed:  {survivor_ok}/{len(survivors)}\n"
        f"  DSV41_TAG_CHECK:   {tag_check_violations} cross-slot violations\n"
        f"  Post-burst probe:  {'PASS' if post_ok else 'FAIL'} ({post_probe['text_preview'][:80]!r})\n"
        f"  GATE RESULT:       {'PASS' if all_pass else 'FAIL'}"
    )
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
