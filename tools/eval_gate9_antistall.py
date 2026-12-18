#!/usr/bin/env python3
"""Gate 9: 125K Cold Prefill Injection Anti-Stall SLA Evaluator (Phase 9A-M1/M3).

Protocol:
  1. Launches N concurrent active streaming decode clients against g2m_server
     (`stream=true, ignore_eos=true, temperature=0.0`), recording exact monotonic
     inter-token latency (ITL) for every SSE chunk.
  2. Once active streams are steadily decoding, injects a genuinely COLD 125K-token
     prompt (unique per-run content, verifies cached_tokens == 0) concurrently.
  3. Measures ITL P50 / P95 / P99 / max_itl strictly during the 125K prefill injection
     window and across the entire run.

Hard SLA Gate (Phase 9A):
  - prompt_tokens >= 125,000 and cached_tokens == 0
  - ITL P99 < 230.0 ms
  - max_itl < 250.0 ms
  - 0 Stalls (no gap >= 250 ms, 0 errors, 0 stream drops)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import math
import random
import sys
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import List


@dataclass
class StreamRecord:
    stream_id: int
    start_mono: float = 0.0
    first_tok_mono: float = 0.0
    end_mono: float = 0.0
    tok_times: List[float] = field(default_factory=list)
    tok_count: int = 0
    error: str = ""


def percentile(xs: List[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def parse_url(base_url: str) -> tuple[str, int]:
    u = urllib.parse.urlsplit(base_url)
    host = u.hostname or "127.0.0.1"
    port = u.port or (443 if u.scheme == "https" else 80)
    return host, port


def http_get_json(host: str, port: int, path: str, timeout: float = 10.0) -> dict:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        if resp.status != 200:
            raise RuntimeError(f"GET {path} failed HTTP {resp.status}: {raw[:200]}")
        return json.loads(raw)
    finally:
        conn.close()


def run_sse_completion(
    host: str,
    port: int,
    endpoint: str,
    payload: dict,
    rec: StreamRecord,
    ready_evt: threading.Event | None = None,
    stop_after_evt: threading.Event | None = None,
    timeout: float = 300.0,
) -> None:
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    rec.start_mono = time.monotonic()
    try:
        conn.request(
            "POST",
            endpoint,
            body=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Connection": "close",
            },
        )
        resp = conn.getresponse()
        if resp.status != 200:
            rec.error = f"HTTP {resp.status}: {resp.read().decode('utf-8', errors='replace')[:300]}"
            return

        # Read SSE line-by-line from raw socket buffer
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            choices = obj.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            delta = c0.get("delta") if isinstance(c0.get("delta"), dict) else {}
            txt = c0.get("text")
            piece = txt if isinstance(txt, str) else (delta.get("content") or delta.get("reasoning_content") or "")
            # Record every real emitted decode chunk (even if ignore_eos=true emits an empty-decoded EOS token)
            is_decode_chunk = bool(piece) or (c0.get("finish_reason") is None and ("content" in delta or "text" in c0))
            if is_decode_chunk:
                now = time.monotonic()
                if rec.tok_count == 0:
                    rec.first_tok_mono = now
                    if ready_evt is not None:
                        ready_evt.set()
                rec.tok_times.append(now)
                rec.tok_count += 1
                if stop_after_evt is not None and stop_after_evt.is_set() and rec.tok_count >= 16:
                    # Graceful early client close only after injection + post-injection tail finished
                    break
    except Exception as exc:
        rec.error = f"{type(exc).__name__}: {exc}"
    finally:
        rec.end_mono = time.monotonic()
        if ready_evt is not None:
            ready_evt.set()
        conn.close()


def build_cold_token_ids(target_tokens: int, seed: int) -> List[int]:
    """Builds a deterministic cold token-ID prompt of EXACT length `target_tokens`
    (guaranteed unique across runs and 100% valid within DeepSeek-V4.1-Flash vocab).
    """
    rng = random.Random(seed)
    # Safe common ASCII/word token range [1000..40000) (avoids BOS/EOS/129264 special tokens)
    ids = [0]  # BOS
    # Mix unique salt header + structured prose-like token IDs
    ids.extend(rng.randint(1000, 39999) for _ in range(target_tokens - 1))
    return ids


def run_cold_injection(host: str, port: int, prompt_ids: List[int], timeout: float = 300.0) -> dict:
    payload = {
        "model": "DeepSeek-V4.1-Flash",
        "prompt": prompt_ids,
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    t_start = time.monotonic()
    t_first = 0.0
    usage = {}
    err = ""
    toks = 0
    try:
        conn.request(
            "POST",
            "/v1/completions",
            body=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Connection": "close",
            },
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err = f"HTTP {resp.status}: {resp.read().decode('utf-8', errors='replace')[:300]}"
        else:
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj.get("usage"), dict):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices and (choices[0].get("text") or ""):
                    if toks == 0:
                        t_first = time.monotonic()
                    toks += 1
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
    finally:
        t_end = time.monotonic()
        conn.close()
    return {
        "t_start": t_start,
        "t_first": t_first,
        "t_end": t_end,
        "ttft_s": (t_first - t_start) if t_first > 0 else -1.0,
        "wall_s": t_end - t_start,
        "gen_tokens": toks,
        "usage": usage,
        "error": err,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Gate 9: 125K Cold Prefill Injection Anti-Stall SLA Evaluator")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--inject-tokens", type=int, default=125000)
    ap.add_argument("--active-streams", type=int, default=2)
    ap.add_argument("--active-max-tokens", type=int, default=12000)
    ap.add_argument("--warmup-sec", type=float, default=1.5)
    ap.add_argument("--p99-limit-ms", type=float, default=230.0)
    ap.add_argument("--max-limit-ms", type=float, default=250.0)
    ap.add_argument("--require-cold-cache", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    host, port = parse_url(args.url)
    h0 = http_get_json(host, port, "/health")
    print(
        f"[gate9] server ready: topo={h0.get('topology')} max_seq={h0.get('max_seq_len')} "
        f"active_slice={h0.get('chunked_prefill_active_slice')} pfx_mb={h0.get('prefix_cache_mb')}",
        flush=True,
    )
    if args.require_cold_cache and int(h0.get("prefix_cache_mb", -1)) != 0:
        print(f"[gate9] ERROR: --require-cold-cache set but prefix_cache_mb={h0.get('prefix_cache_mb')}", file=sys.stderr)
        return 2

    # Pre-generate cold 125K token prompt before starting active streams so client CPU never stalls
    seed = int(time.time() * 1000) & 0x7FFFFFFF
    cold_ids = build_cold_token_ids(args.inject_tokens, seed)

    recs = [StreamRecord(stream_id=i) for i in range(args.active_streams)]
    ready_evts = [threading.Event() for _ in range(args.active_streams)]
    done_inject_evt = threading.Event()

    base_prompts = [
        "Write a detailed technical essay explaining virtual memory page tables, TLB shootdowns, NUMA affinity, and cache coherence protocols in modern multiprocessor systems:\n",
        "Explain the complete mathematical derivation of transformer attention, rotary position embeddings, KV cache quantization, and speculative decoding verification:\n",
        "Describe distributed consensus algorithms including Raft, Paxos, Viewstamped Replication, and linearizable log compaction in production storage engines:\n",
        "Provide an in-depth guide to high-throughput HTTP/2 and TCP congestion control, kernel bypass I/O, and tail-latency mitigation in microservices:\n",
    ]

    threads: List[threading.Thread] = []
    for i in range(args.active_streams):
        payload = {
            "model": "DeepSeek-V4.1-Flash",
            "messages": [{"role": "user", "content": f"[run={seed} stream={i}] " + base_prompts[i % len(base_prompts)]}],
            "max_tokens": args.active_max_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": True,
        }
        t = threading.Thread(
            target=run_sse_completion,
            args=(host, port, "/v1/chat/completions", payload, recs[i], ready_evts[i], done_inject_evt, 360.0),
            daemon=True,
        )
        t.start()
        threads.append(t)

    # Wait until every active stream has emitted its first token
    for ev in ready_evts:
        ev.wait(timeout=60.0)
    time.sleep(args.warmup_sec)

    print(
        f"[gate9] active streams running (counts={[r.tok_count for r in recs]}); "
        f"INJECTING {len(cold_ids)}-token COLD prefill...",
        flush=True,
    )
    inj = run_cold_injection(host, port, cold_ids, timeout=360.0)
    # Allow 1.0s post-injection tail before cleanly stopping active decode streams
    time.sleep(1.0)
    done_inject_evt.set()
    for t in threads:
        t.join(timeout=30.0)

    # Analyze ITLs strictly inside the injection window [t_start, t_first] (and whole run)
    t_inj_lo = inj["t_start"]
    t_inj_hi = inj["t_first"] if inj["t_first"] > 0 else inj["t_end"]

    itls_baseline: List[float] = []
    itls_during: List[float] = []
    itls_during_events: List[tuple[float, float, int]] = []
    itls_all: List[float] = []
    stream_errors: List[str] = []

    for r in recs:
        if r.error:
            stream_errors.append(f"stream{r.stream_id}: {r.error}")
        for k in range(1, len(r.tok_times)):
            t_prev = r.tok_times[k - 1]
            t_cur = r.tok_times[k]
            dt_ms = (t_cur - t_prev) * 1000.0
            itls_all.append(dt_ms)
            if t_cur < t_inj_lo:
                itls_baseline.append(dt_ms)
            elif t_prev <= t_inj_hi and t_cur >= t_inj_lo:
                itls_during.append(dt_ms)
                itls_during_events.append((round(t_cur - t_inj_lo, 2), round(dt_ms, 2), r.stream_id))

    # Also check if any active stream stopped emitting entirely across the injection window (silent stall!)
    silent_stalls = 0
    for r in recs:
        if r.tok_count < 2 or r.tok_times[-1] < t_inj_hi - 0.5:
            silent_stalls += 1

    stalls_during = sum(1 for x in itls_during if x >= args.max_limit_ms)
    stalls_all = sum(1 for x in itls_all if x >= args.max_limit_ms)
    p50_dur = percentile(itls_during, 50.0)
    p95_dur = percentile(itls_during, 95.0)
    p99_dur = percentile(itls_during, 99.0)
    max_dur = max(itls_during) if itls_during else 0.0
    p50_base = percentile(itls_baseline, 50.0)

    usage = inj.get("usage") or {}
    ptoks = int(usage.get("prompt_tokens", 0))
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))

    passed = (
        not inj["error"]
        and not stream_errors
        and ptoks >= args.inject_tokens
        and cached == 0
        and len(itls_during) >= 20
        and silent_stalls == 0
        and p99_dur < args.p99_limit_ms
        and max_dur < args.max_limit_ms
        and stalls_during == 0
    )

    h1 = http_get_json(host, port, "/health")
    report = {
        "passed": passed,
        "inject_tokens_requested": args.inject_tokens,
        "inject_prompt_tokens": ptoks,
        "inject_cached_tokens": cached,
        "inject_ttft_s": round(inj["ttft_s"], 3),
        "inject_wall_s": round(inj["wall_s"], 3),
        "inject_error": inj["error"],
        "active_streams": args.active_streams,
        "stream_tok_counts": [r.tok_count for r in recs],
        "stream_errors": stream_errors,
        "silent_stalls": silent_stalls,
        "baseline_samples": len(itls_baseline),
        "baseline_itl_p50_ms": round(p50_base, 2),
        "during_samples": len(itls_during),
        "during_itl_p50_ms": round(p50_dur, 2),
        "during_itl_p95_ms": round(p95_dur, 2),
        "during_itl_p99_ms": round(p99_dur, 2),
        "during_itl_max_ms": round(max_dur, 2),
        "during_stalls_ge_limit": stalls_during,
        "all_stalls_ge_limit": stalls_all,
        "p99_limit_ms": args.p99_limit_ms,
        "max_limit_ms": args.max_limit_ms,
        "active_slice_toks": h1.get("chunked_prefill_active_slice"),
        "code_pool_evictions_total": h1.get("code_pool_evictions_total"),
        "top_10_during_itls": sorted(itls_during_events, key=lambda x: -x[1])[:10],
    }

    print(
        f"[gate9] RESULT={'PASS' if passed else 'FAIL'} | "
        f"125K cold: ptoks={ptoks} cached={cached} ttft={inj['ttft_s']:.2f}s | "
        f"during_inj(n={len(itls_during)}): P50={p50_dur:.2f}ms P95={p95_dur:.2f}ms "
        f"P99={p99_dur:.2f}ms (<{args.p99_limit_ms:.0f}) max={max_dur:.2f}ms (<{args.max_limit_ms:.0f}) "
        f"stalls={stalls_during} silent_stalls={silent_stalls}",
        flush=True,
    )
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
