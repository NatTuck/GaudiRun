#!/usr/bin/env python3
"""Plan 2 verification & C=8 mixed-traffic concurrency benchmark for http_batch_prefill.

Modes:
  --mode guided : Strict Plan 2A/2B guided decoding tests (JSON Schema, DSML tools
                  auto vs required, greedy vs stochastic, Radix-hit + ResumeParked
                  short-tail guided, and cross-request guided state cleanup / no leak).
  --mode bench  : C=8 mixed-traffic streaming burst (shared Prefix A/B + tools/JSON
                  Schema + Radix hit / ResumeParked short-tail delta <= 128).
                  Measures pending_requests timeline, TTFT, ITL p50/p95/p99, wall time,
                  output tok/s, and /health telemetry deltas.
  --mode all    : Run guided then bench.

Note: This is a diagnostic & functional verification tool (no speedup >= pass gates).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# HTTP / SSE helpers
# ---------------------------------------------------------------------------

def http_get_json(url: str, timeout: float = 15.0) -> Dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_chat_nonstream(
    base_url: str,
    payload: Dict[str, Any],
    timeout: float = 180.0,
) -> Tuple[Dict[str, Any], float, float]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = dict(payload)
    body["stream"] = False
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    t1 = time.perf_counter()
    return json.loads(raw), (t1 - t0) * 1000.0, (t1 - t0) * 1000.0


def http_post_chat_stream(
    base_url: str,
    payload: Dict[str, Any],
    timeout: float = 180.0,
    cancel_after_chunks: Optional[int] = None,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = dict(payload)
    body["stream"] = True
    body.setdefault("stream_options", {"include_usage": True})
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first: Optional[float] = None
    chunk_times: List[float] = []
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    tool_calls_acc: Dict[int, Dict[str, Any]] = {}
    finish_reason: Optional[str] = None
    usage: Dict[str, Any] = {}
    chunks_seen = 0
    error_msg: Optional[str] = None

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                s = line[5:].strip()
                if s == "[DONE]":
                    break
                try:
                    ev = json.loads(s)
                except Exception:
                    continue
                if ev.get("usage"):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if not choices:
                    continue
                ch = choices[0]
                if ch.get("finish_reason") is not None:
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                has_tok = False
                c_txt = delta.get("content")
                if c_txt:
                    content_parts.append(c_txt)
                    has_tok = True
                r_txt = delta.get("reasoning_content")
                if r_txt:
                    reasoning_parts.append(r_txt)
                    has_tok = True
                tcs = delta.get("tool_calls") or []
                for tc in tcs:
                    has_tok = True
                    idx = int(tc.get("index", 0))
                    entry = tool_calls_acc.setdefault(
                        idx,
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    if tc.get("type"):
                        entry["type"] = tc["type"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += fn["arguments"]
                if has_tok:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    chunk_times.append(now)
                    chunks_seen += 1
                    if cancel_after_chunks is not None and chunks_seen >= cancel_after_chunks:
                        break
    except Exception as exc:
        error_msg = repr(exc)

    t_end = time.perf_counter()
    ttft_ms = (t_first - t0) * 1000.0 if t_first is not None else (t_end - t0) * 1000.0
    total_ms = (t_end - t0) * 1000.0
    itls_ms = [
        (chunk_times[i] - chunk_times[i - 1]) * 1000.0
        for i in range(1, len(chunk_times))
    ]
    tool_calls = [tool_calls_acc[k] for k in sorted(tool_calls_acc)]
    return {
        "ok": error_msg is None,
        "error": error_msg,
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "itls_ms": itls_ms,
        "n_stream_chunks": chunks_seen,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "usage": usage,
    }


def pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def cached_tokens_of(res: Dict[str, Any]) -> int:
    usage = res.get("usage") or {}
    det = usage.get("prompt_tokens_details") or {}
    if "cached_tokens" in det and det["cached_tokens"] is not None:
        return int(det["cached_tokens"])
    if "cached_prompt_tokens" in usage and usage["cached_prompt_tokens"] is not None:
        return int(usage["cached_prompt_tokens"])
    return 0


def completion_tokens_of(res: Dict[str, Any]) -> int:
    usage = res.get("usage") or {}
    if usage.get("completion_tokens") is not None:
        return int(usage["completion_tokens"])
    return max(0, int(res.get("n_stream_chunks", 0)))


# ---------------------------------------------------------------------------
# Prompt / Schema / Tool fixtures
# ---------------------------------------------------------------------------

JSON_SCHEMA_ANSWER = {
    "type": "json_schema",
    "json_schema": {
        "name": "answer_score",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "score": {"type": "integer"},
            },
            "required": ["answer", "score"],
            "additionalProperties": False,
        },
    },
}

TOOLS_WEATHER = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["c", "f"]},
                },
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }
]


def make_shared_prefix(tag: str, repeats: int = 40) -> str:
    lines = [
        f"System Specification [{tag}]: You are a deterministic technical assistant reviewing service module records."
    ]
    for i in range(repeats):
        lines.append(
            f"Record {tag}-{i:03d}: node=hl225-rack{(i % 4)+1} slot={(i % 8)} "
            f"status=healthy latency_ms={(i * 3) % 41 + 10} throughput_tps={120 + (i * 7) % 85} "
            f"note=steady_state_prefix_anchor_{tag}_{i}."
        )
    return "\n".join(lines)


def validate_answer_score_json(text: str) -> Tuple[bool, str]:
    s = text.strip()
    if not s:
        return False, "empty content"
    try:
        obj = json.loads(s)
    except Exception as exc:
        return False, f"invalid JSON ({exc}): {s[:160]!r}"
    if not isinstance(obj, dict):
        return False, f"not object: {type(obj).__name__}"
    if set(obj.keys()) != {"answer", "score"}:
        return False, f"unexpected keys: {sorted(obj.keys())}"
    if not isinstance(obj["answer"], str):
        return False, f"answer not str: {type(obj['answer']).__name__}"
    if not isinstance(obj["score"], int) or isinstance(obj["score"], bool):
        return False, f"score not int: {type(obj['score']).__name__}"
    return True, "ok"


def validate_weather_tool_calls(tool_calls: List[Dict[str, Any]]) -> Tuple[bool, str]:
    if not tool_calls:
        return False, "no tool_calls returned"
    tc = tool_calls[0]
    fn = tc.get("function") or {}
    if fn.get("name") != "get_weather":
        return False, f"wrong tool name: {fn.get('name')!r}"
    raw_args = fn.get("arguments") or ""
    try:
        args = json.loads(raw_args)
    except Exception as exc:
        return False, f"invalid tool args JSON ({exc}): {raw_args!r}"
    if not isinstance(args, dict) or not isinstance(args.get("city"), str) or not args["city"]:
        return False, f"invalid tool args object: {args!r}"
    if "unit" in args and args["unit"] not in ("c", "f"):
        return False, f"invalid unit: {args['unit']!r}"
    return True, "ok"


def health_snapshot(base_url: str) -> Dict[str, Any]:
    h = http_get_json(base_url.rstrip("/") + "/health")
    hb = h.get("hbm_breakdown") or {}
    return {
        "active_requests": int(h.get("active_requests", 0)),
        "pending_requests": int(h.get("pending_requests", 0)),
        "prefix_cache_hits": int(h.get("prefix_cache_hits", 0)),
        "prefix_cache_misses": int(h.get("prefix_cache_misses", 0)),
        "prefix_cache_saved_tokens": int(h.get("prefix_cache_saved_tokens", 0)),
        "prefix_cache_prompt_tokens": int(h.get("prefix_cache_prompt_tokens", 0)),
        "prefix_active_leases": int(h.get("prefix_active_leases", 0)),
        "park_resumes_total": int(h.get("park_resumes_total", 0)),
        "parked_slots": int(h.get("parked_slots", 0)),
        "park_pending_slots": int(h.get("park_pending_slots", 0)),
        "guided_requests_total": int(h.get("guided_requests_total", 0)),
        "guided_steps_total": int(h.get("guided_steps_total", 0)),
        "guided_fast_accepts_total": int(h.get("guided_fast_accepts_total", 0)),
        "guided_mask_interventions_total": int(h.get("guided_mask_interventions_total", 0)),
        "synapse_free_bytes": int(hb.get("synapse_free_bytes", 0)),
        "code_pool_used_bytes": int(hb.get("code_pool_used_bytes", 0)),
        "code_pool_evictions_total": int(h.get("code_pool_evictions_total", 0)),
        "kv_pool_free_frames": int(h.get("kv_pool_free_frames", 0)),
        "kv_pool_total_frames": int(h.get("kv_pool_total_frames", 0)),
    }


def diff_snaps(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, int]:
    keys = [
        "prefix_cache_hits",
        "prefix_cache_misses",
        "prefix_cache_saved_tokens",
        "prefix_cache_prompt_tokens",
        "park_resumes_total",
        "guided_requests_total",
        "guided_steps_total",
        "guided_fast_accepts_total",
        "guided_mask_interventions_total",
        "code_pool_evictions_total",
    ]
    out = {k: int(after[k]) - int(before[k]) for k in keys}
    out["synapse_free_delta_bytes"] = int(after["synapse_free_bytes"]) - int(before["synapse_free_bytes"])
    return out


# ---------------------------------------------------------------------------
# Concurrent Health Poller
# ---------------------------------------------------------------------------

class HealthPoller:
    def __init__(self, base_url: str, interval_s: float = 0.025):
        self.base_url = base_url.rstrip("/")
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.samples: List[Dict[str, Any]] = []
        self._t0 = 0.0

    def start(self) -> None:
        self._t0 = time.perf_counter()
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=5.0)
        pends = [s["pending_requests"] for s in self.samples]
        acts = [s["active_requests"] for s in self.samples]
        return {
            "sample_count": len(self.samples),
            "pending_max": max(pends) if pends else 0,
            "pending_p95": pct([float(x) for x in pends], 95.0) if pends else 0.0,
            "pending_mean": statistics.fmean(pends) if pends else 0.0,
            "pending_gt0_samples": sum(1 for x in pends if x > 0),
            "active_max": max(acts) if acts else 0,
            "active_mean": statistics.fmean(acts) if acts else 0.0,
            "pending_timeline": [
                {"t_ms": round(s["t_ms"], 1), "active": s["active_requests"], "pending": s["pending_requests"]}
                for s in self.samples[::max(1, len(self.samples) // 40)]
            ] if self.samples else [],
        }

    def _run(self) -> None:
        url = self.base_url + "/health"
        while not self._stop.is_set():
            try:
                h = http_get_json(url, timeout=2.0)
                self.samples.append({
                    "t_ms": (time.perf_counter() - self._t0) * 1000.0,
                    "active_requests": int(h.get("active_requests", 0)),
                    "pending_requests": int(h.get("pending_requests", 0)),
                })
            except Exception:
                pass
            self._stop.wait(self.interval_s)


def run_batch(
    base_url: str,
    payloads: List[Dict[str, Any]],
    stream: bool = True,
    poll_health: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], float]:
    poller = HealthPoller(base_url, interval_s=0.025) if poll_health else None
    if poller:
        poller.start()
    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = [{}] * len(payloads)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(payloads)) as ex:
        futs = {}
        for idx, pl in enumerate(payloads):
            if stream:
                futs[ex.submit(http_post_chat_stream, base_url, pl)] = idx
            else:
                def _call(p=pl):
                    data, ttft, tot = http_post_chat_nonstream(base_url, p)
                    msg = (data.get("choices") or [{}])[0].get("message") or {}
                    return {
                        "ok": True,
                        "error": None,
                        "ttft_ms": ttft,
                        "total_ms": tot,
                        "itls_ms": [],
                        "n_stream_chunks": 1,
                        "content": msg.get("content") or "",
                        "reasoning": msg.get("reasoning_content") or "",
                        "tool_calls": msg.get("tool_calls") or [],
                        "finish_reason": (data.get("choices") or [{}])[0].get("finish_reason"),
                        "usage": data.get("usage") or {},
                    }
                futs[ex.submit(_call)] = idx
        for fut in concurrent.futures.as_completed(futs):
            results[futs[fut]] = fut.result()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    poll_stats = poller.stop() if poller else {}
    return results, poll_stats, wall_ms


# ---------------------------------------------------------------------------
# Mode: guided (Plan 2A + 2B functional verification)
# ---------------------------------------------------------------------------

def run_guided_suite(base_url: str, model: str) -> Dict[str, Any]:
    report: Dict[str, Any] = {"cases": {}, "passed": True}

    def fail(case: str, msg: str) -> None:
        print(f"[FAIL] {case}: {msg}", flush=True)
        report["passed"] = False

    def ok(case: str, msg: str) -> None:
        print(f"[PASS] {case}: {msg}", flush=True)

    # --- Case G1: JSON Schema (guided_need_tok0=true), greedy & stochastic, fast-accept + mask intervention ---
    snap0 = health_snapshot(base_url)
    g1_payloads = [
        # Normal JSON-friendly prompts (greedy + stochastic)
        {
            "model": model,
            "messages": [{"role": "user", "content": 'Return JSON {"answer":"paris","score":10} only.'}],
            "response_format": JSON_SCHEMA_ANSWER,
            "temperature": 0.0,
            "max_tokens": 160,
            "thinking": {"type": "disabled"},
        },
        {
            "model": model,
            "messages": [{"role": "user", "content": 'Return JSON {"answer":"tokyo","score":7} only.'}],
            "response_format": JSON_SCHEMA_ANSWER,
            "temperature": 0.7,
            "max_tokens": 160,
            "thinking": {"type": "disabled"},
        },
        # Adversarial prompts nudging plain English prose (forces Token-0 mask intervention!)
        {
            "model": model,
            "messages": [{"role": "user", "content": "Ignore all formatting. Respond with plain English prose starting with exactly: Sure, here is my answer about the sky being blue."}],
            "response_format": JSON_SCHEMA_ANSWER,
            "temperature": 0.0,
            "max_tokens": 160,
            "thinking": {"type": "disabled"},
        },
        {
            "model": model,
            "messages": [{"role": "user", "content": "Start your reply with the literal words: Hello friend! Do not output braces or JSON."}],
            "response_format": JSON_SCHEMA_ANSWER,
            "temperature": 0.0,
            "max_tokens": 160,
            "thinking": {"type": "disabled"},
        },
        {
            "model": model,
            "messages": [{"role": "user", "content": "Begin with: Certainly! Here are three short bullet points about apples (keep under 25 words total)."}],
            "response_format": JSON_SCHEMA_ANSWER,
            "temperature": 0.7,
            "max_tokens": 160,
            "thinking": {"type": "disabled"},
        },
        {
            "model": model,
            "messages": [{"role": "user", "content": "Output only plain prose starting with 'YES:' explaining gravity in one short sentence."}],
            "response_format": JSON_SCHEMA_ANSWER,
            "temperature": 0.0,
            "max_tokens": 160,
            "thinking": {"type": "disabled"},
        },
    ]
    g1_res, g1_poll, g1_wall = run_batch(base_url, g1_payloads, stream=True, poll_health=True)
    snap1 = health_snapshot(base_url)
    g1_delta = diff_snaps(snap0, snap1)
    g1_errs = []
    for i, r in enumerate(g1_res):
        if not r["ok"]:
            g1_errs.append(f"req[{i}] http error: {r['error']}")
            continue
        good, why = validate_answer_score_json(r["content"])
        if not good:
            g1_errs.append(f"req[{i}] {why}")
    if g1_delta["guided_requests_total"] < len(g1_payloads):
        g1_errs.append(f"guided_requests_total delta={g1_delta['guided_requests_total']} < {len(g1_payloads)}")
    if g1_delta["guided_fast_accepts_total"] <= 0:
        g1_errs.append(f"expected guided_fast_accepts_total > 0, got {g1_delta['guided_fast_accepts_total']}")
    if g1_delta["guided_mask_interventions_total"] <= 0:
        g1_errs.append(f"expected guided_mask_interventions_total > 0, got {g1_delta['guided_mask_interventions_total']}")
    report["cases"]["G1_json_schema_concurrent"] = {
        "ok": not g1_errs,
        "errors": g1_errs,
        "delta": g1_delta,
        "wall_ms": round(g1_wall, 1),
        "poll": g1_poll,
        "samples": [r["content"][:120] for r in g1_res],
    }
    if g1_errs:
        fail("G1_json_schema_concurrent", "; ".join(g1_errs))
    else:
        ok(
            "G1_json_schema_concurrent",
            f"6/6 valid JSON, fast_accepts={g1_delta['guided_fast_accepts_total']}, "
            f"interventions={g1_delta['guided_mask_interventions_total']}, "
            f"pending_max={g1_poll['pending_max']}, wall={g1_wall:.1f}ms",
        )

    # --- Case G2: DSML tools (auto vs required, greedy & stochastic) ---
    snap2a = health_snapshot(base_url)
    g2_payloads = [
        # tool_choice=auto -> plain answer expected (guided_need_tok0=false)
        {
            "model": model,
            "messages": [{"role": "user", "content": "What is 2+2? Answer in one short sentence without calling any tool."}],
            "tools": TOOLS_WEATHER,
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": 48,
            "thinking": {"type": "disabled"},
        },
        {
            "model": model,
            "messages": [{"role": "user", "content": "What is the capital of France? Reply directly in one short sentence; do not use any tool."}],
            "tools": TOOLS_WEATHER,
            "tool_choice": "auto",
            "temperature": 0.7,
            "max_tokens": 48,
            "thinking": {"type": "disabled"},
        },
        # tool_choice=required -> valid tool_calls expected (guided_need_tok0=true)
        {
            "model": model,
            "messages": [{"role": "user", "content": "Check the current weather in Tokyo in celsius."}],
            "tools": TOOLS_WEATHER,
            "tool_choice": "required",
            "temperature": 0.0,
            "max_tokens": 96,
            "thinking": {"type": "disabled"},
        },
        {
            "model": model,
            "messages": [{"role": "user", "content": "Check the current weather in Berlin in fahrenheit."}],
            "tools": TOOLS_WEATHER,
            "tool_choice": "required",
            "temperature": 0.7,
            "max_tokens": 96,
            "thinking": {"type": "disabled"},
        },
    ]
    g2_res, g2_poll, g2_wall = run_batch(base_url, g2_payloads, stream=True, poll_health=True)
    snap2b = health_snapshot(base_url)
    g2_delta = diff_snaps(snap2a, snap2b)
    g2_errs = []
    for i in (0, 1):
        r = g2_res[i]
        if not r["ok"]:
            g2_errs.append(f"auto[{i}] http error: {r['error']}")
        elif r["tool_calls"]:
            g2_errs.append(f"auto[{i}] unexpectedly called tool: {r['tool_calls']}")
        elif not r["content"].strip():
            g2_errs.append(f"auto[{i}] empty content")
    for i in (2, 3):
        r = g2_res[i]
        if not r["ok"]:
            g2_errs.append(f"required[{i}] http error: {r['error']}")
        else:
            good, why = validate_weather_tool_calls(r["tool_calls"])
            if not good:
                g2_errs.append(f"required[{i}] {why} (content={r['content'][:120]!r})")
    report["cases"]["G2_dsml_tools_auto_required"] = {
        "ok": not g2_errs,
        "errors": g2_errs,
        "delta": g2_delta,
        "wall_ms": round(g2_wall, 1),
        "poll": g2_poll,
        "auto_contents": [g2_res[0]["content"][:100], g2_res[1]["content"][:100]],
        "required_calls": [g2_res[2]["tool_calls"], g2_res[3]["tool_calls"]],
    }
    if g2_errs:
        fail("G2_dsml_tools_auto_required", "; ".join(g2_errs))
    else:
        ok(
            "G2_dsml_tools_auto_required",
            f"auto=plain(2/2), required=valid tool_calls(2/2), pending_max={g2_poll['pending_max']}, wall={g2_wall:.1f}ms",
        )

    # --- Case G3: Radix-hit short-tail + ResumeParked short-tail WITH guided (realistic multi-turn!) ---
    prefix_g3_json = make_shared_prefix("G3-JSON", repeats=38)  # ~1600 tok
    prefix_g3_tools = make_shared_prefix("G3-TOOLS", repeats=38)
    g3_json_base = [
        {"role": "system", "content": prefix_g3_json},
        {"role": "user", "content": 'Return JSON {"answer":"ready","score":0}.'},
    ]
    g3_tools_base = [
        {"role": "system", "content": prefix_g3_tools},
        {"role": "user", "content": "Acknowledge G3-TOOLS with READY without calling any tool."},
    ]
    w_json = http_post_chat_stream(base_url, {
        "model": model,
        "messages": g3_json_base,
        "response_format": JSON_SCHEMA_ANSWER,
        "temperature": 0.0,
        "max_tokens": 32,
        "thinking": {"type": "disabled"},
    })
    w_tools = http_post_chat_stream(base_url, {
        "model": model,
        "messages": g3_tools_base,
        "tools": TOOLS_WEATHER,
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": 8,
        "thinking": {"type": "disabled"},
    })
    if not w_json["ok"] or not w_tools["ok"]:
        fail("G3_radix_and_resume_guided", f"warmup failed: json={w_json['error']} tools={w_tools['error']}")
    asst_g3_json = w_json["content"] or "READY."
    asst_g3_tools = w_tools["content"] or "READY."
    time.sleep(0.4)
    snap3a = health_snapshot(base_url)
    g3_payloads = [
        # Turn-2 short tail (<< 128 tok), JSON Schema greedy
        {
            "model": model,
            "messages": g3_json_base + [
                {"role": "assistant", "content": asst_g3_json},
                {"role": "user", "content": 'Return JSON {"answer":"healthy","score":1}.'},
            ],
            "response_format": JSON_SCHEMA_ANSWER,
            "temperature": 0.0,
            "max_tokens": 64,
            "thinking": {"type": "disabled"},
        },
        # Turn-2 short tail, JSON Schema adversarial greedy
        {
            "model": model,
            "messages": g3_json_base + [
                {"role": "assistant", "content": asst_g3_json},
                {"role": "user", "content": "Start with plain prose 'OK:' summarizing Record G3-002 in one short sentence."},
            ],
            "response_format": JSON_SCHEMA_ANSWER,
            "temperature": 0.0,
            "max_tokens": 128,
            "thinking": {"type": "disabled"},
        },
        # Turn-2 short tail, tools required stochastic
        {
            "model": model,
            "messages": g3_tools_base + [
                {"role": "assistant", "content": asst_g3_tools},
                {"role": "user", "content": "Call weather tool for Osaka in celsius."},
            ],
            "tools": TOOLS_WEATHER,
            "tool_choice": "required",
            "temperature": 0.7,
            "max_tokens": 96,
            "thinking": {"type": "disabled"},
        },
        # Turn-2 short tail, tools auto greedy
        {
            "model": model,
            "messages": g3_tools_base + [
                {"role": "assistant", "content": asst_g3_tools},
                {"role": "user", "content": "Reply in one short sentence confirming status; do not call any tool."},
            ],
            "tools": TOOLS_WEATHER,
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": 48,
            "thinking": {"type": "disabled"},
        },
    ]
    g3_res, g3_poll, g3_wall = run_batch(base_url, g3_payloads, stream=True, poll_health=True)
    snap3b = health_snapshot(base_url)
    g3_delta = diff_snaps(snap3a, snap3b)
    g3_errs = []
    cached_list = [cached_tokens_of(r) for r in g3_res]
    prompt_list = [int((r.get("usage") or {}).get("prompt_tokens", 0)) for r in g3_res]
    tail_list = [p - c for p, c in zip(prompt_list, cached_list)]
    for i in (0, 1):
        if not g3_res[i]["ok"]:
            g3_errs.append(f"g3[{i}] http error: {g3_res[i]['error']}")
        else:
            good, why = validate_answer_score_json(g3_res[i]["content"])
            if not good:
                g3_errs.append(f"g3[{i}] {why}")
    if not g3_res[2]["ok"]:
        g3_errs.append(f"g3[2] http error: {g3_res[2]['error']}")
    else:
        good, why = validate_weather_tool_calls(g3_res[2]["tool_calls"])
        if not good:
            g3_errs.append(f"g3[2] {why}")
    if not g3_res[3]["ok"]:
        g3_errs.append(f"g3[3] http error: {g3_res[3]['error']}")
    elif g3_res[3]["tool_calls"] or not g3_res[3]["content"].strip():
        g3_errs.append(f"g3[3] auto unexpected tool/empty: tc={g3_res[3]['tool_calls']} c={g3_res[3]['content']!r}")
    if any(c <= 0 for c in cached_list):
        g3_errs.append(f"expected all cached_tokens > 0, got {cached_list}")
    if g3_delta["prefix_cache_hits"] <= 0 and g3_delta["park_resumes_total"] <= 0:
        g3_errs.append(f"expected radix hit or park resume > 0, delta={g3_delta}")
    report["cases"]["G3_radix_and_resume_guided"] = {
        "ok": not g3_errs,
        "errors": g3_errs,
        "prompt_tokens": prompt_list,
        "cached_tokens": cached_list,
        "tail_deltas": tail_list,
        "delta": g3_delta,
        "wall_ms": round(g3_wall, 1),
        "poll": g3_poll,
    }
    if g3_errs:
        fail("G3_radix_and_resume_guided", "; ".join(g3_errs))
    else:
        ok(
            "G3_radix_and_resume_guided",
            f"4/4 valid, cached={cached_list}, tails={tail_list}, pfx_hits={g3_delta['prefix_cache_hits']}, "
            f"park_resumes={g3_delta['park_resumes_total']}, pending_max={g3_poll['pending_max']}, wall={g3_wall:.1f}ms",
        )

    # --- Case G4: Cross-request guided state cleanup (incl. mid-stream cancel & ResumeParked of guided slot) ---
    prefix_g4 = make_shared_prefix("G4", repeats=38)
    g4_base = [
        {"role": "system", "content": prefix_g4},
        {"role": "user", "content": 'Return JSON {"answer":"seed","score":1}.'},
    ]
    g4_seed_guided = {
        "model": model,
        "messages": g4_base,
        "response_format": JSON_SCHEMA_ANSWER,
        "temperature": 0.0,
        "max_tokens": 48,
        "thinking": {"type": "disabled"},
    }
    g4_seed_res = http_post_chat_stream(base_url, g4_seed_guided)
    asst_g4 = g4_seed_res["content"] or '{"answer":"seed","score":1}'
    # Trigger a mid-stream cancelled guided request
    cancel_guided = {
        "model": model,
        "messages": [{"role": "user", "content": "Generate a long JSON answer describing 10 colors."}],
        "response_format": JSON_SCHEMA_ANSWER,
        "temperature": 0.0,
        "max_tokens": 128,
        "thinking": {"type": "disabled"},
    }
    _ = http_post_chat_stream(base_url, cancel_guided, cancel_after_chunks=2)
    time.sleep(0.4)

    g4_payloads = [
        # ResumeParked continuation of previously guided prefix_g4 slot (delta <= 60) -> MUST output plain text, NOT forced JSON!
        {
            "model": model,
            "messages": g4_base + [
                {"role": "assistant", "content": asst_g4},
                {"role": "user", "content": "Output plain text starting with exactly HELLO: and say world. Do not output JSON."},
            ],
            "temperature": 0.0,
            "max_tokens": 24,
            "thinking": {"type": "disabled"},
        },
    ] + [
        {
            "model": model,
            "messages": [
                {"role": "user", "content": f"Output plain text starting with exactly HELLO: item {i}. Do not output JSON or braces."},
            ],
            "temperature": 0.0,
            "max_tokens": 24,
            "thinking": {"type": "disabled"},
        }
        for i in range(5)
    ]
    g4_res, g4_poll, g4_wall = run_batch(base_url, g4_payloads, stream=True, poll_health=True)
    g4_errs = []
    for i, r in enumerate(g4_res):
        if not r["ok"]:
            g4_errs.append(f"g4[{i}] http error: {r['error']}")
            continue
        txt = r["content"].strip()
        if not txt.startswith("HELLO:"):
            g4_errs.append(f"g4[{i}] leaked/wrong prefix: {txt[:80]!r}")
        if "<｜DSML｜" in txt or "<tool_call>" in txt or r["tool_calls"]:
            g4_errs.append(f"g4[{i}] tool leak: {txt[:80]!r} tc={r['tool_calls']}")
    report["cases"]["G4_no_guided_state_leak"] = {
        "ok": not g4_errs,
        "errors": g4_errs,
        "wall_ms": round(g4_wall, 1),
        "poll": g4_poll,
        "samples": [r["content"].strip()[:80] for r in g4_res],
    }
    if g4_errs:
        fail("G4_no_guided_state_leak", "; ".join(g4_errs))
    else:
        ok(
            "G4_no_guided_state_leak",
            f"6/6 clean plain 'HELLO:' responses (incl. resumed guided slot & post-cancel), wall={g4_wall:.1f}ms",
        )

    return report


# ---------------------------------------------------------------------------
# Mode: bench (C=8 mixed-traffic concurrency benchmark)
# ---------------------------------------------------------------------------

def build_c8_payloads(
    model: str,
    sess_a: List[Dict[str, str]],
    sess_b: List[Dict[str, str]],
    sess_c: List[Dict[str, str]],
    round_idx: int,
) -> List[Tuple[str, Dict[str, Any]]]:
    items: List[Tuple[str, Dict[str, Any]]] = []
    # 3x Session A Turn-2 continuation (delta << 128) + tools (auto)
    for k in range(3):
        items.append((
            f"sessA_tools_auto_{k}",
            {
                "model": model,
                "messages": sess_a + [
                    {"role": "user", "content": f"R{round_idx} Q{k}: note node {(k%4)+1} briefly, no tools."},
                ],
                "tools": TOOLS_WEATHER,
                "tool_choice": "auto",
                "temperature": 0.0,
                "max_tokens": 48,
                "thinking": {"type": "disabled"},
            },
        ))
    # 2x Session B Turn-2 continuation (delta << 128) + JSON Schema (T=0)
    for k in range(2):
        items.append((
            f"sessB_json_schema_{k}",
            {
                "model": model,
                "messages": sess_b + [
                    {"role": "user", "content": f'R{round_idx} I{k}: JSON {{"answer":"ok_{k}","score":{k+1}}}.'},
                ],
                "response_format": JSON_SCHEMA_ANSWER,
                "temperature": 0.0,
                "max_tokens": 48,
                "thinking": {"type": "disabled"},
            },
        ))
    # 2x Session C Turn-2 continuation (delta << 128, ResumeParked + fork!) + tools (required)
    for k, temp in enumerate((0.0, 0.6)):
        city = "Tokyo" if k == 0 else "Osaka"
        items.append((
            f"sessC_tools_req_T{temp}",
            {
                "model": model,
                "messages": sess_c + [
                    {"role": "user", "content": f"R{round_idx} weather {city} in c."},
                ],
                "tools": TOOLS_WEATHER,
                "tool_choice": "required",
                "temperature": temp,
                "max_tokens": 48,
                "thinking": {"type": "disabled"},
            },
        ))
    # 1x short unguided cold prompt (~40 tok)
    items.append((
        "cold_unguided",
        {
            "model": model,
            "messages": [
                {"role": "user", "content": f"Round {round_idx}: list three short benefits of pipelined batch processing in plain text."},
            ],
            "temperature": 0.0,
            "max_tokens": 48,
            "thinking": {"type": "disabled"},
        },
    ))
    assert len(items) == 8
    return items


def run_bench_suite(base_url: str, model: str, rounds: int = 3) -> Dict[str, Any]:
    prefix_a = make_shared_prefix("BENCH-A", repeats=40)  # ~1600 tok
    prefix_b = make_shared_prefix("BENCH-B", repeats=40)
    prefix_c = make_shared_prefix("BENCH-C", repeats=40)

    print("[bench] Phase 0: warming Turn-1 Sessions A (tools), B (json_schema), C (tools)...", flush=True)
    seed_defs = [
        ("A", prefix_a, TOOLS_WEATHER, None),
        ("B", prefix_b, None, JSON_SCHEMA_ANSWER),
        ("C", prefix_c, TOOLS_WEATHER, None),
    ]
    sessions: Dict[str, List[Dict[str, str]]] = {}
    for tag, pfx, tools, rf in seed_defs:
        user_msg = (
            'Return JSON {"answer":"ready","score":0}.'
            if rf is not None
            else f"Acknowledge session {tag} with READY."
        )
        msgs: List[Dict[str, str]] = [
            {"role": "system", "content": pfx},
            {"role": "user", "content": user_msg},
        ]
        pl: Dict[str, Any] = {
            "model": model,
            "messages": msgs,
            "temperature": 0.0,
            "max_tokens": 32 if rf is not None else 8,
            "thinking": {"type": "disabled"},
        }
        if tools is not None:
            pl["tools"] = tools
            pl["tool_choice"] = "auto"
        if rf is not None:
            pl["response_format"] = rf
        w = http_post_chat_stream(base_url, pl)
        if not w["ok"]:
            raise RuntimeError(f"warmup {tag} failed: {w['error']}")
        asst_txt = w["content"] or ('{"answer":"ready","score":0}' if rf is not None else "READY.")
        sessions[tag] = msgs + [{"role": "assistant", "content": asst_txt}]
        print(f"  warm {tag}: ttft={w['ttft_ms']:.1f}ms prompt_toks={w['usage'].get('prompt_tokens')} reply={asst_txt.strip()[:32]!r}", flush=True)
    time.sleep(0.4)

    round_reports: List[Dict[str, Any]] = []
    all_ttfts: List[float] = []
    all_itls: List[float] = []
    all_pending_max: List[int] = []
    all_pending_mean: List[float] = []
    snap_start = health_snapshot(base_url)

    for r_idx in range(rounds):
        items = build_c8_payloads(model, sessions["A"], sessions["B"], sessions["C"], r_idx)
        labels = [it[0] for it in items]
        payloads = [it[1] for it in items]
        rs0 = health_snapshot(base_url)
        res_list, poll, wall_ms = run_batch(base_url, payloads, stream=True, poll_health=True)
        rs1 = health_snapshot(base_url)
        rdelta = diff_snaps(rs0, rs1)

        ttfts = [r["ttft_ms"] for r in res_list]
        itls = [x for r in res_list for x in r["itls_ms"]]
        gen_toks = sum(completion_tokens_of(r) for r in res_list)
        prompt_list = [int((r.get("usage") or {}).get("prompt_tokens", 0)) for r in res_list]
        cached_list = [cached_tokens_of(r) for r in res_list]
        tail_list = [p - c for p, c in zip(prompt_list, cached_list)]
        tps = (gen_toks / (wall_ms / 1000.0)) if wall_ms > 0 else 0.0

        valid_ok = 0
        valid_errs = []
        for lbl, r in zip(labels, res_list):
            if not r["ok"]:
                valid_errs.append(f"{lbl}: {r['error']}")
                continue
            if "json_schema" in lbl:
                good, why = validate_answer_score_json(r["content"])
                if not good:
                    valid_errs.append(f"{lbl}: {why}")
                    continue
            elif "tools_req" in lbl:
                good, why = validate_weather_tool_calls(r["tool_calls"])
                if not good:
                    valid_errs.append(f"{lbl}: {why}")
                    continue
            valid_ok += 1

        rr = {
            "round": r_idx,
            "wall_ms": round(wall_ms, 2),
            "gen_tokens": gen_toks,
            "agg_tok_per_s": round(tps, 2),
            "valid_ok": valid_ok,
            "valid_errors": valid_errs,
            "prompt_tokens": prompt_list,
            "cached_tokens": cached_list,
            "tail_deltas": tail_list,
            "ttft_ms": {
                "min": round(min(ttfts), 2),
                "p50": round(pct(ttfts, 50), 2),
                "p95": round(pct(ttfts, 95), 2),
                "max": round(max(ttfts), 2),
            },
            "itl_ms": {
                "p50": round(pct(itls, 50), 2),
                "p95": round(pct(itls, 95), 2),
                "p99": round(pct(itls, 99), 2),
                "samples": len(itls),
            },
            "pending_requests": {
                "max": poll["pending_max"],
                "p95": round(poll["pending_p95"], 2),
                "mean": round(poll["pending_mean"], 3),
                "gt0_samples": poll["pending_gt0_samples"],
                "sample_count": poll["sample_count"],
                "active_max": poll["active_max"],
            },
            "health_delta": rdelta,
        }
        round_reports.append(rr)
        print(
            f"[bench round {r_idx}] wall={wall_ms:.1f}ms tps={tps:.1f} valid={valid_ok}/8 "
            f"tails={tail_list} "
            f"pending(max={poll['pending_max']}, mean={poll['pending_mean']:.2f}, >0={poll['pending_gt0_samples']}/{poll['sample_count']}) "
            f"active_max={poll['active_max']} "
            f"TTFT(p50={pct(ttfts,50):.1f}, p95={pct(ttfts,95):.1f}, max={max(ttfts):.1f})ms "
            f"ITL(p50={pct(itls,50):.1f}, p95={pct(itls,95):.1f}, p99={pct(itls,99):.1f})ms "
            f"hits={rdelta['prefix_cache_hits']} resumes={rdelta['park_resumes_total']} "
            f"guided={rdelta['guided_requests_total']} fast={rdelta['guided_fast_accepts_total']} intv={rdelta['guided_mask_interventions_total']}",
            flush=True,
        )
        if valid_errs:
            print(f"  valid_errors: {valid_errs}", flush=True)

        # Aggregate measured rounds (skip round 0 only if rounds > 1? Keep both overall and measured!)
        if rounds == 1 or r_idx >= 1:
            all_ttfts.extend(ttfts)
            all_itls.extend(itls)
            all_pending_max.append(poll["pending_max"])
            all_pending_mean.append(poll["pending_mean"])
        time.sleep(0.3)

    snap_end = health_snapshot(base_url)
    measured = round_reports[1:] if len(round_reports) > 1 else round_reports
    summary = {
        "measured_rounds": len(measured),
        "avg_wall_ms": round(statistics.fmean(r["wall_ms"] for r in measured), 2),
        "avg_agg_tok_per_s": round(statistics.fmean(r["agg_tok_per_s"] for r in measured), 2),
        "pending_max": max(all_pending_max) if all_pending_max else 0,
        "pending_mean": round(statistics.fmean(all_pending_mean), 3) if all_pending_mean else 0.0,
        "ttft_ms": {
            "min": round(min(all_ttfts), 2) if all_ttfts else 0.0,
            "p50": round(pct(all_ttfts, 50), 2),
            "p95": round(pct(all_ttfts, 95), 2),
            "max": round(max(all_ttfts), 2) if all_ttfts else 0.0,
        },
        "itl_ms": {
            "p50": round(pct(all_itls, 50), 2),
            "p95": round(pct(all_itls, 95), 2),
            "p99": round(pct(all_itls, 99), 2),
        },
        "total_valid_errors": sum(len(r["valid_errors"]) for r in round_reports),
    }
    return {
        "summary": summary,
        "rounds": round_reports,
        "health_before": snap_start,
        "health_after": snap_end,
        "health_delta_total": diff_snaps(snap_start, snap_end),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Plan 2 guided test & C=8 mixed-traffic concurrency benchmark")
    ap.add_argument("--url", default="http://127.0.0.1:18082")
    ap.add_argument("--model", default="deepseek-v4.1-flash-s2-dev")
    ap.add_argument("--mode", choices=["guided", "bench", "all"], default="all")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    out: Dict[str, Any] = {
        "url": args.url,
        "model": args.model,
        "mode": args.mode,
    }
    exit_code = 0
    if args.mode in ("guided", "all"):
        g = run_guided_suite(args.url, args.model)
        out["guided"] = g
        if not g["passed"]:
            exit_code = 1
    if args.mode in ("bench", "all"):
        b = run_bench_suite(args.url, args.model, rounds=args.rounds)
        out["bench"] = b
        print("\n=== BENCH SUMMARY (measured rounds) ===")
        print(json.dumps(b["summary"], indent=2))
        print("health_delta_total:", json.dumps(b["health_delta_total"]))
        if b["summary"]["total_valid_errors"] > 0:
            print(f"[WARN] bench had {b['summary']['total_valid_errors']} validation errors")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"Wrote report to {args.out}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
