#!/usr/bin/env python3
"""Phase P5 Serving Quality & Performance Gate for g2m_server.

Verifies under L2/L3 quality-first constraints (pure Python 3 stdlib):
  1. rag:                L0..20 Host Prefix Cache hit on shared ~16.4K context + new query (absolute warm TTFT <= 0.40s, 100% greedy parity vs cold baseline).
  2. multiturn:          full_40l Host Prefix Cache hit on >16K multi-turn continuation (absolute warm TTFT <= 0.25s, >=98% greedy parity vs baseline).
  3. interleave:         Chunked Prefill Interleaving ITL protection while a concurrent ~16.4K Needle request runs (max ITL <= 170 ms, exact SSE & Needle output).
  4. longctx_multiturn:  64K/90K multi-turn full_40l prefix cache restore (<= 0.8s TTFT & exact Needle recall).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from typing import Any


def http_json(base_url: str, path: str, payload: dict[str, Any] | None = None,
              timeout: float = 300.0) -> tuple[int, dict[str, Any] | str, float]:
    url = base_url.rstrip("/") + path
    data = None
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        url, data=data, headers=headers,
        method="POST" if payload is not None else "GET",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            dt = time.perf_counter() - t0
            try:
                return resp.status, json.loads(raw), dt
            except json.JSONDecodeError:
                return resp.status, raw, dt
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        dt = time.perf_counter() - t0
        try:
            return e.code, json.loads(raw), dt
        except json.JSONDecodeError:
            return e.code, raw, dt


def get_health(base_url: str) -> dict[str, Any]:
    st, data, _ = http_json(base_url, "/health", timeout=15.0)
    if st != 200 or not isinstance(data, dict):
        raise RuntimeError(f"/health on {base_url} failed: status={st}, body={data}")
    return data


def tokenize_messages(base_url: str, messages: list[dict[str, str]],
                      enable_thinking: bool = False) -> list[int]:
    st, data, _ = http_json(
        base_url, "/tokenize",
        {"messages": messages, "enable_thinking": enable_thinking},
        timeout=60.0,
    )
    if st != 200 or not isinstance(data, dict) or "tokens" not in data:
        raise RuntimeError(f"/tokenize(messages) on {base_url} failed: status={st}, body={data}")
    return [int(x) for x in data["tokens"]]


def common_prefix_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def complete_greedy(base_url: str, model: str, prompt_ids: list[int],
                    max_tokens: int = 48, timeout: float = 300.0) -> dict[str, Any]:
    st, data, dt = http_json(
        base_url,
        "/v1/completions",
        {
            "model": model,
            "prompt": prompt_ids,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 42,
            "logprobs": 1,
            "return_tokens_as_token_ids": True,
        },
        timeout=timeout,
    )
    if st != 200 or not isinstance(data, dict):
        raise RuntimeError(f"/v1/completions failed on {base_url}: status={st}, body={str(data)[:400]}")
    ch = data["choices"][0]
    lp = ch.get("logprobs") or {}
    gen_ids = [int(str(t).split(":")[-1]) for t in lp.get("tokens", [])]
    gen_lps = [float(x) for x in lp.get("token_logprobs", [])]
    return {
        "text": ch.get("text", ""),
        "gen_ids": gen_ids,
        "gen_lps": gen_lps,
        "latency_s": dt,
        "usage": data.get("usage", {}),
    }


def stream_completion(base_url: str, model: str, prompt: list[int] | str,
                      max_tokens: int = 48, timeout: float = 300.0,
                      on_first_chunks: Any = None, trigger_after_chunks: int = 5) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/completions"
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stream": True,
    }, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.perf_counter()
    timestamps: list[float] = []
    chunks_text: list[str] = []
    raw_tail: list[str] = []
    triggered = False

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload_str = line[6:]
            if payload_str == "[DONE]":
                break
            if len(raw_tail) < 5:
                raw_tail.append(payload_str[:200])
            try:
                obj = json.loads(payload_str)
            except json.JSONDecodeError:
                continue
            ch = (obj.get("choices") or [{}])[0]
            txt = ch.get("text", "")
            if txt:
                now = time.perf_counter()
                timestamps.append(now)
                chunks_text.append(txt)
                if on_first_chunks is not None and not triggered and len(timestamps) >= trigger_after_chunks:
                    triggered = True
                    on_first_chunks()

    t_end = time.perf_counter()
    if not timestamps:
        raise RuntimeError(f"SSE stream produced 0 text chunks on {base_url} (events={raw_tail})")
    ttft_s = timestamps[0] - t0
    itls_ms = [(timestamps[i] - timestamps[i - 1]) * 1000.0 for i in range(1, len(timestamps))]
    max_itl_ms = max(itls_ms) if itls_ms else 0.0
    p50_itl_ms = statistics.median(itls_ms) if itls_ms else 0.0
    p95_itl_ms = sorted(itls_ms)[min(len(itls_ms) - 1, int(len(itls_ms) * 0.95))] if itls_ms else 0.0
    return {
        "text": "".join(chunks_text),
        "chunks": len(timestamps),
        "ttft_s": ttft_s,
        "total_s": t_end - t0,
        "max_itl_ms": max_itl_ms,
        "p50_itl_ms": p50_itl_ms,
        "p95_itl_ms": p95_itl_ms,
        "itls_ms": itls_ms,
    }


def build_haystack_text(base_url: str, min_tokens: int, secret_code: str,
                        backup_freq: str, unique_tag: str) -> str:
    """Deterministically builds technical archive text whose chat-user encoding is >= min_tokens."""
    fact_block = (
        f"[Document Tag: {unique_tag}]\n"
        "System Architecture Archive - Section 1.\n"
        f"CRITICAL SPECIFICATION RECORD: The Orion-7 subsystem calibration checksum is {secret_code}, "
        f"and its authorized backup telemetry frequency is {backup_freq}.\n"
        "All downstream engineering audits must quote this exact checksum or frequency when asked.\n\n"
    )
    filler_para = (
        f"[{unique_tag}] The thermal telemetry bus distributes synchronous status frames across four "
        "processing domains using deterministic ring arbitration. Each domain buffers local descriptor "
        "records in aligned scratchpad blocks, validates parity counters after every window boundary, "
        "and commits verified telemetry summaries into host staging pages without altering active lanes.\n"
    )
    # Calibrate single paragraph token count once via /tokenize
    one_tok = len(tokenize_messages(base_url, [{"role": "user", "content": fact_block}]))
    ten_tok = len(tokenize_messages(base_url, [{"role": "user", "content": fact_block + filler_para * 10}]))
    toks_per_para = max(20.0, (ten_tok - one_tok) / 10.0)
    est_paras = max(1, int((min_tokens - one_tok) / toks_per_para) + 2)
    doc = fact_block + filler_para * est_paras
    while len(tokenize_messages(base_url, [{"role": "user", "content": doc}])) < min_tokens:
        doc += filler_para * 4
    return doc + "\n\n"


def compare_logprobs(a: dict[str, Any], b: dict[str, Any]) -> tuple[float, float, float]:
    ga, gb = a["gen_ids"], b["gen_ids"]
    la, lb = a["gen_lps"], b["gen_lps"]
    n = min(len(ga), len(gb), len(la), len(lb))
    if n == 0:
        return 0.0, 99.0, 99.0
    matches = sum(1 for i in range(n) if ga[i] == gb[i])
    dlps = [abs(la[i] - lb[i]) for i in range(n)]
    return (100.0 * matches / n), (sum(dlps) / n), max(dlps)


def run_rag_test(url_a: str, url_b: str | None, model_a: str, model_b: str | None,
                 run_tag: str) -> dict[str, Any]:
    print("\n=== [P5 Test 1] RAG L0..20 Prefix Cache Hit ===", flush=True)
    secret = f"KESTREL-{run_tag}-94"
    freq = "742 Hz"
    # Shared document > 16,420 tokens so milestone P=16384 (full_40l=false) lies strictly in shared prefix!
    shared_text = build_haystack_text(url_a, 16420, secret, freq, f"RAG-{run_tag}")
    review_pad = (
        "Please carefully inspect every subsystem archive record, calibration register note, "
        "and downstream audit requirement listed in the document above before responding. "
    ) * 10
    q1_ids = tokenize_messages(url_a, [{"role": "user", "content": shared_text + review_pad +
        "Question: What is the authorized backup telemetry frequency of the Orion-7 subsystem? Reply with ONLY the frequency."}])
    q2_ids = tokenize_messages(url_a, [{"role": "user", "content": shared_text + "Audit Note A: " + review_pad +
        "Question: What is the exact Orion-7 subsystem calibration checksum? Reply with ONLY the checksum."}])
    q3_ids = tokenize_messages(url_a, [{"role": "user", "content": shared_text + "Audit Note B: " + review_pad +
        "Question: Quote ONLY the exact Orion-7 subsystem calibration checksum identifier."}])

    cp12 = common_prefix_len(q1_ids, q2_ids)
    cp13 = common_prefix_len(q1_ids, q3_ids)
    print(f"  [RAG setup] len(q1)={len(q1_ids)} len(q2)={len(q2_ids)} len(q3)={len(q3_ids)} "
          f"common(q1,q2)={cp12} common(q1,q3)={cp13} (milestone=16384)", flush=True)
    if min(cp12, cp13) < 16384 or min(len(q2_ids), len(q3_ids)) - 16384 < 256:
        raise RuntimeError(f"RAG shared prefix setup invalid: cp12={cp12}, cp13={cp13}, q2={len(q2_ids)}, q3={len(q3_ids)}")

    h0 = get_health(url_a)
    hits_before = int(h0.get("prefix_cache_hits", 0))

    # 1. Warm A with Q1 (cold prefill + saves P=16384 full_40l=false)
    res_a_cold = stream_completion(url_a, model_a, q1_ids, max_tokens=24)
    print(f"  [A cold Q1] prompt={len(q1_ids)} ttft={res_a_cold['ttft_s']:.3f}s total={res_a_cold['total_s']:.3f}s text={res_a_cold['text']!r}", flush=True)

    # 2. Query A with Q2 non-stream FIRST (hits P=16384 full_40l=false -> pure L0..20 hit!)
    res_a_lp = complete_greedy(url_a, model_a, q2_ids, max_tokens=32)
    h_lp = get_health(url_a)
    hits_after_lp = int(h_lp.get("prefix_cache_hits", 0))
    print(f"  [A warm Q2 LP] prompt={len(q2_ids)} total={res_a_lp['latency_s']:.3f}s "
          f"hits={hits_before}->{hits_after_lp} text={res_a_lp['text']!r}", flush=True)

    # 3. Query A with Q3 SSE SECOND (hits P=16384 full_40l=false -> pure L0..20 SSE TTFT!)
    res_a_warm_sse = stream_completion(url_a, model_a, q3_ids, max_tokens=32)
    h1 = get_health(url_a)
    hits_after_sse = int(h1.get("prefix_cache_hits", 0))
    print(f"  [A warm Q3 SSE] prompt={len(q3_ids)} ttft={res_a_warm_sse['ttft_s']:.3f}s total={res_a_warm_sse['total_s']:.3f}s "
          f"hits={hits_after_lp}->{hits_after_sse} text={res_a_warm_sse['text']!r}", flush=True)

    speedup = res_a_cold["ttft_s"] / max(res_a_warm_sse["ttft_s"], 1e-4)
    needle_ok = (secret in res_a_warm_sse["text"]) and (secret in res_a_lp["text"])

    match_pct, mean_dlp, max_dlp = 100.0, 0.0, 0.0
    b_ttft = None
    if url_b and model_b:
        res_b_sse = stream_completion(url_b, model_b, q3_ids, max_tokens=32)
        res_b_lp = complete_greedy(url_b, model_b, q2_ids, max_tokens=32)
        b_ttft = res_b_sse["ttft_s"]
        speedup = b_ttft / max(res_a_warm_sse["ttft_s"], 1e-4)
        match_pct, mean_dlp, max_dlp = compare_logprobs(res_a_lp, res_b_lp)
        print(f"  [B cold Q3/Q2] ttft={b_ttft:.3f}s total={res_b_sse['total_s']:.3f}s | "
              f"A-vs-B speedup={speedup:.2f}x match={match_pct:.1f}% mean|dlp|={mean_dlp:.6f} max|dlp|={max_dlp:.6f}", flush=True)
    else:
        print(f"  [A cold-vs-warm] speedup_info={speedup:.2f}x (informational only; absolute warm gate <= 0.40s)", flush=True)

    warm_ttft_limit_s = 0.40
    passed = (
        (hits_after_lp - hits_before) >= 1
        and (hits_after_sse - hits_after_lp) >= 1
        and res_a_warm_sse["ttft_s"] <= warm_ttft_limit_s
        and needle_ok
        and mean_dlp <= 0.002
        and match_pct == 100.0
    )
    print(f"  => RAG Test: {'PASS' if passed else 'FAIL'} "
          f"(warm_ttft={res_a_warm_sse['ttft_s']:.3f}s <= {warm_ttft_limit_s:.2f}s, "
          f"needle_ok={needle_ok}, speedup_info={speedup:.2f}x)", flush=True)
    return {
        "passed": passed,
        "hits_delta": hits_after_sse - hits_before,
        "a_cold_ttft_s": round(res_a_cold["ttft_s"], 4),
        "a_warm_ttft_s": round(res_a_warm_sse["ttft_s"], 4),
        "a_warm_ttft_limit_s": warm_ttft_limit_s,
        "b_cold_ttft_s": round(b_ttft, 4) if b_ttft is not None else None,
        "speedup_info": round(speedup, 2),
        "speedup": round(speedup, 2),
        "needle_ok": needle_ok,
        "tok_match_pct": round(match_pct, 2),
        "mean_abs_dlp": round(mean_dlp, 6),
        "max_abs_dlp": round(max_dlp, 6),
    }


def run_multiturn_test(url_a: str, url_b: str | None, model_a: str, model_b: str | None,
                       run_tag: str, prefix_tokens: int = 16500, label: str = "P5 Test 2") -> dict[str, Any]:
    print(f"\n=== [{label}] Multi-Turn full_40l Prefix Cache ({prefix_tokens} tok) ===", flush=True)
    secret = f"FALCON-{run_tag}-81"
    # Choose target strictly >= 32 tokens past a 256 boundary so p_full < len(turn1_ids)
    base_doc = build_haystack_text(url_a, prefix_tokens - 64, secret, "518 Hz", f"MT-{run_tag}")
    turn1_content = base_doc + "Turn 1 instruction: Reply with ONLY the single word OK to confirm archive received."
    turn1_ids = tokenize_messages(url_a, [{"role": "user", "content": turn1_content}])
    while (len(turn1_ids) % 256) < 24:
        turn1_content += " Confirm."
        turn1_ids = tokenize_messages(url_a, [{"role": "user", "content": turn1_content}])
    p_full = (len(turn1_ids) // 256) * 256

    h0 = get_health(url_a)
    hits_before = int(h0.get("prefix_cache_hits", 0))

    # Cold Turn 1 on A (saves full_40l=true at p_full and exact-end p_exact)
    t1_res = stream_completion(url_a, model_a, turn1_ids, max_tokens=8)
    t1_ans = t1_res["text"].strip() or "Understood, archive reviewed."
    print(f"  [A Turn 1 cold] prompt={len(turn1_ids)} p_full={p_full} ttft={t1_res['ttft_s']:.3f}s ans={t1_ans!r}", flush=True)

    turn2_ids = tokenize_messages(url_a, [
        {"role": "user", "content": turn1_content},
        {"role": "assistant", "content": t1_ans},
        {"role": "user", "content": "Now state ONLY the Orion-7 subsystem calibration checksum verbatim."},
    ])
    cp12 = common_prefix_len(turn1_ids, turn2_ids)
    if cp12 < p_full:
        raise RuntimeError(f"Multi-turn prefix mismatch: common_prefix={cp12} < p_full={p_full}")

    # Warm Turn 2 SSE on A (must hit full_40l=true at p_full)
    t2_sse = stream_completion(url_a, model_a, turn2_ids, max_tokens=32)
    h1 = get_health(url_a)
    hits_after = int(h1.get("prefix_cache_hits", 0))
    print(f"  [A Turn 2 warm SSE] prompt={len(turn2_ids)} common={cp12} ttft={t2_sse['ttft_s']:.3f}s total={t2_sse['total_s']:.3f}s "
          f"hits={hits_before}->{hits_after} text={t2_sse['text']!r}", flush=True)

    needle_ok = secret in t2_sse["text"]
    match_pct, mean_dlp, max_dlp = 100.0, 0.0, 0.0
    if url_b and model_b:
        res_a_lp = complete_greedy(url_a, model_a, turn2_ids, max_tokens=32)
        res_b_lp = complete_greedy(url_b, model_b, turn2_ids, max_tokens=32)
        match_pct, mean_dlp, max_dlp = compare_logprobs(res_a_lp, res_b_lp)
        print(f"  [B Turn 2 cold] time={res_b_lp['latency_s']:.3f}s | match={match_pct:.1f}% "
              f"mean|dlp|={mean_dlp:.6f} max|dlp|={max_dlp:.6f}", flush=True)

    ttft_thresh = 0.8 if prefix_tokens >= 60000 else 0.25
    passed = (
        (hits_after - hits_before) >= 1
        and t2_sse["ttft_s"] <= ttft_thresh
        and needle_ok
        and mean_dlp <= 0.01
        and match_pct >= 98.0
    )
    print(f"  => Multi-Turn Test ({prefix_tokens} tok): {'PASS' if passed else 'FAIL'} "
          f"(ttft={t2_sse['ttft_s']:.3f}s <= {ttft_thresh}s, needle_ok={needle_ok})", flush=True)
    return {
        "passed": passed,
        "prompt_tokens": len(turn2_ids),
        "p_full": p_full,
        "hits_delta": hits_after - hits_before,
        "a_turn1_ttft_s": round(t1_res["ttft_s"], 4),
        "a_turn2_ttft_s": round(t2_sse["ttft_s"], 4),
        "a_turn2_total_s": round(t2_sse["total_s"], 4),
        "needle_ok": needle_ok,
        "tok_match_pct": round(match_pct, 2),
        "mean_abs_dlp": round(mean_dlp, 6),
        "max_abs_dlp": round(max_dlp, 6),
    }


def run_interleave_once(base_url: str, model: str, decode_prompt: list[int],
                        needle_ids: list[int], expected_decode_text: str,
                        secret: str) -> dict[str, Any]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        needle_fut: list[concurrent.futures.Future[dict[str, Any]]] = []

        def launch_needle() -> None:
            needle_fut.append(pool.submit(complete_greedy, base_url, model, needle_ids, 32, 300.0))

        sse_res = stream_completion(
            base_url, model, decode_prompt, max_tokens=160,
            on_first_chunks=launch_needle, trigger_after_chunks=5,
        )
        if not needle_fut:
            raise RuntimeError("Concurrent needle was never triggered by SSE stream")
        needle_res = needle_fut[0].result(timeout=300.0)

    decode_exact = (sse_res["text"] == expected_decode_text)
    if not decode_exact:
        mm = next((i for i, (a, b) in enumerate(zip(sse_res["text"], expected_decode_text)) if a != b),
                  min(len(sse_res["text"]), len(expected_decode_text)))
        print(f"    [diag mismatch @char {mm}] got={sse_res['text'][max(0, mm-10):mm+30]!r} "
              f"exp={expected_decode_text[max(0, mm-10):mm+30]!r} "
              f"(len {len(sse_res['text'])} vs {len(expected_decode_text)})", flush=True)
    needle_ok = (secret in needle_res["text"])
    return {
        "sse_ttft_s": round(sse_res["ttft_s"], 4),
        "sse_total_s": round(sse_res["total_s"], 4),
        "max_itl_ms": round(sse_res["max_itl_ms"], 1),
        "p50_itl_ms": round(sse_res["p50_itl_ms"], 1),
        "p95_itl_ms": round(sse_res["p95_itl_ms"], 1),
        "chunks": sse_res["chunks"],
        "decode_exact": decode_exact,
        "needle_latency_s": round(needle_res["latency_s"], 3),
        "needle_ok": needle_ok,
        "needle_text": needle_res["text"],
    }


def run_interleave_test(url_a: str, url_b: str | None, model_a: str, model_b: str | None,
                        run_tag: str) -> dict[str, Any]:
    print("\n=== [P5 Test 3] Chunked Prefill Interleaving ITL Protection ===", flush=True)
    decode_prompt = tokenize_messages(
        url_a,
        [{
            "role": "user",
            "content": (
                "Output the exact integers from 1 to 75 separated by ', ' on a single line "
                "(starting with 1, 2, 3 and ending with 75). Output ONLY the numbers with no extra text."
            ),
        }],
    )
    ref = complete_greedy(url_a, model_a, decode_prompt, max_tokens=160)
    expected_decode_text = ref["text"]

    # Unique uncached 16.4K needle prompt for Group A
    secret_a = f"OSPRAY-{run_tag}-A7"
    needle_a_text = (
        build_haystack_text(url_a, 16300, secret_a, "915 Hz", f"ILV-A-{run_tag}")
        + "Question: State ONLY the exact Orion-7 subsystem calibration checksum verbatim."
    )
    needle_a = tokenize_messages(url_a, [{"role": "user", "content": needle_a_text}])
    res_a = run_interleave_once(url_a, model_a, decode_prompt, needle_a, expected_decode_text, secret_a)
    print(f"  [A SLICE=2048] chunks={res_a['chunks']} p50_itl={res_a['p50_itl_ms']}ms "
          f"p95_itl={res_a['p95_itl_ms']}ms max_itl={res_a['max_itl_ms']}ms "
          f"decode_exact={res_a['decode_exact']} needle_ok={res_a['needle_ok']} "
          f"needle_time={res_a['needle_latency_s']}s", flush=True)

    res_b = None
    if url_b and model_b:
        secret_b = f"OSPRAY-{run_tag}-B7"
        needle_b_text = (
            build_haystack_text(url_b, 16300, secret_b, "915 Hz", f"ILV-B-{run_tag}")
            + "Question: State ONLY the exact Orion-7 subsystem calibration checksum verbatim."
        )
        needle_b = tokenize_messages(url_b, [{"role": "user", "content": needle_b_text}])
        res_b = run_interleave_once(url_b, model_b, decode_prompt, needle_b, expected_decode_text, secret_b)
        print(f"  [B SLICE=0]    chunks={res_b['chunks']} p50_itl={res_b['p50_itl_ms']}ms "
              f"p95_itl={res_b['p95_itl_ms']}ms max_itl={res_b['max_itl_ms']}ms "
              f"decode_exact={res_b['decode_exact']} needle_ok={res_b['needle_ok']} "
              f"needle_time={res_b['needle_latency_s']}s", flush=True)

    max_itl_limit_ms = 170.0
    passed = res_a["max_itl_ms"] <= max_itl_limit_ms and res_a["decode_exact"] and res_a["needle_ok"]
    print(f"  => Interleave Test: {'PASS' if passed else 'FAIL'} (A max_itl={res_a['max_itl_ms']}ms <= {max_itl_limit_ms:.0f}ms)", flush=True)
    return {"passed": passed, "max_itl_limit_ms": max_itl_limit_ms, "a": res_a, "b": res_b}


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase P5 Serving Quality & Performance Gate")
    ap.add_argument("--url-a", required=True, help="Group A URL (P5 enabled)")
    ap.add_argument("--url-b", default="", help="Optional Group B URL (P5 disabled baseline)")
    ap.add_argument("--modes", default="rag,multiturn,interleave",
                    help="Comma-separated modes: rag,multiturn,interleave,longctx_multiturn")
    ap.add_argument("--longctx-tokens", type=int, default=65536,
                    help="Prompt tokens for longctx_multiturn mode")
    ap.add_argument("--tag", default="", help="Unique tag to ensure cold cache keys")
    ap.add_argument("--out", default="", help="Optional JSON report path")
    args = ap.parse_args()

    valid_modes = {"rag", "multiturn", "interleave", "longctx_multiturn"}
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    unknown_modes = [m for m in modes if m not in valid_modes]
    if not modes or unknown_modes:
        raise SystemExit(f"FATAL: invalid --modes {args.modes!r} (valid={sorted(valid_modes)}, unknown={unknown_modes})")

    run_tag = args.tag or str(int(time.time()))[-6:]
    ha = get_health(args.url_a)
    model_a = str(ha.get("model", "DeepSeek-V4.1-Flash"))
    url_b = args.url_b.strip() or None
    model_b = None
    if url_b:
        hb = get_health(url_b)
        model_b = str(hb.get("model", model_a))
    report: dict[str, Any] = {
        "url_a": args.url_a,
        "url_b": url_b,
        "run_tag": run_tag,
        "health_a_before": ha,
        "results": {},
    }

    all_pass = True
    if "rag" in modes:
        r = run_rag_test(args.url_a, url_b, model_a, model_b, run_tag)
        report["results"]["rag"] = r
        all_pass = all_pass and r["passed"]
    if "multiturn" in modes:
        r = run_multiturn_test(args.url_a, url_b, model_a, model_b, run_tag, prefix_tokens=16500, label="P5 Test 2")
        report["results"]["multiturn"] = r
        all_pass = all_pass and r["passed"]
    if "interleave" in modes:
        r = run_interleave_test(args.url_a, url_b, model_a, model_b, run_tag)
        report["results"]["interleave"] = r
        all_pass = all_pass and r["passed"]
    if "longctx_multiturn" in modes:
        r = run_multiturn_test(
            args.url_a, url_b, model_a, model_b, f"{run_tag}-LC",
            prefix_tokens=args.longctx_tokens,
            label=f"P5 128K Multi-Turn ({args.longctx_tokens} tok)",
        )
        report["results"]["longctx_multiturn"] = r
        all_pass = all_pass and r["passed"]

    report["health_a_after"] = get_health(args.url_a)
    report["all_pass"] = all_pass

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n=== Phase P5 Serving Gate: {'PASS' if all_pass else 'FAIL'} ===", flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
