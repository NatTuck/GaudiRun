#!/usr/bin/env python3
"""Long-context Decoder Replay vs Full-40-Layer Fidelity Gate for Phase P3-2."""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any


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


def get_model_name(base_url: str) -> str:
    _, data, _ = http_json(base_url, "/v1/models", timeout=30.0)
    return data["data"][0]["id"]


def generate_greedy(base_url: str, model: str, ids: list[int], max_tokens: int) -> tuple[list[int], list[float], float]:
    _, r, dt = http_json(
        base_url,
        "/v1/completions",
        {
            "model": model,
            "prompt": ids,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 42,
            "logprobs": 1,
            "return_tokens_as_token_ids": True,
        },
        timeout=900.0,
    )
    ch = r["choices"][0]
    lp = ch["logprobs"]
    toks = lp["tokens"]
    gen_ids = [int(str(t).split(":")[-1]) for t in toks]
    gen_lps = [float(x) for x in lp["token_logprobs"]]
    return gen_ids, gen_lps, dt


def score_prompt_logprobs(base_url: str, model: str, ids: list[int]) -> tuple[list[dict[str, Any] | None], float]:
    _, r, dt = http_json(
        base_url,
        "/v1/completions",
        {
            "model": model,
            "prompt": ids,
            "max_tokens": 1,
            "temperature": 0.0,
            "prompt_logprobs": 1,
        },
        timeout=900.0,
    )
    return r["choices"][0]["prompt_logprobs"], dt


def build_prompt_ids(seed_ids: list[int], length: int) -> list[int]:
    # Deterministic non-trivial token prompt of exact `length`
    out = []
    while len(out) < length:
        out.extend(seed_ids)
    return out[:length]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url-a", required=True)
    ap.add_argument("--url-b", required=True)
    ap.add_argument("--oracle", default="/dev/shm/g2m/oracle_ppl_bf16_v41.json")
    ap.add_argument("--lengths", default="4096,16384")
    ap.add_argument("--gen-tokens", type=int, default=64)
    ap.add_argument("--tol-dlp", type=float, default=0.021)
    ap.add_argument("--out", default="/tmp/p3_2_fidelity.json")
    args = ap.parse_args()
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    if not lengths or any(L <= 0 for L in lengths):
        raise SystemExit(f"FATAL: --lengths {args.lengths!r} must contain >=1 positive integer")
    if args.gen_tokens <= 0:
        raise SystemExit(f"FATAL: --gen-tokens must be > 0 (got {args.gen_tokens})")

    with open(args.oracle, "r", encoding="utf-8") as f:
        seed_ids = [int(x) for x in json.load(f)["ids"]]

    model_a = get_model_name(args.url_a)
    model_b = get_model_name(args.url_b)

    results = []
    all_pass = True
    for L in lengths:
        p_ids = build_prompt_ids(seed_ids, L)
        gen_a, lps_a, dt_a = generate_greedy(args.url_a, model_a, p_ids, args.gen_tokens)
        gen_b, lps_b, dt_b = generate_greedy(args.url_b, model_b, p_ids, args.gen_tokens)
        # Teacher-force Group A's sequence on Group B (full 40-layer) to compute exact mean |Δlogprob|
        pl_b, dt_tf_b = score_prompt_logprobs(args.url_b, model_b, p_ids + gen_a)

        diffs = []
        off_argmax = 0
        max_gap = 0.0
        for k, (tid, dlp_a) in enumerate(zip(gen_a, lps_a)):
            entry = pl_b[L + k]
            info = entry[str(tid)]
            plp_b = float(info["logprob"])
            rk = int(info["rank"])
            top_lp = max(float(v["logprob"]) for v in entry.values())
            gap = max(0.0, top_lp - plp_b)
            diffs.append(abs(dlp_a - plp_b))
            if rk != 1:
                off_argmax += 1
                max_gap = max(max_gap, gap)

        mean_dlp = sum(diffs) / max(1, len(diffs))
        max_dlp = max(diffs) if diffs else 0.0
        exact_tok_match = sum(1 for a, b in zip(gen_a, gen_b) if a == b)
        passed = (len(gen_a) > 0) and (len(diffs) == len(gen_a)) and (mean_dlp <= args.tol_dlp)
        if not passed:
            all_pass = False
        row = {
            "length": L,
            "gen_tokens": len(gen_a),
            "dt_a_s": round(dt_a, 3),
            "dt_b_s": round(dt_b, 3),
            "dt_b_tf_s": round(dt_tf_b, 3),
            "speedup_a_vs_b": round(dt_b / max(dt_a, 1e-6), 2),
            "mean_abs_dlp_vs_full40": round(mean_dlp, 6),
            "max_abs_dlp_vs_full40": round(max_dlp, 6),
            "off_argmax_vs_full40": f"{off_argmax}/{len(gen_a)}",
            "max_gap": round(max_gap, 4),
            "greedy_exact_match_a_vs_b": f"{exact_tok_match}/{len(gen_a)}",
            "passed": passed,
        }
        results.append(row)
        print(
            f"[Replay Fidelity L={L}] mean|dlp|={row['mean_abs_dlp_vs_full40']:.6f} "
            f"(tol={args.tol_dlp}) off_argmax={row['off_argmax_vs_full40']} "
            f"exact_tok={row['greedy_exact_match_a_vs_b']} "
            f"dt_a={row['dt_a_s']}s vs dt_b={row['dt_b_s']}s ({row['speedup_a_vs_b']}x) -> "
            f"{'PASS' if passed else 'FAIL'}"
        )

    out_obj = {"all_pass": all_pass, "tol_dlp": args.tol_dlp, "results": results}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
