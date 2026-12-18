#!/usr/bin/env python3
"""L2 Continuous-Fidelity Ruler for g2m_server (DeepSeek-V4.1-Flash on Gaudi2).

Pure Python 3 stdlib (zero third-party deps). Measures:
  1) ppl: 1536-token teacher-forced PPL & per-token Δlogprob / argmax match vs CPU Golden Oracle
  2) decode_tf: Decode vs Prefill teacher-forced self-consistency across concurrent prompts
  3) long_tf: Cross-SWA=128 & cross-cb=500 long-sequence decode vs prefill self-consistency
  4) --compare <a.json> <b.json>: Offline Group A vs Group B per-position logprob & argmax comparison
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import pathlib
import sys
import time
import urllib.error
import urllib.request
from typing import Any


DECODE_TF_PROMPTS = [
    "Explain in about 150 words how a hash table handles collisions, with one concrete example.",
    "Write a short Python function that merges two sorted lists, then explain its complexity.",
    "Summarize the causes of the French Revolution in five bullet points.",
    "A train leaves at 3:40 pm and the trip takes 2 hours 35 minutes. When does it arrive? Show your steps.",
    "请用约150字简述什么是注意力机制中的KV Cache，并给出一个具体加速效果的例子。",
    "用Python写一个快速排序函数，并分析其平均与最坏时间复杂度。",
]


def http_json(base_url: str, path: str, payload: dict[str, Any] | None = None,
              timeout: float = 600.0) -> tuple[int, Any, float]:
    url = base_url.rstrip("/") + path
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=("POST" if payload is not None else "GET"))
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        return e.code, raw, time.perf_counter() - t0


def get_model_name(base_url: str) -> str:
    st, data, _ = http_json(base_url, "/v1/models", timeout=30.0)
    if st != 200 or not isinstance(data, dict):
        raise RuntimeError(f"GET /v1/models failed: status={st} body={data}")
    return data["data"][0]["id"]


def post_ok(base_url: str, path: str, payload: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    st, data, _ = http_json(base_url, path, payload, timeout=timeout)
    if st != 200 or not isinstance(data, dict):
        raise RuntimeError(f"POST {path} failed: status={st} body={str(data)[:400]}")
    return data


def score_prompt_logprobs(base_url: str, model: str, ids: list[int], level: int = 1) -> list[dict[str, Any] | None]:
    r = post_ok(
        base_url,
        "/v1/completions",
        {
            "model": model,
            "prompt": ids,
            "max_tokens": 1,
            "temperature": 0.0,
            "prompt_logprobs": level,
        },
        timeout=900.0,
    )
    return r["choices"][0]["prompt_logprobs"]


def compare_against_oracle(server_nll: list[float], server_top1_ids: list[int],
                           oracle: dict[str, Any], tol_ppl: float, tol_dlp: float, tol_argmax_pct: float) -> dict[str, Any]:
    ref_nll = oracle["nll"][: len(server_nll)]
    ref_argmax = oracle.get("argmax_ids", [])[: len(server_nll)]
    server_ppl = math.exp(sum(server_nll) / max(1, len(server_nll)))
    oracle_ppl = math.exp(sum(ref_nll) / max(1, len(ref_nll)))
    abs_diffs = [abs(a - b) for a, b in zip(server_nll, ref_nll)]
    mean_abs_dlp = sum(abs_diffs) / max(1, len(abs_diffs))
    max_abs_dlp = max(abs_diffs) if abs_diffs else 0.0
    delta_ppl = server_ppl - oracle_ppl

    argmax_mismatch = None
    argmax_mismatch_pct = None
    if ref_argmax and len(ref_argmax) == len(server_top1_ids):
        argmax_mismatch = sum(1 for a, b in zip(server_top1_ids, ref_argmax) if int(a) != int(b))
        argmax_mismatch_pct = 100.0 * argmax_mismatch / max(1, len(ref_argmax))

    passed = (
        len(server_nll) > 0
        and len(server_nll) == len(ref_nll)
        and abs(delta_ppl) <= tol_ppl
        and mean_abs_dlp <= tol_dlp
        and (argmax_mismatch_pct is None or argmax_mismatch_pct <= tol_argmax_pct)
    )
    return {
        "passed": passed,
        "tokens": len(server_nll),
        "server_ppl": round(server_ppl, 6),
        "oracle_ppl": round(oracle_ppl, 6),
        "delta_ppl": round(delta_ppl, 6),
        "abs_delta_ppl": round(abs(delta_ppl), 6),
        "mean_abs_dlp": round(mean_abs_dlp, 6),
        "max_abs_dlp": round(max_abs_dlp, 6),
        "argmax_mismatch_count": argmax_mismatch,
        "argmax_mismatch_pct": round(argmax_mismatch_pct, 4) if argmax_mismatch_pct is not None else None,
    }


def run_ppl_suite(base_url: str, model: str, oracle_path: str | None, oracle_mxfp8_path: str | None,
                  ids_only_path: str | None, tol_ppl: float, tol_dlp: float, tol_argmax_pct: float) -> dict[str, Any]:
    src_path = ids_only_path if ids_only_path else oracle_path
    assert src_path is not None
    with open(src_path, "r", encoding="utf-8") as f:
        src_obj = json.load(f)
    ids = [int(x) for x in src_obj["ids"]]

    t0 = time.perf_counter()
    pl = score_prompt_logprobs(base_url, model, ids, level=1)
    dt = time.perf_counter() - t0

    server_nll: list[float] = []
    server_lps: list[float] = []
    server_top1_ids: list[int] = []
    server_ranks: list[int] = []
    missing = 0
    for i, entry in enumerate(pl[1:], start=1):
        tgt = str(ids[i])
        if not entry or tgt not in entry:
            missing += 1
            continue
        tgt_info = entry[tgt]
        lp = float(tgt_info["logprob"])
        server_lps.append(lp)
        server_nll.append(-lp)
        server_ranks.append(int(tgt_info.get("rank", 0)))
        top1_tok = min(entry.items(), key=lambda kv: (int(kv[1].get("rank", 1 << 30)), int(kv[0])))[0]
        server_top1_ids.append(int(top1_tok))

    server_ppl = math.exp(sum(server_nll) / max(1, len(server_nll))) if server_nll else float("nan")
    res: dict[str, Any] = {
        "passed": (missing == 0 and math.isfinite(server_ppl) and len(server_nll) == len(ids) - 1),
        "seconds": round(dt, 2),
        "tokens": len(server_nll),
        "missing": missing,
        "server_ppl": round(server_ppl, 6) if math.isfinite(server_ppl) else None,
        "per_pos_logprob": [round(x, 6) for x in server_lps],
        "per_pos_top1_id": server_top1_ids,
        "per_pos_rank": server_ranks,
    }

    if not ids_only_path:
        primary = compare_against_oracle(server_nll, server_top1_ids, src_obj, tol_ppl, tol_dlp, tol_argmax_pct)
        primary["missing"] = missing
        primary["passed"] = primary["passed"] and (missing == 0)
        res["vs_bf16_oracle"] = primary
        res["passed"] = primary["passed"]

        if oracle_mxfp8_path and pathlib.Path(oracle_mxfp8_path).exists():
            with open(oracle_mxfp8_path, "r", encoding="utf-8") as f:
                oracle_mxfp8 = json.load(f)
            res["vs_mxfp8_oracle"] = compare_against_oracle(
                server_nll, server_top1_ids, oracle_mxfp8, tol_ppl, tol_dlp, tol_argmax_pct
            )

    return res


def tokenize_chat(base_url: str, text: str) -> list[int]:
    r = post_ok(
        base_url,
        "/tokenize",
        {"messages": [{"role": "user", "content": text}], "chat_template_kwargs": {"thinking": False}},
        timeout=60.0,
    )
    return [int(x) for x in r["tokens"]]


def generate_with_logprobs(base_url: str, model: str, ids: list[int], max_tokens: int) -> tuple[list[int], list[float]]:
    r = post_ok(
        base_url,
        "/v1/completions",
        {
            "model": model,
            "prompt": ids,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "logprobs": 1,
            "return_tokens_as_token_ids": True,
        },
        timeout=600.0,
    )
    lp = r["choices"][0]["logprobs"]
    gen_ids = [int(x) for x in lp["token_ids"]]
    gen_lps = [float(x) for x in lp["token_logprobs"]]
    return gen_ids, gen_lps


def eval_decode_vs_prefill(base_url: str, model: str, prompt_ids_list: list[list[int]], max_tokens: int,
                           concurrency: int, tol_dlp: float, tol_off_pct: float, tol_max_gap: float) -> dict[str, Any]:
    gens: list[tuple[list[int], list[float]] | None] = [None] * len(prompt_ids_list)

    def _run_one(idx: int) -> tuple[int, tuple[list[int], list[float]]]:
        return idx, generate_with_logprobs(base_url, model, prompt_ids_list[idx], max_tokens)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        futs = [ex.submit(_run_one, i) for i in range(len(prompt_ids_list))]
        for fut in concurrent.futures.as_completed(futs):
            idx, res = fut.result()
            gens[idx] = res

    total = 0
    off_top = 0
    sum_d = 0.0
    worst = 0.0
    max_gap = 0.0
    per_prompt = []

    for i, item in enumerate(gens):
        assert item is not None
        gen_ids, dec_lps = item
        p_ids = prompt_ids_list[i]
        pl = score_prompt_logprobs(base_url, model, p_ids + gen_ids, level=1)
        diffs: list[float] = []
        bad: list[tuple[int, int, float]] = []
        for k, (tid, dlp) in enumerate(zip(gen_ids, dec_lps)):
            entry = pl[len(p_ids) + k]
            if not entry or str(tid) not in entry:
                raise RuntimeError(f"missing prompt_logprob at gen offset {k} for token {tid}")
            info = entry[str(tid)]
            plp = float(info["logprob"])
            rk = int(info["rank"])
            top_lp = max(float(v["logprob"]) for v in entry.values())
            gap = max(0.0, top_lp - plp)
            d = abs(dlp - plp)
            diffs.append(d)
            if rk != 1:
                bad.append((k, rk, round(gap, 4)))
                max_gap = max(max_gap, gap)
        total += len(gen_ids)
        off_top += len(bad)
        sum_d += sum(diffs)
        worst = max(worst, max(diffs) if diffs else 0.0)
        per_prompt.append({
            "prompt_idx": i,
            "prompt_tokens": len(p_ids),
            "gen_tokens": len(gen_ids),
            "mean_abs_dlp": round(sum(diffs) / max(1, len(diffs)), 6),
            "off_argmax": len(bad),
            "sample_off_argmax": bad[:5],
        })

    mean_dlp = sum_d / max(1, total)
    off_pct = 100.0 * off_top / max(1, total)
    passed = (total > 0) and (mean_dlp <= tol_dlp) and (off_pct <= tol_off_pct) and (max_gap < tol_max_gap)
    return {
        "passed": passed,
        "tokens": total,
        "mean_abs_dlp": round(mean_dlp, 6),
        "worst_abs_dlp": round(worst, 6),
        "off_argmax_count": off_top,
        "off_argmax_pct": round(off_pct, 4),
        "max_gap": round(max_gap, 4),
        "per_prompt": per_prompt,
    }


def _extract_ppl(ppl_section: dict[str, Any]) -> float:
    if ppl_section.get("server_ppl") is not None:
        return float(ppl_section["server_ppl"])
    return float(ppl_section["vs_bf16_oracle"]["server_ppl"])


def compare_reports(path_a: str, path_b: str) -> int:
    with open(path_a, "r", encoding="utf-8") as f:
        ra = json.load(f)
    with open(path_b, "r", encoding="utf-8") as f:
        rb = json.load(f)
    pa = ra["ppl"]
    pb = rb["ppl"]
    lps_a = pa["per_pos_logprob"]
    lps_b = pb["per_pos_logprob"]
    top_a = pa["per_pos_top1_id"]
    top_b = pb["per_pos_top1_id"]
    n = min(len(lps_a), len(lps_b))
    diffs = [abs(a - b) for a, b in zip(lps_a[:n], lps_b[:n])]
    agree = sum(1 for a, b in zip(top_a[:n], top_b[:n]) if int(a) == int(b))
    ppl_a = _extract_ppl(pa)
    ppl_b = _extract_ppl(pb)
    out = {
        "tokens": n,
        "group_a_ppl": ppl_a,
        "group_b_ppl": ppl_b,
        "delta_ppl_a_minus_b": round(ppl_a - ppl_b, 6),
        "mean_abs_dlp_a_vs_b": round(sum(diffs) / max(1, n), 6),
        "max_abs_dlp_a_vs_b": round(max(diffs) if diffs else 0.0, 6),
        "argmax_agree_count": agree,
        "argmax_agree_pct": round(100.0 * agree / max(1, n), 4),
        "argmax_diff_count": n - agree,
    }
    print(json.dumps(out, indent=2))
    return 0


def score_offline_report(report_path: str, oracle_path: str, oracle_mxfp8_path: str | None,
                         tol_ppl: float, tol_dlp: float, tol_argmax_pct: float) -> int:
    with open(report_path, "r", encoding="utf-8") as f:
        rep = json.load(f)
    with open(oracle_path, "r", encoding="utf-8") as f:
        oracle_bf16 = json.load(f)
    ppl_sec = rep["ppl"]
    server_nll = [-float(x) for x in ppl_sec["per_pos_logprob"]]
    server_top1_ids = [int(x) for x in ppl_sec["per_pos_top1_id"]]
    missing = int(ppl_sec.get("missing", 0))

    primary = compare_against_oracle(server_nll, server_top1_ids, oracle_bf16, tol_ppl, tol_dlp, tol_argmax_pct)
    primary["missing"] = missing
    primary["passed"] = primary["passed"] and (missing == 0)
    ppl_sec["vs_bf16_oracle"] = primary
    ppl_sec["passed"] = primary["passed"]
    print(
        f"[score_offline] {report_path} | server={primary['server_ppl']:.6f} vs bf16_oracle={primary['oracle_ppl']:.6f} "
        f"(delta={primary['delta_ppl']:+.6f}, mean|dlp|={primary['mean_abs_dlp']:.6f}, "
        f"argmax_off={primary['argmax_mismatch_count']}/{primary['tokens']} [{primary['argmax_mismatch_pct']}%]) "
        f"-> {'PASS' if primary['passed'] else 'FAIL'}"
    )

    if oracle_mxfp8_path and pathlib.Path(oracle_mxfp8_path).exists():
        with open(oracle_mxfp8_path, "r", encoding="utf-8") as f:
            oracle_mxfp8 = json.load(f)
        m8 = compare_against_oracle(server_nll, server_top1_ids, oracle_mxfp8, tol_ppl, tol_dlp, tol_argmax_pct)
        ppl_sec["vs_mxfp8_oracle"] = m8
        print(
            f"[score_offline] {report_path} | server={m8['server_ppl']:.6f} vs mxfp8_oracle={m8['oracle_ppl']:.6f} "
            f"(delta={m8['delta_ppl']:+.6f}, mean|dlp|={m8['mean_abs_dlp']:.6f}, "
            f"argmax_off={m8['argmax_mismatch_count']}/{m8['tokens']} [{m8['argmax_mismatch_pct']}%])"
        )

    rep["passed"] = bool(ppl_sec["passed"] and rep["decode_tf"]["passed"] and rep["long_tf"]["passed"])
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    return 0 if rep["passed"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8081")
    ap.add_argument("--oracle", default="/dev/shm/g2m/oracle_ppl_bf16_v41.json")
    ap.add_argument("--oracle-mxfp8", default="/dev/shm/g2m/oracle_ppl_mxfp8_v41.json")
    ap.add_argument("--ids-only", default="", help="Score prompt_logprobs on ids JSON without CPU oracle")
    ap.add_argument("--score-offline", default="", help="Score an existing report JSON offline against --oracle")
    ap.add_argument("--concurrent", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--long-prefix", type=int, default=540)
    ap.add_argument("--long-gen", type=int, default=160)
    ap.add_argument("--tol-ppl", type=float, default=0.015)
    ap.add_argument("--tol-ppl-dlp", type=float, default=0.045)
    ap.add_argument("--tol-dlp", type=float, default=0.025)
    ap.add_argument("--tol-long-dlp", type=float, default=0.045)
    ap.add_argument("--tol-argmax-pct", type=float, default=2.0)
    ap.add_argument("--tol-long-argmax-pct", type=float, default=7.0)
    ap.add_argument("--tol-max-gap", type=float, default=2.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--compare", nargs=2, metavar=("A_JSON", "B_JSON"))
    args = ap.parse_args()

    if args.compare:
        return compare_reports(args.compare[0], args.compare[1])
    if args.score_offline:
        return score_offline_report(args.score_offline, args.oracle, args.oracle_mxfp8,
                                    args.tol_ppl, args.tol_ppl_dlp, args.tol_argmax_pct)

    model = get_model_name(args.url)
    print(f"[eval_ppl_logprob] target={args.url} model={model}", flush=True)

    ids_only_path = args.ids_only or None
    ppl_res = run_ppl_suite(args.url, model, args.oracle, args.oracle_mxfp8, ids_only_path,
                            args.tol_ppl, args.tol_ppl_dlp, args.tol_argmax_pct)
    if ids_only_path:
        print(
            f"  [PPL ids-only] server_ppl={ppl_res['server_ppl']} tokens={ppl_res['tokens']} "
            f"missing={ppl_res['missing']} ({ppl_res['seconds']}s) -> {'PASS' if ppl_res['passed'] else 'FAIL'}",
            flush=True,
        )
    else:
        bf16_cmp = ppl_res["vs_bf16_oracle"]
        print(
            f"  [PPL] server={bf16_cmp['server_ppl']:.6f} vs bf16_oracle={bf16_cmp['oracle_ppl']:.6f} "
            f"(delta={bf16_cmp['delta_ppl']:+.6f}, mean|dlp|={bf16_cmp['mean_abs_dlp']:.6f}, "
            f"argmax_off={bf16_cmp['argmax_mismatch_count']}/{bf16_cmp['tokens']} [{bf16_cmp['argmax_mismatch_pct']}%], "
            f"missing={ppl_res['missing']}) -> {'PASS' if ppl_res['passed'] else 'FAIL'}",
            flush=True,
        )
        if "vs_mxfp8_oracle" in ppl_res:
            m8 = ppl_res["vs_mxfp8_oracle"]
            print(
                f"  [PPL vs MXFP8 Oracle] server={m8['server_ppl']:.6f} vs mxfp8_oracle={m8['oracle_ppl']:.6f} "
                f"(delta={m8['delta_ppl']:+.6f}, mean|dlp|={m8['mean_abs_dlp']:.6f}, "
                f"argmax_off={m8['argmax_mismatch_count']}/{m8['tokens']} [{m8['argmax_mismatch_pct']}%])",
                flush=True,
            )

    prompt_ids_list = [tokenize_chat(args.url, p) for p in DECODE_TF_PROMPTS]
    decode_tf_res = eval_decode_vs_prefill(
        args.url, model, prompt_ids_list, args.max_tokens, args.concurrent,
        args.tol_dlp, args.tol_argmax_pct, args.tol_max_gap,
    )
    print(
        f"  [DECODE-TF] tokens={decode_tf_res['tokens']} mean|dlp|={decode_tf_res['mean_abs_dlp']:.6f} "
        f"off_argmax={decode_tf_res['off_argmax_count']}/{decode_tf_res['tokens']} ({decode_tf_res['off_argmax_pct']}%) "
        f"max_gap={decode_tf_res['max_gap']:.4f} -> {'PASS' if decode_tf_res['passed'] else 'FAIL'}",
        flush=True,
    )

    long_src_path = ids_only_path if ids_only_path else args.oracle
    with open(long_src_path, "r", encoding="utf-8") as f:
        long_src = [int(x) for x in json.load(f)["ids"][: args.long_prefix]]
    long_tf_res = eval_decode_vs_prefill(
        args.url, model, [long_src], args.long_gen, 1,
        args.tol_long_dlp, args.tol_long_argmax_pct, args.tol_max_gap,
    )
    print(
        f"  [LONG-TF pos={args.long_prefix}..{args.long_prefix + args.long_gen}] "
        f"tokens={long_tf_res['tokens']} mean|dlp|={long_tf_res['mean_abs_dlp']:.6f} "
        f"off_argmax={long_tf_res['off_argmax_count']}/{long_tf_res['tokens']} ({long_tf_res['off_argmax_pct']}%) "
        f"max_gap={long_tf_res['max_gap']:.4f} -> {'PASS' if long_tf_res['passed'] else 'FAIL'}",
        flush=True,
    )

    overall = ppl_res["passed"] and decode_tf_res["passed"] and long_tf_res["passed"]
    report = {
        "url": args.url,
        "model": model,
        "passed": overall,
        "ppl": ppl_res,
        "decode_tf": decode_tf_res,
        "long_tf": long_tf_res,
    }
    if args.out:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(f"[eval_ppl_logprob] OVERALL: {'PASS' if overall else 'FAIL'}", flush=True)
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
