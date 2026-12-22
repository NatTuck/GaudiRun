#!/usr/bin/env python3
"""L2 Continuous-Fidelity Ruler for Mistral 5 Nano (g2m_server_mistral5).

Pure Python 3 stdlib (zero third-party deps). Measures:
  1) ppl: teacher-forced PPL & per-token delta-logprob / argmax match vs CPU Golden Oracle
  2) decode_tf: Decode vs Prefill teacher-forced self-consistency across concurrent prompts
  3) long_tf: Cross-DSA index_topk=2048 long-sequence decode vs prefill self-consistency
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


def _resolve_path(p: str) -> pathlib.Path:
    """Resolve a path relative to CWD first, then relative to the repo root."""
    path = pathlib.Path(p)
    if path.is_file():
        return path
    alt = pathlib.Path(__file__).resolve().parent.parent / p
    if alt.is_file():
        return alt
    return path


def _read_json_dict(p: str) -> dict[str, Any] | None:
    path = _resolve_path(p)
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    return obj if isinstance(obj, dict) else None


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
        timeout=1800.0,
    )
    return r["choices"][0]["prompt_logprobs"]


def compare_against_oracle(server_nll: list[float], server_top1_ids: list[int],
                           oracle: dict[str, Any], tol_ppl: float, tol_dlp: float,
                           tol_argmax_pct: float) -> dict[str, Any]:
    ref_nll = [float(x) for x in oracle["nll"][: len(server_nll)]]
    ref_argmax = [int(x) for x in oracle.get("argmax_ids", [])[: len(server_nll)]]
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


def run_ppl_suite(base_url: str, model: str, ids: list[int], oracle: dict[str, Any] | None,
                  tol_ppl: float, tol_ppl_dlp: float, tol_argmax_pct: float) -> dict[str, Any]:
    t0 = time.perf_counter()
    pl = score_prompt_logprobs(base_url, model, ids, level=1)
    dt = time.perf_counter() - t0

    server_nll: list[float] = []
    server_lps: list[float] = []
    server_top1_ids: list[int] = []
    server_top1_lps: list[float] = []
    server_ranks: list[int] = []
    missing = 0
    for i in range(1, len(ids)):
        entry = pl[i] if i < len(pl) else None
        tgt = str(ids[i])
        if not entry or tgt not in entry:
            missing += 1
            continue
        tgt_info = entry[tgt]
        lp = float(tgt_info["logprob"])
        server_lps.append(lp)
        server_nll.append(-lp)
        server_ranks.append(int(tgt_info.get("rank", 0)))
        top1_tok, top1_info = min(
            entry.items(),
            key=lambda kv: (int(kv[1].get("rank", 1 << 30)), int(kv[0])),
        )
        server_top1_ids.append(int(top1_tok))
        server_top1_lps.append(float(top1_info["logprob"]))

    server_ppl = math.exp(sum(server_nll) / max(1, len(server_nll))) if server_nll else float("nan")
    base_passed = (
        missing == 0
        and math.isfinite(server_ppl)
        and len(server_nll) == len(ids) - 1
    )
    res: dict[str, Any] = {
        "passed": base_passed,
        "seconds": round(dt, 2),
        "tokens": len(server_nll),
        "missing": missing,
        "server_ppl": round(server_ppl, 6) if math.isfinite(server_ppl) else None,
        "per_pos_logprob": [round(x, 6) for x in server_lps],
        "per_pos_top1_id": server_top1_ids,
        "per_pos_rank": server_ranks,
        "per_pos_top1_logprob": [round(x, 6) for x in server_top1_lps],
        "nll": server_nll,
        "top1_logprobs": server_top1_lps,
    }

    if oracle is not None:
        cmp_res = compare_against_oracle(server_nll, server_top1_ids, oracle, tol_ppl, tol_ppl_dlp, tol_argmax_pct)
        cmp_res["missing"] = missing
        cmp_res["passed"] = bool(cmp_res["passed"] and missing == 0)
        res["vs_oracle"] = cmp_res
        res["passed"] = bool(base_passed and cmp_res["passed"])

    return res


def tokenize_chat(base_url: str, model: str, text: str) -> list[int]:
    r = post_ok(
        base_url,
        "/tokenize",
        {
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "add_generation_prompt": True,
        },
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
        timeout=900.0,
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


def load_long_ids(ids_file: str, oracle_path: str | None, fallback_ids: list[int], long_prefix: int) -> list[int]:
    """Load `long_ids` from --ids-file, else repeat `ids` from --oracle/--ids-file, then slice [:long_prefix]."""
    long_ids: list[int] = []
    ids_obj = _read_json_dict(ids_file) if ids_file else None
    if ids_obj and ids_obj.get("long_ids"):
        long_ids = [int(x) for x in ids_obj["long_ids"]]
    if not long_ids and oracle_path:
        oracle_obj = _read_json_dict(oracle_path)
        if oracle_obj and oracle_obj.get("ids"):
            long_ids = [int(x) for x in oracle_obj["ids"]]
    if not long_ids and ids_obj and ids_obj.get("ids"):
        long_ids = [int(x) for x in ids_obj["ids"]]
    if not long_ids:
        long_ids = [int(x) for x in fallback_ids]
    if not long_ids:
        raise RuntimeError("no token ids available for long_tf suite")
    if len(long_ids) < long_prefix:
        reps = (long_prefix + len(long_ids) - 1) // len(long_ids)
        long_ids = long_ids * reps
    return long_ids[:long_prefix]


def _load_compare_source(path: str) -> tuple[list[float], list[int], float]:
    """Load (per_pos_logprob, per_pos_top1_id, ppl) from a report JSON or a baseline/oracle JSON."""
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise RuntimeError(f"{path}: expected a JSON object")
    ppl_sec = obj.get("ppl")
    if isinstance(ppl_sec, dict):
        lps = [float(x) for x in ppl_sec.get("per_pos_logprob", [])]
        if not lps and ppl_sec.get("nll"):
            lps = [-float(x) for x in ppl_sec["nll"]]
        top = [int(x) for x in ppl_sec.get("per_pos_top1_id", [])]
        if not top and ppl_sec.get("argmax_ids"):
            top = [int(x) for x in ppl_sec["argmax_ids"]]
        ppl_val = ppl_sec.get("server_ppl")
        if ppl_val is None and lps:
            ppl_val = math.exp(sum(-x for x in lps) / max(1, len(lps)))
        return lps, top, float(ppl_val) if ppl_val is not None else float("nan")
    # Canonical baseline / oracle format: {"tokens", "ppl", "ids", "nll", "argmax_ids", "top1_logprobs"}
    nll = [float(x) for x in obj.get("nll", [])]
    lps = [-x for x in nll]
    top = [int(x) for x in obj.get("argmax_ids", [])]
    ppl_val = obj.get("ppl")
    if ppl_val is None and nll:
        ppl_val = math.exp(sum(nll) / max(1, len(nll)))
    return lps, top, float(ppl_val) if ppl_val is not None else float("nan")


def compare_reports(path_a: str, path_b: str, strict: bool, tol_ppl: float, tol_ppl_dlp: float,
                    tol_argmax_pct: float, out_path: str = "") -> int:
    lps_a, top_a, ppl_a = _load_compare_source(path_a)
    lps_b, top_b, ppl_b = _load_compare_source(path_b)
    n = min(len(lps_a), len(lps_b))
    diffs = [abs(a - b) for a, b in zip(lps_a[:n], lps_b[:n])]
    mean_abs_dlp = sum(diffs) / max(1, n)
    max_abs_dlp = max(diffs) if diffs else 0.0
    agree = sum(1 for a, b in zip(top_a[:n], top_b[:n]) if int(a) == int(b))
    argmax_diff_count = n - agree
    argmax_agree_pct = 100.0 * agree / max(1, n)
    argmax_mismatch_pct = 100.0 * argmax_diff_count / max(1, n)
    delta_ppl = ppl_a - ppl_b
    passed = (
        n > 0
        and abs(delta_ppl) <= tol_ppl
        and mean_abs_dlp <= tol_ppl_dlp
        and argmax_mismatch_pct <= tol_argmax_pct
    )
    out = {
        "tokens": n,
        "group_a_ppl": round(ppl_a, 6),
        "group_b_ppl": round(ppl_b, 6),
        "delta_ppl": round(delta_ppl, 6),
        "mean_abs_dlp": round(mean_abs_dlp, 6),
        "max_abs_dlp": round(max_abs_dlp, 6),
        "argmax_agree_pct": round(argmax_agree_pct, 4),
        "argmax_diff_count": argmax_diff_count,
        "argmax_mismatch_pct": round(argmax_mismatch_pct, 4),
        "strict": bool(strict),
        "passed": bool(passed),
    }
    print(json.dumps(out, indent=2))
    if out_path:
        pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    if strict and not passed:
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="L2 Continuous-Fidelity Ruler for Mistral 5 Nano (g2m_server_mistral5)")
    ap.add_argument("--url", default="http://127.0.0.1:18082")
    ap.add_argument("--ids-file", default="tools/data/ppl_m5_1536_ids.json",
                    help="Token-id JSON ({\"ids\": [...], \"long_ids\": [...]})")
    ap.add_argument("--oracle", default=None, help="Optional CPU golden oracle JSON (ids/nll/argmax_ids)")
    ap.add_argument("--save-baseline", default=None, help="Save canonical oracle JSON from the server PPL suite")
    ap.add_argument("--ppl-limit", type=int, default=0, help="Cap PPL token count (0 = full)")
    ap.add_argument("--compare", nargs=2, metavar=("A_JSON", "B_JSON"))
    ap.add_argument("--strict-compare", action="store_true", help="Fail --compare when tolerances are exceeded")
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-decode-tf", action="store_true")
    ap.add_argument("--skip-long-tf", action="store_true")
    ap.add_argument("--concurrent", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--long-prefix", type=int, default=2100)
    ap.add_argument("--long-gen", type=int, default=128)
    ap.add_argument("--tol-ppl", type=float, default=0.002)
    ap.add_argument("--tol-ppl-dlp", type=float, default=0.04)
    ap.add_argument("--tol-argmax-pct", type=float, default=2.5)
    ap.add_argument("--tol-dlp", type=float, default=0.025)
    ap.add_argument("--tol-long-dlp", type=float, default=0.045)
    ap.add_argument("--tol-long-argmax-pct", type=float, default=7.0)
    ap.add_argument("--tol-max-gap", type=float, default=2.0)
    args = ap.parse_args()

    if args.compare:
        return compare_reports(
            args.compare[0], args.compare[1], args.strict_compare,
            args.tol_ppl, args.tol_ppl_dlp, args.tol_argmax_pct, args.out,
        )

    oracle_obj: dict[str, Any] | None = None
    if args.oracle:
        oracle_obj = _read_json_dict(args.oracle)
        if oracle_obj is None or not oracle_obj.get("ids"):
            print(f"[eval_mistral5_ppl_logprob] ERROR: oracle missing or has no 'ids': {args.oracle}", file=sys.stderr)
            return 2
        ids = [int(x) for x in oracle_obj["ids"]]
    else:
        ids_obj = _read_json_dict(args.ids_file)
        if ids_obj is None or not ids_obj.get("ids"):
            print(f"[eval_mistral5_ppl_logprob] ERROR: ids file missing or has no 'ids': {args.ids_file}", file=sys.stderr)
            return 2
        ids = [int(x) for x in ids_obj["ids"]]

    if args.ppl_limit > 0:
        ids = ids[: args.ppl_limit]
    if len(ids) < 2:
        print(f"[eval_mistral5_ppl_logprob] ERROR: need >= 2 token ids, got {len(ids)}", file=sys.stderr)
        return 2

    model = get_model_name(args.url)
    print(f"[eval_mistral5_ppl_logprob] target={args.url} model={model}", flush=True)

    ppl_res = run_ppl_suite(
        args.url, model, ids, oracle_obj,
        args.tol_ppl, args.tol_ppl_dlp, args.tol_argmax_pct,
    )
    print(
        f"  [PPL] tokens={ppl_res['tokens']} server_ppl={ppl_res['server_ppl']} "
        f"missing={ppl_res['missing']} ({ppl_res['seconds']}s) -> {'PASS' if ppl_res['passed'] else 'FAIL'}",
        flush=True,
    )
    if "vs_oracle" in ppl_res:
        oc = ppl_res["vs_oracle"]
        print(
            f"  [PPL vs ORACLE] server={oc['server_ppl']:.6f} oracle={oc['oracle_ppl']:.6f} "
            f"(delta={oc['delta_ppl']:+.6f}, mean|dlp|={oc['mean_abs_dlp']:.6f}, "
            f"argmax_off={oc['argmax_mismatch_count']}/{oc['tokens']} [{oc['argmax_mismatch_pct']}%]) "
            f"-> {'PASS' if oc['passed'] else 'FAIL'}",
            flush=True,
        )

    if args.save_baseline:
        if ppl_res["missing"] == 0 and ppl_res["tokens"] == len(ids) - 1:
            nll = [float(x) for x in ppl_res["nll"]]
            baseline = {
                "tokens": len(nll),
                "ppl": math.exp(sum(nll) / max(1, len(nll))),
                "ids": ids,
                "nll": nll,
                "argmax_ids": [int(x) for x in ppl_res["per_pos_top1_id"]],
                "top1_logprobs": [float(x) for x in ppl_res["top1_logprobs"]],
            }
            bp = pathlib.Path(args.save_baseline)
            bp.parent.mkdir(parents=True, exist_ok=True)
            with open(bp, "w", encoding="utf-8") as f:
                json.dump(baseline, f, indent=2)
            print(
                f"  [BASELINE] saved canonical oracle -> {args.save_baseline} "
                f"(tokens={len(nll)}, ppl={baseline['ppl']:.6f})",
                flush=True,
            )
        else:
            print(
                f"  [BASELINE] NOT saved (missing={ppl_res['missing']}, tokens={ppl_res['tokens']}, "
                f"expected={len(ids) - 1})",
                flush=True,
            )

    if args.skip_decode_tf:
        decode_tf_res: dict[str, Any] = {"skipped": True, "passed": True}
        print("  [DECODE-TF] skipped (--skip-decode-tf)", flush=True)
    else:
        prompt_ids_list = [tokenize_chat(args.url, model, p) for p in DECODE_TF_PROMPTS]
        decode_tf_res = eval_decode_vs_prefill(
            args.url, model, prompt_ids_list, args.max_tokens, args.concurrent,
            args.tol_dlp, args.tol_argmax_pct, args.tol_max_gap,
        )
        print(
            f"  [DECODE-TF] tokens={decode_tf_res['tokens']} mean|dlp|={decode_tf_res['mean_abs_dlp']:.6f} "
            f"off_argmax={decode_tf_res['off_argmax_count']}/{decode_tf_res['tokens']} "
            f"({decode_tf_res['off_argmax_pct']}%) max_gap={decode_tf_res['max_gap']:.4f} "
            f"-> {'PASS' if decode_tf_res['passed'] else 'FAIL'}",
            flush=True,
        )

    if args.skip_long_tf:
        long_tf_res: dict[str, Any] = {"skipped": True, "passed": True}
        print("  [LONG-TF] skipped (--skip-long-tf)", flush=True)
    else:
        long_ids = load_long_ids(args.ids_file, args.oracle, ids, args.long_prefix)
        long_tf_res = eval_decode_vs_prefill(
            args.url, model, [long_ids], args.long_gen, 1,
            args.tol_long_dlp, args.tol_long_argmax_pct, args.tol_max_gap,
        )
        print(
            f"  [LONG-TF pos={args.long_prefix}..{args.long_prefix + args.long_gen}] "
            f"tokens={long_tf_res['tokens']} mean|dlp|={long_tf_res['mean_abs_dlp']:.6f} "
            f"off_argmax={long_tf_res['off_argmax_count']}/{long_tf_res['tokens']} "
            f"({long_tf_res['off_argmax_pct']}%) max_gap={long_tf_res['max_gap']:.4f} "
            f"-> {'PASS' if long_tf_res['passed'] else 'FAIL'}",
            flush=True,
        )

    overall = bool(ppl_res["passed"] and decode_tf_res["passed"] and long_tf_res["passed"])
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
    print(f"[eval_mistral5_ppl_logprob] OVERALL: {'PASS' if overall else 'FAIL'}", flush=True)
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
