#!/usr/bin/env python3
"""Offline Static EP4 Co-Activation Expert Placement Optimizer (P8-1).

Inspired by gaudi-cookbook (ports/glm-5-mxfp4/glm5_hpu/moe_layout.py):
DSpark K=6 speculative verify batches frequently share ~25-35% routed experts across ranks,
creating balls-in-bins straggler skew at the EP4 barrier. Reordering the 384 routed experts
across 4 EP ranks offline (via a per-layer permutation LUT in route_gate) cuts worst-rank tail
expert count without touching model math or weights inside each expert.

Output JSON schema matches gaudi-cookbook moe_layout.py:
  {
    "n_experts": 384,
    "n_ranks": 4,
    "layers": {
      "0": [slot_0_expert_id, ..., slot_383_expert_id],
      ...
    }
  }
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import sys


def load_traces(path: Path, n_layers: int, n_experts: int) -> dict[int, list[list[int]]]:
    """Load routing batches per layer from JSONL (`{"layer": int, "experts": [int, ...]}`) or JSON."""
    by_layer: dict[int, list[list[int]]] = {l: [] for l in range(n_layers)}
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return by_layer
    if text.startswith("["):
        rows = json.loads(text)
    else:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    for row in rows:
        l = int(row["layer"])
        if 0 <= l < n_layers:
            exps = [int(e) for e in row["experts"] if 0 <= int(e) < n_experts]
            if exps:
                by_layer[l].append(exps)
    return by_layer


def synthesize_dspark_traces(n_layers: int = 40, n_experts: int = 384, n_batches: int = 128,
                             batch_routes: int = 96, seed: int = 2026) -> dict[int, list[list[int]]]:
    """Generate synthetic DSpark verify traces with realistic hot clusters & verify/draft co-activation."""
    rng = random.Random(seed)
    by_layer: dict[int, list[list[int]]] = {}
    for l in range(n_layers):
        hot = rng.sample(range(n_experts), 48)
        pairs = [(hot[2 * i], hot[2 * i + 1]) for i in range(16)]
        batches: list[list[int]] = []
        for _ in range(n_batches):
            row: set[int] = set()
            while len(row) < batch_routes // 2:
                if rng.random() < 0.65:
                    a, b = rng.choice(pairs)
                    row.add(a)
                    row.add(b)
                else:
                    row.add(rng.randrange(n_experts))
            batches.append(sorted(row))
        by_layer[l] = batches
    return by_layer


def eval_max_rank_load(batches: list[list[int]], rank_of: list[int], n_ranks: int) -> tuple[float, float]:
    """Return (mean worst-rank active experts, mean rank-mean active experts) across trace batches."""
    if not batches:
        return 0.0, 0.0
    max_sum = 0.0
    mean_sum = 0.0
    for b in batches:
        cnt = [0] * n_ranks
        for e in b:
            cnt[rank_of[e]] += 1
        max_sum += max(cnt)
        mean_sum += sum(cnt) / n_ranks
    n = float(len(batches))
    return max_sum / n, mean_sum / n


def optimize_layer_placement(batches: list[list[int]], n_experts: int = 384, n_ranks: int = 4,
                             max_swaps: int = 12000) -> list[int]:
    """Build balanced equal-size partition [n_ranks x (n_experts//n_ranks)] minimizing worst-rank tail."""
    per_rank = n_experts // n_ranks
    if n_experts % n_ranks != 0:
        raise ValueError(f"n_experts ({n_experts}) must be divisible by n_ranks ({n_ranks})")
    if not batches:
        return list(range(n_experts))

    freq: Counter[int] = Counter()
    co: dict[tuple[int, int], int] = Counter()
    for b in batches:
        ub = sorted(set(b))
        for e in ub:
            freq[e] += 1
        for i, a in enumerate(ub):
            for c in ub[i + 1 :]:
                co[(a, c)] += 1

    # 1. Greedy assignment of experts ordered by frequency (spreading co-activated pairs across ranks)
    order = sorted(range(n_experts), key=lambda e: (-freq[e], e))
    rank_bins: list[list[int]] = [[] for _ in range(n_ranks)]
    rank_freq_sum = [0] * n_ranks
    rank_of = [-1] * n_experts

    for e in order:
        best_r = -1
        best_score = None
        for r in range(n_ranks):
            if len(rank_bins[r]) >= per_rank:
                continue
            coll = 0
            for other in rank_bins[r]:
                a, b = (e, other) if e < other else (other, e)
                coll += co.get((a, b), 0)
            score = (coll, rank_freq_sum[r], len(rank_bins[r]), r)
            if best_score is None or score < best_score:
                best_score = score
                best_r = r
        rank_bins[best_r].append(e)
        rank_freq_sum[best_r] += freq[e]
        rank_of[e] = best_r

    # 2. Local 2-opt refinement directly minimizing worst-rank max load (+ L2 variance tie-breaker)
    batch_counts: list[list[int]] = []
    for b in batches:
        cnt = [0] * n_ranks
        for e in b:
            cnt[rank_of[e]] += 1
        batch_counts.append(cnt)

    exp_batches: list[set[int]] = [set() for _ in range(n_experts)]
    for bi, b in enumerate(batches):
        for e in set(b):
            exp_batches[e].add(bi)

    rng = random.Random(1337)
    active_e = [e for e in range(n_experts) if exp_batches[e]]
    if len(active_e) >= 2:
        for _ in range(max_swaps):
            e1 = rng.choice(active_e)
            e2 = rng.randrange(n_experts)
            r1, r2 = rank_of[e1], rank_of[e2]
            if r1 == r2:
                continue
            s1, s2 = exp_batches[e1], exp_batches[e2]
            b1_only = s1 - s2
            b2_only = s2 - s1
            if not b1_only and not b2_only:
                continue
            d_max = 0
            d_sq = 0
            for bi in b1_only:
                cnt = batch_counts[bi]
                old_m = max(cnt)
                c1, c2 = cnt[r1], cnt[r2]
                new_m = max(c1 - 1, c2 + 1)
                for rr in range(n_ranks):
                    if rr != r1 and rr != r2 and cnt[rr] > new_m:
                        new_m = cnt[rr]
                d_max += new_m - old_m
                d_sq += 2 * (c2 - c1 + 1)
            for bi in b2_only:
                cnt = batch_counts[bi]
                old_m = max(cnt)
                c1, c2 = cnt[r1], cnt[r2]
                new_m = max(c1 + 1, c2 - 1)
                for rr in range(n_ranks):
                    if rr != r1 and rr != r2 and cnt[rr] > new_m:
                        new_m = cnt[rr]
                d_max += new_m - old_m
                d_sq += 2 * (c1 - c2 + 1)
            if (d_max < 0) or (d_max == 0 and d_sq < 0):
                for bi in b1_only:
                    batch_counts[bi][r1] -= 1
                    batch_counts[bi][r2] += 1
                for bi in b2_only:
                    batch_counts[bi][r1] += 1
                    batch_counts[bi][r2] -= 1
                rank_of[e1], rank_of[e2] = r2, r1

    slots = [[] for _ in range(n_ranks)]
    for e in range(n_experts):
        slots[rank_of[e]].append(e)
    for r in range(n_ranks):
        slots[r].sort()
        assert len(slots[r]) == per_rank
    perm = [e for r in range(n_ranks) for e in slots[r]]
    assert sorted(perm) == list(range(n_experts))
    return perm


def perm_to_rank_of(perm: list[int], n_ranks: int) -> list[int]:
    per_rank = len(perm) // n_ranks
    rank_of = [-1] * len(perm)
    for idx, exp in enumerate(perm):
        rank_of[exp] = idx // per_rank
    return rank_of


def build_placement_doc(traces: dict[int, list[list[int]]], n_layers: int = 40,
                        n_experts: int = 384, n_ranks: int = 4) -> tuple[dict, float, float]:
    layers_out: dict[str, list[int]] = {}
    base_max_total = 0.0
    opt_max_total = 0.0
    measured_layers = 0
    identity_rank = [e // (n_experts // n_ranks) for e in range(n_experts)]

    for l in range(n_layers):
        b = traces.get(l, [])
        perm = optimize_layer_placement(b, n_experts=n_experts, n_ranks=n_ranks)
        layers_out[str(l)] = perm
        if b:
            bm, _ = eval_max_rank_load(b, identity_rank, n_ranks)
            om, _ = eval_max_rank_load(b, perm_to_rank_of(perm, n_ranks), n_ranks)
            base_max_total += bm
            opt_max_total += om
            measured_layers += 1

    doc = {"n_experts": n_experts, "n_ranks": n_ranks, "layers": layers_out}
    if measured_layers > 0:
        return doc, base_max_total / measured_layers, opt_max_total / measured_layers
    return doc, 0.0, 0.0


def run_self_test() -> int:
    traces = synthesize_dspark_traces(n_layers=40, n_experts=384, n_batches=96, batch_routes=96)
    doc, base_max, opt_max = build_placement_doc(traces, n_layers=40, n_experts=384, n_ranks=4)
    assert doc["n_experts"] == 384 and doc["n_ranks"] == 4
    assert len(doc["layers"]) == 40
    for k, perm in doc["layers"].items():
        assert len(perm) == 384 and sorted(perm) == list(range(384)), f"invalid perm at layer {k}"
    assert opt_max < base_max, f"expected straggler load reduction, got opt={opt_max:.3f} >= base={base_max:.3f}"
    red_pct = 100.0 * (base_max - opt_max) / base_max
    print(f"[PASS] EP4 placement self-test: 40 layers x 384 experts valid permutations; worst-rank load {base_max:.2f} -> {opt_max:.2f} (-{red_pct:.2f}%)")
    print("SELF-TEST PASSED")
    return 0


def build_eplb_layer_pow2(steps_cnts: list[list[int]], n_experts: int = 384, n_ranks: int = 4,
                          redundant_per_rank: int = 4) -> tuple[list[int], list[int]]:
    """DeepInfer EPLB replicate (pow2: 1/2/4 replicas on distinct ranks) + batch-greedy minimizing sum_step max_rank."""
    n_phy = n_experts + n_ranks * redundant_per_rank
    cap = n_phy // n_ranks
    if not steps_cnts:
        # Uniform deterministic fallback with pow2 replicas for layers without traces
        reps = [1] * n_experts
        rem = n_ranks * redundant_per_rank
        for e in range(n_experts):
            if rem <= 0:
                break
            reps[e] = 2
            rem -= 1
        rank_slots: list[list[int]] = [[] for _ in range(n_ranks)]
        r_cursor = 0
        for e in range(n_experts):
            placed = 0
            for tries in range(n_ranks):
                r = (r_cursor + tries) % n_ranks
                if len(rank_slots[r]) < cap and e not in rank_slots[r]:
                    rank_slots[r].append(e)
                    placed += 1
                    if placed == reps[e]:
                        break
            assert placed == reps[e]
            r_cursor = (r_cursor + 1) % n_ranks
        for r in range(n_ranks):
            rank_slots[r].sort()
            assert len(rank_slots[r]) == cap
        return [e for r in range(n_ranks) for e in rank_slots[r]], reps

    totals = [sum(s[e] for s in steps_cnts) for e in range(n_experts)]
    reps = [1] * n_experts
    rem = n_ranks * redundant_per_rank
    while rem > 0:
        best_e, best_gain, best_cost = -1, -1.0, 1
        for e in range(n_experts):
            cur = reps[e]
            if cur == 1 and rem >= 1:
                cost, new_r = 1, 2
            elif cur == 2 and rem >= 2 and n_ranks >= 4:
                cost, new_r = 2, 4
            else:
                continue
            gain = (totals[e] / cur - totals[e] / new_r) / cost
            if gain > best_gain:
                best_gain, best_e, best_cost = gain, e, cost
        if best_e < 0:
            break
        reps[best_e] *= 2
        rem -= best_cost

    phy_items = [(totals[e] / reps[e], e, k) for e in range(n_experts) for k in range(reps[e])]
    phy_items.sort(key=lambda x: (-x[0], x[1], x[2]))

    n_steps = len(steps_cnts)
    rank_loads = [[0.0] * n_steps for _ in range(n_ranks)]
    rank_slots = [[] for _ in range(n_ranks)]
    exp_ranks: list[set[int]] = [set() for _ in range(n_experts)]

    for _, e, _ in phy_items:
        vec = [s[e] / reps[e] for s in steps_cnts]
        best_r, best_obj = -1, None
        for r in range(n_ranks):
            if len(rank_slots[r]) >= cap or r in exp_ranks[e]:
                continue
            obj_max = 0.0
            for st in range(n_steps):
                cand = rank_loads[r][st] + vec[st]
                m = cand
                for rr in range(n_ranks):
                    if rr != r and rank_loads[rr][st] > m:
                        m = rank_loads[rr][st]
                obj_max += m
            key = (obj_max, sum(rank_loads[r]), len(rank_slots[r]), r)
            if best_obj is None or key < best_obj:
                best_obj, best_r = key, r
        assert best_r >= 0, f"failed to place expert {e}"
        rank_slots[best_r].append(e)
        exp_ranks[e].add(best_r)
        for st in range(n_steps):
            rank_loads[best_r][st] += vec[st]

    for r in range(n_ranks):
        rank_slots[r].sort()
        assert len(rank_slots[r]) == cap
    return [e for r in range(n_ranks) for e in rank_slots[r]], reps


def load_pf_route_csvs(paths: list[Path], old_lut: Path | None, n_experts: int = 384,
                       n_ranks: int = 4, min_rank_tokens: int = 2500) -> dict[int, list[list[int]]]:
    """Load 4 per-rank prefill route count CSVs and un-permute local expert IDs back to true orig_e [0..383]."""
    assert len(paths) == n_ranks, f"expected {n_ranks} route CSVs, got {len(paths)}"
    per_rank = n_experts // n_ranks
    old_perm: dict[int, list[int]] | None = None
    if old_lut is not None:
        od = json.loads(old_lut.read_text(encoding="utf-8"))
        old_perm = {int(k): v for k, v in od["layers"].items()}

    rank_rows: list[list[tuple[int, list[int]]]] = [[] for _ in range(n_ranks)]
    for r, p in enumerate(paths):
        with p.open("r", encoding="utf-8") as f:
            for row in csv.reader(f):
                if len(row) < 4 + per_rank:
                    continue
                l, tot_r = int(row[1]), int(row[2])
                if tot_r < min_rank_tokens:
                    continue
                cnts = [int(x) for x in row[4 : 4 + per_rank]]
                rank_rows[r].append((l, cnts))

    n_rows = min(len(rr) for rr in rank_rows)
    by_layer: dict[int, list[list[int]]] = defaultdict(list)
    for idx in range(n_rows):
        l = rank_rows[0][idx][0]
        if not all(rank_rows[r][idx][0] == l for r in range(n_ranks)):
            continue
        arr = [0] * n_experts
        for r in range(n_ranks):
            cnts = rank_rows[r][idx][1]
            for le, c in enumerate(cnts):
                orig_e = old_perm[l][r * per_rank + le] if old_perm is not None else (r * per_rank + le)
                arr[orig_e] = c
        by_layer[l].append(arr)
    return by_layer


def build_eplb_doc(pf_traces: dict[int, list[list[int]]], n_layers: int = 40, n_experts: int = 384,
                   n_ranks: int = 4, redundant_per_rank: int = 4,
                   fallback_lut: Path | None = None) -> dict:
    """Build DeepInfer EPLB (+R redundant pow2 replicas) placement JSON for all 40 layers."""
    e_loc = n_experts // n_ranks + redundant_per_rank
    fallback_perm: dict[int, list[int]] | None = None
    if fallback_lut is not None and fallback_lut.exists():
        fd = json.loads(fallback_lut.read_text(encoding="utf-8"))
        fallback_perm = {int(k): v for k, v in fd["layers"].items()}

    layers_out: dict[str, list[int]] = {}
    for l in range(n_layers):
        steps = pf_traces.get(l, [])
        if steps:
            phy_map, _ = build_eplb_layer_pow2(steps, n_experts=n_experts, n_ranks=n_ranks,
                                               redundant_per_rank=redundant_per_rank)
        elif fallback_perm is not None and l in fallback_perm and len(fallback_perm[l]) == n_experts:
            # Preserve existing 96-expert balanced partition + add R deterministic distinct-rank 2x replicas
            per_r = n_experts // n_ranks
            orig_slots = [list(fallback_perm[l][r * per_r : (r + 1) * per_r]) for r in range(n_ranks)]
            slots = [list(s) for s in orig_slots]
            for r in range(n_ranks):
                src_r = (r + 1) % n_ranks
                for k in range(redundant_per_rank):
                    slots[r].append(orig_slots[src_r][k])
                slots[r].sort()
                assert len(slots[r]) == e_loc and len(set(slots[r])) == e_loc
            phy_map = [e for r in range(n_ranks) for e in slots[r]]
        else:
            phy_map, _ = build_eplb_layer_pow2([], n_experts=n_experts, n_ranks=n_ranks,
                                               redundant_per_rank=redundant_per_rank)
        # Validate pow2 replica invariant & distinct-rank invariant
        cnt = Counter(phy_map)
        assert set(cnt.keys()) == set(range(n_experts)), f"missing expert at L{l}"
        for e, c in cnt.items():
            assert c in (1, 2, 4), f"non-pow2 replica count {c} for expert {e} at L{l}"
        for r in range(n_ranks):
            rs = phy_map[r * e_loc : (r + 1) * e_loc]
            assert len(rs) == e_loc and len(set(rs)) == e_loc, f"duplicate expert on rank {r} at L{l}"
        layers_out[str(l)] = phy_map

    return {
        "n_experts": n_experts,
        "n_ranks": n_ranks,
        "redundant_per_rank": redundant_per_rank,
        "e_loc": e_loc,
        "eplb_mode": "pow2",
        "layers": layers_out,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build static EP4 expert placement / DeepInfer EPLB LUT JSON.")
    ap.add_argument("--traces", type=Path, help="Input JSON/JSONL file with {layer, experts} records.")
    ap.add_argument("--pf-routes", type=Path, nargs="+", help="4 per-rank prefill route count CSVs (r0..r3).")
    ap.add_argument("--old-lut", type=Path, help="Existing 96-expert LUT active when --pf-routes was captured.")
    ap.add_argument("--redundant", type=int, default=0, help="Redundant experts per rank for DeepInfer EPLB (e.g. 4).")
    ap.add_argument("--output", type=Path, help="Output placement JSON path.")
    ap.add_argument("--n-layers", type=int, default=40)
    ap.add_argument("--n-experts", type=int, default=384)
    ap.add_argument("--n-ranks", type=int, default=4)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if args.pf_routes:
        if not args.output:
            ap.error("--output is required with --pf-routes")
        pf_traces = load_pf_route_csvs(args.pf_routes, args.old_lut, args.n_experts, args.n_ranks)
        doc = build_eplb_doc(pf_traces, n_layers=args.n_layers, n_experts=args.n_experts,
                             n_ranks=args.n_ranks, redundant_per_rank=args.redundant,
                             fallback_lut=args.old_lut)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
        print(f"Wrote EPLB+{args.redundant} (e_loc={doc['e_loc']}) LUT to {args.output} ({len(pf_traces)} traced layers)")
        return 0
    if not args.traces or not args.output:
        ap.error("--traces (or --pf-routes) and --output are required unless --self-test is set")

    traces = load_traces(args.traces, args.n_layers, args.n_experts)
    doc, base_max, opt_max = build_placement_doc(
        traces, n_layers=args.n_layers, n_experts=args.n_experts, n_ranks=args.n_ranks
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"Wrote {args.output} (avg worst-rank load: {base_max:.2f} -> {opt_max:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
