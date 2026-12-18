#!/usr/bin/env python3
"""Standalone diagnostics for DFly2-B6 accept-rate root-cause & G2M_MTP_CONF_TEMP calibration.

Pure Python 3 stdlib (zero PyTorch/numpy dependency) designed for 4-card DP4xEP4
or 8-card Gaudi2 deployments as well as
offline inspection of G2M_DFLY2_DUMP=1 binary dumps.

Subcommands:
  inspect-dump    Inspect /dev/shm/g2m/dfly2_diag dumps (+ optional --ref-dir diffing).
  ablate-dfly2    Run or dry-run the DFly2-B6 A/B ablation matrix (engine and/or HTTP C1).
  sweep-conf-temp Run or dry-run eval_c64_serving.py sweep over G2M_MTP_CONF_TEMP values.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import signal
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Constants matching src/dsv41_dfly2.cpp & DeepInfer DFlash/ConfidenceHead
# ---------------------------------------------------------------------------

KDIM = 5120
KHEAD_DIM = 512
KNUM_HEADS = 64
KIDX_TOPK = 512
KDFLY_BLOCK = 6
KDFLY_PRED = 5
KVOCAB = 129280
KPAIRED_LAYERS = (28, 32, 36)
KFP8_ADD3_SCALE = 8.0
KFP8_SAT_ABS = 224.0
KE2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

DEFAULT_REPO_DIR = "."
DEFAULT_BUILD_DIR = "./build"
DEFAULT_WEIGHTS = "/dev/shm/g2m/dsv41_ep8"
DEFAULT_DFLY2_DIR = "/dev/shm/g2m/dfly2_ep8"
DEFAULT_MME_DESC = "./mme_descs"
DEFAULT_ORACLE = "/dev/shm/g2m/oracle_bf16_raw"
DEFAULT_LOCK_FILE = "/tmp/g2m_gaudi4_b.lock"


# ---------------------------------------------------------------------------
# Pure-Python Binary Decoders (BF16, F32, I32, FP8_143, MXFP4)
# ---------------------------------------------------------------------------


def decode_bf16(data: bytes) -> List[float]:
    n = len(data) // 2
    if n == 0:
        return []
    u16s = struct.unpack(f"<{n}H", data[: n * 2])
    # Pack top 16 bits into IEEE754 float32 via uint32 reinterpret.
    packed = struct.pack(f"<{n}I", *(u << 16 for u in u16s))
    return list(struct.unpack(f"<{n}f", packed))


def decode_f32(data: bytes) -> List[float]:
    n = len(data) // 4
    return list(struct.unpack(f"<{n}f", data[: n * 4])) if n else []


def decode_i32(data: bytes) -> List[int]:
    n = len(data) // 4
    return list(struct.unpack(f"<{n}i", data[: n * 4])) if n else []


def _build_fp8_e4m3_lut() -> Tuple[float, ...]:
    """Gaudi2 fp8_143 (E4M3 with IEEE-style Inf/NaN at e==15, bias=7) LUT matching include/g2m/numeric.hpp."""
    lut: List[float] = []
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 15:
            lut.append(float("nan") if mant else sign * float("inf"))
        elif exp == 0:
            lut.append(sign * (2.0**-6) * (mant / 8.0))
        else:
            lut.append(sign * (2.0 ** (exp - 7)) * (1.0 + mant / 8.0))
    return tuple(lut)


FP8_E4M3_LUT = _build_fp8_e4m3_lut()


def decode_fp8_143(data: bytes, scale: float = 1.0) -> List[float]:
    if scale == 1.0:
        return [FP8_E4M3_LUT[b] for b in data]
    inv = 1.0 / scale
    return [FP8_E4M3_LUT[b] * inv for b in data]


def decode_mxfp4_kv(f4_bytes: bytes, sc_bytes: bytes, head_dim: int = KHEAD_DIM) -> Tuple[List[float], Dict[str, Any]]:
    """Decode MXFP4 E2M1 + E8M0 scale rows matching dsv41_dfly_pack_kv_f4_gaudi2.c."""
    row_bytes = head_dim // 2
    sc_per_row = head_dim // 16
    n_rows = min(len(f4_bytes) // row_bytes, len(sc_bytes) // sc_per_row)
    vals: List[float] = []
    zero_scales = 0
    nan_scales = 0
    min_exp = 255
    max_exp = 0
    for r in range(n_rows):
        fb_base = r * row_bytes
        sb_base = r * sc_per_row
        for g in range(sc_per_row):
            e8 = sc_bytes[sb_base + g]
            if e8 == 0:
                zero_scales += 1
            if e8 == 255:
                nan_scales += 1
            if e8 < min_exp:
                min_exp = e8
            if e8 > max_exp:
                max_exp = e8
            scale = math.ldexp(1.0, e8 - 127) if e8 != 255 else float("nan")
            for k in range(8):
                byte = f4_bytes[fb_base + g * 8 + k]
                lo = byte & 0x0F
                hi = (byte >> 4) & 0x0F
                v0 = (-1.0 if (lo & 0x08) else 1.0) * KE2M1_TABLE[lo & 0x07] * scale
                v1 = (-1.0 if (hi & 0x08) else 1.0) * KE2M1_TABLE[hi & 0x07] * scale
                vals.append(v0)
                vals.append(v1)
    extra = {
        "rows": n_rows,
        "zero_scale_blocks": zero_scales,
        "nan_scale_blocks": nan_scales,
        "min_e8m0": min_exp if n_rows else None,
        "max_e8m0": max_exp if n_rows else None,
    }
    return vals, extra


def compute_float_stats(vals: Sequence[float], clip_thresh: Optional[float] = None) -> Dict[str, Any]:
    n = len(vals)
    if n == 0:
        return {"count": 0, "nan": 0, "inf": 0, "rms": 0.0, "max_abs": 0.0}
    nans = 0
    infs = 0
    sum_sq = 0.0
    sum_v = 0.0
    max_abs = 0.0
    above_clip = 0
    finite_n = 0
    for v in vals:
        if math.isnan(v):
            nans += 1
            continue
        if math.isinf(v):
            infs += 1
            continue
        finite_n += 1
        av = abs(v)
        sum_v += v
        sum_sq += v * v
        if av > max_abs:
            max_abs = av
        if clip_thresh is not None and av > clip_thresh:
            above_clip += 1
    out: Dict[str, Any] = {
        "count": n,
        "nan": nans,
        "inf": infs,
        "mean": (sum_v / finite_n) if finite_n else 0.0,
        "rms": math.sqrt(sum_sq / finite_n) if finite_n else 0.0,
        "max_abs": max_abs,
    }
    if clip_thresh is not None:
        out[f"gt_{clip_thresh:g}_cnt"] = above_clip
        out[f"gt_{clip_thresh:g}_pct"] = round(100.0 * above_clip / max(1, finite_n), 4)
    return out


def compare_vectors(cur: Sequence[float], ref: Sequence[float]) -> Dict[str, Any]:
    n = min(len(cur), len(ref))
    if n == 0:
        return {"compared": 0}
    dot = 0.0
    nc = 0.0
    nr = 0.0
    abs_sum = 0.0
    sq_sum = 0.0
    max_diff = 0.0
    valid = 0
    for i in range(n):
        c = cur[i]
        r = ref[i]
        if not (math.isfinite(c) and math.isfinite(r)):
            continue
        valid += 1
        dot += c * r
        nc += c * c
        nr += r * r
        d = abs(c - r)
        abs_sum += d
        sq_sum += d * d
        if d > max_diff:
            max_diff = d
    denom = math.sqrt(nc) * math.sqrt(nr)
    cos_sim = (dot / denom) if denom > 0.0 else 0.0
    rel_l2 = math.sqrt(sq_sum) / max(1e-12, math.sqrt(nr))
    return {
        "compared": valid,
        "len_mismatch": len(cur) != len(ref),
        "cos_sim": round(cos_sim, 6),
        "rel_l2": round(rel_l2, 6),
        "mae": round(abs_sum / max(1, valid), 6),
        "rmse": round(math.sqrt(sq_sum / max(1, valid)), 6),
        "max_diff": round(max_diff, 6),
    }


def topk_indices_values(vals: Sequence[float], k: int = 5) -> List[Tuple[int, float]]:
    if not vals or k <= 0:
        return []
    indexed = sorted(((v, i) for i, v in enumerate(vals) if math.isfinite(v)), reverse=True)
    return [(i, v) for v, i in indexed[:k]]


def _load_tensor_file(path: Path) -> Tuple[str, List[float], Dict[str, Any]]:
    """Load a dumped tensor (.bf16, .f32, _f8.u8) into float list + metadata."""
    raw = path.read_bytes()
    name = path.name
    if name.endswith(".bf16"):
        return "bf16", decode_bf16(raw), {}
    if name.endswith(".f32"):
        return "f32", decode_f32(raw), {}
    if name.endswith("_f8.u8"):
        # src/dsv41_dfly2.cpp dfly_add3(mode=1, scale=8.0f) quantizes h_corr * 8.0 clamped to [-224, +224].
        vals = decode_fp8_143(raw, scale=KFP8_ADD3_SCALE)
        sat_cnt = sum(1 for b in raw if math.isfinite(FP8_E4M3_LUT[b]) and abs(FP8_E4M3_LUT[b]) >= KFP8_SAT_ABS)
        return "fp8_scaled8", vals, {"fp8_raw_sat_cnt": sat_cnt}
    return "unknown", [], {}


def _resolve_companion(base_dir: Path, filename: str) -> Optional[Path]:
    p = base_dir / filename
    if p.exists():
        return p
    if filename.endswith("_f8.u8"):
        alt = base_dir / filename.replace("_f8.u8", ".bf16")
        if alt.exists():
            return alt
    elif filename.endswith(".bf16") and filename.startswith("hc_s"):
        alt = base_dir / filename.replace(".bf16", "_f8.u8")
        if alt.exists():
            return alt
    return None


def cmd_inspect_dump(args: argparse.Namespace) -> int:
    dump_dir = Path(args.dir)
    if not dump_dir.exists():
        print(f"ERROR: dump directory does not exist: {dump_dir}", file=sys.stderr)
        return 2
    ref_dir = Path(args.ref_dir) if args.ref_dir else None
    if ref_dir is not None and not ref_dir.exists():
        print(f"ERROR: --ref-dir does not exist: {ref_dir}", file=sys.stderr)
        return 2

    meta_path = dump_dir / "meta.json"
    meta: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    ref_meta: Dict[str, Any] = {}
    if ref_dir and (ref_dir / "meta.json").exists():
        ref_meta = json.loads((ref_dir / "meta.json").read_text(encoding="utf-8"))

    print("=== DFly2 Dump Inspection ===")
    print(f"dir     : {dump_dir}")
    if meta:
        print("meta    :", json.dumps(meta, ensure_ascii=False))
    if ref_meta:
        print("ref_meta:", json.dumps(ref_meta, ensure_ascii=False))

    report: Dict[str, Any] = {
        "dir": str(dump_dir),
        "ref_dir": str(ref_dir) if ref_dir else None,
        "meta": meta,
        "ref_meta": ref_meta,
        "tensors": {},
        "indices": {},
        "logits": {},
        "alerts": [],
    }
    alerts: List[str] = report["alerts"]

    # 1. Float/BF16/FP8 tensors
    float_files = sorted(
        p for p in dump_dir.iterdir()
        if p.is_file() and (p.name.endswith(".bf16") or p.name.endswith(".f32") or p.name.endswith("_f8.u8"))
    )
    print("\n--- Activation & Gate Tensors ---")
    header = f"{'tensor':26s} {'fmt':11s} {'count':>9s} {'nan/inf':>8s} {'rms':>10s} {'max_abs':>10s}"
    if ref_dir:
        header += f" {'cos_sim':>10s} {'rel_l2':>10s} {'max_diff':>10s}"
    print(header)

    for p in float_files:
        if p.name.startswith("logits_s"):
            continue  # handled separately with top-k analysis
        fmt, vals, extra = _load_tensor_file(p)
        clip_t = 28.0 if p.name.startswith(("hc_s", "draft_h", "dm_s", "da_s")) else None
        st = compute_float_stats(vals, clip_thresh=clip_t)
        st["format"] = fmt
        st.update(extra)

        if p.name.startswith("bg_gate_s") and vals:
            sat_hi = sum(1 for v in vals if abs(v) > 0.99)
            st["sat_gt_0.99"] = sat_hi
            st["sat_pct"] = round(100.0 * sat_hi / len(vals), 2)
        if p.name.endswith("_top_w.f32") and vals:
            n_tok = KDFLY_BLOCK
            k_eff = max(1, len(vals) // n_tok)
            row_sums = [sum(vals[i * k_eff : (i + 1) * k_eff]) for i in range(n_tok)]
            st["row_sums"] = [round(x, 5) for x in row_sums]
        if extra.get("fp8_raw_sat_cnt", 0) > 0:
            alerts.append(f"{p.name}: {extra['fp8_raw_sat_cnt']} elements saturated FP8_143 at +/-224 (|h_corr|>=28.0)")
        if st.get("gt_28_cnt", 0) > 0:
            alerts.append(f"{p.name}: {st['gt_28_cnt']} elements exceed |x|>28.0 (would clip under FP8 scale=8.0)")
        if st["nan"] or st["inf"]:
            alerts.append(f"{p.name}: non-finite values detected (nan={st['nan']}, inf={st['inf']})")

        cmp_info: Dict[str, Any] = {}
        line = (
            f"{p.name:26s} {fmt:11s} {st['count']:9d} "
            f"{st['nan']}/{st['inf']:<6d} {st['rms']:10.5f} {st['max_abs']:10.5f}"
        )
        if ref_dir:
            rp = _resolve_companion(ref_dir, p.name)
            if rp is not None:
                rfmt, rvals, _ = _load_tensor_file(rp)
                cmp_info = compare_vectors(vals, rvals)
                cmp_info["ref_file"] = rp.name
                cmp_info["ref_format"] = rfmt
                line += f" {cmp_info.get('cos_sim', 0.0):10.6f} {cmp_info.get('rel_l2', 0.0):10.6f} {cmp_info.get('max_diff', 0.0):10.5f}"
            else:
                line += f" {'(missing)':>32s}"
        if extra.get("fp8_raw_sat_cnt", 0) > 0:
            line += f"  [fp8_sat={extra['fp8_raw_sat_cnt']}]"
        if "sat_gt_0.99" in st:
            line += f"  [|g|>0.99={st['sat_gt_0.99']}/{len(vals)}]"
        print(line)
        st["ref_cmp"] = cmp_info
        report["tensors"][p.name] = st

    # 2. Compact MXFP4 KV check if present
    f4_p = dump_dir / "cmp_kv_20_f4.u8"
    sc_p = dump_dir / "cmp_kv_20_sc.u8"
    if f4_p.exists() and sc_p.exists():
        kv_vals, kv_extra = decode_mxfp4_kv(f4_p.read_bytes(), sc_p.read_bytes())
        kv_st = compute_float_stats(kv_vals)
        kv_st.update(kv_extra)
        cmp_kv: Dict[str, Any] = {}
        if ref_dir:
            if (ref_dir / "cmp_kv_20.bf16").exists():
                r_kv = decode_bf16((ref_dir / "cmp_kv_20.bf16").read_bytes())
                cmp_kv = compare_vectors(kv_vals, r_kv)
                cmp_kv["ref_file"] = "cmp_kv_20.bf16"
            elif (ref_dir / "cmp_kv_20_f4.u8").exists() and (ref_dir / "cmp_kv_20_sc.u8").exists():
                r_kv, _ = decode_mxfp4_kv(
                    (ref_dir / "cmp_kv_20_f4.u8").read_bytes(),
                    (ref_dir / "cmp_kv_20_sc.u8").read_bytes(),
                )
                cmp_kv = compare_vectors(kv_vals, r_kv)
                cmp_kv["ref_file"] = "cmp_kv_20_f4.u8"
        kv_st["ref_cmp"] = cmp_kv
        report["tensors"]["cmp_kv_20_mxfp4"] = kv_st
        print(
            f"{'cmp_kv_20_mxfp4':26s} {'mxfp4':11s} {kv_st['count']:9d} "
            f"{kv_st['nan']}/{kv_st['inf']:<6d} {kv_st['rms']:10.5f} {kv_st['max_abs']:10.5f}"
            + (
                f" {cmp_kv.get('cos_sim', 0.0):10.6f} {cmp_kv.get('rel_l2', 0.0):10.6f} {cmp_kv.get('max_diff', 0.0):10.5f}"
                if cmp_kv
                else ""
            )
            + f"  [rows={kv_extra['rows']}, zero_sc={kv_extra['zero_scale_blocks']}]"
        )

    # 3. Integer index tensors (c_idxs & MoE expert ids)
    i32_files = sorted(p for p in dump_dir.iterdir() if p.is_file() and p.name.endswith(".i32"))
    cmp_rows = meta.get("cmp_rows")
    if i32_files:
        print("\n--- Integer Index Tensors ---")
        for p in i32_files:
            idxs = decode_i32(p.read_bytes())
            neg = sum(1 for x in idxs if x < 0)
            valid = [x for x in idxs if x >= 0]
            info: Dict[str, Any] = {
                "count": len(idxs),
                "neg_cnt": neg,
                "min": min(valid) if valid else None,
                "max": max(valid) if valid else None,
                "unique": len(set(valid)),
            }
            if p.name.startswith("c_idxs_l") and cmp_rows is not None:
                oob = sum(1 for x in valid if x >= int(cmp_rows))
                info["oob_ge_cmp_rows"] = oob
                if oob > 0:
                    alerts.append(f"{p.name}: {oob} sparse KV indices >= cmp_rows ({cmp_rows})")
            if ref_dir and (ref_dir / p.name).exists():
                r_idxs = decode_i32((ref_dir / p.name).read_bytes())
                exact = sum(1 for a, b in zip(idxs, r_idxs) if a == b)
                info["ref_exact_match"] = f"{exact}/{min(len(idxs), len(r_idxs))}"
            report["indices"][p.name] = info
            print(f"  {p.name:24s} -> {json.dumps(info)}")

    # 4. Logits top-k & argmax consistency vs meta.json cpp_draft
    logit_files = sorted(p for p in dump_dir.iterdir() if p.is_file() and p.name.startswith("logits_s") and p.name.endswith(".f32"))
    cpp_draft = meta.get("cpp_draft", [])
    if logit_files:
        print("\n--- Logits Top-K Check ---")
        for p in logit_files:
            m = re.search(r"logits_s(\d+)\.f32", p.name)
            slot = int(m.group(1)) if m else 0
            vals = decode_f32(p.read_bytes())
            top = topk_indices_values(vals, args.top_k_logits)
            top1_id = top[0][0] if top else None
            margin = (top[0][1] - top[1][1]) if len(top) >= 2 else 0.0
            draft_tok = cpp_draft[slot - 1] if (1 <= slot <= len(cpp_draft)) else None
            l_info: Dict[str, Any] = {
                "top1": top1_id,
                "cpp_draft": draft_tok,
                "argmax_matches_draft": (top1_id == draft_tok) if draft_tok is not None else None,
                "margin_1_2": round(margin, 4),
                "topk": [{"id": tid, "val": round(val, 4)} for tid, val in top],
            }
            if draft_tok is not None and top1_id != draft_tok:
                alerts.append(f"{p.name}: logit argmax {top1_id} != cpp_draft[{slot-1}] {draft_tok}")
            if ref_dir and (ref_dir / p.name).exists():
                rvals = decode_f32((ref_dir / p.name).read_bytes())
                rtop = topk_indices_values(rvals, args.top_k_logits)
                l_info["ref_cmp"] = compare_vectors(vals, rvals)
                if rtop:
                    rt1 = rtop[0][0]
                    # Rank of ref top1 inside cur logits
                    higher = sum(1 for x in vals if math.isfinite(x) and x > vals[rt1])
                    l_info["ref_top1"] = rt1
                    l_info["top1_match"] = (top1_id == rt1)
                    l_info["ref_top1_rank_in_cur"] = higher + 1
                    l_info["top5_overlap"] = len({i for i, _ in top} & {i for i, _ in rtop})
                    if top1_id != rt1:
                        alerts.append(f"{p.name}: top-1 diverged from ref (cur={top1_id}, ref={rt1}, ref_rank={higher+1})")
            report["logits"][p.name] = l_info
            print(f"  {p.name:14s}: {json.dumps(l_info)}")

    if alerts:
        print("\n--- Alerts ---")
        for a in alerts:
            print(f"  [!] {a}")
    else:
        print("\n--- Alerts ---\n  (none)")

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report -> {out_p}")
    return 0


# ---------------------------------------------------------------------------
# Lane B Execution & Server Lifecycle Helpers
# ---------------------------------------------------------------------------


@dataclass
class LaneBConfig:
    repo_dir: str
    build_dir: str
    weights: str
    dfly2_dir: str
    mme_desc: str
    oracle: str
    modules: str
    visible_modules: str
    taskset: str
    lock_file: str
    port: int
    max_slots: int
    max_seq_len: int
    max_prefill: int
    use_flock: bool = True

    def wrap_cmd(self, inner_cmd: Sequence[str], extra_env: Optional[Dict[str, str]] = None) -> List[str]:
        cmd: List[str] = []
        if self.use_flock and self.lock_file:
            cmd.extend(["flock", "-x", self.lock_file])
        cmd.append("env")
        cmd.append(f"HABANA_VISIBLE_MODULES={self.visible_modules}")
        if extra_env:
            for k, v in sorted(extra_env.items()):
                cmd.append(f"{k}={v}")
        if self.taskset:
            cmd.extend(["taskset", "-c", self.taskset])
        cmd.extend(inner_cmd)
        return cmd

    def format_shell(self, cmd: Sequence[str]) -> str:
        return " ".join(shlex.quote(c) for c in cmd)


def lane_b_from_args(args: argparse.Namespace) -> LaneBConfig:
    return LaneBConfig(
        repo_dir=args.repo_dir,
        build_dir=args.build_dir,
        weights=args.weights,
        dfly2_dir=args.dfly2_dir,
        mme_desc=args.mme_desc,
        oracle=args.oracle,
        modules=args.modules,
        visible_modules=args.visible_modules,
        taskset=args.taskset,
        lock_file=args.lock_file,
        port=args.port,
        max_slots=args.max_slots,
        max_seq_len=args.max_seq_len,
        max_prefill=args.max_prefill,
        use_flock=not args.no_flock,
    )


def build_g2m_server_inner_cmd(cfg: LaneBConfig, drafter: str = "dfly2") -> List[str]:
    cmd = [
        f"{cfg.build_dir}/g2m_server",
        "--modules", cfg.modules,
        "--weights", cfg.weights,
        "--mme-desc", cfg.mme_desc,
        "--port", str(cfg.port),
        "--max-slots", str(cfg.max_slots),
        "--max-seq-len", str(cfg.max_seq_len),
        "--max-prefill", str(cfg.max_prefill),
        "--drafter", drafter,
    ]
    if drafter == "dfly2" and cfg.dfly2_dir:
        cmd.extend(["--dfly2-dir", cfg.dfly2_dir])
    return cmd


def build_g2m_test_inner_cmd(cfg: LaneBConfig) -> List[str]:
    return [
        f"{cfg.build_dir}/g2m_dsv41_test",
        "--modules", cfg.modules,
        "--weights", cfg.weights,
        "--dfly2-dir", cfg.dfly2_dir,
        "--mme-desc", cfg.mme_desc,
        "--oracle", cfg.oracle,
        "--no-layer-check",
        "--bench-eat",
    ]


def fetch_health(url: str, timeout: float = 3.0) -> Optional[Dict[str, Any]]:
    try:
        req = urllib.request.Request(f"{url.rstrip('/')}/health")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def wait_for_health(url: str, proc: subprocess.Popen[str], timeout_s: float) -> Dict[str, Any]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"g2m_server exited prematurely with code {rc}")
        h = fetch_health(url, timeout=2.0)
        if h is not None and h.get("status", "ok") == "ok":
            return h
        time.sleep(2.0)
    raise TimeoutError(f"g2m_server did not become healthy at {url} within {timeout_s:.0f}s")


def stop_process_tree(proc: subprocess.Popen[str], grace_s: float = 15.0) -> None:
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid) if hasattr(os, "getpgid") else None
    except Exception:
        pgid = None
    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGTERM)
        else:
            proc.terminate()
    except Exception:
        pass
    deadline = time.time() + grace_s
    while time.time() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.5)
    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGKILL)
        else:
            proc.kill()
    except Exception:
        pass
    proc.wait(timeout=5.0)


def run_with_server(
    cfg: LaneBConfig,
    extra_env: Dict[str, str],
    log_path: Path,
    startup_timeout_s: float,
    fn: Callable[[str, Dict[str, Any]], Dict[str, Any]],
    drafter: str = "dfly2",
) -> Dict[str, Any]:
    """Start g2m_server in a dedicated process group, wait for /health, run fn, tear down cleanly."""
    cmd = cfg.wrap_cmd(build_g2m_server_inner_cmd(cfg, drafter=drafter), extra_env=extra_env)
    url = f"http://127.0.0.1:{cfg.port}"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_f:
        popen_kwargs: Dict[str, Any] = {
            "cwd": cfg.repo_dir,
            "stdout": log_f,
            "stderr": subprocess.STDOUT,
            "text": True,
        }
        if hasattr(os, "setsid"):
            popen_kwargs["preexec_fn"] = os.setsid
        proc = subprocess.Popen(cmd, **popen_kwargs)
        try:
            health0 = wait_for_health(url, proc, startup_timeout_s)
            return fn(url, health0)
        finally:
            stop_process_tree(proc)
            time.sleep(10.0)


# ---------------------------------------------------------------------------
# Subcommand 2: ablate-dfly2
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AblationCase:
    name: str
    hypothesis: str
    env: Dict[str, str]
    http_only: bool = False


DFLY2_ABLATION_MATRIX: Tuple[AblationCase, ...] = (
    AblationCase(
        name="baseline_default",
        hypothesis="Current 4-card default (FP8_DENSE=1 COMPACT_KV=1 FP8_HEAD=1 DRAFT_FP8_MOE=1 ADAPTIVE_DSPARK=1)",
        env={},
    ),
    AblationCase(
        name="fp8_head_off",
        hypothesis="H1: Full BF16 DFly2 LM head instead of FP8_143 scale=8.0 (tests +/-28 clamp & unrescaled FP8 head)",
        env={"G2M_DFLY2_FP8_HEAD": "0"},
    ),
    AblationCase(
        name="cand_head_256_bf16",
        hypothesis="H1b: Sparse top-256 + BF16 candidate rescore (isolates LM head accuracy vs full FP8)",
        env={"G2M_DFLY2_FP8_HEAD": "0", "G2M_DFLY2_TOPK_HEAD": "256", "G2M_DFLY2_FP8_CAND_HEAD": "0"},
    ),
    AblationCase(
        name="compact_kv_off",
        hypothesis="H2a: BF16 L20 cmp_kv instead of MXFP4 compact_kv for DFly2 attention",
        env={"G2M_DFLY2_COMPACT_KV": "0"},
    ),
    AblationCase(
        name="fp8_dense_off",
        hypothesis="H2b: Pure BF16 target dense weights instead of FP8_143 Hi+Lo target dense",
        env={"G2M_DFLY2_FP8_DENSE": "0"},
    ),
    AblationCase(
        name="all_bf16_drafter",
        hypothesis="H1+H2+H4 ceiling: Full BF16 target dense, BF16 cmp_kv, BF16 head, raw MXFP4 draft MoE",
        env={
            "G2M_DFLY2_FP8_DENSE": "0",
            "G2M_DFLY2_COMPACT_KV": "0",
            "G2M_DFLY2_FP8_HEAD": "0",
            "G2M_DRAFT_FP8_MOE": "0",
        },
    ),
    AblationCase(
        name="draft_fp8_moe_off",
        hypothesis="H4: Raw MXFP4 vmoe for DFly2 experts instead of mxfp4_deq_fp8 (e_sub=113 check)",
        env={"G2M_DRAFT_FP8_MOE": "0"},
    ),
    AblationCase(
        name="adaptive_dspark_off",
        hypothesis="H3: Disable g2m_server adaptive spec_paused freeze (16-step stale DFly2 state / 1 tok/step drag)",
        env={"G2M_ADAPTIVE_DSPARK": "0"},
        http_only=True,
    ),
    AblationCase(
        name="mme_hcmix_off",
        hypothesis="H5: TPC hc_mix_proj instead of BF16 MME HC mix",
        env={"G2M_MME_HCMIX": "0"},
    ),
)

_EAT_METRIC_RE = re.compile(
    r"EAT_METRIC\s+(\S+)=([0-9.]+)(?:\s+\(([^)]*)\))?"
)


def parse_eat_metrics(stdout: str) -> Dict[str, Dict[str, Any]]:
    metrics: Dict[str, Dict[str, Any]] = {}
    for line in stdout.splitlines():
        m = _EAT_METRIC_RE.search(line)
        if not m:
            continue
        name = m.group(1)
        val = float(m.group(2))
        entry: Dict[str, Any] = {"value": val}
        extra = m.group(3) or ""
        for kv in extra.split():
            if "=" in kv:
                k, v = kv.split("=", 1)
                v_clean = v.rstrip("ms")
                try:
                    entry[k] = float(v_clean)
                except ValueError:
                    entry[k] = v
        metrics[name] = entry
    return metrics


def cmd_ablate_dfly2(args: argparse.Namespace) -> int:
    cfg = lane_b_from_args(args)
    selected = set(args.cases.split(",")) if args.cases else None
    cases = [c for c in DFLY2_ABLATION_MATRIX if selected is None or c.name in selected]
    if not cases:
        print(f"ERROR: no ablation cases matched --cases={args.cases}", file=sys.stderr)
        return 2

    work_dir = Path(args.work_dir)
    py_bin = "python3" if args.dry_run and os.name == "nt" else sys.executable
    if args.dry_run:
        print("=== DRY-RUN: DFly2-B6 Ablation Matrix (Lane B) ===")
        for c in cases:
            print(f"\n[{c.name}] {c.hypothesis}")
            if args.mode in ("both", "engine") and not c.http_only:
                cmd = cfg.wrap_cmd(build_g2m_test_inner_cmd(cfg), extra_env=c.env)
                print(f"  engine: cd {shlex.quote(cfg.repo_dir)} && {cfg.format_shell(cmd)}")
            if args.mode in ("both", "http"):
                srv_cmd = cfg.wrap_cmd(build_g2m_server_inner_cmd(cfg, "dfly2"), extra_env=c.env)
                eval_cmd = [
                    py_bin, f"{cfg.repo_dir}/tools/eval_c1_serving.py",
                    "--url", f"http://127.0.0.1:{cfg.port}",
                    "--max-tokens", str(args.max_tokens),
                    "--out", (work_dir / f"{c.name}_c1.json").as_posix(),
                ]
                print(f"  server: cd {shlex.quote(cfg.repo_dir)} && {cfg.format_shell(srv_cmd)}")
                print(f"  eval  : {cfg.format_shell(eval_cmd)}")
        return 0

    work_dir.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []

    for c in cases:
        print(f"\n=== Running case [{c.name}]: {c.hypothesis} ===", flush=True)
        rec: Dict[str, Any] = {"name": c.name, "hypothesis": c.hypothesis, "env": c.env}

        if args.mode in ("both", "engine") and not c.http_only:
            cmd = cfg.wrap_cmd(build_g2m_test_inner_cmd(cfg), extra_env=c.env)
            t0 = time.time()
            proc = subprocess.run(cmd, cwd=cfg.repo_dir, capture_output=True, text=True)
            time.sleep(6.0)
            log_p = work_dir / f"{c.name}_engine.log"
            log_p.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr, encoding="utf-8")
            metrics = parse_eat_metrics(proc.stdout)
            rec["engine"] = {
                "rc": proc.returncode,
                "wall_s": round(time.time() - t0, 2),
                "log": str(log_p),
                "metrics": metrics,
            }
            c1 = metrics.get("C1_dfly2", {})
            print(
                f"  engine rc={proc.returncode} C1_dfly2={c1.get('value')} tok/s "
                f"avg_tok={c1.get('avg_tok')} step={c1.get('step')}ms",
                flush=True,
            )

        if args.mode in ("both", "http"):
            srv_log = work_dir / f"{c.name}_server.log"
            c1_json = work_dir / f"{c.name}_c1.json"

            def _run_c1_http(url: str, health0: Dict[str, Any]) -> Dict[str, Any]:
                eval_cmd = [
                    py_bin, f"{cfg.repo_dir}/tools/eval_c1_serving.py",
                    "--url", url,
                    "--max-tokens", str(args.max_tokens),
                    "--min-tok-s", "0",
                    "--out", c1_json.as_posix(),
                ]
                ep = subprocess.run(eval_cmd, cwd=cfg.repo_dir, capture_output=True, text=True)
                (work_dir / f"{c.name}_eval_c1.log").write_text(ep.stdout + "\n" + ep.stderr, encoding="utf-8")
                health1 = fetch_health(url) or {}
                payload = json.loads(c1_json.read_text(encoding="utf-8")) if c1_json.exists() else {}
                return {
                    "rc": ep.returncode,
                    "health_before": health0,
                    "health_after": health1,
                    "eval": payload,
                }

            try:
                http_res = run_with_server(cfg, c.env, srv_log, args.startup_timeout, _run_c1_http)
                ev = http_res.get("eval", {})
                mean_ttft = (
                    statistics.mean(x.get("ttft_ms", 0.0) for x in ev.get("cases", []))
                    if ev.get("cases")
                    else 0.0
                )
                print(
                    f"  http   rc={http_res['rc']} agg_dec={ev.get('agg_decode_tok_s')} tok/s "
                    f"agg_e2e={ev.get('agg_e2e_tok_s')} tok/s "
                    f"tok/step={ev.get('avg_tok_per_step')} mean_ttft={mean_ttft:.1f}ms",
                    flush=True,
                )
            except Exception as exc:
                http_res = {"rc": -1, "error": str(exc), "log": str(srv_log)}
                print(f"  http   ERROR: {exc}", flush=True)
            rec["http"] = http_res

        results.append(rec)

    summary = {"mode": args.mode, "cases": results}
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved ablation results -> {out_p}")
    return 0


# ---------------------------------------------------------------------------
# Subcommand 3: sweep-conf-temp
# ---------------------------------------------------------------------------


def _parse_temp_specs(raw_temps: Sequence[str], include_baselines: bool) -> List[Tuple[str, Dict[str, str]]]:
    """Parse temperature list cleanly, supporting scalar lists and per-step comma strings."""
    tokens: List[str] = []
    for item in raw_temps:
        # Allow semicolon separation or comma-separated scalars (if single-item like "0.7,0.85,1.0")
        if ";" in item:
            tokens.extend(t.strip() for t in item.split(";") if t.strip())
        elif "," in item and len(raw_temps) == 1:
            tokens.extend(t.strip() for t in item.split(",") if t.strip())
        else:
            tokens.append(item.strip())

    runs: List[Tuple[str, Dict[str, str]]] = []
    if include_baselines:
        runs.append(("baseline_varlen0_adapt0", {"G2M_MTP_VARLEN": "0", "G2M_ADAPTIVE_DSPARK": "0"}))
        runs.append(("baseline_varlen0_adapt1", {"G2M_MTP_VARLEN": "0", "G2M_ADAPTIVE_DSPARK": "1"}))
    for t in tokens:
        label = "temp_" + t.replace(",", "_").replace(".", "p")
        runs.append((label, {"G2M_MTP_VARLEN": "1", "G2M_MTP_CONF_TEMP": t}))
    return runs


def _parse_extra_env(items: Sequence[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for kv in items:
        if "=" not in kv:
            raise ValueError(f"Expected KEY=VAL in --extra-env, got {kv!r}")
        k, v = kv.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def cmd_sweep_conf_temp(args: argparse.Namespace) -> int:
    cfg = lane_b_from_args(args)
    base_extra = _parse_extra_env(args.extra_env)
    runs = _parse_temp_specs(args.temps, include_baselines=args.include_baselines)
    work_dir = Path(args.work_dir)
    py_bin = "python3" if args.dry_run and os.name == "nt" else sys.executable

    if args.url and len(runs) > 1:
        print("ERROR: --url attaches to an already-running server and only supports 1 config.", file=sys.stderr)
        return 2

    if args.dry_run:
        print("=== DRY-RUN: G2M_MTP_CONF_TEMP Calibration Sweep (Lane B) ===")
        for label, r_env in runs:
            merged = {**base_extra, **r_env}
            srv_cmd = cfg.wrap_cmd(build_g2m_server_inner_cmd(cfg, "dspark"), extra_env=merged)
            eval_cmd = [
                py_bin, f"{cfg.repo_dir}/tools/eval_c64_serving.py",
                "--url", args.url or f"http://127.0.0.1:{cfg.port}",
                "--concurrency", str(args.concurrency),
                "--max-tokens", str(args.max_tokens),
                "--out", (work_dir / f"{label}_c64.json").as_posix(),
            ]
            print(f"\n[{label}] env={merged}")
            if not args.url:
                print(f"  server: cd {shlex.quote(cfg.repo_dir)} && {cfg.format_shell(srv_cmd)}")
            print(f"  eval  : {cfg.format_shell(eval_cmd)}")
        return 0

    work_dir.mkdir(parents=True, exist_ok=True)
    sweep_rows: List[Dict[str, Any]] = []

    def _run_eval_c64(url: str, label: str) -> Dict[str, Any]:
        c64_json = work_dir / f"{label}_c64.json"
        eval_log = work_dir / f"{label}_eval_c64.log"
        eval_cmd = [
            py_bin, f"{cfg.repo_dir}/tools/eval_c64_serving.py",
            "--url", url,
            "--concurrency", str(args.concurrency),
            "--max-tokens", str(args.max_tokens),
            "--out", c64_json.as_posix(),
        ]
        health_samples: List[Dict[str, Any]] = []
        stop_ev = threading.Event()

        def _poll() -> None:
            while not stop_ev.is_set():
                h = fetch_health(url, timeout=2.0)
                if h is not None:
                    health_samples.append({"t": round(time.time(), 2), **h})
                stop_ev.wait(args.poll_health_sec)

        t = threading.Thread(target=_poll, daemon=True)
        if args.poll_health_sec > 0:
            t.start()
        try:
            proc = subprocess.run(eval_cmd, cwd=cfg.repo_dir, capture_output=True, text=True)
        finally:
            stop_ev.set()
            if args.poll_health_sec > 0:
                t.join(timeout=2.0)

        eval_log.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr, encoding="utf-8")
        ev = json.loads(c64_json.read_text(encoding="utf-8")) if c64_json.exists() else {}
        return {
            "rc": proc.returncode,
            "eval": ev,
            "health_samples": health_samples,
            "eval_log": str(eval_log),
        }

    for label, r_env in runs:
        merged = {**base_extra, **r_env}
        print(f"\n=== Calibrating [{label}] env={merged} ===", flush=True)
        row: Dict[str, Any] = {"label": label, "env": merged}
        if args.url:
            res = _run_eval_c64(args.url, label)
        else:
            srv_log = work_dir / f"{label}_server.log"
            try:
                res = run_with_server(
                    cfg, merged, srv_log, args.startup_timeout,
                    lambda url, _h0: _run_eval_c64(url, label),
                    drafter="dspark",
                )
            except Exception as exc:
                res = {"rc": -1, "error": str(exc), "server_log": str(srv_log), "eval": {}}
        row.update(res)
        ev = row.get("eval", {})
        thr = ev.get("throughput", ev)
        print(
            f"  rc={row['rc']} ok={thr.get('ok')}/{ev.get('concurrency', args.concurrency)} "
            f"agg_decode={thr.get('agg_decode_tok_per_s')} tok/s "
            f"agg_e2e={thr.get('agg_tok_per_s')} tok/s "
            f"tok/step={thr.get('avg_tok_per_step')} ttft={thr.get('avg_ttft_s')}s "
            f"all_pass={ev.get('all_pass')}",
            flush=True,
        )
        sweep_rows.append(row)

    # Rank valid runs (rc == 0, all_pass or ok==concurrency & zero rep loops) by agg_decode_tok_per_s
    valid_rows = [
        r for r in sweep_rows
        if r.get("rc") == 0
        and r.get("eval", {}).get("throughput", r.get("eval", {})).get("ok", 0) == r.get("eval", {}).get("concurrency", args.concurrency)
        and r.get("eval", {}).get("throughput", r.get("eval", {})).get("rep_loops", 0) == 0
        and r.get("eval", {}).get("isolation", {}).get("passed", True)
    ]
    valid_rows.sort(
        key=lambda r: float(r.get("eval", {}).get("throughput", r.get("eval", {})).get("agg_decode_tok_per_s", 0.0)),
        reverse=True,
    )
    best = valid_rows[0] if valid_rows else None

    print("\n=== G2M_MTP_CONF_TEMP Calibration Summary ===")
    print(f"{'label':26s} {'ok':>7s} {'agg_dec':>10s} {'agg_e2e':>10s} {'tok/step':>9s} {'ttft_s':>8s} {'loops':>6s}")
    for r in sweep_rows:
        ev = r.get("eval", {})
        thr = ev.get("throughput", ev)
        ok_str = f"{thr.get('ok', 0)}/{ev.get('concurrency', args.concurrency)}"
        print(
            f"{r['label']:26s} {ok_str:>7s} "
            f"{float(thr.get('agg_decode_tok_per_s', 0.0)):10.1f} "
            f"{float(thr.get('agg_tok_per_s', 0.0)):10.1f} "
            f"{float(thr.get('avg_tok_per_step', 0.0)):9.3f} "
            f"{float(thr.get('avg_ttft_s', 0.0)):8.3f} "
            f"{int(thr.get('rep_loops', -1)):6d}"
        )
    if best:
        bthr = best["eval"].get("throughput", best["eval"])
        print(f"\nRecommended config: {best['label']} ({best['env']}) -> agg_decode={bthr.get('agg_decode_tok_per_s')} tok/s")

    out_payload = {
        "concurrency": args.concurrency,
        "max_tokens": args.max_tokens,
        "recommended": {"label": best["label"], "env": best["env"], "eval": best["eval"]} if best else None,
        "runs": sweep_rows,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved sweep results -> {out_p}")
    return 0


# ---------------------------------------------------------------------------
# CLI Parser
# ---------------------------------------------------------------------------


def _add_lane_b_args(p: argparse.ArgumentParser, default_work_dir: str) -> None:
    p.add_argument("--repo-dir", default=DEFAULT_REPO_DIR)
    p.add_argument("--build-dir", default=DEFAULT_BUILD_DIR)
    p.add_argument("--weights", default=DEFAULT_WEIGHTS)
    p.add_argument("--dfly2-dir", default=DEFAULT_DFLY2_DIR)
    p.add_argument("--mme-desc", default=DEFAULT_MME_DESC)
    p.add_argument("--oracle", default=DEFAULT_ORACLE)
    p.add_argument("--modules", default="4,5,6,7")
    p.add_argument("--visible-modules", default="4,5,6,7")
    p.add_argument("--taskset", default="64-127")
    p.add_argument("--lock-file", default=DEFAULT_LOCK_FILE)
    p.add_argument("--no-flock", action="store_true")
    p.add_argument("--port", type=int, default=8082)
    p.add_argument("--max-slots", type=int, default=16, help="16 -> C64 capacity on 4 cards")
    p.add_argument("--max-seq-len", type=int, default=16384)
    p.add_argument("--max-prefill", type=int, default=2048)
    p.add_argument("--startup-timeout", type=float, default=300.0)
    p.add_argument("--work-dir", default=default_work_dir)
    p.add_argument("--dry-run", action="store_true", help="Print commands without executing")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="DFly2-B6 diagnostic & G2M_MTP_CONF_TEMP calibration toolkit (Lane B / offline)"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # 1. inspect-dump
    p_ins = sub.add_parser("inspect-dump", help="Inspect G2M_DFLY2_DUMP=1 binary dump directory")
    p_ins.add_argument("--dir", default="/dev/shm/g2m/dfly2_diag", help="Dump directory to inspect")
    p_ins.add_argument("--ref-dir", default="", help="Optional reference dump directory for cosine/logit diffing")
    p_ins.add_argument("--top-k-logits", type=int, default=5)
    p_ins.add_argument("--out", default="", help="Optional output JSON report path")
    p_ins.set_defaults(func=cmd_inspect_dump)

    # 2. ablate-dfly2
    p_abl = sub.add_parser("ablate-dfly2", help="Run DFly2-B6 A/B ablation matrix on Lane B")
    _add_lane_b_args(p_abl, "/tmp/dfly2_ablation")
    p_abl.add_argument("--mode", choices=("both", "engine", "http"), default="both")
    p_abl.add_argument("--cases", default="", help="Comma-separated subset of ablation case names")
    p_abl.add_argument("--max-tokens", type=int, default=256, help="Max tokens for eval_c1_serving.py")
    p_abl.add_argument("--out", default="/tmp/dfly2_ablation_summary.json")
    p_abl.set_defaults(func=cmd_ablate_dfly2)

    # 3. sweep-conf-temp
    p_swp = sub.add_parser("sweep-conf-temp", help="Sweep G2M_MTP_CONF_TEMP with eval_c64_serving.py")
    _add_lane_b_args(p_swp, "/tmp/conf_temp_sweep")
    p_swp.add_argument(
        "--temps",
        nargs="+",
        default=["0.7", "0.85", "1.0", "1.15", "1.3", "1.5"],
        help="Scalar temperatures or comma-separated per-step temperature vectors (e.g. 0.85,0.9,1.0,1.1,1.2)",
    )
    p_swp.add_argument("--include-baselines", action="store_true", help="Also run G2M_MTP_VARLEN=0 (adaptive 0 & 1)")
    p_swp.add_argument("--concurrency", type=int, default=64)
    p_swp.add_argument("--max-tokens", type=int, default=256)
    p_swp.add_argument("--poll-health-sec", type=float, default=5.0)
    p_swp.add_argument("--extra-env", nargs="*", default=[], help="Extra KEY=VAL env overrides")
    p_swp.add_argument("--url", default="", help="Attach to an already-running server URL (single point only)")
    p_swp.add_argument("--out", default="/tmp/conf_temp_sweep_summary.json")
    p_swp.set_defaults(func=cmd_sweep_conf_temp)

    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
