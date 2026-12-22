#!/usr/bin/env python3
"""Pure-NumPy FP32 Pixtral 30L ViT reference parity checker (zero torch dependency).

Loads mistral5_vision.bin (G2MV0001) and compares HPU Direct-SCAL BF16 span outputs
dumped by `g2m_mistral5_test --test-vision ... --vision-dump-dir ...` against an
independent FP32 NumPy forward pass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import pathlib
import struct
import sys

import numpy as np

PIXTRAL_N_LAYERS = 30
PIXTRAL_DIM = 2048
PIXTRAL_N_HEADS = 16
PIXTRAL_HEAD_DIM = 128
PIXTRAL_ROPE_HALF = 64
PIXTRAL_RMS_EPS = 1e-5
PIXTRAL_SCALE = 1.0 / np.sqrt(float(PIXTRAL_HEAD_DIM))


def bf16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    u32 = arr_u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def round_bf16(x: np.ndarray) -> np.ndarray:
    u32 = x.astype(np.float32, copy=False).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = PIXTRAL_RMS_EPS) -> np.ndarray:
    sq = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(sq + eps)) * w


def silu(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -80.0, 80.0)
    return x / (1.0 + np.exp(-xc))


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    c = np.float32(0.7978845608028654)
    k = np.float32(0.044715)
    return np.float32(0.5) * x * (np.float32(1.0) + np.tanh(c * (x + k * x * x * x)))


def softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def load_bundle(bundle_path: pathlib.Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    f32: dict[str, np.ndarray] = {}
    bf16_u16: dict[str, np.ndarray] = {}
    with bundle_path.open("rb") as f:
        magic = f.read(8)
        if magic != b"G2MV0001":
            raise ValueError(f"Invalid G2MV0001 magic: {magic!r}")
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        base = 16 + hlen
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            for name, info in hdr["tensors"].items():
                lo, hi = info["data_offsets"]
                raw = np.frombuffer(mm, dtype=np.uint16, count=(hi - lo) // 2, offset=base + lo)
                arr = raw.reshape(info["shape"]).copy()
                del raw
                if name in ("embed_image_break", "embed_image_end"):
                    bf16_u16[name] = arr
                else:
                    f32[name] = bf16_to_f32(arr)
        finally:
            mm.close()
    return f32, bf16_u16


def apply_interleaved_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    # x: [N, H, 128], cos/sin: [N, 64]
    xr = x.reshape(x.shape[0], x.shape[1], PIXTRAL_ROPE_HALF, 2)
    even = xr[..., 0]
    odd = xr[..., 1]
    c = cos[:, None, :]
    s = sin[:, None, :]
    out = np.empty_like(xr)
    out[..., 0] = even * c - odd * s
    out[..., 1] = odd * c + even * s
    return out.reshape(x.shape)


def run_ref(w: dict[str, np.ndarray], d_bf16: dict[str, np.ndarray],
            patches_f32: np.ndarray, cos_f32: np.ndarray, sin_f32: np.ndarray,
            n_vit: int, n_llm_h: int, n_llm_w: int,
            sim_bf16: bool = False) -> tuple[np.ndarray, np.ndarray]:
    q = round_bf16 if sim_bf16 else (lambda t: t)
    # patches_f32: [n_pad, 640], take [n_vit, 588]
    p_in = q(patches_f32[:n_vit, :588].astype(np.float32, copy=False))
    pc_w = w["vision_encoder.patch_conv.weight"].reshape(PIXTRAL_DIM, 588)
    x = q(p_in @ pc_w.T)
    x = q(rmsnorm(x, w["vision_encoder.ln_pre.weight"]))
    cos = cos_f32[:n_vit, :].astype(np.float32, copy=False)
    sin = sin_f32[:n_vit, :].astype(np.float32, copy=False)

    for i in range(PIXTRAL_N_LAYERS):
        p = f"vision_encoder.transformer.layers.{i}"
        h = q(rmsnorm(x, w[f"{p}.attention_norm.weight"]))
        qq = q((h @ w[f"{p}.attention.wq.weight"].T).reshape(n_vit, PIXTRAL_N_HEADS, PIXTRAL_HEAD_DIM))
        kk = q((h @ w[f"{p}.attention.wk.weight"].T).reshape(n_vit, PIXTRAL_N_HEADS, PIXTRAL_HEAD_DIM))
        vv = q((h @ w[f"{p}.attention.wv.weight"].T).reshape(n_vit, PIXTRAL_N_HEADS, PIXTRAL_HEAD_DIM))
        qq = q(apply_interleaved_rope(qq, cos, sin))
        kk = q(apply_interleaved_rope(kk, cos, sin))
        # [H, N, D]
        qh = np.transpose(qq, (1, 0, 2))
        kh = np.transpose(kk, (1, 0, 2))
        vh = np.transpose(vv, (1, 0, 2))
        scores = np.matmul(qh, np.transpose(kh, (0, 2, 1))) * np.float32(PIXTRAL_SCALE)
        probs = q(softmax(scores))
        oh = q(np.matmul(probs, vh))
        o_flat = np.transpose(oh, (1, 0, 2)).reshape(n_vit, PIXTRAL_DIM)
        x = q(x + q(o_flat @ w[f"{p}.attention.wo.weight"].T))

        h2 = q(rmsnorm(x, w[f"{p}.ffn_norm.weight"]))
        gate = q(h2 @ w[f"{p}.feed_forward.w1.weight"].T)
        up = q(h2 @ w[f"{p}.feed_forward.w3.weight"].T)
        sw = q(q(silu(gate)) * up)
        x = q(x + q(sw @ w[f"{p}.feed_forward.w2.weight"].T))

    x = q(rmsnorm(x, w["pre_mm_projector_norm.weight"]))
    n_vit_h = n_llm_h * 2
    n_vit_w = n_llm_w * 2
    # Exact F.unfold layout [n_llm_h * n_llm_w, C * 2 * 2]
    grid = x.reshape(n_vit_h, n_vit_w, PIXTRAL_DIM)
    merged = np.empty((n_llm_h * n_llm_w, PIXTRAL_DIM * 4), dtype=np.float32)
    idx = 0
    for ih in range(n_llm_h):
        for iw in range(n_llm_w):
            p2 = grid[ih * 2 : ih * 2 + 2, iw * 2 : iw * 2 + 2, :]  # [2, 2, C]
            merged[idx] = np.transpose(p2, (2, 0, 1)).reshape(-1)  # [C, kh, kw]
            idx += 1
    m_out = q(merged @ w["patch_merger.merging_layer.weight"].T)
    ad = q(gelu_tanh(q(m_out @ w["vision_language_adapter.w_in.weight"].T)))
    proj = q(ad @ w["vision_language_adapter.w_out.weight"].T)  # [n_llm_h * n_llm_w, 3072]

    # Assemble expected delimiter rows (exact BF16)
    delim_u16 = np.empty((n_llm_h, 3072), dtype=np.uint16)
    delim_u16[:-1] = d_bf16["embed_image_break"]
    delim_u16[-1] = d_bf16["embed_image_end"]
    return proj.reshape(n_llm_h, n_llm_w, 3072), delim_u16


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-30))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--min-cos-bf16", type=float, default=0.980)
    ap.add_argument("--min-cos-f32", type=float, default=0.975)
    ap.add_argument("--b16-f32-tol", type=float, default=0.005)
    ap.add_argument("--skip-bf16-above", type=int, default=2000)
    args = ap.parse_args()

    dump_dir = pathlib.Path(args.dump_dir)
    manifest = json.loads((dump_dir / "manifest.json").read_text(encoding="utf-8"))
    print(f"[vis_parity] loading FP32 bundle {args.bundle} ...")
    w, d_bf16 = load_bundle(pathlib.Path(args.bundle))

    bad = 0
    for c in manifest["cases"]:
        name = c["name"]
        n_vit = int(c["n_vit"])
        n_pad = int(c["n_pad"])
        n_llm_h = int(c["n_llm_h"])
        n_llm_w = int(c["n_llm_w"])
        n_tokens = int(c["n_tokens"])
        best_h = int(c["best_height"])
        best_w = int(c["best_width"])

        patches_u16 = np.fromfile(dump_dir / f"{name}_patches_bf16.bin", dtype=np.uint16).reshape(n_pad, 640)
        cos_f32_arr = np.fromfile(dump_dir / f"{name}_cos_f32.bin", dtype=np.float32).reshape(n_pad, 64)
        sin_f32_arr = np.fromfile(dump_dir / f"{name}_sin_f32.bin", dtype=np.float32).reshape(n_pad, 64)
        hpu_u16 = np.fromfile(dump_dir / f"{name}_hpu_span_bf16.bin", dtype=np.uint16).reshape(n_tokens, 3072)

        # Verify span SHA-256 matches manifest
        h = hashlib.sha256()
        h.update(struct.pack("<4I", n_llm_h, n_llm_w, best_h, best_w))
        h.update(hpu_u16.tobytes())
        sha_ok = (h.hexdigest() == c.get("span_sha256_hex", ""))

        patches_f32 = bf16_to_f32(patches_u16)
        ref_f32, ref_delim = run_ref(w, d_bf16, patches_f32, cos_f32_arr, sin_f32_arr,
                                     n_vit, n_llm_h, n_llm_w, sim_bf16=False)
        hpu_grid = hpu_u16.reshape(n_llm_h, n_llm_w + 1, 3072)
        hpu_proj = bf16_to_f32(hpu_grid[:, :n_llm_w, :])
        hpu_delim = hpu_grid[:, n_llm_w, :]

        delim_exact = float(np.mean(hpu_delim == ref_delim)) * 100.0
        finite_ok = bool(np.all(np.isfinite(hpu_proj)))
        cos_f32 = _cos(ref_f32, hpu_proj)
        diff = np.abs(ref_f32.reshape(-1).astype(np.float64) - hpu_proj.reshape(-1).astype(np.float64))
        max_abs = float(np.max(diff))
        mean_abs = float(np.mean(diff))

        ran_bf16 = (n_vit <= args.skip_bf16_above)
        cos_bf16 = 0.0
        cos_b16_vs_f32 = 0.0
        bf16_ok = True
        bf16_msg = "b16=skip"
        if ran_bf16:
            ref_b16, _ = run_ref(w, d_bf16, patches_f32, cos_f32_arr, sin_f32_arr,
                                 n_vit, n_llm_h, n_llm_w, sim_bf16=True)
            cos_bf16 = _cos(ref_b16, hpu_proj)
            cos_b16_vs_f32 = _cos(ref_b16, ref_f32)
            bf16_ok = (cos_bf16 >= args.min_cos_bf16) and (cos_f32 >= cos_b16_vs_f32 - args.b16_f32_tol)
            bf16_msg = f"cos_b16={cos_bf16:.6f} (b16_vs_f32={cos_b16_vs_f32:.6f})"

        ok = finite_ok and sha_ok and (delim_exact == 100.0) and (cos_f32 >= args.min_cos_f32) and bf16_ok
        if not ok:
            bad += 1
        print(f"[vis_parity] {name:12s} {c['width']:4d}x{c['height']:<4d} n_vit={n_vit:4d} "
              f"grid={n_llm_h}x{n_llm_w} cos_f32={cos_f32:.6f} {bf16_msg} "
              f"max|d|={max_abs:.4f} mean|d|={mean_abs:.5f} "
              f"delim={delim_exact:.1f}% sha={'OK' if sha_ok else 'MISMATCH'} "
              f"finite={'YES' if finite_ok else 'NO'} -> {'PASS' if ok else 'FAIL'}")

    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
