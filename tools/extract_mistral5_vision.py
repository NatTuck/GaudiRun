#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline extractor for Mistral 5 (Pixtral 30L) vision tower + projector + image delimiters.

Reads <ckpt> strictly read-only (pure stdlib: no torch/safetensors runtime dependency) and emits:
  1. mistral5_vision.bin: G2MV0001 64B-aligned mmap-friendly bundle of all 276 BF16
     vision/projector tensors (prefixes `vision_encoder.`, `vision_language_adapter.`,
     plus exact names `pre_mm_projector_norm.weight` and `patch_merger.merging_layer.weight`)
     AND 2 BF16 [3072] delimiter rows sliced out of `tok_embeddings.weight`
     (row 12 = [IMG_BREAK] -> `embed_image_break`, row 13 = [IMG_END] -> `embed_image_end`)
     -> 278 BF16 tensors total, with per-tensor and full payload SHA-256.
  2. mistral5_vision_manifest.json: complete SHA-256 verification ledger.

Optionally copies outputs to a fast /dev/shm mirror and verifies byte-for-byte SHA-256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import time
from collections import defaultdict
from pathlib import Path

MAGIC = b"G2MV0001"
ALIGN = 64
ARCH = "mistral5_pixtral"
LLM_HIDDEN_DIM = 3072
ROW_BYTES = LLM_HIDDEN_DIM * 2  # 6144 B per BF16 [3072] embedding row
EXPECTED_VISION_TENSORS = 276
EXPECTED_TOTAL_TENSORS = 278
INDEX_FILENAME = "consolidated.safetensors.index.json"
EMBED_TENSOR = "tok_embeddings.weight"
# (row index in tok_embeddings.weight, output tensor name)
EMBED_ROWS = ((12, "embed_image_break"), (13, "embed_image_end"))
VISION_PREFIXES = ("vision_encoder.", "vision_language_adapter.")
VISION_EXACT = ("pre_mm_projector_norm.weight", "patch_merger.merging_layer.weight")


def _align_up(val: int, align: int = ALIGN) -> int:
    return (val + align - 1) & ~(align - 1)


def _is_vision_tensor(name: str) -> bool:
    return name.startswith(VISION_PREFIXES) or name in VISION_EXACT


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _slice_embed_rows(f, data_base: int, info: dict, out: dict[str, tuple[str, list[int], bytes, str]]) -> None:
    """Reads only the exact byte ranges of the [IMG_BREAK]/[IMG_END] rows (no full-tensor read)."""
    dtype = str(info["dtype"])
    shape = [int(x) for x in info["shape"]]
    if dtype != "BF16":
        raise ValueError(f"Unexpected dtype for {EMBED_TENSOR}: {dtype} (expected BF16)")
    if len(shape) != 2 or shape[1] != LLM_HIDDEN_DIM:
        raise ValueError(
            f"Unexpected shape for {EMBED_TENSOR}: {shape} (expected [vocab, {LLM_HIDDEN_DIM}])"
        )
    lo, hi = int(info["data_offsets"][0]), int(info["data_offsets"][1])
    if hi - lo != shape[0] * ROW_BYTES:
        raise ValueError(
            f"Unexpected byte span for {EMBED_TENSOR}: {hi - lo} B vs {shape[0] * ROW_BYTES} B"
        )
    for row_idx, out_name in EMBED_ROWS:
        if row_idx < 0 or row_idx >= shape[0]:
            raise ValueError(f"Row {row_idx} out of range for {EMBED_TENSOR} (vocab={shape[0]})")
        f.seek(data_base + lo + row_idx * ROW_BYTES)
        buf = f.read(ROW_BYTES)
        if len(buf) != ROW_BYTES:
            raise IOError(f"Short read for {EMBED_TENSOR} row {row_idx}: {len(buf)} B vs {ROW_BYTES} B")
        out[out_name] = ("BF16", [LLM_HIDDEN_DIM], buf, hashlib.sha256(buf).hexdigest())


def extract(ckpt_dir: Path, out_dir: Path, shm_dir: Path | None, verify: bool) -> dict:
    t0 = time.monotonic()
    idx_path = ckpt_dir / INDEX_FILENAME
    if not idx_path.is_file():
        raise FileNotFoundError(f"Missing safetensors index: {idx_path}")
    params_path = ckpt_dir / "params.json"
    if not params_path.is_file():
        raise FileNotFoundError(f"Missing params.json: {params_path}")

    with idx_path.open("r", encoding="utf-8") as f:
        weight_map: dict[str, str] = json.load(f)["weight_map"]
    with params_path.open("r", encoding="utf-8") as f:
        params = json.load(f)

    if "vision_encoder" not in params:
        raise KeyError(f"params.json has no 'vision_encoder' section: {params_path}")
    vision_config = params["vision_encoder"]
    if params.get("dim") is not None and int(params["dim"]) != LLM_HIDDEN_DIM:
        raise ValueError(
            f"params.json dim={params['dim']} != expected llm_hidden_dim={LLM_HIDDEN_DIM}"
        )

    vision_names = sorted(k for k in weight_map if _is_vision_tensor(k))
    if len(vision_names) != EXPECTED_VISION_TENSORS:
        raise ValueError(
            f"Expected {EXPECTED_VISION_TENSORS} vision/projector tensors, found {len(vision_names)}"
        )
    if EMBED_TENSOR not in weight_map:
        raise KeyError(f"Missing expected embedding tensor in index: {EMBED_TENSOR}")

    # Group reads by shard so each safetensors file is opened once read-only
    shard_keys: dict[str, list[str]] = defaultdict(list)
    for k in vision_names:
        shard_keys[weight_map[k]].append(k)
    embed_shard = weight_map[EMBED_TENSOR]
    shard_keys.setdefault(embed_shard, [])

    raw_tensors: dict[str, tuple[str, list[int], bytes, str]] = {}
    for shard_name, keys in sorted(shard_keys.items()):
        shard_path = ckpt_dir / shard_name
        with shard_path.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
            data_base = 8 + hlen
            for k in keys:
                meta = hdr[k]
                lo, hi = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                f.seek(data_base + lo)
                buf = f.read(hi - lo)
                if len(buf) != (hi - lo):
                    raise IOError(f"Short read for {k} in {shard_name}")
                digest = hashlib.sha256(buf).hexdigest()
                raw_tensors[k] = (str(meta["dtype"]), list(meta["shape"]), buf, digest)
            if shard_name == embed_shard:
                _slice_embed_rows(f, data_base, hdr[EMBED_TENSOR], raw_tensors)

    all_names = vision_names + [out_name for _, out_name in EMBED_ROWS]
    if len(all_names) != EXPECTED_TOTAL_TENSORS:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL_TENSORS} total tensors, got {len(all_names)}"
        )
    for k in all_names:
        if k not in raw_tensors:
            raise KeyError(f"Missing extracted tensor: {k}")

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build 64B-aligned mistral5_vision.bin (G2MV0001)
    tensor_meta: dict[str, dict] = {}
    cur_off = 0
    raw_payload_bytes = 0
    payload_sha = hashlib.sha256()
    ordered_chunks: list[tuple[int, bytes]] = []

    for k in all_names:
        dtype, shape, buf, digest = raw_tensors[k]
        if dtype != "BF16":
            raise ValueError(f"Unexpected dtype for tensor {k}: {dtype} (expected BF16)")
        cur_off = _align_up(cur_off, ALIGN)
        start = cur_off
        end = start + len(buf)
        tensor_meta[k] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [start, end],
            "nbytes": len(buf),
            "sha256": digest,
        }
        ordered_chunks.append((start, buf))
        cur_off = end
        raw_payload_bytes += len(buf)
        payload_sha.update(buf)

    header_obj = {
        "__metadata__": {
            "format": "G2MV0001",
            "arch": ARCH,
            "llm_hidden_dim": LLM_HIDDEN_DIM,
            "vision_config": vision_config,
            "source_ckpt": str(ckpt_dir.resolve()),
            "tensor_count": len(all_names),
            "raw_payload_bytes": raw_payload_bytes,
            "aligned_payload_bytes": _align_up(cur_off, ALIGN),
            "raw_payload_sha256": payload_sha.hexdigest(),
            "align": ALIGN,
        },
        "tensors": tensor_meta,
    }
    hdr_bytes = json.dumps(header_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    # Pad JSON header with trailing spaces so data_base = 16 + len(hdr_bytes) is 64B-aligned
    pad_hdr = _align_up(16 + len(hdr_bytes), ALIGN) - (16 + len(hdr_bytes))
    hdr_bytes_padded = hdr_bytes + (b" " * pad_hdr)

    def _fsync_dir(d: Path) -> None:
        try:
            dfd = os.open(str(d), os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except OSError:
            pass

    vis_path = out_dir / "mistral5_vision.bin"
    vis_tmp = out_dir / f".mistral5_vision.bin.tmp.{os.getpid()}"
    try:
        with vis_tmp.open("wb") as f:
            f.write(MAGIC)
            f.write(struct.pack("<Q", len(hdr_bytes_padded)))
            f.write(hdr_bytes_padded)
            data_base = 16 + len(hdr_bytes_padded)
            assert data_base % ALIGN == 0
            written = 0
            for start, buf in ordered_chunks:
                if start > written:
                    f.write(b"\x00" * (start - written))
                    written = start
                f.write(buf)
                written += len(buf)
            final_pad = _align_up(written, ALIGN) - written
            if final_pad:
                f.write(b"\x00" * final_pad)
            f.flush()
            os.fsync(f.fileno())
        os.replace(vis_tmp, vis_path)
        _fsync_dir(out_dir)
    except BaseException:
        try:
            if vis_tmp.exists():
                vis_tmp.unlink()
        except OSError:
            pass
        raise

    vis_file_sha = _sha256_file(vis_path)

    manifest = {
        "format": "G2MV0001",
        "arch": ARCH,
        "llm_hidden_dim": LLM_HIDDEN_DIM,
        "source_ckpt": str(ckpt_dir.resolve()),
        "vision_config": vision_config,
        "mistral5_vision.bin": {
            "size_bytes": vis_path.stat().st_size,
            "raw_payload_bytes": raw_payload_bytes,
            "raw_payload_mib": round(raw_payload_bytes / (1024 * 1024), 4),
            "aligned_payload_bytes": _align_up(cur_off, ALIGN),
            "tensor_count": len(all_names),
            "vision_tensor_count": len(vision_names),
            "embed_row_tensors": {
                out_name: {"source": EMBED_TENSOR, "row": row_idx, "shape": [LLM_HIDDEN_DIM]}
                for row_idx, out_name in EMBED_ROWS
            },
            "file_sha256": vis_file_sha,
            "raw_payload_sha256": payload_sha.hexdigest(),
            "tensors_sha256": {k: raw_tensors[k][3] for k in all_names},
        },
    }
    manifest_path = out_dir / "mistral5_vision_manifest.json"
    manifest_tmp = out_dir / f".mistral5_vision_manifest.json.tmp.{os.getpid()}"
    try:
        with manifest_tmp.open("w", encoding="utf-8") as mf:
            mf.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            mf.flush()
            os.fsync(mf.fileno())
        os.replace(manifest_tmp, manifest_path)
        _fsync_dir(out_dir)
    except BaseException:
        try:
            if manifest_tmp.exists():
                manifest_tmp.unlink()
        except OSError:
            pass
        raise

    # 2. Optional verification pass by reading back from disk
    if verify:
        verify_bundle(vis_path, raw_tensors, all_names, payload_sha.hexdigest())

    # 3. Optional mirror to /dev/shm
    if shm_dir is not None and shm_dir.resolve() != out_dir.resolve():
        shm_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("mistral5_vision.bin", "mistral5_vision_manifest.json"):
            src = out_dir / fname
            dst = shm_dir / fname
            tmp = shm_dir / f".{fname}.tmp.{os.getpid()}"
            try:
                shutil.copyfile(src, tmp)
                os.replace(tmp, dst)
            except BaseException:
                try:
                    if tmp.exists():
                        tmp.unlink()
                except OSError:
                    pass
                raise
        if verify:
            assert _sha256_file(shm_dir / "mistral5_vision.bin") == vis_file_sha, (
                "shm mistral5_vision.bin SHA-256 mismatch!"
            )

    dt = time.monotonic() - t0
    print(
        f"[extract_mistral5_vision] DONE in {dt:.2f}s\n"
        f"  mistral5_vision.bin: {vis_path.stat().st_size:,} B "
        f"(raw={raw_payload_bytes:,} B = {raw_payload_bytes/(1024*1024):.2f} MiB, "
        f"{len(all_names)} tensors = {len(vision_names)} vision + {len(EMBED_ROWS)} embed rows) "
        f"sha256={vis_file_sha}"
    )
    if shm_dir is not None:
        print(f"  shm mirror:          {shm_dir} (SHA-256 verified bit-exact)")
    return manifest


def verify_bundle(
    vis_path: Path,
    raw_tensors: dict[str, tuple[str, list[int], bytes, str]],
    all_names: list[str],
    expected_payload_sha: str,
) -> None:
    with vis_path.open("rb") as f:
        magic = f.read(8)
        if magic != MAGIC:
            raise ValueError(f"Bad magic in {vis_path}: {magic!r}")
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        data_base = 16 + hlen
        meta = hdr.get("__metadata__", {})
        if meta.get("arch") != ARCH:
            raise ValueError(f"Bundle arch mismatch: {meta.get('arch')!r} vs {ARCH!r}")
        if int(meta.get("llm_hidden_dim", -1)) != LLM_HIDDEN_DIM:
            raise ValueError(f"Bundle llm_hidden_dim mismatch: {meta.get('llm_hidden_dim')!r}")
        tmap = hdr["tensors"]
        if len(tmap) != len(all_names):
            raise ValueError(f"Tensor count mismatch: {len(tmap)} vs {len(all_names)}")
        payload_sha = hashlib.sha256()
        for k in all_names:
            info = tmap[k]
            lo, hi = info["data_offsets"]
            f.seek(data_base + lo)
            got = f.read(hi - lo)
            got_sha = hashlib.sha256(got).hexdigest()
            exp_sha = raw_tensors[k][3]
            if got_sha != exp_sha:
                raise ValueError(f"SHA-256 mismatch for {k}: got {got_sha}, expected {exp_sha}")
            payload_sha.update(got)
        if payload_sha.hexdigest() != expected_payload_sha:
            raise ValueError(
                f"Full payload SHA-256 mismatch: got {payload_sha.hexdigest()}, "
                f"expected {expected_payload_sha}"
            )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Extract Mistral 5 (Pixtral 30L) vision bundle from a consolidated HF checkpoint."
    )
    ap.add_argument("--ckpt", required=True, help="HF checkpoint directory (read-only)")
    ap.add_argument("--out-dir", required=True, help="Persistent output directory")
    ap.add_argument("--shm-dir", default="", help="Optional /dev/shm fast mirror (empty to skip)")
    ap.add_argument("--no-verify", action="store_true", help="Skip readback SHA-256 verification")
    args = ap.parse_args()

    extract(
        ckpt_dir=Path(args.ckpt),
        out_dir=Path(args.out_dir),
        shm_dir=Path(args.shm_dir) if args.shm_dir else None,
        verify=not args.no_verify,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
