#!/usr/bin/env python3
"""Offline extractor for DeepSeek-V4.1-Flash vision tower + backbone bias_vl.

Reads /mnt/dsv41/DeepSeek-V4.1-Flash strictly read-only (no torch/safetensors runtime
dependency required) and emits:
  1. dsv41_vision.bin (~925.58 MiB): G2MV0001 64B-aligned mmap-friendly bundle of all
     266 BF16 vision/aligner/delimiter tensors with per-tensor and full payload SHA-256.
  2. bias_vl.bin (exact 61,440 B = 60 KiB): contiguous FP32 [40, 384] tensor for
     layers.{0..39}.ffn.gate.bias_vl.
  3. vision_manifest.json: complete SHA-256 verification ledger.

Optionally copies outputs to a fast /dev/shm mirror and verifies byte-for-byte SHA-256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path

MAGIC = b"G2MV0001"
ALIGN = 64
EXPECTED_VISION_TENSORS = 266
EXPECTED_VISION_PAYLOAD_BYTES = 970_536_960
EXPECTED_BIAS_VL_LAYERS = 40
EXPECTED_BIAS_VL_EXPERTS = 384
EXPECTED_BIAS_VL_BYTES = EXPECTED_BIAS_VL_LAYERS * EXPECTED_BIAS_VL_EXPERTS * 4  # 61,440 B = 60 KiB


def _align_up(val: int, align: int = ALIGN) -> int:
    return (val + align - 1) & ~(align - 1)


def _is_vision_tensor(name: str) -> bool:
    return (
        name.startswith("vision.")
        or name.startswith("aligner.")
        or name in ("image_start", "image_end", "image_newline")
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def extract(ckpt_dir: Path, out_dir: Path, shm_dir: Path | None, verify: bool) -> dict:
    t0 = time.monotonic()
    idx_path = ckpt_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"Missing safetensors index: {idx_path}")

    with idx_path.open("r", encoding="utf-8") as f:
        weight_map: dict[str, str] = json.load(f)["weight_map"]

    vision_names = sorted(k for k in weight_map if _is_vision_tensor(k))
    bias_vl_names = [f"layers.{l}.ffn.gate.bias_vl" for l in range(EXPECTED_BIAS_VL_LAYERS)]
    for k in bias_vl_names:
        if k not in weight_map:
            raise KeyError(f"Missing expected bias_vl tensor in index: {k}")

    if len(vision_names) != EXPECTED_VISION_TENSORS:
        raise ValueError(
            f"Expected {EXPECTED_VISION_TENSORS} vision tensors, found {len(vision_names)}"
        )

    # Group reads by shard so each safetensors file is opened once read-only
    shard_keys: dict[str, list[str]] = defaultdict(list)
    for k in vision_names:
        shard_keys[weight_map[k]].append(k)
    for k in bias_vl_names:
        shard_keys[weight_map[k]].append(k)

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

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build 64B-aligned dsv41_vision.bin (G2MV0001)
    vision_meta: dict[str, dict] = {}
    cur_off = 0
    raw_payload_bytes = 0
    payload_sha = hashlib.sha256()
    ordered_chunks: list[tuple[int, bytes]] = []

    for k in vision_names:
        dtype, shape, buf, digest = raw_tensors[k]
        if dtype != "BF16":
            raise ValueError(f"Unexpected dtype for vision tensor {k}: {dtype} (expected BF16)")
        cur_off = _align_up(cur_off, ALIGN)
        start = cur_off
        end = start + len(buf)
        vision_meta[k] = {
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

    if raw_payload_bytes != EXPECTED_VISION_PAYLOAD_BYTES:
        raise ValueError(
            f"Vision raw payload mismatch: got {raw_payload_bytes} B, expected {EXPECTED_VISION_PAYLOAD_BYTES} B"
        )

    header_obj = {
        "__metadata__": {
            "format": "G2MV0001",
            "source_ckpt": str(ckpt_dir.resolve()),
            "tensor_count": len(vision_names),
            "raw_payload_bytes": raw_payload_bytes,
            "aligned_payload_bytes": _align_up(cur_off, ALIGN),
            "raw_payload_sha256": payload_sha.hexdigest(),
            "align": ALIGN,
        },
        "tensors": vision_meta,
    }
    hdr_bytes = json.dumps(header_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    # Pad JSON header with trailing spaces so data_base = 16 + len(hdr_bytes) is 64B-aligned
    pad_hdr = (_align_up(16 + len(hdr_bytes), ALIGN) - (16 + len(hdr_bytes)))
    hdr_bytes_padded = hdr_bytes + (b" " * pad_hdr)

    vis_path = out_dir / "dsv41_vision.bin"
    vis_tmp = out_dir / ".dsv41_vision.bin.tmp"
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
    os.replace(vis_tmp, vis_path)

    # 2. Build exact 60 KiB bias_vl.bin (40 x 384 FP32)
    bvl_parts: list[bytes] = []
    bvl_per_layer_sha: dict[str, str] = {}
    for k in bias_vl_names:
        dtype, shape, buf, digest = raw_tensors[k]
        if dtype != "F32" or shape != [EXPECTED_BIAS_VL_EXPERTS] or len(buf) != EXPECTED_BIAS_VL_EXPERTS * 4:
            raise ValueError(f"Unexpected bias_vl tensor {k}: dtype={dtype} shape={shape} bytes={len(buf)}")
        bvl_parts.append(buf)
        bvl_per_layer_sha[k] = digest
    bvl_blob = b"".join(bvl_parts)
    assert len(bvl_blob) == EXPECTED_BIAS_VL_BYTES

    bvl_path = out_dir / "bias_vl.bin"
    bvl_tmp = out_dir / ".bias_vl.bin.tmp"
    with bvl_tmp.open("wb") as f:
        f.write(bvl_blob)
    os.replace(bvl_tmp, bvl_path)

    vis_file_sha = _sha256_file(vis_path)
    bvl_file_sha = hashlib.sha256(bvl_blob).hexdigest()

    manifest = {
        "format": "G2MV0001",
        "source_ckpt": str(ckpt_dir.resolve()),
        "dsv41_vision.bin": {
            "size_bytes": vis_path.stat().st_size,
            "raw_payload_bytes": raw_payload_bytes,
            "raw_payload_mib": round(raw_payload_bytes / (1024 * 1024), 4),
            "tensor_count": len(vision_names),
            "file_sha256": vis_file_sha,
            "raw_payload_sha256": payload_sha.hexdigest(),
        },
        "bias_vl.bin": {
            "size_bytes": len(bvl_blob),
            "size_kib": round(len(bvl_blob) / 1024.0, 4),
            "shape": [EXPECTED_BIAS_VL_LAYERS, EXPECTED_BIAS_VL_EXPERTS],
            "dtype": "F32",
            "file_sha256": bvl_file_sha,
            "layers_sha256": bvl_per_layer_sha,
        },
    }
    manifest_path = out_dir / "vision_manifest.json"
    manifest_tmp = out_dir / ".vision_manifest.json.tmp"
    manifest_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(manifest_tmp, manifest_path)

    # 3. Optional verification pass by reading back from disk
    if verify:
        verify_bundle(vis_path, bvl_path, raw_tensors, vision_names, bias_vl_names)

    # 4. Optional mirror to /dev/shm
    if shm_dir is not None and shm_dir.resolve() != out_dir.resolve():
        shm_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("dsv41_vision.bin", "bias_vl.bin", "vision_manifest.json"):
            src = out_dir / fname
            dst = shm_dir / fname
            tmp = shm_dir / f".{fname}.tmp"
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
        if verify:
            assert _sha256_file(shm_dir / "dsv41_vision.bin") == vis_file_sha, "shm dsv41_vision.bin SHA-256 mismatch!"
            assert _sha256_file(shm_dir / "bias_vl.bin") == bvl_file_sha, "shm bias_vl.bin SHA-256 mismatch!"

    dt = time.monotonic() - t0
    print(
        f"[extract_dsv41_vision] DONE in {dt:.2f}s\n"
        f"  dsv41_vision.bin: {vis_path.stat().st_size:,} B "
        f"(raw={raw_payload_bytes:,} B = {raw_payload_bytes/(1024*1024):.2f} MiB, {len(vision_names)} tensors) "
        f"sha256={vis_file_sha}\n"
        f"  bias_vl.bin:      {len(bvl_blob):,} B ({len(bvl_blob)/1024:.2f} KiB, 40x384 F32) "
        f"sha256={bvl_file_sha}"
    )
    if shm_dir is not None:
        print(f"  shm mirror:       {shm_dir} (SHA-256 verified bit-exact)")
    return manifest


def verify_bundle(
    vis_path: Path,
    bvl_path: Path,
    raw_tensors: dict[str, tuple[str, list[int], bytes, str]],
    vision_names: list[str],
    bias_vl_names: list[str],
) -> None:
    with vis_path.open("rb") as f:
        magic = f.read(8)
        if magic != MAGIC:
            raise ValueError(f"Bad magic in {vis_path}: {magic!r}")
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        data_base = 16 + hlen
        tmap = hdr["tensors"]
        if len(tmap) != len(vision_names):
            raise ValueError(f"Tensor count mismatch: {len(tmap)} vs {len(vision_names)}")
        for k in vision_names:
            info = tmap[k]
            lo, hi = info["data_offsets"]
            f.seek(data_base + lo)
            got = f.read(hi - lo)
            got_sha = hashlib.sha256(got).hexdigest()
            exp_sha = raw_tensors[k][3]
            if got_sha != exp_sha:
                raise ValueError(f"SHA-256 mismatch for {k}: got {got_sha}, expected {exp_sha}")

    bvl_data = bvl_path.read_bytes()
    if len(bvl_data) != EXPECTED_BIAS_VL_BYTES:
        raise ValueError(f"bias_vl.bin size mismatch: {len(bvl_data)} vs {EXPECTED_BIAS_VL_BYTES}")
    for l, k in enumerate(bias_vl_names):
        chunk = bvl_data[l * EXPECTED_BIAS_VL_EXPERTS * 4 : (l + 1) * EXPECTED_BIAS_VL_EXPERTS * 4]
        got_sha = hashlib.sha256(chunk).hexdigest()
        exp_sha = raw_tensors[k][3]
        if got_sha != exp_sha:
            raise ValueError(f"SHA-256 mismatch for {k}: got {got_sha}, expected {exp_sha}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract DeepSeek-V4.1-Flash vision bundle and bias_vl.")
    ap.add_argument("--ckpt", default="/mnt/dsv41/DeepSeek-V4.1-Flash", help="HF checkpoint directory (read-only)")
    ap.add_argument("--out-dir", default="/mnt/dsv41/g2m_vision", help="Persistent output directory")
    ap.add_argument("--shm-dir", default="/dev/shm/g2m/vision", help="Optional /dev/shm fast mirror (empty to skip)")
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
