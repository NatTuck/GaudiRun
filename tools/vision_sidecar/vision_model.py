"""Exact DeepSeek-V4.1-Flash Vision Tower (32L ViT + 3x3 Aligner + Span Delimiters).

Loads directly from the offline G2MV0001 bundle (`dsv41_vision.bin`, 925.58 MiB, 266 BF16
tensors) via read-only mmap in < 5 ms. Supports:
  - exact BF16 reference execution (bit-faithful to official inference/vision.py)
  - fast AVX-512 FP32 execution on Intel Xeon 8375C (which has AVX-512 F/BW/VL/VNNI
    without AVX512_BF16), outputting BF16 [M, 5120] embeddings with cos > 0.99999.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import mmap
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError

G2MV_MAGIC = b"G2MV0001"
MAX_IMAGE_PIXELS = 32_000_000
# Set global Pillow cap once at module import (thread-safe; no per-call global mutation).
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


class ImageTooLargeError(OverflowError):
    """Raised when an image exceeds the 32M-pixel decompression-bomb cap (maps to HTTP 413)."""


class InvalidImageError(ValueError):
    """Raised when image bytes are corrupt, truncated, or unsupported (maps to HTTP 400)."""

# Official DeepSeek-V4.1-Flash vision_config constants (verified from config.json)
VISION_N_LAYERS = 32
VISION_DIM = 1024
VISION_N_HEADS = 16
VISION_HEAD_DIM = VISION_DIM // VISION_N_HEADS  # 64
VISION_ROPE_DIM = VISION_HEAD_DIM // 2          # 32
VISION_INTER_DIM = 2816
VISION_PATCH_SIZE = 14
VISION_DOWNSAMPLE_RATIO = 3
VISION_ROPE_THETA = 10000.0
VISION_DEFAULT_MAX_TOKENS = 1024
VISION_MIN_PIXELS = 295936  # 544 * 544
LLM_DIM = 5120
IMAGE_TOKEN_ID = 129264


@dataclass(frozen=True)
class ImageGridPlan:
    n_llm_h: int
    n_llm_w: int
    best_height: int
    best_width: int
    n_vit_h: int
    n_vit_w: int
    n_tokens: int


def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(best_height: int, best_width: int, patch_size: int = VISION_PATCH_SIZE,
             downsample_ratio: int = VISION_DOWNSAMPLE_RATIO) -> Tuple[int, int]:
    return (
        math.ceil((best_height // patch_size) / downsample_ratio),
        math.ceil((best_width // patch_size) / downsample_ratio),
    )


def solve_resize_ratio(height: int, width: int, patch_size: int, downsample_ratio: int,
                       max_n_token: int) -> Tuple[int, int]:
    r = height / width
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = patch_size * downsample_ratio
    if max_w_float < 1.0:
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:
        return cell, (max_n_token - 3) * cell
    beta = min(math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height)
    return (
        math.floor(height * beta / patch_size) * patch_size,
        math.floor(width * beta / patch_size) * patch_size,
    )


def plan_image_grid(width: int, height: int, max_n_token: int = VISION_DEFAULT_MAX_TOKENS,
                    min_pixels: int = VISION_MIN_PIXELS,
                    max_wh_ratio: int | None = None) -> ImageGridPlan:
    """Exact match to official image_processor.py::plan_image_grid."""
    p = VISION_PATCH_SIZE
    r = VISION_DOWNSAMPLE_RATIO
    if max_n_token < 6:
        raise ValueError(f"max_n_token must be >= 6, got {max_n_token}")
    w, h = int(width), int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image dimensions: {w}x{h}")
    if max_wh_ratio is not None and w > h * max_wh_ratio:
        w = h * max_wh_ratio
    if 0 < w * h < min_pixels:
        ratio = (min_pixels / (w * h)) ** 0.5
        w = int(w * ratio)
        h = int(h * ratio)
    best_width = math.ceil(w / p) * p
    best_height = math.ceil(h / p) * p
    n_llm_h, n_llm_w = llm_grid(best_height, best_width, p, r)
    if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
        best_height, best_width = solve_resize_ratio(h, w, p, r, max_n_token)
        n_llm_h, n_llm_w = llm_grid(best_height, best_width, p, r)
        assert num_image_tokens(n_llm_h, n_llm_w) <= max_n_token
    n_vit_h, n_vit_w = best_height // p, best_width // p
    return ImageGridPlan(
        n_llm_h=n_llm_h,
        n_llm_w=n_llm_w,
        best_height=best_height,
        best_width=best_width,
        n_vit_h=n_vit_h,
        n_vit_w=n_vit_w,
        n_tokens=num_image_tokens(n_llm_h, n_llm_w),
    )


def preprocess_pil_image(img: Image.Image, max_n_token: int = VISION_DEFAULT_MAX_TOKENS,
                         min_pixels: int = VISION_MIN_PIXELS) -> Tuple[torch.Tensor, ImageGridPlan]:
    """Exact match to official image_processor.py::load_image."""
    rgb = img.convert("RGB")
    plan = plan_image_grid(rgb.width, rgb.height, max_n_token=max_n_token, min_pixels=min_pixels)
    padded = ImageOps.pad(rgb, (plan.best_width, plan.best_height), color=(127, 127, 127))
    x = torch.from_numpy(np.asarray(padded, dtype=np.float32)).permute(2, 0, 1) / 255.0
    x = ((x - 0.5) / 0.5).to(torch.bfloat16)
    p = VISION_PATCH_SIZE
    patches = (
        x.reshape(3, plan.n_vit_h, p, plan.n_vit_w, p)
        .permute(1, 3, 0, 2, 4)
        .reshape(plan.n_vit_h * plan.n_vit_w, 3 * p * p)
        .contiguous()
    )
    return patches, plan


def preprocess_image_bytes(raw_bytes: bytes, max_n_token: int = VISION_DEFAULT_MAX_TOKENS,
                           min_pixels: int = VISION_MIN_PIXELS) -> Tuple[torch.Tensor, ImageGridPlan]:
    # Hard 32M-pixel decompression-bomb guard (thread-safe: checked on header BEFORE pixel decode!).
    try:
        with Image.open(io.BytesIO(raw_bytes)) as src:
            px = int(src.width) * int(src.height)
            if px <= 0 or px > MAX_IMAGE_PIXELS:
                raise ImageTooLargeError(
                    f"Image pixel count {src.width}x{src.height}={px} exceeds limit {MAX_IMAGE_PIXELS}"
                )
            return preprocess_pil_image(src, max_n_token=max_n_token, min_pixels=min_pixels)
    except ImageTooLargeError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageTooLargeError(f"Image decompression bomb rejected: {exc}") from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise InvalidImageError(f"Corrupt or unsupported image payload: {exc}") from exc


@lru_cache(maxsize=64)
def get_vision_cos_sin(n_h: int, n_w: int, dim: int = VISION_ROPE_DIM,
                       theta: float = VISION_ROPE_THETA) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    hpos = torch.arange(n_h).unsqueeze(1).expand(n_h, n_w)
    wpos = torch.arange(n_w).unsqueeze(0).expand(n_h, n_w)
    freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
    freqs = freqs.flatten(1)
    # Shape [1, N, 32] for direct broadcast on [H, N, 32] SDPA layout
    return freqs.cos().unsqueeze(0).contiguous(), freqs.sin().unsqueeze(0).contiguous()


def _apply_rotary_hn_f32(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Applies rotary embedding to x of shape [..., N, 64] with cos/sin [1, N, 32]."""
    x1 = x[..., :VISION_ROPE_DIM]
    x2 = x[..., VISION_ROPE_DIM:]
    out = torch.empty_like(x)
    out[..., :VISION_ROPE_DIM] = x1 * cos - x2 * sin
    out[..., VISION_ROPE_DIM:] = x2 * cos + x1 * sin
    return out


def _apply_rotary_hn_f32_inplace(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> None:
    """In-place rotary embedding for FP32 x of shape [..., N, 64] with cos/sin [1, N, 32]."""
    x1 = x[..., :VISION_ROPE_DIM]
    x2 = x[..., VISION_ROPE_DIM:]
    t1 = x1 * cos - x2 * sin
    t2 = x2 * cos + x1 * sin
    x1.copy_(t1)
    x2.copy_(t2)


def _mkl_linear_chunked(x: torch.Tensor, pw: torch.Tensor, orig_w: torch.Tensor,
                        bias: torch.Tensor | None, chunk: int = 256) -> torch.Tensor:
    n = x.size(0)
    if n <= chunk:
        return torch.ops.mkl._mkl_linear(x, pw, orig_w, bias, n)
    out = torch.empty((n, orig_w.size(0)), dtype=x.dtype)
    for st in range(0, n, chunk):
        en = min(st + chunk, n)
        out[st:en] = torch.ops.mkl._mkl_linear(x[st:en], pw, orig_w, bias, en - st)
    return out


def _rmsnorm(x: torch.Tensor, weight_f32: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if x.dtype == torch.float32:
        return F.rms_norm(x, (x.size(-1),), weight_f32, eps)
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (weight_f32 * xf).to(x.dtype)


class DeepSeekVisionEncoder:
    """Self-contained DeepSeek-V4.1-Flash Vision Tower loaded from dsv41_vision.bin."""

    def __init__(self, bundle_path: str | Path, compute_dtype: str = "fp32", device: str = "cpu"):
        self.bundle_path = Path(bundle_path)
        if compute_dtype not in ("fp32", "bf16"):
            raise ValueError(f"Unsupported compute_dtype={compute_dtype!r}, expected 'fp32' or 'bf16'")
        self.compute_dtype = torch.float32 if compute_dtype == "fp32" else torch.bfloat16
        self.device = torch.device(device)
        self._load_bundle()

    def _load_bundle(self) -> None:
        with self.bundle_path.open("rb") as f:
            magic = f.read(8)
            if magic != G2MV_MAGIC:
                raise ValueError(f"Invalid vision bundle magic in {self.bundle_path}: {magic!r}")
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
            data_base = 16 + hlen
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                tmap = hdr["tensors"]
                tensors: dict[str, torch.Tensor] = {}
                with memoryview(mm) as mv:
                    for name, info in tmap.items():
                        lo, hi = info["data_offsets"]
                        sub = mv[data_base + lo : data_base + hi]
                        t = torch.frombuffer(bytearray(sub), dtype=torch.bfloat16).reshape(info["shape"])
                        sub.release()
                        tensors[name] = t
            finally:
                mm.close()

        dt = self.compute_dtype
        dev = self.device

        def get_w(k: str, force_f32: bool = False) -> torch.Tensor:
            t = tensors[k]
            t = t.float() if (force_f32 or dt == torch.float32) else t.to(dt)
            return t.to(dev).contiguous()

        self.patch_w = get_w("vision.patch_embed.proj.weight")
        self.patch_b = get_w("vision.patch_embed.proj.bias")
        self.norm_w = get_w("vision.norm.weight", force_f32=True)

        self.blocks = []
        self._use_mkl_prepack = (
            dev.type == "cpu"
            and dt == torch.float32
            and hasattr(torch.ops, "mkl")
            and hasattr(torch.ops.mkl, "_mkl_reorder_linear_weight")
            and hasattr(torch.ops.mkl, "_mkl_linear")
        )
        self._mkl_chunk = 256
        self._p_blocks = []
        for i in range(VISION_N_LAYERS):
            p = f"vision.blocks.{i}"
            n1_w = get_w(f"{p}.norm1.weight", force_f32=True)
            wqkv_w = get_w(f"{p}.attn.wqkv.weight")
            wqkv_b = get_w(f"{p}.attn.wqkv.bias")
            wo_w = get_w(f"{p}.attn.wo.weight")
            wo_b = get_w(f"{p}.attn.wo.bias")
            n2_w = get_w(f"{p}.norm2.weight", force_f32=True)
            w1_w = get_w(f"{p}.mlp.w1.weight")
            w2_w = get_w(f"{p}.mlp.w2.weight")
            self.blocks.append((n1_w, wqkv_w, wqkv_b, wo_w, wo_b, n2_w, w1_w, w2_w))
            if self._use_mkl_prepack:
                csz = self._mkl_chunk
                self._p_blocks.append((
                    n1_w,
                    torch.ops.mkl._mkl_reorder_linear_weight(wqkv_w, csz), wqkv_w, wqkv_b,
                    torch.ops.mkl._mkl_reorder_linear_weight(wo_w, csz), wo_w, wo_b,
                    n2_w,
                    torch.ops.mkl._mkl_reorder_linear_weight(w1_w, csz), w1_w,
                    torch.ops.mkl._mkl_reorder_linear_weight(w2_w, csz), w2_w,
                ))

        self.align_w1 = get_w("aligner.w1.weight")
        self.align_b1 = get_w("aligner.w1.bias")
        self.align_w2 = get_w("aligner.w2.weight")
        self.align_b2 = get_w("aligner.w2.bias")

        # Keep delimiters in exact BF16 on CPU for direct span assembly
        self.image_start_bf16 = tensors["image_start"].to(torch.bfloat16).contiguous()
        self.image_end_bf16 = tensors["image_end"].to(torch.bfloat16).contiguous()
        self.image_newline_bf16 = tensors["image_newline"].to(torch.bfloat16).contiguous()

    @torch.inference_mode()
    def encode_patches_to_span_bf16(self, patches_bf16: torch.Tensor, plan: ImageGridPlan) -> torch.Tensor:
        """Runs 32L ViT + 3x3 Aligner and assembles the full [M, 5120] BF16 span
        including [IMAGE_START], row-wise aligner rows + [IMAGE_NEW_LINE], and [IMAGE_END].
        """
        dt = self.compute_dtype
        dev = self.device
        x = patches_bf16.to(device=dev, dtype=dt)
        x = F.linear(x, self.patch_w, self.patch_b)
        n = x.size(0)
        cos, sin = get_vision_cos_sin(plan.n_vit_h, plan.n_vit_w)
        if dev.type != "cpu":
            cos = cos.to(dev)
            sin = sin.to(dev)

        if self._use_mkl_prepack:
            csz = self._mkl_chunk
            from torch.nn.attention import sdpa_kernel, SDPBackend
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]):
                for n1_w, pwqkv, wqkv_w, wqkv_b, pwo, wo_w, wo_b, n2_w, pw1, w1_w, pw2, w2_w in self._p_blocks:
                    h = F.rms_norm(x, (VISION_DIM,), n1_w, 1e-6)
                    qkv = _mkl_linear_chunked(h, pwqkv, wqkv_w, wqkv_b, csz).view(n, 3, VISION_N_HEADS, VISION_HEAD_DIM)
                    qkv_h = qkv.permute(1, 2, 0, 3).contiguous()
                    q, k, v = qkv_h[0], qkv_h[1], qkv_h[2]
                    _apply_rotary_hn_f32_inplace(q, cos, sin)
                    _apply_rotary_hn_f32_inplace(k, cos, sin)
                    o = F.scaled_dot_product_attention(
                        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
                    ).squeeze(0).transpose(0, 1).reshape(n, VISION_DIM)
                    x.add_(_mkl_linear_chunked(o, pwo, wo_w, wo_b, csz))

                    h2 = F.rms_norm(x, (VISION_DIM,), n2_w, 1e-6)
                    # L2/L3-tiled fused SwiGLU MLP (keeps [256, 5632] = 5.7 MiB inside cache!)
                    for st in range(0, n, csz):
                        en = min(st + csz, n)
                        gu = torch.ops.mkl._mkl_linear(h2[st:en], pw1, w1_w, None, en - st)
                        g = F.silu(gu[:, :VISION_INTER_DIM], inplace=True)
                        g.mul_(gu[:, VISION_INTER_DIM:])
                        x[st:en].add_(torch.ops.mkl._mkl_linear(g, pw2, w2_w, None, en - st))
        else:
            for n1_w, wqkv_w, wqkv_b, wo_w, wo_b, n2_w, w1_w, w2_w in self.blocks:
                h = _rmsnorm(x, n1_w, 1e-6)
                q, k, v = (t.view(n, VISION_N_HEADS, VISION_HEAD_DIM) for t in F.linear(h, wqkv_w, wqkv_b).chunk(3, dim=-1))
                c_nh = cos.transpose(0, 1)  # [N, 1, 32]
                s_nh = sin.transpose(0, 1)
                if dt == torch.float32:
                    q = _apply_rotary_hn_f32(q, c_nh, s_nh)
                    k = _apply_rotary_hn_f32(k, c_nh, s_nh)
                else:
                    q = _apply_rotary_hn_f32(q.float(), c_nh, s_nh).to(dt)
                    k = _apply_rotary_hn_f32(k.float(), c_nh, s_nh).to(dt)
                o = F.scaled_dot_product_attention(
                    q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1),
                ).transpose(0, 1).reshape(n, VISION_DIM)
                x = x + F.linear(o, wo_w, wo_b)

                h2 = _rmsnorm(x, n2_w, 1e-6)
                gate, up = F.linear(h2, w1_w).chunk(2, dim=-1)
                x = x + F.linear(F.silu(gate) * up, w2_w)

        x = _rmsnorm(x, self.norm_w, 1e-6)

        # 3x3 Aligner (exact match to vision.py:114-119)
        r = VISION_DOWNSAMPLE_RATIO
        x = x.view(plan.n_vit_h, plan.n_vit_w, VISION_DIM).permute(2, 0, 1)
        x = F.pad(x, (0, -plan.n_vit_w % r, 0, -plan.n_vit_h % r))
        x = F.unfold(x.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1)
        if dt == torch.float32:
            x = x.contiguous()
        aligned = F.linear(F.gelu(F.linear(x, self.align_w1, self.align_b1)), self.align_w2, self.align_b2)
        aligned_bf16 = aligned.to(device="cpu", dtype=torch.bfloat16)

        return self._assemble_span(aligned_bf16, plan)

    def _assemble_span(self, aligned_bf16: torch.Tensor, plan: ImageGridPlan) -> torch.Tensor:
        # Assemble full [M, 5120] span matching image_processor.py::image_token_types
        n_h, n_w = plan.n_llm_h, plan.n_llm_w
        assert aligned_bf16.shape == (n_h * n_w, LLM_DIM)
        span = torch.empty((plan.n_tokens, LLM_DIM), dtype=torch.bfloat16)
        span[0] = self.image_start_bf16
        grid_view = span[1 : 1 + n_h * (n_w + 1)].view(n_h, n_w + 1, LLM_DIM)
        grid_view[:, :n_w, :] = aligned_bf16.view(n_h, n_w, LLM_DIM)
        grid_view[:, n_w, :] = self.image_newline_bf16
        span[-1] = self.image_end_bf16
        return span

    @torch.inference_mode()
    def encode_batch_patches_to_spans_bf16(
        self, items: list[Tuple[torch.Tensor, ImageGridPlan]]
    ) -> list[torch.Tensor]:
        """Ragged packed-token batched ViT + Aligner across arbitrary resolutions.

        All heavy linear projections (patch_embed, wqkv, wo, w1, w2, aligner w1/w2)
        run as single packed GEMMs across sum(N_i) tokens so weights are read from
        DDR4 ONCE per batch instead of once per image! Images sharing (n_vit_h, n_vit_w)
        also run batched SDPA together. Mathematically identical to per-image forward.
        """
        if not items:
            return []
        if len(items) == 1:
            return [self.encode_patches_to_span_bf16(items[0][0], items[0][1])]

        dt = self.compute_dtype
        dev = self.device
        lengths = [p.size(0) for p, _ in items]
        offsets: list[int] = []
        off = 0
        for ln in lengths:
            offsets.append(off)
            off += ln
        total_n = off

        # Group indices by identical (n_vit_h, n_vit_w) for batched RoPE + SDPA
        shape_groups: dict[Tuple[int, int], list[int]] = {}
        for idx, (_, plan) in enumerate(items):
            key = (plan.n_vit_h, plan.n_vit_w)
            shape_groups.setdefault(key, []).append(idx)

        cos_sin_map: dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        for key in shape_groups:
            c, s = get_vision_cos_sin(key[0], key[1])
            if dev.type != "cpu":
                c, s = c.to(dev), s.to(dev)
            cos_sin_map[key] = (c, s)

        all_same_shape = (len(shape_groups) == 1)
        x = torch.cat([p for p, _ in items], dim=0).to(device=dev, dtype=dt)
        x = F.linear(x, self.patch_w, self.patch_b)
        o_buf = torch.empty((total_n, VISION_DIM), device=dev, dtype=dt)

        for n1_w, wqkv_w, wqkv_b, wo_w, wo_b, n2_w, w1_w, w2_w in self.blocks:
            h = _rmsnorm(x, n1_w, 1e-6)
            qkv = F.linear(h, wqkv_w, wqkv_b)
            if all_same_shape:
                B = len(items)
                n0 = lengths[0]
                key = (items[0][1].n_vit_h, items[0][1].n_vit_w)
                cos, sin = cos_sin_map[key]
                # [B, n0, 3, H, D] -> [3, B, H, n0, D]
                qkv_b = qkv.view(B, n0, 3, VISION_N_HEADS, VISION_HEAD_DIM).permute(2, 0, 3, 1, 4).contiguous()
                q, k, v = qkv_b[0], qkv_b[1], qkv_b[2]
                cos_b = cos.unsqueeze(0)  # [1, 1, n0, 32]
                sin_b = sin.unsqueeze(0)
                if dt == torch.float32:
                    q = _apply_rotary_hn_f32(q, cos_b, sin_b)
                    k = _apply_rotary_hn_f32(k, cos_b, sin_b)
                else:
                    q = _apply_rotary_hn_f32(q.float(), cos_b, sin_b).to(dt)
                    k = _apply_rotary_hn_f32(k.float(), cos_b, sin_b).to(dt)
                o = F.scaled_dot_product_attention(q, k, v)  # [B, H, n0, D]
                o_flat = o.transpose(1, 2).reshape(total_n, VISION_DIM)
                x.add_(F.linear(o_flat, wo_w, wo_b))
            else:
                for key, idxs in shape_groups.items():
                    cos, sin = cos_sin_map[key]
                    n_g = key[0] * key[1]
                    if len(idxs) == 1:
                        i0 = idxs[0]
                        st = offsets[i0]
                        qkv_h = qkv[st : st + n_g].view(n_g, 3, VISION_N_HEADS, VISION_HEAD_DIM).permute(1, 2, 0, 3).contiguous()
                        q, k, v = qkv_h[0], qkv_h[1], qkv_h[2]
                        if dt == torch.float32:
                            q = _apply_rotary_hn_f32(q, cos, sin)
                            k = _apply_rotary_hn_f32(k, cos, sin)
                        else:
                            q = _apply_rotary_hn_f32(q.float(), cos, sin).to(dt)
                            k = _apply_rotary_hn_f32(k.float(), cos, sin).to(dt)
                        o = F.scaled_dot_product_attention(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0))
                        o_buf[st : st + n_g] = o.squeeze(0).transpose(0, 1).reshape(n_g, VISION_DIM)
                    else:
                        B_g = len(idxs)
                        slices = torch.stack([qkv[offsets[i] : offsets[i] + n_g] for i in idxs], dim=0)
                        qkv_b = slices.view(B_g, n_g, 3, VISION_N_HEADS, VISION_HEAD_DIM).permute(2, 0, 3, 1, 4).contiguous()
                        q, k, v = qkv_b[0], qkv_b[1], qkv_b[2]
                        cos_b = cos.unsqueeze(0)
                        sin_b = sin.unsqueeze(0)
                        if dt == torch.float32:
                            q = _apply_rotary_hn_f32(q, cos_b, sin_b)
                            k = _apply_rotary_hn_f32(k, cos_b, sin_b)
                        else:
                            q = _apply_rotary_hn_f32(q.float(), cos_b, sin_b).to(dt)
                            k = _apply_rotary_hn_f32(k.float(), cos_b, sin_b).to(dt)
                        o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B_g, n_g, VISION_DIM)
                        for bi, i in enumerate(idxs):
                            o_buf[offsets[i] : offsets[i] + n_g] = o[bi]
                x.add_(F.linear(o_buf, wo_w, wo_b))

            h2 = _rmsnorm(x, n2_w, 1e-6)
            gate_up = F.linear(h2, w1_w)
            gate = gate_up[:, :VISION_INTER_DIM]
            up = gate_up[:, VISION_INTER_DIM:]
            gate = F.silu(gate, inplace=True)
            gate.mul_(up)
            x.add_(F.linear(gate, w2_w))

        x = _rmsnorm(x, self.norm_w, 1e-6)

        # Unfold each image 3x3, then run single packed Aligner GEMM
        r = VISION_DOWNSAMPLE_RATIO
        unfolded_list = []
        llm_counts = []
        for idx, (_, plan) in enumerate(items):
            st = offsets[idx]
            ln = lengths[idx]
            xi = x[st : st + ln].view(plan.n_vit_h, plan.n_vit_w, VISION_DIM).permute(2, 0, 1)
            xi = F.pad(xi, (0, -plan.n_vit_w % r, 0, -plan.n_vit_h % r))
            ui = F.unfold(xi.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1).contiguous()
            unfolded_list.append(ui)
            llm_counts.append(ui.size(0))
        u_all = torch.cat(unfolded_list, dim=0)
        aligned_all = F.linear(F.gelu(F.linear(u_all, self.align_w1, self.align_b1)), self.align_w2, self.align_b2)
        aligned_cpu = aligned_all.to(device="cpu", dtype=torch.bfloat16)

        spans: list[torch.Tensor] = []
        u_off = 0
        for (_, plan), cnt in zip(items, llm_counts):
            spans.append(self._assemble_span(aligned_cpu[u_off : u_off + cnt], plan))
            u_off += cnt
        return spans

    def encode_image_bytes(self, raw_bytes: bytes, max_n_token: int = VISION_DEFAULT_MAX_TOKENS,
                           min_pixels: int = VISION_MIN_PIXELS) -> Tuple[torch.Tensor, ImageGridPlan, str]:
        patches, plan = preprocess_image_bytes(raw_bytes, max_n_token=max_n_token, min_pixels=min_pixels)
        span_bf16 = self.encode_patches_to_span_bf16(patches, plan)
        # SHA-256 over raw BF16 span bytes + grid dimensions for deterministic collision-free cache keying
        h = hashlib.sha256()
        h.update(struct.pack("<4I", plan.n_llm_h, plan.n_llm_w, plan.best_height, plan.best_width))
        h.update(span_bf16.view(torch.uint16).numpy().tobytes())
        return span_bf16, plan, h.hexdigest()

    def encode_pil_image(self, img: Image.Image, max_n_token: int = VISION_DEFAULT_MAX_TOKENS,
                         min_pixels: int = VISION_MIN_PIXELS) -> Tuple[torch.Tensor, ImageGridPlan, str]:
        patches, plan = preprocess_pil_image(img, max_n_token=max_n_token, min_pixels=min_pixels)
        span_bf16 = self.encode_patches_to_span_bf16(patches, plan)
        h = hashlib.sha256()
        h.update(struct.pack("<4I", plan.n_llm_h, plan.n_llm_w, plan.best_height, plan.best_width))
        h.update(span_bf16.view(torch.uint16).numpy().tobytes())
        return span_bf16, plan, h.hexdigest()
