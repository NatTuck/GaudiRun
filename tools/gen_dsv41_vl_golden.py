#!/usr/bin/env python3
"""Generate 3 official VL Golden Logits reference cases for DeepSeek-V4.1-Flash (Phase 9A-M0).

Uses the exact official MIT reference implementation from /mnt/dsv41/DeepSeek-V4.1-Flash:
  - encoding/encoding.py (Harmony chat template)
  - inference/image_processor.py (plan_image_grid, ImageOps.pad, normalization, token_types)
  - inference/vision.py (32L ViT + 3x3 Aligner)
  - inference/engram.py (NgramHashState with DEAD=-1 for image spans)
  - exact streaming 40L backbone math with bias_vl on image_mask & Engram gate shutoff on image_mask

Produces 3 deterministic cases in --out-dir (and optional --shm-dir mirror):
  1. geom_count:   geometric shapes & color counting (3 red circles, 2 blue squares)
  2. ocr_digits:   high-contrast OCR digits ("73942" / "849201")
  3. mid_turn_img: multi-turn conversation inserting an image at start_pos > 256 (cross-chunk boundary!)

Also verifies bit-exact equality (max_abs_diff == 0.0) between dsv41_vision.bin and raw safetensors.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import math
import os
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools" / "vision_sidecar"))
from vision_model import DeepSeekVisionEncoder, preprocess_image_bytes  # noqa: E402


# ---------- Exact FP8/FP4 helpers matching tools/dsv41_golden_oracle.py ----------
FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
_FP4_BYTE_LUT = torch.stack(
    [FP4_LUT[torch.arange(256) & 0x0F], FP4_LUT[(torch.arange(256) >> 4) & 0x0F]],
    dim=-1,
).contiguous()


def _build_e4m3fn_lut() -> torch.Tensor:
    vals = []
    for code in range(256):
        s = -1.0 if (code & 0x80) else 1.0
        e = (code >> 3) & 0x0F
        m = code & 0x07
        if e == 15 and m == 7:
            vals.append(float("nan"))
        elif e == 0:
            vals.append(s * (m / 8.0) * (2.0 ** -6))
        else:
            vals.append(s * (1.0 + m / 8.0) * (2.0 ** (e - 7)))
    return torch.tensor(vals, dtype=torch.float32)


_E4M3FN_LUT = _build_e4m3fn_lut()


def e8m0_to_f32(u8: torch.Tensor) -> torch.Tensor:
    return (u8.to(torch.int32) << 23).view(torch.float32)


def e4m3fn_to_f32(u8: torch.Tensor) -> torch.Tensor:
    return _E4M3FN_LUT[u8.to(torch.int64)]


def dequant_fp8_block32(w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    N, K = w_u8.shape
    w = e4m3fn_to_f32(w_u8).view(N // 32, 32, K // 32, 32)
    s = e8m0_to_f32(s_u8).view(N // 32, 1, K // 32, 1)
    return (w * s).reshape(N, K)


def dequant_fp4_block32(w_i8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    N, Kh = w_i8.shape
    K = Kh * 2
    w = _FP4_BYTE_LUT[w_i8.view(torch.uint8).int()].view(N, K // 32, 32)
    s = e8m0_to_f32(s_u8).unsqueeze(-1)
    return (w * s).reshape(N, K)


def act_quant_fp8_block32_sim(x_bf16: torch.Tensor) -> torch.Tensor:
    orig = x_bf16.shape
    N = orig[-1]
    z = x_bf16.float().reshape(-1, N // 32, 32)
    amax = z.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
    raw = amax / 448.0
    bits = raw.view(torch.int32)
    exp = ((bits >> 23) & 0xFF) - 127
    man = bits & ((1 << 23) - 1)
    exp = exp + (man != 0).to(torch.int32)
    scale = ((exp + 127).clamp(1, 254) << 23).view(torch.float32)
    q = (z / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * scale).to(torch.bfloat16).reshape(orig)


def act_quant_fp4_sim(x_bf16: torch.Tensor, block_size: int, use_e4m3_scale: bool) -> torch.Tensor:
    orig = x_bf16.shape
    N = orig[-1]
    z = x_bf16.float().reshape(-1, N // block_size, block_size)
    amax = z.abs().amax(dim=-1, keepdim=True)
    if use_e4m3_scale:
        amax = amax.clamp(min=6.0 * (2.0 ** -9))
        scale = (amax / 6.0).to(torch.float8_e4m3fn).float()
    else:
        amax = amax.clamp(min=6.0 * (2.0 ** -126))
        raw = amax / 6.0
        bits = raw.view(torch.int32)
        exp = ((bits >> 23) & 0xFF) - 127
        man = bits & ((1 << 23) - 1)
        exp = exp + (man != 0).to(torch.int32)
        scale = ((exp + 127).clamp(1, 254) << 23).view(torch.float32)
    q_in = (z / scale).clamp(-6.0, 6.0)
    pos_vals = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
    sign = torch.where(q_in < 0, -1.0, 1.0)
    aq = q_in.abs().unsqueeze(-1)
    diff = (aq - pos_vals).abs()
    tie_bias = torch.tensor([0, 1e-7, 0, 1e-7, 0, 1e-7, 0, 1e-7], dtype=torch.float32)
    idx = (diff + tie_bias).argmin(dim=-1)
    q_val = sign * pos_vals[idx]
    return (q_val * scale).to(torch.bfloat16).reshape(orig)


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (w.float() * (xf * r)).to(x.dtype)


def precompute_freqs_cis(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow):
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        def corrected_dim(rot):
            return dim * math.log(original_seq_len / (rot * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1.0 - ramp
        freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    freqs = torch.outer(torch.arange(seqlen, dtype=torch.float32), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rope(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    y = x.clone()
    xc = torch.view_as_complex(y.float().unflatten(-1, (-1, 2)))
    fc = freqs_cis.conj() if inverse else freqs_cis
    fc = fc.view(1, xc.size(1), xc.size(-1)) if xc.ndim == 3 else fc.view(1, xc.size(1), 1, xc.size(-1))
    return torch.view_as_real(xc * fc).flatten(-2).to(x.dtype)


def hc_split_sinkhorn_cpu(mixes, hc_scale, hc_base, hc_mult=4, iters=20, eps=1e-6):
    pre = torch.sigmoid(mixes[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
    post = 2.0 * torch.sigmoid(mixes[..., hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult])
    comb = mixes[..., 2 * hc_mult :].unflatten(-1, (hc_mult, hc_mult)) * hc_scale[2] + hc_base[2 * hc_mult :].view(hc_mult, hc_mult)
    comb = F.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def sparse_attn_cpu(q, kv, attn_sink, topk_idxs, scale):
    B, S, H, D = q.shape
    qf = q[0].float()
    kvf = kv[0].float()
    idxs = topk_idxs[0]
    sink_f = attn_sink.float().unsqueeze(-1)
    out = torch.zeros(S, H, D, dtype=torch.float32)

    def _run_range(s0: int, s1: int):
        for s in range(s0, s1):
            valid = idxs[s] >= 0
            v_idx = idxs[s][valid].long()
            if v_idx.numel() == 0:
                continue
            k_sel = kvf[v_idx]
            scores = (qf[s] @ k_sel.T) * scale
            m = scores.max(dim=-1, keepdim=True).values.clamp(min=-1e30)
            p = torch.exp(scores - m)
            denom = p.sum(dim=-1, keepdim=True) + torch.exp(sink_f - m)
            out[s] = (p @ k_sel) / denom

    if S > 32:
        chunk = max(1, (S + 15) // 16)
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            futs = [ex.submit(_run_range, s0, min(S, s0 + chunk)) for s0 in range(0, S, chunk)]
            for fut in futs:
                fut.result()
    else:
        _run_range(0, S)
    return out.unsqueeze(0).to(torch.bfloat16)


def select_candidate_blocks_cpu(logits, compress_lens, topk_blocks, block_size):
    width = logits.size(-1)
    pad = (-width) % block_size
    scores = F.pad(logits, (0, pad), value=-float("inf"))
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks) == last, float("inf"))
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -float("inf"))
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


class ShardReader:
    def __init__(self, ckpt_dir: str):
        self.ckpt_dir = ckpt_dir
        with open(os.path.join(ckpt_dir, "model.safetensors.index.json")) as f:
            self.wm = json.load(f)["weight_map"]
        self.cur_fn = None
        self.cur_fp = None

    def _open(self, fn: str):
        if self.cur_fn != fn:
            self.cur_fp = safe_open(os.path.join(self.ckpt_dir, fn), framework="pt", device="cpu")
            self.cur_fn = fn
        return self.cur_fp

    def get(self, name: str) -> torch.Tensor:
        return self._open(self.wm[name]).get_tensor(name)

    def get_u8(self, name: str) -> torch.Tensor:
        return self.get(name).view(torch.uint8)

    def engram_lookup_rows(self, layer_id: int, hash_ids: np.ndarray) -> torch.Tensor:
        fn = self.wm[f"layers.{layer_id}.engram.embed.weight"]
        path = os.path.join(self.ckpt_dir, fn)
        with open(path, "rb") as fp:
            hdr_len = struct.unpack("<Q", fp.read(8))[0]
            hdr = json.loads(fp.read(hdr_len))
            base = 8 + hdr_len
            w_off = base + hdr[f"layers.{layer_id}.engram.embed.weight"]["data_offsets"][0]
            s_off = base + hdr[f"layers.{layer_id}.engram.embed.scale"]["data_offsets"][0]
            flat_ids = hash_ids.reshape(-1)
            n_rows = len(flat_ids)
            w_buf = bytearray(n_rows * 256)
            s_buf = bytearray(n_rows * 8)
            w_mv = memoryview(w_buf)
            s_mv = memoryview(s_buf)
            for i, rid in enumerate(flat_ids):
                r = int(rid)
                fp.seek(w_off + r * 256)
                fp.readinto(w_mv[i * 256 : (i + 1) * 256])
                fp.seek(s_off + r * 8)
                fp.readinto(s_mv[i * 8 : (i + 1) * 8])
            wb = torch.frombuffer(w_buf, dtype=torch.uint8).view(n_rows, 8, 32)
            sb = torch.frombuffer(s_buf, dtype=torch.uint8).view(n_rows, 8, 1)
            out = (e4m3fn_to_f32(wb) * e8m0_to_f32(sb)).reshape(n_rows, 256).to(torch.bfloat16)
        return out.reshape(*hash_ids.shape, 256)


# ---------- Deterministic Test Image Generators ----------
def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ):
        if os.path.isfile(cand):
            return ImageFont.truetype(cand, size=size)
    return ImageFont.load_default()


def make_geom_count_png() -> bytes:
    """Case 1: 3 red circles + 2 blue squares on crisp white canvas (546x546 -> 13x13 LLM grid = 184 tok)."""
    img = Image.new("RGB", (546, 546), (255, 255, 255))
    d = ImageDraw.Draw(img)
    # 3 red circles on top row
    for cx in (110, 273, 436):
        d.ellipse((cx - 55, 95, cx + 55, 205), fill=(225, 30, 30), outline=(140, 0, 0), width=4)
    # 2 blue squares on bottom row
    for cx in (175, 371):
        d.rectangle((cx - 58, 320, cx + 58, 436), fill=(25, 90, 225), outline=(10, 40, 140), width=4)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_ocr_digits_png() -> bytes:
    """Case 2: High-contrast OCR invoice/code banner (672x420)."""
    img = Image.new("RGB", (672, 420), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle((16, 16, 656, 404), outline=(20, 20, 20), width=6)
    f_hdr = _load_font(44)
    f_big = _load_font(104)
    f_sub = _load_font(40)
    d.text((52, 46), "INVOICE CODE:", fill=(20, 20, 20), font=f_hdr)
    d.text((52, 132), "739420", fill=(0, 0, 0), font=f_big)
    d.text((52, 290), "TOTAL: $485.00", fill=(10, 70, 160), font=f_sub)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_mid_turn_png() -> bytes:
    """Case 3: 4 green triangles + label '92' for mid-conversation insertion at start_pos > 256."""
    img = Image.new("RGB", (546, 546), (250, 250, 245))
    d = ImageDraw.Draw(img)
    centers = [(150, 165), (396, 165), (150, 385), (396, 385)]
    for cx, cy in centers:
        pts = [(cx, cy - 60), (cx - 60, cy + 50), (cx + 60, cy + 50)]
        d.polygon(pts, fill=(25, 165, 55), outline=(10, 95, 25))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def run_streaming_vl_forward(
    reader: ShardReader,
    engram_hash,
    cfg: dict,
    input_ids: list[int],
    token_types: list[int],
    vision_spans: list[tuple[int, torch.Tensor]],
    bf16_act: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact streaming 40L forward pass matching model.py:1245-1275 with VL hooks."""
    S = len(input_ids)
    ids_t = torch.tensor([input_ids], dtype=torch.long)
    tt_t = torch.tensor([token_types], dtype=torch.long)
    image_mask = tt_t >= 0                  # [1, S] bool
    engram_mask = ~image_mask               # [1, S] bool
    image_mask_flat = image_mask.flatten()  # [S] bool

    eh = engram_hash(ids_t, 0, engram_mask).cpu().numpy()  # [1, S, 2, 24]
    emb_w = reader.get("embed.weight")
    h = F.embedding(ids_t, emb_w)  # [1, S, 5120] bf16
    del emb_w

    # Hook #1: exact merge_image_embeddings
    for sp_start, sp_bf16 in vision_spans:
        h[0, sp_start : sp_start + sp_bf16.size(0)] = sp_bf16.to(torch.bfloat16)

    h = h.unsqueeze(2).repeat(1, 1, 4, 1)  # [1, S, 4, 5120]
    pre_mix = torch.zeros(1, S, 4, dtype=torch.float32)
    pre_mix[:, :, 0] = 1.0

    max_pos = S + 16
    freqs_win = precompute_freqs_cis(64, max_pos, 0, 10000.0, 16.0, 32.0, 1.0)
    freqs_cmp = precompute_freqs_cis(64, max_pos, 65536, 160000.0, 16.0, 32.0, 1.0)

    win_kv = [torch.zeros(1, 128, 512, dtype=torch.bfloat16) for _ in range(40)]
    cmp_kv = {}
    idx_k = {}
    for l in (2, 8, 14, 20):
        r = cfg["compress_ratios"][l]
        cmp_kv[l] = torch.zeros(1, max_pos // r + 4, 512, dtype=torch.bfloat16)
        idx_k[l] = torch.zeros(1, max_pos // r + 4, 128, dtype=torch.bfloat16)

    def fp8_linear(x: torch.Tensor, w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
        xq = x.float() if bf16_act else act_quant_fp8_block32_sim(x).float()
        return F.linear(xq, dequant_fp8_block32(w_u8, s_u8)).to(torch.bfloat16)

    shared_cmp_kv = None
    shared_idx_k = None
    shared_topk = None
    shared_cand = None
    kv_src_set = set(cfg["kv_source_layers"])
    idx_src_set = set(cfg["index_source_layers"])

    for l in range(40):
        tl0 = time.monotonic()
        # Hook #3: Engram L1/L14 with engram_mask gate shutoff
        if l in (1, 14):
            eidx = 0 if l == 1 else 1
            emb_rows = reader.engram_lookup_rows(l, eh[:, :, eidx, :])
            kv_e = fp8_linear(emb_rows.flatten(-2),
                              reader.get_u8(f"layers.{l}.engram.wkv.weight"),
                              reader.get_u8(f"layers.{l}.engram.wkv.scale"))
            key_e, val_e = kv_e.split([4 * 5120, 5120], dim=-1)
            key_e = key_e.float().unflatten(-1, (4, 5120))
            wt = reader.get(f"layers.{l}.engram.q_weight").float() * reader.get(f"layers.{l}.engram.k_weight").float()
            hf = h.float()
            rstd = torch.rsqrt(hf.square().mean(-1) + 1e-20) * torch.rsqrt(key_e.square().mean(-1) + 1e-20)
            dot = (hf * wt * key_e).sum(-1) * rstd * (5120.0 ** -0.5)
            gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
            gate = gate.masked_fill(~engram_mask.unsqueeze(-1), 0.0)
            h = (hf + gate.unsqueeze(-1) * val_e.float().unsqueeze(-2)).to(torch.bfloat16)

        # HC Attn
        residual = h
        x_flat = h.flatten(2).float()
        rsqrt = torch.rsqrt(x_flat.square().mean(-1, keepdim=True) + 1e-20)
        mixes = F.linear(x_flat, reader.get(f"layers.{l}.hc_attn_fn").float()) * rsqrt
        attn_pre, attn_post, attn_comb = hc_split_sinkhorn_cpu(
            mixes, reader.get(f"layers.{l}.hc_attn_scale").float(), reader.get(f"layers.{l}.hc_attn_base").float()
        )
        x = (pre_mix.unsqueeze(-1) * h.float()).sum(dim=2).to(torch.bfloat16)
        x = rmsnorm(x, reader.get(f"layers.{l}.attn_norm.weight"), 1e-20)

        ratio = cfg["compress_ratios"][l]
        fc_table = freqs_cmp if ratio > 0 else freqs_win
        fc = fc_table[:S]
        qr = rmsnorm(fp8_linear(x, reader.get_u8(f"layers.{l}.attn.wq_a.weight"),
                                reader.get_u8(f"layers.{l}.attn.wq_a.scale")),
                     reader.get(f"layers.{l}.attn.q_norm.weight"), 1e-20)
        q = fp8_linear(qr, reader.get_u8(f"layers.{l}.attn.wq_b.weight"),
                       reader.get_u8(f"layers.{l}.attn.wq_b.scale")).unflatten(-1, (64, 512))
        q[..., -64:] = apply_rope(q[..., -64:], fc)

        kv = rmsnorm(fp8_linear(x, reader.get_u8(f"layers.{l}.attn.wkv.weight"),
                                reader.get_u8(f"layers.{l}.attn.wkv.scale")),
                     reader.get(f"layers.{l}.attn.kv_norm.weight"), 1e-20)
        kv[..., -64:] = apply_rope(kv[..., -64:], fc)
        kv = act_quant_fp8_block32_sim(kv)
        win = 128
        wkv_use = kv
        end = torch.arange(S).unsqueeze(1)
        w_idxs = (end - win + 1).clamp(0) + torch.arange(min(S, win))
        w_idxs = torch.where(w_idxs > end, -1, w_idxs).int().unsqueeze(0)

        if ratio > 0:
            cmp_len = S // ratio
            latent = None
            if l in kv_src_set:
                if ratio == 1:
                    latent = rmsnorm(F.linear(x, reader.get(f"layers.{l}.attn.compressor.wkv.weight")),
                                     reader.get(f"layers.{l}.attn.compressor.norm.weight"), 1e-20)
                else:
                    xf = x.float()
                    ckv = F.linear(xf, reader.get(f"layers.{l}.attn.compressor.wkv.weight").float())
                    csc = F.linear(xf, reader.get(f"layers.{l}.attn.compressor.wgate.weight").float())
                    cut = S - (S % ratio)
                    if cut > 0:
                        ckv_c = ckv[:, :cut].unflatten(1, (-1, ratio))
                        csc_c = csc[:, :cut].unflatten(1, (-1, ratio))
                        pooled = (ckv_c * csc_c.softmax(dim=2)).sum(dim=2)
                        latent = rmsnorm(pooled.to(torch.bfloat16),
                                         reader.get(f"layers.{l}.attn.compressor.norm.weight"), 1e-20)
                shared_cmp_kv = cmp_kv[l]
            if l in idx_src_set:
                if cmp_len == 0:
                    c_idxs = torch.empty(1, S, 0, dtype=torch.int32)
                else:
                    if l in kv_src_set:
                        shared_idx_k = idx_k[l]
                    if l in kv_src_set and latent is not None:
                        lfc = fc_table[: S - S % ratio : ratio]
                        ik = rmsnorm(F.linear(latent, reader.get(f"layers.{l}.attn.indexer.wk.weight")),
                                     reader.get(f"layers.{l}.attn.indexer.k_norm.weight"), 1e-20)
                        ik[..., -64:] = apply_rope(ik[..., -64:], lfc)
                        ik = act_quant_fp4_sim(ik, 32, False)
                        idx_k[l][:, : ik.size(1)] = ik
                    iq = fp8_linear(qr, reader.get_u8(f"layers.{l}.attn.indexer.wq_b.weight"),
                                    reader.get_u8(f"layers.{l}.attn.indexer.wq_b.scale")).unflatten(-1, (32, 128))
                    iq[..., -64:] = apply_rope(iq[..., -64:], fc)
                    iq = act_quant_fp4_sim(iq, 32, False)
                    ik_use = shared_idx_k[:, :cmp_len].float()
                    iw = F.linear(x, reader.get(f"layers.{l}.attn.indexer.weights_proj.weight")).float() * ((128.0 ** -0.5) * (32.0 ** -0.5))
                    iscore = torch.einsum("bshd,btd->bsht", iq.float(), ik_use).relu_()
                    iscore = (iscore * iw.unsqueeze(-1)).sum(dim=2)
                    clens = (torch.arange(1, S + 1) // ratio).unsqueeze(-1)
                    iscore.masked_fill_(torch.arange(cmp_len) >= clens, -float("inf"))
                    if l == 20:
                        shared_cand = select_candidate_blocks_cpu(iscore, clens, 2048, 8)
                    elif l > 20:
                        iscore = iscore.masked_fill(~shared_cand, -float("inf"))
                    tk = min(512, cmp_len)
                    c_idxs = iscore.topk(tk, dim=-1, sorted=False).indices.sort(dim=-1).values
                    c_idxs = torch.where(c_idxs < clens, c_idxs + wkv_use.size(1), -1).int()
                shared_topk = c_idxs
            else:
                c_idxs = shared_topk

            if l in kv_src_set and latent is not None:
                lfc = fc_table[: S - S % ratio : ratio]
                latent_r = latent.clone()
                latent_r[..., -64:] = apply_rope(latent_r[..., -64:], lfc)
                latent_r = act_quant_fp4_sim(latent_r, 16, True)
                cmp_kv[l][:, : latent_r.size(1)] = latent_r

            kv_all = torch.cat([wkv_use, shared_cmp_kv[:, :cmp_len]], dim=1)
            idxs_all = torch.cat([w_idxs, c_idxs], dim=-1)
        else:
            kv_all = wkv_use
            idxs_all = w_idxs

        o = sparse_attn_cpu(q, kv_all, reader.get(f"layers.{l}.attn.attn_sink"), idxs_all, 512.0 ** -0.5)
        o[..., -64:] = apply_rope(o[..., -64:], fc, inverse=True)
        wo_a = dequant_fp8_block32(reader.get_u8(f"layers.{l}.attn.wo_a.weight"),
                                   reader.get_u8(f"layers.{l}.attn.wo_a.scale")).to(torch.bfloat16).view(8, 1024, 4096)
        o_proj = torch.einsum("bsgd,grd->bsgr", o.view(1, S, 8, 4096).float(), wo_a.float()).to(torch.bfloat16).flatten(2)
        attn_out = fp8_linear(o_proj, reader.get_u8(f"layers.{l}.attn.wo_b.weight"),
                              reader.get_u8(f"layers.{l}.attn.wo_b.scale"))
        h = (attn_post.unsqueeze(-1) * attn_out.float().unsqueeze(-2) +
             torch.sum(attn_comb.unsqueeze(-1) * residual.float().unsqueeze(-2), dim=2)).to(torch.bfloat16)

        # HC FFN + Hook #2 (bias_vl on image_mask!)
        residual = h
        x_flat = h.flatten(2).float()
        rsqrt = torch.rsqrt(x_flat.square().mean(-1, keepdim=True) + 1e-20)
        mixes = F.linear(x_flat, reader.get(f"layers.{l}.hc_ffn_fn").float()) * rsqrt
        ffn_pre, ffn_post, ffn_comb = hc_split_sinkhorn_cpu(
            mixes, reader.get(f"layers.{l}.hc_ffn_scale").float(), reader.get(f"layers.{l}.hc_ffn_base").float()
        )
        x = (attn_pre.unsqueeze(-1) * h.float()).sum(dim=2).to(torch.bfloat16)
        x = rmsnorm(x, reader.get(f"layers.{l}.ffn_norm.weight"), 1e-20)

        x2d = x.view(-1, 5120)
        scores = F.softplus(F.linear(x2d.float(), reader.get(f"layers.{l}.ffn.gate.weight").float())).sqrt()
        gbias = reader.get(f"layers.{l}.ffn.gate.bias").float()
        gbias_vl = reader.get(f"layers.{l}.ffn.gate.bias_vl").float()
        eff_bias = torch.where(image_mask_flat.unsqueeze(-1), gbias_vl, gbias)
        top_idx = (scores + eff_bias).topk(6, dim=-1).indices
        top_w = scores.gather(1, top_idx)
        top_w = (top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-20)) * 1.5

        xq_moe = x2d.float() if bf16_act else act_quant_fp8_block32_sim(x2d).float()
        y_moe = torch.zeros_like(x2d, dtype=torch.float32)
        uniq_e = torch.unique(top_idx).tolist()

        def _eval_expert(tok_i, k_i, w1_w, w1_s, w3_w, w3_s, w2_w, w2_s):
            xe = xq_moe[tok_i]
            g_e = F.linear(xe, dequant_fp4_block32(w1_w, w1_s)).clamp(max=10.0)
            u_e = F.linear(xe, dequant_fp4_block32(w3_w, w3_s)).clamp(min=-10.0, max=10.0)
            act_b = ((F.silu(g_e) * u_e) * top_w[tok_i, k_i].unsqueeze(-1)).to(torch.bfloat16)
            act_q = act_b.float() if bf16_act else act_quant_fp8_block32_sim(act_b).float()
            return tok_i, F.linear(act_q, dequant_fp4_block32(w2_w, w2_s))

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            for b0 in range(0, len(uniq_e), 16):
                futs = []
                for e in uniq_e[b0 : b0 + 16]:
                    tok_i, k_i = torch.where(top_idx == e)
                    futs.append(ex.submit(
                        _eval_expert, tok_i, k_i,
                        reader.get(f"layers.{l}.ffn.experts.{e}.w1.weight"),
                        reader.get_u8(f"layers.{l}.ffn.experts.{e}.w1.scale"),
                        reader.get(f"layers.{l}.ffn.experts.{e}.w3.weight"),
                        reader.get_u8(f"layers.{l}.ffn.experts.{e}.w3.scale"),
                        reader.get(f"layers.{l}.ffn.experts.{e}.w2.weight"),
                        reader.get_u8(f"layers.{l}.ffn.experts.{e}.w2.scale"),
                    ))
                for fut in futs:
                    tok_i, out_e = fut.result()
                    y_moe[tok_i] += out_e

        sg = fp8_linear(x2d, reader.get_u8(f"layers.{l}.ffn.shared_experts.w1.weight"),
                        reader.get_u8(f"layers.{l}.ffn.shared_experts.w1.scale")).float().clamp(max=10.0)
        su = fp8_linear(x2d, reader.get_u8(f"layers.{l}.ffn.shared_experts.w3.weight"),
                        reader.get_u8(f"layers.{l}.ffn.shared_experts.w3.scale")).float().clamp(min=-10.0, max=10.0)
        s_out = fp8_linear((F.silu(sg) * su).to(torch.bfloat16),
                           reader.get_u8(f"layers.{l}.ffn.shared_experts.w2.weight"),
                           reader.get_u8(f"layers.{l}.ffn.shared_experts.w2.scale")).float()
        ffn_out = (y_moe + s_out).to(torch.bfloat16).view(1, S, 5120)
        h = (ffn_post.unsqueeze(-1) * ffn_out.float().unsqueeze(-2) +
             torch.sum(ffn_comb.unsqueeze(-1) * residual.float().unsqueeze(-2), dim=2)).to(torch.bfloat16)
        pre_mix = ffn_pre
        if l % 10 == 0 or l == 39:
            print(f"    layer {l:2d}/39 ({time.monotonic() - tl0:.2f}s, S={S}, uniq_e={len(uniq_e)})", flush=True)

    h_final = (pre_mix.unsqueeze(-1) * h.float()).sum(dim=2).to(torch.bfloat16)
    h_norm = rmsnorm(h_final[:, -1], reader.get("norm.weight"), 1e-20)
    head_w = reader.get("head.weight").float()
    logits = F.linear(h_norm.float(), head_w)[0]
    del head_w
    return logits.numpy().astype(np.float32), h_norm[0].float().numpy().astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/mnt/dsv41/DeepSeek-V4.1-Flash")
    ap.add_argument("--vision-bin", default="/dev/shm/g2m/vision/dsv41_vision.bin")
    ap.add_argument("--out-dir", default="/mnt/dsv41/g2m_vision/golden")
    ap.add_argument("--shm-dir", default="/dev/shm/g2m/vision/golden")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-existing", action="store_true", help="Reuse already generated *_golden.npz cases")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    sys.path.insert(0, os.path.join(args.ckpt, "inference"))
    sys.path.insert(0, os.path.join(args.ckpt, "encoding"))

    from encoding import encode_case
    from engram import EngramLayout, NgramHashState
    from image_processor import IMAGE, IMAGE_END, IMAGE_NEW_LINE, IMAGE_START, prepare_vl_inputs
    from transformers import AutoTokenizer
    from vision import Aligner, ViT

    with open(os.path.join(args.ckpt, "inference", "config.json")) as f:
        icfg = json.load(f)

    class _Args:
        pass
    margs = _Args()
    for k, v in icfg.items():
        setattr(margs, k, v)
    margs.max_batch_size = 1
    margs.max_seq_len = 4096
    margs.vision_enabled = margs.vision_n_layers > 0

    tok = AutoTokenizer.from_pretrained(args.ckpt)
    layout = EngramLayout.from_args(margs)
    engram_hash = NgramHashState(margs, layout, tok)
    reader = ShardReader(args.ckpt)

    # 1. Cross-verify dsv41_vision.bin (BF16) vs official inference/vision.py loaded from safetensors
    print("[golden] verifying dsv41_vision.bin BF16 bit-exactness vs official vision.py...", flush=True)
    enc_bf16 = DeepSeekVisionEncoder(args.vision_bin, compute_dtype="bf16", device="cpu")
    enc_fp32 = DeepSeekVisionEncoder(args.vision_bin, compute_dtype="fp32", device="cpu")

    # Build official ViT + Aligner directly from safetensors
    prev_dt = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    off_vit = ViT(margs)
    off_align = Aligner(margs)
    torch.set_default_dtype(prev_dt)
    vit_sd = {k[len("vision."):]: reader.get(k) for k in reader.wm if k.startswith("vision.")}
    aln_sd = {k[len("aligner."):]: reader.get(k) for k in reader.wm if k.startswith("aligner.")}
    off_vit.load_state_dict(vit_sd, strict=True)
    off_align.load_state_dict(aln_sd, strict=True)
    off_img_start = reader.get("image_start").to(torch.bfloat16)
    off_img_end = reader.get("image_end").to(torch.bfloat16)
    off_img_nl = reader.get("image_newline").to(torch.bfloat16)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Prepare the 3 test cases
    img1_bytes = make_geom_count_png()
    img2_bytes = make_ocr_digits_png()
    img3_bytes = make_mid_turn_png()

    (out_dir / "case1_geom_count.png").write_bytes(img1_bytes)
    (out_dir / "case2_ocr_digits.png").write_bytes(img2_bytes)
    (out_dir / "case3_mid_turn.png").write_bytes(img3_bytes)

    long_history_text = (
        "Let us review our laboratory inventory audit before looking at the newly uploaded diagram. "
        "Section A covers optical benches, collimators, interferometers, power meters, and calibration "
        "standards recorded across benches 1 through 16 in building 4. "
    ) * 10  # ~350 tokens -> guarantees image starts at start_pos > 256!

    cases = [
        (
            "case1_geom_count",
            img1_bytes,
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": str(out_dir / "case1_geom_count.png")}},
                            {"type": "text", "text": "Count the red circles and blue squares in this image. Reply with numbers only."},
                        ],
                    }
                ]
            },
        ),
        (
            "case2_ocr_digits",
            img2_bytes,
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": str(out_dir / "case2_ocr_digits.png")}},
                            {"type": "text", "text": "Read the exact invoice code and total amount shown in the image."},
                        ],
                    }
                ]
            },
        ),
        (
            "case3_mid_turn",
            img3_bytes,
            {
                "messages": [
                    {"role": "user", "content": long_history_text},
                    {"role": "assistant", "content": "Understood. I have noted the Section A inventory audit across benches 1 through 16. Please share the diagram when ready."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Here is the green marker diagram:"},
                            {"type": "image_url", "image_url": {"url": str(out_dir / "case3_mid_turn.png")}},
                            {"type": "text", "text": "How many green triangles are shown? Answer briefly."},
                        ],
                    },
                ]
            },
        ),
    ]

    summary = {}
    for name, img_bytes, case_obj in cases:
        t0 = time.monotonic()
        prompt, img_records = encode_case(case_obj, thinking_mode="chat")
        tokens, token_types, img_inputs = prepare_vl_inputs(prompt, img_records, tok, margs)
        assert img_inputs is not None and len(img_inputs) == 1
        ii = img_inputs[0]

        # Official vision.py forward pass
        with torch.inference_mode():
            off_embeds = off_align(off_vit(ii.patches, ii.n_vit_h, ii.n_vit_w), ii.n_vit_h, ii.n_vit_w)
            off_span = torch.empty((ii.types.numel(), 5120), dtype=torch.bfloat16)
            off_span[ii.types == IMAGE_START] = off_img_start
            off_span[ii.types == IMAGE_END] = off_img_end
            off_span[ii.types == IMAGE_NEW_LINE] = off_img_nl
            off_span[ii.types == IMAGE] = off_embeds.to(torch.bfloat16)

        # Cross-check our dsv41_vision.bin encoder (BF16 exact + FP32 AVX-512)
        our_bf16, plan, sha_bf16 = enc_bf16.encode_image_bytes(img_bytes)
        our_fp32, _, sha_fp32 = enc_fp32.encode_image_bytes(img_bytes)
        max_diff_bf16 = float((off_span.float() - our_bf16.float()).abs().max().item())
        cos_fp32 = float(F.cosine_similarity(
            off_span.float().reshape(1, -1), our_fp32.float().reshape(1, -1)
        ).item())
        max_diff_fp32 = float((off_span.float() - our_fp32.float()).abs().max().item())
        print(
            f"[golden:{name}] S={len(tokens)} img_start={ii.start} img_toks={ii.types.numel()} "
            f"| bundle_bf16 max_abs_diff={max_diff_bf16:.6e} "
            f"| avx512_fp32 cos={cos_fp32:.8f} max_diff={max_diff_fp32:.4e}",
            flush=True,
        )
        assert max_diff_bf16 == 0.0, f"BF16 bundle mismatch: {max_diff_bf16}"
        assert cos_fp32 >= 0.998, f"FP32 cosine too low: {cos_fp32}"

        npz_path = out_dir / f"{name}_golden.npz"
        if args.skip_existing and npz_path.is_file() and (out_dir / f"{name}_logits.bin").is_file():
            prev = np.load(npz_path)
            logits = prev["logits"].astype(np.float32)
            hnorm = prev["hnorm"].astype(np.float32)
            top10_v, top10_i = torch.from_numpy(logits).topk(10)
            top1_id = int(top10_i[0])
            top1_txt = tok.decode([top1_id])
            print(f"[golden:{name}] REUSED existing {npz_path.name} | argmax={top1_id} ({top1_txt!r})", flush=True)
        else:
            # Run official 40L streaming LLM forward pass (bf16_act=True matches g2m Direct-SCAL!)
            logits, hnorm = run_streaming_vl_forward(
                reader, engram_hash, icfg, tokens, token_types, [(ii.start, off_span)], bf16_act=True
            )
            top10_v, top10_i = torch.from_numpy(logits).topk(10)
            top1_id = int(top10_i[0])
            top1_txt = tok.decode([top1_id])
            print(
                f"[golden:{name}] DONE in {time.monotonic() - t0:.1f}s | argmax={top1_id} ({top1_txt!r}) "
                f"top5={[(int(i), round(float(v), 3)) for i, v in zip(top10_i[:5], top10_v[:5])]}",
                flush=True,
            )

            # Save golden .npz + raw .bin files for C++ direct verification
            np.savez(
                npz_path,
                prompt_ids=np.array(tokens, dtype=np.int32),
                token_types=np.array(token_types, dtype=np.int32),
                img_start=np.array([ii.start], dtype=np.int32),
                img_n_tokens=np.array([ii.types.numel()], dtype=np.int32),
                vision_span_bf16=off_span.view(torch.uint16).numpy(),
                vision_span_fp32_enc_bf16=our_fp32.view(torch.uint16).numpy(),
                logits=logits,
                hnorm=hnorm,
                top10_ids=top10_i.int().numpy(),
                top10_vals=top10_v.float().numpy(),
            )
            # Also raw binary files for easy C++ g2m_dsv41_test consumption
            (out_dir / f"{name}_prompt_ids.bin").write_bytes(np.array(tokens, dtype=np.int32).tobytes())
            (out_dir / f"{name}_vision_bf16.bin").write_bytes(off_span.view(torch.uint16).numpy().tobytes())
            (out_dir / f"{name}_vision_fp32_enc_bf16.bin").write_bytes(our_fp32.view(torch.uint16).numpy().tobytes())
            (out_dir / f"{name}_logits.bin").write_bytes(logits.tobytes())

        # Ensure fp32-enc binary also exists for reused cases
        if not (out_dir / f"{name}_vision_fp32_enc_bf16.bin").is_file():
            (out_dir / f"{name}_vision_fp32_enc_bf16.bin").write_bytes(our_fp32.view(torch.uint16).numpy().tobytes())

        summary[name] = {
            "seq_len": len(tokens),
            "img_start": int(ii.start),
            "img_n_tokens": int(ii.types.numel()),
            "bundle_bf16_max_abs_diff": max_diff_bf16,
            "avx512_fp32_cos": round(cos_fp32, 8),
            "avx512_fp32_max_abs_diff": round(max_diff_fp32, 6),
            "argmax_id": top1_id,
            "argmax_token": top1_txt,
            "top5_ids": [int(x) for x in top10_i[:5].tolist()],
            "top5_vals": [round(float(x), 4) for x in top10_v[:5].tolist()],
            "span_sha256": sha_bf16,
        }

    (out_dir / "golden_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.shm_dir:
        shm_dir = Path(args.shm_dir)
        shm_dir.mkdir(parents=True, exist_ok=True)
        for p in out_dir.iterdir():
            if p.is_file():
                shutil.copyfile(p, shm_dir / p.name)
        print(f"[golden] mirrored all golden artifacts to {shm_dir}", flush=True)

    print("[golden] ALL 3 VL GOLDEN CASES COMPLETE!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
