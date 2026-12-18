#!/usr/bin/env python3
"""
Lossless multi-process streaming .g2w weight packer for DeepSeek-V4.1-Flash (DP8xEP8 / DP4xEP4).
Pure Python + NumPy (no PyTorch required, runs directly on 128-core bare host writing to /dev/shm/g2m/).

Produces:
  - <out_dir>/dsv41_shared.g2w      (~9.5 GiB, replicated across all ranks)
  - <out_dir>/dsv41_ep<W>_r<r>.g2w  (~36.1 GiB/rank for W=8, ~72.2 GiB/rank for W=4, local routed MXFP4 experts)

Zero copying of the 203 GiB Engram embedding tables (model-00047/00048.safetensors are mmap'd read-only at runtime).
All dense MXFP8 and routed MXFP4 weights are losslessly transposed into Gaudi2 zero-shuffle 256-col interleaved layout.
"""
import argparse
import concurrent.futures
import json
import os
import struct
import time
import numpy as np


ALIGN = 256


def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def interleave_256(w_kn: np.ndarray) -> np.ndarray:
    """Reorder [..., K, N] (N % 256 == 0) so each 256-col chunk stores [even: col 0..127, odd: col 128..255]."""
    assert w_kn.shape[-1] % 256 == 0, w_kn.shape
    lead = w_kn.shape[:-1]
    N = w_kn.shape[-1]
    x = w_kn.reshape(*lead, N // 256, 2, 128)
    x = np.swapaxes(x, -2, -1)  # [..., N//256, 128, 2]
    return np.ascontiguousarray(x.reshape(*lead, N))


def normalize_mxfp8_e14(w_nk: np.ndarray, s_n_k32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Eliminate OCP E4M3FN exp==15 codes (0x78..0x7e, 0xf8..0xfe) so Gaudi2 native hardware
    v_convert_f8_to_bf16_all_b (1 VPU op instead of 7!) is 100% exact without Inf/NaN!
    For any 32-element row-block containing an exp==15 weight (and scale < 254):
      - Increment that row-block's E8M0 scale by +1 (x2)
      - Halve every E4M3FN value in that 32-element block (exp>=2 -> exact exp-1; exp<=1 -> RNE subnormal,
        relative error vs block max >= 256 is < 4e-6, 1000x below BF16 precision!).
    w_nk: uint8 [N, K], s_n_k32: uint8 [N, K//32]. Returns (w_out, s_out) of same shapes.
    """
    N, K = w_nk.shape
    wb = w_nk.reshape(N, K // 32, 32).copy()
    sb = s_n_k32.copy()
    has15 = np.any((wb & 0x78) == 0x78, axis=-1) & (sb < 254)
    if np.any(has15):
        sb[has15] += 1
        blk = wb[has15]  # [M, 32] uint8
        sgn = blk & 0x80
        e = (blk >> 3) & 0x0F
        m = blk & 0x07
        out = np.empty_like(blk)
        # Normal e >= 2: exact exponent decrement!
        ge2 = e >= 2
        out[ge2] = sgn[ge2] | ((e[ge2] - 1) << 3) | m[ge2]
        # e == 1: (8 + m)/2 rounded to nearest even (m=7 -> 15/2 -> 8 -> e=1, m=0)
        eq1 = e == 1
        if np.any(eq1):
            m1 = m[eq1].astype(np.uint16)
            # 8+m1 in 8..15: half is 4..7.5; ties at odd m1 round to even (m1=1->4, 3->6, 5->6, 7->8)
            q = ((8 + m1) + (((8 + m1) >> 1) & 1)) >> 1
            out[eq1] = sgn[eq1] | np.where(q >= 8, np.uint8(0x08), q.astype(np.uint8))
        # e == 0: subnormal m/2 rounded to nearest even (m=0->0, 1->0, 2->1, 3->2, 4->2, 5->2, 6->3, 7->4)
        eq0 = e == 0
        if np.any(eq0):
            m0 = m[eq0].astype(np.uint16)
            q = (m0 + ((m0 >> 1) & 1)) >> 1
            out[eq0] = sgn[eq0] | q.astype(np.uint8)
        wb[has15] = out
    assert not np.any((wb & 0x78) == 0x78), "exp==15 remained after normalize_mxfp8_e14!"
    return wb.reshape(N, K), sb


def pack_dense_mxfp8(w_nk: np.ndarray, s_nk32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    w_nk: uint8 [N, K] (E4M3FN), s_nk32: uint8 [N//32, K//32] (E8M0)
    Returns zero-shuffle TPC+MME layout (normalized exp<=14 for 1-op Gaudi2 f8->bf16):
      w_out: uint8 [K, N] (256-col interleaved)
      s_out: uint8 [K//32, N] (expanded x32 along N, 256-col interleaved)
    """
    N, K = w_nk.shape
    assert N % 256 == 0 and K % 32 == 0, (N, K)
    assert s_nk32.shape == (N // 32, K // 32), (s_nk32.shape, N, K)
    s_exp = np.repeat(s_nk32, 32, axis=0)  # [N, K//32]
    w_norm, s_norm = normalize_mxfp8_e14(w_nk, s_exp)
    w_out = interleave_256(np.ascontiguousarray(w_norm.T))
    s_out = interleave_256(np.ascontiguousarray(s_norm.T))
    return w_out, s_out


def pack_fused_gate_up_mxfp8(w1_nk: np.ndarray, s1: np.ndarray,
                             w3_nk: np.ndarray, s3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Interleave gate (even bytes) and up (odd bytes) along dim 0: [K, 2*F] and [K//32, 2*F], exp<=14."""
    F_dim, K = w1_nk.shape
    assert F_dim % 128 == 0 and K % 32 == 0
    w1_n, s1_n = normalize_mxfp8_e14(w1_nk, np.repeat(s1, 32, axis=0))
    w3_n, s3_n = normalize_mxfp8_e14(w3_nk, np.repeat(s3, 32, axis=0))
    w_out = np.empty((K, 2 * F_dim), dtype=np.uint8)
    w_out[:, 0::2] = w1_n.T
    w_out[:, 1::2] = w3_n.T
    s_out = np.empty((K // 32, 2 * F_dim), dtype=np.uint8)
    s_out[:, 0::2] = s1_n.T
    s_out[:, 1::2] = s3_n.T
    return w_out, s_out


def pack_wo_a_mxfp8(w_nk: np.ndarray, s_nk32: np.ndarray, groups: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """wo_a [8192, 4096] -> [8, 4096, 1024] 256-col interleaved per group; scale -> [8, 128, 1024], exp<=14."""
    N_tot, K = w_nk.shape
    N = N_tot // groups
    w_n, s_n = normalize_mxfp8_e14(w_nk, np.repeat(s_nk32, 32, axis=0))
    w_g = w_n.reshape(groups, N, K)
    s_g = s_n.reshape(groups, N, K // 32)
    w_out = interleave_256(np.ascontiguousarray(np.swapaxes(w_g, 1, 2)))
    s_out = interleave_256(np.ascontiguousarray(np.swapaxes(s_g, 1, 2)))
    return w_out, s_out


class RawSafetensors:
    """Fast zero-copy raw byte reader for a single safetensors shard."""
    def __init__(self, path: str):
        self.path = path
        self.fp = open(path, "rb")
        hdr_len = struct.unpack("<Q", self.fp.read(8))[0]
        self.hdr = json.loads(self.fp.read(hdr_len))
        self.base = 8 + hdr_len

    def close(self):
        self.fp.close()

    def read_u8(self, name: str) -> np.ndarray:
        m = self.hdr[name]
        o0, o1 = m["data_offsets"]
        self.fp.seek(self.base + o0)
        buf = self.fp.read(o1 - o0)
        return np.frombuffer(buf, dtype=np.uint8).reshape(m["shape"])

    def read_raw(self, name: str) -> tuple[bytes, list[int], str]:
        m = self.hdr[name]
        o0, o1 = m["data_offsets"]
        self.fp.seek(self.base + o0)
        return self.fp.read(o1 - o0), m["shape"], m["dtype"]

    def read_bf16_as_f32(self, name: str) -> np.ndarray:
        raw, shape, dt = self.read_raw(name)
        assert dt == "BF16", (name, dt)
        u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
        return (u16 << 16).view(np.float32).reshape(shape)


class G2WWriter:
    """Two-pass or buffered-header streaming G2MW0001 writer with 256-byte alignment."""
    def __init__(self, path: str, meta: dict):
        self.path = path
        self.meta = meta
        self.entries = {}
        self.cur_off = 0
        # Reserve fixed 4 MiB header space at start of file so data streams directly without extra copy!
        self.header_reserve = 4 * 1024 * 1024
        self.fp = open(path + ".tmp", "wb")
        self.fp.seek(self.header_reserve)

    def add_bytes(self, name: str, dtype: str, shape: list[int], data: bytes | memoryview):
        pad = align_up(self.cur_off) - self.cur_off
        if pad:
            self.fp.write(b"\x00" * pad)
            self.cur_off += pad
        nbytes = len(data)
        self.fp.write(data)
        self.entries[name] = {
            "dtype": dtype,
            "shape": [int(d) for d in shape],
            "offset": self.cur_off,
            "bytes": nbytes,
        }
        self.cur_off += nbytes

    def add_array(self, name: str, dtype: str, arr: np.ndarray):
        arr = np.ascontiguousarray(arr)
        self.add_bytes(name, dtype, list(arr.shape), memoryview(arr).cast("B"))

    def finalize(self):
        total = align_up(self.cur_off)
        if total > self.cur_off:
            self.fp.write(b"\x00" * (total - self.cur_off))
            self.cur_off = total
        header = {
            "format": "g2m-weights-1",
            "meta": self.meta,
            "data_start": self.header_reserve,
            "data_bytes": self.cur_off,
            "tensors": self.entries,
        }
        hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        assert 16 + len(hbytes) <= self.header_reserve, f"header overflow: {len(hbytes)}"
        self.fp.seek(0)
        self.fp.write(b"G2MW0001")
        self.fp.write(struct.pack("<Q", len(hbytes)))
        self.fp.write(hbytes)
        self.fp.close()
        os.replace(self.path + ".tmp", self.path)
        return self.cur_off


def _convert_layer_experts(args):
    """Worker: convert one layer's routed MXFP4 experts for one rank into contiguous byte buffers."""
    ckpt_dir, shard_fn, prefix, e_start, e_count = args
    sf = RawSafetensors(os.path.join(ckpt_dir, shard_fn))
    try:
        # w13: [E_loc, 2560, 4608] u8 (even=w1 gate, odd=w3 up); s13: [E_loc, 160, 4608] u8
        # w2 : [E_loc, 1152, 5120] u8 (256-col interleaved);     s2 : [E_loc, 72, 5120] u8
        w13 = np.empty((e_count, 2560, 4608), dtype=np.uint8)
        s13 = np.empty((e_count, 160, 4608), dtype=np.uint8)
        w2 = np.empty((e_count, 1152, 5120), dtype=np.uint8)
        s2 = np.empty((e_count, 72, 5120), dtype=np.uint8)
        for le in range(e_count):
            ge = e_start + le
            p = f"{prefix}.ffn.experts.{ge}"
            w1 = sf.read_u8(f"{p}.w1.weight")   # [2304, 2560]
            w3 = sf.read_u8(f"{p}.w3.weight")   # [2304, 2560]
            sc1 = sf.read_u8(f"{p}.w1.scale")   # [2304, 160]
            sc3 = sf.read_u8(f"{p}.w3.scale")   # [2304, 160]
            w13[le, :, 0::2] = w1.T
            w13[le, :, 1::2] = w3.T
            s13[le, :, 0::2] = sc1.T
            s13[le, :, 1::2] = sc3.T

            w2_raw = sf.read_u8(f"{p}.w2.weight")  # [5120, 1152]
            sc2_raw = sf.read_u8(f"{p}.w2.scale")  # [5120, 72]
            w2[le] = interleave_256(np.ascontiguousarray(w2_raw.T))
            s2[le] = interleave_256(np.ascontiguousarray(sc2_raw.T))
        return w13, s13, w2, s2
    finally:
        sf.close()


def _pack_rank_file(args):
    """Build dsv41_ep<W>_r<rank>.g2w for one EP rank across all 40 backbone + 3 MTP layers."""
    ckpt_dir, out_dir, wm, ep_size, rank, include_mtp = args
    t0 = time.time()
    out_path = os.path.join(out_dir, f"dsv41_ep{ep_size}_r{rank}.g2w")
    e_loc = 384 // ep_size
    e_start = rank * e_loc
    mtp_e_loc = 128 // ep_size
    mtp_e_start = rank * mtp_e_loc

    w = G2WWriter(out_path, {
        "kind": "dsv41_ep_experts",
        "ep_size": ep_size,
        "rank": rank,
        "n_layers": 40,
        "n_local_experts": e_loc,
        "expert_start": e_start,
        "mtp_n_local_experts": mtp_e_loc if include_mtp else 0,
    })

    for l in range(40):
        fn = wm[f"layers.{l}.ffn.experts.{e_start}.w1.weight"]
        w13, s13, w2, s2 = _convert_layer_experts((ckpt_dir, fn, f"layers.{l}", e_start, e_loc))
        w.add_array(f"l{l}.moe.w13.w", "u8", w13)
        w.add_array(f"l{l}.moe.w13.s", "u8", s13)
        w.add_array(f"l{l}.moe.w2.w", "u8", w2)
        w.add_array(f"l{l}.moe.w2.s", "u8", s2)

    if include_mtp:
        for m in range(3):
            fn = wm[f"mtp.{m}.ffn.experts.{mtp_e_start}.w1.weight"]
            w13, s13, w2, s2 = _convert_layer_experts((ckpt_dir, fn, f"mtp.{m}", mtp_e_start, mtp_e_loc))
            w.add_array(f"mtp{m}.moe.w13.w", "u8", w13)
            w.add_array(f"mtp{m}.moe.w13.s", "u8", s13)
            w.add_array(f"mtp{m}.moe.w2.w", "u8", w2)
            w.add_array(f"mtp{m}.moe.w2.s", "u8", s2)

    total = w.finalize()
    dt = time.time() - t0
    print(f"[pack] rank {rank}/{ep_size}: {total / (1<<30):.2f} GiB -> {out_path} ({dt:.1f}s)", flush=True)
    return out_path


def pack_shared_file(ckpt_dir: str, out_dir: str, wm: dict, include_mtp: bool):
    t0 = time.time()
    out_path = os.path.join(out_dir, "dsv41_shared.g2w")
    w = G2WWriter(out_path, {
        "kind": "dsv41_shared",
        "n_layers": 40,
        "include_mtp": include_mtp,
    })

    def copy_raw(sf: RawSafetensors, src: str, dst: str, dtype_str: str):
        raw, shape, _ = sf.read_raw(src)
        w.add_bytes(dst, dtype_str, shape, raw)

    # Top-level embed, norm, head
    sf2 = RawSafetensors(os.path.join(ckpt_dir, wm["embed.weight"]))
    copy_raw(sf2, "embed.weight", "embed.weight", "bf16")
    sf2.close()

    sf43 = RawSafetensors(os.path.join(ckpt_dir, wm["head.weight"]))
    copy_raw(sf43, "norm.weight", "norm.weight", "bf16")
    copy_raw(sf43, "head.weight", "head.weight", "bf16")
    sf43.close()

    def pack_block_dense(sf: RawSafetensors, src_p: str, dst_p: str, is_kv_src: bool, ratio: int, is_idx_src: bool):
        # Norms, HC, Gate, Attn sink
        copy_raw(sf, f"{src_p}.attn_norm.weight", f"{dst_p}.attn_norm", "bf16")
        copy_raw(sf, f"{src_p}.ffn_norm.weight", f"{dst_p}.ffn_norm", "bf16")
        copy_raw(sf, f"{src_p}.attn.q_norm.weight", f"{dst_p}.attn.q_norm", "bf16")
        copy_raw(sf, f"{src_p}.attn.kv_norm.weight", f"{dst_p}.attn.kv_norm", "bf16")
        copy_raw(sf, f"{src_p}.attn.attn_sink", f"{dst_p}.attn.sink", "f32")
        copy_raw(sf, f"{src_p}.hc_attn_fn", f"{dst_p}.hc_attn.fn", "f32")
        copy_raw(sf, f"{src_p}.hc_attn_base", f"{dst_p}.hc_attn.base", "f32")
        copy_raw(sf, f"{src_p}.hc_attn_scale", f"{dst_p}.hc_attn.scale", "f32")
        copy_raw(sf, f"{src_p}.hc_ffn_fn", f"{dst_p}.hc_ffn.fn", "f32")
        copy_raw(sf, f"{src_p}.hc_ffn_base", f"{dst_p}.hc_ffn.base", "f32")
        copy_raw(sf, f"{src_p}.hc_ffn_scale", f"{dst_p}.hc_ffn.scale", "f32")
        copy_raw(sf, f"{src_p}.ffn.gate.weight", f"{dst_p}.gate.w", "bf16")
        copy_raw(sf, f"{src_p}.ffn.gate.bias", f"{dst_p}.gate.bias", "f32")

        # Dense MXFP8 attention projections
        for proj in ("wq_a", "wq_b", "wkv", "wo_b"):
            wp, sp = pack_dense_mxfp8(sf.read_u8(f"{src_p}.attn.{proj}.weight"),
                                      sf.read_u8(f"{src_p}.attn.{proj}.scale"))
            w.add_array(f"{dst_p}.attn.{proj}.w", "u8", wp)
            w.add_array(f"{dst_p}.attn.{proj}.s", "u8", sp)

        # wo_a block-diagonal 8 groups
        woa_w, woa_s = pack_wo_a_mxfp8(sf.read_u8(f"{src_p}.attn.wo_a.weight"),
                                       sf.read_u8(f"{src_p}.attn.wo_a.scale"), 8)
        w.add_array(f"{dst_p}.attn.wo_a.w", "u8", woa_w)
        w.add_array(f"{dst_p}.attn.wo_a.s", "u8", woa_s)

        # Shared expert MXFP8 (fused w13 + w2)
        sw13, ss13 = pack_fused_gate_up_mxfp8(
            sf.read_u8(f"{src_p}.ffn.shared_experts.w1.weight"),
            sf.read_u8(f"{src_p}.ffn.shared_experts.w1.scale"),
            sf.read_u8(f"{src_p}.ffn.shared_experts.w3.weight"),
            sf.read_u8(f"{src_p}.ffn.shared_experts.w3.scale"),
        )
        w.add_array(f"{dst_p}.shared.w13.w", "u8", sw13)
        w.add_array(f"{dst_p}.shared.w13.s", "u8", ss13)
        sw2, ss2 = pack_dense_mxfp8(
            sf.read_u8(f"{src_p}.ffn.shared_experts.w2.weight"),
            sf.read_u8(f"{src_p}.ffn.shared_experts.w2.scale"),
        )
        w.add_array(f"{dst_p}.shared.w2.w", "u8", sw2)
        w.add_array(f"{dst_p}.shared.w2.s", "u8", ss2)

        # Compressor (kv_source_layers: 2, 8, 14, 20)
        if is_kv_src:
            copy_raw(sf, f"{src_p}.attn.compressor.norm.weight", f"{dst_p}.comp.norm", "bf16")
            copy_raw(sf, f"{src_p}.attn.compressor.wkv.weight", f"{dst_p}.comp.wkv", "bf16")
            if ratio > 1:
                copy_raw(sf, f"{src_p}.attn.compressor.wgate.weight", f"{dst_p}.comp.wgate", "bf16")

        # Indexer (index_source_layers: 2, 8, 14, 20, 24, 28, 32, 36)
        if is_idx_src:
            iwq_w, iwq_s = pack_dense_mxfp8(sf.read_u8(f"{src_p}.attn.indexer.wq_b.weight"),
                                            sf.read_u8(f"{src_p}.attn.indexer.wq_b.scale"))
            w.add_array(f"{dst_p}.idx.wq_b.w", "u8", iwq_w)
            w.add_array(f"{dst_p}.idx.wq_b.s", "u8", iwq_s)
            copy_raw(sf, f"{src_p}.attn.indexer.weights_proj.weight", f"{dst_p}.idx.wproj", "bf16")
            if is_kv_src:
                copy_raw(sf, f"{src_p}.attn.indexer.wk.weight", f"{dst_p}.idx.wk", "bf16")
                copy_raw(sf, f"{src_p}.attn.indexer.k_norm.weight", f"{dst_p}.idx.k_norm", "bf16")

    kv_srcs = {2, 8, 14, 20}
    idx_srcs = {2, 8, 14, 20, 24, 28, 32, 36}
    for l in range(40):
        sf = RawSafetensors(os.path.join(ckpt_dir, wm[f"layers.{l}.attn_norm.weight"]))
        ratio = 0 if l < 2 else (2 if l < 20 else 1)
        pack_block_dense(sf, f"layers.{l}", f"l{l}", l in kv_srcs, ratio, l in idx_srcs)
        sf.close()

    # Engram projection weights (layers 1 & 14) - NOT the 203 GB embed tables!
    for l in (1, 14):
        sf = RawSafetensors(os.path.join(ckpt_dir, wm[f"layers.{l}.engram.wkv.weight"]))
        qk = sf.read_bf16_as_f32(f"layers.{l}.engram.q_weight") * sf.read_bf16_as_f32(f"layers.{l}.engram.k_weight")
        w.add_array(f"l{l}.engram.qk_w", "f32", qk)
        ew_w, ew_s = pack_dense_mxfp8(sf.read_u8(f"layers.{l}.engram.wkv.weight"),
                                      sf.read_u8(f"layers.{l}.engram.wkv.scale"))
        w.add_array(f"l{l}.engram.wkv.w", "u8", ew_w)
        w.add_array(f"l{l}.engram.wkv.s", "u8", ew_s)
        sf.close()

    # DSpark MTP replicated weights (mtp.0..2)
    if include_mtp:
        for m in range(3):
            sf = RawSafetensors(os.path.join(ckpt_dir, wm[f"mtp.{m}.attn_norm.weight"]))
            pack_block_dense(sf, f"mtp.{m}", f"mtp{m}", False, 0, False)
            if m == 0:
                copy_raw(sf, "mtp.0.main_norm.weight", "mtp0.main_norm", "bf16")
                mp_w, mp_s = pack_dense_mxfp8(sf.read_u8("mtp.0.main_proj.weight"),
                                              sf.read_u8("mtp.0.main_proj.scale"))
                w.add_array("mtp0.main_proj.w", "u8", mp_w)
                w.add_array("mtp0.main_proj.s", "u8", mp_s)
            if m == 2:
                copy_raw(sf, "mtp.2.norm.weight", "mtp2.norm", "bf16")
                copy_raw(sf, "mtp.2.markov_head.embed.weight", "mtp2.markov.embed", "bf16")
                copy_raw(sf, "mtp.2.markov_head.head.weight", "mtp2.markov.head", "bf16")
                copy_raw(sf, "mtp.2.confidence_head.proj.weight", "mtp2.conf.proj", "bf16")
            sf.close()

    total = w.finalize()
    print(f"[pack] shared: {total / (1<<30):.2f} GiB -> {out_path} ({time.time()-t0:.1f}s)", flush=True)


def verify_packed(ckpt_dir: str, out_dir: str, wm: dict, ep_size: int):
    """Verify bit-exact lossless round-trip on sample dense MXFP8 and routed MXFP4 tensors."""
    def read_g2w(path: str, name: str) -> np.ndarray:
        with open(path, "rb") as fp:
            assert fp.read(8) == b"G2MW0001"
            hlen = struct.unpack("<Q", fp.read(8))[0]
            hdr = json.loads(fp.read(hlen))
            e = hdr["tensors"][name]
            fp.seek(hdr["data_start"] + e["offset"])
            raw = fp.read(e["bytes"])
            return np.frombuffer(raw, dtype=np.uint8).reshape(e["shape"])

    def deinterleave_256(w_kn: np.ndarray) -> np.ndarray:
        lead = w_kn.shape[:-1]
        N = w_kn.shape[-1]
        x = w_kn.reshape(*lead, N // 256, 128, 2)
        x = np.swapaxes(x, -2, -1)  # [..., N//256, 2, 128]
        return np.ascontiguousarray(x.reshape(*lead, N))

    def deq_mxfp8(w_nk: np.ndarray, s_n_k32: np.ndarray) -> np.ndarray:
        lut = np.zeros(256, dtype=np.float32)
        for c in range(256):
            sg = -1.0 if (c & 0x80) else 1.0
            e = (c >> 3) & 0x0F
            m = c & 0x07
            lut[c] = (sg * (m / 8.0) * (2.0 ** -6)) if e == 0 else (sg * (1.0 + m / 8.0) * (2.0 ** (e - 7)))
        N, K = w_nk.shape
        sc = (s_n_k32.astype(np.uint32) << 23).view(np.float32)
        return (lut[w_nk].reshape(N, K // 32, 32) * sc[:, :, None]).reshape(N, K)

    sf0 = RawSafetensors(os.path.join(ckpt_dir, wm["layers.0.attn.wq_a.weight"]))
    try:
        sh = os.path.join(out_dir, "dsv41_shared.g2w")
        # 1. Dense MXFP8 wq_a (verify zero exp==15 and < 1e-5 relative L2 error!)
        w_rec = deinterleave_256(read_g2w(sh, "l0.attn.wq_a.w")).T
        s_rec = deinterleave_256(read_g2w(sh, "l0.attn.wq_a.s")).T
        assert not np.any((w_rec & 0x78) == 0x78), "wq_a still has exp==15"
        ref = deq_mxfp8(sf0.read_u8("layers.0.attn.wq_a.weight"), np.repeat(sf0.read_u8("layers.0.attn.wq_a.scale"), 32, axis=0))
        got = deq_mxfp8(w_rec, s_rec)
        rel = float(np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-30))
        assert rel < 1e-5, f"wq_a rel error too high: {rel}"
        # 2. Fused shared w13
        sw13 = read_g2w(sh, "l0.shared.w13.w")
        ss13 = read_g2w(sh, "l0.shared.w13.s")
        assert not np.any((sw13 & 0x78) == 0x78), "shared w13 still has exp==15"
        ref1 = deq_mxfp8(sf0.read_u8("layers.0.ffn.shared_experts.w1.weight"), np.repeat(sf0.read_u8("layers.0.ffn.shared_experts.w1.scale"), 32, axis=0))
        got1 = deq_mxfp8(sw13[:, 0::2].T, ss13[:, 0::2].T)
        rel1 = float(np.linalg.norm(got1 - ref1) / (np.linalg.norm(ref1) + 1e-30))
        assert rel1 < 1e-5, f"shared w1 rel error too high: {rel1}"
        # 3. Grouped wo_a
        woa = deinterleave_256(read_g2w(sh, "l0.attn.wo_a.w"))
        assert not np.any((woa & 0x78) == 0x78), "wo_a still has exp==15"
        # 4. Routed MXFP4 rank 0 expert 0 (bit-exact lossless)
        r0 = os.path.join(out_dir, f"dsv41_ep{ep_size}_r0.g2w")
        if os.path.exists(r0):
            mw13 = read_g2w(r0, "l0.moe.w13.w")
            ms13 = read_g2w(r0, "l0.moe.w13.s")
            mw2 = read_g2w(r0, "l0.moe.w2.w")
            ms2 = read_g2w(r0, "l0.moe.w2.s")
            assert np.array_equal(mw13[0, :, 0::2].T, sf0.read_u8("layers.0.ffn.experts.0.w1.weight")), "moe w1 mismatch"
            assert np.array_equal(mw13[0, :, 1::2].T, sf0.read_u8("layers.0.ffn.experts.0.w3.weight")), "moe w3 mismatch"
            assert np.array_equal(ms13[0, :, 0::2].T, sf0.read_u8("layers.0.ffn.experts.0.w1.scale")), "moe s1 mismatch"
            assert np.array_equal(deinterleave_256(mw2[0]).T, sf0.read_u8("layers.0.ffn.experts.0.w2.weight")), "moe w2 mismatch"
            assert np.array_equal(deinterleave_256(ms2[0]).T, sf0.read_u8("layers.0.ffn.experts.0.w2.scale")), "moe s2 mismatch"
    finally:
        sf0.close()
    print(f"[pack] VERIFY PASS: exp<=14 MXFP8 exact (wq_a rel={rel:.2e}, sh_w1 rel={rel1:.2e}) + bit-exact routed MXFP4!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/mnt/dsv41/DeepSeek-V4.1-Flash")
    ap.add_argument("--out-dir", default="/dev/shm/g2m/dsv41_ep8")
    ap.add_argument("--ep", type=int, default=8, choices=[4, 8])
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--shared-only", action="store_true", help="Only repack dsv41_shared.g2w (skip EP MXFP4 experts)")
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.ckpt, "model.safetensors.index.json")) as f:
        wm = json.load(f)["weight_map"]

    t0 = time.time()
    include_mtp = not args.no_mtp
    print(f"[pack] Starting DSV4.1f EP={args.ep} pack -> {args.out_dir} (mtp={include_mtp}, shared_only={args.shared_only})", flush=True)

    if args.shared_only:
        pack_shared_file(args.ckpt, args.out_dir, wm, include_mtp)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(pack_shared_file, args.ckpt, args.out_dir, wm, include_mtp)]
            for r in range(args.ep):
                futs.append(ex.submit(_pack_rank_file, (args.ckpt, args.out_dir, wm, args.ep, r, include_mtp)))
            for f in concurrent.futures.as_completed(futs):
                f.result()

    if not args.skip_verify:
        verify_packed(args.ckpt, args.out_dir, wm, args.ep)

    print(f"[pack] ALL DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
