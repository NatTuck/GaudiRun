#!/usr/bin/env python3
"""
Lossless multi-process .g2w weight packer for AngelSlim/DS-V4.1-Flash-DFly2-B6 (DP8xEP8 / DP4xEP4).
Pure Python + NumPy (no PyTorch required).

Produces:
  - <out_dir>/dfly2_shared.g2w      (~1.62 GiB, BF16 dense backbone + mtp_fusion + hidden/attentive correction)
  - <out_dir>/dfly2_ep<W>_r<r>.g2w  (~0.85 GiB/rank for W=8, ~1.70 GiB/rank for W=4, routed MXFP4 experts)

All BF16 projections are pre-transposed to exact Gaudi2 Direct MME operand-B layouts so startup is zero-transpose!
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
    assert w_kn.shape[-1] % 256 == 0, w_kn.shape
    lead = w_kn.shape[:-1]
    N = w_kn.shape[-1]
    x = w_kn.reshape(*lead, N // 256, 2, 128)
    x = np.swapaxes(x, -2, -1)
    return np.ascontiguousarray(x.reshape(*lead, N))


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    # Round-to-nearest-even
    lsb = (u32 >> 16) & np.uint32(1)
    u32 = u32 + np.uint32(0x7FFF) + lsb
    return (u32 >> 16).astype(np.uint16)


class RawSafetensors:
    def __init__(self, path: str):
        self.path = path
        self.fp = open(path, "rb")
        hdr_len = struct.unpack("<Q", self.fp.read(8))[0]
        self.hdr = json.loads(self.fp.read(hdr_len))
        self.base = 8 + hdr_len

    def close(self):
        self.fp.close()

    def read_raw(self, name: str) -> tuple[bytes, list[int], str]:
        m = self.hdr[name]
        o0, o1 = m["data_offsets"]
        self.fp.seek(self.base + o0)
        return self.fp.read(o1 - o0), m["shape"], m["dtype"]

    def read_u8(self, name: str) -> np.ndarray:
        raw, shape, _ = self.read_raw(name)
        return np.frombuffer(raw, dtype=np.uint8).reshape(shape)

    def read_bf16_u16(self, name: str) -> np.ndarray:
        raw, shape, dt = self.read_raw(name)
        assert dt == "BF16", (name, dt)
        return np.frombuffer(raw, dtype=np.uint16).reshape(shape)

    def read_f32(self, name: str) -> np.ndarray:
        raw, shape, dt = self.read_raw(name)
        assert dt == "F32", (name, dt)
        return np.frombuffer(raw, dtype=np.float32).reshape(shape)


class G2WWriter:
    def __init__(self, path: str, meta: dict):
        self.path = path
        self.meta = meta
        self.entries = {}
        self.cur_off = 0
        self.header_reserve = 2 * 1024 * 1024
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


def _convert_layer_experts(ckpt_dir: str, shard_fn: str, layer_idx: int, e_start: int, e_count: int):
    sf = RawSafetensors(os.path.join(ckpt_dir, shard_fn))
    try:
        w13 = np.empty((e_count, 2560, 4608), dtype=np.uint8)
        s13 = np.empty((e_count, 160, 4608), dtype=np.uint8)
        w2 = np.empty((e_count, 1152, 5120), dtype=np.uint8)
        s2 = np.empty((e_count, 72, 5120), dtype=np.uint8)
        for le in range(e_count):
            ge = e_start + le
            p = f"model.layers.{layer_idx}.ffn.experts.{ge}"
            w1 = sf.read_u8(f"{p}.w1.weight")
            w3 = sf.read_u8(f"{p}.w3.weight")
            sc1 = sf.read_u8(f"{p}.w1.scale")
            sc3 = sf.read_u8(f"{p}.w3.scale")
            w13[le, :, 0::2] = w1.T
            w13[le, :, 1::2] = w3.T
            s13[le, :, 0::2] = sc1.T
            s13[le, :, 1::2] = sc3.T

            w2_raw = sf.read_u8(f"{p}.w2.weight")
            sc2_raw = sf.read_u8(f"{p}.w2.scale")
            w2[le] = interleave_256(np.ascontiguousarray(w2_raw.T))
            s2[le] = interleave_256(np.ascontiguousarray(sc2_raw.T))
        return w13, s13, w2, s2
    finally:
        sf.close()


def _pack_rank_file(args):
    ckpt_dir, out_dir, wm, ep_size, rank = args
    t0 = time.time()
    out_path = os.path.join(out_dir, f"dfly2_ep{ep_size}_r{rank}.g2w")
    e_loc = 128 // ep_size
    e_start = rank * e_loc
    w = G2WWriter(out_path, {
        "kind": "dfly2_ep_experts",
        "ep_size": ep_size,
        "rank": rank,
        "n_layers": 3,
        "n_local_experts": e_loc,
        "expert_start": e_start,
    })
    for m in range(3):
        fn = wm[f"model.layers.{m}.ffn.experts.{e_start}.w1.weight"]
        w13, s13, w2, s2 = _convert_layer_experts(ckpt_dir, fn, m, e_start, e_loc)
        w.add_array(f"dfly{m}.moe.w13.w", "u8", w13)
        w.add_array(f"dfly{m}.moe.w13.s", "u8", s13)
        w.add_array(f"dfly{m}.moe.w2.w", "u8", w2)
        w.add_array(f"dfly{m}.moe.w2.s", "u8", s2)
    total = w.finalize()
    print(f"[pack_dfly2] rank {rank}/{ep_size}: {total / (1<<30):.2f} GiB -> {out_path} ({time.time()-t0:.1f}s)", flush=True)
    return out_path


def pack_shared_file(ckpt_dir: str, out_dir: str, wm: dict, cfg: dict):
    t0 = time.time()
    out_path = os.path.join(out_dir, "dfly2_shared.g2w")
    dfly_cfg = cfg.get("dfly_config", {})
    w = G2WWriter(out_path, {
        "kind": "dfly2_shared",
        "n_layers": 3,
        "block_size": int(dfly_cfg.get("block_size", 6)),
        "target_kv_layers": dfly_cfg.get("target_kv_layers", [28, 32, 36]),
        "target_index_layers": dfly_cfg.get("target_index_layers", [28, 32, 36]),
        "mask_token_id": int(dfly_cfg.get("mask_token_id", 128799)),
    })

    def copy_raw(sf: RawSafetensors, src: str, dst: str, dtype_str: str):
        raw, shape, _ = sf.read_raw(src)
        w.add_bytes(dst, dtype_str, shape, raw)

    # 3 DFly2 MoE Backbone Layers (BF16 dense pre-transposed for Direct MME!)
    for m in range(3):
        sp = f"model.layers.{m}"
        dp = f"dfly{m}"
        sf = RawSafetensors(os.path.join(ckpt_dir, wm[f"{sp}.attn_norm.weight"]))
        try:
            copy_raw(sf, f"{sp}.attn_norm.weight", f"{dp}.attn_norm", "bf16")
            copy_raw(sf, f"{sp}.ffn_norm.weight", f"{dp}.ffn_norm", "bf16")
            copy_raw(sf, f"{sp}.attn.q_norm.weight", f"{dp}.attn.q_norm", "bf16")
            copy_raw(sf, f"{sp}.attn.kv_norm.weight", f"{dp}.attn.kv_norm", "bf16")
            copy_raw(sf, f"{sp}.attn.attn_sink", f"{dp}.attn.sink", "f32")

            # mHC (keep both F32 and BF16 for MME d_hcmix_t*!)
            for kind in ("attn", "ffn"):
                fn_f32 = sf.read_f32(f"{sp}.hc_{kind}_fn")  # [24, 20480]
                w.add_array(f"{dp}.hc_{kind}.fn", "f32", fn_f32)
                w.add_array(f"{dp}.hc_{kind}.fn_bf16", "bf16", f32_to_bf16_u16(fn_f32))
                copy_raw(sf, f"{sp}.hc_{kind}_base", f"{dp}.hc_{kind}.base", "f32")
                copy_raw(sf, f"{sp}.hc_{kind}_scale", f"{dp}.hc_{kind}.scale", "f32")

            # Router gate (tb=true -> [128, 5120] BF16)
            copy_raw(sf, f"{sp}.ffn.gate.weight", f"{dp}.gate.w", "bf16")
            copy_raw(sf, f"{sp}.ffn.gate.bias", f"{dp}.gate.bias", "f32")

            # Attention BF16 projections (tb=false -> [K, N])
            for proj in ("wq_a", "wq_b", "wkv", "wo_b"):
                mat = sf.read_bf16_u16(f"{sp}.attn.{proj}.weight")  # [N, K]
                w.add_array(f"{dp}.attn.{proj}", "bf16", np.ascontiguousarray(mat.T))

            # wo_a: [8192, 4096] -> [8, 1024, 4096] -> [8, 4096, 1024] (tb=false per group)
            woa = sf.read_bf16_u16(f"{sp}.attn.wo_a.weight").reshape(8, 1024, 4096)
            w.add_array(f"{dp}.attn.wo_a", "bf16", np.ascontiguousarray(np.swapaxes(woa, 1, 2)))

            # Shared expert BF16: fused sh13 in exact dsv41_bf16_swiglu 256-col tile [gate 0..127 | up 128..255]!
            sw1 = sf.read_bf16_u16(f"{sp}.ffn.shared_experts.w1.weight")  # [2304, 5120]
            sw3 = sf.read_bf16_u16(f"{sp}.ffn.shared_experts.w3.weight")  # [2304, 5120]
            sh13 = np.empty((5120, 18, 2, 128), dtype=np.uint16)
            sh13[:, :, 0, :] = sw1.T.reshape(5120, 18, 128)
            sh13[:, :, 1, :] = sw3.T.reshape(5120, 18, 128)
            w.add_array(f"{dp}.shared.w13", "bf16", sh13.reshape(5120, 4608))

            sw2 = sf.read_bf16_u16(f"{sp}.ffn.shared_experts.w2.weight")  # [5120, 2304]
            w.add_array(f"{dp}.shared.w2", "bf16", np.ascontiguousarray(sw2.T))
        finally:
            sf.close()

    # Shard 4: final_norm, mtp_fusion, hidden_correction, attentive_correction
    sf4 = RawSafetensors(os.path.join(ckpt_dir, wm["model.final_norm.weight"]))
    try:
        copy_raw(sf4, "model.final_norm.weight", "dfly.final_norm", "bf16")

        # MTP fusion (slot0): eh_proj [5120, 10240] -> transposed [10240, 5120] BF16 (tb=false)
        copy_raw(sf4, "model.mtp_fusion.enorm.weight", "dfly.mtp_fusion.enorm", "bf16")
        copy_raw(sf4, "model.mtp_fusion.hnorm.weight", "dfly.mtp_fusion.hnorm", "bf16")
        copy_raw(sf4, "model.mtp_fusion.gate", "dfly.mtp_fusion.gate", "bf16")
        eh = sf4.read_bf16_u16("model.mtp_fusion.eh_proj.weight")  # [5120, 10240]
        w.add_array("dfly.mtp_fusion.eh_proj", "bf16", np.ascontiguousarray(eh.T))

        # Hidden correction + Attentive correction:
        # Fuse ALL 5 [h_norm; e_norm] input projections into TWO [5120, 12096] BF16 matrices:
        #   hc_in_h [5120, 12096] (for precomputing h_norm half ONCE across all 6*B slots!)
        #   hc_in_e [5120, 12096] (for per-slot e_norm half in 1 single MME call!)
        # Column layout along N=12096:
        #   [0..5119]     : gate_proj (5120)
        #   [5120..10239] : up_proj   (5120)
        #   [10240..11519]: q_in      (1280)
        #   [11520..12031]: kv_in     (512)
        #   [12032..12095]: block_gate (64)
        copy_raw(sf4, "model.hidden_correction.hidden_norm.weight", "dfly.hc.hidden_norm", "bf16")
        copy_raw(sf4, "model.hidden_correction.embed_norm.weight", "dfly.hc.embed_norm", "bf16")
        gp = sf4.read_bf16_u16("model.hidden_correction.gate_proj.weight")             # [5120, 10240]
        up = sf4.read_bf16_u16("model.hidden_correction.up_proj.weight")               # [5120, 10240]
        qi = sf4.read_bf16_u16("model.hidden_correction.attention.q_in.weight")        # [1280, 10240]
        ki = sf4.read_bf16_u16("model.hidden_correction.attention.kv_in.weight")       # [512, 10240]
        bg = sf4.read_bf16_u16("model.hidden_correction.attention.block_gate.weight")  # [64, 10240]

        hc_in_h = np.concatenate([gp[:, :5120].T, up[:, :5120].T, qi[:, :5120].T, ki[:, :5120].T, bg[:, :5120].T], axis=1)
        hc_in_e = np.concatenate([gp[:, 5120:].T, up[:, 5120:].T, qi[:, 5120:].T, ki[:, 5120:].T, bg[:, 5120:].T], axis=1)
        assert hc_in_h.shape == (5120, 12096) and hc_in_e.shape == (5120, 12096)
        w.add_array("dfly.hc.in_h", "bf16", np.ascontiguousarray(hc_in_h))
        w.add_array("dfly.hc.in_e", "bf16", np.ascontiguousarray(hc_in_e))

        dn = sf4.read_bf16_u16("model.hidden_correction.down_proj.weight")             # [5120, 5120]
        w.add_array("dfly.hc.down", "bf16", np.ascontiguousarray(dn.T))

        # Attentive correction attention projections (tb=false -> [K, N])
        copy_raw(sf4, "model.hidden_correction.attention.q_norm.weight", "dfly.ac.q_norm", "bf16")
        copy_raw(sf4, "model.hidden_correction.attention.kv_norm.weight", "dfly.ac.kv_norm", "bf16")
        copy_raw(sf4, "model.hidden_correction.attention.attn_sink", "dfly.ac.attn_sink", "f32")
        copy_raw(sf4, "model.hidden_correction.attention.block_sink", "dfly.ac.block_sink", "f32")
        # Transpose [64, 16] -> [16, 64] so dim0=64 heads is contiguous for single 256-byte TPC vector load!
        w.add_array("dfly.ac.block_rel_bias", "f32", np.ascontiguousarray(sf4.read_f32("model.hidden_correction.attention.block_rel_bias").T))
        w.add_array("dfly.ac.block_gate_bias", "f32", np.ascontiguousarray(sf4.read_f32("model.hidden_correction.attention.block_gate_bias").T))

        ac_wqb = sf4.read_bf16_u16("model.hidden_correction.attention.wq_b.weight")  # [32768, 1280]
        w.add_array("dfly.ac.wq_b", "bf16", np.ascontiguousarray(ac_wqb.T))
        ac_woa = sf4.read_bf16_u16("model.hidden_correction.attention.wo_a.weight").reshape(8, 1024, 4096)
        w.add_array("dfly.ac.wo_a", "bf16", np.ascontiguousarray(np.swapaxes(ac_woa, 1, 2)))
        ac_wob = sf4.read_bf16_u16("model.hidden_correction.attention.wo_b.weight")  # [5120, 8192]
        w.add_array("dfly.ac.wo_b", "bf16", np.ascontiguousarray(ac_wob.T))
    finally:
        sf4.close()

    total = w.finalize()
    print(f"[pack_dfly2] shared: {total / (1<<30):.2f} GiB -> {out_path} ({time.time()-t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="./models/DS-V4.1-Flash-DFly2-B6")
    ap.add_argument("--out-dir", default="/dev/shm/g2m/dfly2_ep8")
    ap.add_argument("--ep", type=int, default=8, choices=[4, 8])
    ap.add_argument("--workers", type=int, default=9)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.ckpt, "config.json")) as f:
        cfg = json.load(f)
    with open(os.path.join(args.ckpt, "model.safetensors.index.json")) as f:
        wm = json.load(f)["weight_map"]

    t0 = time.time()
    print(f"[pack_dfly2] Packing DFly2-B6 EP={args.ep} -> {args.out_dir}", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(pack_shared_file, args.ckpt, args.out_dir, wm, cfg)]
        for r in range(args.ep):
            futs.append(ex.submit(_pack_rank_file, (args.ckpt, args.out_dir, wm, args.ep, r)))
        for f in concurrent.futures.as_completed(futs):
            f.result()
    print(f"[pack_dfly2] ALL DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
