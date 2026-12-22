<div align="center">

# GaudiRun

Standalone multi-model C++20 inference engine for **DeepSeek-V4.1-Flash** & **Mistral 5** on 1x–8x Intel Gaudi2 (HL-225)

[![Models](https://img.shields.io/badge/Models-DeepSeek--V4.1--Flash_%7C_Mistral_5-4F46E5.svg)](#benchmarks)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)](CMakeLists.txt)
[![Hardware](https://img.shields.io/badge/Intel_Gaudi2-1x--8x_HL--225-0071C5.svg)](#quick-start)
[![Prefill](https://img.shields.io/badge/Cold_Prefill-Up_to_35.8K_tok%2Fs-0EA5E9.svg)](#cold-prefill-16k-to-1m-and-persistent-nvme-cache)
[![Context](https://img.shields.io/badge/Context-1M_Tokens-2E8B57.svg)](#cold-prefill-16k-to-1m-and-persistent-nvme-cache)
[![Multimodal](https://img.shields.io/badge/Vision_%26_Video-0_B_HBM-FF6F00.svg)](#host-cpu-image-and-video-understanding)

**English** | [简体中文](README.zh-CN.md)

<p>
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#host-cpu-image-and-video-understanding">Vision &amp; Video</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#architecture-and-key-ideas">Architecture</a> ·
  <a href="#whats-new-in-v20-ranked-by-impact">What's New</a> ·
  <a href="#acknowledgements-and-license">Acknowledgements</a> ·
  <a href="https://www.bilibili.com/video/BV1yJULzsE8J/">Demo Video</a>
</p>

</div>

---

**GaudiRun** is a standalone, OpenAI-compatible C++20 inference engine for **1x–8x Intel Gaudi2 (HL-225)** with no PyTorch, vLLM, or runtime graph compilation. A single `g2m_server` binary (`--arch auto | dsv41 | mistral5`) runs both **DeepSeek-V4.1-Flash** (384-expert MoE, 1M context, zero-HBM host-CPU vision & video) and **Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`)** (512-expert MXFP4 MoE, MTP-3, on-HPU Pixtral Vision, zero Synapse MME capture, native RoCEv2). Driven by static Direct-SCAL command buffers, GaudiRun delivers standout **long-context prefill**: up to **`35.8K tok/s` cold** (`128K` in `3.66 s`, `1M` in `40.95 s`), **`27.8x` warm Radix hits** (`1M` in `1.48 s`), **`23.1x` post-restart NVMe hits** (`100K` in `0.288 s`), and **`34x–103x` partial prefix hits beyond 64K** (`750K` in `0.46–1.40 s`).

| Model & Mode | Layout | Best For | Prefill & Prefix Reuse Highlights | Cold Decode Highlights |
| :--- | :--- | :--- | :--- | :--- |
| **DeepSeek-V4.1-Flash** · 8c interactive | 8x HL-225 (`DP2xTP4`) | Chat, coding agents, vision/video, 1M | `18.0K–20.2K tok/s` cold; `750K` partial hit `0.46–1.40 s` | `236.8 tok/s` C=1 4K, `544–568` Prompt Lookup |
| **DeepSeek-V4.1-Flash** · 8c throughput | 8x HL-225 (`DP8xEP8`) | High concurrency (`C=32–128`), fast prefill | **`30.0K–35.8K tok/s` cold** (`1M 40.95 s`); `1M` Radix `1.48 s` | `4,037–4,094 tok/s` C=64, peak `6,133` C=128, `32x1M` HBM |
| **DeepSeek-V4.1-Flash** · 4c compact | 4x HL-225 (`TP4xEP4`) | Half-node 1M serving (up to `C=64`) | `1M` paged + host offload (`1.53 GiB` free HBM) | `184.5 tok/s` C=1 4K, `140.9` 120K, `1,324` 1M C=64 |
| **Mistral 5** (`NemoChonk-Nano-95B`) | 1x / 2x / 4x HL-225 | Flexible 1–4 card serving, HPU vision | `2c TP2` 64K `4.53K`; `4c TP4` 64K **`4.72K–7.48K`**, `9/9` Needle | `DP4` `C=32 1,284–1,293`; `TP2` `C=1 192.8/228.9` |

Measured on 1x–8x HL-225 (`94.97 GiB` usable HBM/card, dual-socket Xeon Platinum 8375C, SynapseAI 1.24.1). Unless marked as cache hits, benchmarks run cold with prefix caching disabled.

---

## Benchmarks

### Decode Scaling (Single Stream to 128 Streams, 4K to 1M)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/decode-scaling-dark.svg">
    <img src="docs/images/decode-scaling-light.svg" alt="GaudiRun decode performance from single stream to 128 streams across 4K to 1M context on 4x and 8x Intel Gaudi2" width="960">
  </picture>
</p>

On **DeepSeek-V4.1-Flash**, 8-card low-latency averages `236.8 tok/s` (`15.7 ms/step`) at C=1 4K (peaking at `290.0 tok/s`) and holds `179.8 tok/s` at 120K; 4-card compact reaches `184.5 tok/s` at 4K and `140.9 tok/s` at 120K with 64-slot offload (`156.8 tok/s` pure HBM). At high concurrency, 8-card throughput sustains `4,037 / 4,094 tok/s` at C=64 (4K/16K), peaks at `6,133 tok/s` at C=128, and runs `32x1M` purely in HBM (`88.3 ms/step`); 4-card 1M hits `1,324 tok/s` at C=64 with exact `1.53 GiB` free HBM and zero command-pool evictions.

- **Prompt Lookup**: lifts code editing / RAG from `332–336` to `544–568 tok/s` on 8c (`289–345` on 4c), greedy bit-exact.
- **Guided JSON & tool calling**: `100%` compliant at C=1 and C=32 with `0.00%` unconstrained overhead (`+0 B` HBM).
- **125K concurrent prefill anti-stall**: 512-token slicing keeps active chat at `ITL P50 = 26.9 ms`, `P99 = 184–187 ms`, `0` stalls.

### Cold Prefill (16K to 1M) and Persistent NVMe Cache

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/prefill-and-cache-dark.svg">
    <img src="docs/images/prefill-and-cache-light.svg" alt="GaudiRun cold prefill throughput from 16K to 1M tokens and post-restart persistent NVMe KV cache speedup" width="960">
  </picture>
</p>

Cold prefill in 8-card throughput mode reaches `30.0K tok/s` at 16K (`0.54 s`), `34.5K` at 32K (`0.95 s`), **`35.8K` at 128K (`3.66 s`)**, and **`25.6K` at 1M (`40.95 s`)** — matching HTTP E2E (`30.1K–35.6K`, `1M 25.8K`, `3/3` Needle). Eight-card interactive holds `18.0K–20.2K tok/s` (`1M 16.6K`).

For repeated prompts, in-RAM Radix caching cuts 1M TTFT from `41.2 s` to **`1.48 s` (`27.8x`)**. With optional NVMe persistence (`--prefix-disk-dir`), even a cold restart drops 16K TTFT to `0.145 s` (`8.8x`), 100K to **`0.288 s` (`23.1x`)**, and cached images to `0.090 s` (`25.8x`) — guarded by CRC32, model fingerprints, crash safety, and per-image SHA-256 salting. Beyond 64K, partial prefix hits avoid TTFT cliffs (`750K` cold `47.6 s` → **`0.46–1.40 s`**, `34x–103x`).

### Adaptive Speculation at High Concurrency

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/adaptive-speculation-dark.svg">
    <img src="docs/images/adaptive-speculation-light.svg" alt="GaudiRun adaptive speculation via physical bucket shrinking vs fixed 6-token speculation at C=128" width="960">
  </picture>
</p>

Naive masking inside fixed 6-token verification wastes static compute and slows C=128 by `19.7%–24.1%`. Enabled by default (`--smart-dyn-k auto`), GaudiRun physically rebinds high-entropy requests onto smaller pre-compiled buckets (`K=3`) or bypasses drafting (`K=1`, `0 ms` draft), gaining **`+18.1%` to `+44.9%` throughput** and **`-32.4%` to `-36.6%` `ITL P50`** at C=128 with `0 B` extra HBM. Accuracy holds `PPL 1.656315` vs `1.656263` BF16 oracle (`+0.000052`) and `0` argmax flips across `C=3–128`.

### Mistral 5 (`NemoChonk-Nano-95B`): Best 1-Card, 2-Card & 4-Card Regimes

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/mistral5-benchmarks-dark.svg">
    <img src="docs/images/mistral5-benchmarks-light.svg" alt="Mistral 5 best 1-card, 2-card TP2, and 4-card TP4/DP2xTP2/DP4 decode and prefill regimes on Intel Gaudi2" width="960">
  </picture>
</p>

- **1-Card (`262K`)**: fits on one 96 GiB HL-225 (`17.2 GiB` free), `~3.7K tok/s` 64K prefill, `113.4` (`B=1`) / `363.5 tok/s` (`B=8`) raw decode; scales cleanly to `4c DP4`.
- **2-Card `TP2` (`262K`, best 2c interactive & prefill)**: `42.4 GiB` free, `62K` cold prefill `4.53K tok/s` (`13.7 s`, `64K 3/3` Needle), `C=1 192.8 E2E / 228.9 steady` (`13.9 ms` ITL, short-prompt), `C=8 438.3 / 519.0 steady`.
- **4-Card (`TP4` 1M / `DP2xTP2` 512K / `DP4` 262K)**: `TP4` keeps `57.9 GiB` free, 64K prefill **`4.72K–7.48K tok/s`**, `64K/256K/1M 9/9` Needle, `C=1 160–163` multi-domain (`64K 178.9`, `1M 106.9`), `C=8 489.5`; `--profile throughput` hits `C=8 546–572` (`DP2xTP2`, 512K) or **`C=32 1,284–1,293 tok/s`** (`DP4`, 262K).

> All `555` text + `40` Pixtral vision MME templates synthesize natively on host (zero Synapse capture). On-HPU Pixtral Vision uses `~3.3 GiB` HBM on Rank 0 for images (`4/4` FP32 parity, `120.5 ms` smoke TTFT, `1024 MiB` host-RAM LRU cache); `video_url` video and remote URLs use the optional CPU sidecar via `--vision-fallback-endpoint`.

---

## Host-CPU Image and Video Understanding

For **DeepSeek-V4.1-Flash**, the `926 MiB` BF16 vision tower runs out-of-process on host AVX-512 cores via a zero-copy `/dev/shm` Unix-socket sidecar (`tools/vision_sidecar/server.py`, 8 workers, `1024 MiB` SHA-256 LRU cache), leaving **`100%` of HBM** for weights and KV (only a `60 KiB` routing bias on HPU). Native MP4 video decodes purely in memory with zero temp files, plus built-in decompression/pixel-bomb and SSRF defenses.

| Workload | Measured Latency | Parity & Overhead |
| :--- | :--- | :--- |
| Single image OCR / VQA | `~2.01 s` HTTP E2E | `18/18` argmax exact; `< 1.3%` impact on concurrent HPU decode |
| 8-image cold burst OCR | `3.75–4.41 s` sidecar (`5.27–6.56 s` E2E) | `8/8` exact (`8–11 ms` on cache hit) |
| 15s / 60s / 5min MP4 video | `6.45–7.78` / `7.37–9.02` / `9.86–12.41 s` (8c) | `3/3` temporal QA exact, `0` temp files, `0` leaks |

Under heavy parallel image bursts, host AVX-512 cores can saturate; deploy the same sidecar remotely with `--vision-endpoint http://<gpu-host>:8091 --vision-fallback-endpoint unix:///tmp/g2m_vision.sock` for automatic local CPU fallback.

---

## Quick Start

### Prerequisites

- **Hardware & OS**: 1x–8x Intel Gaudi2 HL-225 (`96 GiB` HBM/card), Ubuntu 22.04/24.04 with SynapseAI 1.24.1 (`tpc-clang`). Source builds need GCC 13+ (C++20), CMake 3.20+, Ninja, `zlib`, `libzstd`.
- **Host RAM (DeepSeek-V4.1-Flash)**: `64 GiB` minimum (NVMe Engram tiering), `128–256 GiB` sweet spot (`99.6%` decode speed), `512 GiB+` full-RAM residency.
- **MME Descriptors**: DeepSeek-V4.1-Flash requires a one-time `~40 MiB` capture per node (`g2m_direct_tool capture ./mme_descs 0` on 1 idle card). **Mistral 5 requires zero MME capture.**
- **KV Accuracy**: Native `MXFP4` (`V41-FP4`) KV matches BF16 oracle within `+0.000052` PPL (`0` argmax flips across `C=3–128`).

### Install

#### Option 1: Docker Compose (Recommended)

```bash
# Pull prebuilt PyTorch-free slim images (1.57 GB / ~380 MB compressed), or build locally:
# docker compose build gaudirun
docker pull ghcr.io/radohead/gaudirun:v2.0.0

# DeepSeek-V4.1-Flash: one-time MME capture (1 idle card) + weight packing
mkdir -p ./mme_descs
docker run --rm --runtime=habana -e HABANA_VISIBLE_MODULES=0 \
  -v "$PWD/mme_descs:/out" --entrypoint /opt/gaudirun/bin/g2m_direct_tool \
  ghcr.io/radohead/gaudirun:v2.0.0 capture /out 0
python3 tools/pack_dsv41_g2w.py --ckpt ./models/DeepSeek-V4.1-Flash --out-dir /dev/shm/g2m/dsv41_ep8

docker compose up -d                                                                     # text-only (:8080)
G2M_VISION_ENDPOINT=unix:///tmp/g2m_vision.sock docker compose --profile vision up -d   # + CPU vision/video
M5_MODULES=0,1 docker compose --profile mistral5 up -d                                   # Mistral 5 (no MME capture!)
```

Customize `HOST_MODELS_DIR`, `HOST_WEIGHTS_DIR`, `HABANA_VISIBLE_MODULES`, `G2M_PROFILE`, or `M5_MODULES` (`0` / `0,1` / `0,1,2,3`) via shell or `.env`. Pass `--build-arg BUILD_VISION=1` to bundle the vision venv inside the main image.

#### Option 2: Prebuilt Release Tarball

Download `gaudirun-<version>-synapse1.24.1-ubuntu24.04-x86_64.tar.gz` (or build with `bash tools/package_release.sh`), verify `.sha256`, extract, run `./bin/gaudirun capture-mme ./mme_descs 0` (DSV4.1 only), pack weights, and launch `./bin/gaudirun` (`tpc/*.o` and `scal-g2m.json` are auto-discovered).

#### Option 3: Build from Source

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/g2m_direct_tool capture ./mme_descs 0   # DSV4.1 only, one-time per node
python3 tools/pack_dsv41_g2w.py --ckpt /mnt/models/DeepSeek-V4.1-Flash --out-dir /dev/shm/g2m/dsv41_ep8
```

### Recommended Launch Presets

Defaults already enable port `8080`, 32 GiB RAM prefix cache, adaptive speculation (`--smart-dyn-k auto`), Prompt Lookup, Guided JSON, and 30 s graceful shutdown.

**DeepSeek-V4.1-Flash:**

- **8-card interactive + multimodal + 1M** (start `tools/vision_sidecar/server.py &` first if using vision):
  ```bash
  ./build/g2m_server --ckpt /mnt/models/DeepSeek-V4.1-Flash \
    --max-seq-len 1048576 --max-slots 64 --kv-paged 1 \
    --vision-endpoint unix:///tmp/g2m_vision.sock --prefix-disk-dir /var/cache/g2m/prefix_cache
  ```
- **8-card high-concurrency (`C=32–128`)** — add `--max-seq-len 1048576 --max-slots 4 --kv-paged 0` for pure-HBM `32x1M`, or `--hcl-fp32` for bit-exact hot swaps:
  ```bash
  ./build/g2m_server --ckpt /mnt/models/DeepSeek-V4.1-Flash \
    --profile throughput --max-seq-len 131072 --max-slots 16 --kv-paged 0
  ```
- **4-card compact 1M** (host-RAM KV offload; use `--max-seq-len 131072` for lower-latency short-context):
  ```bash
  HABANA_VISIBLE_MODULES=0,1,2,3 ./build/g2m_server --modules 0,1,2,3 \
    --ckpt /mnt/models/DeepSeek-V4.1-Flash --max-seq-len 1048576 --max-slots 64 --kv-paged 1
  ```

**Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`) — zero MME capture:**

```bash
python3 tools/pack_mistral5_g2w.py --model-dir /mnt/models/NemoChonk-Nano-95B-A7B-Preview --out /dev/shm/g2m/mistral5_nano.g2w
# Optional on-HPU Pixtral vision bundle:
python3 tools/extract_mistral5_vision.py --ckpt /mnt/models/NemoChonk-Nano-95B-A7B-Preview --out-dir /var/lib/g2m/vision --shm-dir /dev/shm/g2m/vision

./build/g2m_server --arch mistral5 --modules 0,1 \
  --ckpt /mnt/models/NemoChonk-Nano-95B-A7B-Preview --weights /dev/shm/g2m/mistral5_nano.g2w \
  --port 8082 --max-seq-len 262144 --prefix-cache-mb 16384
```

Best parameters by card count:
- **1-card (`262K`)**: `--modules 0 --max-seq-len 262144`
- **2-card `TP2` (`262K`, best 2c interactive & prefill)**: `--modules 0,1 --max-seq-len 262144`
- **4-card `TP4` (`1M`, best long-context)**: `--modules 0,1,2,3 --max-seq-len 1048576`
- **4-card throughput**: add `--profile throughput` (auto-picks `DP4` at `262K` or `DP2xTP2` at `512K`)
- **Optional**: add `--vision-endpoint hpu:///dev/shm/g2m/vision/mistral5_vision.bin` for on-HPU images (`~3.3 GiB` HBM on Rank 0; pair with `--vision-fallback-endpoint unix:///tmp/g2m_vision.sock` for video/remote URLs), or `--comm-backend native` for native RoCEv2 collectives.

### Engram RAM Residency & Low-RAM NVMe Tiering

On hosts below 512 GiB RAM, pack DeepSeek-V4.1's `~203 GiB` Engram tables once into a `188.83 GiB` single-file archive (`./build/g2m_pack_engram --ckpt ... --engram-meta ... --out /mnt/nvme/dsv41_engram.g2ep`). At runtime, shared TinyLFU caching + cross-rank singleflight + `io_uring` `O_DIRECT` eliminate duplicate TP4 reads and cut miss I/O in half:

- **`>= 512 GiB` (default)**: `--engram-residency auto` prewarms and 2 MiB-locks tables while budgeting `--prefix-cache-mb` headroom (plus `32 GiB` reserve), with background rewarm monitoring and optional `g2m_engram_keeper` for `0 s` restart reuse.
- **`~128 GiB` budget (sweet spot)**: append `--engram-pack /mnt/nvme/dsv41_engram.g2ep --engram-cache-gb 128 --engram-residency prewarm --engram-io-qd 0` — pins full L1 in RAM and caches L14 on NVMe, holding **`99.6%` of full-RAM C=1 decode** (`135.6` vs `136.1 tok/s`, exact PPL, `+0 B` HBM).
- **`16–64 GiB` budget**: same flags with `--engram-cache-gb 64 --engram-residency off` (`92.4%` C=1 decode, `0` I/O errors). Full methodology: [`docs/engram_residency_nvme_empirical_report.md`](docs/engram_residency_nvme_empirical_report.md).

### Beyond-64K Partial Prefix Recovery (Issue #5)

To eliminate partial prefix-cache TTFT cliffs above 64K and expose per-phase timings via `usage.prompt_cache_timing` (`cache_source`, `prefill_stage_used`, `restore_ms`, `stage_upload_ms`, `tail_prefill_ms`):

- **Radix-over-parked routing + overlapped 256-token prefill** keep warm hits on the fast path while respecting SWA bounds.
- **Stack-local 8K MME Streaming Indexer & 4K/8K chunked tiles** speed up dynamic tails and 4-card 140K indexing (`-33%` to `-43%`) with `+0 B` permanent HBM.
- **Native multi-DP parked-slot promotion** routes `delta > 16` tails onto full-cluster prefill staging even when `--prefix-cache-mb 0`, with zero `/dev/shm` leaks.
- **Headline 8-card result**: `750K` cold `47.6 s` → **`0.46–1.40 s`** (`34x–103x`); with `--prefix-cache-mb 0`, `512K + 1038` completes in `1.82 s` vs `30.7 s` cold (`4/4` exact parity).

### OpenAI API & Sampling Defaults

Both models default to **`temperature = 1.0`, `top_p = 1.0`** when omitted (matching OpenAI and avoiding greedy loops on DeepSeek-V4.1); override with `G2M_DEFAULT_TEMPERATURE` / `G2M_DEFAULT_TOP_P`. Requests also accept `min_p`, `repetition_penalty` (or `repeat_penalty`), `top_k`, `presence_penalty`, `frequency_penalty`, and `seed`. Pass `"temperature": 0.0` for deterministic evals.

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"Compute 17 * 23."}],"max_tokens":64,"temperature":0.0}'

# Multimodal (replace image_url with video_url + data:video/mp4;base64,... for MP4)
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,<BASE64>"}},{"type":"text","text":"Read the total."}]}],"max_tokens":128}'

curl -s http://127.0.0.1:8080/health | jq '{status, topology, itl, roce}'
```

For systemd templates, CLI flags, and onboarding new models, see [`deploy/README.md`](deploy/README.md) and [`docs/architecture.md`](docs/architecture.md).

---

## Architecture and Key Ideas

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-overview-dark.svg">
    <img src="docs/images/architecture-overview-light.svg" alt="GaudiRun high-level architecture: OpenAI C++20 gateway, host-CPU vision sidecar, adaptive control plane, and Direct-SCAL bare-metal engine" width="960">
  </picture>
</p>

- **Static Direct-SCAL execution**: pre-built command buffers patched in place each step bypass runtime graph compilation, driving MME, 24 TPC cores, 48 MiB SRAM, and RoCEv2 directly on stock SynapseAI 1.24.1 (with Mistral 5 synthesizing all MME templates natively on host).
- **4-card 1M MoE + 64 slots**: compressed `288 B/row` MXFP4 KV, a unified `544 KiB` elastic page pool, and selective host-RAM offload keep Indexer keys in HBM while holding exact `1.53 GiB` free HBM with zero code-pool evictions.
- **Zero-HBM physical bucket shrinking**: adaptive speculation switches low-acceptance batches into smaller compiled buckets (`K=3` or `K=1`) rather than masking tokens inside oversized kernels.
- **Model-agnostic multi-model base**: six core static libraries carry `0` model-specific symbols (`dsv41`, `engram`, `mistral5`), letting new MoE or dense models (Qwen3/MoE, GLM, DeepSeek-V5) plug in while reusing serving, paged KV, prefix cache, vision, and telemetry out of the box.
- **Honest trade-offs & ops**: 512-token interactive slicing protects foreground latency while stretching a background 125K cold prefill to `~76 s` (use `--profile throughput` for batch jobs); 4c long-context offload is PCIe-bound beyond the HBM hot window (use 8c `32x1M` for pure HBM); `/health`, Prometheus `/metrics`, and graceful `SIGTERM` draining ship built-in.

---

## What's New in V2.0 (Ranked by Impact)

1. **Multi-Model V2 Base & Production Mistral 5 Backend**: decoupled six model-agnostic core libraries (`0` leaked model symbols), added unified `--arch auto | dsv41 | mistral5`, and shipped Mistral 5 across `1c` / `2c TP2` / `4c TP4` / `DP4` / `DP2xTP2` with zero-capture host-synthesized MME templates, on-HPU Pixtral Vision, and native RoCEv2 collectives.
2. **Standout Prefill & Beyond-64K Partial Prefix Recovery (Issue #5 / PR #6 & PR #8)**: sustained up to `35.8K tok/s` cold prefill (`1M 40.95 s`), added overlapped 256-token prefill with Radix-over-parked routing and `usage.prompt_cache_timing` (PR #6), plus stack-local 8K MME Streaming Indexer, 4K/8K chunked tiles, and native multi-DP parked-slot promotion even at `--prefix-cache-mb 0` (PR #8).
3. **Engram RAM Residency & Low-RAM NVMe Tiering (PR #3)**: added single-file packed archives with shared TinyLFU caching, cross-rank singleflight, and `io_uring` `O_DIRECT` (`99.6%` decode speed at 128 GiB RAM), plus prefix-cache-aware residency budgeting, fork-safe locking, and optional persistent keeper daemon.
4. **OpenAI Compatibility, Default Sampling & 1 GiB Vision LRU (PR #4)**: added `/v1/models` capability metadata (`Co-authored-by: Nat Tuck`), switched default omitted `temperature` to `1.0` (`top_p=1.0`) for both models, added `min_p` and `repeat_penalty`, and raised host-RAM vision LRU caches to `1024 MiB` (`+0 B` HBM).
5. **Relocatable Packaging, Docker & Hardening**: added relative-path TPC kernel discovery, faster `O(N log N)` Tekken tokenization (`32K` spaceless `<25 ms`), dynamic tmpfs `ENOSPC` eviction recovery, updated Compose stack (zero obsolete Mistral 5 MME mounts), and leak-free `SIGTERM` teardown (`241` direct TPC kernels, `0` GCC warnings).

### Notable Hotfixes
- Fixed greedy repetition loops when requests omit `temperature`, and fixed Mistral 5 ignoring server default sampling environment variables.
- Fixed multi-DP parked-resume deadlocks, chunked-prefill save ownership mismatches, stage-upgrade index alignment, and eager `/dev/shm` allocation hurting NUMA hugepages.
- Fixed Mistral 5 control-token tool-call truncation, GDP in-place aliasing, HPU Pixtral uninitialized tail NaNs, and JPEG chroma-subsampling decoder bounds.
- Fixed concurrent sampling broadcast races, malformed-request `500` errors (now HTTP `400`), Draft-07 JSON schema `$ref`/`allOf` handling, and TP4 sparse/slot alignment guards.

---

## Acknowledgements and License

GaudiRun builds on the Intel Gaudi2 open-source community, with special thanks to:
1. [`1CatAI/1Cat-vLLM-Gaudi`](https://github.com/1CatAI/1Cat-vLLM-Gaudi) (Apache-2.0) — pioneer of modern model adaptation on Intel Gaudi2.
2. [`JChen-318/GaudiInfer`](https://github.com/JChen-318/GaudiInfer) (Apache-2.0) — pioneer of bare-metal C++20 Direct-SCAL inference on Gaudi2.
3. [`tracycam/GaudiRT`](https://github.com/tracycam/GaudiRT) (Apache-2.0) — pioneer of low-level Gaudi2 runtime and kernel tooling.

We also rely on [`HabanaAI/synapseai-core`](https://github.com/HabanaAI/synapseai-core), [`HabanaAI/hcl`](https://github.com/HabanaAI/hcl), [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp), [`yhirose/cpp-httplib`](https://github.com/yhirose/cpp-httplib), and [`nlohmann/json`](https://github.com/nlohmann/json); see [`NOTICE`](NOTICE) for full attributions.

Licensed under the **Apache License, Version 2.0**. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
