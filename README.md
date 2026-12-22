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
  <a href="#architecture-and-design-choices">Architecture</a> ·
  <a href="#whats-new-in-v20-ranked-by-impact">What's New</a> ·
  <a href="#acknowledgements-and-license">Acknowledgements</a> ·
  <a href="https://www.bilibili.com/video/BV1yJULzsE8J/">Demo Video</a>
</p>

</div>

---

**GaudiRun** is a standalone, multi-model, OpenAI-compatible C++20 inference engine for **1x–8x Intel Gaudi2 (HL-225)** with no PyTorch, vLLM, or runtime graph compilation. One unified `g2m_server` binary (`--arch auto | dsv41 | mistral5`) runs both flagship **DeepSeek-V4.1-Flash** (384-expert MoE, 40 layers, 1M context, zero-HBM host-CPU vision & video) and production **Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`)** (512-expert MXFP4 MoE, 32 GDP + 8 Sparse MQA-DSA layers, MTP-3, on-HPU Pixtral Vision, native RoCEv2). By submitting pre-built static Direct-SCAL command buffers straight to Gaudi2 hardware queues, GaudiRun excels at **long-context prefill** — sustaining up to **`35.8K tok/s` cold prefill** (`128K` in `3.66 s`, `1M` in `40.95 s`), **`27.8x` warm Radix hits** (`1M` in `1.48 s`), **`23.1x` post-restart NVMe hits** (`100K` in `0.288 s`), and accelerated partial prefix hits beyond 64K (PR #6; full P1 recovery in stacked PR #8). Its six core static libraries carry `0` model-specific symbols, making it straightforward to onboard additional MoE or dense architectures (Qwen3 / Qwen-MoE, GLM, DeepSeek-V5).

Measured across two production model families from one server binary:

| Model & Mode | Hardware Layout | Best Suited For | Cold Prefill & Prefix Reuse Highlights | Decode Highlights (Cold, Prefix Cache Off) |
|---|---|---|---|---|
| **DeepSeek-V4.1-Flash** · 8c low-latency | 8x HL-225 (`DP2xTP4`) | Interactive chat, coding agents, multimodal, 1M | `18.0K–20.2K tok/s` cold (`1M 16.6K`); partial prefix hits beyond 64K accelerated (PR #6; P1 in PR #8) | `236.8 tok/s` C=1 4K (`15.7 ms/step`), `544–568 tok/s` Prompt Lookup, `0` stalls under 125K prefill |
| **DeepSeek-V4.1-Flash** · 8c high-throughput | 8x HL-225 (`DP8xEP8`) | High-concurrency serving (`C=32–128`), fast prefill | **`30.0K–35.8K tok/s` cold** (`128K 3.66 s`, **`1M 25.6K` / `40.95 s`**); `1M` Radix `1.48 s` (`27.8x`) | `4,037–4,094 tok/s` C=64 (4K/16K), up to `6,133 tok/s` C=128, `32x1M` pure HBM |
| **DeepSeek-V4.1-Flash** · 4c compact | 4x HL-225 (`TP4xEP4`) | Half-node 1M-context serving (up to `C=64`) | `1M` paged + host-RAM offload (`1.53 GiB` free HBM); `pf128_` 4K/8K idx `-33%..-43%` | `184.5 tok/s` C=1 4K (`20.1 ms/step`), `140.9 tok/s` 120K offload, `1,324 tok/s` 1M C=64 |
| **Mistral 5** (`NemoChonk-Nano-95B`) | 1x / 2x / 4x HL-225 (`DP4` / `TP2` / `TP4` / `DP2xTP2`) | Half/quarter-node serving, HPU Pixtral vision, native RoCEv2 | `2c TP2` 64K **`4.53K tok/s`** (`13.7 s`); `4c TP4` 64K **`4.72K–7.48K tok/s`**, `256K/1M 9/9` Needle | `DP4` `C=32 1,277–1,293`; `TP2` `C=1 192.8/228.9` (`C=8 519`); `TP4` `C=1 160–163` (`64K 178.9`) |

All measurements below were collected on 1x–8x Intel Gaudi2 HL-225 (`94.97 GiB` usable HBM per card, dual-socket Intel Xeon Platinum 8375C host, SynapseAI 1.24.1). Unless explicitly labeled as warm cache hits, benchmarks run cold with prefix caching disabled (`n = 3` to `5`).

---

## Benchmarks

> **Flagship Target**: `DeepSeek-V4.1-Flash` (384-expert MoE, 40 layers, 1M native context, multimodal vision and video) on 4x and 8x Intel Gaudi2 HL-225.

### Decode Scaling (Single Stream to 128 Streams, 4K to 1M)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/decode-scaling-dark.svg">
    <img src="docs/images/decode-scaling-light.svg" alt="GaudiRun decode performance from single stream to 128 streams across 4K to 1M context on 4x and 8x Intel Gaudi2" width="960">
  </picture>
</p>

At single-stream (`C=1`), 8-card low-latency mode averages `236.8 tok/s` (`15.7 ms/step`) across four domains at 4K context (peaking at `290.0 tok/s` on Chinese prose) and holds `179.8 tok/s` (`18.7 ms/step`) at 120K context. Four-card compact mode reaches `184.5 tok/s` (`20.1 ms/step`) at 4K (`186.5 tok/s` with fixed 6-token drafting) and `140.9 tok/s` (`23.5 ms/step`) at 120K with 64-slot host-RAM offload, or `156.8 tok/s` (`22.2 ms/step`) when keeping 8 slots entirely in HBM.

Under multi-stream load, 8-card high-throughput mode sustains `4,037 tok/s` (4K) and `4,094 tok/s` (16K) at `C=64`, scales to `4,839 tok/s` on short-prompt serving at `C=128` (peaking at `6,133 tok/s` on low-entropy prompts), and runs `32` concurrent `1M`-token streams purely in HBM at `88.3 ms/step` with zero host offload. Configured for 1M context across 64 slots on 4 cards, aggregate throughput reaches `1,324 tok/s` while keeping exact `1,644,550,176 B` (`1.53 GiB`) free HBM and zero command-pool evictions.

Interactive coding and agent workloads benefit from three features enabled by default:
- Suffix-matching Prompt Lookup accelerates code editing and RAG from `332-336 tok/s` to `544-568 tok/s` on 8 cards (`1.64x-1.71x`) and from `254-265 tok/s` to `289-345 tok/s` on 4 cards (`1.14x-1.30x`), bit-exact at greedy decoding and lossless at `T=0.7`.
- Guided structured output (`json_object`, `json_schema`, and tool calling) passes `100%` of single-stream and `C=32` schema checks with `99.66%` fast-accept tokens (no device-to-host round-trip) and `0.00%` overhead on unconstrained requests (`0 B` extra HBM).
- In the 125K concurrent prefill anti-stall test, 512-token prefill slicing holds an active chat stream at `ITL P50 = 26.9 ms`, `ITL P99 = 184-187 ms`, and `0` stalls while ingesting a cold 125,000-token prompt in the background.

### Cold Prefill (16K to 1M) and Persistent NVMe Cache

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/prefill-and-cache-dark.svg">
    <img src="docs/images/prefill-and-cache-light.svg" alt="GaudiRun cold prefill throughput from 16K to 1M tokens and post-restart persistent NVMe KV cache speedup" width="960">
  </picture>
</p>

With prefix caching disabled, 8-card high-throughput mode prefills at `30.0K tok/s` at 16K (`0.54 s`), `34.5K tok/s` at 32K (`0.95 s`), `35.8K tok/s` at 128K (`3.66 s`), and `25.6K tok/s` at 1M (`40.95 s`) on direct hardware benchmarks. HTTP end-to-end prefill matches closely (`30.1K`, `34.1K`, `35.6K`, and `25.8K tok/s`, passing `3/3` needle-in-a-haystack checks at 1M). Eight-card low-latency mode runs at `18.0K-20.2K tok/s` through 128K and `16.6K tok/s` at 1M (`62.98 s`).

For repeated codebases and system prompts, GaudiRun pairs an in-RAM `/dev/shm` radix prefix cache (cutting 1M TTFT from `41.2 s` to `1.48 s`, `27.8x`) with optional persistent NVMe storage (`--prefix-disk-dir`). Even after a full server restart with the RAM cache empty, NVMe persistence restores raw compressed KV blocks (`890 B/tok`) to drop 16K repository TTFT from `1.28 s` to `0.145 s` (`8.8x`), 100K repository TTFT from `6.64 s` to `0.288 s` (`23.1x`), and cached multimodal image TTFT from `2.33 s` to `0.090 s` (`25.8x`). Every restored block is guarded by IEEE CRC32 checksums, a 128-bit model fingerprint, `SIGKILL` crash safety, and per-image SHA-256 hash salting (`0%` cross-image collisions, `100%` greedy bit-exact).

### Adaptive Speculation at High Concurrency

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/adaptive-speculation-dark.svg">
    <img src="docs/images/adaptive-speculation-light.svg" alt="GaudiRun adaptive speculation via physical bucket shrinking vs fixed 6-token speculation at C=128" width="960">
  </picture>
</p>

Fixed 6-token speculation works well at low concurrency or predictable outputs, yet at `C=128` under creative prompts or higher sampling temperatures (`T=0.7-1.2`), average acceptance drops below two tokens while verification still pays for six candidates per stream. Naive token masking inside the same batch makes `C=128` `19.7%-24.1%` slower because dense projections, attention, indexing, and collectives still run at full batch width.

With adaptive speculation (`--smart-dyn-k auto`, on by default), GaudiRun tracks online acceptance and physically rebinds verification onto smaller pre-compiled batch buckets (`K=3`), or bypasses drafting completely (`K=1`, `0 ms` draft time) when entropy stays high. At `C=128`, physical bucket shrinking lifts throughput by `+18.1%` to `+44.9%` and reduces median per-token latency (`ITL P50`) by `32.4%` to `36.6%` (`+14.7%` to `+19.8%` at `C=64` and `+8.3%` to `+20.7%` on 4-card `C=16`) with `0 B` extra HBM. Output distributions remain lossless: `240/240` bit-exact on BF16-dense topologies and statistically indistinguishable at `T=0.7` (`JSD <= 0.00019 nats`).

In accuracy checks, 8-card low-latency perplexity matches the BF16 oracle (`1.656315` vs `1.656263`), batch invariance holds `0` argmax flips from `C=3` to `128`, and `215+` arbitrary speculative tree topologies match exact logits (`0/129,280` mismatches).

### Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`) Multi-Topology Benchmarks

In addition to `DeepSeek-V4.1-Flash`, the same `g2m_server` binary ships a full Direct-SCAL backend for **Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`)** (32 GDP + 8 Sparse MQA-DSA layers, 512 MXFP4 MoE experts, MTP-3 speculative decoding, on-HPU 30-layer Pixtral Vision, and native RoCEv2 collectives via `--comm-backend native`). Measured cold (`--prefix-cache-mb 0`, `T=0.0`, SynapseAI 1.24.1 on HL-225):

| Topology | Cards & Profile | Context & Free HBM/Card | Accuracy & Long-Context | 64K Cold Prefill | Decode Throughput (`E2E` / `Steady`) |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **`1c` / `4c DP4`** | 1× or 4× HL-225 (`--profile throughput`) | `262K`, `17.2 GiB` free (`cp=39.9 MiB`) | Same MXFP4/FP8 engine (`1c` raw `B=1/B=8 = 113.4/363.5 tok/s`) | `~3.7K tok/s` (`1c` `PF4096`) | `DP4`: `C=1 139.8`, `C=4 517.4`, `C=16 931.7`, `C=32 1,277.4–1,284.2` (`1,292.7 tok/s` @ `mt=512`) |
| **`2c TP2`** | 2× HL-225 (`--profile interactive`) | `262K`, `42.4 GiB` free (`cp=63.4 MiB`) | `PPL 4.292107`, `DECODE-TF 0.0184`, `LONG-TF 0.0198`, **Needle `64K 3/3`** | **`4,525–4,530 tok/s`** (`13.67 s`, `62K`) | `C=1 192.8 / 228.9`, `C=4 320.2 / 436.4`, `C=8 375.9 / 511.3` (`mt=128`; `C=8 438.3 / 519.0 tok/s` @ `mt=256`) |
| **`4c TP4`** | 4× HL-225 (`--profile interactive`) | `262K`–`1M`, `57.9 GiB` free (`cp=61.8 MiB`) | `PPL 4.303540`, `DECODE-TF 0.0171`, `LONG-TF 0.0159`, **Needle `64K/256K/1M` `9/9`** | **`4,720–7,481 tok/s`** (`64K 3/3` `34.5 s`; `256K 3.2K–3.6K`) | `C=1 160.1–162.6` (`64K 178.9`, `260K 153.5`, `1M 105.2–106.9`), `C=4 334.8`, `C=8 448.7–489.5 tok/s` |
| **`4c DP2×TP2`** | 4× HL-225 (`--profile throughput`, `512K`) | `512K`, `21.3 GiB` free (`cp=36.6 MiB`) | Dual `TP2` replicas (`max_slots=16`) | Auto-selected for `512K` throughput | `C=8 546.1–571.8 tok/s` E2E |

> **On-HPU Pixtral Vision**: `4/4` FP32 parity (`cos 0.979–0.995`, `0` NaN across PNG/JPEG 4:2:0/4:2:2), `120.5 ms` smoke TTFT, and `1024 MiB` host-RAM SHA-256 embedding LRU (`+0 B` extra HBM).
>
> **Benchmark note**: The `2c TP2` `C=1` figures (`192.8/228.9 tok/s` @ `mt=128, MTP=2.66, ITL P50=13.89 ms`; `173.4/187.4 tok/s` @ `mt=256, MTP=2.80`) come from the short-prompt speed suite, whereas the `4c TP4` `C=1` range (`160.1–162.6 tok/s`) is the multi-domain Wave P5 mean (`64K` long-context decode reaches `178.9 tok/s`).

---

## Host-CPU Image and Video Understanding

Placing a 32-layer vision encoder inside Gaudi2 HBM permanently claims memory that LLM weights and long-context KV caches need, adding fragmentation and OOM risk even when most requests are text-only. GaudiRun runs the `926 MiB` BF16 vision tower out-of-process on the host's dual-socket Intel Xeon Platinum 8375C (AVX-512), using `0 B` of Gaudi2 HBM for the encoder. Only a `60 KiB` routing bias table loads onto the accelerator when vision is enabled.

The isolated Python sidecar (`tools/vision_sidecar/server.py`) launches 8 pre-warmed worker processes pinned to 64 host cores disjoint from the accelerator driver cores. Embeddings cross to the C++ server over a local Unix domain socket via zero-copy `/dev/shm` leases with automatic orphan reclamation and a `1024 MiB` SHA-256 embedding cache (`--cache-mb 1024`, `8-11 ms` on repeat images). Native video (`video_url`) decodes purely in memory through PyAV (`av.open(io.BytesIO(...))`) using uniform temporal anchors plus scene-cut sampling (up to 32 frames, 10 minutes, or 128 MiB), creating zero temporary files on disk. Built-in request defenses handle streaming `gzip`/`zstd` decompression and block zip-bombs, 32M-pixel image bombs, SSRF redirect chains, and image-placeholder injection.

| Multimodal Workload | Measured Latency | Accuracy and Resource Audit |
|---|---|---|
| Single image OCR / counting | `~2.01 s` HTTP end-to-end | `18/18` golden logits argmax exact; `< 1.3%` impact on concurrent `C=1` HPU decode |
| 8-image concurrent cold OCR | `3.75-4.41 s` sidecar (`5.27-6.56 s` HTTP E2E) | `8/8` exact on 8-card and 4-card (`8-11 ms` on repeat cache hit) |
| 15s / 60s / 5min MP4 video | `6.45-7.78 s` / `7.37-9.02 s` / `9.86-12.41 s` (8c) | `3/3` temporal QA exact (4c: `6.47 / 7.29 / 10.16 s`), `0` temp files, `0` FD/SHM leaks |

Running vision on host AVX-512 cores works smoothly for interactive single-image and video requests, adding `< 1.3%` overhead to concurrent single-stream HPU decode. Under simultaneous 8-image cold bursts, however, all 64 worker cores saturate for `3.8-4.4 s`, and AVX-512 power throttling or virtualized KVM contention can temporarily slow concurrent HPU decode. Deployments with heavy parallel image traffic can host the same sidecar on a remote GPU (`--backend remote-gpu`) via `--vision-endpoint http://<gpu-host>:8091` while keeping `--vision-fallback-endpoint unix:///tmp/g2m_vision.sock` for automatic local CPU fallback.

---

## Quick Start

### Prerequisites

- **Accelerators and OS**: 4x or 8x Intel Gaudi2 HL-225 (`96 GiB` HBM/card), Ubuntu 22.04 or 24.04 with Intel SynapseAI 1.24.1 (`habanalabs-graph`, `habanalabs-dkms`, `/opt/habanalabs/bin/tpc-clang`). Source builds also need GCC 13+ (C++20), CMake 3.20+, Ninja, `zlib`, and `libzstd`.
- **Host RAM, Residency Protection, and Low-RAM NVMe Engram Tiering**:
  - `64 GiB` minimum (`16–64 GiB` Engram cache): Pack the `~203 GiB` Engram tables once into a `188.83 GiB` single-file `G2EP0001` archive (`g2m_pack_engram`) and stream misses from local NVMe through a `MAP_SHARED` TinyLFU row cache + cross-rank singleflight + `io_uring` `ReadFixed` `512 B` `O_DIRECT` (halving NVMe reads per miss, zero duplicate TP4 reads).
  - `128–256 GiB` recommended (NVMe sweet spot): `--engram-cache-gb 128` automatically promotes the full L1 table (`94.42 GiB`) into RAM and dedicates `33.58 GiB` (`127.7M` packed 264B rows) to L14 `O_DIRECT` caching, keeping Decode within `99.6%` of full-RAM speed (`C1 135.6` vs `136.1 tok/s`) with exact PPL.
  - `512 GiB+` optimal (zero-degradation RAM residency): Default `--engram-residency auto` prewarms and locks 2 MiB chunks while accounting for `--prefix-cache-mb` and `--engram-residency-reserve-gb 32` headroom (with `MADV_DONTFORK` to avoid multi-rank fork PTE teardown overhead), monitored by a background `mincore()` watchdog; optional `g2m_engram_keeper` keeps tables pinned across restarts for `0s` re-prewarm.
- **KV Accuracy**: Hardware-native block-wise `MXFP4` (`V41-FP4`) KV compression matches the BF16 oracle within `+0.000052` perplexity (`PPL 1.656315` vs `1.656263`, `0` argmax flips across `C=3` to `128`).
- **One-Time MME Descriptors (`mme_descs/`)**: The `~40 MiB` directory (`500` GEMM shapes, `4,478` SynapseAI text dumps) is not committed to git and cannot be generated during `docker build` (it requires 1 live Gaudi2 card). Generate it once per Gaudi2 node via `g2m_direct_tool capture ./mme_descs 0`, then keep it at `./mme_descs` or mount it read-only into Docker.

### Install and Prepare Weights

#### Option 1: Docker Compose (Recommended)

```bash
# 1. Build the core text-only GaudiRun image (SynapseAI 1.24.1)
docker compose build gaudirun

# 2. One-time per node: capture MME descriptors using 1 idle Gaudi2 card (~40 MiB)
mkdir -p ./mme_descs
docker run --rm --runtime=habana -e HABANA_VISIBLE_MODULES=0 \
  -v "$PWD/mme_descs:/out" --entrypoint /opt/gaudirun/bin/g2m_direct_tool \
  gaudirun:latest capture /out 0

# 3. Pack model safetensors into .g2w shards (use an NVMe path on 64 GiB RAM hosts)
python3 tools/pack_dsv41_g2w.py \
  --ckpt ./models/DeepSeek-V4.1-Flash \
  --out-dir /dev/shm/g2m/dsv41_ep8

# 4. Launch text-only serving on port 8080
docker compose up -d

# Or launch with the lean CPU-only image & video sidecar (shares /tmp and /dev/shm)
G2M_VISION_ENDPOINT=unix:///tmp/g2m_vision.sock docker compose --profile vision up -d
```

Set `HOST_MODELS_DIR`, `HOST_WEIGHTS_DIR`, `HABANA_VISIBLE_MODULES`, or `G2M_PROFILE=throughput` in `.env` or your shell to customize paths and presets. Pass `--build-arg BUILD_VISION=1` if you prefer bundling the vision venv inside the main container image.

#### Option 2: Prebuilt Release Tarball

Download `gaudirun-<version>-synapse1.24.1-ubuntu24.04-x86_64.tar.gz` (or `ubuntu22.04`) and its `.sha256` from GitHub Releases (or build your own with `bash tools/package_release.sh`):

```bash
sha256sum -c gaudirun-<version>-synapse1.24.1-ubuntu24.04-x86_64.tar.gz.sha256
tar -xzf gaudirun-<version>-synapse1.24.1-ubuntu24.04-x86_64.tar.gz
cd gaudirun-<version>-synapse1.24.1-ubuntu24.04-x86_64

# One-time MME capture (1 idle Gaudi2 card) + weight packing
./bin/gaudirun capture-mme ./mme_descs 0
python3 tools/pack_dsv41_g2w.py \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --out-dir /dev/shm/g2m/dsv41_ep8

# Bundled tpc/*.o (241 kernels) and tools/scal-g2m.json are auto-discovered relative to bin/
./bin/gaudirun --ckpt /mnt/models/DeepSeek-V4.1-Flash --max-seq-len 1048576 --max-slots 64 --kv-paged 1
```

#### Option 3: Build from Source

```bash
# Build C++20 runtime, g2m_server, g2m_direct_tool, and all 241 TPC .o kernels
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# One-time per node: capture MME descriptors using 1 idle Gaudi2 card
./build/g2m_direct_tool capture ./mme_descs 0

# Pack safetensors into read-only EP8 .g2w shards
python3 tools/pack_dsv41_g2w.py \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --out-dir /dev/shm/g2m/dsv41_ep8

# Optional: one-command Vision Sidecar dependencies + zero-HBM vision bundle
python3 -m venv tools/vision_sidecar/.venv && \
  tools/vision_sidecar/.venv/bin/pip install -r tools/vision_sidecar/requirements.txt
# Or with uv: uv sync --directory tools/vision_sidecar
python3 tools/extract_dsv41_vision.py \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --out-dir /var/lib/g2m/vision \
  --shm-dir /dev/shm/g2m/vision
```

### Best-Practice Launch Presets

Built-in defaults already enable port `8080`, model name `DeepSeek-V4.1-Flash`, 32 GiB in-RAM prefix caching, adaptive speculation (`--smart-dyn-k auto`), Prompt Lookup, Guided JSON, automatic `bias_vl.bin` loading, and bounded 30-second graceful shutdown, so each preset only sets what changes per workload.

#### 1. 8-Card Daily Interactive + Image/Video + 1M Context

```bash
# Start host-CPU vision & video sidecar (defaults to unix:///tmp/g2m_vision.sock)
./tools/vision_sidecar/.venv/bin/python tools/vision_sidecar/server.py &

# Start GaudiRun (8-card low-latency mode, 1M context, 512-token anti-stall slicing, NVMe cache)
./build/g2m_server \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --max-seq-len 1048576 --max-slots 64 --kv-paged 1 \
  --vision-endpoint unix:///tmp/g2m_vision.sock \
  --prefix-disk-dir /var/cache/g2m/prefix_cache
```

For remote GPU vision with local CPU fallback, replace `--vision-endpoint` with `--vision-endpoint http://<gpu-host>:8091 --vision-fallback-endpoint unix:///tmp/g2m_vision.sock`.

#### 2. 8-Card High-Concurrency Serving (`C=32` to `128`)

```bash
./build/g2m_server \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --profile throughput \
  --max-seq-len 131072 --max-slots 16 --kv-paged 0
```

For zero-offload pure-HBM `32x1M` serving on 8 cards, pass `--max-seq-len 1048576 --max-slots 4 --kv-paged 0`. Add `--hcl-fp32` if your workload requires bit-exact parity across dynamic hot-replica swaps.

#### 3. 4-Card Compact 1M Context (`64` Slots, Host-RAM KV Offload)

```bash
export HABANA_VISIBLE_MODULES="0,1,2,3"
./build/g2m_server \
  --modules 0,1,2,3 \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --max-seq-len 1048576 --max-slots 64 --kv-paged 1
```

For lower-latency 4-card interactive serving up to 128K with more MoE layers kept in HBM, change `--max-seq-len` to `131072`.

#### 4. Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`, `1c`/`2c TP2`/`4c TP4`/`DP4`/`DP2xTP2` + HPU Vision)

```bash
# 1. Pack Mistral 5 safetensors (MXFP4 experts) into a single G2EW0001 .g2w archive
python3 tools/pack_mistral5_g2w.py \
  --model-dir /mnt/models/NemoChonk-Nano-95B-A7B-Preview \
  --out /dev/shm/g2m/mistral5_nano.g2w

# 2. Optional: extract the 278-tensor BF16 Pixtral vision bundle (G2MV0001) for on-HPU vision
python3 tools/extract_mistral5_vision.py \
  --ckpt /mnt/models/NemoChonk-Nano-95B-A7B-Preview \
  --out-dir /var/lib/g2m/vision \
  --shm-dir /dev/shm/g2m/vision

# 3. Launch 4-card Mistral 5 (`--arch auto` also detects Mistral 5 from G2EW0001 / tekken.json)
#    All 555 text + 40 Pixtral vision MME templates are synthesized natively on host (zero Synapse capture needed).
./build/g2m_server \
  --arch mistral5 --modules 0,1,2,3 \
  --ckpt /mnt/models/NemoChonk-Nano-95B-A7B-Preview \
  --weights /dev/shm/g2m/mistral5_nano.g2w \
  --port 8082 --max-seq-len 131072 --prefix-cache-mb 16384 \
  --vision-endpoint hpu:///dev/shm/g2m/vision/mistral5_vision.bin
```

Use `--modules 0,1` for dual-card `TP2`, `--profile throughput` for `DP4` (4x single-card replicas) / `DP2xTP2` (at `512K`), or `--comm-backend native` for native RoCEv2 collectives on Mistral 5. For Docker Compose, run `docker compose --profile mistral5 up -d`.

### Engram RAM Residency & Low-RAM NVMe Tiered Cache

For low-RAM hosts that cannot hold all `~203 GiB` of Engram tables in RAM, pack the raw `safetensors` tables once into a compact `188.83 GiB` `G2EP0001` archive (fusing each 256B FP8 E4M3FN weight + 8B E8M0 scale into a single 264B row, halving NVMe reads per miss with 0-bit-diff AVX-512 dequantization):

```bash
./build/g2m_pack_engram \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --engram-meta /dev/shm/g2m/engram_meta.bin \
  --out /mnt/nvme/dsv41_engram.g2ep
```

Then append the flags matching your available host RAM to any launch preset above:

| Available Host RAM | Recommended Flags | Behavior |
| :--- | :--- | :--- |
| **>= 512 GiB** (full RAM) | *(default)* `--engram-residency auto` | Auto-prewarms and 2 MiB-`mlock`s tables (accounting for `--prefix-cache-mb` plus `32 GiB` reserve; uses `MADV_DONTFORK` and overlapped teardown) with background `mincore()` rewarm watchdog. Run `./build/g2m_engram_keeper --ckpt ... --engram-meta ...` as a daemon for `0s` re-prewarm across restarts. |
| **~128 GiB Engram budget** (NVMe sweet spot) | `--engram-pack /mnt/nvme/dsv41_engram.g2ep --engram-cache-gb 128 --engram-residency prewarm --engram-io-qd 0` | Automatically promotes full **L1** (`94.42 GiB`) into RAM and dedicates **`33.58 GiB`** (`127.7M` 264B rows) exclusively to **L14** (`MAP_SHARED` TinyLFU + cross-rank singleflight + `io_uring` `ReadFixed` `512 B` `O_DIRECT`). |
| **16–64 GiB Engram budget** (small RAM) | `--engram-pack /mnt/nvme/dsv41_engram.g2ep --engram-cache-gb 64 --engram-residency off --engram-io-qd 0` | Adjust `--engram-cache-gb` (`16`–`64`) to fit free RAM; `--engram-io-qd 0` auto-aligns per-rank queue depth to the NVMe device `nr_requests` (e.g. `256`). |

**Verified 8-card Gaudi2 silicon results** (`O_DIRECT`, prefix cache disabled, `0` I/O errors, `0` singleflight timeouts):

| Configuration | Track B Decode (`C1` / `C64`) | Track B HTTP 32K Prefill (`empty` → `warmed unseen` → `repeat`) | Track A Decode (`C1` / `C64`) | Accuracy & HBM |
| :--- | :---: | :---: | :---: | :---: |
| **Full RAM hot baseline** | `136.1` / `3,220.2 tok/s` | `31.8K tok/s` | `168.7` / `1,811.5 tok/s` | `PPL 1.656315` |
| **128 GiB NVMe** (`L1` RAM + `L14` `33.6G` `O_DIRECT`) | **`135.6`** (`99.6%`) / **`2,196.4 tok/s`** | `3.46K` → `10.8K` (light warmup)* → **`32.5K`** (`102.1%`) | **`169.3`** (`100.4%`) / **`1,707.7`** (`94.3%`) | `PPL 1.656315` (`+0.000052`), 4c 1M `C64` HBM `+0 B` (`1.53 GiB` free) |
| **64 GiB NVMe** (full-cold `O_DIRECT`) | **`125.8`** (`92.4%`) / **`1,305.7 tok/s`** | `1.88K` → — → **`32.2K`** (`101.4%`) | — | `0` I/O errors, `0` timeouts |

> *In the 8-card HTTP E2E run, `10.8K tok/s` used only `62.6K` warmup tokens before feeding a brand-new unseen `32K` prompt; in CPU-only `bench_engram_io` after a `6M`-token warmup (`8` ranks `SP8`, `O_DIRECT`), unseen `32K` reached `40.7K tok/s` (`41.93 MiB` disk read). Cross-rank singleflight eliminates `4×` duplicate TP4 NVMe reads (`1.00×` actual I/O). `/health` and `/metrics` expose `resident_ratio`, `other_claim_bytes`, `headroom_insufficient`, cache hit rate, `sf_coalesced`, and `io_uring` counters. See [`docs/engram_residency_nvme_empirical_report.md`](docs/engram_residency_nvme_empirical_report.md) for the full methodology and breakdown.

### OpenAI-Compatible API Examples & Sampling Defaults

Both `DeepSeek-V4.1-Flash` and `Mistral 5` default to **`temperature = 1.0`, `top_p = 1.0`** when omitted in requests (matching the OpenAI API and preventing greedy repetition loops on DeepSeek-V4.1). Operators can override server-wide defaults with `G2M_DEFAULT_TEMPERATURE` and `G2M_DEFAULT_TOP_P`, and clients can pass `temperature`, `top_p`, `top_k`, `min_p` (`[0, 1]`), `repetition_penalty` (or its `repeat_penalty` alias, with `repetition_penalty` taking precedence), `presence_penalty`, `frequency_penalty`, and `seed`. Pass explicit `"temperature": 0.0` for deterministic greedy benchmarks.

```bash
# Interactive text chat completion (omitting temperature uses default 1.0, top_p 1.0)
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash",
    "messages": [{"role": "user", "content": "Summarize how static command buffers avoid runtime compilation."}],
    "max_tokens": 128,
    "min_p": 0.05,
    "repeat_penalty": 1.05
  }'

# Deterministic greedy request (explicit temperature: 0.0 for benchmarks / evals)
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash",
    "messages": [{"role": "user", "content": "Compute 17 * 23."}],
    "max_tokens": 64,
    "temperature": 0.0
  }'

# Image or video input (replace image_url with video_url and data:video/mp4;base64,... for MP4)
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_PNG>"}},
        {"type": "text", "text": "Read the invoice number and total amount."}
      ]
    }],
    "max_tokens": 128
  }'

# Per-rank HBM, rolling ITL quantiles, and RoCEv2 NIC health
curl -s http://127.0.0.1:8080/health | jq '{status, topology, itl, roce}'
curl -s http://127.0.0.1:8080/metrics | head -n 20
```

For systemd service templates, see [`deploy/README.md`](deploy/README.md). For the complete `g2m_server` CLI flag reference, internal module boundaries, verification commands, and adding new model backends, see [`docs/architecture.md`](docs/architecture.md#6-complete-g2m_server-cli-reference).

---

## Architecture and Design Choices

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-overview-dark.svg">
    <img src="docs/images/architecture-overview-light.svg" alt="GaudiRun high-level architecture: OpenAI C++20 gateway, host-CPU vision sidecar, adaptive control plane, and Direct-SCAL bare-metal engine" width="960">
  </picture>
</p>

Two architectural choices shape GaudiRun. First, execution bypasses Synapse runtime graph compilation by assembling static Direct-SCAL engine command buffers once, patching a few address and position fields via PDMA each step, and driving Gaudi2's MME, 24 TPC cores, 48 MiB on-chip SRAM, and RoCEv2 collectives directly on stock SynapseAI 1.24.1. Second, multimodal encoding stays out of process on host CPU cores over `/dev/shm`, keeping accelerator HBM dedicated to model weights and KV cache.

Beyond those route choices, two mechanisms are original to GaudiRun:
1. Fitting a 384-expert MoE, 1M context, and 64 slots into 4x96 GiB cards: GaudiRun combines hardware-native `288 B/row` compressed `V41-FP4` KV blocks, a unified `544 KiB` elastic page pool, and selective host-RAM offload that keeps Indexer keys resident in HBM while streaming cold KV rows over PCIe PDMA, holding exact `1,644,550,176 B` free HBM with zero command-pool evictions.
2. Physical bucket shrinking for adaptive speculation: rather than masking tokens inside an oversized verification batch, `--smart-dyn-k auto` dynamically rebinds verification onto smaller already-compiled batch buckets (`B16 -> B8` at `K=3`, or `B16 -> B4` with a `0 ms` draft bypass at `K=1`), raising throughput by `+18%` to `+45%` and cutting `ITL P50` by `32%` to `37%` at `C=128` with `0 B` extra HBM.

Three hardware limits shape deployment choices:
- Slicing a background 125K cold prefill into 512-token chunks keeps interactive chat streams responsive (`ITL P99 = 184-187 ms`, `0` stalls) while spreading that background prefill over `~76 s`; batch-focused deployments should run `--profile throughput`.
- On 4 cards with host-RAM KV offload, single-stream decode stays at `140.9-184.5 tok/s`, while multi-stream long-context decode becomes PCIe-bandwidth-bound once active contexts exceed the on-HBM decode window; use 8-card pure-HBM `32x1M` mode when offload-free concurrency is needed.
- Eight-card high-throughput mode defaults to BF16 collectives for peak speed (`Oracle 4/4` match); pass `--hcl-fp32` (~`2.9%` short-prompt cost) when bit-exact parity across dynamic hot-replica swaps is required.

On the operations side, `/health` and Prometheus `/metrics` report per-rank HBM, rolling per-token latency quantiles, and non-blocking RoCEv2 counters across 192 ports, and `SIGINT`/`SIGTERM` cleanly drains active SSE streams before releasing `/dev/accel` handles.

### Model-Agnostic Foundation and Adding New Models

Although `DeepSeek-V4.1-Flash` is the flagship production backend, GaudiRun V2 is built as a reusable multi-model Gaudi2 inference foundation. Its six core static libraries (`libg2m_runtime.a`, `libg2m_ops.a`, `libg2m_serving.a`, `libg2m_vision.a`, `libg2m_text.a`, and `libg2m_server_frontend.a`) are verified by `tools/check_layer_isolation.py` to contain `0` model-specific symbols (`dsv41`, `engram`, or `mistral5`). In addition to `DeepSeek-V4.1-Flash` (`--arch dsv41`), the unified `g2m_server` binary ships a production **`Mistral 5` / `NemoChonk-Nano-95B-A7B-Preview`** backend (`--arch mistral5`) supporting `1c` / `2c TP2` / `4c TP4` / `DP4` / `DP2xTP2` serving, native host-synthesized MME templates (zero Synapse capture), on-HPU Pixtral Vision, native RoCEv2 collectives, and `64K` / `256K` / `1M` Needle (`9/9`). `/v1/models` exposes Olla/Nest-compatible capability metadata (`max_model_len`, `default_max_tokens`, `supports_vision`, `input_modalities`, `output_modalities`, `supports_prompt_caching`, `supports_function_calling`, `supports_reasoning`, `thinking_levels`, `supports_speculative_decoding`, and sampling defaults). Any new MoE or dense model can plug in by implementing [`include/g2m/model_backend.hpp`](include/g2m/model_backend.hpp) and its layer execution plans, inheriting the rest of the stack out of the box:

- Direct-SCAL static command buffers and 4-card / 8-card multi-card collectives.
- Paged KV pool, host-RAM offload, and in-RAM plus persistent NVMe prefix caching.
- Adaptive speculative decoding (`--smart-dyn-k auto`), Prompt Lookup, and Guided JSON / tool calling.
- OpenAI HTTP/SSE gateway, host-CPU multimodal vision and video sidecar, Prometheus `/metrics`, and graceful teardown.

See [`docs/architecture.md`](docs/architecture.md) for the step-by-step guide to onboarding new models such as Qwen3 / Qwen-MoE, GLM, and DeepSeek-V5, and see [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`SECURITY.md`](SECURITY.md) for contribution and security policies.

---

## What's New in V2.0 (Ranked by Impact)

1. **Multi-Model V2 Foundation & Production Mistral 5 Backend**: Decoupled six model-agnostic core static archives (`0` `dsv41|engram|mistral5` symbol leaks verified by `check_layer_isolation.py --self-test`), added `--arch auto | dsv41 | mistral5`, and shipped production **Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`)** across `1c`, `2c TP2`, `4c TP4`, `4c DP4`, and `4c DP2xTP2` with zero-Synapse host-synthesized MME templates (`555` text + `40` vision), on-HPU 30-layer Pixtral Vision, and native RoCEv2 collectives (`--comm-backend native`).
2. **High-Throughput Cold Prefill & Beyond-64K Partial Prefix-Cache Recovery (Issue #5 / PR #6; stacked PR #8 completes P1)**: Sustains up to `35.8K tok/s` cold prefill (`1M` `25.6K tok/s` / `40.95 s`) and adds `overlap-pf256_(40L)` with Radix-over-parked routing and non-breaking `usage.prompt_cache_timing` (PR #6). Stacked PR #8 adds the permanent P1 optimizations (stack-local 8K MME Streaming Indexer, `pf128_` 4K/8K tiles, and multi-DP `CMD_PROMOTE_PARKED`).
3. **Engram RAM Residency Protection & Low-RAM NVMe Tiered Cache (PR #3 + P1-5)**: Single-file `G2EP0001` (`264 B` fused rows, `188.83 GiB`) with `MAP_SHARED` TinyLFU + cross-rank singleflight + `io_uring` `O_DIRECT` keeps `128 GiB` RAM at `99.6%` of full-RAM decode speed; `HostTableResidency` now budgets `--prefix-cache-mb` headroom with `MADV_DONTFORK`, overlapped teardown, and `g2m_engram_keeper`.
4. **OpenAI Compatibility, Default Sampling Alignment & 1 GiB Vision LRU (PR #4 + Community P0)**: Added unified `/v1/models` capability metadata (`Co-authored-by: Nat Tuck`), switched default omitted `temperature` from `0.0` to `1.0` (`top_p=1.0`) for both models, added `min_p` and `repeat_penalty` alias, logged effective `temp=/top_p=/min_p=` per request, and raised default host-RAM vision LRU caches to `1024 MiB` (`+0 B` HBM).
5. **Relocatable Packaging, Docker & Hardening**: Added `/proc/self/exe/../tpc` relocatable kernel discovery, `O(N log N)` Tekken tokenizer (`32K` spaceless `<25 ms`), real kernel tmpfs `ENOSPC` dynamic LRU `FALLOC_FL_PUNCH_HOLE` retry, and leak-free `SIGTERM` draining across all `241` direct TPC kernels (`0` GCC warnings, `0` ABI mismatches).

### Notable Hotfixes
- **Default `T=0` looping & Mistral 5 env gap**: Fixed greedy repetition loops when requests omit `temperature` and fixed `make_m5_engine_cfg()` ignoring `G2M_DEFAULT_TEMPERATURE` / `G2M_DEFAULT_TOP_P`.
- **Multi-DP consensus & `/dev/shm` NUMA safety**: Fixed `DP2xTP4` `ResumeParked` barrier deadlock (`!dp_mode` guard), multi-DP chunked-prefill save `owner_r`, `restore_last_logical_cidxs()` before `PrefillStage` upgrade, and switched `PrefixShmPool` to lazy per-slot `posix_fallocate` to preserve NUMA hugepages.
- **Mistral 5 & vision correctness**: Fixed Tekken `is_control` `[TOOL_CALLS]/[ARGS]` detokenizer truncation, GDP `b_out == b_in` aliasing, HPU Pixtral uninitialized tail NaN (11/17 shapes), and JPEG 4:2:0/4:2:2 decoder heap OOB.
- **Runtime races, API validation & defense-in-depth**: Fixed `ShmBoard::bcast_i32[0]` `T>0` overwrite race, malformed `messages`/`role` and 64-bit overflow returning HTTP `400` (not `500`), Pydantic Draft-07 `allOf`/`$ref` handling, `last_verify_has_sparse_` TP4 guard, and `{6,8,12}` `n_slots` alignment.

---

## Acknowledgements and License

GaudiRun stands on the shoulders of the Intel Gaudi2 open-source community, and we owe special thanks to three representative pioneers:

1. [`1CatAI/1Cat-vLLM-Gaudi`](https://github.com/1CatAI/1Cat-vLLM-Gaudi) (Apache-2.0): Pioneer of modern model adaptation and open community exploration on Intel Gaudi2, whose engineering work and public studies lit the trail for everyone else.
2. [`JChen-318/GaudiInfer`](https://github.com/JChen-318/GaudiInfer) (Apache-2.0): Pioneer of bare-metal C++20 Direct-SCAL single-card inference on Gaudi2, setting a high engineering bar for native execution.
3. [`tracycam/GaudiRT`](https://github.com/tracycam/GaudiRT) (Apache-2.0): Pioneer of low-level Gaudi2 runtime and kernel tooling, pushing bare-metal hardware abstractions to a new level.

We also gratefully build upon foundational MIT and Apache-2.0 components from [`HabanaAI/synapseai-core`](https://github.com/HabanaAI/synapseai-core), [`HabanaAI/hcl`](https://github.com/HabanaAI/hcl), [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp), [`yhirose/cpp-httplib`](https://github.com/yhirose/cpp-httplib), and [`nlohmann/json`](https://github.com/nlohmann/json); see [`NOTICE`](NOTICE) for full third-party attribution and license details.

Finally, a warm shout-out to **Gemini (Neon)** for staying up through countless late nights untangling hardware specs, tuning kernels, and writing code together.

Licensed under the **Apache License, Version 2.0**. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
