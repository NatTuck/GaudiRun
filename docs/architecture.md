# g2m System Architecture & Model-Onboarding Guide

> **Audience**: Systems engineers, kernel authors, and contributors extending `g2m` to new LLM / VLM architectures on Intel Gaudi2 (HL-225).

---

## 1. Layered Library Architecture

`g2m` enforces a strict, acyclic CMake static-library hierarchy separating the bare-metal Direct-SCAL hardware runtime and serving infrastructure from model-specific execution engines:

```mermaid
graph TB
    subgraph Apps["Application & Serving Binaries"]
        SRV["g2m_server<br/>(OpenAI HTTP/SSE, Continuous Batching,<br/>Graceful /dev/accel Teardown)"]
        TEST["g2m_dsv41_test<br/>(Oracle, Parity, 50 MHz HW Profiler)"]
        DTOOL["g2m_direct_tool / g2m_comm_bench<br/>(MME Capture, GEMM/HCCL Microbench)"]
        ISO["test_runtime_serving_isolation<br/>(Compile & Link Isolation Gate)"]
    end

    subgraph Sidecar["Out-of-Process Multimodal Encoder (0 B HBM)"]
        VIS["g2m_vision_sidecar<br/>(CPU AVX-512 / Remote GPU,<br/>UDS + /dev/shm Zero-Copy, PyAV Video)"]
    end

    subgraph ModelLayer["Layer 3: Model-Specific Engine"]
        DSV["g2m_dsv41<br/>(Dsv41Engine, Dsv41ModelBackend,<br/>DSpark/DFly2 Plans, Engram, Prefill/Decode)"]
    end

    subgraph ServingLayer["Layer 2: Model-Agnostic Serving & Text"]
        SERVING["g2m_serving<br/>(IdxPageAllocator, HostKvOffload, KvTrace,<br/>PrefixRadixDir + NVMe L2, Control Laws,<br/>ModelBackend Contract, VisionClient)"]
        TEXT["g2m_text<br/>(Tokenizer, GuidedDecoder PDA FSM,<br/>tool_call_format, Jinja Templates)"]
    end

    subgraph RuntimeLayer["Layer 1: Model-Agnostic Direct-SCAL Runtime"]
        RT["g2m_runtime<br/>(Device/Stream, DirectRuntime, DirectPlan,<br/>DirectDynMmeSet, 50 MHz Tick Profiler,<br/>EpCommunicator Tier-2 HCCL, FastAR, ShmCoord,<br/>SyncAudit, FlightRecorder, CircuitBreaker,<br/>Telemetry: ITL + RoCE NIC Monitor)"]
        TPC["tpc/ (182 Direct TPC VLIW Kernels)<br/>(tpc-clang, 0 VLM Spill Regressions, 0 ABI Mismatch)"]
    end

    SRV --> DSV
    SRV --> TEXT
    SRV -. "UDS / HTTP" .-> VIS
    TEST --> DSV
    TEST --> TEXT
    DTOOL --> RT
    ISO --> SERVING
    ISO --> TEXT
    DSV --> SERVING
    DSV --> RT
    SERVING --> RT
    RT --> TPC
```

### Strict Dependency Invariants

| CMake Target | Scope | Allowed Dependencies | Verification Gate |
| :--- | :--- | :--- | :--- |
| **`g2m_runtime`** | Bare-metal Gaudi2 Direct-SCAL runtime (`src/direct_mme*.cpp`, `src/runtime.cpp`, `src/ep_comm.cpp`, `src/telemetry.cpp`, ...) | SynapseAI, HCL, SCAL, `hl-thunk`, `tpc` objects | Zero `dsv41_*` or `engram` includes |
| **`g2m_serving`** | Model-agnostic KV paging, host offload, Radix+NVMe L2 prefix cache, speculative/batching control laws, `ModelBackend` contract | `g2m_runtime` | Zero `dsv41_*` or `engram` includes |
| **`g2m_text`** | BPE tokenizer, Guided JSON/Schema/DSML FSM (`GuidedDecoder`), Jinja chat renderer | `third_party/llama`, `nlohmann/json` | Zero `dsv41_*` or SynapseAI includes |
| **`g2m_dsv41`** | DeepSeek-V4.1-Flash engine, DSpark/DFly2 plans, Engram, `Dsv41ModelBackend` | `g2m_serving`, `g2m_runtime` | Full Oracle / PPL / BatchInv / HBM gates |
| **`g2m_core`** | Convenience `INTERFACE` umbrella linking `g2m_dsv41` | `g2m_dsv41`, `g2m_serving`, `g2m_runtime` | Used by `g2m_server` and `g2m_dsv41_test` |

The L0 binary `test_runtime_serving_isolation` links **only** `g2m_serving + g2m_runtime + g2m_text`, and CI checks (`nm -C build/test_runtime_serving_isolation | grep -iE 'dsv41|engram'`) verify **zero** DeepSeek-V4.1 symbols enter the generic foundation.

---

## 2. Direct-SCAL Execution Model (`g2m_runtime`)

Traditional PyTorch/vLLM stacks on Gaudi2 route execution through dynamic Synapse graph compilation, incurring high host dispatch overhead and recipe cache jitter. `g2m_runtime` bypasses graph compilation on the hot path by submitting pre-compiled **Engine Command Buffers (ECBs)** directly into Synapse's **SCAL** command rings:

1. **Modular Direct-SCAL Core**:
   - `src/direct_mme.cpp`: `MmeTemplate` descriptor parser/synthesizer, `DirectRuntime` SCAL ring management, PDMA scatter/gather transfers, TPC ELF `.text` loader, and the 50 MHz HW tick profiler.
   - `src/direct_mme_emit.cpp`: `DirectPlan` & `DirectDynMmeSet` MME/TPC descriptor emitters, address/SRF patch tables, and ECB preparation.
   - `src/direct_mme_submit.cpp`: Tier-2 async submission pipelines — SM2↔SM3 LongSO hardware chaining overlapping MME/TPC compute with HCCL `AllGather` / `ReduceScatter` / `AllReduce`, PDMA fence-63 pipelines, and coalesced descriptor patch uploads.
2. **Zero-Rebuild Static Plans + Dynamic Patching**:
   - Compute graphs for decode buckets (`C1`, `B=1,2,4,8,16,32`) and prefill chunks are assembled once into `DirectPlan` ECBs residing in SCAL `hbm_shared` (`code_pool`).
   - Per-step position/address updates mutate only a few bytes in host shadow buffers and stream via batched PDMA (`flush_patches_and_upload`), achieving sub-50 µs host launch overhead.
3. **48 MiB On-Chip SRAM Ping-Pong & Dual-MME Balance**:
   - `include/g2m/sram_layout.hpp` statically audits all 48 MiB SRAM partitions (MME attention, BF16/FP8 dense projections, `4e`/`8e` MoE weight ping-pong).
   - Balanced Dual-MME (`MME0 || MME1`, `trans_b=true`) eliminates MoE straggler skew across 8 cards (reducing 40-layer MoE `max-of-8` skew by `-94.3%`, from `1.565 ms` to `0.089 ms`).
4. **Tier-2 Hardware Chaining (`EpCommunicator` + `DirectRuntime`)**:
   - Compute streams signal HCCL via LongSO monitors without CPU round-trips (`submit_overlap_then_join_hcl`, `submit_chain_route_rx_gather_sh`), overlapping shared-expert / attention compute directly against RoCEv2 collective transport.
5. **50 MHz On-Chip HW Tick Profiler**:
   - Injects zero-fence `PACKET_MSG_LONG` hardware timestamp writes (`50 MHz` = `20 ns/tick`) directly into ECBs (`DirectRuntime::enable_device_tick_profiler`).
   - Produces per-stage, per-rank Gantt breakdowns across all 8 cards with `< 1%` ratio distortion vs. unprofiled `prof=0` execution.

---

## 3. HBM & SCAL `code_pool` Conservation Design

Intel Gaudi2 HL-225 exposes `94.9687 GiB` usable HBM per card and a fixed `256 MiB` SCAL `hbm_shared` region (`85.00 MiB` hard cap for `code_pool` ECBs). `g2m` enforces strict conservation invariants:

- **Unified 544 KiB Elastic Page Pool (`IdxPageAllocator`, `include/g2m/kv_pages.hpp`)**:
  - Allocates 544 KiB frames (`512 KiB` data + `32 KiB` scales, 256B aligned) via a lowest-bit bitset (`std::countr_zero`) under the Gaudi2 32-bit AGU ceiling (`<= 3,855` frames per single bank `< 2 GiB`).
  - Supports elastic high-end tail borrowing (`SoloRegion` & `PrefillStage`), Copy-on-Write shared prefix page references, and four-state **Lazy Parking** (`Active / Parked / PendingEvict / Free`) to reuse HBM across multi-turn conversations.
- **Host RAM KV Offload (`HostKvOffload`, `src/host_kv_offload.cpp`)**:
  - Keeps hot decode rows (`R_dec`) resident in HBM while streaming cold compressed KV rows (`V41-FP4`, `288 B/row`) from NUMA-pinned host RAM over PCIe PDMA on demand, guarded by `PcieBackpressureController` (CL-2).
- **Constant-T Folding & `CodePoolHysteresis` (`include/g2m/phase4a_control_laws.hpp`)**:
  - Rather than compiling distinct verify plans for every `(B_local, K)` pair, physical bucket shrinking folds `(B_local, K)` onto existing resident `(B_plan, 6)` plans (`B=16, K=3 -> B_plan=8`, `B=16, K=1 -> B_plan=4`).
  - Cross-rank live residency bitmasks (`dp_plan_residency_mask()`) and compact 16-tile `K!=6` indexer segments keep `code_pool` strictly below `75–85 MiB` with **`ev = 0`** across `4K -> 16K -> 120K -> 1M` workloads.
  - On the reference 4-card Track C (`1M C64 AUTO`) profile, `synapse_free_bytes` is conserved byte-exactly at **`1,644,550,176 B (+0 B)`**.

---

## 4. Serving Subsystems (`g2m_serving` + `g2m_text` + `g2m_server`)

### 4.1 Modular `g2m_server` Decomposition

| Translation Unit | Responsibility |
| :--- | :--- |
| `apps/g2m_server.cpp` | Multi-rank fork/bootstrap, SHM/RPC lifecycle, async-signal-safe `SIGINT`/`SIGTERM` self-pipe & bounded `/dev/accel` graceful teardown (`--shutdown-timeout-sec`) |
| `apps/g2m_server_cli.cpp` | CLI flag parsing & validation (`0` net new `G2M_*` env vars), chat/VL template helpers, per-rank HBM telemetry publish |
| `apps/g2m_server_routes.cpp` | OpenAI HTTP/SSE routes (`/v1/chat/completions`, `/v1/completions`, `/v1/models` with Olla/Nest-compatible capability metadata, `/tokenize`), drain guard (`503`), Bearer auth, structured `/health`, and Prometheus `/metrics` |
| `apps/g2m_server_sched.cpp` | Continuous-batching scheduler loop, DualPath rank placement, chunked prefill anti-stall slicing (Gate 9), async token delivery & rolling ITL capture |
| `apps/g2m_server_rpc.cpp` | Collective multi-rank RPC dispatch, DSpark/DFly2 stochastic Eq.11 verification, Prompt Lookup trees, and Guided FSM logit hooks |

### 4.2 NVMe L2 Zero-Conversion Prefix Persistence (`PrefixRadixDir` + `PrefixDiskStore`)

- Stores raw device-native `V41-FP4` KV blocks (`288 B/row`) and SWA checkpoints directly on local NVMe with **zero CPU format conversion**, IEEE CRC32 checksums, a 128-bit model/topology fingerprint, and SHA-256 multimodal image salt (`mm_salt`) isolation.
- On restart (`RAM L1 = 0`), lazy metadata indexing registers checkpoints in milliseconds without preloading bytes; matching requests stream blocks via parallel `mmap` + 8-rank PDMA restore (`100K` prompt cold `6.64 s` -> **`0.288 s`, `23.1×`** speedup, 100% greedy bit-exact).

### 4.3 Smart Dynamic-N (`SmartDynKController`) & Prompt Lookup Trees

- **Smart Dynamic-N (`--smart-dyn-k auto`)**: Tracks unbiased right-censored acceptance rates (`DynKSlotTracker`) fused with `mtp2.conf` and per-bucket timing EMAs to select optimal physical verify depth `K in {1, 3, 6}` (with `tree6` on `8cB B in {4, 8}`), physically shrinking dense GEMM, attention, indexer, MoE, and HCCL buckets (`+44.9%` steady-state TPS and `-36.6%` ITL P50 on `8cB C=128 high-entropy`).
- **Prompt Lookup Dynamic Trees (`--prompt-lookup 1`)**: Merges suffix n-gram matches from both the current stream and `SharedPrefixLookupPool` directly into `SpecTreeTopology` (`N=6/8/12`) with adaptive backoff (`PromptLookupAdaptiveGate`), boosting code editing & RAG on 8c Track A from `~332 tok/s` to **`544–568 tok/s` (`1.64–1.71×`)** with 100% exact greedy parity.

### 4.4 Zero-Slowdown Guided JSON / Schema / DSML FSM (`GuidedDecoder`)

- Pre-builds a CoW-shared `GuidedVocabIndex` (~6.9 MiB host RAM, **`+0 B` HBM**) once before `fork()`.
- During speculative verification, greedy tokens undergo an O(1) bitset fast-path check (`~0.37 µs/tok`, **99.66% zero-D2H fast-accept rate**); full logit D2H + bitmask projection triggers **only** on the rare grammar violation (typically Token 0), backed by an async HPU-shadow mask prefetcher. Unconstrained requests pay **`0.00%`** overhead.

### 4.5 Zero-HBM Multimodal Vision & Video Sidecar (`g2m_vision_sidecar`)

- Decouples the 926 MiB vision tower into an out-of-process worker pool (`tools/vision_sidecar/`) running on dual-socket Xeon AVX-512 (or optional remote GPU with automatic failover to local UDS), preserving **`+0 B` HBM** on text-only deployments and only `60 KiB` (`bias_vl.bin`) when vision is enabled.
- Exchanges BF16 visual token spans over `/dev/shm` zero-copy leases with dead-PID orphan reclamation, SHA-256 LRU caching, pure in-memory PyAV video scene-cut extraction (`15s / 60s / 5min`, `0` temp files), and strict SSRF / pixel-bomb / placeholder-injection defenses.

### 4.6 7×24 Production Telemetry & `/dev/accel` Graceful Teardown

- **Telemetry (`include/g2m/telemetry.hpp`, `src/telemetry.cpp`)**:
  - **Per-Rank HBM Breakdown**: Exposes per-rank `synapse_free_bytes`, `code_pool_used_bytes`, `code_pool_cap_bytes`, `code_pool_evictions`, and `kv_pool_utilization` on `/health` and `/metrics`.
  - **Rolling ITL Quantiles**: `RollingItlTracker` records inter-delivery latency off the HPU hot path (in `delivery_thread`), reporting exact `itl_p50_ms`, `itl_p95_ms`, `itl_p99_ms`, `itl_max_ms`.
  - **RoCE / HBL NIC Health**: `RoceHealthMonitor` runs a non-blocking background sysfs scanner (`>= 2.5 s` interval; **0 µs** on inference hot path) over `/sys/class/infiniband/hbl_*/ports/*/hw_counters/{cw_uncorrect_accum,cw_corrected_accum,pcs_link_toggles}`, reporting startup baseline, current totals, deltas (`roce_uncorrectable_delta`), and `roce_degraded`. Gracefully reports `"available": false` when sysfs is absent.
- **Graceful `/dev/accel` Teardown**:
  - Async-signal-safe `SIGINT`/`SIGTERM` self-pipe (`pipe2(O_NONBLOCK | O_CLOEXEC)`) on Rank 0 drains HTTP (`503` to new requests), wakes/aborts in-flight active/prefill/queued waiters, stops the scheduler cleanly, broadcasts `CMD_QUIT` to all worker ranks, and unwinds `Dsv41Engine` / `DirectRuntime` / Synapse destructors cleanly so all HL-225 cards return to `768 MiB, 0%` with zero zombie `/dev/accel/accel*` handles. Master enforces `--shutdown-timeout-sec` (default `30s`) before escalating by PID only if a worker wedges.

---

## 5. Adding a New Model Backend (e.g., Qwen / GLM / DeepSeek-V5) in 3–5 Days

Because `g2m_runtime`, `g2m_serving`, and `g2m_text` contain **zero** DeepSeek-V4.1 dependencies, onboarding a new model family follows a concrete 5-step playbook:

### Day 1 — Weight Format, MME Templates & Model Library Skeleton
1. Create a new CMake static library target (e.g., `g2m_qwen3`) in `CMakeLists.txt` linking `PUBLIC g2m_serving g2m_runtime`.
2. Reuse `src/weights.cpp` (`O_RDONLY + MAP_PRIVATE` packed `.g2w` loader) and write a lightweight packing script in `tools/pack_<model>_g2w.py`.
3. Capture any new GEMM MME shapes using `g2m_direct_tool capture` and verify bit-exactness with `g2m_direct_tool gemmtest` (`--mme-desc ./mme_descs`).

### Day 2 — Model-Specific TPC Kernels & SRAM Audit
1. Reuse existing generic TPC primitives (RMSNorm, RoPE, SwiGLU, FP8 quant/dequant, ArgMax, Paged KV) or add new kernels in `tpc/kernels/` registered in `tpc/CMakeLists.txt`.
2. Register SRAM buffer partitions in `include/g2m/sram_layout.hpp` and add static layout assertions in `tools/test_sram_layout.cpp`.
3. Validate with:
   ```bash
   python3 tools/check_tpc_abi.py
   bash tools/check_direct_kernels.sh build/tpc
   ```

### Day 3 — Engine Implementation & `ModelBackend` Contract
1. Implement your concrete engine class (`<Model>Engine`) on top of `DirectRuntime`, `DirectPlan`, `EpCommunicator`, `IdxPageAllocator`, and `HostKvOffload`.
2. Implement a thin adapter inheriting from **`g2m::ModelBackend`** (`include/g2m/model_backend.hpp`), matching `include/g2m/dsv41_backend.hpp` / `src/dsv41_backend.cpp`:
   ```cpp
   class QwenModelBackend final : public g2m::ModelBackend {
   public:
       const g2m::ModelCapabilities& capabilities() const noexcept override;
       g2m::HbmBudgetSnapshot hbm_budget_snapshot() const override;
       g2m::DecodeStepResult decode_step(const g2m::DecodeStepRequest& req) override;
       void release_slot(int slot) override;
       void shutdown() override;
   };
   ```
   Keep hot-path QMAN execution devirtualized inside `<Model>Engine` (zero virtual-call overhead inside layer loops).

### Day 4 — Serving Integration (Radix+NVMe L2, Guided FSM, Speculation)
1. Wire `PrefixKvLayout` + `PrefixHash128` model fingerprinting so `PrefixRadixDir` and `PrefixDiskStore` (NVMe L2) work automatically.
2. Reuse `g2m_text` (`Tokenizer`, `GuidedVocabIndex`, `GuidedDecoder`, `tool_call_format.hpp`) and `g2m_serving` (`SmartDynKController`, `SpecTreeAdaptiveController`, `PromptLookupDrafter`, `VisionSidecarClient`) with zero re-implementation.
3. Add a model-specific chat codec header alongside `include/g2m/dsv41_chat_codec.hpp` if the model uses a different tool-call wire format.

### Day 5 — Numerical Parity & 50 MHz HW Profiling Sign-Off
1. Run BF16 Golden Oracle logit comparison (`cos >= 0.995` / exact greedy argmax) and 6-digit PPL parity (`tools/eval_ppl_logprob.py`).
2. Run `test_runtime_serving_isolation`, `check_phase4a_static_guards.py` (`0` new `G2M_*` env vars), and `check_oss_hygiene.py`.
3. Capture a 50 MHz HW tick Gantt profile across target `(B_local, ctx_len)` buckets to prune idle gaps and tune `SmartDynKController` cost tables (`include/g2m/phase4a_control_laws.hpp`).
