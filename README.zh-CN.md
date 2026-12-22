<div align="center">

# GaudiRun

面向 **DeepSeek-V4.1-Flash** 与 **Mistral 5** 的 1 卡–8 卡 Intel Gaudi2（HL-225）多模型独立 C++20 推理引擎

[![Models](https://img.shields.io/badge/Models-DeepSeek--V4.1--Flash_%7C_Mistral_5-4F46E5.svg)](#实测性能)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)](CMakeLists.txt)
[![Hardware](https://img.shields.io/badge/Intel_Gaudi2-1x--8x_HL--225-0071C5.svg)](#快速上手)
[![Prefill](https://img.shields.io/badge/Cold_Prefill-Up_to_35.8K_tok%2Fs-0EA5E9.svg)](#长文预填16k-到-1m与-nvme-持久化前缀缓存)
[![Context](https://img.shields.io/badge/Context-1M_Tokens-2E8B57.svg)](#长文预填16k-到-1m与-nvme-持久化前缀缓存)
[![Multimodal](https://img.shields.io/badge/Vision_%26_Video-0_B_HBM-FF6F00.svg)](#宿主机-cpu-图像与视频理解)

[English](README.md) | **简体中文**

<p>
  <a href="#实测性能">实测性能</a> ·
  <a href="#宿主机-cpu-图像与视频理解">图像与视频</a> ·
  <a href="#快速上手">快速上手</a> ·
  <a href="#架构与核心思路">架构与思路</a> ·
  <a href="#v20-主要更新按重要性排序">V2.0 更新</a> ·
  <a href="#致谢与开源许可">致谢与许可</a> ·
  <a href="https://www.bilibili.com/video/BV1yJULzsE8J/">B 站演示</a>
</p>

</div>

---

**GaudiRun** 是面向 **1 卡–8 卡 Intel Gaudi2（HL-225）** 的多模型独立 C++20 推理引擎，兼容 OpenAI 协议，不依赖 PyTorch、vLLM 或运行时图编译。单个 `g2m_server` 二进制（`--arch auto | dsv41 | mistral5`）同时内置 **DeepSeek-V4.1-Flash**（384 专家 MoE、1M 上下文、零显存宿主机 CPU 视觉与视频）与 **Mistral 5（`NemoChonk-Nano-95B-A7B-Preview`）**（512 专家 MXFP4 MoE、MTP-3、HPU 原生 Pixtral 视觉、零 Synapse MME 捕获与原生 RoCEv2）。依托预构建静态 Direct-SCAL 命令流，GaudiRun 在**长文 Prefill** 上尤为突出：冷预填最高达 **`35.8K tok/s`**（`128K 3.66 秒`、`1M 40.95 秒`），内存 Radix 命中 **`1M 1.48 秒`（`27.8 倍`）**，重启后 NVMe 命中 **`100K 0.288 秒`（`23.1 倍`）**，超 64K 部分前缀命中 **`750K 0.46~1.40 秒`（`34~103 倍`）**。

| 模型与模式 | 拓扑 | 适用场景 | Prefill 与前缀复用亮点 | 冷解码实测（关前缀缓存） |
| :--- | :--- | :--- | :--- | :--- |
| **DeepSeek-V4.1-Flash** · 8 卡交互 | 8x HL-225（`DP2×TP4`） | 对话、编码助手、视觉/视频、1M | 冷预填 `18.0K~20.2K`；`750K` 部分命中 `0.46~1.40 秒` | C=1 4K `236.8 tok/s`，提示词匹配 `544~568` |
| **DeepSeek-V4.1-Flash** · 8 卡吞吐 | 8x HL-225（`DP8×EP8`） | 高并发（`C=32~128`）、极速预填 | **冷预填 `30.0K~35.8K`**（`1M 40.95 秒`）；`1M` Radix `1.48 秒` | C=64 `4,037~4,094 tok/s`，C=128 峰值 `6,133`，纯显存 `32×1M` |
| **DeepSeek-V4.1-Flash** · 4 卡紧凑 | 4x HL-225（`TP4×EP4`） | 半机 1M 长文（最高 `C=64`） | `1M` 分页 + 内存卸载（余 `1.53 GiB` HBM） | C=1 4K `184.5 tok/s`，120K `140.9`，1M C=64 `1,324` |
| **Mistral 5**（`NemoChonk-Nano-95B`） | 1 / 2 / 4x HL-225 | 灵活 1–4 卡部署、HPU 视觉 | `2c TP2` 64K `4.53K`；`4c TP4` 64K **`4.72K~7.48K`**、`9/9` 捞针 | `DP4` `C=32 1,284~1,293`；`TP2` `C=1 192.8/228.9` |

数据均在 1–8 卡 HL-225（单卡可用 HBM `94.97 GiB`，双路 Xeon Platinum 8375C，SynapseAI 1.24.1）实测；除标明缓存命中外均为关闭前缀缓存冷测。

---

## 实测性能

### 解码速度：单流到 128 并发（4K 到 1M）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/decode-scaling-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/images/decode-scaling-light.svg" />
  <img alt="GaudiRun 解码性能扩展对比图：单流低延迟与多并发吞吐" src="docs/images/decode-scaling-light.svg" width="100%" />
</picture>

在 **DeepSeek-V4.1-Flash** 上，8 卡交互模式 4K 单流均值 `236.8 tok/s`（`15.7 ms/步`，峰值 `290.0`），120K 保持 `179.8 tok/s`；4 卡紧凑 4K 单流 `184.5 tok/s`，120K 在 64 槽卸载下为 `140.9 tok/s`（8 槽纯显存 `156.8`）。高并发下，8 卡吞吐模式 64 并发 4K/16K 稳态 `4,037 / 4,094 tok/s`，128 并发峰值 `6,133 tok/s`，支持纯显存 `32×1M`（`88.3 ms/步`）；4 卡 1M 在 64 并发下达 `1,324 tok/s`，精确守住 `1.53 GiB` 空闲 HBM、零代码池驱逐。

- **Prompt Lookup**：代码重构 / RAG 单流 8 卡从 `332~336` 提到 `544~568 tok/s`（4 卡 `289~345`），贪心逐字一致。
- **结构化输出（JSON / 工具调用）**：单流与 32 并发 `100%` 合规，无约束请求 `0.00%` 额外开销（`+0 B` HBM）。
- **125K 长预填并发抗卡顿**：512 token 切片使前台对话保持 `ITL P50 = 26.9 ms`、`P99 = 184~187 ms`，零卡顿。

### 长文预填（16K 到 1M）与 NVMe 持久化前缀缓存

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/prefill-and-cache-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/images/prefill-and-cache-light.svg" />
  <img alt="GaudiRun 冷预填吞吐与 NVMe 持久化缓存重启首字延迟对比图" src="docs/images/prefill-and-cache-light.svg" width="100%" />
</picture>

8 卡吞吐模式冷预填在 16K、32K、128K、1M 分别达 `30.0K`（`0.54 秒`）、`34.5K`（`0.95 秒`）、**`35.8K`（`3.66 秒`）**与 **`25.6K tok/s`（`40.95 秒`）**，HTTP 端到端实测与之接近（`30.1K~35.6K`、`1M 25.8K`、`3/3` 大海捞针）。8 卡交互模式为 `18.0K~20.2K tok/s`（`1M 16.6K`）。

重复前缀下，内存 Radix 命中将 1M 首字延迟从 `41.2 秒` 压至 **`1.48 秒`（`27.8 倍`）**。开启 NVMe 持久化（`--prefix-disk-dir`）后，即使完全重启且内存清空，16K 首字延迟降至 `0.145 秒`（`8.8 倍`），100K 降至 **`0.288 秒`（`23.1 倍`）**，图片降至 `0.090 秒`（`25.8 倍`），带 CRC32、模型指纹、强杀保护与按图 SHA-256 隔离。超 64K 部分前缀命中亦消除断崖（`750K` 冷 `47.6 秒` → **`0.46~1.40 秒`**，`34~103 倍`）。

### 高并发自适应推测（物理缩桶）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/adaptive-speculation-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/images/adaptive-speculation-light.svg" />
  <img alt="GaudiRun 128 并发下固定深度与自适应物理缩桶的吞吐及延迟对比图" src="docs/images/adaptive-speculation-light.svg" width="100%" />
</picture>

固定 6 步验证里简单掩码在高熵场景会浪费静态算力，128 并发反而倒退 `19.7%~24.1%`。默认开启的 `--smart-dyn-k auto` 按接受率物理切到更小计算桶（`K=3` 或跳过草稿的 `K=1`），128 并发吞吐提升 **`+18.1%~+44.9%`**、中位延迟下降 **`32.4%~36.6%`**，`+0 B` 显存开销。实测 `PPL 1.656315`（BF16 参考 `1.656263`，`+0.000052`），`C=3~128` 零 argmax 翻转。

### Mistral 5（`NemoChonk-Nano-95B`）：1 / 2 / 4 卡最佳工况

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/mistral5-benchmarks-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/images/mistral5-benchmarks-light.svg" />
  <img alt="Mistral 5 在 1 卡、2 卡 TP2、4 卡 TP4/DP2xTP2/DP4 下的最佳解码与预填工况图" src="docs/images/mistral5-benchmarks-light.svg" width="100%" />
</picture>

- **1 卡（`262K`）**：单张 96 GiB HL-225 可跑（余 `17.2 GiB`），64K 冷预填约 `3.7K tok/s`，裸测 `B=1 113.4` / `B=8 363.5 tok/s`；可线性扩展为 `4c DP4`。
- **2 卡 `TP2`（`262K`，最佳双卡交互与预填）**：余 `42.4 GiB`，62K 冷预填 `4.53K tok/s`（`13.7 秒`，64K `3/3` 捞针），`C=1 192.8 E2E / 228.9 稳态`（`13.9 ms` ITL，短提示套件），`C=8 438.3 / 519.0 稳态`。
- **4 卡（`TP4` 1M / `DP2×TP2` 512K / `DP4` 262K）**：`TP4` 余 `57.9 GiB`，64K 冷预填 **`4.72K~7.48K tok/s`**，`64K/256K/1M 9/9` 捞针，`C=1 160~163`（多域均值，`64K 178.9`、`1M 106.9`），`C=8 489.5`；`--profile throughput` 可达 `DP2×TP2` `C=8 546~572`（512K）或 **`DP4` `C=32 1,284~1,293 tok/s`**（262K）。

> 全部 `555` 个文本 + `40` 个 Pixtral 视觉 MME 模板均由主机端原生合成，**零 Synapse 捕获**。HPU 原生 Pixtral 视觉占 Rank 0 约 `3.3 GiB` HBM（支持图片，FP32 对照 `4/4`，冒烟首字 `120.5 ms`，`1024 MiB` 宿主机 LRU）；视频 `video_url` 与远端图床需配合 `--vision-fallback-endpoint` 走 CPU 侧车。

---

## 宿主机 CPU 图像与视频理解

在 **DeepSeek-V4.1-Flash** 上，`926 MiB` BF16 视觉塔独立运行于宿主机 AVX-512 侧车进程（`tools/vision_sidecar/server.py`，8 进程 + `/dev/shm` 零拷贝 + `1024 MiB` SHA-256 缓存），**`100%` 显存留给 LLM**（HPU 仅加载 `60 KiB` 路由偏置）。MP4 视频纯内存抽帧、零临时文件，并内置解压/像素炸弹与 SSRF 防护。

| 多模态场景 | 实测耗时 | 精度与资源 |
| :--- | :--- | :--- |
| 单图 OCR / 问答 | 约 `2.01 秒`（HTTP E2E） | `18/18` argmax 一致，对并发解码干扰 `< 1.3%` |
| 8 图冷并发 OCR | 侧车 `3.75~4.41 秒`（E2E `5.27~6.56 秒`） | `8/8` 准确（缓存命中 `8~11 ms`） |
| 15 秒 / 60 秒 / 5 分钟 MP4 | `6.45~7.78` / `7.37~9.02` / `9.86~12.41 秒`（8c） | `3/3` 时序问答准确，`0` 临时文件与泄漏 |

高频并发看图可将同一侧车部署到远端独立 GPU，主服务配 `--vision-endpoint http://<gpu-host>:8091 --vision-fallback-endpoint unix:///tmp/g2m_vision.sock` 即可自动本地兜底。

---

## 快速上手

### 环境要求

- **硬件与系统**：1–8 卡 Intel Gaudi2 HL-225（`96 GiB` HBM/卡），Ubuntu 22.04/24.04 + SynapseAI 1.24.1（`tpc-clang`）；源码编译另需 GCC 13+、CMake 3.20+、Ninja、`zlib`、`libzstd`。
- **宿主机内存（DeepSeek-V4.1-Flash）**：`64 GiB` 起步（NVMe 分级），`128~256 GiB` 甜点档（满内存解码 `99.6%`），`512 GiB+` 全内存驻留。
- **MME 描述符**：DeepSeek-V4.1 需每节点一次性用 1 张空闲卡捕获约 `40 MiB`（`g2m_direct_tool capture ./mme_descs 0`）；**Mistral 5 零捕获**。
- **KV 精度**：原生 `MXFP4`（`V41-FP4`）KV 相对 BF16 参考偏差仅 `+0.000052` PPL，`C=3~128` 零 argmax 翻转。

### 安装与启动

#### 方式一：Docker Compose（推荐）

```bash
# 拉取无 PyTorch 精简预构建镜像（1.57 GB，压缩传输约 380 MB）；也可本地执行 docker compose build gaudirun
docker pull ghcr.io/radohead/gaudirun:v2.0.0

# DeepSeek-V4.1-Flash：每节点一次性捕获 MME（1 张空闲卡）并打包权重
mkdir -p ./mme_descs
docker run --rm --runtime=habana -e HABANA_VISIBLE_MODULES=0 \
  -v "$PWD/mme_descs:/out" --entrypoint /opt/gaudirun/bin/g2m_direct_tool \
  ghcr.io/radohead/gaudirun:v2.0.0 capture /out 0
python3 tools/pack_dsv41_g2w.py --ckpt ./models/DeepSeek-V4.1-Flash --out-dir /dev/shm/g2m/dsv41_ep8

docker compose up -d                                                                     # 纯文本（:8080）
G2M_VISION_ENDPOINT=unix:///tmp/g2m_vision.sock docker compose --profile vision up -d   # + CPU 视觉/视频
M5_MODULES=0,1 docker compose --profile mistral5 up -d                                   # Mistral 5（无需 MME 捕获）
```

可通过 `.env` 或环境变量调整 `HOST_MODELS_DIR`、`HOST_WEIGHTS_DIR`、`HABANA_VISIBLE_MODULES`、`G2M_PROFILE`、`M5_MODULES`（`0` / `0,1` / `0,1,2,3`）。加 `--build-arg BUILD_VISION=1` 可将视觉依赖打进主镜像。

#### 方式二：预编译发行包 / 方式三：源码编译

预编译包（`gaudirun-<version>-synapse1.24.1-ubuntu24.04-x86_64.tar.gz`，或自行运行 `bash tools/package_release.sh`）解压后按相对路径自动发现 `tpc/*.o` 与 `scal-g2m.json`。源码编译：

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/g2m_direct_tool capture ./mme_descs 0   # 仅 DeepSeek-V4.1 需要，每节点一次
python3 tools/pack_dsv41_g2w.py --ckpt /mnt/models/DeepSeek-V4.1-Flash --out-dir /dev/shm/g2m/dsv41_ep8
```

### 最佳启动参数速查

默认值已启用 `8080` 端口、32 GiB 内存前缀缓存、自适应推测（`--smart-dyn-k auto`）、Prompt Lookup、结构化 JSON 与 30 秒优雅停机。

**DeepSeek-V4.1-Flash：**

- **8 卡日常交互 + 多模态 + 1M**（启用视觉时先后台起 `tools/vision_sidecar/server.py &`）：
  ```bash
  ./build/g2m_server --ckpt /mnt/models/DeepSeek-V4.1-Flash \
    --max-seq-len 1048576 --max-slots 64 --kv-paged 1 \
    --vision-endpoint unix:///tmp/g2m_vision.sock --prefix-disk-dir /var/cache/g2m/prefix_cache
  ```
- **8 卡高并发（`C=32~128`）**——纯显存 `32×1M` 改为 `--max-seq-len 1048576 --max-slots 4 --kv-paged 0`；需逐比特一致加 `--hcl-fp32`：
  ```bash
  ./build/g2m_server --ckpt /mnt/models/DeepSeek-V4.1-Flash \
    --profile throughput --max-seq-len 131072 --max-slots 16 --kv-paged 0
  ```
- **4 卡紧凑 1M**（自动启用主机内存分页卸载；短文低延迟改用 `--max-seq-len 131072`）：
  ```bash
  HABANA_VISIBLE_MODULES=0,1,2,3 ./build/g2m_server --modules 0,1,2,3 \
    --ckpt /mnt/models/DeepSeek-V4.1-Flash --max-seq-len 1048576 --max-slots 64 --kv-paged 1
  ```

**Mistral 5（`NemoChonk-Nano-95B-A7B-Preview`）—— 零 MME 捕获：**

```bash
python3 tools/pack_mistral5_g2w.py --model-dir /mnt/models/NemoChonk-Nano-95B-A7B-Preview --out /dev/shm/g2m/mistral5_nano.g2w
# 可选：提取 HPU 原生 Pixtral 视觉权重包
python3 tools/extract_mistral5_vision.py --ckpt /mnt/models/NemoChonk-Nano-95B-A7B-Preview --out-dir /var/lib/g2m/vision --shm-dir /dev/shm/g2m/vision

./build/g2m_server --arch mistral5 --modules 0,1 \
  --ckpt /mnt/models/NemoChonk-Nano-95B-A7B-Preview --weights /dev/shm/g2m/mistral5_nano.g2w \
  --port 8082 --max-seq-len 262144 --prefix-cache-mb 16384
```

按卡数选择最佳参数：
- **1 卡（`262K`）**：`--modules 0 --max-seq-len 262144`
- **2 卡 `TP2`（`262K`，最佳双卡交互与预填）**：`--modules 0,1 --max-seq-len 262144`
- **4 卡 `TP4`（`1M`，最佳长文）**：`--modules 0,1,2,3 --max-seq-len 1048576`
- **4 卡高吞吐**：追加 `--profile throughput`（`262K` 自动选 `DP4`，`512K` 自动选 `DP2×TP2`）
- **可选能力**：`--vision-endpoint hpu:///dev/shm/g2m/vision/mistral5_vision.bin` 开启 HPU 原生看图（Rank 0 约 `3.3 GiB` HBM；视频需配 `--vision-fallback-endpoint unix:///tmp/g2m_vision.sock` 走 CPU 侧车）；`--comm-backend native` 切换原生 RoCEv2。

### Engram 内存驻留与小内存 NVMe 分级缓存

内存不足 512 GiB 时，先用 `g2m_pack_engram` 将 DeepSeek-V4.1 约 `203 GiB` 的 Engram 词表一次性打包为 `188.83 GiB` 单文件 `G2EP0001`。运行时通过共享 TinyLFU 行缓存、跨卡请求合并与 `io_uring` `O_DIRECT` 消除 TP4 重复读盘并把冷 miss I/O 减半：

- **`>= 512 GiB`（默认）**：`--engram-residency auto` 自动预热并按 2 MiB 锁定（自动计入 `--prefix-cache-mb` 与 `32 GiB` 预留余量），后台巡检防回收，可配合 `g2m_engram_keeper` 实现重启 `0 秒` 复用。
- **`~128 GiB` 预算（甜点档）**：追加 `--engram-pack /mnt/nvme/dsv41_engram.g2ep --engram-cache-gb 128 --engram-residency prewarm --engram-io-qd 0`，自动将 L1 常驻内存、L14 走 NVMe 缓存，C=1 解码达满内存 **`99.6%`**（`135.6` vs `136.1 tok/s`，困惑度无损，`+0 B` HBM）。
- **`16~64 GiB` 预算**：同上改为 `--engram-cache-gb 64 --engram-residency off`（C=1 解码 `92.4%`，`0` I/O 错误）。详尽实测见 [`docs/engram_residency_nvme_empirical_report.md`](docs/engram_residency_nvme_empirical_report.md)。

### 超 64K 部分前缀缓存恢复（Issue #5）

为消除超 64K 部分前缀命中的首字延迟断崖，并通过 `usage.prompt_cache_timing` 暴露各阶段耗时（`cache_source`、`prefill_stage_used`、`restore_ms`、`stage_upload_ms`、`tail_prefill_ms`）：

- **Radix 优先路由 + 256 token 重叠预填**：热命中优先走快速恢复路径并守住滑窗边界。
- **栈局部 8K MME 流式索引与 4K/8K 分块 tile**：消除长尾退回小 tile，4 卡 140K 索引耗时降低 `33%~43%`，永久显存 `+0 B`。
- **多 DP 挂起槽位原生接管**：即使 `--prefix-cache-mb 0`，长尾也能经临时 `/dev/shm` 转交全卡预填阶段，零残留。
- **8 卡关键实测**：`750K` 冷预填 `47.6 秒` → **`0.46~1.40 秒`**（`34~103 倍`）；关前缀缓存下 `512K + 1038` 仅 `1.82 秒`（对比冷 `30.7 秒`，`4/4` 逐字一致）。

### OpenAI API 示例与默认采样

两款模型在省略参数时均默认 **`temperature = 1.0`、`top_p = 1.0`**（对齐 OpenAI 并避免 DeepSeek-V4.1 贪心复读），可通过 `G2M_DEFAULT_TEMPERATURE` / `G2M_DEFAULT_TOP_P` 调整默认值；请求支持 `min_p`、`repetition_penalty`（兼容别名 `repeat_penalty`）、`top_k`、`presence_penalty`、`frequency_penalty` 与 `seed`。确定性评测请显式传 `"temperature": 0.0`。

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"计算 17 * 23。"}],"max_tokens":64,"temperature":0.0}'

# 多模态（视频将 image_url 替换为 video_url 及 data:video/mp4;base64,...）
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,<BASE64>"}},{"type":"text","text":"读取总金额。"}]}],"max_tokens":128}'

curl -s http://127.0.0.1:8080/health | jq '{status, topology, itl, roce}'
```

systemd 模板、全量 CLI 参数与新模型接入指南见 [`deploy/README.md`](deploy/README.md) 与 [`docs/architecture.md`](docs/architecture.md)。

---

## 架构与核心思路

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-overview-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/images/architecture-overview-light.svg" />
  <img alt="GaudiRun 系统架构与数据流总览图" src="docs/images/architecture-overview-light.svg" width="100%" />
</picture>

- **静态 Direct-SCAL 命令流**：启动时预编计算图、推理期仅原地微调地址与位置，直接驱动 MME、24 个 TPC 核、48 MiB 片上 SRAM 与 RoCEv2（Mistral 5 已在主机端原生合成全部 MME 模板）。
- **4 卡稳跑 1M MoE + 64 并发**：原生 `288 B/行` 压缩 MXFP4 KV + 统一 `544 KiB` 弹性页池 + 选择性主机内存卸载（索引键常驻 HBM），满载仍精确守住 `1.53 GiB` 空闲显存、零代码池驱逐。
- **自适应推测物理缩桶**：按实时接受率把高熵请求真正切入更小预编译计算桶（`K=3` 或跳过草稿 `K=1`），避免大桶掩码浪费，零新增显存。
- **模型无关多模型底座**：六个核心静态库包含 `0` 个模型专属符号（`dsv41`/`engram`/`mistral5`），新接入 MoE 或稠密模型（Qwen3/MoE、GLM、DeepSeek-V5）可直接复用分页 KV、前缀缓存、多模态、遥测与网关。
- **边界与运维**：512 token 切片优先保障前台延迟（后台 125K 冷预填拉长至约 `76 秒`，批处理请用吞吐模式）；4 卡长文超过显存热窗口后受限 PCIe 带宽（纯显存多路 1M 选 8 卡）；内置 `/health`、Prometheus `/metrics` 与优雅 `SIGTERM` 释放。

---

## V2.0 主要更新（按重要性排序）

1. **多模型 V2 底座与 Mistral 5 生产后端**：完成六个模型无关核心库解耦（零模型符号泄漏），新增统一 `--arch auto | dsv41 | mistral5`，正式上线 Mistral 5（`1c` / `2c TP2` / `4c TP4` / `DP4` / `DP2×TP2`、零捕获主机合成 MME、HPU 原生 Pixtral 视觉与原生 RoCEv2）。
2. **极速冷预填与超 64K 部分前缀恢复（Issue #5 / PR #6 & PR #8）**：冷预填最高 `35.8K tok/s`（`1M 40.95 秒`）；落地 256 token 重叠预填、Radix 优先路由与 `usage.prompt_cache_timing`（PR #6），以及栈局部 8K MME 流式索引、4K/8K 分块 tile 与多 DP 挂起槽位原生接管（PR #8）。
3. **Engram RAM 驻留与小内存 NVMe 分级缓存（PR #3）**：提供单文件打包格式 + 共享 TinyLFU + 跨卡合并 + `io_uring` `O_DIRECT`（128 GiB 内存档达满内存 `99.6%`），并将前缀缓存纳入驻留预算，支持防 fork 退化与常驻守护进程。
4. **OpenAI 兼容性、默认采样对齐与 1 GiB 视觉缓存（PR #4）**：补齐 `/v1/models` 能力元数据（`Co-authored-by: Nat Tuck`）；双模型默认省略 `temperature` 上调为 `1.0`（`top_p=1.0`），支持 `min_p` 与 `repeat_penalty`，并将宿主机视觉 LRU 均扩容至 `1024 MiB`（`+0 B` HBM）。
5. **可重定位发行包、Docker 与稳定性加固**：支持相对路径自动定位 TPC 内核、`O(N log N)` Tekken 分词（`32K` 无空格 `<25 ms`）、tmpfs 空间不足动态驱逐重试、清理 Compose 中废弃的 Mistral 5 MME 挂载，以及零泄漏优雅退出（`241` 个直接 TPC 内核、`0` GCC 警告）。

### 重要修复（Hotfixes）
- 修复省略 `temperature` 时的贪心复读循环，以及 Mistral 5 未读取服务端默认采样环境变量的问题。
- 修复多 DP 挂起恢复屏障死锁、分块预填保存归属不一致、阶段升级索引错位与 `/dev/shm` 预分配影响 NUMA 大页的问题。
- 修复 Mistral 5 工具调用控制符截断、GDP 原地别名冲突、HPU Pixtral 尾块 NaN 与 JPEG 解码越界。
- 修复并发采样广播竞态、畸形请求误返 `500`（现为 HTTP `400`）、Draft-07 `$ref`/`allOf` Schema 解析及 TP4 稀疏/槽位对齐守卫。

---

## 致谢与开源许可

感谢 Intel Gaudi2 开源社区的探索，特别致敬：
1. [`1CatAI/1Cat-vLLM-Gaudi`](https://github.com/1CatAI/1Cat-vLLM-Gaudi)（Apache-2.0）—— Gaudi2 现代模型适配先驱。
2. [`JChen-318/GaudiInfer`](https://github.com/JChen-318/GaudiInfer)（Apache-2.0）—— Gaudi2 裸金属 C++20 Direct-SCAL 推理先驱。
3. [`tracycam/GaudiRT`](https://github.com/tracycam/GaudiRT)（Apache-2.0）—— Gaudi2 底层运行时与内核工具先驱。

同时感谢 [`HabanaAI/synapseai-core`](https://github.com/HabanaAI/synapseai-core)、[`HabanaAI/hcl`](https://github.com/HabanaAI/hcl)、[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)、[`yhirose/cpp-httplib`](https://github.com/yhirose/cpp-httplib) 与 [`nlohmann/json`](https://github.com/nlohmann/json)；完整声明见 [`NOTICE`](NOTICE)。

本项目采用 **Apache License, Version 2.0** 开源，详见 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)。
