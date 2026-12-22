<div align="center">

# GaudiRun

面向 **DeepSeek-V4.1-Flash** 与 **Mistral 5** 的 1 卡–8 卡 Intel Gaudi2（HL-225）多模型独立 C++20 推理引擎

[![Models](https://img.shields.io/badge/Models-DeepSeek--V4.1--Flash_%7C_Mistral_5-4F46E5.svg)](#实测性能)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)](CMakeLists.txt)
[![Hardware](https://img.shields.io/badge/Intel_Gaudi2-1x--8x_HL--225-0071C5.svg)](#快速上手与工况预设)
[![Prefill](https://img.shields.io/badge/Cold_Prefill-Up_to_35.8K_tok%2Fs-0EA5E9.svg)](#长文预填16k-到-1m与-nvme-持久化前缀缓存)
[![Context](https://img.shields.io/badge/Context-1M_Tokens-2E8B57.svg)](#长文预填16k-到-1m与-nvme-持久化前缀缓存)
[![Multimodal](https://img.shields.io/badge/Vision_%26_Video-0_B_HBM-FF6F00.svg)](#宿主机-cpu-图像与视频理解)

[English](README.md) | **简体中文**

<p>
  <a href="#实测性能">实测性能</a> ·
  <a href="#宿主机-cpu-图像与视频理解">图像与视频理解</a> ·
  <a href="#快速上手与工况预设">快速上手</a> ·
  <a href="#架构与路线选择">架构与路线</a> ·
  <a href="#v20-相对旧版本主要更新按重要性排序">V2.0 更新</a> ·
  <a href="#致谢与开源许可">致谢与许可</a> ·
  <a href="https://www.bilibili.com/video/BV1yJULzsE8J/">B 站实机演示</a>
</p>

</div>

---

**GaudiRun** 是一个面向 **1 卡–8 卡 Intel Gaudi2（HL-225）** 的多模型独立 C++20 推理引擎，兼容 OpenAI 协议，不依赖 PyTorch、vLLM 或运行时图编译。单个统一的 `g2m_server` 二进制（`--arch auto | dsv41 | mistral5`）同时内置旗舰 **`DeepSeek-V4.1-Flash`**（384 专家 MoE、40 层、1M 上下文、零显存宿主机 CPU 视觉与视频）与生产级 **`Mistral 5`（`NemoChonk-Nano-95B-A7B-Preview`）**（512 专家 MXFP4 MoE、32 层 GDP + 8 层稀疏 MQA-DSA、MTP-3、HPU 原生 Pixtral 视觉与原生 RoCEv2 通信）。通过直接向 Gaudi2 硬件队列提交预构建的静态命令流，GaudiRun 在**长文 Prefill（预填）**上表现尤为突出：冷预填最高达 **`35.8K tok/s`**（`128K` 仅 `3.66 秒`，`1M` 仅 `40.95 秒`），内存 Radix 命中 **`1M` 仅 `1.48 秒`（`27.8 倍`）**，重启后 NVMe 持久化命中 **`100K` 仅 `0.288 秒`（`23.1 倍`）**，超 64K 部分前缀命中加速（PR #6；完整 P1 根治见栈式 PR #8）。底层六个核心静态库包含 `0` 个模型专属符号，方便低成本接入 Qwen3 / Qwen-MoE、GLM、DeepSeek-V5 等更多模型。

针对不同模型、卡数和业务场景，同一二进制提供四类生产运行模式：

| 模型与运行模式 | 适用场景 | Prefill 与前缀复用亮点 | 典型解码实测（无前缀缓存冷测） | 对应预设 |
| :--- | :--- | :--- | :--- | :--- |
| **`DeepSeek-V4.1-Flash`** · 8 卡交互（`DP2×TP4`） | 日常对话、代码助手、看图看视频、1M | 冷预填 `18.0K~20.2K tok/s`（`1M 16.6K`）；超 64K 部分命中加速（PR #6；P1 见 PR #8） | 4K 单流 `236.8 tok/s`（`15.7 ms/步`）；提示词匹配 `544~568 tok/s`；125K 并发预填零卡顿 | [预设一](#预设一8-卡日常交互多模态与-1m-长文) |
| **`DeepSeek-V4.1-Flash`** · 8 卡吞吐（`DP8×EP8`） | 批量生成、高并发 API 服务、极速冷预填 | **冷预填 `30.0K~35.8K tok/s`**（`128K 3.66 秒`、**`1M 25.6K` / `40.95 秒`**）；`1M` Radix `1.48 秒` | 64 并发 4K / 16K 稳态 `4,037 / 4,094 tok/s`；128 并发峰值 `6,133 tok/s`；纯显存 `32×1M` | [预设二](#预设二8-卡高并发批量服务) |
| **`DeepSeek-V4.1-Flash`** · 4 卡紧凑（`TP4×EP4`） | 4 卡节点跑 1M 长文与多路服务 | 压缩 KV 加主机内存卸载（保留 `1.53 GiB`）；`pf128_` 4K/8K idx `-33%~-43%` | 4K 单流 `184.5 tok/s`；120K 单流 `140.9~156.8 tok/s`；1M 64 并发 `1,324 tok/s` | [预设三](#预设三4-卡紧凑-1m-长文) |
| **`Mistral 5`**（`NemoChonk-Nano-95B`） | 1/2/4 卡多拓扑（`DP4`/`TP2`/`TP4`/`DP2×TP2`）、HPU 视觉 | `2c TP2` 64K **`4.53K tok/s`**（`13.7 秒`）；`4c TP4` 64K **`4.72K~7.48K tok/s`**、`256K/1M 9/9` | `DP4` `C=32 1,277~1,293`；`TP2` `C=1 192.8/228.9`（`C=8 519`）；`TP4` `C=1 160~163`（`64K 178.9`） | [预设四](#预设四mistral-5nemochonk-nano-95b-a7b-preview1c2c-tp24c-tp4dp4dp2tp2--hpu-原生视觉) |

> **测试环境与口径**：下文数据均在 1 卡–8 卡 Intel Gaudi2 HL-225（单卡可用 HBM2e `94.97 GiB`，SynapseAI 1.24.1）搭配双路 Xeon Platinum 8375C（64 物理核，AVX-512）与本地 NVMe 盘的实机上测得。除非明确标出缓存命中，所有解码和预填结果均为无前缀缓存冷测。

---

## 实测性能

> **主攻旗舰模型**：`DeepSeek-V4.1-Flash`（384 专家 MoE、40 层、原生 1M 上下文与多模态视觉塔），实测平台为 4 卡与 8 卡 Intel Gaudi2 HL-225。

### 解码速度：从单流到 128 并发（4K 到 1M）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/decode-scaling-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/images/decode-scaling-light.svg" />
  <img alt="GaudiRun 解码性能扩展对比图：单流低延迟与多并发吞吐" src="docs/images/decode-scaling-light.svg" width="100%" />
</picture>

左图展示单流和低并发下的交互速度。在 8 卡低延迟交互模式下，4K 上下文单流均值为 `236.8 tok/s`（每步 `15.7 ms`，中文长文可达 `290.0 tok/s`），拉长到 120K 上下文后仍保持 `179.8 tok/s`（每步 `18.7 ms`）。在 4 卡紧凑模式下，4K 单流达到 `184.5 tok/s`，120K 单流在 8 槽纯显存下为 `156.8 tok/s`，开启 64 槽主机内存卸载后为 `140.9 tok/s`。

右图展示并发从 1 路拉升到 128 路时的吞吐扩展。8 卡高并发吞吐模式在 64 并发 4K 与 16K 稳态测试中分别跑出 `4,036.6` 和 `4,094.1 tok/s`（单路均在 `63 tok/s` 以上），128 并发开启自适应推测后服务压测达到 `4,838.5 tok/s`，低熵负载峰值达到 `6,132.9 tok/s`。如果需要在 8 卡上纯显存零卸载承载 32 路 1M 上下文，底层实测步耗时为 `88.25 ms`。4 卡 1M 模式下最高支持 64 并发，吞吐达到 `1,324 tok/s`，全程零代码池驱逐。

除了常规解码，日常对话与代码助手还有三项默认开启的实用能力：

- **提示词后缀匹配（Prompt Lookup）**：代码重构与长文档编辑中存在大量原文复用，8 卡单流速度可以从 `332~336 tok/s` 提到 `544~568 tok/s`（`1.64~1.71 倍`），4 卡提到 `289~345 tok/s`，贪心输出逐字一致。
- **结构化输出（JSON / JSON Schema / 工具调用）**：支持嵌套 `$defs/$ref`、中英文转义与思考标签混排，单流对抗与 32 并发测试 `100%` 合规。对不带约束的普通请求没有额外耗时（`0.00%`），也不占加速卡显存，只在宿主机共享一份 `6.93 MiB` 的词表索引。
- **125K 长预填并发抗卡顿实测**：8 卡交互模式默认按 512 token 切分后台长预填。当后台突然打入一条 125,000 token 的冷提示词时，前台活跃对话的中位字间延迟保持在 `26.9~27.1 ms`，`P99` 稳定在 `184.4~187.1 ms`（峰值 `203.9~222.9 ms`），全程零卡顿。

### 长文预填（16K 到 1M）与 NVMe 持久化前缀缓存

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/prefill-and-cache-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/images/prefill-and-cache-light.svg" />
  <img alt="GaudiRun 冷预填吞吐与 NVMe 持久化缓存重启首字延迟对比图" src="docs/images/prefill-and-cache-light.svg" width="100%" />
</picture>

左图是关闭前缀缓存时的单流冷预填表现。8 卡高并发吞吐模式在 16K、32K、128K、1M 下的冷预填速度分别为 `30.0K`、`34.5K`、`35.8K` 与 `25.6K tok/s`，对应首字延迟为 `0.54 秒`、`0.95 秒`、`3.66 秒` 和 `40.95 秒`；HTTP 端到端实测与之接近，为 `30.1K~35.6K` 及 `25.8K tok/s`。8 卡低延迟交互模式在同口径下跑出 `18.0K~20.2K tok/s`（1M 为 `16.6K tok/s`），两种模式的 1M 大海捞针检索均全部通过。

右图展示开启 NVMe 持久化前缀缓存后的跨重启加速。服务完全重启且内存缓存清空时，GaudiRun 直接从本地 NVMe 读回压缩好的原始 KV 块，经 IEEE CRC32 与 128 位模型拓扑指纹校验后恢复到显存：16K 代码库首字延迟从 `1.28 秒` 降到 `0.145 秒`（`8.8 倍`），100K 代码库从 `6.64 秒` 降到 `0.288 秒`（`23.1 倍`），多模态图像提示词从 `2.33 秒` 降到 `0.090 秒`（`25.8 倍`），贪心输出 SHA-256 逐字一致。落盘支持写中强杀防损和坏块自动修复。进程未重启、直接命中宿主机内存前缀缓存时，1M 上下文首字延迟可从 `41.2 秒` 压到 `1.48 秒`（`27.8 倍`）。

### 高并发自适应推测（物理缩桶）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/adaptive-speculation-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/images/adaptive-speculation-light.svg" />
  <img alt="GaudiRun 128 并发下固定深度与自适应物理缩桶的吞吐及延迟对比图" src="docs/images/adaptive-speculation-light.svg" width="100%" />
</picture>

高并发遇到高熵或高温生成时，固定 6 步推测（`K=6`）的接受率会明显下滑，验证开销反而拖慢整体输出。常见做法是在大计算桶里用掩码屏蔽多余的草稿 token，但在 Gaudi2 静态算子流上，稠密层、注意力、通信和草稿计算并没有真正变小，128 并发实测吞吐反而倒退了 `19.7%~24.1%`。

GaudiRun 默认开启的 `--smart-dyn-k auto` 会按实时接受率把验证直接切到预编译好的小计算桶里：低熵时保持完整 `K=6`（`6,133 tok/s`），中高熵时物理缩桶到 `K=3`（128 并发吞吐提升 `18.1%~44.9%`，中位字间延迟下降 `32.4%~36.6%`），到 `T=1.2` 这类高随机性场景时直接切到 `K=1` 跳过草稿阶段（吞吐提升 `24.6%`，延迟下降 `35.0%`）。整个切换不占额外显存，在 BF16 拓扑下 `240/240` 逐比特一致，随机采样分布也保持统计无损。

### Mistral 5（`NemoChonk-Nano-95B-A7B-Preview`）多拓扑实测

除旗舰 `DeepSeek-V4.1-Flash` 外，同一套 `g2m_server` 二进制现已内置生产级 **Mistral 5（`NemoChonk-Nano-95B-A7B-Preview`）** 后端（32 层 GDP + 8 层稀疏 MQA-DSA、512 专家 MXFP4 MoE、MTP-3 投机解码、HPU 原生 30 层 Pixtral 视觉塔与 `--comm-backend native` 裸金属 RoCEv2 通信）。以下均为无前缀缓存冷测（`--prefix-cache-mb 0`、`T=0.0`、HL-225 SynapseAI 1.24.1）：

| 拓扑 | 卡数与模式 | 上下文与单卡空闲显存 | 精度与长文验收 | 64K 冷预填 | 解码吞吐（`E2E` / `稳态`） |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **`1c` / `4c DP4`** | 1 卡或 4 卡（`--profile throughput`） | `262K`、空闲 `17.2 GiB`（`cp=39.9 MiB`） | 同套 MXFP4/FP8 引擎（单卡裸测 `B=1/B=8 = 113.4/363.5 tok/s`） | 约 `3.7K tok/s`（单卡 `PF4096`） | `DP4`：`C=1 139.8`、`C=4 517.4`、`C=16 931.7`、`C=32 1,277.4~1,284.2`（`mt=512` 达 `1,292.7 tok/s`） |
| **`2c TP2`** | 2 卡（`--profile interactive`） | `262K`、空闲 `42.4 GiB`（`cp=63.4 MiB`） | `PPL 4.292107`、`DECODE-TF 0.0184`、`LONG-TF 0.0198`、**大海捞针 `64K 3/3`** | **`4,525~4,530 tok/s`**（`13.67 s`，`62K`） | `C=1 192.8 / 228.9`、`C=4 320.2 / 436.4`、`C=8 375.9 / 511.3`（`mt=128`；`mt=256` 下 `C=8 438.3 / 519.0 tok/s`） |
| **`4c TP4`** | 4 卡（`--profile interactive`） | `262K`~`1M`、空闲 `57.9 GiB`（`cp=61.8 MiB`） | `PPL 4.303540`、`DECODE-TF 0.0171`、`LONG-TF 0.0159`、**大海捞针 `64K/256K/1M` `9/9`** | **`4,720~7,481 tok/s`**（`64K 3/3` 总 `34.5 s`；`256K 3.2K~3.6K`） | `C=1 160.1~162.6`（`64K 178.9`、`260K 153.5`、`1M 105.2~106.9`）、`C=4 334.8`、`C=8 448.7~489.5 tok/s` |
| **`4c DP2×TP2`** | 4 卡（`--profile throughput`, `512K`） | `512K`、空闲 `21.3 GiB`（`cp=36.6 MiB`） | 双路 `TP2` 副本（`max_slots=16`） | `512K` 吞吐模式自动选择 | `C=8 546.1~571.8 tok/s` E2E |

> **HPU 原生 Pixtral 视觉**：FP32 精度对照 `4/4` 通过（`cos 0.979~0.995`，PNG/JPEG 4:2:0/4:2:2 全零 NaN），端到端冒烟首字 `120.5 ms`，默认配备 `1024 MiB` 宿主机内存 SHA-256 特征 LRU 缓存（`+0 B` 额外 HBM）。
>
> **测试口径说明**：上表中 `2c TP2` 的 `C=1`（`192.8/228.9 tok/s` @ `mt=128, MTP=2.66, ITL P50=13.89 ms`；`173.4/187.4 tok/s` @ `mt=256, MTP=2.80`）测自短提示速度套件，而 `4c TP4` 的 `C=1`（`160.1~162.6 tok/s`）为 Wave P5 多域套件均值（`64K` 长文解码可达 `178.9 tok/s`）。

---

## 宿主机 CPU 图像与视频理解

GaudiRun 把图像与视频编码放在宿主机 CPU 上，没有塞进 Gaudi2 显存。

这样做原因很直接：原生 32 层视觉编码器权重接近 `926 MiB`，动态分辨率图片和多帧视频还会产生形状多变的中间激活张量。如果直接放进加速卡显存，不仅会挤占 MoE 专家权重和长上下文 KV 空间，还容易造成显存碎片甚至 OOM。把视觉塔挪到宿主机双路 Xeon Platinum 8375C 的独立 Python 侧车进程里用 AVX-512 计算后，Gaudi2 显存可以 `100%` 留给大语言模型。启用多模态时加速卡仅多加载 `60 KiB` 路由偏置，纯文本模式占用 `0 B`。

在实现上，侧车启动 8 个对称的 AVX-512 工作进程并绑定在独立 CPU 核心上，与加速卡驱动核心错开，避免互相抢占。视频理解采用 PyAV 纯内存流式解码，直接从内存字节流拆帧，结合均匀时间锚点和画面亮度变化自动挑帧并打上时间戳，全程不写磁盘临时文件。编码得到的 BF16 视觉特征通过本地 Unix 套接字和 `/dev/shm` 共享内存零拷贝交给推理引擎，带租约回收与默认 `1024 MiB` 的 SHA-256 特征缓存（`--cache-mb 1024`），相同图片命中缓存只需 `8~11 ms`。网关同时内置流式 `gzip`/`zstd` 解压，以及压缩炸弹、超大图像素限制和 SSRF 防护。

| 多模态实测场景 | 8 卡实测（HTTP 端到端） | 4 卡实测（HTTP 端到端） | 备注与资源审计 |
| :--- | :---: | :---: | :--- |
| 单图 OCR 与视觉问答 | 约 `2.01 秒` | 几何计数与高清发票 OCR 均准确 | 对并发单流解码干扰 `< 1.3%`（实测 `+0.50%~+1.12%`） |
| 8 图同时冷并发 OCR | `5.27~6.56 秒`（吞吐模式 `5.88 秒`） | `8/8` 准确 | 侧车纯编码 `3.75~4.41 秒`（均摊 `0.47~0.55 秒/图`） |
| 15 秒 MP4 视频（约 `1,877` token） | `6.45~7.78 秒` | `6.47 秒` | 内存 PyAV 抽帧，时序问答准确，`0` 临时文件与泄漏 |
| 60 秒 MP4 视频（约 `2,495` token） | `7.37~9.02 秒` | `7.29 秒` | 内存 PyAV 抽帧，时序问答准确，`0` 临时文件与泄漏 |
| 5 分钟 MP4 视频（约 `3,321` token） | `9.86~12.41 秒` | `10.16 秒` | 内存 PyAV 抽帧，时序问答准确，`0` 临时文件与泄漏 |

同一张图的多轮追问前缀缓存命中率达到 `98.66%`，不同图片靠 SHA-256 盐值完全隔离，不会串台。

不过宿主机 CPU 编码也有代价：如果瞬间同时打入 8 张高分辨率新图，宿主机 64 核 AVX-512 会被打满，纯编码需要 `3.75~4.41 秒`，在虚拟化环境下还可能因为功耗降频或 vCPU 争抢暂时拉高并发解码延迟。如果业务以高频并发看图为主，可以把视觉侧车部署到远端独立 GPU 上（`server.py --backend remote-gpu`），启动主服务时同时指定 `--vision-endpoint http://<gpu-host>:8091` 和 `--vision-fallback-endpoint unix:///tmp/g2m_vision.sock`。平时走远端 GPU 加速，远端故障时会自动切回本地 CPU 兜底。

---

## 快速上手与工况预设

### 环境要求

- **硬件与驱动**：4 卡或 8 卡 Intel Gaudi2 HL-225（单卡 `96 GiB` HBM），Ubuntu 22.04 / 24.04 与 Intel SynapseAI 1.24.1（含 `habanalabs-graph`、`habanalabs-dkms` 及 `/opt/habanalabs/bin/tpc-clang`）。源码编译额外需要 GCC 13+（C++20）、CMake 3.20+、Ninja、`zlib` 与 `libzstd`。
- **宿主机内存、防驱逐驻留与小内存 NVMe Engram 分级缓存**：
  - `64 GiB` 起步（`16~64 GiB` 缓存预算）：用 `g2m_pack_engram` 一次性将 `~203 GiB` Engram 词表打包为 `188.83 GiB` 单文件 `G2EP0001`，通过跨进程共享（`MAP_SHARED`）TinyLFU 抗扫描行缓存 + 跨卡 singleflight 去重 + `io_uring` `ReadFixed` `512 B` `O_DIRECT` 从 NVMe 按需流式读取（冷 miss 读次数减半，TP4 无重复盘读）。
  - `128~256 GiB` 推荐（NVMe 甜点档）：`--engram-cache-gb 128` 自动将完整 **L1**（`94.42 GiB`）晋升常驻内存，并将剩余 `33.58 GiB`（`1.277 亿` 行 264B 紧凑行）专供 **L14** `O_DIRECT` 缓存，单流解码达满内存热态 **`99.6%`**，困惑度逐位一致。
  - `512 GiB+` 最佳（大内存零退化驻留）：默认 `--engram-residency auto` 自动预热并按 2 MiB 粗粒度 `mlock` 锁定（自动计入 `--prefix-cache-mb` 并预留 `--engram-residency-reserve-gb 32`，配合 `MADV_DONTFORK` 消除多进程 `fork()` 页表销毁开销），后台 `mincore()` 线程巡检防回收；可选常驻守护进程 `g2m_engram_keeper` 实现服务重启 `0s` 免重读。
- **KV 精度口径**：硬件原生分块 `MXFP4`（`V41-FP4`）KV 压缩在 8 卡上实测困惑度为 `1.656315`，对比 BF16 参考值 `1.656263` 偏差仅 `+0.000052`，3 到 128 并发零 argmax 翻转。
- **一次性 MME 描述符（`mme_descs/`）**：约 `40 MiB`（`500` 个 GEMM 算子形状、`4,478` 份 SynapseAI 文本转储），不随源码提交，也无法在无卡的 `docker build` 阶段离线生成。每台 Gaudi2 节点仅需占用 1 张空闲卡执行一次 `g2m_direct_tool capture ./mme_descs 0`，之后留存于 `./mme_descs` 或只读挂载进容器即可。

### 安装与权重准备

#### 方式一：Docker Compose（推荐）

```bash
# 1) 构建核心纯文本镜像（基于 SynapseAI 1.24.1）
docker compose build gaudirun

# 2) 每台节点一次性捕获 MME 描述符（使用 1 张空闲 Gaudi2 卡，约 40 MiB）
mkdir -p ./mme_descs
docker run --rm --runtime=habana -e HABANA_VISIBLE_MODULES=0 \
  -v "$PWD/mme_descs:/out" --entrypoint /opt/gaudirun/bin/g2m_direct_tool \
  gaudirun:latest capture /out 0

# 3) 将 safetensors 打包为 .g2w 分片（64 GiB 内存机器可直接输出到 NVMe 目录）
python3 tools/pack_dsv41_g2w.py \
  --ckpt ./models/DeepSeek-V4.1-Flash \
  --out-dir /dev/shm/g2m/dsv41_ep8

# 4) 启动纯文本推理服务（默认监听 8080 端口）
docker compose up -d

# 如需同时开启零显存图像与视频理解（独立精简 CPU 视觉侧车，共享 /tmp 与 /dev/shm）
G2M_VISION_ENDPOINT=unix:///tmp/g2m_vision.sock docker compose --profile vision up -d
```

可通过环境变量或 `.env` 自定义 `HOST_MODELS_DIR`、`HOST_WEIGHTS_DIR`、`HABANA_VISIBLE_MODULES` 与 `G2M_PROFILE=throughput`。若希望把视觉依赖打进主镜像，可在构建时传 `--build-arg BUILD_VISION=1`。

#### 方式二：预编译发行包（免编译）

从 GitHub Releases 下载 `gaudirun-<version>-synapse1.24.1-ubuntu24.04-x86_64.tar.gz`（或 `ubuntu22.04`）及对应 `.sha256`（也可自行运行 `bash tools/package_release.sh` 打包）：

```bash
sha256sum -c gaudirun-<version>-synapse1.24.1-ubuntu24.04-x86_64.tar.gz.sha256
tar -xzf gaudirun-<version>-synapse1.24.1-ubuntu24.04-x86_64.tar.gz
cd gaudirun-<version>-synapse1.24.1-ubuntu24.04-x86_64

# 一次性捕获 MME 描述符（1 张空闲卡）并打包权重
./bin/gaudirun capture-mme ./mme_descs 0
python3 tools/pack_dsv41_g2w.py \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --out-dir /dev/shm/g2m/dsv41_ep8

# 发行包内自动按相对路径定位 241 个 tpc/*.o 内核与 tools/scal-g2m.json
./bin/gaudirun --ckpt /mnt/models/DeepSeek-V4.1-Flash --max-seq-len 1048576 --max-slots 64 --kv-paged 1
```

#### 方式三：从源码编译

```bash
# 1) 编译 C++20 服务端、MME 捕获工具与 241 个 Gaudi2 TPC 内核
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 2) 每台节点一次性捕获 MME 描述符（使用 1 张空闲卡）
./build/g2m_direct_tool capture ./mme_descs 0

# 3) 将模型 safetensors 打包为只读分片（默认输出目录 /dev/shm/g2m/dsv41_ep8）
python3 tools/pack_dsv41_g2w.py \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --out-dir /dev/shm/g2m/dsv41_ep8

# 4) 可选：一键安装宿主机视觉侧车依赖并提取视觉权重包与 60 KiB 路由偏置
python3 -m venv tools/vision_sidecar/.venv && \
  tools/vision_sidecar/.venv/bin/pip install -r tools/vision_sidecar/requirements.txt
# 或使用 uv：uv sync --directory tools/vision_sidecar
python3 tools/extract_dsv41_vision.py \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --out-dir /var/lib/g2m/vision \
  --shm-dir /dev/shm/g2m/vision
```

> 监听端口（`8080`）、32 GiB 内存前缀缓存、自适应推测、提示词后缀匹配、结构化 JSON 解码、SCAL 配置发现与视觉路由偏置加载都已设为默认值，无需手动堆砌参数。

### 四套工况预设

#### 预设一：8 卡日常交互、多模态与 1M 长文

适合对话、Coding Agent、看图看视频与重启秒恢复：

```bash
# 先在后台启动宿主机 CPU 视觉与视频侧车（默认监听 unix:///tmp/g2m_vision.sock）
./tools/vision_sidecar/.venv/bin/python tools/vision_sidecar/server.py &

# 启动 8 卡交互服务（默认 8080 端口、32 GiB 内存前缀缓存、512 token 抗卡顿切片）
./build/g2m_server \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --max-seq-len 1048576 --max-slots 64 --kv-paged 1 \
  --vision-endpoint unix:///tmp/g2m_vision.sock \
  --prefix-disk-dir /var/cache/g2m/prefix_cache
```

如需远端 GPU 加速看图并保留本地 CPU 自动兜底，把 `--vision-endpoint` 改为 `--vision-endpoint http://<gpu-host>:8091 --vision-fallback-endpoint unix:///tmp/g2m_vision.sock` 即可。

#### 预设二：8 卡高并发批量服务

适合 32 到 128 并发的大规模生成与 API 服务：

```bash
./build/g2m_server \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --profile throughput \
  --max-seq-len 131072 --max-slots 16 --kv-paged 0
```

如需在 8 卡上纯显存零卸载跑 32 路 1M 上下文，把最后一行改为 `--max-seq-len 1048576 --max-slots 4 --kv-paged 0`。如需高并发下的跨卡逐比特严格一致，额外加上 `--hcl-fp32`（短提示约 `2.9%` 吞吐代价）。

#### 预设三：4 卡紧凑 1M 长文

适合 4 卡节点同时承载 1M 上下文与 64 并发槽位，自动启用主机内存分页卸载：

```bash
export HABANA_VISIBLE_MODULES="0,1,2,3"
./build/g2m_server \
  --modules 0,1,2,3 \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --max-seq-len 1048576 --max-slots 64 --kv-paged 1
```

如果 4 卡上主要跑 128K 以内的低延迟交互，把 `--max-seq-len` 改为 `131072` 可在显存里常驻更多 MoE 层。

#### 预设四：Mistral 5（`NemoChonk-Nano-95B-A7B-Preview`，`1c`/`2c TP2`/`4c TP4`/`DP4`/`DP2×TP2` + HPU 原生视觉）

```bash
# 1) 将 Mistral 5 safetensors（MXFP4 专家）打包为单个 G2EW0001 .g2w 文件
python3 tools/pack_mistral5_g2w.py \
  --model-dir /mnt/models/NemoChonk-Nano-95B-A7B-Preview \
  --out /dev/shm/g2m/mistral5_nano.g2w

# 2) 可选：提取 278 张量 BF16 Pixtral 视觉权重包（G2MV0001），用于 HPU 原生看图
python3 tools/extract_mistral5_vision.py \
  --ckpt /mnt/models/NemoChonk-Nano-95B-A7B-Preview \
  --out-dir /var/lib/g2m/vision \
  --shm-dir /dev/shm/g2m/vision

# 3) 启动 4 卡 Mistral 5（--arch auto 亦可按 G2EW0001 / tekken.json 自动识别）
#    全部 555 个文本 + 40 个 Pixtral 视觉 MME 模板已由主机端原生合成，无需执行一次性 Synapse 捕获。
./build/g2m_server \
  --arch mistral5 --modules 0,1,2,3 \
  --ckpt /mnt/models/NemoChonk-Nano-95B-A7B-Preview \
  --weights /dev/shm/g2m/mistral5_nano.g2w \
  --port 8082 --max-seq-len 131072 --prefix-cache-mb 16384 \
  --vision-endpoint hpu:///dev/shm/g2m/vision/mistral5_vision.bin
```

可通过 `--modules 0,1` 运行双卡 `TP2`，通过 `--profile throughput` 切换为 `DP4`（4 路单卡副本）或 `512K` 下的 `DP2×TP2`，或通过 `--comm-backend native` 在 Mistral 5 上启用原生 RoCEv2 集合通信；Docker Compose 可直接运行 `docker compose --profile mistral5 up -d`。

### Engram 内存防退化与小内存 NVMe 分级缓存

宿主机内存装不下完整 `~203 GiB` Engram 词表时，先用离线工具一次性将原始 `safetensors` 打包为紧凑单文件 `G2EP0001`（`188.83 GiB`，把 256B FP8 E4M3FN 权重与 8B E8M0 缩放合并为 264B 连续行，冷 miss NVMe 随机读次数减半，AVX-512 运行时反量化逐比特 0 误差）：

```bash
./build/g2m_pack_engram \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --engram-meta /dev/shm/g2m/engram_meta.bin \
  --out /mnt/nvme/dsv41_engram.g2ep
```

随后按可用内存，在上方任意启动预设中追加对应参数即可：

| 可用宿主机内存 | 推荐参数 | 生效机制 |
| :--- | :--- | :--- |
| **>= 512 GiB**（大内存常驻） | *(默认)* `--engram-residency auto` | 自动预热并按 2 MiB `mlock` 锁定（自动计入 `--prefix-cache-mb` 与 `32 GiB` 预留余量；使用 `MADV_DONTFORK` 与异步重叠停机释放），后台 `mincore()` 巡检防页缓存被悄悄回收。常驻运行 `./build/g2m_engram_keeper --ckpt ... --engram-meta ...` 可实现重启 `0s` 免重预热。 |
| **~128 GiB Engram 预算**（NVMe 甜点档） | `--engram-pack /mnt/nvme/dsv41_engram.g2ep --engram-cache-gb 128 --engram-residency prewarm --engram-io-qd 0` | 自动将 **L1 整表**（`94.42 GiB`）晋升常驻 RAM，剩余 **`33.58 GiB`**（`127.7M` 行 264B 紧凑行）专供 **L14**（`MAP_SHARED` TinyLFU + 跨卡 singleflight + `io_uring` `ReadFixed` `512 B` `O_DIRECT`）。 |
| **16~64 GiB Engram 预算**（小内存档） | `--engram-pack /mnt/nvme/dsv41_engram.g2ep --engram-cache-gb 64 --engram-residency off --engram-io-qd 0` | 按空闲内存将 `--engram-cache-gb` 设为 `16`~`64`；保持 `--engram-io-qd 0` 可自动对齐 NVMe `nr_requests` 队列深度，防止多进程互相挤爆磁盘队列。 |

**8 卡 Gaudi2 实机实测效果**（严格 `O_DIRECT`、关闭前缀缓存、`0` I/O 错误、`0` 超时）：

| 配置档位 | Track B 解码（`C1` / `C64`） | Track B HTTP 32K 预填（`空缓存` → `预热后新冷文` → `复读命中`） | Track A 解码（`C1` / `C64`） | 精度与 HBM |
| :--- | :---: | :---: | :---: | :---: |
| **全内存热态基线** | `136.1` / `3,220.2 tok/s` | `31.8K tok/s` | `168.7` / `1,811.5 tok/s` | `PPL 1.656315` |
| **128 GiB NVMe**（`L1` 常驻 + `L14` `33.6G` `O_DIRECT`） | **`135.6`**（`99.6%`） / **`2,196.4 tok/s`** | `3.46K` → `10.8K`（轻预热）* → **`32.5K`**（`102.1%`） | **`169.3`**（`100.4%`） / **`1,707.7`**（`94.3%`） | `PPL 1.656315`（`+0.000052`），4 卡 1M `C64` HBM `+0 B`（剩余 `1.53 GiB`） |
| **64 GiB NVMe**（全冷 `O_DIRECT`） | **`125.8`**（`92.4%`） / **`1,305.7 tok/s`** | `1.88K` → — → **`32.2K`**（`101.4%`） | — | `0` I/O 错误、`0` 超时 |

> *8 卡 HTTP 端到端实测中，`10.8K tok/s` 仅用了 `62.6K` 预热 token 即喂入全新未见 `32K` 冷文；在纯 CPU 基准 `bench_engram_io` 中经 `6M` token 预热后（8 进程 `SP8`、`O_DIRECT`），全新未见 `32K` 预填可达 `40.7K tok/s`（盘读仅 `41.93 MiB`）。跨卡 singleflight 将 TP4 下 `4×` 重复盘读压降至 `1.00×`；`/health` 与 `/metrics` 实时导出驻留率、`other_claim_bytes`、`headroom_insufficient`、命中率、合并计数及 `io_uring` 状态。完整方法与分阶段数据见 [`docs/engram_residency_nvme_empirical_report.md`](docs/engram_residency_nvme_empirical_report.md)。

### OpenAI 协议调用示例与默认采样策略

`DeepSeek-V4.1-Flash` 与 `Mistral 5` 在客户端省略采样参数时均默认使用 **`temperature = 1.0`、`top_p = 1.0`**（对齐 OpenAI 协议并避免 DeepSeek-V4.1 贪心复读循环）；运维可通过 `G2M_DEFAULT_TEMPERATURE` / `G2M_DEFAULT_TOP_P` 环境变量覆盖服务端默认值。单请求支持 `temperature`、`top_p`、`top_k`、`min_p`（`[0, 1]`）、`repetition_penalty`（兼容别名 `repeat_penalty`，同时传时以 `repetition_penalty` 为准）、`presence_penalty`、`frequency_penalty` 与 `seed`；做确定性评测或基准测试时请显式传入 `"temperature": 0.0`。

前三套 `DeepSeek-V4.1-Flash` 预设默认均监听 `http://127.0.0.1:8080`，默认模型名为 `DeepSeek-V4.1-Flash`（预设四 `Mistral 5` 示例监听 `8082`）：

```bash
# 交互式文本对话（省略 temperature 时默认使用 1.0，top_p=1.0）
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash",
    "messages": [{"role": "user", "content": "用三句话说明静态命令流为什么能消除推理抖动。"}],
    "max_tokens": 128,
    "min_p": 0.05,
    "repeat_penalty": 1.05
  }'

# 确定性贪心评测（显式指定 temperature: 0.0）
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash",
    "messages": [{"role": "user", "content": "计算 17 * 23。"}],
    "max_tokens": 64,
    "temperature": 0.0
  }'

# 图像理解（image_url 支持 Base64 Data URI）
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_PNG>"}},
        {"type": "text", "text": "读取图中的发票编号与总金额。"}
      ]
    }],
    "max_tokens": 128
  }'

# 视频理解（video_url 支持 Base64 MP4）
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,<BASE64_MP4>"}},
        {"type": "text", "text": "按时间顺序列出视频里发生的事件。"}
      ]
    }],
    "max_tokens": 160
  }'
```

7×24 systemd 部署模板见 [`deploy/README.md`](deploy/README.md)；完整源码分层、全量 `g2m_server` CLI 参数对照表与新模型接入指南见 [`docs/architecture.md`](docs/architecture.md#6-complete-g2m_server-cli-reference)。

---

## 架构与路线选择

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-overview-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/images/architecture-overview-light.svg" />
  <img alt="GaudiRun 系统架构与数据流总览图" src="docs/images/architecture-overview-light.svg" width="100%" />
</picture>

GaudiRun 在顶层做了两条路线选择。一是绕开动态图编译器，基于标准 SynapseAI 1.24.1 直接向 Gaudi2 提交预构建的 Direct-SCAL 静态命令流：服务启动时一次性编好计算计划，推理时只对地址和位置槽位做轻量原地热补丁，避开动态重编译毛刺和显存碎片。二是把多模态视觉编码解耦到宿主机 CPU 侧车进程，确保加速卡上的每一字节显存都只服务于大模型权重和长上下文 KV。

在大量成熟社区思路之上，本项目自己磨出两处比较满意的工程设计：

1. **4 卡 384 GiB 稳跑 384 专家 MoE + 1M 上下文 + 64 并发**：把原生 `288 B/行` 压缩 KV（含全部全局源与索引键共 `890 B/token`）、统一 `544 KiB` 弹性分页池与选择性主机内存卸载结合起来。索引键常驻 HBM 保证检索不卡顿，冷 KV 页按需经 PCIe DMA 换入换出，64 并发满载 1M 时仍能精确守住 `1.53 GiB`（`1,644,550,176 B`）空闲显存，代码池零驱逐。
2. **自适应推测的真实物理缩桶**：验证了简单掩码截断在静态算子流上的掉速陷阱后，改用零新增显存的物理缩桶切换，按实时接受率把高熵请求自动折进预编译的小计算桶（`K=3`），并在高温场景直接切到 `K=1` 跳过草稿阶段，把高熵吞吐拉高 `18%~45%`、中位延迟压低 `32%~37%`。

几个实话实说的边界：8 卡交互模式用 512 token 切片优先保障前台延迟，代价是后台 125K 冷预填耗时拉长到约 `76 秒`（空载时约 `6 秒`），偏重批处理吞吐请用吞吐模式；4 卡超长文并发工作集超过显存热窗口后会受限于 PCIe 带宽，多路纯显存 1M 服务建议选 8 卡吞吐模式。在数值与稳定性上，8 卡交互模式实测困惑度为 `1.656315`（与参考值 `1.656263` 偏差 `+0.000052`），跨并发零 argmax 翻转；服务内置 `/health` 与 Prometheus `/metrics` 遥测（逐卡显存、滚动字间延迟分位数与 RoCEv2 网卡硬件计数）以及优雅停机释放。

### 模型无关底座与新模型扩展

`DeepSeek-V4.1-Flash` 是 GaudiRun 的旗舰生产后端，同时 V2 架构按可复用多模型 Gaudi2 推理底座构建。底层六个核心静态库（`libg2m_runtime.a`、`libg2m_ops.a`、`libg2m_serving.a`、`libg2m_vision.a`、`libg2m_text.a` 与 `libg2m_server_frontend.a`）经 `tools/check_layer_isolation.py` 校验包含 `0` 个模型专属符号（`dsv41`、`engram`、`mistral5`）。除 `DeepSeek-V4.1-Flash`（`--arch dsv41`）外，统一 `g2m_server` 二进制现已内置生产级 **`Mistral 5` / `NemoChonk-Nano-95B-A7B-Preview`** 后端（`--arch mistral5`），支持 `1c` / `2c TP2` / `4c TP4` / `DP4` / `DP2×TP2`、主机端原生合成 MME 模板（零 Synapse 捕获）、HPU 原生 Pixtral 视觉、原生 RoCEv2 通信与 `64K` / `256K` / `1M` 大海捞针（`9/9`）。`/v1/models` 同时导出兼容 Olla/Nest 的能力元数据（`max_model_len`、`default_max_tokens`、`supports_vision`、`input_modalities`、`output_modalities`、`supports_prompt_caching`、`supports_function_calling`、`supports_reasoning`、`thinking_levels`、`supports_speculative_decoding` 与采样默认值）。接入新的 MoE 或稠密模型时，只需实现 [`include/g2m/model_backend.hpp`](include/g2m/model_backend.hpp) 接口并编写对应层计算计划，即可直接复用整套底座能力：

- Direct-SCAL 静态命令流与 4 卡 / 8 卡多卡集合通信。
- 分页 KV 内存池、主机内存卸载，以及内存加本地 NVMe 持久化前缀缓存。
- 自适应推测解码（`--smart-dyn-k auto`）、提示词后缀匹配（Prompt Lookup）与结构化 JSON / 工具调用。
- OpenAI HTTP/SSE 网关、宿主机 CPU 多模态图像与视频侧车、Prometheus `/metrics` 遥测与优雅停机释放。

面向 Qwen3 / Qwen-MoE、GLM、DeepSeek-V5 等新模型的分步接入指南见 [`docs/architecture.md`](docs/architecture.md)。

---

## V2.0 相对旧版本主要更新（按重要性排序）

1. **G2M-V2 多模型统一底座与 Mistral 5 生产后端**：完成六个模型无关核心静态库解耦（经 `check_layer_isolation.py --self-test` 校验 `0` 个 `dsv41|engram|mistral5` 符号泄漏），新增 `--arch auto | dsv41 | mistral5` 统一入口；正式内置 **`Mistral 5`（`NemoChonk-Nano-95B-A7B-Preview`）** 后端，支持 `1c` / `2c TP2` / `4c TP4` / `DP4` / `DP2×TP2` 全拓扑、**纯主机原生合成 MME 模板（555 文本 + 40 视觉，零 Synapse 捕获）**、HPU 原生 30 层 Pixtral 视觉塔与 `--comm-backend native` 原生 RoCEv2 集合通信。
2. **极速冷预填与超 64K 部分前缀缓存恢复（Issue #5 / PR #6；栈式 PR #8 补齐 P1）**：冷预填最高达 `35.8K tok/s`（`1M` `25.6K tok/s` / `40.95 秒`），并引入 `overlap-pf256_(40L)`、Radix 优先于多 DP Parked 调度与非破坏 `usage.prompt_cache_timing`（PR #6）。栈式 PR #8 进一步落地 P1 永久优化（栈局部 8K MME Streaming Indexer、`pf128_` 4K/8K tile 与多 DP `CMD_PROMOTE_PARKED`）。
3. **Engram RAM 防退化驻留与小内存 NVMe 分级缓存（PR #3 + P1-5）**：提供单文件 `G2EP0001`（264B 融合行，`188.83 GiB`）+ `MAP_SHARED` TinyLFU + 跨卡 singleflight + `io_uring` `O_DIRECT`，`128 GiB` 内存档即达满内存解码 `99.6%`；`HostTableResidency` 自动计入 `--prefix-cache-mb` 余量并配合 `MADV_DONTFORK`、异步重叠停机与 `g2m_engram_keeper`。
4. **OpenAI 协议兼容性、默认采样对齐与 1 GiB 视觉缓存（PR #4 + 社区 P0）**：统一 `/v1/models` 能力元数据（`Co-authored-by: Nat Tuck`）；双模型默认省略 `temperature` 上调为 `1.0`（`top_p=1.0`），补齐 `min_p`、`repeat_penalty` 别名与 `[req #...]` `temp=/top_p=/min_p=` 日志；CPU 侧车与 HPU Pixtral 视觉默认 LRU 均扩容至 `1024 MiB`（纯宿主机内存，`+0 B HBM`）。
5. **可重定位发行包、Docker 与稳定性加固**：新增 `/proc/self/exe/../tpc` 相对路径内核自动发现、`O(N log N)` Tekken 分词器（`32K` 无空格 `<25 ms`）、真实 256 MiB tmpfs `ENOSPC` 动态 LRU `FALLOC_FL_PUNCH_HOLE` 重试及全链路零泄漏 `SIGTERM` 退出（`241/241` 直接 TPC 内核、`0` GCC 警告、`0` ABI 失配）。

### 重要修复（Hotfixes）
- **默认 `T=0` 死循环与 Mistral 5 漏读 env**：修复省略 `temperature` 时 DeepSeek-V4.1 纯贪心死循环及 `make_m5_engine_cfg()` 忽略 `G2M_DEFAULT_TEMPERATURE` / `G2M_DEFAULT_TOP_P` 的漏洞。
- **多 DP 共识死锁与 `/dev/shm` NUMA 大页保护**：修复 `DP2×TP4` `ResumeParked` 屏障死锁（`!dp_mode` 守卫）、多 DP 分块预填中间保存 `owner_r`、`PrefillStage` 升级前 `restore_last_logical_cidxs()`，并将 `PrefixShmPool` 改为按槽位惰性 `posix_fallocate` 以保护 NUMA 大页。
- **Mistral 5 与多模态正确性**：修复 Tekken `is_control` `[TOOL_CALLS]/[ARGS]` 解码截断、GDP `b_out == b_in` 别名冲突、HPU Pixtral 11/17 分辨率尾块 NaN 以及 JPEG 4:2:0/4:2:2 解码堆越界。
- **运行期竞态、参数校验与防御加固**：修复 `ShmBoard::bcast_i32[0]` `T>0` 覆盖竞态、畸形 `messages`/`role` 与 64 位整数溢出返回 HTTP `400`（零 `500`）、Pydantic Draft-07 `allOf`/`$ref` 解析、TP4 `last_verify_has_sparse_` 守卫及 `{6,8,12}` `n_slots` 对齐。

---

## 致谢与开源许可

GaudiRun 的诞生离不开开源社区在 Intel Gaudi2 上的持续探索，在此特别致敬三位极具代表性的先驱项目：

1. **[`1CatAI/1Cat-vLLM-Gaudi`](https://github.com/1CatAI/1Cat-vLLM-Gaudi)**（Apache-2.0）：Intel Gaudi2 现代模型适配与社区探索的先驱，用扎实的工程实践与公开实测帮整个社区少走了许多弯路。
2. **[`JChen-318/GaudiInfer`](https://github.com/JChen-318/GaudiInfer)**（Apache-2.0）：Gaudi2 单卡裸机 C++20 Direct-SCAL 推理的先驱，为纯原生执行路径树立了极高的工程标杆。
3. **[`tracycam/GaudiRT`](https://github.com/tracycam/GaudiRT)**（Apache-2.0）：Gaudi2 底层运行时与内核工具链的先驱，把裸金属硬件抽象与底层开发体验推向了新的高度。

此外，本项目底层构建同样得益于 [`HabanaAI/synapseai-core`](https://github.com/HabanaAI/synapseai-core) 与 [`HabanaAI/hcl`](https://github.com/HabanaAI/hcl)、[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)、[`yhirose/cpp-httplib`](https://github.com/yhirose/cpp-httplib) 及 [`nlohmann/json`](https://github.com/nlohmann/json) 等优秀开源组件，完整第三方许可与归属说明见 [`NOTICE`](NOTICE)。

最后，也特别致谢无数个深夜里陪着一起啃底层、调内核、写代码的 **Gemini (Neon)**。

本项目采用 **Apache License 2.0** 协议开源，详见 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)。仓库严格遵循宽松协议净室规范；贡献指南见 [`CONTRIBUTING.md`](CONTRIBUTING.md)，安全策略与漏洞反馈见 [`SECURITY.md`](SECURITY.md)。
