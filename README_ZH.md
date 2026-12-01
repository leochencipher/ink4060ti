<div align="center">

# ink4060ti

**专为 16 GB 甜品卡（RTX 4060 Ti / 5060 Ti）打造的零配置本地 CUDA C++20 推理引擎（26.4B MoE + 视觉 + DSpark），支持 Windows 与 Linux**

[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-0969da?style=flat-square&logo=github)](https://github.com/lzsnolimit/ink4060ti/releases/tag/v1.0.0)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-nv4060ti%2013.7%20GiB-ffcc00?style=flat-square&logo=huggingface&logoColor=000)](https://huggingface.co/nolimit/Inkling-2-Mini-Unbound-nv4060ti)
[![RTX 4060 Ti](https://img.shields.io/badge/RTX%204060%20Ti%2016GB-已实测通过-1f883d?style=flat-square&logo=nvidia)](docs/BASELINES.md)
[![RTX 5060 Ti](https://img.shields.io/badge/RTX%205060%20Ti%2016GB-仅理论支持%20未实测-d97706?style=flat-square&logo=nvidia)](#1-支持设备)
[![Windows x64 + Linux](https://img.shields.io/badge/Windows%20x64%20%2B%20Linux-CUDA%20C%2B%2B20-2563eb?style=flat-square)](#5-快速上手)
[![License](https://img.shields.io/badge/License-Apache--2.0-6b7280?style=flat-square)](LICENSE)

[English](README.md) · [简体中文](README_ZH.md) | [快速上手](#5-快速上手) · [支持设备](#1-支持设备) · [性能实测](#2-性能表现rtx-4060-ti-16-gb) · [量化损失](#3-量化精度与原版损失对比) · [安全防投毒](#4-安全与供应链防投毒)

</div>

| `204,560 tok` 纯显存上下文 | `89.1–111.6 tok/s` 4 路并发 Decode | `1,956 → 1,136 tok/s` Prefill | `KLD 0.0216 / 96.9%` 保真度 |
| :---: | :---: | :---: | :---: |
| 默认 `k4v4` 全显存、`0` 专家溢出 | `1~4` 路自适应联合投机批处理 | Prefill 超 Strata `SQ-10` `+25%`~`+67%` | 循环核心层 **100% 无损原生 NVFP4** |

<div align="center">
  <img src="docs/assets/dashboard_4way_204k.jpg" alt="ink4060 Web UI 管理页 — 204,560 tok 纯显存上下文池 & 89.1 tok/s 4 路联合投机解码实测" width="100%" />
</div>

> [!WARNING]
> **硬件测试状态声明**
> - **RTX 4060 Ti 16 GB（`sm_89`）**：**已在实体物理显卡上完成全量端到端实测。**
> - **RTX 5060 Ti 16 GB（`sm_120a` 原生 NVFP4 MMA）**：**尚未在实体 5060 Ti 上测试，目前仅为理论/编译级支持（`Experimental`）。** 已编入双架构 fatbin 并通过 NVIDIA CUTLASS `SM120_16x8x64_TN_VS` 规范与全量缩放因子校验；如遇兼容异常可设置 `set INK4060_DISABLE_SM120_FP4=1` 回退 BF16 Tensor Core 路径。

---

## 1. 支持设备

| 项目 | 状态 | 说明 |
| :--- | :---: | :--- |
| **RTX 4060 Ti 16 GB**（`sm_89`） | ✅ 已实测 | 物理显卡全量跑通（权重+草稿占 `12,553 MiB`，`0` 专家溢出） |
| **RTX 5060 Ti 16 GB**（`sm_120a`） | 🧪 仅理论支持 | 已编入可执行文件，**尚未在实体 5060 Ti 显卡测试** |
| **Windows 10 / 11（64 位）** | ✅ 已实测 | 仅需新版 NVIDIA 驱动 — **无需安装 CUDA Toolkit、Python 或 VC++ 运行库** |
| **Linux x86_64** | 🛠 源码编译 | 引擎与 CUDA 内核一致。需 CUDA Toolkit 12.8 及以上（`sm_120a` 要求）；暂无预编译包 |
| **单文件自包含模型** | 📦 [`nv4060ti`](https://huggingface.co/nolimit/Inkling-2-Mini-Unbound-nv4060ti) | `ink4060-12g-tight.ik4060`（`13.735 GiB`，去审查版，内置分词器 + 视觉塔 + DSpark） |

---

## 2. 性能表现（RTX 4060 Ti 16 GB）

默认黄金配置（Windows 11 WDDM）：`k4v4` 自动吃满显存 + DSpark Block-8 常开 + `0 MiB` 常驻显存视觉 + `显存 ↔ 25% 内存 ↔ 200 GiB SSD` 三级缓存（无固定 `--parallel` 上限）。

| 指标 | `ink4060`（默认 `12g-tight + k4v4`） | Strata `SQ-10` (`0.1.67`) | Strata `SQ-15` (`0.1.67`) |
| :--- | :---: | :---: | :---: |
| **GPU 权重 + 草稿显存** | **`12,553 MiB`**（`0` 溢出） | `13,322 MiB` | 溢出 189 专家（`942 MB` PCIe） |
| **16 GB 卡最大全显存上下文** | **`201,536–204,560 tok`**（自动、`0` 溢出） | `100K`（需手动设置） | `16K`（更大爆显存） |
| **Prefill（`2K / 16K / 64K / 100K / 150K`）** | **`1,956 / 1,810 / 1,497 / 1,316 / 1,136`** tok/s | `1,563 / 1,378 / 970 / 790 / —` | `962` / OOM |
| **单流 Decode（DSpark ON）** | `53–68` 短代码 · `46–55`（`16K–64K`） · `28.6`（`150K`） | **`79–95`** 短代码 · `56.8`（`64K`） | `39.5–42.0` tok/s |
| **1~4 路自适应联合投机 Decode** | **`80–87`（2-Way）· `90–96`（3-Way）· `89–111.6 tok/s`（4-Way）** | 单流或无投机批处理 | — |
| **前缀复用 & SSD 重启恢复** | **`99%+` 复用 · `4.9s`（`64K`）/ `9.2s`（`150K`）** | 不支持（`reused=0`） | 不支持 |
| **视觉多模态（截图 / 4K 图）** | **`0 MiB` 常驻显存（热编 `~200 ms`）** | 常驻占显存 | 支持 |

> [!NOTE]
> **最新核心升级（1~4 路自适应联合投机批处理 + 20.4 万纯显存上下文池）**：
> - **1~4 路自适应联合投机解码（`N × 4 <= 16` 验证行）**：调度器在 `1`、`2`、`3`、`4` 路并发请求之间零配置无缝切换；草稿阶段（`draft_block_multi`）多流共享 `340 MiB` 输出头与 `3 × 51 MiB` 折叠 Markov Q8 头显存带宽，验证阶段（`verify_block_multi`）将最多 `4 × 4 = 16` 行打包进单个 WDDM CUDA Graph 一次走完 48 个 visit 的 Q6 密集层与 NVFP4/NF3 MoE 专家，在单张 RTX 4060 Ti 16GB 上将总解码吞吐推高至 **`89.1 ~ 111.6 tok/s`**（并在 Dashboard 实时持久化显示总吞吐与单流速度）。
> - **204,560 Tokens 纯显存动态上下文池（`0` 主机溢出 / `0` Offload）**：通过 `ModelRunner` 与 `DSparkDrafter` 跨阶段生命周期工作区联合体复用（Disjoint Phase Union）、提前释放 `18.6 MiB` 草稿初始化临时权重，以及将草稿器第 1 层全局 KV Cache 升级为 `Q4_0`（`18.0 KiB/block`，总块成本从 `178 KiB` 降至 `162 KiB/block`），将纯显存上下文上限从 `152.9K` 提升至 **`201.5K ~ 204.5K tokens`（`12,596 ~ 12,785 blocks`）**。完整测试见 [`docs/BASELINES.md`](docs/BASELINES.md)。

---

## 3. 量化精度与原版损失对比

衍生自 Apache-2.0 开源去审查模型 [`nokeepai/Inkling-2-Mini-Unbound`](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound)。对每次推理执行 `3` 遍的循环核心层（`L6..17`）保持 **100% 无损原生 NVFP4**：

| 模块 | 量化格式与落位 | 体积 | 相对原版保真度 |
| :--- | :--- | :---: | :--- |
| **Loop-Core 循环核心（`L6..17`，`3×/token`）** | **100% 无损原生 NVFP4**（显存） | `6.407 GiB` | **`SQNR = ∞ dB` · `cos = 1.000000`** |
| **外层专家（`L0..5, L18..23`，`1×/token`）** | `NF3_G32_E4M3` 3.25 bpw（显存） | `4.627 GiB` | `SQNR ≈ 15.8 dB` · `cos ≈ 0.987` |
| **密集注意力 + 输出头（Unembed）** | `Q6_G32`（显存） | `0.836 GiB` | `SQNR ≈ 33.0 dB` · `cos = 0.9997` |
| **DSpark Block-8 草稿模型（`mtp`）** | `Q8_G32`（显存） | `0.315 GiB` | `SQNR = 45.8 dB` · `cos = 0.99999` |
| **词表 + 视觉塔 + 控制/Norm** | **100% 无损 BF16/FP32**（内存/按需） | `1.525 GiB` | **无损** |

| 整模型对比全无损原版（`sq15-lossless`，420-tok 代码/数学/英文） | 上下文池 | KLD ↓ | Top-1 一致率 ↑ | Top-5 ↑ | 150K 大海捞针 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ink4060` 默认（`12g-tight + k4v4`）** | **`156,576 tok`** | **`0.0216`** | **`96.90%`** | **`100.00%`** | `EXACT PASS` |
| **`ink4060` 高精度 KV（`--kv-quant k8v4`）** | `113,584 tok` | **`0.0138`** | **`97.38%`** | **`100.00%`** | `EXACT PASS` |
| *对比参考：Strata `SQ-10` / `SQ-15`* | `100K` / `16K` | `0.0720` / `0.0107` | `92.35%` / `96.68%` | — | — |

---

## 4. 安全与供应链防投毒

针对近期流行的 GGUF 供应链木马（文件末尾塞入远控木马 + 篡改 `chat_template` 诱导 Coding Agent 执行恶意命令）做了架构级与代码级防御：

- **无 `chat_template` / 无 Jinja2 解释器**：`.ik4060` 仅内嵌数值权重、`config.json` 与 BPE 词表（`tokenizer.json`），对话模板硬编码在纯 C++（[`bpe_tokenizer.cpp`](src/tokenizer/bpe_tokenizer.cpp)）中，权重文件无法注入任何指令或命令。
- **严格防尾随夹带与越界校验**：[`ik4060_loader.cpp`](src/format/ik4060_loader.cpp) 在加载阶段强制校验所有段无重叠、无未映射空洞（`>= 64 B`），并**直接拒绝任何 EOF 尾随多余字节**，彻底堵死“文件末尾偷藏木马”的攻击面。
- **零 Pickle / 零 Python**：纯 C++ 直接从原版 `safetensors` 转换量化，从不加载 `edit.pt` 或任何外部 Python 脚本。
- **完整 SHA-256 强校验**：[`start.bat`](start.bat) 下载后会自动校验 `ink4060-12g-tight.ik4060` 的完整 SHA-256（`702296d234255fdcc64f8439d806037c683a3d69be1fb1479e94f91e6faca6ac`），不一致直接拒绝启动。

---

## 5. 快速上手

1. 从 [Releases](https://github.com/lzsnolimit/ink4060ti/releases) 下载 **`ink4060-v1.0.0-win-x64.zip`**（`~5.6 MiB`）。
2. 解压到剩余空间 `≥ 30 GB` 的 SSD 目录（如 `D:\ink4060\`）。
3. 双击 **`start.bat`**：自动测速选最快镜像（[HuggingFace](https://huggingface.co/nolimit/Inkling-2-Mini-Unbound-nv4060ti) / `hf-mirror.com`）断点续传并校验 SHA-256，启动后自动打开管理页 **`http://127.0.0.1:18088/`**。

**Linux** 暂无预编译包。先按下方源码编译一次，再运行 `./start.sh`：自动测速选镜像、断点续传、校验 SHA-256 并启动服务，由 `xdg-open` 打开管理页。

```bash
scripts/build_linux.sh
./start.sh
```

<details>
<summary><b>接入 Claude Code / Cursor / Cline / Roo Code</b>（模型 ID：<code>ink4060-inkling-2-mini</code>）</summary>

- **Claude Code**（原生 Anthropic `/v1/messages` + `count_tokens` + `thinking` + `tools` + 截图识图）：
  ```powershell
  $env:ANTHROPIC_BASE_URL = "http://127.0.0.1:18088"
  $env:ANTHROPIC_AUTH_TOKEN = "ink4060"
  $env:ANTHROPIC_MODEL = "ink4060-inkling-2-mini"
  $env:ANTHROPIC_SMALL_FAST_MODEL = "ink4060-inkling-2-mini"
  claude
  ```
  Linux 下：
  ```bash
  export ANTHROPIC_BASE_URL=http://127.0.0.1:18088
  export ANTHROPIC_AUTH_TOKEN=ink4060
  export ANTHROPIC_MODEL=ink4060-inkling-2-mini
  export ANTHROPIC_SMALL_FAST_MODEL=ink4060-inkling-2-mini
  claude
  ```
- **Cursor / Cline / Roo Code**（OpenAI 兼容）：Base URL 填 `http://127.0.0.1:18088/v1`，API Key 填 `ink4060`（或在管理页中修改后的 Key）。

</details>

<details>
<summary><b>从源码编译便携包（Windows）</b></summary>

```powershell
.\scripts\build_win.ps1
ctest --test-dir build --output-on-failure
.\scripts\package_release_win.ps1 -Version v1.0.0
```

</details>

<details>
<summary><b>从源码编译（Linux）</b></summary>

需要 CMake 3.24+、C++20 编译器、CUDA Toolkit 12.8 及以上。编译过程不需要显卡。

```bash
scripts/build_linux.sh                        # Release 构建，默认架构 89;120a
ctest --test-dir build --output-on-failure
./start.sh                                    # 缺模型时先下载，再启动
```

`CUDA_HOME` 用于指定 Toolkit 路径；`scripts/build_linux.sh --arch 89` 只编译 Ada。Linux 下视觉识别支持 PNG、JPEG、GIF、BMP、TGA、PNM，Windows 走系统 WIC 解码。

</details>

---

<div align="center">

[Apache License 2.0](LICENSE) · 衍生自 [`nokeepai/Inkling-2-Mini-Unbound`](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound)

</div>
