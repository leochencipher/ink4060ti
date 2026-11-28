[English](README.md) | [简体中文](README_ZH.md)

# ink4060

专为 **Windows + 16 GB 甜品卡（RTX 4060 Ti / RTX 5060 Ti）** 打造的零配置、开箱即用本地 C++20/CUDA 推理引擎，运行 **[Inkling-2-Mini-Unbound](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound)**（26.4B MoE + 原生视觉 + DSpark Block-8 投机解码，去审查版），直连 **Claude Code / Cursor / Cline / Roo Code**。

> [!IMPORTANT]
> **硬件测试状态声明**
> - **RTX 4060 Ti 16 GB（Ada `sm_89`）**：**已在实体物理显卡上完成全量端到端实测。**
> - **RTX 5060 Ti 16 GB（Blackwell `sm_120a` 原生 NVFP4 MMA）**：**尚未在实体 5060 Ti 显卡上测试，目前仅提供理论/编译级支持（`Experimental`）。** 已编入便携包并通过 NVIDIA CUTLASS `SM120_16x8x64_TN_VS` 规范与全量缩放因子校验；如遇异常可设置 `set INK4060_DISABLE_SM120_FP4=1` 回退至 BF16 Tensor Core 路径。

---

## 1. 支持设备

- **系统**：Windows 10 / 11（64 位），仅需新版 NVIDIA 显卡驱动（便携包无需安装 CUDA Toolkit、Python 或 VC++ 运行库）。
- **显卡**：仅专注支持 **RTX 4060 Ti 16 GB（`sm_89`）** 与 **RTX 5060 Ti 16 GB（`sm_120a`，实验性未实测）**。
- **模型**：单文件自包含 [`ink4060-12g-tight.ik4060`](https://huggingface.co/nolimit/Inkling-2-Mini-Unbound-nv4060ti)（`13.735 GiB`，内置 `config.json`、`tokenizer.json`、BF16 视觉塔与 DSpark 草稿模型）。

---

## 2. 性能表现（RTX 4060 Ti 16 GB，Windows WDDM 实测）

默认黄金配置（`k4v4` 自动吃满显存 + DSpark 草稿常开 + 0 常驻显存视觉 + `显存 ↔ 25% 系统内存 ↔ 200 GiB SSD` 三级缓存，无固定 `--parallel` 并发上限）：

| 指标 | `ink4060`（默认 `12g-tight + k4v4`） | Strata `SQ-10` (`0.1.67`) | Strata `SQ-15` (`0.1.67`) |
|---|---:|---:|---:|
| **GPU 权重 + 草稿显存** | **`12,553 MiB`**（0 专家溢出） | `13,322 MiB` | 溢出 189 专家（`942 MB` PCIe） |
| **16 GB 卡最大全显存上下文** | **`156,576 tok`**（自动探测，0 溢出） | `100K`（需手动设置） | `16K`（更大爆显存） |
| **Prefill（`2K / 16K / 64K / 100K / 150K`）** | **`1,956 / 1,810 / 1,497 / 1,316 / 1,136 tok/s`** | `1,563 / 1,378 / 970 / 790 / —` tok/s | `962 tok/s` / OOM |
| **Decode（DSpark ON）** | 短代码 `53–62` · 热多轮 16K–64K `46–55` · 150K `28.6 tok/s` | **短代码 `79–95`** · 64K `56.8` | `39.5–42.0 tok/s` |
| **跨请求复用 & SSD 重启恢复** | **99%+ 复用 · 64K `4.9s` / 150K `9.2s` 热载** | 不支持（`reused=0`） | 不支持 |
| **视觉多模态（截图 / 4K 图）** | **0 MiB 常驻显存（热编 `~200 ms`）** | 支持（常驻占显存） | 支持 |

*客观取舍*：Prefill 全面反超 Strata `SQ-10`（`+25%` 至 `+67%`），显存更省、智商更高、支持 156K 全显存与 200 GB SSD 跨重启缓存；但短文本纯 Decode 吐字速度仍低于 Strata `SQ-10`（`53–62` vs `79–95 tok/s`）。完整测试记录见 [`docs/BASELINES.md`](docs/BASELINES.md)。

---

## 3. 量化精度与相对于原版的损失

基于 Apache-2.0 开源去审查模型 [`nokeepai/Inkling-2-Mini-Unbound`](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound) 采用非对称量化（死保循环核心层无损）：

| 模块 | 量化格式与落位 | 体积 | 相对原版保真度 |
|---|---|---:|---|
| **Loop-Core 循环核心专家（`L6..17`，每 token 算 3 次）** | **100% 无损原生 NVFP4**（显存） | `6.407 GiB` | **`SQNR = ∞ dB` / `cos = 1.000000`** |
| **外层专家（`L0..5, L18..23`，每 token 算 1 次）** | `NF3_G32_E4M3` 3.25 bpw（显存） | `4.627 GiB` | `SQNR ≈ 15.8 dB` / `cos ≈ 0.987` |
| **密集注意力 + 输出头（Unembed）** | `Q6_G32`（显存） | `0.836 GiB` | `SQNR ≈ 33.0 dB` / `cos = 0.9997` |
| **DSpark Block-8 草稿模型（`mtp`）** | `Q8_G32`（显存） | `0.315 GiB` | `SQNR = 45.8 dB` / `cos = 0.99999` |
| **词表（`0.86 GiB`）+ 视觉塔（`0.59 GiB`）+ 控制/Norm** | **100% 无损 BF16/FP32**（内存 / 按需） | `1.525 GiB` | **无损** |

**整模型端到端质量损失（420-token 代码/数学/英文混合集，对比全无损 `sq15-lossless`）**：
- **默认 `12g-tight + k4v4`（156K 池）**：**`KLD = 0.0216`**、**`Top-1 一致率 = 96.90%`**、**`Top-5 = 100.00%`**（150K 大海捞针精确召回 `EXACT PASS`）。
- **可选 `--kv-quant k8v4`（113K 池）**：**`KLD = 0.0138`**、**`Top-1 一致率 = 97.38%`**、**`Top-5 = 100.00%`**。
- *（对比参考：Strata `SQ-10` 官方 KLD `0.0720` / Top-1 `92.35%`；Strata `SQ-15` KLD `0.0107` / Top-1 `96.68%`。）*

---

## 4. 3 步快速上手

1. 从 [Releases](https://github.com/lzsnolimit/ink4060ti/releases) 下载 `ink4060-v1.0.0-win-x64.zip`（`~5.7 MiB`）。
2. 解压到剩余空间 ≥ 30 GB 的 SSD 目录（例如 `D:\ink4060\`）。
3. 双击 **`start.bat`**：自动测速选择 [HuggingFace](https://huggingface.co/nolimit/Inkling-2-Mini-Unbound-nv4060ti) 或 `hf-mirror.com` 下载单文件模型（支持断点续传与 SHA-256 校验），启动后自动打开管理网页 `http://127.0.0.1:18088/`。

### 接入 AI 编程工具（模型 ID：`ink4060-inkling-2-mini`）
- **Claude Code（原生 Anthropic `/v1/messages` + `count_tokens` + `thinking` + `tools` + 截图识图）**：
  ```powershell
  $env:ANTHROPIC_BASE_URL = "http://127.0.0.1:18088"
  $env:ANTHROPIC_AUTH_TOKEN = "ink4060"
  $env:ANTHROPIC_MODEL = "ink4060-inkling-2-mini"
  $env:ANTHROPIC_SMALL_FAST_MODEL = "ink4060-inkling-2-mini"
  claude
  ```
- **Cursor / Cline / Roo Code（OpenAI 兼容）**：Base URL 填 `http://127.0.0.1:18088/v1`，API Key 填 `ink4060`（或在管理页中自设的 Key）。

---

## 5. 从源码编译与开源协议

```powershell
.\scripts\build_win.ps1
ctest --test-dir build --output-on-failure
.\scripts\package_release_win.ps1 -Version v1.0.0
```

- **开源协议**：[Apache License 2.0](LICENSE) · 衍生自 [`nokeepai/Inkling-2-Mini-Unbound`](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound)。
