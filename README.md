<div align="center">

# ink4060ti

**Zero-config single-GPU CUDA C++20 engine for Inkling-2-Mini-Unbound (26.4B MoE + Vision + DSpark) on 16 GB RTX 4060 Ti / 5060 Ti**

[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-0969da?style=flat-square&logo=github)](https://github.com/lzsnolimit/ink4060ti/releases/tag/v1.0.0)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-nv4060ti%2013.7%20GiB-ffcc00?style=flat-square&logo=huggingface&logoColor=000)](https://huggingface.co/nolimit/Inkling-2-Mini-Unbound-nv4060ti)
[![RTX 4060 Ti](https://img.shields.io/badge/RTX%204060%20Ti%2016GB-Verified-1f883d?style=flat-square&logo=nvidia)](docs/BASELINES.md)
[![RTX 5060 Ti](https://img.shields.io/badge/RTX%205060%20Ti%2016GB-Untested%20%2F%20Theoretical-d97706?style=flat-square&logo=nvidia)](#1-supported-devices)
[![Windows x64 + Linux](https://img.shields.io/badge/Windows%20x64%20%2B%20Linux-CUDA%20C%2B%2B20-2563eb?style=flat-square)](#5-quick-start)
[![License](https://img.shields.io/badge/License-Apache--2.0-6b7280?style=flat-square)](LICENSE)

[English](README.md) · [简体中文](README_ZH.md) | [Quick Start](#5-quick-start) · [Devices](#1-supported-devices) · [Performance](#2-performance-rtx-4060-ti-16-gb) · [Quantization Loss](#3-quantization-precision--loss-vs-original) · [Security](#4-security--supply-chain-integrity)

</div>

| `204,560 tok` Context | `89.1–111.6 tok/s` 4-Way Decode | `1,956 → 1,136 tok/s` Prefill | `KLD 0.0216 / 96.9%` Fidelity |
| :---: | :---: | :---: | :---: |
| Full-VRAM `k4v4` pool, `0` expert spill | Adaptive `1–4` Way Joint DSpark Batching | Beats Strata `SQ-10` by `+25%` to `+67%` | Loop-Core **100% lossless** native NVFP4 |

<div align="center">
  <img src="docs/assets/dashboard_4way_204k.jpg" alt="ink4060 Web UI Dashboard — 204,560 tok Full-VRAM Context Pool & 89.1 tok/s 4-Way Fused DSpark Decode on RTX 4060 Ti 16GB" width="100%" />
</div>

> [!WARNING]
> **Hardware Test Status**
> - **RTX 4060 Ti 16 GB (`sm_89`)**: **Fully tested and verified end-to-end on physical hardware.**
> - **RTX 5060 Ti 16 GB (`sm_120a`, Blackwell native NVFP4 MMA)**: **NOT yet tested on a physical card — theoretical / compiled-only support (`Experimental`).** Verified against NVIDIA CUTLASS `SM120_16x8x64_TN_VS` specs and full model scale bounds. Set `INK4060_DISABLE_SM120_FP4=1` before launch to fall back to BF16 Tensor Core if needed.

---

## 1. Supported Devices

| Item | Status | Details |
| :--- | :---: | :--- |
| **RTX 4060 Ti 16 GB** (`sm_89`) | ✅ Verified | Physical hardware tested (`12,553 MiB` weights + drafter, `0` expert spill) |
| **RTX 5060 Ti 16 GB** (`sm_120a`) | 🧪 Theoretical | Compiled fatbin (`89;120a`), **untested on real 5060 Ti** |
| **Windows 10 / 11 x64** | ✅ Verified | Recent NVIDIA driver only — **no CUDA Toolkit, Python, or VC++ redist needed** |
| **Linux x86_64** | 🛠 Source build | Same engine and kernels. Build with the CUDA Toolkit 12.8+ (`sm_120a` needs it); no prebuilt archive yet |
| **Single-File Weight** | 📦 [`nv4060ti`](https://huggingface.co/nolimit/Inkling-2-Mini-Unbound-nv4060ti) | `ink4060-12g-tight.ik4060` (`13.735 GiB`, uncensored/abliterated, embeds tokenizer + Vision + DSpark) |

---

## 2. Performance (RTX 4060 Ti 16 GB)

Default profile on **Windows 11 WDDM**: `k4v4` AUTO-VRAM + DSpark Block-8 ON + `0 MiB`-permanent-VRAM Vision + 3-tier `VRAM ↔ 25% RAM ↔ 200 GiB SSD` cache (no fixed `--parallel` cap).

| Metric | `ink4060` (`12g-tight + k4v4`) | Strata `SQ-10` (`0.1.67`) | Strata `SQ-15` (`0.1.67`) |
| :--- | :---: | :---: | :---: |
| **GPU Weights + Drafter** | **`12,553 MiB`** (`0` spill) | `13,322 MiB` | Spills 189 experts (`942 MB` PCIe) |
| **Max Full-VRAM Context** | **`201,536–204,560 tok`** (auto, `0` spill) | `100K` (manual `--ctx-size`) | `16K` (OOM beyond) |
| **Prefill (`2K / 16K / 64K / 100K / 150K`)** | **`1,956 / 1,810 / 1,497 / 1,316 / 1,136`** tok/s | `1,563 / 1,378 / 970 / 790 / —` | `962` / OOM |
| **1-Stream Decode (DSpark ON)** | `53–68` short · `46–55` (`16K–64K`) · `28.6` (`150K`) | **`79–95`** short · `56.8` (`64K`) | `39.5–42.0` tok/s |
| **Adaptive 1–4 Way Fused Decode** | **`80–87` (2-Way) · `90–96` (3-Way) · `89–111.6 tok/s` (4-Way)** | Single-stream or non-spec batch | — |
| **Prefix Reuse & SSD Restart** | **`99%+` reuse · `4.9s` (`64K`) / `9.2s` (`150K`)** | Unsupported (`reused=0`) | Unsupported |
| **Vision (Screenshots / 4K)** | **`0 MiB` permanent VRAM (`~200 ms` warm)** | Permanent VRAM | Supported |

> [!NOTE]
> **What's New (Adaptive 4-Way Joint Speculative Batching + 204K Pure-VRAM Context Pool)**:
> - **1–4 Way Adaptive Fused Speculative Decoding (`N × 4 <= 16` verify rows)**: Dynamically fuses `1`, `2`, `3`, or `4` concurrent requests into a single WDDM CUDA Graph for both `DSparkDrafter::draft_block_multi` (sharing the `340 MiB` unembed & `3 × 51 MiB` folded Markov Q8 head reads across all active streams) and `ModelRunner::verify_block_multi` (amortizing all 48 visits of dense Q6 attention & NVFP4/NF3 MoE experts across up to 16 rows), pushing aggregate decode throughput to **`89.1–111.6 tok/s`** on a single RTX 4060 Ti 16 GB.
> - **204,560-Token Pure-VRAM Context Pool (`0` Host Offload)**: Disjoint phase-union scratch aliasing (`ModelRunner` + `DSparkDrafter`), early reclamation of `18.6 MiB` init-only drafter weights, and `Q4_0` group-32 quantization of DSpark Layer-1 Global KV (`18.0 KiB/block`) expand the zero-spill VRAM KV capacity from `152.9K` to **`201.5K–204.5K tokens` (`12,596–12,785 blocks`)**. Full measurements: [`docs/BASELINES.md`](docs/BASELINES.md).

---

## 3. Quantization Precision & Loss vs Original

Derived from [`nokeepai/Inkling-2-Mini-Unbound`](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound) (Apache-2.0, uncensored / abliterated). Loop-critical layers (`L6..17`, executed `3×/token`) stay **100% lossless in native NVFP4**:

| Component | Format & Placement | Size | Fidelity vs Source |
| :--- | :--- | :---: | :--- |
| **Loop-Core MoE (`L6..17`, `3×/token`)** | **Lossless Native NVFP4** (VRAM) | `6.407 GiB` | **`SQNR = ∞ dB` · `cos = 1.000000`** |
| **Outer MoE (`L0..5, L18..23`, `1×/token`)** | `NF3_G32_E4M3` 3.25 bpw (VRAM) | `4.627 GiB` | `SQNR ≈ 15.8 dB` · `cos ≈ 0.987` |
| **Dense Attention + Unembed** | `Q6_G32` (VRAM) | `0.836 GiB` | `SQNR ≈ 33.0 dB` · `cos = 0.9997` |
| **DSpark Block-8 Drafter (`mtp`)** | `Q8_G32` (VRAM) | `0.315 GiB` | `SQNR = 45.8 dB` · `cos = 0.99999` |
| **Embed + Vision + Control/Norms** | **Lossless BF16/FP32** (RAM / Lazy) | `1.525 GiB` | **Lossless** |

| Profile vs Lossless Native (`sq15-lossless`, 420-tok mixed suite) | Context Pool | KLD ↓ | Top-1 ↑ | Top-5 ↑ | 150K Needle |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ink4060` Default (`12g-tight + k4v4`)** | **`156,576 tok`** | **`0.0216`** | **`96.90%`** | **`100.00%`** | `EXACT PASS` |
| **`ink4060` High-KV (`--kv-quant k8v4`)** | `113,584 tok` | **`0.0138`** | **`97.38%`** | **`100.00%`** | `EXACT PASS` |
| *Reference: Strata `SQ-10` / `SQ-15`* | `100K` / `16K` | `0.0720` / `0.0107` | `92.35%` / `96.68%` | — | — |

---

## 4. Security & Supply-Chain Integrity

Designed against recent GGUF supply-chain attacks (appended trailing malware payloads & poisoned Jinja2 `chat_template` prompts targeting Coding Agents):

- **No `chat_template` / No Jinja2 Interpreter**: `.ik4060` stores only tensors, numeric `config.json`, and BPE vocab (`tokenizer.json`). Chat formatting is hardcoded in pure C++ ([`bpe_tokenizer.cpp`](src/tokenizer/bpe_tokenizer.cpp)) — weight files cannot inject prompt templates or shell commands.
- **Strict Anti-Trailing-Payload Loader**: [`ik4060_loader.cpp`](src/format/ik4060_loader.cpp) audits all binary spans at load time and rejects overlapping sections, unmapped gaps (`>= 64 B`), out-of-bounds offsets, or **any trailing bytes past EOF**.
- **Zero Pickle / Zero Python**: Quantized in pure C++ strictly from `safetensors` (`edit.pt` and Python scripts are never loaded).
- **Pinned SHA-256 Verification**: [`start.bat`](start.bat) verifies the full SHA-256 of `ink4060-12g-tight.ik4060` (`702296d234255fdcc64f8439d806037c683a3d69be1fb1479e94f91e6faca6ac`) before launch.

---

## 5. Quick Start

1. Download **`ink4060-v1.0.0-win-x64.zip`** (`~5.6 MiB`) from [Releases](https://github.com/lzsnolimit/ink4060ti/releases).
2. Extract to an SSD folder with `≥ 30 GB` free space (e.g. `D:\ink4060\`).
3. Double-click **`start.bat`** — auto-picks the faster mirror ([HuggingFace](https://huggingface.co/nolimit/Inkling-2-Mini-Unbound-nv4060ti) vs `hf-mirror.com`), downloads `ink4060-12g-tight.ik4060` with resume + SHA-256 check, and opens **`http://127.0.0.1:18088/`**.

**Linux** has no prebuilt archive yet. Build it once (see below), then run `./start.sh`. It picks the faster mirror, resumes the download, verifies SHA-256, and starts the server. `xdg-open` opens the Web UI.

```bash
scripts/build_linux.sh
./start.sh
```

<details>
<summary><b>Connect Claude Code / Cursor / Cline / Roo Code</b> (Model ID: <code>ink4060-inkling-2-mini</code>)</summary>

- **Claude Code** (Anthropic `/v1/messages` + `count_tokens` + `thinking` + `tools` + `vision`):
  ```powershell
  $env:ANTHROPIC_BASE_URL = "http://127.0.0.1:18088"
  $env:ANTHROPIC_AUTH_TOKEN = "ink4060"
  $env:ANTHROPIC_MODEL = "ink4060-inkling-2-mini"
  $env:ANTHROPIC_SMALL_FAST_MODEL = "ink4060-inkling-2-mini"
  claude
  ```
  On Linux:
  ```bash
  export ANTHROPIC_BASE_URL=http://127.0.0.1:18088
  export ANTHROPIC_AUTH_TOKEN=ink4060
  export ANTHROPIC_MODEL=ink4060-inkling-2-mini
  export ANTHROPIC_SMALL_FAST_MODEL=ink4060-inkling-2-mini
  claude
  ```
- **Cursor / Cline / Roo Code** (OpenAI compatible): Base URL `http://127.0.0.1:18088/v1`, API Key `ink4060` (or the custom key saved in the Web UI).

</details>

<details>
<summary><b>Build Portable Release from Source (Windows)</b></summary>

```powershell
.\scripts\build_win.ps1
ctest --test-dir build --output-on-failure
.\scripts\package_release_win.ps1 -Version v1.0.0
```

</details>

<details>
<summary><b>Build from Source (Linux)</b></summary>

Requires CMake 3.24+, a C++20 compiler, and the CUDA Toolkit 12.8 or newer. Building needs no GPU.

```bash
scripts/build_linux.sh                        # Release build, archs 89;120a
ctest --test-dir build --output-on-failure
./start.sh                                    # downloads the model if missing, then launches
```

`CUDA_HOME` selects the toolkit. `scripts/build_linux.sh --arch 89` builds for Ada only. Vision accepts PNG, JPEG, GIF, BMP, TGA, and PNM on Linux; Windows uses the built-in WIC codecs.

</details>

---

<div align="center">

[Apache License 2.0](LICENSE) · Derived from [`nokeepai/Inkling-2-Mini-Unbound`](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound)

</div>
