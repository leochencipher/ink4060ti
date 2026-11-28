[English](README.md) | [简体中文](README_ZH.md)

# ink4060

Zero-config, single-GPU C++20/CUDA inference engine for **[Inkling-2-Mini-Unbound](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound)** (26.4B MoE + native vision + DSpark Block-8 speculative decoding), built specifically for **Windows + 16 GB RTX 4060 Ti / RTX 5060 Ti** and ready for **Claude Code, Cursor, Cline, and Roo Code**.

> [!IMPORTANT]
> **Hardware Support & Test Status**
> - **RTX 4060 Ti 16 GB (`sm_89`)**: **Fully tested and verified on real physical hardware.**
> - **RTX 5060 Ti 16 GB (`sm_120a`, Blackwell native NVFP4 MMA)**: **Theoretical / compiled-only support (`Experimental`) — NOT yet tested on a physical RTX 5060 Ti GPU.** Compiled into the portable binary and verified against NVIDIA CUTLASS `SM120_16x8x64_TN_VS` specs and model scale bounds. Set `INK4060_DISABLE_SM120_FP4=1` before launch to fall back to the BF16 Tensor Core path if needed.

---

## 1. Supported Devices

- **OS**: Windows 10 / 11 (x64) with a recent NVIDIA driver (zero CUDA Toolkit, zero Python, zero VC++ redistributable needed for the portable Release ZIP).
- **GPUs**: **NVIDIA GeForce RTX 4060 Ti 16 GB (`sm_89`)** and **RTX 5060 Ti 16 GB (`sm_120a`, experimental)** only.
- **Model**: Self-contained single file [`ink4060-12g-tight.ik4060`](https://huggingface.co/nolimit/Inkling-2-Mini-Unbound-nv4060ti) (`13.735 GiB`, uncensored/abliterated, includes embedded `config.json`, `tokenizer.json`, BF16 Vision tower, and DSpark drafter).

---

## 2. Performance (Measured on RTX 4060 Ti 16 GB, Windows WDDM)

Default golden profile (`k4v4` AUTO-VRAM + DSpark Block-8 ON + 0-MiB-permanent-VRAM Vision + 3-tier `VRAM ↔ 25% RAM ↔ 200 GiB SSD` cache, no fixed `--parallel` cap):

| Metric | `ink4060` (Default `12g-tight + k4v4`) | Strata `SQ-10` (`0.1.67`) | Strata `SQ-15` (`0.1.67`) |
|---|---:|---:|---:|
| **GPU Weights + Drafter** | **`12,553 MiB`** (0 expert spill) | `13,322 MiB` | Spills 189 experts (`942 MB` PCIe) |
| **Max Context (16 GB VRAM)** | **`156,576 tok`** (auto, 0 spill) | `100K` (manual `--ctx-size`) | `16K` (OOM / spill beyond) |
| **Prefill (`2K / 16K / 64K / 100K / 150K`)** | **`1,956 / 1,810 / 1,497 / 1,316 / 1,136 tok/s`** | `1,563 / 1,378 / 970 / 790 / —` tok/s | `962 tok/s` / OOM |
| **Decode (DSpark ON)** | `53–62 tok/s` short · `46–55 tok/s` warm 16K–64K · `28.6 tok/s` @150K | **`79–95 tok/s`** short · `56.8` @64K | `39.5–42.0 tok/s` |
| **Cross-Request Reuse & SSD Restart** | **99%+ reuse · 64K `4.9s` / 150K `9.2s` reload** | Unsupported (`reused=0`) | Unsupported |
| **Vision (Screenshots / 4K JPEG)** | **0 MiB permanent VRAM (`~200 ms` warm)** | Supported (permanent VRAM) | Supported |

*Trade-off*: Prefill beats Strata `SQ-10` by `+25%` to `+67%` with lower VRAM, higher precision, 156K zero-spill context, and 3-tier SSD caching; short-prompt raw decode still trails Strata `SQ-10` (`53–62` vs `79–95 tok/s`). Full benchmark ledger: [`docs/BASELINES.md`](docs/BASELINES.md).

---

## 3. Quantization Precision & Loss vs Original Model

Base model: [`nokeepai/Inkling-2-Mini-Unbound`](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound) (Apache-2.0). Asymmetric quantization preserves loop-critical layers losslessly:

| Component | Format & Placement | Size | Fidelity vs Source |
|---|---|---:|---|
| **Loop-Core MoE (`layers 6..17`, 3×/token)** | **Lossless Native NVFP4** (VRAM) | `6.407 GiB` | **`SQNR = ∞ dB` / `cos = 1.000000`** |
| **Outer MoE (`layers 0..5, 18..23`, 1×/token)** | `NF3_G32_E4M3` 3.25 bpw (VRAM) | `4.627 GiB` | `SQNR ≈ 15.8 dB` / `cos ≈ 0.987` |
| **Dense Attention + Unembed** | `Q6_G32` (VRAM) | `0.836 GiB` | `SQNR ≈ 33.0 dB` / `cos = 0.9997` |
| **DSpark Block-8 Drafter (`mtp`)** | `Q8_G32` (VRAM) | `0.315 GiB` | `SQNR = 45.8 dB` / `cos = 0.99999` |
| **Embed (`0.86 GiB`) + Vision (`0.59 GiB`) + Ctrl/Norms** | **Lossless BF16/FP32** (Host RAM / Lazy) | `1.525 GiB` | **Lossless** |

**End-to-end quality loss vs lossless native (`sq15-lossless`, 420-token mixed code/math/prose suite)**:
- **Default `12g-tight + k4v4` (156K pool)**: **`KLD = 0.0216`**, **`Top-1 = 96.90%`**, **`Top-5 = 100.00%`** (150K needle recall `EXACT PASS`).
- **Optional `--kv-quant k8v4` (113K pool)**: **`KLD = 0.0138`**, **`Top-1 = 97.38%`**, **`Top-5 = 100.00%`**.
- *(Reference: Strata `SQ-10` reports `KLD = 0.0720` / `Top-1 = 92.35%`; Strata `SQ-15` reports `KLD = 0.0107` / `Top-1 = 96.68%`.)*

---

## 4. Quick Start (3 Steps)

1. Download `ink4060-v1.0.0-win-x64.zip` (`~5.7 MiB`) from [Releases](https://github.com/lzsnolimit/ink4060ti/releases).
2. Extract to an SSD directory with ≥ 30 GB free space (e.g. `D:\ink4060\`).
3. Double-click **`start.bat`** — it auto-selects the faster mirror between [HuggingFace](https://huggingface.co/nolimit/Inkling-2-Mini-Unbound-nv4060ti) and `hf-mirror.com`, downloads `ink4060-12g-tight.ik4060` with resume + SHA-256 verification, and opens the Web UI at `http://127.0.0.1:18088/`.

### Connect Coding Agents (`model`: `ink4060-inkling-2-mini`)
- **Claude Code (Anthropic `/v1/messages` + `count_tokens` + `thinking` + `tools` + `vision`)**:
  ```powershell
  $env:ANTHROPIC_BASE_URL = "http://127.0.0.1:18088"
  $env:ANTHROPIC_AUTH_TOKEN = "ink4060"
  $env:ANTHROPIC_MODEL = "ink4060-inkling-2-mini"
  $env:ANTHROPIC_SMALL_FAST_MODEL = "ink4060-inkling-2-mini"
  claude
  ```
- **Cursor / Cline / Roo Code (OpenAI Compatible)**: Base URL `http://127.0.0.1:18088/v1`, API Key `ink4060` (or the key set in Web UI).

---

## 5. Build from Source & License

```powershell
.\scripts\build_win.ps1
ctest --test-dir build --output-on-failure
.\scripts\package_release_win.ps1 -Version v1.0.0
```

- **License**: [Apache License 2.0](LICENSE) · Derived from [`nokeepai/Inkling-2-Mini-Unbound`](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound).
