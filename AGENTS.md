# AGENTS.md — Coding Agent Installation, Debugging & Tuning Runbook (v2.0 Dynamic)

This file is written specifically for autonomous Coding Agents (Antigravity, Claude Code, Cursor, DeepSeek Harness, Codex, etc.) helping a user install, troubleshoot, or tune **CinemaCore Studio v2.0 Dynamic** on their local machine.

> **Repository Policy**: This repository is released **AS-IS** with zero 1-on-1 after-sales support. If the user pastes an error log to you, read this file, inspect `compat_report.json`, `configs/engine.yaml`, and `configs/paths.json`, and fix the environment locally.

---

## 1. Hard Architectural Invariants (DO NOT VIOLATE)

1. **Strict GPU Compute Capability Floor (`sm >= 80`)**:
   - `comfy_kitchen` `w4a8_int8_linear` requires `min_compute_capability = (8, 0)` (RTX 30 / 40 / 50 series: Ampere, Ada Lovelace, Blackwell).
   - **RTX 20-series (`sm_75`, Turing) and GTX 16-series are NOT supported.** Do not bypass the `sm_80` blocker in `adapter/cinemacore_adapter.py` or `tools/preflight_check.py`.
   - `runtime_v2/dynamic_loader.py::V2W4A8Linear` includes an automatic chunked fallback if native `w4a8_int8_linear` raises on an older driver/GPU.
2. **3-Stage Subprocess Memory Isolation**:
   - `runtime_v2/engine_v2.py` enforces strict process termination between Stage 1 (Gemma4 text encoding + serial 8G projection), Stage 2 (Dual-Stream Zero-Alloc Ping-Pong DiT + Lookahead Commander), and Stage 3 (Tiled DiffVAE / Fast Conv VAE + 48kHz Vocoder + FlashVSR). Never merge them into one resident process on 8GB/12GB GPUs.
3. **Chunked W8A16 ConvRot Protection (108 Layers)**:
   - The 108 sensitivity-protected INT8 ConvRot layers (`surgery/v2_keep_int8_108.json`) MUST execute via chunked W8A16 (`V2Int8ConvRotLinear`) to prevent oily/plastic facial highlights. Do not downgrade them to W8A8.
4. **Strict VRAM/RAM Mutual Exclusion (AI Director `:8088` vs Render/VSR)**:
   - `web_v2/director_v2.py` automatically stops `llama-server` and verifies VRAM release before Stage 1/2/3 or FlashVSR runs.
5. **Pinned Upstream Revisions & ASCII-Only Paths**:
   - Keep the repo in an ASCII-only directory without spaces (e.g., `C:\CinemaCore` or `/opt/cinemacore`).
   - `tools/setup_runtime.py` locks Wan2GP runtime extraction to exact commit `b8b18f8114e432eea8f3d7e853a51dd91fa99571`.

---

## 2. Diagnostic First Step

```bash
python tools/preflight_check.py --json
python adapter/cinemacore_adapter.py --json --verify-env
```

---

## 3. Troubleshooting Quick Reference

| Symptom | Root Cause | Exact Fix |
| :--- | :--- | :--- |
| **OOM on 8GB GPU during Stage 2** | Running in `12gb` profile or high WDDM desktop load | Launch with `--vram-profile 8gb` (or select `8G` in Studio V2 dock); close browser tabs. |
| **CUDA driver mismatch on RTX 50 (`sm_120`)** | Driver too old for PyTorch CUDA wheel | Update NVIDIA Game Ready / Studio driver (`>= 570.x` for cu128, `>= 580.x` for cu130). |
| **SageAttention wheel build fails** | Missing MSVC / nvcc | `runtime_v2/stage2_dit_worker.py` automatically falls back via `get_default_attention_mode()` (`sdpa`). |
| **Slow HuggingFace downloads in China** | Direct `huggingface.co` throttled | Run `python tools/download_models.py --source auto --workers 8` (auto-routes to `hf-mirror.com` / ModelScope). |
| **Missing `ltx25_distilled_v2_dehydrated.safetensors`** | Official 18.15G INT8 not converted yet | Run `python surgery/quantize_distilled_w4a8.py --recipe v2_dehydrated --remove-src`. |

---

## 4. Verification Commands

```bash
python -m unittest discover -s tests -v
python tools/auto_setup.py --dry-run
python tools/audit_release_hygiene.py
```

---

## 5. Key File Locations (v2.0 Dynamic)

- **V2.0 3-Stage Engine**: `runtime_v2/engine_v2.py`, `runtime_v2/stage1_text_worker.py`, `runtime_v2/stage2_dit_worker.py`, `runtime_v2/stage3_decode_worker.py`
- **Dual-Stream Ping-Pong & W8A16 Loader**: `runtime_v2/async_streamer.py`, `runtime_v2/dynamic_loader.py`, `runtime_v2/vram_budget.py`
- **Lookahead Commander & 15KB Micro-MLP**: `commander/interface.py`, `commander/micro_commander.py`, `commander/train_commander.py`, `commander/weights/commander_mlp.pt`
- **Minimalist Darkroom Pro Bilingual UI (`:8198`)**: `web_v2/studio_v2_server.py`, `web_v2/studio_v2_ui.html`, `web_v2/director_v2.py`, `web_v2/launch_v2_studio.ps1`
- **Layer-3 Dehydration Quantizer (11.50 GiB)**: `surgery/quantize_distilled_w4a8.py`, `surgery/v2_keep_int8_108.json`
- **3-Axis Hardware Adapter & Preflight Guard**: `adapter/cinemacore_adapter.py`, `tools/preflight_check.py`, `tools/auto_setup.py`, `tools/download_models.py`
