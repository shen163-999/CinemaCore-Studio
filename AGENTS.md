# AGENTS.md — Coding Agent Installation, Debugging & Tuning Runbook

This file is written specifically for autonomous Coding Agents (DeepSeek Harness, Claude Code, Antigravity, Cursor, Codex, etc.) helping a user install, troubleshoot, or tune **CinemaCore Studio v1.3** on their local machine.

> **Repository Policy**: This repository is released **AS-IS** with zero 1-on-1 after-sales support. If the user pastes an error log to you, read this file, inspect `compat_report.json` and `configs/engine.yaml`, and fix the environment locally without asking the maintainers.

---

## 1. Hard Architectural Invariants (DO NOT VIOLATE)

1. **Strict GPU Compute Capability Floor (`sm >= 80`)**:
   - `comfy_kitchen` `w4a8_int8_linear` requires `min_compute_capability = (8, 0)` (RTX 30 / 40 / 50 series: Ampere, Ada Lovelace, Blackwell).
   - **RTX 20-series (`sm_75`, Turing — including RTX 2080 Ti 11GB) and GTX 16-series are NOT supported.** Do not bypass the `sm_80` blocker in `adapter/cinemacore_adapter.py`; it prevents guaranteed CUDA kernel crashes after a 40 GB download.
2. **Line-1 MMGP Bootstrap Before Torch**:
   - Every GPU worker script (`core/text_pool.py`, `apps/cli_render.py`, `apps/upscale_cli.py`, `surgery/quantize_distilled_w4a8.py`) MUST call `core.env.bootstrap_gpu_runtime()` BEFORE importing `torch` or `safetensors` so MMGP VMM (`spill=False`) prevents Windows WDDM silent spillover into system RAM and `0xC0000005` crashes.
3. **Strict VRAM/RAM Mutual Exclusion (`:8089` Director vs GPU Render/VSR)**:
   - On 8 GB and 12 GB GPUs, `llama-server` (port 8089) and LTX-2.5 / FlashVSR CANNOT coexist in VRAM.
   - `apps/director_bridge.py::stop_director_and_wait_vram_free()` MUST run before every render and every FlashVSR upscale. Never remove this barrier or increase `-ngl` above what fits the user's GPU.
4. **Pinned Upstream Revisions Only**:
   - `tools/setup_runtime.py` locks Wan2GP runtime extraction to exact commit `b8b18f8114e432eea8f3d7e853a51dd91fa99571`, `mmgp==4.4.0`, and `comfy-kitchen==0.2.35`. Never switch to floating `main`.
5. **ASCII-Only Paths & Local Caches**:
   - Keep the repo in an ASCII-only directory (e.g. `C:\CinemaCore` or `/opt/cinemacore`). OpenCV/Triton on Windows frequently fail on non-ASCII paths.
   - All caches (`UV_CACHE_DIR`, `PIP_CACHE_DIR`, `HF_HOME`, `TORCH_HOME`, `TMP`) stay inside `<repo>/cache/` and `<repo>/tmp/`.

---

## 2. Diagnostic First Step (Run Before Editing Anything)

```bash
python adapter/cinemacore_adapter.py --json --verify-env
```

Inspect the JSON output:
- `plan.compatible == false`: Read `plan.blockers` (GPU `< sm_80`, VRAM `< 7.5 GiB`, RAM `< 14 GiB`, or disk `< 50/60 GiB`).
- `env_verify`: Shows exact import status of `torch`, `cuda`, `mmgp`, `comfy_kitchen`, `sageattention`, `vendor`, `ffmpeg`.

---

## 3. 8G / 12G / 16G Tuning Guide (`configs/engine.yaml`)

| Symptom | Root Cause | Exact Fix in `configs/engine.yaml` |
| :--- | :--- | :--- |
| **OOM during Micro-phase 2 text encoding** (`> 5 GiB` on 8G GPU) | Parallel `proj+vc+ac` loading | Set `hardware.text_pool_sequential: true` (real-GPU verified drop from `6.20 GiB` to `4.31 GiB`, `max_abs_diff=0.0`). |
| **OOM during DiT sampling** | `transformer_budget_mb` too high for desktop WDDM overhead | Lower `hardware.transformer_budget_mb` by `400–600` (e.g. `4200 -> 3600` on 8G, `7500 -> 6800` on 12G). |
| **OOM during Native NAD VAE decode** | Spatial/temporal tile too wide | Set `hardware.nad_tile_sp: 512`, `hardware.nad_tile_tm: 48` (or switch `models.ltx25.default_video_vae: fast` for Speed mode). |
| **OOM during FlashVSR super-resolution** | Chunk too long on 8G GPU | Lower `hardware.flashvsr_chunk_frames: 48` (or `32`). |
| **System RAM freeze / thrashing on 16 GB RAM** | Wrong MMGP profile | Ensure `hardware.mmgp_profile: 5` (`VerylowRAM_LowVRAM`), `hardware.max_cpu_threads: 4`, and Windows Pagefile `>= 32 GiB`. |
| **Slow rendering on 32 GB+ RAM with 12G/16G GPU** | Stuck on Profile 5 | Set `hardware.mmgp_profile: 2` (`HighRAM_LowVRAM`) and re-run adapter. |
| **Director `:8089` fails to start or OOMs on 8G GPU** | 8B GGUF too heavy for 8G+16G | Use `Qwen3-4B-Q4_K_M.gguf` (`director.model_tier: qwen3_4b`, `director.ngl: 999`) or `Qwen3-8B` with `director.ngl: 24` on 32G RAM. |
| **SageAttention wheel build fails** | Missing MSVC / nvcc | Set `hardware.attention_mode: sdpa`. PyTorch SDPA is 100% supported with zero build requirements. |
| **PyTorch CUDA kernel error on RTX 50-series (`sm_120`)** | Installed `cu124` instead of `cu128` | Reinstall PyTorch from `https://download.pytorch.org/whl/cu128` inside `.venv`. |
| **Slow HuggingFace downloads in China** | Direct `huggingface.co` throttled | Run `python tools/download_models.py --source modelscope` or `--source hf-mirror`. |

---

## 4. Verification Commands After Any Fix

```bash
# 1. Hardware adapter 10-scenario regression tests (must pass, including RTX 2080 Ti sm_75 rejection)
python -m unittest tests/test_hardware_adaptation.py -v

# 2. Core Gate1 + offline industrial CI (requires ffmpeg on PATH or tools/bin/)
python -m unittest tests/test_gate1_unit.py tests/test_industrial_ci.py -v

# 3. Auto-setup dry-run sanity check
python tools/auto_setup.py --dry-run

# 4. Release hygiene check (before committing any PR)
python tools/audit_release_hygiene.py
```

---

## 5. Key File Locations

- Hardware & Strategy Adapter: `adapter/cinemacore_adapter.py`
- Portable Env & Config Loader: `core/env.py`
- Two-Micro-Phase Text Pool (8G sequential mode): `core/text_pool.py`
- LTX-2.5 W4A8 Sampler & NAD Tiling Ladder: `core/sampler_loop.py`
- Shot Router & Bounded Detail Weights: `core/dynamic_router.py`
- Broadcast Audio/Video Mastering & QC: `core/media_bus.py`, `core/qc_gate.py`, `plugins/mastering_pipeline.py`
- Studio Web Server & Live `/api/strategy`: `apps/studio_app.py`, `apps/studio_ui.html`
- Isolated AI Director & VRAM Mutex: `apps/director_bridge.py`
- Streaming INT8 -> Plan B+ W4A8 Quantizer: `surgery/quantize_distilled_w4a8.py`
