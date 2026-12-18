# CinemaCore Studio v1.3.0 — Portable Self-Adapting Release

> **Consumer GPU (8GB / 12GB / 16GB+ VRAM, RTX 30 / 40 / 50 series `sm_80+`) Self-Adapting Local Cinema Production Workbench for LTX-2.5 22B Pure Distilled W4A8 + Native NAD + Bounded Local Detail Weights + Isolated AI Director**

---

### Highlights
- **Standalone 3-Axis Hardware & Strategy Adapter (`adapter/cinemacore_adapter.py`)**: Zero-dependency hardware probe enforcing `sm >= 80` (blocking unsupported RTX 20-series `sm_75` early), supporting **VRAM (`8G / 12G / 16G+`) × RAM (`16G / 32G+`) × Strategy (`quality / balanced / speed`)** with live switching in the Studio UI top bar (`/api/strategy`).
- **8 GB VRAM Dedicated Safety Stack**:
  - Real-GPU verified **Sequential Text Projection (`text_pool_sequential=True`)**: drops Micro-phase 2 peak VRAM from **`6.20 GiB` -> `4.31 GiB`** (`-30.5%`) with bit-for-bit identical output (`max_abs_diff = 0.000000`).
  - 64-pixel aligned 8G canvas (`896×512` Balanced/Speed, `1024×576` Quality), `512px/48f` Native NAD tiling ladder, and 48-frame FlashVSR chunking.
- **Strict Director (`:8089`) ↔ Video Engine VRAM Mutual Exclusion**: `stop_director_and_wait_vram_free()` cleanly terminates the isolated AI Director and polls `nvidia-smi` until VRAM is reclaimed (real-machine verified: `4,974 MiB` freed in `4.35s`) before every render or super-resolution job.
- **Minimalist Dark Bilingual Studio v1.3 UI (`EN / 中文`)**: Clean, distraction-free DeepSeek-inspired workspace with auto browser-language detection & one-click `EN / 中文` switch, live `Quality / Balanced / Speed` strategy selector, natural-language AI Director composer, collapsible bounded detail-weight controls, and 7-Gate Zero-GPU QC badges.
- **Global & China Dual-Mode Downloader (8-Thread Resume)**: Auto-routes official PyTorch / HuggingFace / GitHub overseas, or NJU/Aliyun PyTorch + Tsinghua PyPI + ModelScope Qwen3 + `hf-mirror.com` (8-thread HTTP Range resume) + `gh-proxy.com` pinned Wan2GP runtime (`b8b18f8114`) & `posi_prompt.pth` in China.

### Attached Verified Demo Videos (8 HD MP4s, 48 kHz Broadcast Audio)
1. `demo_01_e2e_director_dialogue_5s_720p.mp4` — Full open-source E2E render (Director expand -> VRAM mutex -> W4A8 5s 720p -> 7/7 QC PASS, `-16.0 LUFS`).
2. `demo_02_lipsync_flashvsr_soft_5s_1080p.mp4` — FlashVSR 1.5× soft optical upscale 1080p lip-sync dialogue (QC PASS).
3. `demo_03_weight_ab_portrait_default_vs_softfilm_720p.mp4` — Side-by-side same-seed A/B: Default vs Director SoftFilm local weights (`spec_pct -46%`).
4. `demo_04_weight_ab_macro_default_vs_crisp_720p.mp4` — Side-by-side same-seed A/B: Default vs Director Crisp Macro weights (`attn=1.10, S2=4, DFR=0.04`).
5. `demo_05_night_walk_10s_single_window_720p.mp4` — 10s single-window 0-seam night walk with dynamic practical lamp lighting & matte skin.
6. `demo_06_portrait_native_nad_5s_720p.mp4` — Fast native 720p 24fps Pure Distilled W4A8 baseline.
7. `demo_07_upscale_3way_lanczos_vs_rawvsr_vs_softvsr_1080p.mp4` — 1:1 center crop 3-way 1080p comparison: Lanczos vs Raw FlashVSR vs CinemaCore Soft-Optical FlashVSR.
8. `demo_08_portrait_balanced_daylight_5s_720p.mp4` — 2.5:1 balanced daylight matte portrait (zero crushed blacks, zero plastic gloss).

### Verification Summary
- **17/17 offline CI & hardware unit tests PASS** (`test_hardware_adaptation.py` + `test_gate1_unit.py` + `test_industrial_ci.py`).
- **Live GPU Test #1 PASS** (8G sequential text_pool `6.20 -> 4.31 GiB`, `max_abs_diff = 0.000000`).
- **Live GPU Test #2 PASS** (5s 720p E2E + `4,974 MiB` VRAM mutex release + 7/7 QC PASS + `/api/strategy` live hot-switch).
- **AS-IS Policy**: Released as-is with `AGENTS.md` for self-service Coding Agent troubleshooting. Please attach `compat_report.json` to any bug or hardware benchmark issue.
