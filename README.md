<div align="center">

# CinemaCore Studio v2.0 Dynamic

**11.50 GiB Layer-3 Dehydrated LTX-2.5 22B Audio-Visual Engine · Self-Developed Dual-Stream Ping-Pong Runtime · Native 8GB / 12GB / 16GB+ Consumer GPU Workbench**

<p>
  <b>English</b> | <a href="README_ZH.md">简体中文</a> | <a href="https://github.com/shen163-999/CinemaCore-Studio/tree/v1.3-archive">v1.3 Legacy Archive</a>
</p>

<p>
  <img src="https://img.shields.io/badge/GPU-RTX%2030%20%2F%2040%20%2F%2050%20(sm__80%2B)-4D6BFE?style=flat-square" alt="RTX 30/40/50 sm_80+" />
  <img src="https://img.shields.io/badge/VRAM-8GB%20%7C%2012GB%20%7C%2016GB%2B-22C55E?style=flat-square" alt="VRAM 8G/12G/16G+" />
  <img src="https://img.shields.io/badge/Checkpoint-11.50%20GiB%20W4A8%20%2B%20W8A16-D4AF6A?style=flat-square" alt="11.50 GiB" />
  <img src="https://img.shields.io/badge/8GB%20Verified-5.98G%20(4s)%20%7C%206.30G%20(10s)-0EA5E9?style=flat-square" alt="8GB Verified" />
  <img src="https://img.shields.io/badge/UI-Minimalist%20Darkroom%20EN%20%2F%20%E4%B8%AD%E6%96%87-8B5CF6?style=flat-square" alt="Bilingual UI" />
  <img src="https://img.shields.io/badge/License-Apache%202.0-64748B?style=flat-square" alt="Apache 2.0" />
</p>

<p>
  <b>11.50 GiB Dehydrated W4A8</b> (100% Audio Preserved) · <b>Chunked W8A16 ConvRot De-Oiling</b> · <b>Zero-Alloc Dual-Stream Ping-Pong</b> · <b>Lookahead Commander + 15KB Micro-MLP</b> · <b>Zero-Rerun Fast Conv &rarr; NAD / 1080p / 2K FlashVSR</b>
</p>

</div>

![CinemaCore Studio v2.0 Dynamic Real-Machine Verified Gallery](docs/media/v2_showcase_grid.jpg)

---

## What's New in v2.0 Dynamic (Core Breakthroughs vs v1.3)

1. **Layer-3 Sensitivity-Ranked Dehydration (`13.55 GiB -> 11.50 GiB`, Full 48kHz Audio Preserved)**:
   - Uses two-stage sensitivity calibration (`surgery/v2_keep_int8_108.json`) to dehydrate 288 low-sensitivity layers to ConvRot W4A8 while permanently locking the **108 hardest precision layers** + all AdaLN/norms/head-tail/audio towers.
   - `setup_and_launch.bat` converts the official `18.15 GiB` INT8 ConvRot checkpoint directly to **`11.50 GiB` V2 Dehydrated W4A8** in a single zero-mmap streaming pass (`mmgp#32` monotonic verified).
2. **Chunked W8A16 ConvRot De-Oiling (Root-Cause Fix for Plastic/Oily Skin)**:
   - Upgrades all 108 protected INT8 ConvRot layers from W8A8 to exact chunked **W8A16 ConvRot** (`runtime_v2/dynamic_loader.py`), cutting facial specular glare by **52%** (`15.63% -> 7.51%`) while boosting center facial sharpness (`Laplacian 51.3 -> 97.3`) and fine hair/fabric detail (`48.3 -> 69.7`, **+44%**), with **0.000000** bitwise numerical drift between 12GB and 8GB modes.
3. **Self-Developed Dual-Stream Zero-Alloc Ping-Pong Engine (True Physical 8GB VRAM Support)**:
   - Completely removes third-party MMGP DiT offloading in favor of a deterministic two-stream (`compute_stream` + `copy_stream`) pre-allocated Pinned Ring Buffer + GPU Ping-Pong Staging Buffer with 4-step `torch.cuda.Event` sync (`runtime_v2/async_streamer.py`).
   - Verified under strict physical **8GB VRAM + 16GB RAM**: **4s 720p peaks at `5.98 GiB`**, **10s single-window 720p peaks at `6.30 GiB`** — **0 OOM, 0 WDDM spill, 0 pagefile thrashing**, and automatic full-hot residency + big-tile fast decoding on `16GB/24GB+` GPUs.
4. **Lookahead Skip-Before-Transfer Dynamic Commander + 15KB Micro-MLP**:
   - Evaluates residual dynamics after the hot probe blocks at each denoising step and decides which mid-tier cold blocks to skip **before** queuing PCIe H2D transfers (`commander/`), saving both GPU FLOPs and PCIe bandwidth.
   - Ships with a pre-trained **15 KB Micro-MLP (`0.045 ms/step`)** and 1-click local SQLite telemetry retraining (`Off / Conservative / Balanced / Turbo / MLP`).
5. **19s Fast Conv Draft + Zero-Rerun Upgrade to Tiled NAD / Soft FlashVSR 1080p / 2K**:
   - Persists denoised video+audio latents to disk (`v2_latents.pt`) so you can audition drafts with `Fast Conv` (~19s decode), then upgrade winning takes to `Tiled NAD`, `1080p Soft FlashVSR`, or `2K Soft FlashVSR` **without re-running DiT**.
6. **Minimalist Cinema Darkroom Pro UI (`EN / 中文`) + Local Qwen3-8B Director + RTX 30/40/50 Guard**:
   - Collapsible 3-zone obsidian/champagne darkroom workbench (`:8198`) with Asset Library (Clips & First Frames), 10-Dim Optical/Detail Sliders, local `Qwen3-8B` Director with anti-oil prompt sanitizer, universal `V2W4A8Linear` fallback for RTX 30/40/50 (`sm_80+`), and Chinese/English startup preflight check.

> [!IMPORTANT]
> ### Open-Source Scope & Self-Service
> 1. **Released AS-IS**: Open-sourced from real engineering work; no 1-on-1 environment troubleshooting.
> 2. **Agent-Ready Troubleshooting**: Hand [`AGENTS.md`](AGENTS.md) to your Coding Agent (Antigravity / Claude Code / Cursor / DeepSeek Harness) for automated setup or diagnosis.
> 3. **Looking for v1.3?**: The final v1.3 codebase is permanently preserved on branch [`v1.3-archive`](https://github.com/shen163-999/CinemaCore-Studio/tree/v1.3-archive) (tag `v1.3.1-final`) and release [`v1.3.0`](https://github.com/shen163-999/CinemaCore-Studio/releases/tag/v1.3.0).

---

## 1. Architecture Comparison: Official 22B vs v1.3 vs v2.0 Dynamic

| Dimension | Official LTX-2.5 22B (INT8) | CinemaCore v1.3 (`Plan B+`) | **CinemaCore v2.0 Dynamic** |
| :--- | :--- | :--- | :--- |
| **Transformer Size** | `18.15 GiB` | `13.55 GiB` (396 INT8 + 948 W4A8) | **`11.50 GiB`** (108 W8A16 INT8 + 1,236 W4A8) |
| **Audio Tower & 48kHz Vocoder** | Full | Full | **100% Full + Noise-Floor Mastering Clamp** |
| **DiT Memory Engine** | Third-party offload | Third-party MMGP | **Self-Developed Dual-Stream Ping-Pong (0 Alloc)** |
| **8GB VRAM + 16GB RAM** | OOM / severe swap | Text pool verified; DiT swap-prone | **Real-Machine Verified: `5.98G` (4s) / `6.30G` (10s), 0 OOM** |
| **16GB/24GB+ VRAM** | Full load | 12G tile size | **0 Cold Transfers + Dedicated `>=16G` Fast Decode** |
| **Skin & Micro-Detail** | Soft / raw VSR oversharp | W8A8 occasional specular shine | **Chunked W8A16 ConvRot (`-52%` glare, `+44%` detail)** |
| **Dynamic Step/Block Skip** | None | None | **Lookahead Skip-Before-Transfer + 15KB Micro-MLP** |
| **Draft & Upgrade Flow** | Full re-render | Full re-render | **Latent Persistence: 19s Draft &rarr; Zero-Rerun NAD/VSR** |
| **GPU Architectures** | RTX 30/40/50 | RTX 30/40/50 (`sm >= 80`) | **RTX 30/40/50 (`sm >= 80`) + Safe Chunked Fallback** |

---

## 2. Visual Proof & Real-Machine Verified Gallery (`v2.0.0` Release)

### 2.1 W8A16 ConvRot De-Oiling & Micro-Detail 1:1 Comparison (11.50G V2 vs 13.55G V1.3)
![V2.0 W8A16 Detail Comparison](docs/media/v2_w8a16_compare.jpg)

### 2.2 Minimalist Cinema Darkroom Pro Bilingual UI (`EN / 中文` Toggle)
![CinemaCore Studio v2.0 Minimalist Darkroom UI](docs/media/v2_studio_ui_preview.jpg)

### 2.3 1080p Soft Optical FlashVSR 3-Way Comparison
![1080p 3-Way Upscale Comparison](docs/media/vsr_3way_compare.jpg)

### 2.4 Full Set of 11 Real-Machine Verified Clips (`v2.0.0` GitHub Release)

> To keep `git clone` instant (~2.5 MiB), all **11 full-quality MP4 clips** (BT.709 + 48kHz audio) are hosted on the [**`v2.0.0` GitHub Release**](https://github.com/shen163-999/CinemaCore-Studio/releases/tag/v2.0.0):

| # | Demo Video (Click to Download / Watch) | Core V2.0 Innovation Demonstrated |
| :-: | :--- | :--- |
| 0 | [v2_demo_00_ab_v13_vs_v2_w8a16_split_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v2.0.0/v2_demo_00_ab_v13_vs_v2_w8a16_split_720p.mp4) | **Split-Screen A/B**: V1.3 (`13.55G`, spec `15.6%`) vs **V2.0 W8A16 (`11.50G`, spec `7.5%`)** |
| 1 | [v2_demo_01_w8a16_deoiled_portrait_5s_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v2.0.0/v2_demo_01_w8a16_deoiled_portrait_5s_720p.mp4) | **Chunked W8A16 Portrait**: Matte dry skin, center sharpness `51.3 -> 97.3` |
| 2 | [v2_demo_02_w8a16_fine_hair_fabric_5s_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v2.0.0/v2_demo_02_w8a16_fine_hair_fabric_5s_720p.mp4) | **W8A16 Fine Hair & Fabric**: High-frequency clarity `+44%` (`48.3 -> 69.7`) |
| 3 | [v2_demo_03_10s_single_window_12gb_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v2.0.0/v2_demo_03_10s_single_window_12gb_720p.mp4) | **10s Single-Window (12GB)**: Zero seam cuts, WDDM safety guard active |
| 4 | [v2_demo_04_10s_single_window_8gb_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v2.0.0/v2_demo_04_10s_single_window_8gb_720p.mp4) | **10s Single-Window Physical 8GB**: Peak **`6.30 GiB`**, 0 OOM, identical quality to 12GB |
| 5 | [v2_demo_05_fast_conv_draft_19s_decode.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v2.0.0/v2_demo_05_fast_conv_draft_19s_decode.mp4) | **Fast Conv Draft**: ~19s decode preview with persisted `v2_latents.pt` |
| 6 | [v2_demo_06_zero_rerun_nad_upgrade_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v2.0.0/v2_demo_06_zero_rerun_nad_upgrade_720p.mp4) | **Zero-Rerun Upgrade**: Same latent upgraded to `Tiled NAD` without re-running DiT |
| 7 | [v2_demo_07_8gb_i2v_first_frame_anchor.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v2.0.0/v2_demo_07_8gb_i2v_first_frame_anchor.mp4) | **8GB Dual-Stream I2V**: Strict first-frame anchoring under 8GB VRAM |
| 8 | [v2_demo_08_8gb_av_lipsync_48khz.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v2.0.0/v2_demo_08_8gb_av_lipsync_48khz.mp4) | **8GB Full 48kHz Audio-Visual Lip-Sync**: Audio tower 100% intact |
| 9 | [v2_demo_09_8gb_commander_mlp_hotswap.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v2.0.0/v2_demo_09_8gb_commander_mlp_hotswap.mp4) | **Micro-MLP Commander (`15KB / 0.045ms`)**: Lookahead skip-before-transfer on 8GB |
| 10 | [v2_demo_10_studio_v2_10s_dark_motion_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v2.0.0/v2_demo_10_studio_v2_10s_dark_motion_720p.mp4) | **Studio V2.0 E2E**: 10s dark motion + Qwen3-8B Director + noise-floor audio clamp |

---

## 3. 3-Axis Hardware Adaptation (RTX 30 / 40 / 50, `sm_80+`)

| Tier | Supported GPUs | V2.0 Runtime Behavior | Verified Peak VRAM |
| :--- | :--- | :--- | :--- |
| **`8gb`** | RTX 3070 / 4060 / 4070 8GB (`sm_80+`) | Dynamic Hot/Cold Split + Dual-Stream Zero-Alloc Ping-Pong + Serial Text Projection + Tiled NAD (`48f`) | **`5.98 GiB` (4s) / `6.30 GiB` (10s)** |
| **`12gb`** | RTX 3060 12G / 4070 12G / **5070 Ti 12G** | High Hot Budget + Empirical 2-Point Activation Fit + 2.45G WDDM Reserve (10s) + Tiled NAD (`80f`) | **Bitwise Exact w/ 8GB (`diff = 0.0`)** |
| **`16gb+`** | RTX 3090 / 4080 / 4090 / 5080 / 5090 | 100% Hot Resident (0 PCIe cold transfers) + Direct/1024px Fast Tiled NAD | **Full Speed Resident** |

---

## 4. 3-Step Lazy One-Click Installation (Pure ASCII Path, >= 58 GiB Free Disk)

1. **Zero-Dependency Hardware Probe (3s)**: Double-click [`run_adapter.bat`](run_adapter.bat) (Linux: `./run_adapter.sh`)
2. **One-Click Environment + Mirror Auto-Routing + V2.0 Dehydration**: Double-click [`setup_and_launch.bat`](setup_and_launch.bat) (Linux: `./setup_and_launch.sh`)
   ```bash
   # Preview hardware plan & domestic/global mirror routing (read-only dry run)
   python tools/auto_setup.py --strategy balanced --dry-run

   # Auto-download via fastest mirror (8-thread Range resume) & 1-pass streaming quantize to 11.50 GiB V2 W4A8
   python tools/auto_setup.py --source auto --workers 8 --remove-src-after-convert
   ```
3. **Daily Launch**: Double-click [`start_cinemacore.bat`](start_cinemacore.bat) (Linux: `./start_cinemacore.sh`) — opens the Minimalist Cinema Darkroom Pro workbench at `http://127.0.0.1:8198/`.

---

## 5. License & Acknowledgments

Code is licensed under [Apache License 2.0](LICENSE). Third-party upstream weights and runtime licenses are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
