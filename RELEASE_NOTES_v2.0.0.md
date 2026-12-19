# CinemaCore Studio v2.0.0 Dynamic Release Notes

**Major Engine Overhaul — Layer-3 Dehydration (11.50 GiB) + Self-Developed Dual-Stream Ping-Pong Runtime + Lookahead Micro-MLP Commander + Chunked W8A16 De-Oiling + Minimalist Darkroom Pro Bilingual UI**

> Legacy v1.3 is permanently preserved on branch [`v1.3-archive`](https://github.com/shen163-999/CinemaCore-Studio/tree/v1.3-archive) (tag `v1.3.1-final`).

## Core Highlights

1. **11.50 GiB Layer-3 Dehydrated W4A8 (`-2.05 GiB` vs v1.3, 100% Audio Preserved)**:
   - Sensitivity-ranked dehydration (`surgery/v2_keep_int8_108.json`): **108 W8A16 INT8 ConvRot + 1,236 asym W4A8** with full AdaLN, norms, head/tail projections, and 48kHz audio towers locked at high precision.
   - Single-pass zero-mmap streaming conversion from official `18.15 GiB` INT8 ConvRot via `surgery/quantize_distilled_w4a8.py --recipe v2_dehydrated`.
2. **Chunked W8A16 ConvRot De-Oiling**:
   - Eliminates facial plastic/oily specular glare (`15.63% -> 7.51%`, **-52%**) while sharply improving facial clarity (`51.3 -> 97.3`) and fine hair/fabric detail (`48.3 -> 69.7`, **+44%**).
   - Bitwise exact (`max_abs_diff = 0.0`) between 12GB and 8GB streaming modes.
3. **Self-Developed Dual-Stream Zero-Alloc Ping-Pong Engine (True 8GB VRAM)**:
   - Pre-allocated Pinned Ring Buffer + GPU Ping-Pong Staging Buffers + 4-step `torch.cuda.Event` sync (`runtime_v2/async_streamer.py`).
   - Verified on physical 8GB VRAM + 16GB RAM: **`5.98 GiB` (4s)** and **`6.30 GiB` (10s)** — 0 OOM, 0 WDDM spill, 0 pagefile thrashing.
   - Dedicated `>=16GB` full-hot fast decode tier (`runtime_v2/stage3_decode_worker.py`).
4. **Lookahead Skip-Before-Transfer Dynamic Commander + 15KB Micro-MLP**:
   - Skips redundant cold blocks **before** PCIe transfer using real-time probe-block residuals + pre-trained `commander/weights/commander_mlp.pt` (`0.045 ms/step`).
5. **19s Fast Conv Draft &rarr; Zero-Rerun Upgrade**:
   - Persists `v2_latents.pt` for instant upgrade from `Fast Conv` preview to `Tiled NAD`, `1080p Soft FlashVSR`, or `2K Soft FlashVSR` without re-running DiT.
6. **Minimalist Cinema Darkroom Pro Bilingual UI (`EN / 中文`) & RTX 30/40/50 Safety**:
   - 3-zone obsidian/champagne darkroom workbench (`:8198`), local Qwen3-8B anti-oil Director, `V2W4A8Linear` chunked fallback, noise-floor audio mastering gain cap, and startup preflight guard (`tools/preflight_check.py`).

## Included Verified Demo Clips (11 MP4 Assets)
- `v2_demo_00_ab_v13_vs_v2_w8a16_split_720p.mp4` — Side-by-side V1.3 vs V2.0 W8A16 de-oiling
- `v2_demo_01_w8a16_deoiled_portrait_5s_720p.mp4` — W8A16 dry matte portrait
- `v2_demo_02_w8a16_fine_hair_fabric_5s_720p.mp4` — W8A16 fine hair & fabric (+44% crispness)
- `v2_demo_03_10s_single_window_12gb_720p.mp4` — 10s single-window 12GB
- `v2_demo_04_10s_single_window_8gb_720p.mp4` — 10s single-window physical 8GB (`6.30 GiB` peak)
- `v2_demo_05_fast_conv_draft_19s_decode.mp4` — 19s Fast Conv draft preview
- `v2_demo_06_zero_rerun_nad_upgrade_720p.mp4` — Zero-rerun Tiled NAD upgrade from same latent
- `v2_demo_07_8gb_i2v_first_frame_anchor.mp4` — 8GB dual-stream I2V first-frame anchor
- `v2_demo_08_8gb_av_lipsync_48khz.mp4` — 8GB full 48kHz audio-visual lip-sync
- `v2_demo_09_8gb_commander_mlp_hotswap.mp4` — 8GB Micro-MLP Commander lookahead skip
- `v2_demo_10_studio_v2_10s_dark_motion_720p.mp4` — Studio V2.0 E2E 10s dark motion + mastering
