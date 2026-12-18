<div align="center">

# CinemaCore Studio v1.3

**Run 22B LTX-2.5 Audio-Video Cinema Locally on 8 GB / 12 GB / 16 GB+ Consumer GPUs**

<p>
  <b>English</b> | <a href="README_ZH.md">简体中文</a>
</p>

<p>
  <img src="https://img.shields.io/badge/GPU-RTX%2030%20%2F%2040%20%2F%2050%20(sm__80%2B)-4D6BFE?style=flat-square" alt="RTX 30/40/50 sm_80+" />
  <img src="https://img.shields.io/badge/VRAM-8GB%20%7C%2012GB%20%7C%2016GB%2B-22C55E?style=flat-square" alt="VRAM 8G/12G/16G+" />
  <img src="https://img.shields.io/badge/Speed-~3%20min%20%2F%205s%20720p%20(12G)-0EA5E9?style=flat-square" alt="Speed" />
  <img src="https://img.shields.io/badge/UI-Auto%20Bilingual%20EN%20%2F%20中文-8B5CF6?style=flat-square" alt="Bilingual UI" />
  <img src="https://img.shields.io/badge/License-Apache%202.0-64748B?style=flat-square" alt="Apache 2.0" />
</p>

<p>
  Pure Distilled <b>W4A8 Plan B+</b> · <b>Zero LoRA</b> · <b>Native NAD</b> · <b>3-Axis Auto Hardware Adapter</b> · <b>FlashVSR 1080p/2K</b> · <b>Isolated AI Director</b>
</p>

</div>

![CinemaCore Studio v1.3 Real-Machine Verified Showcase](docs/media/showcase_grid.jpg)

---

## Why CinemaCore Studio? (Hardware & Standout Features at a Glance)

- **Consumer GPU First (8 GB / 12 GB / 16 GB+ VRAM · RTX 30 / 40 / 50)**: Built specifically to run a **22B audio-video diffusion model** smoothly on everyday laptops & desktops — starting at **8 GB VRAM + 16 GB RAM** (RTX 3070 / 4060 / 4070), golden-verified on **12 GB VRAM + 16 GB RAM** (RTX 5070 Ti: **~2.6–3.1 min per 5s 720p**), and scaling up on 16 GB+. Strictly blocks unsupported `< sm_80` cards (RTX 20-series) *before* downloading models.
- **Zero-Guessing 3-Axis Hardware Adapter**: Double-click `run_adapter.bat` (or `./run_adapter.sh`) for a 3-second zero-dependency hardware diagnosis across **VRAM × System RAM × User Strategy (`Quality / Balanced / Speed`)**. Switch strategies live anytime inside the Studio UI top bar (`/api/strategy`).
- **Natural-Language Local AI Director + Bounded Detail Weights**: Type one plain sentence (English or Chinese) — the isolated local GGUF AI Director (`:8089`, `Qwen3-4B / 8B`) expands it into a physically grounded cinema prompt **and** tunes 6 inference-time local detail weights (attention strength, Stage-2 steps, DFR micro-detail, 35mm film grain, warmth, contrast) with **zero LoRA contamination**. Automatically shuts down & verifies GPU VRAM drain before rendering so 8G/12G GPUs never collide.
- **Native 48 kHz Audio + Soft-Optical FlashVSR + 7-Gate Zero-GPU QC**: Synchronized dialogue/ambient audio mastered to broadcast EBU R128 (`-16 / -22 LUFS`), BT.709 16:9 H.264 output, our soft-optical tanh FlashVSR 1080p/2K upscaler (eliminating raw VSR over-sharpening), and a 2-second 7-Gate automated QC inspector.
- **Global & China Dual-Mode One-Click Setup**: Auto-detects network latency — direct official PyTorch / HuggingFace / GitHub overseas, or fast **NJU/Aliyun PyTorch + Tsinghua PyPI + `hf-mirror.com` (8-thread Range resume) + ModelScope + `gh-proxy.com`** in China. Auto-bilingual `EN / 中文` DeepSeek-style minimalist dark UI.

> [!IMPORTANT]
> ### AS-IS Open-Source Policy & Coding Agent Self-Service
> 1. **Released AS-IS**: Shared as an open engineering reference with **no 1-on-1 installation support or beta troubleshooting**.
> 2. **Use `AGENTS.md` with Your Coding Agent**: Hand this repository + any local error traceback to your Coding Agent (DeepSeek Harness, Claude Code, Cursor, Antigravity, Codex) — [`AGENTS.md`](AGENTS.md) contains the full install, 8G/12G/16G tuning, and troubleshooting runbook.
> 3. **Issues Require `compat_report.json`**: Run `run_adapter.bat` / `./run_adapter.sh` and attach `compat_report.json` when reporting bugs or sharing RTX 30/40/50 benchmark results.

---

## 1. Comparison: Official 22B Base vs NVFP4 vs CinemaCore Pure W4A8

| Dimension | Official LTX-2.5 22B (BF16 / INT8) | Typical NVFP4 (FP4) Builds | **CinemaCore Pure Distilled W4A8 Plan B+** |
| :--- | :--- | :--- | :--- |
| **Checkpoint Size** | ~44 GB (BF16) / 18.15 GiB (INT8) | ~12–13 GB (Blackwell-only) | **13.4 GiB** (396 lossless INT8 ConvRot + 948 W4A8) |
| **GPU Architecture Reach** | RTX 30/40/50 (heavy VRAM/RAM) | **RTX 50 (`sm_120`) ONLY** | **RTX 30 / 40 / 50 (`sm >= 80`)** |
| **8 GB VRAM Support** | Prone to OOM in text projection / VAE | Not supported on 8G RTX 30/40 | **Supported** (4.31 GiB sequential text pool + `512px/48f` NAD) |
| **5s 720p Speed (12 GB GPU)** | ~6–9 min (heavy PCIe offload stalls) | Fast on 5090; tight on 12G WDDM | **~2.6–3.1 min (Real-Machine Verified)** |
| **Skin & Optical Realism** | Good, slow; default VSR over-sharpens | Aggressive FP4 dynamic range loss | **0 LoRA**, dry-matte skin + soft-optical FlashVSR + 6 detail weights |
| **Reproducibility** | Official upstream weights | Private vendor kernels / baked merges | **100% Open** streaming INT8 -> W4A8 quantizer (`surgery/`) |

---

## 2. Visual Comparisons & Real-Machine Showcase (`v1.3.0` Release)

### A. 1080p Super-Resolution 3-Way 1:1 Crop Comparison (Lanczos vs Raw FlashVSR vs CinemaCore Soft-Optical)
![1080p 3-Way Upscale Comparison](docs/media/vsr_3way_compare.jpg)

### B. AI Director Bounded Local Detail Weights — Same-Seed A/B (Zero LoRA)
![AI Director Local Detail Weights A/B Comparison](docs/media/weight_ab_compare.jpg)

### C. Minimalist Dark Studio v1.3 Workbench (Auto Bilingual `EN / 中文` + Live Strategy Switch)
![CinemaCore Studio v1.3 Minimalist Dark UI](docs/media/studio_ui_preview.png)

### D. 8 Verified HD Demo Videos (Full 48 kHz Broadcast Audio in Release `v1.3.0`)

> To keep `git clone` instant (~1.8 MiB), all **8 full-bitrate HD MP4s** (BT.709 + 48 kHz stereo audio) are hosted as permanent **`v1.3.0` Release assets**:

| # | Demo Video (Click to Watch / Download `v1.3.0` Original) | Spec / Runtime (12G Verified) | Highlights & 7-Gate QC Telemetry |
| :-: | :--- | :--- | :--- |
| 1 | [demo_01_e2e_director_dialogue_5s_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v1.3.0/demo_01_e2e_director_dialogue_5s_720p.mp4) (2.52 MB) | 5s · 720p 24fps · 187.6s core | Full OSS E2E: AI Director -> `4,974 MiB` VRAM mutex -> **7/7 QC PASS (`-16.0 LUFS`, `spec=1.23%`)** |
| 2 | [demo_02_lipsync_flashvsr_soft_5s_1080p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v1.3.0/demo_02_lipsync_flashvsr_soft_5s_1080p.mp4) (8.62 MB) | 5s · 1080p 24fps · FlashVSR 1.5× | Soft-optical neural upscale + natural lip-sync dialogue, **QC PASS (`BT.709`, `-16 LUFS`)** |
| 3 | [demo_03_weight_ab_portrait_default_vs_softfilm_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v1.3.0/demo_03_weight_ab_portrait_default_vs_softfilm_720p.mp4) (0.79 MB) | Side-by-Side A/B · Same Seed | Director SoftFilm weights: **-46% specular glare**, dry-matte 35mm warm film look |
| 4 | [demo_04_weight_ab_macro_default_vs_crisp_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v1.3.0/demo_04_weight_ab_macro_default_vs_crisp_720p.mp4) (2.84 MB) | Side-by-Side A/B · Same Seed | Director Crisp Macro weights (`attn=1.10 / S2=4 / DFR=0.04`): sharper droplet micro-contrast |
| 5 | [demo_05_night_walk_10s_single_window_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v1.3.0/demo_05_night_walk_10s_single_window_720p.mp4) (6.09 MB) | 10s · Single-Window 0-Seam | Dynamic practical streetlamp light gliding across shoulders & matte face |
| 6 | [demo_06_portrait_native_nad_5s_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v1.3.0/demo_06_portrait_native_nad_5s_720p.mp4) (1.37 MB) | 5s · 720p 24fps · Native NAD | Fast Pure Distilled W4A8 + Native NAD baseline (~3.1 min on 12G) |
| 7 | [demo_07_upscale_3way_lanczos_vs_rawvsr_vs_softvsr_1080p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v1.3.0/demo_07_upscale_3way_lanczos_vs_rawvsr_vs_softvsr_1080p.mp4) (4.17 MB) | 1:1 Center Crop · 3-Way 1080p | Direct visual proof: Traditional Lanczos (soft) vs Raw FlashVSR (harsh) vs **CinemaCore Soft-Optical** |
| 8 | [demo_08_portrait_balanced_daylight_5s_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v1.3.0/demo_08_portrait_balanced_daylight_5s_720p.mp4) (1.35 MB) | 5s · 720p 24fps · 2.5:1 Daylight | Balanced window daylight fill, zero crushed blacks, zero plastic gloss |

---

## 3. 3-Axis Hardware Adaptation Matrix (VRAM × RAM × Strategy)

> **Hard Compute Capability Floor (`sm >= 80`)**: Native `comfy_kitchen` `w4a8_int8_linear` requires **`min_compute_capability = (8, 0)` (Ampere / RTX 30+)**. **RTX 20-series (`sm_75`, Turing — including RTX 2080 Ti 11 GB) and GTX 16-series are rejected early** by the adapter before any download.

| VRAM Tier | Target GPUs | System RAM (`mmgp_profile`) | Strategy (`quality` / `balanced` / `speed`) | Native Canvas & VAE | Default Delivery | Est. 5s 24fps Time | Text Pool Mode | AI Director & Mutex |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`tier_8g`** | RTX 3070 / 4060 / 4070 8G (`sm_80+`) | 16G -> Profile 5 (`4200 MB`)<br>32G+ -> Profile 4 (`4500 MB`) | **Quality**<br>**Balanced** (default)<br>**Speed** | `1024×576` NAD<br>`896×512` NAD<br>`896×512` Fast | `1080p_flashvsr`<br>`720p_16x9`<br>`720p_16x9` | ~6.5–8.5 min (est.)<br>~4.2–5.4 min (est.)<br>~2.8–3.8 min (est.) | **Sequential (`4.31 GiB` verified)** | 16G RAM: Qwen3-4B<br>32G RAM: Qwen3-8B (`-ngl 24`)<br>Strict VRAM mutex |
| **`tier_12g`** | RTX 3060 12G / 4070 12G / **5070 Ti 12G** | 16G -> Profile 5 (`7500 MB`)<br>32G+ -> Profile 2 (`7800 MB`) | **Quality**<br>**Balanced** (default)<br>**Speed** | `1280×704` NAD<br>`1280×704` NAD<br>`1024×576` Fast | `1080p_flashvsr`<br>`720p_16x9`<br>`720p_16x9` | **~4.8–5.5 min (verified)**<br>**~2.6–3.1 min (verified)**<br>~1.4–1.8 min (est.) | Parallel (`6.20 GiB`) | Qwen3-8B (`-ngl 999`)<br>Strict VRAM mutex |
| **`tier_16g`** | RTX 4080 / 5070 Ti 16G / 4090 / 5090 | 16G -> Profile 5 (`11500 MB`)<br>32G+ -> Profile 2 (`12000–15000 MB`) | **Quality**<br>**Balanced** (default)<br>**Speed** | `1280×704` NAD<br>`1280×704` NAD<br>`1024×576` Fast | `1080p_flashvsr`<br>`720p_16x9`<br>`720p_16x9` | ~3.2–3.8 min (est.)<br>~1.8–2.2 min (est.)<br>~1.1–1.4 min (est.) | Parallel (`6.20 GiB`) | Qwen3-8B (`-ngl 999`)<br>Strict VRAM mutex |

> **Verification Transparency**:
> - **`tier_12g` (RTX 5070 Ti 12 GB + 16 GB RAM)** is real-machine end-to-end verified (AI Director expand -> VRAM mutex release -> Pure Distilled W4A8 render -> BT.709 broadcast master -> 7-Gate QC PASS).
> - **`tier_8g` Sequential Text Projection (`text_pool_sequential=True`)** is real-GPU verified (`6.20 GiB -> 4.31 GiB`, `max_abs_diff = 0.000000`, zero device mismatch).
> - **`tier_8g` / `tier_16g` full-render timings and RTX 30/40 series compatibility** are architectural projections based on kernel source (`min_compute_capability=(8, 0)`) and VRAM profiling. Community benchmark reports with `compat_report.json` are warmly welcome!

---

## 4. Quick Start (ASCII-Only Install Path · >= 60 GiB Free Disk Recommended)

### Step 1: Hardware Check (Zero Dependencies, 3 Seconds)
- **Windows**: Double-click [`run_adapter.bat`](run_adapter.bat)
- **Linux / WSL2**: Run `./run_adapter.sh`

### Step 2: One-Click Isolated `.venv` Setup & Launch
- **Windows**: Double-click [`setup_and_launch.bat`](setup_and_launch.bat)
- **Linux / WSL2**: Run `./setup_and_launch.sh`

CLI examples (auto-routes official HuggingFace/PyTorch overseas or fast domestic mirrors in China):

```bash
# Dry-run to inspect the full hardware & mirror plan without touching disk
python tools/auto_setup.py --strategy balanced --dry-run

# Overseas official sources + auto-delete source INT8 after verified W4A8 quantization
python tools/auto_setup.py --source huggingface --remove-src-after-convert

# China domestic mirrors (NJU/Aliyun PyTorch + Tsinghua PyPI + 8-thread hf-mirror + ModelScope)
python tools/auto_setup.py --source modelscope --workers 8 --remove-src-after-convert
```

### Step 3: Daily Launch
- **Windows**: Double-click [`start_cinemacore.bat`](start_cinemacore.bat) (`http://127.0.0.1:8199/`)
- **Linux / WSL2**: Run `./start_cinemacore.sh`

---

## 5. Repository Structure & License

```text
CinemaCore-Studio/
├── adapter/                  # Zero-dependency 3-axis hardware & strategy adapter
├── apps/                     # Bilingual Studio v1.3 Web UI, CLI renderer, FlashVSR CLI, AI Director bridge
├── configs/                  # engine.example.yaml & verified models_manifest.json
├── core/                     # Portable env, 8G sequential text pool, LTX-2.5 engine, mastering & 7-Gate QC
├── docs/                     # Visual showcase assets (docs/media/) & CI workflow template
├── plugins/                  # FlashVSR+ soft-optical upscale & CIE-LAB continuity pipeline
├── surgery/                  # Zero-mmap streaming INT8 -> Plan B+ W4A8 quantizer (--remove-src)
├── tools/                    # One-click auto_setup, pinned runtime fetcher, 8-thread downloader, hygiene gate
├── tests/                    # 11-case hardware adapter tests, Gate1 tests & offline industrial CI
├── setup_and_launch.bat/.sh  # One-click setup & launch
├── run_adapter.bat/.sh       # Standalone hardware compatibility check & strategy picker
├── start_cinemacore.bat/.sh  # Daily Studio v1.3 launcher
├── AGENTS.md                 # Coding Agent troubleshooting & 8G/12G/16G tuning runbook
├── README_ZH.md              # 简体中文完整文档
├── THIRD_PARTY_NOTICES.md    # Upstream runtime & model attributions
└── LICENSE                   # Apache-2.0
```

Source code is licensed under [Apache License 2.0](LICENSE). Third-party runtimes and upstream weights remain under their respective licenses — see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
