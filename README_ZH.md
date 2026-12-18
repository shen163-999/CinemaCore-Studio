<div align="center">

# CinemaCore Studio v1.3

**8GB / 12GB / 16GB+ 消费级显卡全自动适配的 LTX-2.5 22B 音视频电影级本地工作台**

<p>
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

<p>
  <img src="https://img.shields.io/badge/显卡要求-RTX%2030%20%2F%2040%20%2F%2050%20(sm__80%2B)-4D6BFE?style=flat-square" alt="RTX 30/40/50 sm_80+" />
  <img src="https://img.shields.io/badge/显存档位-8GB%20%7C%2012GB%20%7C%2016GB%2B-22C55E?style=flat-square" alt="VRAM 8G/12G/16G+" />
  <img src="https://img.shields.io/badge/实测速度-~3%20分钟%20%2F%205s%20720p%20(12G)-0EA5E9?style=flat-square" alt="Speed" />
  <img src="https://img.shields.io/badge/工作台-中英自动双语%20EN%20%2F%20中文-8B5CF6?style=flat-square" alt="Bilingual UI" />
  <img src="https://img.shields.io/badge/开源协议-Apache%202.0-64748B?style=flat-square" alt="Apache 2.0" />
</p>

<p>
  纯净蒸馏 <b>W4A8 Plan B+</b> · <b>零 LoRA 污染</b> · <b>原生 NAD</b> · <b>三轴独立硬件适配器</b> · <b>柔和 FlashVSR 1080p/2K</b> · <b>本地隔离 AI 导演</b>
</p>

</div>

![CinemaCore Studio v1.3 Real-Machine Verified Showcase](docs/media/showcase_grid.jpg)

---

## 30 秒看懂：硬件门槛与最实用的 5 大特色功能

- **消费级显卡直跑 22B 音视频大模型（8G / 12G / 16G+）**：专为普通笔记本/台式机打造——最低 **8GB 显存（RTX 3070/4060/4070）+ 16GB 内存**即可起跑（8G 串行投影实测将峰值显存压降至 **`4.31 GiB`**）；**12GB 显存 + 16GB 内存**（RTX 5070 Ti）全流程真机实测 **~2.6–3.1 分钟出一套 5s 720p 带 48kHz 原声成片**；严格提前拦截不支持的 `< sm_80`（RTX 20 系），绝不白下几十 GB 权重。
- **傻瓜式三轴自适配 + 顶栏热切策略**：双击 `run_adapter.bat` 3 秒自动体检 **显存 × 系统内存 × 用户策略（画质优先 / 均衡默认 / 速度优先）**，生成可视化诊断页与便携 `engine.yaml`，工作台顶栏随时一键切换，零手动调参。
- **说人话的本地 AI 导演 + 局部细节权重联动**：直接输一句中文/英文画面想法，本地隔离 `Qwen3-4B/8B` 导演（`:8089`）自动扩写忠实英文实拍词，并**联动微调 6 维推理期局部细节权重**（注意力强度、Stage-2 步数、DFR 细节、35mm 微粒、色温、反差），0 LoRA 污染；渲染或超分前强制停服并验证显存清场，8G/12G 零撞车。
- **柔和光学 FlashVSR 1080p/2K + 广电直出 + 7 门零显存 QC**：原生 48kHz 音轨两遍线性 EBU R128（对白 `-16 LUFS` / 氛围 `-22 LUFS`）、BT.709 16:9 封装、独家 tanh 柔和光学混合 FlashVSR（彻底根治原版超分过锐发硬发诡异）以及 2 秒自动 7 门质检。
- **海内外智能镜像 + 8 线程并发断点续传**：国内校园网/宽带环境下**一切下载自动走实测国内镜像**（南大+阿里云 PyTorch、清华 PyPI、`hf-mirror.com` 8 线程分段、魔搭 Qwen3、`gh-proxy.com`）；海外网络自动直连官方源；内置 DeepSeek 极简暗色双语 UI（`EN / 中文` 自动识别与一键切换）。

> [!IMPORTANT]
> ### 开源边界与免责声明（请先阅读）
> 1. **按现状开源（AS-IS）**：本项目按个人工程实践现状开源，**不做大规模公测，不提供一对一环境配置答疑与售后排错**。
> 2. **善用 Coding Agent + `AGENTS.md` 自助排错**：根目录已内置面向 DeepSeek Harness / Claude Code / Cursor / Antigravity 等 Coding Agent 的装机、调优与排错手册 [`AGENTS.md`](AGENTS.md)，遇到任何环境报错直接交给你的 Coding Agent 读取自修即可。
> 3. **提 Issue 必须附带 `compat_report.json`**：请先运行 `run_adapter.bat` / `./run_adapter.sh` 并附上 `compat_report.json`，欢迎 RTX 30 / 40 / 50 与 8G / 16G 用户提交实测反馈！

---

## 一、官方原版 22B vs NVFP4 vs CinemaCore 纯净 W4A8 三方对比

| 对比维度 | 官方原版 LTX-2.5 22B (BF16 / INT8) | 常见 NVFP4 (FP4) 方案 | **CinemaCore Pure Distilled W4A8 Plan B+** |
| :--- | :--- | :--- | :--- |
| **模型体积** | ~44 GB (BF16) / 18.15 GiB (INT8) | ~12–13 GB（仅 Blackwell） | **13.4 GiB**（396 层无损 INT8 ConvRot + 948 层 W4A8） |
| **显卡架构覆盖** | RTX 30/40/50（显存/内存吃紧） | **仅 RTX 50 (`sm_120`)**，30/40 无加速 | **RTX 30 / 40 / 50 全系 (`sm >= 80`)** |
| **8GB 显存可行性** | 文本投影（6.2G）与 VAE 极易爆显存 | 8G 30/40 系不支持 | **完整适配**（4.31 GiB 串行投影 + `512px/48f` NAD） |
| **12GB 卡 5s 720p 耗时** | ~6–9 分钟（频繁 PCIe 换入换出） | 5090 快，12G 易触发 WDDM 溢出卡顿 | **~2.6–3.1 分钟（真机全流程实测）** |
| **肤质观感与细节控制** | 原版直出偏软，原版超分偏锐发诡异 | 全局 FP4 动态范围压缩易出塑料油光 | **0 LoRA**、干爽雾面肌理 + 柔和光学 FlashVSR + 6 维局部权重 |
| **开源可复现性** | 依赖大显存直接加载官方原版 | 依赖私有预打包权重与封闭内核 | **100% 开源**流式零 mmap INT8 -> W4A8 转换器（`surgery/`） |

---

## 二、硬核视觉对比与实机成片画廊（`v1.3.0` Release 完整原片）

### 1. 1080p 超分三方 1:1 局部放大对比（传统 Lanczos vs 原版过锐 FlashVSR vs CinemaCore 柔和光学）
![1080p 3-Way Upscale Comparison](docs/media/vsr_3way_compare.jpg)

### 2. AI 导演局部细节权重同 Seed A/B 对比（0 LoRA）
![AI Director Local Detail Weights A/B Comparison](docs/media/weight_ab_compare.jpg)

### 3. DeepSeek 极简暗色双语工作台界面（顶栏热切策略 + 一键 `EN / 中文`）
![CinemaCore Studio v1.3 Minimalist Dark UI](docs/media/studio_ui_preview.png)

### 4. 精选 8 条真机验收高清成片（含 48kHz 广电音轨）

> 为保持 `git clone` 秒拉轻量（仓库总计仅 ~1.8 MiB），全部 **8 条完整高清 MP4**（BT.709 + 48kHz 立体声）均托管于 **`v1.3.0` GitHub Release**：

| # | 演示视频（点击观看/下载 `v1.3.0` 原片） | 规格 / 耗时（RTX 5070 Ti 12G 实测） | 亮点与 7 门 QC 数据 |
| :-: | :--- | :--- | :--- |
| 1 | [demo_01_e2e_director_dialogue_5s_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v1.3.0/demo_01_e2e_director_dialogue_5s_720p.mp4) (2.52 MB) | 5s · 720p 24fps · 渲染核心 187.6s | 开源目录全链路 E2E：AI 导演扩写 -> 显存互斥释放 `4,974 MiB` -> **7/7 QC PASS (`-16.0 LUFS`, `spec=1.23%`)** |
| 2 | [demo_02_lipsync_flashvsr_soft_5s_1080p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v1.3.0/demo_02_lipsync_flashvsr_soft_5s_1080p.mp4) (8.62 MB) | 5s · 1080p 24fps · FlashVSR 1.5× | 柔和光学超分 + 精准自然口型对白，**QC PASS (`BT.709`, `-16 LUFS`)** |
| 3 | [demo_03_weight_ab_portrait_default_vs_softfilm_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v1.3.0/demo_03_weight_ab_portrait_default_vs_softfilm_720p.mp4) (0.79 MB) | 左右分屏 A/B 对比 · 同 Seed | AI 导演联动 SoftFilm 局部权重：油光反光下降 **46%**，35mm 干爽暖胶片感 |
| 4 | [demo_04_weight_ab_macro_default_vs_crisp_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v1.3.0/demo_04_weight_ab_macro_default_vs_crisp_720p.mp4) (2.84 MB) | 左右分屏 A/B 对比 · 同 Seed | AI 导演联动 Crisp Macro 权重（`attn=1.10 / S2=4 / DFR=0.04`）：微距水滴边缘锐度显著增强 |
| 5 | [demo_05_night_walk_10s_single_window_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v1.3.0/demo_05_night_walk_10s_single_window_720p.mp4) (6.09 MB) | 10s · 单窗 0 切点 · 720p 24fps | 夜间动态街灯光影自然扫过肩颈与面部，干爽雾面人像无贴图感 |
| 6 | [demo_06_portrait_native_nad_5s_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v1.3.0/demo_06_portrait_native_nad_5s_720p.mp4) (1.37 MB) | 5s · 720p 24fps · 原生直出 | 纯净蒸馏 W4A8 + Native NAD 极速直出基准对照 |
| 7 | [demo_07_upscale_3way_lanczos_vs_rawvsr_vs_softvsr_1080p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v1.3.0/demo_07_upscale_3way_lanczos_vs_rawvsr_vs_softvsr_1080p.mp4) (4.17 MB) | 1:1 局部三列对比 · 1080p | 同源 1080p 直观三对比：传统 Lanczos 偏糊 vs 原版 FlashVSR 过锐 vs **CinemaCore 柔和光学自然锐度** |
| 8 | [demo_08_portrait_balanced_daylight_5s_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v1.3.0/demo_08_portrait_balanced_daylight_5s_720p.mp4) (1.35 MB) | 5s · 720p 24fps · 2.5:1 窗光 | 2.5:1 自然窗光干爽雾面人像，零死黑、零塑料油光 |

---

## 三、三轴硬件适配矩阵（VRAM × RAM × 策略）

> **硬性算力门禁**：底层 `comfy_kitchen` 的 `w4a8_int8_linear` 算子最低要求 **`sm_80`（Ampere / RTX 30 系起）**。**RTX 20 系（`sm_75`，含 RTX 2080 Ti 11G）与 GTX 16 系将被适配器第一时间拦截**。

| 显存档位 | 适用显卡 | 系统内存策略 (`mmgp_profile`) | 策略 (`quality` / `balanced` / `speed`) | 原生画幅 & VAE | 默认交付 | 5s 24fps 预计耗时 | 文本编码模式 | AI 导演 & 显存互斥 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`tier_8g`** | RTX 3070/4060/4070 8G (`sm_80+`) | 16G -> Profile 5 (`4200 MB`)<br>32G+ -> Profile 4 (`4500 MB`) | **Quality**：画质优先<br>**Balanced**（默认）<br>**Speed**：极速草稿 | `1024×576` NAD<br>`896×512` NAD<br>`896×512` Fast | `1080p_flashvsr`<br>`720p_16x9`<br>`720p_16x9` | ~6.5–8.5 min (推算)<br>~4.2–5.4 min (推算)<br>~2.8–3.8 min (推算) | **串行投影 (`4.31 GiB` 实测)** | 16G RAM: Qwen3-4B<br>32G RAM: Qwen3-8B (`-ngl 24`)<br>渲染前强制停服清场 |
| **`tier_12g`** | RTX 3060 12G / 4070 12G / **5070 Ti 12G** | 16G -> Profile 5 (`7500 MB`)<br>32G+ -> Profile 2 (`7800 MB`) | **Quality**：画质优先<br>**Balanced**（默认）<br>**Speed**：极速草稿 | `1280×704` NAD<br>`1280×704` NAD<br>`1024×576` Fast | `1080p_flashvsr`<br>`720p_16x9`<br>`720p_16x9` | **~4.8–5.5 min (实测)**<br>**~2.6–3.1 min (实测)**<br>~1.4–1.8 min (推算) | 并行加载 (`6.20 GiB`) | Qwen3-8B (`-ngl 999`)<br>渲染前强制停服清场 |
| **`tier_16g`** | RTX 4080 / 5070 Ti 16G / 4090 / 5090 | 16G -> Profile 5 (`11500 MB`)<br>32G+ -> Profile 2 (`12000–15000 MB`) | **Quality**：画质优先<br>**Balanced**（默认）<br>**Speed**：极速草稿 | `1280×704` NAD<br>`1280×704` NAD<br>`1024×576` Fast | `1080p_flashvsr`<br>`720p_16x9`<br>`720p_16x9` | ~3.2–3.8 min (推算)<br>~1.8–2.2 min (推算)<br>~1.1–1.4 min (推算) | 并行加载 (`6.20 GiB`) | Qwen3-8B (`-ngl 999`)<br>渲染前强制停服清场 |

> **实测与推算透明声明**：`tier_12g`（RTX 5070 Ti 12GB + 16GB RAM）为真机全流程端到端实测黄金基准；`tier_8g` 串行投影（`text_pool_sequential=True`）已在真机实测通过（`6.20 -> 4.31 GiB`, `max_abs_diff = 0.000000`）；`tier_8g` / `tier_16g` 整片耗时与 RTX 30/40 系兼容性为基于算子源码（`sm_80+`）与显存剖析的架构推算，欢迎提交 `compat_report.json` 实测反馈！

---

## 四、3 步快速上手（纯英文路径安装，建议留 60 GiB 空闲磁盘）

1. **硬件体检（零依赖、3 秒出结果）**：双击 [`run_adapter.bat`](run_adapter.bat)（Linux 运行 `./run_adapter.sh`）
2. **一键装机与启动（自动隔离 `.venv` + 全链路国内镜像 8 线程）**：双击 [`setup_and_launch.bat`](setup_and_launch.bat)（Linux 运行 `./setup_and_launch.sh`）
   ```bash
   # 干跑预览硬件方案与国内镜像路线（不改动磁盘）
   python tools/auto_setup.py --strategy balanced --dry-run

   # 国内校园网满速 8 线程安装 + 本地转换 W4A8 校验通过后自动删源 INT8 省空间
   python tools/auto_setup.py --source modelscope --workers 8 --remove-src-after-convert
   ```
3. **日常启动**：双击 [`start_cinemacore.bat`](start_cinemacore.bat)（自动打开 `http://127.0.0.1:8199/` 独立桌面窗口）。

---

## 五、开源协议与致谢

本项目代码采用 [Apache License 2.0](LICENSE) 开源；第三方运行库与上游权重协议请见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
