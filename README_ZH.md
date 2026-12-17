# CinemaCore Studio v1.3

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

> **消费级显卡（8GB / 12GB / 16GB+ VRAM，RTX 30 / 40 / 50 系）全自动硬件适配的 LTX-2.5 22B 纯净蒸馏 W4A8 音视频工业级生产工作台**
>
> **Portable, Self-Adapting Local Cinema Production Workbench for LTX-2.5 22B Pure Distilled W4A8 + Native NAD + Bounded Local Detail Weights + Isolated AI Director**

![CinemaCore Studio v1.3 Real-Machine Verified Showcase](docs/media/showcase_grid.jpg)

---

> [!IMPORTANT]
> ### 开源边界与免责声明（请先阅读 / Please Read First）
> 1. **按现状开源（AS-IS）**：本项目按个人工程实践现状开源，**不组织大规模公测，不提供一对一环境配置答疑与售后排错**。
> 2. **善用 Coding Agent 自助排错**：根目录已内置面向 Coding Agent 的完整装机与排错手册 [`AGENTS.md`](AGENTS.md)。如在部署、驱动、CUDA 或虚拟环境阶段遇到任何报错，请直接将本仓库与报错日志交给你的本地 Coding Agent（如 DeepSeek Harness、Claude Code、Cursor、Antigravity 等）读取 `AGENTS.md` 自动定位并修复。
> 3. **提 Issue 硬门槛**：提交硬件兼容性或运行缺陷 Issue 时，**必须先运行 `run_adapter.bat` / `./run_adapter.sh` 并在 Issue 中附带生成的 `compat_report.json`**，未附带硬件体检报告的环境类 Issue 将直接关闭。

---

## 一、核心特性与工程亮点

- **纯净蒸馏 W4A8 Plan B+ 底座（0 LoRA 污染）**：396 层敏感层（全部 Attention + Block 42–47 Video FF）无损保留 INT8 ConvRot + 948 层 `asym_w4a8_int8`（`group_size=16, convrot=256`），确定性 `8+3 Euler`、`CFG=1.0`、Native NAD 解码，彻底摆脱塑料油腻感与 LoRA 伪影。
- **三轴独立硬件与策略适配器（`adapter/cinemacore_adapter.py`）**：零第三方依赖，可脱离工作台独立运行，按 **显存档位（8G / 12G / 16G+，严格拦截 `< sm_80`） × 系统内存（16G / 32G+） × 用户策略（画质优先 / 均衡默认 / 速度优先）** 自动计算全部运行参数、输出可视化中文 HTML 体检报告与 `configs/engine.yaml`，并支持在 Studio Web UI 顶栏**实时热切换策略**。
- **8GB 显存专项防爆显存机制**：
  - `core/text_pool.py` 内置 **8G 串行投影模式（`text_pool_sequential=True`）**：将 Gemma4 之后的 `projection -> video_connector -> audio_connector` 拆分为严格串行单模块上卡，真机实测将 Micro-phase 2 峰值显存从 `6.20 GiB` 硬压降至 **`4.31 GiB`**（下降 `1.89 GiB / -30.5%`，且 `v_context` / `a_context` 数值与并行模式逐比特一致，`max_abs_diff = 0.000000`）。
  - Native NAD 自动切换 `512px / 48f` 低显存平铺阶梯，FlashVSR 超分自动收紧至 `48f` 分块。
- **AI 导演（端口 8089）与视频引擎严格显存互斥**：内置本地 `llama-server` 导演桥接（输出中文导演笔记 + 英文实拍提示词 + 6 维有界局部细节权重），在触发任何 LTX-2.5 渲染或 FlashVSR 超分前通过 `stop_director_and_wait_vram_free()` 强制关闭端口 8089 并轮询 `nvidia-smi` 确认显存清场，杜绝 8G/12G 显存冲突。
- **一键隔离虚拟环境 + 全链路国内镜像 + 8 线程并发下载**：`tools/auto_setup.py` 自动创建项目内 `.venv`、将全部缓存锁死在 `<repo>/cache/`、按显卡代际自动匹配 PyTorch CUDA（RTX 50 -> `cu128`；RTX 30/40 -> `cu124`）、精确锁定上游依赖版本与 Commit Hash（拒绝浮动 `main`）。国内校园网/宽带环境下**一切下载默认走实测可用国内镜像**：
  - **PyTorch CUDA 轮子**：南京大学教育网镜像 `mirrors.nju.edu.cn` + 阿里云镜像 `mirrors.aliyun.com`；
  - **PyPI 依赖**：清华 TUNA `pypi.tuna.tsinghua.edu.cn`；
  - **LTX-2.5 & FlashVSR 权重**：`hf-mirror.com`（8 线程 HTTP Range 并发分段 + 断点续传）；
  - **Qwen3 AI 导演权重**：魔搭 `modelscope.cn`（~150ms 直连）；
  - **GitHub 锁定代码包 & `posi_prompt.pth`**：`gh-proxy.com` 加速优先 + GitHub 回退。
- **广电母版封装与 7 门零显存自动质检**：原生 48kHz 音频两遍线性 EBU R128 响度归一化（对白 `-16 LUFS` / 环境 `-22 LUFS`）、标准 16:9 Rec.709 输出 + 2 秒零显存 7 门自动化质检（分辨率/色域/响度/24fps 时序抖动/曝光反光/模糊尖刺）。

---

## 二、实机成片画廊与界面预览（v1.3.0 Release 原片直达）

### 1. AI 导演局部细节权重同 Seed A/B 对比（0 LoRA）
![AI Director Local Detail Weights A/B Comparison](docs/media/weight_ab_compare.jpg)

### 2. CinemaCore Studio v1.3 极简工作台界面
![CinemaCore Studio v1.3 Minimalist Dark UI](docs/media/studio_ui_preview.png)

### 3. 精选 6 条真机验收高清成片（含 48kHz 广电音轨）

> 为保持 `git clone` 极速轻量（仓库源码仅 ~1.3 MiB），全部 6 条完整高清 MP4（共 22.5 MB，均带 BT.709 广电封装与 48kHz 立体声音轨）均已随 **`v1.3.0` Release 附件**完整发布，点击下方链接即可观看/下载原片：

| # | 演示视频（点击播放/下载 `v1.3.0` 原片） | 规格 / 耗时（RTX 5070 Ti 12G 实测） | 亮点与 7 门 QC 数据 |
| :-: | :--- | :--- | :--- |
| 1 | [demo_01_e2e_director_dialogue_5s_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v1.3.0/demo_01_e2e_director_dialogue_5s_720p.mp4) (2.52 MB) | 5s · 1280×720 24fps · 渲染核心 187.6s | 开源目录全链路 E2E：AI 导演扩写 -> 显存互斥释放 `4,974 MiB` -> **7/7 QC PASS (`-16.0 LUFS`, `spec=1.23%`)** |
| 2 | [demo_02_lipsync_flashvsr_soft_5s_1080p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v1.3.0/demo_02_lipsync_flashvsr_soft_5s_1080p.mp4) (8.62 MB) | 5s · 1920×1080 24fps · FlashVSR 1.5× | 柔和光学超分 + 精准自然口型对白，**QC PASS (`BT.709`, `-16 LUFS`)** |
| 3 | [demo_03_weight_ab_portrait_default_vs_softfilm_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v1.3.0/demo_03_weight_ab_portrait_default_vs_softfilm_720p.mp4) (0.79 MB) | 左右分屏 A/B 对比 · 同 Seed | AI 导演联动 SoftFilm 局部权重：油光反光下降 **46%**，呈现自然 35mm 干爽暖胶片感 |
| 4 | [demo_04_weight_ab_macro_default_vs_crisp_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v1.3.0/demo_04_weight_ab_macro_default_vs_crisp_720p.mp4) (2.84 MB) | 左右分屏 A/B 对比 · 同 Seed | AI 导演联动 Crisp Macro 权重（`attn=1.10 / S2=4 / DFR=0.04`）：微距水滴边缘锐度显著增强 |
| 5 | [demo_05_night_walk_10s_single_window_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v1.3.0/demo_05_night_walk_10s_single_window_720p.mp4) (6.09 MB) | 10s · 单窗 0 切点 · 1280×720 24fps | 夜间动态街灯光影自然扫过肩颈与面部，干爽雾面人像无贴图感 |
| 6 | [demo_06_portrait_native_nad_5s_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v1.3.0/demo_06_portrait_native_nad_5s_720p.mp4) (1.37 MB) | 5s · 1280×720 24fps · 原生直出 | 纯净蒸馏 W4A8 + Native NAD 极速直出基准对照 |

---

## 三、W4A8 Plan B+ 与 NVFP4 方案工程对比

| 对比维度 | CinemaCore Pure Distilled W4A8 Plan B+ | 常见 NVFP4 (FP4) 量化方案 |
| :--- | :--- | :--- |
| **显卡架构覆盖** | **RTX 30 / 40 / 50 全系 (`sm >= 80`)**，消费级普及度最高 | 强依赖 Blackwell (`sm_120`, RTX 50 系专属)，RTX 30/40 无原生加速 |
| **8G / 12G 显存可行性** | **8G / 12G / 16G 全档位支持**（MMGP 4.4.0 分层流式卸载 + 8G 串行投影） | 仅适配 RTX 50 系高显存或易触发 WDDM 隐式系统内存溢出卡死 |
| **敏感层精度保护** | 396 层 Attention 与末端 FF 保持 INT8 ConvRot，948 层 W4A8 + Hadamard-256 旋转 | 全量 FP4 动态范围压缩更激进，人像暗部/高频肌理易出现色带或油感 |
| **LoRA / 细节控制** | **0 LoRA 污染**，支持推理期 6 维有界局部细节权重 + AI 导演精准联动 | 往往绑定额外加速/风格 LoRA，易产生固定画面套路 |
| **生态与复用性** | 100% 开源可控的本地 INT8 -> W4A8 无损转换流水线（`surgery/`） | 高度依赖厂商私有编译内核与预打包权重 |

---

## 四、三轴硬件适配矩阵（VRAM × RAM × 策略）

> **硬性算力门禁**：底层 `comfy_kitchen` 的 `w4a8_int8_linear` CUDA/Triton 算子最低要求 **`sm_80`（Ampere / RTX 30 系起）**。**RTX 20 系（Turing `sm_75`，含 RTX 2080 Ti 11G）与 GTX 16 系将被适配器第一时间拦截**，避免白白下载 40GB 模型后算子报错崩溃。

| 显存档位 | 适用显卡 | 系统内存策略 (`mmgp_profile`) | 推荐策略 (`quality` / `balanced` / `speed`) | 原生分辨率 & VAE | 默认交付 | 5s 24fps 预计耗时 | 文本编码模式 | AI 导演模型 & 互斥 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`tier_8g`** | RTX 3070/4060/4070 8G (`sm_80+`) | 16G -> Profile 5 (`4200 MB`)<br>32G+ -> Profile 4 (`4500 MB`) | **Quality**：画质优先<br>**Balanced**（默认）<br>**Speed**：极速草稿 | `1024×576` NAD<br>`896×512` NAD<br>`896×512` Fast | `1080p_flashvsr`<br>`720p_16x9`<br>`720p_16x9` | ~6.5–8.5 min (推算)<br>~4.2–5.4 min (推算)<br>~2.8–3.8 min (推算) | **串行投影 (`4.31 GiB` 实测)** | 16G RAM: Qwen3-4B<br>32G RAM: Qwen3-8B (`-ngl 24`)<br>渲染前强制停服清场 |
| **`tier_12g`** | RTX 3060 12G / 4070 12G / **5070 Ti 12G** | 16G -> Profile 5 (`7500 MB`)<br>32G+ -> Profile 2 (`7800 MB`) | **Quality**：画质优先<br>**Balanced**（默认）<br>**Speed**：极速草稿 | `1280×704` NAD<br>`1280×704` NAD<br>`1024×576` Fast | `1080p_flashvsr`<br>`720p_16x9`<br>`720p_16x9` | **~4.8–5.5 min (实测)**<br>**~2.6–3.1 min (实测)**<br>~1.4–1.8 min (推算) | 并行加载 (`~6.2 GiB`) | Qwen3-8B (`-ngl 999`)<br>渲染前强制停服清场 |
| **`tier_16g`** | RTX 4080 / 5070 Ti 16G / 4090 / 5090 | 16G -> Profile 5 (`11500 MB`)<br>32G+ -> Profile 2 (`12000–15000 MB`) | **Quality**：画质优先<br>**Balanced**（默认）<br>**Speed**：极速草稿 | `1280×704` NAD<br>`1280×704` NAD<br>`1024×576` Fast | `1080p_flashvsr`<br>`720p_16x9`<br>`720p_16x9` | ~3.2–3.8 min (推算)<br>~1.8–2.2 min (推算)<br>~1.1–1.4 min (推算) | 并行加载 (`~6.2 GiB`) | Qwen3-8B (`-ngl 999`)<br>渲染前强制停服清场 |

> **实测与推算透明声明**：
> - **`tier_12g`（RTX 5070 Ti 12GB + 16GB RAM）** 为真机全流程端到端实测黄金基准（含 AI 导演扩写 -> 显存互斥清场 -> 纯净蒸馏 W4A8 渲染 -> 广电母版封装 -> 7 门 QC 全过）。
> - **`tier_8g` 的 8G 串行投影代码（`text_pool_sequential=True`）** 已在真机 GPU 上强开实跑验证（零设备不匹配错误、Micro-phase 2 峰值显存实测从 `6.20 GiB` 压降至 **`4.31 GiB`**、与并行模式数值逐比特一致 `max_abs_diff = 0.000000`）。
> - **`tier_8g` / `tier_16g` 的整片耗时与 RTX 30 / 40 系兼容性** 为基于算子源码（`min_compute_capability=(8, 0)`）与显存剖析的架构推算，欢迎对应硬件用户提交 `compat_report.json` 实测数据！

---

## 五、快速上手（纯英文路径安装，推荐 50–60 GiB 空闲磁盘）

### 1. 先跑独立适配器体检（零依赖、不改系统、3 秒出结果）

- **Windows**：双击根目录 [`run_adapter.bat`](run_adapter.bat)
- **Linux / WSL2**：运行 `./run_adapter.sh`

适配器将自动检测 GPU 架构、显存、内存、剩余磁盘空间（默认下载官方 INT8 并本地无损转量化 W4A8 需 `>= 60 GiB`，支持转换校验后自动删源省空间；若自备成品 W4A8 镜像直下则需 `>= 50 GiB`）、FFmpeg 与国内镜像测速，交互式选择策略并生成可视化 `compat_report.html` 与 `compat_report.json`。

### 2. 一键创建隔离虚拟环境并启动 Studio v1.3

- **Windows**：双击 [`setup_and_launch.bat`](setup_and_launch.bat)
- **Linux / WSL2**：运行 `./setup_and_launch.sh`

也可按需命令行精细控制（国内网络默认自动测速优先走 ModelScope / `hf-mirror.com` / 清华 PyPI）：

```bash
# 干跑查看全流程计划（不改动磁盘）
python tools/auto_setup.py --strategy balanced --dry-run

# 指定速度优先 + 跳过 FlashVSR 超分权重
python tools/auto_setup.py --strategy speed --source modelscope --skip-vsr

# 下载官方 INT8 并本地转换为纯净 W4A8，校验通过后自动删除源 INT8 省空间
python tools/auto_setup.py --mode convert_int8 --remove-src-after-convert
```

### 3. 日常启动工作台

- **Windows**：双击 [`start_cinemacore.bat`](start_cinemacore.bat)（自动在 `http://127.0.0.1:8199/` 打开独立桌面窗口）
- **Linux / WSL2**：运行 `./start_cinemacore.sh`

在 Studio UI 顶栏可随时通过策略下拉菜单实时切换 **画质优先 / 均衡默认 / 速度优先**（调用 `POST /api/strategy` 即时更新 `configs/engine.yaml`）。

---

## 六、目录结构

```text
CinemaCore-OpenSource/
├── adapter/                  # 零依赖独立三轴硬件/策略适配器 (cinemacore_adapter.py)
├── apps/                     # Studio v1.3 Web 工作台、CLI 渲染器、FlashVSR 超分 CLI、AI 导演桥接
├── configs/                  # engine.example.yaml 模板与国内外模型清单 (models_manifest.json)
├── core/                     # 便携环境引导、8G 串行文本编码池、LTX-2.5 采样引擎、广电母版总线、7 门 QC
├── plugins/                  # FlashVSR+ 柔和光学超分、CIE-LAB 镜头衔接与色彩管线
├── surgery/                  # 零 mmap 流式 INT8 -> Plan B+ W4A8 量化转换器（支持 --remove-src）
├── tools/                    # 一键部署、锁版本运行时拉取器、多镜像模型下载器、发布卫生门禁
├── tests/                    # 10 场景硬件适配单测、Gate1 单测、工业级离线 CI 套件
├── setup_and_launch.bat/.sh  # 一键环境构建 + 模型下载 + 启动
├── run_adapter.bat/.sh       # 独立硬件体检与策略选择器
├── start_cinemacore.bat/.sh  # 日常启动 Studio v1.3
├── AGENTS.md                 # 面向 Coding Agent 的装机、排错与 8G/12G/16G 调优指南
├── THIRD_PARTY_NOTICES.md    # 第三方开源组件与上游模型致谢
└── LICENSE                   # Apache-2.0
```

---

## 七、开源协议与致谢

本项目代码采用 [Apache License 2.0](LICENSE) 协议开源。完整第三方运行库与模型权重许可请见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
