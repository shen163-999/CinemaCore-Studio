<div align="center">

# CinemaCore Studio v2.0 Dynamic

**11.50 GiB 第 3 层精准脱水 LTX-2.5 22B 音画一体引擎 · 全自研双流乒乓流式底座 · 8GB / 12GB / 16GB+ 消费级显卡全自动本地工作台**

<p>
  <a href="README.md">English</a> | <b>简体中文</b> | <a href="https://github.com/shen163-999/CinemaCore-Studio/tree/v1.3-archive">v1.3 旧版归档分支</a>
</p>

<p>
  <img src="https://img.shields.io/badge/显卡要求-RTX%2030%20%2F%2040%20%2F%2050%20(sm__80%2B)-4D6BFE?style=flat-square" alt="RTX 30/40/50 sm_80+" />
  <img src="https://img.shields.io/badge/显存档位-8GB%20%7C%2012GB%20%7C%2016GB%2B-22C55E?style=flat-square" alt="VRAM 8G/12G/16G+" />
  <img src="https://img.shields.io/badge/核心权重-11.50%20GiB%20W4A8%20%2B%20W8A16-D4AF6A?style=flat-square" alt="11.50 GiB" />
  <img src="https://img.shields.io/badge/8G真机实测-5.98G%20(4s)%20%7C%206.30G%20(10s)-0EA5E9?style=flat-square" alt="8GB Verified" />
  <img src="https://img.shields.io/badge/工作台-极简电影暗房%20EN%20%2F%20中文-8B5CF6?style=flat-square" alt="Bilingual UI" />
  <img src="https://img.shields.io/badge/开源协议-Apache%202.0-64748B?style=flat-square" alt="Apache 2.0" />
</p>

<p>
  <b>11.50 GiB 精准脱水 W4A8</b>（100% 保留完整 48kHz 音画）· <b>分块 W8A16 ConvRot 根治油光</b> · <b>零分配双流乒乓流式引擎</b> · <b>预判式指挥官 + 15KB Micro-MLP</b> · <b>19s 快览抽卡 &rarr; 零重跑升级原生 / 1080p / 2K 超分</b>
</p>

</div>

![CinemaCore Studio v2.0 Dynamic 真机实测画廊](docs/media/v2_showcase_grid.jpg)

---

## 30 秒看懂：v2.0 Dynamic 相比 v1.3 的 6 大硬核升级

1. **第 3 层端到端敏感度精准脱水（`13.55 GiB -> 11.50 GiB`，100% 保留完整音效）**：
   - 基于全场景两级敏感度漏斗校准（[`surgery/v2_keep_int8_108.json`](surgery/v2_keep_int8_108.json)），仅将 288 层低敏感度权重无损下放至 ConvRot W4A8，**死守最硬的 108 层精度核心 + 全部 AdaLN/Norm/头尾投影/音频塔**。
   - 一键装机脚本（`setup_and_launch.bat`）支持直接从官方 `18.15 GiB` INT8 ConvRot **单遍零 mmap 流式直转 `11.50 GiB` V2 脱水权重**（严格通过 `mmgp#32` 单调校验）。
2. **分块 W8A16 ConvRot 彻底根治面部塑料油光**：
   - 将 108 层核心保护权重从 W8A8 升级为精准分块 **W8A16 ConvRot**（[`runtime_v2/dynamic_loader.py`](runtime_v2/dynamic_loader.py)）：实测人像油光高光占比直降 **52%**（`15.63% -> 7.51%`），面部中心清晰度飙升（`51.3 -> 97.3`），发丝织物细节提升 **+44%**（`48.3 -> 69.7`），且 12G 与 8G 同 Seed 数值误差 **`0.000000`**！
3. **全自研零分配双流乒乓流式引擎（8GB 显存 + 16GB 内存真机零 OOM 稳跑）**：
   - 彻底脱离 ComfyUI 与第三方 MMGP DiT 卸载，自研 `compute_stream` + `copy_stream` 预分配锁页环形槽 + GPU 双槽乒乓缓冲 + 四步 `torch.cuda.Event` 防踩踏闭环（[`runtime_v2/async_streamer.py`](runtime_v2/async_streamer.py)）。
   - 严格物理 **8GB 显存 + 16GB 单通道内存**真机实测：**4s 720p 峰值仅 `5.98 GiB`**、**10s 单窗 720p 稳控 `6.30 GiB`**——**0 OOM、0 WDDM 共享显存溢流、0 硬盘虚拟内存卡顿**；`16GB/24GB+` 大卡自动全热常驻（0 冷块搬运）+ 大分块极速解码。
4. **预判式“跳过即免传输”动态指挥官 + 15KB Micro-MLP**：
   - 在每步去噪运行前段常驻探测块后，**在提交 PCIe H2D 预取队列之前**即决定可跳过的中段冷块（[`commander/`](commander/)），实现 8G 模式下算力与 PCIe 带宽双重削减。
   - 内置实测训好的 **15 KB Micro-MLP 权重（单步推理 `0.045 ms`）**，支持工作台一键基于本地 SQLite 遥测重训（提供 `全量 / 保守 / 均衡 / 极速 / MLP` 五档切换）。
5. **19s 极速快览抽卡 + 潜变量持久化零重跑升级**：
   - 每次生成自动保留无损潜变量（`v2_latents.pt`）：先用 `Fast Conv` ~19 秒极速看动作与音画，抽中满意镜头后**绝不重跑 DiT**，一键直出 `原生 Tiled NAD`、`1080p 柔和 FlashVSR` 或 `2K 柔和 FlashVSR`！
6. **极简电影暗房 Pro 双语工作台（`EN / 中文`）+ 防油光 AI 导演 + RTX 30/40/50 启动体检**：
   - 全新黑曜石×香槟金三栏可折叠暗房工作台（`:8198`），集齐左侧成片/首帧素材库、中区 16:9 监视器与本地 `Qwen3-8B` 防油光 AI 导演、右区 10 维光学/细节滑块；新增 `V2W4A8Linear` 通用分块兜底、噪声底限音频母带限幅与启动前防呆体检弹窗。

> [!IMPORTANT]
> ### 开源边界、旧版归档与免责声明
> 1. **按现状开源（AS-IS）**：本项目按个人工程实践现状开源，**不做大规模公测，不提供一对一环境答疑**。
> 2. **善用 Coding Agent + `AGENTS.md` 自助排错**：遇到任何环境问题直接把 [`AGENTS.md`](AGENTS.md) 交给你的 Coding Agent 读取自修即可。
> 3. **寻找旧版 v1.3？**：v1.3 完整终版已永久封存在 [`v1.3-archive`](https://github.com/shen163-999/CinemaCore-Studio/tree/v1.3-archive) 分支（标签 `v1.3.1-final`）及 [`v1.3.0` Release](https://github.com/shen163-999/CinemaCore-Studio/releases/tag/v1.3.0)。

---

## 一、官方原版 22B vs v1.3 vs v2.0 Dynamic 核心架构对比

| 对比维度 | 官方原版 LTX-2.5 22B (INT8) | CinemaCore v1.3 (`Plan B+`) | **CinemaCore v2.0 Dynamic** |
| :--- | :--- | :--- | :--- |
| **DiT 权重体积** | `18.15 GiB` | `13.55 GiB` (396 INT8 + 948 W4A8) | **`11.50 GiB`** (108 W8A16 INT8 + 1,236 W4A8) |
| **完整 48kHz 音画** | 完整 | 完整 | **100% 完整 + 安静场景底噪增益硬上限** |
| **流式显存底座** | 第三方卸载 | 第三方 MMGP | **100% 自研双流零分配乒乓引擎** |
| **8GB 显存 + 16GB 内存** | 极易 OOM / 狂吃虚拟内存 | 文本投影实测，DiT 易换页 | **物理 8G 全链路实测：`5.98G` (4s) / `6.30G` (10s)，0 OOM** |
| **16GB / 24GB+ 大卡** | 全量加载 | 沿用 12G 分块 | **全热常驻（0 PCIe 搬运）+ `>=16G` 大 Tile 提速** |
| **面部肤质与细节** | 直出偏软 / 原版超分过锐 | W8A8 偶有塑料油光 | **分块 W8A16 ConvRot（油光 `-52%`，细节 `+44%`）** |
| **动态跳步加速** | 无 | 无 | **预判式跳过即免传输 + 15KB Micro-MLP** |
| **抽卡与二次精修** | 每次全链路重跑 | 每次全链路重跑 | **潜变量持久化：19s 抽卡 &rarr; 0 重跑升级 NAD/1080p/2K** |
| **显卡架构覆盖** | RTX 30/40/50 | RTX 30/40/50 (`sm >= 80`) | **RTX 30/40/50 (`sm >= 80`) + 通用分块安全兜底** |

---

## 二、视觉实锤与 11 条真机实测成片画廊（`v2.0.0` Release）

### 1. 分块 W8A16 ConvRot 根治油光 & 发丝细节 1:1 放大对照（11.50G V2 vs 13.55G V1.3）
![V2.0 W8A16 1:1 细节对比](docs/media/v2_w8a16_compare.jpg)

### 2. 极简电影暗房 Pro 双语工作台（顶栏一键 `EN / 中文`）
![CinemaCore Studio v2.0 极简暗房工作台](docs/media/v2_studio_ui_preview.jpg)

### 3. 1080p 柔和光学 FlashVSR 三方 1:1 局部对比
![1080p 柔和超分三方对比](docs/media/vsr_3way_compare.jpg)

### 4. 精选 11 条 V2.0 真机验证原片（托管于 [`v2.0.0` GitHub Release](https://github.com/shen163-999/CinemaCore-Studio/releases/tag/v2.0.0)）

> 为保持 `git clone` 秒拉轻量（仓库仅 ~2.5 MiB），全部 **11 条高清 MP4 原片**（BT.709 + 48kHz 音频）均托管于 **`v2.0.0` GitHub Release**：

| # | 演示视频（点击观看/下载 `v2.0.0` 原片） | 展示的 V2.0 核心突破 |
| :-: | :--- | :--- |
| 0 | [v2_demo_00_ab_v13_vs_v2_w8a16_split_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v2.0.0/v2_demo_00_ab_v13_vs_v2_w8a16_split_720p.mp4) | **同 Seed 左右分屏实测**：V1.3 (`13.55G`, 油光 `15.6%`) vs **V2.0 W8A16 (`11.50G`, 油光 `7.5%`)** |
| 1 | [v2_demo_01_w8a16_deoiled_portrait_5s_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v2.0.0/v2_demo_01_w8a16_deoiled_portrait_5s_720p.mp4) | **W8A16 干爽雾面人像**：油光直降 52%，面部清晰度 `51.3 -> 97.3` |
| 2 | [v2_demo_02_w8a16_fine_hair_fabric_5s_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v2.0.0/v2_demo_02_w8a16_fine_hair_fabric_5s_720p.mp4) | **W8A16 极细发丝与织物纹理**：高频清晰度提升 `+44%` (`48.3 -> 69.7`) |
| 3 | [v2_demo_03_10s_single_window_12gb_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v2.0.0/v2_demo_03_10s_single_window_12gb_720p.mp4) | **10s 单窗零切点（12GB 显存）**：全长镜稳定运镜 + 2.45G WDDM 守卫 |
| 4 | [v2_demo_04_10s_single_window_8gb_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v2.0.0/v2_demo_04_10s_single_window_8gb_720p.mp4) | **10s 单窗物理 8GB 显存实测**：峰值稳压 **`6.30 GiB`**、0 OOM、画质与 12G 一致 |
| 5 | [v2_demo_05_fast_conv_draft_19s_decode.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v2.0.0/v2_demo_05_fast_conv_draft_19s_decode.mp4) | **Fast Conv 极速抽卡**：~19s 解码出片，同步落盘无损 `v2_latents.pt` |
| 6 | [v2_demo_06_zero_rerun_nad_upgrade_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v2.0.0/v2_demo_06_zero_rerun_nad_upgrade_720p.mp4) | **潜变量零重跑升级**：复用上条潜变量，跳过 DiT 直接升级 `Tiled NAD` 成片 |
| 7 | [v2_demo_07_8gb_i2v_first_frame_anchor.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v2.0.0/v2_demo_07_8gb_i2v_first_frame_anchor.mp4) | **8GB 双流乒乓 I2V 首帧锚定**：8G 显存零换页严锁首帧构图 |
| 8 | [v2_demo_08_8gb_av_lipsync_48khz.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v2.0.0/v2_demo_08_8gb_av_lipsync_48khz.mp4) | **8GB 完整 48kHz 音画口型对白**：脱水 2.05G 后音频塔与口型同步 100% 完好 |
| 9 | [v2_demo_09_8gb_commander_mlp_hotswap.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v2.0.0/v2_demo_09_8gb_commander_mlp_hotswap.mp4) | **15KB Micro-MLP 指挥官热插拔**：8GB 下 `0.045ms` 预判跳块免 PCIe 搬运 |
| 10 | [v2_demo_10_studio_v2_10s_dark_motion_720p.mp4](https://github.com/shen163-999/CinemaCore-Studio/releases/download/v2.0.0/v2_demo_10_studio_v2_10s_dark_motion_720p.mp4) | **Studio V2.0 全链路 10s 暗光动态**：AI 导演扩写 + 安静场景音频底噪限幅 |

---

## 三、三轴硬件自适配（RTX 30 / 40 / 50，`sm_80+`）

| 显存档位 | 适用显卡 | V2.0 底层自动策略 | 真机验证指标 |
| :--- | :--- | :--- | :--- |
| **`8gb`** | RTX 3070 / 4060 / 4070 8GB (`sm_80+`) | 动态动静分区 + 双流零分配乒乓 + 串行文本投影 + `48f` 分块 NAD | **`5.98 GiB` (4s) / `6.30 GiB` (10s)，0 OOM** |
| **`12gb`** | RTX 3060 12G / 4070 12G / **5070 Ti 12G** | 经验 2 点激活预算 + 10s `2.45G` WDDM 守卫 + `80f` 分块 NAD | **与 8G 同 Seed 位级一致 (`diff = 0.0`)** |
| **`16gb+`** | RTX 3090 / 4080 / 4090 / 5080 / 5090 | 100% 全热常驻（0 冷块 PCIe 搬运）+ `>=16G` 直出/1024px 大 Tile 解码 | **全速满载直出** |

---

## 四、3 步懒人一键安装（纯英文路径，建议预留 58 GiB 空间）

1. **硬件体检（零依赖、3 秒出诊断）**：双击 [`run_adapter.bat`](run_adapter.bat)（Linux 运行 `./run_adapter.sh`）
2. **一键装机 + 自动国内外镜像 + 单遍流式转 11.50G V2 权重**：双击 [`setup_and_launch.bat`](setup_and_launch.bat)（Linux 运行 `./setup_and_launch.sh`）
   ```bash
   # 干跑预览硬件方案与国内镜像路线（不改动磁盘）
   python tools/auto_setup.py --strategy balanced --dry-run

   # 国内满速 8 线程下载 + 单遍流式生成 11.50G V2 脱水 W4A8 并校验后删源文件省空间
   python tools/auto_setup.py --source auto --workers 8 --remove-src-after-convert
   ```
3. **日常启动**：双击 [`start_cinemacore.bat`](start_cinemacore.bat)（Linux 运行 `./start_cinemacore.sh`），自动打开极简暗房工作台 `http://127.0.0.1:8198/`。

---

## 五、开源协议与致谢

本项目代码采用 [Apache License 2.0](LICENSE) 开源；第三方运行库与上游权重协议请见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
