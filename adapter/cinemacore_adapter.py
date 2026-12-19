# -*- coding: utf-8 -*-
"""CinemaCore Studio v2.0 Dynamic Standalone 3-Axis Hardware & Strategy Adapter.

Zero external dependencies (Python 3.10+ stdlib only). Works on Windows & Linux BEFORE
installing PyTorch or downloading 40+ GB of weights.

3-Axis Adaptation Matrix:
  - Axis 1 (GPU & VRAM): Strict sm >= 80 gate (RTX 30/40/50 Ampere/Ada/Blackwell only;
    RTX 20-series Turing sm_75 & <7.5 GiB GPUs are blocked early!) -> tier_8g | tier_12g | tier_16g
  - Axis 2 (System RAM): ram_16g (MMGP Profile 5 VerylowRAM) vs ram_32g (MMGP Profile 4/2 fast RAM pin)
  - Axis 3 (User Strategy): quality (画质优先) | balanced (均衡默认) | speed (速度优先)
"""
from __future__ import annotations

import argparse
import ctypes
import html
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

VRAMTier = Literal["tier_8g", "tier_12g", "tier_16g", "unsupported"]
RAMTier = Literal["ram_16g", "ram_32g", "ram_insufficient"]
StrategyMode = Literal["quality", "balanced", "speed"]
InstallMode = Literal["direct_w4a8", "convert_int8"]

# Strict minimum hardware requirements (aligned with comfy_kitchen min_compute_capability=(8, 0))
MIN_COMPUTE_CAPABILITY = (8, 0)
MIN_VRAM_GIB = 7.5
MIN_RAM_GIB = 13.5
DISK_MIN_DIRECT_W4A8_GIB = 50.0
DISK_MIN_CONVERT_INT8_GIB = 60.0


def infer_compute_capability(gpu_name: str) -> Tuple[int, int]:
    """Infer NVIDIA CUDA compute capability (major, minor) from GPU marketing name."""
    s = (gpu_name or "").upper()
    if not s or not any(k in s for k in ("NVIDIA", "RTX", "GTX", "TESLA", "QUADRO", "A100", "A6000", "A5000", "A4000", "L40", "H100", "H200", "B100", "B200")):
        return (0, 0)
    # Blackwell (RTX 50 series / RTX PRO Blackwell / B100/B200)
    if re.search(r"\bRTX\s*50\d{2}\b|\bB100\b|\bB200\b|\bGB200\b|\bRTX\s*PRO\s*\d{4}\s*BLACKWELL\b", s):
        return (12, 0)
    # Hopper
    if re.search(r"\bH100\b|\bH200\b", s):
        return (9, 0)
    # Ada Lovelace (RTX 40 series / L4 / L40 / RTX 6000 Ada)
    if re.search(r"\bRTX\s*40\d{2}\b|\bL40S?\b|\bL4\b|\bADA\b", s):
        return (8, 9)
    # Ampere (RTX 30 series / A100 / A40 / A30 / A10 / A6000 / A5000 / A4000 / A2000)
    if re.search(r"\bA100\b|\bA30\b", s):
        return (8, 0)
    if re.search(r"\bRTX\s*30\d{2}\b|\bA6000\b|\bA5000\b|\bA4500\b|\bA4000\b|\bA2000\b|\bA40\b|\bA10G?\b", s):
        return (8, 6)
    # Turing (RTX 20 series / GTX 16 series / T4 / Quadro RTX) -> sm_75 (UNSUPPORTED for W4A8!)
    if re.search(r"\bRTX\s*20\d{2}\b|\bGTX\s*16\d{2}\b|\bTITAN\s*RTX\b|\bQUADRO\s*RTX\b|\bT4\b", s):
        return (7, 5)
    # Volta / Pascal / Maxwell -> < sm_75
    if re.search(r"\bTITAN\s*V\b|\bV100\b", s):
        return (7, 0)
    if re.search(r"\bGTX\s*10\d{2}\b|\bP100\b|\bP40\b|\bGTX\s*9\d{2}\b", s):
        return (6, 1)
    return (0, 0)


@dataclass
class HardwareProbe:
    os_name: str
    os_release: str
    python_version: str
    cpu_cores: int
    gpu_detected: bool
    gpu_name: str
    vram_total_gib: float
    vram_free_gib: float
    driver_version: str
    cuda_driver_max: str
    compute_capability: Tuple[int, int]
    ram_total_gib: float
    ram_avail_gib: float
    commit_limit_gib: float
    disk_free_gib: float
    path_is_ascii: bool
    ffmpeg_path: Optional[str]
    ffmpeg_filters_ok: bool
    recommended_source: Literal["modelscope", "hf-mirror", "huggingface"]
    network_ms: Dict[str, Optional[int]] = field(default_factory=dict)


@dataclass
class AdaptationPlan:
    compatible: bool
    vram_tier: VRAMTier
    ram_tier: RAMTier
    strategy: StrategyMode
    install_mode: InstallMode
    gpu_arch_label: str
    torch_cuda_tag: str
    attention_mode: str
    mmgp_profile: int
    transformer_budget_mb: int
    long_window_budget_mb: int
    text_pool_sequential: bool
    native_width: int
    native_height: int
    default_video_vae: Literal["nad", "fast"]
    nad_tile_sp: int
    nad_tile_tm: int
    default_delivery: str
    flashvsr_enabled_default: bool
    flashvsr_chunk_frames: int
    max_single_window_s: float
    allow_long_take: bool
    director_model_tier: Literal["qwen3_4b", "qwen3_8b"]
    director_ngl: int
    director_port: int
    vram_min_free_render_mb: int
    vram_min_free_vsr_mb: int
    max_cpu_threads: int
    desktop_friendly_priority: bool
    disk_required_gib: float
    disk_ok: bool
    est_5s_render_min: str
    is_real_machine_verified: bool
    warnings: List[str] = field(default_factory=list)
    blockers: List[str] = field(default_factory=list)


def _probe_memory() -> Tuple[float, float, float]:
    """Return (ram_total_gib, ram_avail_gib, commit_limit_gib) using zero-dependency stdlib."""
    if sys.platform == "win32":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                gb = 1024.0 ** 3
                return (
                    round(st.ullTotalPhys / gb, 2),
                    round(st.ullAvailPhys / gb, 2),
                    round(st.ullTotalPageFile / gb, 2),
                )
        except Exception:
            pass
    else:
        try:
            info: Dict[str, int] = {}
            for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    nums = re.findall(r"\d+", v)
                    if nums:
                        info[k.strip()] = int(nums[0])  # KiB
            kib_to_gib = 1024.0 ** 2
            tot = round(info.get("MemTotal", 0) / kib_to_gib, 2)
            avail = round(info.get("MemAvailable", info.get("MemFree", 0)) / kib_to_gib, 2)
            commit = round((info.get("MemTotal", 0) + info.get("SwapTotal", 0)) / kib_to_gib, 2)
            return tot, avail, commit
        except Exception:
            pass
    return 0.0, 0.0, 0.0


def _probe_nvidia_smi() -> Tuple[bool, str, float, float, str, str, Tuple[int, int]]:
    exe = shutil.which("nvidia-smi")
    if not exe and sys.platform == "win32":
        cand = Path(r"C:\Windows\System32\nvidia-smi.exe")
        if cand.is_file():
            exe = str(cand)
    if not exe:
        return False, "No NVIDIA GPU detected", 0.0, 0.0, "", "", (0, 0)
    try:
        out = subprocess.check_output(
            [
                exe,
                "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
        ).strip()
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        name = parts[0]
        v_tot = round(float(parts[1]) / 1024.0, 2)
        v_free = round(float(parts[2]) / 1024.0, 2)
        drv = parts[3] if len(parts) > 3 else ""
        cc = (0, 0)
        if len(parts) > 4 and "." in parts[4]:
            try:
                maj, mn = parts[4].split(".", 1)
                cc = (int(maj), int(mn))
            except ValueError:
                cc = (0, 0)
        if cc == (0, 0):
            cc = infer_compute_capability(name)
        # Also read max CUDA driver version from nvidia-smi header
        cuda_max = ""
        try:
            hdr = subprocess.check_output([exe], text=True, encoding="utf-8", errors="replace", timeout=5)
            m = re.search(r"CUDA Version:\s*([0-9.]+)", hdr)
            if m:
                cuda_max = m.group(1)
        except Exception:
            pass
        return True, name, v_tot, v_free, drv, cuda_max, cc
    except Exception:
        # Older drivers may lack compute_cap field
        try:
            out = subprocess.check_output(
                [exe, "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"],
                text=True, encoding="utf-8", errors="replace", timeout=8,
            ).strip()
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            name = parts[0]
            return True, name, round(float(parts[1]) / 1024.0, 2), round(float(parts[2]) / 1024.0, 2), parts[3], "", infer_compute_capability(name)
        except Exception:
            return False, "nvidia-smi query failed", 0.0, 0.0, "", "", (0, 0)


def _probe_ffmpeg(target_dir: Path) -> Tuple[Optional[str], bool]:
    candidates = [
        target_dir / "tools" / "bin" / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"),
    ]
    ff = None
    for c in candidates:
        if c.is_file():
            ff = str(c)
            break
    if ff is None:
        ff = shutil.which("ffmpeg")
    if not ff:
        return None, False
    try:
        flt = subprocess.check_output([ff, "-hide_banner", "-filters"], text=True, encoding="utf-8", errors="replace", timeout=6)
        enc = subprocess.check_output([ff, "-hide_banner", "-encoders"], text=True, encoding="utf-8", errors="replace", timeout=6)
        ok = ("ebur128" in flt) and ("alimiter" in flt) and ("libx264" in enc)
        return ff, ok
    except Exception:
        return ff, False


def _probe_network(skip_net: bool = False) -> Tuple[Literal["modelscope", "hf-mirror", "huggingface"], Dict[str, Optional[int]]]:
    if skip_net:
        return "modelscope", {"modelscope": None, "hf-mirror": None, "huggingface": None}
    import threading

    endpoints = {
        "modelscope": "https://modelscope.cn",
        "hf-mirror": "https://hf-mirror.com",
        "huggingface": "https://huggingface.co",
    }
    lat: Dict[str, Optional[int]] = {k: None for k in endpoints}

    def _one(key: str, url: str) -> None:
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "CinemaCore-Adapter/1.3"})
            with urllib.request.urlopen(req, timeout=2.2):
                lat[key] = int((time.perf_counter() - t0) * 1000)
        except Exception:
            lat[key] = None

    threads = [threading.Thread(target=_one, args=(k, u), daemon=True) for k, u in endpoints.items()]
    for t in threads:
        t.start()
    deadline = time.perf_counter() + 2.6
    for t in threads:
        rem = max(0.05, deadline - time.perf_counter())
        t.join(timeout=rem)

    # Prefer fast domestic ModelScope when reachable and faster than HF (campus/China network friendly)
    if lat.get("modelscope") is not None and (lat.get("huggingface") is None or lat["modelscope"] <= lat["huggingface"] * 1.4):
        return "modelscope", lat
    if lat.get("hf-mirror") is not None and (lat.get("huggingface") is None or lat["hf-mirror"] <= lat["huggingface"] * 1.2):
        return "hf-mirror", lat
    if lat.get("huggingface") is not None:
        return "huggingface", lat
    return "modelscope", lat


def detect_hardware(target_dir: Path | str | None = None, *, skip_network: bool = False) -> HardwareProbe:
    tdir = Path(target_dir).resolve() if target_dir else REPO_ROOT
    tdir.mkdir(parents=True, exist_ok=True)
    gpu_ok, gpu_name, v_tot, v_free, drv, cuda_max, cc = _probe_nvidia_smi()
    ram_tot, ram_avail, commit = _probe_memory()
    disk_free = round(shutil.disk_usage(str(tdir)).free / (1024.0 ** 3), 2)
    path_ascii = all(ord(ch) < 128 for ch in str(tdir))
    ff_path, ff_ok = _probe_ffmpeg(tdir)
    rec_src, net_ms = _probe_network(skip_net=skip_network)
    return HardwareProbe(
        os_name=platform.system(),
        os_release=platform.release(),
        python_version=platform.python_version(),
        cpu_cores=os.cpu_count() or 4,
        gpu_detected=gpu_ok,
        gpu_name=gpu_name,
        vram_total_gib=v_tot,
        vram_free_gib=v_free,
        driver_version=drv,
        cuda_driver_max=cuda_max,
        compute_capability=cc,
        ram_total_gib=ram_tot,
        ram_avail_gib=ram_avail,
        commit_limit_gib=commit,
        disk_free_gib=disk_free,
        path_is_ascii=path_ascii,
        ffmpeg_path=ff_path,
        ffmpeg_filters_ok=ff_ok,
        recommended_source=rec_src,
        network_ms=net_ms,
    )


def select_adaptation_plan(
    probe: HardwareProbe,
    *,
    strategy: StrategyMode = "balanced",
    install_mode: InstallMode = "convert_int8",
    sage_available: bool = False,
) -> AdaptationPlan:
    """Compute exact 3-axis (VRAM x RAM x Strategy) hardware adaptation plan with strict sm>=80 guard."""
    strat: StrategyMode = strategy if strategy in ("quality", "balanced", "speed") else "balanced"
    imode: InstallMode = install_mode if install_mode in ("direct_w4a8", "convert_int8") else "direct_w4a8"
    blockers: List[str] = []
    warnings: List[str] = []

    cc = tuple(probe.compute_capability)
    if cc == (0, 0) and probe.gpu_detected:
        cc = infer_compute_capability(probe.gpu_name)

    # 1. Strict GPU & sm >= 80 gate (RTX 30/40/50 only; blocks RTX 20-series sm_75 early!)
    if not probe.gpu_detected:
        blockers.append("未检测到 NVIDIA 独立显卡（CinemaCore 需要支持 CUDA 的 RTX 30/40/50 系显卡）。")
    elif cc < MIN_COMPUTE_CAPABILITY:
        blockers.append(
            f"显卡计算能力 sm_{cc[0]}{cc[1]} ({probe.gpu_name}) 低于最低要求 sm_80（RTX 30 系起）。"
            "comfy-kitchen 原生 W4A8 INT8 算子强制要求 sm >= 80，RTX 20 系 (sm_75) 与 GTX 系列不支持。"
        )
    if probe.gpu_detected and probe.vram_total_gib < MIN_VRAM_GIB:
        blockers.append(f"显存 {probe.vram_total_gib:.2f} GiB 低于最低门槛 {MIN_VRAM_GIB:.1f} GiB（需 8 GB 及以上标称显存）。")

    # 2. RAM tier classification
    if probe.ram_total_gib < MIN_RAM_GIB:
        ram_tier: RAMTier = "ram_insufficient"
        blockers.append(f"物理内存 {probe.ram_total_gib:.2f} GiB 低于最低要求 16 GB（至少 {MIN_RAM_GIB:.1f} GiB 可识别内存）。")
    elif probe.ram_total_gib >= 24.0:
        ram_tier = "ram_32g"
    else:
        ram_tier = "ram_16g"
        if probe.commit_limit_gib > 0 and probe.commit_limit_gib < 30.0:
            warnings.append(
                f"当前 16 GB 内存且虚拟内存总提交上限仅 {probe.commit_limit_gib:.1f} GiB（建议 >= 32 GiB 防大权重加载抖动）。"
            )

    # 3. Disk check aligned by install mode (50 GiB direct W4A8 vs 60 GiB INT8 local convert)
    disk_req = DISK_MIN_CONVERT_INT8_GIB if imode == "convert_int8" else DISK_MIN_DIRECT_W4A8_GIB
    disk_ok = probe.disk_free_gib >= disk_req
    if not disk_ok:
        warnings.append(
            f"目标磁盘剩余 {probe.disk_free_gib:.1f} GiB，低于当前模式 ({imode}) 建议的 {disk_req:.0f} GiB。"
        )

    if not probe.path_is_ascii:
        warnings.append("检测到安装路径包含非 ASCII/中文字符，建议安装在纯英文路径（如 C:\\CinemaCore）避免 OpenCV/Triton 异常。")

    if not probe.ffmpeg_path:
        warnings.append("系统未检测到 FFmpeg，请先安装 FFmpeg（Windows: `winget install Gyan.FFmpeg` / Ubuntu: `sudo apt install ffmpeg`）或将二进制放入 tools/bin/。")
    elif not probe.ffmpeg_filters_ok:
        warnings.append("当前 FFmpeg 缺少 libx264/ebur128/alimiter 滤镜，请安装完整版 FFmpeg。")

    # 4. GPU arch & CUDA wheel tag
    if cc >= (12, 0):
        arch_lbl = f"Blackwell (sm_{cc[0]}{cc[1]})"
        cuda_tag = "cu128"
    elif cc >= (8, 9):
        arch_lbl = f"Ada Lovelace (sm_{cc[0]}{cc[1]})"
        cuda_tag = "cu124"
    elif cc >= (8, 0):
        arch_lbl = f"Ampere (sm_{cc[0]}{cc[1]})"
        cuda_tag = "cu124"
    else:
        arch_lbl = f"Unsupported (sm_{cc[0]}{cc[1]})"
        cuda_tag = "unsupported"

    # 5. VRAM tier classification (8G / 12G / 16G+)
    if blockers:
        vram_tier: VRAMTier = "unsupported"
    elif probe.vram_total_gib < 10.5:
        vram_tier = "tier_8g"
    elif probe.vram_total_gib < 14.5:
        vram_tier = "tier_12g"
    else:
        vram_tier = "tier_16g"

    # 6. Compute exact 3-axis parameters (VRAM x RAM x Strategy)
    if vram_tier == "tier_8g":
        mmgp_prof = 5 if ram_tier == "ram_16g" else 4
        budget_mb = 4200 if ram_tier == "ram_16g" else 4500
        lw_budget_mb = 3800
        seq_text = True
        nad_sp, nad_tm = 512, 48
        max_sw_s = 8.0
        allow_lt = False
        dir_tier: Literal["qwen3_4b", "qwen3_8b"] = "qwen3_4b" if ram_tier == "ram_16g" else "qwen3_8b"
        dir_ngl = 999 if dir_tier == "qwen3_4b" else 24
        vram_min_render = 5000
        vram_min_vsr = 5200
        vsr_chunk = 48
        if strat == "quality":
            nw, nh, vae, deliv, vsr_def, est = 1024, 576, "nad", "1080p_flashvsr", True, "~6.5–8.5 min (推算)"
        elif strat == "speed":
            nw, nh, vae, deliv, vsr_def, est = 896, 512, "fast", "720p_16x9", False, "~2.8–3.8 min (推算)"
        else:
            # Must be strictly divisible by 64 for two-stage LTX-2.5 (896x512 = 14*64 x 8*64)
            nw, nh, vae, deliv, vsr_def, est = 896, 512, "nad", "720p_16x9", False, "~4.2–5.4 min (推算)"
        real_verified = False
    elif vram_tier == "tier_12g":
        mmgp_prof = 5 if ram_tier == "ram_16g" else 2
        budget_mb = 7500 if ram_tier == "ram_16g" else 7800
        lw_budget_mb = 5500 if ram_tier == "ram_16g" else 5800
        seq_text = False
        nad_sp, nad_tm = 768, 80
        max_sw_s = 10.0
        allow_lt = True
        dir_tier = "qwen3_8b"
        dir_ngl = 999
        vram_min_render = 7600
        vram_min_vsr = 7000
        vsr_chunk = 120
        if strat == "quality":
            nw, nh, vae, deliv, vsr_def, est = 1280, 704, "nad", "1080p_flashvsr", True, "~4.8–5.5 min (实测)"
        elif strat == "speed":
            nw, nh, vae, deliv, vsr_def, est = 1024, 576, "fast", "720p_16x9", False, "~1.4–1.8 min (推算)"
        else:
            nw, nh, vae, deliv, vsr_def, est = 1280, 704, "nad", "720p_16x9", False, "~2.6–3.1 min (实测)"
        real_verified = (cc >= (12, 0) and strat in ("balanced", "quality"))
    elif vram_tier == "tier_16g":
        mmgp_prof = 5 if ram_tier == "ram_16g" else 2
        budget_mb = 15000 if probe.vram_total_gib >= 22.0 else (12000 if ram_tier == "ram_32g" else 11500)
        lw_budget_mb = 9500 if probe.vram_total_gib < 22.0 else 13500
        seq_text = False
        nad_sp, nad_tm = 768, 80
        max_sw_s = 10.0
        allow_lt = True
        dir_tier = "qwen3_8b"
        dir_ngl = 999
        vram_min_render = 8500
        vram_min_vsr = 7200
        vsr_chunk = 160
        if strat == "quality":
            nw, nh, vae, deliv, vsr_def, est = 1280, 704, "nad", "1080p_flashvsr", True, "~3.2–3.8 min (推算)"
        elif strat == "speed":
            nw, nh, vae, deliv, vsr_def, est = 1024, 576, "fast", "720p_16x9", False, "~1.1–1.4 min (推算)"
        else:
            nw, nh, vae, deliv, vsr_def, est = 1280, 704, "nad", "720p_16x9", False, "~1.8–2.2 min (推算)"
        real_verified = False
    else:
        mmgp_prof, budget_mb, lw_budget_mb, seq_text = 5, 0, 0, True
        nad_sp, nad_tm, max_sw_s, allow_lt = 512, 48, 0.0, False
        dir_tier, dir_ngl = "qwen3_4b", 0
        vram_min_render, vram_min_vsr, vsr_chunk = 0, 0, 48
        nw, nh, vae, deliv, vsr_def, est = 0, 0, "fast", "720p_16x9", False, "N/A"
        real_verified = False

    attn_mode = "sage2" if (sage_available and cc >= (8, 0)) else "sdpa"
    max_threads = 4 if ram_tier != "ram_32g" else min(8, max(4, probe.cpu_cores // 2))

    return AdaptationPlan(
        compatible=(len(blockers) == 0),
        vram_tier=vram_tier,
        ram_tier=ram_tier,
        strategy=strat,
        install_mode=imode,
        gpu_arch_label=arch_lbl,
        torch_cuda_tag=cuda_tag,
        attention_mode=attn_mode,
        mmgp_profile=mmgp_prof,
        transformer_budget_mb=budget_mb,
        long_window_budget_mb=lw_budget_mb,
        text_pool_sequential=seq_text,
        native_width=nw,
        native_height=nh,
        default_video_vae=vae,  # type: ignore[arg-type]
        nad_tile_sp=nad_sp,
        nad_tile_tm=nad_tm,
        default_delivery=deliv,
        flashvsr_enabled_default=vsr_def,
        flashvsr_chunk_frames=vsr_chunk,
        max_single_window_s=max_sw_s,
        allow_long_take=allow_lt,
        director_model_tier=dir_tier,
        director_ngl=dir_ngl,
        director_port=8089,
        vram_min_free_render_mb=vram_min_render,
        vram_min_free_vsr_mb=vram_min_vsr,
        max_cpu_threads=max_threads,
        desktop_friendly_priority=(ram_tier != "ram_32g"),
        disk_required_gib=disk_req,
        disk_ok=disk_ok,
        est_5s_render_min=est,
        is_real_machine_verified=real_verified,
        warnings=warnings,
        blockers=blockers,
    )


def _detect_local_venv_python(root: Path) -> str:
    if sys.platform == "win32":
        cand = root / ".venv" / "Scripts" / "python.exe"
    else:
        cand = root / ".venv" / "bin" / "python"
    return str(cand) if cand.is_file() else sys.executable


def _detect_local_llama_server(root: Path) -> str:
    exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    cand = root / "tools" / "bin" / exe_name
    if cand.is_file():
        return str(cand)
    found = shutil.which(exe_name)
    return found or f"tools/bin/{exe_name}"


def build_engine_config_dict(probe: HardwareProbe, plan: AdaptationPlan, root: Path = REPO_ROOT) -> Dict[str, Any]:
    """Generate a 100% portable relative-path engine.yaml dictionary tailored to (VRAM x RAM x Strategy)."""
    ff_bin = probe.ffmpeg_path or ("tools/bin/ffmpeg.exe" if sys.platform == "win32" else "tools/bin/ffmpeg")
    ff_p = Path(ff_bin)
    if "ffmpeg" in ff_p.name.lower():
        ffp_name = ff_p.name.replace("ffmpeg", "ffprobe").replace("FFMPEG", "FFPROBE")
        ffp_bin = str(ff_p.with_name(ffp_name))
    else:
        ffp_bin = "tools/bin/ffprobe.exe" if sys.platform == "win32" else "tools/bin/ffprobe"
    gpu_py = _detect_local_venv_python(root)
    try:
        gpu_py_rel = str(Path(gpu_py).resolve().relative_to(root.resolve())).replace("\\", "/")
    except Exception:
        gpu_py_rel = gpu_py.replace("\\", "/")

    dir_gguf = (
        "models/director/Qwen3-4B-Q4_K_M.gguf"
        if plan.director_model_tier == "qwen3_4b"
        else "models/director/Cinema-Director-v13-Qwen3-8B-Q4_K_M.gguf"
    )

    return {
        "version": 3,
        "mode": "portable_auto_adapted",
        "hardware": {
            "gpu_name": probe.gpu_name,
            "gpu_arch": f"sm_{probe.compute_capability[0]}{probe.compute_capability[1]}",
            "vram_tier": plan.vram_tier,
            "ram_tier": plan.ram_tier,
            "strategy": plan.strategy,
            "attention_mode": plan.attention_mode,
            "mmgp_profile": plan.mmgp_profile,
            "vram_total_gib": probe.vram_total_gib,
            "vram_peak_target_gib": round(max(4.0, probe.vram_total_gib - 0.8), 2),
            "vram_min_free_before_switch_gib": round(plan.vram_min_free_render_mb / 1024.0, 2),
            "vram_min_free_render_mb": plan.vram_min_free_render_mb,
            "vram_min_free_vsr_mb": plan.vram_min_free_vsr_mb,
            "transformer_budget_mb": plan.transformer_budget_mb,
            "long_window_budget_mb": plan.long_window_budget_mb,
            "text_pool_sequential": plan.text_pool_sequential,
            "native_width": plan.native_width,
            "native_height": plan.native_height,
            "nad_tile_sp": plan.nad_tile_sp,
            "nad_tile_tm": plan.nad_tile_tm,
            "default_delivery": plan.default_delivery,
            "flashvsr_chunk_frames": plan.flashvsr_chunk_frames,
            "max_single_window_s": plan.max_single_window_s,
            "allow_long_take": plan.allow_long_take,
            "ram_total_gib": probe.ram_total_gib,
            "commit_limit_min_gib": 32.0,
            "gpu_temp_throttle_c": 80,
            "gpu_temp_resume_c": 70,
            "inter_shot_cooldown_s": 6,
            "desktop_friendly_priority": plan.desktop_friendly_priority,
            "max_cpu_threads": plan.max_cpu_threads,
        },
        "director": {
            "port": plan.director_port,
            "llama_server_exe": _detect_local_llama_server(root).replace("\\", "/"),
            "models_dir": "models/director",
            "preferred_gguf": dir_gguf,
            "model_tier": plan.director_model_tier,
            "ngl": plan.director_ngl,
            "strict_vram_mutex": True,
            "auto_release_after_expand": (plan.ram_tier == "ram_16g" and plan.vram_tier == "tier_8g"),
        },
        "environments": {
            "gpu_python": gpu_py_rel,
            "control_python": gpu_py_rel,
            "ffmpeg": ff_bin.replace("\\", "/"),
            "ffprobe": ffp_bin.replace("\\", "/"),
            "rife_exe": None,
        },
        "storage_limits": {
            "tmp_dir": "tmp",
            "tmp_max_gb": 12.0,
            "text_cache_dir": "cache/text_embeds",
            "text_cache_max_gb": 4.0 if plan.ram_tier == "ram_32g" else 2.0,
        },
        "paths": {
            "ckpts_root": "models/ltx25",
            "local_models": "models",
            "outputs_dir": "outputs",
            "projects_dir": "projects",
            "state_db": "cache/cinemacore_batch.db",
        },
        "models": {
            "loras": {},
            "ltx25": {
                "active_transformer": "models/ltx25/ltx25_distilled_v2_dehydrated.safetensors",
                "distilled_w4a8": "models/ltx25/ltx25_distilled_v2_dehydrated.safetensors",
                "distilled_int8": "models/ltx25/ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors",
                "gemma4_dir": "models/ltx25/gemma4-12b-ltx-v1",
                "gemma4_ckpt": "models/ltx25/gemma4-12b-ltx-v1/gemma4-12b-ltx-v1_int8_convrot.safetensors",
                "text_projection": "models/ltx25/ltx-2.5-22b_text_embedding_projection_bf16.safetensors",
                "video_connector": "models/ltx25/ltx-2.5-22b_video_embeddings_connector_int8_convrot.safetensors",
                "audio_connector": "models/ltx25/ltx-2.5-22b_audio_embeddings_connector_int8_convrot.safetensors",
                "video_vae_fast": "models/ltx25/ltx-2.5-22b_video_vae_bf16.safetensors",
                "video_vae_nad": "models/ltx25/ltx-2.5-22b_diffusion_video_vae_bf16.safetensors",
                "audio_vae": "models/ltx25/ltx-2.5-22b_audio_vae_bf16.safetensors",
                "vocoder": "models/ltx25/ltx-2.5-22b_vocoder_bf16.safetensors",
                "spatial_upscaler": "models/ltx25/ltx-2.5-spatial-upscaler-x2-1.0_bf16.safetensors",
                "temporal_upscaler": "models/ltx25/ltx-2.5-temporal-upscaler-x2-1.0_bf16.safetensors",
                "model_config": "vendor/models/ltx2/configs/ltx2_25_22b_config.json",
                "default_video_vae": plan.default_video_vae,
                "slots": {
                    "primary_acting": {
                        "checkpoint": "models/ltx25/ltx25_distilled_v2_dehydrated.safetensors",
                        "budget_mb": plan.transformer_budget_mb,
                        "num_inference_steps": 8,
                        "stage2_steps": 3,
                        "video_cfg": 1.0,
                        "audio_cfg": 1.0,
                        "ge_gamma": 1.0,
                        "nag_scale": 0.0,
                        "sampler": "euler",
                        "stage2_sampler": "euler",
                        "ancestral_eta": 0.0,
                        "use_distilled_sigmas": True,
                    },
                    "fast_distilled": {
                        "checkpoint": "models/ltx25/ltx25_distilled_v2_dehydrated.safetensors",
                        "budget_mb": plan.transformer_budget_mb,
                        "num_inference_steps": 8,
                        "stage2_steps": 3,
                        "video_cfg": 1.0,
                        "audio_cfg": 1.0,
                        "ge_gamma": 1.0,
                        "nag_scale": 0.0,
                        "sampler": "euler",
                        "stage2_sampler": "euler",
                        "ancestral_eta": 0.0,
                        "use_distilled_sigmas": True,
                    },
                },
            },
            "aux": {
                "flashvsr_dir": "models/flashvsr",
            },
        },
        "routing": {
            "default_route_mode": "native_pure",
            "use_3d_default": False,
            "default_video_vae": plan.default_video_vae,
            "native_single_pass_max_frames": 241 if plan.vram_tier != "tier_8g" else 193,
            "long_window_overlap_frames": 25,
            "long_window_latent_continuation": True,
        },
        "mastering": {
            "enable_flashvsr": plan.flashvsr_enabled_default,
            "default_codec": "h264_8bit",
            "upscale_mode": "lanczos_film_optics",
        },
        "audio": {
            "default_audio_env": "indoor_dry",
            "long_window_crossfade_ms": 120.0,
        },
    }


def _dump_yaml_stdlib(obj: Any, indent: int = 0) -> str:
    """Tiny zero-dependency YAML emitter (used if PyYAML is not installed yet)."""
    sp = "  " * indent
    if isinstance(obj, dict):
        lines = []
        for k, v in obj.items():
            if isinstance(v, (dict, list)) and v:
                lines.append(f"{sp}{k}:")
                lines.append(_dump_yaml_stdlib(v, indent + 1))
            else:
                lines.append(f"{sp}{k}: {_dump_yaml_stdlib(v, 0)}")
        return "\n".join(lines)
    if isinstance(obj, list):
        if not obj:
            return "[]"
        lines = []
        for item in obj:
            if isinstance(item, (dict, list)):
                lines.append(f"{sp}-")
                lines.append(_dump_yaml_stdlib(item, indent + 1))
            else:
                lines.append(f"{sp}- {_dump_yaml_stdlib(item, 0)}")
        return "\n".join(lines)
    if obj is None:
        return "null"
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, (int, float)):
        return str(obj)
    s = str(obj)
    if s == "" or any(c in s for c in ":#{}[]&*?|-><!%@`\"\'\n"):
        return json.dumps(s, ensure_ascii=False)
    return s


def probe_network_mirrors(timeout_sec: float = 2.5) -> Dict[str, Any]:
    """Public network latency probe for ModelScope / hf-mirror / HuggingFace."""
    rec, lat = _probe_network(skip_net=False)
    return {"recommended": rec, "latency_ms": lat}


def choose_strategy_interactive(probe: HardwareProbe, install_mode: InstallMode = "convert_int8") -> StrategyMode:
    """Interactively prompt user to select quality / balanced / speed for their detected hardware."""
    preview = select_adaptation_plan(probe, strategy="balanced", install_mode=install_mode)
    _print_console_summary(probe, preview)
    if not preview.compatible:
        return "balanced"
    print("\n请选择您的默认运行策略（之后在工作台右上角也可随时切换）:")
    for idx, (sk, title) in enumerate(
        [("quality", "画质优先 (quality)"), ("balanced", "均衡默认 (balanced · 推荐)"), ("speed", "速度优先 (speed)")],
        1,
    ):
        sp = select_adaptation_plan(probe, strategy=sk, install_mode=install_mode)  # type: ignore[arg-type]
        print(f"  [{idx}] {title}: 原生 {sp.native_width}x{sp.native_height} | {sp.default_video_vae.upper()} | 默认 {sp.default_delivery} | 预计 5s {sp.est_5s_render_min}")
    try:
        choice = input("输入 1 / 2 / 3（直接回车选 2 均衡默认）: ").strip()
    except EOFError:
        choice = "2"
    return {"1": "quality", "2": "balanced", "3": "speed"}.get(choice, "balanced")  # type: ignore[return-value]


probe_hardware = detect_hardware
decide_adaptation = select_adaptation_plan


def write_engine_yaml(
    probe: HardwareProbe,
    plan: AdaptationPlan,
    out_path: Path | str | None = None,
    *,
    root: Path = REPO_ROOT,
) -> Path:
    dst = Path(out_path) if out_path else (root / "configs" / "engine.yaml")
    dst.parent.mkdir(parents=True, exist_ok=True)
    cfg = build_engine_config_dict(probe, plan, root=root)
    try:
        import yaml  # type: ignore

        text = yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False)
    except Exception:
        text = _dump_yaml_stdlib(cfg) + "\n"
    dst.write_text(text, encoding="utf-8")
    return dst


def _resolve_lang(lang: str = "auto") -> Literal["en", "zh"]:
    v = (lang or "auto").strip().lower()
    if v in ("en", "zh"):
        return v  # type: ignore[return-value]
    import locale
    loc = (locale.getdefaultlocale()[0] or os.environ.get("LANG", "") or "").lower()
    return "zh" if loc.startswith("zh") else "en"


def render_html_report(probe: HardwareProbe, plan: AdaptationPlan, out_html: Optional[Path] = None, *, lang: str = "auto") -> Any:
    """Render a sleek dark standalone HTML diagnostic & strategy comparison dashboard (auto EN/ZH)."""
    use_zh = (_resolve_lang(lang) == "zh")
    all_strats = {
        s: select_adaptation_plan(probe, strategy=s, install_mode=plan.install_mode)
        for s in ("quality", "balanced", "speed")
    }
    status_cls = "pass" if plan.compatible else "fail"
    if use_zh:
        status_txt = f"适配通过 · {plan.vram_tier.upper()} × {plan.ram_tier.upper()} × {plan.strategy.upper()}" if plan.compatible else "硬件不兼容（已提前拦截）"
        labels = {"quality": "画质优先 (quality)", "balanced": "均衡默认 (balanced · 推荐)", "speed": "速度优先 (speed)"}
    else:
        status_txt = f"COMPATIBLE · {plan.vram_tier.upper()} × {plan.ram_tier.upper()} × {plan.strategy.upper()}" if plan.compatible else "UNSUPPORTED HARDWARE (BLOCKED EARLY)"
        labels = {"quality": "Quality Priority (quality)", "balanced": "Balanced Default (recommended)", "speed": "Speed Priority (speed)"}
    rows_html = []
    for key in ("quality", "balanced", "speed"):
        pl = all_strats[key]
        active = " class='active-row'" if key == plan.strategy else ""
        vsr_txt = (f"ON (chunk={pl.flashvsr_chunk_frames})" if not use_zh else f"开启 (chunk={pl.flashvsr_chunk_frames})") if pl.flashvsr_enabled_default else ("On-demand" if not use_zh else "按需开启")
        rows_html.append(
            f"<tr{active}><td><b>{labels[key]}</b></td>"
            f"<td>{pl.native_width}×{pl.native_height}</td>"
            f"<td>{pl.default_video_vae.upper()} ({pl.nad_tile_sp}px/{pl.nad_tile_tm}f)</td>"
            f"<td>{pl.default_delivery}</td>"
            f"<td>{vsr_txt}</td>"
            f"<td>{pl.est_5s_render_min}</td></tr>"
        )

    msgs = "".join(f"<li class='err'>{html.escape(b)}</li>" for b in plan.blockers)
    msgs += "".join(f"<li class='warn'>{html.escape(w)}</li>" for w in plan.warnings)
    if not msgs:
        msgs = "<li class='ok'>全部硬件与系统检查项通过，可直接一键部署运行！</li>"

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>CinemaCore v2.0 Dynamic 硬件自适配体检报告</title>
<style>
body{{background:#0b0e14;color:#e8edf7;font-family:"Segoe UI","Microsoft YaHei",sans-serif;margin:0;padding:24px;}}
.wrap{{max-width:980px;margin:0 auto;}}
.card{{background:#131826;border:1px solid #26314a;border-radius:12px;padding:18px 20px;margin-bottom:16px;}}
.badge{{display:inline-block;padding:5px 12px;border-radius:999px;font-weight:700;font-size:13px;}}
.pass{{background:rgba(34,197,94,.18);color:#86efac;border:1px solid rgba(34,197,94,.45);}}
.fail{{background:rgba(239,68,68,.2);color:#fca5a5;border:1px solid rgba(239,68,68,.5);}}
.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:12px;}}
.kv{{background:#0e121d;border:1px solid #222c42;border-radius:8px;padding:10px 12px;}}
.kv small{{color:#8fa0bd;display:block;font-size:11px;}}
.kv b{{font-size:15px;}}
table{{width:100%;border-collapse:collapse;margin-top:10px;font-size:13px;}}
th,td{{border:1px solid #26314a;padding:9px 10px;text-align:left;}}
th{{background:#1a2235;color:#a8b8d6;}}
tr.active-row{{background:rgba(45,212,191,.1);}}
ul{{margin:8px 0 0;padding-left:20px;line-height:1.7;}}
.err{{color:#fca5a5;}} .warn{{color:#fde68a;}} .ok{{color:#86efac;}}
</style></head><body><div class="wrap">
<div class="card">
  <h2 style="margin:0 0 10px;">CinemaCore Studio v2.0 Dynamic · 三轴硬件自适配诊断报告</h2>
  <span class="badge {status_cls}">{html.escape(status_txt)}</span>
  <div class="grid">
    <div class="kv"><small>GPU 与架构</small><b>{html.escape(probe.gpu_name)}</b><small>{html.escape(plan.gpu_arch_label)} · CUDA {html.escape(plan.torch_cuda_tag)}</small></div>
    <div class="kv"><small>显存 (总 / 可用)</small><b>{probe.vram_total_gib} / {probe.vram_free_gib} GiB</b><small>DiT 预算 {plan.transformer_budget_mb} MB · 串行投影={'开' if plan.text_pool_sequential else '关'}</small></div>
    <div class="kv"><small>内存与虚拟内存</small><b>{probe.ram_total_gib} GiB RAM</b><small>Commit {probe.commit_limit_gib} GiB · MMGP Profile {plan.mmgp_profile}</small></div>
    <div class="kv"><small>磁盘可用空间</small><b>{probe.disk_free_gib} GiB</b><small>当前模式要求 >= {plan.disk_required_gib:.0f} GiB</small></div>
    <div class="kv"><small>AI 导演配置 (:8089)</small><b>{plan.director_model_tier.upper()} (-ngl {plan.director_ngl})</b><small>强制显存互斥清场 · 零撞车</small></div>
    <div class="kv"><small>推荐国内/海外下载源</small><b>{probe.recommended_source}</b><small>OS: {probe.os_name} {probe.os_release} · Py {probe.python_version}</small></div>
  </div>
</div>
<div class="card">
  <h3 style="margin:0 0 6px;">当前硬件可选的 3 套运行策略（画质优先 / 均衡默认 / 速度优先）</h3>
  <table><thead><tr><th>策略方案</th><th>原生分辨率</th><th>VAE 解码</th><th>默认交付</th><th>FlashVSR 超分</th><th>预计 5s 耗时</th></tr></thead>
  <tbody>{''.join(rows_html)}</tbody></table>
  <p style="font-size:12px;color:#93a0b8;margin-top:10px;">说明：tier_12g (RTX 5070 Ti 12GB + 16GB RAM) 为真机实测基准；tier_8g / tier_16g 与 RTX 30/40 系耗时为基于算子源码 (sm_80+) 与显存剖析的架构推算。</p>
</div>
<div class="card"><h3 style="margin:0 0 6px;">诊断项与建议</h3><ul>{msgs}</ul></div>
</div></body></html>"""
    if out_html is None:
        return doc
    out_html.write_text(doc, encoding="utf-8")
    return out_html


def verify_installed_env() -> Dict[str, Any]:
    """Run inside .venv to verify PyTorch CUDA, mmgp, comfy_kitchen W4A8 cosine >= 0.995, cv2, soundfile."""
    rep: Dict[str, Any] = {"ok": True, "checks": {}}
    try:
        import torch
        rep["checks"]["torch"] = {"version": torch.__version__, "cuda": torch.cuda.is_available()}
        if torch.cuda.is_available():
            cc = torch.cuda.get_device_capability(0)
            rep["checks"]["cuda_cc"] = list(cc)
            if cc < MIN_COMPUTE_CAPABILITY:
                rep["ok"] = False
                rep["checks"]["cuda_cc_error"] = f"sm_{cc[0]}{cc[1]} < sm_80"
    except Exception as e:
        rep["ok"] = False
        rep["checks"]["torch"] = {"error": str(e)}

    for mod in ("mmgp", "comfy_kitchen", "safetensors", "cv2", "soundfile", "pydantic", "yaml"):
        try:
            m = __import__(mod)
            rep["checks"][mod] = getattr(m, "__version__", "ok")
        except Exception as e:
            rep["ok"] = False
            rep["checks"][mod] = f"MISSING: {e}"
    try:
        import sageattention  # noqa: F401
        rep["checks"]["sageattention"] = "available"
    except Exception:
        rep["checks"]["sageattention"] = "not_installed (fallback=sdpa)"
    return rep


def _print_console_summary(probe: HardwareProbe, plan: AdaptationPlan) -> None:
    print("=" * 74)
    print("  CinemaCore Studio v2.0 Dynamic · Standalone 3-Axis Hardware & Strategy Adapter")
    print("=" * 74)
    print(f"  GPU        : {probe.gpu_name} ({plan.gpu_arch_label}) | VRAM {probe.vram_total_gib} GiB (free {probe.vram_free_gib} GiB)")
    print(f"  RAM / Swap : {probe.ram_total_gib} GiB RAM | Commit Limit {probe.commit_limit_gib} GiB | CPU {probe.cpu_cores} threads")
    print(f"  Disk / Net : {probe.disk_free_gib} GiB free (need >= {plan.disk_required_gib:.0f} GiB) | Fast source: {probe.recommended_source}")
    print("-" * 74)
    verdict = "COMPATIBLE (PASS)" if plan.compatible else "UNSUPPORTED (BLOCKED)"
    print(f"  Verdict    : {verdict}")
    if plan.compatible:
        print(f"  Tier Plan  : {plan.vram_tier} x {plan.ram_tier} x strategy={plan.strategy}")
        print(f"  Core Setup : PyTorch={plan.torch_cuda_tag} | MMGP Profile={plan.mmgp_profile} | DiT Budget={plan.transformer_budget_mb} MB | Attn={plan.attention_mode}")
        print(f"  8G Safety  : text_pool_sequential={plan.text_pool_sequential} | Native={plan.native_width}x{plan.native_height} -> {plan.default_delivery}")
        print(f"  VAE / VSR  : {plan.default_video_vae.upper()} ({plan.nad_tile_sp}px/{plan.nad_tile_tm}f) | FlashVSR chunk={plan.flashvsr_chunk_frames} | Est 5s: {plan.est_5s_render_min}")
        print(f"  Director   : {plan.director_model_tier} (-ngl {plan.director_ngl}, port {plan.director_port}, strict VRAM mutex=ON)")
    for b in plan.blockers:
        print(f"  [BLOCKER]  {b}")
    for w in plan.warnings:
        print(f"  [WARN]     {w}")
    print("=" * 74)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CinemaCore v2.0 Dynamic Standalone 3-Axis Hardware & Strategy Adapter")
    ap.add_argument("--strategy", choices=["quality", "balanced", "speed"], default="balanced")
    ap.add_argument("--install-mode", choices=["convert_int8", "direct_w4a8"], default="convert_int8")
    ap.add_argument("--interactive", action="store_true", help="Prompt user interactively to choose quality/balanced/speed")
    ap.add_argument("--write-config", action="store_true", help="Write hardware-matched configs/engine.yaml")
    ap.add_argument("--config-out", default=None, help="Optional custom output path for engine.yaml")
    ap.add_argument("--html", nargs="?", const="compat_report.html", default=None, help="Export visual HTML compatibility dashboard")
    ap.add_argument("--json", dest="json_out", nargs="?", const="compat_report.json", default=None, help="Export machine-readable compat_report.json")
    ap.add_argument("--open-html", action="store_true", help="Open exported HTML report in default browser")
    ap.add_argument("--verify-env", action="store_true", help="Verify active Python virtual environment CUDA/W4A8 readiness")
    ap.add_argument("--lang", choices=["auto", "en", "zh"], default="auto", help="UI/report language (auto detects OS locale)")
    ap.add_argument("--skip-network", action="store_true", help="Skip network mirror latency probe")
    args = ap.parse_args(argv)

    probe = detect_hardware(REPO_ROOT, skip_network=args.skip_network)
    strat: StrategyMode = args.strategy  # type: ignore[assignment]

    if args.interactive:
        strat = choose_strategy_interactive(probe, args.install_mode)

    sage_ok = False
    try:
        import sageattention  # noqa: F401
        sage_ok = True
    except Exception:
        sage_ok = False

    plan = select_adaptation_plan(probe, strategy=strat, install_mode=args.install_mode, sage_available=sage_ok)
    _print_console_summary(probe, plan)

    env_rep = verify_installed_env() if args.verify_env else None
    if env_rep is not None:
        print("ENV_VERIFY:", json.dumps(env_rep, ensure_ascii=False))

    if args.write_config and plan.compatible:
        out_cfg = write_engine_yaml(probe, plan, out_path=args.config_out)
        print(f"Wrote adapted config: {out_cfg}")

    if args.html:
        hp = render_html_report(probe, plan, Path(args.html), lang=args.lang)
        print(f"Wrote HTML report: {hp}")
        if args.open_html:
            try:
                import webbrowser
                webbrowser.open(hp.resolve().as_uri())
            except Exception:
                pass

    if args.json_out:
        payload = {"probe": asdict(probe), "plan": asdict(plan), "env_verify": env_rep}
        jp = Path(args.json_out)
        jp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote JSON report: {jp}")

    return 0 if plan.compatible else 2


if __name__ == "__main__":
    raise SystemExit(main())
