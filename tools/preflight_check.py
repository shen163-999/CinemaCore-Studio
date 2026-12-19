# -*- coding: utf-8 -*-
"""CinemaCore V2 Dynamic — Startup Environment Preflight Guard (RTX 30+ / SM86+ / CUDA 13.0).

Fast (< 0.3s, zero PyTorch import!) buyer-friendly preflight checks:
  1. Pure ASCII & space-free installation path (prevents OpenCV/FFmpeg/CUDA path errors)
  2. NVIDIA GPU presence, Compute Capability >= 8.0 (RTX 30/40/50+), and VRAM >= 7.5 GB
  3. NVIDIA Driver >= 580.00 (minimum Windows driver required by PyTorch 2.10.0 + CUDA 13.0)
  4. Physical RAM <= 16 GB & Pagefile advisory (non-blocking warning when system memory is tight)
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

V2_ROOT = Path(__file__).resolve().parents[1]
MIN_COMPUTE_CAP = 8.0
MIN_VRAM_GB = 7.5
MIN_DRIVER_CUDA13 = 580.0


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _get_memory_gb() -> tuple[float, float]:
    st = _MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    if os.name == "nt" and ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        phys = st.ullTotalPhys / (1024 ** 3)
        commit_limit = st.ullTotalPageFile / (1024 ** 3)
        return round(phys, 2), round(max(0.0, commit_limit - phys), 2)
    return 32.0, 16.0


def _show_popup(title: str, text: str, is_error: bool = True) -> None:
    if os.name != "nt":
        return
    flags = (0x10 if is_error else 0x30) | 0x40000  # MB_ICONERROR / MB_ICONWARNING | MB_TOPMOST
    try:
        ctypes.windll.user32.MessageBoxW(0, text, title, flags)
    except Exception:
        pass


def run_preflight() -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []
    info: Dict[str, Any] = {"root": str(V2_ROOT)}

    # 1. Pure ASCII + no-space install path check
    root_str = str(V2_ROOT)
    has_non_ascii = any(ord(ch) > 127 for ch in root_str)
    has_space = " " in root_str
    info["path_ascii_nospace_ok"] = not (has_non_ascii or has_space)
    if has_non_ascii or has_space:
        errors.append(
            f"【路径不合规】当前目录包含中文或空格：\n  {root_str}\n"
            f"请将整个软件文件夹移动到纯英文、无空格的路径（例如 D:\\CinemaCore_V2）后再启动。"
        )

    # 2 & 3. NVIDIA GPU, Compute Cap >= 8.0, VRAM >= 7.5 GB, Driver >= 580.0 (CUDA 13.0)
    gpu_ok = False
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).strip()
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        if not lines:
            raise RuntimeError("nvidia-smi returned empty output")
        parts = [p.strip() for p in lines[0].split(",")]
        g_name = parts[0]
        g_cap = float(parts[1])
        g_vram_gb = round(float(parts[2]) / 1024.0, 2)
        g_drv_str = parts[3]
        m_drv = re.match(r"(\d+(?:\.\d+)?)", g_drv_str)
        g_drv = float(m_drv.group(1)) if m_drv else 0.0
        info.update({
            "gpu_name": g_name,
            "compute_cap": g_cap,
            "vram_gb": g_vram_gb,
            "driver_version": g_drv_str,
        })
        gpu_ok = True
        if g_cap < MIN_COMPUTE_CAP:
            errors.append(
                f"【显卡架构不支持】检测到显卡：{g_name}（算力 SM {g_cap:.1f}）。\n"
                f"本版本最低要求 NVIDIA RTX 30 系及以上（SM 8.0+，不支持 RTX 20 系 / GTX 16 系）。"
            )
        if g_vram_gb < MIN_VRAM_GB:
            errors.append(
                f"【显存不足】检测到显存：{g_vram_gb:.2f} GB（{g_name}）。\n"
                f"最低要求 8GB 独立显存（>= 7.5 GB 可用物理显存）。"
            )
        if g_drv < MIN_DRIVER_CUDA13:
            errors.append(
                f"【显卡驱动版本过低】当前 NVIDIA 驱动版本：{g_drv_str}。\n"
                f"内置引擎基于 PyTorch 2.10 + CUDA 13.0，最低要求 NVIDIA 驱动 >= {MIN_DRIVER_CUDA13:.2f}，请先前往官网或 NVIDIA App 更新驱动。"
            )
    except Exception as exc:
        info["gpu_error"] = str(exc)
        errors.append(
            "【未检测到可用的 NVIDIA 独立显卡】\n"
            "无法调用 nvidia-smi，请确认电脑配备 NVIDIA RTX 30/40/50 系独显（>=8GB）并已正确安装官方驱动。"
        )

    # 4. Physical RAM <= 16 GB & Pagefile advisory
    phys_gb, pf_gb = _get_memory_gb()
    info["ram_total_gb"] = phys_gb
    info["pagefile_extra_gb"] = pf_gb
    if phys_gb <= 16.5:
        if pf_gb < 12.0:
            warnings.append(
                f"检测到本机为 {phys_gb:.1f} GB 物理内存且系统虚拟内存仅约 {pf_gb:.1f} GB。\n"
                f"建议在 Windows 高级系统设置中保持“自动管理所有驱动器的分页文件大小”或设置 >=16GB 虚拟内存，并关闭大型浏览器标签页以防长片闪退。"
            )
        else:
            info["ram_advisory"] = f"16GB RAM detected (pagefile headroom ~{pf_gb:.1f} GB OK); recommend closing heavy browsers during 8s-10s renders."

    return {
        "ok": len(errors) == 0,
        "gpu_detected": gpu_ok,
        "errors": errors,
        "warnings": warnings,
        "info": info,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CinemaCore V2 Startup Preflight Guard")
    ap.add_argument("--gui", action="store_true", help="Show native Windows MessageBox on errors/critical warnings")
    ap.add_argument("--json", action="store_true", help="Output JSON report")
    args = ap.parse_args()

    rep = run_preflight()
    if args.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        if rep["ok"]:
            i = rep["info"]
            print(f"[Preflight OK] {i.get('gpu_name')} (SM {i.get('compute_cap')}, {i.get('vram_gb')}GB, Driver {i.get('driver_version')}) | RAM {i.get('ram_total_gb')}GB")
            for w in rep["warnings"]:
                print(f"[Preflight WARN] {w}")
        else:
            for e in rep["errors"]:
                print(f"[Preflight BLOCK] {e}", file=sys.stderr)

    if not rep["ok"]:
        if args.gui:
            _show_popup(
                "CinemaCore V2 — 运行环境未通过检测",
                "\n\n".join(rep["errors"]),
                is_error=True,
            )
        return 1

    if rep["warnings"] and args.gui:
        _show_popup(
            "CinemaCore V2 — 内存优化提示",
            "\n\n".join(rep["warnings"]),
            is_error=False,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
