# -*- coding: utf-8 -*-
"""CinemaCore Studio v1.3 — Standalone Portable Production Workbench (apps/studio_app.py).

Zero external web dependencies (Python stdlib ThreadingHTTPServer).
Architecture:
  - Runs lightweight HTTP server (~30 MB RAM, 0 MB VRAM idle) on 127.0.0.1:8199.
  - Executes each render in an isolated GPU subprocess via `apps/cli_render.py` using
    the auto-configured virtual environment Python so 100% of VRAM is guaranteed
    freed immediately after every shot and cancellation is instantaneous & clean.
  - Enforces strict VRAM/RAM mutual exclusion between Director LLM (port 8089) and
    LTX-2.5 / FlashVSR via `stop_director_and_wait_vram_free()`.
  - Supports live 3-axis hardware/strategy switching (`quality` / `balanced` / `speed`)
    via `/api/strategy` backed by `adapter/cinemacore_adapter.py`.
"""
from __future__ import annotations

import atexit
import base64
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

_CINEMACORE_ROOT_STR = str(Path(__file__).resolve().parents[1])
if _CINEMACORE_ROOT_STR not in sys.path:
    sys.path.insert(0, _CINEMACORE_ROOT_STR)

from apps.director_bridge import (
    director_status,
    expand_idea_with_director,
    stop_director_and_wait_vram_free,
    stop_director_server,
)
from core.dynamic_router import DEFAULT_DETAIL_WEIGHTS, sanitize_detail_weights
from core.env import CINEMACORE_ROOT, load_engine_config

STUDIO_PORT = int(os.environ.get("CINEMACORE_STUDIO_PORT", "8199"))
APPS_DIR = CINEMACORE_ROOT / "apps"
UI_HTML_PATH = APPS_DIR / "studio_ui.html"
CLI_SCRIPT = APPS_DIR / "cli_render.py"
UPSCALE_CLI_SCRIPT = APPS_DIR / "upscale_cli.py"
STUDIO_OUTPUTS = CINEMACORE_ROOT / "outputs" / "studio_renders"
FIRST_FRAME_UPLOADS = CINEMACORE_ROOT / "tmp" / "first_frames"
BENCHMARK_DIRS = [
    STUDIO_OUTPUTS,
    CINEMACORE_ROOT / "outputs",
]
STUDIO_OUTPUTS.mkdir(parents=True, exist_ok=True)
FIRST_FRAME_UPLOADS.mkdir(parents=True, exist_ok=True)


def _resolve_gpu_python() -> Path:
    try:
        cfg = load_engine_config()
        p = str(cfg.get("environments", {}).get("gpu_python") or "").strip()
        if p and Path(p).is_file():
            return Path(p)
    except Exception:
        pass
    venv_py = (
        CINEMACORE_ROOT / ".venv" / "Scripts" / "python.exe"
        if sys.platform == "win32"
        else CINEMACORE_ROOT / ".venv" / "bin" / "python"
    )
    return venv_py if venv_py.is_file() else Path(sys.executable)


def _active_profile_summary(reload_cfg: bool = False) -> Dict[str, Any]:
    try:
        cfg = load_engine_config(reload=reload_cfg)
    except Exception:
        cfg = {}
    hw = cfg.get("hardware") or {}
    ltx = (cfg.get("models") or {}).get("ltx25") or {}
    dcfg = cfg.get("director") or {}
    return {
        "vram_tier": str(hw.get("vram_tier") or "tier_12g"),
        "ram_tier": str(hw.get("ram_tier") or "ram_16g"),
        "strategy": str(hw.get("strategy") or "balanced"),
        "gpu_arch": str(hw.get("gpu_arch") or "sm_80+"),
        "attention_mode": str(hw.get("attention_mode") or "sdpa"),
        "mmgp_profile": int(hw.get("mmgp_profile", 5) or 5),
        "transformer_budget_mb": int(hw.get("transformer_budget_mb", 7500) or 7500),
        "text_pool_sequential": bool(hw.get("text_pool_sequential", False)),
        "native_width": int(hw.get("native_width", 1280) or 1280),
        "native_height": int(hw.get("native_height", 704) or 704),
        "default_video_vae": str(ltx.get("default_video_vae") or (cfg.get("routing") or {}).get("default_video_vae") or "nad"),
        "default_delivery": str(hw.get("default_delivery") or "720p_16x9"),
        "max_single_window_s": float(hw.get("max_single_window_s", 10.0) or 10.0),
        "allow_long_take": bool(hw.get("allow_long_take", True)),
        "vram_min_free_render_mb": int(hw.get("vram_min_free_render_mb", 7600) or 7600),
        "vram_min_free_vsr_mb": int(hw.get("vram_min_free_vsr_mb", 7000) or 7000),
        "director_tier": str(dcfg.get("model_tier") or "qwen3_8b"),
        "director_ngl": int(dcfg.get("ngl", 999) or 999),
    }


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

_JOB_LOCK = threading.Lock()
_CURRENT_PROC: Optional[subprocess.Popen] = None
_HTTP_SERVER: Optional[ThreadingHTTPServer] = None
atexit.register(stop_director_server)
_JOB_STATE: Dict[str, Any] = {
    "status": "idle",  # idle | running | done | error | cancelled
    "shot_id": "",
    "started_at": 0.0,
    "finished_at": 0.0,
    "duration_s": 0.0,
    "delivery": "",
    "out_mp4": "",
    "result": None,
    "error": "",
    "logs": [],
}


def _append_log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    with _JOB_LOCK:
        _JOB_STATE["logs"].append(line)
        if len(_JOB_STATE["logs"]) > 200:
            _JOB_STATE["logs"] = _JOB_STATE["logs"][-200:]


def query_hardware_status() -> Dict[str, Any]:
    gpu = {"name": "NVIDIA GPU", "util_pct": 0, "vram_used_mb": 0, "vram_total_mb": 0, "temp_c": 0}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) >= 5:
            gpu = {
                "name": parts[0],
                "util_pct": int(float(parts[1])),
                "vram_used_mb": int(float(parts[2])),
                "vram_total_mb": int(float(parts[3])),
                "temp_c": round(float(parts[4]), 1),
            }
    except Exception:
        pass

    ram = {"free_gb": 0.0, "total_gb": 0.0, "used_pct": 0}
    try:
        import psutil
        vm = psutil.virtual_memory()
        ram = {
            "free_gb": round(vm.available / (1024**3), 2),
            "total_gb": round(vm.total / (1024**3), 2),
            "used_pct": int(round(vm.percent)),
        }
    except Exception:
        if sys.platform == "win32":
            try:
                import ctypes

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
                    ram = {
                        "free_gb": round(st.ullAvailPhys / (1024**3), 2),
                        "total_gb": round(st.ullTotalPhys / (1024**3), 2),
                        "used_pct": int(st.dwMemoryLoad),
                    }
            except Exception:
                pass

    return {"gpu": gpu, "ram": ram}


def check_prompt_physics(prompt: str, duration_s: float = 5.0) -> Dict[str, Any]:
    """Zero-GPU rule-based physical prompt audit (catches proven 22B failure modes before rendering)."""
    p = (prompt or "").strip()
    low = p.lower()
    warnings: List[Dict[str, str]] = []
    tips: List[str] = []

    if not p:
        return {"ok": False, "warnings": [{"level": "error", "code": "empty", "msg": "提示词不能为空"}], "tips": []}

    # 1. Pink-elephant negative tokens in CFG=1.0 Distilled mode
    pink_hits = re.findall(
        r"\b(zero oil|no oil|zero glossy|no glossy|zero sweat|no sweat|not oily|non-greasy|no glare|no grain|no blur|no artificial sharpening|zero blur)\b",
        low,
    )
    if pink_hits:
        warnings.append({
            "level": "warn",
            "code": "pink_elephant",
            "msg": f"检测到蒸馏版禁用否定词 {sorted(set(pink_hits))}（CFG=1.0 会反向激活负面特征），请改用正向材质描述如 'dry matte natural skin texture'",
        })

    # 2. Crushed-black dark room / milky flat haze traps
    if re.search(r"\b(dark room interior|rich true blacks|pitch black background|deep black shadows)\b", low):
        warnings.append({
            "level": "warn",
            "code": "crushed_black",
            "msg": "检测到易导致死黑的描述，建议改用 'natural 2.5:1 window key balanced by soft pale interior wall bounce'",
        })
    if re.search(r"\b(flat lighting|low[- ]contrast|washed out|hazy soft)\b", low):
        warnings.append({
            "level": "warn",
            "code": "milky_haze",
            "msg": "检测到易导致雾蒙蒙发灰的低对比词，建议保持自然清晰电影反差",
        })

    # 3. Open-cup liquid / bottom-edge prop risk (allow explicitly centered pouring macros)
    has_liquid_prop = bool(re.search(r"\b(mug|cup|coffee|tea|wine|glass|liquid|water)\b", low))
    has_edge_or_pull = bool(re.search(r"\b(bottom edge|sets down|set down|pulling back|pulls back|tabletop)\b", low))
    has_uncentered_cup = bool(re.search(r"\b(mug|coffee cup)\b", low) and "close-up" in low and "centered" not in low)
    if has_liquid_prop and (has_edge_or_pull or has_uncentered_cup):
        warnings.append({
            "level": "warn",
            "code": "liquid_prop_edge",
            "msg": "敞口液体杯靠近近景底边或拉远镜头容易出现液面翻色/变形，建议杯体全程居中入画或改用不透明带盖杯/简化杯子交互",
        })

    # 4. Headroom guard on standing-up shots
    if re.search(r"\b(stands up|stand up|rises to|rising to|gets up)\b", low) and "headroom" not in low:
        warnings.append({
            "level": "warn",
            "code": "headroom",
            "msg": "起立镜头容易触发头顶切边，建议补充 'generous headroom above the head'",
        })

    # 5. Action overload in <= 5s clips
    action_verbs = re.findall(
        r"\b(sets down|stands up|turns|walks|runs|draws|slashes|picks up|sits down|pulls back|reaches|opens)\b",
        low,
    )
    if float(duration_s) <= 5.5 and len(set(action_verbs)) >= 3:
        warnings.append({
            "level": "warn",
            "code": "action_overload",
            "msg": f"5 秒内塞入了 {len(set(action_verbs))} 个大幅动作（{', '.join(sorted(set(action_verbs)))}），易产生运动重影；建议拉长至 8–10 秒单窗直出，或精简为 1–2 个从容动作",
        })

    # 6. Thin-blade fast combat ceiling reminder
    if re.search(r"\b(unsheath|scabbard|sword fight|fast slash|rapid slash|blade clash|martial arts)\b", low) or (
        "sword" in low and re.search(r"\b(swings?|slashes?|strikes?)\b", low) and re.search(r"\b(ten|multiple|rapid|fast|flurry)\b", low)
    ):
        warnings.append({
            "level": "warn",
            "code": "blade_ceiling",
            "msg": "快速拔剑出鞘/高速连斩属于 22B 潜空间网格物理上限，建议改用“起势切静/收势慢镜”代替高速穿插动作",
        })

    if not warnings:
        tips.append("提示词符合 Pure Distilled W4A8 物理光影规范，可以直接渲染。")

    return {"ok": True, "warnings": warnings, "tips": tips}


def release_idle_vram() -> Dict[str, Any]:
    """Stop ONLY CinemaCore's own port-8089 director server and confirm VRAM release."""
    stop_res = stop_director_and_wait_vram_free(timeout_sec=10.0)
    killed = [f"CinemaCore-Director(PID={stop_res['stopped_pid']})"] if stop_res.get("stopped_pid") else []
    return {"ok": True, "killed": killed, "vram_release": stop_res, "hardware": query_hardware_status()}


def _check_vram_free_mb(min_free_mb: int) -> tuple[bool, int]:
    hw = query_hardware_status()["gpu"]
    free_mb = max(0, int(hw["vram_total_mb"]) - int(hw["vram_used_mb"]))
    return (free_mb >= min_free_mb, free_mb)


def _list_gallery_items() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for folder in BENCHMARK_DIRS:
        if not folder.is_dir():
            continue
        for mp4 in sorted(folder.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True):
            key = str(mp4.resolve()).lower()
            if key in seen:
                continue
            seen.add(key)
            qc_data: Optional[Dict[str, Any]] = None
            weights_data: Optional[Dict[str, Any]] = None
            shot_meta_type: Optional[str] = None
            qc_file = mp4.with_suffix(".mp4.qc.json")
            if not qc_file.is_file():
                qc_file = Path(str(mp4)[:-4] + ".qc.json")
            if qc_file.is_file():
                try:
                    raw = json.loads(qc_file.read_text(encoding="utf-8"))
                    qc_data = raw.get("qc") if isinstance(raw, dict) and "qc" in raw else raw
                    if isinstance(raw, dict):
                        weights_data = raw.get("applied_weights") or raw.get("upscale")
                        shot_meta_type = raw.get("shot_type")
                except Exception:
                    qc_data = None
            rel_group = folder.name
            items.append({
                "name": mp4.name,
                "group": rel_group,
                "deletable": (folder.resolve() == STUDIO_OUTPUTS.resolve()),
                "path": str(mp4),
                "size_mb": round(mp4.stat().st_size / (1024**2), 2),
                "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(mp4.stat().st_mtime)),
                "mtime_ts": mp4.stat().st_mtime,
                "url": f"/media?path={urllib.parse.quote(str(mp4))}",
                "qc": qc_data,
                "weights": weights_data,
                "shot_type": shot_meta_type,
            })
    items.sort(key=lambda x: x["mtime_ts"], reverse=True)
    return items[:40]


def _run_render_worker(params: Dict[str, Any]) -> None:
    global _CURRENT_PROC
    prompt = str(params.get("prompt") or "").strip()
    duration_s = max(3.0, min(25.0, float(params.get("duration_s") or 5.0)))
    shot_type = str(params.get("shot_type") or "acting")
    lighting = str(params.get("lighting") or "daylight")
    motion = str(params.get("motion") or "medium")
    camera_motion = str(params.get("camera_motion") or "static")
    delivery = str(params.get("delivery") or "720p_16x9")
    loudness = str(params.get("loudness") or "dialogue")
    seed_raw = int(params.get("seed") if params.get("seed") is not None else -1)
    seed = int(time.time()) % 2147483647 if seed_raw < 0 else seed_raw
    first_frame = str(params.get("first_frame") or "").strip()

    # Auto-align shot_type for tracking/dynamic shots so qc_gate uses motion-aware threshold
    eff_shot_type = "long_take" if (camera_motion == "tracking" and shot_type in ("acting", "portrait")) else shot_type

    raw_weights = dict(params.get("weights") or {})
    if params.get("vsr_strength") is not None:
        raw_weights.setdefault("vsr_strength", params.get("vsr_strength"))
    if params.get("first_frame_strength") is not None:
        raw_weights.setdefault("first_frame_strength", params.get("first_frame_strength"))
    clean_w = sanitize_detail_weights(raw_weights, shot_type=eff_shot_type)

    ts_tag = time.strftime("%Y%m%d_%H%M%S")
    safe_prefix = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(params.get("title") or "shot")).strip("_")[:28] or "shot"
    shot_id = f"{safe_prefix}_{ts_tag}"
    out_mp4 = STUDIO_OUTPUTS / f"{shot_id}_{delivery}.mp4"
    qc_json = Path(str(out_mp4)[:-4] + ".qc.json")

    prof = _active_profile_summary(reload_cfg=True)
    gpu_py = _resolve_gpu_python()
    cmd = [
        str(gpu_py),
        str(CLI_SCRIPT),
        "--prompt", prompt,
        "--out", str(out_mp4),
        "--shot-id", shot_id,
        "--duration", str(duration_s),
        "--shot-type", eff_shot_type,
        "--lighting", lighting,
        "--motion", motion,
        "--camera-motion", camera_motion,
        "--seed", str(seed),
        "--delivery", delivery,
        "--vsr-strength", str(clean_w["vsr_strength"]),
        "--text-amp", str(clean_w["text_amp_strength"]),
        "--text-amp-blocks", str(clean_w["text_amp_blocks"]),
        "--text-amp-focus", str(clean_w["text_amp_spatial_focus"]),
        "--stage2-steps", str(clean_w["stage2_steps"]),
        "--dfr-boost", str(clean_w["dfr_boost"]),
        "--sensor-grain", str(clean_w["sensor_grain_intensity"]),
        "--optical-warmth", str(clean_w["optical_warmth"]),
        "--optical-contrast", str(clean_w["optical_contrast"]),
        "--loudness", loudness,
        "--budget-mb", str(prof["transformer_budget_mb"]),
        "--qc-json", str(qc_json),
    ]
    if first_frame and Path(first_frame).is_file():
        cmd.extend(["--first-frame", first_frame, "--first-frame-strength", str(clean_w["first_frame_strength"])])

    # Strict VRAM/RAM mutual-exclusion barrier: terminate Director LLM and verify VRAM release before LTX-2.5
    rel = stop_director_and_wait_vram_free(timeout_sec=12.0, min_free_mb=prof["vram_min_free_render_mb"])
    if rel.get("was_running"):
        _append_log(
            f"已关闭 AI 导演进程 (PID={rel.get('stopped_pid')}) 并等待显存清场: "
            f"{rel['vram_before_mb']} MiB -> {rel['vram_after_mb']} MiB (空闲 {rel['free_mb']} MiB, 耗时 {rel['waited_s']}s)"
        )
    mode_desc = "原潜空间 25f 无缝长镜" if duration_s >= 11.5 else "单窗原生直出（0切点）"
    _append_log(
        f"启动任务 {shot_id} | {prof['vram_tier']}/{prof['strategy']} ({prof['native_width']}x{prof['native_height']}, {prof['default_video_vae']}) | "
        f"{duration_s}s {mode_desc} | {lighting} | {delivery} | {loudness} | "
        f"attn={clean_w['text_amp_strength']:.2f} s2={clean_w['stage2_steps']} dfr={clean_w['dfr_boost']:.2f} "
        f"grain={clean_w['sensor_grain_intensity']:.3f} warm={clean_w['optical_warmth']:+.2f} cont={clean_w['optical_contrast']:.2f} | seed={seed}"
    )

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        with _JOB_LOCK:
            _CURRENT_PROC = proc

        res_obj: Optional[Dict[str, Any]] = None
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.strip()
            if not s:
                continue
            if s.startswith("CINEMACORE_RESULT_JSON:"):
                try:
                    res_obj = json.loads(s.split("CINEMACORE_RESULT_JSON:", 1)[1])
                except Exception:
                    pass
                _append_log("渲染与广电母版封装完成，已通过零显存 QC 门禁。")
            else:
                _append_log(s[:220])

        rc = proc.wait()
        with _JOB_LOCK:
            was_cancelled = (_JOB_STATE["status"] == "cancelled")
            _CURRENT_PROC = None
            if was_cancelled:
                _JOB_STATE["finished_at"] = time.time()
                return
            if rc == 0 and out_mp4.is_file():
                _JOB_STATE["status"] = "done"
                _JOB_STATE["out_mp4"] = str(out_mp4)
                _JOB_STATE["result"] = res_obj
                _JOB_STATE["finished_at"] = time.time()
                _append_log(f"✅ 成片就绪: {out_mp4.name}")
            else:
                _JOB_STATE["status"] = "error"
                _JOB_STATE["error"] = f"渲染进程异常退出 (rc={rc})"
                _JOB_STATE["finished_at"] = time.time()
                _append_log(f"❌ 渲染失败 (rc={rc})")
    except Exception as e:
        with _JOB_LOCK:
            _CURRENT_PROC = None
            if _JOB_STATE["status"] != "cancelled":
                _JOB_STATE["status"] = "error"
                _JOB_STATE["error"] = str(e)
                _JOB_STATE["finished_at"] = time.time()
        _append_log(f"❌ 内部异常: {e}")


def _run_upscale_worker(in_mp4_str: str, scale: float, detail_strength: float = 0.58) -> None:
    global _CURRENT_PROC
    prof = _active_profile_summary(reload_cfg=True)
    rel = stop_director_and_wait_vram_free(timeout_sec=12.0, min_free_mb=prof["vram_min_free_vsr_mb"])
    if rel.get("was_running"):
        _append_log(
            f"超分前已关闭 AI 导演并释放显存: {rel['vram_before_mb']} MiB -> {rel['vram_after_mb']} MiB (空闲 {rel['free_mb']} MiB)"
        )
    in_p = Path(in_mp4_str).resolve()
    tag = f"2k_vsr_{int(round(detail_strength*100))}" if scale >= 1.9 else f"1080p_vsr_{int(round(detail_strength*100))}"
    out_mp4 = STUDIO_OUTPUTS / f"{in_p.stem}_{tag}.mp4"
    cmd = [
        str(_resolve_gpu_python()),
        str(UPSCALE_CLI_SCRIPT),
        "--in", str(in_p),
        "--out", str(out_mp4),
        "--scale", str(scale),
        "--detail-strength", str(detail_strength),
        "--loudness", "keep",
    ]
    _append_log(f"✨ 启动 FlashVSR x{scale} 柔和超分 (强度={detail_strength:.2f}): {in_p.name} -> {out_mp4.name}")
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        with _JOB_LOCK:
            _CURRENT_PROC = proc
        res_obj = None
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.strip()
            if not s:
                continue
            if s.startswith("CINEMACORE_UPSCALE_JSON:"):
                try:
                    res_obj = json.loads(s.split("CINEMACORE_UPSCALE_JSON:", 1)[1])
                except Exception:
                    pass
                _append_log("✨ FlashVSR+ 超分与 BT.709 16:9 封装完成。")
            else:
                _append_log(s[:220])
        rc = proc.wait()
        with _JOB_LOCK:
            was_cancelled = (_JOB_STATE["status"] == "cancelled")
            _CURRENT_PROC = None
            if was_cancelled:
                _JOB_STATE["finished_at"] = time.time()
                return
            if rc == 0 and out_mp4.is_file():
                _JOB_STATE["status"] = "done"
                _JOB_STATE["out_mp4"] = str(out_mp4)
                _JOB_STATE["result"] = res_obj
                _JOB_STATE["finished_at"] = time.time()
                _append_log(f"✅ 超分成片就绪: {out_mp4.name}")
            else:
                _JOB_STATE["status"] = "error"
                _JOB_STATE["error"] = f"FlashVSR+ 超分失败 (rc={rc})"
                _JOB_STATE["finished_at"] = time.time()
                _append_log(f"❌ 超分失败 (rc={rc})")
    except Exception as e:
        with _JOB_LOCK:
            _CURRENT_PROC = None
            if _JOB_STATE["status"] != "cancelled":
                _JOB_STATE["status"] = "error"
                _JOB_STATE["error"] = str(e)
                _JOB_STATE["finished_at"] = time.time()
        _append_log(f"❌ 超分异常: {e}")


def cancel_active_render() -> Dict[str, Any]:
    global _CURRENT_PROC
    with _JOB_LOCK:
        proc = _CURRENT_PROC
        if proc is None or _JOB_STATE["status"] != "running":
            return {"ok": True, "cancelled": False, "msg": "当前无运行中的任务"}
        _JOB_STATE["status"] = "cancelled"
        _JOB_STATE["error"] = "用户主动暂停"
        _JOB_STATE["finished_at"] = time.time()
    try:
        # Kill entire render child process tree by exact PID (cleans text_pool workers too on Windows & Linux)
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, text=True, timeout=8)
        else:
            try:
                import psutil
                parent = psutil.Process(proc.pid)
                for ch in parent.children(recursive=True):
                    try:
                        ch.terminate()
                    except Exception:
                        pass
                parent.terminate()
                _, alive = psutil.wait_procs(parent.children(recursive=True) + [parent], timeout=4)
                for p_al in alive:
                    try:
                        p_al.kill()
                    except Exception:
                        pass
            except Exception:
                proc.terminate()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
    except Exception:
        pass
    _append_log("⏹️ 已彻底终止渲染进程树并释放全部显存。")
    return {"ok": True, "cancelled": True}


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, obj: Any, code: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> Dict[str, Any]:
        n = int(self.headers.get("Content-Length", "0") or 0)
        if n <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:
            return {}

    def _serve_video(self, path_str: str) -> None:
        p = Path(path_str).resolve()
        # Strict sandbox: only allow files under <repo>/outputs
        allowed_root = (CINEMACORE_ROOT / "outputs").resolve()
        try:
            p.relative_to(allowed_root)
        except ValueError:
            self.send_error(403, "Forbidden")
            return
        if not p.is_file():
            self.send_error(404, "Not found")
            return
        size = p.stat().st_size
        ctype = mimetypes.guess_type(str(p))[0] or "video/mp4"
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            start_s, end_s = (rng[6:].split("-", 1) + [""])[:2]
            start = int(start_s) if start_s else 0
            end = int(end_s) if end_s else size - 1
            end = min(end, size - 1)
            length = max(0, end - start + 1)
            self.send_response(206)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            with open(p, "rb") as f:
                f.seek(start)
                rem = length
                while rem > 0:
                    chunk = f.read(min(256 * 1024, rem))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    rem -= len(chunk)
        else:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with open(p, "rb") as f:
                while True:
                    chunk = f.read(256 * 1024)
                    if not chunk:
                        break
                    self.wfile.write(chunk)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            html = UI_HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path == "/api/status":
            with _JOB_LOCK:
                job_snap = dict(_JOB_STATE)
                job_snap["logs"] = list(_JOB_STATE["logs"][-40:])
            self._send_json({
                "ok": True,
                "version": "CinemaCore Studio v1.3",
                "engine": "Pure Distilled W4A8 · 0 LoRA · 8+3 Euler · Native NAD · Local Weight Modulation",
                "hardware": query_hardware_status(),
                "profile": _active_profile_summary(),
                "director": director_status(),
                "default_weights": dict(DEFAULT_DETAIL_WEIGHTS),
                "job": job_snap,
            })
            return

        if parsed.path == "/api/strategy":
            self._send_json({"ok": True, "profile": _active_profile_summary(reload_cfg=True)})
            return

        if parsed.path == "/first_frame_preview":
            qs = urllib.parse.parse_qs(parsed.query)
            fname = os.path.basename((qs.get("name") or [""])[0])
            fp = (FIRST_FRAME_UPLOADS / fname).resolve()
            try:
                fp.relative_to(FIRST_FRAME_UPLOADS.resolve())
            except ValueError:
                self.send_error(403, "Forbidden")
                return
            if not fp.is_file():
                self.send_error(404, "Not Found")
                return
            raw_b = fp.read_bytes()
            ctype = mimetypes.guess_type(str(fp))[0] or "image/png"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw_b)))
            self.end_headers()
            self.wfile.write(raw_b)
            return

        if parsed.path == "/api/gallery":
            self._send_json({"ok": True, "items": _list_gallery_items()})
            return

        if parsed.path == "/api/guide":
            qs = urllib.parse.parse_qs(parsed.query)
            lang = str((qs.get("lang") or ["en"])[0]).strip().lower()
            readme = (
                CINEMACORE_ROOT / "README_ZH.md"
                if lang.startswith("zh") and (CINEMACORE_ROOT / "README_ZH.md").is_file()
                else CINEMACORE_ROOT / "README.md"
            )
            text = readme.read_text(encoding="utf-8") if readme.is_file() else ""
            self._send_json({"ok": True, "lang": lang, "markdown": text})
            return

        if parsed.path == "/media":
            qs = urllib.parse.parse_qs(parsed.query)
            fp = (qs.get("path") or [""])[0]
            self._serve_video(fp)
            return

        self.send_error(404, "Not Found")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        data = self._read_json()

        if parsed.path == "/api/prompt_check":
            res = check_prompt_physics(str(data.get("prompt") or ""), float(data.get("duration_s") or 5.0))
            self._send_json(res)
            return

        if parsed.path == "/api/strategy":
            strat = str(data.get("strategy") or "balanced").strip().lower()
            if strat not in ("quality", "balanced", "speed"):
                self._send_json({"ok": False, "error": f"未知策略: {strat}（仅支持 quality / balanced / speed）"}, 400)
                return
            with _JOB_LOCK:
                if _JOB_STATE["status"] == "running":
                    self._send_json({"ok": False, "error": "GPU 渲染中无法切换策略，请等待任务完成或暂停"}, 409)
                    return
            try:
                import yaml
                from adapter.cinemacore_adapter import build_engine_config_dict, decide_adaptation, probe_hardware

                cfg_path = CINEMACORE_ROOT / "configs" / "engine.yaml"
                prev_raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
                prev_hw = prev_raw.get("hardware") or {}
                prev_attn = str(prev_hw.get("attention_mode") or "").strip()

                probe = probe_hardware(CINEMACORE_ROOT, skip_network=True)
                sage_ok = (prev_attn == "sage2")
                if not sage_ok:
                    try:
                        import sageattention  # noqa: F401
                        sage_ok = True
                    except Exception:
                        sage_ok = False
                plan = decide_adaptation(probe, strategy=strat, sage_available=sage_ok)
                if not plan.compatible:
                    self._send_json({"ok": False, "error": "硬件不满足最低运行要求: " + "; ".join(plan.blockers)}, 400)
                    return

                new_cfg = build_engine_config_dict(probe, plan, root=CINEMACORE_ROOT)
                # Preserve any user-customized executable/checkpoint paths already working in engine.yaml
                if isinstance(prev_raw.get("environments"), dict):
                    for k in ("gpu_python", "control_python", "ffmpeg", "ffprobe"):
                        if prev_raw["environments"].get(k):
                            new_cfg["environments"][k] = prev_raw["environments"][k]
                if isinstance(prev_raw.get("director"), dict) and prev_raw["director"].get("llama_server_exe"):
                    new_cfg["director"]["llama_server_exe"] = prev_raw["director"]["llama_server_exe"]
                prev_ltx = (prev_raw.get("models") or {}).get("ltx25") or {}
                if prev_ltx.get("distilled_w4a8"):
                    new_cfg["models"]["ltx25"]["distilled_w4a8"] = prev_ltx["distilled_w4a8"]
                    new_cfg["models"]["ltx25"]["active_transformer"] = prev_ltx.get("active_transformer") or prev_ltx["distilled_w4a8"]
                    for sl in (new_cfg["models"]["ltx25"].get("slots") or {}).values():
                        sl["checkpoint"] = new_cfg["models"]["ltx25"]["distilled_w4a8"]
                cfg_path.parent.mkdir(parents=True, exist_ok=True)
                cfg_path.write_text(yaml.safe_dump(new_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

                prof = _active_profile_summary(reload_cfg=True)
                _append_log(
                    f"已切换档位策略为 [{strat}] -> {prof['vram_tier']}/{prof['ram_tier']} "
                    f"({prof['native_width']}x{prof['native_height']}, VAE={prof['default_video_vae']}, 默认交付={prof['default_delivery']})"
                )
                self._send_json({"ok": True, "profile": prof, "est_5s_render_min": plan.est_5s_render_min})
            except Exception as e:
                self._send_json({"ok": False, "error": f"切换策略失败: {e}"}, 500)
            return

        if parsed.path == "/api/director_expand":
            idea = str(data.get("idea") or "").strip()
            pref_dur = data.get("duration_s")
            with _JOB_LOCK:
                if _JOB_STATE["status"] == "running":
                    self._send_json({"ok": False, "error": "GPU 正在渲染视频中，请稍候再使用导演扩写"}, 409)
                    return
            prof = _active_profile_summary()
            if prof["director_tier"] == "qwen3_4b":
                min_dir_mb = 2800
            elif int(prof.get("director_ngl", 999)) < 40:
                min_dir_mb = 3600
            else:
                min_dir_mb = 5200
            d_st = director_status()
            if not d_st.get("running"):
                ok_vram, free_mb = _check_vram_free_mb(min_dir_mb)
                if not ok_vram:
                    self._send_json({
                        "ok": False,
                        "error": f"当前 GPU 仅余 {free_mb} MiB 空闲显存（启动 AI 导演需 >= {min_dir_mb} MiB）。请先关闭其他占用显存的程序后再试。",
                    }, 503)
                    return
            res = expand_idea_with_director(
                idea,
                preferred_duration_s=float(pref_dur) if pref_dur else None,
                auto_release_after=bool(data.get("auto_release", False)),
            )
            self._send_json(res, 200 if res.get("ok") else 500)
            return

        if parsed.path == "/api/render":
            prompt = str(data.get("prompt") or "").strip()
            if not prompt:
                self._send_json({"ok": False, "error": "请输入镜头提示词"}, 400)
                return
            prof = _active_profile_summary(reload_cfg=True)
            req_dur = float(data.get("duration_s") or 5.0)
            if (req_dur >= 11.5 and not prof["allow_long_take"]) or (req_dur < 11.5 and req_dur > prof["max_single_window_s"]):
                self._send_json({
                    "ok": False,
                    "error": f"当前 {prof['vram_tier']} 档位单窗时长上限为 {prof['max_single_window_s']:.0f}s" + ("（且已关闭 >10s 长镜滑窗以防 OOM）" if not prof["allow_long_take"] else "") + f"。请选择 <= {prof['max_single_window_s']:.0f}s 时长。",
                }, 400)
                return
            min_render_mb = int(prof["vram_min_free_render_mb"])
            rel = stop_director_and_wait_vram_free(timeout_sec=12.0, min_free_mb=min_render_mb)
            ok_vram, free_mb = _check_vram_free_mb(min_render_mb)
            if not ok_vram:
                self._send_json({
                    "ok": False,
                    "error": (
                        f"已停止 AI 导演但当前 GPU 仍仅余 {free_mb} MiB 空闲显存"
                        f"（当前 {prof['vram_tier']} 渲染 LTX-2.5 需 >= {min_render_mb} MiB）。"
                        "请关闭其他占用显存的程序后再渲染。"
                    ),
                }, 503)
                return
            with _JOB_LOCK:
                if _JOB_STATE["status"] == "running":
                    self._send_json({"ok": False, "error": "已有渲染任务正在运行，请等待完成或点击暂停"}, 409)
                    return
                _JOB_STATE.update({
                    "status": "running",
                    "shot_id": str(data.get("title") or "shot"),
                    "started_at": time.time(),
                    "finished_at": 0.0,
                    "duration_s": req_dur,
                    "delivery": str(data.get("delivery") or prof["default_delivery"]),
                    "out_mp4": "",
                    "result": None,
                    "error": "",
                    "logs": [],
                })
            if rel.get("was_running"):
                _append_log(
                    f"显存互斥清场完成: AI 导演已退出，显存 {rel['vram_before_mb']} -> {rel['vram_after_mb']} MiB (空闲 {rel['free_mb']} MiB)"
                )
            threading.Thread(target=_run_render_worker, args=(data,), daemon=True).start()
            self._send_json({"ok": True, "status": "running"})
            return

        if parsed.path == "/api/cancel":
            self._send_json(cancel_active_render())
            return

        if parsed.path == "/api/release_vram":
            self._send_json(release_idle_vram())
            return

        if parsed.path == "/api/shutdown":
            cancel_active_render()
            stop_director_server()
            self._send_json({"ok": True, "msg": "CinemaCore Studio v1.3 服务正在安全退出"})
            if _HTTP_SERVER is not None:
                threading.Thread(target=_HTTP_SERVER.shutdown, daemon=True).start()
            return

        if parsed.path == "/api/upload_first_frame":
            fname = os.path.basename(str(data.get("filename") or "anchor.png"))
            b64_data = str(data.get("data_base64") or "")
            ext = Path(fname).suffix.lower()
            if ext not in (".png", ".jpg", ".jpeg", ".webp"):
                self._send_json({"ok": False, "error": "仅支持 PNG / JPG / WebP 格式首帧图"}, 400)
                return
            if "," in b64_data:
                b64_data = b64_data.split(",", 1)[1]
            try:
                raw_bytes = base64.b64decode(b64_data, validate=True)
            except Exception:
                self._send_json({"ok": False, "error": "图片编码解析失败"}, 400)
                return
            if len(raw_bytes) > 20 * 1024 * 1024:
                self._send_json({"ok": False, "error": "首帧图片不能超过 20 MB"}, 400)
                return
            safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(fname).stem).strip("_")[:24] or "anchor"
            out_name = f"{safe_stem}_{int(time.time())}{ext}"
            out_fp = (FIRST_FRAME_UPLOADS / out_name).resolve()
            out_fp.write_bytes(raw_bytes)
            self._send_json({
                "ok": True,
                "path": str(out_fp),
                "preview_url": f"/first_frame_preview?name={urllib.parse.quote(out_name)}",
            })
            return

        if parsed.path == "/api/delete_video":
            fp = Path(str(data.get("path") or "")).resolve()
            try:
                fp.relative_to(STUDIO_OUTPUTS.resolve())
            except ValueError:
                self._send_json({"ok": False, "error": "仅允许删除 studio_renders 目录下的自建渲染成片"}, 403)
                return
            if not fp.is_file() or fp.suffix.lower() != ".mp4":
                self._send_json({"ok": False, "error": "目标视频不存在"}, 404)
                return
            try:
                fp.unlink()
                Path(str(fp)[:-4] + ".qc.json").unlink(missing_ok=True)
                fp.with_suffix(".mp4.qc.json").unlink(missing_ok=True)
                self._send_json({"ok": True, "deleted": fp.name})
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, 500)
            return

        if parsed.path == "/api/open_folder":
            target = Path(str(data.get("path") or STUDIO_OUTPUTS))
            if sys.platform == "win32":
                if target.is_file():
                    subprocess.Popen(["explorer", f"/select,{target}"])
                else:
                    subprocess.Popen(["explorer", str(STUDIO_OUTPUTS)])
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(target.parent if target.is_file() else STUDIO_OUTPUTS)])
            else:
                subprocess.Popen(["xdg-open", str(target.parent if target.is_file() else STUDIO_OUTPUTS)])
            self._send_json({"ok": True})
            return

        if parsed.path == "/api/upscale_video":
            fp = Path(str(data.get("path") or ""))
            scale = 2.0 if float(data.get("scale") or 1.5) >= 1.9 else 1.5
            detail_strength = max(0.25, min(1.0, float(data.get("detail_strength") if data.get("detail_strength") is not None else 0.58)))
            if not fp.is_file():
                self._send_json({"ok": False, "error": "视频文件不存在"}, 404)
                return
            cfg_now = load_engine_config(reload=True)
            fdir = Path(str((cfg_now.get("models") or {}).get("aux", {}).get("flashvsr_dir") or (CINEMACORE_ROOT / "models" / "flashvsr")))
            vsr_turbo = fdir / "turbo" / "FlashVSRPlus_Turbo_46b79520_dit.safetensors"
            vsr_v11 = fdir / "v11" / "diffusion_pytorch_model_streaming_dmd.safetensors"
            if not (vsr_turbo.is_file() or vsr_v11.is_file()):
                self._send_json({"ok": False, "error": "FlashVSR 权重尚未就绪，请先运行模型下载脚本"}, 503)
                return
            prof = _active_profile_summary(reload_cfg=True)
            min_vsr_mb = int(prof["vram_min_free_vsr_mb"])
            stop_director_and_wait_vram_free(timeout_sec=12.0, min_free_mb=min_vsr_mb)
            ok_vram, free_mb = _check_vram_free_mb(min_vsr_mb)
            if not ok_vram:
                self._send_json({
                    "ok": False,
                    "error": f"当前 GPU 仅余 {free_mb} MiB 空闲显存（FlashVSR+ 在 {prof['vram_tier']} 需 >= {min_vsr_mb} MiB）。请先暂停占用显存的程序后再试。",
                }, 503)
                return
            with _JOB_LOCK:
                if _JOB_STATE["status"] == "running":
                    self._send_json({"ok": False, "error": "已有 GPU 任务正在运行，请等待完成"}, 409)
                    return
                _JOB_STATE.update({
                    "status": "running",
                    "shot_id": f"vsr_{fp.stem}",
                    "started_at": time.time(),
                    "finished_at": 0.0,
                    "duration_s": 0.0,
                    "delivery": f"flashvsr_{scale}x",
                    "out_mp4": "",
                    "result": None,
                    "error": "",
                    "logs": [],
                })
            threading.Thread(target=_run_upscale_worker, args=(str(fp), scale, detail_strength), daemon=True).start()
            self._send_json({"ok": True, "status": "running"})
            return

        if parsed.path == "/api/qc_inspect":
            fp = Path(str(data.get("path") or "")).resolve()
            allowed_root = (CINEMACORE_ROOT / "outputs").resolve()
            try:
                fp.relative_to(allowed_root)
            except ValueError:
                self._send_json({"ok": False, "error": "安全沙箱：仅允许质检 CinemaCore/outputs 目录内的视频"}, 403)
                return
            if not fp.is_file():
                self._send_json({"ok": False, "error": "视频文件不存在"}, 404)
                return
            qc_file = Path(str(fp)[:-4] + ".qc.json")
            existing_meta: Dict[str, Any] = {}
            if qc_file.is_file():
                try:
                    existing_meta = json.loads(qc_file.read_text(encoding="utf-8"))
                except Exception:
                    existing_meta = {}
            req_kind = str(data.get("shot_kind") or "").strip().lower()
            if not req_kind:
                st_meta = str(existing_meta.get("shot_type") or "").lower()
                req_kind = "portrait" if st_meta in ("portrait", "acting") else ("tactile" if st_meta == "tactile" else "general")
            if req_kind not in ("portrait", "acting", "dialogue", "tactile", "night_walk", "general"):
                req_kind = "general"
            try:
                out = subprocess.check_output(
                    [
                        str(_resolve_gpu_python()),
                        "-c",
                        (
                            f"import json, sys; sys.path.insert(0, {str(CINEMACORE_ROOT)!r}); "
                            "from core.qc_gate import inspect_industrial_mp4; "
                            "print(json.dumps(inspect_industrial_mp4(sys.argv[1], shot_kind=sys.argv[2], expect_16x9=True, expect_loudness=True), ensure_ascii=False))"
                        ),
                        str(fp),
                        req_kind,
                    ],
                    text=True,
                    encoding="utf-8",
                    timeout=30,
                )
                qc_res = json.loads(out.strip().splitlines()[-1])
                existing_meta["qc"] = qc_res
                qc_file.write_text(json.dumps(existing_meta, ensure_ascii=False, indent=2), encoding="utf-8")
                self._send_json({"ok": True, "qc": qc_res})
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, 500)
            return

        self.send_error(404, "Not Found")


def main() -> int:
    global _HTTP_SERVER
    server = ReusableThreadingHTTPServer(("127.0.0.1", STUDIO_PORT), StudioHandler)
    _HTTP_SERVER = server
    print(f"CinemaCore Studio v1.3 running at http://127.0.0.1:{STUDIO_PORT}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_director_server()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
