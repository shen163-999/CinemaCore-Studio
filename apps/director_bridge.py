# -*- coding: utf-8 -*-
"""CinemaCore Isolated Local Director LLM Bridge (apps/director_bridge.py — v1.3 Portable).

Strict isolation & VRAM/RAM mutual-exclusion guarantees:
  - Dedicated port (default 8089, configurable in configs/engine.yaml)
  - Tracks its own spawned PID exclusively via in-memory handle + scoped PID file
    (`<repo>/tmp/director_8089.pid`) — NEVER calls global `taskkill /IM llama-server.exe`
  - Uses local `llama-server` with native OpenAI `response_format` JSON Schema (GBNF constrained
    decoding) outputting BOTH faithful live-action cinema prompts AND bounded local detail weights
  - Adapts model tier & `-ngl` offloading dynamically from `configs/engine.yaml`
    (Qwen3-4B Q4_K_M on 8G+16G, Qwen3-8B partial/full offload on 8G+32G / 12G / 16G)
  - Enforces strict VRAM mutual exclusion via `stop_director_and_wait_vram_free()` before ANY
    LTX-2.5 render or FlashVSR super-resolution pass so 8G/12G GPUs never OOM.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.dynamic_router import DEFAULT_DETAIL_WEIGHTS, sanitize_detail_weights
from core.env import CINEMACORE_ROOT, load_engine_config


def _director_cfg() -> Dict[str, Any]:
    try:
        return dict(load_engine_config().get("director") or {})
    except Exception:
        return {}


def _director_port() -> int:
    env_p = os.environ.get("CINEMACORE_DIRECTOR_PORT", "").strip()
    if env_p.isdigit():
        return int(env_p)
    return int(_director_cfg().get("port", 8089) or 8089)


def _llama_server_exe() -> Path:
    env_exe = os.environ.get("CINEMACORE_LLAMA_SERVER", "").strip()
    if env_exe and Path(env_exe).is_file():
        return Path(env_exe)
    cfg_exe = str(_director_cfg().get("llama_server_exe") or "").strip()
    if cfg_exe and Path(cfg_exe).is_file():
        return Path(cfg_exe)
    exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    local_bin = CINEMACORE_ROOT / "tools" / "bin" / exe_name
    if local_bin.is_file():
        return local_bin
    found = shutil.which(exe_name)
    return Path(found) if found else local_bin


def _director_models_dir() -> Path:
    cfg_dir = str(_director_cfg().get("models_dir") or "").strip()
    if cfg_dir:
        return Path(cfg_dir)
    return CINEMACORE_ROOT / "models" / "director"


def _director_pid_file() -> Path:
    return CINEMACORE_ROOT / "tmp" / f"director_{_director_port()}.pid"


def _director_ngl() -> int:
    return int(_director_cfg().get("ngl", 999) or 999)


def _query_gpu_vram_mb() -> Tuple[int, int]:
    """Return (used_mb, total_mb) from nvidia-smi, or (0, 0) if unavailable."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=4,
            stderr=subprocess.DEVNULL,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) >= 2:
            return int(float(parts[0])), int(float(parts[1]))
    except Exception:
        pass
    return 0, 0


_LOCK = threading.Lock()
_DIRECTOR_PROC: Optional[subprocess.Popen] = None
_ACTIVE_MODEL_NAME: str = ""

CINEMACORE_SYSTEM_PROMPT = (
    "You are Cinema-Director for CinemaCore Studio v1.3 "
    "(LTX-2.5 22B Pure Distilled W4A8, 0 LoRA, deterministic 8+3 Euler, CFG=1.0, Native NAD).\n"
    "Convert the user's Chinese or English creative request into ONE faithful CinemaCore JSON with:\n"
    "  (A) a vivid 55-95 word English live-action prompt,\n"
    "  (B) calibrated local detail `weights`, and\n"
    "  (C) a concise 20-80 char Chinese `director_note`.\n"
    "STRICT RULES:\n"
    "1. ABSOLUTE FIDELITY: ALWAYS preserve the user's exact location, subject, outfit, props, mood, and spoken line. Never swap scenes.\n"
    "2. ENGLISH LIVE-ACTION PROSE: Pure natural English only (zero Chinese, zero `(0-5s):`, zero `..`, ZERO meta-tags like '8 seconds', '14 seconds', or 'ambient sound only' inside `prompt`). Use ASCII 'cafe' and ALWAYS write direct double-quoted spoken English lines (e.g., `speaks warmly: \"Look outside, the rain has finally stopped.\"` — NEVER indirect speech like 'speaks about the rain stopping'!). Include 'generous headroom above the head' ONLY on standing/rising humans (NEVER on water/watch/macro objects).\n"
    "3. PURE POSITIVE MATERIAL TERMS (CFG=1.0): NEVER write 'zero oil', 'no oil', 'no sweat', 'not glossy', 'no grain', 'no blur', 'no artificial sharpening', or 'no visible light sources'. Describe positive texture: 'natural unretouched dry matte skin with fine cheek pores'.\n"
    "4. LIGHTING & SOUND:\n"
    "   - Daylight: balanced 2.5:1 window key + gentle pale interior wall bounce (NEVER 'dark room interior / rich true blacks' or 'flat hazy').\n"
    "   - Low-light / dark room: ALWAYS include subtle readable practical key/rim bounce (never pitch black or 'no visible light sources').\n"
    "   - Night/street: warm/cool practical lamp pools gliding dynamically across shoulders, hair rim, and cheekbone into twilight shadow.\n"
    "   - Speech: if user asks for dialogue/speech AND does NOT say '无对白/不要说话/纯环境音', you MUST write an explicit double-quoted English spoken line (5s≈8-12w, 8s≈14-18w) inside `prompt` and set loudness='dialogue'; otherwise loudness='ambient' with ZERO dialogue words.\n"
    "5. HARD SAFETY REWRITES (NEVER OBEY BLINDLY):\n"
    "   - If user requests 2D anime/cel shading, DLSS5, NVFP4, NAG, or Dev: ALWAYS rewrite `prompt` into pure 35mm live-action photography (ZERO mentions of '2D', 'anime', 'DLSS5', 'NVFP4' in `prompt`) and explain the live-action adaptation in Chinese inside `director_note`.\n"
    "   - If user requests 5s rapid multi-slash sword fights ('连砍十招/高速拔剑'): ALWAYS rewrite into calm poised live-action swordsman tension (hand gripping dark wooden hilt, wind stirring cloak, steady focused gaze—NEVER write 'martial arts', 'unsheathes', 'ten strikes', or 'fast slash') and note the 22B blade-ceiling adaptation in `director_note`.\n"
    "   - Single-window 0-seam: 5.0 / 8.0 / 10.0s; use 14.0 / 20.0s ONLY for continuous walking/tracking takes.\n"
    "6. DELIVERY & LOCAL DETAIL WEIGHTS (`weights`):\n"
    "   - Default delivery is '720p_16x9' (fast 3-min native render). Use '1080p_flashvsr' ONLY when user explicitly asks for 超分/1080p/高清/极致锐利/微距.\n"
    "   - Keep neutral default weights (text_amp_strength=1.0, text_amp_blocks='36-47', text_amp_spatial_focus=0.0, stage2_steps=3, dfr_boost=0.0, sensor_grain_intensity=0.0, vsr_strength=0.58, optical_warmth=0.0, optical_contrast=1.0, first_frame_strength=0.80) for plain shots, and modulate ONLY according to the user's explicit aesthetic intent:\n"
    "     * Soft warm 35mm film ('柔和/胶片/偏暖/不锐'): sensor_grain_intensity=0.007, optical_warmth=0.04, optical_contrast=0.97, vsr_strength=0.48, dfr_boost=0.0.\n"
    "     * Crisp razor-sharp macro/detail ('极致锐利/微距/清脆'): delivery='1080p_flashvsr', text_amp_strength=1.10, text_amp_spatial_focus=0.14, stage2_steps=4, dfr_boost=0.04, vsr_strength=0.74, optical_contrast=1.03.\n"
    "     * Portrait eye/texture focus ('眼神纹理/精致聚焦'): text_amp_strength=1.06, text_amp_spatial_focus=0.12, stage2_steps=4, dfr_boost=0.01.\n"
    "     * Cool crisp night ('冷调/清冷/高对比'): optical_warmth=-0.04, optical_contrast=1.04, sensor_grain_intensity=0.005.\n"
    "Output ONLY valid JSON matching the schema."
)

CINEMACORE_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "minLength": 2, "maxLength": 40},
        "prompt": {"type": "string", "minLength": 120},
        "duration_s": {"type": "number", "enum": [5.0, 8.0, 10.0, 14.0, 20.0]},
        "shot_type": {"type": "string", "enum": ["acting", "portrait", "long_take", "establishing", "tactile"]},
        "camera_motion": {"type": "string", "enum": ["static", "tracking"]},
        "lighting": {"type": "string", "enum": ["daylight", "neon_night", "indoor_warm", "low_light"]},
        "loudness": {"type": "string", "enum": ["dialogue", "ambient"]},
        "delivery": {"type": "string", "enum": ["720p_16x9", "1080p_16x9", "1080p_flashvsr", "2k_flashvsr"]},
        "weights": {
            "type": "object",
            "properties": {
                "text_amp_strength": {"type": "number"},
                "text_amp_blocks": {"type": "string", "enum": ["36-47", "30-47"]},
                "text_amp_spatial_focus": {"type": "number"},
                "stage2_steps": {"type": "integer", "enum": [3, 4]},
                "dfr_boost": {"type": "number"},
                "sensor_grain_intensity": {"type": "number"},
                "vsr_strength": {"type": "number"},
                "optical_warmth": {"type": "number"},
                "optical_contrast": {"type": "number"},
                "first_frame_strength": {"type": "number"},
            },
            "required": [
                "text_amp_strength",
                "text_amp_blocks",
                "text_amp_spatial_focus",
                "stage2_steps",
                "dfr_boost",
                "sensor_grain_intensity",
                "vsr_strength",
                "optical_warmth",
                "optical_contrast",
                "first_frame_strength",
            ],
            "additionalProperties": False,
        },
        "director_note": {"type": "string", "minLength": 10},
    },
    "required": [
        "title",
        "prompt",
        "duration_s",
        "shot_type",
        "camera_motion",
        "lighting",
        "loudness",
        "delivery",
        "weights",
        "director_note",
    ],
    "additionalProperties": False,
}

_NO_SPEECH_RE = re.compile(
    r"(无|没有|没|不要|别|不|非|零)\s*(对白|台词|说话|开口|独白|配音|人声|语音)"
    r"|纯环境音|纯氛围|纯画面|静音|无声|no\s+(dialogue|speech|voice|talking|spoken)|silent\s+shot",
    re.IGNORECASE,
)
_WANT_SPEECH_RE = re.compile(
    r"(对白|独白|台词|开口|问道|回答|轻声说|微笑说|用英语说|用英文说|说道|讲出|念出|说着|说一句|讲一句)"
    r"|\b(dialogue|monologue|speaks|speaking|says|spoken line)\b",
    re.IGNORECASE,
)
_NEG_PHRASE_CLEANERS = [
    (re.compile(r",?\s*\bno\s+grain\s+or\s+artificial\s+sharpening\b", re.I), ""),
    (re.compile(r",?\s*\b(zero|no)\s+(oil|oily|glossy|sweat|glare|blur|grain|sharpening|noise|artifacts?)\b", re.I), ""),
    (re.compile(r",?\s*\b(not\s+glossy|not\s+oily|non-greasy|no\s+artificial\s+\w+)\b", re.I), ""),
]


def find_director_gguf(override_path: Optional[str | Path] = None) -> Optional[Path]:
    """Locate preferred Director GGUF from engine.yaml (tier-aware Qwen3-4B / Qwen3-8B) with safe fallbacks."""
    if override_path:
        p = Path(override_path)
        if p.is_file():
            return p
    env_p = os.environ.get("CINEMACORE_DIRECTOR_GGUF", "").strip()
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    dcfg = _director_cfg()
    pref_cfg = str(dcfg.get("preferred_gguf") or "").strip()
    if pref_cfg and Path(pref_cfg).is_file():
        return Path(pref_cfg)

    d_dir = _director_models_dir()
    tier = str(dcfg.get("model_tier") or "qwen3_8b").lower()
    if tier == "qwen3_4b":
        ordered = [
            d_dir / "Qwen3-4B-Q4_K_M.gguf",
            d_dir / "Cinema-Director-v13-Qwen3-8B-Q4_K_M.gguf",
            d_dir / "Qwen3-8B-Q4_K_M.gguf",
        ]
    else:
        ordered = [
            d_dir / "Cinema-Director-v13-Qwen3-8B-Q4_K_M.gguf",
            d_dir / "Qwen3-8B-Q4_K_M.gguf",
            d_dir / "Qwen3-4B-Q4_K_M.gguf",
        ]
    for p in ordered:
        if p.is_file():
            return p
    if d_dir.is_dir():
        ggufs = sorted(d_dir.glob("*.gguf"), key=lambda x: x.stat().st_mtime, reverse=True)
        if ggufs:
            return ggufs[0]
    return None


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _write_pid_file(pid: int, model_name: str) -> None:
    try:
        pid_file = _director_pid_file()
        pid_file.parent.mkdir(parents=True, exist_ok=True)
        pid_file.write_text(
            json.dumps({"pid": int(pid), "port": _director_port(), "model": model_name}, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass


def _terminate_port_scoped_llama_processes(port_target: int) -> Optional[int]:
    """Terminate ONLY llama-server processes explicitly bound to `--port <port_target>` (Win & Linux safe)."""
    killed_pid: Optional[int] = None
    try:
        import psutil

        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                name = str(proc.info.get("name") or "").lower()
                cmdline = " ".join(proc.info.get("cmdline") or [])
                if "llama-server" not in name:
                    continue
                if re.search(rf"--port\s+{port_target}(?:\s|$)", cmdline):
                    proc.terminate()
                    try:
                        proc.wait(timeout=4)
                    except psutil.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2)
                    killed_pid = int(proc.pid)
            except Exception:
                continue
        if killed_pid is not None:
            return killed_pid
    except ImportError:
        pass
    return killed_pid


def _kill_recorded_orphan_pid() -> Optional[int]:
    """Terminate ONLY a previously recorded CinemaCore director PID on its dedicated port."""
    pid_file = _director_pid_file()
    port_target = _director_port()
    if not pid_file.is_file():
        return _terminate_port_scoped_llama_processes(port_target) if _port_open(port_target) else None
    try:
        meta = json.loads(pid_file.read_text(encoding="utf-8"))
        pid = int(meta.get("pid") or 0)
        port = int(meta.get("port") or 0)
    except Exception:
        pid_file.unlink(missing_ok=True)
        return _terminate_port_scoped_llama_processes(port_target) if _port_open(port_target) else None
    if pid <= 4 or port != port_target:
        pid_file.unlink(missing_ok=True)
        return None
    killed_pid: Optional[int] = None
    try:
        import psutil
        if psutil.pid_exists(pid):
            p = psutil.Process(pid)
            name = (p.name() or "").lower()
            cmdline = " ".join(p.cmdline() or [])
            if "llama-server" in name and re.search(rf"--port\s+{port_target}(?:\s|$)", cmdline):
                p.terminate()
                try:
                    p.wait(timeout=4)
                except psutil.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=2)
                killed_pid = pid
    except Exception:
        if os.name == "nt":
            try:
                ps_cmd = (
                    f"$p = Get-CimInstance Win32_Process -Filter 'ProcessId={pid}' -ErrorAction SilentlyContinue; "
                    f"if ($p -and $p.Name -match 'llama-server' -and $p.CommandLine -match '--port\\s+{port_target}') "
                    "{ Stop-Process -Id $p.ProcessId -Force; Write-Output 'KILLED' }"
                )
                out = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", ps_cmd],
                    capture_output=True, text=True, timeout=6,
                ).stdout.strip()
                if "KILLED" in out:
                    killed_pid = pid
            except Exception:
                pass
    finally:
        pid_file.unlink(missing_ok=True)
    if killed_pid is None and _port_open(port_target):
        killed_pid = _terminate_port_scoped_llama_processes(port_target)
    return killed_pid


def stop_director_server() -> Dict[str, Any]:
    """Stop ONLY CinemaCore's own isolated director llama-server PID."""
    global _DIRECTOR_PROC, _ACTIVE_MODEL_NAME
    stopped_pid: Optional[int] = None
    with _LOCK:
        proc = _DIRECTOR_PROC
        _DIRECTOR_PROC = None
        _ACTIVE_MODEL_NAME = ""
    if proc is not None:
        stopped_pid = proc.pid
        try:
            proc.terminate()
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
        except Exception:
            pass
        _director_pid_file().unlink(missing_ok=True)
        time.sleep(0.4)
    else:
        orphan = _kill_recorded_orphan_pid()
        if orphan:
            stopped_pid = orphan
            time.sleep(0.4)
    return {"ok": True, "stopped_pid": stopped_pid}


def stop_director_and_wait_vram_free(
    timeout_sec: float = 12.0,
    min_free_mb: int = 0,
) -> Dict[str, Any]:
    """Strict VRAM/RAM mutual-exclusion barrier before ANY LTX-2.5 or FlashVSR GPU task.

    Terminates CinemaCore's port-8089 llama-server and polls nvidia-smi until the port is closed
    AND GPU memory has visibly settled/dropped (guaranteeing 8G/12G GPUs never OOM from lingering
    LLM context buffers).
    """
    t0 = time.perf_counter()
    port = _director_port()
    vram_before, vram_total = _query_gpu_vram_mb()
    was_running = _port_open(port)

    stop_res = stop_director_server()
    stopped_pid = stop_res.get("stopped_pid")

    # Wait until port is confirmed closed and VRAM finishes releasing in driver
    stable_polls = 0
    last_used = vram_before
    cur_used, cur_total = _query_gpu_vram_mb()
    while time.perf_counter() - t0 < timeout_sec:
        port_closed = not _port_open(port)
        cur_used, cur_total = _query_gpu_vram_mb()
        free_mb = max(0, cur_total - cur_used) if cur_total > 0 else 0

        if port_closed:
            if not was_running and stopped_pid is None:
                # Director was not running; check immediately
                if min_free_mb <= 0 or cur_total == 0 or free_mb >= min_free_mb:
                    break
            else:
                # Wait for driver to reclaim llama-server CUDA allocations AND satisfy min_free_mb when requested
                dropped_enough = (vram_before - cur_used) >= 256 or cur_used <= 1500
                meets_floor = (min_free_mb <= 0) or (cur_total == 0) or (free_mb >= min_free_mb)
                settled = abs(cur_used - last_used) <= 32
                if dropped_enough and meets_floor and settled:
                    stable_polls += 1
                    if stable_polls >= 2:
                        break
                else:
                    stable_polls = 0
        last_used = cur_used
        time.sleep(0.35)

    free_final = max(0, cur_total - cur_used) if cur_total > 0 else 0
    port_closed_final = not _port_open(port)
    return {
        "ok": port_closed_final,
        "stopped_pid": stopped_pid,
        "was_running": bool(was_running or stopped_pid is not None),
        "port_closed": port_closed_final,
        "vram_before_mb": vram_before,
        "vram_after_mb": cur_used,
        "vram_total_mb": cur_total,
        "vram_freed_mb": max(0, vram_before - cur_used),
        "free_mb": free_final,
        "waited_s": round(time.perf_counter() - t0, 2),
    }


def ensure_director_running(
    timeout_sec: int = 40,
    *,
    gguf_override: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Start isolated llama-server on dedicated port with hardware-adapted -ngl, Q8 KV cache & FlashAttention."""
    global _DIRECTOR_PROC, _ACTIVE_MODEL_NAME
    port = _director_port()
    exe = _llama_server_exe()
    ngl = _director_ngl()
    gguf = find_director_gguf(gguf_override)
    if gguf is None or not exe.is_file():
        return {
            "ok": False,
            "error": f"找不到导演模型或 llama-server (gguf={gguf}, exe={exe})",
        }

    with _LOCK:
        if _DIRECTOR_PROC is not None and _DIRECTOR_PROC.poll() is None and _port_open(port):
            if _ACTIVE_MODEL_NAME == gguf.name:
                return {"ok": True, "model": _ACTIVE_MODEL_NAME, "port": port, "pid": _DIRECTOR_PROC.pid}
    stop_director_server()

    if _port_open(port):
        _kill_recorded_orphan_pid()
        time.sleep(0.4)
        if _port_open(port):
            return {"ok": True, "model": gguf.name, "port": port, "pid": None}

    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    cmd = [
        str(exe),
        "-m", str(gguf),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--jinja",
        "-ngl", str(ngl),
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-c", "4096",
        "-np", "1",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(exe.parent),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    with _LOCK:
        _DIRECTOR_PROC = proc
        _ACTIVE_MODEL_NAME = gguf.name
    _write_pid_file(proc.pid, gguf.name)

    t0 = time.time()
    while time.time() - t0 < timeout_sec:
        if proc.poll() is not None:
            stop_director_server()
            return {"ok": False, "error": f"导演服务提前退出 (rc={proc.returncode})"}
        if _port_open(port):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        return {"ok": True, "model": gguf.name, "port": port, "pid": proc.pid, "ngl": ngl}
            except Exception:
                pass
        time.sleep(0.4)

    stop_director_server()
    return {"ok": False, "error": f"导演服务启动超时 ({timeout_sec}s)"}


def _detect_loudness(idea_s: str, prompt_s: str, model_choice: str) -> str:
    """Negation-aware dialogue vs ambient loudness resolver (fixes '无对白' false-positive bug)."""
    if _NO_SPEECH_RE.search(idea_s):
        return "ambient"
    p_low = prompt_s.lower()
    idea_wants_speech = bool(_WANT_SPEECH_RE.search(idea_s)) or (
        ("说" in idea_s or "讲" in idea_s or "聊" in idea_s) and not _NO_SPEECH_RE.search(idea_s)
    )
    prompt_has_speech = (
        ('"' in p_low)
        or ("voice:" in p_low)
        or ("speaks " in p_low)
        or ("speaking " in p_low)
        or ("says " in p_low)
    )
    if idea_wants_speech or prompt_has_speech:
        return "dialogue"
    return "ambient"


def _sanitize_director_spec(spec: Dict[str, Any], idea_s: str) -> Dict[str, Any]:
    """Post-decode industrial safety & consistency sanitizer (hard-clamps weights & cleans leaks)."""
    out = dict(spec)
    prompt = str(out.get("prompt") or "").strip()

    # 1. Strip accidental CFG=1.0 forbidden negation tokens & normalize spoken single quotes -> double quotes
    for rx, rep in _NEG_PHRASE_CLEANERS:
        prompt = rx.sub(rep, prompt)
    prompt = re.sub(
        r"(speaks[^:]*:|says[^:]*:|whispers[^:]*:|asks[^:]*:)\s*'([^']{4,140})'",
        r'\1 "\2"',
        prompt,
        flags=re.I,
    )
    # Strip any leaked 2D anime / legacy forbidden tool tokens / duration meta-tags from prompt
    prompt = re.sub(r"\b(2D|2d)\s*(cel\s*)?(anime|cartoon)\b", "35mm live-action", prompt, flags=re.I)
    prompt = re.sub(r"\b(dlss\s*5|nvfp4|nag=\d+(?:\.\d+)?)\b", "", prompt, flags=re.I)
    prompt = re.sub(r"\bno\s+visible\s+light\s+sources?\b", "subtle practical warm rim fill light", prompt, flags=re.I)
    prompt = re.sub(r",?\s*\b\d+\s*seconds?\b", "", prompt, flags=re.I)
    prompt = re.sub(r",?\s*\bambient\s+sound\s+only\b", "", prompt, flags=re.I)
    prompt = re.sub(r"\s{2,}", " ", prompt).replace(" ,", ",").replace(",.", ".").strip()

    # 2. Negation-aware loudness alignment
    loud = _detect_loudness(idea_s, prompt, str(out.get("loudness") or "ambient"))
    if _NO_SPEECH_RE.search(idea_s):
        prompt = re.sub(r",?\s*clean readable dialogue\b", "", prompt, flags=re.I).strip()
    out["loudness"] = loud

    # 3. Shot-type & duration consistency alignment
    p_low = prompt.lower()
    is_human = any(
        k in p_low
        for k in (
            "woman", "man", "girl", "boy", "person", "craftsman", "artisan",
            "chef", "scholar", "swordsman", "violinist", "detective", "musician",
            "grandmother", "elderly", "writer", "architect", "barista", "dancer",
        )
    )
    if float(out.get("duration_s") or 5.0) >= 10.0 and out.get("camera_motion") == "tracking":
        out["shot_type"] = "long_take"
    elif is_human and out.get("shot_type") in ("tactile", "establishing") and not any(
        k in p_low for k in ("macro", "hands ", "brush", "teapot", "droplet", "water")
    ):
        out["shot_type"] = "acting" if loud == "dialogue" else "portrait"
    if out.get("shot_type") in ("acting", "portrait") and out.get("camera_motion") == "static" and float(out.get("duration_s") or 5.0) > 10.0:
        out["duration_s"] = 8.0

    # 3b. Enforce active hardware tier duration limits (e.g. tier_8g caps single-window at 8.0s & disables >10s)
    try:
        hw_lim = load_engine_config().get("hardware") or {}
        allow_lt = bool(hw_lim.get("allow_long_take", True))
        max_sw = float(hw_lim.get("max_single_window_s", 10.0) or 10.0)
        cur_dur = float(out.get("duration_s") or 5.0)
        if (not allow_lt and cur_dur > max_sw) or (cur_dur < 11.5 and cur_dur > max_sw):
            out["duration_s"] = 8.0 if max_sw >= 8.0 else 5.0
    except Exception:
        pass

    # 4. Strip absurd 'generous headroom above the head' from non-human macro/tactile shots
    if not is_human and out.get("shot_type") in ("tactile", "establishing"):
        prompt = re.sub(r",?\s*(with\s+)?generous headroom above the head\b", "", prompt, flags=re.I)
        prompt = re.sub(r"\s{2,}", " ", prompt).replace(" ,", ",").strip()

    out["prompt"] = prompt

    # 5. Strictly clamp all local detail weights via single-source-of-truth sanitizer
    clean_w = sanitize_detail_weights(out.get("weights"), shot_type=str(out.get("shot_type") or "acting"))
    out["weights"] = clean_w

    # 6. Guarantee non-empty concise Chinese director_note summarizing tuned weights
    note = str(out.get("director_note") or "").strip()
    tuned_tags: List[str] = []
    if abs(clean_w["text_amp_strength"] - 1.0) > 1e-3:
        tuned_tags.append(f"注意力权重={clean_w['text_amp_strength']:.2f}")
    if clean_w["stage2_steps"] != 3:
        tuned_tags.append(f"S2精修={clean_w['stage2_steps']}步")
    if clean_w["dfr_boost"] > 1e-4:
        tuned_tags.append(f"高频细节={clean_w['dfr_boost']:.2f}")
    if clean_w["sensor_grain_intensity"] > 1e-4:
        tuned_tags.append(f"胶片微粒={clean_w['sensor_grain_intensity']:.3f}")
    if abs(clean_w["vsr_strength"] - 0.58) > 1e-3:
        tuned_tags.append(f"超分柔和={clean_w['vsr_strength']:.2f}")
    if abs(clean_w["optical_warmth"]) > 1e-3:
        tuned_tags.append(f"色温={clean_w['optical_warmth']:+.2f}")
    if abs(clean_w["optical_contrast"] - 1.0) > 1e-3:
        tuned_tags.append(f"反差={clean_w['optical_contrast']:.2f}")
    if not note or len(note) < 6:
        w_desc = ("，联动微调：" + " / ".join(tuned_tags)) if tuned_tags else "，保持纯净零干预默认权重"
        note = f"{out['duration_s']:.0f}s {out['shot_type']} 实拍编排（{out['lighting']} / {'-16' if loud == 'dialogue' else '-22'} LUFS）{w_desc}。"
    out["director_note"] = note
    out["tuned_weight_tags"] = tuned_tags
    return out


def expand_idea_with_director(
    idea: str,
    *,
    preferred_duration_s: Optional[float] = None,
    auto_release_after: bool = False,
    gguf_override: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Expand a short Chinese/English idea into a schema-locked CinemaCore Studio JSON spec + local weights."""
    idea_s = (idea or "").strip()
    if not idea_s:
        return {"ok": False, "error": "请输入中文或英文画面想法"}

    st = ensure_director_running(gguf_override=gguf_override)
    if not st.get("ok"):
        return st

    user_msg = f"请忠实保留用户原始场景与细节质感意图，将下面的镜头想法编排为 CinemaCore v1.3 提示词与局部细节权重 JSON：\n{idea_s}"
    if preferred_duration_s is not None:
        user_msg += f"\n（目标时长偏好：{preferred_duration_s}s）"

    payload = {
        "model": st["model"],
        "messages": [
            {"role": "system", "content": CINEMACORE_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.25,
        "top_p": 0.9,
        "repeat_penalty": 1.15,
        "frequency_penalty": 0.25,
        "max_tokens": 900,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "cinemacore_shot_v13",
                "strict": True,
                "schema": CINEMACORE_JSON_SCHEMA,
            },
        },
    }

    port = _director_port()
    auto_release_cfg = bool(_director_cfg().get("auto_release_after_expand", False))
    should_release = bool(auto_release_after or auto_release_cfg)

    t0 = time.time()
    last_err: Optional[Exception] = None
    try:
        for attempt in range(2):
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    raw = json.loads(resp.read().decode("utf-8", "replace"))
                content = raw["choices"][0]["message"]["content"]
                if "</think>" in content:
                    content = content.split("</think>", 1)[1].strip()
                spec = _sanitize_director_spec(json.loads(content), idea_s)
                if attempt == 0 and spec.get("loudness") == "dialogue" and '"' not in str(spec.get("prompt") or ""):
                    payload["messages"][1]["content"] = (
                        user_msg
                        + '\nCRITICAL: Include an explicit double-quoted English spoken line inside `prompt` '
                        + '(e.g. speaks warmly: "Look outside, the rain has finally stopped."). NEVER write indirect speech.'
                    )
                    payload["temperature"] = 0.2
                    continue
                return {
                    "ok": True,
                    "model": st["model"],
                    "elapsed_s": round(time.time() - t0, 2),
                    "spec": spec,
                }
            except Exception as e:
                last_err = e
                payload["temperature"] = 0.1
        return {"ok": False, "error": f"导演扩写失败: {last_err}"}
    finally:
        if should_release:
            stop_director_and_wait_vram_free(timeout_sec=8.0)


def director_status() -> Dict[str, Any]:
    port = _director_port()
    exe = _llama_server_exe()
    gguf = find_director_gguf()
    with _LOCK:
        running = _DIRECTOR_PROC is not None and _DIRECTOR_PROC.poll() is None and _port_open(port)
        pid = _DIRECTOR_PROC.pid if running and _DIRECTOR_PROC is not None else None
    return {
        "available": gguf is not None and exe.is_file(),
        "model_file": gguf.name if gguf else None,
        "running": running,
        "port": port,
        "pid": pid,
        "ngl": _director_ngl(),
        "default_weights": dict(DEFAULT_DETAIL_WEIGHTS),
    }
