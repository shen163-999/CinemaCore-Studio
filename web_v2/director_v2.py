# -*- coding: utf-8 -*-
"""CinemaCore V2 Dynamic — Isolated Local Director LLM Bridge (port 8088).

Strict isolation guarantees:
  - Dedicated port: 8088 (NEVER touches v1.3 port 8089 or external_local_llm ports 7860/8080)
  - Scoped PID file: .\\tmp\\director_v2_8088.pid
  - Read-only mounts local Cinema-Director-v13-Qwen3-8B-Q4_K_M.gguf (4.68 GiB, zero download)
    via D:\\AI\\llama.cpp\\llama-server.exe with GBNF JSON Schema constrained decoding
  - Auto-shuts down cleanly before any V2 video render so Stage 1/2/3 get 100% VRAM!
"""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

_V2_ROOT = Path(__file__).resolve().parents[1]
if str(_V2_ROOT) not in sys.path:
    sys.path.insert(0, str(_V2_ROOT))

from apps.director_bridge import (
    CINEMACORE_JSON_SCHEMA,
    CINEMACORE_SYSTEM_PROMPT,
    LLAMA_SERVER_EXE,
    _sanitize_director_spec,
    find_director_gguf,
)

_WANT_SWEAT_OR_OIL_RE = re.compile(
    r"(出汗|大汗|汗珠|汗水|流汗|满头大汗|油光|油腻|满脸油|淋湿|湿漉|湿透|泪湿|水珠)"
    r"|\b(sweat|sweaty|perspir|oily|greasy|dewy|wet\s+skin|glistening)\b",
    re.IGNORECASE,
)

_POSITIVE_OIL_SWEAT_REWRITES = [
    (
        re.compile(
            r"\b(?:faint\s+|light\s+|fine\s+|beads\s+of\s+)?sweat\s+glistening\s+on\s+(his|her|their)\s+"
            r"(forehead|face|skin|brow|cheeks?|temples?|neck)(?:\s+from\s+[a-zA-Z]+)?\b",
            re.IGNORECASE,
        ),
        r"dry matte natural skin with fine pores on \1 \2",
    ),
    (
        re.compile(
            r"\b(?:beads\s+of\s+|fine\s+|light\s+|faint\s+)?sweat\s+(?:on|across|along)\s+(his|her|their)\s+"
            r"(forehead|face|skin|brow|cheeks?|temples?|neck)\b",
            re.IGNORECASE,
        ),
        r"dry matte natural skin on \1 \2",
    ),
    (
        re.compile(
            r"\b(glistening|shiny|glossy|dewy|sweaty|perspiring|oily|greasy)\s+"
            r"(forehead|face|skin|cheeks?|brow|complexion|temples?)\b",
            re.IGNORECASE,
        ),
        r"dry matte natural \2",
    ),
    (
        re.compile(
            r"\b(sweat-slicked|sweat-dampened|oily\s+sheen|sweaty\s+sheen|glossy\s+sheen|waxy\s+sheen|glistening\s+sheen)\b",
            re.IGNORECASE,
        ),
        "dry matte natural skin texture",
    ),
]

_V2_ANTI_OIL_ADDENDUM = (
    "\n7. V2 STRICT ANTI-OIL SKIN RULE: Unless the user explicitly mentions sweat, rain-wet skin, or oil, "
    "NEVER write 'sweat', 'sweat glistening', 'glistening forehead/skin', 'shiny face', 'dewy', or 'glossy skin'; "
    "ALWAYS describe human faces with 'dry matte natural unretouched skin with fine pores'."
)


_V2_SYSTEM_PROMPT = CINEMACORE_SYSTEM_PROMPT.replace(
    "CinemaCore Studio v1.3", "CinemaCore V2 Dynamic"
) + _V2_ANTI_OIL_ADDENDUM


def _snap_v2_duration(val: Any) -> float:
    """Snap any Director duration (e.g. 14/20s) strictly into V2 single-window [4, 5, 8, 10]s."""
    try:
        d = float(val)
    except (TypeError, ValueError):
        return 5.0
    if d <= 4.5:
        return 4.0
    if d <= 6.5:
        return 5.0
    if d <= 9.0:
        return 8.0
    return 10.0


def sanitize_anti_oil_v2(spec: Dict[str, Any], raw_idea: str) -> Dict[str, Any]:
    """Scrub unrequested positive sweaty/oily/glistening skin phrases from Director prompt."""
    out = dict(spec)
    prompt = str(out.get("prompt") or "")
    if not prompt or _WANT_SWEAT_OR_OIL_RE.search(raw_idea or ""):
        return out
    cleaned = prompt
    rewritten = False
    for pat, repl in _POSITIVE_OIL_SWEAT_REWRITES:
        new_p = pat.sub(repl, cleaned)
        if new_p != cleaned:
            cleaned = new_p
            rewritten = True
    if rewritten:
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        out["prompt"] = cleaned
        note = str(out.get("director_note") or "").strip()
        if "去油" not in note and "哑光" not in note:
            out["director_note"] = (note + "（V2 去油清洗器已自动替换汗光/油面词为干爽哑光肤质）").strip()
    return out

V2_DIRECTOR_PORT = int(os.environ.get("CINEMACORE_V2_DIRECTOR_PORT", "8088"))
V2_DIRECTOR_PID_FILE = _V2_ROOT / "tmp" / "director_v2_8088.pid"

_LOCK = threading.Lock()
_PROC: Optional[subprocess.Popen] = None
_ACTIVE_MODEL: str = ""


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _write_pid(pid: int, model_name: str) -> None:
    try:
        V2_DIRECTOR_PID_FILE.parent.mkdir(parents=True, exist_ok=True)
        V2_DIRECTOR_PID_FILE.write_text(
            json.dumps({"pid": int(pid), "port": V2_DIRECTOR_PORT, "model": model_name}, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass


def _kill_recorded_orphan() -> Optional[int]:
    """Terminate ONLY a previously recorded V2 port-8088 llama-server PID."""
    if not V2_DIRECTOR_PID_FILE.is_file():
        return None
    try:
        meta = json.loads(V2_DIRECTOR_PID_FILE.read_text(encoding="utf-8"))
        pid = int(meta.get("pid") or 0)
        port = int(meta.get("port") or 0)
    except Exception:
        V2_DIRECTOR_PID_FILE.unlink(missing_ok=True)
        return None
    if pid <= 4 or port != V2_DIRECTOR_PORT:
        V2_DIRECTOR_PID_FILE.unlink(missing_ok=True)
        return None
    killed: Optional[int] = None
    try:
        if os.name == "nt":
            ps_cmd = (
                f"$p = Get-CimInstance Win32_Process -Filter 'ProcessId={pid}' -ErrorAction SilentlyContinue; "
                f"if ($p -and $p.Name -match 'llama-server' -and $p.CommandLine -match '--port\\s+{V2_DIRECTOR_PORT}') "
                "{ Stop-Process -Id $p.ProcessId -Force; Write-Output 'KILLED' }"
            )
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True, text=True, timeout=6,
            ).stdout.strip()
            if "KILLED" in out:
                killed = pid
        else:
            os.kill(pid, 15)
            killed = pid
    except Exception:
        pass
    finally:
        V2_DIRECTOR_PID_FILE.unlink(missing_ok=True)
    return killed


def stop_director_v2() -> Dict[str, Any]:
    """Stop ONLY V2's port-8088 director llama-server PID so 100% VRAM is reclaimed before render."""
    global _PROC, _ACTIVE_MODEL
    stopped_pid: Optional[int] = None
    with _LOCK:
        proc = _PROC
        _PROC = None
        _ACTIVE_MODEL = ""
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
        V2_DIRECTOR_PID_FILE.unlink(missing_ok=True)
        time.sleep(0.6)
    else:
        orphan = _kill_recorded_orphan()
        if orphan:
            stopped_pid = orphan
            time.sleep(0.6)
    return {"ok": True, "stopped_pid": stopped_pid, "port": V2_DIRECTOR_PORT}


def director_v2_status() -> Dict[str, Any]:
    gguf = find_director_gguf()
    running = bool(_PROC is not None and _PROC.poll() is None and _port_open(V2_DIRECTOR_PORT))
    return {
        "available": bool(gguf is not None and LLAMA_SERVER_EXE.is_file()),
        "running": running,
        "port": V2_DIRECTOR_PORT,
        "model": _ACTIVE_MODEL or (gguf.name if gguf else ""),
        "gguf_path": str(gguf) if gguf else "",
        "pid": _PROC.pid if running and _PROC is not None else None,
    }


def ensure_director_v2_running(timeout_sec: int = 35) -> Dict[str, Any]:
    global _PROC, _ACTIVE_MODEL
    gguf = find_director_gguf()
    if gguf is None or not LLAMA_SERVER_EXE.is_file():
        return {
            "ok": False,
            "error": f"找不到本地导演模型或 llama-server.exe (gguf={gguf}, exe={LLAMA_SERVER_EXE})",
        }
    with _LOCK:
        if _PROC is not None and _PROC.poll() is None and _port_open(V2_DIRECTOR_PORT):
            if _ACTIVE_MODEL == gguf.name:
                return {"ok": True, "model": _ACTIVE_MODEL, "port": V2_DIRECTOR_PORT, "pid": _PROC.pid}
    stop_director_v2()

    if _port_open(V2_DIRECTOR_PORT):
        _kill_recorded_orphan()
        time.sleep(0.4)
        if _port_open(V2_DIRECTOR_PORT):
            return {"ok": True, "model": gguf.name, "port": V2_DIRECTOR_PORT, "pid": None}

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    cmd = [
        str(LLAMA_SERVER_EXE),
        "-m", str(gguf),
        "--host", "127.0.0.1",
        "--port", str(V2_DIRECTOR_PORT),
        "--jinja",
        "-ngl", "999",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-c", "4096",
        "-np", "1",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(LLAMA_SERVER_EXE.parent),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    with _LOCK:
        _PROC = proc
        _ACTIVE_MODEL = gguf.name
    _write_pid(proc.pid, gguf.name)

    t0 = time.time()
    while time.time() - t0 < timeout_sec:
        if proc.poll() is not None:
            stop_director_v2()
            return {"ok": False, "error": f"V2 导演服务提前退出 (rc={proc.returncode})"}
        if _port_open(V2_DIRECTOR_PORT):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{V2_DIRECTOR_PORT}/health", timeout=2) as r:
                    if r.status == 200:
                        return {"ok": True, "model": gguf.name, "port": V2_DIRECTOR_PORT, "pid": proc.pid}
            except Exception:
                pass
        time.sleep(0.4)

    stop_director_v2()
    return {"ok": False, "error": f"V2 导演服务启动超时 ({timeout_sec}s)"}


def _recommend_v2_commander_preset(spec: Dict[str, Any], has_first_frame: bool) -> str:
    """Recommend V2 Dynamic Commander preset based on empirical Phase 3 findings."""
    if has_first_frame:
        # Phase 3 proved anchored I2V keeps PSNR=32-36 dB / SSIM=0.925-0.951 even under Balanced/Turbo!
        return "balanced"
    if str(spec.get("loudness")) == "dialogue" or str(spec.get("shot_type")) in ("acting", "portrait"):
        return "conservative"
    if str(spec.get("camera_motion")) == "static":
        return "conservative"
    return "conservative"


_LIGHTING_ZH = {
    "daylight": "自然日光窗光 (balanced 2.5:1 window daylight)",
    "indoor_warm": "室内暖灯实景 (warm practical indoor lamp lighting)",
    "neon_night": "雨夜霓虹街灯 (dynamic warm/cool night street practical light pools)",
    "low_light": "蓝调黄昏低光 (readable low-light twilight with subtle rim bounce)",
}


def expand_idea_v2(
    idea: str,
    *,
    preferred_duration_s: Optional[float] = None,
    preferred_lighting: Optional[str] = None,
    has_first_frame: bool = False,
    auto_release_after: bool = False,
) -> Dict[str, Any]:
    """Expand Chinese/English creative idea into V2 Dynamic prompt + 10-dim weights + commander preset."""
    idea_s = (idea or "").strip()
    if not idea_s:
        return {"ok": False, "error": "请输入中文或英文画面想法"}

    st = ensure_director_v2_running()
    if not st.get("ok"):
        return st

    user_msg = f"请忠实保留用户原始场景与细节质感意图，将下面的镜头想法编排为 CinemaCore V2 Dynamic 提示词与局部细节权重 JSON：\n{idea_s}"
    if preferred_duration_s is not None:
        user_msg += f"\n（目标时长偏好：{_snap_v2_duration(preferred_duration_s)}s）"
    if preferred_lighting and preferred_lighting in _LIGHTING_ZH:
        user_msg += f"\n（光影基调偏好：{_LIGHTING_ZH[preferred_lighting]}，请将 JSON 的 lighting 字段设为 '{preferred_lighting}'）"

    payload = {
        "model": st["model"],
        "messages": [
            {"role": "system", "content": _V2_SYSTEM_PROMPT},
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

    t0 = time.time()
    last_err: Optional[Exception] = None
    try:
        for _ in range(2):
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{V2_DIRECTOR_PORT}/v1/chat/completions",
                    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                content = raw["choices"][0]["message"]["content"]
                spec = json.loads(content)
                clean = _sanitize_director_spec(spec, idea_s)
                clean = sanitize_anti_oil_v2(clean, idea_s)
                if preferred_duration_s is not None:
                    clean["duration_s"] = _snap_v2_duration(preferred_duration_s)
                else:
                    clean["duration_s"] = _snap_v2_duration(clean.get("duration_s", 5.0))
                if preferred_lighting and preferred_lighting in _LIGHTING_ZH:
                    clean["lighting"] = preferred_lighting
                clean["recommended_commander_preset"] = _recommend_v2_commander_preset(clean, has_first_frame)
                return {
                    "ok": True,
                    "model": st["model"],
                    "port": V2_DIRECTOR_PORT,
                    "elapsed_s": round(time.time() - t0, 2),
                    "spec": clean,
                }
            except Exception as exc:
                last_err = exc
                time.sleep(0.5)
        return {"ok": False, "error": f"导演扩写失败: {last_err}"}
    finally:
        if auto_release_after:
            stop_director_v2()
