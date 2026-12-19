# -*- coding: utf-8 -*-
"""CinemaCore V2 Dynamic — Standalone Zero-Dependency Local Web Studio Server (port 8198).

Architecture:
  - Runs lightweight HTTP server (~30 MB RAM, 0 MB VRAM idle) on 127.0.0.1:8198
    (100% isolated from v1.3 port 8199 and external_local_llm ports 7860/8080).
  - Bridges local Cinema-Director-v13-Qwen3-8B-Q4_K_M.gguf on port 8088 and ALWAYS
    terminates port 8088 before launching any Stage 1/2/3 GPU video render.
  - Supports zero-rerun DiT upgrade decode (`fast_conv` -> `nad_tiled` or `1080p_flashvsr`),
    live 1Hz hardware/telemetry status, HTTP Range video playback, and one-click Micro-MLP retrain.
"""
from __future__ import annotations

import atexit
import base64
import ctypes
import json
import mimetypes
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

V2_ROOT = Path(__file__).resolve().parents[1]
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

from commander.telemetry_logger import DEFAULT_SQLITE_PATH
from runtime_v2.engine_v2 import GPU_PYTHON
from web_v2.director_v2 import director_v2_status, expand_idea_v2, stop_director_v2

V2_STUDIO_PORT = int(os.environ.get("CINEMACORE_V2_STUDIO_PORT", "8198"))
STUDIO_V2_BUILD = "2.5-rtx30plus-ready"
UI_HTML_PATH = V2_ROOT / "web_v2" / "studio_v2_ui.html"
STUDIO_OUT_DIR = V2_ROOT / "outputs" / "studio_v2"
UPLOAD_DIR = V2_ROOT / "tmp" / "first_frames"
ASSETS_REF_DIR = V2_ROOT / "assets" / "reference_frames"
MLP_WEIGHTS_PATH = V2_ROOT / "commander" / "trained" / "commander_mlp.pt"
MLP_REPORT_PATH = V2_ROOT / "commander" / "trained" / "train_commander_report.json"

STUDIO_OUT_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_REF_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_MEDIA_ROOTS = [
    STUDIO_OUT_DIR.resolve(),
    UPLOAD_DIR.resolve(),
    ASSETS_REF_DIR.resolve(),
    (V2_ROOT / "outputs").resolve(),
]


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


_LOCK = threading.Lock()
_CURRENT_PROC: Optional[subprocess.Popen] = None
_SERVER_REF: Optional[ReusableThreadingHTTPServer] = None
atexit.register(stop_director_v2)

_JOB: Dict[str, Any] = {
    "status": "idle",       # idle | running | done | error | cancelled
    "kind": "",             # render | upgrade | train
    "stage": "idle",
    "run_id": "",
    "started_at": 0.0,
    "finished_at": 0.0,
    "out_mp4": "",
    "latents_pt": "",
    "work_dir": "",
    "summary": None,
    "error": "",
    "logs": [],
}


def _log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    with _LOCK:
        _JOB["logs"].append(line)
        if len(_JOB["logs"]) > 240:
            _JOB["logs"] = _JOB["logs"][-240:]


def _query_hw() -> Dict[str, Any]:
    gpu = {"name": "Unknown GPU", "util_pct": 0, "vram_used_mb": 0, "vram_total_mb": 0, "temp_c": 0}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=4,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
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

    ram = {"used_gb": 0.0, "total_gb": 0.0, "used_pct": 0, "pagefile_used_gb": 0.0}
    try:
        import psutil

        vm = psutil.virtual_memory()
        sw = psutil.swap_memory()
        ram = {
            "used_gb": round(vm.used / (1024 ** 3), 2),
            "total_gb": round(vm.total / (1024 ** 3), 2),
            "used_pct": int(round(vm.percent)),
            "pagefile_used_gb": round(sw.used / (1024 ** 3), 2),
        }
    except Exception:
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
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            tot = st.ullTotalPhys / (1024 ** 3)
            used = (st.ullTotalPhys - st.ullAvailPhys) / (1024 ** 3)
            ram = {"used_gb": round(used, 2), "total_gb": round(tot, 2), "used_pct": int(st.dwMemoryLoad), "pagefile_used_gb": 0.0}

    return {"gpu": gpu, "ram": ram}


def _query_commander_info() -> Dict[str, Any]:
    rows = 0
    if DEFAULT_SQLITE_PATH.is_file():
        try:
            con = sqlite3.connect(str(DEFAULT_SQLITE_PATH), timeout=3.0)
            rows = int(con.execute("SELECT COUNT(*) FROM step_telemetry").fetchone()[0])
            con.close()
        except Exception:
            pass
    mlp_info: Dict[str, Any] = {"ready": MLP_WEIGHTS_PATH.is_file(), "weights_path": str(MLP_WEIGHTS_PATH)}
    if MLP_REPORT_PATH.is_file():
        try:
            rep = json.loads(MLP_REPORT_PATH.read_text(encoding="utf-8"))
            mlp_info.update(rep.get("micro_mlp", {}))
        except Exception:
            pass
    return {"sqlite_rows": rows, "sqlite_path": str(DEFAULT_SQLITE_PATH), "mlp": mlp_info}


def _kill_proc_tree(proc: subprocess.Popen) -> None:
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True, timeout=6,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        else:
            proc.terminate()
    except Exception:
        pass


def _is_allowed_media(p: Path) -> bool:
    rp = p.resolve()
    return any(str(rp).lower().startswith(str(root).lower()) for root in ALLOWED_MEDIA_ROOTS)


def _list_gallery(limit: int = 32, scope: str = "studio") -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    candidates: List[Path] = []
    roots = [STUDIO_OUT_DIR]
    if scope == "all":
        roots = [V2_ROOT / "outputs"]
    for root in roots:
        if root.is_dir():
            for mp4 in root.rglob("*.mp4"):
                if mp4.name.endswith("_base720p.mp4") or "v_bus.mp4" in mp4.name:
                    continue
                candidates.append(mp4)
    candidates.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    for mp4 in candidates[:limit]:
        wdir = mp4.parent
        sum_p = wdir / "v2_run_summary.json"
        meta: Dict[str, Any] = {}
        if sum_p.is_file():
            try:
                s = json.loads(sum_p.read_text(encoding="utf-8"))
                s2 = s.get("stage2") or {}
                s3 = s.get("stage3") or {}
                meta = {
                    "vram_profile": s.get("vram_profile", ""),
                    "vae_mode": s.get("vae_mode", ""),
                    "delivery": s.get("delivery", "720p_16x9"),
                    "duration_s": s.get("duration_s", 4.0),
                    "seed": s.get("seed", 101),
                    "commander": f"{s.get('commander_mode', '')}/{s.get('commander_preset', '')}",
                    "dit_s": (s2.get("timings_s") or {}).get("dit_total_s"),
                    "pcie_saved_pct": (s2.get("streaming_stats") or {}).get("pcie_reduction_pct"),
                    "peak_vram_gib": (s2.get("telemetry") or {}).get("peak_torch_reserved_gib"),
                    "qc_verdict": (s3.get("qc") or {}).get("verdict"),
                    "prompt": s.get("prompt", ""),
                    "loudness_mode": s.get("loudness_mode", "ambient"),
                    "has_latents": Path(s.get("latents_pt", "")).is_file() if s.get("latents_pt") else False,
                    "latents_pt": s.get("latents_pt", ""),
                    "work_dir": str(wdir),
                }
            except Exception:
                pass
        if not meta.get("has_latents") and (wdir / "stage2_latents.pt").is_file():
            meta["has_latents"] = True
            meta["latents_pt"] = str(wdir / "stage2_latents.pt")
            meta["work_dir"] = str(wdir)
        items.append({
            "name": mp4.name,
            "path": str(mp4),
            "url": "/media?path=" + urllib.parse.quote(str(mp4)),
            "size_mb": round(mp4.stat().st_size / (1024 ** 2), 2),
            "mtime": time.strftime("%m-%d %H:%M", time.localtime(mp4.stat().st_mtime)),
            **meta,
        })
    return items


def _list_image_assets(limit: int = 36) -> List[Dict[str, Any]]:
    imgs: List[Path] = []
    for root in (UPLOAD_DIR, ASSETS_REF_DIR):
        if root.is_dir():
            for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
                for fp in root.rglob(ext):
                    imgs.append(fp)
    imgs.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    out: List[Dict[str, Any]] = []
    for fp in imgs[:limit]:
        out.append({
            "name": fp.name,
            "path": str(fp),
            "url": "/media?path=" + urllib.parse.quote(str(fp)),
            "mtime": time.strftime("%m-%d %H:%M", time.localtime(fp.stat().st_mtime)),
            "source": "upload" if str(fp.resolve()).lower().startswith(str(UPLOAD_DIR.resolve()).lower()) else "preset",
        })
    return out


def _run_subprocess_job(kind: str, run_id: str, cmd: List[str], work_dir: Path, out_mp4: Path, latents_pt: Path) -> None:
    global _CURRENT_PROC
    try:
        _log(f"Launching {kind}: {' '.join(cmd[:6])} ...")
        proc = subprocess.Popen(
            cmd,
            cwd=str(V2_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        with _LOCK:
            _CURRENT_PROC = proc

        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip()
            if not line:
                continue
            if "[V2_PROGRESS]" in line:
                m = re.search(r"stage=([a-zA-Z0-9_]+)", line)
                if m:
                    with _LOCK:
                        _JOB["stage"] = m.group(1)
            _log(line)

        rc = proc.wait()
        with _LOCK:
            was_cancelled = _JOB["status"] == "cancelled"
            _CURRENT_PROC = None
        if was_cancelled:
            _log("Job cancelled cleanly.")
            return
        if rc != 0:
            with _LOCK:
                _JOB["status"] = "error"
                _JOB["stage"] = "error"
                _JOB["error"] = f"Process exited with code {rc}"
                _JOB["finished_at"] = time.time()
            return

        summary = None
        sum_p = work_dir / "v2_run_summary.json"
        if kind == "render" and sum_p.is_file():
            summary = json.loads(sum_p.read_text(encoding="utf-8"))
        elif kind == "upgrade" and (work_dir / "stage3_res.json").is_file():
            summary = {"stage3": json.loads((work_dir / "stage3_res.json").read_text(encoding="utf-8")), "out_mp4": str(out_mp4)}
        elif kind == "train" and MLP_REPORT_PATH.is_file():
            summary = json.loads(MLP_REPORT_PATH.read_text(encoding="utf-8"))

        with _LOCK:
            _JOB["status"] = "done"
            _JOB["stage"] = "done"
            _JOB["out_mp4"] = str(out_mp4) if out_mp4.is_file() else _JOB.get("out_mp4", "")
            _JOB["latents_pt"] = str(latents_pt) if latents_pt.is_file() else _JOB.get("latents_pt", "")
            _JOB["summary"] = summary
            _JOB["finished_at"] = time.time()
        _log(f"Job {kind} completed successfully.")
    except Exception as exc:
        with _LOCK:
            _CURRENT_PROC = None
            _JOB["status"] = "error"
            _JOB["stage"] = "error"
            _JOB["error"] = str(exc)
            _JOB["finished_at"] = time.time()
        _log(f"ERROR: {exc}")


class StudioV2Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return  # Keep console clean

    def _send_json(self, obj: Dict[str, Any], code: int = 200) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> Dict[str, Any]:
        n = int(self.headers.get("Content-Length", "0") or 0)
        if n <= 0:
            return {}
        raw = self.rfile.read(n)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            if not UI_HTML_PATH.is_file():
                self._send_json({"error": "UI HTML missing"}, 404)
                return
            raw = UI_HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if path == "/api/status":
            with _LOCK:
                job_snap = dict(_JOB)
                job_snap["logs"] = list(_JOB["logs"][-80:])
            self._send_json({
                "ok": True,
                "version": "CinemaCore V2 Dynamic",
                "build": STUDIO_V2_BUILD,
                "port": V2_STUDIO_PORT,
                "pid": os.getpid(),
                "hardware": _query_hw(),
                "director": director_v2_status(),
                "commander": _query_commander_info(),
                "job": job_snap,
            })
            return

        if path == "/api/gallery":
            qs = urllib.parse.parse_qs(parsed.query)
            scope = (qs.get("scope") or ["studio"])[0]
            self._send_json({"ok": True, "items": _list_gallery(32, scope=scope)})
            return

        if path == "/api/assets":
            self._send_json({"ok": True, "frames": _list_image_assets(36)})
            return

        if path == "/media":
            qs = urllib.parse.parse_qs(parsed.query)
            raw_p = (qs.get("path") or [""])[0]
            if not raw_p:
                self._send_json({"error": "missing path"}, 400)
                return
            mp = Path(raw_p)
            if not mp.is_file() or not _is_allowed_media(mp):
                self._send_json({"error": "media not found or forbidden"}, 404)
                return
            self._serve_file_with_range(mp)
            return

        self._send_json({"error": "not found"}, 404)

    def _serve_file_with_range(self, fp: Path) -> None:
        ctype, _ = mimetypes.guess_type(str(fp))
        ctype = ctype or "application/octet-stream"
        total = fp.stat().st_size
        rng = self.headers.get("Range")
        start, end = 0, total - 1
        code = 200
        if rng and rng.startswith("bytes="):
            m = re.match(r"bytes=(\d+)-(\d*)", rng)
            if m:
                start = int(m.group(1))
                if m.group(2):
                    end = min(total - 1, int(m.group(2)))
                code = 206
        length = max(0, end - start + 1)
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
        self.send_header("Content-Length", str(length))
        self.end_headers()
        with open(fp, "rb") as f:
            f.seek(start)
            left = length
            while left > 0:
                chunk = f.read(min(262144, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    break
                left -= len(chunk)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json({"ok": False, "error": f"Invalid JSON: {exc}"}, 400)
            return

        if path == "/api/director/expand":
            with _LOCK:
                if _JOB["status"] == "running":
                    self._send_json({"ok": False, "error": "视频渲染任务运行中，请等待完成或取消后再调用导演 LLM"}, 409)
                    return
            res = expand_idea_v2(
                idea=str(body.get("idea") or ""),
                preferred_duration_s=float(body["duration_s"]) if body.get("duration_s") else None,
                preferred_lighting=str(body["lighting"]) if body.get("lighting") else None,
                has_first_frame=bool(body.get("has_first_frame", False)),
                auto_release_after=bool(body.get("auto_release_after", False)),
            )
            self._send_json(res, 200 if res.get("ok") else 500)
            return

        if path == "/api/director/stop":
            self._send_json(stop_director_v2())
            return

        if path == "/api/upload_first_frame":
            data_url = str(body.get("data_url") or "")
            filename = str(body.get("filename") or "first_frame.png")
            m = re.match(r"^data:image/([a-zA-Z0-9+.-]+);base64,(.+)$", data_url)
            if not m:
                self._send_json({"ok": False, "error": "Invalid image data URL"}, 400)
                return
            ext = ".png" if "png" in m.group(1).lower() else ".jpg"
            safe_stem = re.sub(r"[^a-zA-Z0-9_-]", "_", Path(filename).stem)[:32] or "frame"
            dst = UPLOAD_DIR / f"{int(time.time())}_{safe_stem}{ext}"
            dst.write_bytes(base64.b64decode(m.group(2)))
            self._send_json({"ok": True, "path": str(dst), "url": "/media?path=" + urllib.parse.quote(str(dst))})
            return

        if path == "/api/open_folder":
            try:
                STUDIO_OUT_DIR.mkdir(parents=True, exist_ok=True)
                if os.name == "nt":
                    os.startfile(str(STUDIO_OUT_DIR))
                self._send_json({"ok": True, "path": str(STUDIO_OUT_DIR)})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)
            return

        if path == "/api/shutdown":
            force = bool(body.get("force", False))
            with _LOCK:
                running = _JOB["status"] == "running"
                proc = _CURRENT_PROC
            if running and not force:
                self._send_json({"ok": False, "error": "渲染任务正在运行，请先停止或传 force=true"}, 409)
                return
            if running and proc is not None:
                _kill_proc_tree(proc)
            stop_director_v2()
            self._send_json({"ok": True, "shutting_down": True, "build": STUDIO_V2_BUILD})
            srv_ref = _SERVER_REF
            if srv_ref is not None:
                threading.Thread(target=srv_ref.shutdown, daemon=True).start()
            return

        if path == "/api/cancel":
            with _LOCK:
                proc = _CURRENT_PROC
                if _JOB["status"] == "running":
                    _JOB["status"] = "cancelled"
                    _JOB["stage"] = "cancelled"
                    _JOB["finished_at"] = time.time()
            if proc is not None:
                _kill_proc_tree(proc)
            self._send_json({"ok": True})
            return

        if path == "/api/render":
            with _LOCK:
                if _JOB["status"] == "running":
                    self._send_json({"ok": False, "error": "已有渲染任务正在运行"}, 409)
                    return

            prompt = str(body.get("prompt") or "").strip()
            if not prompt:
                self._send_json({"ok": False, "error": "英文 Prompt 不能为空（可先点击 AI 导演扩写）"}, 400)
                return

            # STRICT 3-STAGE ISOLATION: ALWAYS stop Director port-8088 LLM BEFORE any GPU video render!
            stop_res = stop_director_v2()

            raw_seed = int(body.get("seed", 101))
            eff_seed = int(time.time() * 1000) % 2147483647 if raw_seed < 0 else raw_seed
            safe_title = re.sub(r"[^a-zA-Z0-9_-]", "_", str(body.get("title") or "").strip())[:28]
            run_id = f"{safe_title + '_' if safe_title else ''}v2_{time.strftime('%Y%m%d_%H%M%S')}"
            wdir = STUDIO_OUT_DIR / run_id
            wdir.mkdir(parents=True, exist_ok=True)
            delivery = str(body.get("delivery") or "720p_16x9")
            vae_mode = str(body.get("vae_mode") or "nad_tiled")
            out_mp4 = wdir / f"{run_id}_{vae_mode}_{delivery}.mp4"
            lat_pt = wdir / "stage2_latents.pt"

            cmd = [
                GPU_PYTHON, "-u", str(V2_ROOT / "runtime_v2" / "engine_v2.py"),
                "--prompt", prompt,
                "--out", str(out_mp4),
                "--work-dir", str(wdir),
                "--vram-profile", str(body.get("vram_profile") or "auto"),
                "--vae-mode", vae_mode,
                "--delivery", delivery,
                "--seed", str(eff_seed),
                "--duration", str(float(body.get("duration_s", 4.0))),
                "--stage2-steps", str(int(body.get("stage2_steps", 3))),
                "--first-frame-strength", str(float(body.get("first_frame_strength", 0.80))),
                "--text-amp-strength", str(float(body.get("text_amp_strength", 1.0))),
                "--text-amp-blocks", str(body.get("text_amp_blocks") or "36-47"),
                "--text-amp-spatial-focus", str(float(body.get("text_amp_spatial_focus", 0.0))),
                "--dfr-boost", str(float(body.get("dfr_boost", 0.0))),
                "--sensor-grain", str(float(body.get("sensor_grain_intensity", 0.0))),
                "--optical-warmth", str(float(body.get("optical_warmth", 0.0))),
                "--optical-contrast", str(float(body.get("optical_contrast", 1.0))),
                "--vsr-strength", str(float(body.get("vsr_strength", 0.58))),
                "--loudness", str(body.get("loudness_mode") or "ambient"),
                "--commander", str(body.get("commander_mode") or "rule"),
                "--commander-preset", str(body.get("commander_preset") or "conservative"),
            ]
            if body.get("first_frame_path") and Path(str(body["first_frame_path"])).is_file():
                cmd += ["--first-frame", str(body["first_frame_path"])]
            if str(body.get("commander_mode")) == "mlp":
                w_p = str(body.get("commander_weights") or MLP_WEIGHTS_PATH)
                cmd += ["--commander-weights", w_p]

            with _LOCK:
                _JOB.update({
                    "status": "running",
                    "kind": "render",
                    "stage": "starting",
                    "run_id": run_id,
                    "started_at": time.time(),
                    "finished_at": 0.0,
                    "out_mp4": str(out_mp4),
                    "latents_pt": str(lat_pt),
                    "work_dir": str(wdir),
                    "summary": None,
                    "error": "",
                    "logs": [],
                })
            if stop_res.get("stopped_pid"):
                _log(f"Auto-stopped V2 Director LLM (port 8088, PID={stop_res['stopped_pid']}) to guarantee 100% VRAM.")
            threading.Thread(target=_run_subprocess_job, args=("render", run_id, cmd, wdir, out_mp4, lat_pt), daemon=True).start()
            self._send_json({"ok": True, "run_id": run_id, "work_dir": str(wdir)})
            return

        if path == "/api/upgrade_decode":
            with _LOCK:
                if _JOB["status"] == "running":
                    self._send_json({"ok": False, "error": "已有任务正在运行"}, 409)
                    return

            lat_pt = Path(str(body.get("latents_pt") or ""))
            if not lat_pt.is_file():
                self._send_json({"ok": False, "error": f"找不到潜变量缓存: {lat_pt}"}, 400)
                return

            stop_director_v2()
            wdir = lat_pt.parent
            vae_mode = str(body.get("vae_mode") or "nad_tiled")
            delivery = str(body.get("delivery") or "720p_16x9")
            run_id = f"upg_{time.strftime('%H%M%S')}"
            out_mp4 = wdir / f"{wdir.name}_{vae_mode}_{delivery}.mp4"

            cmd = [
                GPU_PYTHON, "-u", str(V2_ROOT / "runtime_v2" / "engine_v2.py"),
                "--stage3-only",
                "--latents", str(lat_pt),
                "--out", str(out_mp4),
                "--work-dir", str(wdir),
                "--vram-profile", str(body.get("vram_profile") or "auto"),
                "--vae-mode", vae_mode,
                "--delivery", delivery,
                "--loudness", str(body.get("loudness_mode") or "ambient"),
                "--sensor-grain", str(float(body.get("sensor_grain_intensity", 0.0))),
                "--optical-warmth", str(float(body.get("optical_warmth", 0.0))),
                "--optical-contrast", str(float(body.get("optical_contrast", 1.0))),
                "--vsr-strength", str(float(body.get("vsr_strength", 0.58))),
            ]
            with _LOCK:
                _JOB.update({
                    "status": "running",
                    "kind": "upgrade",
                    "stage": "stage3_decode",
                    "run_id": run_id,
                    "started_at": time.time(),
                    "finished_at": 0.0,
                    "out_mp4": str(out_mp4),
                    "latents_pt": str(lat_pt),
                    "work_dir": str(wdir),
                    "summary": None,
                    "error": "",
                    "logs": [],
                })
            _log(f"Zero-rerun DiT Upgrade Decode: {vae_mode} / {delivery} from {lat_pt.name}")
            threading.Thread(target=_run_subprocess_job, args=("upgrade", run_id, cmd, wdir, out_mp4, lat_pt), daemon=True).start()
            self._send_json({"ok": True, "run_id": run_id, "out_mp4": str(out_mp4)})
            return

        if path == "/api/commander/train":
            with _LOCK:
                if _JOB["status"] == "running":
                    self._send_json({"ok": False, "error": "已有任务正在运行"}, 409)
                    return
            stop_director_v2()
            run_id = f"train_mlp_{time.strftime('%H%M%S')}"
            ab_p = V2_ROOT / "commander" / "ab_quality_labels.json"
            if not ab_p.is_file():
                ab_p = V2_ROOT / "phase3_verify" / "ab_quality_labels.json"
            cmd = [
                GPU_PYTHON, "-u", str(V2_ROOT / "commander" / "train_commander.py"),
                "--sqlite", str(DEFAULT_SQLITE_PATH),
                "--ab-json", str(ab_p),
                "--out-dir", str(V2_ROOT / "commander" / "trained"),
                "--min-psnr", str(float(body.get("min_psnr", 30.0))),
                "--min-ssim", str(float(body.get("min_ssim", 0.88))),
            ]
            with _LOCK:
                _JOB.update({
                    "status": "running",
                    "kind": "train",
                    "stage": "training_mlp",
                    "run_id": run_id,
                    "started_at": time.time(),
                    "finished_at": 0.0,
                    "summary": None,
                    "error": "",
                    "logs": [],
                })
            threading.Thread(
                target=_run_subprocess_job,
                args=("train", run_id, cmd, V2_ROOT / "commander" / "trained", Path(""), Path("")),
                daemon=True,
            ).start()
            self._send_json({"ok": True, "run_id": run_id})
            return

        self._send_json({"ok": False, "error": "unknown endpoint"}, 404)


def main() -> int:
    global _SERVER_REF
    srv = ReusableThreadingHTTPServer(("127.0.0.1", V2_STUDIO_PORT), StudioV2Handler)
    _SERVER_REF = srv
    print(f"CinemaCore V2 Dynamic Studio ({STUDIO_V2_BUILD}) listening on http://127.0.0.1:{V2_STUDIO_PORT}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_director_v2()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
