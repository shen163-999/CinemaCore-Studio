# -*- coding: utf-8 -*-
"""Portable-First Dynamic Path Resolver for CinemaCore Studio v2.0 Dynamic.

Resolution order for every runtime resource:
  1. Standard local layout inside repo root (.venv, models/ltx25, tools/bin, models/flashvsr)
  2. Optional override in configs/paths.json (relative ./ or absolute paths)
  3. Graceful fallback for optional assets (FlashVSR / Director)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

V2_ROOT = Path(__file__).resolve().parents[1]
PATHS_JSON = V2_ROOT / "configs" / "paths.json"

_VENV_PY = ".venv/Scripts/python.exe" if sys.platform == "win32" else ".venv/bin/python"
_LLAMA_BIN = "tools/bin/llama-server.exe" if sys.platform == "win32" else "tools/bin/llama-server"

_LOCAL_PORTABLE_REL: Dict[str, str] = {
    "gpu_python": _VENV_PY,
    "control_python": _VENV_PY,
    "ckpts_root": "models/ltx25",
    "ffmpeg_dir": "tools/bin",
    "flashvsr_dir": "models/flashvsr",
    "director_dir": "models/director",
    "llama_server_exe": _LLAMA_BIN,
}

_CACHE: Dict[str, str] | None = None


def _load_paths_json() -> Dict[str, Any]:
    if PATHS_JSON.is_file():
        try:
            return json.loads(PATHS_JSON.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def resolve_v2_path(key: str) -> Path:
    global _CACHE
    if _CACHE is None:
        raw = _load_paths_json()
        _CACHE = {k: str(v) for k, v in raw.items() if not k.startswith("_") and v}

    rel = _LOCAL_PORTABLE_REL.get(key)
    if rel:
        cand = V2_ROOT / rel
        if cand.exists():
            return cand

    val = _CACHE.get(key, "")
    if val:
        p = Path(val)
        if not p.is_absolute():
            p = (V2_ROOT / p).resolve()
        return p

    if key in ("gpu_python", "control_python"):
        return Path(sys.executable)
    return V2_ROOT / (rel or key)


def _resolve_main_ckpt(ckpts: Path) -> Path:
    for cand in (
        V2_ROOT / "models" / "ltx25" / "ltx25_distilled_v2_dehydrated.safetensors",
        V2_ROOT / "models" / "ltx25_distilled_v2_dehydrated.safetensors",
        ckpts / "ltx25_distilled_v2_dehydrated.safetensors",
        V2_ROOT / "models" / "ltx25" / "ltx25_distilled_w4a8.safetensors",
    ):
        if cand.is_file():
            return cand
    return V2_ROOT / "models" / "ltx25" / "ltx25_distilled_v2_dehydrated.safetensors"


def resolve_engine_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(cfg)
    ckpts = resolve_v2_path("ckpts_root")
    ff_dir = resolve_v2_path("ffmpeg_dir")
    gpu_py = resolve_v2_path("gpu_python")
    ctrl_py = resolve_v2_path("control_python")
    if not ctrl_py.is_file():
        ctrl_py = gpu_py
    fvsr = resolve_v2_path("flashvsr_dir")

    ff_name = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    fp_name = "ffprobe.exe" if sys.platform == "win32" else "ffprobe"
    ff_exe = ff_dir / ff_name
    fp_exe = ff_dir / fp_name

    envs = dict(out.get("environments") or {})
    envs["gpu_python"] = str(gpu_py)
    envs["control_python"] = str(ctrl_py)
    envs["ffmpeg"] = str(ff_exe) if ff_exe.is_file() else "ffmpeg"
    envs["ffprobe"] = str(fp_exe) if fp_exe.is_file() else "ffprobe"
    out["environments"] = envs

    paths = dict(out.get("paths") or {})
    paths["ckpts_root"] = str(ckpts)
    paths["local_models"] = str(V2_ROOT / "models")
    paths["outputs_dir"] = str(V2_ROOT / "outputs")
    paths["projects_dir"] = str(V2_ROOT / "projects")
    paths["assets_3d_dir"] = str(V2_ROOT / "assets_3d")
    paths["tools_dir"] = str(V2_ROOT / "tools")
    paths["state_db"] = str(V2_ROOT / "cache" / "cinemacore_batch.db")
    out["paths"] = paths

    slim = dict(out.get("storage_limits") or {})
    slim["tmp_dir"] = str(V2_ROOT / "tmp")
    slim["text_cache_dir"] = str(V2_ROOT / "cache" / "text_embeds")
    out["storage_limits"] = slim

    ev = dict(out.get("env_vars") or {})
    ev["TMP"] = str(V2_ROOT / "tmp")
    ev["TEMP"] = str(V2_ROOT / "tmp")
    ev["HF_HOME"] = str(V2_ROOT / "cache" / "hf")
    ev["TORCH_HOME"] = str(V2_ROOT / "cache" / "torch")
    ev["U2NET_HOME"] = str(V2_ROOT / "models" / "aux" / "rembg")
    out["env_vars"] = ev

    models = dict(out.get("models") or {})
    ltx = dict(models.get("ltx25") or {})
    main_ckpt = str(_resolve_main_ckpt(ckpts))
    ltx["active_transformer"] = main_ckpt
    ltx["distilled_w4a8"] = main_ckpt
    if isinstance(ltx.get("slots"), dict):
        new_slots = {}
        for s_name, s_cfg in ltx["slots"].items():
            if isinstance(s_cfg, dict):
                sc = dict(s_cfg)
                if sc.get("checkpoint"):
                    sc["checkpoint"] = main_ckpt
                new_slots[s_name] = sc
            else:
                new_slots[s_name] = s_cfg
        ltx["slots"] = new_slots
    ltx["gemma4_dir"] = str(ckpts / "gemma4-12b-ltx-v1")
    ltx["gemma4_ckpt"] = str(ckpts / "gemma4-12b-ltx-v1" / "gemma4-12b-ltx-v1_int8_convrot.safetensors")
    ltx["text_projection"] = str(ckpts / "ltx-2.5-22b_text_embedding_projection_bf16.safetensors")
    ltx["video_connector"] = str(ckpts / "ltx-2.5-22b_video_embeddings_connector_int8_convrot.safetensors")
    ltx["audio_connector"] = str(ckpts / "ltx-2.5-22b_audio_embeddings_connector_int8_convrot.safetensors")
    ltx["video_vae_fast"] = str(ckpts / "ltx-2.5-22b_video_vae_bf16.safetensors")
    ltx["video_vae_nad"] = str(ckpts / "ltx-2.5-22b_diffusion_video_vae_bf16.safetensors")
    ltx["audio_vae"] = str(ckpts / "ltx-2.5-22b_audio_vae_bf16.safetensors")
    ltx["vocoder"] = str(ckpts / "ltx-2.5-22b_vocoder_bf16.safetensors")
    ltx["spatial_upscaler"] = str(ckpts / "ltx-2.5-spatial-upscaler-x2-1.0_bf16.safetensors")
    ltx["temporal_upscaler"] = str(ckpts / "ltx-2.5-temporal-upscaler-x2-1.0_bf16.safetensors")
    ltx["model_config"] = str(V2_ROOT / "vendor" / "models" / "ltx2" / "configs" / "ltx2_25_22b_config.json")
    models["ltx25"] = ltx

    aux = dict(models.get("aux") or {})
    aux["silero_vad"] = str(V2_ROOT / "models" / "aux" / "silero_vad.onnx")
    aux["flashvsr_dir"] = str(fvsr)
    models["aux"] = aux
    out["models"] = models
    return out
