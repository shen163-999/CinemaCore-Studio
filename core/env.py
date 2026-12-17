# -*- coding: utf-8 -*-
"""CinemaCore portable environment bootstrap and engine.yaml loader.

Enforces offline inference by default, ASCII-safe local cache/temp paths inside the
repository directory, dGPU pinning, and line-1 MMGP + VMM anti-WDDM-spill initialization
before Torch allocates GPU memory.
"""
from __future__ import annotations

import copy
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict

CINEMACORE_ROOT = Path(__file__).resolve().parents[1]
VENDOR_ROOT = CINEMACORE_ROOT / "vendor"
ENGINE_YAML_PATH = CINEMACORE_ROOT / "configs" / "engine.yaml"
ENGINE_EXAMPLE_YAML_PATH = CINEMACORE_ROOT / "configs" / "engine.example.yaml"

_RUNTIME_BOOTSTRAPPED = False
_CONFIG_CACHE: Dict[str, Any] | None = None


def resolve_path(value: str | Path | None, *, base: Path = CINEMACORE_ROOT) -> str:
    """Resolve a relative repository path against CINEMACORE_ROOT while preserving bare executables."""
    if value is None:
        return ""
    s = str(value).strip()
    if not s:
        return ""
    p = Path(s)
    if p.is_absolute():
        return str(p)
    # Preserve bare executable names found on PATH (e.g. 'ffmpeg', 'ffprobe')
    if ("/" not in s and "\\" not in s) and shutil.which(s):
        return s
    return str((base / p).resolve())


def _resolve_config_paths(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve relative paths in loaded engine.yaml into absolute paths transparently."""
    out = copy.deepcopy(cfg)

    for sec_key in ("paths", "storage_limits"):
        sec = out.get(sec_key)
        if isinstance(sec, dict):
            for k, v in list(sec.items()):
                if isinstance(v, str) and (k.endswith("_dir") or k.endswith("_root") or k.endswith("_db") or k == "local_models"):
                    sec[k] = resolve_path(v)

    env_sec = out.get("environments")
    if isinstance(env_sec, dict):
        for k in ("gpu_python", "control_python", "ffmpeg", "ffprobe", "rife_exe"):
            v = env_sec.get(k)
            if isinstance(v, str) and v.strip():
                cand = resolve_path(v)
                if k in ("ffmpeg", "ffprobe") and not Path(cand).is_file():
                    found = shutil.which(k)
                    env_sec[k] = found or cand
                elif k in ("gpu_python", "control_python") and not Path(cand).is_file():
                    env_sec[k] = sys.executable
                else:
                    env_sec[k] = cand

    dir_sec = out.get("director")
    if isinstance(dir_sec, dict):
        for k in ("llama_server_exe", "models_dir", "preferred_gguf"):
            v = dir_sec.get(k)
            if isinstance(v, str) and v.strip():
                dir_sec[k] = resolve_path(v)

    models_sec = out.get("models")
    if isinstance(models_sec, dict):
        ltx = models_sec.get("ltx25")
        if isinstance(ltx, dict):
            for k, v in list(ltx.items()):
                if isinstance(v, str) and v.strip() and k not in ("default_video_vae",):
                    ltx[k] = resolve_path(v)
            slots = ltx.get("slots")
            if isinstance(slots, dict):
                for slot_cfg in slots.values():
                    if isinstance(slot_cfg, dict) and isinstance(slot_cfg.get("checkpoint"), str):
                        slot_cfg["checkpoint"] = resolve_path(slot_cfg["checkpoint"])
        aux = models_sec.get("aux")
        if isinstance(aux, dict):
            for k, v in list(aux.items()):
                if isinstance(v, str) and v.strip():
                    aux[k] = resolve_path(v)

    return out


def build_runtime_env() -> Dict[str, str]:
    tmp_dir = str(CINEMACORE_ROOT / "tmp")
    hf_home = str(CINEMACORE_ROOT / "cache" / "hf")
    torch_home = str(CINEMACORE_ROOT / "cache" / "torch")
    u2net_home = str(CINEMACORE_ROOT / "models" / "aux" / "rembg")
    allow_online = os.environ.get("CINEMACORE_ALLOW_ONLINE", "0").strip() == "1"
    env_map: Dict[str, str] = {
        "NO_ALBUMENTATIONS_UPDATE": "1",
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "TMP": tmp_dir,
        "TEMP": tmp_dir,
        "HF_HOME": hf_home,
        "TORCH_HOME": torch_home,
        "U2NET_HOME": u2net_home,
        "CUDA_MODULE_LOADING": "LAZY",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
    }
    if not allow_online:
        env_map["HF_HUB_OFFLINE"] = "1"
        env_map["TRANSFORMERS_OFFLINE"] = "1"
        env_map["DIFFUSERS_OFFLINE"] = "1"
    return env_map


HARDCODED_ENV: Dict[str, str] = build_runtime_env()


def apply_offline_env() -> Dict[str, str]:
    """Force all required offline, UTF-8, local cache, and CUDA env vars."""
    env_map = build_runtime_env()
    for d in (
        env_map["TMP"],
        env_map["HF_HOME"],
        env_map["TORCH_HOME"],
        env_map["U2NET_HOME"],
        str(CINEMACORE_ROOT / "cache" / "text_embeds"),
    ):
        os.makedirs(d, exist_ok=True)
    for k, v in env_map.items():
        os.environ[k] = v

    # Prepend bundled tools/bin (ffmpeg, ffprobe, llama-server) to PATH if present
    local_bin = CINEMACORE_ROOT / "tools" / "bin"
    if local_bin.is_dir():
        cur_path = os.environ.get("PATH", "")
        if str(local_bin).lower() not in cur_path.lower():
            os.environ["PATH"] = f"{local_bin}{os.pathsep}{cur_path}"

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="backslashreplace")
            except Exception:
                pass
    return dict(env_map)


def load_engine_config(path: Path | str | None = None, reload: bool = False) -> Dict[str, Any]:
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None and not reload and path is None:
        return _CONFIG_CACHE
    import yaml

    if path is not None:
        cfg_path = Path(path)
    elif ENGINE_YAML_PATH.is_file():
        cfg_path = ENGINE_YAML_PATH
    elif ENGINE_EXAMPLE_YAML_PATH.is_file():
        cfg_path = ENGINE_EXAMPLE_YAML_PATH
    else:
        raise FileNotFoundError(
            f"Missing {ENGINE_YAML_PATH} (and fallback {ENGINE_EXAMPLE_YAML_PATH}). "
            "Run `python adapter/cinemacore_adapter.py --write-config` first."
        )

    with open(cfg_path, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f) or {}
    cfg = _resolve_config_paths(raw_cfg)
    if path is None:
        _CONFIG_CACHE = cfg
    return cfg


def ensure_vendor_on_path() -> None:
    """Put CinemaCore root and vendored clean runtime at front of sys.path."""
    for p in (str(VENDOR_ROOT), str(CINEMACORE_ROOT)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)


def bootstrap_gpu_runtime(enable_vmm: bool = True, enable_ram_alloc: bool = True) -> Dict[str, Any]:
    """Bootstrap offline env, vendor mmgp 4.4.0 FIRST, VMM allocator, and qtypes.

    MUST be called before importing torch or safetensors in any GPU process.
    """
    global _RUNTIME_BOOTSTRAPPED
    apply_offline_env()
    ensure_vendor_on_path()

    status: Dict[str, Any] = {
        "mmgp_version": None,
        "vmm_active": False,
        "ram_alloc_active": False,
        "qtypes_registered": False,
    }

    # Line-1 MMGP import before torch/safetensors (prevents Windows 0xC0000005)
    import mmgp  # noqa: F401
    status["mmgp_version"] = getattr(mmgp, "__version__", "unknown")

    if not _RUNTIME_BOOTSTRAPPED:
        if enable_ram_alloc:
            try:
                from mmgp.allocator import ram as ram_allocator
                if not getattr(ram_allocator, "active", False):
                    ram_allocator.install()
                status["ram_alloc_active"] = bool(getattr(ram_allocator, "active", False))
            except Exception as exc:
                status["ram_alloc_error"] = str(exc)

        import torch
        torch.set_grad_enabled(False)

        if enable_vmm and torch.cuda.is_available():
            try:
                from mmgp import allocator
                allocator.install(spill=False)  # Prevent silent WDDM system RAM spillover
                status["vmm_active"] = True
            except Exception as exc:
                status["vmm_error"] = str(exc)

        cfg = load_engine_config()
        from shared.utils import files_locator as fl
        fl.set_checkpoints_paths([
            cfg["paths"]["ckpts_root"],
            cfg["paths"]["local_models"],
            str(CINEMACORE_ROOT),
        ])

        try:
            from mmgp import quant_router
            from shared.kernels import int8_backend, kernel_policy

            try:
                quant_router.unregister_handler(".fp8_quanto_bridge")
            except Exception:
                pass
            quant_router.register_handler("shared.qtypes.asym_w4a8_int8")
            quant_router.register_handler("shared.qtypes.int8_convrot")
            kernel_policy.configure("fast")
            int8_backend.configure("kitchen", 0)
            status["qtypes_registered"] = True
        except Exception as exc:
            status["qtypes_error"] = str(exc)

        try:
            from mmgp import offload as mmgp_offload
            from shared.attention import get_default_attention_mode

            cfg_attn = str(cfg.get("hardware", {}).get("attention_mode", "auto") or "auto").strip()
            attn_mode = get_default_attention_mode() if cfg_attn == "auto" else cfg_attn
            mmgp_offload.shared_state["_attention"] = attn_mode
            status["attention_mode"] = attn_mode
        except Exception as exc:
            status["attention_error"] = str(exc)

        hw_cfg = cfg.get("hardware", {})
        max_threads = int(hw_cfg.get("max_cpu_threads", 4))
        try:
            torch.set_num_threads(max_threads)
            if "cv2" in sys.modules:
                sys.modules["cv2"].setNumThreads(min(2, max_threads))
        except Exception:
            pass
        if bool(hw_cfg.get("desktop_friendly_priority", True)) and sys.platform == "win32":
            try:
                import psutil
                psutil.Process(os.getpid()).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
                status["desktop_priority"] = "below_normal"
            except Exception:
                pass

        _RUNTIME_BOOTSTRAPPED = True
    else:
        status["vmm_active"] = enable_vmm
        status["qtypes_registered"] = True

    return status


def trim_process_ram_windows() -> None:
    """Reclaim idle working-set RAM pages on Windows so browser/desktop multitasking never stalls."""
    import gc

    gc.collect()
    if sys.platform == "win32":
        try:
            import ctypes
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetProcessWorkingSetSize(handle, ctypes.c_size_t(-1), ctypes.c_size_t(-1))
        except Exception:
            pass
