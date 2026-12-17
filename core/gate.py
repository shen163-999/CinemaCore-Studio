# -*- coding: utf-8 -*-
"""CinemaCore Gate & Guardrails (core/gate.py).

Enforces:
- Pydantic v2 ShotSpec / BatchSpec strict grid & permanent blacklist validation
- Windows Commit Limit >= 32 GiB check & FFmpeg/FFprobe preflight
- Single-tenant VRAM mutex (>= 9.5 GiB free; lists Top 3 dGPU processes on conflict)
- Windows sleep prevention via SetThreadExecutionState
- GPU thermal throttle (> 84C pause until <= 74C)
- Windows Job Object / psutil watchdog & zombie GPU process cleanup
- Automatic LRU cache eviction for tmp/ (15 GB) and text_embeds/ (2 GB)
- Unified first-frame RGB preprocessor (3ch RGB assert + aspect center crop + 64/32 alignment)
"""
from __future__ import annotations

import contextlib
import ctypes
import gc
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import psutil
from pydantic import BaseModel, Field, field_validator, model_validator

from core.env import CINEMACORE_ROOT, apply_offline_env, load_engine_config

# Permanent engineering blacklist tokens (Engineering Rule #6 + v2 Windows 12GB rejects)
FORBIDDEN_TOKENS = (
    "nvfp4",
    "dlss5",
    "dlss_5",
    "alpha-gen",
    "alpha_gen",
    "ingredients",
    "pixel-spatial-upscaler",
    "pixel_spatial_upscaler",
    "teacache",
    "genesis",
    "triposr",
    "musetalk",
    "lbm-relight",
    "prunaai",
    "sol-refiner",
    "trellis2",
)

STRUCTURAL_IC_LORAS = (
    "union-control",
    "motion-track",
    "cameraman",
    "layout-to-render",
    "ltx-ripple",
    "ainvfx-fluid",
)


class LoRASpec(BaseModel):
    path: str
    strength: float = Field(default=1.0, ge=0.0, le=1.5)
    stage: Literal["stage1", "stage2", "both"] = "both"

    @field_validator("path")
    @classmethod
    def check_blacklist(cls, v: str) -> str:
        low = v.lower()
        for tok in FORBIDDEN_TOKENS:
            if tok in low:
                raise ValueError(f"Blacklisted token '{tok}' forbidden in LoRA path: {v}")
        return v


class ShotSpec(BaseModel):
    shot_id: str
    prompt: str
    negative_prompt: str = ""
    width: int = 1280
    height: int = 704
    num_frames: int = 121
    fps: int = 24
    seed: int = 42
    two_stage: bool = True
    num_inference_steps: int = 8
    stage2_steps: int = 3
    video_cfg: float = 1.0
    audio_cfg: float = 1.0
    stg_scale: float = 0.0
    stg_layers: List[int] = Field(default_factory=lambda: [28])
    modality_scale: float = 1.0
    cfg_rescale: float = 0.0
    ge_gamma: float = 1.0
    nag_scale: float = 0.0
    nag_tau: float = 3.5
    nag_alpha: float = 0.5
    limited_interval: Optional[Tuple[int, int]] = None  # inclusive (start_step, end_step)
    first_frame_path: Optional[str] = None
    first_frame_strength: float = Field(default=0.85, ge=0.0, le=1.0)
    control_video_path: Optional[str] = None
    control_video_strength: float = Field(default=0.7, ge=0.0, le=1.0)
    audio_guide_path: Optional[str] = None
    video_vae: Literal["fast", "nad"] = "nad"
    vae_decode_seed: int = 1234
    transformer_path: Optional[str] = None
    loras: List[LoRASpec] = Field(default_factory=list)
    distill_strength_in_base: float = Field(default=0.0, ge=0.0, le=1.0)
    distill_lora_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    use_external_t2i: bool = False
    use_teacache: bool = False
    use_dlss5: bool = False
    enable_sdr_to_hdr: bool = False
    enable_flashvsr: bool = False
    flashvsr_scale: float = 1.5
    enable_optics_master: bool = False
    is_quiet_shot: bool = False
    save_latents: bool = False
    early_preview_step: Optional[int] = None
    # --- CinemaCore v2 Native Fields (100% backward-compatible with Step 1 JSON) ---
    base_slot: Literal["auto", "primary_acting", "acting_dev", "fast_distilled", "ic_lora_3d", "ic_lora_3d_dev", "draft_fast"] = "auto"
    target_frames: Optional[int] = None
    temporal_mode: Literal["native_24", "upsample_12_to_24", "long_window_sink"] = "native_24"
    sampler: Literal["auto", "euler", "euler_ancestral", "dpmpp_2m"] = "auto"
    dfr_spatial_detail: bool = False
    dfr_temporal_multiround: bool = False
    enable_refine_details: bool = False
    msr_refs: List[Dict[str, Any]] = Field(default_factory=list)
    fluid_overlay_prompt: Optional[str] = None
    ripple_first_frame_path: Optional[str] = None
    shot_scale: Optional[str] = None
    prompt_zones: Optional[List[Dict[str, Any]]] = None
    enable_rife: bool = False
    rife_factor: int = Field(default=2, ge=1, le=4)
    enable_deflicker: bool = False
    camera_motion: Literal["static", "tracking"] = "static"
    scene_id: str = "scene_01"
    project_id: str = "default"
    blender_passes_dir: Optional[str] = None
    dialogue_text: Optional[str] = None
    audio_l_cut_allowed: bool = True
    # --- CinemaCore v2.2 Visual & Audio Overhaul Frozen Fields ---
    enable_shutter_blur: bool = False
    action_high_motion: bool = False
    audio_env: Literal["auto", "indoor_dry", "outdoor_rain", "battlefield"] = "auto"
    camera_preset: Literal["legacy_wo03", "cinematic_34"] = "legacy_wo03"
    facade_style: Literal["legacy_wo03", "architectural_relief"] = "legacy_wo03"
    ic_control_end_step: Optional[int] = None
    extra_keyframes: List[Dict[str, Any]] = Field(default_factory=list)
    msr_stage1_lora_strength: float = Field(default=0.85, ge=0.0, le=1.2)
    msr_stage1_cond_strength: float = Field(default=0.90, ge=0.0, le=1.0)
    msr_release_step: Optional[int] = None
    msr_stage2_enabled: bool = False
    msr_stage2_lora_strength: float = Field(default=0.0, ge=0.0, le=1.2)
    # --- CinemaCore v2.3 Clean-Master Frozen Fields ---
    route_mode: Literal["native_pure", "native_msr", "previz_only", "vfx_3d_layered", "vfx_3d_firstframe"] = "native_pure"
    use_3d: bool = False
    enable_matte_lift: bool = False
    archive_10bit: bool = False
    msr_v2_stage1_strength: float = Field(default=0.85, ge=0.0, le=1.2)
    msr_v2_stage2_strength: float = Field(default=0.0, ge=0.0, le=0.55)
    momentum_strengths: Tuple[float, float] = (0.90, 0.72)
    crop_to_16_9_720p: bool = False
    # --- CinemaCore v2.4 Core Upgrades ---
    ic_lora_release_ratio: float = Field(default=0.38, ge=0.1, le=1.0)
    ic_release_sigma: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    msr_canvas_mode: Literal["white", "mid_gray", "dark_gray"] = "mid_gray"
    msr_release_ratio: Optional[float] = Field(default=None, ge=0.1, le=1.0)
    stage2_first_frame_strength: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    # --- CinemaCore v2.6 Dual-W4A8 Pro (Zero-LoRA Sampling, De-Oiling & Dev Acceleration) ---
    stage2_sampler: Literal["auto", "euler", "euler_ancestral", "dpmpp_2m"] = "euler"
    ancestral_eta: float = Field(default=0.0, ge=0.0, le=1.0)
    nag_stage2_decay: float = Field(default=0.0, ge=0.0, le=1.0)
    text_amp_strength: float = Field(default=1.0, ge=0.5, le=1.6)
    text_amp_blocks: str = "36-47"
    text_amp_spatial_focus: float = Field(default=0.0, ge=0.0, le=1.0)
    self_refiner_plan: str = ""
    self_refiner_uncertainty: float = Field(default=0.08, ge=0.0, le=1.0)
    guider_mode: Literal["cfg", "apg", "cfg_star"] = "cfg"
    apg_eta: float = Field(default=0.2, ge=0.0, le=1.5)
    apg_norm_threshold: float = Field(default=2.5, ge=0.0, le=20.0)
    magcache_thresh: float = Field(default=0.0, ge=0.0, le=0.2)
    early_cfg_cutoff: Optional[float] = Field(default=None, ge=0.1, le=1.0)
    dfr_boost: float = Field(default=0.04, ge=0.0, le=0.15)
    # --- CinemaCore v2.7 Plan B+ & Micro-Realism Tuning ---
    stage1_ancestral_eta: float = Field(default=0.0, ge=0.0, le=1.0)
    stage2_lora_strength: Optional[float] = Field(default=None, ge=0.0, le=1.5)
    sensor_grain_intensity: float = Field(default=0.0, ge=0.0, le=0.05)

    @model_validator(mode="after")
    def enforce_engineering_constitution(self) -> "ShotSpec":
        # Rule 5 & 6: permanent blacklist
        if self.use_external_t2i:
            raise ValueError("External T2I first-frame generation is permanently forbidden (use LTX 17-frame snap or 9-frame static Look Still).")
        if self.use_teacache:
            raise ValueError("TeaCache is permanently forbidden for final renders.")
        if self.use_dlss5:
            raise ValueError("DLSS 5 is permanently forbidden.")
        if self.dfr_temporal_multiround:
            raise ValueError("Temporal multi-round DFR is permanently forbidden (only dfr_spatial_detail=True is allowed).")
        if self.transformer_path:
            low_t = self.transformer_path.lower()
            for tok in FORBIDDEN_TOKENS:
                if tok in low_t:
                    raise ValueError(f"Blacklisted token '{tok}' forbidden in transformer_path: {self.transformer_path}")

        # Rule 6: Grid alignment
        if self.num_frames < 9 or (self.num_frames % 8 != 1):
            raise ValueError(f"num_frames must satisfy num_frames % 8 == 1 (got {self.num_frames}).")
        divisor = 64 if self.two_stage else 32
        if self.width % divisor != 0 or self.height % divisor != 0:
            raise ValueError(
                f"Resolution {self.width}x{self.height} must be divisible by {divisor} "
                f"({'two_stage' if self.two_stage else 'single_stage'})."
            )

        # Sync v2.3 soft MSR defaults with legacy fields
        if "msr_v2_stage1_strength" in self.model_fields_set or "msr_stage1_lora_strength" not in self.model_fields_set:
            self.msr_stage1_lora_strength = float(self.msr_v2_stage1_strength)
        else:
            self.msr_v2_stage1_strength = float(self.msr_stage1_lora_strength)
        if "msr_v2_stage2_strength" in self.model_fields_set or "msr_stage2_lora_strength" not in self.model_fields_set:
            self.msr_stage2_lora_strength = float(self.msr_v2_stage2_strength)
            self.msr_stage2_enabled = bool(self.msr_v2_stage2_strength > 0.0)
        elif not self.msr_stage2_enabled or self.msr_stage2_lora_strength <= 0.0:
            self.msr_stage2_enabled = False
            self.msr_v2_stage2_strength = 0.0

        # Rule 6 + Module 3 + v2.3: Single spatial/identity LoRA per stage & FlashVSR+ vs Refine-Details mutual exclusion
        struct_hits = []
        s1_spatial: List[str] = []
        s2_spatial: List[str] = []
        has_refine_lora = bool(self.enable_refine_details)
        for lr in self.loras:
            low = lr.path.lower()
            if "refine-details" in low:
                has_refine_lora = True
                if self.width > 1024 or self.height > 576:
                    raise ValueError(
                        "Full-frame refine-details > 1024x576 is forbidden; use tiled latent_cinema_polish (1024x576, 50% overlap)."
                    )
            for s_tok in STRUCTURAL_IC_LORAS:
                if s_tok in low:
                    struct_hits.append(s_tok)
                    if lr.stage in ("stage1", "both"):
                        s1_spatial.append(s_tok)
                    if lr.stage in ("stage2", "both"):
                        s2_spatial.append(s_tok)
            if "msr" in low:
                if lr.stage in ("stage1", "both"):
                    s1_spatial.append("msr")
                if lr.stage in ("stage2", "both"):
                    s2_spatial.append("msr")
        if self.msr_refs:
            s1_spatial.append("msr_refs")
            if self.msr_stage2_enabled and self.msr_stage2_lora_strength > 0.0:
                s2_spatial.append("msr_refs")
        if len(set(struct_hits)) > 1:
            raise ValueError(f"Stacking multiple structural IC-LoRAs is forbidden: {struct_hits}")
        if len(s1_spatial) > 1 or len(s2_spatial) > 1:
            raise ValueError(
                f"Stacking two spatial-control/identity LoRAs in the same stage is forbidden: "
                f"stage1={s1_spatial}, stage2={s2_spatial}"
            )
        if self.enable_flashvsr and has_refine_lora:
            raise ValueError(
                "FlashVSR+ 1.5x and Refine-Details are mutually exclusive (prevents digital white-edge oversharpening)."
            )

        # Fix 2: Hard mutual exclusion between Dev base (primary_acting / acting_dev / ic_lora_3d_dev) and MSR V2 (Distilled-only)
        is_dev_base = (
            self.base_slot in ("primary_acting", "acting_dev", "ic_lora_3d_dev")
            or (self.transformer_path and ("dev_diffusion_model" in self.transformer_path.lower() or "dev_w4a8" in self.transformer_path.lower()))
        )
        has_msr = bool(self.msr_refs) or any("msr" in lr.path.lower() for lr in self.loras)
        if is_dev_base and has_msr:
            raise ValueError("Dev base (primary_acting / acting_dev) and MSR V2 (trained for Distilled) are mutually exclusive.")

        # Rule 3.2: Prevent double distillation overshoot
        if (self.distill_strength_in_base + self.distill_lora_strength) > 1.001:
            raise ValueError(
                f"Effective distillation strength ({self.distill_strength_in_base + self.distill_lora_strength:.2f}) "
                "exceeds 1.0 cap."
            )

        # Rule 2.1: Distilled slots default to video_cfg=1.0 when omitted, then CFG / NAG mutual exclusion
        if self.base_slot in ("fast_distilled", "ic_lora_3d", "draft_fast") and "video_cfg" not in self.model_fields_set:
            self.video_cfg = 1.0
        if self.video_cfg > 1.001 and self.nag_scale > 0.0:
            self.nag_scale = 0.0

        return self


class BatchSpec(BaseModel):
    batch_id: str
    output_dir: Optional[str] = None
    shots: List[ShotSpec] = Field(min_length=1)


# --- Hardware & OS Preflight ---

def get_memory_stats() -> Dict[str, float]:
    vm = psutil.virtual_memory()
    sm = psutil.swap_memory()
    # On Windows psutil.virtual_memory().total + swap_memory().total is physical + pagefile commit capacity
    ram_total_gib = vm.total / (1024 ** 3)
    ram_used_gib = vm.used / (1024 ** 3)
    commit_limit_gib = (vm.total + sm.total) / (1024 ** 3)
    # Also read exact CommitLimit from GlobalMemoryStatusEx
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
        ms = MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        commit_limit_gib = ms.ullTotalPageFile / (1024 ** 3)
    except Exception:
        pass
    return {
        "ram_total_gib": round(ram_total_gib, 2),
        "ram_used_gib": round(ram_used_gib, 2),
        "commit_limit_gib": round(commit_limit_gib, 2),
    }


def query_gpu_stats() -> Dict[str, Any]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free,memory.used,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True, timeout=10).strip().splitlines()[0]
    parts = [p.strip() for p in out.split(",")]
    return {
        "name": parts[0],
        "vram_total_gib": round(float(parts[1]) / 1024.0, 3),
        "vram_free_gib": round(float(parts[2]) / 1024.0, 3),
        "vram_used_gib": round(float(parts[3]) / 1024.0, 3),
        "temp_c": float(parts[4]),
    }


def top_dgpu_processes(limit: int = 3) -> List[Dict[str, Any]]:
    procs: List[Dict[str, Any]] = []
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip()
        for line in out.splitlines():
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                try:
                    mem_mb = float(parts[2])
                except ValueError:
                    mem_mb = 0.0
                procs.append({"pid": int(parts[0]), "name": parts[1], "vram_mb": mem_mb})
    except Exception:
        pass
    procs.sort(key=lambda x: x["vram_mb"], reverse=True)
    return procs[:limit]


def check_commit_limit(min_gib: float = 32.0) -> Dict[str, float]:
    stats = get_memory_stats()
    if stats["commit_limit_gib"] < min_gib:
        if os.name == "nt":
            raise RuntimeError(
                f"Windows Commit Limit {stats['commit_limit_gib']:.2f} GiB < {min_gib:.1f} GiB "
                "(risk of WinError 1455). Increase pagefile size."
            )
        print(
            f"[Gate][WARN] Linux RAM+Swap total {stats['commit_limit_gib']:.2f} GiB < {min_gib:.1f} GiB recommended.",
            flush=True,
        )
    return stats


def verify_ffmpeg_tools() -> Dict[str, str]:
    cfg = load_engine_config()
    ffmpeg = str(cfg["environments"]["ffmpeg"])
    ffprobe = str(cfg["environments"]["ffprobe"])
    ff_ok = os.path.isfile(ffmpeg) or bool(shutil.which(ffmpeg))
    ffp_ok = os.path.isfile(ffprobe) or bool(shutil.which(ffprobe))
    if not ff_ok or not ffp_ok:
        raise FileNotFoundError(f"Missing locked ffmpeg/ffprobe: {ffmpeg} | {ffprobe}")
    enc = subprocess.check_output([ffmpeg, "-hide_banner", "-encoders"], text=True, timeout=10)
    flt = subprocess.check_output([ffmpeg, "-hide_banner", "-filters"], text=True, timeout=10)
    for req in ("libx264", "prores_ks"):
        if req not in enc:
            raise RuntimeError(f"Locked ffmpeg missing required encoder: {req}")
    for req in ("loudnorm", "aresample"):
        if req not in flt:
            raise RuntimeError(f"Locked ffmpeg missing required filter: {req}")
    return {"ffmpeg": ffmpeg, "ffprobe": ffprobe}


def ensure_vram_ready(min_free_gib: float = 9.5, allow_gc: bool = True) -> Dict[str, Any]:
    """Single-tenant VRAM mutex: verify >= min_free_gib free before loading a GPU model."""
    if allow_gc:
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
                torch.cuda.synchronize()
        except Exception:
            pass
    stats = query_gpu_stats()
    if stats["vram_free_gib"] < min_free_gib:
        offenders = top_dgpu_processes(limit=3)
        raise RuntimeError(
            f"VRAM gate failed: free={stats['vram_free_gib']:.2f} GiB < required {min_free_gib:.2f} GiB. "
            f"Top dGPU processes: {offenders}"
        )
    return stats


def check_gpu_thermal(throttle_c: float = 84.0, resume_c: float = 74.0, max_wait_s: int = 300) -> Dict[str, Any]:
    """Pause execution automatically if GPU exceeds throttle_c until cooled to resume_c."""
    stats = query_gpu_stats()
    if stats["temp_c"] <= throttle_c:
        return stats
    t0 = time.time()
    print(f"[Gate][Thermal] GPU temp {stats['temp_c']:.1f}C > {throttle_c}C, cooling until <= {resume_c}C...")
    while stats["temp_c"] > resume_c and (time.time() - t0) < max_wait_s:
        time.sleep(5)
        stats = query_gpu_stats()
    print(f"[Gate][Thermal] Resumed at {stats['temp_c']:.1f}C (waited {time.time() - t0:.1f}s)")
    return stats


@contextlib.contextmanager
def prevent_sleep():
    """Call Windows SetThreadExecutionState to prevent laptop sleep during long renders/writes."""
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    ES_AWAYMODE_REQUIRED = 0x00000040
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED)
    except Exception:
        pass
    try:
        yield
    finally:
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        except Exception:
            pass


def get_scene_pinned_dirs(db_path: Optional[str | Path] = None) -> List[Path]:
    """Return uncommitted scene work_dir paths protected by Scene-Pin in SQLite scene_state_ledger."""
    import sqlite3

    cfg = load_engine_config()
    dbp = Path(db_path or cfg["paths"]["state_db"])
    if not dbp.is_file():
        return []
    pinned: List[Path] = []
    try:
        conn = sqlite3.connect(str(dbp), timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        rows = conn.execute(
            "SELECT work_dir FROM scene_state_ledger WHERE status != 'COMMITTED' AND scene_pin = 1"
        ).fetchall()
        conn.close()
        for (wd,) in rows:
            if wd:
                pinned.append(Path(wd).resolve())
    except Exception:
        pass
    return pinned


def _is_under_any(path: Path, roots: List[Path]) -> bool:
    rp = path.resolve()
    for root in roots:
        try:
            rp.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def enforce_lru_cache_limit(
    directory: Path | str,
    max_gb: float,
    protected: Optional[set[str]] = None,
    *,
    db_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Evict oldest files by mtime when directory exceeds max_gb, honoring Scene-Pin protection."""
    root = Path(directory)
    if not root.is_dir():
        return {"dir": str(root), "total_gb": 0.0, "evicted": 0, "pinned_skipped": 0}
    protected = protected or set()
    pinned_dirs = get_scene_pinned_dirs(db_path=db_path)
    files = []
    total_bytes = 0
    pinned_skipped = 0
    for p in root.rglob("*"):
        if p.is_file():
            try:
                st = p.stat()
                total_bytes += st.st_size
                rp_str = str(p.resolve())
                if rp_str in protected or _is_under_any(p, pinned_dirs):
                    pinned_skipped += 1
                    continue
                files.append((st.st_mtime, st.st_size, p))
            except OSError:
                pass
    limit_bytes = int(max_gb * (1024 ** 3))
    evicted = 0
    if total_bytes > limit_bytes:
        files.sort(key=lambda x: x[0])  # oldest first
        for _, sz, p in files:
            if total_bytes <= limit_bytes:
                break
            try:
                p.unlink(missing_ok=True)
                total_bytes -= sz
                evicted += 1
            except OSError:
                pass
    return {
        "dir": str(root),
        "total_gb": round(total_bytes / (1024 ** 3), 3),
        "evicted": evicted,
        "pinned_skipped": pinned_skipped,
    }


def _hash_small_file(path: Path, max_bytes: int = 32 * 1024 * 1024) -> Optional[str]:
    import hashlib

    try:
        st = path.stat()
        if st.st_size > max_bytes:
            return None
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _file_fingerprint(val: Any, *, include_bytes_hash: bool = False) -> Optional[Dict[str, Any]]:
    if not val or not isinstance(val, (str, Path)):
        return None
    p = Path(val)
    if not p.exists():
        return {"path": str(val), "exists": False}
    st = p.stat()
    info: Dict[str, Any] = {
        "path": str(p.resolve()),
        "exists": True,
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
    }
    if include_bytes_hash and p.is_file():
        info["sha256"] = _hash_small_file(p)
    return info


def compute_shot_content_hash(spec: ShotSpec, engine_cfg: Optional[Dict[str, Any]] = None) -> str:
    """Deterministic deep SHA-256 content hash of ShotSpec + all referenced weights, refs, 3D passes & mastering params."""
    import hashlib
    import json

    cfg = engine_cfg if engine_cfg is not None else load_engine_config()
    payload = spec.model_dump(mode="json")
    file_sigs: Dict[str, Any] = {}

    # 1. Single-file visual/audio inputs (include byte SHA256 for small image files like Look Still)
    for key in ("first_frame_path", "control_video_path", "audio_guide_path", "ripple_first_frame_path"):
        val = payload.get(key)
        if val:
            is_img = str(val).lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp"))
            file_sigs[key] = _file_fingerprint(val, include_bytes_hash=is_img)

    # 2. Multi-reference images (Licon MSR V2 refs: exact bytes + mtime + size)
    msr_sigs: List[Dict[str, Any]] = []
    for item in payload.get("msr_refs") or []:
        if isinstance(item, dict):
            ref_p = item.get("path") or item.get("image_path") or item.get("image")
            msr_sigs.append({
                "meta": item,
                "file": _file_fingerprint(ref_p, include_bytes_hash=True) if ref_p else None,
            })
        elif isinstance(item, str):
            msr_sigs.append({"file": _file_fingerprint(item, include_bytes_hash=True)})
    file_sigs["msr_refs"] = msr_sigs

    # 3. Blender 3D passes directory: recursively fingerprint every .mp4/.json/.png/.exr file inside
    bdir = payload.get("blender_passes_dir")
    if bdir:
        bp = Path(bdir)
        if bp.is_dir():
            pass_entries: List[Dict[str, Any]] = []
            for f in sorted(bp.rglob("*"), key=lambda x: str(x.relative_to(bp)).replace("\\", "/")):
                if f.is_file() and f.suffix.lower() in (".mp4", ".json", ".png", ".exr", ".npz"):
                    st = f.stat()
                    pass_entries.append({
                        "rel": str(f.relative_to(bp)).replace("\\", "/"),
                        "size": st.st_size,
                        "mtime_ns": st.st_mtime_ns,
                    })
            file_sigs["blender_passes_dir"] = {"dir": str(bp.resolve()), "files": pass_entries}
        else:
            file_sigs["blender_passes_dir"] = {"dir": str(bdir), "exists": False}

    # 4. Base checkpoint & LoRAs (path + file size + strength)
    ltx_cfg = cfg.get("models", {}).get("ltx25", {})
    slot_key = payload.get("base_slot", "auto")
    if slot_key == "auto":
        rmode = payload.get("route_mode", "native_pure")
        if payload.get("msr_refs") or rmode == "native_msr":
            slot_key = "fast_distilled"
        elif rmode in ("vfx_3d_firstframe", "vfx_3d_layered") or payload.get("control_video_path") or payload.get("blender_passes_dir"):
            slot_key = "ic_lora_3d"
        else:
            slot_key = "primary_acting"
    ckpt_path = payload.get("transformer_path") or ltx_cfg.get("slots", {}).get(slot_key, {}).get("checkpoint") or ltx_cfg.get("active_transformer")
    file_sigs["base_checkpoint"] = {
        "slot": slot_key,
        "path": str(ckpt_path) if ckpt_path else None,
        "size": os.path.getsize(ckpt_path) if (ckpt_path and os.path.isfile(ckpt_path)) else None,
    }

    lora_sigs: List[Dict[str, Any]] = []
    for lr in payload.get("loras") or []:
        lp = lr.get("path")
        lora_sigs.append({
            "filename": Path(lp).name if lp else None,
            "path": lp,
            "strength": lr.get("strength"),
            "stage": lr.get("stage"),
            "size": os.path.getsize(lp) if (lp and os.path.isfile(lp)) else None,
        })
    if payload.get("two_stage"):
        fa_p = cfg.get("models", {}).get("loras", {}).get("fullattn_r160_fp8")
        lora_sigs.append({
            "role": "stage2_fullattn",
            "filename": Path(fa_p).name if fa_p else None,
            "size": os.path.getsize(fa_p) if (fa_p and os.path.isfile(fa_p)) else None,
        })
    file_sigs["loras"] = lora_sigs

    # 5. Compositor & Mastering parameters snapshot
    mastering_cfg = {
        "enable_sdr_to_hdr": payload.get("enable_sdr_to_hdr"),
        "enable_rife": payload.get("enable_rife"),
        "rife_factor": payload.get("rife_factor"),
        "enable_flashvsr": payload.get("enable_flashvsr"),
        "flashvsr_scale": payload.get("flashvsr_scale"),
        "enable_deflicker": payload.get("enable_deflicker"),
        "enable_optics_master": payload.get("enable_optics_master"),
        "enable_matte_lift": payload.get("enable_matte_lift"),
        "archive_10bit": payload.get("archive_10bit"),
        "route_mode": payload.get("route_mode"),
        "ic_lora_release_ratio": payload.get("ic_lora_release_ratio"),
        "msr_canvas_mode": payload.get("msr_canvas_mode"),
        "msr_release_ratio": payload.get("msr_release_ratio"),
        "stage2_first_frame_strength": payload.get("stage2_first_frame_strength"),
        "crop_to_16_9_720p": payload.get("crop_to_16_9_720p"),
        "is_quiet_shot": payload.get("is_quiet_shot"),
        "video_vae": payload.get("video_vae"),
        "blender_cfg": cfg.get("blender", {}),
    }

    raw = json.dumps(
        {"spec": payload, "files": file_sigs, "mastering_cfg": mastering_cfg},
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def guard_seedvc_mmgp_kwargs(kwargs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Guard SeedVC under mmgp 4.4.0 against WanGP #2543 ZeroDivisionError (disable auto-preload / empty budget)."""
    safe = dict(kwargs or {})
    safe.setdefault("budgets", {})
    safe.setdefault("pinnedMemory", False)
    safe.setdefault("smartPinning", 0)
    safe.setdefault("asyncTransfers", False)
    safe["preload_model"] = False
    return safe


def run_subprocess_with_watchdog(
    cmd: List[str],
    *,
    env: Optional[Dict[str, str]] = None,
    cwd: Optional[str] = None,
    timeout_sec: int = 1800,
) -> subprocess.CompletedProcess:
    """Run a child worker with Windows Job Object kill-on-close & psutil tree cleanup on timeout."""
    run_env = os.environ.copy()
    run_env.update(apply_offline_env())
    if env:
        run_env.update(env)

    proc = subprocess.Popen(cmd, cwd=cwd, env=run_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    # Attach Windows Job Object with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    job_handle = None
    try:
        kernel32 = ctypes.windll.kernel32
        job_handle = kernel32.CreateJobObjectW(None, None)
        if job_handle:
            class IO_COUNTERS(ctypes.Structure):
                _fields_ = [("ReadOperationCount", ctypes.c_ulonglong), ("WriteOperationCount", ctypes.c_ulonglong),
                            ("OtherOperationCount", ctypes.c_ulonglong), ("ReadTransferCount", ctypes.c_ulonglong),
                            ("WriteTransferCount", ctypes.c_ulonglong), ("OtherTransferCount", ctypes.c_ulonglong)]
            class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                            ("LimitFlags", ctypes.c_ulong), ("MinimumWorkingSetSize", ctypes.c_size_t),
                            ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", ctypes.c_ulong),
                            ("Affinity", ctypes.c_size_t), ("PriorityClass", ctypes.c_ulong), ("SchedulingClass", ctypes.c_ulong)]
            class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION), ("IoInfo", IO_COUNTERS),
                            ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                            ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]
            info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            kernel32.SetInformationJobObject(job_handle, 9, ctypes.byref(info), ctypes.sizeof(info))
            kernel32.AssignProcessToJobObject(job_handle, int(proc._handle))
    except Exception:
        pass

    try:
        out, _ = proc.communicate(timeout=timeout_sec)
        return subprocess.CompletedProcess(cmd, proc.returncode, stdout=out, stderr="")
    except subprocess.TimeoutExpired:
        # Kill entire process tree via psutil
        try:
            parent = psutil.Process(proc.pid)
            for child in parent.children(recursive=True):
                child.kill()
            parent.kill()
        except Exception:
            proc.kill()
        raise TimeoutError(f"Worker timed out after {timeout_sec}s: {cmd}")
    finally:
        if job_handle:
            try:
                ctypes.windll.kernel32.CloseHandle(job_handle)
            except Exception:
                pass


def preprocess_first_frame(
    image_path: str | Path,
    target_width: int,
    target_height: int,
    *,
    two_stage: bool = True,
    out_path: Optional[str | Path] = None,
) -> Path:
    """Unified first-frame preprocessor: 3-channel RGB assertion + aspect-ratio center crop + exact 64/32 alignment."""
    from PIL import Image

    divisor = 64 if two_stage else 32
    if target_width % divisor != 0 or target_height % divisor != 0:
        raise ValueError(f"Target {target_width}x{target_height} not aligned to {divisor}.")

    img = Image.open(image_path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    assert img.mode == "RGB" and len(img.getbands()) == 3, f"Expected 3-channel RGB, got {img.mode}"

    src_w, src_h = img.size
    target_ar = target_width / float(target_height)
    src_ar = src_w / float(src_h)

    if src_ar > target_ar:
        new_w = int(round(src_h * target_ar))
        left = (src_w - new_w) // 2
        img = img.crop((left, 0, left + new_w, src_h))
    elif src_ar < target_ar:
        new_h = int(round(src_w / target_ar))
        top = (src_h - new_h) // 2
        img = img.crop((0, top, src_w, top + new_h))

    img = img.resize((target_width, target_height), Image.Resampling.LANCZOS)
    if out_path is None:
        out_dir = CINEMACORE_ROOT / "tmp" / "first_frames"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{Path(image_path).stem}_{target_width}x{target_height}_rgb.png"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return out_path


def preflight_all() -> Dict[str, Any]:
    """Run all Step-0 startup guardrails: offline env, Commit Limit, FFmpeg, LRU cache, GPU status."""
    apply_offline_env()
    cfg = load_engine_config()
    mem = check_commit_limit(cfg["hardware"]["commit_limit_min_gib"])
    tools = verify_ffmpeg_tools()
    gpu = query_gpu_stats()
    tmp_lru = enforce_lru_cache_limit(cfg["storage_limits"]["tmp_dir"], cfg["storage_limits"]["tmp_max_gb"])
    txt_lru = enforce_lru_cache_limit(cfg["storage_limits"]["text_cache_dir"], cfg["storage_limits"]["text_cache_max_gb"])
    return {
        "memory": mem,
        "gpu": gpu,
        "tools": tools,
        "lru": {"tmp": tmp_lru, "text_cache": txt_lru},
    }
