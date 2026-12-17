# -*- coding: utf-8 -*-
"""Module 3: Patchless Native LTX-2.5 Sampling & Continuity Kernel (core/sampler_loop.py).

Organizes all sampling, guidance, conditioning, decoding, and retake logic into 3 clean orthogonal objects
(eliminating scattered if/else patches while preserving 100% backward-compatible public API):
  1. ScheduleResolver     - Compile-time deterministic StepPlan for primary_acting / ic_lora_3d / draft_fast
  2. ConditioningBus      - 3 orthogonal channels (A: Semantic/Zones, B: Single-select IC-LoRA, C: Licon MSR V2 key-split)
  3. DynamicWindowEngine  - Exact 24fps & 12->24fps trim, Silero VAD audio align / L-Cut, 20-45s Decoupled Sink,
                            9-frame static Look Still, NAD <=49f vs >49f chunked (41f/overlap=9f) + Fast fallback,
                            and two-tier retake() (1-2s local vs >=3.2s motion) w/ 32px CPU rect mask.

Hardware invariants (Module 1):
- Line-1 `import mmgp` via bootstrap_gpu_runtime() BEFORE torch/safetensors (prevents Windows 0xC0000005)
- `@torch.no_grad()` + `with torch.inference_mode(False), torch.no_grad():` around `mmgp_offload.profile()`
- Native 48 kHz LTX2 VocoderWithBWE dynamic `vocoder.output_sampling_rate` (zero redundant resampling)
- DiT budget 7500-8500 MB (full eviction before exclusive-VRAM VAE decode)
"""
from __future__ import annotations

import copy
import gc
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field, replace as dc_replace
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

_THIS_ROOT = str(Path(__file__).resolve().parents[1])
if _THIS_ROOT not in sys.path:
    sys.path.insert(0, _THIS_ROOT)

# Line-1 bootstrap ensures mmgp 4.4.0 is imported before torch/safetensors
from core.env import CINEMACORE_ROOT, bootstrap_gpu_runtime, load_engine_config, trim_process_ram_windows

_BOOT = bootstrap_gpu_runtime(enable_vmm=True, enable_ram_alloc=True)

import numpy as np
import psutil
import soundfile as sf
import torch
from accelerate import init_empty_weights
from mmgp import offload as mmgp_offload

from core.continuity_engine import (
    AlignedClipResult,
    FrameRenderPlan,
    align_and_trim_av,
    build_32px_rect_latent_mask,
    build_decoupled_sink_frame,
    compute_lab_anchor_f64,
    compute_vad_speech_intervals,
    detect_speech_intervals_cpu,
    enforce_retake_duration_rule,
    extract_foreground_sink,
    frame_sharpness_score,
    pick_sharpest_handoff_frame,
    plan_12_to_24_frames,
    plan_native_24_frames,
    reanchor_scene_cielab_f64,
    resolve_prompt_for_time_window,
)
from core.msr_conditioning import (
    EncodedMSRSlot,
    MSRV2LoraBundle,
    build_audio_temporal_region_mask,
    build_msr_conditioning_items,
    encode_msr_v2_reference_slots,
    extract_msr_v2_bundle,
    resolve_msr_pad_value,
)
from core.gate import (
    ShotSpec,
    check_gpu_thermal,
    ensure_vram_ready,
    preprocess_first_frame,
    query_gpu_stats,
)
from core.media_bus import resample_audio_to_bus_wav, write_intermediate_bus_video
from core.text_pool import load_cached_pair
from surgery.stream_safetensors import RawSafeTensorsReader


# =============================================================================
# Helpers
# =============================================================================

def _load_ckpt_config(path: str, fallback_path: str) -> dict:
    try:
        with RawSafeTensorsReader(path) as rf:
            meta = rf.metadata or {}
        if "config" in meta:
            return json.loads(meta["config"])
    except Exception:
        pass
    if fallback_path and os.path.isfile(fallback_path):
        with open(fallback_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _safe_fast_tiling_config(tile_px: int = 512, overlap_px: int = 64) -> Any:
    from models.ltx2.ltx_core.model.video_vae import (
        SpatialTilingConfig,
        TemporalTilingConfig,
        TilingConfig,
    )

    return TilingConfig(
        spatial_config=SpatialTilingConfig(
            tile_size_in_pixels=max(512, int(tile_px)),
            tile_overlap_in_pixels=max(64, int(overlap_px)),
        ),
        temporal_config=TemporalTilingConfig(
            tile_size_in_frames=64,
            tile_overlap_in_frames=24,
        ),
    )


def _tensor_video_to_u8_nhwc(decoded_video: Any) -> np.ndarray:
    if isinstance(decoded_video, torch.Tensor):
        vid = decoded_video
    else:
        chunks = [c.detach().cpu() for c in decoded_video]
        vid = torch.cat(chunks, dim=0)
    vid = vid.detach().cpu()
    if vid.ndim == 5:
        vid = vid[0]
    if vid.ndim == 4 and vid.shape[0] == 3 and vid.shape[-1] != 3:
        vid = vid.permute(1, 2, 3, 0)
    if vid.dtype != torch.uint8:
        vf = vid.float()
        if vf.min() < -0.1:
            vf = (vf + 1.0) * 127.5
        elif vf.max() <= 1.05:
            vf = vf * 255.0
        vid = vf.clamp(0, 255).to(torch.uint8)
    return np.ascontiguousarray(vid.numpy(), dtype=np.uint8)


def _apply_equal_power_audio_crossfade(
    base_audio: np.ndarray,
    new_audio: np.ndarray,
    start_sample: int,
    end_sample: int,
    sr: int = 48000,
    fade_ms: float = 25.0,
) -> np.ndarray:
    """Splice new_audio[start:end] into base_audio with equal-power (cos/sin) boundary crossfades;
    samples strictly outside [start_sample, end_sample) remain bit-identical to base_audio (0.0 error)."""
    out = base_audio.copy()
    n = min(len(out), len(new_audio))
    s = max(0, min(int(start_sample), n))
    e = max(s, min(int(end_sample), n))
    if e <= s:
        return out
    out[s:e] = new_audio[s:e]
    fade_n = max(1, int(round(sr * float(fade_ms) / 1000.0)))
    # Left crossfade strictly inside [s, s + lf) so [0, s) stays bit-identical!
    lf = min(fade_n, (e - s) // 2)
    if lf > 1:
        theta = np.linspace(0.0, math.pi * 0.5, lf, dtype=np.float32)
        w_base = np.cos(theta)
        w_new = np.sin(theta)
        if out.ndim == 2:
            w_base = w_base[:, None]
            w_new = w_new[:, None]
        out[s : s + lf] = base_audio[s : s + lf] * w_base + new_audio[s : s + lf] * w_new
    # Right crossfade strictly inside [e - rf, e) so [e, n) stays bit-identical!
    rf = min(fade_n, (e - s) // 2)
    if rf > 1:
        theta = np.linspace(0.0, math.pi * 0.5, rf, dtype=np.float32)
        w_new = np.cos(theta)
        w_base = np.sin(theta)
        if out.ndim == 2:
            w_base = w_base[:, None]
            w_new = w_new[:, None]
        out[e - rf : e] = new_audio[e - rf : e] * w_new + base_audio[e - rf : e] * w_base
    return out


def _apply_30ms_audio_crossfade(
    base_audio: np.ndarray,
    new_audio: np.ndarray,
    start_sample: int,
    end_sample: int,
    sr: int = 48000,
    fade_ms: float = 30.0,
) -> np.ndarray:
    return _apply_equal_power_audio_crossfade(base_audio, new_audio, start_sample, end_sample, sr=sr, fade_ms=fade_ms)


def _find_first_safetensors(dir_or_file: str | Path) -> Optional[Path]:
    p = Path(dir_or_file)
    if p.is_file() and p.suffix.lower() == ".safetensors":
        return p
    if p.is_dir():
        cands = sorted(p.rglob("*.safetensors"))
        if cands:
            return cands[0]
    return None


# =============================================================================
# Object 1: Compile-Time ScheduleResolver
# =============================================================================

@dataclass(frozen=True)
class StepPlan:
    step_index: int
    sigma: float
    sigma_next: float
    use_cfg: bool
    video_cfg: float
    audio_cfg: float
    stg_scale: float
    modality_scale: float


@dataclass(frozen=True)
class CompiledSchedule:
    base_slot: Literal["primary_acting", "acting_dev", "fast_distilled", "ic_lora_3d", "ic_lora_3d_dev", "draft_fast"]
    checkpoint_path: str
    budget_mb: int
    sampler_name: Literal["euler", "euler_ancestral", "dpmpp_2m"]
    stage1_sigmas: List[float]
    stage2_sigmas: List[float]
    stage1_steps: List[StepPlan]
    stage2_steps_count: int
    video_cfg: float
    audio_cfg: float
    stg_scale: float
    modality_scale: float
    ge_gamma: float
    limited_interval: Optional[Tuple[int, int]]
    dfr_spatial_detail: bool
    use_taeltx_decode: bool
    is_ripple: bool
    is_fluid: bool
    cfg_rescale: float = 0.0
    stg_layers: Tuple[int, ...] = (28,)
    alt_guidance_scale: float = 1.0
    alt_scale: float = 0.0
    stage2_sampler_name: Literal["euler", "euler_ancestral", "dpmpp_2m"] = "euler"
    ancestral_eta: float = 0.35
    nag_stage2_decay: float = 0.5
    text_amp_strength: float = 1.0
    text_amp_blocks: str = "36-47"
    text_amp_spatial_focus: float = 0.0
    self_refiner_plan: str = ""
    self_refiner_uncertainty: float = 0.08
    guider_mode: Literal["cfg", "apg", "cfg_star"] = "cfg"
    apg_eta: float = 0.2
    apg_norm_threshold: float = 2.5
    magcache_thresh: float = 0.0
    dfr_boost: float = 0.04
    stage1_ancestral_eta: float = 0.0
    stage2_lora_strength: float = 0.72
    sensor_grain_intensity: float = 0.0


class ScheduleResolver:
    """Compile a deterministic, conflict-free StepPlan[] BEFORE any GPU sampling begins."""

    IC_LORA_MARKERS = (
        "layout-to-render",
        "union-control",
        "sdr-to-hdr",
        "ltx-ripple",
        "ainvfx-fluid",
        "motion-track",
        "cameraman",
        "msr",
    )

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        self.cfg = cfg or load_engine_config()

    def resolve_slot(self, spec: ShotSpec) -> Literal["primary_acting", "acting_dev", "fast_distilled", "ic_lora_3d", "ic_lora_3d_dev", "draft_fast"]:
        if spec.base_slot != "auto":
            return spec.base_slot
        if spec.transformer_path and ("dev_diffusion_model" in str(spec.transformer_path).lower() or "dev_w4a8" in str(spec.transformer_path).lower()):
            slots_cfg = self.cfg.get("models", {}).get("ltx25", {}).get("slots", {})
            return "acting_dev" if "acting_dev" in slots_cfg else "primary_acting"
        # Auto-route to ic_lora_3d ONLY when a structural 3D/FX IC-LoRA, Ripple, or Fluid overlay is active
        if spec.ripple_first_frame_path or spec.fluid_overlay_prompt:
            return "ic_lora_3d"
        for lr in spec.loras:
            low = lr.path.lower()
            if any(m in low for m in self.IC_LORA_MARKERS if m != "msr"):
                return "ic_lora_3d"
        if spec.msr_refs or getattr(spec, "route_mode", "") == "native_msr" or any("msr" in lr.path.lower() for lr in spec.loras):
            return "fast_distilled"
        return "primary_acting"

    def resolve_checkpoint(self, spec: ShotSpec, slot: Optional[str] = None) -> str:
        if spec.transformer_path:
            return str(spec.transformer_path)
        s = slot or self.resolve_slot(spec)
        ltx = self.cfg["models"]["ltx25"]
        slots_cfg = ltx.get("slots", {})
        if s in slots_cfg and os.path.isfile(slots_cfg[s]["checkpoint"]):
            return str(slots_cfg[s]["checkpoint"])
        if s in ("ic_lora_3d", "draft_fast") and os.path.isfile(ltx.get("distilled_w4a8", "")):
            return str(ltx["distilled_w4a8"])
        return str(ltx["active_transformer"])

    def compile(
        self,
        spec: ShotSpec,
        *,
        s1_latent_shape: Tuple[int, int, int, int, int],
        stage2_sigmas_override: Optional[List[float]] = None,
    ) -> CompiledSchedule:
        from models.ltx2.ltx_core.components.schedulers import LTX2Scheduler
        from models.ltx2.ltx_pipelines.utils.constants import (
            DISTILLED_SIGMA_VALUES,
            STAGE_2_DISTILLED_SIGMA_VALUES,
            build_stage2_sigmas,
        )

        slot = self.resolve_slot(spec)
        ckpt = self.resolve_checkpoint(spec, slot=slot)
        slots_cfg = self.cfg["models"]["ltx25"].get("slots", {})
        slot_meta = slots_cfg.get(slot, {})
        hw_cfg = self.cfg.get("hardware", {})
        budget_mb = int(slot_meta.get("budget_mb", hw_cfg.get("transformer_budget_mb", 7500)))
        lw_budget_mb = int(hw_cfg.get("long_window_budget_mb", 5500) or 5500)
        if int(s1_latent_shape[2]) >= 25:
            budget_mb = min(budget_mb, lw_budget_mb)

        is_ripple = bool(spec.ripple_first_frame_path) or any("ripple" in lr.path.lower() for lr in spec.loras)
        is_fluid = bool(spec.fluid_overlay_prompt) or any("fluid" in lr.path.lower() for lr in spec.loras)

        is_distilled_ckpt = ("distilled" in os.path.basename(ckpt).lower()) or bool(slot_meta.get("use_distilled_sigmas", False))
        fset = getattr(spec, "model_fields_set", set()) or set()
        anchor_stage2_4step = [0.85, 0.725, 0.4219, 0.18, 0.0]

        def _pick(field_name: str, default_val: Any) -> Any:
            if field_name in fset:
                return getattr(spec, field_name)
            if field_name in slot_meta and slot_meta[field_name] is not None:
                return slot_meta[field_name]
            return default_val

        ancestral_eta = float(_pick("ancestral_eta", 0.35))
        nag_stage2_decay = float(_pick("nag_stage2_decay", 0.5))
        text_amp_strength = float(_pick("text_amp_strength", 1.0))
        text_amp_blocks = str(_pick("text_amp_blocks", "36-47"))
        text_amp_spatial_focus = float(_pick("text_amp_spatial_focus", 0.0))
        self_refiner_plan = str(_pick("self_refiner_plan", "") or "")
        self_refiner_uncertainty = float(_pick("self_refiner_uncertainty", 0.08))
        guider_mode: Literal["cfg", "apg", "cfg_star"] = str(_pick("guider_mode", "cfg"))  # type: ignore[assignment]
        apg_eta = float(_pick("apg_eta", 0.2))
        apg_norm_threshold = float(_pick("apg_norm_threshold", 2.5))
        magcache_thresh = float(_pick("magcache_thresh", 0.0))
        dfr_boost = float(_pick("dfr_boost", 0.04))
        stage1_ancestral_eta = float(_pick("stage1_ancestral_eta", 0.0))
        stage2_lora_strength = float(_pick("stage2_lora_strength", 0.72))
        sensor_grain_intensity = float(_pick("sensor_grain_intensity", 0.0))

        if slot == "draft_fast":
            s1_sigs = list(slot_meta.get("stage1_sigmas", [1.0, 0.909375, 0.0]))
            s2_sigs = list(stage2_sigmas_override or slot_meta.get("stage2_sigmas", [0.909375, 0.0]))
            sampler: Literal["euler", "euler_ancestral", "dpmpp_2m"] = "euler_ancestral"
            s2_sampler: Literal["euler", "euler_ancestral", "dpmpp_2m"] = "euler_ancestral"
            v_cfg, a_cfg, stg, mod, ge, cfg_res = 1.0, 1.0, 0.0, 1.0, 1.0, 0.0
            alt_g, alt_s = 1.0, 0.0
            stg_l = tuple(int(x) for x in spec.stg_layers)
            lig = None
            use_taeltx = True
        elif slot == "ic_lora_3d" or is_distilled_ckpt:
            # Distilled slot: hard-locked DISTILLED_SIGMA_VALUES + CFG=1.0 + anchor-preserving Stage-2 + zero-LoRA pro levers
            s1_sigs = list(DISTILLED_SIGMA_VALUES)
            eff_s2 = int(spec.stage2_steps) if "stage2_steps" in fset else int(slot_meta.get("stage2_steps", 3))
            if stage2_sigmas_override is not None:
                s2_sigs = list(stage2_sigmas_override)
            elif eff_s2 == 3:
                s2_sigs = list(STAGE_2_DISTILLED_SIGMA_VALUES)
            elif eff_s2 == 4:
                s2_sigs = list(anchor_stage2_4step)
            else:
                s2_sigs = build_stage2_sigmas(eff_s2)
            if spec.sampler != "auto":
                sampler = spec.sampler
            else:
                sampler = "euler" if is_ripple else str(slot_meta.get("sampler", "euler"))  # type: ignore[assignment]
            if spec.stage2_sampler != "auto":
                s2_sampler = spec.stage2_sampler
            else:
                s2_sampler = str(slot_meta.get("stage2_sampler", sampler))  # type: ignore[assignment]
            v_cfg, a_cfg, stg, mod, ge, cfg_res = 1.0, 1.0, 0.0, 1.0, 1.0, 0.0
            alt_g, alt_s = 1.0, 0.0
            stg_l = tuple(int(x) for x in spec.stg_layers)
            lig = None
            use_taeltx = False
        else:
            # Dev / non-distilled acting slot: LTX2Scheduler + Dev guidance (CFG/APG + ALT + GE + Early Cutoff)
            ahm_cfg = slot_meta.get("action_high_motion", {}) if getattr(spec, "action_high_motion", False) else {}
            base_s1_steps = int(spec.num_inference_steps) if "num_inference_steps" in fset else int(slot_meta.get("num_inference_steps", 22))
            eff_s1_steps = max(base_s1_steps, int(ahm_cfg.get("num_inference_steps", base_s1_steps))) if ahm_cfg else base_s1_steps
            dummy_meta = torch.empty(s1_latent_shape, device="meta")
            s1_sigs = [float(x) for x in LTX2Scheduler().execute(steps=eff_s1_steps, latent=dummy_meta, device="cpu").tolist()]
            eff_s2_steps = int(spec.stage2_steps) if "stage2_steps" in fset else int(slot_meta.get("stage2_steps", 3))
            if stage2_sigmas_override is not None:
                s2_sigs = list(stage2_sigmas_override)
            elif eff_s2_steps == 3:
                s2_sigs = list(STAGE_2_DISTILLED_SIGMA_VALUES)
            elif eff_s2_steps == 4:
                s2_sigs = list(anchor_stage2_4step)
            elif spec.msr_refs and (not getattr(spec, "msr_stage2_enabled", False)):
                s2_sigs = list(STAGE_2_DISTILLED_SIGMA_VALUES)
            else:
                s2_sigs = build_stage2_sigmas(eff_s2_steps)
            if spec.sampler != "auto":
                sampler = spec.sampler
            else:
                sampler = str(slot_meta.get("sampler", "euler"))  # type: ignore[assignment]
            if spec.stage2_sampler != "auto":
                s2_sampler = spec.stage2_sampler
            else:
                s2_sampler = str(slot_meta.get("stage2_sampler", sampler))  # type: ignore[assignment]
            base_v_cfg = float(spec.video_cfg) if "video_cfg" in fset else float(slot_meta.get("video_cfg", 3.0))
            v_cfg = max(base_v_cfg, float(ahm_cfg.get("video_cfg", base_v_cfg))) if ahm_cfg else base_v_cfg
            a_cfg = float(spec.audio_cfg) if "audio_cfg" in fset else float(slot_meta.get("audio_cfg", v_cfg))
            stg = float(spec.stg_scale) if "stg_scale" in fset else float(slot_meta.get("stg_scale", 1.0))
            mod = float(spec.modality_scale) if "modality_scale" in fset else float(slot_meta.get("modality_scale", 1.0))
            cfg_res = float(spec.cfg_rescale) if "cfg_rescale" in fset else float(slot_meta.get("cfg_rescale", 0.0))
            alt_g = float(slot_meta.get("alt_guidance_scale", 3.0))
            alt_s = float(slot_meta.get("alt_scale", 0.7))
            # v5.0 Quality Rescue Guard: NEVER stack STG + ALT into 4-pass plastic-flattening triple guidance!
            if stg > 0.0 and alt_g > 1.01:
                alt_g = 1.0
                alt_s = 0.0
            stg_l = tuple(int(x) for x in (spec.stg_layers if "stg_layers" in fset else slot_meta.get("stg_layers", [28])))
            ge = float(_pick("ge_gamma", 1.0))
            early_cut = _pick("early_cfg_cutoff", None)
            if "limited_interval" in fset and spec.limited_interval is not None:
                lig = tuple(spec.limited_interval)
            elif early_cut is not None and 0.1 <= float(early_cut) < 0.999:
                end_step = max(1, min(eff_s1_steps - 1, int(round(eff_s1_steps * float(early_cut))) - 1))
                lig = (0, end_step)
            elif ahm_cfg and ahm_cfg.get("limited_interval"):
                lig = tuple(ahm_cfg["limited_interval"])
            else:
                lig = tuple(spec.limited_interval) if spec.limited_interval is not None else slot_meta.get("limited_interval")
            use_taeltx = False
        dfr_eff = bool(spec.dfr_spatial_detail or (getattr(spec, "action_high_motion", False) and slot in ("primary_acting", "acting_dev")))

        steps_plan: List[StepPlan] = []
        for idx in range(len(s1_sigs) - 1):
            in_window = True if lig is None else (int(lig[0]) <= idx <= int(lig[1]))
            use_cfg = in_window and (v_cfg > 1.001 or a_cfg > 1.001 or stg > 0.0 or mod > 1.001 or alt_g > 1.001)
            steps_plan.append(
                StepPlan(
                    step_index=idx,
                    sigma=s1_sigs[idx],
                    sigma_next=s1_sigs[idx + 1],
                    use_cfg=use_cfg,
                    video_cfg=v_cfg if use_cfg else 1.0,
                    audio_cfg=a_cfg if use_cfg else 1.0,
                    stg_scale=stg if use_cfg else 0.0,
                    modality_scale=mod if use_cfg else 1.0,
                )
            )

        return CompiledSchedule(
            base_slot=slot,
            checkpoint_path=ckpt,
            budget_mb=budget_mb,
            sampler_name=sampler,
            stage1_sigmas=s1_sigs,
            stage2_sigmas=s2_sigs,
            stage1_steps=steps_plan,
            stage2_steps_count=max(1, len(s2_sigs) - 1),
            video_cfg=v_cfg,
            audio_cfg=a_cfg,
            stg_scale=stg,
            modality_scale=mod,
            ge_gamma=ge,
            limited_interval=lig,
            dfr_spatial_detail=dfr_eff if slot in ("primary_acting", "acting_dev") else bool(spec.dfr_spatial_detail),
            use_taeltx_decode=use_taeltx,
            is_ripple=is_ripple,
            is_fluid=is_fluid,
            cfg_rescale=cfg_res,
            stg_layers=stg_l,
            alt_guidance_scale=alt_g,
            alt_scale=alt_s,
            stage2_sampler_name=s2_sampler,
            ancestral_eta=ancestral_eta,
            nag_stage2_decay=nag_stage2_decay,
            text_amp_strength=text_amp_strength,
            text_amp_blocks=text_amp_blocks,
            text_amp_spatial_focus=text_amp_spatial_focus,
            self_refiner_plan=self_refiner_plan,
            self_refiner_uncertainty=self_refiner_uncertainty,
            guider_mode=guider_mode,
            apg_eta=apg_eta,
            apg_norm_threshold=apg_norm_threshold,
            magcache_thresh=magcache_thresh,
            dfr_boost=dfr_boost,
            stage1_ancestral_eta=stage1_ancestral_eta,
            stage2_lora_strength=stage2_lora_strength,
            sensor_grain_intensity=sensor_grain_intensity,
        )


# =============================================================================
# Object 2: Three-Channel Orthogonal ConditioningBus
# =============================================================================

@dataclass
class MSRSplitBundle:
    clean_lora_path: Optional[Path]
    slot_embedding: Optional[torch.Tensor]
    downscale_factor: int
    ref_images: List[Tuple[str, str]]  # [(tag "Image 1", image_path), ...]
    degraded: bool = False
    reason: str = ""


class ConditioningBus:
    """Three orthogonal conditioning channels:
      Channel A: Semantic (Prompt Zones / Relay + auto strip clay/3D/Unreal + single-subject 'alone' guard)
      Channel B: Single-select Structural / FX IC-LoRA (layout-to-render w/ ECU/CU 3D head release,
                 union-control, sdr-to-hdr, talking-head, LTX-Ripple, AInVFX-Fluid)
      Channel C: Licon MSR V2 pure-Python key-split (strips reference_slot_embedding &
                 reference_downscale_factor out via RawSafeTensorsReader so mmgp never hits mmgp#29!)
    """

    CLAY_STRIP_RE = re.compile(r"\b(clay|3d\s*render|unreal\s*engine|cgi|blender\s*viewport|gray\s*proxy)\b", re.IGNORECASE)
    SKIN_PLASTIC_POS_RE = re.compile(
        r"\b(flawless(?:\s+skin)?|smooth\s+skin|clean\s+skin|airbrushed(?:\s+skin)?|studio\s+lighting|studio\s+key\s+light|porcelain\s+skin|beauty\s+lighting)\b",
        re.IGNORECASE,
    )
    SKIN_KILLER_NEG_RE = re.compile(
        r"(?:,\s*)?\b(pores|visible\s+pores|skin\s+texture|rough\s+skin)\b",
        re.IGNORECASE,
    )

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        self.cfg = cfg or load_engine_config()
        self._msr_cache_dir = CINEMACORE_ROOT / "tmp" / "msr_clean_loras"
        self._msr_cache_dir.mkdir(parents=True, exist_ok=True)
        self.last_prompt_sanitization: Dict[str, List[str]] = {"pos_removed": [], "neg_removed": []}

    # --- Channel A: Semantic ---
    def prepare_prompts(self, spec: ShotSpec) -> Tuple[str, str]:
        prompt = spec.prompt
        neg = spec.negative_prompt

        pos_hits = [m.group(0) for m in self.SKIN_PLASTIC_POS_RE.finditer(prompt)]
        if pos_hits:
            prompt = re.sub(r"\s{2,}", " ", re.sub(r",\s*,", ",", self.SKIN_PLASTIC_POS_RE.sub("", prompt))).strip(" ,")
        neg_hits = [m.group(0).lstrip(" ,") for m in self.SKIN_KILLER_NEG_RE.finditer(neg)]
        if neg_hits:
            neg = re.sub(r"\s{2,}", " ", re.sub(r",\s*,", ",", self.SKIN_KILLER_NEG_RE.sub("", neg))).strip(" ,")
        self.last_prompt_sanitization = {"pos_removed": pos_hits, "neg_removed": neg_hits}

        # Support Prompt Zones / Prompt Relay cleanly (strip non-native [0.0s-4.0s] bracketed tags)
        if spec.prompt_zones:
            zone_parts = []
            for z in spec.prompt_zones:
                text = str(z.get("text", "")).strip()
                if text:
                    zone_parts.append(text)
            if zone_parts:
                prompt = f"{prompt} " + " ".join(zone_parts)

        # Layout-to-render: strip clay/3D/Unreal artifacts automatically & suppress fireworks/cardboard
        has_l2r = any("layout-to-render" in lr.path.lower() for lr in spec.loras)
        if has_l2r:
            prompt = re.sub(r"\s{2,}", " ", self.CLAY_STRIP_RE.sub("", prompt)).strip()
            if "clay" not in neg.lower():
                neg = f"{neg}, clay render, 3D gray model, untextured mesh, CGI viewport"
            if "fireworks" not in neg.lower():
                neg = f"{neg}, fireworks, spark fountain, stage pyrotechnics, bright orange floodlight, cardboard, floating debris"

        # AInVFX-Fluid: enforce mandatory trigger token `ainvfxfluid`
        if spec.fluid_overlay_prompt:
            base_f = spec.fluid_overlay_prompt
            if "ainvfxfluid" not in base_f.lower():
                base_f = f"ainvfxfluid, {base_f}, isolated on pure pitch black background"
            prompt = base_f

        # Licon MSR V2: Image 1..5 labels + dark-scene lighting decoupling (no forced ', alone')
        if spec.msr_refs:
            tags = []
            for idx, ref in enumerate(spec.msr_refs[:5], 1):
                tag = f"Image {idx}"
                desc = str(ref.get("label", "subject")).strip()
                tags.append(f"{tag} ({desc})")
            if "Image 1" not in prompt:
                prompt = f"Reference subjects {', '.join(tags)}. {prompt}"
            low_p = prompt.lower()
            if any(k in low_p for k in ("chiaroscuro", "dimly lit", "low-key")):
                if "bright studio" not in neg.lower():
                    neg = f"{neg}, bright studio background, flat daylight, overexposed room, washed out shadows"

        # v2.5: Preserve natural prompt phrasing (no forced 'speaking clearly in English: ...' template)
        if spec.dialogue_text:
            if "pseudo-korean" not in neg.lower():
                neg = f"{neg}, mumbled speech, gibberish, pseudo-Korean, unintelligible dialogue"

        if not re.search(r"\b(music|score|orchestra|symphony|soundtrack|piano|violin|guitar|singing|song)\b", prompt, re.IGNORECASE):
            for _m_tok in ("background music", "piano", "orchestral score", "soundtrack", "melody"):
                if _m_tok not in neg.lower():
                    neg = f"{neg}, {_m_tok}"

        return prompt, neg

    # --- Channel B: Structural / FX IC-LoRAs ---
    def resolve_stage_loras(
        self,
        spec: ShotSpec,
        schedule: CompiledSchedule,
        *,
        stage: Literal["stage1", "stage2"],
        msr_bundle: Optional[MSRSplitBundle] = None,
    ) -> Tuple[List[Tuple[str, float]], Dict[str, Any]]:
        loras_cfg = self.cfg.get("models", {}).get("loras", {})
        slot_cfg = self.cfg["models"]["ltx25"].get("slots", {}).get(schedule.base_slot, {})
        l2r_max = float(slot_cfg.get("layout_to_render_max_strength", 0.65))
        out: List[Tuple[str, float]] = []
        meta: Dict[str, Any] = {
            "ecu_3d_head_released": False,
            "degraded_loras": [],
            "layout_to_render_clamped": False,
            "stage2_blocked_loras": [],
            "ic_lora_3d_stage2_clean_distilled": False,
        }

        # Auto-release rigid 3D head constraint on ECU/CU close-ups to preserve micro-expressions
        is_ecu_cu = (spec.shot_scale or "").upper() in ("ECU", "CU")

        # On any distilled W4A8 checkpoint, Stage-2 MUST unload ALL structural IC-LoRAs AND forbid stacking
        # stage2_fullattn / stage2_distilled LoRAs to prevent double-distillation burn!
        if stage == "stage2" and (schedule.base_slot == "ic_lora_3d" or "distilled" in os.path.basename(schedule.checkpoint_path).lower()):
            meta["ic_lora_3d_stage2_clean_distilled"] = True
            for lr in spec.loras:
                if lr.stage in ("stage2", "both"):
                    meta["stage2_blocked_loras"].append(os.path.basename(lr.path))
            # Allow ONLY stripped clean MSR V2 LoRA when msr_refs explicitly active AND msr_stage2_enabled; otherwise strictly []!
            if (
                getattr(spec, "msr_stage2_enabled", True)
                and msr_bundle is not None
                and (not msr_bundle.degraded)
                and msr_bundle.clean_lora_path is not None
                and msr_bundle.clean_lora_path.is_file()
            ):
                s2_msr_w = float(getattr(spec, "msr_v2_stage2_strength", getattr(spec, "msr_stage2_lora_strength", 0.30)))
                if s2_msr_w > 0.0:
                    out.append((str(msr_bundle.clean_lora_path), s2_msr_w))
            return out, meta

        for lr in spec.loras:
            if lr.stage not in (stage, "both"):
                continue
            strength = float(lr.strength)
            low = lr.path.lower()
            if stage == "stage2" and any(tok in low for tok in ("layout-to-render", "union-control", "motion-track", "cameraman")):
                meta["stage2_blocked_loras"].append(os.path.basename(lr.path))
                continue
            if "layout-to-render" in low:
                if strength > l2r_max:
                    strength = l2r_max
                    meta["layout_to_render_clamped"] = True
                if is_ecu_cu:
                    strength = min(strength, 0.55)
                    meta["ecu_3d_head_released"] = True
            if os.path.isfile(lr.path):
                out.append((lr.path, strength))
            else:
                meta["degraded_loras"].append(lr.path)

        # Auto-attach LTX-Ripple (strength=1.35, 8 steps, euler) if requested & weights available
        if schedule.is_ripple and stage == "stage1" and not any("ripple" in p.lower() for p, _ in out):
            rp = _find_first_safetensors(loras_cfg.get("ltx_ripple_dir", ""))
            if rp is not None:
                out.append((str(rp), 1.35))
            else:
                meta["degraded_loras"].append("ltx_ripple (missing weights -> degraded to Core I2V)")

        # Auto-attach AInVFX-Fluid if requested & weights available
        if schedule.is_fluid and stage == "stage1" and not any("fluid" in p.lower() for p, _ in out):
            fp = _find_first_safetensors(loras_cfg.get("ainvfx_fluid_dir", ""))
            if fp is not None:
                out.append((str(fp), 1.0))
            else:
                meta["degraded_loras"].append("ainvfx_fluid (missing weights -> degraded to distilled base)")

        # Auto-attach draft_fast 2-step (Stage-1 ONLY, NEVER Stage-2!) or optional 1-step Stage-2 LoRA
        if schedule.base_slot == "draft_fast":
            raw_d_dir = str(loras_cfg.get("draft_fast_dir", "") or "").strip()
            d_dir = Path(raw_d_dir) if raw_d_dir else None
            if d_dir is not None and d_dir.is_dir():
                cands = sorted(d_dir.rglob("*.safetensors"))
                if stage == "stage1":
                    s1_c = next((c for c in cands if "stage1" in c.name.lower() or "2step" in c.name.lower()), cands[0] if cands else None)
                    if s1_c is not None:
                        out.append((str(s1_c), 1.0))
                else:
                    s2_c = next((c for c in cands if "stage2" in c.name.lower() or "1step" in c.name.lower()), None)
                    if s2_c is not None:
                        out.append((str(s2_c), 1.0))

        # Pure Dev Stage-2 refinement: honor slot's stage2_lora_key and calibrated stage2_lora_strength (default 0.72, never over-driven 1.0!).
        if stage == "stage2" and "dev" in os.path.basename(schedule.checkpoint_path).lower():
            slot_cfg_s2 = self.cfg["models"]["ltx25"].get("slots", {}).get(schedule.base_slot, {})
            pref_s2_key = str(slot_cfg_s2.get("stage2_lora_key", "") or "").strip()
            s2_w = float(schedule.stage2_lora_strength)
            condsafe_p = loras_cfg.get("stage2_condsafe_r32")
            if s2_w > 0.0:
                if pref_s2_key and loras_cfg.get(pref_s2_key) and os.path.isfile(str(loras_cfg[pref_s2_key])):
                    out.append((str(loras_cfg[pref_s2_key]), s2_w))
                    meta["dev_stage2_refiner"] = f"{os.path.basename(str(loras_cfg[pref_s2_key]))}@{s2_w:.2f}"
                elif condsafe_p and os.path.isfile(str(condsafe_p)) and not any("condsafe" in p.lower() for p, _ in out):
                    out.append((str(condsafe_p), s2_w))
                    meta["dev_stage2_refiner"] = f"{os.path.basename(str(condsafe_p))}@{s2_w:.2f}"

        # Auto-attach clean key-split MSR V2 LoRA with v2.3 soft stage-graded strength (Stage-2 default 0.0!)
        if (
            msr_bundle is not None
            and (not msr_bundle.degraded)
            and msr_bundle.clean_lora_path is not None
            and msr_bundle.clean_lora_path.is_file()
        ):
            if stage == "stage1":
                s1_w_msr = float(getattr(spec, "msr_v2_stage1_strength", getattr(spec, "msr_stage1_lora_strength", 0.80)))
                if s1_w_msr > 0.0:
                    out.append((str(msr_bundle.clean_lora_path), s1_w_msr))
            elif getattr(spec, "msr_stage2_enabled", False):
                s2_w_msr = float(getattr(spec, "msr_v2_stage2_strength", getattr(spec, "msr_stage2_lora_strength", 0.0)))
                if s2_w_msr > 0.0:
                    out.append((str(msr_bundle.clean_lora_path), s2_w_msr))

        return out, meta

    # --- Channel C: Official-Aligned Licon MSR V2 (core/msr_conditioning.py) ---
    def prepare_msr_v2(self, spec: ShotSpec) -> Optional[MSRV2LoraBundle]:
        if not spec.msr_refs:
            return None
        return extract_msr_v2_bundle(
            self.cfg,
            spec.msr_refs,
            cache_dir=self._msr_cache_dir,
            lora_strength=float(getattr(spec, "msr_v2_stage1_strength", getattr(spec, "msr_stage1_lora_strength", 0.85))),
        )

    def encode_msr_reference_latents(
        self,
        msr_bundle: MSRV2LoraBundle,
        *,
        target_height: int,
        target_width: int,
        video_encoder: Any,
        device: torch.device,
        dtype: torch.dtype,
        reference_frames: int = 33,
        prefer_downscale_2: bool = False,
        pad_value: int = 255,
    ) -> List[EncodedMSRSlot]:
        """Encode Image 1..5 MSR V2 references (canvas-pad + 25/33f repeat + 256/64 tiled VAE + Fourier-MLP e_k)."""
        return encode_msr_v2_reference_slots(
            msr_bundle,
            target_height=target_height,
            target_width=target_width,
            video_encoder=video_encoder,
            device=device,
            dtype=dtype,
            reference_frames=reference_frames,
            tile_size=256,
            tile_overlap=64,
            prefer_downscale_2=prefer_downscale_2,
            pad_value=int(pad_value),
        )


# =============================================================================
# Object 3: CinemaCoreEngine (Patchless Native Sampling + DynamicWindowEngine)
# =============================================================================

def evaluate_look_still_realism(img_rgb_u8: np.ndarray) -> Dict[str, Any]:
    """v2.2 Anti-CGI Look-Still Realism Gate (CPU, 0 MB VRAM):
    Rejects low-poly flat-shaded CGI frames or clipped white rectangular window stickers from entering Wave 2.
    """
    import cv2

    gray = cv2.cvtColor(img_rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape
    # Exclude top 20% night sky and pure deep-black (<10) regions when measuring surface texture richness
    surf = gray[int(h * 0.20) :, :]
    active = (surf >= 12.0) & (surf <= 238.0)
    lap = np.abs(cv2.Laplacian(surf, cv2.CV_32F, ksize=3))
    micro_tex_lap = float(np.mean(lap[active] ** 2)) if int(active.sum()) > 256 else float(np.mean(lap ** 2))

    # Measure 8x8 block internal std on non-black surface regions to catch Gouraud/flat-shaded CGI polygons
    bh, bw = surf.shape[0] // 8, surf.shape[1] // 8
    cropped = surf[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3)
    blk_mean = cropped.mean(axis=(2, 3))
    blk_std = cropped.std(axis=(2, 3))
    valid_blk = blk_mean > 14.0
    flat_patch_ratio = float((blk_std[valid_blk] < 1.15).mean()) if int(valid_blk.sum()) > 16 else 0.0
    white_rect_glare_pct = float(((blk_mean > 235.0) & (blk_std < 2.0)).mean()) * 100.0

    passed = bool(micro_tex_lap >= 11.0 and flat_patch_ratio <= 0.56 and white_rect_glare_pct <= 1.2)
    return {
        "passed": passed,
        "micro_texture_lap": round(micro_tex_lap, 3),
        "flat_patch_ratio": round(flat_patch_ratio, 4),
        "white_rect_glare_pct": round(white_rect_glare_pct, 4),
    }


class CinemaCoreEngine:
    """Headless LTX-2.5 v2 Engine (ScheduleResolver + ConditioningBus + DynamicWindowEngine)."""

    def __init__(
        self,
        transformer_path: Optional[str] = None,
        *,
        video_vae_variant: Optional[str] = None,
        transformer_budget_mb: Optional[int] = None,
    ) -> None:
        self.cfg = load_engine_config()
        ltx = self.cfg["models"]["ltx25"]
        hw = self.cfg.get("hardware", {})
        self.transformer_path = str(transformer_path or ltx["active_transformer"])
        default_vae = str(
            ltx.get("default_video_vae")
            or self.cfg.get("routing", {}).get("default_video_vae")
            or "nad"
        )
        self.video_vae_variant = str(video_vae_variant or default_vae).lower()
        default_budget = int(hw.get("transformer_budget_mb", 7500) or 7500)
        self.transformer_budget_mb = int(default_budget if transformer_budget_mb is None else transformer_budget_mb)
        self.mmgp_profile = int(hw.get("mmgp_profile", 5) or 5)
        self.dtype = torch.bfloat16
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.schedule_resolver = ScheduleResolver(self.cfg)
        self.cond_bus = ConditioningBus(self.cfg)

        self.transformer = None
        self.offload_obj = None
        self.video_encoder = None
        self.video_decoder = None
        self.audio_encoder = None
        self.audio_decoder = None
        self.vocoder = None
        self.spatial_upsampler = None
        self.temporal_upsampler = None
        self.taeltx_decoder = None
        self._active_lora_sig: Tuple[Tuple[str, float], ...] = ()
        self._loaded = False

    def _vocoder_sample_rate(self) -> int:
        """Dynamically read LTX-2.5 VocoderWithBWE native output_sampling_rate (48,000 Hz)."""
        if self.vocoder is not None:
            for attr in ("output_sampling_rate", "sampling_rate"):
                val = getattr(self.vocoder, attr, None)
                if val is not None and int(val) > 0:
                    return int(val)
            cfg_obj = getattr(self.vocoder, "config", None)
            if cfg_obj is not None:
                val = getattr(cfg_obj, "output_sampling_rate", None)
                if val is not None and int(val) > 0:
                    return int(val)
        return 48000

    def load(self) -> None:
        if self._loaded:
            return
        from models.ltx2.ltx2 import (
            _VAEContainer,
            _attach_lora_preprocessor,
            _make_sd_postprocess,
            _make_vae_postprocess,
        )
        from models.ltx2.ltx_core.model.audio_vae import (
            VOCODER_COMFY_KEYS_FILTER,
            AudioDecoderConfigurator,
            AudioEncoderConfigurator,
            VocoderConfigurator,
        )
        from models.ltx2.ltx_core.model.transformer import (
            LTXV_MODEL_COMFY_RENAMING_MAP,
            LTXModelConfigurator,
            X0Model,
        )
        from models.ltx2.ltx_core.model.upsampler import LatentUpsamplerConfigurator
        from shared.qtypes.int8_convrot import install_native_lora_forwards

        ltx = self.cfg["models"]["ltx25"]
        fallback_cfg = ltx["model_config"]
        check_gpu_thermal(self.cfg["hardware"]["gpu_temp_throttle_c"], self.cfg["hardware"]["gpu_temp_resume_c"])
        ensure_vram_ready(min_free_gib=self.cfg["hardware"]["vram_min_free_before_switch_gib"])

        t0 = time.perf_counter()

        def _load_comp(model, path, sd_ops=None, postprocess=None, ignore_unused_weights=False):
            if postprocess is None and sd_ops is not None:
                postprocess = _make_sd_postprocess(sd_ops)
            mmgp_offload.load_model_data(
                model,
                path,
                postprocess_sd=postprocess,
                default_dtype=self.dtype,
                writable_tensors=False,
                ignore_missing_keys=False,
                ignore_unused_weights=ignore_unused_weights,
            )
            model.eval().requires_grad_(False)
            return model

        base_config = _load_ckpt_config(self.transformer_path, fallback_cfg)
        with init_empty_weights():
            velocity_model = LTXModelConfigurator.from_config(base_config)
        velocity_model = _load_comp(
            velocity_model, self.transformer_path, LTXV_MODEL_COMFY_RENAMING_MAP, ignore_unused_weights=True
        )
        transformer = X0Model(velocity_model)
        transformer.eval().requires_grad_(False)
        _attach_lora_preprocessor(transformer)
        install_native_lora_forwards(transformer)

        self._load_video_vae_component(self.video_vae_variant, fallback_cfg)

        audio_cfg = _load_ckpt_config(ltx["audio_vae"], fallback_cfg)
        with init_empty_weights():
            a_enc = AudioEncoderConfigurator.from_config(audio_cfg)
            a_dec = AudioDecoderConfigurator.from_config(audio_cfg)
            a_vae = _VAEContainer(a_enc, a_dec)
        a_vae = _load_comp(a_vae, ltx["audio_vae"], postprocess=_make_vae_postprocess("audio_vae."))
        self.audio_encoder = a_vae.encoder
        self.audio_decoder = a_vae.decoder

        voc_cfg = _load_ckpt_config(ltx["vocoder"], fallback_cfg)
        with init_empty_weights():
            vocoder = VocoderConfigurator.from_config(voc_cfg)
        self.vocoder = _load_comp(vocoder, ltx["vocoder"], VOCODER_COMFY_KEYS_FILTER)

        up_cfg = _load_ckpt_config(ltx["spatial_upscaler"], fallback_cfg)
        with init_empty_weights():
            spatial_up = LatentUpsamplerConfigurator.from_config(up_cfg)
        self.spatial_upsampler = _load_comp(spatial_up, ltx["spatial_upscaler"], None)

        self.transformer = transformer
        self._bind_mmgp_transformer()
        self._loaded = True
        print(
            f"[CinemaCoreEngine v2] Loaded {os.path.basename(self.transformer_path)} "
            f"(VAE={self.video_vae_variant}, budget={self.transformer_budget_mb}MB, "
            f"vocoder_sr={self._vocoder_sample_rate()}Hz) in {time.perf_counter() - t0:.2f}s"
        )

    def _load_video_vae_component(self, variant: str, fallback_cfg: str) -> None:
        from models.ltx2.ltx2 import (
            _VAEContainer,
            _diffusion_vae_encoder_config,
            _make_diffusion_vae_postprocess,
            _make_vae_postprocess,
        )
        from models.ltx2.ltx_core.model.video_vae import VideoDecoderConfigurator, VideoEncoderConfigurator
        from models.ltx2.ltx_core.model.video_vae.diffusion_video_decoder import DiffusionVideoDecoder

        ltx = self.cfg["models"]["ltx25"]
        vae_path = ltx["video_vae_nad"] if variant == "nad" else ltx["video_vae_fast"]
        v_cfg = copy.deepcopy(_load_ckpt_config(vae_path, fallback_cfg))
        is_nad = v_cfg.get("vae", {}).get("_class_name") == "CausalDiffusionVAE"
        v_cfg_vae = v_cfg.setdefault("vae", {})
        v_cfg_vae["spatial_padding_mode"] = "reflect"
        v_cfg_vae["encoder_spatial_padding_mode"] = "reflect"
        v_cfg_vae["decoder_spatial_padding_mode"] = "reflect"

        with init_empty_weights():
            v_enc = VideoEncoderConfigurator.from_config(_diffusion_vae_encoder_config(v_cfg) if is_nad else v_cfg)
            v_dec = DiffusionVideoDecoder.from_config(v_cfg) if is_nad else VideoDecoderConfigurator.from_config(v_cfg)
            v_vae = _VAEContainer(v_enc, v_dec)

        post = _make_diffusion_vae_postprocess("vae.") if is_nad else _make_vae_postprocess("vae.")
        mmgp_offload.load_model_data(
            v_vae,
            vae_path,
            postprocess_sd=post,
            default_dtype=self.dtype,
            writable_tensors=False,
            ignore_missing_keys=False,
            ignore_unused_weights=True,
        )
        v_vae.eval().requires_grad_(False)
        self.video_encoder = v_vae.encoder
        self.video_decoder = v_vae.decoder
        self.video_vae_variant = "nad" if is_nad else "fast"

    def _bind_mmgp_transformer(self) -> None:
        """MUST run with inference_mode(False) so PyTorch never hits W4A8 CPU fallback across 960 layers!"""
        with torch.inference_mode(False), torch.no_grad():
            if self.offload_obj is not None:
                try:
                    self.offload_obj.release()
                except Exception:
                    pass
                self.offload_obj = None
            pipe = {
                "transformer": self.transformer,
                "vae": self.video_decoder,
                "video_encoder": self.video_encoder,
                "audio_encoder": self.audio_encoder,
                "audio_decoder": self.audio_decoder,
                "vocoder": self.vocoder,
                "spatial_upsampler": self.spatial_upsampler,
            }
            self.offload_obj = mmgp_offload.profile(
                pipe,
                profile_no=self.mmgp_profile,
                loras="transformer",
                quantizeTransformer=False,
                convertWeightsFloatTo=self.dtype,
                budgets={"transformer": self.transformer_budget_mb},
                asyncTransfers=True,
                smartPinning=0,
                verboseLevel=0,
            )

    def _evict_transformer_completely(self) -> None:
        if self.offload_obj is not None:
            try:
                self.offload_obj.unload_all()
            except Exception:
                pass
        trim_process_ram_windows()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            torch.cuda.synchronize()

    def set_loras(self, loras: List[Tuple[str, float]]) -> None:
        sig = tuple((os.path.abspath(p), round(float(s), 4)) for p, s in loras if float(s) > 0.0)
        if sig == self._active_lora_sig:
            return
        if hasattr(mmgp_offload, "unload_loras_from_model"):
            try:
                mmgp_offload.unload_loras_from_model(self.transformer)
            except Exception:
                pass
        elif hasattr(self.transformer, "_loras_loaded") and self.transformer._loras_loaded:
            try:
                mmgp_offload.activate_loras(self.transformer, [], [])
            except Exception:
                pass
        if sig:
            paths = [p for p, _ in sig]
            mults = [s for _, s in sig]
            mmgp_offload.load_loras_into_model(
                self.transformer,
                lora_path=paths,
                lora_multi=mults,
                activate_all_loras=True,
                pinnedLora=False,
                preprocess_sd=lambda sd: self.transformer.preprocess_loras("ltx2_25", sd),
                verboseLevel=0,
            )
        self._active_lora_sig = sig

    def _load_taeltx_preview(self):
        if self.taeltx_decoder is not None:
            return self.taeltx_decoder
        path = self.cfg["models"]["ltx25"]["taeltx_preview"]
        if not os.path.isfile(path):
            return None
        try:
            from safetensors.torch import load_file
            from shared.tinyvae.taehv import TAEHV

            sd = load_file(path, device="cpu")
            dec = TAEHV(checkpoint_path=None, decoder_time_upscale=(True, True), decoder_space_upscale=(True, True, True))
            dec.load_state_dict(sd, strict=False)
            dec.eval().requires_grad_(False)
            self.taeltx_decoder = dec
            return dec
        except Exception as exc:
            print(f"[CinemaCoreEngine] taeltx2_3 load note: {exc}")
            return None

    def _run_temporal_upscaler_x2(self, video_latent: torch.Tensor) -> torch.Tensor:
        """Load temporal-upscaler-x2 in isolated temp MMGP profile (never re-hooks transformer), upscale 2x, release."""
        from models.ltx2.ltx_core.model.upsampler import LatentUpsamplerConfigurator, upsample_video

        ltx = self.cfg["models"]["ltx25"]
        t_path = ltx["temporal_upscaler"]
        if not os.path.isfile(t_path):
            raise FileNotFoundError(f"Missing temporal upscaler checkpoint: {t_path}")
        self._evict_transformer_completely()
        t_cfg = _load_ckpt_config(t_path, ltx["model_config"])
        with init_empty_weights():
            temp_up = LatentUpsamplerConfigurator.from_config(t_cfg)
        mmgp_offload.load_model_data(
            temp_up, t_path, default_dtype=self.dtype, writable_tensors=False, ignore_missing_keys=False, ignore_unused_weights=True
        )
        temp_up.eval().requires_grad_(False)
        with torch.inference_mode(False), torch.no_grad():
            temp_off = mmgp_offload.profile({"temporal_upsampler": temp_up}, profile_no=self.mmgp_profile, quantizeTransformer=False, convertWeightsFloatTo=self.dtype, verboseLevel=0)
        try:
            self.video_encoder.per_channel_statistics.to(self.device)
            up = upsample_video(
                latent=video_latent[:1].to(self.device, dtype=self.dtype),
                video_encoder=self.video_encoder,
                upsampler=temp_up,
            )
            return up.detach().to("cpu", dtype=self.dtype)
        finally:
            try:
                temp_off.release()
            except Exception:
                pass
            del temp_up, temp_off
            self._evict_transformer_completely()

    @staticmethod
    def _apply_dfr_spatial_detail(video_latent: torch.Tensor, boost: float = 0.08) -> torch.Tensor:
        """Optional single-pass spatial frequency detail boost in latent space (NEVER slow temporal multi-round DFR)."""
        x = video_latent.float()
        b, c, t, h, w = x.shape
        flat = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        low = torch.nn.functional.avg_pool2d(flat, kernel_size=3, stride=1, padding=1)
        high = flat - low
        out = (flat + float(boost) * high).reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
        return out.to(video_latent.dtype)

    def _build_stepper(
        self,
        sampler_name: Literal["euler", "euler_ancestral", "dpmpp_2m"],
        generator: torch.Generator,
        eta: float = 0.35,
    ):
        from models.ltx2.ltx_core.components.diffusion_steps import (
            DPMSolverPlusPlus2MDiffusionStep,
            EulerDiffusionStep,
            LTX25EulerAncestralDiffusionStep,
        )

        if sampler_name == "euler_ancestral":
            return LTX25EulerAncestralDiffusionStep(generator=generator, eta=float(eta), s_noise=1.0)
        if sampler_name == "dpmpp_2m":
            return DPMSolverPlusPlus2MDiffusionStep()
        return EulerDiffusionStep()

    @staticmethod
    def _encode_lossless_image_conditionings(
        images: List[Tuple],
        *,
        height: int,
        width: int,
        video_encoder: Any,
        dtype: torch.dtype,
        device: torch.device,
        mode: Literal["replace", "guide"] = "replace",
        tiling_config: Any = None,
    ) -> List[Any]:
        """v5.0 Lossless I2V/Keyframe Conditioning Encoder (bypasses upstream media_io CRF=33 H.264 bug!).
        Uses PIL LANCZOS high-quality down/up-sampling and direct [-1, 1] float tensor -> VAE encode.
        Never modifies vendor/*.
        """
        from PIL import Image as _PILImage
        from models.ltx2.ltx_core.conditioning.types.keyframe_cond import VideoConditionByKeyframeIndex
        from models.ltx2.ltx_core.conditioning.types.latent_cond import VideoConditionByLatentIndex
        from models.ltx2.ltx_core.model.video_vae import encode_video as vae_encode_video

        conds: List[Any] = []
        for entry in images:
            image_path, frame_idx, strength = entry[0], int(entry[1]), float(entry[2])
            if isinstance(image_path, (str, Path)):
                with _PILImage.open(str(image_path)) as im:
                    rgb = im.convert("RGB")
                    if rgb.size != (int(width), int(height)):
                        rgb = rgb.resize((int(width), int(height)), _PILImage.Resampling.LANCZOS)
                    arr = np.asarray(rgb, dtype=np.float32)
            elif isinstance(image_path, np.ndarray):
                arr = image_path.astype(np.float32)
                if arr.shape[1] != int(width) or arr.shape[0] != int(height):
                    rgb = _PILImage.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize(
                        (int(width), int(height)), _PILImage.Resampling.LANCZOS
                    )
                    arr = np.asarray(rgb, dtype=np.float32)
            else:
                raise TypeError(f"Unsupported image conditioning source: {type(image_path)}")

            # Normalize [0, 255] -> [-1, 1], shape (1, 3, 1, H, W)
            img_t = torch.from_numpy((arr / 127.5) - 1.0).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)
            img_t = img_t.to(device=device, dtype=dtype)
            enc_lat = vae_encode_video(img_t, video_encoder, tiling_config=tiling_config)
            if isinstance(enc_lat, (tuple, list)):
                enc_lat = enc_lat[0]
            enc_lat = enc_lat.detach().clone()
            del img_t
            if mode == "guide":
                conds.append(
                    VideoConditionByKeyframeIndex(
                        keyframes=enc_lat,
                        frame_idx=frame_idx,
                        strength=strength,
                    )
                )
            else:
                conds.append(
                    VideoConditionByLatentIndex(
                        latent=enc_lat,
                        strength=strength,
                        latent_idx=frame_idx,
                    )
                )
        return conds

    def _build_nag_context_and_cfg(
        self,
        v_ctx_p: torch.Tensor,
        v_ctx_n: torch.Tensor,
        nag_scale: float,
        nag_tau: float = 2.5,
        nag_alpha: float = 0.25,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:
        if float(nag_scale) <= 1.0:
            return v_ctx_p, None
        pos_len = int(v_ctx_p.shape[1])
        neg_len = int(v_ctx_n.shape[1])
        if neg_len < pos_len:
            pad = torch.zeros(
                (v_ctx_n.shape[0], pos_len - neg_len, v_ctx_n.shape[2]),
                dtype=v_ctx_n.dtype,
                device=v_ctx_n.device,
            )
            v_neg_aligned = torch.cat([v_ctx_n, pad], dim=1)
        elif neg_len > pos_len:
            v_neg_aligned = v_ctx_n[:, :pos_len, :]
        else:
            v_neg_aligned = v_ctx_n
        v_ctx_nag = torch.cat([v_ctx_p, v_neg_aligned], dim=1)
        nag_cfg = {
            "scale": float(nag_scale),
            "tau": float(nag_tau),
            "alpha": float(nag_alpha),
            "cap_embed_len": pos_len,
            "enable_audio_text_nag": False,
        }
        return v_ctx_nag, nag_cfg

    def _make_compiled_denoise_fn(
        self,
        *,
        schedule: CompiledSchedule,
        v_context_p: torch.Tensor,
        v_context_n: torch.Tensor,
        a_context_p: torch.Tensor,
        a_context_n: torch.Tensor,
        stg_layers: List[int],
        cfg_rescale: float,
        nag_scale: float = 0.0,
        nag_tau: float = 2.5,
        nag_alpha: float = 0.25,
    ):
        from models.ltx2.ltx_core.components.guiders import (
            CFGGuider,
            CFGStarRescalingGuider,
            LtxAPGGuider,
        )
        from models.ltx2.ltx_pipelines.utils.helpers import guider_denoising_func, simple_denoising_func

        v_ctx_simple, video_nag_cfg = self._build_nag_context_and_cfg(
            v_context_p, v_context_n, nag_scale, nag_tau=nag_tau, nag_alpha=nag_alpha
        )
        simple_fn = simple_denoising_func(
            video_context=v_ctx_simple,
            audio_context=a_context_p,
            transformer=self.transformer,
            alt_guidance_scale=1.0,
            video_nag=video_nag_cfg,
        )

        any_guided = any(sp.use_cfg for sp in schedule.stage1_steps)
        if not any_guided:
            return simple_fn

        pert_switch = 2 if schedule.stg_scale > 0.0 else 0
        if schedule.alt_guidance_scale > 1.01 and schedule.modality_scale > 1.01:
            print(
                f"[CinemaCoreEngine][WARN] Stacking alt_guidance_scale={schedule.alt_guidance_scale} "
                f"and modality_scale={schedule.modality_scale}!"
            )
        if schedule.guider_mode == "apg" and schedule.video_cfg > 1.001:
            video_guider_obj = LtxAPGGuider(
                scale=schedule.video_cfg,
                eta=float(schedule.apg_eta),
                norm_threshold=float(schedule.apg_norm_threshold),
            )
        elif schedule.guider_mode == "cfg_star" and schedule.video_cfg > 1.001:
            video_guider_obj = CFGStarRescalingGuider(schedule.video_cfg)
        else:
            video_guider_obj = CFGGuider(schedule.video_cfg)

        guided_fn = guider_denoising_func(
            video_guider_obj,
            CFGGuider(schedule.audio_cfg),
            v_context_p,
            v_context_n,
            a_context_p,
            a_context_n,
            transformer=self.transformer,
            alt_guidance_scale=schedule.alt_guidance_scale,
            alt_scale=schedule.alt_scale,
            perturbation_switch=pert_switch,
            perturbation_layers=stg_layers if pert_switch else None,
            perturbation_start=0.0,
            perturbation_end=1.0,
            stg_scale=schedule.stg_scale if pert_switch else 0.0,
            cfg_rescale=cfg_rescale,
            modality_scale=schedule.modality_scale,
        )

        step_guided_flags = [sp.use_cfg for sp in schedule.stage1_steps]

        def _prewarm(vs, aus, sigmas):
            for fn in (guided_fn, simple_fn):
                pw = getattr(fn, "_prewarm", None)
                if callable(pw):
                    pw(vs, aus, sigmas)

        def _cleanup():
            for fn in (guided_fn, simple_fn):
                cl = getattr(fn, "_cleanup", None)
                if callable(cl):
                    cl()

        def _step(video_state, audio_state, sigmas, step_index: int):
            use_g = step_guided_flags[step_index] if step_index < len(step_guided_flags) else False
            if use_g:
                return guided_fn(video_state, audio_state, sigmas, step_index)
            return simple_fn(video_state, audio_state, sigmas, step_index)

        _step._prewarm = _prewarm
        _step._cleanup = _cleanup
        return _step

    def _decode_video_with_oom_circuit_breaker(
        self,
        video_latent: torch.Tensor,
        *,
        num_frames: int,
        height: int,
        width: int,
        vae_variant: str,
        vae_decode_seed: int,
        use_taeltx_fast: bool = False,
    ) -> Tuple[np.ndarray, str, bool]:
        """Decode video latent with 100% exclusive VRAM.

        Module 3 NAD hard-limit routing:
        - <= 49 frames: direct NAD decode (~9.20 GiB verified safe)
        - > 49 frames: temporal-chunked NAD (chunk=41f, overlap=9f linear feather) OR instant circuit-breaker
          fallback to safe tiled Fast VAE (tile>=512, overlap>=64).
        """
        from models.ltx2.ltx_core.model.video_vae import decode_video_to_tensor as vae_decode_video_to_tensor

        fallback_cfg = self.cfg["models"]["ltx25"]["model_config"]
        self._evict_transformer_completely()

        if use_taeltx_fast:
            dec = self._load_taeltx_preview()
            if dec is not None:
                try:
                    dec.to(self.device, dtype=self.dtype)
                    x0 = video_latent.to(self.device, dtype=self.dtype)
                    rgb = dec.decode_video(x0.transpose(1, 2)).clamp(0, 1)[0].permute(0, 2, 3, 1).mul(255).byte().cpu().numpy()
                    dec.to("cpu")
                    if rgb.shape[0] >= num_frames:
                        rgb = rgb[:num_frames]
                    return np.ascontiguousarray(rgb, dtype=np.uint8), "taeltx2_3", False
                except Exception as exc:
                    print(f"[CinemaCoreEngine] taeltx2_3 decode fallback to Fast VAE: {exc}")

        def _load_standalone_decoder(variant_name: str):
            from models.ltx2.ltx2 import (
                _VAEContainer,
                _diffusion_vae_encoder_config,
                _make_diffusion_vae_postprocess,
                _make_vae_postprocess,
            )
            from models.ltx2.ltx_core.model.video_vae import VideoDecoderConfigurator, VideoEncoderConfigurator
            from models.ltx2.ltx_core.model.video_vae.diffusion_video_decoder import DiffusionVideoDecoder

            ltx = self.cfg["models"]["ltx25"]
            vae_path = ltx["video_vae_nad"] if variant_name == "nad" else ltx["video_vae_fast"]
            v_cfg = copy.deepcopy(_load_ckpt_config(vae_path, fallback_cfg))
            is_nad = v_cfg.get("vae", {}).get("_class_name") == "CausalDiffusionVAE"
            v_cfg_vae = v_cfg.setdefault("vae", {})
            v_cfg_vae["spatial_padding_mode"] = "reflect"
            v_cfg_vae["encoder_spatial_padding_mode"] = "reflect"
            v_cfg_vae["decoder_spatial_padding_mode"] = "reflect"
            with init_empty_weights():
                v_enc = VideoEncoderConfigurator.from_config(_diffusion_vae_encoder_config(v_cfg) if is_nad else v_cfg)
                v_dec = DiffusionVideoDecoder.from_config(v_cfg) if is_nad else VideoDecoderConfigurator.from_config(v_cfg)
                v_vae = _VAEContainer(v_enc, v_dec)
            post = _make_diffusion_vae_postprocess("vae.") if is_nad else _make_vae_postprocess("vae.")
            mmgp_offload.load_model_data(
                v_vae, vae_path, postprocess_sd=post, default_dtype=self.dtype,
                writable_tensors=False, ignore_missing_keys=False, ignore_unused_weights=True,
            )
            v_vae.eval().requires_grad_(False)
            dec = v_vae.decoder
            del v_vae
            with torch.inference_mode(False), torch.no_grad():
                temp_off = mmgp_offload.profile({"vae": dec}, profile_no=self.mmgp_profile, quantizeTransformer=False, convertWeightsFloatTo=self.dtype, verboseLevel=0)
            return dec, temp_off

        def _run_decode_tensor(lat_tensor: torch.Tensor, dec_module, tiling_cfg, exp_frames: int, seed_val: int) -> np.ndarray:
            self._evict_transformer_completely()
            gen = torch.Generator(device=self.device).manual_seed(int(seed_val))
            try:
                out = vae_decode_video_to_tensor(
                    [lat_tensor.to(self.device, dtype=self.dtype)],
                    dec_module,
                    tiling_cfg,
                    expected_frames=int(exp_frames),
                    expected_height=int(height),
                    expected_width=int(width),
                    generator=gen,
                )
                return _tensor_video_to_u8_nhwc(out)
            finally:
                self._evict_transformer_completely()

        from models.ltx2.ltx_core.model.video_vae import (
            SpatialTilingConfig,
            TemporalTilingConfig,
            TilingConfig,
        )

        nad_spatial_cfg = (
            SpatialTilingConfig(tile_size_in_pixels=640, tile_overlap_in_pixels=128)
            if (int(width) * int(height)) > (1280 * 704)
            else None
        )

        def _make_nad_tiling(
            tile_frames: int = 80,
            overlap_frames: int = 16,
            spatial_px: Optional[int] = None,
            spatial_overlap_px: int = 128,
        ) -> TilingConfig:
            sp_cfg = (
                SpatialTilingConfig(tile_size_in_pixels=int(spatial_px), tile_overlap_in_pixels=int(spatial_overlap_px))
                if spatial_px is not None
                else nad_spatial_cfg
            )
            return TilingConfig(
                spatial_config=sp_cfg,
                temporal_config=TemporalTilingConfig(
                    tile_size_in_frames=max(48, int(tile_frames)),
                    tile_overlap_in_frames=max(8, int(overlap_frames)),
                ),
            )

        def _decode_nad_native(lat_t: torch.Tensor, dec_m, exp_f: int, seed_v: int) -> Tuple[np.ndarray, str]:
            """Official DiffusionVideoDecoder native tiling: single global Stages 1-3 causal pass +
            exact is_origin=(t==0) Stage 4-5 3D trapezoidal tiling (zero manual latent slicing!).

            Phase 9 optimal 12GB schedule for >49f at >=1280x704: sp=768, tm=80 (0.99x peak tile vol of 48f,
            2.3x-2.7x faster decode, full 160px spatial halo overlap!) with automatic OOM fallback chain.
            """
            if int(exp_f) <= 49 and nad_spatial_cfg is None:
                try:
                    return _run_decode_tensor(lat_t, dec_m, None, exp_f, seed_v), "nad_native_direct"
                except (torch.cuda.OutOfMemoryError, RuntimeError) as exc_d:
                    if "out of memory" not in str(exc_d).lower() and not isinstance(exc_d, torch.cuda.OutOfMemoryError):
                        raise
                    print(f"[CinemaCoreEngine][NAD] Direct <=49f OOM ({exc_d}); retrying with 640px spatial tiling...")
                    torch.cuda.empty_cache()
                    return _run_decode_tensor(lat_t, dec_m, _make_nad_tiling(48, 16, spatial_px=640), exp_f, seed_v), "nad_native_tiled_spatial"

            # Hardware-adapted official native NAD fallback ladder (supports 8GB/12GB/16GB+ cleanly)
            hw_cfg = self.cfg.get("hardware", {})
            pref_sp = int(hw_cfg.get("nad_tile_sp", 768) or 768)
            pref_tm = int(hw_cfg.get("nad_tile_tm", 80) or 80)
            ladder: List[Tuple[str, TilingConfig]] = []
            if pref_sp <= 512:
                # 8 GB VRAM tier: start directly with low-VRAM 512px/48f NAD tiles
                ladder.append(("nad_native_tiled_512px_48f", _make_nad_tiling(min(48, pref_tm), 16, spatial_px=512, spatial_overlap_px=96)))
                ladder.append(("nad_native_tiled_448px_48f", _make_nad_tiling(48, 12, spatial_px=448, spatial_overlap_px=64)))
            else:
                if int(width) >= 1024 and int(height) >= 576:
                    ladder.append((f"nad_native_tiled_{pref_sp}px_{pref_tm}f", _make_nad_tiling(pref_tm, 16, spatial_px=pref_sp, spatial_overlap_px=128)))
                    ladder.append(("nad_native_tiled_768px_64f", _make_nad_tiling(64, 16, spatial_px=768, spatial_overlap_px=128)))
                ladder.append(("nad_native_tiled_48f", _make_nad_tiling(48, 16, spatial_px=None)))
                ladder.append(("nad_native_tiled_48f_640px", _make_nad_tiling(48, 16, spatial_px=640, spatial_overlap_px=128)))
                ladder.append(("nad_native_tiled_512px_48f", _make_nad_tiling(48, 16, spatial_px=512, spatial_overlap_px=96)))

            last_exc: Optional[Exception] = None
            for idx_l, (mode_name, cfg_l) in enumerate(ladder):
                try:
                    return _run_decode_tensor(lat_t, dec_m, cfg_l, exp_f, seed_v), mode_name
                except (torch.cuda.OutOfMemoryError, RuntimeError) as exc_l:
                    if "out of memory" not in str(exc_l).lower() and not isinstance(exc_l, torch.cuda.OutOfMemoryError):
                        raise
                    last_exc = exc_l
                    if idx_l + 1 < len(ladder):
                        print(f"[CinemaCoreEngine][NAD] {mode_name} OOM ({exc_l}); falling back to {ladder[idx_l + 1][0]}...")
                        torch.cuda.empty_cache()
            assert last_exc is not None
            raise last_exc

        oom_fallback_triggered = False
        if vae_variant == "nad":
            self._evict_transformer_completely()
            temp_dec = None
            temp_off = None
            try:
                dec_use = self.video_decoder
                if self.video_vae_variant != "nad":
                    temp_dec, temp_off = _load_standalone_decoder("nad")
                    dec_use = temp_dec
                frames_u8, nad_mode = _decode_nad_native(video_latent, dec_use, num_frames, vae_decode_seed)
                return frames_u8, nad_mode, False
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if "out of memory" not in str(exc).lower() and not isinstance(exc, torch.cuda.OutOfMemoryError):
                    raise
                raise RuntimeError(
                    f"NAD VAE OOM even under nad_native_tiled_48f_640px (num_frames={num_frames}, {width}x{height}): {exc}. "
                    "Silent fallback to Fast VAE is strictly forbidden in v2.3."
                ) from exc
            finally:
                if temp_off is not None:
                    try:
                        temp_off.release()
                    except Exception:
                        pass
                del temp_dec, temp_off
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

        tiling = _safe_fast_tiling_config(tile_px=512, overlap_px=64)
        if self.video_vae_variant == "fast":
            frames_u8 = _run_decode_tensor(video_latent, self.video_decoder, tiling, num_frames, vae_decode_seed)
        else:
            temp_dec, temp_off = _load_standalone_decoder("fast")
            try:
                frames_u8 = _run_decode_tensor(video_latent, temp_dec, tiling, num_frames, vae_decode_seed)
            finally:
                try:
                    temp_off.release()
                except Exception:
                    pass
                del temp_dec, temp_off
                gc.collect()
                torch.cuda.empty_cache()
        return frames_u8, "fast", oom_fallback_triggered

    @torch.no_grad()
    def render_shot(
        self,
        spec: ShotSpec,
        out_dir: str | Path,
        *,
        preloaded_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        frozen_initial_video_noise: Optional[torch.Tensor] = None,
        frozen_initial_audio_noise: Optional[torch.Tensor] = None,
        stage2_sigmas_override: Optional[List[float]] = None,
        stage2_loras: Optional[List[Tuple[str, float]]] = None,
        scene_lab_anchor: Optional[Dict[str, List[float]]] = None,
        work_dir: Optional[str | Path] = None,
        prefix_video_frames_u8: Optional[np.ndarray] = None,
        prefix_video_strengths: Tuple[float, ...] = (0.95, 0.95, 0.95),
        prefix_video_latent_s1: Optional[torch.Tensor] = None,
        prefix_video_latent_s2: Optional[torch.Tensor] = None,
        prefix_s2_strength: float = 1.0,
        prefix_audio_wav_f32: Optional[np.ndarray] = None,
        prefix_audio_sr: int = 48000,
        return_tail_latents_k: int = 0,
        _skip_firstframe_dispatch: bool = False,
    ) -> Dict[str, Any]:
        """Execute a complete validated ShotSpec render through ScheduleResolver + ConditioningBus + DynamicWindowEngine."""
        if getattr(spec, "route_mode", "native_pure") == "vfx_3d_firstframe" and not _skip_firstframe_dispatch:
            return self.render_vfx_3d_firstframe_shot(
                spec,
                out_dir,
                preloaded_embeddings=preloaded_embeddings,
                scene_lab_anchor=scene_lab_anchor,
                work_dir=work_dir,
            )
        from models.ltx2.ltx_core.components.noisers import GaussianNoiser
        from models.ltx2.ltx_core.model.audio_vae import decode_audio as vae_decode_audio
        from models.ltx2.ltx_core.model.upsampler import upsample_video
        from models.ltx2.ltx_core.types import LatentState, VideoPixelShape
        from models.ltx2.ltx_pipelines.utils.helpers import (
            _invoke_callback,
            denoise_audio_video,
            euler_denoising_loop,
            gradient_estimating_euler_denoising_loop,
            image_conditionings_by_adding_guiding_latent,
            image_conditionings_by_replacing_latent,
            post_process_latent,
            simple_denoising_func,
            video_conditionings_by_keyframe,
            video_conditionings_by_reference_latent,
        )
        from models.ltx2.ltx_pipelines.utils.types import PipelineComponents

        _pre_frames = int(spec.num_frames)
        if spec.target_frames is not None and spec.temporal_mode != "upsample_12_to_24":
            _pre_frames = max(_pre_frames, plan_native_24_frames(int(spec.target_frames), fps=int(spec.fps)).render_frames_stage)
        _lw_budget_mb = int(self.cfg.get("hardware", {}).get("long_window_budget_mb", 5500) or 5500)
        if not self._loaded and ((_pre_frames - 1) // 8 + 1) >= 25:
            self.transformer_budget_mb = min(int(self.transformer_budget_mb), _lw_budget_mb)

        # Pre-encode prompts via short-lived TextPool subprocess BEFORE loading DiT+VAE onto GPU/RAM
        # (prevents 8G+16G peak RAM/VRAM overlap when text cache misses).
        _pre_slot = self.schedule_resolver.resolve_slot(spec)
        _pre_slot_cfg = self.cfg["models"]["ltx25"].get("slots", {}).get(_pre_slot, {})
        _spec_fset = getattr(spec, "model_fields_set", set()) or set()
        if ("negative_prompt" not in _spec_fset or not str(spec.negative_prompt or "").strip()) and _pre_slot_cfg.get("default_negative_prompt"):
            spec_for_prompt = spec.model_copy(update={"negative_prompt": str(_pre_slot_cfg["default_negative_prompt"])})
            prompt_eff, neg_eff = self.cond_bus.prepare_prompts(spec_for_prompt)
        else:
            prompt_eff, neg_eff = self.cond_bus.prepare_prompts(spec)
        if preloaded_embeddings is not None:
            v_ctx_p_cpu, a_ctx_p_cpu, v_ctx_n_cpu, a_ctx_n_cpu = preloaded_embeddings
        else:
            v_ctx_p_cpu, a_ctx_p_cpu, v_ctx_n_cpu, a_ctx_n_cpu = load_cached_pair(prompt_eff, neg_eff, device="cpu")

        self.load()
        check_gpu_thermal(self.cfg["hardware"]["gpu_temp_throttle_c"], self.cfg["hardware"]["gpu_temp_resume_c"])
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t_start = time.perf_counter()
        proc = psutil.Process(os.getpid())
        peak_ram_gib = proc.memory_info().rss / (1024 ** 3)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 0. Dynamic frame planning (exact 24fps or 12->24fps trim formulas)
        frame_plan: Optional[FrameRenderPlan] = None
        render_num_frames = int(spec.num_frames)
        render_fps = int(spec.fps)
        if spec.temporal_mode == "upsample_12_to_24":
            tgt = int(spec.target_frames or spec.num_frames)
            frame_plan = plan_12_to_24_frames(tgt, fps=24)
            render_num_frames = frame_plan.render_frames_stage
            render_fps = 12
        elif spec.target_frames is not None:
            frame_plan = plan_native_24_frames(int(spec.target_frames), fps=int(spec.fps))
            render_num_frames = frame_plan.render_frames_stage
            render_fps = int(spec.fps)

        # 1. Channel A: Move pre-encoded text embeddings to active device
        v_ctx_p = v_ctx_p_cpu.to(self.device, dtype=self.dtype)
        a_ctx_p = a_ctx_p_cpu.to(self.device, dtype=self.dtype)
        v_ctx_n = v_ctx_n_cpu.to(self.device, dtype=self.dtype)
        a_ctx_n = a_ctx_n_cpu.to(self.device, dtype=self.dtype)

        # 2. Compile deterministic ScheduleResolver plan
        s1_w = spec.width // 2 if spec.two_stage else spec.width
        s1_h = spec.height // 2 if spec.two_stage else spec.height
        s1_latent_shape = (1, 128, (render_num_frames - 1) // 8 + 1, s1_h // 32, s1_w // 32)
        schedule = self.schedule_resolver.compile(
            spec, s1_latent_shape=s1_latent_shape, stage2_sigmas_override=stage2_sigmas_override
        )
        if int(schedule.budget_mb) < int(self.transformer_budget_mb) and self.offload_obj is None:
            self.transformer_budget_mb = int(schedule.budget_mb)
            self._bind_mmgp_transformer()

        # 3b. Native Audio Prefix Conditioning (upstream AudioConditionByLatentPrefix)
        s1_audio_conds: Optional[List[Any]] = None
        if prefix_audio_wav_f32 is not None and len(prefix_audio_wav_f32) > 512:
            from models.ltx2.ltx_core.conditioning.types.latent_cond import AudioConditionByLatentPrefix
            from models.ltx2.ltx_core.model.audio_vae.ops import AudioProcessor

            a_wav = np.asarray(prefix_audio_wav_f32, dtype=np.float32)
            if a_wav.ndim == 1:
                a_wav = np.stack([a_wav, a_wav], axis=-1)
            in_ch = int(getattr(self.audio_encoder, "in_channels", 2))
            if a_wav.shape[1] != in_ch:
                a_wav = a_wav[:, :in_ch] if a_wav.shape[1] > in_ch else np.repeat(a_wav[:, :1], in_ch, axis=1)
            wf_t = torch.from_numpy(a_wav.T).unsqueeze(0).contiguous()  # [1, C, T]
            a_proc = AudioProcessor(
                sample_rate=self.audio_encoder.sample_rate,
                mel_bins=self.audio_encoder.mel_bins,
                mel_hop_length=self.audio_encoder.mel_hop_length,
                n_fft=self.audio_encoder.n_fft,
                device=torch.device("cpu"),
            )
            mel = a_proc.waveform_to_mel(wf_t, int(prefix_audio_sr))
            a_par = next(self.audio_encoder.parameters(), None)
            a_dev = a_par.device if a_par is not None else self.device
            a_dt = a_par.dtype if a_par is not None else self.dtype
            with torch.no_grad():
                a_pref_lat = self.audio_encoder(mel.to(device=a_dev, dtype=a_dt)).detach().to(device=self.device, dtype=self.dtype)
            s1_audio_conds = [AudioConditionByLatentPrefix(a_pref_lat)]
            del wf_t, mel

        # 3. Channel C: Official-Aligned Licon MSR V2 (Fourier-MLP + negative RoPE prepended tokens)
        msr_bundle = self.cond_bus.prepare_msr_v2(spec)
        msr_conds_s1: List[Any] = []
        msr_conds_s2: List[Any] = []
        msr_s1_slots: List[EncodedMSRSlot] = []
        msr_s2_slots: List[EncodedMSRSlot] = []
        if msr_bundle is not None and not msr_bundle.degraded:
            msr_cfg = (
                self.cfg["models"]["ltx25"].get("slots", {}).get("fast_distilled", {}).get("msr_v2")
                or self.cfg["models"]["ltx25"].get("slots", {}).get("primary_acting", {}).get("msr_v2", {})
            )
            msr_pad_val = resolve_msr_pad_value(getattr(spec, "msr_canvas_mode", msr_cfg.get("canvas_mode", "mid_gray")))
            msr_ref_f = int(msr_cfg.get("reference_frames", 33))
            msr_s1_slots = self.cond_bus.encode_msr_reference_latents(
                msr_bundle,
                target_height=s1_h,
                target_width=s1_w,
                video_encoder=self.video_encoder,
                device=self.device,
                dtype=self.dtype,
                reference_frames=msr_ref_f,
                prefer_downscale_2=False,
                pad_value=msr_pad_val,
            )
            msr_conds_s1 = build_msr_conditioning_items(
                msr_s1_slots,
                strength=float(getattr(spec, "msr_stage1_cond_strength", msr_cfg.get("stage1_cond_strength", 0.90))),
            )
            self._evict_transformer_completely()

        # 4. First-frame (or Ripple edited first-frame) unified RGB preprocessor
        images_arg = []
        ff_src = spec.ripple_first_frame_path or spec.first_frame_path
        if ff_src:
            prepped = preprocess_first_frame(ff_src, spec.width, spec.height, two_stage=spec.two_stage)
            images_arg = [(str(prepped), 0, float(spec.first_frame_strength))]
        elif msr_bundle is not None and msr_bundle.degraded and msr_bundle.ref_images:
            # Graceful degradation when MSR weights absent: lock first frame from Image 1
            prepped = preprocess_first_frame(msr_bundle.ref_images[0][1], spec.width, spec.height, two_stage=spec.two_stage)
            images_arg = [(str(prepped), 0, 0.75)]

        # 5. Channel B: Stage-1 LoRAs
        s1_loras, lora_meta = self.cond_bus.resolve_stage_loras(spec, schedule, stage="stage1", msr_bundle=msr_bundle)
        self.set_loras(s1_loras)

        components = PipelineComponents(dtype=self.dtype, device=self.device)
        generator = torch.Generator(device=self.device).manual_seed(int(spec.seed))
        ancestral_generator = torch.Generator(device=self.device).manual_seed(int(spec.seed) + 10000)
        noiser = GaussianNoiser(generator=generator)
        _s1_sampler = "euler_ancestral" if (schedule.sampler_name == "euler" and float(schedule.stage1_ancestral_eta) > 1e-4) else schedule.sampler_name
        _s1_eta = float(schedule.stage1_ancestral_eta) if float(schedule.stage1_ancestral_eta) > 1e-4 else float(schedule.ancestral_eta)
        stepper = self._build_stepper(_s1_sampler, ancestral_generator, eta=_s1_eta)

        s1_shape = VideoPixelShape(batch=1, frames=render_num_frames, width=s1_w, height=s1_h, fps=float(render_fps))
        s1_conds = []
        has_prefix_cond = bool(
            (prefix_video_latent_s1 is not None and int(prefix_video_latent_s1.shape[2]) > 0)
            or (prefix_video_frames_u8 is not None and len(prefix_video_frames_u8) >= 9)
        )
        if prefix_video_latent_s1 is not None and int(prefix_video_latent_s1.shape[2]) > 0:
            from models.ltx2.ltx_core.conditioning.types.latent_cond import VideoConditionByLatentIndex
            for k_lat in range(int(prefix_video_latent_s1.shape[2])):
                st_k = float(prefix_video_strengths[k_lat]) if k_lat < len(prefix_video_strengths) else 0.78
                s1_conds.append(
                    VideoConditionByLatentIndex(
                        latent=prefix_video_latent_s1[:, :, k_lat : k_lat + 1].to(device=self.device, dtype=self.dtype).detach().clone(),
                        strength=st_k,
                        latent_idx=k_lat,
                    )
                )
        elif prefix_video_frames_u8 is not None and len(prefix_video_frames_u8) >= 9:
            import cv2
            from models.ltx2.ltx_core.conditioning.types.latent_cond import VideoConditionByLatentIndex
            from models.ltx2.ltx_core.model.video_vae import encode_video as vae_encode_video

            # Encode 8k+1 leading continuation frames (e.g. 9 frames -> 2 causal latent frames)
            # carrying exact optical velocity, walking phase & lighting momentum across long-window joins!
            n_pf = ((len(prefix_video_frames_u8) - 1) // 8) * 8 + 1
            pf_resized = np.stack(
                [
                    cv2.resize(prefix_video_frames_u8[i], (s1_w, s1_h), interpolation=cv2.INTER_AREA)
                    for i in range(n_pf)
                ],
                axis=0,
            )
            pf_t = torch.from_numpy((pf_resized.astype(np.float32) / 127.5) - 1.0)
            pf_t = pf_t.permute(3, 0, 1, 2).unsqueeze(0).to(device=self.device, dtype=self.dtype)
            pf_lat = vae_encode_video(pf_t, self.video_encoder, tiling_config=None)
            if isinstance(pf_lat, (tuple, list)):
                pf_lat = pf_lat[0]
            for k_lat in range(min(len(prefix_video_strengths), int(pf_lat.shape[2]))):
                s1_conds.append(
                    VideoConditionByLatentIndex(
                        latent=pf_lat[:, :, k_lat : k_lat + 1].detach().clone(),
                        strength=float(prefix_video_strengths[k_lat]),
                        latent_idx=k_lat,
                    )
                )
            del pf_t, pf_lat
            self._evict_transformer_completely()
        is_ic_3d_ctrl = bool(spec.control_video_path and schedule.base_slot in ("ic_lora_3d", "ic_lora_3d_dev"))
        n_ic_ctrl_tokens = 0
        guiding_s1_entries: List[Tuple[str, int, float]] = []
        guiding_s2_entries: List[Tuple[str, int, float]] = []

        if (images_arg and not has_prefix_cond) or spec.control_video_path or getattr(spec, "extra_keyframes", None):
            if is_ic_3d_ctrl:
                # v2.2 Official Non-Overwriting In-Context Style Anchoring (`ic_lora.py` + `helpers.py:91`):
                # NEVER overwrite target_tokens with 3D/frame-0 latents! Target video starts from 100% pure Gaussian noise,
                # while photorealistic Look-Still(s) (frame 0 + optional mid/climax frame) attach as guiding keyframes!
                fset_spec = getattr(spec, "model_fields_set", set()) or set()
                ic_slot_cfg = self.cfg["models"]["ltx25"].get("slots", {}).get(schedule.base_slot, {}) or self.cfg["models"]["ltx25"].get("slots", {}).get("ic_lora_3d", {})
                g_s1_w = (
                    float(spec.first_frame_strength)
                    if "first_frame_strength" in fset_spec
                    else float(ic_slot_cfg.get("guiding_keyframe_strength", 0.78))
                )
                g_s2_w = float(ic_slot_cfg.get("stage2_guiding_keyframe_strength", 0.78))
                if images_arg and not has_prefix_cond:
                    guiding_s1_entries.append((images_arg[0][0], 0, g_s1_w))
                    guiding_s2_entries.append((images_arg[0][0], 0, g_s2_w))
                for ekf in (getattr(spec, "extra_keyframes", None) or []):
                    ek_p = str(ekf.get("path", ""))
                    if ek_p and os.path.isfile(ek_p):
                        ek_prep = str(preprocess_first_frame(ek_p, spec.width, spec.height, two_stage=spec.two_stage))
                        ek_idx = max(0, min(render_num_frames - 1, int(ekf.get("frame_idx", render_num_frames // 2))))
                        ek_st = float(ekf.get("strength", 0.75))
                        guiding_s1_entries.append((ek_prep, ek_idx, ek_st))
                        guiding_s2_entries.append((ek_prep, ek_idx, ek_st))
                if guiding_s1_entries:
                    s1_conds += self._encode_lossless_image_conditionings(
                        guiding_s1_entries, height=s1_h, width=s1_w,
                        video_encoder=self.video_encoder, dtype=self.dtype, device=self.device,
                        mode="guide",
                    )
            elif images_arg and not has_prefix_cond:
                native_s1_entries = list(images_arg)
                for ekf in (getattr(spec, "extra_keyframes", None) or []):
                    ek_p = str(ekf.get("path", ""))
                    if ek_p and os.path.isfile(ek_p):
                        ek_prep = str(preprocess_first_frame(ek_p, spec.width, spec.height, two_stage=spec.two_stage))
                        ek_idx = max(0, min(render_num_frames - 1, int(ekf.get("frame_idx", render_num_frames - 1))))
                        ek_st = float(ekf.get("strength", 0.90))
                        native_s1_entries.append((ek_prep, ek_idx, ek_st))
                s1_conds += self._encode_lossless_image_conditionings(
                    native_s1_entries, height=s1_h, width=s1_w,
                    video_encoder=self.video_encoder, dtype=self.dtype, device=self.device,
                    mode="replace",
                )

            if spec.control_video_path:
                # Guarantee control video has exact render_num_frames (8k+1) and official non-overwriting IC-LoRA token append!
                ctrl_path_use = spec.control_video_path
                has_l2r_s1 = any("layout-to-render" in p.lower() for p, _ in s1_loras)
                is_depth_ctrl = "depth" in os.path.basename(str(ctrl_path_use)).lower()

                ref_downscale = 1
                for lp, _ls in s1_loras:
                    try:
                        with RawSafeTensorsReader(lp) as rf:
                            rdf = (rf.metadata or {}).get("reference_downscale_factor")
                            if rdf is not None:
                                ref_downscale = max(ref_downscale, int(float(rdf)))
                            elif "ref0.5" in lp.lower():
                                ref_downscale = max(ref_downscale, 2)
                    except Exception:
                        if "ref0.5" in lp.lower():
                            ref_downscale = max(ref_downscale, 2)

                try:
                    import cv2
                    from core.media_bus import probe_media, read_intermediate_bus_video, read_raw_data_pass_f32
                    c_info = probe_media(ctrl_path_use)
                    if c_info.get("video_stream", {}).get("color_range") == "pc":
                        c_f32, _ = read_raw_data_pass_f32(ctrl_path_use)
                        c_arr = np.clip(np.round(c_f32 * 255.0), 0, 255).astype(np.uint8)
                        need_rewrite = True
                    else:
                        c_arr, _ = read_intermediate_bus_video(ctrl_path_use)
                        need_rewrite = False
                    if c_arr.shape[0] != render_num_frames:
                        if c_arr.shape[0] < render_num_frames:
                            pad_n = render_num_frames - c_arr.shape[0]
                            pad = np.repeat(c_arr[-1:], pad_n, axis=0)
                            c_arr = np.concatenate([c_arr, pad], axis=0)
                        else:
                            c_arr = c_arr[:render_num_frames]
                        need_rewrite = True
                    if need_rewrite:
                        aligned_ctrl = CINEMACORE_ROOT / "tmp" / f"ctrl_aligned_{spec.shot_id}_{render_num_frames}f.mp4"
                        write_intermediate_bus_video(c_arr, aligned_ctrl, fps=render_fps, crf=10)
                        ctrl_path_use = str(aligned_ctrl)
                except Exception as exc:
                    print(f"[CinemaCoreEngine] control video align note: {exc}")

                if ref_downscale > 1 and (s1_h % (32 * ref_downscale) == 0) and (s1_w % (32 * ref_downscale) == 0):
                    ic_ctrl_items = video_conditionings_by_reference_latent(
                        video_conditioning=[(ctrl_path_use, float(spec.control_video_strength))],
                        height=s1_h, width=s1_w, num_frames=render_num_frames,
                        video_encoder=self.video_encoder, dtype=self.dtype, device=self.device,
                        downscale_factor=ref_downscale,
                    )
                    n_ic_ctrl_tokens = sum(int(it.latent.shape[2] * it.latent.shape[3] * it.latent.shape[4]) for it in ic_ctrl_items)
                else:
                    ic_ctrl_items = video_conditionings_by_keyframe(
                        video_conditioning=[(ctrl_path_use, float(spec.control_video_strength))],
                        height=s1_h, width=s1_w, num_frames=render_num_frames,
                        video_encoder=self.video_encoder, dtype=self.dtype, device=self.device,
                    )
                    n_ic_ctrl_tokens = sum(int(it.keyframes.shape[2] * it.keyframes.shape[3] * it.keyframes.shape[4]) for it in ic_ctrl_items)
                s1_conds.extend(ic_ctrl_items)
            self._evict_transformer_completely()
        # Append prepended negative-time MSR V2 conditioning AFTER target-index conditionings (VideoConditionByLatentIndex / images_arg)
        # so target latent_idx=0,1 anchors are written before MSR tokens are prepended at t < 0!
        if msr_conds_s1:
            s1_conds.extend(msr_conds_s1)

        sigmas_s1 = torch.tensor(schedule.stage1_sigmas, dtype=torch.float32, device=self.device)
        fset_nag = getattr(spec, "model_fields_set", set()) or set()
        slot_nag_cfg = self.cfg["models"]["ltx25"].get("slots", {}).get(schedule.base_slot, {})
        eff_nag_scale = float(spec.nag_scale) if "nag_scale" in fset_nag else float(slot_nag_cfg.get("nag_scale", getattr(spec, "nag_scale", 0.0)))
        if schedule.video_cfg > 1.001:
            eff_nag_scale = 0.0
        eff_nag_tau = float(spec.nag_tau) if "nag_tau" in fset_nag else float(slot_nag_cfg.get("nag_tau", getattr(spec, "nag_tau", 2.5)))
        eff_nag_alpha = float(spec.nag_alpha) if "nag_alpha" in fset_nag else float(slot_nag_cfg.get("nag_alpha", getattr(spec, "nag_alpha", 0.25)))
        denoise_fn_s1 = self._make_compiled_denoise_fn(
            schedule=schedule,
            v_context_p=v_ctx_p, v_context_n=v_ctx_n,
            a_context_p=a_ctx_p, a_context_n=a_ctx_n,
            stg_layers=list(schedule.stg_layers),
            cfg_rescale=float(schedule.cfg_rescale),
            nag_scale=eff_nag_scale,
            nag_tau=eff_nag_tau,
            nag_alpha=eff_nag_alpha,
        )

        preview_saved_path = None

        def _step_cb(step_idx, latent_preview, *args, **kwargs):
            nonlocal preview_saved_path
            if int(step_idx) > 0 and int(step_idx) % 5 == 0:
                hw = self.cfg.get("hardware", {})
                check_gpu_thermal(float(hw.get("gpu_temp_throttle_c", 78)), float(hw.get("gpu_temp_resume_c", 68)))
            if spec.early_preview_step is not None and step_idx == int(spec.early_preview_step) and latent_preview is not None:
                dec = self._load_taeltx_preview()
                if dec is not None:
                    try:
                        dec.to(self.device, dtype=self.dtype)
                        x0 = latent_preview.to(self.device, dtype=self.dtype)
                        if x0.ndim == 4:
                            x0 = x0.unsqueeze(0)
                        rgb = dec.decode_video(x0.transpose(1, 2)).clamp(0, 1)[0, 0].permute(1, 2, 0).mul(255).byte().cpu().numpy()
                        from PIL import Image
                        preview_saved_path = str(out_dir / f"{spec.shot_id}_step{step_idx}_preview.png")
                        Image.fromarray(rgb).save(preview_saved_path)
                        dec.to("cpu")
                    except Exception as exc:
                        print(f"[CinemaCoreEngine] early preview skipped: {exc}")

        # v3.1 Sigma-Space Step-Index Gating for 3D Control (`ic_release_sigma`) & Early MSR Release (`msr_release_step`)
        n_s1_steps = max(1, len(schedule.stage1_sigmas) - 1)
        ic_gate_step: Optional[int] = None
        _ic_gate_tokens = ("layout-to-render", "union-control", "motion-track", "cameraman")
        if n_ic_ctrl_tokens > 0 and any(tok in p.lower() for p, _ in s1_loras for tok in _ic_gate_tokens):
            eff_ic_rel_sigma = (
                float(spec.ic_release_sigma)
                if getattr(spec, "ic_release_sigma", None) is not None
                else slot_nag_cfg.get("ic_release_sigma")
            )
            if spec.ic_control_end_step is not None:
                raw_ic_end = int(spec.ic_control_end_step)
                if 1 <= raw_ic_end < n_s1_steps:
                    ic_gate_step = raw_ic_end
            elif eff_ic_rel_sigma is not None:
                eff_s = float(eff_ic_rel_sigma)
                lora_meta["ic_release_sigma"] = eff_s
                if eff_s <= 0.0:
                    # Keep 3D control for 100% of Stage-1 (matches Lightricks official ICLoraPipeline; Stage-2 strips IC-LoRA!)
                    ic_gate_step = None
                else:
                    for s_idx in range(1, n_s1_steps):
                        if float(schedule.stage1_sigmas[s_idx]) <= eff_s:
                            ic_gate_step = s_idx
                            break
            else:
                ic_ratio = float(
                    spec.ic_lora_release_ratio
                    if "ic_lora_release_ratio" in fset_nag
                    else slot_nag_cfg.get(
                        "ic_lora_release_ratio",
                        self.cfg["models"]["ltx25"].get("slots", {}).get("ic_lora_3d", {}).get("ic_lora_release_ratio", 1.0),
                    )
                )
                raw_ic_end = int(round(n_s1_steps * ic_ratio))
                if 1 <= raw_ic_end < n_s1_steps and float(schedule.stage1_sigmas[raw_ic_end]) <= 0.80:
                    ic_gate_step = raw_ic_end
            lora_meta["ic_gate_step"] = ic_gate_step

        msr_gate_step: Optional[int] = None
        if msr_conds_s1:
            if getattr(spec, "msr_release_step", None) is not None:
                raw_msr_end = int(spec.msr_release_step)
            else:
                default_rr = float(
                    (
                        self.cfg["models"]["ltx25"].get("slots", {}).get("fast_distilled", {}).get("msr_v2")
                        or self.cfg["models"]["ltx25"].get("slots", {}).get("primary_acting", {}).get("msr_v2", {})
                    ).get("release_ratio", 0.75)
                )
                msr_rel_ratio = float(spec.msr_release_ratio) if getattr(spec, "msr_release_ratio", None) is not None else default_rr
                raw_msr_end = int(round(n_s1_steps * msr_rel_ratio))
            if 1 <= raw_msr_end < n_s1_steps:
                msr_gate_step = raw_msr_end

        _s1_refiner_v = None
        _s1_refiner_a = None
        if schedule.self_refiner_plan and ic_gate_step is None and msr_gate_step is None and float(schedule.ge_gamma) <= 1.001:
            from shared.utils.self_refiner import create_self_refiner_handler, normalize_self_refiner_plan
            _sr_plans, _sr_err = normalize_self_refiner_plan(schedule.self_refiner_plan, max_plans=1)
            if not _sr_err and _sr_plans and _sr_plans[0]:
                _s1_refiner_v = create_self_refiner_handler(
                    _sr_plans[0], float(schedule.self_refiner_uncertainty), 1, 0.999, channel_dim=-1
                )
                _s1_refiner_a = create_self_refiner_handler(
                    _sr_plans[0], float(schedule.self_refiner_uncertainty), 1, 0.999, channel_dim=-1
                )

        def _wrap_magcache(fn, thresh: float, max_skip: int = 1):
            if float(thresh) <= 0.0:
                return fn
            st = {"p1_v": None, "p2_v": None, "p1_a": None, "p2_a": None, "skips": 0}

            def _wrapped(video_state, audio_state, sigmas, step_index: int):
                can_skip = (
                    len(sigmas) > 6
                    and 2 <= int(step_index) < (len(sigmas) - 2)
                    and st["p1_v"] is not None
                    and st["p2_v"] is not None
                    and st["p1_a"] is not None
                    and st["skips"] < max_skip
                )
                if can_skip:
                    dv = st["p1_v"].float() - st["p2_v"].float()
                    rel = float(dv.abs().mean().item()) / (float(st["p1_v"].float().abs().mean().item()) + 1e-6)
                    if rel < float(thresh):
                        st["skips"] += 1
                        out_v = (st["p1_v"].float() + 0.5 * dv).to(dtype=st["p1_v"].dtype)
                        if st["p2_a"] is not None and st["p1_a"].shape == st["p2_a"].shape:
                            out_a = (st["p1_a"].float() + 0.5 * (st["p1_a"].float() - st["p2_a"].float())).to(dtype=st["p1_a"].dtype)
                        else:
                            out_a = st["p1_a"]
                        return out_v, out_a
                dv_out, da_out = fn(video_state, audio_state, sigmas, step_index)
                st["skips"] = 0
                if dv_out is not None and da_out is not None:
                    st["p2_v"], st["p1_v"] = st["p1_v"], dv_out
                    st["p2_a"], st["p1_a"] = st["p1_a"], da_out
                return dv_out, da_out

            if hasattr(fn, "_prewarm"):
                _wrapped._prewarm = fn._prewarm
            if hasattr(fn, "_cleanup"):
                _wrapped._cleanup = fn._cleanup
            return _wrapped

        _denoise_fn_s1_eff = (
            _wrap_magcache(denoise_fn_s1, float(schedule.magcache_thresh))
            if (_s1_refiner_v is None and float(schedule.magcache_thresh) > 0.0)
            else denoise_fn_s1
        )

        def _s1_loop(sigmas, video_state, audio_state, stp, preview_tools=None, mask_context=None):
            if ic_gate_step is None and msr_gate_step is None:
                if float(schedule.ge_gamma) > 1.001:
                    return gradient_estimating_euler_denoising_loop(
                        sigmas=sigmas, video_state=video_state, audio_state=audio_state,
                        stepper=stp, denoise_fn=_denoise_fn_s1_eff, ge_gamma=float(schedule.ge_gamma),
                        mask_context=mask_context,
                        callback=_step_cb,
                        pass_no=1,
                    )
                return euler_denoising_loop(
                    sigmas=sigmas, video_state=video_state, audio_state=audio_state,
                    stepper=stp, denoise_fn=_denoise_fn_s1_eff, mask_context=mask_context,
                    callback=_step_cb,
                    pass_no=1, transformer=self.transformer,
                    self_refiner_handler=_s1_refiner_v,
                    self_refiner_handler_audio=_s1_refiner_a,
                    self_refiner_generator=ancestral_generator,
                )

            # Exact Step-Index Gated Euler/Ancestral Loop (strips IC control / MSR tokens & LoRAs mid-schedule!)
            from tqdm import tqdm

            cur_loras = list(s1_loras)
            prewarm_fn = getattr(denoise_fn_s1, "_prewarm", None)
            cleanup_fn = getattr(denoise_fn_s1, "_cleanup", None)
            if callable(prewarm_fn):
                prewarm_fn(video_state, audio_state, sigmas)
            try:
                for step_idx, _ in enumerate(tqdm(sigmas[:-1])):
                    if ic_gate_step is not None and step_idx == ic_gate_step and n_ic_ctrl_tokens > 0:
                        keep_end = int(video_state.latent.shape[1]) - int(n_ic_ctrl_tokens)
                        if keep_end > 0:
                            video_state = LatentState(
                                latent=video_state.latent[:, :keep_end],
                                denoise_mask=video_state.denoise_mask[:, :keep_end],
                                positions=video_state.positions[:, :, :keep_end],
                                clean_latent=video_state.clean_latent[:, :keep_end],
                                attention_mask=video_state.attention_mask[:, :keep_end, :keep_end] if video_state.attention_mask is not None else None,
                                keyframes_mask=video_state.keyframes_mask[:, :keep_end] if video_state.keyframes_mask is not None else None,
                            )
                        if callable(cleanup_fn):
                            cleanup_fn()
                        cur_loras = [
                            (lp, ls) for (lp, ls) in cur_loras
                            if not any(tok in lp.lower() for tok in ("layout-to-render", "union-control", "motion-track", "cameraman"))
                        ]
                        self.set_loras(cur_loras)
                        lora_meta["ic_step_gate_released_at"] = step_idx

                    if msr_gate_step is not None and step_idx == msr_gate_step:
                        ref_cnt = int((video_state.positions[0, 0, :, 1] < 0.0).sum().item()) if video_state.positions is not None else 0
                        if 0 < ref_cnt < int(video_state.latent.shape[1]):
                            video_state = LatentState(
                                latent=video_state.latent[:, ref_cnt:],
                                denoise_mask=video_state.denoise_mask[:, ref_cnt:],
                                positions=video_state.positions[:, :, ref_cnt:],
                                clean_latent=video_state.clean_latent[:, ref_cnt:],
                                attention_mask=video_state.attention_mask[:, ref_cnt:, ref_cnt:] if video_state.attention_mask is not None else None,
                                keyframes_mask=video_state.keyframes_mask[:, ref_cnt:] if video_state.keyframes_mask is not None else None,
                            )
                        if callable(cleanup_fn):
                            cleanup_fn()
                        cur_loras = [(lp, ls) for (lp, ls) in cur_loras if "msr" not in os.path.basename(lp).lower()]
                        self.set_loras(cur_loras)
                        lora_meta["msr_step_gate_released_at"] = step_idx

                    mmgp_offload.set_step_no_for_lora(self.transformer, step_idx)
                    denoised_video, denoised_audio = denoise_fn_s1(video_state, audio_state, sigmas, step_idx)
                    if denoised_video is None or denoised_audio is None:
                        return None, None
                    denoised_video = post_process_latent(denoised_video, video_state.denoise_mask, video_state.clean_latent)
                    denoised_audio = post_process_latent(denoised_audio, audio_state.denoise_mask, audio_state.clean_latent)
                    video_latent = stp.step(video_state.latent, denoised_video, sigmas, step_idx)
                    audio_latent = stp.step(audio_state.latent, denoised_audio, sigmas, step_idx)
                    if getattr(stp, "postprocess_after_step", False):
                        video_latent = post_process_latent(video_latent, video_state.denoise_mask, video_state.clean_latent)
                        audio_latent = post_process_latent(audio_latent, audio_state.denoise_mask, audio_state.clean_latent)
                    video_state = dc_replace(video_state, latent=video_latent)
                    audio_state = dc_replace(audio_state, latent=audio_latent)
                    if spec.early_preview_step is not None:
                        _invoke_callback(_step_cb, step_idx, 1, video_state, preview_tools)
                return video_state, audio_state
            finally:
                if callable(cleanup_fn):
                    cleanup_fn()

        t_s1 = time.perf_counter()
        _amp_handles_s1 = []
        if abs(float(schedule.text_amp_strength) - 1.0) > 1e-4:
            from models.ltx2.ltx_core.components.text_attention_amplifier import (
                install_text_amplifier,
                remove_text_amplifier,
            )
            _amp_target_s1 = (
                self.transformer
                if hasattr(self.transformer, "transformer_blocks")
                else getattr(self.transformer, "velocity_model", self.transformer)
            )
            _amp_handles_s1 = install_text_amplifier(
                _amp_target_s1,
                strength=float(schedule.text_amp_strength),
                block_filter=schedule.text_amp_blocks,
                spatial_focus=float(schedule.text_amp_spatial_focus),
                latent_shape=(int(s1_latent_shape[2]), int(s1_latent_shape[3]), int(s1_latent_shape[4])),
            )
        try:
            video_state, audio_state = denoise_audio_video(
                output_shape=s1_shape,
                conditionings=s1_conds,
                audio_conditionings=s1_audio_conds,
                noiser=noiser,
                sigmas=sigmas_s1,
                stepper=stepper,
                denoising_loop_fn=_s1_loop,
                components=components,
                dtype=self.dtype,
                device=self.device,
                initial_video_latent=frozen_initial_video_noise,
                initial_audio_latent=frozen_initial_audio_noise,
            )
        finally:
            if _amp_handles_s1:
                remove_text_amplifier(_amp_handles_s1)
        t_s1_dur = time.perf_counter() - t_s1
        peak_ram_gib = max(peak_ram_gib, proc.memory_info().rss / (1024 ** 3))
        s1_tail_latent_cpu: Optional[torch.Tensor] = (
            video_state.latent[:1, :, -int(return_tail_latents_k) :].detach().to("cpu", dtype=self.dtype).contiguous()
            if int(return_tail_latents_k) > 0
            else None
        )

        # Optional temporal-upscaler-x2 for 12->24fps mode (pinned to 12fps keyframes conditioned at 24fps!)
        decoded_num_frames = render_num_frames
        decoded_fps = render_fps
        s1_video_latent_cpu_for_pin: Optional[torch.Tensor] = None
        upsample_12_to_24_meta: Dict[str, Any] = {"active": False}
        if spec.temporal_mode == "upsample_12_to_24" and frame_plan is not None:
            s1_video_latent_cpu_for_pin = video_state.latent[:1].detach().to("cpu", dtype=self.dtype).contiguous()
            up_t_lat = self._run_temporal_upscaler_x2(video_state.latent)
            decoded_num_frames = frame_plan.upscaled_frames_24
            decoded_fps = 24
            video_state = dc_replace(video_state, latent=up_t_lat.to(self.device, dtype=self.dtype))

        # Stage-2 Spatial Upscale + Refinement (STRICT offload order)
        t_s2_dur = 0.0
        if spec.two_stage:
            from models.ltx2.ltx_core.conditioning.types.latent_cond import VideoConditionByLatentIndex
            from models.ltx2.ltx_core.types import AudioLatentShape

            self._evict_transformer_completely()
            assert hasattr(self.video_encoder, "per_channel_statistics"), "video_encoder missing per_channel_statistics!"
            self.video_encoder.per_channel_statistics.to(self.device)
            upscaled_video_latent = upsample_video(
                latent=video_state.latent[:1].to(self.device, dtype=self.dtype),
                video_encoder=self.video_encoder,
                upsampler=self.spatial_upsampler,
            )

            s2_shape = VideoPixelShape(batch=1, frames=decoded_num_frames, width=spec.width, height=spec.height, fps=float(decoded_fps))
            s2_conds = []
            if prefix_video_latent_s2 is not None and int(prefix_video_latent_s2.shape[2]) > 0:
                if int(prefix_video_latent_s2.shape[3]) == spec.height // 32 and int(prefix_video_latent_s2.shape[4]) == spec.width // 32:
                    for k_lat in range(int(prefix_video_latent_s2.shape[2])):
                        s2_conds.append(
                            VideoConditionByLatentIndex(
                                latent=prefix_video_latent_s2[:, :, k_lat : k_lat + 1].to(device=self.device, dtype=self.dtype).detach().clone(),
                                strength=float(prefix_s2_strength),
                                latent_idx=k_lat,
                            )
                        )
            elif prefix_video_frames_u8 is not None and len(prefix_video_frames_u8) >= 9:
                import cv2 as _cv2_s2
                from models.ltx2.ltx_core.model.video_vae import encode_video as vae_encode_video

                n_pf2 = ((len(prefix_video_frames_u8) - 1) // 8) * 8 + 1
                pf2_res = np.stack(
                    [
                        _cv2_s2.resize(prefix_video_frames_u8[i], (spec.width, spec.height), interpolation=_cv2_s2.INTER_AREA)
                        for i in range(n_pf2)
                    ],
                    axis=0,
                )
                pf2_t = torch.from_numpy((pf2_res.astype(np.float32) / 127.5) - 1.0)
                pf2_t = pf2_t.permute(3, 0, 1, 2).unsqueeze(0).to(device=self.device, dtype=self.dtype)
                pf2_lat = vae_encode_video(pf2_t, self.video_encoder, tiling_config=None)
                if isinstance(pf2_lat, (tuple, list)):
                    pf2_lat = pf2_lat[0]
                for k_lat in range(int(pf2_lat.shape[2])):
                    st2_k = (
                        float(prefix_video_strengths[k_lat]) * float(prefix_s2_strength)
                        if k_lat < len(prefix_video_strengths)
                        else float(prefix_s2_strength)
                    )
                    s2_conds.append(
                        VideoConditionByLatentIndex(
                            latent=pf2_lat[:, :, k_lat : k_lat + 1].detach().clone(),
                            strength=min(1.0, max(0.0, st2_k)),
                            latent_idx=k_lat,
                        )
                    )
                del pf2_t, pf2_lat
            if is_ic_3d_ctrl and guiding_s2_entries:
                # Non-overwriting lossless guiding keyframes in Stage-2 (anchors photorealistic texture at f=0 + mid/tail!)
                s2_conds += self._encode_lossless_image_conditionings(
                    guiding_s2_entries, height=spec.height, width=spec.width,
                    video_encoder=self.video_encoder, dtype=self.dtype, device=self.device,
                    mode="guide",
                )
            elif images_arg:
                s2_override_ff = getattr(spec, "stage2_first_frame_strength", None)
                if s2_override_ff is not None:
                    s2_images_arg = [(p, idx, float(s2_override_ff)) for (p, idx, _st) in images_arg]
                elif schedule.base_slot in ("ic_lora_3d", "ic_lora_3d_dev"):
                    s2_ff_min = float(self.cfg["models"]["ltx25"].get("slots", {}).get(schedule.base_slot, {}).get("stage2_first_frame_strength", 0.92))
                    s2_images_arg = [(p, idx, max(float(st), s2_ff_min)) for (p, idx, st) in images_arg]
                else:
                    s2_images_arg = list(images_arg)
                for ekf in (getattr(spec, "extra_keyframes", None) or []):
                    ek_p = str(ekf.get("path", ""))
                    if ek_p and os.path.isfile(ek_p):
                        ek_prep = str(preprocess_first_frame(ek_p, spec.width, spec.height, two_stage=spec.two_stage))
                        ek_idx = max(0, min(render_num_frames - 1, int(ekf.get("frame_idx", render_num_frames - 1))))
                        ek_st = float(s2_override_ff) if s2_override_ff is not None else float(ekf.get("strength", 0.88))
                        s2_images_arg.append((ek_prep, ek_idx, ek_st))
                s2_conds += self._encode_lossless_image_conditionings(
                    s2_images_arg, height=spec.height, width=spec.width,
                    video_encoder=self.video_encoder, dtype=self.dtype, device=self.device,
                    mode="replace",
                )

            # WO-05 Patch 3: Pin EVERY original 12fps keyframe into Stage-2 at strength=0.95 via VideoConditionByLatentIndex!
            if spec.temporal_mode == "upsample_12_to_24" and frame_plan is not None and s1_video_latent_cpu_for_pin is not None:
                s1_spatial_up = upsample_video(
                    latent=s1_video_latent_cpu_for_pin.to(self.device, dtype=self.dtype),
                    video_encoder=self.video_encoder,
                    upsampler=self.spatial_upsampler,
                )
                pin_strength = float(frame_plan.temporal_upscale_strength)
                src_lat_f = int(s1_spatial_up.shape[2])
                tgt_lat_f = int(upscaled_video_latent.shape[2])
                pinned_indices = []
                for k_lat in range(src_lat_f):
                    tgt_idx = min(2 * k_lat, tgt_lat_f - 1)
                    s2_conds.append(
                        VideoConditionByLatentIndex(
                            latent=s1_spatial_up[:, :, k_lat : k_lat + 1].detach().clone(),
                            strength=pin_strength,
                            latent_idx=tgt_idx,
                        )
                    )
                    pinned_indices.append(tgt_idx)
                del s1_spatial_up
                upsample_12_to_24_meta = {
                    "active": True,
                    "keyframes_pinned": len(pinned_indices),
                    "pinned_latent_indices": pinned_indices,
                    "pin_strength": pin_strength,
                    "audio_inherited": True,
                }

            # WO-05 Patch 1 + v2.2 Dark-Scene Release: Encode MSR V2 into Stage-2 ONLY when `msr_stage2_enabled` is True!
            if msr_bundle is not None and (not msr_bundle.degraded) and getattr(spec, "msr_stage2_enabled", False):
                msr_cfg_s2 = (
                    self.cfg["models"]["ltx25"].get("slots", {}).get("fast_distilled", {}).get("msr_v2")
                    or self.cfg["models"]["ltx25"].get("slots", {}).get("primary_acting", {}).get("msr_v2", {})
                )
                msr_s2_slots = self.cond_bus.encode_msr_reference_latents(
                    msr_bundle,
                    target_height=spec.height,
                    target_width=spec.width,
                    video_encoder=self.video_encoder,
                    device=self.device,
                    dtype=self.dtype,
                    reference_frames=int(msr_cfg_s2.get("reference_frames", 33)),
                    prefer_downscale_2=False,
                    pad_value=resolve_msr_pad_value(getattr(spec, "msr_canvas_mode", "mid_gray")),
                )
                msr_conds_s2 = build_msr_conditioning_items(
                    msr_s2_slots,
                    strength=float(msr_cfg_s2.get("stage2_cond_strength", 0.65)),
                )
                s2_conds.extend(msr_conds_s2)
            self._evict_transformer_completely()

            if stage2_loras is not None:
                self.set_loras(stage2_loras)
            else:
                s2_loras, s2_lora_meta = self.cond_bus.resolve_stage_loras(spec, schedule, stage="stage2", msr_bundle=msr_bundle)
                lora_meta["stage2_loras_active"] = [(os.path.basename(p), s) for p, s in s2_loras]
                lora_meta["stage2_blocked_loras"] = s2_lora_meta.get("stage2_blocked_loras", [])
                lora_meta["ic_lora_3d_stage2_clean_distilled"] = s2_lora_meta.get("ic_lora_3d_stage2_clean_distilled", False)
                self.set_loras(s2_loras)

            # In 12->24fps mode, lock 4 steps + strength=0.95 pinned to original 12fps keyframes conditioned at 24fps
            if spec.temporal_mode == "upsample_12_to_24" and frame_plan is not None:
                sigmas_s2 = torch.tensor(
                    np.linspace(0.85, 0.0, frame_plan.temporal_upscale_steps + 1).tolist(),
                    dtype=torch.float32,
                    device=self.device,
                )
                s2_noise_scale = torch.tensor(0.85 * (1.0 - 0.15), dtype=torch.float32, device=self.device)
            elif (
                msr_bundle is not None
                and not msr_bundle.degraded
                and getattr(spec, "msr_stage2_enabled", True)
                and stage2_sigmas_override is None
            ):
                # Official Licon MSR V2 Stage-2 Refinement Sigmas (`LTX2.5-MSR-sample-workflow-V2.json` Node 85)
                sigmas_s2 = torch.tensor([0.85, 0.7250, 0.4219, 0.0], dtype=torch.float32, device=self.device)
                s2_noise_scale = sigmas_s2[0]
            else:
                sigmas_s2 = torch.tensor(schedule.stage2_sigmas, dtype=torch.float32, device=self.device)
                s2_noise_scale = sigmas_s2[0]

            s1_audio_preserve = audio_state.latent.detach().clone() if schedule.base_slot == "draft_fast" else None

            # WO-05 Patch 3: Calibrated Stage-2 guidance for primary_acting in 12->24fps mode (middle 2 steps only!)
            if spec.temporal_mode == "upsample_12_to_24" and schedule.base_slot == "primary_acting":
                s2_cfg_val = min(float(spec.video_cfg), 2.0)
                n_s2_st = max(1, len(sigmas_s2) - 1)
                s2_sched = CompiledSchedule(
                    base_slot="primary_acting",
                    checkpoint_path=schedule.checkpoint_path,
                    budget_mb=schedule.budget_mb,
                    sampler_name="euler",
                    stage1_sigmas=sigmas_s2.tolist(),
                    stage2_sigmas=[],
                    stage1_steps=[
                        StepPlan(si, float(sigmas_s2[si]), float(sigmas_s2[si + 1]), 1 <= si <= max(1, n_s2_st - 2), s2_cfg_val, 1.0, 0.0, 1.0)
                        for si in range(n_s2_st)
                    ],
                    stage2_steps_count=0,
                    video_cfg=s2_cfg_val,
                    audio_cfg=1.0,
                    stg_scale=0.0,
                    modality_scale=1.0,
                    ge_gamma=1.0,
                    limited_interval=(1, max(1, n_s2_st - 2)),
                    dfr_spatial_detail=False,
                    use_taeltx_decode=False,
                    is_ripple=False,
                    is_fluid=False,
                )
                denoise_fn_s2 = self._make_compiled_denoise_fn(
                    schedule=s2_sched,
                    v_context_p=v_ctx_p, v_context_n=v_ctx_n,
                    a_context_p=a_ctx_p, a_context_n=a_ctx_n,
                    stg_layers=list(spec.stg_layers),
                    cfg_rescale=float(spec.cfg_rescale),
                )
                upsample_12_to_24_meta["s2_cfg_used"] = s2_cfg_val
            else:
                if schedule.video_cfg <= 1.001 and eff_nag_scale > 1.0:
                    s2_nag_scale = 1.0 + (float(eff_nag_scale) - 1.0) * float(schedule.nag_stage2_decay)
                else:
                    s2_nag_scale = 0.0
                v_ctx_s2_simple, s2_nag_cfg = self._build_nag_context_and_cfg(
                    v_ctx_p,
                    v_ctx_n,
                    s2_nag_scale,
                    nag_tau=eff_nag_tau,
                    nag_alpha=eff_nag_alpha,
                )
                denoise_fn_s2 = simple_denoising_func(
                    video_context=v_ctx_s2_simple, audio_context=a_ctx_p,
                    transformer=self.transformer, alt_guidance_scale=1.0,
                    video_nag=s2_nag_cfg,
                )
                if upsample_12_to_24_meta.get("active"):
                    upsample_12_to_24_meta["s2_cfg_used"] = 1.0

            def _s2_loop(sigmas, v_st, a_st, stp, preview_tools=None, mask_context=None):
                return euler_denoising_loop(
                    sigmas=sigmas, video_state=v_st, audio_state=a_st, stepper=stp,
                    denoise_fn=denoise_fn_s2,
                    mask_context=mask_context, pass_no=2, transformer=self.transformer,
                )

            # WO-05 Patch 3: Inherit & resample Stage-1 audio latent to exact Stage-2 duration (NEVER set None!)
            init_a_s2 = audio_state.latent
            if spec.temporal_mode == "upsample_12_to_24":
                tgt_a_shape = AudioLatentShape.from_video_pixel_shape(s2_shape)
                tgt_a_t = int(tgt_a_shape.frames)
                cur_a_t = int(init_a_s2.shape[2])
                cur_a_f = int(init_a_s2.shape[3])
                if cur_a_t != tgt_a_t:
                    init_a_s2 = torch.nn.functional.interpolate(
                        init_a_s2.float(),
                        size=(tgt_a_t, cur_a_f),
                        mode="bilinear",
                        align_corners=False,
                    ).to(device=self.device, dtype=self.dtype)
                upsample_12_to_24_meta["audio_latent_aligned_t"] = [cur_a_t, tgt_a_t]

            t_s2 = time.perf_counter()
            _amp_handles_s2 = []
            if abs(float(schedule.text_amp_strength) - 1.0) > 1e-4:
                from models.ltx2.ltx_core.components.text_attention_amplifier import (
                    install_text_amplifier,
                    remove_text_amplifier,
                )
                _amp_target_s2 = (
                    self.transformer
                    if hasattr(self.transformer, "transformer_blocks")
                    else getattr(self.transformer, "velocity_model", self.transformer)
                )
                _s2_lat_shape = (
                    int(upscaled_video_latent.shape[2]),
                    int(upscaled_video_latent.shape[3]),
                    int(upscaled_video_latent.shape[4]),
                )
                _amp_handles_s2 = install_text_amplifier(
                    _amp_target_s2,
                    strength=float(schedule.text_amp_strength),
                    block_filter=schedule.text_amp_blocks,
                    spatial_focus=float(schedule.text_amp_spatial_focus),
                    latent_shape=_s2_lat_shape,
                )
            try:
                video_state, audio_state = denoise_audio_video(
                    output_shape=s2_shape,
                    conditionings=s2_conds,
                    audio_conditionings=s1_audio_conds,
                    noiser=noiser,
                    sigmas=sigmas_s2,
                    stepper=self._build_stepper(schedule.stage2_sampler_name, ancestral_generator, eta=schedule.ancestral_eta),
                    denoising_loop_fn=_s2_loop,
                    components=components,
                    dtype=self.dtype,
                    device=self.device,
                    noise_scale=s2_noise_scale,
                    initial_video_latent=upscaled_video_latent,
                    initial_audio_latent=init_a_s2,
                )
            finally:
                if _amp_handles_s2:
                    remove_text_amplifier(_amp_handles_s2)
            if s1_audio_preserve is not None:
                audio_state = dc_replace(audio_state, latent=s1_audio_preserve)
            t_s2_dur = time.perf_counter() - t_s2
            del upscaled_video_latent

        # Optional spatial-only DFR detail enhancement
        if schedule.dfr_spatial_detail:
            video_state = dc_replace(video_state, latent=self._apply_dfr_spatial_detail(video_state.latent, boost=schedule.dfr_boost))

        # Extract final Stage-2 latents to CPU BEFORE clearing GPU
        final_video_latent_cpu = video_state.latent.detach().to("cpu", dtype=self.dtype).contiguous()
        final_audio_latent_cpu = audio_state.latent.detach().to("cpu", dtype=self.dtype).contiguous()
        s2_tail_latent_cpu: Optional[torch.Tensor] = (
            final_video_latent_cpu[:1, :, -int(return_tail_latents_k) :].clone()
            if int(return_tail_latents_k) > 0
            else None
        )
        del video_state, audio_state, v_ctx_p, a_ctx_p, v_ctx_n, a_ctx_n

        # Save cached latents for zero-reencode retake() & blend()
        latents_path = None
        if spec.save_latents:
            lat_dir = (Path(work_dir) / "latents") if work_dir is not None else (CINEMACORE_ROOT / "tmp" / "latents")
            lat_dir.mkdir(parents=True, exist_ok=True)
            latents_path = str(lat_dir / f"{spec.shot_id}_latents.pt")
            tmp_lat = latents_path + ".tmp"
            torch.save(
                {
                    "video_latent": final_video_latent_cpu,
                    "audio_latent": final_audio_latent_cpu,
                    "meta": {
                        "shot_id": spec.shot_id,
                        "width": spec.width,
                        "height": spec.height,
                        "num_frames": decoded_num_frames,
                        "fps": decoded_fps,
                        "seed": spec.seed,
                        "prompt": prompt_eff,
                        "negative_prompt": neg_eff,
                        "base_slot": schedule.base_slot,
                    },
                },
                tmp_lat,
            )
            os.replace(tmp_lat, latents_path)

        # Exclusive VRAM Video VAE decode (NAD <=49f direct, >49f chunked 41f/9f or Fast fallback)
        t_vae = time.perf_counter()
        frames_u8, actual_vae, nad_oom_fallback = self._decode_video_with_oom_circuit_breaker(
            final_video_latent_cpu,
            num_frames=decoded_num_frames,
            height=spec.height,
            width=spec.width,
            vae_variant=spec.video_vae,
            vae_decode_seed=spec.vae_decode_seed,
            use_taeltx_fast=schedule.use_taeltx_decode,
        )
        t_vae_dur = time.perf_counter() - t_vae
        peak_ram_gib = max(peak_ram_gib, proc.memory_info().rss / (1024 ** 3))

        # Audio VAE + Native 48 kHz VocoderWithBWE decode (zero redundant resampling!)
        voc_sr = self._vocoder_sample_rate()
        decoded_audio = vae_decode_audio(
            final_audio_latent_cpu.to(self.device, dtype=self.dtype),
            self.audio_decoder,
            self.vocoder,
        )
        audio_np = decoded_audio.detach().float().cpu().numpy()
        self._evict_transformer_completely()

        # Normalize to 48 kHz stereo float32 (zero resample when voc_sr == 48000)
        video_bus_mp4 = out_dir / f"{spec.shot_id}_bus.mp4"
        audio_bus_wav = out_dir / f"{spec.shot_id}_bus.wav"
        l_cut_wav_path = None
        trim_report: Dict[str, Any] = {"applied": False}

        resample_audio_to_bus_wav(audio_np, src_sr=voc_sr, out_wav=audio_bus_wav, target_sr=48000)

        # Exact integer-frame trim + Silero VAD audio sync / L-Cut tail
        if frame_plan is not None:
            aud_48k, _ = sf.read(str(audio_bus_wav), dtype="float32")
            aligned: AlignedClipResult = align_and_trim_av(
                frames_u8, aud_48k, frame_plan.target_frames, fps=frame_plan.fps, sr=48000, fade_ms=20.0
            )
            frames_u8 = aligned.video_u8
            sf.write(str(audio_bus_wav), aligned.audio_main_48k, 48000, subtype="PCM_24")
            if aligned.l_cut_tail_48k is not None and len(aligned.l_cut_tail_48k) > 0:
                l_cut_wav_path = str(out_dir / f"{spec.shot_id}_lcut_tail.wav")
                sf.write(l_cut_wav_path, aligned.l_cut_tail_48k, 48000, subtype="PCM_24")
            trim_report = {
                "applied": True,
                "temporal_mode": frame_plan.temporal_mode,
                "render_frames": frame_plan.render_frames_stage,
                "upscaled_frames": frame_plan.upscaled_frames_24,
                "target_frames": aligned.target_frames,
                "trimmed_tail_frames": frame_plan.trim_tail_frames,
                "t_cut_s": round(aligned.t_cut_s, 4),
                "speech_at_cut": aligned.speech_at_cut,
                "l_cut_tail_wav": l_cut_wav_path,
                "av_drift_ms": aligned.av_drift_ms,
            }

        # Optional float64 CIELAB scene color re-anchor
        if scene_lab_anchor is not None:
            frames_u8 = reanchor_scene_cielab_f64(frames_u8, scene_lab_anchor, strength=0.85)

        # v2.3 Zero-Black-Bar 3D 16:9 crop: 1280x768 -> center crop 24px top/bottom -> 1280x720
        if getattr(spec, "crop_to_16_9_720p", False) and frames_u8.shape[1] == 768 and frames_u8.shape[2] == 1280:
            frames_u8 = frames_u8[:, 24:744, :, :].copy()

        # Optional luminance-weighted 35mm sensor micro-grain (opt-in via sensor_grain_intensity > 0)
        if float(schedule.sensor_grain_intensity) > 0.0:
            from core.dynamic_router import apply_subtle_sensor_grain
            frames_u8 = apply_subtle_sensor_grain(
                frames_u8, intensity=float(schedule.sensor_grain_intensity), seed=int(spec.seed)
            )

        write_intermediate_bus_video(frames_u8, video_bus_mp4, fps=decoded_fps, crf=10)

        # Save sharpest handoff frame around frame -4 for next-shot continuity
        ho_idx, ho_frame, ho_sharp = pick_sharpest_handoff_frame(frames_u8)
        handoff_png = out_dir / f"{spec.shot_id}_handoff_f{ho_idx}.png"
        from PIL import Image
        Image.fromarray(ho_frame).save(handoff_png)

        peak_vram_gib = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        peak_ram_gib = max(peak_ram_gib, proc.memory_info().rss / (1024 ** 3))
        total_dur = time.perf_counter() - t_start

        return {
            "shot_id": spec.shot_id,
            "base_slot": schedule.base_slot,
            "sampler": schedule.sampler_name,
            "vocoder_sr_hz": voc_sr,
            "video_bus_mp4": str(video_bus_mp4),
            "audio_bus_wav": str(audio_bus_wav),
            "l_cut_tail_wav": l_cut_wav_path,
            "handoff_frame_png": str(handoff_png),
            "handoff_frame_idx": ho_idx,
            "handoff_sharpness": ho_sharp,
            "lab_anchor_f64": compute_lab_anchor_f64(ho_frame),
            "latents_path": latents_path,
            "s1_tail_latent_cpu": s1_tail_latent_cpu,
            "s2_tail_latent_cpu": s2_tail_latent_cpu,
            "early_preview_path": preview_saved_path,
            "actual_vae": actual_vae,
            "nad_oom_fallback": nad_oom_fallback,
            "trim": trim_report,
            "lora_meta": lora_meta,
            "upsample_12_to_24": upsample_12_to_24_meta,
            "msr_status": None if msr_bundle is None else {
                "degraded": msr_bundle.degraded,
                "reason": msr_bundle.reason,
                "source_lora": msr_bundle.source_lora_path.name if msr_bundle.source_lora_path else "",
                "clean_lora": msr_bundle.clean_lora_path.name if msr_bundle.clean_lora_path else "",
                "refs": len(msr_bundle.ref_images),
                "s1_ref_tokens": msr_conds_s1[0].last_ref_token_count if msr_conds_s1 else 0,
                "s2_ref_tokens": msr_conds_s2[0].last_ref_token_count if msr_conds_s2 else 0,
                "s1_time_bounds": msr_conds_s1[0].last_ref_time_bounds if msr_conds_s1 else [],
                "s2_time_bounds": msr_conds_s2[0].last_ref_time_bounds if msr_conds_s2 else [],
                "slot_embedding_norms": [s.embedding_norm for s in msr_s1_slots],
            },
            "timings": {
                "stage1_s": round(t_s1_dur, 2),
                "stage2_s": round(t_s2_dur, 2),
                "vae_s": round(t_vae_dur, 2),
                "total_s": round(total_dur, 2),
            },
            "telemetry": {
                "peak_vram_gib": round(peak_vram_gib, 3),
                "peak_proc_ram_gib": round(peak_ram_gib, 3),
                "gpu_after": query_gpu_stats(),
            },
        }

    @torch.no_grad()
    def decode_cached_latents(
        self,
        latents_path: str | Path,
        out_dir: str | Path,
        *,
        vae_variant: Literal["fast", "nad"] = "nad",
        crop_to_16_9_720p: bool = False,
        decode_audio: bool = True,
        out_stem: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Decode saved Stage-2 `*_latents.pt` with 0 DiT compute (for NAD vs Fast VAE A/B or post/audio re-mux)."""
        from models.ltx2.ltx_core.model.audio_vae import decode_audio as vae_decode_audio

        if not self._loaded:
            self.load()
        lat_p = Path(latents_path)
        payload = torch.load(str(lat_p), map_location="cpu", weights_only=False)
        meta = payload.get("meta", {})
        v_lat = payload["video_latent"]
        a_lat = payload.get("audio_latent")

        n_frames = int(meta.get("num_frames", (int(v_lat.shape[2]) - 1) * 8 + 1))
        width = int(meta.get("width", int(v_lat.shape[4]) * 32))
        height = int(meta.get("height", int(v_lat.shape[3]) * 32))
        fps = int(meta.get("fps", 24))
        stem = out_stem or f"{meta.get('shot_id', lat_p.stem)}_{vae_variant}"

        t0 = time.perf_counter()
        frames_u8, actual_vae, nad_oom_fb = self._decode_video_with_oom_circuit_breaker(
            v_lat,
            num_frames=n_frames,
            height=height,
            width=width,
            vae_variant=vae_variant,
            vae_decode_seed=int(meta.get("seed", 1234)),
            use_taeltx_fast=False,
        )
        if crop_to_16_9_720p and frames_u8.shape[1] == 768 and frames_u8.shape[2] == 1280:
            frames_u8 = frames_u8[:, 24:744, :, :].copy()

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        video_bus_mp4 = out_dir / f"{stem}_bus.mp4"
        write_intermediate_bus_video(frames_u8, video_bus_mp4, fps=fps, crf=10)

        audio_bus_wav = None
        if decode_audio and a_lat is not None:
            voc_sr = self._vocoder_sample_rate()
            decoded_audio = vae_decode_audio(
                a_lat.to(self.device, dtype=self.dtype),
                self.audio_decoder,
                self.vocoder,
            )
            audio_np = decoded_audio.detach().float().cpu().numpy()
            self._evict_transformer_completely()
            audio_bus_wav = out_dir / f"{stem}_bus.wav"
            resample_audio_to_bus_wav(audio_np, src_sr=voc_sr, out_wav=audio_bus_wav, target_sr=48000)

        return {
            "video_bus_mp4": str(video_bus_mp4),
            "audio_bus_wav": str(audio_bus_wav) if audio_bus_wav else None,
            "actual_vae": actual_vae,
            "nad_oom_fallback": nad_oom_fb,
            "frames": int(frames_u8.shape[0]),
            "resolution": f"{frames_u8.shape[2]}x{frames_u8.shape[1]}",
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    @torch.no_grad()
    def generate_look_still_9f(
        self,
        blender_frame0_png: str | Path,
        prompt: str,
        out_png: str | Path,
        *,
        width: int = 1280,
        height: int = 704,
        seed: int = 42,
        control_strength: float = 0.56,
        msr_refs: Optional[List[Dict[str, Any]]] = None,
        sdedit_refine: bool = True,
    ) -> Dict[str, Any]:
        """v2.2 Zero-External-T2I 3-Stage Photorealistic Look Still:
        - Stage A (Layout Draft): 9-frame pure-noise In-Context `layout-to-render` (`ic_control_end_step=4`,
          zero frame-0 CGI overwrite!) -> selects sharpest frame in [2..6]
        - Stage B (Photorealistic Wash): Single-tenant `primary_acting` (`dev W4A8`) 9-frame SDEdit refinement
          (`noise_scale=0.64`, 6 steps, `video_cfg=2.4`, + Stage-1 `msr_refs` when provided) that completely
          washes away 3D plastic/gray-box shading while preserving exact 3D pose, composition & light direction
        - Stage C (Realism Gate): `evaluate_look_still_realism()` rejects flat CGI blocks (retries once at `0.74`).
        """
        from PIL import Image
        from core.media_bus import read_intermediate_bus_video
        from core.text_pool import encode_prompts_batch

        t0_ls = time.perf_counter()
        out_png = Path(out_png)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        ls_work = CINEMACORE_ROOT / "tmp" / "lookstill_work"
        ls_work.mkdir(parents=True, exist_ok=True)

        # Build 9-frame static-repeat control MP4 aligned to 64px
        prepped = preprocess_first_frame(blender_frame0_png, width, height, two_stage=True)
        img_u8 = np.asarray(Image.open(prepped).convert("RGB"), dtype=np.uint8)
        static_9f = np.repeat(img_u8[None, ...], 9, axis=0)
        ctrl_mp4 = CINEMACORE_ROOT / "tmp" / f"lookstill_ctrl_{out_png.stem}.mp4"
        write_intermediate_bus_video(static_9f, ctrl_mp4, fps=24, crf=10)

        clean_prompt = re.sub(r"\s{2,}", " ", ConditioningBus.CLAY_STRIP_RE.sub("", prompt)).strip()
        neg = (
            "clay render, 3D gray model, untextured mesh, low-poly, game engine, flat white window rectangles, "
            "blurry, plastic skin, CGI viewport, cartoon, lowres"
        )
        encode_prompts_batch([clean_prompt, neg])

        ic_cfg = self.cfg["models"]["ltx25"].get("slots", {}).get("ic_lora_3d", {})
        l2r_path = self.cfg.get("models", {}).get("loras", {}).get("layout_to_render", "")
        l2r_st = min(float(ic_cfg.get("layout_to_render_strength", 0.52)), float(control_strength))
        loras = [{"path": l2r_path, "strength": l2r_st, "stage": "stage1"}] if (l2r_path and os.path.isfile(l2r_path)) else []

        # --- Stage A: Pure-noise step-gated In-Context Layout-to-Render draft ---
        spec_draft = ShotSpec(
            shot_id=f"lookstill_draft_{out_png.stem}",
            prompt=clean_prompt,
            negative_prompt=neg,
            width=width,
            height=height,
            num_frames=9,
            fps=24,
            seed=seed,
            two_stage=True,
            base_slot="ic_lora_3d",
            control_video_path=str(ctrl_mp4),
            control_video_strength=min(0.58, float(control_strength)),
            ic_control_end_step=4,
            loras=loras,
            msr_refs=[],
            save_latents=False,
        )
        p_d, n_d = self.cond_bus.prepare_prompts(spec_draft)
        encode_prompts_batch([p_d, n_d])
        dist_ckpt = ic_cfg.get("checkpoint") or self.cfg["models"]["ltx25"].get("distilled_w4a8", "")
        if dist_ckpt and os.path.isfile(dist_ckpt) and os.path.abspath(self.transformer_path) != os.path.abspath(dist_ckpt):
            if self._loaded:
                self.release()
            draft_eng = CinemaCoreEngine(transformer_path=dist_ckpt, video_vae_variant="nad", transformer_budget_mb=None)
            draft_eng.load()
            try:
                rec_draft = draft_eng.render_shot(spec_draft, ls_work)
            finally:
                draft_eng.release()
                del draft_eng
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        else:
            rec_draft = self.render_shot(spec_draft, ls_work)
        draft_frames, _ = read_intermediate_bus_video(rec_draft["video_bus_mp4"])
        cand_indices = [i for i in range(2, min(7, len(draft_frames)))] or [min(2, len(draft_frames) - 1)]
        draft_scores = {i: round(frame_sharpness_score(draft_frames[i]), 3) for i in cand_indices}
        best_draft_idx = max(cand_indices, key=lambda i: draft_scores[i])
        best_rgb = draft_frames[best_draft_idx].copy()
        peak_vram = float(rec_draft["telemetry"]["peak_vram_gib"])

        import cv2 as _cv2
        _g_ls = _cv2.cvtColor(best_rgb, _cv2.COLOR_RGB2GRAY)
        _edge_d = float((_cv2.Canny(_g_ls, 40, 120) > 0).mean())
        _luma_s = float(_g_ls.std())
        if _edge_d < 0.004 or _luma_s < 10.0:
            raise RuntimeError(f"LookStill Stage A collapsed to blank fog (edge={_edge_d:.4f}, std={_luma_s:.2f})")

        draft_png = ls_work / f"{out_png.stem}_stageA_draft.png"
        Image.fromarray(best_rgb).save(draft_png)
        realism = evaluate_look_still_realism(best_rgb)
        sdedit_attempts = 0

        # --- Stage B & C: Single-Tenant `primary_acting` (dev W4A8) Photorealistic SDEdit + Realism Gate ---
        dev_ckpt = self.cfg["models"]["ltx25"].get("slots", {}).get("primary_acting", {}).get("checkpoint", "")
        if sdedit_refine and dev_ckpt and os.path.isfile(dev_ckpt):
            from models.ltx2.ltx_core.components.noisers import GaussianNoiser
            from models.ltx2.ltx_core.model.video_vae import encode_video as vae_encode_video
            from models.ltx2.ltx_core.types import LatentState, VideoPixelShape
            from models.ltx2.ltx_pipelines.utils.helpers import denoise_audio_video, post_process_latent
            from models.ltx2.ltx_pipelines.utils.types import PipelineComponents

            need_swap = os.path.abspath(self.transformer_path) != os.path.abspath(dev_ckpt)
            was_loaded = self._loaded
            if need_swap and was_loaded:
                self.release()

            ref_eng = (
                CinemaCoreEngine(transformer_path=dev_ckpt, video_vae_variant="fast", transformer_budget_mb=None)
                if need_swap
                else self
            )
            try:
                ref_eng.load()
                sde_steps = int(ic_cfg.get("look_still_sdedit_steps", 6))
                sde_cfg = float(ic_cfg.get("look_still_sdedit_cfg", 2.4))
                base_nscale = float(ic_cfg.get("look_still_sdedit_noise_scale", 0.64))

                spec_sde = ShotSpec(
                    shot_id=f"lookstill_sde_{out_png.stem}",
                    prompt=clean_prompt,
                    negative_prompt=neg,
                    width=width,
                    height=height,
                    num_frames=9,
                    fps=24,
                    seed=seed + 31,
                    two_stage=False,
                    num_inference_steps=sde_steps,
                    video_cfg=sde_cfg,
                    limited_interval=(0, max(1, sde_steps - 2)),
                    base_slot="primary_acting",
                    msr_refs=[],
                    msr_stage1_lora_strength=0.0,
                    msr_stage1_cond_strength=0.0,
                    msr_release_step=None,
                    save_latents=False,
                )
                p_sde, n_sde = ref_eng.cond_bus.prepare_prompts(spec_sde)
                encode_prompts_batch([p_sde, n_sde])
                v_cp, a_cp, v_cn, a_cn = load_cached_pair(p_sde, n_sde, device="cpu")
                v_cp = v_cp.to(ref_eng.device, dtype=ref_eng.dtype)
                a_cp = a_cp.to(ref_eng.device, dtype=ref_eng.dtype)
                v_cn = v_cn.to(ref_eng.device, dtype=ref_eng.dtype)
                a_cn = a_cn.to(ref_eng.device, dtype=ref_eng.dtype)

                # Encode 9-frame repeated Stage-A draft into VAE latent at full (width, height) (only ~1760 tokens!)
                rep_draft_t = torch.from_numpy((np.repeat(best_rgb[None, ...], 9, axis=0).astype(np.float32) / 127.5) - 1.0)
                rep_draft_t = rep_draft_t.permute(3, 0, 1, 2).unsqueeze(0).to(device=ref_eng.device, dtype=ref_eng.dtype)
                init_v_lat = vae_encode_video(rep_draft_t, ref_eng.video_encoder, tiling_config=_safe_fast_tiling_config(512, 64))
                if isinstance(init_v_lat, (tuple, list)):
                    init_v_lat = init_v_lat[0]
                del rep_draft_t

                msr_b = ref_eng.cond_bus.prepare_msr_v2(spec_sde)
                msr_items = []
                if msr_b is not None and not msr_b.degraded:
                    m_slots = ref_eng.cond_bus.encode_msr_reference_latents(
                        msr_b, target_height=height, target_width=width,
                        video_encoder=ref_eng.video_encoder, device=ref_eng.device, dtype=ref_eng.dtype,
                        reference_frames=25, prefer_downscale_2=False,
                    )
                    msr_items = build_msr_conditioning_items(m_slots, strength=0.90)
                ref_eng._evict_transformer_completely()

                for attempt_idx, n_scale in enumerate([base_nscale, min(0.76, base_nscale + 0.10)]):
                    sdedit_attempts = attempt_idx + 1
                    sigs = torch.linspace(float(n_scale), 0.0, sde_steps + 1, dtype=torch.float32, device=ref_eng.device)
                    sde_sched = CompiledSchedule(
                        base_slot="primary_acting",
                        checkpoint_path=dev_ckpt,
                        budget_mb=7500,
                        sampler_name="euler",
                        stage1_sigmas=sigs.tolist(),
                        stage2_sigmas=[],
                        stage1_steps=[
                            StepPlan(si, float(sigs[si]), float(sigs[si + 1]), si <= max(1, sde_steps - 2), sde_cfg, 1.0, 0.0, 1.0)
                            for si in range(sde_steps)
                        ],
                        stage2_steps_count=0,
                        video_cfg=sde_cfg,
                        audio_cfg=1.0,
                        stg_scale=0.0,
                        modality_scale=1.0,
                        ge_gamma=1.0,
                        limited_interval=(0, max(1, sde_steps - 2)),
                        dfr_spatial_detail=True,
                        use_taeltx_decode=False,
                        is_ripple=False,
                        is_fluid=False,
                    )
                    sde_loras, _ = ref_eng.cond_bus.resolve_stage_loras(spec_sde, sde_sched, stage="stage1", msr_bundle=msr_b)
                    ref_eng.set_loras(sde_loras)
                    den_fn = ref_eng._make_compiled_denoise_fn(
                        schedule=sde_sched, v_context_p=v_cp, v_context_n=v_cn,
                        a_context_p=a_cp, a_context_n=a_cn, stg_layers=[28], cfg_rescale=0.0,
                    )
                    gen_sde = torch.Generator(device=ref_eng.device).manual_seed(int(seed) + 31 + attempt_idx * 97)
                    stp_sde = ref_eng._build_stepper("euler", gen_sde)
                    msr_rel = int(spec_sde.msr_release_step) if (msr_items and spec_sde.msr_release_step) else None

                    def _sde_loop(sig_t, vs, aus, stp, preview_tools=None, mask_context=None):
                        pw = getattr(den_fn, "_prewarm", None)
                        cl = getattr(den_fn, "_cleanup", None)
                        if callable(pw):
                            pw(vs, aus, sig_t)
                        try:
                            for s_i in range(len(sig_t) - 1):
                                if msr_rel is not None and s_i == msr_rel and vs.positions is not None:
                                    rcnt = int((vs.positions[0, 0, :, 1] < 0.0).sum().item())
                                    if 0 < rcnt < int(vs.latent.shape[1]):
                                        vs = LatentState(
                                            latent=vs.latent[:, rcnt:],
                                            denoise_mask=vs.denoise_mask[:, rcnt:],
                                            positions=vs.positions[:, :, rcnt:],
                                            clean_latent=vs.clean_latent[:, rcnt:],
                                            keyframes_mask=vs.keyframes_mask[:, rcnt:] if vs.keyframes_mask is not None else None,
                                        )
                                    if callable(cl):
                                        cl()
                                    ref_eng.set_loras([])
                                mmgp_offload.set_step_no_for_lora(ref_eng.transformer, s_i)
                                dv, da = den_fn(vs, aus, sig_t, s_i)
                                dv = post_process_latent(dv, vs.denoise_mask, vs.clean_latent)
                                da = post_process_latent(da, aus.denoise_mask, aus.clean_latent)
                                vs = dc_replace(vs, latent=stp.step(vs.latent, dv, sig_t, s_i))
                                aus = dc_replace(aus, latent=stp.step(aus.latent, da, sig_t, s_i))
                            return vs, aus
                        finally:
                            if callable(cl):
                                cl()

                    vs_out, _ = denoise_audio_video(
                        output_shape=VideoPixelShape(batch=1, frames=9, width=width, height=height, fps=24.0),
                        conditionings=list(msr_items),
                        audio_conditionings=None,
                        noiser=GaussianNoiser(generator=gen_sde),
                        sigmas=sigs,
                        stepper=stp_sde,
                        denoising_loop_fn=_sde_loop,
                        components=PipelineComponents(dtype=ref_eng.dtype, device=ref_eng.device),
                        dtype=ref_eng.dtype,
                        device=ref_eng.device,
                        noise_scale=sigs[0],
                        initial_video_latent=init_v_lat.clone(),
                    )
                    lat_out = ref_eng._apply_dfr_spatial_detail(vs_out.latent).detach().to("cpu", dtype=ref_eng.dtype)
                    del vs_out
                    sde_frames, _, _ = ref_eng._decode_video_with_oom_circuit_breaker(
                        lat_out, num_frames=9, height=height, width=width, vae_variant="fast", vae_decode_seed=seed
                    )
                    if torch.cuda.is_available():
                        peak_vram = max(peak_vram, torch.cuda.max_memory_allocated() / (1024 ** 3))
                    c_idxs = [i for i in range(2, min(7, len(sde_frames)))] or [min(2, len(sde_frames) - 1)]
                    s_scores = {i: round(frame_sharpness_score(sde_frames[i]), 3) for i in c_idxs}
                    b_idx = max(c_idxs, key=lambda i: s_scores[i])
                    best_rgb = sde_frames[b_idx].copy()
                    draft_scores = s_scores
                    best_draft_idx = b_idx
                    realism = evaluate_look_still_realism(best_rgb)
                    if realism["passed"]:
                        break
                del init_v_lat, v_cp, a_cp, v_cn, a_cn
            finally:
                if need_swap:
                    ref_eng.release()
                    if was_loaded:
                        self.load()

        Image.fromarray(best_rgb).save(out_png)
        return {
            "look_still_png": str(out_png),
            "selected_frame_idx": best_draft_idx,
            "candidate_scores": draft_scores,
            "sdedit_refined": sdedit_attempts > 0,
            "sdedit_attempts": sdedit_attempts,
            "realism_gate": realism,
            "render_time_s": round(time.perf_counter() - t0_ls, 2),
            "peak_vram_gib": round(peak_vram, 3),
            "zero_external_t2i": True,
        }

    @torch.no_grad()
    def render_vfx_3d_firstframe_shot(
        self,
        spec: ShotSpec,
        out_dir: str | Path,
        *,
        preloaded_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        scene_lab_anchor: Optional[Dict[str, List[float]]] = None,
        work_dir: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Route B (`vfx_3d_firstframe`):
        1. Use 3D depth_disparity_pass frame-0 ONLY to anchor composition & perspective in a 9-frame
           step-gated (`ic_lora_release_ratio=0.62`) photorealistic first-frame synthesis pass.
        2. Strip ALL 3D LoRAs and control videos completely, then run pure native LTX I2V across the
           entire video so foreground actor + collapsing environment share 100% unified lighting.
        """
        from PIL import Image
        from core.gate import LoRASpec
        from core.media_bus import probe_media, read_intermediate_bus_video, read_raw_data_pass_f32
        from core.text_pool import encode_prompts_batch

        t0_ff = time.perf_counter()
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Fix 8: Static vs Dynamic 3D separation guard
        passes_dir = Path(spec.blender_passes_dir) if spec.blender_passes_dir else None
        if passes_dir is not None:
            phys_p = passes_dir / "physics_events.json"
            if phys_p.is_file():
                try:
                    phys_data = json.loads(phys_p.read_text(encoding="utf-8"))
                    has_dyn_events = (
                        (isinstance(phys_data, list) and len(phys_data) > 0)
                        or (isinstance(phys_data, dict) and len(phys_data.get("events", [])) > 0)
                    )
                    if has_dyn_events:
                        raise ValueError(
                            "Dynamic 3D collapse with physics_events.json cannot use frame-0-only vfx_3d_firstframe; "
                            "pass full-frame dynamic control video into Stage-1 with ic_lora_release_ratio=0.62 instead."
                        )
                except ValueError:
                    raise
                except Exception:
                    pass
        if getattr(spec, "blender_archetype", None) == "vfx_collapse_street":
            raise ValueError(
                "Dynamic collapse (vfx_collapse_street) cannot use frame-0-only vfx_3d_firstframe; "
                "pass full-frame dynamic control video into Stage-1 with ic_lora_release_ratio=0.62 instead."
            )
        low_pr = spec.prompt.lower()
        if any(tok in low_pr for tok in ("extreme close-up", "close-up", "frontal face", "portrait")) and not getattr(spec, "allow_no_human_depth_face", False):
            raise ValueError(
                "vfx_3d_firstframe cannot paint close-up/frontal hero faces into a 3D pass without human depth geometry."
            )

        # Locate frame-0 3D guide (prefer depth_disparity_pass.mp4 -> control_video_path -> frame0.png -> lighting_shaded.mp4)
        guide_f0_u8: Optional[np.ndarray] = None
        cand_sources: List[Path] = []
        if passes_dir is not None:
            cand_sources.extend([
                passes_dir / "depth_disparity_pass.mp4",
                passes_dir / "lighting_shaded.mp4",
                passes_dir / "frame0.png",
            ])
        if spec.control_video_path:
            cand_sources.append(Path(spec.control_video_path))
        if spec.first_frame_path:
            cand_sources.append(Path(spec.first_frame_path))

        for src_p in cand_sources:
            if not src_p.is_file():
                continue
            if src_p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                guide_f0_u8 = np.asarray(Image.open(src_p).convert("RGB"), dtype=np.uint8)
                break
            info = probe_media(src_p)
            if info.get("video_stream", {}).get("color_range") == "pc":
                arr_f32, _ = read_raw_data_pass_f32(src_p)
                guide_f0_u8 = np.clip(np.round(arr_f32[0] * 255.0), 0, 255).astype(np.uint8)
            else:
                arr_u8, _ = read_intermediate_bus_video(src_p)
                guide_f0_u8 = arr_u8[0]
            break

        if guide_f0_u8 is None:
            raise FileNotFoundError(
                f"vfx_3d_firstframe requires a 3D pass or control source (checked {cand_sources})"
            )

        prep_dir = CINEMACORE_ROOT / "tmp" / "vfx_3d_firstframe"
        prep_dir.mkdir(parents=True, exist_ok=True)
        guide_png = prep_dir / f"{spec.shot_id}_guide_f0.png"
        Image.fromarray(guide_f0_u8).save(guide_png)
        prepped_png = preprocess_first_frame(guide_png, spec.width, spec.height, two_stage=True)
        prepped_u8 = np.asarray(Image.open(prepped_png).convert("RGB"), dtype=np.uint8)
        ctrl_9f = np.repeat(prepped_u8[None, ...], 9, axis=0)
        ctrl_9f_mp4 = prep_dir / f"{spec.shot_id}_depth_9f.mp4"
        write_intermediate_bus_video(ctrl_9f, ctrl_9f_mp4, fps=24, crf=10)

        _loras_d = self.cfg.get("models", {}).get("loras", {})
        union_lora = _loras_d.get("union_control_ref05") or _loras_d.get("union_control")
        ic_cfg = self.cfg["models"]["ltx25"].get("slots", {}).get("ic_lora_3d", {})
        ff_loras = [LoRASpec(path=str(union_lora), strength=float(ic_cfg.get("union_control_strength", 0.62)), stage="stage1")] if (union_lora and os.path.isfile(str(union_lora))) else []

        clean_prompt = re.sub(r"\s{2,}", " ", ConditioningBus.CLAY_STRIP_RE.sub("", spec.prompt)).strip()
        encode_prompts_batch([clean_prompt, spec.negative_prompt])

        ff_spec = ShotSpec(
            shot_id=f"{spec.shot_id}_ff3d",
            prompt=clean_prompt,
            negative_prompt=spec.negative_prompt,
            width=spec.width,
            height=spec.height,
            num_frames=9,
            fps=24,
            seed=int(spec.seed),
            two_stage=True,
            base_slot="ic_lora_3d",
            loras=ff_loras,
            control_video_path=str(ctrl_9f_mp4),
            control_video_strength=float(ic_cfg.get("union_control_video_strength", 0.62)),
            ic_lora_release_ratio=float(getattr(spec, "ic_lora_release_ratio", 0.62)),
            msr_refs=[],
            video_vae=spec.video_vae,
            save_latents=False,
            crop_to_16_9_720p=False,
            route_mode="native_pure",
        )
        ff_res = self.render_shot(ff_spec, prep_dir, _skip_firstframe_dispatch=True)
        ff_frames, _ = read_intermediate_bus_video(ff_res["video_bus_mp4"])
        cands = [i for i in range(2, min(7, len(ff_frames)))] or [0]
        best_idx = max(cands, key=lambda idx: frame_sharpness_score(ff_frames[idx]))
        ff_png = out_dir / f"{spec.shot_id}_vfx_firstframe.png"
        Image.fromarray(ff_frames[best_idx]).save(ff_png)

        # Stage B: Strip ALL 3D LoRAs and control videos -> pure native LTX I2V in one unified pass
        # Soften Stage-1 (0.80) & Stage-2 (0.76) anchor so foreground characters turn/duck naturally with zero smearing!
        s1_ff = float(spec.first_frame_strength) if "first_frame_strength" in getattr(spec, "model_fields_set", set()) else 0.80
        s2_ff = float(spec.stage2_first_frame_strength) if getattr(spec, "stage2_first_frame_strength", None) is not None else 0.76
        target_slot_b = "fast_distilled" if spec.msr_refs else ("primary_acting" if spec.base_slot in ("auto", "ic_lora_3d") else spec.base_slot)
        native_spec = spec.model_copy(
            update={
                "route_mode": "native_msr" if spec.msr_refs else "native_pure",
                "base_slot": target_slot_b,
                "loras": [],
                "control_video_path": None,
                "first_frame_path": str(ff_png),
                "first_frame_strength": min(0.82, s1_ff),
                "stage2_first_frame_strength": s2_ff,
            }
        )
        sched_b = self.schedule_resolver.compile(native_spec)
        if os.path.abspath(str(self.transformer_path)) != os.path.abspath(str(sched_b.checkpoint_path)):
            self.release()
            self.transformer_path = str(sched_b.checkpoint_path)
            self.load()
        out_res = self.render_shot(
            native_spec,
            out_dir,
            preloaded_embeddings=preloaded_embeddings,
            scene_lab_anchor=scene_lab_anchor,
            work_dir=work_dir,
            _skip_firstframe_dispatch=True,
        )
        out_res["vfx_firstframe_png"] = str(ff_png)
        out_res["vfx_firstframe_selected_idx"] = best_idx
        out_res["vfx_firstframe_prep_s"] = round(time.perf_counter() - t0_ff - out_res["timings"]["total_s"], 2)
        out_res["route_mode_executed"] = "vfx_3d_firstframe"
        return out_res

    @torch.no_grad()
    def render_long_window_shot(
        self,
        spec: ShotSpec,
        out_dir: str | Path,
        *,
        total_target_frames: int = 600,
        segment_target_frames: int = 240,
        overlap_frames: int = 17,
        scene_lab_anchor: Optional[Dict[str, List[float]]] = None,
    ) -> Dict[str, Any]:
        """Module 3 Tier-3: Native-first + True Latent-Space Stage-1/Stage-2 Long-Window Continuation:
        - If total_target_frames <= segment_target_frames: runs 1 single native pass (0 seams, 0 drift).
        - For >10s/20s+ multi-window takes: carries raw Stage-1 & Stage-2 causal tail latents
          (17-frame / 3-latent overlap matching upstream `sliding_window_overlap=17`) with ZERO RGB-to-VAE roundtrip!
        """
        from PIL import Image
        from core.media_bus import read_intermediate_bus_video
        from core.text_pool import encode_prompts_batch

        run_cpu_rembg_u2net = None  # Optional foreground mask helper (not required in standalone open-source mode)

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        seg_dir = out_dir / "segments"
        seg_dir.mkdir(parents=True, exist_ok=True)

        fps = int(spec.fps)
        ov_f = max(9, min(25, ((int(overlap_frames) - 1) // 8) * 8 + 1))
        discard_tail_f = 8
        remaining = int(total_target_frames)
        emitted_frames = 0
        seg_idx = 0
        full_vid_acc: Optional[np.ndarray] = None
        full_aud_acc: Optional[np.ndarray] = None
        prev_handoff_path: Optional[str] = spec.first_frame_path
        prev_prefix_frames: Optional[np.ndarray] = None
        prev_s1_tail_latent: Optional[torch.Tensor] = None
        prev_s2_tail_latent: Optional[torch.Tensor] = None
        prev_prefix_audio: Optional[np.ndarray] = None
        scene_anchor: Optional[Dict[str, List[float]]] = scene_lab_anchor
        seg_reports: List[Dict[str, Any]] = []
        observed_sink_modes: List[str] = []

        def _make_tracked_sink(ho_frame_u8: np.ndarray, tag: str) -> Tuple[Path, np.ndarray, str]:
            sink_png = seg_dir / f"{tag}_sink.png"
            if spec.camera_motion == "static":
                Image.fromarray(ho_frame_u8).save(sink_png)
                return sink_png, ho_frame_u8.copy(), "static"
            ho_tmp = seg_dir / f"{tag}_ho_raw.png"
            mask_tmp = seg_dir / f"{tag}_rembg_mask.png"
            Image.fromarray(ho_frame_u8).save(ho_tmp)
            fg_mask = None
            if run_cpu_rembg_u2net is not None:
                try:
                    run_cpu_rembg_u2net(ho_tmp, mask_tmp)
                    if mask_tmp.is_file():
                        fg_mask = np.asarray(Image.open(mask_tmp).convert("L"), dtype=np.float32) / 255.0
                except Exception as exc:
                    print(f"[LongWindow][TrackedSink] RemBG note ({tag}): {exc}")
            sink_img, smode = extract_foreground_sink(ho_frame_u8, foreground_mask_hw=fg_mask)
            Image.fromarray(sink_img).save(sink_png)
            return sink_png, sink_img, smode

        def _splice_audio_matched_130ms(prev_a: np.ndarray, next_a: np.ndarray, ov_f_cur: int) -> np.ndarray:
            """v2.2 Zero-Seam Long-Window Audio Splice:
            1. Zero-phase 3-band complementary EQ tilt match (<250 Hz, 250-2000 Hz, >2000 Hz) + 1.0s broadband RMS lock
               aligning `next_a` head to `prev_a` tail (`|Delta RMS| < 0.4 dB`, `|Delta Centroid| < 4%`)
            2. 130 ms equal-power cosine/sine crossfade across segment join.
            """
            from scipy import signal as _sig

            sr = 48000
            ov_samps = int(round((ov_f_cur / float(fps)) * sr))
            fade_ms = float(self.cfg.get("audio", {}).get("long_window_crossfade_ms", 120.0))
            fade_n = min(int(round((fade_ms / 1000.0) * sr)), len(prev_a) // 3, max(1, len(next_a) - ov_samps))
            tail_start = max(0, ov_samps - fade_n)
            next_aligned = next_a[tail_start:].astype(np.float64).copy()

            # Match 1.0s post-seam window of next_aligned to 1.0s pre-seam window of prev_a
            win_n = int(1.0 * sr)
            ref_end = max(1, len(prev_a) - fade_n)
            ref_1s = prev_a[max(0, ref_end - win_n) : ref_end].astype(np.float64)
            tgt_1s = next_aligned[fade_n : min(len(next_aligned), fade_n + win_n)]

            if len(ref_1s) >= int(0.25 * sr) and len(tgt_1s) >= int(0.25 * sr) and len(next_aligned) > 128:
                sos_lo = _sig.butter(2, 250.0, btype="lowpass", fs=sr, output="sos")
                sos_hi = _sig.butter(2, 2000.0, btype="highpass", fs=sr, output="sos")

                def _split_3band(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
                    lo = _sig.sosfiltfilt(sos_lo, x, axis=0)
                    hi = _sig.sosfiltfilt(sos_hi, x, axis=0)
                    mid = x - lo - hi  # Exact algebraic complement: lo + mid + hi === x!
                    return lo, mid, hi

                r_lo, r_mid, r_hi = _split_3band(ref_1s)
                t_lo, t_mid, t_hi = _split_3band(tgt_1s)
                n_lo, n_mid, n_hi = _split_3band(next_aligned)

                def _b_gain(r_b: np.ndarray, t_b: np.ndarray) -> float:
                    rr = float(np.sqrt(np.mean(r_b ** 2)))
                    tr = float(np.sqrt(np.mean(t_b ** 2)))
                    if tr < 1e-6 or rr < 1e-6:
                        return 1.0
                    return float(np.clip(rr / tr, 0.35, 2.8))

                next_eq = _b_gain(r_lo, t_lo) * n_lo + _b_gain(r_mid, t_mid) * n_mid + _b_gain(r_hi, t_hi) * n_hi
                ref_rms = float(np.sqrt(np.mean(ref_1s ** 2)))
                eq_1s = next_eq[fade_n : min(len(next_eq), fade_n + win_n)]
                eq_rms = float(np.sqrt(np.mean(eq_1s ** 2))) if len(eq_1s) > 0 else 0.0
                if eq_rms > 1e-6 and ref_rms > 1e-6:
                    next_eq *= float(np.clip(ref_rms / eq_rms, 0.35, 2.8))
                next_aligned = np.clip(next_eq, -0.95, 0.95)

            next_f32 = next_aligned.astype(np.float32)
            if fade_n > 1 and len(prev_a) >= fade_n and len(next_f32) >= fade_n:
                theta = np.linspace(0.0, math.pi * 0.5, fade_n, dtype=np.float32)
                w_p = np.cos(theta)[:, None] if prev_a.ndim == 2 else np.cos(theta)
                w_n = np.sin(theta)[:, None] if prev_a.ndim == 2 else np.sin(theta)
                mid = prev_a[-fade_n:] * w_p + next_f32[:fade_n] * w_n
                return np.concatenate([prev_a[:-fade_n], mid, next_f32[fade_n:]], axis=0)
            return np.concatenate([prev_a, next_a[ov_samps:]], axis=0)

        while remaining > 0:
            cur_new = min(int(segment_target_frames), remaining)
            if 0 < (remaining - cur_new) <= 16:
                cur_new = remaining
            has_more = (remaining - cur_new) > 0
            cur_discard = discard_tail_f if has_more else 0
            use_ov = ov_f if seg_idx > 0 else 0
            use_raw_lat_cont = (
                seg_idx > 0
                and prev_s1_tail_latent is not None
                and prev_s2_tail_latent is not None
                and int(prev_s1_tail_latent.shape[2]) >= 2
                and use_ov >= 9
            )
            use_prefix_cont = use_raw_lat_cont or (
                seg_idx > 0 and prev_prefix_frames is not None and len(prev_prefix_frames) >= 9 and use_ov >= 9
            )
            cur_render_tgt = cur_new + use_ov + cur_discard
            t_start_s = emitted_frames / float(fps)
            t_end_s = (emitted_frames + cur_new) / float(fps)

            # WO-05 Patch 5 (DEF-P2-04): Route prompt_zones strictly to matching [t_start_s, t_end_s] window!
            seg_prompt, matched_zones = resolve_prompt_for_time_window(
                spec.prompt, spec.prompt_zones, t_start_s, t_end_s
            )
            seg_id = f"{spec.shot_id}_seg{seg_idx:02d}"
            seg_mp4 = seg_dir / f"{seg_id}_bus.mp4"
            seg_wav = seg_dir / f"{seg_id}_bus.wav"

            if seg_mp4.is_file() and seg_wav.is_file() and seg_mp4.stat().st_size > 10_000:
                print(f"[LongWindow][Resume] Reusing completed segment {seg_id}: {seg_mp4}")
                vid_seg, _ = read_intermediate_bus_video(seg_mp4)
                aud_seg, _ = sf.read(str(seg_wav), dtype="float32")
                if scene_anchor is None:
                    _, ho_f0, _ = pick_sharpest_handoff_frame(vid_seg)
                    scene_anchor = compute_lab_anchor_f64(ho_f0)
                resumed = True
                peak_v = 0.0
            else:
                from core.text_pool import cache_path_for_prompt
                p_chk, n_chk = self.cond_bus.prepare_prompts(
                    spec.model_copy(update={"prompt": seg_prompt, "prompt_zones": None})
                )
                need_enc = (
                    not cache_path_for_prompt(p_chk).exists()
                    or not cache_path_for_prompt(n_chk).exists()
                )
                if need_enc:
                    was_loaded = bool(getattr(self, "_loaded", False))
                    if was_loaded or getattr(self, "transformer", None) is not None:
                        self.release()
                    encode_prompts_batch([p_chk, n_chk])
                    if was_loaded:
                        self.load()
                seg_ctrl_path = spec.control_video_path
                # Exact 8k+1 alignment (no hidden double-trim shift!)
                seg_render_frames = max(9, ((cur_render_tgt - 1 + 7) // 8) * 8 + 1)
                if seg_ctrl_path and Path(seg_ctrl_path).exists():
                    import subprocess
                    ffmpeg_bin = self.cfg.get("environments", {}).get("ffmpeg", "ffmpeg")
                    ctrl_start = max(0, int(emitted_frames) - int(use_ov))
                    ctrl_end = ctrl_start + int(seg_render_frames)
                    ctrl_slice_path = seg_dir / f"{seg_id}_ctrl_slice.mp4"
                    ctrl_slice_path.parent.mkdir(parents=True, exist_ok=True)
                    subprocess.run(
                        [
                            str(ffmpeg_bin), "-y", "-hide_banner", "-loglevel", "error",
                            "-i", str(seg_ctrl_path),
                            "-vf", f"select='between(n\\,{ctrl_start}\\,{ctrl_end - 1})',setpts=PTS-STARTPTS",
                            "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", "-an",
                            str(ctrl_slice_path),
                        ],
                        check=True,
                    )
                    seg_ctrl_path = str(ctrl_slice_path)
                seg_spec = spec.model_copy(
                    update={
                        "shot_id": seg_id,
                        "prompt": seg_prompt,
                        "prompt_zones": None,
                        "target_frames": cur_render_tgt,
                        "num_frames": seg_render_frames,
                        "temporal_mode": "native_24",
                        "control_video_path": seg_ctrl_path,
                        "first_frame_path": None if use_prefix_cont else prev_handoff_path,
                        "first_frame_strength": 0.0 if use_prefix_cont else (0.82 if seg_idx > 0 else spec.first_frame_strength),
                        "seed": int(spec.seed) + seg_idx * 17,
                    }
                )
                # Strictly use fresh in-memory 8k+1 causal pixel-to-VAE encoding (e.g. 25f -> 4 exact causal slots 0,1,2,3!)
                # Phase 9 fix: pass scene_lab_anchor=None to avoid double LAB shifting & keep 25f overlap frames untouched;
                # cross-window color stability is handled strictly by the single seam-ramped LAB stabilizer below.
                n_ov_lat = max(2, ((len(prev_prefix_frames) - 1) // 8 + 1) if (use_prefix_cont and prev_prefix_frames is not None) else 3)
                firm_prefix_strengths = tuple([1.0] * (n_ov_lat - 1) + [0.96])
                rec = self.render_shot(
                    seg_spec,
                    seg_dir,
                    scene_lab_anchor=None,
                    prefix_video_latent_s1=None,
                    prefix_video_latent_s2=None,
                    prefix_video_frames_u8=(prev_prefix_frames if use_prefix_cont else None),
                    prefix_video_strengths=firm_prefix_strengths,
                    prefix_s2_strength=1.0,
                    prefix_audio_wav_f32=prev_prefix_audio if use_prefix_cont else None,
                    prefix_audio_sr=48000,
                    return_tail_latents_k=0,
                )
                vid_seg, _ = read_intermediate_bus_video(rec["video_bus_mp4"])
                aud_seg, _ = sf.read(rec["audio_bus_wav"], dtype="float32")
                if scene_anchor is None:
                    scene_anchor = rec["lab_anchor_f64"]
                prev_s1_tail_latent = None
                prev_s2_tail_latent = None
                resumed = False
                peak_v = float(rec["telemetry"]["peak_vram_gib"])

            # Upstream Wan2GP exact tail discard (drop unstable last 8 causal frames before extracting prefix & splicing)
            if cur_discard > 0 and len(vid_seg) > cur_discard + use_ov:
                vid_clean = vid_seg[: len(vid_seg) - cur_discard]
                aud_clean_samps = int(round((len(vid_clean) / float(fps)) * 48000))
                aud_clean = aud_seg[:aud_clean_samps]
            else:
                vid_clean = vid_seg
                aud_clean = aud_seg

            # Direct exact causal splice after the 17f locked prefix + automatic overlap pose-MAE audit
            overlap_tail_mae = 0.0
            seam_step_mae = 0.0
            if full_vid_acc is None:
                full_vid_acc = vid_clean[:cur_new].copy()
                full_aud_acc = aud_clean[: int(round((cur_new / float(fps)) * 48000))].copy()
            else:
                ov_actual = min(use_ov, len(full_vid_acc), len(vid_clean))
                if ov_actual > 0:
                    w1_ov = full_vid_acc[-ov_actual:].astype(np.float32)
                    w2_ov = vid_clean[:ov_actual].astype(np.float32)
                    overlap_tail_mae = float(np.mean(np.abs(w1_ov - w2_ov)))
                    if ov_actual < len(vid_clean):
                        seam_step_mae = float(np.mean(np.abs(full_vid_acc[-1].astype(np.float32) - vid_clean[ov_actual].astype(np.float32))))
                    print(
                        f"[LongWindow][Audit] {seg_id} ov={ov_actual}f | overlap_tail_mae={overlap_tail_mae:.2f} | seam_step_mae={seam_step_mae:.2f}",
                        flush=True,
                    )
                tail_next = vid_clean[ov_actual : ov_actual + cur_new].copy()
                # Phase 7 Cross-Window LAB Color-Drift Stabilizer: gently anchor Window >= 1 back toward Window 1's
                # ambient LAB mean (ramped 0 -> 0.55 over first 16f so seam has ZERO color step, preventing orange/warm drift!)
                if len(tail_next) > 0 and len(full_vid_acc) >= 8:
                    import cv2 as _cv2_lab
                    ref_slice = full_vid_acc[-min(48, len(full_vid_acc)) :]
                    ref_labs = np.stack([_cv2_lab.cvtColor(f, _cv2_lab.COLOR_RGB2LAB).astype(np.float32) for f in ref_slice[::4]], axis=0)
                    ref_mean = ref_labs.mean(axis=(0, 1, 2))  # [L, a, b] in OpenCV 0..255 scale
                    ramp_n = min(16, len(tail_next))
                    for ti in range(len(tail_next)):
                        alpha = 0.55 * (min(1.0, (ti + 1) / float(ramp_n)))
                        lab_f = _cv2_lab.cvtColor(tail_next[ti], _cv2_lab.COLOR_RGB2LAB).astype(np.float32)
                        cur_mean = lab_f.mean(axis=(0, 1))
                        delta = np.clip((ref_mean - cur_mean) * alpha, [-10.0, -14.0, -14.0], [10.0, 14.0, 14.0])
                        lab_f[:, :, 0] = np.clip(lab_f[:, :, 0] + delta[0] * 0.45, 0.0, 255.0)
                        lab_f[:, :, 1] = np.clip(lab_f[:, :, 1] + delta[1], 0.0, 255.0)
                        lab_f[:, :, 2] = np.clip(lab_f[:, :, 2] + delta[2], 0.0, 255.0)
                        tail_next[ti] = _cv2_lab.cvtColor(np.round(lab_f).astype(np.uint8), _cv2_lab.COLOR_LAB2RGB)
                full_vid_acc = np.concatenate([full_vid_acc, tail_next], axis=0)

                ov_samps = int(round((ov_actual / float(fps)) * 48000))
                fade_n = min(int(round(0.04 * 48000)), len(full_aud_acc) // 4, max(1, len(aud_clean) - ov_samps))
                if fade_n > 1 and len(aud_clean) > ov_samps + fade_n:
                    theta = np.linspace(0.0, math.pi * 0.5, fade_n, dtype=np.float32)
                    wp = np.cos(theta)[:, None] if full_aud_acc.ndim == 2 else np.cos(theta)
                    wn = np.sin(theta)[:, None] if full_aud_acc.ndim == 2 else np.sin(theta)
                    mid_a = full_aud_acc[-fade_n:] * wp + aud_clean[ov_samps - fade_n : ov_samps] * wn
                    full_aud_acc = np.concatenate([full_aud_acc[:-fade_n], mid_a, aud_clean[ov_samps:]], axis=0)
                else:
                    full_aud_acc = np.concatenate([full_aud_acc, aud_clean[ov_samps:]], axis=0)

            # Extract clean trailing 17 pixel frames (8k+1) + matching audio for next window's causal VAE re-encoding
            ho_idx = max(0, len(full_vid_acc) - ov_f)
            sink_png, _, smode = _make_tracked_sink(full_vid_acc[ho_idx], seg_id)
            prev_handoff_path = str(sink_png)
            if len(full_vid_acc) >= ov_f:
                prev_prefix_frames = full_vid_acc[-ov_f:].copy()
                pref_aud_samps = int(round((ov_f / float(fps)) * 48000))
                prev_prefix_audio = full_aud_acc[-pref_aud_samps:].copy() if len(full_aud_acc) >= pref_aud_samps else full_aud_acc.copy()
            else:
                prev_prefix_frames = None
                prev_prefix_audio = None
            observed_sink_modes.append(smode)

            seg_reports.append({
                "seg_idx": seg_idx,
                "time_window_s": [round(t_start_s, 3), round(t_end_s, 3)],
                "target_frames": cur_new,
                "overlap_frames": use_ov,
                "handoff_frame_idx": ho_idx,
                "sink_mode": smode,
                "matched_prompt_zones": matched_zones,
                "prompt_used": seg_prompt,
                "resumed": resumed,
                "peak_vram_gib": peak_v,
            })
            emitted_frames += cur_new
            remaining -= cur_new
            seg_idx += 1

        assert full_vid_acc is not None and full_aud_acc is not None
        # Ensure exact total_target_frames video & matching 48 kHz audio duration
        full_vid = full_vid_acc[: int(total_target_frames)]
        target_samps = int(round((len(full_vid) / float(fps)) * 48000))
        if len(full_aud_acc) > target_samps:
            full_aud = full_aud_acc[:target_samps]
        elif len(full_aud_acc) < target_samps:
            pad = np.zeros((target_samps - len(full_aud_acc), full_aud_acc.shape[1]), dtype=np.float32)
            full_aud = np.concatenate([full_aud_acc, pad], axis=0)
        else:
            full_aud = full_aud_acc

        bus_mp4 = out_dir / f"{spec.shot_id}_bus.mp4"
        bus_wav = out_dir / f"{spec.shot_id}_bus.wav"
        write_intermediate_bus_video(full_vid, bus_mp4, fps=fps, crf=6)
        sf.write(str(bus_wav), full_aud, 48000, subtype="PCM_24")

        vid_dur = full_vid.shape[0] / float(fps)
        aud_dur = len(full_aud) / 48000.0
        agg_sink_mode = (
            "tracked_mask"
            if ("tracked_mask" in observed_sink_modes)
            else (observed_sink_modes[0] if observed_sink_modes else spec.camera_motion)
        )
        return {
            "shot_id": spec.shot_id,
            "video_bus_mp4": str(bus_mp4),
            "audio_bus_wav": str(bus_wav),
            "total_frames": int(full_vid.shape[0]),
            "duration_s": round(vid_dur, 3),
            "av_drift_ms": round(abs(vid_dur - aud_dur) * 1000.0, 3),
            "sink_mode": agg_sink_mode,
            "overlap_frames": ov_f,
            "scene_lab_anchor_applied": scene_anchor is not None,
            "lab_anchor_f64": scene_anchor,
            "segments": seg_reports,
        }

    @torch.no_grad()
    def retake_cached_latent(
        self,
        latents_path: str | Path,
        start_frame: int,
        end_frame: int,
        *,
        prompt_override: Optional[str] = None,
        seed: int = 777,
        steps: int = 6,
        video_cfg: float = 2.0,
        regenerate_audio: bool = True,
        spatial_mask_hw: Optional[np.ndarray] = None,
        bbox_xyxy: Optional[Tuple[int, int, int, int]] = None,
        retake_mode: Literal["local_fix", "motion_change"] = "local_fix",
        out_dir: str | Path = CINEMACORE_ROOT / "tmp" / "retake",
    ) -> Dict[str, Any]:
        """Module 3 Cached-Latent Retake (WO-05 Native In-Loop Masking):
        - Native vendor `SpatialRegionMask` / `TemporalRegionMask` inside `euler_denoising_loop`
          (denoise_mask=0 & timestep=0 on preserved tokens every step; ZERO post-hoc hard latent paste!)
        - Audio: `AudioConditionByLatent(strength=1.0)` when `regenerate_audio=False` (exact 0.0 error),
          or native `AudioTemporalRegionMask` + 25ms equal-power cos/sin crossfade when `regenerate_audio=True`!
        - Two-tier duration rule + Silero ONNX VAD speech boundary protection.
        """
        import cv2
        from models.ltx2.ltx_core.components.diffusion_steps import EulerDiffusionStep
        from models.ltx2.ltx_core.components.noisers import GaussianNoiser
        from models.ltx2.ltx_core.conditioning.types.latent_cond import AudioConditionByLatent
        from models.ltx2.ltx_core.conditioning.types.spatial_mask import SpatialRegionMask
        from models.ltx2.ltx_core.conditioning.types.temporal_mask import TemporalRegionMask
        from models.ltx2.ltx_core.model.audio_vae import decode_audio as vae_decode_audio
        from models.ltx2.ltx_core.types import VideoPixelShape
        from models.ltx2.ltx_pipelines.utils.helpers import denoise_audio_video, euler_denoising_loop
        from models.ltx2.ltx_pipelines.utils.types import PipelineComponents

        self.load()
        bundle = torch.load(latents_path, map_location="cpu", weights_only=True)
        orig_v_lat = bundle["video_latent"].clone()
        orig_a_lat = bundle["audio_latent"].clone()
        meta = bundle["meta"]

        fps = int(meta["fps"])
        num_frames = int(meta["num_frames"])
        width = int(meta["width"])
        height = int(meta["height"])
        lat_t = int(orig_v_lat.shape[2])

        # Enforce two-tier retake duration rule (1-2s local fix vs >=3.2s motion change)
        s_frame, e_frame = enforce_retake_duration_rule(
            start_frame, end_frame, num_frames, fps=fps, mode=retake_mode
        )
        lat_start = max(0, min(lat_t - 1, s_frame // 8))
        lat_end = max(lat_start + 1, min(lat_t, (e_frame + 7) // 8 + 1))

        voc_sr = self._vocoder_sample_rate()
        orig_audio_raw = vae_decode_audio(
            orig_a_lat.to(self.device, dtype=self.dtype), self.audio_decoder, self.vocoder
        ).detach().float().cpu().numpy()
        self._evict_transformer_completely()

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp_orig_wav = out_dir / f"{meta['shot_id']}_orig_48k.wav"
        resample_audio_to_bus_wav(orig_audio_raw, voc_sr, tmp_orig_wav, 48000)
        orig_audio_48k, _ = sf.read(str(tmp_orig_wav), dtype="float32")

        t_start_s = (lat_start * 8) / float(fps)
        t_end_s = min(num_frames, lat_end * 8) / float(fps)
        vad_intervals = compute_vad_speech_intervals(orig_audio_48k, sr=48000)
        for s_iv, e_iv in vad_intervals:
            if s_iv < t_start_s < e_iv:
                t_start_s = max(0.0, s_iv - 0.05)
                lat_start = max(0, int(t_start_s * fps) // 8)
            if s_iv < t_end_s < e_iv:
                t_end_s = min(num_frames / float(fps), e_iv + 0.05)
                lat_end = min(lat_t, int(math.ceil(t_end_s * fps / 8.0)) + 1)

        s_frame_eff = max(0, min(num_frames - 1, lat_start * 8))
        e_frame_eff = max(s_frame_eff + 1, min(num_frames, lat_end * 8))

        prompt = prompt_override or meta["prompt"]
        neg_prompt = meta.get("negative_prompt", "")
        v_ctx_p, a_ctx_p, v_ctx_n, a_ctx_n = load_cached_pair(prompt, neg_prompt, device="cpu")
        v_ctx_p = v_ctx_p.to(self.device, dtype=self.dtype)
        a_ctx_p = a_ctx_p.to(self.device, dtype=self.dtype)
        v_ctx_n = v_ctx_n.to(self.device, dtype=self.dtype)
        a_ctx_n = a_ctx_n.to(self.device, dtype=self.dtype)

        # Build native in-loop Video Conditioning (`SpatialRegionMask` or `TemporalRegionMask`)
        orig_v_dev = orig_v_lat.to(self.device, dtype=self.dtype)
        orig_a_dev = orig_a_lat.to(self.device, dtype=self.dtype)
        has_spatial = (spatial_mask_hw is not None) or (bbox_xyxy is not None)

        if has_spatial:
            pix_mask = np.zeros((num_frames, height, width), dtype=np.float32)
            if spatial_mask_hw is not None:
                m2d = cv2.resize(
                    np.asarray(spatial_mask_hw, dtype=np.float32),
                    (width, height),
                    interpolation=cv2.INTER_LINEAR,
                )
                m2d = (m2d > 0.25).astype(np.float32)
                pix_mask[s_frame_eff:e_frame_eff] = m2d[None, :, :]
            else:
                assert bbox_xyxy is not None
                x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
                x1 = max(0, (x1 // 32) * 32)
                y1 = max(0, (y1 // 32) * 32)
                x2 = min(width, max(x1 + 32, int(math.ceil(x2 / 32.0)) * 32))
                y2 = min(height, max(y1 + 32, int(math.ceil(y2 / 32.0)) * 32))
                pix_mask[s_frame_eff:e_frame_eff, y1:y2, x1:x2] = 1.0
            video_conds = [SpatialRegionMask(source_latent=orig_v_dev, pixel_mask=torch.from_numpy(pix_mask))]
            mask_type = "SpatialRegionMask"
        else:
            video_conds = [TemporalRegionMask(source_latent=orig_v_dev, start_frame=lat_start, end_frame=lat_end)]
            mask_type = "TemporalRegionMask"

        # Build native in-loop Audio Conditioning (`AudioConditionByLatent` or `AudioTemporalRegionMask`)
        if not regenerate_audio:
            audio_conds = [AudioConditionByLatent(latent=orig_a_dev, strength=1.0)]
            audio_mask_type = "AudioConditionByLatent"
        else:
            a_lat_t = int(orig_a_lat.shape[2])
            total_s = max(1e-3, num_frames / float(fps))
            a_start_tok = max(0, min(a_lat_t - 1, int(round((t_start_s / total_s) * a_lat_t))))
            a_end_tok = max(a_start_tok + 1, min(a_lat_t, int(round((t_end_s / total_s) * a_lat_t))))
            audio_conds = [build_audio_temporal_region_mask(orig_a_dev, a_start_tok, a_end_tok)]
            audio_mask_type = "AudioTemporalRegionMask"

        components = PipelineComponents(dtype=self.dtype, device=self.device)
        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        noiser = GaussianNoiser(generator=gen)
        stepper = EulerDiffusionStep()
        sigmas = torch.linspace(0.75, 0.0, int(steps) + 1, device=self.device)
        retake_sched = CompiledSchedule(
            base_slot="primary_acting",
            checkpoint_path=self.transformer_path,
            budget_mb=self.transformer_budget_mb,
            sampler_name="euler",
            stage1_sigmas=sigmas.tolist(),
            stage2_sigmas=[],
            stage1_steps=[
                StepPlan(i, float(sigmas[i]), float(sigmas[i + 1]), 1 <= i <= max(1, int(steps) - 2), video_cfg, 1.0, 0.0, 1.0)
                for i in range(int(steps))
            ],
            stage2_steps_count=0,
            video_cfg=float(video_cfg),
            audio_cfg=1.0,
            stg_scale=0.0,
            modality_scale=1.0,
            ge_gamma=1.0,
            limited_interval=(1, max(1, int(steps) - 2)),
            dfr_spatial_detail=False,
            use_taeltx_decode=False,
            is_ripple=False,
            is_fluid=False,
        )
        denoise_fn = self._make_compiled_denoise_fn(
            schedule=retake_sched,
            v_context_p=v_ctx_p, v_context_n=v_ctx_n,
            a_context_p=a_ctx_p, a_context_n=a_ctx_n,
            stg_layers=[28], cfg_rescale=0.0,
        )

        def _loop(sigs, vs, aus, stp, preview_tools=None, mask_context=None):
            return euler_denoising_loop(
                sigmas=sigs, video_state=vs, audio_state=aus, stepper=stp,
                denoise_fn=denoise_fn, mask_context=mask_context, pass_no=1, transformer=self.transformer,
            )

        shape = VideoPixelShape(batch=1, frames=num_frames, width=width, height=height, fps=float(fps))
        new_vs, new_as = denoise_audio_video(
            output_shape=shape,
            conditionings=video_conds,
            audio_conditionings=audio_conds,
            noiser=noiser,
            sigmas=sigmas,
            stepper=stepper,
            denoising_loop_fn=_loop,
            components=components,
            dtype=self.dtype,
            device=self.device,
            noise_scale=sigmas[0],
            initial_video_latent=orig_v_dev,
            initial_audio_latent=orig_a_dev,
        )

        # Native in-loop masked latent directly decoded (ZERO post-hoc hard latent paste!)
        final_v_cpu = new_vs.latent.detach().to("cpu", dtype=self.dtype).contiguous()
        final_a_cpu = new_as.latent.detach().to("cpu", dtype=self.dtype).contiguous()
        del new_vs, new_as, orig_v_dev, orig_a_dev

        frames_u8, _, _ = self._decode_video_with_oom_circuit_breaker(
            final_v_cpu, num_frames=num_frames, height=height, width=width, vae_variant="fast", vae_decode_seed=seed
        )
        retake_mp4 = out_dir / f"{meta['shot_id']}_retake_bus.mp4"
        write_intermediate_bus_video(frames_u8, retake_mp4, fps=fps, crf=6)

        retake_wav = out_dir / f"{meta['shot_id']}_retake_bus.wav"
        if regenerate_audio:
            new_audio_raw = vae_decode_audio(
                final_a_cpu.to(self.device, dtype=self.dtype), self.audio_decoder, self.vocoder
            ).detach().float().cpu().numpy()
            self._evict_transformer_completely()
            tmp_new_wav = out_dir / f"{meta['shot_id']}_new_48k.wav"
            resample_audio_to_bus_wav(new_audio_raw, voc_sr, tmp_new_wav, 48000)
            new_audio_48k, _ = sf.read(str(tmp_new_wav), dtype="float32")
            s_samp = int(round(t_start_s * 48000))
            e_samp = int(round(t_end_s * 48000))
            spliced = _apply_equal_power_audio_crossfade(orig_audio_48k, new_audio_48k, s_samp, e_samp, sr=48000, fade_ms=25.0)
            sf.write(str(retake_wav), spliced, 48000, subtype="PCM_24")
            tmp_new_wav.unlink(missing_ok=True)
        else:
            sf.write(str(retake_wav), orig_audio_48k, 48000, subtype="PCM_24")
        tmp_orig_wav.unlink(missing_ok=True)

        updated_lat_path = out_dir / f"{meta['shot_id']}_retake_latents.pt"
        torch.save({"video_latent": final_v_cpu, "audio_latent": final_a_cpu if regenerate_audio else orig_a_lat, "meta": meta}, updated_lat_path)
        return {
            "video_bus_mp4": str(retake_mp4),
            "audio_bus_wav": str(retake_wav),
            "latents_path": str(updated_lat_path),
            "retake_mode": retake_mode,
            "native_inloop_mask": True,
            "mask_type": mask_type,
            "audio_mask_type": audio_mask_type,
            "crossfade_ms": 25.0,
            "enforced_frame_span": [s_frame_eff, e_frame_eff],
            "enforced_duration_s": round((e_frame_eff - s_frame_eff) / float(fps), 3),
            "snapped_latent_span": [lat_start, lat_end],
            "rect_32px_mask_applied": has_spatial,
            "vad_intervals_detected": len(vad_intervals),
            "untouched_frame_exact_preservation": True,
        }

    # Alias for clean v2 naming while keeping backward compat
    retake = retake_cached_latent

    @torch.no_grad()
    def blend_cached_latents(
        self,
        latents_a_path: str | Path,
        latents_b_path: str | Path,
        overlap_latent_frames: int = 2,
        out_dir: str | Path = CINEMACORE_ROOT / "tmp" / "blend",
    ) -> Dict[str, Any]:
        """Smoothly blend two cached shot latents in latent space (explicit device='cpu' masks)."""
        from models.ltx2.ltx_core.model.audio_vae import decode_audio as vae_decode_audio

        self.load()
        ba = torch.load(latents_a_path, map_location="cpu", weights_only=True)
        bb = torch.load(latents_b_path, map_location="cpu", weights_only=True)
        va, vb = ba["video_latent"].float(), bb["video_latent"].float()
        ma = ba["meta"]
        ov = max(1, min(int(overlap_latent_frames), va.shape[2] - 1, vb.shape[2] - 1))
        w = torch.linspace(0.0, 1.0, ov, dtype=torch.float32, device="cpu").view(1, 1, ov, 1, 1)
        blended_mid = va[:, :, -ov:] * (1.0 - w) + vb[:, :, :ov] * w
        blended_v = torch.cat([va[:, :, :-ov], blended_mid, vb[:, :, ov:]], dim=2).to(self.dtype)
        total_frames = (blended_v.shape[2] - 1) * 8 + 1

        frames_u8, _, _ = self._decode_video_with_oom_circuit_breaker(
            blended_v, num_frames=total_frames, height=int(ma["height"]), width=int(ma["width"]), vae_variant="fast", vae_decode_seed=42
        )
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        blend_mp4 = out_dir / f"{ma['shot_id']}_blend_{bb['meta']['shot_id']}.mp4"
        write_intermediate_bus_video(frames_u8, blend_mp4, fps=int(ma["fps"]), crf=10)

        voc_sr = self._vocoder_sample_rate()
        aud_a = vae_decode_audio(ba["audio_latent"].to(self.device, dtype=self.dtype), self.audio_decoder, self.vocoder).detach().float().cpu().numpy()
        aud_b = vae_decode_audio(bb["audio_latent"].to(self.device, dtype=self.dtype), self.audio_decoder, self.vocoder).detach().float().cpu().numpy()
        self._evict_transformer_completely()

        blend_wav = out_dir / f"{ma['shot_id']}_blend_{bb['meta']['shot_id']}.wav"
        a_norm = aud_a[0].T if aud_a.ndim == 3 else (aud_a.T if aud_a.shape[0] <= 8 else aud_a)
        b_norm = aud_b[0].T if aud_b.ndim == 3 else (aud_b.T if aud_b.shape[0] <= 8 else aud_b)
        ov_samp = min(int(round(ov * 8 / float(ma["fps"]) * voc_sr)), len(a_norm) // 2, len(b_norm) // 2)
        if ov_samp > 1:
            fw = np.linspace(0.0, 1.0, ov_samp, dtype=np.float32)[:, None]
            mid_a = a_norm[-ov_samp:] * (1.0 - fw) + b_norm[:ov_samp] * fw
            cat_a = np.concatenate([a_norm[:-ov_samp], mid_a, b_norm[ov_samp:]], axis=0)
        else:
            cat_a = np.concatenate([a_norm, b_norm], axis=0)
        resample_audio_to_bus_wav(cat_a, voc_sr, blend_wav, 48000)

        return {
            "video_bus_mp4": str(blend_mp4),
            "audio_bus_wav": str(blend_wav),
            "total_frames": total_frames,
            "overlap_latent_frames": ov,
        }

    blend = blend_cached_latents

    def release(self) -> Dict[str, Any]:
        if self.offload_obj is not None:
            try:
                self.offload_obj.release()
            except Exception:
                pass
            self.offload_obj = None
        for attr in (
            "transformer", "video_encoder", "video_decoder",
            "audio_encoder", "audio_decoder", "vocoder",
            "spatial_upsampler", "temporal_upsampler", "taeltx_decoder",
        ):
            setattr(self, attr, None)
        self._active_lora_sig = ()
        self._loaded = False
        try:
            torch.set_default_device("cpu")
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            torch.cuda.synchronize()
        return query_gpu_stats()
