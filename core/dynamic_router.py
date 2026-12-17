# -*- coding: utf-8 -*-
"""CinemaCore v2.6 Dynamic Shot Router & Optical De-Oiling Helpers.

Routes each shot in a single-clip or multi-minute (e.g. 5-minute / 300s) production
to the optimal W4A8 engine track and dynamically modulates sampling parameters based on:
  - shot_type: establishing | ambient | tactile | portrait | acting | physical_prop | long_take
  - motion_level: low | medium | high
  - lighting: daylight | low_light | neon_night | indoor_warm
  - target_duration_s: 3.0 .. 25.0s per shot (stitched via CIE-LAB + 3-band audio EQ into 5-min+ films)
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional

import numpy as np

from core.env import CINEMACORE_ROOT, load_engine_config
from core.gate import ShotSpec

ShotType = Literal["establishing", "ambient", "tactile", "portrait", "acting", "physical_prop", "long_take"]
MotionLevel = Literal["low", "medium", "high"]
LightingMood = Literal["daylight", "low_light", "neon_night", "indoor_warm"]

ANTI_OIL_REALISM_NEGATIVE = (
    "greasy oily skin, sweaty sheen, plastic gloss, unnatural studio rim light, "
    "waxy mannequin skin, airbrushed smooth face, CGI gloss, 3D render, "
    "flickering, warped limbs, extra fingers, fused fingers, mutated hands, "
    "disappearing weapon, deformed weapon, floating props, gibberish text"
)

LIGHTING_PHYSICS_GUIDELINES: Dict[str, str] = {
    "balanced_daylight_fill": (
        "Use a natural 2.5:1 key-to-fill ratio: pair bright window daylight on one side with soft ambient "
        "bounce from pale interior walls on the shadow side so hair, fabric, and background keep clean readable detail "
        "(avoid 'dark room interior / rich true blacks' that crush shadows AND avoid 'flat / low-contrast' haze)."
    ),
    "dynamic_practical_light_transport": (
        "In night/street shots with lamps or lanterns, explicitly describe warm/cool practical light gliding "
        "dynamically across the subject's damp shoulders, hair rim, and cheekbone as they pass each light pool, "
        "alternating naturally into deeper ambient twilight shadow between lamps (breaks static frontal 'pasted' look)."
    ),
    "pure_positive_matte_skin": (
        "In CFG=1.0 distilled prompts, NEVER write pink-elephant negation words ('zero oil / zero glossy / zero sweat'); "
        "describe dry matte natural skin texture using purely positive material terms."
    ),
    "physically_consistent_weather_and_framing": (
        "Use 'after-rain wet stone' instead of faint drizzle that fails to render falling streaks, avoid locked-window "
        "sliding raindrops on face close-ups, and frame walking shots cleanly above/below hands to prevent bottom-edge hand clipping."
    ),
}

def _default_distilled_w4a8_ckpt() -> str:
    """Resolve Pure Distilled W4A8 checkpoint dynamically from engine.yaml (100% portable)."""
    try:
        cfg = load_engine_config()
        p = cfg.get("models", {}).get("ltx25", {}).get("distilled_w4a8")
        if p:
            return str(p)
    except Exception:
        pass
    return str((CINEMACORE_ROOT / "models" / "ltx25" / "ltx25_distilled_w4a8.safetensors").resolve())


def _default_video_vae() -> str:
    try:
        cfg = load_engine_config()
        v = str(
            cfg.get("models", {}).get("ltx25", {}).get("default_video_vae")
            or cfg.get("routing", {}).get("default_video_vae")
            or "nad"
        ).lower()
        return "fast" if v == "fast" else "nad"
    except Exception:
        return "nad"


def _default_native_dims() -> tuple[int, int]:
    try:
        hw = load_engine_config().get("hardware", {})
        w = int(hw.get("native_width", 1280) or 1280)
        h = int(hw.get("native_height", 704) or 704)
        return (w, h)
    except Exception:
        return (1280, 704)


DISTILLED_W4A8_CKPT = _default_distilled_w4a8_ckpt()

DEFAULT_DETAIL_WEIGHTS: Dict[str, Any] = {
    "text_amp_strength": 1.0,       # [0.90, 1.15] Transformer attn2 cross-attention multiplier
    "text_amp_blocks": "36-47",     # "36-47" | "30-47"
    "text_amp_spatial_focus": 0.0,  # [0.00, 0.25] center Gaussian focus
    "stage2_steps": 3,              # 3 | 4
    "dfr_boost": 0.0,               # [0.00, 0.06] (<=0.02 on portrait/acting)
    "sensor_grain_intensity": 0.0,  # [0.000, 0.012] 35mm Rec.709 midtone micro-grain
    "vsr_strength": 0.58,           # [0.42, 0.78] FlashVSR tanh optical high-freq blend
    "optical_warmth": 0.0,          # [-0.08, +0.08] subtle BT.709 warmth colorbalance
    "optical_contrast": 1.0,        # [0.94, 1.06] subtle BT.709 micro-contrast
    "first_frame_strength": 0.80,   # [0.68, 0.90] I2V anchor lock strength
}


def sanitize_detail_weights(
    raw: Optional[Dict[str, Any]] = None,
    *,
    shot_type: str = "acting",
) -> Dict[str, Any]:
    """Clamp all LLM/UI detail-modulation weights strictly inside hardware- & physics-safe bounds."""
    src = raw if isinstance(raw, dict) else {}

    def _flt(key: str, lo: float, hi: float, ndigits: int = 3) -> float:
        default = float(DEFAULT_DETAIL_WEIGHTS[key])
        val = src.get(key, default)
        try:
            f = float(val) if val is not None else default
        except (TypeError, ValueError):
            f = default
        if not np.isfinite(f):
            f = default
        return round(float(np.clip(f, lo, hi)), ndigits)

    blocks_raw = str(src.get("text_amp_blocks") or DEFAULT_DETAIL_WEIGHTS["text_amp_blocks"]).strip()
    blocks = blocks_raw if blocks_raw in ("36-47", "30-47") else "36-47"

    try:
        s2_raw = int(round(float(src.get("stage2_steps", DEFAULT_DETAIL_WEIGHTS["stage2_steps"]))))
    except (TypeError, ValueError):
        s2_raw = 3
    stage2_steps = 4 if s2_raw >= 4 else 3

    is_human = str(shot_type).lower() in ("portrait", "acting")
    dfr_max = 0.02 if is_human else 0.06

    return {
        "text_amp_strength": _flt("text_amp_strength", 0.90, 1.15, 3),
        "text_amp_blocks": blocks,
        "text_amp_spatial_focus": _flt("text_amp_spatial_focus", 0.0, 0.25, 3),
        "stage2_steps": stage2_steps,
        "dfr_boost": _flt("dfr_boost", 0.0, dfr_max, 3),
        "sensor_grain_intensity": _flt("sensor_grain_intensity", 0.0, 0.012, 4),
        "vsr_strength": _flt("vsr_strength", 0.42, 0.78, 2),
        "optical_warmth": _flt("optical_warmth", -0.08, 0.08, 3),
        "optical_contrast": _flt("optical_contrast", 0.94, 1.06, 3),
        "first_frame_strength": _flt("first_frame_strength", 0.68, 0.90, 2),
    }


def _active_dev_w4a8_ckpt() -> str:
    """Legacy compatibility shim: Dev W4A8 retired, routes cleanly to Pure Distilled W4A8."""
    return _default_distilled_w4a8_ckpt()


@dataclass(frozen=True)
class DynamicRouteDecision:
    track: Literal["distilled_w4a8_pro", "dev_w4a8_fast_pro"]
    temporal_tier: Literal["tier1_native_24", "tier2_12_to_24", "tier3_long_window"]
    spec_kwargs: Dict[str, Any]
    total_target_frames: int
    reason: str


def build_distilled_pro_kwargs(
    *,
    motion_level: MotionLevel = "medium",
    lighting: LightingMood = "daylight",
    shot_type: ShotType = "establishing",
    detail_weights: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Clean Vanilla Pure Distilled W4A8 baseline (strictly 0 LoRA, deterministic 8+3 Euler) with safe detail-weight hooks.

    When `detail_weights` is omitted or default, output is bit-for-bit identical to the frozen v1.2 baseline.
    When provided (by Director v7 or Studio UI), every weight is strictly clamped inside physically safe bounds.
    """
    w = sanitize_detail_weights(detail_weights, shot_type=shot_type)
    return {
        "base_slot": "fast_distilled",
        "transformer_path": _default_distilled_w4a8_ckpt(),
        "num_inference_steps": 8,
        "stage2_steps": int(w["stage2_steps"]),
        "video_cfg": 1.0,
        "audio_cfg": 1.0,
        "stg_scale": 0.0,
        "sampler": "euler",
        "stage1_ancestral_eta": 0.0,
        "stage2_sampler": "euler",
        "ancestral_eta": 0.0,
        "nag_scale": 0.0,
        "nag_tau": 2.5,
        "nag_alpha": 0.25,
        "nag_stage2_decay": 0.0,
        "text_amp_strength": float(w["text_amp_strength"]),
        "text_amp_blocks": str(w["text_amp_blocks"]),
        "text_amp_spatial_focus": float(w["text_amp_spatial_focus"]),
        "self_refiner_plan": "",
        "self_refiner_uncertainty": 0.08,
        "dfr_spatial_detail": bool(w["dfr_boost"] > 1e-4),
        "dfr_boost": float(w["dfr_boost"]),
        "sensor_grain_intensity": float(w["sensor_grain_intensity"]),
        "negative_prompt": "",
        "video_vae": _default_video_vae(),
        "loras": [],
    }


def build_dev_fast_pro_kwargs(
    *,
    motion_level: MotionLevel = "medium",
    lighting: LightingMood = "daylight",
    shot_type: ShotType = "acting",
) -> Dict[str, Any]:
    """Dev W4A8 Fast-Pro v2 parameters (~3.5-3.8 min / 5s 704p@24fps).

    Uses calibrated CFGGuider + cfg_rescale (avoids LtxAPGGuider's 3D global-norm collapse),
    gentle GE (1.25), early_cfg_cutoff (0.72-0.78), zero MagCache skipping, and 4-step
    anchor Stage-2 with low-eta (0.25) ancestral finish.
    """
    is_high = motion_level == "high" or shot_type == "physical_prop"
    is_portrait = shot_type in ("portrait", "acting")
    steps = 20 if is_high else 18
    cutoff = 0.78 if is_high else 0.72
    eta = 0.22 if is_portrait else 0.28
    spatial_focus = 0.15
    return {
        "base_slot": "primary_acting",
        "transformer_path": _active_dev_w4a8_ckpt(),
        "num_inference_steps": steps,
        "stage2_steps": 4,
        "stage2_lora_strength": 0.72,
        "video_cfg": 3.0,
        "audio_cfg": 7.0,
        "cfg_rescale": 0.0,
        "stg_scale": 0.0,
        "guider_mode": "cfg",
        "ge_gamma": 1.25,
        "early_cfg_cutoff": cutoff,
        "magcache_thresh": 0.0,
        "sampler": "euler",
        "stage2_sampler": "euler_ancestral",
        "ancestral_eta": eta,
        "text_amp_strength": 1.08,
        "text_amp_blocks": "36-47",
        "text_amp_spatial_focus": spatial_focus,
        "dfr_spatial_detail": False,
        "sensor_grain_intensity": 0.0,
        "negative_prompt": ANTI_OIL_REALISM_NEGATIVE,
        "video_vae": "nad",
        "loras": [],
    }


class DynamicShotRouter:
    """Dynamic per-shot engine & parameter modulator for short clips and 5-minute+ multi-shot films."""

    @staticmethod
    def route(
        *,
        shot_id: str,
        prompt: str,
        shot_type: ShotType = "establishing",
        motion_level: MotionLevel = "medium",
        lighting: LightingMood = "daylight",
        target_duration_s: float = 5.0,
        fps: int = 24,
        width: Optional[int] = None,
        height: Optional[int] = None,
        seed: int = 20261230,
        force_track: Optional[Literal["distilled_w4a8_pro", "dev_w4a8_fast_pro"]] = None,
        first_frame_path: Optional[str] = None,
        first_frame_strength: float = 0.82,
        camera_motion: Literal["static", "tracking"] = "static",
        detail_weights: Optional[Dict[str, Any]] = None,
    ) -> DynamicRouteDecision:
        def_w, def_h = _default_native_dims()
        width = int(def_w if width is None else width)
        height = int(def_h if height is None else height)
        target_frames = max(24, int(round(float(target_duration_s) * int(fps))))

        if force_track is not None:
            track = force_track
            reason = f"explicit_track={force_track}"
        else:
            # Single-track Pure Distilled W4A8 Pro v3 (Dev retired per user decision)
            track = "distilled_w4a8_pro"
            reason = f"pure_distilled_0lora_v3(shot_type={shot_type}, dur={target_duration_s}s, motion={motion_level})"

        if float(target_duration_s) >= 11.5:
            temporal_tier: Literal["tier1_native_24", "tier2_12_to_24", "tier3_long_window"] = "tier3_long_window"
            # Exact 8k+1 aligned window size: 169f (seg0 = 161+8) / 185f (seg>=1 = 17+160+8)
            num_frames_slot = 169
        else:
            temporal_tier = "tier1_native_24"
            # Exact 8k+1 >= target_frames (121 for 5s, 145 for 6s, 193 for 8s, 241 for 10s — ZERO stitching!)
            k = max(1, (target_frames - 1 + 7) // 8)
            num_frames_slot = 8 * k + 1

        base_kw = (
            build_dev_fast_pro_kwargs(motion_level=motion_level, lighting=lighting, shot_type=shot_type)
            if track == "dev_w4a8_fast_pro"
            else build_distilled_pro_kwargs(
                motion_level=motion_level,
                lighting=lighting,
                shot_type=shot_type,
                detail_weights=detail_weights,
            )
        )
        base_kw.update(
            {
                "shot_id": shot_id,
                "prompt": prompt,
                "width": int(width),
                "height": int(height),
                "num_frames": int(num_frames_slot),
                "fps": int(fps),
                "seed": int(seed),
                "two_stage": True,
                "save_latents": False,
                "camera_motion": camera_motion,
            }
        )
        if first_frame_path:
            base_kw["first_frame_path"] = first_frame_path
            base_kw["first_frame_strength"] = float(first_frame_strength)

        return DynamicRouteDecision(
            track=track,
            temporal_tier=temporal_tier,
            spec_kwargs=base_kw,
            total_target_frames=target_frames,
            reason=reason,
        )

    @staticmethod
    def build_spec(decision: DynamicRouteDecision) -> ShotSpec:
        return ShotSpec(**decision.spec_kwargs)


def apply_subtle_sensor_grain(
    frames_u8: np.ndarray,
    *,
    intensity: float = 0.008,
    seed: int = 42,
) -> np.ndarray:
    """Physically modeled luminance-weighted 35mm sensor micro-grain (opt-in only).

    Peaks in midtones/skin (Y ~ 0.45), smoothly drops to zero in deep shadows and specular highlights
    so skin loses digital 'too-clean' sterility without muddying blacks or clipping whites.
    """
    if float(intensity) <= 0.0:
        return frames_u8
    rng = np.random.default_rng(int(seed))
    x = frames_u8.astype(np.float32) / 255.0
    # Rec.709 luminance weight: 4*Y*(1-Y) peaks at 1.0 in midtones, 0.0 at 0 and 1
    luma = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
    mid_mask = np.clip(4.0 * luma * (1.0 - luma), 0.0, 1.0)[..., None]
    # 75% monochrome luma grain + 25% fine chroma photon noise (authentic 35mm emulsion)
    t, h, w, _ = x.shape
    mono = rng.standard_normal((t, h, w, 1), dtype=np.float32)
    chroma = rng.standard_normal((t, h, w, 3), dtype=np.float32)
    grain = (0.75 * mono + 0.25 * chroma) * float(intensity) * mid_mask
    out = np.clip((x + grain) * 255.0, 0.0, 255.0)
    return np.round(out).astype(np.uint8)
