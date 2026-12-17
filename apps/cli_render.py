# -*- coding: utf-8 -*-
"""CinemaCore Industrial Single-Command Production CLI (apps/cli_render.py).

Unifies the entire verified Pure Distilled W4A8 + Native NAD + Industrial A/V Master + Zero-GPU QC Gate
into a single deterministic command usable directly from terminal, batch scripts, or AIWorkflow.

Example:
  .venv/Scripts/python.exe apps/cli_render.py \
      --prompt "Intimate 35mm close-up..." \
      --out outputs/shot_01.mp4 \
      --duration 5.0 --delivery 720p_16x9 --loudness dialogue
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

_CINEMACORE_ROOT = str(Path(__file__).resolve().parents[1])
if _CINEMACORE_ROOT not in sys.path:
    sys.path.insert(0, _CINEMACORE_ROOT)

from core.env import apply_offline_env, bootstrap_gpu_runtime, load_engine_config

apply_offline_env()

from core.dynamic_router import DynamicShotRouter, sanitize_detail_weights
from core.media_bus import deliver_industrial_master
from core.qc_gate import inspect_industrial_mp4


def _set_below_normal_priority() -> None:
    """Keep Windows desktop & browser responsive during GPU rendering."""
    if os.name == "nt":
        try:
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass


def render_industrial_shot(
    *,
    prompt: str,
    out_mp4: str | Path,
    shot_id: Optional[str] = None,
    duration_s: float = 5.0,
    shot_type: str = "acting",
    motion_level: str = "medium",
    lighting: str = "daylight",
    camera_motion: str = "static",
    seed: int = 20261230,
    first_frame_path: Optional[str] = None,
    first_frame_strength: float = 0.80,
    delivery_profile: str = "720p_16x9",
    vsr_strength: float = 0.58,
    loudness_mode: str = "dialogue",
    crf: int = 14,
    save_handoff_png: Optional[str] = None,
    work_dir: Optional[str] = None,
    transformer_budget_mb: Optional[int] = None,
    run_qc: bool = True,
    detail_weights: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute end-to-end Pure Distilled W4A8 render -> Industrial Master -> Zero-GPU QC Gate."""
    _set_below_normal_priority()
    t0 = time.time()
    # Line-1 GPU/mmgp bootstrap BEFORE importing torch/safetensors (Windows/Linux stability invariant)
    bootstrap_gpu_runtime(enable_vmm=True, enable_ram_alloc=True)
    from core.sampler_loop import CinemaCoreEngine
    from core.text_pool import cache_path_for_prompt

    cfg = load_engine_config()
    hw_cfg = cfg.get("hardware", {})
    eff_budget_mb = int(
        hw_cfg.get("transformer_budget_mb", 7500)
        if transformer_budget_mb is None
        else transformer_budget_mb
    )
    native_w = int(hw_cfg.get("native_width", 1280) or 1280)
    native_h = int(hw_cfg.get("native_height", 704) or 704)

    out_path = Path(out_mp4).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sid = (shot_id or out_path.stem).strip() or "shot_01"

    merged_w = dict(detail_weights or {})
    merged_w.setdefault("vsr_strength", float(vsr_strength))
    merged_w.setdefault("first_frame_strength", float(first_frame_strength))
    clean_w = sanitize_detail_weights(merged_w, shot_type=shot_type)

    decision = DynamicShotRouter.route(
        shot_id=sid,
        prompt=prompt,
        shot_type=shot_type,  # type: ignore[arg-type]
        motion_level=motion_level,  # type: ignore[arg-type]
        lighting=lighting,  # type: ignore[arg-type]
        target_duration_s=float(duration_s),
        fps=24,
        width=native_w,
        height=native_h,
        seed=int(seed),
        first_frame_path=first_frame_path,
        first_frame_strength=float(clean_w["first_frame_strength"]),
        camera_motion=camera_motion,  # type: ignore[arg-type]
        detail_weights=clean_w,
    )
    spec = DynamicShotRouter.build_spec(decision)

    own_tmp = False
    if work_dir:
        wdir = Path(work_dir).resolve()
        wdir.mkdir(parents=True, exist_ok=True)
    else:
        wdir = Path(tempfile.mkdtemp(prefix=f"cc_cli_{sid}_"))
        own_tmp = True

    engine = CinemaCoreEngine(transformer_budget_mb=eff_budget_mb)
    text_cache_hit = cache_path_for_prompt(spec.prompt).is_file()
    try:
        if decision.temporal_tier == "tier3_long_window":
            render_rep = engine.render_long_window_shot(
                spec,
                wdir,
                total_target_frames=decision.total_target_frames,
                segment_target_frames=161,
                overlap_frames=25,
            )
        else:
            render_rep = engine.render_shot(spec, wdir)

        video_bus = Path(render_rep["video_bus_mp4"])
        audio_bus = Path(render_rep["audio_bus_wav"])

        handoff_saved: Optional[str] = None
        if save_handoff_png and render_rep.get("handoff_frame_png"):
            src_ho = Path(render_rep["handoff_frame_png"])
            if src_ho.is_file():
                dst_ho = Path(save_handoff_png).resolve()
                dst_ho.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_ho, dst_ho)
                handoff_saved = str(dst_ho)

        # Release LTX-2.5 VRAM completely BEFORE optional FlashVSR+ neural super-resolution
        engine.release()

        prof_low = str(delivery_profile).lower()
        actual_delivery = prof_low
        if prof_low in ("1080p_flashvsr", "2k_flashvsr"):
            from plugins.mastering_pipeline import run_flashvsr_plus_headless

            vsr_scale = 2.0 if prof_low == "2k_flashvsr" else 1.5
            vsr_bus = wdir / f"{sid}_flashvsr_{vsr_scale:.1f}x_bus.mp4"
            run_flashvsr_plus_headless(video_bus, vsr_bus, scale=vsr_scale, fps=24, detail_strength=float(clean_w["vsr_strength"]))
            video_bus = vsr_bus
            actual_delivery = "2k_16x9" if prof_low == "2k_flashvsr" else "1080p_16x9_clean"

        master_rep = deliver_industrial_master(
            video_bus,
            audio_bus,
            out_path,
            delivery_profile=actual_delivery,
            loudness_mode=loudness_mode,
            fps=24,
            crf=int(crf),
            optical_warmth=float(clean_w["optical_warmth"]),
            optical_contrast=float(clean_w["optical_contrast"]),
        )

        qc_rep: Optional[Dict[str, Any]] = None
        if run_qc:
            qc_kind = (
                "portrait" if shot_type in ("portrait", "acting")
                else ("tactile" if shot_type == "tactile" else ("night_walk" if lighting in ("neon_night", "low_light") else "general"))
            )
            qc_rep = inspect_industrial_mp4(
                out_path,
                shot_kind=qc_kind,
                expect_16x9=(str(delivery_profile).lower() != "native_704p"),
                expect_loudness=True,
            )

        return {
            "ok": True,
            "shot_id": sid,
            "out_mp4": str(out_path),
            "track": decision.track,
            "temporal_tier": decision.temporal_tier,
            "route_reason": decision.reason,
            "seed": int(seed),
            "duration_s": float(duration_s),
            "lighting": lighting,
            "shot_type": shot_type,
            "applied_weights": clean_w,
            "text_cache_hit": bool(text_cache_hit),
            "handoff_frame_png": handoff_saved,
            "render_timings": render_rep.get("timings"),
            "render_telemetry": render_rep.get("telemetry"),
            "master": master_rep,
            "qc": qc_rep,
            "wall_time_s": round(time.time() - t0, 2),
        }
    finally:
        try:
            engine.release()
        except Exception:
            pass
        if own_tmp:
            shutil.rmtree(wdir, ignore_errors=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="CinemaCore Industrial Shot Renderer (Pure Distilled W4A8 + Native NAD)")
    ap.add_argument("--prompt", required=True, help="Scene / acting prompt")
    ap.add_argument("--out", required=True, help="Output mastered .mp4 path")
    ap.add_argument("--shot-id", default=None, help="Optional shot identifier")
    ap.add_argument("--duration", type=float, default=5.0, help="Target duration in seconds (default: 5.0)")
    ap.add_argument(
        "--shot-type",
        default="acting",
        choices=["establishing", "ambient", "tactile", "portrait", "acting", "physical_prop", "long_take"],
    )
    ap.add_argument("--motion", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--lighting", default="daylight", choices=["daylight", "low_light", "neon_night", "indoor_warm"])
    ap.add_argument("--camera-motion", default="static", choices=["static", "tracking"])
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--first-frame", default=None, help="Optional I2V starting anchor image path")
    ap.add_argument("--first-frame-strength", type=float, default=0.80)
    ap.add_argument(
        "--delivery",
        default="720p_16x9",
        choices=["720p_16x9", "1080p_16x9", "1080p_flashvsr", "2k_flashvsr", "native_704p"],
    )
    ap.add_argument("--vsr-strength", type=float, default=0.58, help="FlashVSR optical soft-detail blend strength (default 0.58)")
    ap.add_argument("--text-amp", type=float, default=1.0, help="Transformer late-block attn2 cross-attention weight (0.90..1.15)")
    ap.add_argument("--text-amp-blocks", default="36-47", choices=["36-47", "30-47"], help="Transformer block range for attn2 weight")
    ap.add_argument("--text-amp-focus", type=float, default=0.0, help="Center Gaussian spatial attention focus (0.00..0.25)")
    ap.add_argument("--stage2-steps", type=int, default=3, choices=[3, 4], help="Stage-2 high-res detail refinement steps (3 or 4)")
    ap.add_argument("--dfr-boost", type=float, default=0.0, help="Latent spatial high-frequency detail weight (0.00..0.06, <=0.02 portrait)")
    ap.add_argument("--sensor-grain", type=float, default=0.0, help="Rec.709 midtone 35mm sensor micro-grain weight (0.000..0.012)")
    ap.add_argument("--optical-warmth", type=float, default=0.0, help="Subtle BT.709 warmth colorbalance (-0.08..+0.08)")
    ap.add_argument("--optical-contrast", type=float, default=1.0, help="Subtle BT.709 micro-contrast (0.94..1.06)")
    ap.add_argument("--loudness", default="dialogue", choices=["dialogue", "ambient"])
    ap.add_argument("--crf", type=int, default=14)
    ap.add_argument("--save-handoff", default=None, help="Optional path to save sharpest native handoff PNG")
    ap.add_argument("--work-dir", default=None, help="Optional scratch directory (auto-cleaned if omitted)")
    ap.add_argument("--budget-mb", type=int, default=None, help="Override hardware-adapted transformer VRAM budget in MiB")
    ap.add_argument("--skip-qc", action="store_true", help="Skip zero-GPU industrial QC gate")
    ap.add_argument("--qc-json", default=None, help="Optional path to write full JSON result + QC report")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    detail_weights = {
        "text_amp_strength": args.text_amp,
        "text_amp_blocks": args.text_amp_blocks,
        "text_amp_spatial_focus": args.text_amp_focus,
        "stage2_steps": args.stage2_steps,
        "dfr_boost": args.dfr_boost,
        "sensor_grain_intensity": args.sensor_grain,
        "vsr_strength": args.vsr_strength,
        "optical_warmth": args.optical_warmth,
        "optical_contrast": args.optical_contrast,
        "first_frame_strength": args.first_frame_strength,
    }
    res = render_industrial_shot(
        prompt=args.prompt,
        out_mp4=args.out,
        shot_id=args.shot_id,
        duration_s=args.duration,
        shot_type=args.shot_type,
        motion_level=args.motion,
        lighting=args.lighting,
        camera_motion=args.camera_motion,
        seed=args.seed,
        first_frame_path=args.first_frame,
        first_frame_strength=args.first_frame_strength,
        delivery_profile=args.delivery,
        vsr_strength=args.vsr_strength,
        loudness_mode=args.loudness,
        crf=args.crf,
        save_handoff_png=args.save_handoff,
        work_dir=args.work_dir,
        transformer_budget_mb=args.budget_mb,
        run_qc=not args.skip_qc,
        detail_weights=detail_weights,
    )
    if args.qc_json:
        qp = Path(args.qc_json).resolve()
        qp.parent.mkdir(parents=True, exist_ok=True)
        qp.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("CINEMACORE_RESULT_JSON:" + json.dumps(res, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
