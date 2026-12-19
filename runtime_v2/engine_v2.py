# -*- coding: utf-8 -*-
"""CinemaCore V2 Dynamic — 3-Stage Subprocess-Isolated Engine Orchestrator (runtime_v2/engine_v2.py).

Strictly isolates:
  Stage 1 (Text Encoder, serial proj <=2.6G + disk cache) -> process exit (100% VRAM/RAM freed)
  Stage 2 (Dynamic Layer-2 Dual-Stream Async DiT, 12gb/8gb) -> process exit (100% VRAM/RAM freed)
  Stage 3 (8GB-safe Tiled NAD / Fast Conv VAE + 48kHz Vocoder + Mux) -> process exit
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

V2_ROOT = Path(__file__).resolve().parents[1]
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

from core.paths_v2 import resolve_v2_path

RUNTIME_DIR = V2_ROOT / "runtime_v2"
GPU_PYTHON = str(resolve_v2_path("gpu_python"))
DEFAULT_CKPT = str(V2_ROOT / "models" / "ltx25_distilled_v2_dehydrated.safetensors")


def _run_stage(script_name: str, job_payload: Dict[str, Any], job_json: Path, res_json: Path) -> Dict[str, Any]:
    job_payload["result_json"] = str(res_json)
    job_json.parent.mkdir(parents=True, exist_ok=True)
    job_json.write_text(json.dumps(job_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.run(
        [GPU_PYTHON, "-u", str(RUNTIME_DIR / script_name), "--job", str(job_json)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        err_p = job_json.with_suffix(".err.log")
        err_p.write_text(f"STDOUT:\n{proc.stdout}\n\nSTDERR:\n{proc.stderr}", encoding="utf-8")
        raise RuntimeError(f"{script_name} failed (rc={proc.returncode}); see {err_p}\n{proc.stderr[-1500:]}")
    res = json.loads(res_json.read_text(encoding="utf-8"))
    res["subprocess_wall_s"] = round(time.perf_counter() - t0, 2)
    return res


def run_stage3_and_optional_vsr(
    *,
    latents_pt: str | Path,
    out_mp4: str | Path,
    work_dir: str | Path,
    vram_profile: str = "auto",
    vae_mode: str = "nad_tiled",
    delivery: str = "720p_16x9",
    loudness_mode: str = "ambient",
    qc_kind: str = "general",
    optical_warmth: float = 0.0,
    optical_contrast: float = 1.0,
    sensor_grain_intensity: float = 0.0,
    vae_decode_seed: int = 42,
    vsr_strength: float = 0.58,
) -> Dict[str, Any]:
    """Run Stage 3 decode (+ optional isolated Stage 4 FlashVSR 1080p/2K) WITHOUT rerunning DiT!"""
    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    out_p = Path(out_mp4)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    want_vsr = delivery in ("1080p_flashvsr", "2k_flashvsr")
    base_mp4 = (wdir / f"{out_p.stem}_base720p.mp4") if want_vsr else out_p

    print(f"[V2_PROGRESS] stage=stage3_decode vae_mode={vae_mode} delivery={delivery}", flush=True)
    s3_res = _run_stage(
        "stage3_decode_worker.py",
        {
            "latents_pt": str(latents_pt),
            "out_mp4": str(base_mp4),
            "save_wav": str(out_p.with_suffix(".wav")),
            "vram_profile": vram_profile,
            "vae_mode": vae_mode,
            "loudness_mode": loudness_mode,
            "qc_kind": qc_kind,
            "optical_warmth": float(optical_warmth),
            "optical_contrast": float(optical_contrast),
            "sensor_grain_intensity": float(sensor_grain_intensity),
            "vae_decode_seed": int(vae_decode_seed),
            "telemetry_jsonl": str(wdir / "stage3_telemetry_1hz.jsonl"),
        },
        wdir / "stage3_job.json",
        wdir / "stage3_res.json",
    )

    s4_res = None
    if want_vsr:
        print(f"[V2_PROGRESS] stage=stage4_flashvsr delivery={delivery} strength={vsr_strength}", flush=True)
        t_vsr = time.perf_counter()
        scale = "2.0" if delivery == "2k_flashvsr" else "1.5"
        vsr_script = str(V2_ROOT / "apps" / "upscale_cli.py")
        cmd = [
            GPU_PYTHON, "-u", vsr_script,
            "--in", str(base_mp4),
            "--out", str(out_p),
            "--scale", scale,
            "--strength", str(round(float(vsr_strength), 3)),
            "--loudness", "keep",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            err_p = wdir / "stage4_vsr.err.log"
            err_p.write_text(f"STDOUT:\n{proc.stdout}\n\nSTDERR:\n{proc.stderr}", encoding="utf-8")
            raise RuntimeError(f"FlashVSR stage4 failed (rc={proc.returncode}); see {err_p}\n{proc.stderr[-1200:]}")
        s4_res = {
            "stage": "stage4_flashvsr",
            "delivery": delivery,
            "scale": float(scale),
            "vsr_strength": float(vsr_strength),
            "out_mp4": str(out_p),
            "wall_s": round(time.perf_counter() - t_vsr, 2),
        }
    return {"stage3": s3_res, "stage4_vsr": s4_res, "out_mp4": str(out_p)}


def run_v2_pipeline(
    *,
    prompt: str,
    out_mp4: str | Path,
    work_dir: str | Path,
    vram_profile: str = "auto",
    vae_mode: str = "nad_tiled",
    delivery: str = "720p_16x9",
    checkpoint: str = DEFAULT_CKPT,
    seed: int = 101,
    duration_s: float = 4.0,
    width: int = 1280,
    height: int = 704,
    fps: int = 24,
    stage2_steps: int = 3,
    first_frame_path: Optional[str] = None,
    first_frame_strength: float = 0.80,
    text_amp_strength: float = 1.0,
    text_amp_blocks: str = "36-47",
    text_amp_spatial_focus: float = 0.0,
    dfr_boost: float = 0.0,
    sensor_grain_intensity: float = 0.0,
    optical_warmth: float = 0.0,
    optical_contrast: float = 1.0,
    vsr_strength: float = 0.58,
    vae_decode_seed: int = 42,
    loudness_mode: str = "ambient",
    qc_kind: str = "general",
    force_cold_text: bool = False,
    skip_decode: bool = False,
    commander_mode: str = "off",
    commander_preset: str = "conservative",
    commander_weights: Optional[str] = None,
    scene_id: str = "scene",
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    out_p = Path(out_mp4)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Stage 1: Isolated Text Encoder (Serial Projection + Disk Cache)
    print(f"[V2_PROGRESS] stage=stage1_text force_cold={force_cold_text}", flush=True)
    s1_res = _run_stage(
        "stage1_text_worker.py",
        {
            "prompt": prompt,
            "negative_prompt": "",
            "force": force_cold_text,
            "telemetry_jsonl": str(wdir / "stage1_telemetry_1hz.jsonl"),
        },
        wdir / "stage1_job.json",
        wdir / "stage1_res.json",
    )
    pos_pt = s1_res["paths"][prompt]

    # Stage 2: Isolated Dynamic Dual-Stream Async DiT
    print(f"[V2_PROGRESS] stage=stage2_dit profile={vram_profile} commander={commander_mode}/{commander_preset}", flush=True)
    lat_pt = wdir / "stage2_latents.pt"
    s2_res = _run_stage(
        "stage2_dit_worker.py",
        {
            "checkpoint": checkpoint,
            "vram_profile": vram_profile,
            "pos_embed_pt": pos_pt,
            "out_latents_pt": str(lat_pt),
            "width": width,
            "height": height,
            "fps": fps,
            "duration_s": duration_s,
            "seed": seed,
            "stage2_steps": int(stage2_steps),
            "first_frame_path": first_frame_path,
            "first_frame_strength": float(first_frame_strength),
            "text_amp_strength": float(text_amp_strength),
            "text_amp_blocks": str(text_amp_blocks or "36-47"),
            "text_amp_spatial_focus": float(text_amp_spatial_focus),
            "dfr_boost": float(dfr_boost),
            "telemetry_jsonl": str(wdir / "stage2_telemetry_1hz.jsonl"),
            "commander_mode": commander_mode,
            "commander_preset": commander_preset,
            "commander_weights": commander_weights,
            "commander_telemetry_jsonl": str(wdir / "commander_telemetry.jsonl"),
            "scene_id": scene_id,
            "run_id": run_id or f"{scene_id}_{vram_profile}_{commander_mode}_{commander_preset}",
        },
        wdir / "stage2_job.json",
        wdir / "stage2_res.json",
    )

    # Stage 3 (+ optional Stage 4 FlashVSR): Isolated 8GB-Safe Dual-Track VAE Decode + 48kHz Vocoder + Mux
    s3_res = None
    s4_res = None
    if not skip_decode:
        dec_out = run_stage3_and_optional_vsr(
            latents_pt=lat_pt,
            out_mp4=out_p,
            work_dir=wdir,
            vram_profile=vram_profile,
            vae_mode=vae_mode,
            delivery=delivery,
            loudness_mode=loudness_mode,
            qc_kind=qc_kind,
            optical_warmth=optical_warmth,
            optical_contrast=optical_contrast,
            sensor_grain_intensity=sensor_grain_intensity,
            vae_decode_seed=vae_decode_seed,
            vsr_strength=vsr_strength,
        )
        s3_res = dec_out["stage3"]
        s4_res = dec_out["stage4_vsr"]

    print(f"[V2_PROGRESS] stage=done wall_s={round(time.perf_counter() - t0, 2)}", flush=True)
    summary = {
        "vram_profile": vram_profile,
        "vae_mode": vae_mode,
        "delivery": delivery,
        "checkpoint": checkpoint,
        "prompt": prompt,
        "seed": seed,
        "duration_s": duration_s,
        "loudness_mode": loudness_mode,
        "commander_mode": commander_mode,
        "commander_preset": commander_preset,
        "out_mp4": str(out_p) if not skip_decode else None,
        "latents_pt": str(lat_pt),
        "stage1": s1_res,
        "stage2": s2_res,
        "stage3": s3_res,
        "stage4_vsr": s4_res,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    (wdir / "v2_run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="CinemaCore V2 Dynamic 3-Stage Engine CLI")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--vram-profile", choices=["auto", "12gb", "8gb"], default="auto")
    ap.add_argument("--vae-mode", choices=["nad_tiled", "fast_conv"], default="nad_tiled")
    ap.add_argument("--delivery", choices=["720p_16x9", "1080p_flashvsr", "2k_flashvsr"], default="720p_16x9")
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--duration", type=float, default=4.0)
    ap.add_argument("--stage2-steps", type=int, choices=[3, 4], default=3)
    ap.add_argument("--first-frame", default=None)
    ap.add_argument("--first-frame-strength", type=float, default=0.80)
    ap.add_argument("--text-amp-strength", type=float, default=1.0)
    ap.add_argument("--text-amp-blocks", choices=["36-47", "30-47"], default="36-47")
    ap.add_argument("--text-amp-spatial-focus", type=float, default=0.0)
    ap.add_argument("--dfr-boost", type=float, default=0.0)
    ap.add_argument("--sensor-grain", type=float, default=0.0)
    ap.add_argument("--optical-warmth", type=float, default=0.0)
    ap.add_argument("--optical-contrast", type=float, default=1.0)
    ap.add_argument("--vsr-strength", type=float, default=0.58)
    ap.add_argument("--vae-decode-seed", type=int, default=42)
    ap.add_argument("--loudness", choices=["ambient", "dialogue"], default="ambient")
    ap.add_argument("--force-cold-text", action="store_true")
    ap.add_argument("--commander", choices=["off", "rule", "mlp", "telemetry"], default="rule")
    ap.add_argument("--commander-preset", choices=["conservative", "balanced", "turbo", "off"], default="conservative")
    ap.add_argument("--commander-weights", default=None)
    ap.add_argument("--stage3-only", action="store_true", help="Zero-rerun DiT upgrade decode from existing latents!")
    ap.add_argument("--latents", default=None, help="Existing stage2_latents.pt for --stage3-only")
    args = ap.parse_args()

    if args.stage3_only:
        if not args.latents:
            raise SystemExit("--stage3-only requires --latents <stage2_latents.pt>")
        res = run_stage3_and_optional_vsr(
            latents_pt=args.latents,
            out_mp4=args.out,
            work_dir=args.work_dir,
            vram_profile=args.vram_profile,
            vae_mode=args.vae_mode,
            delivery=args.delivery,
            loudness_mode=args.loudness,
            optical_warmth=args.optical_warmth,
            optical_contrast=args.optical_contrast,
            sensor_grain_intensity=args.sensor_grain,
            vae_decode_seed=args.vae_decode_seed,
            vsr_strength=args.vsr_strength,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if not args.prompt.strip():
        raise SystemExit("--prompt is required unless --stage3-only is set")

    res = run_v2_pipeline(
        prompt=args.prompt,
        out_mp4=args.out,
        work_dir=args.work_dir,
        vram_profile=args.vram_profile,
        vae_mode=args.vae_mode,
        delivery=args.delivery,
        checkpoint=args.checkpoint,
        seed=args.seed,
        duration_s=args.duration,
        stage2_steps=args.stage2_steps,
        first_frame_path=args.first_frame,
        first_frame_strength=args.first_frame_strength,
        text_amp_strength=args.text_amp_strength,
        text_amp_blocks=args.text_amp_blocks,
        text_amp_spatial_focus=args.text_amp_spatial_focus,
        dfr_boost=args.dfr_boost,
        sensor_grain_intensity=args.sensor_grain,
        optical_warmth=args.optical_warmth,
        optical_contrast=args.optical_contrast,
        vsr_strength=args.vsr_strength,
        vae_decode_seed=args.vae_decode_seed,
        loudness_mode=args.loudness,
        force_cold_text=args.force_cold_text,
        commander_mode=args.commander,
        commander_preset=args.commander_preset,
        commander_weights=args.commander_weights,
    )
    print(json.dumps({
        "vram_profile": res["vram_profile"],
        "vae_mode": res["vae_mode"],
        "total_wall_s": res["total_wall_s"],
        "stage1_s": res["stage1"]["subprocess_wall_s"],
        "stage2_s": res["stage2"]["subprocess_wall_s"],
        "stage3_s": res["stage3"]["subprocess_wall_s"] if res["stage3"] else 0.0,
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
