# -*- coding: utf-8 -*-
"""CinemaCore Standalone FlashVSR+ Turbo 1.5x / 2x Temporal Video Super-Resolution CLI (apps/upscale_cli.py).

Upscales any CinemaCore MP4 or 10-bit bus video using temporal-consistent FlashVSR+ Turbo
(10-bit streaming IO + 12f cosine overlap + sigma=32px luma alignment -> exact 16:9 1080p/2K BT.709 + QC).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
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
bootstrap_gpu_runtime(enable_vmm=True, enable_ram_alloc=True)

from core.media_bus import deliver_industrial_master, probe_media
from core.qc_gate import inspect_industrial_mp4
from plugins.mastering_pipeline import run_flashvsr_plus_headless


def _set_below_normal() -> None:
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass


def upscale_video_flashvsr(
    in_mp4: str | Path,
    out_mp4: str | Path,
    *,
    scale: float = 1.5,
    detail_strength: float = 0.58,
    audio_wav: Optional[str | Path] = None,
    loudness_mode: str = "keep",
    crf: int = 13,
) -> Dict[str, Any]:
    _set_below_normal()
    t0 = time.time()
    in_path = Path(in_mp4).resolve()
    out_path = Path(out_mp4).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not in_path.is_file():
        raise FileNotFoundError(f"Input video not found: {in_path}")

    cfg = load_engine_config()
    ffmpeg = str(cfg["environments"]["ffmpeg"])
    fdir = Path(cfg["models"]["aux"]["flashvsr_dir"])
    engine_label = (
        "FlashVSR+ Turbo"
        if (fdir / "turbo" / "FlashVSRPlus_Turbo_46b79520_dit.safetensors").is_file()
        else "FlashVSR v1.1"
    )
    wdir = Path(tempfile.mkdtemp(prefix="cc_vsr_"))
    try:
        vsr_bus = wdir / "vsr_bus.mp4"
        run_flashvsr_plus_headless(in_path, vsr_bus, scale=float(scale), fps=24, detail_strength=float(detail_strength))

        target_prof = "2k_16x9" if float(scale) >= 1.9 else "1080p_16x9_clean"
        if audio_wav and Path(audio_wav).is_file():
            master_rep = deliver_industrial_master(
                vsr_bus,
                Path(audio_wav),
                out_path,
                delivery_profile=target_prof,
                loudness_mode="ambient" if loudness_mode == "ambient" else "dialogue",
                fps=24,
                crf=int(crf),
            )
        else:
            # Extract lossless 48kHz PCM from source MP4 to preserve already-mastered audio cleanly
            src_wav = wdir / "src_audio.wav"
            meta = probe_media(in_path)
            if meta.get("has_audio"):
                subprocess.check_call([
                    ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(in_path), "-vn", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s24le", str(src_wav),
                ])
                if loudness_mode in ("dialogue", "ambient"):
                    master_rep = deliver_industrial_master(
                        vsr_bus, src_wav, out_path, delivery_profile=target_prof, loudness_mode=loudness_mode, fps=24, crf=int(crf)
                    )
                else:
                    # Direct 16:9 crop/scale + preserve original already-mastered loudness without double gain
                    w_t, h_t = (2560, 1440) if target_prof == "2k_16x9" else (1920, 1080)
                    vf = (
                        f"scale={w_t}:{h_t}:force_original_aspect_ratio=increase:flags=lanczos+accurate_rnd+full_chroma_int,"
                        f"crop={w_t}:{h_t},"
                        "scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=tv:sws_dither=ed,"
                        "format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
                    )
                    subprocess.check_call([
                        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                        "-i", str(vsr_bus), "-i", str(src_wav),
                        "-map", "0:v:0", "-map", "1:a:0",
                        "-vf", vf,
                        "-c:v", "libx264", "-preset", "medium", "-crf", str(int(crf)), "-tune", "film",
                        "-profile:v", "high", "-level:v", "5.0", "-pix_fmt", "yuv420p",
                        "-r", "24", "-fps_mode", "cfr",
                        "-colorspace", "bt709", "-color_primaries", "bt709",
                        "-color_trc", "bt709", "-color_range", "tv",
                        "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2",
                        "-movflags", "+faststart", "-shortest",
                        str(out_path),
                    ])
                    master_rep = {"out_mp4": str(out_path), "delivery_profile": target_prof, "width": w_t, "height": h_t}
            else:
                shutil.copy2(vsr_bus, out_path)
                master_rep = {"out_mp4": str(out_path), "delivery_profile": target_prof}

        qc_rep = inspect_industrial_mp4(out_path, shot_kind="general", expect_16x9=True, expect_loudness=True)
        qc_file = Path(str(out_path)[:-4] + ".qc.json")
        qc_file.write_text(
            json.dumps(
                {"qc": qc_rep, "upscale": {"engine": engine_label, "scale": scale, "detail_strength": detail_strength}},
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )
        return {
            "ok": True,
            "in_mp4": str(in_path),
            "out_mp4": str(out_path),
            "engine": engine_label,
            "scale": float(scale),
            "detail_strength": float(detail_strength),
            "master": master_rep,
            "qc": qc_rep,
            "wall_time_s": round(time.time() - t0, 2),
        }
    finally:
        shutil.rmtree(wdir, ignore_errors=True)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CinemaCore FlashVSR+ Turbo Video Super-Resolution CLI")
    ap.add_argument("--in", dest="in_mp4", required=True)
    ap.add_argument("--out", dest="out_mp4", required=True)
    ap.add_argument("--scale", type=float, default=1.5, choices=[1.5, 2.0])
    ap.add_argument("--detail-strength", type=float, default=0.58, help="Optical soft-detail blend strength (0.40 soft..0.85 crisp, default 0.58)")
    ap.add_argument("--audio-wav", default=None)
    ap.add_argument("--loudness", default="keep", choices=["keep", "dialogue", "ambient"])
    ap.add_argument("--crf", type=int, default=13)
    args = ap.parse_args(argv)
    res = upscale_video_flashvsr(
        args.in_mp4,
        args.out_mp4,
        scale=args.scale,
        detail_strength=args.detail_strength,
        audio_wav=args.audio_wav,
        loudness_mode=args.loudness,
        crf=args.crf,
    )
    print("CINEMACORE_UPSCALE_JSON:" + json.dumps(res, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
