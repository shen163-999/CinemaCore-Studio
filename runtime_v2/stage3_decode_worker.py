# -*- coding: utf-8 -*-
"""Stage 3 Isolated Subprocess: 8GB-Safe Dual-Track VAE Decode (Tiled NAD / Fast Conv VAE) + 48kHz Audio + Mux + QC.

Runs in an isolated process with 100% dedicated VRAM (after Stage 2 DiT has exited).
Supports `--vram-profile 8gb` (7.2 GiB strict memory fraction cap) and dual video VAE tracks:
  - `nad_tiled`: Native NAD Diffusion Video VAE with 8GB-safe spatial+temporal tiling ladder
  - `fast_conv`: Ultra-fast Conv VAE (~10s preview/draft track!)
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

_V2_ROOT = Path(__file__).resolve().parents[1]
if str(_V2_ROOT) not in sys.path:
    sys.path.insert(0, str(_V2_ROOT))

from core.env import apply_offline_env, bootstrap_gpu_runtime, load_engine_config, trim_process_ram_windows

apply_offline_env()
os.environ["TMP"] = str(_V2_ROOT / "tmp")
os.environ["TEMP"] = str(_V2_ROOT / "tmp")
os.makedirs(os.environ["TMP"], exist_ok=True)
_BOOT = bootstrap_gpu_runtime(enable_vmm=True, enable_ram_alloc=True)

import numpy as np
import soundfile as sf
import torch
from accelerate import init_empty_weights
from mmgp import offload as mmgp_offload

from core.continuity_engine import align_and_trim_av
from core.media_bus import deliver_industrial_master, resample_audio_to_bus_wav, write_intermediate_bus_video
from core.qc_gate import inspect_industrial_mp4
from runtime_v2.watchdog import HardwareWatchdog
from surgery.stream_safetensors import RawSafeTensorsReader


def _load_cfg(path: str, fallback: str) -> dict:
    try:
        with RawSafeTensorsReader(path) as rf:
            if "config" in rf.metadata:
                return json.loads(rf.metadata["config"])
    except Exception:
        pass
    return json.loads(Path(fallback).read_text(encoding="utf-8"))


def _tensor_to_u8(decoded: Any) -> np.ndarray:
    t = decoded if isinstance(decoded, torch.Tensor) else torch.cat([c.detach().cpu() for c in decoded], dim=0)
    t = t.detach().cpu()
    if t.ndim == 5:
        t = t[0]
    if t.ndim == 4 and t.shape[0] == 3 and t.shape[-1] != 3:
        t = t.permute(1, 2, 3, 0)
    if t.dtype == torch.uint8:
        return np.ascontiguousarray(t.numpy(), dtype=np.uint8)
    tf = t.float()
    if tf.min().item() < -0.1:
        tf = (tf + 1.0) * 127.5
    elif tf.max().item() <= 1.05:
        tf = tf * 255.0
    return np.ascontiguousarray(tf.clamp(0.0, 255.0).round().to(torch.uint8).numpy())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    cfg = load_engine_config()
    ltx = cfg["models"]["ltx25"]
    fallback_cfg = ltx["model_config"]

    vram_profile = job.get("vram_profile", "12gb")
    vae_mode = job.get("vae_mode", "nad_tiled")  # "nad_tiled" | "fast_conv"
    device = torch.device("cuda:0")
    dtype = torch.bfloat16

    if vram_profile == "8gb" and torch.cuda.is_available():
        total_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        torch.cuda.set_per_process_memory_fraction(min(0.95, 7.2 / total_gib), device=0)

    curve_p = Path(job["telemetry_jsonl"]) if job.get("telemetry_jsonl") else None
    watchdog = HardwareWatchdog(curve_p)
    watchdog.start()

    payload = torch.load(job["latents_pt"], map_location="cpu", weights_only=False)
    v_lat = payload["video_latent"]
    a_lat = payload["audio_latent"]
    meta = payload["meta"]
    width, height = int(meta["width"]), int(meta["height"])
    num_frames = int(meta["num_frames"])
    target_frames = int(meta.get("target_frames", num_frames - 1))
    fps = int(meta.get("fps", 24))
    seed = int(meta.get("seed", 101))
    vae_decode_seed = int(job.get("vae_decode_seed", 42))
    sensor_grain_intensity = float(job.get("sensor_grain_intensity", 0.0))

    # 1. Video VAE Decode (Dual-Track: Tiled NAD vs Fast Conv VAE)
    watchdog.set_stage(f"video_decode_{vae_mode}")
    t_v = time.perf_counter()
    from models.ltx2.ltx2 import _VAEContainer, _diffusion_vae_encoder_config, _make_diffusion_vae_postprocess, _make_vae_postprocess
    from models.ltx2.ltx_core.model.video_vae import (
        SpatialTilingConfig,
        TemporalTilingConfig,
        TilingConfig,
        VideoDecoderConfigurator,
        VideoEncoderConfigurator,
        decode_video_to_tensor as vae_decode_video_to_tensor,
    )
    from models.ltx2.ltx_core.model.video_vae.diffusion_video_decoder import DiffusionVideoDecoder

    is_fast = (vae_mode == "fast_conv")
    vae_path = ltx["video_vae_fast"] if is_fast else ltx["video_vae_nad"]
    v_cfg = copy.deepcopy(_load_cfg(vae_path, fallback_cfg))
    is_nad = (not is_fast) and (v_cfg.get("vae", {}).get("_class_name") == "CausalDiffusionVAE")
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
        v_vae, vae_path, postprocess_sd=post, default_dtype=dtype,
        writable_tensors=False, ignore_missing_keys=False, ignore_unused_weights=True,
    )
    dec = v_vae.decoder
    del v_vae
    dec.eval().requires_grad_(False).to(device)

    # 8GB-safe tiling ladder (fast first rung with automatic OOM fallback -> 0 OOM!)
    if is_fast:
        ladder: List[Tuple[str, TilingConfig]] = [
            ("fast_tiled_768px_64f", TilingConfig(
                spatial_config=SpatialTilingConfig(tile_size_in_pixels=768, tile_overlap_in_pixels=64),
                temporal_config=TemporalTilingConfig(tile_size_in_frames=64, tile_overlap_in_frames=16),
            )),
            ("fast_tiled_512px_48f", TilingConfig(
                spatial_config=SpatialTilingConfig(tile_size_in_pixels=512, tile_overlap_in_pixels=64),
                temporal_config=TemporalTilingConfig(tile_size_in_frames=48, tile_overlap_in_frames=16),
            )),
            ("fast_tiled_384px_32f", TilingConfig(
                spatial_config=SpatialTilingConfig(tile_size_in_pixels=384, tile_overlap_in_pixels=64),
                temporal_config=TemporalTilingConfig(tile_size_in_frames=32, tile_overlap_in_frames=8),
            )),
        ]
    elif vram_profile == "8gb":
        ladder = [
            ("nad_8gb_768px_48f", TilingConfig(
                spatial_config=SpatialTilingConfig(tile_size_in_pixels=768, tile_overlap_in_pixels=128),
                temporal_config=TemporalTilingConfig(tile_size_in_frames=48, tile_overlap_in_frames=16),
            )),
            ("nad_8gb_512px_48f", TilingConfig(
                spatial_config=SpatialTilingConfig(tile_size_in_pixels=512, tile_overlap_in_pixels=96),
                temporal_config=TemporalTilingConfig(tile_size_in_frames=48, tile_overlap_in_frames=16),
            )),
            ("nad_8gb_384px_40f", TilingConfig(
                spatial_config=SpatialTilingConfig(tile_size_in_pixels=384, tile_overlap_in_pixels=64),
                temporal_config=TemporalTilingConfig(tile_size_in_frames=40, tile_overlap_in_frames=8),
            )),
        ]
    else:
        total_vram_gib = (
            torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if torch.cuda.is_available()
            else 12.0
        )
        ladder = []
        # High-VRAM (>=16GB: RTX 3090 / 4080 / 4090 / 5080 / 5090) large-tile fast track with auto OOM fallback!
        if total_vram_gib >= 15.0:
            if num_frames <= 97 and (width * height) <= (1280 * 704):
                ladder.append(("nad_16gb_direct_full", None))
            ladder.append(("nad_16gb_1024px_96f", TilingConfig(
                spatial_config=SpatialTilingConfig(tile_size_in_pixels=1024, tile_overlap_in_pixels=128),
                temporal_config=TemporalTilingConfig(tile_size_in_frames=96, tile_overlap_in_frames=16),
            )))
        ladder.extend([
            ("nad_12gb_768px_80f", TilingConfig(
                spatial_config=SpatialTilingConfig(tile_size_in_pixels=768, tile_overlap_in_pixels=128),
                temporal_config=TemporalTilingConfig(tile_size_in_frames=80, tile_overlap_in_frames=16),
            )),
            ("nad_12gb_768px_64f", TilingConfig(
                spatial_config=SpatialTilingConfig(tile_size_in_pixels=768, tile_overlap_in_pixels=128),
                temporal_config=TemporalTilingConfig(tile_size_in_frames=64, tile_overlap_in_frames=16),
            )),
            ("nad_12gb_512px_48f", TilingConfig(
                spatial_config=SpatialTilingConfig(tile_size_in_pixels=512, tile_overlap_in_pixels=96),
                temporal_config=TemporalTilingConfig(tile_size_in_frames=48, tile_overlap_in_frames=16),
            )),
        ])

    frames_u8 = None
    used_tile = ""
    last_exc = None
    with torch.no_grad():
        for tag, tcfg in ladder:
            try:
                gen = torch.Generator(device=device).manual_seed(vae_decode_seed)
                out = vae_decode_video_to_tensor(
                    [v_lat.to(device=device, dtype=dtype)],
                    dec, tcfg, expected_frames=num_frames, expected_height=height, expected_width=width, generator=gen,
                )
                frames_u8 = _tensor_to_u8(out)
                used_tile = tag
                break
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if "out of memory" not in str(exc).lower() and not isinstance(exc, torch.cuda.OutOfMemoryError):
                    raise
                last_exc = exc
                torch.cuda.empty_cache()
    if frames_u8 is None:
        raise last_exc  # type: ignore[misc]

    del dec
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    video_decode_s = round(time.perf_counter() - t_v, 2)

    # 2. Audio VAE + 48kHz BWE Vocoder Decode
    watchdog.set_stage("audio_decode_48k")
    t_a = time.perf_counter()
    from models.ltx2.ltx_core.model.audio_vae import (
        VOCODER_COMFY_KEYS_FILTER,
        AudioDecoderConfigurator,
        AudioEncoderConfigurator,
        VocoderConfigurator,
        decode_audio as vae_decode_audio,
    )

    a_cfg = _load_cfg(ltx["audio_vae"], fallback_cfg)
    with init_empty_weights():
        a_vae = _VAEContainer(AudioEncoderConfigurator.from_config(a_cfg), AudioDecoderConfigurator.from_config(a_cfg))
    mmgp_offload.load_model_data(
        a_vae, ltx["audio_vae"], postprocess_sd=_make_vae_postprocess("audio_vae."),
        default_dtype=dtype, writable_tensors=False, ignore_missing_keys=False, ignore_unused_weights=False,
    )
    a_dec = a_vae.decoder.eval().requires_grad_(False).to(device)
    del a_vae

    voc_cfg = _load_cfg(ltx["vocoder"], fallback_cfg)
    with init_empty_weights():
        voc = VocoderConfigurator.from_config(voc_cfg)
    mmgp_offload.load_model_data(
        voc, ltx["vocoder"], postprocess_sd=None, default_dtype=dtype,
        writable_tensors=False, ignore_missing_keys=False, ignore_unused_weights=True,
    )
    voc.eval().requires_grad_(False).to(device)
    voc_sr = int(getattr(voc, "output_sampling_rate", 48000) or 48000)

    with torch.no_grad():
        dec_aud = vae_decode_audio(a_lat.to(device=device, dtype=dtype), a_dec, voc)
        aud_np = dec_aud.detach().float().cpu().numpy()

    del a_dec, voc, dec_aud
    gc.collect()
    trim_process_ram_windows()
    torch.cuda.empty_cache()
    audio_decode_s = round(time.perf_counter() - t_a, 2)

    # 3. Align & Mux (720p_16x9, FlashVSR OFF, BT.709 + EBU R128) + 7-Gate QC
    watchdog.set_stage("mux_and_qc")
    t_m = time.perf_counter()
    out_mp4 = Path(job["out_mp4"])
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    work_dir = out_mp4.parent / f"_work_{out_mp4.stem}"
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        v_bus = work_dir / "v_bus.mp4"
        a_bus = work_dir / "a_bus.wav"
        resample_audio_to_bus_wav(aud_np, src_sr=voc_sr, out_wav=a_bus, target_sr=48000)
        aud_48k, _ = sf.read(str(a_bus), dtype="float32")
        aligned = align_and_trim_av(frames_u8, aud_48k, target_frames, fps=fps, sr=48000, fade_ms=20.0)
        sf.write(str(a_bus), aligned.audio_main_48k, 48000, subtype="PCM_24")
        video_out_u8 = aligned.video_u8
        if sensor_grain_intensity > 1e-5:
            from core.dynamic_router import apply_subtle_sensor_grain
            video_out_u8 = apply_subtle_sensor_grain(
                video_out_u8, intensity=min(0.012, sensor_grain_intensity), seed=seed
            )
        write_intermediate_bus_video(video_out_u8, v_bus, fps=fps, crf=10)
        if job.get("save_wav"):
            shutil.copy2(a_bus, job["save_wav"])

        opt_warmth = float(job.get("optical_warmth", 0.0))
        opt_contrast = float(job.get("optical_contrast", 1.0))
        master_rep = deliver_industrial_master(
            v_bus, a_bus, out_mp4,
            delivery_profile="720p_16x9",
            loudness_mode=job.get("loudness_mode", "ambient"),
            fps=fps, crf=14,
            optical_warmth=max(-0.08, min(0.08, opt_warmth)),
            optical_contrast=max(0.92, min(1.08, opt_contrast)),
        )
        qc_rep = inspect_industrial_mp4(
            out_mp4, shot_kind=job.get("qc_kind", "general"), expect_16x9=True, expect_loudness=True,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    mux_s = round(time.perf_counter() - t_m, 2)

    curve = watchdog.stop()
    res = {
        "stage": "stage3_decode",
        "out_mp4": str(out_mp4),
        "vae_mode": vae_mode,
        "tile_used": used_tile,
        "timings_s": {
            "video_decode_s": video_decode_s,
            "audio_decode_s": audio_decode_s,
            "mux_and_qc_s": mux_s,
            "wall_s": round(time.perf_counter() - t0, 2),
        },
        "telemetry": curve,
        "master": master_rep,
        "qc": qc_rep,
    }
    Path(job["result_json"]).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("STAGE3_RESULT:" + json.dumps(res, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
