# -*- coding: utf-8 -*-
"""Stage 2 Isolated Subprocess: Deterministic Dual-Stream Async Ping-Pong DiT Worker.

Runs completely outside ComfyUI and without MMGP transformer offload:
  1. Applies `--vram-profile auto|12gb|8gb` (`8gb` strictly caps CUDA at 7.2 GiB via set_per_process_memory_fraction).
  2. Loads dehydrated 11.502 GiB checkpoint via 100% dynamic `quant_map` streaming loader (0 persistent mmap).
  3. Dynamically computes `Hot_VRAM_Budget` -> partitions Hot VRAM pool vs Cold CPU pool.
  4. Pre-allocates static 512MB CPU pinned ring buffer + GPU dual Ping-Pong buffers (`async_streamer.py`).
  5. Executes full Audio+Video Stage-1 (8-step Distilled Euler) -> 2x Spatial Upsampler -> Stage-2 (3-step Euler).
  6. Saves Stage-2 `video_latent` + `audio_latent` to disk and exits completely (100% VRAM/RAM reclaimed).
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_V2_ROOT = Path(__file__).resolve().parents[1]
if str(_V2_ROOT) not in sys.path:
    sys.path.insert(0, str(_V2_ROOT))

# Configure offline env + attention mode WITHOUT enabling MMGP offload on our custom DiT streamer
from core.env import apply_offline_env, ensure_vendor_on_path, load_engine_config, trim_process_ram_windows

apply_offline_env()
os.environ["TMP"] = str(_V2_ROOT / "tmp")
os.environ["TEMP"] = str(_V2_ROOT / "tmp")
os.makedirs(os.environ["TMP"], exist_ok=True)
ensure_vendor_on_path()

import mmgp  # noqa: F401
from mmgp import offload as mmgp_offload

# Auto-detect optimal attention backend per GPU architecture (SM120/SM89 -> sage2; RTX 30/20 -> sage/sdpa fallback)
try:
    from shared.attention import get_default_attention_mode
    mmgp_offload.shared_state["_attention"] = get_default_attention_mode() or "sdpa"
except Exception:
    mmgp_offload.shared_state["_attention"] = "sdpa"

import numpy as np
import torch
from accelerate import init_empty_weights
from PIL import Image

from runtime_v2.async_streamer import DualStreamAsyncStreamer
from runtime_v2.dynamic_loader import inspect_ltx_v2_header, load_ltx_v2_dynamic
from runtime_v2.vram_budget import apply_vram_profile_and_partition
from runtime_v2.watchdog import HardwareWatchdog
from surgery.stream_safetensors import RawSafeTensorsReader

DISTILLED_S1_SIGMAS = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]
DISTILLED_S2_SIGMAS_3 = [0.85, 0.725, 0.4219, 0.0]
DISTILLED_S2_SIGMAS_4 = [0.85, 0.725, 0.4219, 0.18, 0.0]


def _load_cfg(path: str, fallback: str) -> dict:
    try:
        with RawSafeTensorsReader(path) as rf:
            if "config" in rf.metadata:
                return json.loads(rf.metadata["config"])
    except Exception:
        pass
    return json.loads(Path(fallback).read_text(encoding="utf-8"))


def _extract_vae_per_channel_stats_and_encode_i2v(
    *,
    vae_path: str,
    fallback_cfg: str,
    first_frame_path: Optional[str],
    s1_w: int,
    s1_h: int,
    s2_w: int,
    s2_h: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Tuple[torch.nn.Module, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Briefly load VideoEncoder ONLY -> extract per_channel_statistics + optional I2V latents -> free 100% immediately!"""
    from models.ltx2.ltx2 import _VAEContainer, _diffusion_vae_encoder_config, _make_diffusion_vae_postprocess, _make_vae_postprocess
    from models.ltx2.ltx_core.model.video_vae import VideoDecoderConfigurator, VideoEncoderConfigurator, encode_video as vae_encode_video
    from models.ltx2.ltx_core.model.video_vae.diffusion_video_decoder import DiffusionVideoDecoder

    v_cfg = copy.deepcopy(_load_cfg(vae_path, fallback_cfg))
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
        v_vae, vae_path, postprocess_sd=post, default_dtype=dtype,
        writable_tensors=False, ignore_missing_keys=False, ignore_unused_weights=True,
    )
    enc = v_vae.encoder
    del v_vae
    enc.eval().requires_grad_(False)
    stats_mod = copy.deepcopy(enc.per_channel_statistics).cpu()

    lat_s1, lat_s2 = None, None
    if first_frame_path and os.path.isfile(first_frame_path):
        enc.to(device)
        with Image.open(first_frame_path) as im:
            rgb = im.convert("RGB")
            for tag, tw, th in (("s1", s1_w, s1_h), ("s2", s2_w, s2_h)):
                arr = np.asarray(rgb.resize((tw, th), Image.Resampling.LANCZOS), dtype=np.float32)
                img_t = torch.from_numpy((arr / 127.5) - 1.0).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(device=device, dtype=dtype)
                lat = vae_encode_video(img_t, enc, tiling_config=None)
                if isinstance(lat, (tuple, list)):
                    lat = lat[0]
                if tag == "s1":
                    lat_s1 = lat.detach().cpu().clone()
                else:
                    lat_s2 = lat.detach().cpu().clone()
                del img_t, lat
    del enc
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return stats_mod, lat_s1, lat_s2


class _StatsWrapper:
    """Minimal adapter giving `upsample_video()` only `.per_channel_statistics` (1 KB vs 1.4 GB VAE!)."""

    def __init__(self, per_channel_statistics: torch.nn.Module) -> None:
        self.per_channel_statistics = per_channel_statistics


def _run_spatial_upsampler_2x(
    lat_s1_cpu: torch.Tensor,
    stats_mod: torch.nn.Module,
    upscaler_path: str,
    fallback_cfg: str,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    from models.ltx2.ltx_core.model.upsampler import LatentUpsamplerConfigurator, upsample_video

    up_cfg = _load_cfg(upscaler_path, fallback_cfg)
    with init_empty_weights():
        up_mod = LatentUpsamplerConfigurator.from_config(up_cfg)
    mmgp_offload.load_model_data(
        up_mod, upscaler_path, default_dtype=dtype, writable_tensors=False,
        ignore_missing_keys=False, ignore_unused_weights=True,
    )
    up_mod.eval().requires_grad_(False).to(device)
    stats_mod.to(device)
    with torch.no_grad():
        up_lat = upsample_video(
            latent=lat_s1_cpu.to(device=device, dtype=dtype),
            video_encoder=_StatsWrapper(stats_mod),  # type: ignore[arg-type]
            upsampler=up_mod,
        ).detach().to("cpu", dtype=dtype)
    stats_mod.cpu()
    del up_mod
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return up_lat


def _apply_dfr_spatial_detail(video_latent: torch.Tensor, boost: float = 0.0) -> torch.Tensor:
    """Single-pass spatial frequency detail boost in latent space (exact v1.3 parity)."""
    if float(boost) <= 1e-5:
        return video_latent
    x = video_latent.float()
    b, c, t, h, w = x.shape
    flat = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    low = torch.nn.functional.avg_pool2d(flat, kernel_size=3, stride=1, padding=1)
    high = flat - low
    out = (flat + float(boost) * high).reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
    return out.to(video_latent.dtype).contiguous()


@torch.no_grad()
def _denoise_pass(
    transformer: torch.nn.Module,
    *,
    width: int,
    height: int,
    num_frames: int,
    fps: int,
    sigmas_list: List[float],
    video_conds: list,
    v_ctx: torch.Tensor,
    a_ctx: torch.Tensor,
    noiser: Any,
    noise_scale: float,
    initial_video_latent: Optional[torch.Tensor],
    initial_audio_latent: Optional[torch.Tensor],
    dtype: torch.dtype,
    device: torch.device,
    stage_name: str = "stage1",
    streamer: Optional[DualStreamAsyncStreamer] = None,
    commander: Optional[Any] = None,
    telemetry_logger: Optional[Any] = None,
    text_amp_strength: float = 1.0,
    text_amp_blocks: str = "36-47",
    text_amp_spatial_focus: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    from models.ltx2.ltx_core.components.diffusion_steps import EulerDiffusionStep
    from models.ltx2.ltx_core.types import VideoPixelShape
    from models.ltx2.ltx_pipelines.utils.helpers import (
        _clear_phase_timestep_embedders,
        _prepare_conditioning_context,
        modality_from_latent_state,
        noise_audio_state,
        noise_video_state,
        post_process_latent,
    )
    from models.ltx2.ltx_pipelines.utils.types import PipelineComponents

    components = PipelineComponents(dtype=dtype, device=device)
    stepper = EulerDiffusionStep()
    sigmas = torch.tensor(sigmas_list, dtype=torch.float32, device=device)
    shape = VideoPixelShape(batch=1, frames=int(num_frames), width=int(width), height=int(height), fps=float(fps))

    v_state, v_tools = noise_video_state(
        output_shape=shape,
        noiser=noiser,
        conditionings=video_conds,
        components=components,
        dtype=dtype,
        device=device,
        noise_scale=float(noise_scale),
        initial_latent=initial_video_latent.to(device=device, dtype=dtype) if initial_video_latent is not None else None,
    )
    a_state, a_tools = noise_audio_state(
        output_shape=shape,
        noiser=noiser,
        conditionings=[],
        components=components,
        dtype=dtype,
        device=device,
        noise_scale=float(noise_scale),
        initial_latent=initial_audio_latent.to(device=device, dtype=dtype) if initial_audio_latent is not None else None,
    )

    prep_v = _prepare_conditioning_context(transformer, v_state, v_ctx.to(device=device, dtype=dtype), sigmas, is_audio=False)
    prep_a = _prepare_conditioning_context(transformer, a_state, a_ctx.to(device=device, dtype=dtype), sigmas, is_audio=True)

    # Optional v1.3 L2 Cross-Attention Text Amplifier hook (exact parity with sampler_loop.py)
    _amp_handles = []
    if abs(float(text_amp_strength) - 1.0) > 1e-4:
        from models.ltx2.ltx_core.components.text_attention_amplifier import (
            install_text_amplifier,
            remove_text_amplifier,
        )
        _amp_target = (
            transformer
            if hasattr(transformer, "transformer_blocks")
            else getattr(transformer, "velocity_model", transformer)
        )
        _lat_t = (int(num_frames) - 1) // 8 + 1
        _lat_h = int(height) // 32
        _lat_w = int(width) // 32
        _amp_handles = install_text_amplifier(
            _amp_target,
            strength=float(text_amp_strength),
            block_filter=str(text_amp_blocks or "36-47"),
            spatial_focus=float(text_amp_spatial_focus),
            latent_shape=(_lat_t, _lat_h, _lat_w),
        )

    total_steps = len(sigmas) - 1
    try:
        for step_idx in range(total_steps):
            sigma = sigmas[step_idx]
            if commander is not None:
                commander.begin_step(stage_name, step_idx, total_steps, float(sigma.item()))
            pos_v = modality_from_latent_state(v_state, prep_v, sigma, nag=None, step_index=step_idx, sigma_schedule=sigmas)
            pos_a = modality_from_latent_state(a_state, prep_a, sigma, nag=None, step_index=step_idx, sigma_schedule=sigmas)
            den_v, den_a = transformer(video=pos_v, audio=pos_a, perturbations=None)
            if commander is not None and streamer is not None and telemetry_logger is not None and streamer.last_step_stats:
                st = streamer.last_step_stats
                f = st["features"]
                pl = st["plan"]
                telemetry_logger.record_step(
                    stage=f.stage,
                    step_idx=f.step_idx,
                    total_steps=f.total_steps,
                    sigma=f.sigma,
                    step_progress=f.step_progress,
                    probe_v_rel_delta=f.probe_v_rel_delta,
                    probe_a_rel_delta=f.probe_a_rel_delta,
                    motion_intensity=f.motion_intensity,
                    hf_complexity=f.hf_complexity,
                    probe_v_norm=f.probe_v_norm,
                    probe_a_norm=f.probe_a_norm,
                    action_name=pl.action_name,
                    skipped_blocks=st["skipped_blocks"],
                    skipped_cold_count=st["skipped_cold_count"],
                    step_elapsed_ms=st["step_elapsed_ms"],
                    decision_overhead_ms=pl.decision_overhead_ms,
                    pcie_bytes_transferred=st["pcie_bytes_transferred"],
                    pcie_bytes_saved=st["pcie_bytes_saved"],
                    cache_vram_mib=st["cache_vram_mib"],
                    reason=pl.reason,
                )
            den_v = post_process_latent(den_v, v_state.denoise_mask, v_state.clean_latent)
            den_a = post_process_latent(den_a, a_state.denoise_mask, a_state.clean_latent)
            v_lat = stepper.step(v_state.latent, den_v, sigmas, step_idx)
            a_lat = stepper.step(a_state.latent, den_a, sigmas, step_idx)
            v_state = dataclasses.replace(v_state, latent=v_lat)
            a_state = dataclasses.replace(a_state, latent=a_lat)
    finally:
        if _amp_handles:
            from models.ltx2.ltx_core.components.text_attention_amplifier import remove_text_amplifier
            remove_text_amplifier(_amp_handles)
        if commander is not None:
            commander.reset_pass(stage_name)
        _clear_phase_timestep_embedders(transformer)

    v_state = v_tools.unpatchify(v_tools.clear_conditioning(v_state))
    a_state = a_tools.unpatchify(a_tools.clear_conditioning(a_state))
    return v_state.latent.detach().to("cpu", dtype=dtype).contiguous(), a_state.latent.detach().to("cpu", dtype=dtype).contiguous()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    cfg = load_engine_config()
    ltx = cfg["models"]["ltx25"]

    vram_profile = job.get("vram_profile", "auto")
    ckpt_path = job.get("checkpoint", str(_V2_ROOT / "models" / "ltx25_distilled_v2_dehydrated.safetensors"))
    width = int(job.get("width", 1280))
    height = int(job.get("height", 704))
    fps = int(job.get("fps", 24))
    duration_s = float(job.get("duration_s", 4.0))
    # Align frames to 8n+1 (e.g. 4.0s @ 24fps -> 97f)
    raw_f = int(round(duration_s * fps))
    num_frames = ((raw_f - 1 + 4) // 8) * 8 + 1
    seed = int(job.get("seed", 101))
    s2_steps = int(job.get("stage2_steps", 3))
    first_frame_path = job.get("first_frame_path")
    first_frame_strength = float(job.get("first_frame_strength", 0.80))
    text_amp_strength = float(job.get("text_amp_strength", 1.0))
    text_amp_blocks = str(job.get("text_amp_blocks", "36-47") or "36-47")
    text_amp_spatial_focus = float(job.get("text_amp_spatial_focus", 0.0))
    dfr_boost = float(job.get("dfr_boost", 0.0))

    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    curve_p = Path(job["telemetry_jsonl"]) if job.get("telemetry_jsonl") else None
    watchdog = HardwareWatchdog(curve_p)
    watchdog.start()

    # 1. Pre-extract VAE per_channel_statistics (1 KB) + optional I2V first-frame latents, then free VideoEncoder!
    watchdog.set_stage("pre_i2v_and_stats")
    t_pre = time.perf_counter()
    stats_mod, i2v_s1_lat, i2v_s2_lat = _extract_vae_per_channel_stats_and_encode_i2v(
        vae_path=ltx["video_vae_nad"],
        fallback_cfg=ltx["model_config"],
        first_frame_path=first_frame_path,
        s1_w=width // 2, s1_h=height // 2,
        s2_w=width, s2_h=height,
        dtype=dtype, device=device,
    )
    pre_s = round(time.perf_counter() - t_pre, 2)

    # 2. Header-only zero-RAM partition FIRST (applies set_per_process_memory_fraction if 8gb!)
    watchdog.set_stage("partition_header_scan")
    hdr_info = inspect_ltx_v2_header(ckpt_path)
    plan = apply_vram_profile_and_partition(
        profile=vram_profile,
        block_bytes=hdr_info["block_bytes"],
        non_block_mib=hdr_info["non_block_mib"],
        width=width, height=height, num_frames=num_frames,
    )

    # 3. Stream-load checkpoint dynamically (0 mmap! Hot blocks go DIRECTLY to GPU, Cold only on CPU!)
    watchdog.set_stage("dynamic_weight_load")
    x0_model, load_summary = load_ltx_v2_dynamic(
        ckpt_path,
        ltx["model_config"],
        default_dtype=dtype,
        hot_blocks=set(plan.hot_blocks),
        hot_device=device,
    )
    trim_process_ram_windows()

    watchdog.set_stage("streamer_setup")
    streamer = DualStreamAsyncStreamer(x0_model, plan, device="cuda:0")
    setup_info = streamer.setup()
    trim_process_ram_windows()
    torch.cuda.reset_peak_memory_stats()

    # Optional Phase 3 Lookahead Skip-Before-Transfer Commander & Telemetry Logger
    commander_mode = str(job.get("commander_mode", "off") or "off").lower()
    commander_preset = str(job.get("commander_preset", "conservative") or "conservative").lower()
    commander_weights = job.get("commander_weights")
    commander = None
    tel_logger = None
    if commander_mode != "off":
        from commander.micro_commander import MicroMLPCommander
        from commander.rule_commander import RuleDynamicCommander
        from commander.telemetry_logger import CommanderTelemetryLogger, DEFAULT_SQLITE_PATH

        if commander_mode == "mlp":
            if not commander_weights or not os.path.isfile(str(commander_weights)):
                raise FileNotFoundError(f"MLP commander weights not found: {commander_weights}")
            commander = MicroMLPCommander(
                commander_weights,
                max_action_preset=commander_preset,
                max_cache_mib=250.0,
            )
        else:
            # Supports "rule" (and "telemetry" which runs rule preset="off" to log full-compute probe telemetry!)
            eff_preset = "off" if commander_mode == "telemetry" else commander_preset
            commander = RuleDynamicCommander(preset=eff_preset, max_cache_mib=250.0)
        commander.bind_partition(plan.cold_blocks)
        streamer.commander = commander

        cmd_jsonl = Path(job["commander_telemetry_jsonl"]) if job.get("commander_telemetry_jsonl") else (
            Path(job["out_latents_pt"]).parent / "commander_telemetry.jsonl"
        )
        cmd_sqlite = Path(job["commander_telemetry_sqlite"]) if job.get("commander_telemetry_sqlite") else DEFAULT_SQLITE_PATH
        tel_logger = CommanderTelemetryLogger(
            run_id=str(job.get("run_id") or f"run_{int(time.time())}"),
            scene_id=str(job.get("scene_id") or "scene"),
            vram_profile=plan.profile_resolved,
            commander_type=commander.commander_type,
            preset=commander.preset,
            jsonl_path=cmd_jsonl,
            sqlite_path=cmd_sqlite,
        )

    # Load precomputed Stage-1 text embeddings (CPU -> moved inside denoise)
    pos_d = torch.load(job["pos_embed_pt"], map_location="cpu", weights_only=True)
    v_ctx = pos_d["v_context"]
    a_ctx = pos_d["a_context"]

    from models.ltx2.ltx_core.conditioning.types.latent_cond import VideoConditionByLatentIndex

    s1_conds = (
        [VideoConditionByLatentIndex(latent=i2v_s1_lat.to(device=device, dtype=dtype), strength=first_frame_strength, latent_idx=0)]
        if i2v_s1_lat is not None
        else []
    )
    s2_conds = (
        [VideoConditionByLatentIndex(latent=i2v_s2_lat.to(device=device, dtype=dtype), strength=first_frame_strength, latent_idx=0)]
        if i2v_s2_lat is not None
        else []
    )

    # 4. Stage-1 Distilled 8-step Denoising (640x352, full Audio+Video)
    # Share ONE continuous GaussianNoiser across Stage-1 and Stage-2 (exact v1.3 sampler_loop.py parity!)
    from models.ltx2.ltx_core.components.noisers import GaussianNoiser
    shared_gen = torch.Generator(device=device).manual_seed(int(seed))
    shared_noiser = GaussianNoiser(generator=shared_gen)

    watchdog.set_stage("dit_stage1")
    t_s1 = time.perf_counter()
    v_lat_s1, a_lat_s1 = _denoise_pass(
        x0_model,
        width=width // 2, height=height // 2, num_frames=num_frames, fps=fps,
        sigmas_list=DISTILLED_S1_SIGMAS,
        video_conds=s1_conds,
        v_ctx=v_ctx, a_ctx=a_ctx,
        noiser=shared_noiser, noise_scale=1.0,
        initial_video_latent=None, initial_audio_latent=None,
        dtype=dtype, device=device,
        stage_name="stage1",
        streamer=streamer,
        commander=commander,
        telemetry_logger=tel_logger,
        text_amp_strength=text_amp_strength,
        text_amp_blocks=text_amp_blocks,
        text_amp_spatial_focus=text_amp_spatial_focus,
    )
    s1_s = round(time.perf_counter() - t_s1, 2)
    torch.cuda.empty_cache()

    # 5. 2x Spatial Upsampler (briefly loads 0.93 GiB upsampler -> frees immediately!)
    watchdog.set_stage("spatial_upsample_2x")
    t_up = time.perf_counter()
    v_lat_up = _run_spatial_upsampler_2x(
        v_lat_s1, stats_mod, ltx["spatial_upscaler"], ltx["model_config"], dtype=dtype, device=device
    )
    up_s = round(time.perf_counter() - t_up, 2)

    # 6. Stage-2 Distilled 3/4-step Full-Res Refinement (1280x704, full Audio+Video)
    watchdog.set_stage("dit_stage2")
    t_s2 = time.perf_counter()
    s2_sigmas = DISTILLED_S2_SIGMAS_4 if s2_steps >= 4 else DISTILLED_S2_SIGMAS_3
    v_lat_s2, a_lat_s2 = _denoise_pass(
        x0_model,
        width=width, height=height, num_frames=num_frames, fps=fps,
        sigmas_list=s2_sigmas,
        video_conds=s2_conds,
        v_ctx=v_ctx, a_ctx=a_ctx,
        noiser=shared_noiser, noise_scale=float(s2_sigmas[0]),
        initial_video_latent=v_lat_up, initial_audio_latent=a_lat_s1,
        dtype=dtype, device=device,
        stage_name="stage2",
        streamer=streamer,
        commander=commander,
        telemetry_logger=tel_logger,
        text_amp_strength=text_amp_strength,
        text_amp_blocks=text_amp_blocks,
        text_amp_spatial_focus=text_amp_spatial_focus,
    )
    s2_s = round(time.perf_counter() - t_s2, 2)

    # Optional v1.3 L3 spatial-only DFR detail enhancement (clamped safely; pixel grain runs in Stage-3!)
    if dfr_boost > 1e-5:
        v_lat_s2 = _apply_dfr_spatial_detail(v_lat_s2, boost=min(0.06, dfr_boost))

    # Save Stage-2 refined video + Stage-2 refined audio (exact v1.3 fast_distilled parity; keep S1 audio backup!)
    out_lat_p = Path(job["out_latents_pt"])
    out_lat_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_lat = out_lat_p.with_suffix(".pt.tmp")
    torch.save(
        {
            "video_latent": v_lat_s2,
            "audio_latent": a_lat_s2,
            "audio_latent_s1": a_lat_s1,
            "meta": {
                "width": width, "height": height, "num_frames": num_frames,
                "target_frames": int(round(duration_s * fps)), "fps": fps, "seed": seed,
            },
        },
        tmp_lat,
    )
    os.replace(tmp_lat, out_lat_p)

    h2d_gib = round(streamer.total_h2d_bytes / (1024 ** 3), 3)
    h2d_saved_gib = round(streamer.total_h2d_saved_bytes / (1024 ** 3), 3)
    cold_xfers = streamer.total_cold_block_transfers
    cold_skipped = streamer.total_cold_blocks_skipped
    commander_summary = tel_logger.flush() if tel_logger is not None else None
    if commander is not None:
        if commander_summary is not None:
            commander_summary["cache_peak_mib"] = commander.cache.peak_mib
        commander.cache.clear()
    streamer.teardown()
    del x0_model, streamer
    gc.collect()
    trim_process_ram_windows()
    torch.cuda.empty_cache()

    curve = watchdog.stop()
    res = {
        "stage": "stage2_dit",
        "out_latents_pt": str(out_lat_p),
        "load_summary": {k: v for k, v in load_summary.items() if k != "block_bytes"},
        "partition_plan": dataclasses.asdict(plan),
        "streamer_setup": setup_info,
        "streaming_stats": {
            "total_h2d_gib": h2d_gib,
            "total_h2d_saved_gib": h2d_saved_gib,
            "total_cold_block_transfers": cold_xfers,
            "total_cold_blocks_skipped": cold_skipped,
            "pcie_reduction_pct": round(
                100.0 * h2d_saved_gib / (h2d_gib + h2d_saved_gib) if (h2d_gib + h2d_saved_gib) > 0 else 0.0, 2
            ),
        },
        "commander_summary": commander_summary,
        "timings_s": {
            "pre_i2v_stats_s": pre_s,
            "weight_load_s": load_summary["load_elapsed_s"],
            "stage1_s": s1_s,
            "spatial_upsample_s": up_s,
            "stage2_s": s2_s,
            "dit_total_s": round(s1_s + up_s + s2_s, 2),
            "wall_s": round(time.perf_counter() - t0, 2),
        },
        "telemetry": curve,
    }
    Path(job["result_json"]).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("STAGE2_RESULT:" + json.dumps(res, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
