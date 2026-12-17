# -*- coding: utf-8 -*-
"""Module 3: Dynamic-Length & Longform Continuity Engine (core/continuity_engine.py).

Implements:
1. Exact integer-frame trim dual formulas (eliminates 20-min 6s drift & tail 1-2 frame blur):
   - Native 24fps:   F_render = min{8k+1 | 8k+1 >= F_target + 8}, trim [:F_target]
   - 12->24fps:      F_render_12 = min{8k+1 | 16k+1 >= F_target + 8},
                     upscale -> 16k+1 frames, trim [:F_target]
2. Audio-Video exact sync & Silero VAD word-cut protection:
   - At t_cut = F_target / 24.0:
     - If no speech spans t_cut -> exact trim to round(t_cut * 48000) + 20ms linear fade-out
     - If speech spans t_cut -> cut video at F_target, emit clean spoken tail as L-Cut overlap
   - Zero audio VAE re-encoding.
3. Three dynamic duration tiers:
   - Tier 1: Native 24fps (5-10s, dialogue & fast action)
   - Tier 2: 12->24fps temporal-upscaler-x2 (14-20s, non-dialogue/establishing/walking,
             4 steps + strength=0.95 pinned to 12fps keyframes conditioned at 24fps)
   - Tier 3: 20-45s+ sliding window with Decoupled Dual-Mode Sink
             (static camera = full-frame Sink; tracking camera = foreground-subject-only Sink
             to eliminate background rubber-band snapping).
4. Longform continuity closed loop:
   - Sharpest handoff frame search around target - 4 (frames [target-5 .. target-3])
   - Scene-level float64 CIELAB color re-anchoring
   - Two-tier retake() rules (1-2s local fix vs >=3.2s motion change) + CPU 32px rect latent mask.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import cv2
import numpy as np

from core.env import load_engine_config


@dataclass(frozen=True)
class FrameRenderPlan:
    temporal_mode: Literal["native_24", "upsample_12_to_24", "long_window_sink"]
    target_frames: int
    fps: int
    render_frames_stage: int      # 8k+1 rendered at base rate (24fps or 12fps)
    upscaled_frames_24: int       # 8k+1 (native) or 16k+1 (12->24)
    trim_tail_frames: int
    target_duration_s: float
    temporal_upscale_steps: int = 0
    temporal_upscale_strength: float = 0.95


def plan_native_24_frames(target_frames: int, fps: int = 24) -> FrameRenderPlan:
    """Native 24fps exact trim formula: F_render = min{8k+1 | 8k+1 >= F_target + 8}."""
    f_target = max(1, int(target_frames))
    min_needed = f_target + 8
    k = max(1, math.ceil((min_needed - 1) / 8.0))
    f_render = 8 * k + 1
    return FrameRenderPlan(
        temporal_mode="native_24",
        target_frames=f_target,
        fps=int(fps),
        render_frames_stage=f_render,
        upscaled_frames_24=f_render,
        trim_tail_frames=f_render - f_target,
        target_duration_s=f_target / float(fps),
    )


def plan_12_to_24_frames(target_frames: int, fps: int = 24) -> FrameRenderPlan:
    """12->24fps exact trim formula: F_render_12 = min{8k+1 | 16k+1 >= F_target + 8}."""
    f_target = max(1, int(target_frames))
    min_needed_24 = f_target + 8
    k = max(1, math.ceil((min_needed_24 - 1) / 16.0))
    f_render_12 = 8 * k + 1
    f_up_24 = 16 * k + 1  # temporal-upscaler-x2 maps (8k+1) -> (16k+1)
    assert f_up_24 == 2 * f_render_12 - 1
    assert f_up_24 >= f_target + 8
    return FrameRenderPlan(
        temporal_mode="upsample_12_to_24",
        target_frames=f_target,
        fps=int(fps),
        render_frames_stage=f_render_12,
        upscaled_frames_24=f_up_24,
        trim_tail_frames=f_up_24 - f_target,
        target_duration_s=f_target / float(fps),
        temporal_upscale_steps=4,
        temporal_upscale_strength=0.95,
    )


_SILERO_VAD_SESSIONS: Dict[str, Any] = {}


def _get_silero_vad_session(vad_path: str) -> Any:
    """Load and cache deterministic CPU onnxruntime session for local silero_vad.onnx."""
    norm = os.path.abspath(vad_path)
    if norm in _SILERO_VAD_SESSIONS:
        return _SILERO_VAD_SESSIONS[norm]
    if not os.path.isfile(norm):
        raise FileNotFoundError(f"Required local Silero VAD ONNX model not found: {norm}")
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(norm, sess_options=sess_opts, providers=["CPUExecutionProvider"])
    _SILERO_VAD_SESSIONS[norm] = sess
    return sess


def compute_vad_speech_intervals(
    wav_path: str | Path | np.ndarray,
    sr: int = 48000,
    threshold: float = 0.45,
) -> List[Tuple[float, float]]:
    """Deterministic pure-CPU Silero VAD (silero_vad.onnx) speech interval detector.

    Accepts either a WAV file path (str/Path) or a float32/int16 numpy waveform array.
    Raises FileNotFoundError / RuntimeError on missing model or invalid audio (never silently swallows errors).
    """
    cfg = load_engine_config()
    vad_path = cfg.get("models", {}).get("aux", {}).get("silero_vad", "")
    if not vad_path or not os.path.isfile(str(vad_path)):
        raise FileNotFoundError(f"Optional Silero VAD ONNX not configured or missing: {vad_path!r}")

    if isinstance(wav_path, (str, Path)):
        import soundfile as sf

        p = Path(wav_path)
        if not p.is_file():
            raise FileNotFoundError(f"Audio WAV file not found for Silero VAD: {p}")
        data, file_sr = sf.read(str(p), dtype="float32")
        arr = np.asarray(data, dtype=np.float32)
        sr = int(file_sr)
    else:
        arr = np.asarray(wav_path, dtype=np.float32)
        sr = int(sr)

    if arr.size == 0:
        return []
    mono = arr.mean(axis=-1) if arr.ndim > 1 else arr
    mono = np.ascontiguousarray(mono, dtype=np.float32)

    if sr != 16000:
        try:
            import soxr

            wav16 = soxr.resample(mono, sr, 16000, quality="HQ").astype(np.float32)
        except ImportError:
            from scipy.signal import resample_poly

            g = math.gcd(16000, sr)
            wav16 = resample_poly(mono, 16000 // g, sr // g).astype(np.float32)
    else:
        wav16 = mono

    sess = _get_silero_vad_session(vad_path)
    in_names = [i.name for i in sess.get_inputs()]
    win = 512
    state = np.zeros((2, 1, 128), dtype=np.float32)
    h_state = np.zeros((2, 1, 64), dtype=np.float32)
    c_state = np.zeros((2, 1, 64), dtype=np.float32)
    sr_arr = np.array(16000, dtype=np.int64)
    probs: List[float] = []
    for pos in range(0, len(wav16), win):
        chunk = wav16[pos : pos + win]
        if len(chunk) < win:
            chunk = np.pad(chunk, (0, win - len(chunk)))
        feeds: Dict[str, Any] = {}
        if "input" in in_names:
            feeds["input"] = chunk[None, :]
        if "state" in in_names:
            feeds["state"] = state
        elif "h" in in_names and "c" in in_names:
            feeds["h"] = h_state
            feeds["c"] = c_state
        if "sr" in in_names:
            feeds["sr"] = sr_arr
        outs = sess.run(None, feeds)
        probs.append(float(outs[0].reshape(-1)[0]))
        if len(outs) == 2:
            state = outs[1]
        elif len(outs) >= 3:
            h_state, c_state = outs[1], outs[2]

    intervals: List[Tuple[float, float]] = []
    in_seg = False
    seg_start = 0.0
    step_s = win / 16000.0
    total_dur_s = len(wav16) / 16000.0
    for idx, p in enumerate(probs):
        t = idx * step_s
        if p >= threshold and not in_seg:
            in_seg = True
            seg_start = t
        elif p < threshold * 0.7 and in_seg:
            in_seg = False
            intervals.append((seg_start, min(total_dur_s, t)))
    if in_seg:
        intervals.append((seg_start, min(total_dur_s, len(probs) * step_s)))
    return intervals


def detect_speech_intervals_cpu(
    audio_48k: np.ndarray,
    sr: int = 48000,
    threshold: float = 0.45,
) -> List[Tuple[float, float]]:
    """Backward-compatible alias delegating to deterministic CPU Silero ONNX VAD."""
    return compute_vad_speech_intervals(audio_48k, sr=sr, threshold=threshold)


def _apply_linear_fade_out(audio: np.ndarray, sr: int = 48000, fade_ms: float = 20.0) -> np.ndarray:
    out = audio.copy()
    n_fade = min(len(out), max(1, int(round(sr * fade_ms / 1000.0))))
    if n_fade > 1:
        ramp = np.linspace(1.0, 0.0, n_fade, dtype=np.float32)
        if out.ndim == 2:
            ramp = ramp[:, None]
        out[-n_fade:] *= ramp
    return out


@dataclass
class AlignedClipResult:
    video_u8: np.ndarray
    audio_main_48k: np.ndarray
    l_cut_tail_48k: Optional[np.ndarray]
    target_frames: int
    t_cut_s: float
    speech_at_cut: bool
    vad_intervals: List[Tuple[float, float]]
    av_drift_ms: float


def align_and_trim_av(
    frames_u8: np.ndarray,
    audio_48k: np.ndarray,
    target_frames: int,
    *,
    fps: int = 24,
    sr: int = 48000,
    fade_ms: float = 20.0,
    vad_threshold: float = 0.45,
    vad_intervals_override: Optional[List[Tuple[float, float]]] = None,
) -> AlignedClipResult:
    """Trim video to exact target_frames and align 48 kHz audio without cutting spoken words.

    - If no speech spans t_cut = target_frames / fps: audio is trimmed strictly to
      round(t_cut * sr) samples with a 20ms linear fade-out -> 0.0ms drift.
    - If speech spans t_cut: video cuts sharply at target_frames; main track holds [0:cut_samp]
      and the remaining spoken syllable tail is returned as `l_cut_tail_48k` for L-Cut overlap
      into the next shot (never chops a word mid-syllable!).
    """
    f_target = min(int(target_frames), int(frames_u8.shape[0]))
    vid_trimmed = np.ascontiguousarray(frames_u8[:f_target], dtype=np.uint8)
    t_cut = f_target / float(fps)
    cut_samp = int(round(t_cut * sr))

    aud = np.asarray(audio_48k, dtype=np.float32)
    if aud.ndim == 1:
        aud = np.stack([aud, aud], axis=-1)

    if len(aud) < cut_samp:
        pad = np.zeros((cut_samp - len(aud), aud.shape[1]), dtype=np.float32)
        aud = np.concatenate([aud, pad], axis=0)

    intervals = (
        list(vad_intervals_override)
        if vad_intervals_override is not None
        else detect_speech_intervals_cpu(aud, sr=sr, threshold=vad_threshold)
    )

    spanning = [iv for iv in intervals if iv[0] < t_cut < iv[1]]
    if not spanning:
        main_aud = _apply_linear_fade_out(aud[:cut_samp], sr=sr, fade_ms=fade_ms)
        l_cut_tail = None
        speech_at_cut = False
    else:
        speech_at_cut = True
        main_aud = aud[:cut_samp].copy()
        # Keep clean spoken tail until word ends (+ 40ms breath margin), capped to available audio
        tail_end_s = min(len(aud) / float(sr), max(iv[1] for iv in spanning) + 0.04)
        tail_end_samp = max(cut_samp, int(round(tail_end_s * sr)))
        raw_tail = aud[cut_samp:tail_end_samp].copy()
        l_cut_tail = _apply_linear_fade_out(raw_tail, sr=sr, fade_ms=fade_ms) if len(raw_tail) > 0 else None

    vid_dur_s = vid_trimmed.shape[0] / float(fps)
    aud_dur_s = len(main_aud) / float(sr)
    drift_ms = abs(vid_dur_s - aud_dur_s) * 1000.0
    return AlignedClipResult(
        video_u8=vid_trimmed,
        audio_main_48k=main_aud,
        l_cut_tail_48k=l_cut_tail,
        target_frames=f_target,
        t_cut_s=t_cut,
        speech_at_cut=speech_at_cut,
        vad_intervals=intervals,
        av_drift_ms=round(drift_ms, 3),
    )


def frame_sharpness_score(frame_rgb: np.ndarray) -> float:
    """Sobel + Laplacian combined sharpness metric for frame selection."""
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel = float(np.mean(gx * gx + gy * gy))
    return lap + 0.1 * sobel


def pick_sharpest_handoff_frame(
    frames_u8: np.ndarray,
    target_frames: Optional[int] = None,
    *,
    back_min: int = 3,
    back_max: int = 5,
) -> Tuple[int, np.ndarray, float]:
    """Pick sharpest frame around frame -4 before target cut (NEVER tail frame -1)."""
    n = int(target_frames) if target_frames is not None else int(frames_u8.shape[0])
    n = min(n, int(frames_u8.shape[0]))
    if n <= 6:
        idx = max(0, n - 2)
        return idx, frames_u8[idx].copy(), frame_sharpness_score(frames_u8[idx])
    lo = max(0, n - int(back_max))
    hi = max(lo, n - int(back_min))
    best_idx = max(lo, min(hi, n - 4))
    best_score = -1.0
    for i in range(lo, hi + 1):
        sc = frame_sharpness_score(frames_u8[i])
        if sc > best_score:
            best_score = sc
            best_idx = i
    return best_idx, frames_u8[best_idx].copy(), round(best_score, 3)


def build_decoupled_sink_frame(
    frame_rgb: np.ndarray,
    *,
    camera_motion: Literal["static", "tracking"] = "static",
    foreground_mask_hw: Optional[np.ndarray] = None,
    subject_bbox_xyxy: Optional[Tuple[int, int, int, int]] = None,
) -> np.ndarray:
    """Dual-mode decoupled Sink anchor for 20-45s+ one-take sliding windows.

    - static camera: preserves full-frame Sink anchor.
    - tracking camera: isolates foreground protagonist on soft neutral gray/blurred backdrop
      so the DiT does not rubber-band pull static background geometry backward!
    """
    if camera_motion == "static":
        return frame_rgb.copy()

    h, w = frame_rgb.shape[:2]
    if foreground_mask_hw is not None:
        m = cv2.resize(foreground_mask_hw.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        m = np.clip(m, 0.0, 1.0)
    else:
        m = np.zeros((h, w), dtype=np.float32)
        if subject_bbox_xyxy is not None:
            x1, y1, x2, y2 = [int(v) for v in subject_bbox_xyxy]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
        else:
            # Central protagonist envelope (40% width x 72% height centered slightly above bottom)
            x1, x2 = int(w * 0.30), int(w * 0.70)
            y1, y2 = int(h * 0.14), int(h * 0.90)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        rx, ry = max(16, (x2 - x1) // 2), max(16, (y2 - y1) // 2)
        cv2.ellipse(m, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), sigmaX=max(8.0, w * 0.02))

    # Gentle low-frequency softening on background releases tracking rubber-band lock
    # WITHOUT introducing an abrupt luminance/color shock at segment handoff (t=0).
    soft_bg = cv2.GaussianBlur(frame_rgb, (0, 0), sigmaX=max(4.0, w * 0.006))
    bg = (0.72 * frame_rgb.astype(np.float32) + 0.28 * soft_bg.astype(np.float32))
    out = frame_rgb.astype(np.float32) * m[:, :, None] + bg * (1.0 - m[:, :, None])
    return np.clip(out, 0, 255).astype(np.uint8)


def extract_foreground_sink(
    frame_rgb: np.ndarray,
    *,
    foreground_mask_hw: Optional[np.ndarray] = None,
    subject_bbox_xyxy: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[np.ndarray, str]:
    """Extract foreground-tracked Sink anchor for tracking camera windows.

    Returns `(sink_rgb_u8, sink_mode)` where `sink_mode == "tracked_mask"` whenever a real
    `foreground_mask_hw` (e.g. from CPU RemBG/DWPose) is supplied, or `"ellipse_fallback"` otherwise.
    """
    if foreground_mask_hw is not None and float(np.asarray(foreground_mask_hw).max()) > 0.05:
        sink = build_decoupled_sink_frame(
            frame_rgb,
            camera_motion="tracking",
            foreground_mask_hw=foreground_mask_hw,
            subject_bbox_xyxy=subject_bbox_xyxy,
        )
        return sink, "tracked_mask"
    sink = build_decoupled_sink_frame(
        frame_rgb,
        camera_motion="tracking",
        foreground_mask_hw=None,
        subject_bbox_xyxy=subject_bbox_xyxy,
    )
    return sink, "ellipse_fallback"


def resolve_prompt_for_time_window(
    base_prompt: str,
    prompt_zones: Optional[List[Dict[str, Any]]],
    t_start_s: float,
    t_end_s: float,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Route `prompt_zones` strictly by segment time window `[t_start_s, t_end_s]` (DEF-P2-04).

    Parses ranges like `"0.0s-5.0s"`, `"5-10s"`, `"10.0s - 15.0s"`, or explicit `start_s`/`end_s` keys
    and attaches ONLY overlapping zones to that segment's prompt (eliminating cross-window bleed!).
    """
    if not prompt_zones:
        return base_prompt, []
    import re

    matched: List[Dict[str, Any]] = []
    texts: List[str] = []
    for z in prompt_zones:
        z_text = str(z.get("text", "")).strip()
        if not z_text:
            continue
        zs: Optional[float] = None
        ze: Optional[float] = None
        if "start_s" in z and "end_s" in z:
            zs, ze = float(z["start_s"]), float(z["end_s"])
        else:
            tr = str(z.get("time_range", "")).strip()
            m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*s?\s*[-~to]+\s*(\d+(?:\.\d+)?)\s*s?\s*$", tr, re.IGNORECASE)
            if m:
                zs, ze = float(m.group(1)), float(m.group(2))
        if zs is None or ze is None:
            continue
        # Overlap test with tiny 1e-4 epsilon so adjacent [0,5] and [5,10] do not leak across boundary
        if (zs < float(t_end_s) - 1e-4) and (ze > float(t_start_s) + 1e-4):
            matched.append({"start_s": zs, "end_s": ze, "text": z_text})
            texts.append(z_text)

    if not texts:
        return base_prompt, []
    return f"{base_prompt.rstrip()} " + " ".join(texts), matched


def _rgb_u8_to_lab_f64(frame_rgb: np.ndarray) -> np.ndarray:
    """Accurate float64 sRGB -> CIE L*a*b* (D65) conversion for zero-quantization scene color anchoring."""
    rgb = np.asarray(frame_rgb, dtype=np.float64) / 255.0
    # sRGB inverse companding
    lin = np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))
    # Linear RGB -> XYZ (D65)
    x = lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375
    y = lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750
    z = lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041
    xn, yn, zn = x / 0.95047, y / 1.00000, z / 1.08883
    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kap * t + 16.0) / 116.0)

    fx, fy, fz = _f(xn), _f(yn), _f(zn)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([L, a, b], axis=-1)


def _lab_f64_to_rgb_u8(lab: np.ndarray) -> np.ndarray:
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b / 200.0
    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0

    def _finv(f: np.ndarray) -> np.ndarray:
        f3 = f ** 3
        return np.where(f3 > eps, f3, (116.0 * f - 16.0) / kap)

    x = _finv(fx) * 0.95047
    y = _finv(fy) * 1.00000
    z = _finv(fz) * 1.08883
    r = x * 3.2404542 + y * -1.5371385 + z * -0.4985314
    g = x * -0.9692660 + y * 1.8760108 + z * 0.0415560
    bl = x * 0.0556434 + y * -0.2040259 + z * 1.0572252
    lin = np.clip(np.stack([r, g, bl], axis=-1), 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def compute_lab_anchor_f64(frame_rgb: np.ndarray) -> Dict[str, List[float]]:
    lab = _rgb_u8_to_lab_f64(frame_rgb)
    mean = lab.reshape(-1, 3).mean(axis=0).tolist()
    std = np.maximum(lab.reshape(-1, 3).std(axis=0), 1e-4).tolist()
    return {"mean": mean, "std": std}


def compute_cut_delta_e_f64(frame_a_rgb: np.ndarray, frame_b_rgb: np.ndarray) -> float:
    """Compute scene cut CIE76 ΔE in float64 between global means of adjacent shots."""
    ma = np.array(compute_lab_anchor_f64(frame_a_rgb)["mean"], dtype=np.float64)
    mb = np.array(compute_lab_anchor_f64(frame_b_rgb)["mean"], dtype=np.float64)
    return float(np.linalg.norm(ma - mb))


def reanchor_scene_cielab_f64(
    frames_u8: np.ndarray,
    anchor_stats: Dict[str, List[float]],
    *,
    strength: float = 0.85,
) -> np.ndarray:
    """Reinhard-style float64 CIELAB scene color re-anchoring to prevent longform color drift."""
    t_mean = np.array(anchor_stats["mean"], dtype=np.float64)
    t_std = np.array(anchor_stats["std"], dtype=np.float64)
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-6:
        return frames_u8
    # Estimate source stats from sampled frames for temporal stability (no per-frame flicker)
    sample_idx = np.linspace(0, len(frames_u8) - 1, min(8, len(frames_u8)), dtype=int)
    labs = [_rgb_u8_to_lab_f64(frames_u8[i]) for i in sample_idx]
    stacked = np.concatenate([x.reshape(-1, 3) for x in labs], axis=0)
    s_mean = stacked.mean(axis=0)
    s_std = np.maximum(stacked.std(axis=0), 1e-4)
    # Clamp scale ratio to prevent contrast blow-up on dark/bright transitions
    ratio = np.clip(t_std / s_std, 0.82, 1.25)
    # Prevent dark/bright cross-shot luminance crush: gently nudge L* (<= 3.0 L* units) while strongly matching a*, b*!
    s_ab = s
    delta_l = float(np.clip((t_mean[0] - s_mean[0]) * (0.25 * s), -3.0, 3.0))

    out = np.empty_like(frames_u8)
    for i in range(len(frames_u8)):
        lab = _rgb_u8_to_lab_f64(frames_u8[i])
        matched_ab = (lab[..., 1:] - s_mean[1:]) * ratio[1:] + t_mean[1:]
        blended = lab.copy()
        blended[..., 0] = np.clip(lab[..., 0] + delta_l, 0.0, 100.0)
        blended[..., 1:] = lab[..., 1:] * (1.0 - s_ab) + matched_ab * s_ab
        out[i] = _lab_f64_to_rgb_u8(blended)
    return out


def enforce_retake_duration_rule(
    start_frame: int,
    end_frame: int,
    total_frames: int,
    *,
    fps: int = 24,
    mode: Literal["local_fix", "motion_change"] = "local_fix",
) -> Tuple[int, int]:
    """Enforce Module 3 retake() two-tier duration rule:
    - local_fix (bad hands / blurry face): 1-2s window snapped to 8f boundary
    - motion_change (blocking / action change): auto-expanded to >= 3.2s (>= 77 frames @ 24fps).
    """
    s = max(0, int(start_frame))
    e = max(s + 1, min(int(total_frames), int(end_frame)))
    if mode == "motion_change":
        min_frames = int(math.ceil(3.2 * fps))  # 77 frames @ 24fps
        if (e - s) < min_frames:
            center = (s + e) // 2
            half = (min_frames + 1) // 2
            s = max(0, center - half)
            e = min(int(total_frames), s + min_frames)
            if (e - s) < min_frames:
                s = max(0, e - min_frames)
    else:
        min_frames = int(round(1.0 * fps))
        if (e - s) < min_frames and total_frames >= min_frames:
            center = (s + e) // 2
            s = max(0, center - min_frames // 2)
            e = min(int(total_frames), s + min_frames)
    # Snap to 8-frame LTX latent boundaries
    s_snap = (s // 8) * 8
    e_snap = min(int(total_frames), int(math.ceil(e / 8.0)) * 8)
    if mode == "motion_change" and (e_snap - s_snap) < int(math.ceil(3.2 * fps)) and total_frames >= int(math.ceil(3.2 * fps)):
        e_snap = min(int(total_frames), s_snap + int(math.ceil(3.2 * fps / 8.0)) * 8)
    return s_snap, max(s_snap + 8, min(int(total_frames), e_snap))


def build_32px_rect_latent_mask(
    bbox_xyxy: Optional[Tuple[int, int, int, int]],
    img_h: int,
    img_w: int,
    lat_t: int,
    lat_h: int,
    lat_w: int,
    lat_start: int,
    lat_end: int,
):
    """Build crisp 32px-aligned rectangular binary latent mask strictly on device='cpu' (zero dark halo)."""
    import torch

    mask = torch.zeros((1, 1, int(lat_t), int(lat_h), int(lat_w)), dtype=torch.float32, device="cpu")
    ls = max(0, min(int(lat_t) - 1, int(lat_start)))
    le = max(ls + 1, min(int(lat_t), int(lat_end)))
    if bbox_xyxy is None:
        mask[:, :, ls:le, :, :] = 1.0
        return mask

    x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
    # Snap strictly to 32px pixel grid -> integer latent coordinates (no bilinear feathering in latent space!)
    lx1 = max(0, min(int(lat_w) - 1, (x1 // 32)))
    ly1 = max(0, min(int(lat_h) - 1, (y1 // 32)))
    lx2 = max(lx1 + 1, min(int(lat_w), int(math.ceil(x2 / 32.0))))
    ly2 = max(ly1 + 1, min(int(lat_h), int(math.ceil(y2 / 32.0))))
    mask[:, :, ls:le, ly1:ly2, lx1:lx2] = 1.0
    return mask
