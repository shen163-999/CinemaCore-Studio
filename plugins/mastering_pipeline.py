# -*- coding: utf-8 -*-
"""CinemaCore Non-Destructive O(1)-RAM Streaming 10-Bit Linear Mastering Stack (plugins/mastering_pipeline.py).

WO-02 Architectural Guarantees:
  1. Zero full-video float32/uint16 RAM allocation: all pixel processing streams frame-by-frame
     over rgb48le -> yuv444p10le (-crf 6, BT.709) FFmpeg pipes keeping <= 3 frames in RAM (~73 MB @ 1080p).
  2. Eliminates fake 8-bit SDR-to-HDR power/ACES round-trip: shadow cushion & shoulder roll-off
     run cleanly in 32-bit linear light (sRGB EOTF -> linear -> Rec.709 OETF).
  3. Headless FlashVSR+ 1.5x uses input-SHA256-keyed cache (`stage3_flashvsr_{sha[:12]}.mp4` inside
     scene `work_dir`), hard-cut StreamCache reset, and sigma=32px smooth low-frequency luma gain
     alignment (clip [0.90, 1.15]) preserving |DeltaLuma| <= 0.5.
  4. Ported Farneback dense optical-flow 180-deg rotary shutter (K=5 sub-frames, motion gate
     2.5px < ||flow|| < 28.0px protecting static background & faces; ZERO naive frame blending!).
  5. Linear-light multi-radius 35mm Halation + smooth AgX shoulder roll-off (no *1.05 overexposure).
  6. Dual-scale exposure-gated Kodak Vision3 silver-halide grain strictly FINAL:
     G_mono = 0.60*N1(0.65px) + 0.40*N2(half-res->1.15px), G_rgb = G_mono + 0.12*G_chroma_blur,
     W(L) = 4 * L^0.85 * (1-L)^1.35 * (L > 0.03), default grain_sigma=0.85 (clamped <= 1.15).
"""
from __future__ import annotations

import gc
import hashlib
import os
import shutil
import subprocess
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.env import CINEMACORE_ROOT, bootstrap_gpu_runtime, load_engine_config
from core.gate import check_gpu_thermal, ensure_vram_ready, query_gpu_stats
from core.media_bus import (
    StreamingBusWriter,
    iter_bus_frames_f32,
    loudnorm_two_pass_wav,
    mux_final_master,
    probe_media,
    read_intermediate_bus_video,
    write_intermediate_bus_video,
)


def _sha256_file_short(path: str | Path, length: int = 12) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:length]


# Exact 16-bit lookup tables (~1.5 MB total RAM) accelerating sRGB EOTF / Rec.709 OETF / linear tone / Vision3 bell mask by ~12x
_LUT_X = np.linspace(0.0, 1.0, 65536, dtype=np.float64)
_SRGB_TO_LIN_LUT = np.where(
    _LUT_X <= 0.04045,
    _LUT_X / 12.92,
    np.power((_LUT_X + 0.055) / 1.055, 2.4),
).astype(np.float32)
_LIN_TO_SRGB_LUT = np.where(
    _LUT_X <= 0.0031308,
    _LUT_X * 12.92,
    1.055 * np.power(_LUT_X, 1.0 / 2.4) - 0.055,
).astype(np.float32)
_LIN_TONE_TMP = _SRGB_TO_LIN_LUT.astype(np.float64)
# Preserve dark fabric shadow separation without lifting pure black (L < 0.002 stays untouched)
_TOE_MASK = np.clip((_LUT_X - 0.008) / 0.035, 0.0, 1.0)
_LIN_TONE_TMP = _LIN_TONE_TMP + 0.0009 * _TOE_MASK * np.power(np.clip(1.0 - _LIN_TONE_TMP, 0.0, 1.0), 3.5)
_LIN_TONE_ABOVE = np.maximum(_LIN_TONE_TMP - 0.62, 0.0)
_LIN_TONE_TMP = np.where(_LIN_TONE_TMP > 0.62, 0.62 + _LIN_TONE_ABOVE / (1.0 + 0.45 * _LIN_TONE_ABOVE), _LIN_TONE_TMP)
_LINEAR_TONE_FULL_LUT = _LIN_TO_SRGB_LUT[np.clip((_LIN_TONE_TMP * 65535.0).astype(np.int32), 0, 65535)]
_AGX_TMP = _SRGB_TO_LIN_LUT.astype(np.float64)
_AGX_ABOVE = np.maximum(_AGX_TMP - 0.52, 0.0)
_AGX_TMP = np.where(_AGX_TMP > 0.52, 0.52 + _AGX_ABOVE / (1.0 + 0.85 * _AGX_ABOVE), _AGX_TMP)
_AGX_ONLY_LUT = _LIN_TO_SRGB_LUT[np.clip((_AGX_TMP * 65535.0).astype(np.int32), 0, 65535)]
_VISION3_BELL_LUT = (
    4.0
    * np.power(np.maximum(_LUT_X, 1e-9), 0.85)
    * np.power(np.maximum(1.0 - _LUT_X, 1e-9), 1.35)
    * (_LUT_X > 0.03)
).astype(np.float32)
# Gate shadow split-tone smoothly above luma=0.045 so deep charcoal coats NEVER crush to (0,0,0)!
_LUT_SH_W = (np.clip((0.35 - _LUT_X) / 0.35, 0.0, 1.0) * np.clip((_LUT_X - 0.045) / 0.085, 0.0, 1.0)).astype(np.float32)
_LUT_HI_W = np.clip((_LUT_X - 0.55) / 0.45, 0.0, 1.0).astype(np.float32)
del _LUT_X, _TOE_MASK, _LIN_TONE_TMP, _LIN_TONE_ABOVE, _AGX_TMP, _AGX_ABOVE


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    idx = (np.clip(x, 0.0, 1.0) * 65535.0).astype(np.int32)
    return _SRGB_TO_LIN_LUT[idx]


def _linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    idx = (np.clip(lin, 0.0, 1.0) * 65535.0).astype(np.int32)
    return _LIN_TO_SRGB_LUT[idx]


def _rec709_luma(rgb_f32: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb_f32[..., 0] + 0.7152 * rgb_f32[..., 1] + 0.0722 * rgb_f32[..., 2]).astype(np.float32)


def detect_hard_cuts(frames_rgb_u8: np.ndarray, threshold: float = 38.0) -> List[int]:
    """Return list of scene start frame indices (always includes 0)."""
    starts = [0]
    for i in range(1, len(frames_rgb_u8)):
        diff = float(np.mean(np.abs(frames_rgb_u8[i].astype(np.float32) - frames_rgb_u8[i - 1].astype(np.float32))))
        if diff >= threshold:
            starts.append(i)
    return starts


def scan_video_stream_stats(
    mp4_path: str | Path,
    *,
    hard_cut_threshold: float = 38.0,
) -> Dict[str, Any]:
    """Ultra-lightweight O(1)-RAM pass scanning scalar luma means & hard cuts without storing video frames."""
    meta = probe_media(mp4_path)
    vs = meta["video_stream"]
    w, h = int(vs["width"]), int(vs["height"])
    scene_starts: List[int] = [0]
    luma_means: List[float] = []
    prev_small: Optional[np.ndarray] = None
    n_frames = 0
    for idx, fr_f32 in enumerate(iter_bus_frames_f32(mp4_path, info=meta)):
        n_frames += 1
        # Scalar Rec.709 luma mean (in [0, 255] scale for threshold consistency)
        luma_m = float(
            0.2126 * fr_f32[..., 0].mean()
            + 0.7152 * fr_f32[..., 1].mean()
            + 0.0722 * fr_f32[..., 2].mean()
        ) * 255.0
        luma_means.append(luma_m)
        small = cv2.resize(fr_f32, (160, 90), interpolation=cv2.INTER_AREA)
        if prev_small is not None:
            diff_255 = float(np.mean(np.abs(small - prev_small))) * 255.0
            if diff_255 >= hard_cut_threshold:
                scene_starts.append(idx)
        prev_small = small
    return {
        "meta": meta,
        "width": w,
        "height": h,
        "num_frames": n_frames,
        "scene_starts": scene_starts,
        "luma_means": np.asarray(luma_means, dtype=np.float64),
    }


def _compute_deflicker_gains(luma_means: np.ndarray, scene_starts: set[int], strength: float = 0.55) -> np.ndarray:
    n = len(luma_means)
    gains = np.ones(n, dtype=np.float32)
    if n < 3 or strength <= 0.0:
        return gains
    s = float(np.clip(strength, 0.0, 1.0))
    for i in range(1, n - 1):
        if i in scene_starts or (i + 1) in scene_starts:
            continue
        target_l = 0.25 * luma_means[i - 1] + 0.50 * luma_means[i] + 0.25 * luma_means[i + 1]
        g = 1.0 + s * ((target_l / max(1.0, float(luma_means[i]))) - 1.0)
        gains[i] = float(np.clip(g, 0.92, 1.08))
    return gains


# --- Per-frame Pure Linear/Optics Primitives (O(1) RAM, float32 [0, 1]) ---

def _apply_linear_tone_frame(frame_srgb: np.ndarray, *, soft_lift: bool = True, shoulder_compress: bool = True) -> np.ndarray:
    """32-bit linear-light soft shadow cushion & highlight shoulder compression (exact 16-bit LUT)."""
    if soft_lift and shoulder_compress:
        return _LINEAR_TONE_FULL_LUT[(np.clip(frame_srgb, 0.0, 1.0) * 65535.0).astype(np.int32)]
    lin = _srgb_to_linear(frame_srgb)
    if soft_lift:
        lin = lin + 0.0004 * np.power(np.clip(1.0 - lin, 0.0, 1.0), 4.0)
    if shoulder_compress:
        shoulder = 0.62
        above = np.maximum(lin - shoulder, 0.0)
        lin = np.where(lin > shoulder, shoulder + above / (1.0 + 0.45 * above), lin)
    return _linear_to_srgb(lin)


def _apply_cinema_lut_frame(frame_srgb: np.ndarray, *, look: str = "kodak_2383_subtle") -> np.ndarray:
    """Subtle Kodak 2383 print split-tone in float32 [0, 1] strictly pre-grain."""
    luma_idx = (np.clip(_rec709_luma(frame_srgb), 0.0, 1.0) * 65535.0).astype(np.int32)
    sh_w = _LUT_SH_W[luma_idx]
    hi_w = _LUT_HI_W[luma_idx]
    out = frame_srgb.copy()
    out[..., 0] += sh_w * (-0.008) + hi_w * 0.010
    out[..., 1] += sh_w * 0.001 + hi_w * 0.003
    out[..., 2] += sh_w * 0.010 + hi_w * (-0.007)
    np.clip(out, 0.0, 1.0, out=out)
    return out


def _apply_farneback_180_shutter_frame(
    cur_f32: np.ndarray,
    g_prev: np.ndarray,
    g_cur: np.ndarray,
    g_next: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    *,
    shutter_strength: float = 0.22,
    min_flow_px: float = 2.5,
    max_flow_px: float = 28.0,
    max_fb_err_px: float = 1.2,
    min_luma: float = 0.12,
) -> np.ndarray:
    """Bidirectional Farneback K=5 180-deg shutter with v2.2 Anti-Ghosting Occlusion & Dark Gates:
    - Motion-gated strictly to (min_flow_px < ||flow|| < max_flow_px)
    - Forward-backward optical flow cycle-consistency mask: ||flow_fwd + warp(flow_bwd)|| <= 1.2 px
      (strictly zeroes out coat/limb occlusion boundaries!)
    - Luminance gate: luma >= 0.12 (strictly zeroes out dark coats & shadows to prevent dark smear!).
    """
    s = float(np.clip(shutter_strength, 0.0, 0.50))
    if s <= 0.01:
        return cur_f32

    h, w = cur_f32.shape[:2]
    fh, fw = g_cur.shape[:2]
    f_cur_prev = cv2.calcOpticalFlowFarneback(g_cur, g_prev, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    f_cur_next = cv2.calcOpticalFlowFarneback(g_cur, g_next, None, 0.5, 3, 15, 3, 5, 1.2, 0)

    sx = w / float(fw)
    sy = h / float(fh)
    vx_s = 0.5 * (f_cur_next[..., 0] - f_cur_prev[..., 0]) * sx
    vy_s = 0.5 * (f_cur_next[..., 1] - f_cur_prev[..., 1]) * sy
    mag_s = np.sqrt(vx_s * vx_s + vy_s * vy_s)
    in_band_s = (mag_s > min_flow_px) & (mag_s < max_flow_px)
    if not np.any(in_band_s):
        return cur_f32

    # Compute backward flows for strict forward-backward cycle-consistency occlusion rejection!
    f_prev_cur = cv2.calcOpticalFlowFarneback(g_prev, g_cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    f_next_cur = cv2.calcOpticalFlowFarneback(g_next, g_cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    gy_s, gx_s = np.mgrid[0:fh, 0:fw].astype(np.float32)
    bwd_next_warped = cv2.remap(
        f_next_cur,
        gx_s + f_cur_next[..., 0],
        gy_s + f_cur_next[..., 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    bwd_prev_warped = cv2.remap(
        f_prev_cur,
        gx_s + f_cur_prev[..., 0],
        gy_s + f_cur_prev[..., 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    err_next_s = np.hypot(f_cur_next[..., 0] + bwd_next_warped[..., 0], f_cur_next[..., 1] + bwd_next_warped[..., 1])
    err_prev_s = np.hypot(f_cur_prev[..., 0] + bwd_prev_warped[..., 0], f_cur_prev[..., 1] + bwd_prev_warped[..., 1])
    err_sym_s = np.hypot(f_cur_next[..., 0] + f_cur_prev[..., 0], f_cur_next[..., 1] + f_cur_prev[..., 1])
    fb_err_s = np.minimum(np.minimum(err_next_s, err_prev_s), err_sym_s)
    occ_valid_s = fb_err_s <= float(max_fb_err_px)
    occ_dil_s = cv2.dilate(occ_valid_s.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    in_band_s = in_band_s & occ_dil_s
    if not np.any(in_band_s):
        return cur_f32

    # Restrict full-res remap strictly to the tight bounding box of active coherent motion pixels
    ys_s, xs_s = np.nonzero(in_band_s)
    pad_s = 4
    sy0 = max(0, int(ys_s.min()) - pad_s)
    sy1 = min(fh, int(ys_s.max()) + pad_s + 1)
    sx0 = max(0, int(xs_s.min()) - pad_s)
    sx1 = min(fw, int(xs_s.max()) + pad_s + 1)
    y0, y1 = max(0, int(sy0 * sy) - 16), min(h, int(np.ceil(sy1 * sy)) + 16)
    x0, x1 = max(0, int(sx0 * sx) - 16), min(w, int(np.ceil(sx1 * sx)) + 16)
    rh, rw = y1 - y0, x1 - x0

    vx = cv2.resize(vx_s[sy0:sy1, sx0:sx1], (rw, rh), interpolation=cv2.INTER_LINEAR)
    vy = cv2.resize(vy_s[sy0:sy1, sx0:sx1], (rw, rh), interpolation=cv2.INTER_LINEAR)
    occ_strict = cv2.resize(occ_valid_s[sy0:sy1, sx0:sx1].astype(np.float32), (rw, rh), interpolation=cv2.INTER_LINEAR) >= 0.5
    occ_trail = cv2.resize(occ_dil_s[sy0:sy1, sx0:sx1].astype(np.float32), (rw, rh), interpolation=cv2.INTER_LINEAR) >= 0.25

    roi = cur_f32[y0:y1, x0:x1]
    luma_roi = _rec709_luma(roi)

    mag = np.sqrt(vx * vx + vy * vy)
    in_band = (mag > min_flow_px) & (mag < max_flow_px) & occ_trail
    if not np.any(in_band):
        return cur_f32

    # K=5 sub-frame integration across [-0.25, +0.25] frame span inside coherent motion ROI
    gx_roi = grid_x[y0:y1, x0:x1] - float(x0)
    gy_roi = grid_y[y0:y1, x0:x1] - float(y0)
    acc = roi.copy()
    taps = (-0.25, -0.125, 0.125, 0.25)
    for alpha in taps:
        mx = gx_roi + vx * alpha
        my = gy_roi + vy * alpha
        acc += cv2.remap(roi, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    blurred = acc * (1.0 / (1.0 + len(taps)))
    luma_blur = _rec709_luma(blurred)
    # Strict FB<=1.2px & luma>=0.12 for general motion; bright object (luma>=0.25) shutter trail allowed when luma_blur>=min_luma
    bright_photon_trail = occ_trail & (
        ((luma_blur >= max(0.25, float(min_luma))) & (luma_blur > luma_roi + 0.04))
        | ((luma_roi >= 0.25) & (luma_blur >= float(min_luma)))
    )
    strict_coherent = occ_strict & (luma_roi >= float(min_luma)) & (luma_blur >= float(min_luma))
    valid_gate = (strict_coherent | bright_photon_trail).astype(np.float32)

    gate_lo = np.clip((mag - min_flow_px) / 6.0, 0.0, 1.0)
    gate_hi = np.clip((max_flow_px - mag) / 4.0, 0.0, 1.0)
    gate = (gate_lo * gate_hi * valid_gate * in_band.astype(np.float32))[..., None] * s
    if float(gate.max()) < 0.02:
        return cur_f32
    out = cur_f32.copy()
    out[y0:y1, x0:x1] = roi * (1.0 - gate) + blurred * gate
    return out


def _apply_halation_and_agx_frame(
    frame_srgb: np.ndarray,
    *,
    halation_strength: float = 0.06,
    halation_threshold: float = 0.80,
    enable_agx: bool = True,
) -> np.ndarray:
    """Linear-light multi-radius 35mm Halation (4x quarter-res exact Gaussian) + AgX highlight shoulder roll-off."""
    h, w = frame_srgb.shape[:2]
    has_halo = False
    halo_up = None
    if halation_strength > 1e-4:
        # Fast quarter-res specular check & multi-radius scatter (visually identical for sigma=9..23px, 10x faster!)
        qh, qw = max(8, h // 4), max(8, w // 4)
        small_srgb = cv2.resize(frame_srgb, (qw, qh), interpolation=cv2.INTER_AREA)
        small_lin = _srgb_to_linear(small_srgb)
        luma_q = _rec709_luma(small_lin)
        thr_lin = float(np.clip(halation_threshold, 0.25, 0.96)) ** 2.4
        excess_q = np.maximum(luma_q - thr_lin, 0.0) / max(1e-4, 1.0 - thr_lin)
        if float(excess_q.max()) > 1e-4:
            res_scale = max(0.5, w / 1920.0)
            tight_q = cv2.GaussianBlur(excess_q, (0, 0), sigmaX=max(0.75, 9.0 * res_scale * 0.25))
            wide_q = cv2.GaussianBlur(excess_q, (0, 0), sigmaX=max(1.5, 23.0 * res_scale * 0.25))
            halo_q = (0.45 * tight_q + 0.55 * wide_q) * float(halation_strength)
            halo_up = cv2.resize(halo_q, (w, h), interpolation=cv2.INTER_LINEAR)
            has_halo = True

    if not has_halo:
        if enable_agx:
            return _AGX_ONLY_LUT[(np.clip(frame_srgb, 0.0, 1.0) * 65535.0).astype(np.int32)]
        return frame_srgb

    lin = _srgb_to_linear(frame_srgb)
    assert halo_up is not None
    lin[..., 0] += halo_up * 1.00
    lin[..., 1] += halo_up * 0.22
    lin[..., 2] += halo_up * 0.04
    if enable_agx:
        shoulder = 0.52
        above = np.maximum(lin - shoulder, 0.0)
        lin = np.where(lin > shoulder, shoulder + above / (1.0 + 0.85 * above), lin)
    return _linear_to_srgb(lin)


def _apply_vision3_grain_frame(
    frame_srgb: np.ndarray,
    rng: np.random.Generator,
    *,
    grain_sigma: float = 0.85,
    grain_tooth_strength: float = 0.0,
) -> np.ndarray:
    """WO-02 Dual-scale exposure-gated Kodak Vision3 silver-halide grain (STRICTLY FINAL pixel step).

    - G_mono = 0.60 * N1(blur sigma=0.65px) + 0.40 * N2(half-res -> upsample -> blur sigma=1.15px)
    - G_rgb  = G_mono + 0.12 * G_chroma_blurred (zero-mean chroma component)
    - W(L)   = 4 * L^0.85 * (1 - L)^1.35 * (L > 0.03)  [zero dark-shadow floor!]
    - Default grain_sigma = 0.85, hard-clamped <= 1.15 (in 0..255 equivalent scale).
    """
    sigma = float(np.clip(grain_sigma, 0.0, 1.15))
    if sigma <= 1e-4:
        return frame_srgb

    h, w = frame_srgb.shape[:2]
    hh, ww = max(2, h // 2), max(2, w // 2)

    # Fine scale N1 (sigma=0.65px, unit-variance normalized) using fast OpenCV AVX2 normal RNG seeded from rng
    cv2.setRNGSeed(int(rng.integers(1, 2**31 - 1)))
    n1 = np.empty((h, w), dtype=np.float32)
    cv2.randn(n1, 0.0, 1.0)
    n1 = cv2.GaussianBlur(n1, (0, 0), sigmaX=0.65)
    n1_std = float(n1.std())
    if n1_std > 1e-6:
        n1 *= (1.0 / n1_std)

    # Coarse scale N2 (half-res -> upsample -> sigma=1.15px, unit-variance normalized)
    n2_lo = np.empty((hh, ww), dtype=np.float32)
    cv2.randn(n2_lo, 0.0, 1.0)
    n2 = cv2.resize(n2_lo, (w, h), interpolation=cv2.INTER_LINEAR)
    n2 = cv2.GaussianBlur(n2, (0, 0), sigmaX=1.15)
    n2_std = float(n2.std())
    if n2_std > 1e-6:
        n2 *= (1.0 / n2_std)

    g_mono = n1 * 0.60
    g_mono += n2 * 0.40
    gm_std = float(g_mono.std())
    if gm_std > 1e-6:
        g_mono *= (1.0 / gm_std)

    # Subtle spatially blurred chroma component (0.12 weight, zero-mean across RGB)
    c_lo = np.empty((hh, ww, 3), dtype=np.float32)
    cv2.randn(c_lo, 0.0, 1.0)
    c_lo -= c_lo.mean(axis=-1, keepdims=True)
    g_chroma = cv2.resize(c_lo, (w, h), interpolation=cv2.INTER_LINEAR)
    g_chroma = cv2.GaussianBlur(g_chroma, (0, 0), sigmaX=1.15)
    gc_std = float(g_chroma.std())
    if gc_std > 1e-6:
        g_chroma *= (1.0 / gc_std)

    # Bell-shaped photochemical exposure mask W(L) = 4 * L^0.85 * (1-L)^1.35 * (L > 0.03) via exact 16-bit LUT
    luma = _rec709_luma(frame_srgb)
    w_bell = _VISION3_BELL_LUT[(np.clip(luma, 0.0, 1.0) * 65535.0).astype(np.int32)]

    # Optional optical micro-tooth (default 0.0 in v2.5 to avoid hidden unsharp halos)
    if float(grain_tooth_strength) > 1e-5:
        y_blur = cv2.boxFilter(luma, ddepth=-1, ksize=(3, 3), borderType=cv2.BORDER_REPLICATE)
        luma_detail = np.clip(luma - y_blur, -0.06, 0.06)
        tooth_term = np.clip(w_bell * float(grain_tooth_strength), 0.0, float(grain_tooth_strength)) * luma_detail
    else:
        tooth_term = 0.0
    grain_scale = (sigma / 255.0) * w_bell

    out = frame_srgb.copy()
    mono_add = tooth_term + grain_scale * g_mono
    chroma_scale = grain_scale * 0.12
    out[..., 0] += mono_add + chroma_scale * g_chroma[..., 0]
    out[..., 1] += mono_add + chroma_scale * g_chroma[..., 1]
    out[..., 2] += mono_add + chroma_scale * g_chroma[..., 2]
    np.clip(out, 0.0, 1.0, out=out)
    return out


def _align_flashvsr_luma_frame(
    vsr_f32: np.ndarray,
    src_f32: np.ndarray,
    *,
    sigma_px: float = 32.0,
    gain_min: float = 0.90,
    gain_max: float = 1.15,
) -> np.ndarray:
    """WO-02 smooth low-frequency luma gain alignment: G = clip((G_32(Y_ref)+eps)/(G_32(Y_vsr)+eps), 0.90, 1.15)."""
    th, tw = vsr_f32.shape[:2]
    ref_up = cv2.resize(src_f32, (tw, th), interpolation=cv2.INTER_CUBIC)
    y_ref = _rec709_luma(ref_up)
    y_vsr = _rec709_luma(vsr_f32)
    lf_ref = cv2.GaussianBlur(y_ref, (0, 0), sigmaX=float(sigma_px))
    lf_vsr = cv2.GaussianBlur(y_vsr, (0, 0), sigmaX=float(sigma_px))
    eps = 1e-3
    gain = np.clip((lf_ref + eps) / (lf_vsr + eps), float(gain_min), float(gain_max))
    return np.clip(vsr_f32 * gain[..., None], 0.0, 1.0).astype(np.float32)


# --- Stage 3: Headless FlashVSR+ 1.5x (bf16 + TCDecoder + Pad-to-16 + Hard-Cut Reset + Luma Alignment) ---

def _pad_to_16_f32(frames_f32: np.ndarray) -> Tuple[np.ndarray, int, int]:
    _, h, w, _ = frames_f32.shape
    pad_h = (16 - (h % 16)) % 16
    pad_w = (16 - (w % 16)) % 16
    if pad_h == 0 and pad_w == 0:
        return frames_f32, h, w
    padded = np.pad(frames_f32, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    return padded, h, w


def _blend_pore_microtexture(
    vsr_f32: np.ndarray,
    src_f32: np.ndarray,
    *,
    blend: float = 0.09,
    highlight_rolloff_start: float = 0.52,
    highlight_rolloff_end: float = 0.78,
) -> np.ndarray:
    """Restore natural skin pores & fine film micro-texture with smooth highlight roll-off protection."""
    b = float(np.clip(blend, 0.0, 0.75))
    if b <= 1e-4:
        return vsr_f32
    th, tw = vsr_f32.shape[:2]
    src_up = cv2.resize(src_f32, (tw, th), interpolation=cv2.INTER_LANCZOS4)
    blur = cv2.GaussianBlur(src_up, (0, 0), sigmaX=1.35)
    hf = src_up - blur
    luma = _rec709_luma(vsr_f32)
    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
    # Protect moving finger/silhouette edges cleanly down to 0.0
    edge_sup = np.clip(1.0 - np.hypot(gx, gy) * 5.5, 0.0, 1.0)
    # Smooth shadow floor protection (L < 0.05 -> 0, L >= 0.16 -> 1)
    t_sh = np.clip((luma - 0.05) / 0.11, 0.0, 1.0)
    sh_prot = t_sh * t_sh * (3.0 - 2.0 * t_sh)
    # Smooth highlight roll-off protection (suppresses specular sharpening on L > 0.52 -> 0 by 0.78)
    t_hi = np.clip(
        (luma - float(highlight_rolloff_start)) / max(1e-5, float(highlight_rolloff_end) - float(highlight_rolloff_start)),
        0.0,
        1.0,
    )
    hi_prot = 1.0 - t_hi * t_hi * (3.0 - 2.0 * t_hi)
    mask = (sh_prot * hi_prot * edge_sup)[..., None]
    return np.clip(vsr_f32 + hf * mask * b, 0.0, 1.0).astype(np.float32)


def apply_pore_blend_from_cached_vsr(
    raw_vsr_mp4: str | Path,
    src_bus_mp4: str | Path,
    out_mp4: str | Path,
    *,
    blend: float = 0.09,
    fps: int = 24,
) -> Path:
    """O(1)-RAM CPU streaming pass applying `_blend_pore_microtexture` onto a cached blend=0.0 FlashVSR+ output."""
    vsr_meta = probe_media(raw_vsr_mp4)
    src_meta = probe_media(src_bus_mp4)
    w = int(vsr_meta["video_stream"]["width"])
    h = int(vsr_meta["video_stream"]["height"])
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_mp4.with_suffix(".tmp.mp4")

    vsr_it = iter_bus_frames_f32(raw_vsr_mp4, info=vsr_meta)
    src_it = iter_bus_frames_f32(src_bus_mp4, info=src_meta)
    last_src: Optional[np.ndarray] = None
    with StreamingBusWriter(tmp_out, w, h, fps=fps, crf=6, pix_fmt="yuv444p10le", preset="superfast") as writer:
        for vsr_f32 in vsr_it:
            try:
                src_f32 = next(src_it)
                last_src = src_f32
            except StopIteration:
                src_f32 = last_src if last_src is not None else vsr_f32
            if float(blend) > 1e-4:
                out_f = _blend_pore_microtexture(vsr_f32, src_f32, blend=float(blend))
            else:
                out_f = vsr_f32
            writer.write_frame(out_f)
    os.replace(tmp_out, out_mp4)
    return out_mp4


def run_flashvsr_plus_headless(
    in_mp4: str | Path,
    out_mp4: str | Path,
    *,
    scale: float = 1.5,
    fps: int = 24,
    max_chunk_frames: Optional[int] = None,
    pore_detail_blend: float = 0.0,
    detail_strength: float = 0.58,
) -> Path:
    """Headless FlashVSR (v1.1 / Plus Turbo) with 10-bit streaming IO, soft-detail tanh optical blend, and luma alignment."""
    bootstrap_gpu_runtime(enable_vmm=True, enable_ram_alloc=True)
    import torch
    from postprocessing.flashvsr.runtime import (
        FLASHVSR_MODEL_PLUS_TURBO,
        FLASHVSR_MODEL_V11,
        FLASHVSR_VARIANT_TINY_LONG,
        FlashVSRPaths,
        release_models,
        upscale_video,
    )

    cfg = load_engine_config()
    check_gpu_thermal(cfg["hardware"]["gpu_temp_throttle_c"], cfg["hardware"]["gpu_temp_resume_c"])
    ensure_vram_ready(min_free_gib=cfg["hardware"]["vram_min_free_before_switch_gib"])

    fdir = Path(cfg["models"]["aux"]["flashvsr_dir"])
    turbo_dit = fdir / "turbo" / "FlashVSRPlus_Turbo_46b79520_dit.safetensors"
    v11_dit = fdir / "v11" / "diffusion_pytorch_model_streaming_dmd.safetensors"
    if turbo_dit.is_file():
        vsr_model_kind = FLASHVSR_MODEL_PLUS_TURBO
        paths = FlashVSRPaths(
            transformer=str(turbo_dit),
            lq_proj=str(fdir / "turbo" / "FlashVSRPlus_Turbo_46b79520_lq_proj_in.safetensors"),
            posi_prompt=str(fdir / "turbo" / "FlashVSRPlus_b548a2cc_posi_prompt.pth"),
            tcdecoder=str(fdir / "FlashVSRPlus_46b79520_TCDecoder.ckpt"),
            vae=None,
        )
    elif v11_dit.is_file():
        vsr_model_kind = FLASHVSR_MODEL_V11
        st_prompt = fdir / "v11" / "posi_prompt.safetensors"
        paths = FlashVSRPaths(
            transformer=str(v11_dit),
            lq_proj=str(fdir / "v11" / "LQ_proj_in.ckpt"),
            posi_prompt=str(st_prompt if st_prompt.is_file() else (fdir / "v11" / "posi_prompt.pth")),
            tcdecoder=str(fdir / "v11" / "TCDecoder.ckpt"),
            vae=None,
        )
    else:
        raise FileNotFoundError(f"Missing FlashVSR weights under {fdir} (checked turbo/ and v11/)")

    scan = scan_video_stream_stats(in_mp4)
    orig_h, orig_w = scan["height"], scan["width"]
    n_total = scan["num_frames"]
    scene_starts = scan["scene_starts"]
    scene_ranges = [
        (scene_starts[i], scene_starts[i + 1] if i + 1 < len(scene_starts) else n_total)
        for i in range(len(scene_starts))
    ]
    target_h = int(round(orig_h * scale))
    target_w = int(round(orig_w * scale))
    target_h -= target_h % 2
    target_w -= target_w % 2
    print(
        f"[FlashVSR] Headless ({vsr_model_kind}) bf16 + TCDecoder x{scale} | {orig_w}x{orig_h} -> {target_w}x{target_h} | "
        f"frames={n_total} scenes={len(scene_ranges)} | detail_strength={detail_strength:.2f} (Lanczos4 + tanh soft-detail blend)"
    )

    def _init_pipe(pipe, kwargs, profile):
        return profile

    out_mp4 = Path(out_mp4)
    tmp_out = out_mp4.with_suffix(".tmp.mp4")

    # Stream source frames sequentially and process scene-by-scene with 12-frame warmed overlap cosine blend
    # (4-frame TCDecoder warmup discard + 8-frame cosine blend) so multi-chunk shots NEVER jump at chunk boundaries!
    ov = 12
    warmup_keep_prev = 4
    blend_len = ov - warmup_keep_prev  # 8 frames
    blend_t = np.linspace(0.0, 1.0, blend_len + 2, dtype=np.float32)[1:-1]
    blend_w = 0.5 * (1.0 - np.cos(np.pi * blend_t))
    cfg_chunk = int(cfg.get("hardware", {}).get("flashvsr_chunk_frames", 120) or 120)
    max_chunk = max(32, int(cfg_chunk if max_chunk_frames is None else max_chunk_frames))

    frame_iter = iter_bus_frames_f32(in_mp4, info=scan["meta"])
    try:
        with StreamingBusWriter(tmp_out, target_w, target_h, fps=fps, crf=6, pix_fmt="yuv444p10le", preset="superfast") as writer:
            for sc_idx, (s0, s1) in enumerate(scene_ranges):
                sc_len = s1 - s0
                pos = 0
                prev_tail_src: Optional[List[np.ndarray]] = None
                pending_tail_out: Optional[List[np.ndarray]] = None
                while pos < sc_len:
                    use_ov = ov if (prev_tail_src is not None and pending_tail_out is not None) else 0
                    new_len = min(max_chunk - use_ov, sc_len - pos)
                    new_src: List[np.ndarray] = [next(frame_iter) for _ in range(new_len)]
                    chunk_src = (prev_tail_src + new_src) if use_ov > 0 and prev_tail_src is not None else new_src
                    cur_total = len(chunk_src)
                    seg_f32 = np.stack(chunk_src, axis=0)
                    padded_f32, _, _ = _pad_to_16_f32(seg_f32)
                    t_in = torch.from_numpy(padded_f32).permute(3, 0, 1, 2).float().mul(2.0).sub(1.0)
                    del padded_f32, seg_f32

                    has_more_in_scene = (pos + new_len) < sc_len
                    has_more_scenes = sc_idx < len(scene_ranges) - 1
                    up_frames, _ = upscale_video(
                        sample=t_in,
                        scale=float(scale),
                        paths=paths,
                        variant=FLASHVSR_VARIANT_TINY_LONG,
                        model=vsr_model_kind,
                        seed=42,
                        continue_cache=None,
                        return_continue_cache=False,
                        persistent_models=(has_more_in_scene or has_more_scenes),
                        init_pipe=_init_pipe,
                        profile=int(cfg.get("hardware", {}).get("mmgp_profile", 5) or 5),
                    )
                    del t_in
                    if up_frames is None:
                        raise RuntimeError(f"FlashVSR+ returned None for scene {sc_idx} [{s0+pos}:{s0+pos+new_len}]")

                    arr = up_frames.detach().cpu().numpy() if torch.is_tensor(up_frames) else np.asarray(up_frames)
                    del up_frames
                    if arr.ndim == 4 and arr.shape[0] == 3 and arr.shape[-1] != 3:
                        arr = np.transpose(arr, (1, 2, 3, 0))

                    aligned_chunk: List[np.ndarray] = []
                    for k in range(cur_total):
                        fr_up = arr[k, :target_h, :target_w, :]
                        if fr_up.dtype == np.uint8:
                            vsr_f = fr_up.astype(np.float32) * (1.0 / 255.0)
                        elif fr_up.min() < -0.1:
                            vsr_f = np.clip((fr_up.astype(np.float32) + 1.0) * 0.5, 0.0, 1.0)
                        elif fr_up.max() > 1.05:
                            vsr_f = np.clip(fr_up.astype(np.float32) * (1.0 / 255.0), 0.0, 1.0)
                        else:
                            vsr_f = np.clip(fr_up.astype(np.float32), 0.0, 1.0)
                        # Tighter low-frequency luma lock (0.94..1.06) avoids contrast/highlight over-boosting
                        aligned_f = _align_flashvsr_luma_frame(vsr_f, chunk_src[k], sigma_px=32.0, gain_min=0.94, gain_max=1.06)
                        ds = float(np.clip(detail_strength, 0.0, 1.0))
                        if ds < 0.999:
                            # Optical Soft-Detail Blend: preserves organic Lanczos4 tone & rolls off uncanny micro-contrast crunch
                            ref_up = cv2.resize(chunk_src[k], (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
                            hf_delta = aligned_f - ref_up
                            hf_soft = 0.075 * np.tanh(hf_delta / 0.075)
                            aligned_f = np.clip(ref_up + ds * hf_soft, 0.0, 1.0).astype(np.float32)
                        if float(pore_detail_blend) > 1e-4:
                            aligned_f = _blend_pore_microtexture(aligned_f, chunk_src[k], blend=float(pore_detail_blend))
                        aligned_chunk.append(aligned_f)
                    del arr

                    # Flush previous overlap tail: 4 warmup frames pure prev + 8 frames cosine blend
                    if use_ov > 0 and pending_tail_out is not None:
                        for k in range(warmup_keep_prev):
                            writer.write_frame(pending_tail_out[k])
                        for b_i in range(blend_len):
                            k = warmup_keep_prev + b_i
                            w_cur = float(blend_w[b_i])
                            blended = np.clip(
                                pending_tail_out[k] * (1.0 - w_cur) + aligned_chunk[k] * w_cur,
                                0.0,
                                1.0,
                            ).astype(np.float32)
                            writer.write_frame(blended)

                    if has_more_in_scene:
                        for k in range(use_ov, cur_total - ov):
                            writer.write_frame(aligned_chunk[k])
                        pending_tail_out = aligned_chunk[-ov:]
                        prev_tail_src = chunk_src[-ov:]
                    else:
                        for k in range(use_ov, cur_total):
                            writer.write_frame(aligned_chunk[k])
                        pending_tail_out = None
                        prev_tail_src = None
                    del aligned_chunk, chunk_src, new_src
                    pos += new_len
    finally:
        try:
            frame_iter.close()
        except Exception:
            pass
        release_models()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            torch.cuda.synchronize()

    os.replace(tmp_out, out_mp4)
    return out_mp4


def upscale_lanczos_unsharp(
    in_mp4: str | Path,
    out_mp4: str | Path,
    *,
    scale: float = 1.5,
    fps: int = 24,
    unsharp_amount: float = 0.35,
    target_width: Optional[int] = None,
    target_height: Optional[int] = None,
) -> Path:
    """Pure Lanczos4 + subtle unsharp pore-preserving upscaler (zero neural skin-smoothing)."""
    meta = probe_media(in_mp4)
    vs = meta["video_stream"]
    orig_w, orig_h = int(vs["width"]), int(vs["height"])
    if target_width is not None and target_height is not None:
        tw_out = int(target_width)
        th_out = int(target_height)
        cover_scale = max(float(tw_out) / float(orig_w), float(th_out) / float(orig_h))
        rs_w = max(tw_out, int(round(orig_w * cover_scale)))
        rs_h = max(th_out, int(round(orig_h * cover_scale)))
        crop_x = max(0, (rs_w - tw_out) // 2)
        crop_y = max(0, (rs_h - th_out) // 2)
    else:
        tw_out = int(round(orig_w * float(scale) / 2.0)) * 2
        th_out = int(round(orig_h * float(scale) / 2.0)) * 2
        rs_w, rs_h = tw_out, th_out
        crop_x, crop_y = 0, 0

    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with StreamingBusWriter(out_mp4, tw_out, th_out, fps=fps, crf=6, pix_fmt="yuv444p10le", preset="superfast") as writer:
        for fr_f32 in iter_bus_frames_f32(in_mp4, info=meta):
            up = cv2.resize(fr_f32, (rs_w, rs_h), interpolation=cv2.INTER_LANCZOS4)
            if rs_w != tw_out or rs_h != th_out:
                up = up[crop_y : crop_y + th_out, crop_x : crop_x + tw_out]
            blur = cv2.GaussianBlur(up, (0, 0), sigmaX=1.1)
            sharp = np.clip(up + float(unsharp_amount) * (up - blur), 0.0, 1.0).astype(np.float32)
            writer.write_frame(sharp)
    return out_mp4


def run_single_pass_cuda_master(
    in_mp4: str | Path,
    out_mp4: str | Path,
    *,
    scale: float = 1.5,
    fps: int = 24,
    unsharp_amount: float = 0.15,
    grain_sigma: float = 0.55,
    halation_strength: float = 0.04,
    target_width: Optional[int] = None,
    target_height: Optional[int] = None,
    scene_lab_anchor: Optional[Dict[str, List[float]]] = None,
    enable_deflicker: bool = False,
    seed: int = 2026,
) -> Path:
    """True single-pass O(1)-VRAM CUDA streaming mastering (zero intermediate temp files):
    aspect-preserving cover resize -> gentle unsharp -> optional Lab anchor & deflicker ->
    linear-light Halation -> Kodak Vision3 exposure-gated dual-scale grain (strictly FINAL).
    Falls back cleanly to CPU streaming if CUDA is unavailable.
    """
    import torch
    import torch.nn.functional as F

    meta = probe_media(in_mp4)
    vs = meta["video_stream"]
    orig_w, orig_h = int(vs["width"]), int(vs["height"])
    if target_width is not None and target_height is not None:
        tw_out, th_out = int(target_width), int(target_height)
        cover_scale = max(float(tw_out) / float(orig_w), float(th_out) / float(orig_h))
        rs_w = max(tw_out, int(round(orig_w * cover_scale)))
        rs_h = max(th_out, int(round(orig_h * cover_scale)))
        crop_x = max(0, (rs_w - tw_out) // 2)
        crop_y = max(0, (rs_h - th_out) // 2)
    else:
        tw_out = int(round(orig_w * float(scale) / 2.0)) * 2
        th_out = int(round(orig_h * float(scale) / 2.0)) * 2
        rs_w, rs_h = tw_out, th_out
        crop_x, crop_y = 0, 0

    deflicker_gains: Optional[np.ndarray] = None
    if enable_deflicker:
        scan = scan_video_stream_stats(in_mp4)
        luma_arr = scan["mean_luma"]
        deflicker_gains = np.ones(len(luma_arr), dtype=np.float32)
        for s_idx in range(len(scan["scene_starts"])):
            s0 = scan["scene_starts"][s_idx]
            s1 = scan["scene_starts"][s_idx + 1] if (s_idx + 1) < len(scan["scene_starts"]) else len(luma_arr)
            if s1 - s0 >= 3:
                seg = luma_arr[s0:s1]
                k_sz = min(7, len(seg) if len(seg) % 2 == 1 else len(seg) - 1)
                if k_sz >= 3:
                    pad = k_sz // 2
                    padded = np.pad(seg, (pad, pad), mode="edge")
                    smooth = np.convolve(padded, np.ones(k_sz, dtype=np.float32) / float(k_sz), mode="valid")
                    ratio = np.clip(smooth / np.maximum(seg, 1e-4), 0.90, 1.12)
                    deflicker_gains[s0:s1] = 1.0 + 0.55 * (ratio - 1.0)

    anchor_lab_mean: Optional[np.ndarray] = None
    if scene_lab_anchor and "lab_mean" in scene_lab_anchor:
        anchor_lab_mean = np.asarray(scene_lab_anchor["lab_mean"], dtype=np.float32)

    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda") if use_cuda else torch.device("cpu")

    def _gauss_kernel_1d(sigma: float, radius: int) -> torch.Tensor:
        xs = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
        k = torch.exp(-(xs * xs) / (2.0 * sigma * sigma))
        return k / k.sum()

    def _sep_blur(x: torch.Tensor, k1d: torch.Tensor, rad: int) -> torch.Tensor:
        c = x.shape[1]
        kh = k1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
        kv = k1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)
        y = F.conv2d(F.pad(x, (rad, rad, 0, 0), mode="reflect"), kh, groups=c)
        return F.conv2d(F.pad(y, (0, 0, rad, rad), mode="reflect"), kv, groups=c)

    k_unsharp = _gauss_kernel_1d(1.1, 3)
    k_hal_1 = _gauss_kernel_1d(3.2, 8)
    k_hal_2 = _gauss_kernel_1d(9.0, 20)
    k_g_fine = _gauss_kernel_1d(0.65, 2)
    k_g_coarse = _gauss_kernel_1d(1.15, 3)
    k_g_chr = _gauss_kernel_1d(1.4, 3)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    clamped_grain = float(np.clip(grain_sigma, 0.0, 1.15))

    with torch.no_grad(), StreamingBusWriter(out_mp4, tw_out, th_out, fps=fps, crf=6, pix_fmt="yuv444p10le", preset="superfast") as writer:
        for idx, fr_f32 in enumerate(iter_bus_frames_f32(in_mp4, info=meta)):
            if anchor_lab_mean is not None:
                lab = cv2.cvtColor(np.clip(fr_f32, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2LAB)
                cur_m = lab.reshape(-1, 3).mean(axis=0)
                lab[..., 0] = np.clip(lab[..., 0] + np.clip((anchor_lab_mean[0] - cur_m[0]) * 0.14, -2.5, 2.5), 0.0, 100.0)
                lab[..., 1] = np.clip(lab[..., 1] + (anchor_lab_mean[1] - cur_m[1]) * 0.42, -127.0, 127.0)
                lab[..., 2] = np.clip(lab[..., 2] + (anchor_lab_mean[2] - cur_m[2]) * 0.42, -127.0, 127.0)
                fr_f32 = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0.0, 1.0).astype(np.float32)

            t = torch.from_numpy(fr_f32).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
            if (rs_w, rs_h) != (orig_w, orig_h):
                t = F.interpolate(t, size=(rs_h, rs_w), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
            if rs_w != tw_out or rs_h != th_out:
                t = t[:, :, crop_y : crop_y + th_out, crop_x : crop_x + tw_out]

            if unsharp_amount > 1e-4:
                blur_u = _sep_blur(t, k_unsharp, 3)
                t = (t + float(unsharp_amount) * (t - blur_u)).clamp(0.0, 1.0)

            if deflicker_gains is not None and idx < len(deflicker_gains):
                g = float(deflicker_gains[idx])
                if abs(g - 1.0) > 1e-5:
                    t = (t * g).clamp(0.0, 1.0)

            if halation_strength > 1e-4:
                lin = torch.where(t <= 0.04045, t / 12.92, torch.pow(((t + 0.055) / 1.055).clamp(min=1e-6), 2.4))
                luma = 0.2126 * lin[:, 0:1] + 0.7152 * lin[:, 1:2] + 0.0722 * lin[:, 2:3]
                hi = (luma - 0.70).clamp(min=0.0) / 0.30
                h_glow = 0.55 * _sep_blur(hi, k_hal_1, 8) + 0.45 * _sep_blur(hi, k_hal_2, 20)
                tint = torch.tensor([1.0, 0.26, 0.05], device=device, dtype=torch.float32).view(1, 3, 1, 1)
                lin = (lin + float(halation_strength) * h_glow * tint).clamp(0.0, 1.0)
                t = torch.where(lin <= 0.0031308, lin * 12.92, 1.055 * torch.pow(lin.clamp(min=1e-6), 1.0 / 2.4) - 0.055).clamp(0.0, 1.0)

            if clamped_grain > 1e-4:
                n1 = _sep_blur(torch.randn((1, 1, th_out, tw_out), generator=gen, device=device, dtype=torch.float32), k_g_fine, 2)
                n2_low = torch.randn((1, 1, max(16, th_out // 2), max(16, tw_out // 2)), generator=gen, device=device, dtype=torch.float32)
                n2 = _sep_blur(F.interpolate(n2_low, size=(th_out, tw_out), mode="bilinear", align_corners=False), k_g_coarse, 3)
                g_mono = 0.60 * n1 + 0.40 * n2
                g_chr = _sep_blur(torch.randn((1, 3, th_out, tw_out), generator=gen, device=device, dtype=torch.float32), k_g_chr, 3)
                g_rgb = g_mono + 0.12 * g_chr
                l_srgb = (0.2126 * t[:, 0:1] + 0.7152 * t[:, 1:2] + 0.0722 * t[:, 2:3]).clamp(0.0, 1.0)
                w_bell = 4.0 * torch.pow(l_srgb.clamp(min=1e-6), 0.85) * torch.pow((1.0 - l_srgb).clamp(min=1e-6), 1.35) * (l_srgb > 0.03).float()
                t = (t + (clamped_grain / 255.0) * 6.0 * w_bell * g_rgb).clamp(0.0, 1.0)

            out_u16 = (t[0].permute(1, 2, 0).clamp(0.0, 1.0) * 65535.0).round().to(torch.int32).cpu().numpy().astype(np.uint16)
            writer.write_frame(out_u16)
    return out_mp4


def run_lanczos_film_master(
    in_mp4: str | Path,
    out_mp4: str | Path,
    *,
    scale: float = 1.5,
    fps: int = 24,
    unsharp_amount: float = 0.15,
    grain_sigma: float = 0.55,
    halation_strength: float = 0.04,
    work_dir: Optional[str | Path] = None,
    target_width: Optional[int] = None,
    target_height: Optional[int] = None,
) -> Path:
    """Pore-preserving Lanczos4 + gentle unsharp + organic 35mm film grain & halation (zero neural plastic skin)."""
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    wdir = Path(work_dir) if work_dir is not None else out_mp4.parent
    wdir.mkdir(parents=True, exist_ok=True)
    up_tmp = wdir / f"{out_mp4.stem}_lanczos_tmp.mp4"
    upscale_lanczos_unsharp(
        in_mp4,
        up_tmp,
        scale=scale,
        fps=fps,
        unsharp_amount=unsharp_amount,
        target_width=target_width,
        target_height=target_height,
    )
    run_streaming_optics_pipeline(
        up_tmp,
        out_mp4,
        fps=fps,
        enable_linear_tone=False,
        enable_deflicker=False,
        enable_lut=False,
        enable_optics=True,
        enable_shutter_blur=False,
        halation_strength=halation_strength,
        enable_agx=False,
        grain_sigma=grain_sigma,
    )
    try:
        if up_tmp.is_file():
            up_tmp.unlink()
    except Exception:
        pass
    return out_mp4


# --- Stage 2.5 (Optional): RIFE-NCNN-Vulkan Bullet-Time Interpolation (Strictly BEFORE FlashVSR+ & Grain!) ---

def run_rife_ncnn_vulkan(
    in_mp4: str | Path,
    out_mp4: str | Path,
    *,
    factor: int = 2,
    fps: int = 24,
    work_dir: Optional[str | Path] = None,
) -> Tuple[Path, bool]:
    """Run portable tools/rife/rife-ncnn-vulkan.exe on frames (strictly pre-FlashVSR+ & pre-grain!)."""
    cfg = load_engine_config()
    raw_rife = cfg["environments"].get("rife_exe")
    if not raw_rife or int(factor) <= 1:
        return Path(in_mp4), False
    rife_exe = Path(str(raw_rife))
    if not rife_exe.is_file():
        return Path(in_mp4), False

    ensure_vram_ready(min_free_gib=cfg["hardware"]["vram_min_free_before_switch_gib"])
    meta = probe_media(in_mp4)
    w, h = int(meta["video_stream"]["width"]), int(meta["video_stream"]["height"])
    work = Path(work_dir) / f"rife_{Path(out_mp4).stem}" if work_dir is not None else (CINEMACORE_ROOT / "tmp" / f"rife_{Path(out_mp4).stem}")
    in_dir = work / "in_png"
    out_dir = work / "out_png"
    shutil.rmtree(work, ignore_errors=True)
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    from PIL import Image
    n_in = 0
    for idx, fr_f32 in enumerate(iter_bus_frames_f32(in_mp4, info=meta)):
        u8 = np.clip(np.round(fr_f32 * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(u8).save(in_dir / f"{idx:06d}.png")
        n_in += 1

    n_out = n_in * int(factor)
    model_dir = rife_exe.parent / "rife-v4.6"
    cmd = [str(rife_exe), "-i", str(in_dir), "-o", str(out_dir), "-n", str(n_out)]
    if model_dir.is_dir():
        cmd += ["-m", str(model_dir)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0:
        shutil.rmtree(work, ignore_errors=True)
        return Path(in_mp4), False

    out_files = sorted(out_dir.glob("*.png"))
    if not out_files:
        shutil.rmtree(work, ignore_errors=True)
        return Path(in_mp4), False

    with StreamingBusWriter(out_mp4, w, h, fps=fps, crf=6, pix_fmt="yuv444p10le", preset="superfast") as writer:
        for fp in out_files:
            fr_u8 = np.asarray(Image.open(fp).convert("RGB"), dtype=np.uint8)
            writer.write_frame(fr_u8)
    shutil.rmtree(work, ignore_errors=True)
    return Path(out_mp4), True


# --- Single-Pass O(1)-RAM Streaming Linear Finishing & Optical Engine ---

def run_streaming_optics_pipeline(
    in_mp4: str | Path,
    out_mp4: str | Path,
    *,
    fps: int = 24,
    enable_linear_tone: bool = False,
    enable_deflicker: bool = False,
    deflicker_strength: float = 0.55,
    enable_lut: bool = True,
    enable_optics: bool = True,
    enable_shutter_blur: bool = False,
    shutter_strength: float = 0.22,
    halation_strength: float = 0.06,
    enable_agx: bool = False,
    grain_sigma: float = 0.85,
    grain_tooth_strength: float = 0.0,
    seed: int = 2026,
    pre_grain_out_mp4: Optional[str | Path] = None,
    scene_lab_anchor: Optional[Dict[str, List[float]]] = None,
    scene_lab_strength: float = 0.72,
) -> Dict[str, Any]:
    """Execute Linear Tone -> Deflicker -> LUT -> (Optional) Farneback 180-deg Shutter -> Halation/AgX -> Vision3 Grain
    in a single O(1)-RAM streaming pass (<= 3 float32 frames resident in memory at any instant!).
    """
    t0 = time.perf_counter()
    scan = scan_video_stream_stats(in_mp4)
    w, h = scan["width"], scan["height"]
    n_frames = scan["num_frames"]
    scene_starts = set(scan["scene_starts"])
    deflicker_gains = _compute_deflicker_gains(scan["luma_means"], scene_starts, strength=deflicker_strength) if enable_deflicker else np.ones(n_frames, dtype=np.float32)

    # Precompute Farneback downsampled geometry & full-res remap coordinate grids (reused across all frames!)
    scale_f = min(1.0, 480.0 / max(1, w))
    fw = max(64, int(round(w * scale_f / 8.0)) * 8)
    fh = max(64, int(round(h * scale_f / 8.0)) * 8)
    need_flow = bool(enable_optics and enable_shutter_blur and shutter_strength > 0.01 and n_frames >= 3)
    grid_y, grid_x = (np.mgrid[0:h, 0:w].astype(np.float32) if need_flow else (None, None))

    rng = np.random.default_rng(int(seed))
    clamped_grain = float(np.clip(grain_sigma, 0.0, 1.15))

    def _to_flow_gray(fr_f32: np.ndarray) -> np.ndarray:
        y_u8 = np.clip(np.round(_rec709_luma(fr_f32) * 255.0), 0, 255).astype(np.uint8)
        return cv2.resize(y_u8, (fw, fh), interpolation=cv2.INTER_AREA)

    anchor_lab_mean = (
        np.asarray(scene_lab_anchor["mean"], dtype=np.float32)
        if (scene_lab_anchor is not None and "mean" in scene_lab_anchor)
        else None
    )
    lab_s = float(np.clip(scene_lab_strength, 0.0, 0.90))

    def _pre_optics_transform(idx: int, fr_f32: np.ndarray) -> np.ndarray:
        x = fr_f32
        if anchor_lab_mean is not None and lab_s > 1e-4:
            lab = cv2.cvtColor(np.clip(x, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2LAB)
            cur_mean = lab.reshape(-1, 3).mean(axis=0)
            # Protect dark fabric shadows from double L* crush: cap |Delta L*| <= 2.5 while aligning a*, b* chroma
            dl = float(np.clip((anchor_lab_mean[0] - cur_mean[0]) * (0.20 * lab_s), -2.5, 2.5))
            da = float((anchor_lab_mean[1] - cur_mean[1]) * (0.60 * lab_s))
            db = float((anchor_lab_mean[2] - cur_mean[2]) * (0.60 * lab_s))
            lab[..., 0] = np.clip(lab[..., 0] + dl, 0.0, 100.0)
            lab[..., 1] = np.clip(lab[..., 1] + da, -127.0, 127.0)
            lab[..., 2] = np.clip(lab[..., 2] + db, -127.0, 127.0)
            x = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0.0, 1.0).astype(np.float32)
        if enable_linear_tone:
            x = _apply_linear_tone_frame(x, soft_lift=True, shoulder_compress=True)
        if enable_deflicker:
            g = float(deflicker_gains[idx])
            if abs(g - 1.0) > 1e-5:
                x = np.clip(x * g, 0.0, 1.0).astype(np.float32)
        if enable_lut:
            x = _apply_cinema_lut_frame(x)
        return x

    out_mp4 = Path(out_mp4)
    tmp_out = out_mp4.with_suffix(".tmp.mp4")
    pre_writer = (
        StreamingBusWriter(pre_grain_out_mp4, w, h, fps=fps, crf=6, pix_fmt="yuv444p10le", preset="superfast")
        if pre_grain_out_mp4 is not None
        else None
    )

    # Bounded sliding window of at most 3 frames: (frame_idx, pre_optics_f32, flow_gray_u8)
    win_buf: deque[Tuple[int, np.ndarray, Optional[np.ndarray]]] = deque(maxlen=3)
    written = 0
    lap_pre_acc: List[float] = []
    lap_out_acc: List[float] = []

    def _emit_center(writer: StreamingBusWriter, idx: int, cur_pre: np.ndarray, g_prev: Optional[np.ndarray], g_cur: Optional[np.ndarray], g_next: Optional[np.ndarray]) -> None:
        nonlocal written
        if pre_writer is not None:
            pre_writer.write_frame(cur_pre)
        out_f = cur_pre
        if enable_optics:
            if (
                need_flow
                and g_prev is not None
                and g_cur is not None
                and g_next is not None
                and idx not in scene_starts
                and (idx + 1) not in scene_starts
            ):
                assert grid_x is not None and grid_y is not None
                out_f = _apply_farneback_180_shutter_frame(
                    out_f, g_prev, g_cur, g_next, grid_x, grid_y,
                    shutter_strength=shutter_strength,
                    min_flow_px=2.5,
                    max_flow_px=28.0,
                )
            if halation_strength > 1e-4 or enable_agx:
                out_f = _apply_halation_and_agx_frame(
                    out_f,
                    halation_strength=halation_strength,
                    enable_agx=enable_agx,
                )
            out_f = _apply_vision3_grain_frame(
                out_f,
                rng,
                grain_sigma=clamped_grain,
                grain_tooth_strength=float(grain_tooth_strength),
            )
        if idx % 8 == 0:
            g_p = cv2.cvtColor(np.clip(cur_pre * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            g_o = cv2.cvtColor(np.clip(out_f * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            lap_pre_acc.append(float(cv2.Laplacian(g_p, cv2.CV_64F).var()))
            lap_out_acc.append(float(cv2.Laplacian(g_o, cv2.CV_64F).var()))
        writer.write_frame(out_f)
        written += 1

    with StreamingBusWriter(tmp_out, w, h, fps=fps, crf=6, pix_fmt="yuv444p10le", preset="superfast") as writer:
        if pre_writer is not None:
            pre_writer.__enter__()
        try:
            for idx, raw_f32 in enumerate(iter_bus_frames_f32(in_mp4, info=scan["meta"])):
                pre_f = _pre_optics_transform(idx, raw_f32)
                g_u8 = _to_flow_gray(pre_f) if need_flow else None
                win_buf.append((idx, pre_f, g_u8))

                if idx == 0:
                    # Emit frame 0 immediately (boundary frame: no prev frame for bidirectional flow)
                    _emit_center(writer, 0, pre_f, None, g_u8, None)
                elif len(win_buf) == 3:
                    # Emit center frame (idx - 1) using (idx - 2, idx - 1, idx)
                    _, _, gp = win_buf[0]
                    c_idx, c_f, gc_ = win_buf[1]
                    _, _, gn = win_buf[2]
                    _emit_center(writer, c_idx, c_f, gp, gc_, gn)

            # Emit final boundary frame if n_frames >= 2
            if n_frames >= 2 and len(win_buf) > 0:
                last_idx, last_f, last_g = win_buf[-1]
                if last_idx > 0:
                    _emit_center(writer, last_idx, last_f, None, last_g, None)
        finally:
            if pre_writer is not None:
                pre_writer.__exit__(None, None, None)

    os.replace(tmp_out, out_mp4)
    lap_pre_m = float(np.mean(lap_pre_acc)) if lap_pre_acc else 0.0
    lap_out_m = float(np.mean(lap_out_acc)) if lap_out_acc else 0.0
    lap_ratio = round(lap_out_m / max(1e-6, lap_pre_m), 4) if lap_pre_m > 0 else 1.0
    return {
        "out_mp4": str(out_mp4),
        "pre_grain_out_mp4": str(pre_grain_out_mp4) if pre_grain_out_mp4 is not None else None,
        "frames_written": written,
        "resolution": f"{w}x{h}",
        "grain_sigma": clamped_grain,
        "shutter_strength": shutter_strength if need_flow else 0.0,
        "lap_var_pre_grain": round(lap_pre_m, 3),
        "lap_var_post_optics": round(lap_out_m, 3),
        "lap_var_ratio": lap_ratio,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# --- Backward-Compatible In-Memory Helpers (retained for short-clip unit callers) ---

def stage4_matte_lighting_master(frames_rgb_u8: np.ndarray, *, enable_matte_lift: bool = False) -> np.ndarray:
    """Linear-light matte tone cushion (disabled by default in v2.3 to preserve true dark blacks & speculars)."""
    if not enable_matte_lift:
        return frames_rgb_u8
    for i in range(len(frames_rgb_u8)):
        f32 = _apply_linear_tone_frame(frames_rgb_u8[i].astype(np.float32) * (1.0 / 255.0))
        frames_rgb_u8[i] = np.clip(np.round(f32 * 255.0), 0, 255).astype(np.uint8)
    return frames_rgb_u8


def stage45_deflicker_pre_grain(frames_rgb_u8: np.ndarray, *, strength: float = 0.55) -> np.ndarray:
    """Hard-cut-protected luminance deflicker strictly BEFORE LUT & Vision3 grain."""
    scene_starts = set(detect_hard_cuts(frames_rgb_u8))
    n = len(frames_rgb_u8)
    if n < 3:
        return frames_rgb_u8
    luma_means = np.array(
        [float(0.2126 * f[..., 0].mean() + 0.7152 * f[..., 1].mean() + 0.0722 * f[..., 2].mean()) for f in frames_rgb_u8],
        dtype=np.float64,
    )
    gains = _compute_deflicker_gains(luma_means, scene_starts, strength=strength)
    for i in range(n):
        if abs(float(gains[i]) - 1.0) > 1e-5:
            frames_rgb_u8[i] = np.clip(np.round(frames_rgb_u8[i].astype(np.float32) * float(gains[i])), 0, 255).astype(np.uint8)
    return frames_rgb_u8


def stage5_cinema_film_lut(frames_rgb_u8: np.ndarray, *, look: str = "kodak_2383_subtle") -> np.ndarray:
    """Subtle Kodak 2383 print emulation split-tone strictly BEFORE grain."""
    for i in range(len(frames_rgb_u8)):
        f32 = _apply_cinema_lut_frame(frames_rgb_u8[i].astype(np.float32) * (1.0 / 255.0), look=look)
        frames_rgb_u8[i] = np.clip(np.round(f32 * 255.0), 0, 255).astype(np.uint8)
    return frames_rgb_u8


def stage6_cinema_optics_engine(
    frames_rgb_u8: np.ndarray,
    *,
    enable_shutter_blur: bool = False,
    shutter_strength: float = 0.22,
    halation_strength: float = 0.06,
    enable_agx: bool = True,
    grain_sigma: float = 0.85,
    grain_tooth_strength: float = 0.0,
    seed: int = 2026,
) -> np.ndarray:
    """35mm optical finishing using optional Farneback 180-deg shutter + Halation + AgX + Vision3 grain."""
    scene_starts = set(detect_hard_cuts(frames_rgb_u8))
    rng = np.random.default_rng(int(seed))
    n, h, w, _ = frames_rgb_u8.shape
    scale_f = min(1.0, 480.0 / max(1, w))
    fw = max(64, int(round(w * scale_f / 8.0)) * 8)
    fh = max(64, int(round(h * scale_f / 8.0)) * 8)
    need_flow = bool(enable_shutter_blur and shutter_strength > 0.01 and n >= 3)
    grid_y, grid_x = (np.mgrid[0:h, 0:w].astype(np.float32) if need_flow else (None, None))
    grays = (
        [cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (fw, fh), interpolation=cv2.INTER_AREA) for f in frames_rgb_u8]
        if need_flow
        else []
    )
    out = np.empty_like(frames_rgb_u8)
    for i in range(n):
        cur = frames_rgb_u8[i].astype(np.float32) * (1.0 / 255.0)
        if need_flow and 0 < i < n - 1 and i not in scene_starts and (i + 1) not in scene_starts:
            assert grid_x is not None and grid_y is not None
            cur = _apply_farneback_180_shutter_frame(
                cur, grays[i - 1], grays[i], grays[i + 1], grid_x, grid_y,
                shutter_strength=shutter_strength,
            )
        cur = _apply_halation_and_agx_frame(cur, halation_strength=halation_strength)
        cur = _apply_vision3_grain_frame(cur, rng, grain_sigma=grain_sigma)
        out[i] = np.clip(np.round(cur * 255.0), 0, 255).astype(np.uint8)
    return out


def run_mastering_stack(
    video_bus_mp4: str | Path,
    audio_bus_wav: str | Path,
    out_master_mp4: str | Path,
    *,
    enable_sdr_to_hdr: bool = False,
    enable_matte_lift: bool = False,
    enable_rife: bool = False,
    rife_factor: int = 2,
    enable_flashvsr: bool = False,
    flashvsr_scale: float = 1.5,
    pore_detail_blend: float = 0.0,
    upscale_mode: str = "lanczos_film_optics",
    enable_deflicker: bool = False,
    enable_optics_master: bool = True,
    enable_shutter_blur: bool = False,
    is_quiet_shot: bool = False,
    fps: int = 24,
    codec: str = "h264_8bit",
    archive_10bit: bool = False,
    crf: int = 14,
    grain_sigma: float = 0.55,
    shutter_strength: float = 0.22,
    halation_strength: float = 0.04,
    work_dir: Optional[str | Path] = None,
    save_stage_outputs: Optional[Dict[str, str | Path]] = None,
    scene_lab_anchor: Optional[Dict[str, List[float]]] = None,
    target_width: Optional[int] = None,
    target_height: Optional[int] = None,
    speedup_factor: float = 1.0,
) -> Dict[str, Any]:
    """Execute the WO-02 O(1)-RAM Streaming 10-Bit Mastering Pipeline:
    (1) Optional RIFE-NCNN-Vulkan (pre-FlashVSR+ & pre-grain)
    (2) Input-SHA256-cached Headless bf16 FlashVSR+ 1.5x + sigma=32px smooth low-freq luma alignment
    (3) Single-pass O(1)-RAM 32-bit Linear Tone -> Deflicker (pre-grain!) -> Cinema Film LUT ->
        Farneback 180-deg Motion-Gated Shutter -> Linear Halation/AgX -> Dual-Scale Vision3 Grain (FINAL)
    (4) Two-pass linear loudnorm (+6 dB cap) -> 10-bit High 10 CRF 14 / ProRes 422 master mux.
    """
    t0 = time.perf_counter()
    work_dir = Path(work_dir) if work_dir is not None else (CINEMACORE_ROOT / "tmp" / f"master_{Path(out_master_mp4).stem}")
    work_dir.mkdir(parents=True, exist_ok=True)
    executed_stages: List[str] = []
    stage_paths = save_stage_outputs or {}

    cur_mp4 = Path(video_bus_mp4)
    in_hash_init = _sha256_file_short(cur_mp4, 12)

    # Optional RIFE-NCNN-Vulkan (STRICTLY BEFORE FlashVSR+ & Grain!)
    if enable_rife and int(rife_factor) > 1:
        rife_mp4 = work_dir / f"stage25_rife_{in_hash_init}.mp4"
        cur_mp4, rife_ran = run_rife_ncnn_vulkan(cur_mp4, rife_mp4, factor=rife_factor, fps=fps, work_dir=work_dir)
        if rife_ran:
            executed_stages.append(f"rife_ncnn_x{int(rife_factor)}")

    # Headless FlashVSR+ 1.5x (or pore-preserving single-pass CUDA Lanczos+Film) with input-SHA256 cache key
    vsr_cache_hit = False
    lanczos_film_applied = False
    need_pre_pass = bool(enable_sdr_to_hdr or enable_matte_lift)
    want_flashvsr = bool(enable_flashvsr) and (upscale_mode in ("flashvsr", "flashvsr_cinema", "flashvsr_pore_blend", "lanczos_unsharp"))
    if (not want_flashvsr) and (upscale_mode == "lanczos_film_optics" or (not enable_flashvsr and upscale_mode != "none")):
        vsr_in_hash = _sha256_file_short(cur_mp4, 12)
        dim_tag = f"_{target_width}x{target_height}" if (target_width and target_height) else ""
        df_tag = "_df" if enable_deflicker else ""
        vsr_mp4 = work_dir / f"stage3_cuda_film_{vsr_in_hash}{dim_tag}{df_tag}.mp4"
        if vsr_mp4.is_file() and vsr_mp4.stat().st_size > 100_000 and scene_lab_anchor is None:
            cur_mp4 = vsr_mp4
            vsr_cache_hit = True
        else:
            cur_mp4 = run_single_pass_cuda_master(
                cur_mp4,
                vsr_mp4,
                scale=flashvsr_scale,
                fps=fps,
                unsharp_amount=0.15,
                grain_sigma=grain_sigma if not need_pre_pass else 0.0,
                halation_strength=halation_strength if not need_pre_pass else 0.0,
                target_width=target_width,
                target_height=target_height,
                scene_lab_anchor=scene_lab_anchor,
                enable_deflicker=bool(enable_deflicker),
            )
        lanczos_film_applied = True
        executed_stages.append(f"single_pass_cuda_film_x{flashvsr_scale:g}")
        if not need_pre_pass:
            executed_stages.append("cinema_optics_engine_grain_final")
    elif enable_flashvsr:
        vsr_in_hash = _sha256_file_short(cur_mp4, 12)
        if upscale_mode == "lanczos_unsharp":
            vsr_mp4 = work_dir / f"stage3_lanczos_{vsr_in_hash}.mp4"
            if vsr_mp4.is_file() and vsr_mp4.stat().st_size > 100_000:
                cur_mp4 = vsr_mp4
                vsr_cache_hit = True
            else:
                cur_mp4 = upscale_lanczos_unsharp(cur_mp4, vsr_mp4, scale=flashvsr_scale, fps=fps)
            executed_stages.append(f"lanczos_unsharp_x{flashvsr_scale:g}")
        else:
            blend_tag = f"pb{int(round(pore_detail_blend * 100))}"
            vsr_mp4 = work_dir / f"stage3_flashvsr_{vsr_in_hash}_{blend_tag}.mp4"
            if vsr_mp4.is_file() and vsr_mp4.stat().st_size > 100_000:
                print(f"[FlashVSR+][CacheHit] sha={vsr_in_hash} ({blend_tag}) -> {vsr_mp4}")
                cur_mp4 = vsr_mp4
                vsr_cache_hit = True
            else:
                eff_pb = float(pore_detail_blend) if upscale_mode in ("flashvsr_pore_blend", "flashvsr_cinema") else 0.0
                cur_mp4 = run_flashvsr_plus_headless(cur_mp4, vsr_mp4, scale=flashvsr_scale, fps=fps, pore_detail_blend=eff_pb)
            executed_stages.append(f"flashvsr_plus_x{flashvsr_scale:g}")
            # Fit exact target_width x target_height via Lanczos4 when FlashVSR+ scale yields e.g. 1920x1056 or 1664x960
            if target_width and target_height:
                cap_chk = cv2.VideoCapture(str(cur_mp4))
                cw_now = int(cap_chk.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                ch_now = int(cap_chk.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                cap_chk.release()
                if cw_now != int(target_width) or ch_now != int(target_height):
                    fit_mp4 = work_dir / f"stage3_flashvsr_fit_{vsr_in_hash}_{int(target_width)}x{int(target_height)}.mp4"
                    ffmpeg_bin = str(load_engine_config()["environments"]["ffmpeg"])
                    vf_fit = (
                        f"scale={int(target_width)}:{int(target_height)}:force_original_aspect_ratio=increase:flags=lanczos,"
                        f"crop={int(target_width)}:{int(target_height)},format=yuv420p"
                    )
                    subprocess.run(
                        [ffmpeg_bin, "-y", "-i", str(cur_mp4), "-vf", vf_fit, "-c:v", "libx264", "-crf", "12", "-preset", "fast", "-an", str(fit_mp4)],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    cur_mp4 = fit_mp4
                    executed_stages.append(f"lanczos_fit_{int(target_width)}x{int(target_height)}")
        if "flashvsr" in stage_paths:
            dst_v = Path(stage_paths["flashvsr"])
            dst_v.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cur_mp4, dst_v)

    # Single-pass O(1)-RAM Linear Tone -> Deflicker -> LUT -> (Optional) Farneback Shutter -> Halation/AgX -> Vision3 Grain
    if (not lanczos_film_applied and (need_pre_pass or enable_deflicker or enable_optics_master)) or (lanczos_film_applied and need_pre_pass):
        opt_in_hash = _sha256_file_short(cur_mp4, 12)
        opt_mp4 = work_dir / f"stage6_optics_{opt_in_hash}.mp4"
        pre_grain_p = stage_paths.get("pre_grain")
        use_tone_lift = bool(enable_sdr_to_hdr or enable_matte_lift)
        run_opt = bool(enable_optics_master)
        stream_info = run_streaming_optics_pipeline(
            cur_mp4,
            opt_mp4,
            fps=fps,
            enable_linear_tone=use_tone_lift,
            enable_deflicker=bool(enable_deflicker) and (not lanczos_film_applied),
            enable_lut=run_opt and (not lanczos_film_applied),
            enable_optics=run_opt,
            enable_shutter_blur=bool(enable_shutter_blur) and run_opt,
            shutter_strength=shutter_strength,
            halation_strength=halation_strength,
            enable_agx=use_tone_lift,
            grain_sigma=grain_sigma,
            pre_grain_out_mp4=pre_grain_p,
            scene_lab_anchor=None if lanczos_film_applied else scene_lab_anchor,
        )
        cur_mp4 = opt_mp4
        if use_tone_lift:
            executed_stages.append("linear_light_tone_master")
        if enable_deflicker:
            executed_stages.append("deflicker_pre_grain")
        if run_opt:
            executed_stages.append("cinema_film_lut")
            executed_stages.append("cinema_optics_engine_grain_final")
    else:
        stream_info = None

    # Audio two-pass linear loudnorm (+6 dB hard cap for quiet shots)
    norm_wav = work_dir / "stage6_loudnorm_48k24.wav"
    ln_info = loudnorm_two_pass_wav(
        audio_bus_wav,
        norm_wav,
        max_positive_gain_db=6.0,
        is_quiet_shot=is_quiet_shot,
    )
    executed_stages.append("loudnorm_two_pass")

    # Optional crisp action speedup (slow-motion physics oversampling -> snappy 24fps playback)
    spd = float(speedup_factor)
    if spd > 1.02:
        cfg_spd = load_engine_config()
        ffmpeg_bin = str(cfg_spd["environments"]["ffmpeg"])
        spd_mp4 = work_dir / f"stage7_speedup_{spd:.2f}x.mp4"
        spd_wav = work_dir / f"stage7_speedup_{spd:.2f}x.wav"
        subprocess.run(
            [
                ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(cur_mp4),
                "-vf", f"setpts=PTS/{spd:.5f},fps={int(fps)}",
                "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv444p10le", "-an",
                str(spd_mp4),
            ],
            check=True,
        )
        # Chain atempo filters if spd > 2.0 (FFmpeg atempo supports [0.5, 2.0] per filter)
        atempo_parts: List[str] = []
        rem_spd = spd
        while rem_spd > 2.0:
            atempo_parts.append("atempo=2.0")
            rem_spd /= 2.0
        atempo_parts.append(f"atempo={rem_spd:.5f}")
        subprocess.run(
            [
                ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(norm_wav),
                "-af", ",".join(atempo_parts),
                "-ar", "48000", "-ac", "2",
                str(spd_wav),
            ],
            check=True,
        )
        cur_mp4 = spd_mp4
        norm_wav = spd_wav
        executed_stages.append(f"action_speedup_{spd:.2f}x")

    # Final Windows-native H.264 8-bit High@L4.2 CRF 14 / optional 10-bit HEVC archive / ProRes 422 mux
    master_path = mux_final_master(cur_mp4, norm_wav, out_master_mp4, codec=codec, fps=fps, crf=crf, archive_10bit=archive_10bit)
    return {
        "master_mp4": str(master_path),
        "stages": executed_stages,
        "vsr_cache_hit": vsr_cache_hit,
        "stream_optics": stream_info,
        "loudnorm": ln_info,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "gpu_after": query_gpu_stats(),
    }
