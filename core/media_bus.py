# -*- coding: utf-8 -*-
"""CinemaCore A/V-Separated Intermediate Media Bus & Mastering Encoder (core/media_bus.py).

Enforces:
- Plugin intermediate video: 10-bit 4:4:4 CFR 24fps libx264 -crf 6 (yuv444p10le) with explicit BT.709 tags
  via O(1)-RAM streaming rgb48le FFmpeg pipes (iter_bus_frames_f32 + StreamingBusWriter)
- Backward-compatible read_intermediate_bus_video() retained for legacy/short-clip callers
- Plugin intermediate audio: 48 kHz / 24-bit PCM Stereo .wav (auto-resampled via soxr/torchaudio)
- Final master output: 10-bit High 10 CRF 14 (yuv420p10le) or ProRes 422 (prores_ks -profile:v 2)
- Two-pass linear loudnorm with hard +6 dB max positive gain clamp for quiet shots
- ffprobe integrity validation before marking any shot DONE
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import numpy as np
import soundfile as sf

from core.env import load_engine_config


def _ffmpeg_paths() -> Tuple[str, str]:
    cfg = load_engine_config()
    return cfg["environments"]["ffmpeg"], cfg["environments"]["ffprobe"]


def resample_audio_to_bus_wav(
    audio: np.ndarray,
    src_sr: int,
    out_wav: str | Path,
    target_sr: int = 48000,
) -> Path:
    """Normalize any audio array to 48 kHz / 24-bit PCM Stereo WAV using soxr (or torchaudio)."""
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    elif arr.ndim == 2:
        # Handle (channels, samples) vs (samples, channels)
        if arr.shape[0] <= 8 and arr.shape[1] > 8:
            arr = arr.T
        if arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        elif arr.shape[1] > 2:
            arr = arr[:, :2]
    elif arr.ndim == 3:
        arr = arr[0]
        if arr.shape[0] <= 8 and arr.shape[1] > 8:
            arr = arr.T
        if arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        elif arr.shape[1] > 2:
            arr = arr[:, :2]

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if int(src_sr) != int(target_sr) and arr.shape[0] > 0:
        try:
            import soxr
            arr = soxr.resample(arr, int(src_sr), int(target_sr), quality="HQ")
        except ImportError:
            import torch
            import torchaudio
            t = torch.from_numpy(arr.T.copy())
            t = torchaudio.functional.resample(t, int(src_sr), int(target_sr))
            arr = t.T.numpy()

    arr = np.clip(arr, -1.0, 1.0)
    sf.write(str(out_wav), arr, int(target_sr), subtype="PCM_24")
    return out_wav


class StreamingBusWriter:
    """O(1)-RAM streaming FFmpeg video writer accepting float32 [0,1] or uint8 frames via rgb48le pipe.

    Default output: 10-bit 4:4:4 near-lossless BT.709 H.264 (`yuv444p10le -preset fast -crf 6`).
    """

    def __init__(
        self,
        out_mp4: str | Path,
        width: int,
        height: int,
        *,
        fps: int = 24,
        crf: int = 6,
        pix_fmt: str = "yuv444p10le",
        preset: str = "superfast",
    ) -> None:
        self.out_mp4 = Path(out_mp4)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.crf = int(crf)
        self.pix_fmt = str(pix_fmt)
        self.preset = str(preset)
        self._proc: Optional[subprocess.Popen] = None
        self.frames_written = 0

    def __enter__(self) -> "StreamingBusWriter":
        ffmpeg, _ = _ffmpeg_paths()
        self.out_mp4.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb48le", "-s", f"{self.width}x{self.height}", "-r", str(self.fps),
            "-i", "-",
            "-an",
            "-c:v", "libx264", "-preset", self.preset, "-threads", "4", "-crf", str(self.crf),
            "-fps_mode", "cfr", "-r", str(self.fps),
            "-pix_fmt", self.pix_fmt,
            "-vf", "scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=pc:out_range=tv,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
            "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-color_range", "tv",
            "-x264-params", "rc-lookahead=10:colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off",
            "-movflags", "+faststart",
            str(self.out_mp4),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        return self

    def write_frame(self, frame_rgb: np.ndarray) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("StreamingBusWriter is not open.")
        if frame_rgb.ndim != 3 or frame_rgb.shape != (self.height, self.width, 3):
            raise ValueError(
                f"Expected frame shape ({self.height}, {self.width}, 3), got {frame_rgb.shape}"
            )
        if frame_rgb.dtype == np.uint8:
            u16 = np.ascontiguousarray(frame_rgb.astype(np.uint16) * 257, dtype="<u2")
        elif frame_rgb.dtype == np.uint16:
            u16 = np.ascontiguousarray(frame_rgb, dtype="<u2")
        else:
            u16 = np.ascontiguousarray(
                np.clip(np.round(frame_rgb.astype(np.float32) * 65535.0), 0.0, 65535.0),
                dtype="<u2",
            )
        self._proc.stdin.write(u16.tobytes())
        self.frames_written += 1

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._proc is None:
            return
        err_bytes = b""
        try:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.flush()
                    self._proc.stdin.close()
                except Exception:
                    pass
            if self._proc.stderr is not None:
                err_bytes = self._proc.stderr.read() or b""
                self._proc.stderr.close()
            rc = self._proc.wait()
        finally:
            self._proc = None
        if exc_type is None and rc != 0:
            raise RuntimeError(
                f"StreamingBusWriter FFmpeg failed (rc={rc}) for {self.out_mp4}: "
                f"{err_bytes.decode('utf-8', 'replace')}"
            )


def iter_bus_frames_f32(
    mp4_path: str | Path,
    *,
    info: Optional[Dict[str, Any]] = None,
) -> Iterator[np.ndarray]:
    """O(1)-RAM streaming FFmpeg video reader yielding float32 [H,W,3] frames in [0.0, 1.0] via rgb48le pipe."""
    ffmpeg, _ = _ffmpeg_paths()
    meta = info if info is not None else probe_media(mp4_path)
    vs = meta["video_stream"]
    w, h = int(vs["width"]), int(vs["height"])
    frame_bytes = w * h * 6  # 3 channels * 2 bytes (uint16 rgb48le)
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-i", str(mp4_path),
        "-vf", "scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=pc",
        "-f", "rawvideo", "-pix_fmt", "rgb48le", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    completed_eof = False
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                completed_eof = True
                break
            u16 = np.frombuffer(buf, dtype="<u2").reshape(h, w, 3)
            yield (u16.astype(np.float32) * (1.0 / 65535.0))
    finally:
        if not completed_eof and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        try:
            proc.stdout.close()
        except Exception:
            pass
        err_b = b""
        if proc.stderr is not None:
            try:
                if completed_eof:
                    err_b = proc.stderr.read() or b""
                proc.stderr.close()
            except Exception:
                pass
        if proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
        rc = proc.wait()
        if completed_eof and rc != 0 and err_b:
            raise RuntimeError(f"iter_bus_frames_f32 FFmpeg error (rc={rc}): {err_b.decode('utf-8', 'replace')}")


def write_intermediate_bus_video(
    frames_rgb_u8: np.ndarray,
    out_mp4: str | Path,
    fps: int = 24,
    crf: int = 6,
    pix_fmt: str = "yuv444p10le",
) -> Path:
    """Write RGB frames [T, H, W, 3] to 10-bit 4:4:4 CFR 24fps BT.709 libx264 intermediate via streaming pipe."""
    arr = np.asarray(frames_rgb_u8)
    assert arr.ndim == 4 and arr.shape[-1] == 3, f"Expected [T,H,W,3], got {arr.shape}"
    _, h, w, _ = arr.shape
    with StreamingBusWriter(out_mp4, w, h, fps=fps, crf=crf, pix_fmt=pix_fmt, preset="superfast") as writer:
        for i in range(arr.shape[0]):
            writer.write_frame(arr[i])
    return Path(out_mp4)


def read_intermediate_bus_video(mp4_path: str | Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Backward-compatible reader returning RGB uint8 [T,H,W,3] honoring BT.709 matrix (supports 8-bit & 10-bit 4:4:4)."""
    ffmpeg, _ = _ffmpeg_paths()
    info = probe_media(mp4_path)
    vs = info["video_stream"]
    w, h = int(vs["width"]), int(vs["height"])
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-i", str(mp4_path),
        "-vf", "scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=pc,format=rgb24",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    frame_bytes = w * h * 3
    n_frames = len(raw) // frame_bytes
    arr = np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, h, w, 3).copy()
    return arr, info


class StreamingRawDataWriter:
    """O(1)-RAM full-range (pc) 10-bit 4:4:4 writer for mathematical data passes (normal, depth, id_mask, fluid).

    Strictly isolated from WO-02's TV-range cinema video bus (`StreamingBusWriter`): preserves exact
    full-range [0.0, 1.0] RGB channel values via `yuv444p10le -crf 4 -color_range pc` BT.709.
    """

    def __init__(
        self,
        out_mp4: str | Path,
        width: int,
        height: int,
        *,
        fps: int = 24,
        crf: int = 4,
        preset: str = "superfast",
    ) -> None:
        self.out_mp4 = Path(out_mp4)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.crf = int(crf)
        self.preset = str(preset)
        self._proc: Optional[subprocess.Popen] = None
        self.frames_written = 0

    def __enter__(self) -> "StreamingRawDataWriter":
        ffmpeg, _ = _ffmpeg_paths()
        self.out_mp4.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb48le", "-s", f"{self.width}x{self.height}", "-r", str(self.fps),
            "-i", "-",
            "-an",
            "-c:v", "libx264", "-preset", self.preset, "-threads", "4", "-crf", str(self.crf),
            "-fps_mode", "cfr", "-r", str(self.fps),
            "-pix_fmt", "yuv444p10le",
            "-vf", "scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=full:out_range=full,format=yuv444p10le,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=pc",
            "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-color_range", "pc",
            "-x264-params", "rc-lookahead=10:colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=on",
            "-movflags", "+faststart",
            str(self.out_mp4),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        return self

    def write_frame(self, frame_rgb: np.ndarray) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("StreamingRawDataWriter is not open.")
        if frame_rgb.ndim != 3 or frame_rgb.shape != (self.height, self.width, 3):
            raise ValueError(
                f"Expected frame shape ({self.height}, {self.width}, 3), got {frame_rgb.shape}"
            )
        if frame_rgb.dtype == np.uint16:
            u16 = np.ascontiguousarray(frame_rgb, dtype="<u2")
        elif frame_rgb.dtype == np.uint8:
            u16 = np.ascontiguousarray(frame_rgb.astype(np.uint16) * 257, dtype="<u2")
        else:
            u16 = np.ascontiguousarray(
                np.clip(np.round(frame_rgb.astype(np.float32) * 65535.0), 0.0, 65535.0),
                dtype="<u2",
            )
        self._proc.stdin.write(u16.tobytes())
        self.frames_written += 1

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._proc is None:
            return
        err_bytes = b""
        try:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.flush()
                    self._proc.stdin.close()
                except Exception:
                    pass
            if self._proc.stderr is not None:
                err_bytes = self._proc.stderr.read() or b""
                self._proc.stderr.close()
            rc = self._proc.wait()
        finally:
            self._proc = None
        if exc_type is None and rc != 0:
            raise RuntimeError(
                f"StreamingRawDataWriter FFmpeg failed (rc={rc}) for {self.out_mp4}: "
                f"{err_bytes.decode('utf-8', 'replace')}"
            )


def iter_raw_data_pass_f32(
    mp4_path: str | Path,
    *,
    info: Optional[Dict[str, Any]] = None,
) -> Iterator[np.ndarray]:
    """O(1)-RAM streaming full-range (pc) reader yielding float32 [H,W,3] in [0.0, 1.0] for raw data passes."""
    ffmpeg, _ = _ffmpeg_paths()
    meta = info if info is not None else probe_media(mp4_path)
    vs = meta["video_stream"]
    w, h = int(vs["width"]), int(vs["height"])
    frame_bytes = w * h * 6
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-i", str(mp4_path),
        "-vf", "scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=full:out_range=full,format=rgb48le",
        "-f", "rawvideo", "-pix_fmt", "rgb48le", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    completed_eof = False
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                completed_eof = True
                break
            u16 = np.frombuffer(buf, dtype="<u2").reshape(h, w, 3)
            yield (u16.astype(np.float32) * (1.0 / 65535.0))
    finally:
        if not completed_eof and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        try:
            proc.stdout.close()
        except Exception:
            pass
        err_b = b""
        if proc.stderr is not None:
            try:
                if completed_eof:
                    err_b = proc.stderr.read() or b""
                proc.stderr.close()
            except Exception:
                pass
        if proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
        rc = proc.wait()
        if completed_eof and rc != 0 and err_b:
            raise RuntimeError(f"iter_raw_data_pass_f32 FFmpeg error (rc={rc}): {err_b.decode('utf-8', 'replace')}")


def read_raw_data_pass_f32(
    path: str | Path,
    *,
    max_frames: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Decode a full-range (pc) raw data pass (.mp4 or 8/16-bit .png) into float32 [T,H,W,3] in [0.0, 1.0].

    Preserves exact mathematical values for `normal_pass`, `depth_pass`, `id_mask`, `fluid_proxy_sparse`
    without touching WO-02's TV-range cinema video bus.
    """
    p = Path(path)
    if p.suffix.lower() in (".png", ".tif", ".tiff"):
        import cv2
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Failed to read raw data image: {p}")
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        elif img.shape[2] == 4:
            img = img[:, :, :3]
        img_rgb = img[:, :, ::-1]
        if img_rgb.dtype == np.uint16:
            f32 = img_rgb.astype(np.float32) * (1.0 / 65535.0)
        elif img_rgb.dtype == np.uint8:
            f32 = img_rgb.astype(np.float32) * (1.0 / 255.0)
        else:
            f32 = np.clip(img_rgb.astype(np.float32), 0.0, 1.0)
        h, w = f32.shape[:2]
        return f32[None, ...], {"path": str(p), "width": w, "height": h, "num_frames": 1, "dtype": str(img_rgb.dtype)}

    info = probe_media(p)
    frames = []
    for idx, fr in enumerate(iter_raw_data_pass_f32(p, info=info)):
        frames.append(fr)
        if max_frames is not None and (idx + 1) >= int(max_frames):
            break
    if not frames:
        vs = info["video_stream"]
        return np.zeros((0, int(vs["height"]), int(vs["width"]), 3), dtype=np.float32), info
    return np.stack(frames, axis=0), info


def loudnorm_two_pass_wav(
    in_wav: str | Path,
    out_wav: str | Path,
    *,
    target_i: float = -16.0,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
    max_positive_gain_db: float = 6.0,
    is_quiet_shot: bool = False,
) -> Dict[str, Any]:
    """Two-pass linear loudnorm with hard +6 dB positive gain cap for quiet/empty shots."""
    ffmpeg, _ = _ffmpeg_paths()
    in_wav = Path(in_wav)
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    # Pass 1: measure loudness
    cmd1 = [
        ffmpeg, "-hide_banner", "-i", str(in_wav),
        "-af", f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json",
        "-f", "null", "-",
    ]
    res1 = subprocess.run(cmd1, capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", res1.stderr, re.DOTALL)
    stats: Dict[str, Any] = {}
    if m:
        try:
            stats = json.loads(m.group(0))
        except Exception:
            stats = {}

    # Compute implied gain and enforce +6 dB cap on quiet shots (or silent audio)
    in_i = float(stats.get("input_i", -70.0)) if stats.get("input_i") not in (None, "-inf") else -70.0
    in_tp = float(stats.get("input_tp", -70.0)) if stats.get("input_tp") not in (None, "-inf") else -70.0
    needed_gain = target_i - in_i
    projected_tp = in_tp + needed_gain
    clamped = False
    linear_limiter_fallback = False

    if in_i <= -65.0:
        # Essentially silent; copy cleanly at 48k/24-bit PCM without boosting noise floor
        af = "aresample=48000"
        clamped = True
    elif is_quiet_shot or needed_gain > max_positive_gain_db:
        applied_gain = min(needed_gain, max_positive_gain_db)
        af = f"volume={applied_gain:.2f}dB,alimiter=limit=0.84:attack=5:release=50,aresample=48000"
        clamped = True
    elif projected_tp > (float(target_tp) - 0.1):
        # Prevent FFmpeg loudnorm=linear=true from silently degrading to dynamic compression (LRA squash):
        # apply pure linear gain alignment + transient-only soft limiter so natural LRA >= 6 LU is preserved!
        tp_lin = 10.0 ** (float(target_tp) / 20.0)
        af = f"volume={needed_gain:.2f}dB,alimiter=limit={tp_lin:.4f}:attack=3:release=40:level=false,aresample=48000"
        linear_limiter_fallback = True
    else:
        af = (
            f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:linear=true:"
            f"measured_I={stats['input_i']}:measured_LRA={stats['input_lra']}:"
            f"measured_TP={stats['input_tp']}:measured_thresh={stats['input_thresh']}:"
            f"offset={stats.get('target_offset', '0.0')},aresample=48000"
        )

    cmd2 = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(in_wav),
        "-af", af,
        "-ar", "48000", "-ac", "2", "-c:a", "pcm_s24le",
        str(out_wav),
    ]
    subprocess.check_call(cmd2)
    return {
        "measured": stats,
        "needed_gain_db": round(needed_gain, 2),
        "gain_clamped": clamped,
        "linear_limiter_fallback": linear_limiter_fallback,
        "filter": af,
    }


def mux_final_master(
    video_mp4: str | Path,
    audio_wav: str | Path,
    out_path: str | Path,
    *,
    codec: str = "h264_8bit",
    fps: int = 24,
    crf: int = 14,
    archive_10bit: bool = False,
) -> Path:
    """Mux mastered video + 48k/24-bit WAV into Windows-playable H.264 8-bit High@L4.2 CRF 14 MP4 (default),
    or optional HEVC 10-bit archive (`archive_10bit=True`) / legacy `h264_10bit` / `prores_422`."""
    ffmpeg, _ = _ffmpeg_paths()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if codec == "prores_422":
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(video_mp4), "-i", str(audio_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "prores_ks", "-profile:v", "2", "-pix_fmt", "yuv422p10le",
            "-r", str(fps), "-fps_mode", "cfr",
            "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-color_range", "tv",
            "-c:a", "pcm_s24le", "-ar", "48000", "-ac", "2",
            "-shortest", str(out_path),
        ]
    elif archive_10bit or codec == "hevc_10bit":
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(video_mp4), "-i", str(audio_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx265", "-preset", "medium", "-crf", str(int(crf)),
            "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1", "-r", str(fps), "-fps_mode", "cfr",
            "-vf", "scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=tv,format=yuv420p10le,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
            "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-color_range", "tv",
            "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart", "-shortest", str(out_path),
        ]
    elif codec == "h264_10bit":
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(video_mp4), "-i", str(audio_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "medium", "-tune", "film", "-crf", str(int(crf)),
            "-pix_fmt", "yuv420p10le", "-r", str(fps), "-fps_mode", "cfr",
            "-vf", "scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=tv,format=yuv420p10le,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
            "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-color_range", "tv",
            "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off",
            "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart", "-shortest", str(out_path),
        ]
    elif codec == "h264_nvenc":
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(video_mp4), "-i", str(audio_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-sws_flags", "accurate_rnd+full_chroma_int",
            "-vf", "scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=tv:sws_dither=ed,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
            "-c:v", "h264_nvenc", "-preset", "p6", "-rc", "vbr", "-cq", "16", "-b:v", "0",
            "-profile:v", "high", "-level:v", "4.2", "-pix_fmt", "yuv420p",
            "-r", str(fps), "-fps_mode", "cfr",
            "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-color_range", "tv",
            "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart", "-shortest", str(out_path),
        ]
    else:
        # Windows 100% native playable H.264 8-bit High@L4.2 with error-diffusion dither (10-bit -> 8-bit anti-banding)
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(video_mp4), "-i", str(audio_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-sws_flags", "accurate_rnd+full_chroma_int",
            "-vf", "scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=tv:sws_dither=ed,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
            "-c:v", "libx264", "-preset", "medium", "-crf", str(int(crf)), "-tune", "film",
            "-profile:v", "high", "-level:v", "4.2", "-pix_fmt", "yuv420p",
            "-r", str(fps), "-fps_mode", "cfr",
            "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-color_range", "tv",
            "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart", "-shortest", str(out_path),
        ]
    subprocess.check_call(cmd)
    return out_path


def mux_win_playable_mp4(
    video_mp4: str | Path,
    out_path: str | Path,
    *,
    audio_wav: Optional[str | Path] = None,
    fps: int = 24,
    crf: int = 14,
) -> Path:
    """Export any bus MP4 (with optional WAV or silent stereo track) to Windows-native H.264 8-bit yuv420p."""
    ffmpeg, _ = _ffmpeg_paths()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if audio_wav is not None and os.path.isfile(str(audio_wav)):
        return mux_final_master(video_mp4, audio_wav, out_path, codec="h264_8bit", fps=fps, crf=crf)
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(video_mp4),
        "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
        "-map", "0:v:0", "-map", "1:a:0",
        "-sws_flags", "accurate_rnd+full_chroma_int",
        "-vf", "scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=tv:sws_dither=ed,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
        "-c:v", "libx264", "-preset", "slow", "-crf", str(int(crf)), "-tune", "film",
        "-profile:v", "high", "-level:v", "4.2", "-pix_fmt", "yuv420p",
        "-r", str(fps), "-fps_mode", "cfr",
        "-colorspace", "bt709", "-color_primaries", "bt709",
        "-color_trc", "bt709", "-color_range", "tv",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart", "-shortest", str(out_path),
    ]
    subprocess.check_call(cmd)
    return out_path


def probe_media(media_path: str | Path) -> Dict[str, Any]:
    """Verify media stream metadata and completeness using locked ffprobe."""
    _, ffprobe = _ffmpeg_paths()
    out = subprocess.check_output(
        [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(media_path)],
        text=True,
        timeout=15,
    )
    data = json.loads(out)
    streams = data.get("streams", [])
    vs = next((s for s in streams if s.get("codec_type") == "video"), None)
    aus = next((s for s in streams if s.get("codec_type") == "audio"), None)
    return {
        "path": str(media_path),
        "format": data.get("format", {}),
        "video_stream": vs,
        "audio_stream": aus,
        "has_video": vs is not None,
        "has_audio": aus is not None,
        "duration_s": float(data.get("format", {}).get("duration", 0.0) or 0.0),
    }


def master_audio_broadcast_wav(
    in_wav: str | Path,
    out_wav: str | Path,
    *,
    mode: str = "dialogue",
    target_tp: float = -1.5,
) -> Dict[str, Any]:
    """Industrial EBU R128 broadcast/web loudness mastering for LTX-2.5 audio stems.

    Fixes LTX-2.5 Distilled's native -48..-54 LUFS quiet output by applying a gentle 65 Hz highpass
    + calibrated linear gain + true-peak soft limiter (-1.5 dBTP):
      - mode='dialogue': targets -16.0 LUFS (web/short-drama standard, up to +36 dB safe gain)
      - mode='ambient':  targets -22.0 LUFS (cinematic quiet ambience, up to +30 dB safe gain)
    """
    ffmpeg, _ = _ffmpeg_paths()
    in_wav = Path(in_wav)
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    is_amb = str(mode).lower() == "ambient"
    target_i = -22.0 if is_amb else -16.0

    # Measure integrated LUFS & True Peak via ebur128
    res = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(in_wav), "-af", "highpass=f=65,ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    m_i = re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", res.stderr)
    m_tp = re.findall(r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", res.stderr)
    in_i = float(m_i[-1]) if m_i else -75.0
    in_tp = float(m_tp[-1]) if m_tp else -75.0

    # Noise-floor-aware gain clamp:
    # - Near-silent stems (<-54 LUFS) strictly capped at +15 dB so background hiss is NEVER blasted!
    # - Normal LTX-2.5 stems (-38..-52 LUFS) capped safely at +22 dB (ambient) / +30 dB (dialogue).
    if in_i < -54.0:
        max_gain = 15.0
    else:
        max_gain = 22.0 if is_amb else 30.0

    if in_i <= -72.0:
        af = "aresample=48000"
        applied_gain = 0.0
        clamped = True
    else:
        needed = target_i - in_i
        applied_gain = float(np.clip(needed, -12.0, max_gain))
        clamped = abs(applied_gain - needed) > 0.25
        tp_lin = 10.0 ** (float(target_tp) / 20.0)
        # Gentle highpass removes sub-bass rumble before lifting; soft limiter prevents any True Peak clip
        af = (
            f"highpass=f=65,volume={applied_gain:.2f}dB,"
            f"alimiter=limit={tp_lin:.4f}:attack=3:release=40:level=false,aresample=48000"
        )

    subprocess.check_call([
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(in_wav), "-af", af,
        "-ar", "48000", "-ac", "2", "-c:a", "pcm_s24le",
        str(out_wav),
    ])

    # Verify post-master EBU R128 loudness
    res2 = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(out_wav), "-filter_complex", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    m_i2 = re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", res2.stderr)
    m_tp2 = re.findall(r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", res2.stderr)
    return {
        "mode": mode,
        "target_lufs": target_i,
        "input_lufs": round(in_i, 2),
        "input_tp_dbfs": round(in_tp, 2),
        "applied_gain_db": round(applied_gain, 2),
        "gain_clamped": clamped,
        "output_lufs": round(float(m_i2[-1]), 2) if m_i2 else None,
        "output_tp_dbfs": round(float(m_tp2[-1]), 2) if m_tp2 else None,
        "filter": af,
    }


def deliver_industrial_master(
    video_bus_mp4: str | Path,
    audio_bus_wav: str | Path,
    out_mp4: str | Path,
    *,
    delivery_profile: str = "720p_16x9",
    loudness_mode: str = "dialogue",
    fps: int = 24,
    crf: int = 14,
    optical_warmth: float = 0.0,
    optical_contrast: float = 1.0,
) -> Dict[str, Any]:
    """Export an industrial-grade broadcast/web-compliant BT.709 H.264 MP4 from CinemaCore A/V buses.

    Profiles:
      - '720p_16x9':   exact standard 16:9 1280x720 (aspect-preserving Lanczos + symmetric crop, 0 stretch, 0 black bars)
      - '1080p_16x9':  exact standard 16:9 1920x1080 (high-precision Lanczos + subtle detail preservation + symmetric crop)
      - '2k_16x9':     exact standard 16:9 2560x1440 (H.264 High Level 5.0)
      - 'native_704p': native 1280x704 with mastered broadcast loudness
    Optional optical detail weights (default 0.0 / 1.0 = zero-intervention bit-identical path):
      - optical_warmth:   clamped to [-0.08, +0.08] subtle midtone/highlight colorbalance shift
      - optical_contrast: clamped to [0.94, 1.06] subtle micro-contrast curve
    """
    ffmpeg, _ = _ffmpeg_paths()
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    master_wav = out_mp4.with_suffix(".master48k.wav")
    warm = float(np.clip(float(optical_warmth), -0.08, 0.08))
    cont = float(np.clip(float(optical_contrast), 0.94, 1.06))
    opt_parts: List[str] = []
    if abs(warm) > 1e-4:
        opt_parts.append(
            f"colorbalance=rm={warm:.3f}:bm={-warm:.3f}:rh={warm * 0.6:.3f}:bh={-warm * 0.6:.3f}"
        )
    if abs(cont - 1.0) > 1e-4:
        opt_parts.append(f"eq=contrast={cont:.3f}")
    opt_vf = (",".join(opt_parts) + ",") if opt_parts else ""

    try:
        aud_rep = master_audio_broadcast_wav(audio_bus_wav, master_wav, mode=loudness_mode)
        prof = str(delivery_profile).lower()
        if prof == "2k_16x9":
            vf = (
                "scale=2560:1440:force_original_aspect_ratio=increase:flags=lanczos+accurate_rnd+full_chroma_int,"
                f"crop=2560:1440,{opt_vf}"
                "scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=tv:sws_dither=ed,"
                "format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
            )
        elif prof == "1080p_16x9":
            vf = (
                "scale=1920:1080:force_original_aspect_ratio=increase:flags=lanczos+accurate_rnd+full_chroma_int,"
                "crop=1920:1080,"
                f"unsharp=3:3:0.35:3:3:0.0,{opt_vf}"
                "scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=tv:sws_dither=ed,"
                "format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
            )
        elif prof == "1080p_16x9_clean":
            vf = (
                "scale=1920:1080:force_original_aspect_ratio=increase:flags=lanczos+accurate_rnd+full_chroma_int,"
                f"crop=1920:1080,{opt_vf}"
                "scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=tv:sws_dither=ed,"
                "format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
            )
        elif prof == "720p_16x9":
            vf = (
                "scale=1280:720:force_original_aspect_ratio=increase:flags=lanczos+accurate_rnd+full_chroma_int,"
                f"crop=1280:720,{opt_vf}"
                "scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=tv:sws_dither=ed,"
                "format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
            )
        else:
            vf = (
                f"{opt_vf}"
                "scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=tv:sws_dither=ed,"
                "format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
            )

        h264_level = "5.0" if prof == "2k_16x9" else "4.2"
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(video_bus_mp4), "-i", str(master_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-vf", vf,
            "-c:v", "libx264", "-preset", "medium", "-crf", str(int(crf)), "-tune", "film",
            "-profile:v", "high", "-level:v", h264_level, "-pix_fmt", "yuv420p",
            "-r", str(int(fps)), "-fps_mode", "cfr",
            "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-color_range", "tv",
            "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart", "-shortest",
            str(out_mp4),
        ]
        subprocess.check_call(cmd)
        meta = probe_media(out_mp4)
        vs = meta["video_stream"] or {}
        return {
            "out_mp4": str(out_mp4),
            "delivery_profile": prof,
            "h264_level": h264_level,
            "optical_warmth": warm,
            "optical_contrast": cont,
            "width": int(vs.get("width", 0)),
            "height": int(vs.get("height", 0)),
            "aspect_ratio": round(int(vs.get("width", 1)) / max(1, int(vs.get("height", 1))), 4),
            "audio_master": aud_rep,
        }
    finally:
        master_wav.unlink(missing_ok=True)
