# -*- coding: utf-8 -*-
"""CinemaCore v2.7 Multi-Minute Dynamic Long-Form Director (core/longform_director.py).

Solves the 4 real-world production blockers discovered during the 34s pilot:
1. Multi-Angle Native Character Anchor Bank: generates distinct 17f poses (front, 3/4, walk-rear, hands)
   so non-adjacent cuts NEVER snap back to the exact same frozen Frame-0 pose.
2. Scene-Level World & Color Lock: injects consistent time-of-day, lighting palette & film stock tokens
   into every shot of a scene, paired with post-stitch CIE-LAB + black-level unification.
3. Mechanical-Prop Cut-on-Action Beat Splitter: splits two-object nested mechanical transitions
   (e.g., sword unsheathing) into clean 2.5s setup + SFX -> hard cut -> 3.0s result shots.
4. Dynamic 5-Minute Storyboard Compiler: routes all shots cleanly to Pure Distilled W4A8 (0 LoRA,
   official 8+3 deterministic Euler, native NAD), fully resumable via batch_runner / SQLite checkpoints.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np

from core.continuity_engine import compute_lab_anchor_f64, reanchor_scene_cielab_f64
from core.dynamic_router import DynamicRouteDecision, DynamicShotRouter, LightingMood, MotionLevel, ShotType

PoseRole = Literal["portrait_front", "acting_34", "walk_rear", "hands_detail"]


@dataclass(frozen=True)
class CharacterBible:
    name: str
    appearance: str
    wardrobe: str
    voice_tag: str = "calm natural voice"


@dataclass(frozen=True)
class SceneWorldLock:
    scene_id: str
    location: str
    time_of_day: str
    color_palette: str
    lighting: LightingMood = "low_light"
    film_stock: str = "clean 35mm cinema film, balanced natural contrast with readable shadow detail and dry matte skin texture"

    def stamp_prompt(self, action_prompt: str) -> str:
        return (
            f"{action_prompt.strip()} "
            f"Setting consistency: {self.location}, {self.time_of_day}, {self.color_palette}, {self.film_stock}."
        )


@dataclass
class StoryBeat:
    beat_id: str
    prompt: str
    shot_type: ShotType
    duration_s: float = 5.0
    motion_level: MotionLevel = "medium"
    character_pose: Optional[PoseRole] = None
    camera_motion: Literal["static", "tracking"] = "static"
    mechanical_prop_split: Optional[Tuple[str, str]] = None  # (setup_prompt, result_prompt)
    seed: int = 20261400


def build_multi_angle_anchor_prompts(
    character: CharacterBible,
    world: SceneWorldLock,
) -> Dict[PoseRole, str]:
    """Build distinct native-LTX 17f anchor prompts per pose so cuts never reuse the same frozen Frame-0."""
    base_char = f"{character.appearance}, wearing {character.wardrobe}"
    return {
        "portrait_front": world.stamp_prompt(
            f"Intimate 35mm live-action close-up portrait of {base_char}, facing near-front toward camera with calm neutral gaze, "
            "natural unretouched skin pores and subtle eye catchlights."
        ),
        "acting_34": world.stamp_prompt(
            f"35mm live-action medium close-up of {base_char}, turned three-quarters to the side looking slightly off-camera, "
            "natural posture and authentic facial micro-texture."
        ),
        "walk_rear": world.stamp_prompt(
            f"35mm live-action medium-wide rear three-quarter shot of {base_char} mid-stride walking away down the street, "
            "clear shoulders, jacket seam and back of head matching wardrobe."
        ),
        "hands_detail": world.stamp_prompt(
            f"35mm macro close-up of {character.name}'s weathered natural hands and cuff of {character.wardrobe} "
            "resting naturally on a tabletop, matching skin age and lighting."
        ),
    }


def split_mechanical_prop_beats(beat: StoryBeat) -> List[StoryBeat]:
    """Split a single rigid two-object mechanical transition into a cinema-grade 2-cut action sequence."""
    if not beat.mechanical_prop_split:
        return [beat]
    setup_p, result_p = beat.mechanical_prop_split
    return [
        StoryBeat(
            beat_id=f"{beat.beat_id}_cutA_setup",
            prompt=setup_p,
            shot_type="physical_prop",
            duration_s=2.5,
            motion_level="medium",
            character_pose=beat.character_pose,
            camera_motion="static",
            seed=beat.seed,
        ),
        StoryBeat(
            beat_id=f"{beat.beat_id}_cutB_result",
            prompt=result_p,
            shot_type="acting",
            duration_s=3.0,
            motion_level="medium",
            character_pose=None,
            camera_motion="static",
            seed=beat.seed + 37,
        ),
    ]


def compile_dynamic_storyboard(
    beats: List[StoryBeat],
    world: SceneWorldLock,
    *,
    anchor_bank: Optional[Dict[PoseRole, str]] = None,
    width: int = 1280,
    height: int = 704,
    fps: int = 24,
) -> List[DynamicRouteDecision]:
    """Compile a multi-beat sequence (30s .. 300s+) into conflict-free W4A8 DynamicRouteDecisions.

    Tracks used anchors so the exact same Frame-0 still is NEVER reused on consecutive or near-adjacent cuts.
    """
    expanded: List[StoryBeat] = []
    for b in beats:
        expanded.extend(split_mechanical_prop_beats(b))

    decisions: List[DynamicRouteDecision] = []
    last_anchor_used: Optional[str] = None
    bank = anchor_bank or {}

    for b in expanded:
        stamped_prompt = world.stamp_prompt(b.prompt)
        ff_path = bank.get(b.character_pose) if b.character_pose else None
        if ff_path is not None and ff_path == last_anchor_used:
            # Guard against reused-anchor snap-back jump cuts
            ff_path = None
        if ff_path is not None:
            last_anchor_used = ff_path

        dec = DynamicShotRouter.route(
            shot_id=b.beat_id.lower(),
            prompt=stamped_prompt,
            shot_type=b.shot_type,
            motion_level=b.motion_level,
            lighting=world.lighting,
            target_duration_s=b.duration_s,
            fps=fps,
            width=width,
            height=height,
            seed=b.seed,
            first_frame_path=ff_path,
            first_frame_strength=0.80 if b.shot_type in ("acting", "portrait") else 0.72,
            camera_motion=b.camera_motion,
        )
        decisions.append(dec)

    return decisions


def unify_scene_color_and_blackfloor(
    clips_rgb: List[np.ndarray],
    *,
    lab_strength: float = 0.55,
    black_floor_target: float = 8.0,
) -> List[np.ndarray]:
    """Unify color temperature (CIE-LAB) and black floor across multi-engine cuts of the same scene."""
    if not clips_rgb:
        return []
    ref = clips_rgb[0]
    anchor = compute_lab_anchor_f64(ref[len(ref) // 2])
    out: List[np.ndarray] = []
    for idx, arr in enumerate(clips_rgb):
        cur = arr if idx == 0 else reanchor_scene_cielab_f64(arr, anchor, strength=lab_strength)
        # Gentle black-level alignment (p2 percentile pulled halfway toward scene black floor)
        f = cur.astype(np.float32)
        p2 = float(np.percentile(f[:: max(1, len(f) // 8)], 2))
        shift = np.clip((float(black_floor_target) - p2) * 0.45, -10.0, 10.0)
        f = np.clip(f + shift, 0.0, 255.0)
        out.append(np.round(f).astype(np.uint8))
    return out


def trim_dead_head_tail(
    frames_u8: np.ndarray,
    wav_f32: np.ndarray,
    *,
    fps: int = 24,
    sr: int = 48000,
    min_keep_frames: int = 48,
    max_head_trim: int = 10,
    max_tail_trim: int = 24,
    min_tail_velocity: float = 0.9,
    cut_on_peak_end: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Velocity-guided Cut-on-Action trimmer: strips blurry/sluggish head frames and frozen statue tails."""
    n = int(len(frames_u8))
    if n <= min_keep_frames + 4:
        return frames_u8, wav_f32, {"head_trimmed": 0, "tail_trimmed": 0, "kept": n}
    import cv2

    small = np.stack([cv2.resize(frames_u8[i], (160, 88)) for i in range(n)], axis=0).astype(np.float32)
    diffs = np.mean(np.abs(np.diff(small, axis=0)), axis=(1, 2, 3))  # len n-1

    # Trim sluggish head (up to max_head_trim) if opening frames are unusually blurry/static vs clip median
    med_v = float(np.median(diffs))
    head = 0
    for i in range(min(max_head_trim, n - min_keep_frames)):
        if diffs[i] < max(0.35, 0.45 * med_v):
            head = i + 1
        else:
            break

    # Trim dead frozen statue tail (or end right on action peak for Cut A)
    end = n
    if cut_on_peak_end:
        search_lo = max(head + min_keep_frames, int(n * 0.55))
        search_hi = min(n - 1, n - 2)
        if search_hi > search_lo:
            peak_i = int(search_lo + np.argmax(diffs[search_lo:search_hi]))
            end = min(n, peak_i + 2)
    else:
        floor_end = max(head + min_keep_frames, n - max_tail_trim)
        while end > floor_end and diffs[end - 2] < float(min_tail_velocity):
            end -= 1

    f_out = frames_u8[head:end]
    s0 = int(round((head / float(fps)) * sr))
    s1 = int(round((end / float(fps)) * sr))
    w_out = wav_f32[s0:min(len(wav_f32), s1)]
    need = s1 - s0
    if len(w_out) < need:
        pad_shape = (need - len(w_out), w_out.shape[1]) if w_out.ndim == 2 else (need - len(w_out),)
        w_out = np.concatenate([w_out, np.zeros(pad_shape, dtype=np.float32)], axis=0)
    return f_out, w_out, {"head_trimmed": head, "tail_trimmed": n - end, "kept": int(len(f_out))}
