# -*- coding: utf-8 -*-
"""Rule-Based Lookahead Skip-Before-Transfer Dynamic Commander (Phase 3).

Implements three presets (`conservative` default, `balanced`, `turbo`) with strict
hard safety guardrails:
  1. Hard-lock Step 0 (initial structure) and Last Step (final detail lock) in BOTH Stage-1 & Stage-2.
  2. Never skip early AV alignment blocks (0..11) or deep detail/audio blocks (36..47).
  3. Enforce max contiguous skip cap (<=10 blocks) with an AV sync anchor bridge (Blocks 22..23)
     whenever two segments are active.
  4. Audio probe drift guard: automatically backs off to full compute when `probe_a_rel_delta` spikes.
  5. Periodic delta refresh cadence so cached segment residuals never go stale across many steps.
"""
from __future__ import annotations

import time
from typing import Dict, List, Tuple

from commander.interface import CommanderInterface, ProbeFeatures, SegmentSpec, StepPlan

# Preset definitions empirically calibrated to LTX-2.5 8-step Distilled physics:
#   - Stage-1 (640x352, layout formation): NEVER touch Blocks 0..15 or 30..47 (prevents layout shift & blur!).
#     Keep skipped blocks strictly inside the dead-center plateau [16..29], refreshing deltas frequently.
#   - Stage-2 (1280x704, 4x heavier per block, layout ALREADY locked by Stage-1):
#     Step 1 (sigma=0.725) tolerates 12-20 mid-block skipping with virtually zero quality loss and huge wall-time savings!
PRESET_CONFIGS: Dict[str, Dict] = {
    "off": {
        "s1_segments": [],
        "s2_segments": [],
        "v_rel_thresh_s1": 0.0,
        "a_rel_thresh_s1": 0.0,
        "v_rel_thresh_s2": 0.0,
        "a_rel_thresh_s2": 0.0,
        "max_consec_skip_steps": 0,
        "s1_first_record_step": 1,
    },
    "conservative": {
        # Near-lossless default:
        #   S1: 8 dead-center cold blocks [18..25] on smooth plateau Steps 2..3 (refresh at 4; auto-backoff on cliff 5..6)
        #   S2: 12 cold blocks [16..21] + anchor [22..23] + [24..29] on Step 1 (~2.2s saved with ~0.1 dB delta!)
        "s1_segments": [
            SegmentSpec("seg_s1_core", 18, 25, scale=1.0, use_taylor=False),
        ],
        "s2_segments": [
            SegmentSpec("seg_s2_a", 16, 21, scale=1.0, use_taylor=False),
            SegmentSpec("seg_s2_b", 24, 29, scale=1.0, use_taylor=False),
        ],
        "v_rel_thresh_s1": 0.075,
        "a_rel_thresh_s1": 0.12,
        "v_rel_thresh_s2": 0.16,
        "a_rel_thresh_s2": 0.35,
        "max_consec_skip_steps": 2,
        "s1_first_record_step": 1,
    },
    "balanced": {
        # Balanced speedup (~10-12% DiT speedup, ~15-30% PCIe H2D saved, 0px layout shift!):
        #   S1: 10 dead-center cold blocks [16..25] on Steps 2, 3, 5 (refresh at 4)
        #   S2: 16 cold blocks [14..21] + anchor [22..23] + [24..31] on Step 1 (~2.8s saved!)
        "s1_segments": [
            SegmentSpec("seg_s1_mid", 16, 25, scale=1.0, use_taylor=False),
        ],
        "s2_segments": [
            SegmentSpec("seg_s2_a", 14, 21, scale=1.0, use_taylor=False),
            SegmentSpec("seg_s2_b", 24, 31, scale=1.0, use_taylor=False),
        ],
        "v_rel_thresh_s1": 0.13,
        "a_rel_thresh_s1": 0.26,
        "v_rel_thresh_s2": 0.22,
        "a_rel_thresh_s2": 0.45,
        "max_consec_skip_steps": 2,
        "s1_first_record_step": 1,
    },
    "turbo": {
        # Maximum speedup (~15-18% DiT speedup, ~20-36% PCIe H2D saved, still protecting 0..15 & 30..47 in S1!):
        #   S1: 12 cold blocks [16..21] + anchor [22..23] + [24..29] on Steps 2, 3, 4, 5
        #   S2: 20 cold blocks [12..21] + anchor [22..23] + [24..33] on Step 1 (~3.4s saved!)
        "s1_segments": [
            SegmentSpec("seg_s1_a", 16, 21, scale=1.0, use_taylor=False),
            SegmentSpec("seg_s1_b", 24, 29, scale=1.0, use_taylor=False),
        ],
        "s2_segments": [
            SegmentSpec("seg_s2_a", 12, 21, scale=1.0, use_taylor=False),
            SegmentSpec("seg_s2_b", 24, 33, scale=1.0, use_taylor=False),
        ],
        "v_rel_thresh_s1": 0.16,
        "a_rel_thresh_s1": 0.32,
        "v_rel_thresh_s2": 0.28,
        "a_rel_thresh_s2": 0.55,
        "max_consec_skip_steps": 4,
        "s1_first_record_step": 1,
    },
}


def get_preset_segments(
    preset_name: str,
    stage: str,
    *,
    single_seg_mib: float = 0.0,
    max_cache_mib: float = 250.0,
) -> List[SegmentSpec]:
    cfg = PRESET_CONFIGS.get(preset_name, PRESET_CONFIGS["off"])
    segs = list(cfg["s2_segments"] if stage == "stage2" else cfg["s1_segments"])
    # Long-clip adaptation (e.g. 8s-10s / 193-241f where 1 Stage-2 delta is ~160-215 MiB):
    # Collapse dual segments into ONE bounded mid-band segment so total cache stays <= 250 MiB
    # AND Stage-2 Step 1 still achieves skip acceleration instead of cache-miss!
    if len(segs) > 1 and single_seg_mib > 0.0 and (single_seg_mib * len(segs)) > (max_cache_mib * 0.96):
        if single_seg_mib <= (max_cache_mib * 0.98):
            if stage == "stage2":
                return [SegmentSpec("seg_s2_single", 18, 27, scale=1.0, use_taylor=False)]
            return [SegmentSpec("seg_s1_single", 18, 25, scale=1.0, use_taylor=False)]
        return []
    return segs


def validate_guardrails(segments: List[SegmentSpec], step_idx: int, total_steps: int) -> Tuple[bool, str]:
    """Universal hard safety guardrails enforced across BOTH Rule and Micro-MLP commanders."""
    if step_idx <= 0:
        return False, "hard_lock_step0"
    if step_idx >= total_steps - 1:
        return False, "hard_lock_last_step"
    for seg in segments:
        if seg.start_block < 12:
            return False, f"guardrail_early_av_block_{seg.start_block}"
        if seg.end_block > 35:
            return False, f"guardrail_deep_detail_block_{seg.end_block}"
        if seg.num_blocks > 10:
            return False, f"guardrail_max_consec_{seg.num_blocks}"
    return True, "ok"


class RuleDynamicCommander(CommanderInterface):
    """Deterministic probe-threshold Lookahead Commander with hard AV & cache guardrails."""

    commander_type: str = "rule"

    def __init__(self, preset: str = "conservative", max_cache_mib: float = 250.0) -> None:
        super().__init__(max_cache_mib=max_cache_mib)
        p_key = str(preset or "conservative").lower()
        if p_key not in PRESET_CONFIGS:
            raise ValueError(f"Unknown commander preset '{preset}'. Choose from {list(PRESET_CONFIGS.keys())}")
        self.preset = p_key
        self.cfg = PRESET_CONFIGS[p_key]
        self._consec_skips = 0

    def reset_pass(self, stage: str) -> None:
        super().reset_pass(stage)
        self._consec_skips = 0

    def decide(self, features: ProbeFeatures) -> StepPlan:
        t0 = time.perf_counter()
        stage = features.stage
        segs: List[SegmentSpec] = get_preset_segments(
            self.preset,
            stage,
            single_seg_mib=self._last_single_seg_mib,
            max_cache_mib=self.cache.max_cache_bytes / (1024 ** 2),
        )

        if self.preset == "off" or not segs:
            plan = StepPlan(action_name="full", reason="preset_off")
            plan.decision_overhead_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            self._last_plan = plan
            return plan

        step_idx = features.step_idx
        total_steps = features.total_steps

        # 1. Hard-locked Step 0 & Last Step
        if step_idx == 0:
            rec = segs if (stage == "stage2" or self.cfg["s1_first_record_step"] == 0) else []
            self._consec_skips = 0
            plan = StepPlan(
                action_name="full",
                skip_segments=[],
                record_segments=rec,
                reason="hard_lock_step0_record" if rec else "hard_lock_step0",
            )
            plan.decision_overhead_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            self._last_plan = plan
            return plan

        if step_idx >= total_steps - 1:
            self._consec_skips = 0
            plan = StepPlan(action_name="full", reason="hard_lock_last_step")
            plan.decision_overhead_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            self._last_plan = plan
            return plan

        # 2. First delta-capture step in Stage-1 (Step 1 for conservative/balanced)
        if stage == "stage1" and step_idx == self.cfg["s1_first_record_step"] and not all(
            self.cache.has_segment(s.seg_id) for s in segs
        ):
            self._consec_skips = 0
            plan = StepPlan(
                action_name="full",
                skip_segments=[],
                record_segments=segs,
                reason="initial_delta_capture",
            )
            plan.decision_overhead_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            self._last_plan = plan
            return plan

        # 3. Check if cache is populated and consecutive skip refresh cadence not exceeded
        has_all = all(self.cache.has_segment(s.seg_id) for s in segs)
        if not has_all:
            self._consec_skips = 0
            plan = StepPlan(action_name="full", record_segments=segs, reason="cache_miss_record")
            plan.decision_overhead_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            self._last_plan = plan
            return plan

        if self._consec_skips >= int(self.cfg["max_consec_skip_steps"]):
            self._consec_skips = 0
            plan = StepPlan(action_name="full", record_segments=segs, reason="cadence_refresh_delta")
            plan.decision_overhead_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            self._last_plan = plan
            return plan

        # 4. Probe residual & audio sync threshold check
        v_thr = float(self.cfg["v_rel_thresh_s2"] if stage == "stage2" else self.cfg["v_rel_thresh_s1"])
        a_thr = float(self.cfg["a_rel_thresh_s2"] if stage == "stage2" else self.cfg["a_rel_thresh_s1"])

        # Step 6 of Stage-1 has a large sigma drop (0.909 -> 0.725): tighten conservative threshold!
        if stage == "stage1" and step_idx == total_steps - 2 and self.preset == "conservative":
            v_thr *= 0.45
            a_thr *= 0.45

        if features.probe_a_rel_delta > a_thr:
            self._consec_skips = 0
            plan = StepPlan(
                action_name="full",
                record_segments=segs,
                reason=f"audio_guard_backoff(a_rel={features.probe_a_rel_delta:.3f}>{a_thr:.3f})",
            )
            plan.decision_overhead_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            self._last_plan = plan
            return plan

        if features.probe_v_rel_delta > v_thr:
            self._consec_skips = 0
            plan = StepPlan(
                action_name="full",
                record_segments=segs,
                reason=f"video_probe_backoff(v_rel={features.probe_v_rel_delta:.3f}>{v_thr:.3f})",
            )
            plan.decision_overhead_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            self._last_plan = plan
            return plan

        # 5. Enforce universal hard safety guardrails
        ok, g_reason = validate_guardrails(segs, step_idx, total_steps)
        if not ok:
            self._consec_skips = 0
            plan = StepPlan(action_name="full", record_segments=segs, reason=g_reason)
            plan.decision_overhead_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            self._last_plan = plan
            return plan

        self._consec_skips += 1
        plan = StepPlan(
            action_name=self.preset,
            skip_segments=segs,
            record_segments=[],
            reason=f"skip_approved(v_rel={features.probe_v_rel_delta:.3f},a_rel={features.probe_a_rel_delta:.3f})",
        )
        plan.decision_overhead_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        self._last_plan = plan
        return plan
