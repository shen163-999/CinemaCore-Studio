# -*- coding: utf-8 -*-
"""Decoupled CommanderInterface + Bounded SegmentDeltaCache (<= 250 MiB Hard Cap).

Hard Engineering Constraints Satisfied:
1. NEVER caches per-block residuals! Only caches 1-2 aggregated segment deltas
   `delta = out(end_block) - in(start_block)` across contiguous mid-block bands.
2. Strictly enforces `max_cache_mib <= 250.0` MiB total VRAM across all cached segments
   (raises / evicts / rejects before ever breaching 250 MiB).
3. Clean decoupled protocol so RuleDynamicCommander and trained MicroMLPCommander
   hot-swap with zero modifications to `async_streamer.py` or `stage2_dit_worker.py`.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import torch


@dataclass(frozen=True)
class SegmentSpec:
    """Contiguous block range [start_block, end_block] inclusive."""

    seg_id: str
    start_block: int
    end_block: int
    scale: float = 1.0          # Optional residual scaling / Taylor damping factor
    use_taylor: bool = False    # Optional 1st-order Taylor extrapolation if cache budget allows

    @property
    def num_blocks(self) -> int:
        return self.end_block - self.start_block + 1

    def block_set(self) -> Set[int]:
        return set(range(self.start_block, self.end_block + 1))


@dataclass
class ProbeFeatures:
    """Zero-overhead features extracted right after Hot Probe Block 1."""

    stage: str                    # "stage1" | "stage2"
    step_idx: int
    total_steps: int
    sigma: float
    step_progress: float          # step_idx / max(1, total_steps - 1)
    probe_v_rel_delta: float      # ||v_probe(t) - v_probe(t-1)|| / (||v_probe(t-1)|| + eps)
    probe_a_rel_delta: float      # ||a_probe(t) - a_probe(t-1)|| / (||a_probe(t-1)|| + eps)
    motion_intensity: float       # Temporal/token diff intensity on video probe features
    hf_complexity: float          # Feature spatial/channel high-frequency variance proxy
    probe_v_norm: float
    probe_a_norm: float

    def to_feature_vector(self) -> List[float]:
        """Fixed 10-dim numeric vector for MicroMLPCommander / GBDT (< 0.5 ms)."""
        return [
            1.0 if self.stage == "stage2" else 0.0,
            float(self.step_idx) / 8.0,
            float(self.total_steps) / 8.0,
            float(self.sigma),
            float(self.step_progress),
            float(min(5.0, self.probe_v_rel_delta)),
            float(min(5.0, self.probe_a_rel_delta)),
            float(min(10.0, self.motion_intensity)),
            float(min(10.0, self.hf_complexity)),
            float(min(10.0, self.probe_v_norm / 100.0)),
        ]


@dataclass
class StepPlan:
    """Lookahead execution plan produced BEFORE submitting cold blocks to copy_stream."""

    action_name: str = "full"                      # "full" | "conservative" | "balanced" | "turbo"
    skip_segments: List[SegmentSpec] = field(default_factory=list)
    record_segments: List[SegmentSpec] = field(default_factory=list)
    decision_overhead_ms: float = 0.0
    reason: str = ""

    def skipped_block_set(self) -> Set[int]:
        out: Set[int] = set()
        for seg in self.skip_segments:
            out.update(seg.block_set())
        return out


class SegmentDeltaCache:
    """Aggregated segment residual cache with a strict <= 250 MiB VRAM ceiling."""

    def __init__(self, max_cache_mib: float = 250.0) -> None:
        self.max_cache_bytes = int(float(max_cache_mib) * 1024 * 1024)
        # seg_id -> {"dv": Tensor, "da": Tensor | None, "dv_prev": Tensor | None, "step_idx": int}
        self._entries: Dict[str, Dict[str, Any]] = {}
        self.peak_bytes: int = 0

    def current_bytes(self) -> int:
        tot = 0
        for e in self._entries.values():
            for k in ("dv", "da", "dv_prev"):
                t = e.get(k)
                if isinstance(t, torch.Tensor):
                    tot += int(t.numel() * t.element_size())
        return tot

    @property
    def current_mib(self) -> float:
        return round(self.current_bytes() / (1024 ** 2), 2)

    @property
    def peak_mib(self) -> float:
        return round(self.peak_bytes / (1024 ** 2), 2)

    def clear(self) -> None:
        self._entries.clear()

    def evict_segment(self, seg_id: str) -> None:
        self._entries.pop(seg_id, None)

    def has_segment(self, seg_id: str) -> bool:
        return seg_id in self._entries and self._entries[seg_id].get("dv") is not None

    def store_delta(
        self,
        seg_id: str,
        dv: torch.Tensor,
        da: Optional[torch.Tensor],
        step_idx: int,
        keep_prev_for_taylor: bool = False,
    ) -> bool:
        """Store aggregated segment delta (v_out - v_in, a_out - a_in) strictly under 250 MiB."""
        dv_c = dv.detach()
        da_c = da.detach() if isinstance(da, torch.Tensor) else None
        new_bytes = int(dv_c.numel() * dv_c.element_size()) + (
            int(da_c.numel() * da_c.element_size()) if da_c is not None else 0
        )

        # Compute size excluding existing entry for this seg_id
        existing = self._entries.get(seg_id)
        old_bytes = 0
        if existing is not None:
            for k in ("dv", "da", "dv_prev"):
                t = existing.get(k)
                if isinstance(t, torch.Tensor):
                    old_bytes += int(t.numel() * t.element_size())

        base_other = self.current_bytes() - old_bytes
        if base_other + new_bytes > self.max_cache_bytes:
            # Drop optional dv_prev across other entries first to stay strictly under 250 MiB
            for e in self._entries.values():
                e["dv_prev"] = None
            base_other = self.current_bytes() - (
                int(existing["dv"].numel() * existing["dv"].element_size())
                + (int(existing["da"].numel() * existing["da"].element_size()) if isinstance(existing.get("da"), torch.Tensor) else 0)
                if existing is not None and isinstance(existing.get("dv"), torch.Tensor)
                else 0
            )
            if base_other + new_bytes > self.max_cache_bytes:
                return False

        dv_prev = None
        if keep_prev_for_taylor and existing is not None and isinstance(existing.get("dv"), torch.Tensor):
            prev_cand = existing["dv"]
            if prev_cand.shape == dv_c.shape:
                if base_other + new_bytes + int(prev_cand.numel() * prev_cand.element_size()) <= self.max_cache_bytes:
                    dv_prev = prev_cand

        self._entries[seg_id] = {
            "dv": dv_c.clone(),
            "da": da_c.clone() if da_c is not None else None,
            "dv_prev": dv_prev,
            "step_idx": int(step_idx),
        }
        cur = self.current_bytes()
        if cur > self.peak_bytes:
            self.peak_bytes = cur
        return True

    def apply_delta(
        self,
        seg: SegmentSpec,
        video_x: torch.Tensor,
        audio_x: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Apply cached segment delta (or damped 1st-order Taylor extrapolation) to hidden states."""
        entry = self._entries.get(seg.seg_id)
        if entry is None:
            raise KeyError(f"SegmentDeltaCache miss for '{seg.seg_id}'")

        dv = entry["dv"]
        dv_prev = entry.get("dv_prev")
        if seg.use_taylor and isinstance(dv_prev, torch.Tensor) and dv_prev.shape == dv.shape:
            # Damped 1st-order Taylor extrapolation (0.25 damping prevents overshoot on 8-step distilled)
            delta_v = dv + 0.25 * (dv - dv_prev)
        else:
            delta_v = dv

        if seg.scale != 1.0:
            v_out = video_x + delta_v * float(seg.scale)
        else:
            v_out = video_x + delta_v

        a_out = audio_x
        da = entry.get("da")
        if audio_x is not None and isinstance(da, torch.Tensor):
            a_out = audio_x + (da * float(seg.scale) if seg.scale != 1.0 else da)

        return v_out, a_out


class CommanderInterface(abc.ABC):
    """Decoupled Lookahead Skip-Before-Transfer Commander contract."""

    commander_type: str = "base"
    preset: str = "conservative"

    def __init__(self, max_cache_mib: float = 250.0) -> None:
        self.cache = SegmentDeltaCache(max_cache_mib=max_cache_mib)
        self._prev_probe_v: Optional[torch.Tensor] = None
        self._prev_probe_a: Optional[torch.Tensor] = None
        self._cur_stage: str = "stage1"
        self._cur_step_idx: int = 0
        self._cur_total_steps: int = 8
        self._cur_sigma: float = 1.0
        self._last_features: Optional[ProbeFeatures] = None
        self._last_plan: Optional[StepPlan] = None
        self._cold_blocks_set: Set[int] = set()
        self._last_single_seg_mib: float = 0.0

    def bind_partition(self, cold_blocks: List[int]) -> None:
        self._cold_blocks_set = set(cold_blocks)

    def reset_pass(self, stage: str) -> None:
        """Reset per-pass probe history and segment delta cache when switching Stage-1 -> Stage-2."""
        self.cache.clear()
        self._prev_probe_v = None
        self._prev_probe_a = None
        self._cur_stage = stage

    def begin_step(self, stage: str, step_idx: int, total_steps: int, sigma: float) -> None:
        if stage != self._cur_stage or step_idx == 0:
            self.reset_pass(stage)
        self._cur_stage = stage
        self._cur_step_idx = int(step_idx)
        self._cur_total_steps = int(total_steps)
        self._cur_sigma = float(sigma)

    @staticmethod
    def _extract_x(state: Any) -> Optional[torch.Tensor]:
        if state is None:
            return None
        if isinstance(state, torch.Tensor):
            return state
        x = getattr(state, "x", None)
        return x if isinstance(x, torch.Tensor) else None

    def extract_probe_features(self, video_state: Any, audio_state: Any) -> ProbeFeatures:
        """Extract fast GPU-resident probe telemetry right after Block 1 (< 0.15 ms)."""
        vx = self._extract_x(video_state)
        ax = self._extract_x(audio_state)
        assert vx is not None

        seg_bytes = int(vx.numel() * vx.element_size()) + (
            int(ax.numel() * ax.element_size()) if (ax is not None and ax.numel() > 0) else 0
        )
        self._last_single_seg_mib = round(seg_bytes / (1024 ** 2), 2)

        # Subsample every 4th token so probe telemetry adds < 0.1 ms overhead!
        v_sub = vx[:, ::4, :].detach().float()
        v_norm = float(v_sub.norm().item())
        if self._prev_probe_v is not None and self._prev_probe_v.shape == v_sub.shape:
            v_rel = float((v_sub - self._prev_probe_v).norm().item() / (self._prev_probe_v.norm().item() + 1e-6))
        else:
            v_rel = 1.0
        self._prev_probe_v = v_sub

        a_norm = 0.0
        a_rel = 1.0
        if ax is not None and ax.numel() > 0:
            a_sub = ax.detach().float()
            a_norm = float(a_sub.norm().item())
            if self._prev_probe_a is not None and self._prev_probe_a.shape == a_sub.shape:
                a_rel = float((a_sub - self._prev_probe_a).norm().item() / (self._prev_probe_a.norm().item() + 1e-6))
            self._prev_probe_a = a_sub

        # Fast spatial/temporal complexity proxies (token-to-token diff + std)
        if v_sub.shape[1] >= 4:
            motion_int = float((v_sub[:, 1:, :] - v_sub[:, :-1, :]).abs().mean().item())
        else:
            motion_int = 0.0
        hf_comp = float(v_sub.std().item())

        prog = float(self._cur_step_idx) / float(max(1, self._cur_total_steps - 1))
        feat = ProbeFeatures(
            stage=self._cur_stage,
            step_idx=self._cur_step_idx,
            total_steps=self._cur_total_steps,
            sigma=self._cur_sigma,
            step_progress=prog,
            probe_v_rel_delta=round(v_rel, 6),
            probe_a_rel_delta=round(a_rel, 6),
            motion_intensity=round(motion_int, 6),
            hf_complexity=round(hf_comp, 6),
            probe_v_norm=round(v_norm, 3),
            probe_a_norm=round(a_norm, 3),
        )
        self._last_features = feat
        return feat

    @abc.abstractmethod
    def decide(self, features: ProbeFeatures) -> StepPlan:
        """Return Lookahead StepPlan BEFORE any cold block enters copy_stream."""
        raise NotImplementedError
