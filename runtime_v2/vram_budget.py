# -*- coding: utf-8 -*-
"""Dynamic Hot/Cold VRAM Partitioner (Zero Hardcoded 4.5GB Assumptions).

Computes Hot_VRAM_Budget dynamically from actual available VRAM cap, resolution-aware
DiT activation peak estimate, dual GPU Ping-Pong staging arena size, and a 0.8 GiB safety margin:
  Hot_VRAM_Budget = Avail_VRAM_Cap - Est_Activation_Peak - Dual_PingPong_Arena - 0.80 GiB

Supports `--vram-profile auto|12gb|8gb`:
- `8gb` enforces `torch.cuda.set_per_process_memory_fraction` to strictly cap process VRAM at 7.2 GiB.
- `12gb` utilizes actual dedicated free VRAM minus desktop cushion.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Tuple

import torch

VRAMProfile = Literal["auto", "12gb", "8gb"]


@dataclass
class PartitionPlan:
    profile_requested: str
    profile_resolved: str
    avail_vram_cap_gib: float
    est_activation_peak_gib: float
    ping_pong_slot_mib: int
    dual_ping_pong_gib: float
    safety_margin_gib: float
    hot_vram_budget_gib: float
    non_block_gib: float
    hot_blocks: List[int]
    cold_blocks: List[int]
    hot_total_gib: float
    cold_total_gib: float
    memory_fraction_applied: float | None


def estimate_dit_activation_peak_gib(width: int, height: int, num_frames: int) -> float:
    """Empirically calibrated Stage-2 activation + workspace VRAM for (W, H, T) under sage2 + W8A16 chunked FFN.

    Anchored to real RTX 5070 Ti measurements (peak_torch_alloc - setup_alloc):
      - 97f  (4.0s, 11,440 tok): 0.95 GiB real activation peak
      - 241f (10.0s, 27,280 tok): 1.82 GiB real activation peak
    """
    lat_t = (int(num_frames) - 1) // 8 + 1
    lat_h = int(height) // 32
    lat_w = int(width) // 32
    tokens = lat_t * lat_h * lat_w  # 1280x704x97f -> 13 * 22 * 40 = 11,440 tokens
    est_gib = 0.32 + (tokens / 11440.0) * 0.63
    return round(max(0.65, min(3.20, est_gib)), 3)


def apply_vram_profile_and_partition(
    *,
    profile: VRAMProfile,
    block_bytes: Dict[int, int],
    non_block_mib: float,
    width: int = 1280,
    height: int = 704,
    num_frames: int = 97,
    safety_margin_gib: float = 0.80,
    simulated_8gb_cap_gib: float = 7.20,
    num_probe_blocks: int = 2,
) -> PartitionPlan:
    """Apply strict VRAM cap (if 8gb) and compute dynamic Hot vs Cold block partition."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for CinemaCore V2 Dynamic runtime.")

    props = torch.cuda.get_device_properties(0)
    total_gib = props.total_memory / (1024 ** 3)
    free_b, _ = torch.cuda.mem_get_info(0)
    free_gib = free_b / (1024 ** 3)

    resolved = profile
    if profile == "auto":
        resolved = "12gb" if total_gib >= 10.5 and free_gib >= 8.5 else "8gb"

    mem_frac = None
    if resolved == "8gb":
        # Strictly lock PyTorch CUDA allocator ceiling so even REAL physical 8GB GPUs stay OOM-free:
        # 4s-5s (<=145f): 7.20 GiB cap (actual reserved ~5.98 GiB);
        # 8s-10s (>145f): tighten to 6.30 GiB so Torch + ~1.2 GiB desktop/CUDA ctx stays <=7.5 GiB NVML!
        eff_8gb_cap = 6.30 if int(num_frames) > 145 else float(simulated_8gb_cap_gib)
        avail_cap_gib = min(eff_8gb_cap, free_gib - 0.25)
        mem_frac = min(0.95, max(0.35, avail_cap_gib / total_gib))
        torch.cuda.set_per_process_memory_fraction(mem_frac, device=0)
    else:
        # 12GB mode: leave extra WDDM buffer on long clips (>145f) so NVML stays comfortably <=10.9 GiB
        wddm_reserve = 2.45 if int(num_frames) > 145 else 2.10
        avail_cap_gib = min(free_gib - 0.50, total_gib - wddm_reserve)

    est_act_gib = estimate_dit_activation_peak_gib(width, height, num_frames)

    # First pass: estimate cold block max size assuming probe blocks (0..1) and tail blocks (44..47) are Hot!
    all_blocks = sorted(block_bytes.keys())
    always_hot_priority = list(range(0, min(num_probe_blocks, len(all_blocks))))
    # Keep Blk 44..47 hot if possible: they are the largest (~307 MiB) so keeping them hot caps cold slots at <=256 MiB!
    tail_priority = [b for b in range(44, 48) if b in block_bytes]

    mid_candidates = [b for b in all_blocks if b not in always_hot_priority and b not in tail_priority]
    max_cold_raw_bytes = max((block_bytes[b] for b in mid_candidates), default=256 * 1024 * 1024)
    # Add 4 MiB headroom for 16-byte alignment padding across ~180 tensors per block, round up to 16 MiB
    slot_mib = int(math.ceil(((max_cold_raw_bytes / (1024 ** 2)) + 4.0) / 16.0) * 16)
    dual_ping_pong_gib = round((2.0 * slot_mib) / 1024.0, 3)

    # Exact dynamic formula from engineering hard constraint #2!
    hot_budget_gib = max(1.50, avail_cap_gib - est_act_gib - dual_ping_pong_gib - safety_margin_gib)
    hot_budget_bytes = int(hot_budget_gib * (1024 ** 3))

    non_block_bytes = int(non_block_mib * (1024 ** 2))
    used_hot_bytes = non_block_bytes
    hot_set = set()

    # Priority order:
    # 1) Probe blocks 0..1 (required for Phase 3 Lookahead)
    # 2) Deep tail blocks 44..47 (largest blocks, keeps cold Ping-Pong slots small!)
    # 3) Remaining blocks from early (2,3,...) and late (43,42,...) inward so cold blocks form ONE contiguous mid-band!
    mid_inward: List[int] = []
    lo, hi = 0, len(mid_candidates) - 1
    toggle = True
    while lo <= hi:
        if toggle:
            mid_inward.append(mid_candidates[lo])
            lo += 1
        else:
            mid_inward.append(mid_candidates[hi])
            hi -= 1
        toggle = not toggle

    ordered_priority = always_hot_priority + tail_priority + mid_inward
    for b in ordered_priority:
        bb = block_bytes[b]
        if used_hot_bytes + bb <= hot_budget_bytes:
            hot_set.add(b)
            used_hot_bytes += bb

    hot_blocks = sorted(hot_set)
    cold_blocks = [b for b in all_blocks if b not in hot_set]

    # Recompute exact slot_mib across actual cold_blocks (in case ultra-tight VRAM pushed a tail block cold!)
    if cold_blocks:
        actual_max_cold_b = max(block_bytes[b] for b in cold_blocks)
        slot_mib = int(math.ceil(((actual_max_cold_b / (1024 ** 2)) + 4.0) / 16.0) * 16)
        dual_ping_pong_gib = round((2.0 * slot_mib) / 1024.0, 3)
    else:
        slot_mib = 0
        dual_ping_pong_gib = 0.0

    cold_total_bytes = sum(block_bytes[b] for b in cold_blocks)

    return PartitionPlan(
        profile_requested=profile,
        profile_resolved=resolved,
        avail_vram_cap_gib=round(avail_cap_gib, 3),
        est_activation_peak_gib=est_act_gib,
        ping_pong_slot_mib=slot_mib,
        dual_ping_pong_gib=dual_ping_pong_gib,
        safety_margin_gib=round(safety_margin_gib, 3),
        hot_vram_budget_gib=round(hot_budget_gib, 3),
        non_block_gib=round(non_block_bytes / (1024 ** 3), 3),
        hot_blocks=hot_blocks,
        cold_blocks=cold_blocks,
        hot_total_gib=round(used_hot_bytes / (1024 ** 3), 3),
        cold_total_gib=round(cold_total_bytes / (1024 ** 3), 3),
        memory_fraction_applied=round(mem_frac, 4) if mem_frac is not None else None,
    )
