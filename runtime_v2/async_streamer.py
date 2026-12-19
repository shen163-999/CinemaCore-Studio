# -*- coding: utf-8 -*-
"""Static Pre-Allocated Dual-Stream Async Ping-Pong Streamer (Zero Dynamic Loop Allocation).

Hard Engineering Constraints Satisfied:
1. Pre-allocates ONCE before denoising:
   - CPU Pinned Ring Buffer: 2 flat `uint8` slots (`~512 MiB` total, strictly bounded; cold weights stay unpinned!)
   - GPU Dual Ping-Pong Staging Buffers (Slot A & Slot B): 2 flat `uint8` GPU arenas (`~512 MiB` total)
2. ZERO dynamic `.to('cuda')` tensor allocations inside the denoising loop!
   Every cold block is packed into ONE contiguous unpinned CPU `uint8` blob (16-byte aligned),
   and loose CPU tensors are immediately freed (zero duplicate RAM!).
3. Strict 4-step CUDA Event synchronization between `compute_stream` and `copy_stream`:
   (1) Wait target GPU slot's `compute_done_event` & pinned slot's `pinned_free_event`
   (2) In-place CPU copy into `cpu_pinned[slot]` -> `gpu_arena[slot].copy_(..., non_blocking=True)` on `copy_stream`
   (3) Record `h2d_done_event` & `pinned_free_event` on `copy_stream`
   (4) `compute_stream.wait_event(h2d_done_event)`, bind zero-copy GPU arena views onto block, compute, record `compute_done_event`!
4. Phase-3 Ready: Accepts an optional `skip_controller` callback right after probe blocks (Block 0..1)
   so skipped cold blocks NEVER enter `copy_stream` (Skip-Before-Transfer!).
"""
from __future__ import annotations

import dataclasses
import gc
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from runtime_v2.vram_budget import PartitionPlan

ALIGN_BYTES = 16


def _align_up(n: int, align: int = ALIGN_BYTES) -> int:
    return ((n + align - 1) // align) * align


def _tensor_as_u8_view(t: torch.Tensor) -> torch.Tensor:
    tc = t.detach().contiguous()
    if tc.numel() == 0:
        return torch.empty(0, dtype=torch.uint8, device=tc.device)
    # Reinterpret raw storage bytes safely for ALL dtypes (including BF16 & FP8 E4M3!)
    return tc.view(torch.uint8).reshape(-1)


@dataclass
class TensorSlotDesc:
    module: nn.Module
    attr_name: str
    is_param: bool
    offset: int
    nbytes: int
    dtype: torch.dtype
    shape: Tuple[int, ...]


@dataclass
class PackedColdBlock:
    block_idx: int
    cpu_blob: torch.Tensor               # Single contiguous PLAIN UNPINNED CPU uint8 tensor
    total_bytes: int
    descs: List[TensorSlotDesc]
    slot_views: Tuple[List[torch.Tensor], List[torch.Tensor]]  # Pre-built zero-copy views for Slot 0 & Slot 1!


class DualStreamAsyncStreamer:
    """Zero-allocation Ping-Pong H2D streamer for LTXModel.transformer_blocks."""

    def __init__(self, x0_model: nn.Module, plan: PartitionPlan, device: str = "cuda:0") -> None:
        self.x0_model = x0_model
        self.vel_model = getattr(x0_model, "velocity_model", x0_model)
        self.plan = plan
        self.device = torch.device(device)

        self.hot_set = set(plan.hot_blocks)
        self.cold_set = set(plan.cold_blocks)
        self.cold_packed: Dict[int, PackedColdBlock] = {}

        self.slot_bytes = int(plan.ping_pong_slot_mib) * 1024 * 1024
        self.cpu_pinned_slots: List[torch.Tensor] = []
        self.gpu_slots: List[torch.Tensor] = []

        self.copy_stream: Optional[torch.cuda.Stream] = None
        self.slot_compute_done: List[torch.cuda.Event] = []
        self.slot_h2d_done: List[torch.cuda.Event] = []
        self.slot_pinned_free: List[torch.cuda.Event] = []

        # Telemetry counters (for Phase 2/3 PCIe bandwidth accounting)
        self.total_h2d_bytes: int = 0
        self.total_h2d_saved_bytes: int = 0
        self.total_cold_block_transfers: int = 0
        self.total_cold_blocks_skipped: int = 0
        self.commander: Optional[Any] = None
        self.last_step_stats: Dict[str, Any] = {}
        self._installed = False
        self._orig_process_blocks = None

    def _collect_block_leaves(self, block: nn.Module) -> List[Tuple[nn.Module, str, bool, torch.Tensor]]:
        leaves: List[Tuple[nn.Module, str, bool, torch.Tensor]] = []
        for sub_mod in block.modules():
            for pname, p in list(sub_mod._parameters.items()):
                if p is not None and p.numel() > 0:
                    leaves.append((sub_mod, pname, True, p.detach()))
            for bname, b in list(sub_mod._buffers.items()):
                if b is not None and b.numel() > 0:
                    leaves.append((sub_mod, bname, False, b.detach()))
        return leaves

    def setup(self) -> Dict[str, Any]:
        """Move hot pool to GPU, pack cold blocks into single unpinned CPU blobs, pre-allocate Ping-Pong arenas."""
        # 1. Move non-block modules (patchify, proj_out, adaln_single, av_ca_*, scale_shift_table, etc.) to GPU
        for name, child in self.vel_model.named_children():
            if name == "transformer_blocks":
                continue
            child.to(self.device)
        for pname, p in list(self.vel_model._parameters.items()):
            if p is not None:
                self.vel_model._parameters[pname] = nn.Parameter(p.detach().to(self.device), requires_grad=False)
        for bname, b in list(self.vel_model._buffers.items()):
            if b is not None:
                self.vel_model._buffers[bname] = b.detach().to(self.device)

        # 2. Move Hot blocks permanently to GPU
        for b_idx in self.plan.hot_blocks:
            self.vel_model.transformer_blocks[b_idx].to(self.device)

        # 3. Allocate static Ping-Pong buffers ONCE (only if cold_blocks is non-empty)
        if self.plan.cold_blocks:
            self.cpu_pinned_slots = [
                torch.empty(self.slot_bytes, dtype=torch.uint8, pin_memory=True) for _ in range(2)
            ]
            self.gpu_slots = [
                torch.empty(self.slot_bytes, dtype=torch.uint8, device=self.device) for _ in range(2)
            ]
            self.copy_stream = torch.cuda.Stream(device=self.device)
            self.slot_compute_done = [torch.cuda.Event() for _ in range(2)]
            self.slot_h2d_done = [torch.cuda.Event() for _ in range(2)]
            self.slot_pinned_free = [torch.cuda.Event() for _ in range(2)]
            # Mark both slots initially free/ready
            cur_stream = torch.cuda.current_stream(self.device)
            for s in range(2):
                self.slot_compute_done[s].record(cur_stream)
                self.slot_pinned_free[s].record(cur_stream)

            # 4. Pack each cold block into ONE contiguous plain unpinned CPU uint8 blob + pre-build GPU views!
            for b_idx in self.plan.cold_blocks:
                blk = self.vel_model.transformer_blocks[b_idx]
                leaves = self._collect_block_leaves(blk)
                offset = 0
                descs: List[TensorSlotDesc] = []
                for mod, attr, is_p, t in leaves:
                    nbytes = int(t.numel() * t.element_size())
                    off = _align_up(offset, ALIGN_BYTES)
                    descs.append(TensorSlotDesc(mod, attr, is_p, off, nbytes, t.dtype, tuple(t.shape)))
                    offset = off + nbytes

                total_b = _align_up(offset, ALIGN_BYTES)
                if total_b > self.slot_bytes:
                    raise RuntimeError(
                        f"Cold block {b_idx} packed size ({total_b / 1024**2:.2f} MiB) exceeds "
                        f"Ping-Pong slot ({self.slot_bytes / 1024**2:.2f} MiB)!"
                    )

                cpu_blob = torch.empty(total_b, dtype=torch.uint8, pin_memory=False)
                for (mod, attr, is_p, t), d in zip(leaves, descs):
                    raw_u8 = _tensor_as_u8_view(t)
                    cpu_blob[d.offset : d.offset + d.nbytes].copy_(raw_u8)
                    # Immediately release original loose CPU tensor (ZERO duplicate RAM!)
                    empty_placeholder = torch.empty(0, dtype=d.dtype)
                    if is_p:
                        mod._parameters[attr] = nn.Parameter(empty_placeholder, requires_grad=False)
                    else:
                        mod._buffers[attr] = empty_placeholder

                # Immediately release loose CPU tensors for this block before moving to next block
                del leaves
                # Pre-build zero-copy GPU tensor views into Slot 0 & Slot 1 ONCE (0 bytes allocated per step!)
                views_0: List[torch.Tensor] = []
                views_1: List[torch.Tensor] = []
                for d in descs:
                    v0 = self.gpu_slots[0][d.offset : d.offset + d.nbytes].view(d.dtype).view(d.shape)
                    v1 = self.gpu_slots[1][d.offset : d.offset + d.nbytes].view(d.dtype).view(d.shape)
                    views_0.append(nn.Parameter(v0, requires_grad=False) if d.is_param else v0)
                    views_1.append(nn.Parameter(v1, requires_grad=False) if d.is_param else v1)

                self.cold_packed[b_idx] = PackedColdBlock(
                    block_idx=b_idx,
                    cpu_blob=cpu_blob,
                    total_bytes=total_b,
                    descs=descs,
                    slot_views=(views_0, views_1),
                )

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Install our deterministic streaming block loop onto velocity_model (zero vendor edits!)
        self._orig_process_blocks = self.vel_model._process_transformer_blocks
        self.vel_model._process_transformer_blocks = self._process_transformer_blocks_streaming
        self._installed = True

        return {
            "hot_blocks_count": len(self.plan.hot_blocks),
            "cold_blocks_count": len(self.plan.cold_blocks),
            "pinned_ring_mib": round((2 * self.slot_bytes) / (1024 ** 2), 1) if self.plan.cold_blocks else 0.0,
            "gpu_pingpong_mib": round((2 * self.slot_bytes) / (1024 ** 2), 1) if self.plan.cold_blocks else 0.0,
            "cold_pool_cpu_gib": round(sum(p.total_bytes for p in self.cold_packed.values()) / (1024 ** 3), 3),
            "gpu_alloc_after_setup_gib": round(torch.cuda.memory_allocated(self.device) / (1024 ** 3), 3),
        }

    def _bind_slot_views(self, packed: PackedColdBlock, slot_id: int) -> None:
        views = packed.slot_views[slot_id]
        for d, v in zip(packed.descs, views):
            if d.is_param:
                d.module._parameters[d.attr_name] = v  # type: ignore[assignment]
            else:
                d.module._buffers[d.attr_name] = v

    def _enqueue_prefetch(self, block_idx: int, slot_id: int) -> None:
        """Steps 1-3 of strict 4-step CUDA Event sync: wait -> in-place copy -> record h2d_done."""
        assert self.copy_stream is not None
        packed = self.cold_packed[block_idx]
        n = packed.total_bytes

        # Wait until previous DMA from cpu_pinned_slots[slot_id] has finished before CPU overwrites it
        self.slot_pinned_free[slot_id].synchronize()
        # In-place CPU copy from unpinned compact blob -> static pinned ring buffer (0 allocation!)
        self.cpu_pinned_slots[slot_id][:n].copy_(packed.cpu_blob)

        with torch.cuda.stream(self.copy_stream):
            # Step 1: GPU copy_stream waits until compute_stream finishes reading gpu_slots[slot_id]
            self.copy_stream.wait_event(self.slot_compute_done[slot_id])
            # Step 2: Single coalesced non-blocking H2D DMA directly into static GPU slot (0 allocation!)
            self.gpu_slots[slot_id][:n].copy_(self.cpu_pinned_slots[slot_id][:n], non_blocking=True)
            # Step 3: Record both pinned_free & h2d_done events on copy_stream
            self.slot_pinned_free[slot_id].record(self.copy_stream)
            self.slot_h2d_done[slot_id].record(self.copy_stream)

        self.total_h2d_bytes += n
        self.total_cold_block_transfers += 1

    def _process_transformer_blocks_streaming(
        self,
        video,
        audio,
        perturbations,
    ):
        """Deterministic dual-stream Ping-Pong block execution with Phase 3 Lookahead Skip-Before-Transfer."""
        blocks = self.vel_model.transformer_blocks
        n_blocks = len(blocks)
        commander = self.commander
        step_t0 = time.perf_counter()
        h2d_before = self.total_h2d_bytes

        # Fast path when ALL 48 blocks fit in Hot VRAM (no cold pool)
        if not self.cold_packed and commander is None:
            for blk in blocks:
                video, audio = blk(video=video, audio=audio, perturbations=perturbations)
            return video, audio

        compute_stream = torch.cuda.current_stream(self.device)
        cold_order = [b for b in range(n_blocks) if b in self.cold_set]
        cold_pos_map = {b: i for i, b in enumerate(cold_order)}
        prefetched_up_to = -1

        def _maybe_prefetch_next(cur_cold_pos: int, active_cold_list: List[int]) -> None:
            nonlocal prefetched_up_to
            nxt = cur_cold_pos + 1
            if nxt < len(active_cold_list) and nxt > prefetched_up_to:
                nxt_blk = active_cold_list[nxt]
                nxt_slot = nxt & 1
                self._enqueue_prefetch(nxt_blk, nxt_slot)
                prefetched_up_to = nxt

        # Pre-seed the very first cold block immediately ONLY when no Phase 3 Lookahead Commander is attached
        if commander is None and cold_order:
            self._enqueue_prefetch(cold_order[0], 0)
            prefetched_up_to = 0

        # Per-step Lookahead plan state (populated right after Hot Probe Block 1, BEFORE any cold H2D!)
        step_plan = None
        probe_feats = None
        skip_by_start: Dict[int, Any] = {}
        skip_set: set[int] = set()
        rec_by_start: Dict[int, Any] = {}
        rec_by_end: Dict[int, Any] = {}
        rec_snaps: Dict[str, Tuple[torch.Tensor, Optional[torch.Tensor]]] = {}
        step_saved_bytes = 0
        step_skipped_cold = 0

        for idx in range(n_blocks):
            # 1. Handle skipped segment via bounded SegmentDeltaCache (0 H2D, 0 GPU block compute!)
            if idx in skip_by_start:
                seg = skip_by_start[idx]
                v_new, a_new = commander.cache.apply_delta(
                    seg, video.x, audio.x if (audio is not None and audio.x is not None) else None
                )
                video = dataclasses.replace(video, x=v_new)
                if audio is not None and a_new is not None:
                    audio = dataclasses.replace(audio, x=a_new)
                continue
            if idx in skip_set:
                continue

            # 2. Capture pre-segment input snapshot if this segment is marked for delta recording
            if idx in rec_by_start:
                seg = rec_by_start[idx]
                commander.cache.evict_segment(seg.seg_id)
                rec_snaps[seg.seg_id] = (
                    video.x.detach().clone(),
                    audio.x.detach().clone() if (audio is not None and audio.x is not None) else None,
                )

            blk = blocks[idx]
            if idx in self.hot_set or not self.cold_packed:
                video, audio = blk(video=video, audio=audio, perturbations=perturbations)
                # Lookahead decision point right after Hot Probe Block 1 — BEFORE any cold block enters copy_stream!
                if commander is not None and idx == 1:
                    probe_feats = commander.extract_probe_features(video, audio)
                    step_plan = commander.decide(probe_feats)
                    skip_by_start = {s.start_block: s for s in step_plan.skip_segments}
                    skip_set = step_plan.skipped_block_set()
                    rec_by_start = {s.start_block: s for s in step_plan.record_segments}
                    rec_by_end = {s.end_block: s for s in step_plan.record_segments}
                    if skip_set and self.cold_packed:
                        step_skipped_cold = sum(1 for b in skip_set if b in self.cold_packed)
                        step_saved_bytes = sum(self.cold_packed[b].total_bytes for b in skip_set if b in self.cold_packed)
                        self.total_cold_blocks_skipped += step_skipped_cold
                        self.total_h2d_saved_bytes += step_saved_bytes
                        cold_order = [b for b in cold_order if b not in skip_set]
                        cold_pos_map = {b: i for i, b in enumerate(cold_order)}
                    if cold_order and prefetched_up_to < 0:
                        self._enqueue_prefetch(cold_order[0], 0)
                        prefetched_up_to = 0
            else:
                # Cold block execution (only active non-skipped cold blocks ever reach here!)
                cpos = cold_pos_map[idx]
                slot_id = cpos & 1
                if cpos > prefetched_up_to:
                    self._enqueue_prefetch(idx, slot_id)
                    prefetched_up_to = cpos

                # Step 4: compute_stream waits ONLY for this slot's H2D completion event
                compute_stream.wait_event(self.slot_h2d_done[slot_id])
                # Bind pre-built zero-copy GPU arena views onto block (0 allocation!)
                self._bind_slot_views(self.cold_packed[idx], slot_id)
                # Launch NEXT active cold block async H2D prefetch into opposite slot (slot_id ^ 1) while GPU computes!
                _maybe_prefetch_next(cpos, cold_order)
                # Execute block compute on compute_stream
                video, audio = blk(video=video, audio=audio, perturbations=perturbations)
                # Record compute completion so copy_stream knows this GPU slot is safe to overwrite next!
                self.slot_compute_done[slot_id].record(compute_stream)

            # 3. Store aggregated segment delta right after segment's end_block (<= 250 MiB cap!)
            if idx in rec_by_end:
                seg = rec_by_end[idx]
                v_in, a_in = rec_snaps.pop(seg.seg_id)
                dv = video.x.detach() - v_in
                da = (audio.x.detach() - a_in) if (audio is not None and audio.x is not None and a_in is not None) else None
                commander.cache.store_delta(
                    seg.seg_id,
                    dv,
                    da,
                    step_idx=commander._cur_step_idx,
                    keep_prev_for_taylor=seg.use_taylor,
                )
                del v_in, a_in, dv, da

        if commander is not None and probe_feats is not None and step_plan is not None:
            torch.cuda.synchronize(self.device)
            self.last_step_stats = {
                "features": probe_feats,
                "plan": step_plan,
                "skipped_blocks": sorted(skip_set),
                "skipped_cold_count": step_skipped_cold,
                "step_elapsed_ms": round((time.perf_counter() - step_t0) * 1000.0, 2),
                "pcie_bytes_transferred": int(self.total_h2d_bytes - h2d_before),
                "pcie_bytes_saved": int(step_saved_bytes),
                "cache_vram_mib": commander.cache.current_mib,
            }

        return video, audio

    def teardown(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        if self._installed and self._orig_process_blocks is not None:
            self.vel_model._process_transformer_blocks = self._orig_process_blocks
            self._installed = False
        self.cold_packed.clear()
        self.gpu_slots.clear()
        self.cpu_pinned_slots.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
