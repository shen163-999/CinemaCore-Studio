# -*- coding: utf-8 -*-
"""Zero-Overhead SQLite + JSONL Telemetry Logger for Phase 3 Dynamic Commander.

Logs every denoising step's probe features, skip mask, latency, PCIe bytes saved,
and SegmentDeltaCache VRAM footprint so `train_commander.py` can train a custom
< 2 MB / < 0.5 ms Micro-Commander offline.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_SQLITE_PATH = Path(__file__).resolve().parents[1] / "telemetry" / "commander_telemetry.sqlite"

_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS step_telemetry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc REAL NOT NULL,
    run_id TEXT NOT NULL,
    scene_id TEXT NOT NULL,
    vram_profile TEXT NOT NULL,
    commander_type TEXT NOT NULL,
    preset TEXT NOT NULL,
    stage TEXT NOT NULL,
    step_idx INTEGER NOT NULL,
    total_steps INTEGER NOT NULL,
    sigma REAL NOT NULL,
    step_progress REAL NOT NULL,
    probe_v_rel_delta REAL NOT NULL,
    probe_a_rel_delta REAL NOT NULL,
    motion_intensity REAL NOT NULL,
    hf_complexity REAL NOT NULL,
    probe_v_norm REAL NOT NULL,
    probe_a_norm REAL NOT NULL,
    action_name TEXT NOT NULL,
    skip_mask TEXT NOT NULL,
    skipped_blocks_count INTEGER NOT NULL,
    skipped_cold_count INTEGER NOT NULL,
    step_elapsed_ms REAL NOT NULL,
    decision_overhead_ms REAL NOT NULL,
    pcie_bytes_transferred INTEGER NOT NULL,
    pcie_bytes_saved INTEGER NOT NULL,
    cache_vram_mib REAL NOT NULL,
    reason TEXT NOT NULL
);
"""


class CommanderTelemetryLogger:
    """In-memory buffered step logger flushed once at pass/run end (zero hot-loop disk I/O!)."""

    def __init__(
        self,
        *,
        run_id: str,
        scene_id: str,
        vram_profile: str,
        commander_type: str,
        preset: str,
        jsonl_path: Optional[Path] = None,
        sqlite_path: Optional[Path] = DEFAULT_SQLITE_PATH,
    ) -> None:
        self.run_id = str(run_id)
        self.scene_id = str(scene_id)
        self.vram_profile = str(vram_profile)
        self.commander_type = str(commander_type)
        self.preset = str(preset)
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        self.sqlite_path = Path(sqlite_path) if sqlite_path else None
        self.records: List[Dict[str, Any]] = []

    def record_step(
        self,
        *,
        stage: str,
        step_idx: int,
        total_steps: int,
        sigma: float,
        step_progress: float,
        probe_v_rel_delta: float,
        probe_a_rel_delta: float,
        motion_intensity: float,
        hf_complexity: float,
        probe_v_norm: float,
        probe_a_norm: float,
        action_name: str,
        skipped_blocks: List[int],
        skipped_cold_count: int,
        step_elapsed_ms: float,
        decision_overhead_ms: float,
        pcie_bytes_transferred: int,
        pcie_bytes_saved: int,
        cache_vram_mib: float,
        reason: str = "",
        num_blocks: int = 48,
    ) -> None:
        skip_set = set(skipped_blocks)
        mask_str = "".join("1" if i in skip_set else "0" for i in range(num_blocks))
        self.records.append(
            {
                "ts_utc": round(time.time(), 3),
                "run_id": self.run_id,
                "scene_id": self.scene_id,
                "vram_profile": self.vram_profile,
                "commander_type": self.commander_type,
                "preset": self.preset,
                "stage": stage,
                "step_idx": int(step_idx),
                "total_steps": int(total_steps),
                "sigma": round(float(sigma), 6),
                "step_progress": round(float(step_progress), 4),
                "probe_v_rel_delta": round(float(probe_v_rel_delta), 6),
                "probe_a_rel_delta": round(float(probe_a_rel_delta), 6),
                "motion_intensity": round(float(motion_intensity), 6),
                "hf_complexity": round(float(hf_complexity), 6),
                "probe_v_norm": round(float(probe_v_norm), 3),
                "probe_a_norm": round(float(probe_a_norm), 3),
                "action_name": str(action_name),
                "skip_mask": mask_str,
                "skipped_blocks_count": len(skip_set),
                "skipped_cold_count": int(skipped_cold_count),
                "step_elapsed_ms": round(float(step_elapsed_ms), 2),
                "decision_overhead_ms": round(float(decision_overhead_ms), 4),
                "pcie_bytes_transferred": int(pcie_bytes_transferred),
                "pcie_bytes_saved": int(pcie_bytes_saved),
                "cache_vram_mib": round(float(cache_vram_mib), 2),
                "reason": str(reason),
            }
        )

    def flush(self) -> Dict[str, Any]:
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.jsonl_path, "w", encoding="utf-8") as f:
                for rec in self.records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if self.sqlite_path is not None and self.records:
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            con = sqlite3.connect(str(self.sqlite_path), timeout=30.0)
            try:
                con.execute(_CREATE_SQL)
                cols = list(self.records[0].keys())
                placeholders = ",".join("?" for _ in cols)
                con.executemany(
                    f"INSERT INTO step_telemetry ({','.join(cols)}) VALUES ({placeholders})",
                    [tuple(r[c] for c in cols) for r in self.records],
                )
                con.commit()
            finally:
                con.close()

        tot_xfer = sum(r["pcie_bytes_transferred"] for r in self.records)
        tot_saved = sum(r["pcie_bytes_saved"] for r in self.records)
        tot_pot = tot_xfer + tot_saved
        return {
            "logged_steps": len(self.records),
            "total_skipped_blocks": sum(r["skipped_blocks_count"] for r in self.records),
            "total_skipped_cold_blocks": sum(r["skipped_cold_count"] for r in self.records),
            "pcie_transferred_gib": round(tot_xfer / (1024 ** 3), 3),
            "pcie_saved_gib": round(tot_saved / (1024 ** 3), 3),
            "pcie_reduction_pct": round((100.0 * tot_saved / tot_pot) if tot_pot > 0 else 0.0, 2),
            "avg_decision_overhead_ms": round(
                sum(r["decision_overhead_ms"] for r in self.records) / max(1, len(self.records)), 4
            ),
            "peak_cache_vram_mib": round(max((r["cache_vram_mib"] for r in self.records), default=0.0), 2),
            "jsonl_path": str(self.jsonl_path) if self.jsonl_path else None,
            "sqlite_path": str(self.sqlite_path) if self.sqlite_path else None,
        }
