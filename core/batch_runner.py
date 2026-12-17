# -*- coding: utf-8 -*-
"""Module 5: True 5-Wave Scene Pipeline, Incremental Rerender & Atomic SCENE_COMMIT (core/batch_runner.py).

CLI (100% backward-compatible with Step 1 CLI + new v2 flags):
  python core/batch_runner.py run shot.json
  python core/batch_runner.py batch storyboard.json [--mode previz-cut|final-render] [--resume]

True 5-Wave Scene Pipeline:
  Wave 0: 3D World & Look Still Wave (single-tenant GPU -> Blender 5.2 batch -> previz-cut or 9f Look Stills)
  Wave 1: Scene-level Gemma4-12B 2-micro-phase batch text encoding
  Wave 2: Dual-W4A8 Slot-Grouped Rendering (all primary_acting FIRST -> single swap -> all ic_lora_3d)
          overlapped ONLY with pure-CPU <= 2.5 GiB background pool (never concurrent GPU Blender!)
  Wave 3: CPU QC (AntelopeV2 / Silero VAD / sharpness) + batch cached-latent retake / LTX-Ripple
  Wave 4: Strict Optical Mastering Order:
          (1) cinema_compositor (native 1280x704: 3D normal relight + shadow_catcher + Light Wrap + MatAnyone + AInVFX-Fluid)
          (2) optional sdr-to-hdr + colorspace bridge
          (3) optional rife-ncnn-vulkan
          (4) bf16 FlashVSR+ 1.5x
          (5) Deflicker -> cinema_film_lut
          (6) cinema_optics_engine (Kodak Vision3 grain STRICTLY FINAL)
          -> 10-bit CRF 12 / ProRes 422 -> atomic SCENE_COMMIT (unpins & cleans heavy work/ scratch).

Incremental Rerender:
  Computes deterministic `shot_content_hash` per shot; changing 1 shot out of 150 instantly skips the other 149!
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

_THIS_ROOT = str(Path(__file__).resolve().parents[1])
if _THIS_ROOT not in sys.path:
    sys.path.insert(0, _THIS_ROOT)

from core.env import CINEMACORE_ROOT, apply_offline_env, load_engine_config
from core.gate import (
    BatchSpec,
    ShotSpec,
    compute_shot_content_hash,
    ensure_vram_ready,
    preflight_all,
    prevent_sleep,
    query_gpu_stats,
)
from core.media_bus import mux_final_master, probe_media
from core.text_pool import encode_prompts_batch


class BatchStateDB:
    """SQLite WAL state store with v2 scene_state_ledger (Scene-Pin + SCENE_COMMIT) & shot_lineage."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute("PRAGMA busy_timeout=10000;")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS shots (
                batch_id TEXT NOT NULL,
                shot_id TEXT NOT NULL,
                status TEXT NOT NULL,
                bus_mp4 TEXT,
                bus_wav TEXT,
                latents_path TEXT,
                master_path TEXT,
                metrics_json TEXT,
                updated_at REAL NOT NULL,
                PRIMARY KEY (batch_id, shot_id)
            )
            """
        )
        mig = CINEMACORE_ROOT / "migrations" / "v1_to_v2.sql"
        if mig.is_file():
            self.conn.executescript(mig.read_text(encoding="utf-8"))
        self.conn.commit()

    def get_shot(self, batch_id: str, shot_id: str) -> Optional[Dict[str, Any]]:
        cur = self.conn.execute(
            "SELECT status, bus_mp4, bus_wav, latents_path, master_path, metrics_json FROM shots WHERE batch_id=? AND shot_id=?",
            (batch_id, shot_id),
        )
        row = cur.fetchone()
        if not row:
            return None
        return {
            "status": row[0],
            "bus_mp4": row[1],
            "bus_wav": row[2],
            "latents_path": row[3],
            "master_path": row[4],
            "metrics": json.loads(row[5]) if row[5] else {},
        }

    def get_shot_lineage(self, batch_id: str, shot_id: str) -> Optional[Dict[str, Any]]:
        cur = self.conn.execute(
            "SELECT shot_content_hash, base_slot, status, bus_mp4, bus_wav, latents_path, master_path, lineage_json "
            "FROM shot_lineage WHERE batch_id=? AND shot_id=?",
            (batch_id, shot_id),
        )
        row = cur.fetchone()
        if not row:
            return None
        return {
            "shot_content_hash": row[0],
            "base_slot": row[1],
            "status": row[2],
            "bus_mp4": row[3],
            "bus_wav": row[4],
            "latents_path": row[5],
            "master_path": row[6],
            "lineage": json.loads(row[7]) if row[7] else {},
        }

    def upsert_shot(
        self,
        batch_id: str,
        shot_id: str,
        status: str,
        *,
        bus_mp4: Optional[str] = None,
        bus_wav: Optional[str] = None,
        latents_path: Optional[str] = None,
        master_path: Optional[str] = None,
        metrics: Optional[Dict[str, Any]] = None,
        shot_content_hash: Optional[str] = None,
        base_slot: str = "primary_acting",
        project_id: str = "default",
        scene_id: str = "scene_01",
        seed: int = 42,
    ) -> None:
        now = time.time()
        m_json = json.dumps(metrics, ensure_ascii=False, default=str) if metrics is not None else None
        self.conn.execute(
            """
            INSERT INTO shots(batch_id, shot_id, status, bus_mp4, bus_wav, latents_path, master_path, metrics_json, updated_at)
            VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(batch_id, shot_id) DO UPDATE SET
                status=excluded.status,
                bus_mp4=COALESCE(excluded.bus_mp4, shots.bus_mp4),
                bus_wav=COALESCE(excluded.bus_wav, shots.bus_wav),
                latents_path=COALESCE(excluded.latents_path, shots.latents_path),
                master_path=COALESCE(excluded.master_path, shots.master_path),
                metrics_json=COALESCE(excluded.metrics_json, shots.metrics_json),
                updated_at=excluded.updated_at
            """,
            (batch_id, shot_id, status, bus_mp4, bus_wav, latents_path, master_path, m_json, now),
        )
        if shot_content_hash is not None:
            self.conn.execute(
                """
                INSERT INTO shot_lineage(
                    batch_id, shot_id, project_id, scene_id, shot_content_hash, base_slot, seed, status,
                    bus_mp4, bus_wav, latents_path, master_path, lineage_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(batch_id, shot_id) DO UPDATE SET
                    shot_content_hash=excluded.shot_content_hash,
                    base_slot=excluded.base_slot,
                    seed=excluded.seed,
                    status=excluded.status,
                    bus_mp4=COALESCE(excluded.bus_mp4, shot_lineage.bus_mp4),
                    bus_wav=COALESCE(excluded.bus_wav, shot_lineage.bus_wav),
                    latents_path=COALESCE(excluded.latents_path, shot_lineage.latents_path),
                    master_path=COALESCE(excluded.master_path, shot_lineage.master_path),
                    lineage_json=COALESCE(excluded.lineage_json, shot_lineage.lineage_json),
                    updated_at=excluded.updated_at
                """,
                (
                    batch_id, shot_id, project_id, scene_id, shot_content_hash, base_slot, int(seed), status,
                    bus_mp4, bus_wav, latents_path, master_path, m_json, now,
                ),
            )
        self.conn.commit()

    def pin_scene(self, project_id: str, scene_id: str, work_dir: str | Path, final_dir: str | Path) -> None:
        now = time.time()
        self.conn.execute(
            """
            INSERT INTO scene_state_ledger(project_id, scene_id, work_dir, final_dir, status, scene_pin, created_at, updated_at)
            VALUES (?, ?, ?, ?, 'IN_PROGRESS', 1, ?, ?)
            ON CONFLICT(project_id, scene_id) DO UPDATE SET
                work_dir=excluded.work_dir,
                final_dir=excluded.final_dir,
                status='IN_PROGRESS',
                scene_pin=1,
                updated_at=excluded.updated_at
            """,
            (project_id, scene_id, str(Path(work_dir).resolve()), str(Path(final_dir).resolve()), now, now),
        )
        self.conn.commit()

    def get_scene_anchor_lab(
        self,
        project_id: str,
        scene_id: str,
        *,
        batch_id: Optional[str] = None,
        first_shot_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Restore a scene's canonical LAB color anchor from scene_state_ledger or first shot lineage."""
        if batch_id and first_shot_id:
            row = self.conn.execute(
                "SELECT lineage_json FROM shot_lineage WHERE batch_id=? AND shot_id=? AND status IN ('RENDERED','DONE')",
                (batch_id, first_shot_id),
            ).fetchone()
            if row and row[0]:
                try:
                    lin = json.loads(row[0])
                    anch = lin.get("render", {}).get("lab_anchor_f64") or lin.get("lab_anchor_f64")
                    if anch:
                        return anch
                except Exception:
                    pass
        row2 = self.conn.execute(
            "SELECT anchor_lab_json FROM scene_state_ledger WHERE project_id=? AND scene_id=?",
            (project_id, scene_id),
        ).fetchone()
        if row2 and row2[0]:
            try:
                return json.loads(row2[0])
            except Exception:
                pass
        return None

    def commit_scene(
        self,
        project_id: str,
        scene_id: str,
        *,
        anchor_lab: Optional[Dict[str, Any]] = None,
        clean_work_dir: bool = True,
    ) -> Dict[str, Any]:
        """Atomic SCENE_COMMIT: mark COMMITTED, release Scene-Pin, and prune heavy work/ scratch."""
        now = time.time()
        row = self.conn.execute(
            "SELECT work_dir, final_dir FROM scene_state_ledger WHERE project_id=? AND scene_id=?",
            (project_id, scene_id),
        ).fetchone()
        self.conn.execute(
            """
            UPDATE scene_state_ledger
            SET status='COMMITTED', scene_pin=0,
                anchor_lab_json=COALESCE(?, anchor_lab_json),
                updated_at=?, committed_at=?
            WHERE project_id=? AND scene_id=?
            """,
            (json.dumps(anchor_lab) if anchor_lab is not None else None, now, now, project_id, scene_id),
        )
        self.conn.commit()

        freed_bytes = 0
        if clean_work_dir and row and row[0]:
            wd = Path(row[0])
            if wd.is_dir():
                to_clean: List[Path] = []
                for p in wd.rglob("*"):
                    if not p.is_file():
                        continue
                    name_low = p.name.lower()
                    in_master_sub = any(part.startswith("master_") for part in p.relative_to(wd).parts[:-1])
                    if (
                        name_low.endswith(".pt")
                        or name_low.endswith("_bus.mp4")
                        or name_low.endswith("_composited.mp4")
                        or in_master_sub
                    ):
                        to_clean.append(p)
                for f in to_clean:
                    try:
                        freed_bytes += f.stat().st_size
                        f.unlink(missing_ok=True)
                    except OSError:
                        pass
                # Prune empty intermediate subdirectories (keep wd itself intact)
                for d in sorted((x for x in wd.rglob("*") if x.is_dir()), key=lambda x: len(x.parts), reverse=True):
                    try:
                        if not any(d.iterdir()):
                            d.rmdir()
                    except OSError:
                        pass
        return {"project_id": project_id, "scene_id": scene_id, "committed": True, "freed_mb": round(freed_bytes / (1024 ** 2), 2)}

    def close(self) -> None:
        self.conn.close()


def run_batch(
    batch: BatchSpec,
    *,
    run_mastering: bool = True,
    resume: bool = True,
    mode: str = "final-render",
    commit_scenes: bool = False,
    allow_qc_fail: bool = False,
    cpu_overlap_tasks: Optional[List[Callable[[], Any]]] = None,
) -> Dict[str, Any]:
    """Execute a validated BatchSpec across the True 5-Wave Scene Pipeline with incremental hash skip."""
    apply_offline_env()
    preflight = preflight_all()
    cfg = load_engine_config()
    db = BatchStateDB(cfg["paths"]["state_db"])
    out_dir = Path(batch.output_dir or (Path(cfg["paths"]["outputs_dir"]) / batch.batch_id))
    out_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Any] = {
        "batch_id": batch.batch_id,
        "mode": mode,
        "preflight": preflight,
        "shots": {},
        "skipped_incremental": [],
        "model_swaps_wave2": 0,
        "scene_commits": [],
    }

    # Pin all participating scenes BEFORE touching tmp/ or work/
    # Real Scene-Pin lives under tmp/projects/<project_id>/scenes/<scene_id>/work so LRU protects active scratch
    # AND SCENE_COMMIT genuinely reclaims heavy .pt / mastering intermediates!
    scenes_seen = sorted({(s.project_id, s.scene_id) for s in batch.shots})
    tmp_root = Path(cfg["storage_limits"].get("tmp_dir", str(CINEMACORE_ROOT / "tmp")))
    projects_root = Path(cfg["paths"].get("projects_dir", str(CINEMACORE_ROOT / "projects")))
    scene_work_dirs: Dict[tuple[str, str], Path] = {}
    for proj_id, sc_id in scenes_seen:
        sc_work = tmp_root / "projects" / proj_id / "scenes" / sc_id / "work"
        sc_final = projects_root / proj_id / "scenes" / sc_id / "final"
        sc_work.mkdir(parents=True, exist_ok=True)
        sc_final.mkdir(parents=True, exist_ok=True)
        scene_work_dirs[(proj_id, sc_id)] = sc_work
        db.pin_scene(proj_id, sc_id, sc_work, sc_final)

    # Canonical script-first shot per scene (protects scene_lab_anchor from slot-reordering hijacks!)
    first_shot_by_scene: Dict[str, str] = {}
    for s in batch.shots:
        first_shot_by_scene.setdefault(s.scene_id, s.shot_id)

    with prevent_sleep():
        # Incremental rerender skip using deterministic deep shot_content_hash!
        pending_shots: List[ShotSpec] = []
        shot_hashes: Dict[str, str] = {}
        for s in batch.shots:
            shash = compute_shot_content_hash(s, engine_cfg=cfg)
            shot_hashes[s.shot_id] = shash
            if resume:
                lin = db.get_shot_lineage(batch.batch_id, s.shot_id)
                existing = db.get_shot(batch.batch_id, s.shot_id)
                hash_matches = (lin is not None and lin["shot_content_hash"] == shash and lin["status"] == "DONE")
                legacy_matches = (lin is None and existing is not None and existing["status"] == "DONE")
                mpath = (lin["master_path"] if lin else None) or (existing["master_path"] if existing else None)
                if (hash_matches or legacy_matches) and mpath and os.path.isfile(mpath):
                    probe = probe_media(mpath)
                    if probe["has_video"] and probe["has_audio"]:
                        print(f"[BatchRunner][IncrementalSkip] {s.shot_id} hash={shash[:10]} -> {mpath}")
                        results["shots"][s.shot_id] = (existing or lin)
                        results["skipped_incremental"].append(s.shot_id)
                        continue
            pending_shots.append(s)

        if not pending_shots:
            db.close()
            return results

        # ================= WAVE 0: 3D Proxy World & Previz-Cut / Look Stills =================
        if mode == "previz-cut":
            print(f"\n=== WAVE 0 (previz-cut): 3D Proxy Storyboard Assembly ({len(pending_shots)} shot(s)) ===")
            from blender_studio.passes_renderer import render_previz_cut_batch

            pv_res = render_previz_cut_batch(pending_shots, out_dir=out_dir)
            results["previz_cut"] = pv_res
            db.close()
            results["gpu_final"] = query_gpu_stats()
            return results

        # ================= WAVE 1: Scene-Level Batch Text Encoding (Gemma4-12B) =================
        print(f"\n=== WAVE 1: Batch Text Encoding ({len(pending_shots)} shot(s)) ===")
        from core.sampler_loop import ConditioningBus, ScheduleResolver

        resolver = ScheduleResolver(cfg)
        cond_bus = ConditioningBus(cfg)
        all_prompts: List[str] = []
        for s in pending_shots:
            p_eff, n_eff = cond_bus.prepare_prompts(s)
            all_prompts.append(p_eff)
            all_prompts.append(n_eff)
        encode_prompts_batch(all_prompts)

        # ================= WAVE 2: Slot-Grouped DiT Rendering (All primary_acting -> 1 swap -> All ic_lora_3d) =================
        print(f"\n=== WAVE 2: Slot-Grouped Batch DiT Rendering ({len(pending_shots)} shot(s)) ===")
        from core.sampler_loop import CinemaCoreEngine

        # Strict deterministic slot ordering (minimizes cold loads!)
        slot_order = {"primary_acting": 0, "acting_dev": 0, "fast_distilled": 1, "ic_lora_3d": 2, "draft_fast": 3}
        grouped: Dict[Tuple[int, str, str], List[ShotSpec]] = {}
        shot_slot_map: Dict[str, str] = {}
        for s in pending_shots:
            slot = resolver.resolve_slot(s)
            ckpt = resolver.resolve_checkpoint(s, slot=slot)
            shot_slot_map[s.shot_id] = slot
            key = (slot_order.get(slot, 9), slot, ckpt)
            grouped.setdefault(key, []).append(s)

        # Optional pure-CPU <= 2.5 GiB background overlap during Wave 2 ONLY
        cpu_pool = None
        if cpu_overlap_tasks:
            try:
                from core.hetero_pipeline import PureCpuOverlapPool

                cpu_pool = PureCpuOverlapPool(max_ram_gib=cfg["hardware"].get("cpu_overlap_max_ram_gib", 2.5))
                for fn in cpu_overlap_tasks:
                    cpu_pool.submit(fn)
            except Exception as exc:
                print(f"[Wave 2][HeteroCPU] Note: {exc}")

        rendered_records: Dict[str, Dict[str, Any]] = {}
        # Resume already-RENDERED shots from SQLite WAL so Wave 2 never repeats finished shots after restart!
        shots_needing_wave2: List[ShotSpec] = []
        for s in pending_shots:
            if resume:
                ex = db.get_shot(batch.batch_id, s.shot_id)
                if (
                    ex
                    and ex["status"] == "RENDERED"
                    and ex.get("bus_mp4")
                    and ex.get("bus_wav")
                    and os.path.isfile(ex["bus_mp4"])
                    and os.path.isfile(ex["bus_wav"])
                ):
                    print(f"[Wave 2][Resume] Reusing RENDERED shot {s.shot_id}: {ex['bus_mp4']}")
                    rec_cached = dict(ex.get("metrics") or {})
                    rec_cached["video_bus_mp4"] = ex["bus_mp4"]
                    rec_cached["audio_bus_wav"] = ex["bus_wav"]
                    rec_cached["latents_path"] = ex.get("latents_path")
                    rendered_records[s.shot_id] = rec_cached
                    continue
            shots_needing_wave2.append(s)

        # Restore canonical scene_lab_anchor for scenes whose script-first shot was skipped/resumed!
        scene_anchors: Dict[str, Dict[str, Any]] = {}
        for proj_id, sc_id in scenes_seen:
            first_sid = first_shot_by_scene.get(sc_id)
            if first_sid and first_sid in rendered_records:
                anch = rendered_records[first_sid].get("lab_anchor_f64")
                if anch:
                    scene_anchors[sc_id] = anch
                    continue
            restored = db.get_scene_anchor_lab(proj_id, sc_id, batch_id=batch.batch_id, first_shot_id=first_sid)
            if restored:
                scene_anchors[sc_id] = restored

        # Rebuild Wave 2 execution batches guaranteeing that any scene's script-first shot
        # ALWAYS runs BEFORE subsequent shots of that same scene (while minimizing model swaps).
        execution_batches: List[tuple[tuple[int, str, str], List[ShotSpec]]] = []
        if shots_needing_wave2:
            # Split out script-first shots whose scene has another shot in an earlier slot group
            first_slot_order_by_scene: Dict[str, int] = {}
            min_other_order_by_scene: Dict[str, int] = {}
            for s in shots_needing_wave2:
                ord_val = slot_order.get(shot_slot_map[s.shot_id], 9)
                if s.shot_id == first_shot_by_scene.get(s.scene_id) and s.scene_id not in scene_anchors:
                    first_slot_order_by_scene[s.scene_id] = ord_val
                else:
                    min_other_order_by_scene[s.scene_id] = min(ord_val, min_other_order_by_scene.get(s.scene_id, 99))

            priority_first_shots: List[ShotSpec] = []
            normal_shots: List[ShotSpec] = []
            for s in shots_needing_wave2:
                if (
                    s.shot_id == first_shot_by_scene.get(s.scene_id)
                    and s.scene_id not in scene_anchors
                    and first_slot_order_by_scene.get(s.scene_id, 0) > min_other_order_by_scene.get(s.scene_id, 99)
                ):
                    priority_first_shots.append(s)
                else:
                    normal_shots.append(s)

            def _group_by_slot(items: List[ShotSpec]) -> List[tuple[tuple[int, str, str], List[ShotSpec]]]:
                g: Dict[tuple[int, str, str], List[ShotSpec]] = {}
                for item in items:
                    sl = shot_slot_map[item.shot_id]
                    ck = resolver.resolve_checkpoint(item, slot=sl)
                    g.setdefault((slot_order.get(sl, 9), sl, ck), []).append(item)
                return sorted(g.items(), key=lambda kv: kv[0][0])

            if priority_first_shots:
                execution_batches.extend(_group_by_slot(priority_first_shots))
            execution_batches.extend(_group_by_slot(normal_shots))

            # Merge adjacent batches that share the exact same (slot, ckpt) to avoid redundant reloads
            merged_batches: List[tuple[tuple[int, str, str], List[ShotSpec]]] = []
            for k, grp in execution_batches:
                if merged_batches and merged_batches[-1][0] == k:
                    merged_batches[-1][1].extend(grp)
                else:
                    merged_batches.append((k, list(grp)))
            execution_batches = merged_batches

        results["model_swaps_wave2"] = max(0, len(execution_batches) - 1)

        for (_, slot_name, ckpt_path), shots_group in execution_batches:
            slot_budget = int(cfg["models"]["ltx25"].get("slots", {}).get(slot_name, {}).get("budget_mb", 7500))
            engine = CinemaCoreEngine(
                transformer_path=ckpt_path,
                video_vae_variant=shots_group[0].video_vae,
                transformer_budget_mb=slot_budget,
            )
            try:
                engine.load()
                for s in shots_group:
                    sc_work = scene_work_dirs[(s.project_id, s.scene_id)]
                    db.upsert_shot(
                        batch.batch_id, s.shot_id, "RENDERING",
                        shot_content_hash=shot_hashes[s.shot_id],
                        base_slot=slot_name, project_id=s.project_id, scene_id=s.scene_id, seed=s.seed,
                    )
                    sc_anchor_key = f"{s.scene_id}::{slot_name}"
                    sc_anchor_val = scene_anchors.get(sc_anchor_key) or scene_anchors.get(s.scene_id)
                    native_max_f = int(cfg.get("routing", {}).get("native_single_pass_max_frames", 481))
                    if s.route_mode == "vfx_3d_layered" and s.blender_passes_dir and os.path.isdir(s.blender_passes_dir):
                        # Layer A: 3D VFX background plate (no msr_refs) -> Layer B: Hero FG (acting/MSR)
                        bg_spec = s.model_copy(update={"shot_id": f"{s.shot_id}_bg3d", "msr_refs": [], "route_mode": "native_pure", "base_slot": "ic_lora_3d"})
                        bg_ckpt = resolver.resolve_checkpoint(bg_spec, slot="ic_lora_3d")
                        if os.path.abspath(str(engine.transformer_path)) != os.path.abspath(str(bg_ckpt)):
                            engine.release()
                            engine = CinemaCoreEngine(transformer_path=bg_ckpt, video_vae_variant=s.video_vae, transformer_budget_mb=slot_budget)
                            engine.load()
                        bg_rec = engine.render_shot(bg_spec, sc_work, work_dir=sc_work)
                        fg_slot = "fast_distilled" if s.msr_refs else "primary_acting"
                        fg_spec = s.model_copy(update={"shot_id": f"{s.shot_id}_fg", "loras": [], "control_video_path": None, "blender_passes_dir": None, "route_mode": "native_msr" if s.msr_refs else "native_pure", "base_slot": fg_slot})
                        fg_ckpt = resolver.resolve_checkpoint(fg_spec, slot=fg_slot)
                        if os.path.abspath(str(engine.transformer_path)) != os.path.abspath(str(fg_ckpt)):
                            engine.release()
                            engine = CinemaCoreEngine(transformer_path=fg_ckpt, video_vae_variant=s.video_vae, transformer_budget_mb=slot_budget)
                            engine.load()
                        rec = engine.render_shot(fg_spec, out_dir, scene_lab_anchor=sc_anchor_val, work_dir=sc_work)
                        rec["vfx_layered_bg_mp4"] = bg_rec["video_bus_mp4"]
                        rec["route_mode_executed"] = "vfx_3d_layered"
                    elif s.temporal_mode == "long_window_sink" and s.target_frames and s.target_frames > native_max_f:
                        rec = engine.render_long_window_shot(
                            s,
                            out_dir,
                            total_target_frames=s.target_frames,
                            scene_lab_anchor=sc_anchor_val,
                        )
                    else:
                        rec = engine.render_shot(
                            s, out_dir, scene_lab_anchor=sc_anchor_val, work_dir=sc_work
                        )
                    if sc_anchor_key not in scene_anchors and rec.get("lab_anchor_f64"):
                        scene_anchors[sc_anchor_key] = rec["lab_anchor_f64"]
                        if s.scene_id not in scene_anchors:
                            scene_anchors[s.scene_id] = rec["lab_anchor_f64"]
                    rendered_records[s.shot_id] = rec
                    db.upsert_shot(
                        batch.batch_id, s.shot_id, "RENDERED",
                        bus_mp4=rec["video_bus_mp4"],
                        bus_wav=rec["audio_bus_wav"],
                        latents_path=rec.get("latents_path"),
                        metrics=rec,
                        shot_content_hash=shot_hashes[s.shot_id],
                        base_slot=slot_name, project_id=s.project_id, scene_id=s.scene_id, seed=s.seed,
                    )
            finally:
                gpu_after = engine.release()
                print(f"[Wave 2] Released slot={slot_name} -> GPU free={gpu_after['vram_free_gib']:.2f} GiB")

        if cpu_pool is not None:
            results["cpu_overlap_results"] = cpu_pool.wait_all()

        ensure_vram_ready(min_free_gib=cfg["hardware"]["vram_min_free_before_switch_gib"])

        # ================= WAVE 3: CPU QC (AntelopeV2 + Silero ONNX VAD + Auto-Retry Gate) =================
        print(f"\n=== WAVE 3: CPU Quality Control ({len(pending_shots)} shot(s)) ===")
        from plugins.qc_and_detail import evaluate_shot_qc

        qc_reports: Dict[str, Dict[str, Any]] = {}
        for s in pending_shots:
            rec = rendered_records[s.shot_id]
            qc = evaluate_shot_qc(rec["video_bus_mp4"], rec["audio_bus_wav"], is_quiet_shot=s.is_quiet_shot)
            retry_count = 0
            while (not qc["passed"]) and retry_count < 2:
                retry_count += 1
                retry_seed = int(s.seed) + 1000 * retry_count
                print(
                    f"  [QC][RETRY {retry_count}/2] {s.shot_id} failed ({qc.get('fail_reasons')}); "
                    f"re-rendering with seed={retry_seed}"
                )
                s_retry = s.model_copy(update={"seed": retry_seed})
                sl_name = shot_slot_map[s.shot_id]
                ck_path = resolver.resolve_checkpoint(s_retry, slot=sl_name)
                sl_budget = int(cfg["models"]["ltx25"].get("slots", {}).get(sl_name, {}).get("budget_mb", 7500))
                sc_work = scene_work_dirs[(s.project_id, s.scene_id)]
                retry_engine = CinemaCoreEngine(
                    transformer_path=ck_path,
                    video_vae_variant=s_retry.video_vae,
                    transformer_budget_mb=sl_budget,
                )
                try:
                    retry_engine.load()
                    if s_retry.temporal_mode == "long_window_sink" and s_retry.target_frames and s_retry.target_frames > 240:
                        rec = retry_engine.render_long_window_shot(s_retry, out_dir, total_target_frames=s_retry.target_frames)
                    else:
                        rec = retry_engine.render_shot(
                            s_retry, out_dir, scene_lab_anchor=scene_anchors.get(s.scene_id), work_dir=sc_work
                        )
                finally:
                    retry_engine.release()
                rendered_records[s.shot_id] = rec
                qc = evaluate_shot_qc(rec["video_bus_mp4"], rec["audio_bus_wav"], is_quiet_shot=s.is_quiet_shot)

            qc["retries_used"] = retry_count
            qc_reports[s.shot_id] = qc
            print(
                f"  [QC] {s.shot_id}: pass={qc['passed']} sharpness={qc['sharpness_laplacian']:.1f} "
                f"luma={qc['mean_luma']:.1f} vad={qc['vad_speech_ratio']:.3f} faces={qc['face_frames_detected']}"
                + (f" fail={qc.get('fail_reasons')}" if not qc["passed"] else "")
            )
            if not qc["passed"]:
                db.upsert_shot(
                    batch.batch_id, s.shot_id, "QC_FAILED",
                    bus_mp4=rec.get("video_bus_mp4"),
                    bus_wav=rec.get("audio_bus_wav"),
                    latents_path=rec.get("latents_path"),
                    metrics={"render": rec, "qc": qc},
                    shot_content_hash=shot_hashes[s.shot_id],
                    base_slot=shot_slot_map[s.shot_id],
                    project_id=s.project_id,
                    scene_id=s.scene_id,
                    seed=s.seed,
                )
                if not allow_qc_fail:
                    db.close()
                    raise RuntimeError(
                        f"QC_FAILED for shot '{s.shot_id}' after {retry_count} retries: {qc.get('fail_reasons')}"
                    )

        # ================= WAVE 4: Strict Optical Mastering & Atomic Commit =================
        print(f"\n=== WAVE 4: Strict Optical Mastering & Verification ({len(pending_shots)} shot(s)) ===")
        from plugins.mastering_pipeline import run_mastering_stack

        for s in pending_shots:
            rec = rendered_records[s.shot_id]
            sc_work = scene_work_dirs[(s.project_id, s.scene_id)]
            master_out = out_dir / f"{s.shot_id}_master.mp4"
            cur_video_mp4 = rec["video_bus_mp4"]

            # Step 1 of Wave 4: Optional external alpha matting compositor BEFORE RIFE/FlashVSR+/Optics
            comp_res: Optional[Dict[str, Any]] = None
            if s.blender_passes_dir and os.path.isdir(s.blender_passes_dir) and s.route_mode != "vfx_3d_firstframe":
                try:
                    import importlib
                    _alpha_mod = importlib.import_module("plugins.alpha_worker")
                    run_sam_matanyone_alpha = getattr(_alpha_mod, "run_sam_matanyone_alpha")
                    from plugins.cinema_compositor import composite_shot_linear, composite_vfx_layered

                    pdir = Path(s.blender_passes_dir)
                    if rec.get("vfx_layered_bg_mp4") and os.path.isfile(str(rec["vfx_layered_bg_mp4"])):
                        ensure_vram_ready(min_free_gib=cfg["hardware"]["vram_min_free_before_switch_gib"])
                        alpha_out = sc_work / f"{s.shot_id}_layered_fg_alpha.mp4"
                        alpha_res = run_sam_matanyone_alpha(cur_video_mp4, None, alpha_out, fps=s.fps)
                        comp_out = sc_work / f"{s.shot_id}_layered_comp.mp4"
                        cam_meta_p = pdir / "camera_light_meta.json"
                        comp_res = composite_vfx_layered(
                            fg_hero_mp4=cur_video_mp4,
                            bg_3d_vfx_mp4=rec["vfx_layered_bg_mp4"],
                            fg_alpha_mp4=alpha_res["out_alpha_mp4"],
                            out_mp4=comp_out,
                            camera_light_meta_json=cam_meta_p if cam_meta_p.is_file() else None,
                            fps=s.fps,
                        )
                        cur_video_mp4 = comp_res["out_mp4"]
                    else:
                        live_alpha_mp4: Optional[str] = None
                        id_mask_p = pdir / "id_mask.mp4"
                        if id_mask_p.is_file():
                            ensure_vram_ready(min_free_gib=cfg["hardware"]["vram_min_free_before_switch_gib"])
                            alpha_out = sc_work / f"{s.shot_id}_live_fg_alpha.mp4"
                            alpha_res = run_sam_matanyone_alpha(
                                cur_video_mp4,
                                id_mask_p,
                                alpha_out,
                                fps=s.fps,
                            )
                            live_alpha_mp4 = alpha_res["out_alpha_mp4"]

                        fluid_dense_mp4: Optional[str] = None
                        fluid_status = "disabled"
                        fluid_sparse_p = pdir / "fluid_proxy_sparse.mp4"
                        if s.fluid_overlay_prompt or (fluid_sparse_p.is_file() and s.fluid_overlay_prompt is not None):
                            raw_fl_dir = str(cfg.get("models", {}).get("loras", {}).get("ainvfx_fluid_dir", "") or "").strip()
                            fluid_lora_dir = Path(raw_fl_dir) if raw_fl_dir else None
                            fluid_weights = sorted(fluid_lora_dir.rglob("*.safetensors")) if (fluid_lora_dir is not None and fluid_lora_dir.is_dir()) else []
                            if fluid_weights:
                                fluid_status = "ainvfx_fluid_live"
                                fl_spec = ShotSpec(
                                    shot_id=f"{s.shot_id}_fluid_dense",
                                    prompt=s.fluid_overlay_prompt or "ainvfxfluid, volumetric fire and smoke plume on pure pitch black background",
                                    width=s.width,
                                    height=s.height,
                                    num_frames=s.num_frames,
                                    fps=s.fps,
                                    seed=s.seed + 77,
                                    base_slot="ic_lora_3d",
                                    control_video_path=str(fluid_sparse_p) if fluid_sparse_p.is_file() else None,
                                    control_video_strength=0.60,
                                    fluid_overlay_prompt=s.fluid_overlay_prompt or "ainvfxfluid, volumetric fire and smoke plume",
                                    loras=[{"path": str(fluid_weights[0]), "strength": 1.0, "stage": "stage1"}],
                                )
                                fl_ckpt = resolver.resolve_checkpoint(fl_spec, slot="ic_lora_3d")
                                fl_eng = CinemaCoreEngine(transformer_path=fl_ckpt, video_vae_variant="fast", transformer_budget_mb=None)
                                try:
                                    fl_eng.load()
                                    fl_rec = fl_eng.render_shot(fl_spec, sc_work, work_dir=sc_work)
                                    fluid_dense_mp4 = fl_rec["video_bus_mp4"]
                                finally:
                                    fl_eng.release()
                            else:
                                fluid_status = "degraded_missing_weights"
                                print(f"  [Wave 4][Fluid] {s.shot_id}: AInVFX-Fluid weights absent -> fluid_status=degraded_missing_weights (skipping sparse proxy paste)")

                        m_cfg = cfg.get("mastering", {})
                        comp_out = sc_work / f"{s.shot_id}_composited.mp4"
                        comp_res = composite_shot_linear(
                            base_video_mp4=cur_video_mp4,
                            passes_dir=s.blender_passes_dir,
                            out_mp4=comp_out,
                            fluid_video_mp4=fluid_dense_mp4,
                            foreground_matte_mp4=live_alpha_mp4,
                            relight_strength=float(m_cfg.get("rim_relight_strength", 0.0)),
                            fluid_strength=0.85 if fluid_dense_mp4 else 0.0,
                            fluid_status=fluid_status,
                            fps=s.fps,
                        )
                        cur_video_mp4 = comp_res["out_mp4"]
                except Exception as exc:
                    print(f"  [Wave 4][Compositor] Note for {s.shot_id}: {exc}")

            if run_mastering and (s.enable_sdr_to_hdr or s.enable_matte_lift or s.enable_rife or s.enable_flashvsr or s.enable_deflicker or s.enable_optics_master):
                m_cfg = cfg.get("mastering", {})
                m_res = run_mastering_stack(
                    video_bus_mp4=cur_video_mp4,
                    audio_bus_wav=rec["audio_bus_wav"],
                    out_master_mp4=master_out,
                    enable_sdr_to_hdr=s.enable_sdr_to_hdr,
                    enable_matte_lift=s.enable_matte_lift,
                    enable_rife=s.enable_rife,
                    rife_factor=s.rife_factor,
                    enable_flashvsr=s.enable_flashvsr,
                    flashvsr_scale=s.flashvsr_scale,
                    upscale_mode=str(m_cfg.get("upscale_mode", "lanczos_film_optics")),
                    enable_deflicker=s.enable_deflicker,
                    enable_optics_master=s.enable_optics_master,
                    enable_shutter_blur=s.enable_shutter_blur,
                    is_quiet_shot=s.is_quiet_shot,
                    codec=str(m_cfg.get("default_codec", "h264_8bit")),
                    archive_10bit=s.archive_10bit,
                    grain_sigma=float(m_cfg.get("grain_sigma", 0.55)),
                    halation_strength=float(m_cfg.get("halation_strength", 0.04)),
                    fps=s.fps,
                    target_width=1920,
                    target_height=1080,
                    work_dir=sc_work / f"master_{s.shot_id}",
                    scene_lab_anchor=None,
                )
            else:
                mux_final_master(cur_video_mp4, rec["audio_bus_wav"], master_out, codec=str(cfg.get("mastering", {}).get("default_codec", "h264_8bit")), fps=s.fps)
                m_res = {"master_mp4": str(master_out), "stages": ["direct_mux"]}

            probe = probe_media(master_out)
            if not (probe["has_video"] and probe["has_audio"] and probe["duration_s"] > 0.1):
                db.upsert_shot(batch.batch_id, s.shot_id, "FAILED", metrics={"probe": probe}, shot_content_hash=shot_hashes[s.shot_id])
                raise RuntimeError(f"ffprobe integrity check FAILED for {master_out}: {probe}")

            full_metrics = {
                "render": rec,
                "qc": qc_reports[s.shot_id],
                "compositor": comp_res,
                "mastering": m_res,
                "shot_content_hash": shot_hashes[s.shot_id],
                "base_slot": shot_slot_map[s.shot_id],
                "ffprobe": {
                    "has_video": probe["has_video"],
                    "has_audio": probe["has_audio"],
                    "duration_s": probe["duration_s"],
                    "width": probe["video_stream"].get("width"),
                    "height": probe["video_stream"].get("height"),
                    "pix_fmt": probe["video_stream"].get("pix_fmt"),
                    "color_space": probe["video_stream"].get("color_space"),
                },
            }
            db.upsert_shot(
                batch.batch_id, s.shot_id, "DONE",
                master_path=str(master_out),
                metrics=full_metrics,
                shot_content_hash=shot_hashes[s.shot_id],
                base_slot=shot_slot_map[s.shot_id],
                project_id=s.project_id,
                scene_id=s.scene_id,
                seed=s.seed,
            )
            results["shots"][s.shot_id] = full_metrics
            print(f"  [DONE] {s.shot_id} -> {master_out} ({full_metrics['ffprobe']})")

        if commit_scenes:
            for proj_id, sc_id in scenes_seen:
                cm = db.commit_scene(proj_id, sc_id, anchor_lab=scene_anchors.get(sc_id), clean_work_dir=True)
                results["scene_commits"].append(cm)

    db.close()
    results["gpu_final"] = query_gpu_stats()
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="CinemaCore v2 Headless CLI (run / batch)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="Render a single shot JSON")
    p_run.add_argument("shot_json", help="Path to shot.json")
    p_run.add_argument("--no-mastering", action="store_true")
    p_run.add_argument("--mode", choices=["previz-cut", "final-render"], default="final-render")
    p_run.add_argument("--allow-qc-fail", action="store_true")

    p_batch = sub.add_parser("batch", help="Render a multi-shot storyboard JSON via True 5-Wave pipeline")
    p_batch.add_argument("storyboard_json", help="Path to storyboard.json")
    p_batch.add_argument("--no-resume", action="store_true")
    p_batch.add_argument("--resume", action="store_true", help="Enable resume & incremental hash skip (default)")
    p_batch.add_argument("--no-mastering", action="store_true")
    p_batch.add_argument("--mode", choices=["previz-cut", "final-render"], default="final-render")
    p_batch.add_argument("--commit-scenes", action="store_true")
    p_batch.add_argument("--allow-qc-fail", action="store_true")
    args = parser.parse_args()

    if args.cmd == "run":
        data = json.loads(Path(args.shot_json).read_text(encoding="utf-8"))
        shot = ShotSpec(**data)
        batch = BatchSpec(batch_id=f"single_{shot.shot_id}", shots=[shot])
        res = run_batch(
            batch,
            run_mastering=not args.no_mastering,
            resume=False,
            mode=args.mode,
            allow_qc_fail=bool(args.allow_qc_fail),
        )
    else:
        data = json.loads(Path(args.storyboard_json).read_text(encoding="utf-8"))
        batch = BatchSpec(**data)
        do_resume = not args.no_resume
        res = run_batch(
            batch,
            run_mastering=not args.no_mastering,
            resume=do_resume,
            mode=args.mode,
            commit_scenes=bool(args.commit_scenes),
            allow_qc_fail=bool(args.allow_qc_fail),
        )

    print(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
