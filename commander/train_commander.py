# -*- coding: utf-8 -*-
"""Offline Self-Labeling & Micro-Commander Training Script (commander/train_commander.py).

Trains a hot-swappable Micro-MLP Commander (< 2 MB weights, < 0.5 ms inference)
and an optional sklearn HistGradientBoosting benchmark directly from accumulated
SQLite/JSONL telemetry + full-vs-skip A/B quality evaluations (PSNR / SSIM / Audio Corr).

Usage:
  python commander/train_commander.py \
      --sqlite .\telemetry\commander_telemetry.sqlite \
      --ab-json .\phase3_verify\ab_quality_labels.json \
      --out-dir .\commander\trained
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

V2_ROOT = Path(__file__).resolve().parents[1]
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

from commander.micro_commander import ACTION_ID_TO_NAME, ACTION_NAME_TO_ID, MicroCommanderNet
from commander.telemetry_logger import DEFAULT_SQLITE_PATH


def _row_to_vec(row: Dict[str, Any]) -> List[float]:
    return [
        1.0 if row["stage"] == "stage2" else 0.0,
        float(row["step_idx"]) / 8.0,
        float(row["total_steps"]) / 8.0,
        float(row["sigma"]),
        float(row["step_progress"]),
        float(min(5.0, row["probe_v_rel_delta"])),
        float(min(5.0, row["probe_a_rel_delta"])),
        float(min(10.0, row["motion_intensity"])),
        float(min(10.0, row["hf_complexity"])),
        float(min(10.0, row["probe_v_norm"] / 100.0)),
    ]


def load_telemetry_rows(sqlite_path: Path) -> List[Dict[str, Any]]:
    if not sqlite_path.is_file():
        raise FileNotFoundError(f"Telemetry SQLite not found: {sqlite_path}")
    con = sqlite3.connect(str(sqlite_path))
    con.row_factory = sqlite3.Row
    try:
        cur = con.execute("SELECT * FROM step_telemetry ORDER BY id ASC")
        return [dict(r) for r in cur.fetchall()]
    finally:
        con.close()


def self_label_rows(
    rows: List[Dict[str, Any]],
    ab_quality: Dict[str, Any],
    *,
    min_psnr: float = 30.0,
    min_ssim: float = 0.90,
    min_audio_corr: float = 0.92,
    min_latent_psnr: float = 28.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Auto-label every telemetry step with the highest-speedup safe skip action.

    Uses real A/B quality evaluations (per scene & preset) paired with per-step
    probe drift and universal guardrails (Step 0 / Last Step always labeled `full=0`).
    """
    # Index quality results: scene_id -> preset -> metrics dict
    q_map: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for item in ab_quality.get("evaluations", []):
        sid = str(item["scene_id"])
        pre = str(item["preset"]).lower()
        q_map.setdefault(sid, {})[pre] = item

    # Determine per-scene highest safe tier from empirical A/B measurements
    scene_max_safe: Dict[str, int] = {}
    for sid, pre_dict in q_map.items():
        best_tier = 0
        for tier_id, tier_name in ((1, "conservative"), (2, "balanced"), (3, "turbo")):
            m = pre_dict.get(tier_name)
            if not m:
                continue
            psnr_ok = (m.get("psnr_db", 99.0) >= min_psnr) if m.get("psnr_db") is not None else True
            ssim_ok = (m.get("ssim", 1.0) >= min_ssim) if m.get("ssim") is not None else True
            aud_ok = (m.get("audio_env_corr", 1.0) >= min_audio_corr) if m.get("audio_env_corr") is not None else True
            lat_ok = (m.get("latent_psnr_db", 99.0) >= min_latent_psnr) if m.get("latent_psnr_db") is not None else True
            if psnr_ok and ssim_ok and aud_ok and lat_ok:
                best_tier = tier_id
        scene_max_safe[sid] = best_tier

    X_list: List[List[float]] = []
    y_list: List[int] = []
    raw_counts = {0: 0, 1: 0, 2: 0, 3: 0}

    for r in rows:
        vec = _row_to_vec(r)
        sid = str(r["scene_id"])
        stage = str(r["stage"])
        step_idx = int(r["step_idx"])
        total_steps = int(r["total_steps"])
        v_rel = float(r["probe_v_rel_delta"])
        a_rel = float(r["probe_a_rel_delta"])

        # Hard guardrails: Step 0, Last Step, or Stage-1 Step 1 (cache warmup) -> full (0)
        if step_idx <= 0 or step_idx >= total_steps - 1:
            label = 0
        elif stage == "stage1" and step_idx == 1:
            label = 0
        elif stage == "stage1" and (a_rel > 0.32 or v_rel > 0.16):
            label = 0
        elif stage == "stage2" and (a_rel > 0.55 or v_rel > 0.28):
            label = 0
        else:
            max_safe = scene_max_safe.get(sid, 1)
            if stage == "stage2":
                # Stage-2 720p layout is already locked: safe to use highest empirically verified tier!
                if v_rel <= 0.16 and a_rel <= 0.35:
                    label = max_safe
                elif v_rel <= 0.22 and a_rel <= 0.45:
                    label = min(max_safe, 2)
                else:
                    label = min(max_safe, 1)
            elif v_rel <= 0.075 and a_rel <= 0.12:
                # Stage-1 smooth plateau Steps 2..4
                label = max_safe
            elif v_rel <= 0.13 and a_rel <= 0.26:
                label = min(max_safe, 2) if max_safe >= 2 else 0
            else:
                label = 0

        X_list.append(vec)
        y_list.append(label)
        raw_counts[label] += 1

    X_raw = np.asarray(X_list, dtype=np.float32)
    y_raw = np.asarray(y_list, dtype=np.int64)

    # Mild calibrated augmentation (Gaussian jitter 2.5% on continuous probe features)
    # + explicit guardrail boundary anchor samples so MLP respects safety edges!
    rng = np.random.default_rng(42)
    X_aug = [X_raw]
    y_aug = [y_raw]
    for _ in range(6):
        noise = rng.normal(0.0, 0.025, size=X_raw.shape).astype(np.float32)
        noise[:, :5] = 0.0  # Keep discrete stage/step/sigma exact!
        X_aug.append(np.clip(X_raw + noise * np.maximum(np.abs(X_raw), 0.1), 0.0, 10.0))
        y_aug.append(y_raw.copy())

    # Inject boundary safety anchors: high audio/video drift -> class 0 (full)
    n_guard = max(24, len(X_raw) // 2)
    guard_x = X_raw[rng.integers(0, len(X_raw), size=n_guard)].copy()
    guard_x[:, 5] = rng.uniform(0.85, 2.5, size=n_guard)  # high probe_v_rel_delta
    guard_x[:, 6] = rng.uniform(0.75, 2.5, size=n_guard)  # high probe_a_rel_delta
    X_aug.append(guard_x)
    y_aug.append(np.zeros(n_guard, dtype=np.int64))

    X_all = np.concatenate(X_aug, axis=0)
    y_all = np.concatenate(y_aug, axis=0)

    info = {
        "raw_telemetry_rows": int(len(X_raw)),
        "augmented_rows": int(len(X_all)),
        "raw_class_counts": {ACTION_ID_TO_NAME[k]: v for k, v in raw_counts.items()},
        "scene_max_safe_tier": {k: ACTION_ID_TO_NAME[v] for k, v in scene_max_safe.items()},
    }
    return X_all, y_all, info


def train_micro_mlp(
    X: np.ndarray,
    y: np.ndarray,
    out_path: Path,
    *,
    epochs: int = 220,
    lr: float = 3e-3,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X))
    n_val = max(16, int(0.2 * len(X)))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    mean = X_tr.mean(axis=0)
    std = np.maximum(X_tr.std(axis=0), 1e-4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_tr_t = torch.tensor((X_tr - mean) / std, dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=device)
    X_val_t = torch.tensor((X_val - mean) / std, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.long, device=device)

    model = MicroCommanderNet(in_dim=X.shape[1], hidden1=64, hidden2=32, num_actions=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    crit = nn.CrossEntropyLoss()

    best_acc = -1.0
    best_sd = None
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = crit(model(X_tr_t), y_tr_t)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            acc = float((model(X_val_t).argmax(dim=-1) == y_val_t).float().mean().item())
            if acc >= best_acc:
                best_acc = acc
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_sd is not None
    model.cpu().load_state_dict(best_sd)
    model.eval()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "in_dim": int(X.shape[1]),
            "hidden1": 64,
            "hidden2": 32,
            "num_actions": 4,
            "feat_mean": torch.tensor(mean, dtype=torch.float32),
            "feat_std": torch.tensor(std, dtype=torch.float32),
            "state_dict": best_sd,
            "action_map": ACTION_ID_TO_NAME,
        },
        out_path,
    )

    # Benchmark single-sample CPU inference latency (must be < 0.5 ms!)
    sample = torch.randn(1, X.shape[1], dtype=torch.float32)
    with torch.no_grad():
        for _ in range(50):
            _ = model(sample)
        lat_ms = []
        for _ in range(1000):
            ts = time.perf_counter()
            _ = model(sample)
            lat_ms.append((time.perf_counter() - ts) * 1000.0)

    size_bytes = out_path.stat().st_size
    return {
        "weights_path": str(out_path),
        "file_size_kb": round(size_bytes / 1024.0, 2),
        "file_size_mb": round(size_bytes / (1024.0 ** 2), 4),
        "val_accuracy": round(best_acc, 4),
        "train_elapsed_s": round(time.perf_counter() - t0, 2),
        "infer_mean_ms": round(float(np.mean(lat_ms)), 4),
        "infer_p99_ms": round(float(np.percentile(lat_ms, 99)), 4),
        "meets_size_under_2mb": bool(size_bytes < 2 * 1024 * 1024),
        "meets_latency_under_0_5ms": bool(float(np.mean(lat_ms)) < 0.5),
    }


def train_optional_gbdt(X: np.ndarray, y: np.ndarray, out_path: Path) -> Dict[str, Any]:
    """Optional sklearn HistGradientBoostingClassifier comparison (lightweight tree ensemble)."""
    try:
        import joblib
        from sklearn.ensemble import HistGradientBoostingClassifier
    except Exception as exc:
        return {"skipped": True, "reason": str(exc)}

    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X))
    n_val = max(16, int(0.2 * len(X)))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    clf = HistGradientBoostingClassifier(max_iter=80, max_depth=4, learning_rate=0.1, random_state=42)
    clf.fit(X[tr_idx], y[tr_idx])
    val_acc = float((clf.predict(X[val_idx]) == y[val_idx]).mean())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out_path, compress=3)

    sample = X[val_idx[:1]]
    lat_ms = []
    for _ in range(200):
        ts = time.perf_counter()
        _ = clf.predict(sample)
        lat_ms.append((time.perf_counter() - ts) * 1000.0)

    size_bytes = out_path.stat().st_size
    return {
        "weights_path": str(out_path),
        "file_size_kb": round(size_bytes / 1024.0, 2),
        "val_accuracy": round(val_acc, 4),
        "train_elapsed_s": round(time.perf_counter() - t0, 2),
        "infer_mean_ms": round(float(np.mean(lat_ms)), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline Self-Labeling & Micro-Commander Trainer")
    ap.add_argument("--sqlite", default=str(DEFAULT_SQLITE_PATH))
    ap.add_argument("--ab-json", required=True, help="JSON file with per-scene/preset PSNR/SSIM/Audio quality pairs")
    ap.add_argument("--out-dir", default=str(V2_ROOT / "commander" / "trained"))
    ap.add_argument("--min-psnr", type=float, default=30.0)
    ap.add_argument("--min-ssim", type=float, default=0.90)
    ap.add_argument("--min-audio-corr", type=float, default=0.92)
    ap.add_argument("--epochs", type=int, default=220)
    args = ap.parse_args()

    rows = load_telemetry_rows(Path(args.sqlite))
    ab_q = json.loads(Path(args.ab_json).read_text(encoding="utf-8"))
    X, y, ds_info = self_label_rows(
        rows,
        ab_q,
        min_psnr=args.min_psnr,
        min_ssim=args.min_ssim,
        min_audio_corr=args.min_audio_corr,
    )

    out_dir = Path(args.out_dir)
    mlp_res = train_micro_mlp(X, y, out_dir / "commander_mlp.pt", epochs=args.epochs)
    gbdt_res = train_optional_gbdt(X, y, out_dir / "commander_gbdt.joblib")

    report = {
        "dataset": ds_info,
        "micro_mlp": mlp_res,
        "optional_gbdt": gbdt_res,
    }
    rep_p = out_dir / "train_commander_report.json"
    rep_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    assert mlp_res["meets_size_under_2mb"], f"MLP > 2MB! {mlp_res}"
    assert mlp_res["meets_latency_under_0_5ms"], f"MLP > 0.5ms! {mlp_res}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
