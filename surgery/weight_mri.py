# -*- coding: utf-8 -*-
"""60-second Weight MRI Scan across all 48 LTX-2.5 blocks (surgery/weight_mri.py).

Compares dev_int8_convrot vs distilled_int8_convrot per block & submodule
to verify relative Delta_distill distribution and confirm zero anomalous layers before surgery.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from core.env import CINEMACORE_ROOT, bootstrap_gpu_runtime, load_engine_config
bootstrap_gpu_runtime(enable_vmm=False, enable_ram_alloc=False)

import torch
from surgery.stream_safetensors import RawSafeTensorsReader


@torch.inference_mode()
def run_weight_mri() -> dict:
    t0 = time.perf_counter()
    cfg = load_engine_config()
    dev_p = cfg["models"]["ltx25"]["dev_int8"]
    dist_p = cfg["models"]["ltx25"]["distilled_int8"]

    block_stats = {}
    anomalies = []
    sample_subs = ("attn1.to_q", "attn2.to_q", "ff.net.0.proj", "ff.net.2", "audio_ff.net.2", "audio_to_video_attn.to_q")

    with RawSafeTensorsReader(dev_p) as f_dev, RawSafeTensorsReader(dist_p) as f_dist:
        for b in range(48):
            b_rec = {}
            for sub in sample_subs:
                base = f"model.diffusion_model.transformer_blocks.{b}.{sub}"
                wk, sk = base + ".weight", base + ".weight_scale"
                if not f_dev.has_key(wk):
                    continue
                wd = f_dev.read_tensor(wk).float() * f_dev.read_tensor(sk).float()
                ws = f_dist.read_tensor(wk).float() * f_dist.read_tensor(sk).float()
                dev_norm = float(torch.linalg.norm(wd).item()) + 1e-8
                delta_norm = float(torch.linalg.norm(ws - wd).item())
                rel = delta_norm / dev_norm
                cos = float(torch.nn.functional.cosine_similarity(wd.flatten(), ws.flatten(), dim=0).item())
                b_rec[sub] = {"rel_delta": round(rel, 5), "cos": round(cos, 6)}
                if not torch.isfinite(ws).all() or rel > 1.0 or cos < 0.7:
                    anomalies.append({"block": b, "sub": sub, "rel_delta": rel, "cos": cos})
            block_stats[str(b)] = b_rec

    out = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "blocks_scanned": len(block_stats),
        "anomaly_count": len(anomalies),
        "anomalies": anomalies,
        "summary_shallow_0": block_stats.get("0"),
        "summary_mid_23": block_stats.get("23"),
        "summary_deep_47": block_stats.get("47"),
        "all_blocks": block_stats,
    }
    out_p = CINEMACORE_ROOT / "tmp" / "weight_mri_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[WeightMRI] Scanned 48 blocks in {out['elapsed_s']}s | anomalies={len(anomalies)} | saved={out_p}")
    return out


if __name__ == "__main__":
    run_weight_mri()
