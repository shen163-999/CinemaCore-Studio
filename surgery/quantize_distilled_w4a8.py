# -*- coding: utf-8 -*-
"""Module 2: Pure 1:1 Plan B+ W4A8 Quantizer for Distilled LTX-2.5 Base (surgery/quantize_distilled_w4a8.py).

Converts the intact 18.15 GiB `ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors`
into `models/ltx25/ltx25_distilled_w4a8.safetensors` (~13.3–13.5 GiB) with:
- ZERO Dev weight blending and ZERO Skin/Surfaces LoRA contamination (pure distilled distribution
  for 100% IC-LoRA compatibility: layout-to-render, union-control, sdr-to-hdr, Licon MSR V2,
  LTX-Ripple, AInVFX-Fluid).
- Exact Plan B+ split: 396 INT8 ConvRot layers (384 attn1/attn2 + 12 Block 42-47 video ff) lossless
  raw-byte passthrough + 948 W4A8 layers (comfy_kitchen asym_w4a8_int8, group_size=16, convrot=256).
- Full preservation of loader `__metadata__` (`config`, `format`, `gemma_source_checkpoint`,
  `license`, `model_version`, `wan2gp_modified`, `cinemacore_manifest`) + per-tensor `comfy_quant`.
- Zero-mmap `RawSafeTensorsReader` (0 GiB Windows commit charge) + `StreamingSafeTensorsWriter`
  (`sort_keys=False`, strict mmgp#32 monotonic offset verification).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Set

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from core.env import CINEMACORE_ROOT, bootstrap_gpu_runtime, load_engine_config

bootstrap_gpu_runtime(enable_vmm=False, enable_ram_alloc=False)

import comfy_kitchen as ck
import psutil
import torch

from shared.qtypes.int8_convrot import _rotate_activation
from surgery.stream_safetensors import (
    RawSafeTensorsReader,
    StreamingSafeTensorsWriter,
    verify_safetensors_monotonic,
)

BLOCK_RE = re.compile(r"transformer_blocks\.(\d+)\.(.+)")

W4A8_COMFY_QUANT_BYTES = json.dumps(
    {"format": "asym_w4a8_int8", "group_size": 16, "convrot": True, "convrot_groupsize": 256}
).encode("utf-8")


def _encode_comfy_quant_tensor(raw_bytes: bytes) -> torch.Tensor:
    return torch.tensor(list(raw_bytes), dtype=torch.uint8)


V2_KEEP_108_PATH = Path(__file__).resolve().parent / "v2_keep_int8_108.json"


def _load_v2_keep_int8_set() -> Set[str]:
    if not V2_KEEP_108_PATH.is_file():
        raise FileNotFoundError(f"Missing V2 dehydration keep-list: {V2_KEEP_108_PATH}")
    data = json.loads(V2_KEEP_108_PATH.read_text(encoding="utf-8"))
    return set(data["keep_int8_keys"])


def _target_is_int8_plan_b_plus(base_key: str) -> bool:
    """Legacy v1.3 Plan B+: 384 attn1/attn2 + 12 Block 42..47 video ff kept INT8 ConvRot (396); 948 W4A8."""
    m = BLOCK_RE.search(base_key)
    if not m:
        return True
    b = int(m.group(1))
    sub = m.group(2)
    if sub.startswith("attn1.") or sub.startswith("attn2."):
        return True
    if 42 <= b <= 47 and sub.startswith("ff."):
        return True
    return False


@torch.no_grad()
def quantize_distilled_plan_b_plus(
    *,
    src_path: str | Path | None = None,
    dst_path: str | Path | None = None,
    recipe: str = "v2_dehydrated",
    dry_run: bool = False,
    remove_src: bool = False,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    cfg = load_engine_config()
    ltx = cfg["models"]["ltx25"]
    default_src = ltx.get("distilled_int8") or (CINEMACORE_ROOT / "models" / "ltx25" / "ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors")
    dist_p = Path(src_path or default_src)
    w4a8_ref_p = Path(ltx["w4a8_planB"]) if ltx.get("w4a8_planB") else Path("")
    default_name = "ltx25_distilled_v2_dehydrated.safetensors" if recipe == "v2_dehydrated" else "ltx25_distilled_w4a8.safetensors"
    out_path = (
        CINEMACORE_ROOT / "tmp" / "dryrun_distilled_w4a8.safetensors"
        if dry_run
        else Path(dst_path or (CINEMACORE_ROOT / "models" / "ltx25" / default_name))
    )

    if not dist_p.is_file():
        raise FileNotFoundError(f"Missing intact distilled INT8 source checkpoint: {dist_p}")

    v2_keep_set: Set[str] = _load_v2_keep_int8_set() if recipe == "v2_dehydrated" else set()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = psutil.Process(os.getpid())
    peak_ram_gib = 0.0

    stats: Dict[str, object] = {
        "recipe": recipe,
        "source": str(dist_p),
        "target": str(out_path),
        "dry_run": dry_run,
        "passthrough_int8_layers": 0,
        "quantized_w4a8_layers": 0,
        "passthrough_other_tensors": 0,
    }
    dry_blocks = {0, 23, 47}

    with RawSafeTensorsReader(dist_p) as raw_dist:
        base_meta = dict(raw_dist.metadata)
        # Ensure `format` key matches v1_w4a8p / w4a8_planB loader expectations
        if "format" not in base_meta and w4a8_ref_p.is_file():
            with RawSafeTensorsReader(w4a8_ref_p) as raw_ref:
                if "format" in raw_ref.metadata:
                    base_meta["format"] = raw_ref.metadata["format"]
        base_meta["wan2gp_modified"] = (
            "CinemaCore v2.0 Layer-3 Dehydrated W4A8 (1:1 from ltx-2.5-22b-distilled_int8_convrot, "
            "108 W8A16 INT8 ConvRot + 1,236 asym_w4a8_int8 = 11.50 GiB, full audio tower preserved, mmgp#32 monotonic)."
            if recipe == "v2_dehydrated"
            else "CinemaCore v1.3 Pure Distilled W4A8 Plan B+ (396 INT8 ConvRot + 948 asym_w4a8_int8, mmgp#32 monotonic)."
        )

        writer = StreamingSafeTensorsWriter(out_path, metadata=base_meta)

        all_keys = sorted(raw_dist.keys())
        quant_bases: List[str] = []
        quant_owned: Set[str] = set()
        for k in all_keys:
            if k.endswith(".comfy_quant"):
                base = k[: -len(".comfy_quant")]
                quant_bases.append(base)
                quant_owned.update((base + ".weight", base + ".weight_scale", base + ".comfy_quant"))
        other_keys = [k for k in all_keys if k not in quant_owned]

        def _in_scope(key: str) -> bool:
            if not dry_run:
                return True
            m = BLOCK_RE.search(key)
            return bool(m and int(m.group(1)) in dry_blocks)

        # Pass A: Quantized 2D linear layers
        for idx, base in enumerate(quant_bases):
            if not _in_scope(base):
                continue
            keep_int8 = (base in v2_keep_set) if recipe == "v2_dehydrated" else _target_is_int8_plan_b_plus(base)
            if keep_int8:
                # 100% lossless raw-byte passthrough of INT8 ConvRot
                for suf in (".weight", ".weight_scale", ".comfy_quant"):
                    rb, dt, sh = raw_dist.read_raw(base + suf)
                    writer.add_raw_bytes(base + suf, rb, dt, sh)
                stats["passthrough_int8_layers"] = int(stats["passthrough_int8_layers"]) + 1
            else:
                # Dequantize INT8 ConvRot -> unrotate Hadamard-256 -> canonical weight -> W4A8 Plan B+
                w_rot = (
                    raw_dist.read_tensor(base + ".weight").to(device=device, dtype=torch.float32)
                    * raw_dist.read_tensor(base + ".weight_scale").to(device=device, dtype=torch.float32)
                )
                w_canon = _rotate_activation(w_rot, 256)
                del w_rot

                # Exact verified tuple order: (qdata, s_rel, s_channel, correction, codebook)
                qdata, s_rel, s_channel, correction, codebook = ck.quantize_w4a8_int8_weight(
                    w_canon.to(torch.bfloat16),
                    group_size=16,
                    convrot_groupsize=256,
                    symmetric=True,
                    scale_dtype=torch.float8_e4m3fn,
                    codebook=True,
                )
                assert correction is None and codebook is not None and tuple(codebook.shape) == (16,)
                writer.add_tensor(base + ".weight", qdata)
                writer.add_tensor(base + ".weight_s_rel", s_rel)
                writer.add_tensor(base + ".weight_s_channel", s_channel)
                writer.add_tensor(base + ".weight_codebook", codebook)
                writer.add_tensor(base + ".comfy_quant", _encode_comfy_quant_tensor(W4A8_COMFY_QUANT_BYTES))
                stats["quantized_w4a8_layers"] = int(stats["quantized_w4a8_layers"]) + 1
                del w_canon, qdata, s_rel, s_channel, codebook

            if idx % 32 == 0:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                peak_ram_gib = max(peak_ram_gib, proc.memory_info().rss / (1024 ** 3))
                if not dry_run and idx % 160 == 0:
                    print(
                        f"[QuantizeDistilled] {idx}/{len(quant_bases)} layers | "
                        f"RSS={proc.memory_info().rss / (1024**3):.2f} GiB | elapsed={time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )

        # Pass B: All non-quantized tensors (100% lossless raw-byte passthrough)
        for k in other_keys:
            if not _in_scope(k):
                continue
            rb, dt, sh = raw_dist.read_raw(k)
            writer.add_raw_bytes(k, rb, dt, sh)
            stats["passthrough_other_tensors"] = int(stats["passthrough_other_tensors"]) + 1

        peak_ram_gib = max(peak_ram_gib, proc.memory_info().rss / (1024 ** 3))
        stats["peak_ram_gib"] = round(peak_ram_gib, 3)
        stats["elapsed_s"] = round(time.perf_counter() - t0, 2)

        fin = writer.finalize_and_verify(extra_metadata={"cinemacore_manifest": json.dumps(stats, ensure_ascii=False)})
        stats["output"] = fin

    if not dry_run:
        exp_i8, exp_w4, min_gib = (108, 1236, 10.8) if recipe == "v2_dehydrated" else (396, 948, 12.0)
        assert stats["passthrough_int8_layers"] == exp_i8, f"Expected {exp_i8} INT8, got {stats['passthrough_int8_layers']}"
        assert stats["quantized_w4a8_layers"] == exp_w4, f"Expected {exp_w4} W4A8, got {stats['quantized_w4a8_layers']}"
        mono = verify_safetensors_monotonic(out_path)
        assert mono["monotonic"], f"mmgp#32 monotonic check failed: {mono}"
        out_gib = out_path.stat().st_size / (1024 ** 3)
        assert out_gib >= min_gib, f"Unexpectedly small W4A8 output ({out_gib:.2f} GiB); refusing to mark complete"
        manifest_p = out_path.parent / "distilled_w4a8_manifest.json"
        manifest_p.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[QuantizeDistilled] Manifest saved: {manifest_p}")
        if remove_src and dist_p.resolve() != out_path.resolve():
            dist_p.unlink(missing_ok=True)
            stats["removed_source"] = True
            print(f"[QuantizeDistilled] Verified output ({out_gib:.2f} GiB, monotonic=True); removed source INT8: {dist_p}")
    else:
        Path(fin["path"]).unlink(missing_ok=True)

    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Convert official LTX-2.5 distilled INT8 checkpoint to CinemaCore V2.0 Dehydrated W4A8 (11.50 GiB)")
    ap.add_argument("--src", default=None, help="Path to source distilled INT8 safetensors")
    ap.add_argument("--dst", default=None, help="Path to destination W4A8 safetensors")
    ap.add_argument("--recipe", choices=["v2_dehydrated", "v13_plan_b_plus"], default="v2_dehydrated", help="Quantization recipe (default: v2_dehydrated 11.50 GiB)")
    ap.add_argument("--dry-run", action="store_true", help="Test conversion on 3 blocks only")
    ap.add_argument("--remove-src", action="store_true", help="Delete source INT8 checkpoint AFTER full monotonic & layer-count verification")
    args = ap.parse_args()
    quantize_distilled_plan_b_plus(
        src_path=args.src,
        dst_path=args.dst,
        recipe=args.recipe,
        dry_run=args.dry_run,
        remove_src=args.remove_src,
    )
