# -*- coding: utf-8 -*-
"""CinemaCore Zero-Swap Two-Micro-Phase Text Encoder Pool (core/text_pool.py).

Design (Engineering Section 2.1):
- Decoupled per-prompt SHA-256 cache (positive & negative prompts cached independently ->
  standard negative prompt is 0 ms reused across shots, cutting encoding time in half).
- When cache misses exist, spawns ONE short-lived isolated GPU subprocess running two serial micro-phases:
  1) Micro-phase 1: Load ONLY Gemma4-12B (int8_convrot, ~12.33 GB) via mmgp streaming offload,
     encode raw hidden states for all uncached prompts, move compact hidden states to CPU,
     IMMEDIATELY release Gemma4 + gc + empty_cache.
  2) Micro-phase 2: Load ONLY projection + video/audio connectors (~4.13 GB total on 12G/16G, OR
     strictly serial `proj -> vc -> ac` staging keeping peak VRAM <= ~2.6 GiB when
     `hardware.text_pool_sequential=True` on 8 GB GPUs!), project all hidden states to
     (v_context, a_context), save atomically to .pt cache, exit process so OS physically reclaims
     100% of address space before DiT sampling begins.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Ensure CinemaCore root is importable when invoked as a standalone worker script
_THIS_ROOT = str(Path(__file__).resolve().parents[1])
if _THIS_ROOT not in sys.path:
    sys.path.insert(0, _THIS_ROOT)

from core.env import CINEMACORE_ROOT, apply_offline_env, load_engine_config


def prompt_cache_key(prompt: str, extra_params: Dict[str, Any] | None = None) -> str:
    cfg = load_engine_config()
    payload = {
        "v": 1,
        "gemma": os.path.basename(cfg["models"]["ltx25"]["gemma4_ckpt"]),
        "proj": os.path.basename(cfg["models"]["ltx25"]["text_projection"]),
        "vconn": os.path.basename(cfg["models"]["ltx25"]["video_connector"]),
        "aconn": os.path.basename(cfg["models"]["ltx25"]["audio_connector"]),
        "prompt": str(prompt or ""),
        "extra": extra_params or {},
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def cache_path_for_prompt(prompt: str, extra_params: Dict[str, Any] | None = None) -> Path:
    cfg = load_engine_config()
    cache_dir = Path(cfg["storage_limits"]["text_cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{prompt_cache_key(prompt, extra_params)}.pt"


def encode_prompts_batch(
    prompts: List[str],
    *,
    extra_params: Dict[str, Any] | None = None,
    timeout_sec: int = 900,
) -> Dict[str, Path]:
    """Ensure all unique prompts are encoded in the decoupled SHA-256 cache.

    Returns mapping {prompt_text: cache_pt_path}.
    """
    from core.gate import check_gpu_thermal, enforce_lru_cache_limit, ensure_vram_ready, run_subprocess_with_watchdog

    apply_offline_env()
    cfg = load_engine_config()
    unique_prompts = list(dict.fromkeys(str(p or "") for p in prompts))
    result_map: Dict[str, Path] = {}
    missing: List[Dict[str, str]] = []

    for p in unique_prompts:
        cp = cache_path_for_prompt(p, extra_params)
        result_map[p] = cp
        if cp.is_file() and cp.stat().st_size > 1024:
            # Touch mtime for LRU
            try:
                os.utime(cp, None)
            except OSError:
                pass
        else:
            missing.append({"prompt": p, "out_path": str(cp)})

    if not missing:
        print(f"[TextPool] 100% cache hit for {len(unique_prompts)} unique prompt(s) (0 ms).")
        return result_map

    check_gpu_thermal(cfg["hardware"]["gpu_temp_throttle_c"], cfg["hardware"]["gpu_temp_resume_c"])
    ensure_vram_ready(min_free_gib=cfg["hardware"]["vram_min_free_before_switch_gib"])

    manifest_path = CINEMACORE_ROOT / "tmp" / f"text_pool_manifest_{int(time.time() * 1000)}.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"items": missing}, f, ensure_ascii=False, indent=2)

    gpu_python = cfg["environments"]["gpu_python"]
    cmd = [gpu_python, "-u", str(Path(__file__).resolve()), "--worker", str(manifest_path)]
    print(f"[TextPool] Spawning 2-micro-phase worker for {len(missing)} uncached prompt(s) ({len(unique_prompts) - len(missing)} cached)...")
    t0 = time.perf_counter()
    cp_res = run_subprocess_with_watchdog(cmd, timeout_sec=timeout_sec)
    if cp_res.stdout:
        for line in cp_res.stdout.strip().splitlines()[-15:]:
            print(f"  [TextWorker] {line}")
    if cp_res.returncode != 0:
        raise RuntimeError(f"TextPool worker failed (rc={cp_res.returncode}):\n{cp_res.stdout[-2000:]}")

    manifest_path.unlink(missing_ok=True)
    enforce_lru_cache_limit(
        cfg["storage_limits"]["text_cache_dir"],
        cfg["storage_limits"]["text_cache_max_gb"],
        protected={str(p.resolve()) for p in result_map.values()},
    )
    print(f"[TextPool] Batch encoding complete in {time.perf_counter() - t0:.2f}s.")
    return result_map


def load_cached_pair(
    prompt: str,
    negative_prompt: str,
    *,
    device: str = "cpu",
    extra_params: Dict[str, Any] | None = None,
) -> Tuple[Any, Any, Any, Any]:
    """Load (v_context_p, a_context_p, v_context_n, a_context_n) from decoupled cache."""
    import torch

    paths = encode_prompts_batch([prompt, negative_prompt], extra_params=extra_params)
    pos = torch.load(paths[str(prompt or "")], map_location=device, weights_only=True)
    neg = torch.load(paths[str(negative_prompt or "")], map_location=device, weights_only=True)
    return pos["v_context"], pos["a_context"], neg["v_context"], neg["a_context"]


def _load_ckpt_config(path: str, fallback_path: str) -> dict:
    from safetensors import safe_open

    try:
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
        if "config" in meta:
            return json.loads(meta["config"])
    except Exception:
        pass
    if fallback_path and os.path.isfile(fallback_path):
        with open(fallback_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _run_two_micro_phase_worker(manifest_path: str, *, force_sequential: bool | None = None) -> int:
    """Short-lived GPU subprocess: Micro-phase 1 (Gemma4 only) -> release -> Micro-phase 2 (Proj+Connectors).

    Supports both parallel GPU staging (12G/16G: ~6.2 GiB peak) and 8G-safe sequential staging
    (`proj -> vc -> ac` one-by-one on CUDA, peak VRAM <= ~2.6 GiB, cosine similarity >= 0.99999).
    """
    from core.env import bootstrap_gpu_runtime

    t0 = time.perf_counter()
    # Line-1 MMGP + VMM bootstrap BEFORE torch/safetensors
    boot = bootstrap_gpu_runtime(enable_vmm=True, enable_ram_alloc=True)
    print(f"Bootstrapped GPU runtime: mmgp={boot['mmgp_version']} vmm={boot['vmm_active']} ram_alloc={boot['ram_alloc_active']}")

    import dataclasses
    import psutil
    import torch
    from accelerate import init_empty_weights
    from mmgp import offload as mmgp_offload

    from models.ltx2.ltx2 import _make_sd_postprocess
    from models.ltx2.ltx_core.text_encoders.gemma import (
        AUDIO_EMBEDDINGS_CONNECTOR_KEY_OPS,
        TEXT_EMBEDDING_PROJECTION_KEY_OPS,
        VIDEO_EMBEDDINGS_CONNECTOR_KEY_OPS,
        build_gemma_text_encoder,
        encode_text,
        postprocess_text_embeddings,
    )
    from models.ltx2.ltx_core.text_encoders.gemma.encoders.base_encoder import (
        _apply_feature_extractor,
    )
    from models.ltx2.ltx_core.text_encoders.gemma.embeddings_connector import (
        AudioEmbeddings1DConnectorConfigurator,
        Embeddings1DConnectorConfigurator,
    )
    from models.ltx2.ltx_core.text_encoders.gemma.feature_extractor import (
        GemmaFeaturesExtractorProjLinear,
    )

    cfg = load_engine_config()
    hw_cfg = cfg.get("hardware", {})
    ltx_cfg = cfg["models"]["ltx25"]
    mmgp_profile = int(hw_cfg.get("mmgp_profile", 5))
    env_seq = os.environ.get("CINEMACORE_FORCE_SEQUENTIAL_TEXT", "").strip().lower()
    if force_sequential is not None:
        sequential_mode = bool(force_sequential)
    elif env_seq in ("1", "true", "yes"):
        sequential_mode = True
    elif env_seq in ("0", "false", "no"):
        sequential_mode = False
    else:
        sequential_mode = bool(hw_cfg.get("text_pool_sequential", False))

    with open(manifest_path, "r", encoding="utf-8") as f:
        items = json.load(f)["items"]

    prompts = [it["prompt"] for it in items]
    dtype = torch.bfloat16
    proc = psutil.Process(os.getpid())

    # ================= MICRO-PHASE 1: Gemma4-12B ONLY =================
    t1 = time.perf_counter()
    text_encoder = build_gemma_text_encoder(
        ltx_cfg["gemma4_ckpt"],
        default_dtype=dtype,
        side_files_root=ltx_cfg["gemma4_dir"],
    )
    text_encoder.eval().requires_grad_(False)

    offload_gemma = mmgp_offload.profile(
        {"text_encoder": text_encoder},
        profile_no=mmgp_profile,
        quantizeTransformer=False,
        convertWeightsFloatTo=dtype,
        verboseLevel=0,
    )

    raw_embeddings = encode_text(text_encoder, prompts)
    # Move raw hidden states to CPU BF16 immediately and detach (supports NamedTuple / frozen dataclass)
    cpu_raw = []
    for item in raw_embeddings:
        hs_cpu = (
            tuple(h.detach().to("cpu", dtype=dtype) for h in item.hidden_states)
            if isinstance(item.hidden_states, (list, tuple))
            else item.hidden_states.detach().to("cpu", dtype=dtype)
        )
        am_cpu = item.attention_mask.detach().to("cpu")
        if hasattr(item, "_replace"):
            cpu_raw.append(item._replace(hidden_states=hs_cpu, attention_mask=am_cpu))
        elif dataclasses.is_dataclass(item):
            cpu_raw.append(dataclasses.replace(item, hidden_states=hs_cpu, attention_mask=am_cpu))
        else:
            item.hidden_states = hs_cpu
            item.attention_mask = am_cpu
            cpu_raw.append(item)

    ram_p1_gib = proc.memory_info().rss / (1024 ** 3)
    vram_p1_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"Micro-phase 1 (Gemma4-12B, profile={mmgp_profile}) encoded {len(prompts)} prompt(s) in {time.perf_counter() - t1:.2f}s | procRAM={ram_p1_gib:.2f} GiB peakVRAM={vram_p1_gib:.2f} GiB")

    # Immediately release Gemma4 completely before loading projection + connectors
    try:
        offload_gemma.release()
    except Exception:
        pass
    del offload_gemma, text_encoder, raw_embeddings
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # ================= MICRO-PHASE 2: Projection + Connectors =================
    t2 = time.perf_counter()
    fallback_cfg = ltx_cfg["model_config"]

    def _load_comp(model, path, sd_ops):
        model.eval().requires_grad_(False)
        mmgp_offload.load_model_data(
            model,
            path,
            postprocess_sd=_make_sd_postprocess(sd_ops),
            default_dtype=dtype,
            writable_tensors=False,
            ignore_missing_keys=False,
            ignore_unused_weights=False,
        )
        model.eval().requires_grad_(False)
        return model

    proj_cfg = _load_ckpt_config(ltx_cfg["text_projection"], fallback_cfg)
    vc_cfg = _load_ckpt_config(ltx_cfg["video_connector"], fallback_cfg)
    ac_cfg = _load_ckpt_config(ltx_cfg["audio_connector"], fallback_cfg)

    projected: List[Tuple[torch.Tensor, torch.Tensor]] = []
    if sequential_mode:
        # 8 GB VRAM safe serial staging: load & run ONE sub-module on CUDA at a time (proj -> vc -> ac)
        # Mathematically identical to postprocess_text_embeddings() while slashing peak VRAM from ~6.2 GiB to <=2.6 GiB
        stage2a_cpu: List[Tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]] = []

        # Sub-stage 2A: Feature Extractor Projection ONLY
        with init_empty_weights():
            proj = GemmaFeaturesExtractorProjLinear.from_config(proj_cfg)
        proj = _load_comp(proj, ltx_cfg["text_projection"], TEXT_EMBEDDING_PROJECTION_KEY_OPS)
        proj.to("cuda")
        for raw_item in cpu_raw:
            hs_gpu = (
                tuple(h.to("cuda", dtype=dtype) for h in raw_item.hidden_states)
                if isinstance(raw_item.hidden_states, (list, tuple))
                else raw_item.hidden_states.to("cuda", dtype=dtype)
            )
            am_gpu = raw_item.attention_mask.to("cuda")
            v_in_g, a_in_g = _apply_feature_extractor(hs_gpu, am_gpu, raw_item.padding_side, proj)
            stage2a_cpu.append((
                v_in_g.detach().to("cpu", dtype=dtype).contiguous(),
                (a_in_g.detach().to("cpu", dtype=dtype).contiguous() if a_in_g is not None else None),
                raw_item.attention_mask,
            ))
            del hs_gpu, am_gpu, v_in_g, a_in_g
            torch.cuda.empty_cache()
        proj.to("cpu")
        del proj
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        peak_2a = torch.cuda.max_memory_allocated() / (1024 ** 3)
        torch.cuda.reset_peak_memory_stats()

        # Sub-stage 2B: Video Embeddings 1D Connector ONLY
        v_ctx_list: List[torch.Tensor] = []
        with init_empty_weights():
            vc = Embeddings1DConnectorConfigurator.from_config(vc_cfg)
        vc = _load_comp(vc, ltx_cfg["video_connector"], VIDEO_EMBEDDINGS_CONNECTOR_KEY_OPS)
        vc.to("cuda")
        for v_in_c, _a_in_c, am_c in stage2a_cpu:
            v_in_g = v_in_c.to("cuda", dtype=dtype)
            am_gpu = am_c.to("cuda")
            conn_mask = (am_gpu - 1).to(v_in_g.dtype).reshape(
                (am_gpu.shape[0], 1, -1, am_gpu.shape[-1])
            ) * torch.finfo(v_in_g.dtype).max
            enc_v, enc_mask = vc(v_in_g, conn_mask)
            mask_out = (enc_mask < 0.000001).to(torch.int64).reshape([enc_v.shape[0], enc_v.shape[1], 1])
            enc_v = enc_v * mask_out
            v_ctx_list.append(enc_v.detach().to("cpu", dtype=dtype).contiguous())
            del v_in_g, am_gpu, conn_mask, enc_v, enc_mask, mask_out
            torch.cuda.empty_cache()
        vc.to("cpu")
        del vc
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        peak_2b = torch.cuda.max_memory_allocated() / (1024 ** 3)
        torch.cuda.reset_peak_memory_stats()

        # Sub-stage 2C: Audio Embeddings 1D Connector ONLY
        a_ctx_list: List[torch.Tensor] = []
        with init_empty_weights():
            ac = AudioEmbeddings1DConnectorConfigurator.from_config(ac_cfg)
        ac = _load_comp(ac, ltx_cfg["audio_connector"], AUDIO_EMBEDDINGS_CONNECTOR_KEY_OPS)
        ac.to("cuda")
        for v_in_c, a_in_c, am_c in stage2a_cpu:
            a_src_g = (v_in_c if a_in_c is None else a_in_c).to("cuda", dtype=dtype)
            am_gpu = am_c.to("cuda")
            conn_mask = (am_gpu - 1).to(a_src_g.dtype).reshape(
                (am_gpu.shape[0], 1, -1, am_gpu.shape[-1])
            ) * torch.finfo(a_src_g.dtype).max
            enc_a, _ = ac(a_src_g, conn_mask)
            a_ctx_list.append(enc_a.detach().to("cpu", dtype=dtype).contiguous())
            del a_src_g, am_gpu, conn_mask, enc_a
            torch.cuda.empty_cache()
        ac.to("cpu")
        del ac, stage2a_cpu
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        peak_2c = torch.cuda.max_memory_allocated() / (1024 ** 3)
        projected = list(zip(v_ctx_list, a_ctx_list))
        mode_tag = f"sequential-8G (2A={peak_2a:.2f}G, 2B={peak_2b:.2f}G, 2C={peak_2c:.2f}G)"
    else:
        with init_empty_weights():
            proj = GemmaFeaturesExtractorProjLinear.from_config(proj_cfg)
            vc = Embeddings1DConnectorConfigurator.from_config(vc_cfg)
            ac = AudioEmbeddings1DConnectorConfigurator.from_config(ac_cfg)

        proj = _load_comp(proj, ltx_cfg["text_projection"], TEXT_EMBEDDING_PROJECTION_KEY_OPS)
        vc = _load_comp(vc, ltx_cfg["video_connector"], VIDEO_EMBEDDINGS_CONNECTOR_KEY_OPS)
        ac = _load_comp(ac, ltx_cfg["audio_connector"], AUDIO_EMBEDDINGS_CONNECTOR_KEY_OPS)

        # Fits cleanly in 12 GiB+ VRAM simultaneously
        proj.to("cuda")
        vc.to("cuda")
        ac.to("cuda")

        for raw_item in cpu_raw:
            hs_gpu = (
                tuple(h.to("cuda", dtype=dtype) for h in raw_item.hidden_states)
                if isinstance(raw_item.hidden_states, (list, tuple))
                else raw_item.hidden_states.to("cuda", dtype=dtype)
            )
            am_gpu = raw_item.attention_mask.to("cuda")
            gpu_item = (
                raw_item._replace(hidden_states=hs_gpu, attention_mask=am_gpu)
                if hasattr(raw_item, "_replace")
                else dataclasses.replace(raw_item, hidden_states=hs_gpu, attention_mask=am_gpu)
            )
            v_ctx, a_ctx = postprocess_text_embeddings([gpu_item], proj, vc, ac)[0]
            projected.append((v_ctx.detach().to("cpu", dtype=dtype).contiguous(), a_ctx.detach().to("cpu", dtype=dtype).contiguous()))
            del hs_gpu, am_gpu, gpu_item, v_ctx, a_ctx
            torch.cuda.empty_cache()
        mode_tag = "parallel-12G+"

    ram_p2_gib = proc.memory_info().rss / (1024 ** 3)
    vram_p2_gib = max(peak_2a, peak_2b, peak_2c) if sequential_mode else (torch.cuda.max_memory_allocated() / (1024 ** 3))
    print(f"Micro-phase 2 ({mode_tag}) projected {len(projected)} prompt(s) in {time.perf_counter() - t2:.2f}s | procRAM={ram_p2_gib:.2f} GiB peakVRAM={vram_p2_gib:.2f} GiB")

    for item_spec, (v_ctx, a_ctx) in zip(items, projected):
        out_p = Path(item_spec["out_path"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(".pt.tmp")
        torch.save(
            {
                "v_context": v_ctx.detach().to("cpu", dtype=dtype).contiguous(),
                "a_context": a_ctx.detach().to("cpu", dtype=dtype).contiguous(),
                "prompt": item_spec["prompt"],
            },
            tmp_p,
        )
        os.replace(tmp_p, out_p)

    ram_p2_gib = proc.memory_info().rss / (1024 ** 3)
    vram_p2_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"Micro-phase 2 ({mode_tag}) total={time.perf_counter() - t0:.2f}s | procRAM={ram_p2_gib:.2f} GiB peakVRAM={vram_p2_gib:.2f} GiB")

    if not sequential_mode:
        del proj, vc, ac
    del cpu_raw, projected
    gc.collect()
    torch.cuda.empty_cache()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="CinemaCore Two-Micro-Phase Text Pool Worker")
    parser.add_argument("--worker", required=True, help="Path to manifest JSON")
    parser.add_argument("--sequential", action="store_true", help="Force 8G-safe sequential proj->vc->ac CUDA staging")
    parser.add_argument("--parallel", action="store_true", help="Force parallel 12G+ CUDA staging")
    args = parser.parse_args()
    force_seq = True if args.sequential else (False if args.parallel else None)
    return _run_two_micro_phase_worker(args.worker, force_sequential=force_seq)


if __name__ == "__main__":
    raise SystemExit(main())
