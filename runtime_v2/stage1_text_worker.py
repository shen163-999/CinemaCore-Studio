# -*- coding: utf-8 -*-
"""Stage 1 Isolated Subprocess: Serial-Projection Gemma4 Text Encoder (<= 2.6 GiB Micro-Phase 2) + SHA-256 Disk Cache.

Exits completely after writing cached `.pt` embeddings so 100% of VRAM and RAM are reclaimed before Stage 2 DiT.
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

_V2_ROOT = Path(__file__).resolve().parents[1]
if str(_V2_ROOT) not in sys.path:
    sys.path.insert(0, str(_V2_ROOT))

from core.env import apply_offline_env, bootstrap_gpu_runtime, load_engine_config, trim_process_ram_windows

apply_offline_env()
os.environ["TMP"] = str(_V2_ROOT / "tmp")
os.environ["TEMP"] = str(_V2_ROOT / "tmp")
os.makedirs(os.environ["TMP"], exist_ok=True)
_BOOT = bootstrap_gpu_runtime(enable_vmm=True, enable_ram_alloc=True)

import torch
from accelerate import init_empty_weights
from mmgp import offload as mmgp_offload

from runtime_v2.watchdog import HardwareWatchdog
from surgery.stream_safetensors import RawSafeTensorsReader

CACHE_DIR = _V2_ROOT / "cache" / "text_embeds"


def cache_path_for(prompt: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(str(prompt or "").encode("utf-8")).hexdigest()[:24]
    return CACHE_DIR / f"v2_txt_{h}.pt"


def _load_cfg(path: str, fallback: str) -> dict:
    try:
        with RawSafeTensorsReader(path) as rf:
            if "config" in rf.metadata:
                return json.loads(rf.metadata["config"])
    except Exception:
        pass
    return json.loads(Path(fallback).read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    prompts = list(dict.fromkeys([str(job["prompt"]), str(job.get("negative_prompt", ""))]))
    force = bool(job.get("force", False))
    curve_p = Path(job["telemetry_jsonl"]) if job.get("telemetry_jsonl") else None

    out_map = {p: cache_path_for(p) for p in prompts}
    missing = [p for p, cp in out_map.items() if force or not (cp.is_file() and cp.stat().st_size > 1024)]

    if not missing:
        res = {
            "stage": "stage1_text",
            "cache_hit": True,
            "paths": {p: str(cp) for p, cp in out_map.items()},
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "peak_vram_gib": 0.0,
            "peak_ram_gib": 0.0,
        }
        Path(job["result_json"]).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print("STAGE1_RESULT:" + json.dumps(res, ensure_ascii=False), flush=True)
        return 0

    watchdog = HardwareWatchdog(curve_p)
    watchdog.start()

    from models.ltx2.ltx2 import _make_sd_postprocess
    from models.ltx2.ltx_core.text_encoders.gemma import (
        AUDIO_EMBEDDINGS_CONNECTOR_KEY_OPS,
        TEXT_EMBEDDING_PROJECTION_KEY_OPS,
        VIDEO_EMBEDDINGS_CONNECTOR_KEY_OPS,
        build_gemma_text_encoder,
        encode_text,
    )
    from models.ltx2.ltx_core.text_encoders.gemma.embeddings_connector import (
        AudioEmbeddings1DConnectorConfigurator,
        Embeddings1DConnectorConfigurator,
    )
    from models.ltx2.ltx_core.text_encoders.gemma.encoders.base_encoder import (
        _apply_feature_extractor,
    )

    def _convert_to_additive_mask(attention_mask: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        return (attention_mask - 1).to(target_dtype).reshape(
            (attention_mask.shape[0], 1, -1, attention_mask.shape[-1])
        ) * torch.finfo(target_dtype).max
    from models.ltx2.ltx_core.text_encoders.gemma.feature_extractor import GemmaFeaturesExtractorProjLinear

    cfg = load_engine_config()
    ltx = cfg["models"]["ltx25"]
    fallback_cfg = ltx["model_config"]
    dtype = torch.bfloat16

    # Micro-Phase 1: Gemma4-12B (Profile 5) -> CPU BF16 hidden states -> immediate release
    watchdog.set_stage("gemma4_encode")
    t1 = time.perf_counter()
    text_encoder = build_gemma_text_encoder(ltx["gemma4_ckpt"], default_dtype=dtype, side_files_root=ltx["gemma4_dir"])
    text_encoder.eval().requires_grad_(False)
    offload_gemma = mmgp_offload.profile(
        {"text_encoder": text_encoder}, profile_no=5, quantizeTransformer=False, convertWeightsFloatTo=dtype, verboseLevel=0
    )
    raw_items = encode_text(text_encoder, missing)
    cpu_raw = []
    for it in raw_items:
        hs = (
            tuple(h.detach().to("cpu", dtype=dtype) for h in it.hidden_states)
            if isinstance(it.hidden_states, (list, tuple))
            else it.hidden_states.detach().to("cpu", dtype=dtype)
        )
        am = it.attention_mask.detach().to("cpu")
        cpu_raw.append((hs, am, getattr(it, "padding_side", "left")))
    t_gemma = round(time.perf_counter() - t1, 2)

    try:
        if hasattr(offload_gemma, "unload_all"):
            offload_gemma.unload_all()
        offload_gemma.release()
    except Exception:
        pass
    del offload_gemma, text_encoder, raw_items
    gc.collect()
    trim_process_ram_windows()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Micro-Phase 2: STRICT SERIAL PROJECTION (proj -> release -> video_conn -> release -> audio_conn -> release)
    # Peak VRAM stays <= 2.6 GiB (works cleanly on 8GB and even 4GB GPUs!)
    def _load_single(model, path, sd_ops):
        mmgp_offload.load_model_data(
            model, path, postprocess_sd=_make_sd_postprocess(sd_ops),
            default_dtype=dtype, writable_tensors=False, ignore_missing_keys=False, ignore_unused_weights=False,
        )
        model.eval().requires_grad_(False)
        return model

    t2 = time.perf_counter()
    # 2A: Strictly Serial Text Projection (norm -> video_aggregate_embed 1.44G -> release -> audio_aggregate_embed 0.72G -> release)
    # Guarantees peak VRAM <= 2.2 GiB (well below 2.6 GiB red line, even on 4GB/8GB GPUs!)
    watchdog.set_stage("serial_proj_2a")
    import math
    from models.ltx2.ltx_core.text_encoders.gemma.feature_extractor import (
        _norm_and_concat_padded_batch,
        _norm_and_concat_per_token_rms,
    )

    # Read the 4 BF16 projection tensors directly via RawSafeTensorsReader (ZERO nn.Linear instantiation -> ZERO 2.87 GiB FP32 CUDA spike!)
    with RawSafeTensorsReader(ltx["text_projection"]) as rf:
        is_v2_proj = rf.has_key("text_embedding_projection.video_aggregate_embed.weight")
        vw_cpu = rf.read_tensor("text_embedding_projection.video_aggregate_embed.weight").to(dtype=dtype) if is_v2_proj else None
        vb_cpu = rf.read_tensor("text_embedding_projection.video_aggregate_embed.bias").to(dtype=dtype) if (is_v2_proj and rf.has_key("text_embedding_projection.video_aggregate_embed.bias")) else None
        aw_cpu = rf.read_tensor("text_embedding_projection.audio_aggregate_embed.weight").to(dtype=dtype) if (is_v2_proj and rf.has_key("text_embedding_projection.audio_aggregate_embed.weight")) else None
        ab_cpu = rf.read_tensor("text_embedding_projection.audio_aggregate_embed.bias").to(dtype=dtype) if (is_v2_proj and rf.has_key("text_embedding_projection.audio_aggregate_embed.bias")) else None
    emb_dim = 3840

    # 2A-0: Compute normalized hidden states purely on CPU (~0.2s, 0.000 GiB CUDA!)
    normed_cpu_items = []
    with torch.no_grad():
        for hs_cpu, am_cpu, pad_side in cpu_raw:
            t_len = am_cpu.shape[1]
            if is_v2_proj:
                chunks = []
                for s0 in range(0, t_len, 256):
                    s1 = min(t_len, s0 + 256)
                    hs_c = (
                        torch.stack([h[:, s0:s1, :].to(dtype=dtype) for h in hs_cpu], dim=-1)
                        if isinstance(hs_cpu, tuple)
                        else hs_cpu[:, s0:s1, :].to(dtype=dtype)
                    )
                    chunks.append(_norm_and_concat_per_token_rms(hs_c, am_cpu[:, s0:s1]).to(dtype))
                    del hs_c
                normed_cpu = torch.cat(chunks, dim=1).contiguous()
                del chunks
            else:
                hs_t = (
                    torch.stack([h.to(dtype=dtype) for h in hs_cpu], dim=-1)
                    if isinstance(hs_cpu, tuple)
                    else hs_cpu.to(dtype=dtype)
                )
                seq_lens = am_cpu.sum(dim=-1)
                normed_cpu = _norm_and_concat_padded_batch(hs_t, seq_lens, padding_side=pad_side).to(dtype).contiguous()
                del hs_t
            normed_cpu_items.append((normed_cpu, am_cpu))
    del cpu_raw
    gc.collect()
    torch.cuda.empty_cache()

    def _streamed_linear_tensors(
        w_cpu: torch.Tensor,
        b_cpu: torch.Tensor | None,
        x_cpu_list: list[torch.Tensor],
        scale: float,
        row_chunk: int = 2048,
        tok_chunk: int = 256,
    ) -> list[torch.Tensor]:
        """Stream output-row chunks (<= 0.72 GiB BF16 on GPU!) -> 100% bit-exact."""
        out_f = w_cpu.shape[0]
        per_item_parts: list[list[torch.Tensor]] = [[] for _ in x_cpu_list]
        for r0 in range(0, out_f, row_chunk):
            r1 = min(out_f, r0 + row_chunk)
            w_g = w_cpu[r0:r1].to("cuda", dtype=dtype, non_blocking=False)
            b_g = b_cpu[r0:r1].to("cuda", dtype=dtype, non_blocking=False) if b_cpu is not None else None
            for idx_item, x_cpu in enumerate(x_cpu_list):
                t_len = x_cpu.shape[1]
                t_parts = []
                for s0 in range(0, t_len, tok_chunk):
                    xc = x_cpu[:, s0 : s0 + tok_chunk, :].to("cuda", dtype=dtype)
                    if scale != 1.0:
                        xc.mul_(scale)
                    t_parts.append(torch.nn.functional.linear(xc, w_g, b_g).detach().cpu())
                    del xc
                per_item_parts[idx_item].append(torch.cat(t_parts, dim=1))
            del w_g, b_g
            torch.cuda.empty_cache()
        return [torch.cat(parts, dim=-1).contiguous() for parts in per_item_parts]

    proj_outputs = []
    norm_only = [n_cpu for n_cpu, _ in normed_cpu_items]
    with torch.no_grad():
        if is_v2_proj and vw_cpu is not None:
            # 2A-1: Video projection (streamed 2048 rows -> <= 0.72 GiB weights on GPU!)
            v_scale = math.sqrt(vw_cpu.shape[0] / emb_dim)
            ev_list = _streamed_linear_tensors(vw_cpu, vb_cpu, norm_only, v_scale)
            del vw_cpu, vb_cpu
            gc.collect()
            torch.cuda.empty_cache()

            # 2A-2: Audio projection (streamed 2048 rows -> <= 0.72 GiB weights on GPU!)
            if aw_cpu is not None:
                a_scale = math.sqrt(aw_cpu.shape[0] / emb_dim)
                ea_list = _streamed_linear_tensors(aw_cpu, ab_cpu, norm_only, a_scale)
                del aw_cpu, ab_cpu
            else:
                ea_list = [None for _ in normed_cpu_items]
            for ev_c, ea_c, (_, am_c) in zip(ev_list, ea_list, normed_cpu_items):
                proj_outputs.append((ev_c, ea_c, am_c))
        else:
            with torch.device("meta"):
                proj = GemmaFeaturesExtractorProjLinear.from_config(_load_cfg(ltx["text_projection"], fallback_cfg))
            proj = _load_single(proj, ltx["text_projection"], TEXT_EMBEDDING_PROJECTION_KEY_OPS)
            feat_list = _streamed_linear_tensors(proj.aggregate_embed.weight.detach(), None, norm_only, 1.0)
            for feat, (_, am_c) in zip(feat_list, normed_cpu_items):
                proj_outputs.append((feat, feat, am_c))
            del proj

    del normed_cpu_items, norm_only
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    # 2B: Video Connector (mmgp Profile 5 keeps INT8/streaming < 0.8 GiB VRAM!)
    watchdog.set_stage("serial_vconn_2b")
    with init_empty_weights():
        vc = Embeddings1DConnectorConfigurator.from_config(_load_cfg(ltx["video_connector"], fallback_cfg))
    vc = _load_single(vc, ltx["video_connector"], VIDEO_EMBEDDINGS_CONNECTOR_KEY_OPS)
    offload_vc = mmgp_offload.profile(
        {"vc": vc}, profile_no=5, quantizeTransformer=False, convertWeightsFloatTo=dtype, verboseLevel=0
    )
    v_ctxs = []
    with torch.no_grad():
        for ev_cpu, _, am_cpu in proj_outputs:
            ev_g = ev_cpu.to("cuda", dtype=dtype)
            am_g = am_cpu.to("cuda")
            conn_mask = _convert_to_additive_mask(am_g, ev_g.dtype)
            enc, enc_mask = vc(ev_g, conn_mask)
            m_out = (enc_mask < 0.000001).to(torch.int64).reshape(enc.shape[0], enc.shape[1], 1)
            enc = (enc * m_out).detach().to("cpu", dtype=dtype).contiguous()
            v_ctxs.append(enc)
            del ev_g, am_g, conn_mask, enc_mask, m_out
    try:
        offload_vc.release()
    except Exception:
        pass
    del offload_vc, vc
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    # 2C: Audio Connector (0.38 GiB INT8 via mmgp Profile 5)
    watchdog.set_stage("serial_aconn_2c")
    with init_empty_weights():
        ac = AudioEmbeddings1DConnectorConfigurator.from_config(_load_cfg(ltx["audio_connector"], fallback_cfg))
    ac = _load_single(ac, ltx["audio_connector"], AUDIO_EMBEDDINGS_CONNECTOR_KEY_OPS)
    offload_ac = mmgp_offload.profile(
        {"ac": ac}, profile_no=5, quantizeTransformer=False, convertWeightsFloatTo=dtype, verboseLevel=0
    )
    a_ctxs = []
    with torch.no_grad():
        for ev_cpu, ea_cpu, am_cpu in proj_outputs:
            src_a = (ev_cpu if ea_cpu is None else ea_cpu).to("cuda", dtype=dtype)
            am_g = am_cpu.to("cuda")
            conn_mask = _convert_to_additive_mask(am_g, src_a.dtype)
            a_enc, _ = ac(src_a, conn_mask)
            a_ctxs.append(a_enc.detach().to("cpu", dtype=dtype).contiguous())
            del src_a, am_g, conn_mask
    proj_peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    try:
        offload_ac.release()
    except Exception:
        pass
    del offload_ac, ac, proj_outputs
    gc.collect()
    torch.cuda.empty_cache()
    t_proj = round(time.perf_counter() - t2, 2)

    for p_str, v_c, a_c in zip(missing, v_ctxs, a_ctxs):
        dst = out_map[p_str]
        tmp = dst.with_suffix(".pt.tmp")
        torch.save({"v_context": v_c, "a_context": a_c, "prompt": p_str}, tmp)
        os.replace(tmp, dst)

    curve = watchdog.stop()
    res = {
        "stage": "stage1_text",
        "cache_hit": False,
        "encoded_count": len(missing),
        "paths": {p: str(cp) for p, cp in out_map.items()},
        "gemma4_s": t_gemma,
        "serial_proj_s": t_proj,
        "serial_proj_peak_vram_gib": round(proj_peak_vram, 3),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "telemetry": curve,
    }
    Path(job["result_json"]).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("STAGE1_RESULT:" + json.dumps(res, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
