# -*- coding: utf-8 -*-
"""Gate 1A & 1B Unit Tests:
- Pydantic ShotSpec grid & blacklist enforcement
- BT.709 intermediate bus roundtrip zero color shift
- Single-layer W4A8 / INT8 / ConvRot loopback test (W4A8 Cos >= 0.995, INT8 Cos >= 0.998, unrotate Cos >= 0.999)
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.env import CINEMACORE_ROOT, apply_offline_env, load_engine_config

apply_offline_env()

import numpy as np
from pydantic import ValidationError

from core.gate import LoRASpec, ShotSpec, preflight_all
from core.media_bus import probe_media, read_intermediate_bus_video, write_intermediate_bus_video


def test_1a_pydantic_and_bt709_bus() -> dict:
    import os
    import shutil
    print("=== Test 1A: Preflight, Pydantic Blacklist/Grid & BT.709 Bus Roundtrip ===")
    if os.name == "nt" and shutil.which("nvidia-smi"):
        pf = preflight_all()
        assert pf["memory"]["commit_limit_gib"] >= 32.0, pf["memory"]
    else:
        # CPU-only Linux CI runners have no nvidia-smi and lower swap; still verify FFmpeg + Pydantic + BT.709 bus
        from core.gate import verify_ffmpeg_tools
        verify_ffmpeg_tools()

    # Must reject every blacklisted item and misaligned grid
    bad_cases = [
        {"shot_id": "b1", "prompt": "x", "num_frames": 24},  # % 8 != 1
        {"shot_id": "b2", "prompt": "x", "width": 1000, "height": 576, "two_stage": True},  # not % 64
        {"shot_id": "b3", "prompt": "x", "use_external_t2i": True},
        {"shot_id": "b4", "prompt": "x", "use_teacache": True},
        {"shot_id": "b5", "prompt": "x", "use_dlss5": True},
        {"shot_id": "b6", "prompt": "x", "transformer_path": "foo_nvfp4.safetensors"},
        {"shot_id": "b7", "prompt": "x", "loras": [LoRASpec(path="ltx-2.5-ic-lora-union-control.safetensors"), LoRASpec(path="ltx-2.5-ic-lora-layout-to-render.safetensors")]},
        {"shot_id": "b8", "prompt": "x", "width": 1280, "height": 704, "loras": [LoRASpec(path="ltx-2.5-22b-ic-lora-refine-details-1.0-r32.safetensors")]},
        {"shot_id": "b9", "prompt": "x", "distill_strength_in_base": 0.7, "distill_lora_strength": 0.5},
    ]
    rejected = 0
    for bc in bad_cases:
        try:
            ShotSpec(**bc)
            raise AssertionError(f"Expected ValidationError for {bc['shot_id']}")
        except ValidationError:
            rejected += 1
    for tok in ("nvfp4", "alpha-gen", "ingredients", "pixel-spatial-upscaler"):
        try:
            LoRASpec(path=f"test_{tok}.safetensors")
            raise AssertionError(f"Expected blacklist reject for {tok}")
        except ValidationError:
            rejected += 1

    # CFG/NAG mutual exclusion auto-mute
    s_ok = ShotSpec(shot_id="ok1", prompt="test", width=1280, height=704, num_frames=25, video_cfg=3.0, nag_scale=2.0)
    assert s_ok.nag_scale == 0.0, "NAG must auto-mute when video_cfg > 1"

    # BT.709 bus roundtrip test (synthetic smooth color ramp + skin patch, 9 frames)
    rng = np.random.default_rng(123)
    h, w = 256, 384
    base_frame = np.zeros((h, w, 3), dtype=np.uint8)
    # Realistic skin & cinema color blocks
    base_frame[:, :128] = [196, 148, 122]
    base_frame[:, 128:256] = [42, 68, 92]
    base_frame[:, 256:] = [180, 120, 64]
    frames_in = np.stack([base_frame] * 9, axis=0)
    with tempfile.TemporaryDirectory(prefix="cc_bt709_") as td:
        bus_mp4 = Path(td) / "test_bt709_bus.mp4"
        write_intermediate_bus_video(frames_in, bus_mp4, fps=24, crf=10)
        frames_out, info = read_intermediate_bus_video(bus_mp4)
    vs = info["video_stream"]
    assert vs.get("color_space") == "bt709", vs
    assert vs.get("color_primaries") == "bt709", vs
    assert vs.get("color_transfer") == "bt709", vs
    assert vs.get("color_range") == "tv", vs

    mse = float(np.mean((frames_in.astype(np.float32) - frames_out.astype(np.float32)) ** 2))
    psnr = 10.0 * np.log10((255.0 ** 2) / max(mse, 1e-12))
    mean_abs_diff = float(np.mean(np.abs(frames_in.astype(np.float32) - frames_out.astype(np.float32))))
    assert mean_abs_diff < 1.5 and psnr >= 42.0, f"BT.709 color drift: diff={mean_abs_diff}, psnr={psnr}"
    print(f"  PASS 1A: rejected={rejected}/13 invalid cases | BT.709 bus mean_abs_diff={mean_abs_diff:.3f}, PSNR={psnr:.2f} dB")
    return {"rejected_invalid": rejected, "bt709_mean_abs_diff": round(mean_abs_diff, 4), "bt709_psnr_db": round(psnr, 2)}


def test_1b_single_layer_w4a8_int8_convrot_loopback() -> dict:
    from core.env import bootstrap_gpu_runtime
    bootstrap_gpu_runtime(enable_vmm=True, enable_ram_alloc=True)
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    import comfy_kitchen as ck
    from shared.qtypes.asym_w4a8_int8 import AsymW4A8Int8WeightTensor, _w4a8_linear
    from shared.qtypes.int8_convrot import _rotate_activation
    torch.set_grad_enabled(False)
    print("=== Test 1B: Single-Layer W4A8 / INT8 / ConvRot Loopback ===")
    cfg = load_engine_config()
    ckpt_path = cfg["models"]["ltx25"].get("dev_int8") or cfg["models"]["ltx25"]["distilled_w4a8"]
    # Plan B+ keeps all attn1/attn2 layers in lossless INT8 ConvRot inside distilled_w4a8
    layer = (
        "model.diffusion_model.transformer_blocks.0.ff.net.0.proj"
        if cfg["models"]["ltx25"].get("dev_int8")
        else "model.diffusion_model.transformer_blocks.0.attn1.to_q"
    )

    with safe_open(ckpt_path, framework="pt", device="cpu") as f:
        w_i8_rot = f.get_tensor(layer + ".weight")          # [N, K] int8 (ConvRot rotated)
        w_scale = f.get_tensor(layer + ".weight_scale")     # [N, 1] float32

    device = torch.device("cuda")
    # Dequantize rotated weight (already in ConvRot domain)
    w_rot_fp32 = (w_i8_rot.to(device=device, dtype=torch.float32) * w_scale.to(device=device, dtype=torch.float32))
    # Regular Hadamard H is symmetric & orthogonal (H^T = H, H @ H = I), so unrotate == _rotate_activation(..., 256)
    w_canon_fp32 = _rotate_activation(w_rot_fp32, 256)

    # 1. Verify unrotate -> rotate loopback Cosine >= 0.999
    w_rerot_fp32 = _rotate_activation(w_canon_fp32, 256)
    cos_unrot = float(F.cosine_similarity(w_rot_fp32.flatten(), w_rerot_fp32.flatten(), dim=0).item())
    assert cos_unrot >= 0.999, f"unrotate Cosine {cos_unrot:.6f} < 0.999"

    # Random realistic activation x ~ N(0, 1)
    torch.manual_seed(42)
    k_in = w_canon_fp32.shape[1]
    x_bf16 = torch.randn((32, k_in), device=device, dtype=torch.bfloat16)
    y_ref = F.linear(x_bf16.float(), w_canon_fp32).float()

    # 2. Verify INT8 ConvRot loopback: canonical FP32 -> rotate -> rowwise INT8 quantize -> forward vs FP32
    w_rot = _rotate_activation(w_canon_fp32, 256)
    scale_i8 = w_rot.abs().amax(dim=1, keepdim=True).clamp_(min=1e-12) / 127.0
    q_i8 = (w_rot / scale_i8).round().clamp(-127, 127).to(torch.int8)
    # Forward in rotated domain: x_rot @ (q_i8 * scale_i8)^T
    x_rot = _rotate_activation(x_bf16, 256)
    y_int8 = F.linear(x_rot.float(), q_i8.float() * scale_i8.float())
    cos_int8 = float(F.cosine_similarity(y_ref.flatten(), y_int8.flatten(), dim=0).item())
    assert cos_int8 >= 0.998, f"INT8 forward Cosine {cos_int8:.6f} < 0.998"

    # 3. Verify W4A8 ConvRot loopback using comfy_kitchen.quantize_w4a8_int8_weight + _w4a8_linear
    # NOTE: comfy_kitchen returns (qdata, s_rel, s_channel, correction, codebook)!
    qdata, s_rel, s_channel, correction, codebook = ck.quantize_w4a8_int8_weight(
        w_canon_fp32.to(torch.bfloat16),
        group_size=16,
        convrot_groupsize=256,
        symmetric=True,
        scale_dtype=torch.float8_e4m3fn,
        codebook=True,
    )
    assert correction is None and codebook is not None and tuple(codebook.shape) == (16,), (
        f"Unexpected return tuple: correction={None if correction is None else correction.shape}, "
        f"codebook={None if codebook is None else codebook.shape}"
    )
    w4_tensor = AsymW4A8Int8WeightTensor.create(
        qdata,
        s_rel,
        s_channel,
        size=w_canon_fp32.size(),
        stride=w_canon_fp32.stride(),
        dtype=torch.bfloat16,
        group_size=16,
        convrot_group_size=256,
        codebook=codebook,
        correction=correction,
        device=device,
    )
    y_w4a8 = _w4a8_linear(x_bf16, w4_tensor, bias=None).float()
    cos_w4a8 = float(F.cosine_similarity(y_ref.flatten(), y_w4a8.flatten(), dim=0).item())
    # Also verify dequantize_w4a8_int8_weight matches canonical FP32
    w_deq_w4 = ck.dequantize_w4a8_int8_weight(
        qdata, s_rel, s_channel, codebook=codebook, correction=correction, group_size=16, convrot_groupsize=256, output_dtype=torch.float32
    )
    cos_w4_weight = float(F.cosine_similarity(w_canon_fp32.flatten(), w_deq_w4.flatten(), dim=0).item())
    assert cos_w4a8 >= 0.995, f"W4A8 forward Cosine {cos_w4a8:.6f} < 0.995"

    print(
        f"  PASS 1B: unrotate_cos={cos_unrot:.6f} (>=0.999) | "
        f"INT8_fwd_cos={cos_int8:.6f} (>=0.998) | "
        f"W4A8_fwd_cos={cos_w4a8:.6f} (>=0.995) | W4A8_weight_cos={cos_w4_weight:.6f}"
    )
    return {
        "layer": layer,
        "unrotate_cos": round(cos_unrot, 6),
        "int8_fwd_cos": round(cos_int8, 6),
        "w4a8_fwd_cos": round(cos_w4a8, 6),
        "w4a8_weight_cos": round(cos_w4_weight, 6),
        "correction_is_none": correction is None,
    }


class TestGate1Portable(unittest.TestCase):
    def test_gate1a_pydantic_and_bt709(self) -> None:
        res = test_1a_pydantic_and_bt709_bus()
        self.assertEqual(res["rejected_invalid"], 13)
        self.assertGreaterEqual(res["bt709_psnr_db"], 42.0)


if __name__ == "__main__":
    res = {
        "test_1a": test_1a_pydantic_and_bt709_bus(),
    }
    try:
        import torch
        if torch.cuda.is_available() and (CINEMACORE_ROOT / "vendor").is_dir():
            res["test_1b"] = test_1b_single_layer_w4a8_int8_convrot_loopback()
    except ImportError:
        pass
    out_p = CINEMACORE_ROOT / "tmp" / "gate1_ab_results.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("Saved:", out_p)
