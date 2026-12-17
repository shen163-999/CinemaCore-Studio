# -*- coding: utf-8 -*-
"""Official-Aligned Licon MSR V2 Conditioning Kernel (core/msr_conditioning.py).

Strictly mirrors `models/loras/msr_v2/repo/nodes.py` and integrates cleanly with
`vendor/models/ltx2/ltx_core/tools.py::clear_conditioning` (WITHOUT touching any vendor file!):
  1. Explicitly loads `LTX-2.5-Licon-MSR-V2.safetensors` (never falls back alphabetically to V1!)
  2. Extracts all 5 video Fourier-MLP slot-embedding tensors (`diffusion_model.reference_slot_embedding.*`)
     and strips ALL 10 video+audio `reference_*_slot_embedding.*` keys via `StreamingSafeTensorsWriter`
     (monotonic offsets, mmgp#32 compliant) into a cached pure-LoRA safetensors file for mmgp
  3. Computes exact 128-dim Fourier-MLP slot vector `e_k` (`scaled = slot_id/16.0`, `phases = scaled * freqs`)
  4. White-pads & aspect-preserves reference images, repeats 25 (or 33) causal frames, encodes with 256/64
     tiled VAE, and broadcasts `e_k.view(1, 128, 1, 1, 1)` onto each reference latent
  5. Prepends `[pic1, pic2, ..., picM]` before target tokens via `MSRReferenceConditioningItem` with strict
     negative temporal RoPE (`positions[:, 0, :, 1] < 0.0`, `denoise_mask = 0.0`), so `clear_conditioning()`
     automatically strips all reference tokens before Stage-2 upsample & final VAE decode!
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from surgery.stream_safetensors import RawSafeTensorsReader, StreamingSafeTensorsWriter

_IMAGE_SLOT_PREFIXES = (
    "diffusion_model.reference_slot_embedding.",
    "reference_slot_embedding.",
)
_AUDIO_SLOT_PREFIXES = (
    "diffusion_model.reference_audio_slot_embedding.",
    "reference_audio_slot_embedding.",
)
_REQUIRED_SLOT_TENSORS = (
    "frequencies",
    "net.0.weight",
    "net.0.bias",
    "net.2.weight",
    "net.2.bias",
)


@dataclass
class MSRV2LoraBundle:
    source_lora_path: Path
    clean_lora_path: Optional[Path]
    image_slot_state: Dict[str, torch.Tensor]
    audio_slot_state: Dict[str, torch.Tensor]
    metadata: Dict[str, Any]
    default_downscale_factor: int
    ref_images: List[Tuple[str, str, bool]]  # [(tag, path, is_background), ...]
    lora_strength: float = 0.90
    degraded: bool = False
    reason: str = ""


@dataclass
class EncodedMSRSlot:
    slot_id: int               # 1-based slot ID (1..5)
    label: str
    latent: torch.Tensor       # [1, 128, F_ref, H_ref, W_ref] on CPU
    downscale_factor: int      # 1 or 2
    reference_frames: int      # 25 or 33
    embedding_norm: float


def compute_fourier_mlp_slot_embedding(
    slot_id: int,
    slot_state: Dict[str, torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Exact official Licon MSR V2 Fourier-MLP slot embedding (`nodes.py:155-168`).

    Computes:
      scaled   = float(slot_id) / 16.0
      phases   = scaled * frequencies           (frequencies shape [16], values 1..16)
      features = [scaled, sin(phases), cos(phases)]  (shape [33])
      e_k      = W2 @ SiLU(W0 @ features + b0) + b2  (shape [128])
    """
    frequencies = slot_state["frequencies"].to(device=device, dtype=torch.float32)
    slot_value = torch.tensor(float(slot_id), device=device, dtype=torch.float32)
    scaled = slot_value / 16.0
    phases = scaled * frequencies
    features = torch.cat((scaled.reshape(1), torch.sin(phases), torch.cos(phases)), dim=0)

    w0 = slot_state["net.0.weight"].to(device=device, dtype=torch.float32)
    b0 = slot_state["net.0.bias"].to(device=device, dtype=torch.float32)
    hidden = F.silu(F.linear(features, w0, b0))
    w2 = slot_state["net.2.weight"].to(device=device, dtype=torch.float32)
    b2 = slot_state["net.2.bias"].to(device=device, dtype=torch.float32)
    emb = F.linear(hidden, w2, b2)
    return emb.to(dtype=dtype)


def resolve_msr_v2_checkpoint(cfg: Dict[str, Any]) -> Optional[Path]:
    """Resolve explicit `LTX-2.5-Licon-MSR-V2.safetensors` path (NEVER blindly pick V1 alphabetically!)."""
    loras_cfg = cfg.get("models", {}).get("loras", {})
    explicit = loras_cfg.get("msr_v2")
    if explicit and os.path.isfile(str(explicit)):
        return Path(str(explicit))
    msr_dir = Path(str(loras_cfg.get("msr_v2_dir", "")))
    if msr_dir.is_dir():
        v2_exact = msr_dir / "LTX-2.5-Licon-MSR-V2.safetensors"
        if v2_exact.is_file():
            return v2_exact
        # Only match explicit V2 checkpoints, never silently grab V1!
        v2_cands = sorted(p for p in msr_dir.rglob("*.safetensors") if "v2" in p.name.lower())
        if v2_cands:
            return v2_cands[0]
    return None


def extract_msr_v2_bundle(
    cfg: Dict[str, Any],
    msr_refs: Sequence[Dict[str, Any]],
    *,
    cache_dir: Path,
    lora_strength: float = 0.90,
) -> Optional[MSRV2LoraBundle]:
    """Extract V2 Fourier-MLP slot tensors & materialize pure-LoRA safetensors (all 10 slot keys stripped)."""
    if not msr_refs:
        return None

    valid_refs: List[Tuple[str, str, bool]] = []
    for idx, r in enumerate(list(msr_refs)[:5], start=1):
        p = str(r.get("path", "") or "")
        if p and os.path.isfile(p):
            is_bg = bool(r.get("is_background", False)) or str(r.get("label", "")).strip().lower() == "background"
            valid_refs.append((f"Image {idx}", p, is_bg))

    src_path = resolve_msr_v2_checkpoint(cfg)
    if not valid_refs:
        return MSRV2LoraBundle(
            source_lora_path=src_path or Path(""),
            clean_lora_path=None,
            image_slot_state={},
            audio_slot_state={},
            metadata={},
            default_downscale_factor=1,
            ref_images=[],
            lora_strength=lora_strength,
            degraded=True,
            reason="No valid MSR reference image files found on disk.",
        )
    if src_path is None or not src_path.is_file():
        return MSRV2LoraBundle(
            source_lora_path=Path(""),
            clean_lora_path=None,
            image_slot_state={},
            audio_slot_state={},
            metadata={},
            default_downscale_factor=1,
            ref_images=valid_refs,
            lora_strength=lora_strength,
            degraded=True,
            reason="LTX-2.5-Licon-MSR-V2.safetensors absent -> degraded to Core fallback.",
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    clean_path = cache_dir / f"{src_path.stem}_v2_video_only.safetensors"

    image_slot_state: Dict[str, torch.Tensor] = {}
    audio_slot_state: Dict[str, torch.Tensor] = {}
    stripped_keys: List[str] = []
    stripped_audio_keys_count = 0

    with RawSafeTensorsReader(src_path) as rf:
        meta = dict(rf.metadata or {})
        all_keys = list(rf.keys())
        for k in all_keys:
            matched_img = False
            for pfx in _IMAGE_SLOT_PREFIXES:
                if k.startswith(pfx):
                    image_slot_state[k[len(pfx) :]] = rf.read_tensor(k).detach().to("cpu", dtype=torch.float32)
                    stripped_keys.append(k)
                    matched_img = True
                    break
            if matched_img:
                continue
            matched_aud_slot = False
            for pfx in _AUDIO_SLOT_PREFIXES:
                if k.startswith(pfx):
                    audio_slot_state[k[len(pfx) :]] = rf.read_tensor(k).detach().to("cpu", dtype=torch.float32)
                    stripped_keys.append(k)
                    stripped_audio_keys_count += 1
                    matched_aud_slot = True
                    break
            if matched_aud_slot:
                continue
            if "audio" in k.lower():
                stripped_keys.append(k)
                stripped_audio_keys_count += 1

        missing_img = [rk for rk in _REQUIRED_SLOT_TENSORS if rk not in image_slot_state]
        if missing_img:
            raise ValueError(
                f"MSR V2 checkpoint {src_path.name} missing required video Fourier-MLP slot keys: {missing_img}"
            )

        # Validate shapes strictly (frequencies [16], net.0.weight [256, 33], net.2.weight [128, 256])
        freqs = image_slot_state["frequencies"]
        w0 = image_slot_state["net.0.weight"]
        w2 = image_slot_state["net.2.weight"]
        expected_in = 1 + 2 * int(freqs.numel())
        if w0.ndim != 2 or int(w0.shape[1]) != expected_in or int(w2.shape[0]) != 128:
            raise ValueError(
                f"Unexpected MSR V2 Fourier-MLP shapes: freqs={tuple(freqs.shape)} w0={tuple(w0.shape)} w2={tuple(w2.shape)}"
            )

        # Build clean stripped pure-video-only LoRA safetensors once (monotonic byte offsets -> zero mmgp#29/#32 errors!)
        need_write = True
        if clean_path.is_file() and clean_path.stat().st_size > 50_000_000:
            try:
                with RawSafeTensorsReader(clean_path) as cf:
                    has_leftover = any(("slot_embedding" in ck or "audio" in ck.lower()) for ck in cf.keys())
                    if (not has_leftover) and len(cf.keys()) == (len(all_keys) - len(stripped_keys)):
                        need_write = False
            except Exception:
                need_write = True

        if need_write:
            stripped_set = set(stripped_keys)
            clean_meta = {k: v for k, v in meta.items() if not k.startswith("reference_")}
            clean_meta["cinemacore_msr_v2_stripped_keys"] = str(len(stripped_keys))
            clean_meta["cinemacore_msr_v2_video_only"] = "1"
            clean_meta["cinemacore_msr_v2_stripped_audio_keys"] = str(stripped_audio_keys_count)
            tmp_out = clean_path.with_suffix(".safetensors.tmp")
            writer = StreamingSafeTensorsWriter(tmp_out, metadata=clean_meta)
            for k in all_keys:
                if k in stripped_set:
                    continue
                rb, dt, sh = rf.read_raw(k)
                writer.add_raw_bytes(k, rb, dt, sh)
            writer.finalize_and_verify()
            os.replace(tmp_out, clean_path)

    downscale = max(1, int(round(float(meta.get("reference_downscale_factor", 1)))))
    return MSRV2LoraBundle(
        source_lora_path=src_path,
        clean_lora_path=clean_path,
        image_slot_state=image_slot_state,
        audio_slot_state=audio_slot_state,
        metadata=meta,
        default_downscale_factor=downscale,
        ref_images=valid_refs,
        lora_strength=float(lora_strength),
        degraded=False,
    )


def resolve_msr_pad_value(canvas_mode: str = "white") -> int:
    """Map MSR canvas mode ('white' | 'mid_gray' | 'dark_gray') to uint8 backdrop value."""
    mode = str(canvas_mode or "white").strip().lower()
    if mode == "mid_gray":
        return 118
    if mode == "dark_gray":
        return 38
    return 255


def resize_reference_white_pad(
    image_path: str | Path,
    target_width: int,
    target_height: int,
    *,
    is_background: bool = False,
    pad_value: int = 255,
) -> np.ndarray:
    """MSR V2 reference preprocessing (`nodes.py:1023-1081`) with neutral-gray (`118`) aspect-preserving canvas
    for subjects (preventing bright 255-white border glare in dark chiaroscuro scenes);
    center-cover crop for backgrounds or larger same-aspect images.
    Returns RGB uint8 [target_height, target_width, 3].
    """
    im = Image.open(image_path).convert("RGB")
    sw, sh = im.size
    tw, th = int(target_width), int(target_height)
    if sw == tw and sh == th:
        return np.asarray(im, dtype=np.uint8)

    def _center_cover() -> np.ndarray:
        scale = max(tw / float(sw), th / float(sh))
        nw = max(tw, int(round(sw * scale)))
        nh = max(th, int(round(sh * scale)))
        res = im.resize((nw, nh), Image.Resampling.BILINEAR)
        left = (nw - tw) // 2
        top = (nh - th) // 2
        return np.asarray(res.crop((left, top, left + tw, top + th)), dtype=np.uint8)

    if is_background:
        return _center_cover()

    def _aspect_family(w: int, h: int) -> str:
        r = w / float(max(1, h))
        if r >= 1.25:
            return "landscape"
        if r <= 0.80:
            return "portrait"
        return "square"

    same_family = _aspect_family(sw, sh) == _aspect_family(tw, th)
    source_is_smaller = (sw <= tw) and (sh <= th)
    if same_family and not source_is_smaller:
        return _center_cover()

    # Preserve complete subject centered on neutral gray canvas (prevents white-border glare on dark scenes)
    scale = min(tw / float(sw), th / float(sh))
    rw = max(1, min(tw, int(round(sw * scale))))
    rh = max(1, min(th, int(round(sh * scale))))
    resized = np.asarray(im.resize((rw, rh), Image.Resampling.BILINEAR), dtype=np.uint8)
    canvas = np.full((th, tw, 3), int(pad_value), dtype=np.uint8)
    left = (tw - rw) // 2
    top = (th - rh) // 2
    canvas[top : top + rh, left : left + rw] = resized
    return canvas


def encode_msr_v2_reference_slots(
    bundle: MSRV2LoraBundle,
    *,
    target_height: int,
    target_width: int,
    video_encoder: Any,
    device: torch.device,
    dtype: torch.dtype,
    reference_frames: int = 33,
    tile_size: int = 256,
    tile_overlap: int = 64,
    prefer_downscale_2: bool = False,
    pad_value: int = 255,
) -> List[EncodedMSRSlot]:
    """Encode 1..5 MSR V2 reference images:
      - White-padded aspect-preserving resize aligned to 32px grid (respects checkpoint `reference_downscale_factor`, default=1!)
      - 25 (or 33) frame causal repeat
      - 256/64 spatial tiled VAE encode
      - Exact Fourier-MLP slot vector e_k (128-dim) broadcast addition!
    """
    from models.ltx2.ltx_core.model.video_vae import (
        SpatialTilingConfig,
        TilingConfig,
        encode_video as vae_encode_video,
    )

    ref_f = 33 if int(reference_frames) == 33 else 25
    lat_h = int(target_height) // 32
    lat_w = int(target_width) // 32

    # Strictly honor official `nodes.py:381` default (`reference_downscale_factor` from LoRA metadata, default=1).
    # Only apply downscale=2 when explicitly declared by checkpoint metadata or requested AND latent grid is even.
    want_ds = 2 if (prefer_downscale_2 or bundle.default_downscale_factor >= 2) else 1
    downscale = 2 if (want_ds == 2 and (lat_h % 2 == 0) and (lat_w % 2 == 0)) else 1

    ref_h = (lat_h // downscale) * 32
    ref_w = (lat_w // downscale) * 32

    # 256/64 spatial tiling config (safe when ref dims exceed tile_size)
    use_tile = (ref_h > tile_size) or (ref_w > tile_size)
    tiling_cfg = (
        TilingConfig(
            spatial_config=SpatialTilingConfig(
                tile_size_in_pixels=int(tile_size),
                tile_overlap_in_pixels=int(tile_overlap),
            ),
            temporal_config=None,
        )
        if use_tile
        else None
    )

    slots: List[EncodedMSRSlot] = []
    for slot_idx, (label, img_path, is_bg) in enumerate(bundle.ref_images):
        slot_id = slot_idx + 1
        img_u8 = resize_reference_white_pad(
            img_path, ref_w, ref_h, is_background=is_bg, pad_value=int(pad_value)
        )
        # Normalize [0, 255] -> [-1, 1], shape [1, 3, ref_f, ref_h, ref_w]
        img_f = (img_u8.astype(np.float32) / 127.5) - 1.0
        pix_1 = torch.from_numpy(img_f).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)
        pix_seq = pix_1.repeat(1, 1, ref_f, 1, 1).to(device=device, dtype=dtype)

        if tiling_cfg is not None:
            lat = vae_encode_video(pix_seq, video_encoder, tiling_config=tiling_cfg)
        else:
            lat = vae_encode_video(pix_seq, video_encoder, tiling_config=None)
        if isinstance(lat, (tuple, list)):
            lat = lat[0]

        # Compute exact 128-dim Fourier-MLP slot vector e_k and add across [1, 128, F_ref, H_ref, W_ref]
        emb = compute_fourier_mlp_slot_embedding(slot_id, bundle.image_slot_state, device=lat.device, dtype=lat.dtype)
        emb_norm = float(emb.detach().float().norm().item())
        lat = lat + emb.view(1, -1, 1, 1, 1)

        slots.append(
            EncodedMSRSlot(
                slot_id=slot_id,
                label=label,
                latent=lat.detach().to("cpu", dtype=dtype).contiguous(),
                downscale_factor=downscale,
                reference_frames=ref_f,
                embedding_norm=round(emb_norm, 6),
            )
        )
        del pix_1, pix_seq, lat
    return slots


def _make_msr_conditioning_item_class():
    """Create `MSRReferenceConditioningItem(ConditioningItem)` cleanly inheriting from vendor ConditioningItem."""
    from models.ltx2.ltx_core.components.patchifiers import get_pixel_coords
    from models.ltx2.ltx_core.conditioning.item import ConditioningItem
    from models.ltx2.ltx_core.tools import VideoLatentTools
    from models.ltx2.ltx_core.types import LatentState, VideoLatentShape

    class MSRReferenceConditioningItem(ConditioningItem):
        """Prepend Licon MSR V2 multi-reference tokens with strict negative temporal RoPE & denoise_mask=0.0.

        Layout strictly obeys:
          - `reference_token_order = "prepend"` -> `[pic1, pic2, ..., picM, target]`
          - `reference_slot_time_offsets = "pic1_based_negative_time"` ->
              slot i (0..M-1) spans `(-(M-i)*ref_f - 1, -(M-i-1)*ref_f - 1)` pixel frames / fps,
              so EVERY reference token has `positions[:, 0, :, 1] < 0.0` (strictly negative seconds!)
              while target tokens have `positions[:, 0, :, 1] > 0.0`!
          - `denoise_mask = 0.0` (timestep=0, reference tokens stay 100% clean during denoising)
          - `VideoLatentTools.clear_conditioning()` detects the contiguous negative-time prefix
            (`positions[:, 0, :ref_tokens, 1] < 0`) and strips all reference tokens cleanly before
            Stage-2 spatial upsampling & final VAE decode!
        """

        def __init__(self, slots: Sequence[EncodedMSRSlot], strength: float = 1.0) -> None:
            self.slots = list(slots)
            self.strength = float(strength)
            self.last_ref_token_count: int = 0
            self.last_ref_time_bounds: List[Tuple[int, float, float]] = []

        def apply_to(self, latent_state: LatentState, latent_tools: VideoLatentTools) -> LatentState:
            if not self.slots:
                return latent_state

            device = latent_state.latent.device
            dtype = latent_state.latent.dtype
            pos_dtype = latent_state.positions.dtype
            mask_dtype = latent_state.denoise_mask.dtype

            m_total = len(self.slots)
            ref_tokens_list: List[torch.Tensor] = []
            ref_masks_list: List[torch.Tensor] = []
            ref_pos_list: List[torch.Tensor] = []
            time_bounds: List[Tuple[int, float, float]] = []

            for slot_idx, slot in enumerate(self.slots):
                ref_lat = slot.latent.to(device=device, dtype=dtype)
                ref_shape = VideoLatentShape.from_torch_shape(ref_lat.shape)
                tokens = latent_tools.patchifier.patchify(ref_lat)

                latent_coords = latent_tools.patchifier.get_patch_grid_bounds(
                    output_shape=ref_shape,
                    device=device,
                )
                positions = get_pixel_coords(
                    latent_coords=latent_coords,
                    scale_factors=latent_tools.scale_factors,
                    causal_fix=True,
                ).to(dtype=torch.float32)

                # Official nodes.py:835 negative temporal offset directly preceding t=0,
                # preserving strict positions[:, 0, :, 1] < 0.0 invariant for clear_conditioning().
                neg_px_offset = -((m_total - slot_idx) * int(slot.reference_frames))
                positions[:, 0, ...] += float(neg_px_offset)
                if float(positions[:, 0, :, 1].max().item()) >= 0.0:
                    positions[:, 0, ...] -= 1.0
                positions[:, 0, ...] /= float(latent_tools.fps)

                if int(slot.downscale_factor) != 1:
                    positions[:, 1, ...] *= float(slot.downscale_factor)
                    positions[:, 2, ...] *= float(slot.downscale_factor)

                # Hard safety invariant: reference RoPE timestamps MUST remain strictly negative!
                t_min = float(positions[:, 0, :, 0].min().item())
                t_max = float(positions[:, 0, :, 1].max().item())
                if not (t_max < 0.0):
                    raise RuntimeError(
                        f"MSR V2 negative RoPE invariant violated on slot {slot.slot_id}: max_t={t_max:.6f} >= 0.0"
                    )
                time_bounds.append((slot.slot_id, round(t_min, 4), round(t_max, 4)))

                # Keep reference tokens 100% clean (denoise_mask = 0.0); apply soft gating via attention_mask!
                denoise_mask = torch.zeros(
                    size=(tokens.shape[0], tokens.shape[1], 1),
                    device=device,
                    dtype=mask_dtype,
                )

                ref_tokens_list.append(tokens)
                ref_masks_list.append(denoise_mask)
                ref_pos_list.append(positions.to(dtype=pos_dtype))

            all_ref_tokens = torch.cat(ref_tokens_list, dim=1)
            all_ref_masks = torch.cat(ref_masks_list, dim=1)
            all_ref_pos = torch.cat(ref_pos_list, dim=2)

            ref_len = int(all_ref_tokens.shape[1])
            tgt_len = int(latent_state.latent.shape[1])
            self.last_ref_token_count = ref_len
            self.last_ref_time_bounds = time_bounds

            # Soft guide_attention_entries gating via LatentState.attention_mask when 0 < strength < 0.999
            new_attn_mask = None
            if 0.0 < self.strength < 0.999:
                bsz = int(all_ref_tokens.shape[0])
                total_len = ref_len + tgt_len
                new_attn_mask = torch.ones((bsz, total_len, total_len), device=device, dtype=dtype)
                if latent_state.attention_mask is not None:
                    new_attn_mask[:, ref_len:, ref_len:] = latent_state.attention_mask.to(device=device, dtype=dtype)
                new_attn_mask[:, ref_len:, :ref_len] = self.strength
                new_attn_mask[:, :ref_len, ref_len:] = self.strength
            elif latent_state.attention_mask is not None:
                bsz = int(all_ref_tokens.shape[0])
                total_len = ref_len + tgt_len
                new_attn_mask = torch.ones((bsz, total_len, total_len), device=device, dtype=dtype)
                new_attn_mask[:, ref_len:, ref_len:] = latent_state.attention_mask.to(device=device, dtype=dtype)

            keyframes_mask = None
            if latent_state.keyframes_mask is not None:
                ref_kf = torch.zeros(
                    (all_ref_tokens.shape[0], all_ref_tokens.shape[1], latent_state.keyframes_mask.shape[-1]),
                    device=device,
                    dtype=latent_state.keyframes_mask.dtype,
                )
                keyframes_mask = torch.cat([ref_kf, latent_state.keyframes_mask], dim=1)

            return LatentState(
                latent=torch.cat([all_ref_tokens, latent_state.latent], dim=1),
                denoise_mask=torch.cat([all_ref_masks, latent_state.denoise_mask], dim=1),
                positions=torch.cat([all_ref_pos, latent_state.positions], dim=2),
                clean_latent=torch.cat([all_ref_tokens, latent_state.clean_latent], dim=1),
                attention_mask=new_attn_mask,
                keyframes_mask=keyframes_mask,
            )

    return MSRReferenceConditioningItem


def build_msr_conditioning_items(
    slots: Sequence[EncodedMSRSlot],
    *,
    strength: float = 1.0,
) -> List[Any]:
    """Build list containing the `MSRReferenceConditioningItem` to extend into `s1_conds` / `s2_conds`."""
    if not slots:
        return []
    cls = _make_msr_conditioning_item_class()
    return [cls(slots, strength=strength)]


def build_audio_temporal_region_mask(
    source_audio_latent: torch.Tensor,
    start_token: int,
    end_token: int,
) -> Any:
    """Native in-loop `AudioTemporalRegionMask(ConditioningItem)` for seamless audio retake."""
    from models.ltx2.ltx_core.conditioning.item import ConditioningItem
    from models.ltx2.ltx_core.tools import LatentTools
    from models.ltx2.ltx_core.types import LatentState

    class AudioTemporalRegionMask(ConditioningItem):
        def __init__(self, src_lat: torch.Tensor, s_tok: int, e_tok: int) -> None:
            self.src_lat = src_lat
            self.s_tok = int(s_tok)
            self.e_tok = int(e_tok)

        def apply_to(self, latent_state: LatentState, latent_tools: LatentTools) -> LatentState:
            src_tokens = latent_tools.patchifier.patchify(self.src_lat.to(latent_state.latent.device, latent_state.latent.dtype))
            latent_state = latent_state.clone()
            n_tok = min(src_tokens.shape[1], latent_state.latent.shape[1])
            latent_state.latent[:, :n_tok] = src_tokens[:, :n_tok]
            latent_state.clean_latent[:, :n_tok] = src_tokens[:, :n_tok]
            latent_state.denoise_mask[:, :n_tok] = 0.0
            s = max(0, min(self.s_tok, n_tok))
            e = max(s, min(self.e_tok, n_tok))
            if e > s:
                latent_state.denoise_mask[:, s:e] = 1.0
            return latent_state

    return AudioTemporalRegionMask(source_audio_latent, start_token, end_token)
