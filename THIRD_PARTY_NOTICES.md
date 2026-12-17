# Third-Party Notices & Attributions

CinemaCore Studio v1.3 orchestrates and builds upon the following open-source libraries, runtimes, and model weights. None of these third-party binaries or model checkpoints are bundled inside this Git repository; they are fetched directly from their respective upstream sources during setup and remain subject to their original licenses.

## Runtime Libraries & Tools
- **MMGP (`mmgp==4.4.0`)** & **Wan2GP Runtime (`commit b8b18f8114e432eea8f3d7e853a51dd91fa99571`)** — DeepBeepMeep (`https://github.com/deepbeepmeep/Wan2GP`, Apache-2.0 / MIT components). Provides streaming VRAM/RAM offload (`profile 2/4/5`), VMM allocator, `asym_w4a8_int8` & `int8_convrot` qtypes, and LTX-2.5 loader integration.
- **comfy-kitchen (`comfy-kitchen==0.2.35`)** — Comfy-Org (`https://github.com/Comfy-Org/comfy-kitchen`). Provides CUDA/Triton `w4a8_int8_linear` kernels (`min_compute_capability=(8, 0)`).
- **PyTorch / TorchVision / TorchAudio** — BSD-3-Clause (`https://pytorch.org/`).
- **Hugging Face Transformers / Diffusers / Accelerate / Safetensors** — Apache-2.0.
- **llama.cpp (`llama-server`)** — MIT License (`https://github.com/ggml-org/llama.cpp`). Powers the isolated port-8089 AI Director GGUF backend.
- **FFmpeg / FFprobe** — LGPL/GPL (`https://ffmpeg.org/`). Powers 10-bit streaming video bus IO, BT.709 mastering, and EBU R128 loudness normalization.

## Upstream Model Weights (Downloaded Separately by User)
- **LTX-2.5 22B (Distilled / VAE / Vocoder / Spatial Upscaler)** — Lightricks (`https://github.com/Lightricks/LTX-Video`) & quantized derivatives by DeepBeepMeep. Subject to the LTX Community License.
- **Gemma 4 12B Text Encoder** — Google Gemma Terms of Use.
- **FlashVSR v1.1** — JunhaoZhuang (`https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1`). Subject to its upstream research/open license.
- **Qwen3-4B / Qwen3-8B GGUF** — Qwen Team, Alibaba Cloud (Apache-2.0).
