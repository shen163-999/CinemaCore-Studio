# -*- coding: utf-8 -*-
"""CinemaCore Studio v1.3 One-Click Auto-Setup Orchestrator (tools/auto_setup.py).

Full automated pipeline:
  1. Hardware probe & 3-axis adaptation (VRAM 8G/12G/16G, strictly sm >= 80 x RAM x Strategy)
  2. Creates isolated virtual environment `.venv` via `uv` (preferred) or stdlib `venv`
     with ALL pip/uv/HF/Torch caches strictly confined inside `<repo>/cache/`
  3. Installs GPU-generation-matched PyTorch CUDA wheels (`cu128` RTX 50 / `cu124` RTX 30/40)
     + pinned `requirements.txt` (+ soft optional `sageattention` with safe `sdpa` fallback)
  4. Fetches pinned upstream runtime (`tools/setup_runtime.py`) — ZERO floating `main`
  5. Writes hardware-tailored `configs/engine.yaml`
  6. Downloads models via fastest domestic/global mirror (`tools/download_models.py`)
  7. Runs final `.venv` verification (`adapter/cinemacore_adapter.py --verify-env`)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adapter.cinemacore_adapter import (
    choose_strategy_interactive,
    decide_adaptation,
    probe_hardware,
    probe_network_mirrors,
    write_engine_yaml,
)


def _local_cache_env() -> Dict[str, str]:
    env = os.environ.copy()
    cache_root = REPO_ROOT / "cache"
    for sub in ("uv", "pip", "hf", "torch", "tmp"):
        (cache_root / sub).mkdir(parents=True, exist_ok=True)
    env["UV_CACHE_DIR"] = str(cache_root / "uv")
    env["PIP_CACHE_DIR"] = str(cache_root / "pip")
    env["HF_HOME"] = str(cache_root / "hf")
    env["TORCH_HOME"] = str(cache_root / "torch")
    env["TMP"] = str(cache_root / "tmp")
    env["TEMP"] = str(cache_root / "tmp")
    env["PYTHONUTF8"] = "1"
    return env


def _venv_python() -> Path:
    if sys.platform == "win32":
        return REPO_ROOT / ".venv" / "Scripts" / "python.exe"
    return REPO_ROOT / ".venv" / "bin" / "python"


def _run(cmd: List[str], *, env: Dict[str, str], dry_run: bool) -> None:
    printable = " ".join(cmd)
    if dry_run:
        print(f"  [DRY-RUN CMD] {printable}")
        return
    print(f"[auto_setup] Running: {printable}", flush=True)
    subprocess.check_call(cmd, cwd=str(REPO_ROOT), env=env)


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CinemaCore Studio v2.0 Dynamic One-Click Virtual Environment & Deployment Setup")
    ap.add_argument("--strategy", choices=["quality", "balanced", "speed"], default="balanced")
    ap.add_argument("--interactive", action="store_true", help="Interactively choose quality / balanced / speed")
    ap.add_argument("--mode", choices=["convert_int8", "direct_w4a8"], default="convert_int8")
    ap.add_argument("--source", choices=["auto", "modelscope", "hf-mirror", "huggingface"], default="auto")
    ap.add_argument("--pypi-index", default="", help="Optional domestic PyPI mirror (auto uses Tsinghua TUNA in China)")
    ap.add_argument("--pytorch-index", default="", help="Optional PyTorch wheel index (auto uses NJU CERNET + Aliyun mirrors in China)")
    ap.add_argument("--workers", type=int, default=8, help="Concurrent HTTP Range threads for model downloads (default: 8)")
    ap.add_argument("--skip-models", action="store_true", help="Only build .venv + vendor runtime + engine.yaml")
    ap.add_argument("--skip-vsr", action="store_true", help="Skip FlashVSR super-resolution weights")
    ap.add_argument("--skip-director", action="store_true", help="Skip AI Director GGUF weights")
    ap.add_argument("--remove-src-after-convert", action="store_true", help="Delete INT8 source after verified W4A8 conversion")
    ap.add_argument("--dry-run", action="store_true", help="Print the entire adaptation & install plan without mutating disk")
    args = ap.parse_args(argv)

    print("============================================================")
    print(" CinemaCore Studio v2.0 Dynamic — Self-Adapting Auto Setup")
    print("============================================================")

    probe = probe_hardware(REPO_ROOT)
    strategy = choose_strategy_interactive(probe, args.mode) if args.interactive else args.strategy
    plan = decide_adaptation(probe, strategy=strategy, install_mode=args.mode)

    print(
        json.dumps(
            {
                "gpu": probe.gpu_name,
                "compute_capability": f"sm_{probe.compute_capability[0]}{probe.compute_capability[1]}",
                "vram_gib": probe.vram_total_gib,
                "ram_gib": probe.ram_total_gib,
                "compatible": plan.compatible,
                "vram_tier": plan.vram_tier,
                "ram_tier": plan.ram_tier,
                "strategy": plan.strategy,
                "torch_cuda_tag": plan.torch_cuda_tag,
                "native_resolution": f"{plan.native_width}x{plan.native_height}",
                "text_pool_sequential": plan.text_pool_sequential,
                "mmgp_profile": plan.mmgp_profile,
                "director_tier": plan.director_model_tier,
                "disk_free_gib": probe.disk_free_gib,
                "disk_required_gib": plan.disk_required_gib,
                "blockers": plan.blockers,
                "warnings": plan.warnings,
            },
            indent=2,
            ensure_ascii=False,
        )
    )

    if not plan.compatible:
        print("\n[BLOCKED] Hardware does not meet CinemaCore minimum requirements (NVIDIA RTX 30/40/50 sm_80+, >=8GB VRAM, >=14GB RAM).", file=sys.stderr)
        for b in plan.blockers:
            print(f"  - {b}", file=sys.stderr)
        return 2

    env = _local_cache_env()
    uv_bin = shutil.which("uv")
    vpy = _venv_python()

    # Step 1: Create isolated .venv
    if not vpy.is_file():
        if uv_bin:
            _run([uv_bin, "venv", str(REPO_ROOT / ".venv"), "--python", "3.12"], env=env, dry_run=args.dry_run)
        else:
            _run([sys.executable, "-m", "venv", str(REPO_ROOT / ".venv")], env=env, dry_run=args.dry_run)

    # Step 2: Install GPU-generation-matched PyTorch CUDA wheels (China campus CERNET/NJU + Aliyun mirrors first)
    use_cn_mirrors = args.source in ("auto", "modelscope", "hf-mirror")
    if args.source == "auto":
        net = probe_network_mirrors(timeout_sec=2.5)
        use_cn_mirrors = net.get("recommended") in ("modelscope", "hf-mirror")

    if args.pytorch_index.strip():
        torch_index = args.pytorch_index.strip()
        torch_extra = []
    elif use_cn_mirrors:
        torch_index = f"https://mirrors.nju.edu.cn/pytorch/whl/{plan.torch_cuda_tag}"
        torch_extra = ["--extra-index-url", f"https://mirrors.aliyun.com/pytorch-wheels/{plan.torch_cuda_tag}"]
    else:
        torch_index = f"https://download.pytorch.org/whl/{plan.torch_cuda_tag}"
        torch_extra = []

    if uv_bin:
        _run(
            [uv_bin, "pip", "install", "--python", str(vpy), "torch", "torchvision", "torchaudio", "--index-url", torch_index] + torch_extra,
            env=env,
            dry_run=args.dry_run,
        )
    else:
        _run(
            [str(vpy), "-m", "pip", "install", "torch", "torchvision", "torchaudio", "--index-url", torch_index] + torch_extra,
            env=env,
            dry_run=args.dry_run,
        )

    # Step 3: Install pinned requirements.txt (Tsinghua TUNA PyPI mirror by default in China)
    pypi_idx = args.pypi_index.strip()
    if not pypi_idx and use_cn_mirrors:
        pypi_idx = "https://pypi.tuna.tsinghua.edu.cn/simple"

    req_cmd = (
        [uv_bin, "pip", "install", "--python", str(vpy), "-r", str(REPO_ROOT / "requirements.txt")]
        if uv_bin
        else [str(vpy), "-m", "pip", "install", "-r", str(REPO_ROOT / "requirements.txt")]
    )
    if pypi_idx:
        req_cmd.extend(["-i", pypi_idx])
    _run(req_cmd, env=env, dry_run=args.dry_run)

    # Step 4: Soft optional SageAttention2 install (never fatal; falls back to sdpa)
    sage_ok = False
    if args.dry_run:
        print("  [DRY-RUN OPT] Optional sageattention install (soft fallback to PyTorch SDPA on build error)")
    else:
        try:
            opt_cmd = (
                [uv_bin, "pip", "install", "--python", str(vpy), "sageattention"]
                if uv_bin
                else [str(vpy), "-m", "pip", "install", "sageattention"]
            )
            if pypi_idx:
                opt_cmd.extend(["-i", pypi_idx])
            subprocess.run(opt_cmd, cwd=str(REPO_ROOT), env=env, timeout=180, check=False)
            chk = subprocess.run(
                [str(vpy), "-c", "import sageattention; print('OK')"],
                capture_output=True, text=True, timeout=15,
            )
            sage_ok = (chk.returncode == 0 and "OK" in chk.stdout)
        except Exception:
            sage_ok = False

    # Step 5: Fetch pinned upstream runtime (Wan2GP exact commit hash via China mirror -> GitHub fallback)
    rt_cmd = [sys.executable, str(REPO_ROOT / "tools" / "setup_runtime.py"), "--gh-proxy", "auto" if use_cn_mirrors else "none"]
    if args.dry_run:
        rt_cmd.append("--dry-run")
    _run(rt_cmd, env=env, dry_run=args.dry_run)

    # Step 6: Recompute plan with actual sageattention availability and write portable configs/engine.yaml
    if args.dry_run:
        print(f"  [DRY-RUN] Write portable configs/engine.yaml for {plan.vram_tier}/{plan.ram_tier}/{plan.strategy}")
    else:
        plan = decide_adaptation(probe, strategy=strategy, install_mode=args.mode, sage_available=sage_ok)
        out_cfg = write_engine_yaml(probe, plan, REPO_ROOT / "configs" / "engine.yaml", root=REPO_ROOT)
        print(f"[auto_setup] Wrote hardware-adapted config (attention={plan.attention_mode}): {out_cfg}")

    # Step 7: Download models (multi-threaded via domestic mirrors unless --skip-models)
    if not args.skip_models:
        dir_tier = "none" if args.skip_director else plan.director_model_tier
        dl_cmd = [
            sys.executable,
            str(REPO_ROOT / "tools" / "download_models.py"),
            "--mode", args.mode,
            "--source", args.source,
            "--workers", str(max(1, int(args.workers))),
            "--director-tier", dir_tier,
        ]
        if args.skip_vsr:
            dl_cmd.append("--skip-vsr")
        if args.remove_src_after_convert:
            dl_cmd.append("--remove-src-after-convert")
        if args.dry_run:
            dl_cmd.append("--dry-run")
        _run(dl_cmd, env=env, dry_run=args.dry_run)

    # Step 8: Verify .venv runtime
    if not args.dry_run:
        _run(
            [str(vpy), str(REPO_ROOT / "adapter" / "cinemacore_adapter.py"), "--verify-env"],
            env=env,
            dry_run=False,
        )

    print("\n[auto_setup] Completed cleanly. Launch Studio via `start_cinemacore.bat` (Windows) or `./start_cinemacore.sh` (Linux).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
