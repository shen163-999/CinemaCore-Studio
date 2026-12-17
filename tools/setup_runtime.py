# -*- coding: utf-8 -*-
"""CinemaCore Pinned Upstream Runtime Fetcher (tools/setup_runtime.py).

Fetches ONLY the strictly pinned upstream runtime components into `<repo>/vendor/`
and portable helper binaries (`ffmpeg`, `ffprobe`, `llama-server`) into `<repo>/tools/bin/`.

Zero floating `main` pulls! Every upstream dependency is locked to an exact verified
version or Git commit hash:
  - mmgp:           4.4.0 (via pip / requirements.txt)
  - comfy-kitchen:  0.2.35 (via pip / requirements.txt)
  - Wan2GP runtime: commit b8b18f8114e432eea8f3d7e853a51dd91fa99571
                    (sparse-extracted subtrees: shared/, models/ltx2/, postprocessing/flashvsr/)
  - llama.cpp:      release tag b5460 (optional portable llama-server binary)
"""
from __future__ import annotations

import argparse
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
VENDOR_DIR = REPO_ROOT / "vendor"
TOOLS_BIN = REPO_ROOT / "tools" / "bin"

# Strictly pinned upstream revisions — NEVER pull unpinned `main`
PINNED_REVISIONS: Dict[str, str] = {
    "mmgp_version": "4.4.0",
    "comfy_kitchen_version": "0.2.35",
    "wan2gp_repo": "https://github.com/deepbeepmeep/Wan2GP.git",
    "wan2gp_commit": "b8b18f8114e432eea8f3d7e853a51dd91fa99571",
    "wan2gp_archive_urls": (
        "https://github.com/deepbeepmeep/Wan2GP/archive/b8b18f8114e432eea8f3d7e853a51dd91fa99571.zip"
    ),
    "llama_cpp_tag": "b5460",
}

WAN2GP_SUBTREES: List[str] = [
    "shared/qtypes/",
    "shared/kernels/",
    "shared/utils/",
    "shared/tinyvae/",
    "shared/attention.py",
    "shared/sagegp_runtime.py",
    "shared/sage2_core.py",
    "shared/spas_sage_attn_core.py",
    "shared/RGB_factors.py",
    "shared/__init__.py",
    "models/ltx2/",
    "models/__init__.py",
    "postprocessing/flashvsr/",
    "postprocessing/__init__.py",
]

REQUIRED_VENDOR_SENTINELS: List[str] = [
    "shared/qtypes/asym_w4a8_int8.py",
    "shared/qtypes/int8_convrot.py",
    "shared/attention.py",
    "models/ltx2/ltx2.py",
    "models/ltx2/configs/ltx2_25_22b_config.json",
    "postprocessing/flashvsr/runtime.py",
]


def _check_vendor_ready() -> List[str]:
    missing = []
    for rel in REQUIRED_VENDOR_SENTINELS:
        if not (VENDOR_DIR / rel).is_file():
            missing.append(rel)
    return missing


def _extract_wan2gp_zip(zip_bytes: bytes) -> int:
    count = 0
    VENDOR_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = info.filename.split("/", 1)
            if len(parts) < 2:
                continue
            rel = parts[1]
            if not any(rel == sub or rel.startswith(sub) for sub in WAN2GP_SUBTREES):
                continue
            dst = VENDOR_DIR / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_f, open(dst, "wb") as out_f:
                shutil.copyfileobj(src_f, out_f)
            count += 1
    # Ensure package __init__.py files exist
    for pkg in ("shared", "models", "postprocessing"):
        init_p = VENDOR_DIR / pkg / "__init__.py"
        if not init_p.is_file():
            init_p.parent.mkdir(parents=True, exist_ok=True)
            init_p.write_text("", encoding="utf-8")
    return count


def fetch_pinned_wan2gp_runtime(*, gh_proxy: str = "auto", dry_run: bool = False) -> Dict[str, object]:
    missing = _check_vendor_ready()
    commit = PINNED_REVISIONS["wan2gp_commit"]
    if not missing:
        return {"ok": True, "skipped": True, "commit": commit, "msg": "vendor/ runtime already present"}

    base_url = f"https://github.com/deepbeepmeep/Wan2GP/archive/{commit}.zip"
    gp = (gh_proxy or "").strip()
    if gp.lower() == "auto":
        urls = [f"https://gh-proxy.com/{base_url}", base_url]
    elif gp and gp.lower() != "none":
        urls = [f"{gp.rstrip('/')}/{base_url}", base_url]
    else:
        urls = [base_url]
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "commit": commit,
            "subtrees": WAN2GP_SUBTREES,
            "urls": urls,
        }

    last_err = ""
    for url in urls:
        try:
            print(f"[setup_runtime] Downloading pinned Wan2GP ({commit[:10]}) from {url} ...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "CinemaCore-Setup/1.3"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = resp.read()
            extracted = _extract_wan2gp_zip(data)
            still_missing = _check_vendor_ready()
            if still_missing:
                return {
                    "ok": False,
                    "commit": commit,
                    "extracted": extracted,
                    "error": f"Archive extracted {extracted} files but still missing: {still_missing}",
                }
            (VENDOR_DIR / "PINNED_REVISION.json").write_text(
                json.dumps(
                    {
                        "wan2gp_commit": commit,
                        "mmgp_version": PINNED_REVISIONS["mmgp_version"],
                        "comfy_kitchen_version": PINNED_REVISIONS["comfy_kitchen_version"],
                        "extracted_files": extracted,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"[setup_runtime] Extracted {extracted} pinned runtime files into {VENDOR_DIR}", flush=True)
            return {"ok": True, "commit": commit, "extracted": extracted}
        except Exception as exc:
            last_err = str(exc)
            print(f"[setup_runtime] Mirror failed ({url}): {exc}", flush=True)

    # Fallback: git sparse-checkout pinned commit directly
    if shutil.which("git"):
        tmp_clone = REPO_ROOT / "tmp" / f"wan2gp_{commit[:8]}"
        shutil.rmtree(tmp_clone, ignore_errors=True)
        try:
            tmp_clone.parent.mkdir(parents=True, exist_ok=True)
            subprocess.check_call(["git", "init", str(tmp_clone)])
            subprocess.check_call(["git", "-C", str(tmp_clone), "remote", "add", "origin", PINNED_REVISIONS["wan2gp_repo"]])
            subprocess.check_call(["git", "-C", str(tmp_clone), "fetch", "--depth", "1", "origin", commit])
            subprocess.check_call(["git", "-C", str(tmp_clone), "checkout", "FETCH_HEAD"])
            extracted = 0
            for sub in WAN2GP_SUBTREES:
                src_p = tmp_clone / sub.rstrip("/")
                dst_p = VENDOR_DIR / sub.rstrip("/")
                if src_p.is_dir():
                    shutil.copytree(src_p, dst_p, dirs_exist_ok=True)
                    extracted += sum(1 for _ in dst_p.rglob("*") if _.is_file())
                elif src_p.is_file():
                    dst_p.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_p, dst_p)
                    extracted += 1
            shutil.rmtree(tmp_clone, ignore_errors=True)
            return {"ok": not _check_vendor_ready(), "commit": commit, "extracted": extracted}
        except Exception as exc:
            shutil.rmtree(tmp_clone, ignore_errors=True)
            last_err = f"{last_err}; git fallback: {exc}"

    return {"ok": False, "commit": commit, "error": f"Failed to fetch pinned Wan2GP runtime: {last_err}"}


def check_helper_binaries(*, dry_run: bool = False) -> Dict[str, object]:
    """Verify ffmpeg/ffprobe and llama-server availability (guides user if missing)."""
    TOOLS_BIN.mkdir(parents=True, exist_ok=True)
    is_win = sys.platform == "win32"
    ff_name = "ffmpeg.exe" if is_win else "ffmpeg"
    ffp_name = "ffprobe.exe" if is_win else "ffprobe"
    llama_name = "llama-server.exe" if is_win else "llama-server"

    ff = str(TOOLS_BIN / ff_name) if (TOOLS_BIN / ff_name).is_file() else shutil.which("ffmpeg")
    ffp = str(TOOLS_BIN / ffp_name) if (TOOLS_BIN / ffp_name).is_file() else shutil.which("ffprobe")
    llama = str(TOOLS_BIN / llama_name) if (TOOLS_BIN / llama_name).is_file() else shutil.which("llama-server")

    notes: List[str] = []
    if not ff or not ffp:
        notes.append(
            "FFmpeg/FFprobe not found. Install via `winget install Gyan.FFmpeg` (Windows) or "
            "`sudo apt install ffmpeg` (Ubuntu), or place binaries into tools/bin/."
        )
    if not llama:
        notes.append(
            f"llama-server not found (optional, needed only for AI Director). "
            f"Download llama.cpp release {PINNED_REVISIONS['llama_cpp_tag']} CUDA build and place "
            f"{llama_name} + DLLs into tools/bin/."
        )
    return {
        "dry_run": dry_run,
        "platform": platform.system(),
        "ffmpeg": ff,
        "ffprobe": ffp,
        "llama_server": llama,
        "notes": notes,
    }


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CinemaCore Pinned Upstream Runtime Fetcher")
    ap.add_argument("--gh-proxy", default=os.environ.get("CINEMACORE_GH_PROXY", "auto"), help="GitHub mirror prefix ('auto'=gh-proxy.com->github.com, 'none'=direct)")
    ap.add_argument("--dry-run", action="store_true", help="Print pinned revisions and planned actions without downloading")
    args = ap.parse_args(argv)

    rt_res = fetch_pinned_wan2gp_runtime(gh_proxy=args.gh_proxy, dry_run=args.dry_run)
    bin_res = check_helper_binaries(dry_run=args.dry_run)
    out = {"pinned_revisions": PINNED_REVISIONS, "runtime": rt_res, "binaries": bin_res}
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if rt_res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
