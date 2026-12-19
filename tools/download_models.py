# -*- coding: utf-8 -*-
"""CinemaCore High-Speed Multi-Thread Model Downloader (tools/download_models.py).

Features:
  - Zero-404 per-file mirror routing:
      * Qwen3 Director GGUF -> ModelScope domestic primary (~150ms) + hf-mirror/HF fallback
      * LTX-2.5 & FlashVSR  -> hf-mirror.com domestic primary + huggingface.co fallback
      * FlashVSR posi_prompt -> Verified GitHub Raw direct URL
  - Zero-dependency concurrent HTTP Range chunked downloader (default `--workers 8`,
    auto-enabled for files >= 64 MiB when server advertises `Accept-Ranges: bytes`,
    with per-chunk resume metadata and automatic single-stream fallback)
  - Strict disk-space preflight (>= 60 GiB for convert_int8; >= 50 GiB for direct_w4a8)
  - Optional verified local INT8 -> Plan B+ W4A8 quantization (`--remove-src-after-convert`)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adapter.cinemacore_adapter import probe_network_mirrors

MANIFEST_PATH = REPO_ROOT / "configs" / "models_manifest.json"
USER_AGENT = "CinemaCore-Downloader/2.0"
MULTITHREAD_MIN_BYTES = 64 * 1024 * 1024  # 64 MiB threshold for parallel Range chunks


def _free_disk_gib(path: Path) -> float:
    return round(shutil.disk_usage(str(path)).free / (1024 ** 3), 2)


def _select_source(requested: str) -> str:
    req = requested.strip().lower()
    if req in ("modelscope", "hf-mirror", "huggingface"):
        return req
    net = probe_network_mirrors(timeout_sec=3.0)
    return str(net.get("recommended") or "hf-mirror")


def _build_candidate_urls(entry: Dict[str, Any], primary_source: str, custom_w4a8_url: str = "") -> List[str]:
    urls: List[str] = []
    if custom_w4a8_url and entry.get("id") == "distilled_w4a8":
        urls.append(custom_w4a8_url.strip())

    direct_list = [u.strip() for u in (entry.get("direct_urls") or []) if isinstance(u, str) and u.strip()]
    if primary_source == "huggingface":
        # Overseas users prefer direct GitHub raw before China gh-proxy mirror
        direct_list.sort(key=lambda u: 1 if "gh-proxy.com" in u else 0)
    urls.extend(direct_list)

    ms_url = (
        f"https://www.modelscope.cn/models/{entry['ms_repo']}/resolve/master/{entry['ms_path']}"
        if entry.get("ms_repo") and entry.get("ms_path")
        else None
    )
    hfm_url = (
        f"https://hf-mirror.com/{entry['hf_repo']}/resolve/main/{entry['hf_path']}"
        if entry.get("hf_repo") and entry.get("hf_path")
        else None
    )
    hf_url = (
        f"https://huggingface.co/{entry['hf_repo']}/resolve/main/{entry['hf_path']}"
        if entry.get("hf_repo") and entry.get("hf_path")
        else None
    )

    if primary_source == "modelscope":
        ordered = [ms_url, hfm_url, hf_url]
    elif primary_source == "huggingface":
        ordered = [hf_url, hfm_url, ms_url]
    else:
        ordered = [hfm_url, ms_url, hf_url]

    for u in ordered:
        if u and u not in urls:
            urls.append(u)
    return urls


def _probe_remote_range(url: str, timeout: float = 20.0) -> Tuple[int, bool, str]:
    """Return (content_length, supports_range, content_type) via HEAD."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        cl_raw = resp.headers.get("Content-Length") or "0"
        cl = int(cl_raw) if cl_raw.isdigit() else 0
        ar = str(resp.headers.get("Accept-Ranges") or "").lower()
        ct = str(resp.headers.get("Content-Type") or "").lower()
        return cl, ("bytes" in ar), ct


def _download_single_stream(url: str, part: Path, dest: Path, label: str) -> None:
    for retry_416 in range(2):
        try:
            existing = part.stat().st_size if part.is_file() else 0
            headers = {"User-Agent": USER_AGENT}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                ctype = str(resp.headers.get("Content-Type") or "").lower()
                if "text/html" in ctype and not dest.name.endswith(".html"):
                    raise IOError(f"Mirror returned HTML page instead of model binary ({url})")
                total_header = resp.headers.get("Content-Length")
                total_bytes = int(total_header) + (existing if status == 206 else 0) if (total_header and total_header.isdigit()) else 0
                mode = "ab" if (existing > 0 and status == 206) else "wb"
                written = existing if mode == "ab" else 0
                print(f"[download/1T] {label} <- {url} (resume={written / (1024**2):.1f} MiB)", flush=True)
                t0 = time.perf_counter()
                last_log = t0
                with open(part, mode) as out_f:
                    while True:
                        chunk = resp.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        written += len(chunk)
                        now = time.perf_counter()
                        if now - last_log >= 3.0:
                            mb_s = (written - (existing if mode == "ab" else 0)) / max(0.1, now - t0) / (1024 ** 2)
                            pct = f"{written / total_bytes * 100:.1f}%" if total_bytes > 0 else f"{written / (1024**2):.1f} MiB"
                            print(f"  -> {label}: {pct} ({mb_s:.1f} MiB/s)", flush=True)
                            last_log = now
                if total_bytes > 0 and written < total_bytes:
                    raise IOError(f"Incomplete download: got {written} / {total_bytes} bytes")
            os.replace(part, dest)
            print(f"[download] OK: {dest.relative_to(REPO_ROOT)} ({dest.stat().st_size / (1024**2):.1f} MiB)", flush=True)
            return
        except urllib.error.HTTPError as he:
            if he.code == 416 and retry_416 == 0 and part.is_file():
                part.unlink(missing_ok=True)
                continue
            raise


def _download_parallel_ranges(
    url: str,
    part: Path,
    dest: Path,
    label: str,
    total_bytes: int,
    workers: int,
) -> None:
    """Zero-dependency concurrent HTTP Range chunked download with per-chunk resume."""
    meta_p = Path(str(part) + ".meta.json")
    n_workers = max(2, min(16, int(workers)))
    chunk_size = max(16 * 1024 * 1024, (total_bytes + n_workers * 4 - 1) // (n_workers * 4))
    ranges: List[Tuple[int, int]] = []
    pos = 0
    while pos < total_bytes:
        end = min(total_bytes - 1, pos + chunk_size - 1)
        ranges.append((pos, end))
        pos = end + 1

    done_chunks: set[int] = set()
    if part.is_file() and part.stat().st_size == total_bytes and meta_p.is_file():
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if meta.get("url") == url and meta.get("total_bytes") == total_bytes and meta.get("num_chunks") == len(ranges):
                done_chunks = set(int(i) for i in meta.get("done", []))
        except Exception:
            done_chunks = set()
    else:
        with open(part, "wb") as f:
            f.truncate(total_bytes)

    lock = threading.Lock()
    bytes_done = sum((ranges[i][1] - ranges[i][0] + 1) for i in done_chunks if 0 <= i < len(ranges))
    bytes_new = 0
    t0 = time.perf_counter()
    last_log = [t0]

    print(
        f"[download/{n_workers}T] {label} <- {url} ({total_bytes / (1024**3):.2f} GiB, "
        f"{len(ranges)} chunks, resumed={len(done_chunks)})",
        flush=True,
    )

    def _save_meta() -> None:
        tmp_m = Path(str(meta_p) + ".tmp")
        tmp_m.write_text(
            json.dumps({"url": url, "total_bytes": total_bytes, "num_chunks": len(ranges), "done": sorted(done_chunks)}),
            encoding="utf-8",
        )
        os.replace(tmp_m, meta_p)

    def _fetch_one(idx: int, start: int, end: int) -> None:
        nonlocal bytes_done, bytes_new
        expected = end - start + 1
        for attempt in range(3):
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"},
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    if getattr(resp, "status", 200) != 206:
                        raise IOError(f"Server did not honor Range (status={getattr(resp, 'status', 200)})")
                    buf = bytearray()
                    while len(buf) < expected:
                        blk = resp.read(min(2 * 1024 * 1024, expected - len(buf)))
                        if not blk:
                            break
                        buf.extend(blk)
                    if len(buf) != expected:
                        raise IOError(f"Chunk {idx} truncated: {len(buf)} / {expected}")
                with open(part, "r+b") as f:
                    f.seek(start)
                    f.write(buf)
                with lock:
                    done_chunks.add(idx)
                    bytes_done += expected
                    bytes_new += expected
                    now = time.perf_counter()
                    if now - last_log[0] >= 3.0 or len(done_chunks) == len(ranges):
                        mb_s = bytes_new / max(0.1, now - t0) / (1024 ** 2)
                        pct = bytes_done / total_bytes * 100.0
                        print(f"  -> {label}: {pct:.1f}% ({bytes_done / (1024**2):.0f}/{total_bytes / (1024**2):.0f} MiB, {mb_s:.1f} MiB/s)", flush=True)
                        last_log[0] = now
                        _save_meta()
                return
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1.0 * (attempt + 1))

    pending = [(i, s, e) for i, (s, e) in enumerate(ranges) if i not in done_chunks]
    if pending:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_fetch_one, i, s, e) for i, s, e in pending]
            for fut in as_completed(futs):
                fut.result()

    if len(done_chunks) != len(ranges):
        raise IOError(f"Missing chunks after parallel download: {len(done_chunks)}/{len(ranges)}")
    meta_p.unlink(missing_ok=True)
    os.replace(part, dest)
    print(f"[download] OK: {dest.relative_to(REPO_ROOT)} ({dest.stat().st_size / (1024**2):.1f} MiB)", flush=True)


def _download_with_resume(urls: List[str], dest: Path, label: str, *, workers: int = 8) -> None:
    if not urls:
        raise RuntimeError(
            f"No download URL configured for {label}. "
            "Use default `--mode convert_int8` or supply `--w4a8-url <URL>`."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    meta_p = Path(str(part) + ".meta.json")

    last_err: Optional[Exception] = None
    for idx_u, url in enumerate(urls):
        if idx_u > 0:
            part.unlink(missing_ok=True)
            meta_p.unlink(missing_ok=True)
        try:
            use_parallel = False
            total_b = 0
            if workers > 1:
                try:
                    total_b, range_ok, ctype = _probe_remote_range(url)
                    if "text/html" in ctype and not dest.name.endswith(".html"):
                        raise IOError(f"Mirror returned HTML error page ({url})")
                    use_parallel = bool(range_ok and total_b >= MULTITHREAD_MIN_BYTES)
                except urllib.error.HTTPError:
                    raise
                except Exception:
                    use_parallel = False

            if use_parallel:
                _download_parallel_ranges(url, part, dest, label, total_b, workers)
            else:
                _download_single_stream(url, part, dest, label)
            return
        except Exception as exc:
            last_err = exc
            print(f"[download] Source failed ({url}): {exc}", flush=True)
    raise RuntimeError(f"All mirrors failed for {label}: {last_err}")


def collect_download_plan(
    manifest: Dict[str, Any],
    *,
    mode: str,
    director_tier: str,
    skip_vsr: bool,
) -> List[Dict[str, Any]]:
    groups = manifest["groups"]
    selected_keys = ["ltx25_core"]
    if mode == "convert_int8":
        selected_keys.append("ltx25_transformer_convert_int8")
    else:
        selected_keys.append("ltx25_transformer_direct_w4a8")

    if not skip_vsr:
        selected_keys.append("flashvsr_v11")
    if director_tier == "qwen3_4b":
        selected_keys.append("director_qwen3_4b")
    elif director_tier == "qwen3_8b":
        selected_keys.append("director_qwen3_8b")

    files: List[Dict[str, Any]] = []
    for gk in selected_keys:
        grp = groups.get(gk) or {}
        for item in grp.get("files") or []:
            files.append(item)
    return files


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CinemaCore Studio v2.0 Dynamic High-Speed Domestic/Global Model Downloader")
    ap.add_argument("--mode", choices=["convert_int8", "direct_w4a8"], default="convert_int8")
    ap.add_argument("--source", choices=["auto", "modelscope", "hf-mirror", "huggingface"], default="auto")
    ap.add_argument("--workers", type=int, default=8, help="Concurrent HTTP Range download threads for large files (default: 8)")
    ap.add_argument("--w4a8-url", default="", help="Optional custom direct URL for pre-quantized ltx25_distilled_w4a8.safetensors")
    ap.add_argument("--director-tier", choices=["qwen3_4b", "qwen3_8b", "none"], default="qwen3_8b")
    ap.add_argument("--skip-vsr", action="store_true", help="Skip FlashVSR v1.1 super-resolution weights (~6.0 GiB)")
    ap.add_argument("--remove-src-after-convert", action="store_true", help="In convert_int8 mode, delete source INT8 after verified W4A8 quantization")
    ap.add_argument("--dry-run", action="store_true", help="Print planned files, mirror order, and disk check without downloading")
    args = ap.parse_args(argv)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    req_gib = float(manifest["disk_requirements_gib"][args.mode])
    free_gib = _free_disk_gib(REPO_ROOT)
    primary = _select_source(args.source)
    plan_files = collect_download_plan(
        manifest,
        mode=args.mode,
        director_tier=args.director_tier,
        skip_vsr=args.skip_vsr,
    )

    missing = [f for f in plan_files if not (REPO_ROOT / f["dest"]).is_file()]
    est_gb = round(sum(float(f.get("approx_gb", 0.0)) for f in missing), 2)

    summary = {
        "mode": args.mode,
        "primary_mirror": primary,
        "workers": max(1, int(args.workers)),
        "disk_free_gib": free_gib,
        "disk_required_gib": req_gib,
        "disk_ok": free_gib >= req_gib,
        "total_files": len(plan_files),
        "missing_files": len(missing),
        "missing_approx_gb": est_gb,
        "dry_run": args.dry_run,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.dry_run:
        for f in missing:
            urls = _build_candidate_urls(f, primary, args.w4a8_url)
            top = urls[0] if urls else "(supply --w4a8-url)"
            print(f"  [DRY-RUN] {f['dest']} (~{f['approx_gb']} GiB) -> {top}")
        return 0

    if missing and free_gib < req_gib:
        print(
            f"[ERROR] Insufficient disk space: {free_gib:.1f} GiB free < {req_gib:.0f} GiB required for mode={args.mode}.",
            file=sys.stderr,
        )
        return 2

    for f in missing:
        dest = REPO_ROOT / f["dest"]
        urls = _build_candidate_urls(f, primary, args.w4a8_url)
        _download_with_resume(urls, dest, f["id"], workers=args.workers)

    if args.mode == "convert_int8":
        w4a8_dst = REPO_ROOT / "models" / "ltx25" / "ltx25_distilled_v2_dehydrated.safetensors"
        int8_src = REPO_ROOT / "models" / "ltx25" / "ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors"
        if not w4a8_dst.is_file() and int8_src.is_file():
            venv_py = (
                REPO_ROOT / ".venv" / "Scripts" / "python.exe"
                if sys.platform == "win32"
                else REPO_ROOT / ".venv" / "bin" / "python"
            )
            py_exe = str(venv_py) if venv_py.is_file() else sys.executable
            cmd = [
                py_exe,
                str(REPO_ROOT / "surgery" / "quantize_distilled_w4a8.py"),
                "--recipe", "v2_dehydrated",
                "--src", str(int8_src),
                "--dst", str(w4a8_dst),
            ]
            if args.remove_src_after_convert:
                cmd.append("--remove-src")
            print("[download] Running verified local INT8 -> V2.0 Dehydrated W4A8 (11.50 GiB) conversion...", flush=True)
            subprocess.check_call(cmd, cwd=str(REPO_ROOT))

    print("[download] All requested model assets are ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
