# -*- coding: utf-8 -*-
"""CinemaCore Open-Source Release Hygiene Gate (tools/audit_release_hygiene.py).

Zero-tolerance automated gate executed before EVERY git commit / GitHub push:
  1. Privacy & portability scan: 0 personal usernames, private local drives, or private project names
  2. Secret & token scan: 0 leaked HF/GitHub/OpenAI API keys
  3. Pure ASCII root filenames & line-ending discipline (root `.bat` strictly CRLF, `.sh` strictly LF)
  4. Artifact cleanliness: 0 tracked `compat_report.*`, `configs/engine.yaml`, `vendor/`, `models/`, `outputs/`
  5. Size budget: 0 files > 2 MiB and total repository source size < 5 MiB
  6. Syntax compile gate: 100% `py_compile` pass on every Python file in the repository
"""
from __future__ import annotations

import json
import py_compile
import re
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]

SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache"}
FORBIDDEN_RUNTIME_DIRS = {"vendor", "models", "outputs", "tmp", "cache"}
FORBIDDEN_TRACKED_GLOBS = ("compat_report.*", "configs/engine.yaml")

# Personal / machine-specific patterns that must NEVER appear in the public open-source repo
PRIVACY_PATTERNS = [
    ("private_win_user", re.compile(r"C:\\Users\\[^\s'\"/\\]+", re.I)),
    ("private_d_ai", re.compile(r"D:\\AI\\", re.I)),
    ("private_d_comfy", re.compile(r"D:\\Comfy\\", re.I)),
    ("private_maestro", re.compile(r"\bMaestro\b")),
    ("private_extremelocalai", re.compile(r"ExtremeLocalAI", re.I)),
    ("private_pirouter", re.compile(r"PiRouterHardlinks", re.I)),
    ("private_env_rtx50", re.compile(r"\benv-rtx50\b")),
    ("private_aux_workers", re.compile(r"\baux_workers\b")),
]

SECRET_PATTERNS = [
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("gh_pat", re.compile(r"\b(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9]{24,}\b")),
]

TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".json", ".html", ".css", ".js", ".txt", ".bat", ".sh", ".ps1", ".toml", ".gitignore"}


def audit_repository(root: Path = REPO_ROOT) -> Dict[str, object]:
    issues: List[str] = []
    warnings: List[str] = []
    checked_py = 0
    total_bytes = 0
    file_count = 0

    # 1. Pure ASCII root filenames + line-ending verification
    for child in sorted(root.iterdir()):
        if child.name in SKIP_DIRS:
            continue
        if not child.name.isascii():
            issues.append(f"Non-ASCII root entry forbidden: {child.name}")
        if child.is_dir() and child.name in FORBIDDEN_RUNTIME_DIRS:
            non_empty = [p for p in child.rglob("*") if p.is_file() and p.name != ".gitkeep"]
            if non_empty:
                issues.append(f"Runtime directory '{child.name}/' contains {len(non_empty)} uncommitted file(s) before release")
        if child.is_file():
            if child.suffix == ".bat":
                raw = child.read_bytes()
                if b"\n" in raw.replace(b"\r\n", b""):
                    issues.append(f"Root Windows launcher {child.name} MUST use strict CRLF line endings")
            elif child.suffix == ".sh":
                raw = child.read_bytes()
                if b"\r\n" in raw:
                    issues.append(f"Root Linux launcher {child.name} MUST use strict LF line endings")

    # 2. Forbidden temporary/config files
    for pat in FORBIDDEN_TRACKED_GLOBS:
        for hit in root.glob(pat):
            if hit.is_file():
                issues.append(f"Machine-specific/report file must be deleted before commit: {hit.relative_to(root)}")

    # 3. Walk all source files
    self_path = Path(__file__).resolve()
    for p in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        # Skip runtime dirs already flagged above
        if rel.parts and rel.parts[0] in FORBIDDEN_RUNTIME_DIRS:
            continue

        sz = p.stat().st_size
        total_bytes += sz
        file_count += 1
        if p.suffix.lower() in (".mp4", ".mkv", ".mov", ".wav", ".safetensors", ".gguf", ".ckpt", ".pth"):
            issues.append(f"Heavy binary/video file forbidden inside Git source tree (upload to GitHub Release instead): {rel}")
        if sz > 2 * 1024 * 1024:
            issues.append(f"File exceeds 2 MiB limit ({sz / (1024**2):.2f} MiB): {rel}")

        # Syntax check every Python file
        if p.suffix == ".py":
            checked_py += 1
            try:
                py_compile.compile(str(p), doraise=True)
            except py_compile.PyCompileError as exc:
                issues.append(f"py_compile failed for {rel}: {exc}")

        # Privacy & secret scans (skip scanning this auditor's own regex definitions)
        if p.resolve() == self_path:
            continue
        if p.suffix.lower() in TEXT_SUFFIXES or p.name in (".gitignore", "LICENSE"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for tag, rx in PRIVACY_PATTERNS:
                m = rx.search(txt)
                if m:
                    issues.append(f"Privacy/portability leak [{tag}] in {rel}: '{m.group(0)}'")
            for tag, rx in SECRET_PATTERNS:
                m = rx.search(txt)
                if m:
                    issues.append(f"Potential secret leak [{tag}] in {rel}")

    total_mb = round(total_bytes / (1024 ** 2), 3)
    if total_mb >= 5.0:
        issues.append(f"Total source repo size {total_mb:.2f} MiB exceeds 5.0 MiB limit")

    return {
        "ok": len(issues) == 0,
        "root": str(root),
        "file_count": file_count,
        "checked_py": checked_py,
        "total_size_mb": total_mb,
        "issues": issues,
        "warnings": warnings,
    }


def main() -> int:
    report = audit_repository(REPO_ROOT)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
