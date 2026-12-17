# Contributing to CinemaCore Studio

Thank you for your interest in CinemaCore Studio!

## Policy Reminder
- This project is released **AS-IS** with no 1-on-1 installation support. Please read `AGENTS.md` (or hand it to your Coding Agent) before opening environment issues.
- Community benchmark contributions for **RTX 30 / 40 series** and **8GB / 16GB+ VRAM** tiers are especially welcome! Attach your `compat_report.json` and 5s render timings in a PR or Issue.

## Before Opening a Pull Request
1. Keep root scripts pure ASCII (`.bat` CRLF, `.sh` LF) and avoid committing machine-specific files (`configs/engine.yaml`, `compat_report.*`, `models/`, `vendor/`, `outputs/`).
2. Run all local gates and ensure 100% pass:
   ```bash
   python tools/audit_release_hygiene.py
   python -m unittest tests/test_hardware_adaptation.py tests/test_gate1_unit.py tests/test_industrial_ci.py -v
   ```
3. Never relax the `sm_80` compute-capability floor or remove the AI Director VRAM mutual-exclusion barrier (`stop_director_and_wait_vram_free`).
