#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

exec python3 adapter/cinemacore_adapter.py --interactive --html compat_report.html --json compat_report.json "$@"
