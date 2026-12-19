#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "============================================================"
echo " CinemaCore Studio v2.0 Dynamic - One-Click Setup and Launch"
echo "============================================================"

if ! command -v python3 >/dev/null 2>&1; then
  echo "[ERROR] python3 (3.10+) not found on PATH."
  exit 1
fi

for arg in "$@"; do
  if [ "$arg" = "--dry-run" ]; then
    exec python3 tools/auto_setup.py "$@"
  fi
done

python3 tools/auto_setup.py --interactive "$@"
exec bash ./start_cinemacore.sh
