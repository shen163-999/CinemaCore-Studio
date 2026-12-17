#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY=".venv/bin/python"
if [ ! -x "$PY" ]; then
  PY="python3"
fi

echo "Starting CinemaCore Studio v1.3 at http://127.0.0.1:8199/ ..."
exec "$PY" apps/studio_app.py
