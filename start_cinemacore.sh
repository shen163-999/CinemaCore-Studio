#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY=".venv/bin/python"
if [ ! -x "$PY" ]; then
  PY="python3"
fi

echo "Starting CinemaCore Studio v2.0 Dynamic at http://127.0.0.1:8198/ ..."
exec "$PY" web_v2/studio_v2_server.py
