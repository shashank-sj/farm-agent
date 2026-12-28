#!/usr/bin/env bash
# Can the HF Space install requirements.txt? The Space's Docker build runs one pip install
# with our file plus the packages below, so a pin that conflicts with them only fails there,
# after a green CI run. This resolves the same command without installing anything.
# If HF changes the command (it's in the Space's build log), update it here.
set -euo pipefail
cd "$(dirname "$0")/.."
readme_value() { sed -n "s/^$1: *//p" README.md | head -n 1 | tr -d "\"\r"; }

uvx --python "$(readme_value python_version)" pip install --dry-run --ignore-installed --quiet \
  -r requirements.txt \
  "gradio[oauth,mcp]==$(readme_value sdk_version)" "uvicorn>=0.14.0" "websockets>=10.4" spaces
echo "OK: the HF Space can install requirements.txt"
