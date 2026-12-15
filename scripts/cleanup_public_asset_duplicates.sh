#!/usr/bin/env bash
# Remove accidental nested public asset trees (demo/demo, models/models, ort/ort).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PUB="$ROOT/studio/web/public"

remove_nested() {
  local parent="$1"
  local name="$2"
  local nested="$parent/$name"
  if [[ -d "$nested" ]]; then
    echo "Removing nested duplicate: $nested"
    rm -rf "$nested"
  fi
}

remove_nested "$PUB/demo" "demo"
remove_nested "$PUB/models" "models"
remove_nested "$PUB/ort" "ort"

# Also scrub any staged dist copies
if [[ -d "$ROOT/studio/web/dist" ]]; then
  remove_nested "$ROOT/studio/web/dist/demo" "demo"
  remove_nested "$ROOT/studio/web/dist/models" "models"
  remove_nested "$ROOT/studio/web/dist/ort" "ort"
fi

echo "Public asset duplicate cleanup done."
