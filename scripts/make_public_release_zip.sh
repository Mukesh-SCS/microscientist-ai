#!/usr/bin/env bash
# Build a public-release ZIP from an explicit allowlist (no private data).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/microscientist-ai-public.zip}"
# zip runs from STAGE; always resolve absolute so the archive is not deleted with STAGE
case "$OUT" in
  /*) ;;
  *) OUT="$ROOT/$OUT" ;;
esac
ALLOW="$ROOT/configs/public_release_allowlist.txt"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

# Stage without mutating the working tree.

while IFS= read -r line || [[ -n "$line" ]]; do
  [[ -z "$line" || "$line" =~ ^# ]] && continue
  src="$ROOT/$line"
  if [[ -e "$src" ]]; then
    mkdir -p "$STAGE/$(dirname "$line")"
    if [[ -d "$src" ]]; then
      mkdir -p "$STAGE/$line"
      cp -a "$src/." "$STAGE/$line/"
    else
      cp -a "$src" "$STAGE/$line"
    fi
  else
    echo "WARN missing allowlisted path: $line" >&2
  fi
done < "$ALLOW"

# Scrub accidental secrets and private/binary bulk
find "$STAGE" -name '.env*' -delete
find "$STAGE" -name '*.pem' -delete
find "$STAGE" -name '*.key' -delete
find "$STAGE" \( -name '*.tif' -o -name '*.tiff' -o -name '*.fsexp' \) -delete
# Keep training JSON/curves; drop large weight files from default public zip (paths remain in RESULTS)
find "$STAGE" \( -name '*.pt' -o -name '*.pth' -o -name '*.ckpt' -o -name '*.safetensors' \) -delete
find "$STAGE" -type l -delete
find "$STAGE" \( -name '*.bundle' -o -name '*.git' \) -delete
find "$STAGE" -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true
find "$STAGE" -name 'node_modules' -type d -exec rm -rf {} + 2>/dev/null || true
find "$STAGE" -name '.venv' -type d -exec rm -rf {} + 2>/dev/null || true
# Never ship credentials or private checkpoints under experiments
find "$STAGE" -path '*/private/*' -delete 2>/dev/null || true

rm -f "$OUT"
(cd "$STAGE" && zip -qr "$OUT" .)
echo "Wrote $OUT ($(du -h "$OUT" | cut -f1))"
# Inventory
(cd "$STAGE" && find . -type f | sort > "$ROOT/results/public_release_inventory.txt")
echo "Inventory: results/public_release_inventory.txt"
