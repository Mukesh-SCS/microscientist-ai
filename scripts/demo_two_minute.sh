#!/usr/bin/env bash
# Spoken / checklist outline for a ~2 minute demonstration (no recording required).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT"
cd "$ROOT"
source .venv/bin/activate

echo "=== MicroScientist AI — 2-minute demo checklist ==="
echo
echo "0:00–0:20  Problem: where to measure next after a fast SEM/BSD survey under LIMITED registration?"
echo "0:20–0:40  Workspace: survey SE/BSD only; locked K=5 ROIs; classical methods are defaults."
echo "0:40–1:05  Evaluation: corrected factorial n=100 — BSD 0.352 > classical adaptive 0.299 ≫ learned 0.069."
echo "1:05–1:25  Residual GP independent eval: +0.051 vs classical adaptive; learned incremental ≈0; still trails BSD."
echo "1:25–1:45  AI Scientist: geometry → BLOCKED; EDS → NA; learned embeddings → negative result."
echo "1:45–2:00  Adaptive Investigation replay (offline) + Pages public demo note (no Claude keys)."
echo

python - <<'PY'
from microscientist_core.protocol import verify_freeze_hash
import json
from pathlib import Path
assert verify_freeze_hash()
p = json.loads(Path("splits/parameter_freeze_v1.json").read_text())
print("Freeze OK · parameter", p["parameter_freeze_sha256"][:16] + "…")
print("Open Studio: bash scripts/run_studio.sh")
print("Central results: RESULTS.md")
PY
