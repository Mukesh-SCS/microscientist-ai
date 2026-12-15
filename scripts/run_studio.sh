#!/usr/bin/env bash
# Two-process Studio demo: API :8000 + Vite :5173
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="${HOME}/.local/node-v22.14.0/bin:${PATH}"
export PYTHONPATH="$ROOT"
cd "$ROOT"
# shellcheck disable=SC1091
source .venv/bin/activate

echo "Protocol freeze check..."
python -c "from microscientist_core.protocol import verify_freeze_hash; assert verify_freeze_hash()"

# Free a stale Vite lock for *this* project only (does not touch other apps).
free_stale_vite() {
  local web="$ROOT/studio/web"
  local pids
  pids="$(pgrep -f "$web/node_modules/.bin/vite" || true)"
  if [[ -n "$pids" ]]; then
    echo "Stopping stale Studio Vite process(es): $pids"
    # shellcheck disable=SC2086
    kill $pids 2>/dev/null || true
    sleep 0.5
  fi
  rm -rf "$web/node_modules/.vite/lock"
}

free_stale_vite

echo "Starting API on http://127.0.0.1:8000 ..."
uvicorn studio.api.main:app --host 127.0.0.1 --port 8000 &
API_PID=$!
cleanup() {
  kill "$API_PID" 2>/dev/null || true
  free_stale_vite
}
trap cleanup EXIT

# Health check without curl (not installed on all hosts)
python - <<'PY'
import time
import urllib.error
import urllib.request

url = "http://127.0.0.1:8000/api/health"
for _ in range(30):
    try:
        with urllib.request.urlopen(url, timeout=1) as r:
            if r.status == 200:
                break
    except (urllib.error.URLError, TimeoutError):
        time.sleep(0.2)
else:
    raise SystemExit("API health check failed on :8000")
PY

echo "Starting Studio UI on http://127.0.0.1:5173 ..."
cd studio/web
npm run dev -- --host 127.0.0.1 --port 5173
