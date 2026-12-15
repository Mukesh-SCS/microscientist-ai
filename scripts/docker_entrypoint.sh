#!/bin/sh
# Render (and local Docker) entrypoint: bind 0.0.0.0 and honor dynamic PORT.
set -eu
PORT="${PORT:-8000}"
LIMIT="${UVICORN_LIMIT_CONCURRENCY:-16}"
TIMEOUT="${UVICORN_TIMEOUT_KEEP_ALIVE:-5}"
exec uvicorn studio.api.main:app \
  --host 0.0.0.0 \
  --port "$PORT" \
  --workers 1 \
  --limit-concurrency "$LIMIT" \
  --timeout-keep-alive "$TIMEOUT"
