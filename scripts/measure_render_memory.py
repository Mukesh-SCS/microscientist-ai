#!/usr/bin/env python3
"""Estimate Studio API RSS for Render free-tier planning (no Docker required)."""
from __future__ import annotations

import json
import os
import resource
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MICROSCIENTIST_AI_OFFLINE", "1")
os.environ.setdefault("MICROSCIENTIST_PUBLIC_CLAUDE", "0")
os.environ.setdefault("MICROSCIENTIST_SERVE_STATIC", "0")


def rss_mb() -> float:
    # Linux: ru_maxrss is kB; macOS: bytes
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024 * 1024)
    return usage / 1024.0


def main() -> int:
    out: dict = {"platform": sys.platform, "samples": {}}
    t0 = time.time()
    import studio.api.main as main  # noqa: F401

    out["samples"]["after_import_mb"] = round(rss_mb(), 2)
    out["import_s"] = round(time.time() - t0, 3)

    from fastapi.testclient import TestClient
    from studio.api.main import app

    client = TestClient(app)
    r = client.get("/api/health")
    out["health_status"] = r.status_code
    out["health_body"] = r.json()
    out["samples"]["after_health_mb"] = round(rss_mb(), 2)

    # Synthetic adaptive investigation (typical judge path)
    peak = {"mb": rss_mb()}

    def _watch() -> None:
        while peak.get("run", True):
            peak["mb"] = max(peak["mb"], rss_mb())
            time.sleep(0.05)

    peak["run"] = True
    th = threading.Thread(target=_watch, daemon=True)
    th.start()
    start = client.post("/api/adaptive/start", json={"field_id": "synthetic_demo", "budget_k": 5, "seed": 101})
    out["adaptive_start_status"] = start.status_code
    body = start.json()
    sid = body.get("session_id")
    if sid:
        for tool in (
            "inspect_available_evidence",
            "propose_next_measurement",
            "inspect_prediction",
            "inspect_uncertainty",
            "lock_measurement",
            "reveal_recorded_observation",
            "summarize_investigation",
        ):
            client.post("/api/adaptive/tool", json={"session_id": sid, "tool": tool, "args": {}})
    peak["run"] = False
    th.join(timeout=1)
    out["samples"]["after_adaptive_mb"] = round(rss_mb(), 2)
    out["samples"]["peak_observed_mb"] = round(peak["mb"], 2)

    # Agent offline ask
    sess = client.post("/api/agent/session", json={"owner": "memory_probe"})
    sid2 = sess.json().get("session_id")
    ask = client.post(
        "/api/agent/ask",
        json={
            "question": "What is the registration status on brass?",
            "field": "synthetic_demo",
            "session_id": sid2,
            "force_offline": True,
        },
    )
    out["agent_ask_status"] = ask.status_code
    out["samples"]["after_agent_offline_mb"] = round(rss_mb(), 2)

    free_cap = 512.0
    headroom = free_cap - out["samples"]["peak_observed_mb"]
    out["render_free_512mb"] = {
        "peak_mb": out["samples"]["peak_observed_mb"],
        "headroom_mb": round(headroom, 2),
        "sufficient_estimated": headroom > 80,
        "note": "In-process TestClient RSS; Docker image + uvicorn may add ~50–120 MB. Prefer single worker.",
    }

    dest = ROOT / "results" / "render_memory_probe.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
