"""Display naming + figure binding (no cross-version fallback)."""
from __future__ import annotations

from fastapi.testclient import TestClient

from studio.api.main import app
from studio.api.naming import policy_catalog, policy_label

client = TestClient(app)


def test_policies_group_m1_b5():
    r = client.get("/api/policies")
    assert r.status_code == 200
    ids = [p["id"] for p in r.json()]
    assert "M1_quadrant_evidence" in ids
    assert "B5_bsd_diffmag" not in ids  # grouped away from normal UI list
    assert policy_label("M1_quadrant_evidence") == "BSD Detector Magnitude"
    assert any(p.get("equivalent_to") == "B5_bsd_diffmag" for p in policy_catalog())


def test_experiments_use_scientific_labels():
    r = client.get("/api/experiments")
    body = r.json()
    labels = {e["run_id"]: e["label"] for e in body}
    assert labels["v3_completion"] == "Comprehensive Measurement Study"
    assert labels["v1_historical"] == "Original Baseline Study"
    hist = [e for e in body if e.get("history")]
    assert len(hist) >= 2


def test_figure_no_cross_version_fallback_for_missing_history_dir():
    # Historical figure_dir may be empty — must 404 rather than serving another run's file silently
    r = client.get("/api/figures/does_not_exist_xyz", params={"run_id": "v1_historical"})
    assert r.status_code == 404
    assert "no cross-version fallback" in r.json()["detail"].lower() or "unavailable" in r.text.lower()


def test_health_default_is_comprehensive():
    h = client.get("/api/health")
    assert h.json()["default_run_id"] == "v3_completion"
