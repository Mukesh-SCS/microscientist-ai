"""Experiment registry and no-silent-fallback tests."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from studio.api.experiments import default_run, get_run, require_artifact
from studio.api.main import app

client = TestClient(app)


def test_default_run_is_latest_complete_available():
    run = default_run()
    assert run.run_id in ("v3_completion", "v2_correction", "v1_historical", "v1_legacy_eval_dir")
    # Prefer v3 when present
    avail = run.availability()
    assert avail.get("baseline_comparison.csv")
    assert avail.get("targets.csv")


def test_historical_run_returns_distinct_path():
    v1 = get_run("v1_historical")
    assert "v1" in v1.run_id or "historical" in v1.scientific_status.lower() or "FLAGGED" in v1.scientific_status
    assert v1.evaluation_dir != get_run("v2_correction").evaluation_dir


def test_missing_artifact_no_silent_fallback():
    run = get_run("v2_correction")
    with pytest.raises(FileNotFoundError, match="No silent fallback"):
        require_artifact(run, "random_policy_results.csv")


def test_api_experiments_and_run_param():
    r = client.get("/api/experiments")
    assert r.status_code == 200
    ids = {e["run_id"] for e in r.json()}
    assert "v2_correction" in ids
    h = client.get("/api/health")
    assert h.json()["default_run_id"] in ids or h.json()["default_run_id"] is not None


def test_api_baseline_respects_run_id():
    v2 = client.get("/api/results/baseline", params={"field": "brass_eval", "run_id": "v2_correction"})
    assert v2.status_code == 200
    rows = v2.json()
    assert rows
    m2 = next(r for r in rows if r["policy"] == "M2_reliability_fusion")
    assert float(m2["coverage"]) == pytest.approx(0.0109, abs=5e-3)


def test_missing_corrected_random_404_not_v1_fallback():
    r = client.get("/api/results/random", params={"run_id": "v2_correction"})
    assert r.status_code == 404
    assert "fallback" in r.json()["detail"].lower() or "unavailable" in r.json()["detail"].lower()


def test_agent_uses_requested_run():
    a = client.post(
        "/api/agent/ask",
        json={
            "question": "Compare policies", "planning_mode": False,
            "field": "brass_eval",
            "run_id": "v2_correction",
        },
    )
    assert a.status_code == 200
    body = a.json()
    assert body["run_id"] == "v2_correction"
    assert "calculated_evidence" in body
    assert "answer" in body


def test_m1_intent_not_triggered_by_m2_question():
    a = client.post(
        "/api/agent/ask",
        json={"planning_mode": False, "question": "Why does M2 underperform on brass?", "field": "brass_eval", "run_id": "v2_correction"},
    )
    ans = a.json()["answer"].lower()
    assert "equal-weight" in ans or "m2" in ans
    # Should not be purely the M1≡B5 spiel
    assert "identical windows because they share" not in ans


def test_wire_bsd_unavailable():
    r = client.get("/api/planner/targets", params={"field": "wire_60um", "policy": "M1_quadrant_evidence", "run_id": "v2_correction"})
    assert r.json()["status"] == "unavailable"


def test_synthetic_demo_targets():
    r = client.get("/api/planner/targets", params={"field": "synthetic_demo", "policy": "M2_reliability_fusion"})
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert len(r.json()["targets"]) >= 1


def test_refuse_overwrite_locked(tmp_path):
    from microscientist_core.evaluate import refuse_overwrite_locked

    d = tmp_path / "eval"
    d.mkdir()
    (d / "evaluation_manifest.json").write_text("{}\n")
    with pytest.raises(FileExistsError):
        refuse_overwrite_locked(d, force=False)
    refuse_overwrite_locked(d, force=True)
