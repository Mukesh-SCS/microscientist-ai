"""Studio API tests — frozen artifacts only (no fabricated values)."""
from __future__ import annotations

from fastapi.testclient import TestClient

from studio.api.main import app

client = TestClient(app)


def test_health_and_protocol():
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["protocol_freeze_verified"] is True
    p = client.get("/api/protocol")
    assert p.status_code == 200
    assert p.json()["directional_geometry"] == "BLOCKED"
    assert p.json()["eds_proxy"] == "NA"
    assert p.json()["m1_equals_b5"] is True


def test_scientific_audit_m1_b5():
    a = client.get("/api/scientific/audit")
    assert a.status_code == 200
    body = a.json()
    assert body["m1_identical_to_b5_windows"]["brass_eval"] is True
    assert body["m1_identical_to_b5_windows"]["polymer_fine"] is True
    assert body["retuning_forbidden"] is True


def test_agent_answers_not_raw_dump():
    a = client.post(
        "/api/agent/ask",
        json={
            "field": "brass_eval",
            "question": "Why does M2 underperform on brass?",
            "run_id": "v2_correction",
            "planning_mode": False, "force_offline": True,
        },
    )
    assert a.status_code == 200
    body = a.json()
    assert "answer" in body
    assert "dilut" in body["answer"].lower() or "equal-weight" in body["answer"].lower()
    assert body.get("calculated_evidence") is not None
    assert "baseline_comparison.csv" in " ".join(body.get("citations", [])) or "v2" in " ".join(body.get("citations", []))
    assert isinstance(body.get("answer"), str) and "field,policy,status" not in body["answer"]


def test_agent_m1_b5_and_geometry():
    a = client.post(
        "/api/agent/ask",
        json={"question": "Why are M1 and B5 identical?", "run_id": "v2_correction", "planning_mode": False, "force_offline": True},
    )
    assert "same" in a.json()["answer"].lower() or "share" in a.json()["answer"].lower() or "identical" in a.json()["answer"].lower()
    g = client.post(
        "/api/agent/ask",
        json={"question": "geometry orientation", "run_id": "v2_correction", "planning_mode": False, "force_offline": True},
    )
    assert "BLOCKED" in g.json()["answer"]


def test_summary_and_replay():
    s = client.get("/api/results/summary")
    assert s.json()["materials"] == 3
    r = client.get("/api/replay/steps", params={"field": "brass_eval", "policy": "M2_reliability_fusion"})
    assert r.status_code == 200
    assert r.json()["not_live_microscope"] is True
    assert len(r.json()["steps"]) == 6


def test_planner_export_json():
    r = client.get("/api/planner/export", params={"field": "polymer_fine", "policy": "M1_quadrant_evidence", "fmt": "json"})
    assert r.status_code == 200
    assert b"targets" in r.content


def test_planner_no_silent_fallback_wire_bsd():
    r = client.get("/api/planner/targets", params={"field": "wire_60um", "policy": "M1_quadrant_evidence"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "unavailable"
    assert body["targets"] == []


def test_agent_m2_uses_active_material():
    a = client.post(
        "/api/agent/ask",
        json={
            "field": "polymer_fine",
            "question": "Why does M2 underperform?",
            "run_id": "v2_correction",
            "planning_mode": False, "force_offline": True,
        },
    )
    assert a.status_code == 200
    ans = a.json()["answer"]
    assert "polymer_fine" in ans
    assert "brass under" not in ans.lower()


def test_health_reports_default_run():
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json().get("default_run_id")
