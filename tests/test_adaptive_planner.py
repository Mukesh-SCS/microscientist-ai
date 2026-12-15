"""Adaptive GP sequential planner — synthetic only (no frozen artifact mutation)."""
from __future__ import annotations

from fastapi.testclient import TestClient

from microscientist_core.adaptive.gp_planner import AdaptiveGPConfig, AdaptiveGPPlanner
from microscientist_core.adaptive.features import generate_candidates
from microscientist_core.adaptive.replay import AdaptiveInvestigation
from microscientist_core.adaptive.synthetic_benchmark import SyntheticWorld, run_synthetic_comparison
from studio.api.main import app

client = TestClient(app)


def test_sequential_never_sees_full_afm_array():
    w = SyntheticWorld(seed=3).generate()
    inv = AdaptiveInvestigation(
        field_id="t",
        se=w["se"],
        afm=w["afm"],
        gmag=w["gmag"],
        pitch_y_um=0.05,
        pitch_x_um=0.05,
        side=24,
        budget_k=3,
        stride=8,
        config=AdaptiveGPConfig(seed=3),
    )
    inv.start_investigation()
    inv.propose_next_measurement()
    denied = inv.reveal_recorded_observation()
    assert denied["status"] == "WITHHELD"
    inv.lock_measurement()
    revealed = inv.reveal_recorded_observation()
    assert revealed["status"] == "ok"
    assert revealed["image_bytes_returned"] is False
    assert "afm" not in revealed


def test_adaptive_improves_or_runs_budget():
    w = SyntheticWorld(seed=11).generate()
    inv = AdaptiveInvestigation(
        field_id="t",
        se=w["se"],
        afm=w["afm"],
        gmag=w["gmag"],
        pitch_y_um=0.05,
        pitch_x_um=0.05,
        side=24,
        budget_k=5,
        stride=8,
        config=AdaptiveGPConfig(seed=11),
    )
    summary = inv.run_automatic()
    assert len(summary["steps"]) == 5
    assert summary["not_live_microscope"] is True


def test_static_gp_topk():
    w = SyntheticWorld(seed=2).generate()
    cands = generate_candidates(se=w["se"], gmag=w["gmag"], qsum=w["qsum"], side=24, pitch_y_um=0.05, pitch_x_um=0.05, stride=10)
    gp = AdaptiveGPPlanner(cands, AdaptiveGPConfig(seed=2))
    tops = gp.static_topk(5)
    assert len(tops) == 5


def test_synthetic_benchmark_writes(tmp_path):
    out = run_synthetic_comparison(tmp_path, test_seeds=(101, 102), budget_k=3, side=24)
    assert out["aggregate"]
    assert (tmp_path / "synthetic_method_comparison.csv").is_file()


def test_adaptive_api_lock_reveal():
    s = client.post("/api/adaptive/start", json={"field_id": "synthetic_demo", "budget_k": 3, "seed": 101})
    assert s.status_code == 200
    sid = s.json()["session_id"]
    p = client.post("/api/adaptive/tool", json={"session_id": sid, "tool": "propose_next_measurement"})
    assert p.status_code == 200 and p.json()["status"] == "ok"
    bad = client.post("/api/adaptive/tool", json={"session_id": sid, "tool": "reveal_recorded_observation"})
    assert bad.json()["status"] == "WITHHELD"
    client.post("/api/adaptive/tool", json={"session_id": sid, "tool": "lock_measurement"})
    ok = client.post("/api/adaptive/tool", json={"session_id": sid, "tool": "reveal_recorded_observation"})
    assert ok.json()["status"] == "ok"
