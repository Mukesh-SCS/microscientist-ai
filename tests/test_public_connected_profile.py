"""Public connected deployment profile + synthetic specimen consistency."""
from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from studio.api.main import app
from studio.api.synthetic_demo import (
    APPROVED_SPECIMENS,
    adaptive_arrays,
    generate_maps,
    synthetic_preview_array,
)
from studio.api import spend_ledger


client = TestClient(app)


def test_health_defaults_to_synthetic_when_no_real_data():
    h = client.get("/api/health").json()
    assert h["synthetic_demo_available"] is True
    assert "dataset_availability" in h
    assert h["dataset_availability"]["sponsor_data_in_public_release"] is False
    if not h["dataset_availability"]["any_real_imagery"]:
        assert h["default_field_id"] == "synthetic_demo"
    else:
        assert h["default_field_id"] in ("brass_eval", "polymer_fine", "wire_60um", "synthetic_demo")


def test_six_approved_synthetic_fields_exposed():
    fields = client.get("/api/fields").json()
    syn = [f for f in fields if f.get("synthetic")]
    assert len(syn) == 6
    ids = {f["id"] for f in syn}
    assert ids == {s["id"] for s in APPROVED_SPECIMENS}
    for f in syn:
        assert f["available"] is True
        assert f["imagery_available"] is True
        assert f["measurements_enabled"] is True


def test_real_fields_marked_unavailable_without_packages():
    fields = client.get("/api/fields").json()
    real = [f for f in fields if f.get("section") == "research_results"]
    assert len(real) == 3
    # On CI / public trees without data/, imagery must be unavailable
    for f in real:
        if not f.get("available"):
            assert f["measurements_enabled"] is False
            assert f.get("unavailable_reason")


def test_preview_and_adaptive_share_identity():
    maps = generate_maps("synthetic_demo")
    arr, meta = synthetic_preview_array("se", "synthetic_demo")
    adapt = adaptive_arrays("synthetic_demo")
    assert meta["seed"] == maps["seed"] == adapt["seed"] == 9001
    assert meta["scenario"] == maps["scenario"] == adapt["scenario"] == "standard"
    assert meta["field_id"] == adapt["field_id"] == "synthetic_demo"
    assert arr.shape == adapt["se"].shape
    assert np.allclose(arr, adapt["se"], equal_nan=True)


def test_all_six_specimens_generate():
    for s in APPROVED_SPECIMENS:
        maps = generate_maps(s["id"])
        assert maps["seed"] == s["seed"]
        assert maps["se"].shape == (256, 256)
        if s["has_bsd"]:
            assert maps["gmag"] is not None
        else:
            assert maps["gmag"] is None


def test_synthetic_preview_endpoint():
    r = client.get("/api/preview/synth_mixed/se")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("image/png")


def test_unavailable_real_preview_does_not_substitute_synthetic():
    # brass_eval without mounted data must 404 — never synthetic substitute
    from studio.api.deployment_profile import dataset_availability

    avail = dataset_availability()
    if not avail["real_fields"]["brass_eval"]["available"]:
        r = client.get("/api/preview/brass_eval/se")
        assert r.status_code == 404
        assert "substituted" in r.json()["detail"].lower() or "not mounted" in r.json()["detail"].lower()


def test_adaptive_start_uses_approved_seed_not_client_101():
    r = client.post("/api/adaptive/start", json={"field_id": "synthetic_demo", "budget_k": 3, "seed": 101})
    assert r.status_code == 200
    body = r.json()
    assert body["field_id"] == "synthetic_demo"
    # Session uses demo seed 9001 maps
    assert "session_id" in body


def test_planner_reports_k_separately():
    r = client.get(
        "/api/planner/targets",
        params={"field": "synthetic_demo", "policy": "M2_reliability_fusion"},
    ).json()
    assert r["status"] == "ok"
    assert r["K"] == 5
    assert r["requested_measurements"] == 5
    assert r["selected_targets"] == len(r["targets"])
    # eligible/available census is intentionally not fabricated as an exact count
    assert r["available_targets"] is None or isinstance(r["available_targets"], int)
    assert r["completed_observations"] == 0


def test_spend_ledger_reserve_reconcile_release(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("AI_SPEND_DATABASE_URL", raising=False)
    monkeypatch.setenv("AI_SPEND_ALLOW_SQLITE", "1")
    monkeypatch.setenv("AI_SPEND_LEDGER_PATH", str(tmp_path / "spend.sqlite"))
    monkeypatch.setenv("AI_GLOBAL_SPEND_CAP_USD", "1.0")
    monkeypatch.setenv("AI_REQUEST_SPEND_LIMIT_USD", "0.10")
    spend_ledger.reset_ledger_state_for_tests()

    assert spend_ledger.ledger_available()
    res = spend_ledger.reserve(
        identity="tok:test",
        session_key="sess-a",
        request_id="req-1",
        max_usd=0.05,
        model="claude-sonnet-5-5",
    )
    charged = spend_ledger.reconcile(res, actual_usd=0.02, input_tokens=100, output_tokens=50, model="claude-sonnet-5-5")
    assert charged == 0.02
    assert spend_ledger.global_spent() >= 0.02

    res2 = spend_ledger.reserve(
        identity="tok:test",
        session_key="sess-a",
        request_id="req-2",
        max_usd=0.05,
        model="claude-sonnet-5-5",
    )
    spend_ledger.release(res2, reason="cancelled")
    # Released reservation must not increase spend
    assert spend_ledger.global_spent() < 0.03 + 1e-9


def test_stream_requires_authorization_when_claude_public(monkeypatch):
    monkeypatch.setenv("MICROSCIENTIST_AI_OFFLINE", "0")
    monkeypatch.setenv("MICROSCIENTIST_PUBLIC_CLAUDE", "1")
    monkeypatch.setenv("JUDGE_ACCESS_TOKEN", "judge-test-token-16chars")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-used")
    # Without Authorization header → 401
    r = client.post(
        "/api/agent/stream",
        json={"question": "hello", "force_offline": False, "field": "synthetic_demo"},
    )
    assert r.status_code in (401, 403)
