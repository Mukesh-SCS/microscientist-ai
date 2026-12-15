"""Server-owned session reveal authorization."""
from __future__ import annotations

import pytest

from studio.api.studio_sessions import bind_context, create_studio_session, grant_reference_reveal


def test_client_cannot_self_authorize_reveal():
    sess = create_studio_session(owner="test")
    bound = bind_context(
        sess,
        field="brass_eval",
        policy="M2_reliability_fusion",
        region_id="brass_eval:M2:r1",
        run_id="v3_completion",
        client_replay_state="revealed",
        client_lock_verified=True,
        planning_mode=False,
    )
    assert bound["replay_state"] != "revealed"
    assert bound["reference_reveal_allowed"] is False


def test_server_grant_allows_revealed_state():
    sess = create_studio_session(owner="test")
    sess.field_id = "brass_eval"
    sess.policy_id = "M2_reliability_fusion"
    sess.region_id = "x"
    grant_reference_reveal(sess)
    bound = bind_context(
        sess,
        field="brass_eval",
        policy="M2_reliability_fusion",
        region_id="x",
        run_id=None,
        client_replay_state="revealed",
        client_lock_verified=True,
        planning_mode=False,
    )
    assert bound["replay_state"] == "revealed"
    assert bound["reference_reveal_allowed"] is True


def test_specimen_change_clears_reveal():
    sess = create_studio_session(owner="test")
    grant_reference_reveal(sess)
    sess.field_id = "brass_eval"
    bind_context(
        sess,
        field="polymer_fine",
        policy="M2_reliability_fusion",
        region_id=None,
        run_id=None,
        client_replay_state="locked",
        client_lock_verified=True,
        planning_mode=True,
    )
    assert sess.reference_reveal_allowed is False
    assert sess.replay_state in ("survey", "locked")


def test_inspect_roi_withheld_without_reveal():
    from studio.api.claude_agent import ToolContext, execute_tool

    ctx = ToolContext(
        run_id=None,
        field="brass_eval",
        policy="M2_reliability_fusion",
        region_id="brass_eval:M2:r1",
        replay_state="survey",
        target_lock_verified=False,
        planning_mode=False,
    )
    out = execute_tool("inspect_roi", {}, ctx)
    assert out.get("status") == "WITHHELD"


def test_window_metrics_strips_afm_without_session():
    from fastapi.testclient import TestClient
    from studio.api.main import app

    c = TestClient(app)
    r = c.get("/api/results/window-metrics", params={"field": "brass_eval", "run_id": "v3_completion"})
    assert r.status_code == 200
    body = r.json()
    assert body.get("scoring_withheld") is True
    rows = body.get("rows") or []
    if rows:
        assert "n_native_afm_samples" not in rows[0]
