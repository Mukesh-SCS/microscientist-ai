"""Studio session boundaries. No external credentials, DB or provider traffic."""
import secrets
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from studio.api import claude_agent, spend_ledger, studio_sessions
from studio.api.main import app

QUESTION = "Which survey channels are available on this specimen?"
ASK = dict(question=QUESTION, field="synthetic_demo", policy="M2_reliability_fusion",
           run_id="v3_completion", force_offline=True)


@pytest.fixture()
def studio(monkeypatch):
    token = secrets.token_hex(20)
    monkeypatch.setenv("JUDGE_ACCESS_TOKEN", token)
    monkeypatch.setenv("MICROSCIENTIST_AI_OFFLINE", "0")
    monkeypatch.setenv("MICROSCIENTIST_PUBLIC_CLAUDE", "1")
    monkeypatch.setenv("AI_MAX_CONCURRENT_REQUESTS", "2")
    monkeypatch.setattr(claude_agent, "claude_configured", lambda: True)
    monkeypatch.setattr(claude_agent, "_client", lambda: pytest.fail("Unexpected provider call"))
    monkeypatch.setattr(spend_ledger, "postgres_ready_for_claude", lambda: True)
    monkeypatch.setattr(spend_ledger, "ledger_available", lambda: True)
    monkeypatch.setattr(spend_ledger, "identity_spent", lambda _: 0)
    monkeypatch.setattr(spend_ledger, "session_spent", lambda _: 0)
    monkeypatch.setattr(spend_ledger, "spending_status", lambda: dict(
        postgres_ready_for_claude=spend_ledger.postgres_ready_for_claude(), ledger_available=True,
        global_spend_usd=0, global_cap_usd=5, session_cap_usd=.5, identity_cap_usd=2))
    return TestClient(app), token, {"Authorization": f"Bearer {token}"}


def create(c, headers=None):
    res = c.post("/api/agent/session", headers=headers, json={"owner": "studio-ui"})
    assert res.status_code == 200
    return res.json()["session_id"]


def test_disabled_claude_anonymous_refresh_and_specimen_switch(studio, monkeypatch):
    c, _, _ = studio
    monkeypatch.setenv("MICROSCIENTIST_PUBLIC_CLAUDE", "0")
    status = c.get("/api/agent/status").json()
    assert not status["claude_ready"] and not status["judge_authenticated"]
    sid = create(c)
    assert studio_sessions.get_studio_session(sid).owner.startswith("ip:")
    assert sid != create(c)
    for field, channels in [("synthetic_demo", ["se", "gmag", "qsum"]), ("synth_missing_bsd", ["se"])]:
        res = c.post("/api/agent/ask", json=dict(ASK, session_id=sid, field=field)).json()
        assert res["session"]["field_id"] == field
        assert res["experiment_id"] == "synthetic_demo"
        assert res["calculated_evidence"][0]["survey_channels"] == channels
        assert not res["claude_enabled"]
        assert res["engine"] == "deterministic_prospective_guard"


def test_unlock_stream_and_logout(studio, monkeypatch):
    c, token, auth = studio
    anon = create(c)
    assert spend_ledger.max_concurrent() == 1
    assert c.post("/api/auth/unlock-claude", json={"access_code": token}).json()["unlocked"]
    assert c.post("/api/agent/ask", headers=auth, json=dict(ASK, session_id=anon)).status_code == 403
    sid = create(c, auth)
    assert sid != anon
    last_seen = studio_sessions.get_studio_session(sid).last_seen
    check = dict(auth, **{"X-Studio-Session": sid})
    status = c.get("/api/agent/status", headers=check)
    assert status.json()["judge_authenticated"] and status.json()["claude_ready"]
    assert "no-store" in status.headers["cache-control"]
    assert studio_sessions.get_studio_session(sid, touch=False).last_seen == last_seen
    calls = []

    def stream(question, **kwargs):
        calls.append(kwargs)
        yield {"event": "final", "data": {"engine": "mock", "answer": "survey"}}

    monkeypatch.setattr("studio.api.main.claude_stream", stream)
    body = dict(ASK, session_id=sid, force_offline=False)
    r = c.post("/api/agent/stream", headers=auth, json=body)
    assert "event: final" in r.text and len(calls) == 1
    assert calls[0]["session_id"].startswith(sid + ":")
    assert calls[0]["field"] == ASK["field"] and calls[0]["policy"] == ASK["policy"]
    assert token not in r.text + status.text
    assert c.post("/api/auth/lock-claude", headers=check).status_code == 200
    assert c.post("/api/agent/stream", headers=auth, json=body).status_code == 410
    assert len(calls) == 1
    assert c.post("/api/agent/ask", json=dict(ASK, session_id=create(c))).status_code == 200


def test_expired_session_and_revoked_credentials(studio, monkeypatch):
    c, token, auth = studio
    sid = create(c, auth)
    monkeypatch.setenv("JUDGE_ACCESS_TOKEN", secrets.token_hex(20))
    assert not c.get("/api/agent/status", headers=auth).json()["judge_authenticated"]
    assert c.post("/api/agent/ask", json=dict(ASK, session_id=sid), headers=auth).status_code == 403
    bad = c.post("/api/auth/unlock-claude", json={"access_code": token[:10]})
    assert bad.status_code == 401 and token[:10] not in bad.text
    sid = create(c)
    studio_sessions.get_studio_session(sid).last_seen = 0
    assert c.get("/api/agent/status", headers={"X-Studio-Session": sid}).status_code == 410
    assert c.post("/api/agent/ask", json=dict(ASK, session_id=sid)).status_code == 410
    assert c.post("/api/agent/ask", json=dict(ASK, session_id=create(c))).status_code == 200


def test_cross_owner_and_cross_session_cancellation(studio):
    c, _, auth = studio
    sid, other = create(c, auth), create(c, auth)
    body = dict(session_id=sid, field=ASK["field"], policy=ASK["policy"], region_id="r1")
    for path in ("verify-lock", "reveal"):
        assert c.post("/api/agent/" + path, json=body).status_code == 403
    assert c.post("/api/auth/lock-claude", headers={"X-Studio-Session": sid}).status_code == 403
    owner = studio_sessions.get_studio_session(sid).owner
    rid = claude_agent.register_request(str(uuid4()), identity=owner, session_id=sid)
    try:
        cancel = dict(session_id=sid, request_id=rid)
        assert c.post("/api/agent/cancel", json=cancel).status_code == 403
        assert not c.post("/api/agent/cancel", json=dict(cancel, session_id=other), headers=auth).json()["cancelled"]
        assert not claude_agent.is_cancelled(rid)
        assert c.post("/api/agent/cancel", json=cancel, headers=auth).json()["cancelled"]
        assert claude_agent.is_cancelled(rid)
    finally:
        claude_agent.clear_request(rid)


def test_database_and_identity_budget_fail_closed(studio, monkeypatch):
    c, token, auth = studio
    monkeypatch.setattr(spend_ledger, "identity_spent", lambda _: 2)
    assert c.get("/api/agent/status", headers=auth).json()["budget_exhausted"]
    monkeypatch.setattr(spend_ledger, "postgres_ready_for_claude", lambda: False)
    assert not c.get("/api/agent/status", headers=auth).json()["claude_ready"]
    assert not c.get("/api/health").json()["ai"]["claude_ready"]
    assert c.post("/api/auth/unlock-claude", json={"access_code": token}).status_code == 503
    assert c.post("/api/agent/stream", headers=auth, json=dict(ASK, force_offline=False)).status_code == 503


def test_anonymous_owner_cannot_be_chosen_by_client(studio):
    c, _, _ = studio
    sid = create(c)
    other = TestClient(app, client=("192.0.2.42", 12345))
    assert other.post("/api/agent/ask", json=dict(ASK, session_id=sid)).status_code == 403
    wildcard = studio_sessions.create_studio_session(owner="anonymous")
    with pytest.raises(PermissionError):
        studio_sessions.get_studio_session(wildcard.session_id, owner="unrelated")
    assert other.post("/api/agent/ask", json=dict(ASK, session_id=sid),
                      headers={"x-forwarded-for": "testclient"}).status_code == 403


def test_secure_unlock_origin(studio):
    _, token, _ = studio
    c = TestClient(app, base_url="https://studio.example")
    r = c.post("/api/auth/unlock-claude", json={"access_code": token},
               headers={"origin": "https://unrelated.example"})
    assert r.status_code == 403 and token not in r.text


@pytest.mark.parametrize("field,bsd", [("synthetic_demo", True), ("synth_noise", True),
                                       ("synth_missing_bsd", False)])
def test_synthetic_tool_metadata_and_context(field, bsd):
    from studio.api.experiments import get_run

    ctx = claude_agent.ToolContext("v3_completion", field, ASK["policy"], None,
                                   planning_mode=True, run=get_run("v3_completion"))
    inventory = claude_agent._tool_list_datasets(ctx)
    assert inventory["active_run_id"] == "synthetic_demo"
    assert inventory["active_field"] == field and inventory["active_policy"] == ctx.policy
    assert "Synthetic World Demonstration" in claude_agent._workspace_context_message(ctx)
    for channel in ("gmag", "qsum"):
        result = claude_agent._tool_inspect_channel(ctx, field, channel)
        assert result["available"] is bsd
        assert result["registration"] == "SYNTHETIC_KNOWN"
    assert not claude_agent._tool_inspect_channel(ctx, field, "eds")["available"]
    assert claude_agent._tool_inspect_channel(ctx, field, "afm")["status"] == "WITHHELD"
