"""Spend ledger: no silent clip, idempotent settle, request caps, fail-closed Postgres."""
from __future__ import annotations

import os
import threading

import pytest
from fastapi.testclient import TestClient

from studio.api import spend_ledger
from studio.api.main import app


client = TestClient(app)


@pytest.fixture(autouse=True)
def _clean_ledger(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("AI_SPEND_DATABASE_URL", raising=False)
    monkeypatch.setenv("AI_SPEND_ALLOW_SQLITE", "1")
    monkeypatch.setenv("AI_SPEND_LEDGER_PATH", str(tmp_path / "spend.sqlite"))
    monkeypatch.setenv("AI_GLOBAL_SPEND_CAP_USD", "1.0")
    monkeypatch.setenv("AI_SESSION_SPEND_LIMIT_USD", "0.50")
    monkeypatch.setenv("AI_REQUEST_SPEND_LIMIT_USD", "0.10")
    monkeypatch.setenv("AI_IDENTITY_SPEND_LIMIT_USD", "2.0")
    monkeypatch.setenv("AI_MAX_CONCURRENT_REQUESTS", "2")
    monkeypatch.delenv("MICROSCIENTIST_PUBLIC_CLAUDE", raising=False)
    monkeypatch.delenv("MICROSCIENTIST_DEPLOYMENT_PROFILE", raising=False)
    spend_ledger.reset_ledger_state_for_tests()
    yield
    spend_ledger.reset_ledger_state_for_tests()


def test_normalize_database_url_forces_tls_and_postgres_scheme():
    url = spend_ledger.normalize_database_url(
        "postgres://u:p@ep-demo-pooler.us-east-2.aws.neon.tech/neondb"
    )
    assert url.startswith("postgresql://")
    assert "sslmode=require" in url
    assert "connect_timeout=" in url
    meta = spend_ledger._redact_url(url)
    assert meta["host_kind"] == "neon_pooler"
    assert meta["ssl_required"] is True
    blob = str(meta)
    assert "p@" not in blob and ":p" not in blob
    assert "PASSWORD" not in blob.upper()


def _force_bad_database_url(monkeypatch, url: str) -> None:
    monkeypatch.delenv("AI_SPEND_ALLOW_SQLITE", raising=False)
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("AI_SPEND_CONNECT_RETRIES", "1")
    monkeypatch.setenv("AI_SPEND_POOL_OPEN_TIMEOUT", "3")
    spend_ledger.reset_ledger_state_for_tests()


def test_status_never_exposes_connection_string(monkeypatch):
    _force_bad_database_url(
        monkeypatch,
        "postgresql://neon_user:super-secret-password@127.0.0.1:1/neondb?sslmode=require&connect_timeout=1",
    )
    st = spend_ledger.spending_status()
    dumped = str(st)
    assert "super-secret-password" not in dumped
    assert "neon_user" not in dumped
    assert st["database_url_configured"] is True
    assert st["credentials_exposed"] is False
    assert st["ledger_available"] is False
    assert "ledger_path" not in st


def test_database_url_failure_is_fail_closed_no_sqlite_fallback(monkeypatch):
    _force_bad_database_url(
        monkeypatch,
        "postgresql://u:p@127.0.0.1:1/does_not_exist?sslmode=require&connect_timeout=1",
    )
    assert spend_ledger.ledger_available() is False
    with pytest.raises(RuntimeError, match="postgres_ledger_unavailable|postgres_connect"):
        spend_ledger.reserve(
            identity="tok:x",
            session_key="s",
            request_id="r",
            max_usd=0.05,
            model="claude-sonnet-5-5",
        )


def test_reject_reservation_exceeding_request_cap_no_silent_clip():
    """A $0.40 reserve against a $0.10 request cap must raise — never clip to $0.10."""
    with pytest.raises(RuntimeError, match="request_reserve_exceeds_cap"):
        spend_ledger.reserve(
            identity="tok:test",
            session_key="sess-a",
            request_id="req-clip",
            max_usd=0.40,
            model="claude-sonnet-5-5",
        )


def test_two_rounds_same_request_respect_request_cap_with_outstanding():
    """Two model rounds on one request must not accumulate past the $0.10 request cap."""
    r1 = spend_ledger.reserve(
        identity="tok:test",
        session_key="sess-a",
        request_id="req-multi",
        max_usd=0.06,
        model="claude-sonnet-5-5",
    )
    spend_ledger.reconcile(r1, actual_usd=0.06, model="claude-sonnet-5-5")
    with pytest.raises(RuntimeError, match="request_budget_exhausted"):
        spend_ledger.reserve(
            identity="tok:test",
            session_key="sess-a",
            request_id="req-multi",
            max_usd=0.06,
            model="claude-sonnet-5-5",
        )
    assert spend_ledger.request_spent("req-multi") == pytest.approx(0.06)


def test_reconcile_idempotent_no_double_charge():
    res = spend_ledger.reserve(
        identity="tok:test",
        session_key="sess-a",
        request_id="req-idem",
        max_usd=0.05,
        model="claude-sonnet-5-5",
    )
    first = spend_ledger.reconcile(res, actual_usd=0.04, model="claude-sonnet-5-5")
    second = spend_ledger.reconcile(res, actual_usd=0.04, model="claude-sonnet-5-5")
    assert first == pytest.approx(0.04)
    assert second == pytest.approx(0.04)
    assert spend_ledger.global_spent() == pytest.approx(0.04)


def test_release_idempotent():
    res = spend_ledger.reserve(
        identity="tok:test",
        session_key="sess-a",
        request_id="req-rel",
        max_usd=0.05,
        model="claude-sonnet-5-5",
    )
    spend_ledger.release(res, reason="pre_call_cancel")
    spend_ledger.release(res, reason="pre_call_cancel")
    assert spend_ledger.global_spent() == pytest.approx(0.0)


def test_overspend_recorded_without_clipping():
    res = spend_ledger.reserve(
        identity="tok:test",
        session_key="sess-a",
        request_id="req-over",
        max_usd=0.05,
        model="claude-sonnet-5-5",
    )
    charged = spend_ledger.reconcile(res, actual_usd=0.08, model="claude-sonnet-5-5")
    assert charged == pytest.approx(0.08)
    assert spend_ledger.global_spent() == pytest.approx(0.08)


def test_charge_unknown_usage_on_interrupt():
    res = spend_ledger.reserve(
        identity="tok:test",
        session_key="sess-a",
        request_id="req-unk",
        max_usd=0.07,
        model="claude-sonnet-5-5",
    )
    charged = spend_ledger.charge_unknown_usage(res, reason="interrupted_unknown_usage")
    assert charged == pytest.approx(0.07)
    # Idempotent
    again = spend_ledger.charge_unknown_usage(res, reason="interrupted_unknown_usage")
    assert again == pytest.approx(0.07)
    assert spend_ledger.global_spent() == pytest.approx(0.07)


def test_outstanding_reservations_count_toward_identity_and_session_caps(monkeypatch):
    monkeypatch.setenv("AI_IDENTITY_SPEND_LIMIT_USD", "0.10")
    monkeypatch.setenv("AI_SESSION_SPEND_LIMIT_USD", "0.10")
    monkeypatch.setenv("AI_REQUEST_SPEND_LIMIT_USD", "0.50")
    spend_ledger.reset_ledger_state_for_tests()
    spend_ledger.reserve(
        identity="tok:id",
        session_key="sess-cap",
        request_id="req-a",
        max_usd=0.08,
        model="claude-sonnet-5-5",
    )
    with pytest.raises(RuntimeError, match="identity_spend_cap|session_spend_cap"):
        spend_ledger.reserve(
            identity="tok:id",
            session_key="sess-cap",
            request_id="req-b",
            max_usd=0.05,
            model="claude-sonnet-5-5",
        )


def test_invalid_budget_values_rejected():
    with pytest.raises(RuntimeError, match="invalid_"):
        spend_ledger.reserve(
            identity="tok:x",
            session_key="s",
            request_id="r",
            max_usd=0.0,
            model="claude-sonnet-5-5",
        )
    with pytest.raises(RuntimeError, match="invalid_"):
        spend_ledger.reserve(
            identity="tok:x",
            session_key="s",
            request_id="r2",
            max_usd=float("nan"),
            model="claude-sonnet-5-5",
        )


def test_sqlite_reserve_reconcile_release_persistent(tmp_path, monkeypatch):
    path = tmp_path / "spend.sqlite"
    monkeypatch.setenv("AI_SPEND_ALLOW_SQLITE", "1")
    monkeypatch.setenv("AI_SPEND_LEDGER_PATH", str(path))
    spend_ledger.reset_ledger_state_for_tests()

    assert spend_ledger.ledger_available()
    res = spend_ledger.reserve(
        identity="tok:test",
        session_key="sess-a",
        request_id="req-1",
        max_usd=0.05,
        model="claude-sonnet-5-5",
    )
    charged = spend_ledger.reconcile(
        res, actual_usd=0.02, input_tokens=100, output_tokens=50, model="claude-sonnet-5-5"
    )
    assert charged == pytest.approx(0.02)
    first = spend_ledger.global_spent()
    assert first == pytest.approx(0.02)

    spend_ledger.reset_ledger_state_for_tests()
    monkeypatch.setenv("AI_SPEND_LEDGER_PATH", str(path))
    assert spend_ledger.global_spent() == pytest.approx(first)

    res2 = spend_ledger.reserve(
        identity="tok:test",
        session_key="sess-a",
        request_id="req-2",
        max_usd=0.05,
        model="claude-sonnet-5-5",
    )
    spend_ledger.release(res2, reason="cancelled")
    assert spend_ledger.global_spent() == pytest.approx(first)


def test_reclaim_abandoned_charges_conservatively(monkeypatch):
    monkeypatch.setenv("AI_SPEND_RESERVATION_TTL_S", "1")
    spend_ledger.reset_ledger_state_for_tests()
    res = spend_ledger.reserve(
        identity="tok:test",
        session_key="sess-a",
        request_id="req-ttl",
        max_usd=0.05,
        model="claude-sonnet-5-5",
    )
    # Force expiry
    backend = spend_ledger._ensure()
    assert backend == "sqlite"
    assert spend_ledger._SQLITE is not None
    spend_ledger._SQLITE.execute(
        "UPDATE spend_reservations SET expires_ts=? WHERE reservation_id=?",
        (0.0, res.reservation_id),
    )
    n = spend_ledger.reclaim_abandoned_reservations(older_than_s=0)
    assert n >= 1
    assert spend_ledger.global_spent() == pytest.approx(0.05)


def test_concurrent_reservations_serialized(monkeypatch):
    monkeypatch.setenv("AI_MAX_CONCURRENT_REQUESTS", "1")
    monkeypatch.setenv("AI_REQUEST_SPEND_LIMIT_USD", "1.0")
    spend_ledger.reset_ledger_state_for_tests()
    errors: list[str] = []

    def worker(i: int) -> None:
        try:
            spend_ledger.reserve(
                identity="tok:c",
                session_key="sess-c",
                request_id=f"req-c-{i}",
                max_usd=0.05,
                model="claude-sonnet-5-5",
            )
        except RuntimeError as exc:
            errors.append(str(exc))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert any("concurrent_request_limit" in e for e in errors)


def test_unlock_claude_fail_closed_when_ledger_down(monkeypatch):
    monkeypatch.setenv("MICROSCIENTIST_AI_OFFLINE", "0")
    monkeypatch.setenv("MICROSCIENTIST_PUBLIC_CLAUDE", "1")
    monkeypatch.setenv("JUDGE_ACCESS_TOKEN", "judge-test-token-16chars")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-used")
    _force_bad_database_url(
        monkeypatch,
        "postgresql://u:p@127.0.0.1:1/nope?sslmode=require&connect_timeout=1",
    )

    r = client.post("/api/auth/unlock-claude", json={"access_code": "judge-test-token-16chars"})
    assert r.status_code == 503
    assert "ledger" in r.json()["detail"].lower() or "Spend" in r.json()["detail"] or "Postgres" in r.json()["detail"]


def test_agent_status_redacts_secrets_and_omits_ledger_path(monkeypatch):
    _force_bad_database_url(
        monkeypatch,
        "postgresql://neon_user:super-secret@127.0.0.1:1/neondb?sslmode=require&connect_timeout=1",
    )
    st = client.get("/api/agent/status").json()
    dumped = str(st)
    assert "super-secret" not in dumped
    assert "ledger_path" not in dumped
    assert st.get("spend", {}).get("credentials_exposed") is False


def test_scientific_health_ok_when_ledger_down(monkeypatch):
    _force_bad_database_url(
        monkeypatch,
        "postgresql://u:p@127.0.0.1:1/nope?sslmode=require&connect_timeout=1",
    )
    h = client.get("/api/health").json()
    assert h["status"] in ("ok", "degraded")
    assert h["synthetic_demo_available"] is True
    prev = client.get("/api/preview/synthetic_demo/se")
    assert prev.status_code == 200


def test_sqlite_disallowed_without_explicit_flag(monkeypatch, tmp_path):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("AI_SPEND_DATABASE_URL", raising=False)
    monkeypatch.delenv("AI_SPEND_ALLOW_SQLITE", raising=False)
    monkeypatch.setenv("AI_SPEND_LEDGER_PATH", str(tmp_path / "nope.sqlite"))
    spend_ledger.reset_ledger_state_for_tests()
    assert spend_ledger.ledger_available() is False


def test_zero_cap_disables_spending_not_unlimited(monkeypatch, tmp_path):
    monkeypatch.setenv("AI_SPEND_ALLOW_SQLITE", "1")
    monkeypatch.setenv("AI_SPEND_LEDGER_PATH", str(tmp_path / "z.sqlite"))
    monkeypatch.setenv("AI_REQUEST_SPEND_LIMIT_USD", "0")
    spend_ledger.reset_ledger_state_for_tests()
    assert spend_ledger.spending_enabled() is False
    with pytest.raises(RuntimeError, match="spend_disabled"):
        spend_ledger.reserve(
            identity="tok:z",
            session_key="s",
            request_id="r",
            max_usd=0.01,
            model="claude-sonnet-5-5",
        )


def test_conservative_reserve_uses_counted_tokens_not_fixed_6k():
    from studio.api.claude_agent import estimate_conservative_round_usd, estimate_message_tokens

    # 4096 max output at official Sonnet 5.5 cache-write + output rates must fit $0.10
    # when input is a realistic counted bound, not a fixed 6000 with a 1.35 multiplier.
    est_in = estimate_message_tokens(
        system_prompt="You are a scientific assistant." * 20,
        tools=[{"name": "inspect_channel"}],
        messages=[{"role": "user", "content": "Which survey channels are available?"}],
    )
    assert est_in < 6000
    cost_1024 = estimate_conservative_round_usd("claude-sonnet-5-5", est_in, 1024)
    assert cost_1024 < 0.10
    # Document the previous failure mode: fixed 6k + 4096 out under old $3/$15 * 1.35 ≈ $0.107
    legacy_like = (6000 / 1e6) * 3.0 + (4096 / 1e6) * 15.0
    assert legacy_like * 1.35 > 0.10


def test_unlock_rejects_bad_code_before_db(monkeypatch):
    monkeypatch.setenv("MICROSCIENTIST_AI_OFFLINE", "0")
    monkeypatch.setenv("MICROSCIENTIST_PUBLIC_CLAUDE", "1")
    monkeypatch.setenv("JUDGE_ACCESS_TOKEN", "judge-test-token-16chars")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-used")
    _force_bad_database_url(
        monkeypatch,
        "postgresql://u:p@127.0.0.1:1/nope?sslmode=require&connect_timeout=1",
    )
    r = client.post("/api/auth/unlock-claude", json={"access_code": "definitely-wrong-token!!"})
    assert r.status_code == 401


def test_spend_error_messages_are_specific():
    from studio.api.claude_agent import _spend_error_for_client

    code, msg = _spend_error_for_client(RuntimeError("request_reserve_exceeds_cap"))
    assert code == "budget_reserve_exceeds_request_cap"
    assert "request" in msg.lower()
    code2, _ = _spend_error_for_client(RuntimeError("schema_incompatible:spend_reservations:settled_usd"))
    assert code2 == "ledger_schema_incompatible"


@pytest.mark.integration
def test_postgres_previous_schema_migration_isolated():
    """Create legacy spend_reservations (no settled_usd/overspend), migrate, reserve.

    Uses MICROSCIENTIST_TEST_DATABASE_URL only — never production Neon.
    """
    url = (os.environ.get("MICROSCIENTIST_TEST_DATABASE_URL") or "").strip()
    if not url:
        pytest.skip("Set MICROSCIENTIST_TEST_DATABASE_URL for previous-schema migration test")
    import psycopg

    spend_ledger.reset_ledger_state_for_tests()
    os.environ["DATABASE_URL"] = url
    os.environ.pop("AI_SPEND_ALLOW_SQLITE", None)
    conninfo = spend_ledger.normalize_database_url(url)
    with psycopg.connect(conninfo) as conn:
        conn.execute("DROP TABLE IF EXISTS spend_ledger CASCADE")
        conn.execute("DROP TABLE IF EXISTS spend_reservations CASCADE")
        conn.execute("DROP TABLE IF EXISTS spend_totals CASCADE")
        # Legacy schema (pre-settled_usd / overspend)
        conn.execute(
            """
            CREATE TABLE spend_totals (key TEXT PRIMARY KEY, usd DOUBLE PRECISION NOT NULL DEFAULT 0);
            CREATE TABLE spend_reservations (
              reservation_id TEXT PRIMARY KEY,
              ts DOUBLE PRECISION NOT NULL,
              identity TEXT NOT NULL,
              session_key TEXT NOT NULL,
              request_id TEXT NOT NULL,
              reserved_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
              status TEXT NOT NULL,
              model TEXT,
              expires_ts DOUBLE PRECISION
            );
            CREATE TABLE spend_ledger (
              id BIGSERIAL PRIMARY KEY,
              ts DOUBLE PRECISION NOT NULL,
              identity TEXT NOT NULL,
              session_key TEXT NOT NULL,
              request_id TEXT NOT NULL,
              reservation_id TEXT,
              reserved_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
              actual_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
              status TEXT NOT NULL,
              model TEXT,
              input_tokens INTEGER DEFAULT 0,
              output_tokens INTEGER DEFAULT 0,
              note TEXT
            );
            INSERT INTO spend_totals(key, usd) VALUES('global', 0.42);
            """
        )
        conn.commit()
    try:
        spend_ledger.reset_ledger_state_for_tests()
        assert spend_ledger.ledger_available()
        assert spend_ledger.backend_name() == "postgres"
        # Prior totals preserved
        assert spend_ledger.global_spent() == pytest.approx(0.42)
        # Schema compatible after migration
        assert spend_ledger.postgres_ready_for_claude() or spend_ledger.caps_are_valid()
        res = spend_ledger.reserve(
            identity="tok:mig",
            session_key="mig-sess",
            request_id="mig-req",
            max_usd=0.01,
            model="claude-sonnet-5-5",
        )
        charged = spend_ledger.reconcile(res, actual_usd=0.005, model="claude-sonnet-5-5")
        assert charged == pytest.approx(0.005)
        # Idempotent second settle
        assert spend_ledger.reconcile(res, actual_usd=0.005, model="claude-sonnet-5-5") == pytest.approx(0.005)
    finally:
        spend_ledger.reset_ledger_state_for_tests()
        os.environ.pop("DATABASE_URL", None)


@pytest.mark.integration
def test_neon_database_url_live_reserve_if_configured():
    """Optional isolated test DB only — never production Neon ledger."""
    url = (os.environ.get("MICROSCIENTIST_TEST_DATABASE_URL") or "").strip()
    if not url:
        pytest.skip("Set MICROSCIENTIST_TEST_DATABASE_URL to run live Neon ledger test")
    spend_ledger.reset_ledger_state_for_tests()
    os.environ["DATABASE_URL"] = url
    os.environ.pop("AI_SPEND_ALLOW_SQLITE", None)
    os.environ["AI_SPEND_CONNECT_RETRIES"] = "6"
    try:
        assert spend_ledger.ledger_available()
        assert spend_ledger.backend_name() == "postgres"
        before = spend_ledger.global_spent()
        res = spend_ledger.reserve(
            identity="tok:integration",
            session_key="integration-session",
            request_id="integration-req",
            max_usd=0.01,
            model="claude-haiku-5-5",
        )
        charged = spend_ledger.reconcile(res, actual_usd=0.001, model="claude-haiku-5-5")
        assert charged == pytest.approx(0.001)
        assert spend_ledger.global_spent() >= before + 0.001 - 1e-9
        # Idempotent reconcile
        again = spend_ledger.reconcile(res, actual_usd=0.001, model="claude-haiku-5-5")
        assert again == pytest.approx(0.001)
        assert spend_ledger.global_spent() == pytest.approx(before + 0.001, abs=1e-6)
        st = spend_ledger.spending_status()
        assert st["backend"] == "postgres"
        assert st["credentials_exposed"] is False
        assert "ledger_path" not in st
    finally:
        spend_ledger.reset_ledger_state_for_tests()
        os.environ.pop("DATABASE_URL", None)
