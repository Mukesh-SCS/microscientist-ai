"""Durable AI spend ledger with atomic reservation / reconciliation.

PostgreSQL (DATABASE_URL / AI_SPEND_DATABASE_URL) is required for public-connected Claude.
SQLite is allowed only when AI_SPEND_ALLOW_SQLITE=1 (explicit local/dev/tests).

Fail-closed: ledger unavailable → paid Claude refused; scientific Studio continues.
Never log or return connection credentials.
Costs are conservative estimates — not exact Anthropic invoices.
"""
from __future__ import annotations

import math
import os
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from microscientist_core.config import PROJECT_ROOT

_LOCK = threading.RLock()
_INIT_ERROR: Optional[str] = None
_BACKEND: Optional[str] = None
_SQLITE: Optional[sqlite3.Connection] = None
_PG_POOL = None
_ACTIVE: Dict[str, "Reservation"] = {}


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        v = float(raw)
    except ValueError:
        return float("nan")
    return v


def _env_int(name: str, default: int) -> int:
    try:
        return max(0, int(os.environ.get(name, str(default))))
    except ValueError:
        return default


def global_cap_usd() -> float:
    return _env_float("AI_GLOBAL_SPEND_CAP_USD", 5.0)


def session_cap_usd() -> float:
    return _env_float("AI_SESSION_SPEND_LIMIT_USD", 0.50)


def request_cap_usd() -> float:
    return _env_float("AI_REQUEST_SPEND_LIMIT_USD", 0.10)


def identity_cap_usd() -> float:
    return _env_float("AI_IDENTITY_SPEND_LIMIT_USD", 2.0)


def caps_are_valid() -> bool:
    """Finite and non-negative caps. Zero is valid (disables spending)."""
    for v in (global_cap_usd(), session_cap_usd(), request_cap_usd(), identity_cap_usd()):
        if not math.isfinite(v) or v < 0:
            return False
    return True


def spending_enabled() -> bool:
    """Zero on any primary cap disables spending (never treated as unlimited)."""
    if not caps_are_valid():
        return False
    return (
        global_cap_usd() > 0
        and session_cap_usd() > 0
        and request_cap_usd() > 0
        and identity_cap_usd() > 0
    )


def max_concurrent() -> int:
    # One active investigation on the single-worker public service.
    if require_postgres_for_public_claude():
        return 1
    return max(1, _env_int("AI_MAX_CONCURRENT_REQUESTS", 1))


def pool_max_size() -> int:
    return max(1, min(4, _env_int("AI_SPEND_POOL_MAX", 3)))


def pool_min_size() -> int:
    return max(0, min(pool_max_size(), _env_int("AI_SPEND_POOL_MIN", 1)))


def connect_retries() -> int:
    return max(1, min(12, _env_int("AI_SPEND_CONNECT_RETRIES", 6)))


def allow_sqlite() -> bool:
    return os.environ.get("AI_SPEND_ALLOW_SQLITE", "").strip().lower() in ("1", "true", "yes", "on")


def ledger_db_url() -> Optional[str]:
    return (os.environ.get("AI_SPEND_DATABASE_URL") or os.environ.get("DATABASE_URL") or "").strip() or None


def require_postgres_for_public_claude() -> bool:
    """Public-connected Claude must use Postgres — never ephemeral SQLite."""
    profile = os.environ.get("MICROSCIENTIST_DEPLOYMENT_PROFILE", "").strip().lower()
    if profile in ("public_connected", "public", "render"):
        return True
    if os.environ.get("MICROSCIENTIST_PUBLIC_CLAUDE", "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    return False


def ledger_sqlite_path() -> Path:
    raw = os.environ.get("AI_SPEND_LEDGER_PATH", "").strip()
    if raw:
        p = Path(raw)
        return p.with_suffix(".sqlite") if p.suffix.lower() == ".json" else p
    local = PROJECT_ROOT / ".spend_ledger.sqlite"
    try:
        local.parent.mkdir(parents=True, exist_ok=True)
        if local.exists() or os.access(local.parent, os.W_OK):
            return local
    except Exception:
        pass
    return Path("/tmp/microscientist_ai_spend.sqlite")


@dataclass
class Reservation:
    reservation_id: str
    identity: str
    session_key: str
    request_id: str
    reserved_usd: float
    created: float


PG_SCHEMA = """
CREATE TABLE IF NOT EXISTS spend_totals (
  key TEXT PRIMARY KEY,
  usd DOUBLE PRECISION NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS spend_reservations (
  reservation_id TEXT PRIMARY KEY,
  ts DOUBLE PRECISION NOT NULL,
  identity TEXT NOT NULL,
  session_key TEXT NOT NULL,
  request_id TEXT NOT NULL,
  reserved_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
  settled_usd DOUBLE PRECISION,
  status TEXT NOT NULL,
  model TEXT,
  expires_ts DOUBLE PRECISION,
  overspend BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE TABLE IF NOT EXISTS spend_ledger (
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
CREATE INDEX IF NOT EXISTS spend_reservations_status_idx ON spend_reservations (status);
CREATE INDEX IF NOT EXISTS spend_reservations_request_idx ON spend_reservations (request_id, status);
CREATE INDEX IF NOT EXISTS spend_reservations_identity_idx ON spend_reservations (identity, status);
CREATE INDEX IF NOT EXISTS spend_reservations_session_idx ON spend_reservations (session_key, status);
"""

SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS spend_totals (
  key TEXT PRIMARY KEY,
  usd REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS spend_reservations (
  reservation_id TEXT PRIMARY KEY,
  ts REAL NOT NULL,
  identity TEXT NOT NULL,
  session_key TEXT NOT NULL,
  request_id TEXT NOT NULL,
  reserved_usd REAL NOT NULL DEFAULT 0,
  settled_usd REAL,
  status TEXT NOT NULL,
  model TEXT,
  expires_ts REAL,
  overspend INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS spend_ledger (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  identity TEXT NOT NULL,
  session_key TEXT NOT NULL,
  request_id TEXT NOT NULL,
  reservation_id TEXT,
  reserved_usd REAL NOT NULL DEFAULT 0,
  actual_usd REAL NOT NULL DEFAULT 0,
  status TEXT NOT NULL,
  model TEXT,
  input_tokens INTEGER DEFAULT 0,
  output_tokens INTEGER DEFAULT 0,
  note TEXT
);
CREATE INDEX IF NOT EXISTS spend_reservations_status_idx ON spend_reservations (status);
CREATE INDEX IF NOT EXISTS spend_reservations_request_idx ON spend_reservations (request_id, status);
CREATE INDEX IF NOT EXISTS spend_reservations_identity_idx ON spend_reservations (identity, status);
CREATE INDEX IF NOT EXISTS spend_reservations_session_idx ON spend_reservations (session_key, status);
"""


def normalize_database_url(url: str) -> str:
    raw = url.strip()
    if raw.startswith("postgres://"):
        raw = "postgresql://" + raw[len("postgres://") :]
    parsed = urlparse(raw)
    qs = parse_qs(parsed.query, keep_blank_values=True)
    keys = {k.lower() for k in qs}
    if "sslmode" not in keys:
        qs["sslmode"] = ["require"]
    if "connect_timeout" not in keys:
        qs["connect_timeout"] = [os.environ.get("AI_SPEND_CONNECT_TIMEOUT", "10")]
    query = urlencode({k: v[-1] for k, v in qs.items()})
    return urlunparse(parsed._replace(query=query))


def _redact_url(url: str) -> Dict[str, Any]:
    try:
        p = urlparse(url)
        host = p.hostname or ""
        return {
            "scheme": p.scheme,
            "host_kind": (
                "neon_pooler" if "pooler" in host and "neon.tech" in host else ("neon" if "neon.tech" in host else "postgres")
            ),
            "database_name_set": bool((p.path or "").strip("/")),
            "ssl_required": "sslmode=require" in (p.query or "") or "sslmode=verify" in (p.query or ""),
            "port": p.port,
        }
    except Exception:
        return {"host_kind": "unknown"}


def _sleep_backoff(attempt: int) -> None:
    time.sleep(min(8.0, 0.5 * (2 ** max(0, attempt))))


def _validate_amount(amount: float, *, name: str = "amount") -> float:
    try:
        v = float(amount)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"invalid_{name}") from exc
    if not math.isfinite(v) or v <= 0:
        raise RuntimeError(f"invalid_{name}")
    return v


def _migrate_pg_reservations(conn) -> None:
    """Idempotent additive migrations for Neon DBs created on the previous schema.

    Preserves totals, reservations and ledger history. Never DROP/CREATE.
    """
    conn.execute(
        "ALTER TABLE spend_reservations ADD COLUMN IF NOT EXISTS settled_usd DOUBLE PRECISION"
    )
    conn.execute(
        "ALTER TABLE spend_reservations ADD COLUMN IF NOT EXISTS overspend BOOLEAN NOT NULL DEFAULT FALSE"
    )


def _verify_pg_schema(conn) -> None:
    """Fail closed if required columns are missing after migration."""
    required = {
        "spend_reservations": {"reservation_id", "reserved_usd", "status", "settled_usd", "overspend", "expires_ts"},
        "spend_totals": {"key", "usd"},
        "spend_ledger": {"ts", "identity", "actual_usd", "status"},
    }
    for table, cols in required.items():
        rows = conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema='public' AND table_name=%s",
            (table,),
        ).fetchall()
        have = {r[0] for r in rows}
        missing = cols - have
        if missing:
            raise RuntimeError(f"schema_incompatible:{table}:{','.join(sorted(missing))}")


def _apply_pg_schema(conn) -> None:
    for stmt in PG_SCHEMA.split(";"):
        s = stmt.strip()
        if s:
            conn.execute(s)
    _migrate_pg_reservations(conn)
    _verify_pg_schema(conn)
    conn.execute("INSERT INTO spend_totals(key, usd) VALUES('global', 0.0) ON CONFLICT (key) DO NOTHING")


def _init_postgres_pool(url: str) -> Any:
    try:
        from psycopg_pool import ConnectionPool
    except ImportError as exc:
        raise RuntimeError("psycopg_pool_required") from exc

    conninfo = normalize_database_url(url)
    last_err: Optional[BaseException] = None
    for attempt in range(connect_retries()):
        pool = None
        try:
            pool = ConnectionPool(
                conninfo=conninfo,
                min_size=pool_min_size(),
                max_size=pool_max_size(),
                timeout=15.0,
                max_waiting=8,
                open=False,
            )
            open_timeout = float(os.environ.get("AI_SPEND_POOL_OPEN_TIMEOUT", "20"))
            pool.open(wait=True, timeout=max(3.0, open_timeout))
            with pool.connection() as conn:
                conn.execute("SELECT 1")
                _apply_pg_schema(conn)
                conn.commit()
            return pool
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if pool is not None:
                try:
                    pool.close()
                except Exception:
                    pass
            if attempt + 1 < connect_retries():
                _sleep_backoff(attempt)
    raise RuntimeError(f"postgres_connect_failed:{type(last_err).__name__ if last_err else 'unknown'}")


def _connect_sqlite() -> sqlite3.Connection:
    path = ledger_sqlite_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.executescript(SQLITE_SCHEMA)
    conn.execute("INSERT OR IGNORE INTO spend_totals(key, usd) VALUES('global', 0.0)")
    return conn


def reset_ledger_state_for_tests() -> None:
    global _SQLITE, _PG_POOL, _BACKEND, _INIT_ERROR
    with _LOCK:
        if _PG_POOL is not None:
            try:
                _PG_POOL.close()
            except Exception:
                pass
        if _SQLITE is not None:
            try:
                _SQLITE.close()
            except Exception:
                pass
        _PG_POOL = None
        _SQLITE = None
        _BACKEND = None
        _INIT_ERROR = None
        _ACTIVE.clear()


def _ensure() -> str:
    global _BACKEND, _INIT_ERROR, _SQLITE, _PG_POOL
    with _LOCK:
        if _BACKEND is not None:
            return _BACKEND
        url = ledger_db_url()
        if url and url.startswith(("postgres://", "postgresql://")):
            try:
                _PG_POOL = _init_postgres_pool(url)
                _BACKEND = "postgres"
                _INIT_ERROR = None
                return _BACKEND
            except Exception as exc:  # noqa: BLE001
                _INIT_ERROR = f"postgres_ledger_unavailable:{type(exc).__name__}"
                raise RuntimeError(_INIT_ERROR) from exc
        if require_postgres_for_public_claude() and not allow_sqlite():
            _INIT_ERROR = "postgres_required_for_public_claude"
            raise RuntimeError(_INIT_ERROR)
        if not allow_sqlite():
            _INIT_ERROR = "database_url_missing_sqlite_not_allowed"
            raise RuntimeError(_INIT_ERROR)
        try:
            _SQLITE = _connect_sqlite()
            _BACKEND = "sqlite"
            _INIT_ERROR = None
            return _BACKEND
        except Exception as exc:  # noqa: BLE001
            _INIT_ERROR = f"ledger_init_failed:{type(exc).__name__}"
            raise


def ledger_available() -> bool:
    try:
        backend = _ensure()
        if backend == "postgres":
            assert _PG_POOL is not None
            with _PG_POOL.connection() as conn:
                conn.execute("SELECT 1")
            return True
        return _SQLITE is not None
    except Exception:
        return False


def init_error() -> Optional[str]:
    return _INIT_ERROR


def backend_name() -> Optional[str]:
    return _BACKEND


def postgres_ready_for_claude() -> bool:
    """True only when durable Postgres ledger is available (required for public Claude)."""
    if not ledger_db_url():
        return False
    if not caps_are_valid() or not spending_enabled():
        return False
    try:
        if _ensure() != "postgres" or not ledger_available():
            return False
        assert _PG_POOL is not None
        with _PG_POOL.connection() as conn:
            _verify_pg_schema(conn)
        return True
    except Exception:
        return False


def _pg_get_total(conn, key: str) -> float:
    row = conn.execute("SELECT usd FROM spend_totals WHERE key=%s FOR UPDATE", (key,)).fetchone()
    if row is None:
        conn.execute("INSERT INTO spend_totals(key, usd) VALUES(%s, 0.0) ON CONFLICT (key) DO NOTHING", (key,))
        # Re-lock after insert
        row = conn.execute("SELECT usd FROM spend_totals WHERE key=%s FOR UPDATE", (key,)).fetchone()
        return float(row[0]) if row else 0.0
    return float(row[0])


def _pg_outstanding(conn, *, identity: Optional[str] = None, session_key: Optional[str] = None, request_id: Optional[str] = None) -> float:
    if request_id is not None:
        row = conn.execute(
            "SELECT COALESCE(SUM(reserved_usd),0) FROM spend_reservations WHERE status='reserved' AND request_id=%s",
            (request_id,),
        ).fetchone()
    elif identity is not None:
        row = conn.execute(
            "SELECT COALESCE(SUM(reserved_usd),0) FROM spend_reservations WHERE status='reserved' AND identity=%s",
            (identity,),
        ).fetchone()
    elif session_key is not None:
        row = conn.execute(
            "SELECT COALESCE(SUM(reserved_usd),0) FROM spend_reservations WHERE status='reserved' AND session_key=%s",
            (session_key,),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT COALESCE(SUM(reserved_usd),0) FROM spend_reservations WHERE status='reserved'"
        ).fetchone()
    return float(row[0] if row else 0.0)


def _pg_active_count(conn) -> int:
    row = conn.execute("SELECT COUNT(*) FROM spend_reservations WHERE status='reserved'").fetchone()
    return int(row[0] if row else 0)


def _pg_bump(conn, key: str, delta: float) -> None:
    conn.execute(
        "INSERT INTO spend_totals(key, usd) VALUES(%s, %s) "
        "ON CONFLICT (key) DO UPDATE SET usd = spend_totals.usd + EXCLUDED.usd",
        (key, delta),
    )


def _sqlite_get_total(conn: sqlite3.Connection, key: str) -> float:
    row = conn.execute("SELECT usd FROM spend_totals WHERE key=?", (key,)).fetchone()
    if row is None:
        conn.execute("INSERT INTO spend_totals(key, usd) VALUES(?, 0.0)", (key,))
        return 0.0
    return float(row[0])


def _sqlite_outstanding(
    conn: sqlite3.Connection,
    *,
    identity: Optional[str] = None,
    session_key: Optional[str] = None,
    request_id: Optional[str] = None,
) -> float:
    if request_id is not None:
        row = conn.execute(
            "SELECT COALESCE(SUM(reserved_usd),0) FROM spend_reservations WHERE status='reserved' AND request_id=?",
            (request_id,),
        ).fetchone()
    elif identity is not None:
        row = conn.execute(
            "SELECT COALESCE(SUM(reserved_usd),0) FROM spend_reservations WHERE status='reserved' AND identity=?",
            (identity,),
        ).fetchone()
    elif session_key is not None:
        row = conn.execute(
            "SELECT COALESCE(SUM(reserved_usd),0) FROM spend_reservations WHERE status='reserved' AND session_key=?",
            (session_key,),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT COALESCE(SUM(reserved_usd),0) FROM spend_reservations WHERE status='reserved'"
        ).fetchone()
    return float(row[0] if row else 0.0)


def _sqlite_active_count(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT COUNT(*) FROM spend_reservations WHERE status='reserved'").fetchone()
    return int(row[0] if row else 0)


def _sqlite_bump(conn: sqlite3.Connection, key: str, delta: float) -> None:
    row = conn.execute("SELECT usd FROM spend_totals WHERE key=?", (key,)).fetchone()
    if row is None:
        conn.execute("INSERT INTO spend_totals(key, usd) VALUES(?, ?)", (key, delta))
    else:
        conn.execute("UPDATE spend_totals SET usd=? WHERE key=?", (float(row[0]) + delta, key))


def global_spent() -> float:
    backend = _ensure()
    if backend == "postgres":
        assert _PG_POOL is not None
        with _PG_POOL.connection() as conn:
            row = conn.execute("SELECT usd FROM spend_totals WHERE key=%s", ("global",)).fetchone()
            return float(row[0]) if row else 0.0
    assert _SQLITE is not None
    with _LOCK:
        return _sqlite_get_total(_SQLITE, "global")


def identity_spent(identity: str) -> float:
    backend = _ensure()
    key = f"id:{identity}"
    if backend == "postgres":
        assert _PG_POOL is not None
        with _PG_POOL.connection() as conn:
            row = conn.execute("SELECT usd FROM spend_totals WHERE key=%s", (key,)).fetchone()
            return float(row[0]) if row else 0.0
    assert _SQLITE is not None
    with _LOCK:
        return _sqlite_get_total(_SQLITE, key)


def session_spent(session_key: str) -> float:
    backend = _ensure()
    key = f"sess:{session_key}"
    if backend == "postgres":
        assert _PG_POOL is not None
        with _PG_POOL.connection() as conn:
            row = conn.execute("SELECT usd FROM spend_totals WHERE key=%s", (key,)).fetchone()
            return float(row[0]) if row else 0.0
    assert _SQLITE is not None
    with _LOCK:
        return _sqlite_get_total(_SQLITE, key)


def request_spent(request_id: str) -> float:
    backend = _ensure()
    key = f"req:{request_id}"
    if backend == "postgres":
        assert _PG_POOL is not None
        with _PG_POOL.connection() as conn:
            row = conn.execute("SELECT usd FROM spend_totals WHERE key=%s", (key,)).fetchone()
            return float(row[0]) if row else 0.0
    assert _SQLITE is not None
    with _LOCK:
        return _sqlite_get_total(_SQLITE, key)


def outstanding(
    *,
    identity: Optional[str] = None,
    session_key: Optional[str] = None,
    request_id: Optional[str] = None,
) -> float:
    """Sum of currently reserved (unsettled) amounts for the given scope."""
    backend = _ensure()
    if backend == "postgres":
        assert _PG_POOL is not None
        with _PG_POOL.connection() as conn:
            return _pg_outstanding(conn, identity=identity, session_key=session_key, request_id=request_id)
    assert _SQLITE is not None
    with _LOCK:
        return _sqlite_outstanding(
            _SQLITE, identity=identity, session_key=session_key, request_id=request_id
        )


def reserve(
    *,
    identity: str,
    session_key: str,
    request_id: str,
    max_usd: float,
    model: str = "",
) -> Reservation:
    """Atomically reserve budget. Rejects amounts above remaining request budget (no silent clip)."""
    if not caps_are_valid():
        raise RuntimeError("invalid_spend_cap_config")
    if not spending_enabled():
        raise RuntimeError("spend_disabled")
    amount = _validate_amount(max_usd, name="reservation_amount")
    req_cap = request_cap_usd()
    if amount > req_cap + 1e-12:
        raise RuntimeError("request_reserve_exceeds_cap")
    if not request_id or not str(request_id).strip():
        raise RuntimeError("request_id_required")

    # Bounded lifecycle: reclaim expired reservations before new reserves
    try:
        reclaim_abandoned_reservations()
    except Exception:
        pass

    backend = _ensure()
    rid = str(uuid.uuid4())
    now = time.time()
    expires = now + float(os.environ.get("AI_SPEND_RESERVATION_TTL_S", "900"))

    def _checks(get_total, outstanding, active_count, *, request_active_count) -> None:
        # Lock global accounting row FIRST, then concurrency / outstanding checks
        g = get_total("global")
        if active_count() >= max_concurrent():
            raise RuntimeError("concurrent_request_limit")
        if request_active_count() > 0:
            raise RuntimeError("duplicate_active_request_id")
        g_out = outstanding()
        if g + g_out + amount > global_cap_usd() + 1e-12:
            raise RuntimeError("global_spend_cap")
        id_spent = get_total(f"id:{identity}")
        id_out = outstanding(identity=identity)
        if id_spent + id_out + amount > identity_cap_usd() + 1e-12:
            raise RuntimeError("identity_spend_cap")
        sess_spent = get_total(f"sess:{session_key}")
        sess_out = outstanding(session_key=session_key)
        if sess_spent + sess_out + amount > session_cap_usd() + 1e-12:
            raise RuntimeError("session_spend_cap")
        req_spent = get_total(f"req:{request_id}")
        req_out = outstanding(request_id=request_id)
        if req_spent + req_out + amount > req_cap + 1e-12:
            raise RuntimeError("request_budget_exhausted")

    with _LOCK:
        if backend == "postgres":
            assert _PG_POOL is not None
            try:
                with _PG_POOL.connection() as conn:
                    with conn.transaction():
                        _checks(
                            lambda k: _pg_get_total(conn, k),
                            lambda **kw: _pg_outstanding(conn, **kw),
                            lambda: _pg_active_count(conn),
                            request_active_count=lambda: int(
                                conn.execute(
                                    "SELECT COUNT(*) FROM spend_reservations "
                                    "WHERE status='reserved' AND request_id=%s",
                                    (request_id,),
                                ).fetchone()[0]
                            ),
                        )
                        conn.execute(
                            "INSERT INTO spend_reservations"
                            "(reservation_id, ts, identity, session_key, request_id, reserved_usd, status, model, expires_ts, overspend) "
                            "VALUES(%s,%s,%s,%s,%s,%s,'reserved',%s,%s,FALSE)",
                            (rid, now, identity, session_key, request_id, amount, model, expires),
                        )
                        conn.execute(
                            "INSERT INTO spend_ledger"
                            "(ts, identity, session_key, request_id, reservation_id, reserved_usd, actual_usd, status, model, note) "
                            "VALUES(%s,%s,%s,%s,%s,%s,0,'reserved',%s,%s)",
                            (now, identity, session_key, request_id, rid, amount, model, "reserve"),
                        )
            except RuntimeError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"spend_reserve_failed:{type(exc).__name__}") from exc
        else:
            assert _SQLITE is not None
            conn = _SQLITE
            try:
                conn.execute("BEGIN IMMEDIATE")
                _checks(
                    lambda k: _sqlite_get_total(conn, k),
                    lambda **kw: _sqlite_outstanding(conn, **kw),
                    lambda: _sqlite_active_count(conn),
                    request_active_count=lambda: int(
                        conn.execute(
                            "SELECT COUNT(*) FROM spend_reservations WHERE status='reserved' AND request_id=?",
                            (request_id,),
                        ).fetchone()[0]
                    ),
                )
                conn.execute(
                    "INSERT INTO spend_reservations"
                    "(reservation_id, ts, identity, session_key, request_id, reserved_usd, status, model, expires_ts, overspend) "
                    "VALUES(?,?,?,?,?,?,'reserved',?,?,0)",
                    (rid, now, identity, session_key, request_id, amount, model, expires),
                )
                conn.execute(
                    "INSERT INTO spend_ledger"
                    "(ts, identity, session_key, request_id, reservation_id, reserved_usd, actual_usd, status, model, note) "
                    "VALUES(?,?,?,?,?,?,0,'reserved',?,?)",
                    (now, identity, session_key, request_id, rid, amount, model, "reserve"),
                )
                conn.execute("COMMIT")
            except RuntimeError:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise
            except Exception as exc:  # noqa: BLE001
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise RuntimeError(f"spend_reserve_failed:{type(exc).__name__}") from exc

        res = Reservation(
            reservation_id=rid,
            identity=identity,
            session_key=session_key,
            request_id=request_id,
            reserved_usd=amount,
            created=now,
        )
        _ACTIVE[rid] = res
        return res


def _finalize(
    reservation: Reservation,
    *,
    actual_usd: float,
    status: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    model: str = "",
    note: str = "",
    charge_full_reservation_if_unknown: bool = False,
) -> float:
    """Idempotent settle/release. Records actual usage without hiding overspend."""
    backend = _ensure()
    if charge_full_reservation_if_unknown:
        actual = float(reservation.reserved_usd)
    else:
        try:
            actual = float(actual_usd)
        except (TypeError, ValueError):
            actual = 0.0
        if not math.isfinite(actual) or actual < 0:
            actual = 0.0

    with _LOCK:
        if backend == "postgres":
            assert _PG_POOL is not None
            try:
                with _PG_POOL.connection() as conn:
                    with conn.transaction():
                        row = conn.execute(
                            "SELECT status, reserved_usd, settled_usd FROM spend_reservations "
                            "WHERE reservation_id=%s FOR UPDATE",
                            (reservation.reservation_id,),
                        ).fetchone()
                        if row is None:
                            raise RuntimeError("reservation_not_found")
                        cur_status, reserved, settled = row[0], float(row[1]), row[2]
                        if cur_status != "reserved":
                            # Idempotent: already finalized
                            return float(settled or 0.0)
                        overspend = actual > reserved + 1e-12
                        charge = actual  # do not clip to hide overspend
                        if status == "released":
                            charge = 0.0
                            overspend = False
                        if charge > 0:
                            _pg_bump(conn, "global", charge)
                            _pg_bump(conn, f"id:{reservation.identity}", charge)
                            _pg_bump(conn, f"sess:{reservation.session_key}", charge)
                            _pg_bump(conn, f"req:{reservation.request_id}", charge)
                        conn.execute(
                            "UPDATE spend_reservations SET status=%s, settled_usd=%s, overspend=%s "
                            "WHERE reservation_id=%s AND status='reserved'",
                            (status, charge, overspend, reservation.reservation_id),
                        )
                        conn.execute(
                            "INSERT INTO spend_ledger"
                            "(ts, identity, session_key, request_id, reservation_id, reserved_usd, actual_usd, status, model, input_tokens, output_tokens, note) "
                            "VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                            (
                                time.time(),
                                reservation.identity,
                                reservation.session_key,
                                reservation.request_id,
                                reservation.reservation_id,
                                reserved,
                                charge,
                                status,
                                model,
                                int(input_tokens),
                                int(output_tokens),
                                note or status,
                            ),
                        )
                        _ACTIVE.pop(reservation.reservation_id, None)
                        return charge
            except RuntimeError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"spend_finalize_failed:{type(exc).__name__}") from exc

        assert _SQLITE is not None
        conn = _SQLITE
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status, reserved_usd, settled_usd FROM spend_reservations WHERE reservation_id=?",
                (reservation.reservation_id,),
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                raise RuntimeError("reservation_not_found")
            cur_status, reserved, settled = row[0], float(row[1]), row[2]
            if cur_status != "reserved":
                conn.execute("COMMIT")
                return float(settled or 0.0)
            overspend = 1 if actual > reserved + 1e-12 else 0
            charge = actual
            if status == "released":
                charge = 0.0
                overspend = 0
            if charge > 0:
                _sqlite_bump(conn, "global", charge)
                _sqlite_bump(conn, f"id:{reservation.identity}", charge)
                _sqlite_bump(conn, f"sess:{reservation.session_key}", charge)
                _sqlite_bump(conn, f"req:{reservation.request_id}", charge)
            conn.execute(
                "UPDATE spend_reservations SET status=?, settled_usd=?, overspend=? "
                "WHERE reservation_id=? AND status='reserved'",
                (status, charge, overspend, reservation.reservation_id),
            )
            conn.execute(
                "INSERT INTO spend_ledger"
                "(ts, identity, session_key, request_id, reservation_id, reserved_usd, actual_usd, status, model, input_tokens, output_tokens, note) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    time.time(),
                    reservation.identity,
                    reservation.session_key,
                    reservation.request_id,
                    reservation.reservation_id,
                    reserved,
                    charge,
                    status,
                    model,
                    int(input_tokens),
                    int(output_tokens),
                    note or status,
                ),
            )
            conn.execute("COMMIT")
            _ACTIVE.pop(reservation.reservation_id, None)
            return charge
        except RuntimeError:
            raise
        except Exception as exc:  # noqa: BLE001
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise RuntimeError(f"spend_finalize_failed:{type(exc).__name__}") from exc


def reconcile(
    reservation: Reservation,
    *,
    actual_usd: float,
    input_tokens: int = 0,
    output_tokens: int = 0,
    model: str = "",
    status: str = "settled",
) -> float:
    """Apply actual usage idempotently. Records true estimated cost (may exceed reservation)."""
    return _finalize(
        reservation,
        actual_usd=actual_usd,
        status=status if status != "released" else "settled",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        model=model,
        note="reconcile",
    )


def release(reservation: Reservation, *, reason: str = "released") -> None:
    """Release only when no billable provider usage occurred (pre-call cancel)."""
    _finalize(reservation, actual_usd=0.0, status="released", note=reason)


def charge_unknown_usage(reservation: Reservation, *, reason: str = "unknown_usage_charged", model: str = "") -> float:
    """Conservative settle when a billable call may have occurred but usage is unknown."""
    return _finalize(
        reservation,
        actual_usd=reservation.reserved_usd,
        status=reason,
        model=model,
        note=reason,
        charge_full_reservation_if_unknown=True,
    )


def reclaim_abandoned_reservations(*, older_than_s: Optional[float] = None) -> int:
    """Mark expired reserved rows as abandoned_charged (conservative — do not forgive).

    Expiration uses absolute expires_ts compared to now (not now-ttl double subtraction).
    Optional older_than_s forces reclaim of reservations created at least that many seconds ago
    even if expires_ts is unset/legacy.
    """
    now = time.time()
    backend = _ensure()
    n = 0
    if backend == "postgres":
        assert _PG_POOL is not None
        with _PG_POOL.connection() as conn:
            with conn.transaction():
                if older_than_s is not None:
                    cutoff_created = now - float(older_than_s)
                    rows = conn.execute(
                        "SELECT reservation_id, identity, session_key, request_id, reserved_usd, model "
                        "FROM spend_reservations WHERE status='reserved' AND "
                        "(expires_ts < %s OR (expires_ts IS NULL AND ts < %s)) FOR UPDATE",
                        (now, cutoff_created),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT reservation_id, identity, session_key, request_id, reserved_usd, model "
                        "FROM spend_reservations WHERE status='reserved' AND "
                        "(expires_ts IS NOT NULL AND expires_ts < %s) FOR UPDATE",
                        (now,),
                    ).fetchall()
                for row in rows:
                    rid, identity, session_key, request_id, reserved, model = row
                    reserved = float(reserved)
                    _pg_bump(conn, "global", reserved)
                    _pg_bump(conn, f"id:{identity}", reserved)
                    _pg_bump(conn, f"sess:{session_key}", reserved)
                    _pg_bump(conn, f"req:{request_id}", reserved)
                    conn.execute(
                        "UPDATE spend_reservations SET status='abandoned_charged', settled_usd=%s WHERE reservation_id=%s",
                        (reserved, rid),
                    )
                    conn.execute(
                        "INSERT INTO spend_ledger"
                        "(ts, identity, session_key, request_id, reservation_id, reserved_usd, actual_usd, status, model, note) "
                        "VALUES(%s,%s,%s,%s,%s,%s,%s,'abandoned_charged',%s,%s)",
                        (time.time(), identity, session_key, request_id, rid, reserved, reserved, model, "ttl_reclaim"),
                    )
                    _ACTIVE.pop(str(rid), None)
                    n += 1
        return n
    assert _SQLITE is not None
    with _LOCK:
        conn = _SQLITE
        conn.execute("BEGIN IMMEDIATE")
        if older_than_s is not None:
            cutoff_created = now - float(older_than_s)
            rows = conn.execute(
                "SELECT reservation_id, identity, session_key, request_id, reserved_usd, model "
                "FROM spend_reservations WHERE status='reserved' AND "
                "(expires_ts < ? OR (expires_ts IS NULL AND ts < ?))",
                (now, cutoff_created),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT reservation_id, identity, session_key, request_id, reserved_usd, model "
                "FROM spend_reservations WHERE status='reserved' AND "
                "(expires_ts IS NOT NULL AND expires_ts < ?)",
                (now,),
            ).fetchall()
        for row in rows:
            rid, identity, session_key, request_id, reserved, model = row
            reserved = float(reserved)
            _sqlite_bump(conn, "global", reserved)
            _sqlite_bump(conn, f"id:{identity}", reserved)
            _sqlite_bump(conn, f"sess:{session_key}", reserved)
            _sqlite_bump(conn, f"req:{request_id}", reserved)
            conn.execute(
                "UPDATE spend_reservations SET status='abandoned_charged', settled_usd=? WHERE reservation_id=?",
                (reserved, rid),
            )
            conn.execute(
                "INSERT INTO spend_ledger"
                "(ts, identity, session_key, request_id, reservation_id, reserved_usd, actual_usd, status, model, note) "
                "VALUES(?,?,?,?,?,?,?,'abandoned_charged',?,?)",
                (time.time(), identity, session_key, request_id, rid, reserved, reserved, model, "ttl_reclaim"),
            )
            _ACTIVE.pop(str(rid), None)
            n += 1
        conn.execute("COMMIT")
    return n


def conservative_request_reserve_usd(
    model: str,
    max_output_tokens: int,
    *,
    estimated_input_tokens: Optional[int] = None,
) -> float:
    """Defensible max cost for one model round from counted/bounded context + output limit.

    Uses official Anthropic category rates: assume worst-case 5-minute cache writes for all
    input tokens (higher than base input), plus full max_output at output rate.
    No arbitrary multiplier — categories are priced explicitly.
    """
    from studio.api.claude_agent import estimate_conservative_round_usd

    inp = int(estimated_input_tokens) if estimated_input_tokens and estimated_input_tokens > 0 else 0
    if inp <= 0:
        raise RuntimeError("input_token_estimate_required")
    out = max(256, int(max_output_tokens))
    return float(estimate_conservative_round_usd(model, inp, out))


def spending_status() -> Dict[str, Any]:
    url = ledger_db_url()
    meta = _redact_url(normalize_database_url(url)) if url else {}
    try:
        backend = _ensure()
        g = global_spent()
        ok = True
        err = None
    except Exception as exc:  # noqa: BLE001
        backend = None
        g = 0.0
        ok = False
        err = type(exc).__name__
    out: Dict[str, Any] = {
        "ledger_available": bool(ok),
        "ledger_error": err or _INIT_ERROR,
        "backend": backend or ("postgres" if url else "unconfigured"),
        "database_url_configured": bool(url),
        "database": meta if url else {"host_kind": "none" if not allow_sqlite() else "sqlite_dev"},
        "postgres_required_for_public_claude": require_postgres_for_public_claude(),
        "postgres_ready_for_claude": bool(url) and backend == "postgres" and ok and caps_are_valid() and spending_enabled(),
        "caps_valid": caps_are_valid(),
        "spending_enabled": spending_enabled(),
        "pool_max_size": pool_max_size() if backend == "postgres" else None,
        "global_spend_usd": round(g, 6),
        "global_cap_usd": global_cap_usd() if math.isfinite(global_cap_usd()) else None,
        "session_cap_usd": session_cap_usd() if math.isfinite(session_cap_usd()) else None,
        "request_cap_usd": request_cap_usd() if math.isfinite(request_cap_usd()) else None,
        "identity_cap_usd": identity_cap_usd() if math.isfinite(identity_cap_usd()) else None,
        "max_concurrent_requests": max_concurrent(),
        "active_reservations": len(_ACTIVE),
        "credentials_exposed": False,
        "note": (
            "Costs are conservative estimates from public model rates — not exact provider invoices. "
            "Database failure disables paid Claude only; scientific Studio remains available."
        ),
    }
    # Never expose filesystem ledger paths in production status
    if backend == "sqlite" and allow_sqlite():
        out["sqlite_dev_only"] = True
    return out
