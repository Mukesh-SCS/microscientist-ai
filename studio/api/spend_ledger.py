"""Durable AI spend ledger with atomic reservation / reconciliation.

Backends:
  1. DATABASE_URL / AI_SPEND_DATABASE_URL — PostgreSQL (Neon). Preferred on Render.
  2. SQLite file at AI_SPEND_LEDGER_PATH — local/dev fallback only when no DATABASE_URL.

Fail-closed: if the ledger cannot open, reserve, or persist, Claude billable calls are
refused. Scientific Studio (preview, adaptive, evaluation, offline assistant) continues.

Never log or return connection strings, passwords, or host credentials.
Estimated costs are conservative maximums — not exact Anthropic invoices.
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from microscientist_core.config import PROJECT_ROOT

_LOCK = threading.RLock()
_INIT_ERROR: Optional[str] = None
_BACKEND: Optional[str] = None  # "postgres" | "sqlite"
_SQLITE: Optional[sqlite3.Connection] = None
_PG_POOL = None  # psycopg_pool.ConnectionPool
_SCHEMA_READY = False

# In-process concurrency guard (complements DB-level caps; single uvicorn worker on Render)
_ACTIVE: Dict[str, "Reservation"] = {}
_CONCURRENT = 0


def _env_float(name: str, default: float) -> float:
    try:
        return max(0.0, float(os.environ.get(name, str(default))))
    except ValueError:
        return default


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


def max_concurrent() -> int:
    return max(1, _env_int("AI_MAX_CONCURRENT_REQUESTS", 1))


def pool_max_size() -> int:
    return max(1, min(4, _env_int("AI_SPEND_POOL_MAX", 3)))


def pool_min_size() -> int:
    return max(0, min(pool_max_size(), _env_int("AI_SPEND_POOL_MIN", 1)))


def connect_retries() -> int:
    # Neon free compute cold starts can take several seconds
    return max(1, min(12, _env_int("AI_SPEND_CONNECT_RETRIES", 6)))


def ledger_db_url() -> Optional[str]:
    return (os.environ.get("AI_SPEND_DATABASE_URL") or os.environ.get("DATABASE_URL") or "").strip() or None


def ledger_sqlite_path() -> Path:
    raw = os.environ.get("AI_SPEND_LEDGER_PATH", "").strip()
    if raw:
        p = Path(raw)
        if p.suffix.lower() == ".json":
            return p.with_suffix(".sqlite")
        return p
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
  status TEXT NOT NULL,
  model TEXT,
  expires_ts DOUBLE PRECISION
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
CREATE INDEX IF NOT EXISTS spend_ledger_ts_idx ON spend_ledger (ts);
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
  status TEXT NOT NULL,
  model TEXT,
  expires_ts REAL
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
"""


def normalize_database_url(url: str) -> str:
    """Normalize Neon/Render URLs: postgresql scheme + TLS. Never log the result."""
    raw = url.strip()
    if raw.startswith("postgres://"):
        raw = "postgresql://" + raw[len("postgres://") :]
    parsed = urlparse(raw)
    qs = parse_qs(parsed.query, keep_blank_values=True)
    # Neon requires TLS; Render DATABASE_URL usually includes sslmode=require
    if "sslmode" not in {k.lower() for k in qs}:
        qs["sslmode"] = ["require"]
    # Prefer short connect timeout so cold-start retries can cycle
    if "connect_timeout" not in {k.lower() for k in qs}:
        qs["connect_timeout"] = [os.environ.get("AI_SPEND_CONNECT_TIMEOUT", "10")]
    # channel_binding can break some pooled Neon endpoints — leave as provided
    query = urlencode({k: v[-1] for k, v in qs.items()})
    return urlunparse(parsed._replace(query=query))


def _redact_url(url: str) -> Dict[str, Any]:
    """Safe metadata for status endpoints — no credentials."""
    try:
        p = urlparse(url)
        host = p.hostname or ""
        pooled = "pooler" in host
        neon = "neon.tech" in host
        return {
            "scheme": p.scheme,
            "host_kind": "neon_pooler" if pooled and neon else ("neon" if neon else "postgres"),
            "database_name_set": bool((p.path or "").strip("/")),
            "ssl_required": "sslmode=require" in (p.query or "") or "sslmode=verify" in (p.query or ""),
            "port": p.port,
        }
    except Exception:
        return {"host_kind": "unknown"}


def _sleep_backoff(attempt: int) -> None:
    # 0.5, 1, 2, 4, 8, 8… — tolerate Neon compute wake
    delay = min(8.0, 0.5 * (2 ** max(0, attempt)))
    time.sleep(delay)


def _apply_pg_schema(conn) -> None:
    for stmt in PG_SCHEMA.split(";"):
        s = stmt.strip()
        if s:
            conn.execute(s)
    conn.execute(
        "INSERT INTO spend_totals(key, usd) VALUES('global', 0.0) "
        "ON CONFLICT (key) DO NOTHING"
    )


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
            # TLS + timeouts live in conninfo (sslmode=require). Bounded pool for Neon free.
            pool = ConnectionPool(
                conninfo=conninfo,
                min_size=pool_min_size(),
                max_size=pool_max_size(),
                timeout=15.0,
                max_waiting=8,
                open=False,
            )
            # open() may fail on Neon compute cold start — retry with backoff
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
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.executescript(SQLITE_SCHEMA)
    conn.execute("INSERT OR IGNORE INTO spend_totals(key, usd) VALUES('global', 0.0)")
    return conn


def reset_ledger_state_for_tests() -> None:
    """Test helper — close pools/connections and clear process state."""
    global _SQLITE, _PG_POOL, _BACKEND, _INIT_ERROR, _SCHEMA_READY, _CONCURRENT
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
        _SCHEMA_READY = False
        _ACTIVE.clear()
        _CONCURRENT = 0


def _ensure() -> str:
    """Initialize preferred backend. Returns 'postgres' or 'sqlite'. Raises on failure when URL set."""
    global _BACKEND, _INIT_ERROR, _SQLITE, _PG_POOL, _SCHEMA_READY
    with _LOCK:
        if _BACKEND is not None:
            return _BACKEND
        url = ledger_db_url()
        if url and url.startswith(("postgres://", "postgresql://")):
            try:
                _PG_POOL = _init_postgres_pool(url)
                _BACKEND = "postgres"
                _SCHEMA_READY = True
                _INIT_ERROR = None
                return _BACKEND
            except Exception as exc:  # noqa: BLE001
                _INIT_ERROR = f"postgres_ledger_unavailable:{type(exc).__name__}"
                # Do NOT silently fall back to ephemeral SQLite when DATABASE_URL is set —
                # that would reset spend on restart and defeat Neon. Fail closed for Claude.
                raise RuntimeError(_INIT_ERROR) from exc
        try:
            _SQLITE = _connect_sqlite()
            _migrate_legacy_json(_SQLITE)
            _BACKEND = "sqlite"
            _SCHEMA_READY = True
            _INIT_ERROR = None
            return _BACKEND
        except Exception as exc:  # noqa: BLE001
            _INIT_ERROR = f"ledger_init_failed:{type(exc).__name__}"
            raise


def _migrate_legacy_json(conn: sqlite3.Connection) -> None:
    legacy = Path("/tmp/microscientist_ai_spend.json")
    try:
        if not legacy.is_file():
            return
        import json

        data = json.loads(legacy.read_text())
        usd = float(data.get("global_spend_usd", 0.0))
        cur = conn.execute("SELECT usd FROM spend_totals WHERE key='global'").fetchone()
        if cur and float(cur[0]) < usd:
            conn.execute("UPDATE spend_totals SET usd=? WHERE key='global'", (usd,))
    except Exception:
        pass


def ledger_available() -> bool:
    try:
        _ensure()
        if _BACKEND == "postgres":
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


def _pg_get_total(conn, key: str) -> float:
    row = conn.execute("SELECT usd FROM spend_totals WHERE key=%s FOR UPDATE", (key,)).fetchone()
    if row is None:
        conn.execute("INSERT INTO spend_totals(key, usd) VALUES(%s, 0.0) ON CONFLICT (key) DO NOTHING", (key,))
        return 0.0
    return float(row[0])


def _pg_outstanding_reserved(conn) -> float:
    row = conn.execute(
        "SELECT COALESCE(SUM(reserved_usd), 0) FROM spend_reservations WHERE status='reserved'"
    ).fetchone()
    return float(row[0] if row else 0.0)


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


def _sqlite_outstanding(conn: sqlite3.Connection) -> float:
    row = conn.execute(
        "SELECT COALESCE(SUM(reserved_usd), 0) FROM spend_reservations WHERE status='reserved'"
    ).fetchone()
    return float(row[0] if row else 0.0)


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


def reserve(
    *,
    identity: str,
    session_key: str,
    request_id: str,
    max_usd: float,
    model: str = "",
) -> Reservation:
    """Atomically reserve budget before a billable model call. Fail-closed on errors."""
    global _CONCURRENT
    if max_usd <= 0:
        raise RuntimeError("invalid_reservation_amount")
    backend = _ensure()
    amount = min(float(max_usd), request_cap_usd()) if request_cap_usd() > 0 else float(max_usd)
    rid = str(uuid.uuid4())
    now = time.time()
    expires = now + 600.0  # 10 min stale reservation cleanup window

    with _LOCK:
        if _CONCURRENT >= max_concurrent():
            raise RuntimeError("concurrent_request_limit")

        if backend == "postgres":
            assert _PG_POOL is not None
            try:
                with _PG_POOL.connection() as conn:
                    with conn.transaction():
                        g = _pg_get_total(conn, "global")
                        outstanding = _pg_outstanding_reserved(conn)
                        if global_cap_usd() > 0 and g + outstanding + amount > global_cap_usd():
                            raise RuntimeError("global_spend_cap")
                        id_spent = _pg_get_total(conn, f"id:{identity}")
                        if identity_cap_usd() > 0 and id_spent + amount > identity_cap_usd():
                            raise RuntimeError("identity_spend_cap")
                        sess_spent = _pg_get_total(conn, f"sess:{session_key}")
                        if session_cap_usd() > 0 and sess_spent + amount > session_cap_usd():
                            raise RuntimeError("session_spend_cap")
                        conn.execute(
                            "INSERT INTO spend_reservations"
                            "(reservation_id, ts, identity, session_key, request_id, reserved_usd, status, model, expires_ts) "
                            "VALUES(%s,%s,%s,%s,%s,%s,'reserved',%s,%s)",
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
                g = _sqlite_get_total(conn, "global")
                outstanding = _sqlite_outstanding(conn)
                if global_cap_usd() > 0 and g + outstanding + amount > global_cap_usd():
                    conn.execute("ROLLBACK")
                    raise RuntimeError("global_spend_cap")
                if identity_cap_usd() > 0 and _sqlite_get_total(conn, f"id:{identity}") + amount > identity_cap_usd():
                    conn.execute("ROLLBACK")
                    raise RuntimeError("identity_spend_cap")
                if session_cap_usd() > 0 and _sqlite_get_total(conn, f"sess:{session_key}") + amount > session_cap_usd():
                    conn.execute("ROLLBACK")
                    raise RuntimeError("session_spend_cap")
                conn.execute(
                    "INSERT INTO spend_reservations"
                    "(reservation_id, ts, identity, session_key, request_id, reserved_usd, status, model, expires_ts) "
                    "VALUES(?,?,?,?,?,?,'reserved',?,?)",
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
        _CONCURRENT += 1
        return res


def reconcile(
    reservation: Reservation,
    *,
    actual_usd: float,
    input_tokens: int = 0,
    output_tokens: int = 0,
    model: str = "",
    status: str = "settled",
) -> float:
    """Apply actual usage; release unused reservation. Returns charged amount."""
    global _CONCURRENT
    backend = _ensure()
    actual = max(0.0, float(actual_usd))
    with _LOCK:
        charge = min(actual, reservation.reserved_usd) if reservation.reserved_usd > 0 else actual
        if backend == "postgres":
            assert _PG_POOL is not None
            try:
                with _PG_POOL.connection() as conn:
                    with conn.transaction():
                        g = _pg_get_total(conn, "global")
                        if actual > reservation.reserved_usd and global_cap_usd() > 0:
                            room = max(0.0, global_cap_usd() - g)
                            charge = min(actual, reservation.reserved_usd + room)
                        _pg_bump(conn, "global", charge)
                        _pg_bump(conn, f"id:{reservation.identity}", charge)
                        _pg_bump(conn, f"sess:{reservation.session_key}", charge)
                        conn.execute(
                            "UPDATE spend_reservations SET status=%s WHERE reservation_id=%s AND status='reserved'",
                            (status, reservation.reservation_id),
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
                                reservation.reserved_usd,
                                charge,
                                status,
                                model,
                                int(input_tokens),
                                int(output_tokens),
                                "reconcile",
                            ),
                        )
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"spend_reconcile_failed:{type(exc).__name__}") from exc
        else:
            assert _SQLITE is not None
            conn = _SQLITE
            try:
                conn.execute("BEGIN IMMEDIATE")
                g = _sqlite_get_total(conn, "global")
                if actual > reservation.reserved_usd and global_cap_usd() > 0:
                    room = max(0.0, global_cap_usd() - g)
                    charge = min(actual, reservation.reserved_usd + room)
                _sqlite_bump(conn, "global", charge)
                _sqlite_bump(conn, f"id:{reservation.identity}", charge)
                _sqlite_bump(conn, f"sess:{reservation.session_key}", charge)
                conn.execute(
                    "UPDATE spend_reservations SET status=? WHERE reservation_id=? AND status='reserved'",
                    (status, reservation.reservation_id),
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
                        reservation.reserved_usd,
                        charge,
                        status,
                        model,
                        int(input_tokens),
                        int(output_tokens),
                        "reconcile",
                    ),
                )
                conn.execute("COMMIT")
            except Exception as exc:  # noqa: BLE001
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise RuntimeError(f"spend_reconcile_failed:{type(exc).__name__}") from exc

        _ACTIVE.pop(reservation.reservation_id, None)
        _CONCURRENT = max(0, _CONCURRENT - 1)
        return charge


def release(reservation: Reservation, *, reason: str = "released") -> None:
    """Cancel reservation without charging (failed / cancelled before billable completion)."""
    global _CONCURRENT
    try:
        backend = _ensure()
    except Exception:
        with _LOCK:
            _ACTIVE.pop(reservation.reservation_id, None)
            _CONCURRENT = max(0, _CONCURRENT - 1)
        return

    with _LOCK:
        try:
            if backend == "postgres":
                assert _PG_POOL is not None
                with _PG_POOL.connection() as conn:
                    with conn.transaction():
                        conn.execute(
                            "UPDATE spend_reservations SET status=%s WHERE reservation_id=%s AND status='reserved'",
                            (reason, reservation.reservation_id),
                        )
                        conn.execute(
                            "INSERT INTO spend_ledger"
                            "(ts, identity, session_key, request_id, reservation_id, reserved_usd, actual_usd, status, note) "
                            "VALUES(%s,%s,%s,%s,%s,%s,0,%s,%s)",
                            (
                                time.time(),
                                reservation.identity,
                                reservation.session_key,
                                reservation.request_id,
                                reservation.reservation_id,
                                reservation.reserved_usd,
                                reason,
                                "release",
                            ),
                        )
            else:
                assert _SQLITE is not None
                conn = _SQLITE
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "UPDATE spend_reservations SET status=? WHERE reservation_id=? AND status='reserved'",
                    (reason, reservation.reservation_id),
                )
                conn.execute(
                    "INSERT INTO spend_ledger"
                    "(ts, identity, session_key, request_id, reservation_id, reserved_usd, actual_usd, status, note) "
                    "VALUES(?,?,?,?,?,?,0,?,?)",
                    (
                        time.time(),
                        reservation.identity,
                        reservation.session_key,
                        reservation.request_id,
                        reservation.reservation_id,
                        reservation.reserved_usd,
                        reason,
                        "release",
                    ),
                )
                conn.execute("COMMIT")
        except Exception:
            if backend == "sqlite" and _SQLITE is not None:
                try:
                    _SQLITE.execute("ROLLBACK")
                except Exception:
                    pass
        _ACTIVE.pop(reservation.reservation_id, None)
        _CONCURRENT = max(0, _CONCURRENT - 1)


def conservative_request_reserve_usd(model: str, max_output_tokens: int) -> float:
    """Upper-bound estimate for one model round before calling the provider."""
    from studio.api.claude_agent import estimate_cost_usd

    inp = 8000
    out = max(256, int(max_output_tokens))
    est = estimate_cost_usd(model, inp, out)
    padded = est * 1.25
    cap = request_cap_usd()
    if cap > 0:
        return min(padded, cap)
    return padded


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
        err = f"{type(exc).__name__}"  # no connection details
    return {
        "ledger_available": bool(ok),
        "ledger_error": err or _INIT_ERROR,
        "backend": backend or ("postgres" if url else "sqlite"),
        "database_url_configured": bool(url),
        "database": meta if url else {"host_kind": "sqlite"},
        "sqlite_path_basename": None if (backend == "postgres" or url) else ledger_sqlite_path().name,
        "pool_max_size": pool_max_size() if (backend == "postgres" or url) else None,
        "global_spend_usd": round(g, 6),
        "global_cap_usd": global_cap_usd(),
        "session_cap_usd": session_cap_usd(),
        "request_cap_usd": request_cap_usd(),
        "identity_cap_usd": identity_cap_usd(),
        "max_concurrent_requests": max_concurrent(),
        "active_reservations": len(_ACTIVE),
        "concurrent_in_flight": _CONCURRENT,
        "credentials_exposed": False,
        "note": (
            "Costs are conservative estimates from public model rates — not exact provider invoices. "
            "Database failure disables paid Claude only; scientific Studio remains available."
        ),
    }
