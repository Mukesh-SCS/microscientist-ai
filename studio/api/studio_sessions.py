"""Server-owned Studio conversation / replay session state.

HTTP bodies must never authorize their own AFM reference reveal. Clients may
propose UI intent; the server binds specimen, method, lock, budget and reveal.
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import json
import os
from pathlib import Path

VALID_REPLAY = frozenset({"survey", "locked", "revealed"})

_LOCK = threading.Lock()
_SESSIONS: Dict[str, "StudioSession"] = {}


def _max_sessions() -> int:
    try:
        return max(4, min(128, int(os.environ.get("STUDIO_MAX_SESSIONS", "64"))))
    except ValueError:
        return 64


def _ttl_s() -> float:
    try:
        return max(300.0, float(os.environ.get("STUDIO_SESSION_TTL_S", "7200")))
    except ValueError:
        return 7200.0


def _global_cap() -> float:
    try:
        return max(0.0, float(os.environ.get("AI_GLOBAL_SPEND_CAP_USD", "5")))
    except ValueError:
        return 5.0


def _session_cap() -> float:
    try:
        return max(0.0, float(os.environ.get("AI_SESSION_SPEND_LIMIT_USD", "0.50")))
    except ValueError:
        return 0.50


_MAX_HISTORY = 40
_GLOBAL_SPEND_USD = 0.0
_SPEND_PATH = Path(os.environ.get("AI_SPEND_LEDGER_PATH", "/tmp/microscientist_ai_spend.json"))


def _load_global_spend() -> None:
    """Prefer durable spend_ledger totals; fall back to legacy JSON mirror."""
    global _GLOBAL_SPEND_USD
    try:
        from studio.api import spend_ledger

        if spend_ledger.ledger_available():
            _GLOBAL_SPEND_USD = spend_ledger.global_spent()
            return
    except Exception:
        pass
    try:
        if _SPEND_PATH.is_file():
            data = json.loads(_SPEND_PATH.read_text())
            _GLOBAL_SPEND_USD = float(data.get("global_spend_usd", 0.0))
    except Exception:
        _GLOBAL_SPEND_USD = 0.0


def _persist_global_spend() -> None:
    try:
        _SPEND_PATH.parent.mkdir(parents=True, exist_ok=True)
        _SPEND_PATH.write_text(json.dumps({"global_spend_usd": round(_GLOBAL_SPEND_USD, 6)}, indent=2))
    except Exception:
        pass


_load_global_spend()


@dataclass
class StudioSession:
    session_id: str
    owner: str
    created: float
    last_seen: float
    field_id: Optional[str] = None
    policy_id: Optional[str] = None
    run_id: Optional[str] = None
    region_id: Optional[str] = None
    replay_state: str = "survey"
    target_lock_verified: bool = False
    reference_reveal_allowed: bool = False
    remaining_budget: int = 5
    planning_mode: bool = True  # prospective by default
    history: list = field(default_factory=list)
    spend_usd: float = 0.0

    def touch(self) -> None:
        self.last_seen = time.time()


def _purge() -> None:
    now = time.time()
    ttl = _ttl_s()
    dead = [sid for sid, s in _SESSIONS.items() if now - s.last_seen > ttl]
    for sid in dead:
        _SESSIONS.pop(sid, None)


def create_studio_session(*, owner: str = "anonymous") -> StudioSession:
    with _LOCK:
        _purge()
        if len(_SESSIONS) >= _max_sessions():
            oldest = min(_SESSIONS.values(), key=lambda s: s.last_seen)
            _SESSIONS.pop(oldest.session_id, None)
        sid = str(uuid.uuid4())
        sess = StudioSession(session_id=sid, owner=owner, created=time.time(), last_seen=time.time())
        _SESSIONS[sid] = sess
        return sess


def get_studio_session(session_id: str, *, owner: Optional[str] = None, touch: bool = True) -> StudioSession:
    with _LOCK:
        _purge()
        if not session_id or session_id in ("default", "studio"):
            # Legacy shared IDs are rejected — isolate conversations
            raise KeyError("shared_session_id_disabled")
        if session_id not in _SESSIONS:
            raise KeyError(f"unknown_session:{session_id}")
        sess = _SESSIONS[session_id]
        if owner is not None and sess.owner != owner:
            raise PermissionError("session_owner_mismatch")
        if touch:
            sess.touch()
        return sess


def discard_studio_session(session_id: str, *, owner: str) -> None:
    with _LOCK:
        sess = _SESSIONS.get(session_id)
        if sess and sess.owner != owner:
            raise PermissionError("session_owner_mismatch")
        _SESSIONS.pop(session_id, None)


def get_or_create(session_id: Optional[str], *, owner: str = "anonymous") -> StudioSession:
    if session_id is not None:
        return get_studio_session(session_id, owner=owner)
    return create_studio_session(owner=owner)


def bind_context(
    sess: StudioSession,
    *,
    field: Optional[str],
    policy: Optional[str],
    region_id: Optional[str],
    run_id: Optional[str],
    client_replay_state: Optional[str],
    client_lock_verified: bool,
    planning_mode: bool,
) -> Dict[str, Any]:
    """
    Merge client UI intent with server authority.

    Clients may request survey/locked UI modes. Transition to revealed + lock
    verification is server-owned and cannot be granted solely by the HTTP body.
    """
    incoming = {"field_id": field, "policy_id": policy, "run_id": run_id, "region_id": region_id}
    # An explicit workspace selection also clears any previous ROI.
    changed = any(value is not None and value != getattr(sess, key) for key, value in incoming.items())
    if field is not None and region_id is None and sess.region_id is not None:
        sess.region_id = None
        changed = True
    if changed or client_replay_state == "survey":
        sess.target_lock_verified = False
        sess.reference_reveal_allowed = False
        sess.replay_state = "survey"
    for key, value in incoming.items():
        if value is not None:
            setattr(sess, key, value)
    sess.planning_mode = bool(planning_mode)
    # Lock/reveal authority is granted only by verified server endpoints.
    # A caller may opt out of planning to read historical aggregate results,
    # but that cannot authorize a raw reference reveal.
    if sess.planning_mode:
        sess.replay_state = "locked" if sess.target_lock_verified else "survey"
    elif client_replay_state == "revealed" and sess.reference_reveal_allowed and sess.target_lock_verified:
        sess.replay_state = "revealed"
    elif sess.target_lock_verified:
        sess.replay_state = "locked"
    else:
        sess.replay_state = "survey"

    return {
        "session_id": sess.session_id,
        "field_id": sess.field_id,
        "policy_id": sess.policy_id,
        "run_id": sess.run_id,
        "region_id": sess.region_id,
        "replay_state": sess.replay_state,
        "target_lock_verified": sess.target_lock_verified,
        "reference_reveal_allowed": sess.reference_reveal_allowed,
        "remaining_budget": sess.remaining_budget,
        "planning_mode": sess.planning_mode,
        "server_owned": True,
    }


def grant_reference_reveal(sess: StudioSession) -> None:
    """Server-only: call after a verified lock (adaptive lock or audited target lock)."""
    sess.target_lock_verified = True
    sess.reference_reveal_allowed = True
    sess.replay_state = "locked"


def append_history(sess: StudioSession, role: str, text: str) -> None:
    sess.history.append({"role": role, "text": text[:4000], "t": time.time()})
    if len(sess.history) > _MAX_HISTORY:
        sess.history = sess.history[-_MAX_HISTORY:]


def record_spend(sess: StudioSession, usd: float) -> bool:
    """Return False if global or session spend would exceed cap."""
    global _GLOBAL_SPEND_USD
    with _LOCK:
        if _GLOBAL_SPEND_USD + usd > _global_cap():
            return False
        if sess.spend_usd + usd > _session_cap():
            return False
        _GLOBAL_SPEND_USD += usd
        sess.spend_usd += usd
        _persist_global_spend()
        return True


def record_spend_global(usd: float, *, session_key: str = "") -> bool:
    """Record reconciled spend after a billable Claude round (ledger is source of truth)."""
    global _GLOBAL_SPEND_USD
    with _LOCK:
        try:
            from studio.api import spend_ledger

            _GLOBAL_SPEND_USD = spend_ledger.global_spent()
        except Exception:
            _GLOBAL_SPEND_USD += max(0.0, float(usd))
            _persist_global_spend()
        if session_key and session_key in _SESSIONS:
            _SESSIONS[session_key].spend_usd += max(0.0, float(usd))
        return True


def spending_status() -> Dict[str, Any]:
    try:
        from studio.api import spend_ledger

        ledger = spend_ledger.spending_status()
    except Exception as exc:  # noqa: BLE001
        ledger = {"ledger_available": False, "ledger_error": str(exc)[:200]}
    return {
        "global_spend_usd": round(ledger.get("global_spend_usd", _GLOBAL_SPEND_USD), 4),
        "global_cap_usd": _global_cap(),
        "session_cap_usd": _session_cap(),
        "active_sessions": len(_SESSIONS),
        "max_sessions": _max_sessions(),
        "ttl_s": _ttl_s(),
        "ledger_persistent_note": (
            "Prefer Neon DATABASE_URL for durable spend across Render restarts. "
            "SQLite is local/dev only when AI_SPEND_ALLOW_SQLITE=1 and DATABASE_URL is unset."
        ),
        **ledger,
    }
