"""Server-side access control for optional Claude / judge endpoints.

Public Claude is disabled by default. Enabling requires:
  - MICROSCIENTIST_PUBLIC_CLAUDE=1 (or true)
  - MICROSCIENTIST_AI_OFFLINE=0
  - ANTHROPIC_API_KEY set server-side
  - Authorization: Bearer <JUDGE_ACCESS_TOKEN> matching env JUDGE_ACCESS_TOKEN

CORS / hidden UI / localStorage are never treated as authentication.
"""
from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import defaultdict, deque
from typing import Any, Deque, Dict, Optional, Tuple

from fastapi import Header, HTTPException, Request


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def public_claude_enabled() -> bool:
    """Master switch — default off for Pages and Render free demos."""
    if _env_bool("MICROSCIENTIST_AI_OFFLINE", default=True):
        return False
    return _env_bool("MICROSCIENTIST_PUBLIC_CLAUDE", default=False)


def judge_token_configured() -> bool:
    tok = (os.environ.get("JUDGE_ACCESS_TOKEN") or "").strip()
    return bool(tok) and len(tok) >= 16


def extract_bearer(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    return parts[1].strip() or None


def verify_judge_token(authorization: Optional[str]) -> bool:
    expected = (os.environ.get("JUDGE_ACCESS_TOKEN") or "").strip()
    if not expected or len(expected) < 16:
        return False
    got = extract_bearer(authorization)
    if not got:
        return False
    # Constant-time compare
    if len(got) != len(expected):
        return False
    result = 0
    for a, b in zip(got.encode(), expected.encode()):
        result |= a ^ b
    return result == 0


def identity_key(request: Request, authorization: Optional[str]) -> str:
    tok = extract_bearer(authorization)
    if tok:
        return "tok:" + hashlib.sha256(tok.encode()).hexdigest()[:24]
    # Anonymous identity for rate limiting offline asks (not auth)
    host = request.client.host if request.client else "unknown"
    return "ip:" + hashlib.sha256(host.encode()).hexdigest()[:24]


class RateLimiter:
    """Sliding-window per-identity rate limit (in-process; reset on redeploy)."""

    def __init__(self) -> None:
        self._events: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _limit(self) -> Tuple[int, float]:
        try:
            n = max(1, int(os.environ.get("AI_RATE_LIMIT_PER_WINDOW", "3")))
        except ValueError:
            n = 3
        try:
            window = max(10.0, float(os.environ.get("AI_RATE_LIMIT_WINDOW_S", "60")))
        except ValueError:
            window = 60.0
        return n, window

    def check(self, key: str) -> None:
        n, window = self._limit()
        now = time.time()
        with self._lock:
            q = self._events[key]
            while q and now - q[0] > window:
                q.popleft()
            if len(q) >= n:
                raise HTTPException(
                    429,
                    f"Rate limit exceeded ({n} requests / {int(window)}s). Offline assistant remains available later.",
                )
            q.append(now)


_RATE = RateLimiter()


def require_claude_access(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    *,
    force_offline: bool = False,
    strict: bool = False,
) -> Dict[str, Any]:
    """Gate Claude usage. Offline/fallback never requires a judge token.

    When strict=True (SSE stream), missing/invalid judge auth raises 401/403.
    When strict=False (/ask), missing auth yields claude_allowed=False for offline fallback.
    Rate limits apply only to Claude-bound traffic (not deterministic offline asks).
    """
    if force_offline or not public_claude_enabled():
        return {
            "claude_allowed": False,
            "reason": "force_offline" if force_offline else "public_claude_disabled",
            "judge_authenticated": False,
        }
    # Rate-limit Claude paths before expensive work
    _RATE.check(identity_key(request, authorization))
    if not judge_token_configured():
        if strict:
            raise HTTPException(403, "Judge token not configured; Claude stream unavailable.")
        return {
            "claude_allowed": False,
            "reason": "judge_token_not_configured",
            "judge_authenticated": False,
        }
    if not verify_judge_token(authorization):
        if strict:
            raise HTTPException(
                401,
                "Claude stream requires Authorization: Bearer <JUDGE_ACCESS_TOKEN>.",
            )
        return {
            "claude_allowed": False,
            "reason": "judge_auth_missing",
            "judge_authenticated": False,
        }
    return {"claude_allowed": True, "reason": "judge_ok", "judge_authenticated": True}


def access_status() -> Dict[str, Any]:
    return {
        "public_claude_enabled": public_claude_enabled(),
        "ai_offline_forced": _env_bool("MICROSCIENTIST_AI_OFFLINE", default=True),
        "judge_token_configured": judge_token_configured(),
        "auth_mechanism": "bearer_judge_token",
        "unlock_endpoint": "/api/auth/unlock-claude",
        "cors_is_not_auth": True,
        "frontend_storage_is_not_auth": True,
        "rate_limit_per_window": int(os.environ.get("AI_RATE_LIMIT_PER_WINDOW", "3") or 3),
        "rate_limit_window_s": float(os.environ.get("AI_RATE_LIMIT_WINDOW_S", "60") or 60),
    }


def verify_access_code(code: str) -> bool:
    """Verify a raw judge access code (not necessarily Bearer-prefixed)."""
    expected = (os.environ.get("JUDGE_ACCESS_TOKEN") or "").strip()
    if not expected or len(expected) < 16:
        return False
    got = (code or "").strip()
    if got.lower().startswith("bearer "):
        got = got[7:].strip()
    if len(got) != len(expected):
        return False
    result = 0
    for a, b in zip(got.encode(), expected.encode()):
        result |= a ^ b
    return result == 0
