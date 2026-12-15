"""Server-side access control for optional Claude / judge endpoints.

Public Claude is disabled by default. Enabling requires:
  - MICROSCIENTIST_PUBLIC_CLAUDE=1 (or true)
  - MICROSCIENTIST_AI_OFFLINE=0
  - ANTHROPIC_API_KEY set server-side
  - Authorization: Bearer <JUDGE_ACCESS_TOKEN> matching env JUDGE_ACCESS_TOKEN
  - Spend ledger Postgres ready (public-connected)
  - Request from approved HTTPS or same-origin context

CORS / hidden UI / localStorage are never treated as authentication.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import threading
import time
from collections import OrderedDict, defaultdict, deque
from typing import Any, Deque, Dict, Optional, Tuple
from urllib.parse import urlparse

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


def _const_eq(a: str, b: str) -> bool:
    """Constant-time string compare via hmac.compare_digest."""
    if a is None or b is None:
        return False
    aa = a.encode("utf-8")
    bb = b.encode("utf-8")
    if len(aa) != len(bb):
        # Still compare equal-length digests to reduce timing leakage on length
        return hmac.compare_digest(hashlib.sha256(aa).digest(), hashlib.sha256(bb).digest()) and False
    return hmac.compare_digest(aa, bb)


def verify_judge_token(authorization: Optional[str]) -> bool:
    expected = (os.environ.get("JUDGE_ACCESS_TOKEN") or "").strip()
    if not expected or len(expected) < 16:
        return False
    got = extract_bearer(authorization)
    if not got:
        return False
    return _const_eq(got, expected)


def verify_access_code(code: str) -> bool:
    """Verify a raw judge access code (not necessarily Bearer-prefixed)."""
    expected = (os.environ.get("JUDGE_ACCESS_TOKEN") or "").strip()
    if not expected or len(expected) < 16:
        return False
    got = (code or "").strip()
    if got.lower().startswith("bearer "):
        got = got[7:].strip()
    return _const_eq(got, expected)


def client_ip_key(request: Request) -> str:
    """Stable IP-derived key for failed-auth rate limits (never keyed on arbitrary Bearer tokens)."""
    host = request.client.host if request.client else "unknown"
    # Prefer first X-Forwarded-For hop when present (Render / proxies)
    xff = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    raw = xff or host
    return "ip:" + hashlib.sha256(raw.encode()).hexdigest()[:24]


def identity_key(request: Request, authorization: Optional[str]) -> str:
    tok = extract_bearer(authorization)
    if tok and verify_judge_token(authorization):
        return "tok:" + hashlib.sha256(tok.encode()).hexdigest()[:24]
    return client_ip_key(request)


class RateLimiter:
    """Sliding-window per-identity rate limit with bounded state (in-process)."""

    def __init__(self, *, max_keys: int = 4096) -> None:
        self._events: "OrderedDict[str, Deque[float]]" = OrderedDict()
        self._lock = threading.Lock()
        self._max_keys = max(64, int(max_keys))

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

    def _prune_key(self, key: str, now: float, window: float) -> Deque[float]:
        q = self._events.get(key)
        if q is None:
            while len(self._events) >= self._max_keys:
                self._events.popitem(last=False)
            q = deque()
            self._events[key] = q
        else:
            self._events.move_to_end(key)
        while q and now - q[0] > window:
            q.popleft()
        return q

    def check(self, key: str, *, n: Optional[int] = None, window: Optional[float] = None) -> None:
        lim_n, lim_w = self._limit()
        if n is not None:
            lim_n = max(1, int(n))
        if window is not None:
            lim_w = max(1.0, float(window))
        now = time.time()
        with self._lock:
            q = self._prune_key(key, now, lim_w)
            if len(q) >= lim_n:
                raise HTTPException(
                    429,
                    f"Rate limit exceeded ({lim_n} requests / {int(lim_w)}s). Offline assistant remains available later.",
                )
            q.append(now)

    def record_failure(self, key: str) -> None:
        """Count a failed unlock/auth attempt toward the unlock rate limit."""
        try:
            n = max(1, int(os.environ.get("AI_UNLOCK_FAIL_LIMIT", "8")))
        except ValueError:
            n = 8
        try:
            window = max(10.0, float(os.environ.get("AI_UNLOCK_FAIL_WINDOW_S", "300")))
        except ValueError:
            window = 300.0
        self.check(f"unlock_fail:{key}", n=n, window=window)


_RATE = RateLimiter()
_UNLOCK_FAIL = RateLimiter(max_keys=2048)


def credentials_request_allowed(request: Request) -> bool:
    """Restrict credential-bearing Claude/unlock traffic to HTTPS or same-origin local/dev.

    Blocks credential use from arbitrary http:// cross-origin callers in production.
    """
    # Explicit allow for local Studio / pytest TestClient (no Origin)
    origin = (request.headers.get("origin") or "").strip()
    referer = (request.headers.get("referer") or "").strip()
    host = (request.headers.get("host") or "").strip().lower()
    xf_proto = (request.headers.get("x-forwarded-proto") or "").strip().lower()
    url_scheme = (request.url.scheme or "").lower()

    def _is_https(scheme: str, proto: str) -> bool:
        return scheme == "https" or proto == "https"

    def _origin_ok(raw: str) -> bool:
        if not raw:
            return False
        try:
            p = urlparse(raw)
        except Exception:
            return False
        if p.scheme == "https":
            return True
        # Same-origin local development
        if p.scheme in ("http",) and (p.hostname or "") in ("127.0.0.1", "localhost", "::1"):
            return True
        return False

    # TestClient / server-side calls often omit Origin — allow only loopback hosts
    if not origin and not referer:
        if host.startswith("testserver") or host.startswith("127.0.0.1") or host.startswith("localhost"):
            return True
        # Production Render with no Origin still allowed when TLS terminated (X-Forwarded-Proto)
        if _is_https(url_scheme, xf_proto):
            return True
        return False

    if origin and _origin_ok(origin):
        return True
    if referer and _origin_ok(referer):
        return True
    return False


def require_secure_credentials(request: Request) -> None:
    if not credentials_request_allowed(request):
        raise HTTPException(
            403,
            "Credentialed Claude/unlock requests require HTTPS or approved same-origin Studio origins.",
        )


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

    # Auth before expensive scientific/session allocation
    if not judge_token_configured():
        if strict:
            raise HTTPException(403, "Judge token not configured; Claude stream unavailable.")
        return {
            "claude_allowed": False,
            "reason": "judge_token_not_configured",
            "judge_authenticated": False,
        }

    require_secure_credentials(request)

    # Authenticate before rate-limit / ledger / expensive work.
    # Failed attempts are rate-limited by client IP — not by arbitrary Bearer token values
    # (which would otherwise bypass limits by rotating invalid tokens).
    if not verify_judge_token(authorization):
        try:
            _UNLOCK_FAIL.record_failure(client_ip_key(request))
        except HTTPException:
            raise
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

    # Rate-limit authenticated Claude paths before expensive work
    _RATE.check(identity_key(request, authorization))

    # Postgres spend ledger required for public Claude (fail closed after auth)
    try:
        from studio.api import spend_ledger

        if spend_ledger.require_postgres_for_public_claude() and not spend_ledger.postgres_ready_for_claude():
            if strict:
                raise HTTPException(503, "Spend ledger Postgres unavailable — Claude remains locked.")
            return {
                "claude_allowed": False,
                "reason": "postgres_ledger_unavailable",
                "judge_authenticated": True,
            }
    except HTTPException:
        raise
    except Exception:
        if strict:
            raise HTTPException(503, "Spend ledger unavailable — Claude remains locked.")
        return {
            "claude_allowed": False,
            "reason": "spend_ledger_unavailable",
            "judge_authenticated": True,
        }

    return {"claude_allowed": True, "reason": "judge_ok", "judge_authenticated": True}


def note_unlock_failure(request: Request, authorization: Optional[str] = None) -> None:
    """Rate-limit failed unlock attempts by client IP (does not raise unless over limit)."""
    _UNLOCK_FAIL.record_failure(client_ip_key(request))


def access_status() -> Dict[str, Any]:
    pg_ready = False
    try:
        from studio.api import spend_ledger

        pg_ready = spend_ledger.postgres_ready_for_claude()
    except Exception:
        pg_ready = False
    return {
        "public_claude_enabled": public_claude_enabled(),
        "ai_offline_forced": _env_bool("MICROSCIENTIST_AI_OFFLINE", default=True),
        "judge_token_configured": judge_token_configured(),
        "auth_mechanism": "bearer_judge_token",
        "unlock_endpoint": "/api/auth/unlock-claude",
        "cors_is_not_auth": True,
        "frontend_storage_is_not_auth": True,
        "credentials_require_https_or_same_origin": True,
        "postgres_ready_for_claude": pg_ready,
        "rate_limit_per_window": int(os.environ.get("AI_RATE_LIMIT_PER_WINDOW", "3") or 3),
        "rate_limit_window_s": float(os.environ.get("AI_RATE_LIMIT_WINDOW_S", "60") or 60),
        "rate_limiter_max_keys": 4096,
    }
