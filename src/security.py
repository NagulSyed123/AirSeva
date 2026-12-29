"""
Security utilities for AirSeva (Phase 9):
- Fail-closed admin authentication in production (never bypassed by blank AIRSEVA_ADMIN_TOKEN)
- Origin/Host CSRF validation for state-mutating POST endpoints
- Thread-safe sliding-window in-memory rate limiter (per client IP & bucket)
- Safe path confinement under BASE_DIR
"""

from __future__ import annotations

import hmac
import ipaddress
import os
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, Optional, Tuple
from urllib.parse import urlsplit

from flask import Request, jsonify


def is_production_env(app_config: Optional[Dict[str, Any]] = None) -> bool:
    """Detect production deployment where admin authentication MUST fail closed."""
    if app_config and app_config.get("TESTING"):
        return False
    markers = [
        os.environ.get("AIRSEVA_ENV", ""),
        os.environ.get("FLASK_ENV", ""),
        os.environ.get("ENV", ""),
    ]
    if any(m.strip().lower() in ("prod", "production") for m in markers):
        return True
    # Common cloud runtimes set these markers automatically
    if os.environ.get("RENDER") or os.environ.get("K_SERVICE") or os.environ.get("RAILWAY_ENVIRONMENT"):
        return True
    if os.environ.get("AIRSEVA_REQUIRE_ADMIN_TOKEN", "").strip().lower() in ("1", "true", "yes"):
        return True
    return False


def _is_loopback(remote_addr: Optional[str]) -> bool:
    addr = (remote_addr or "").strip()
    return addr in ("127.0.0.1", "::1", "localhost", "")


def verify_admin_post(req: Request, app_config: Optional[Dict[str, Any]] = None):
    """
    Protect administrative POST endpoints against CSRF and unauthorized execution.
    - Rejects cross-origin Origin headers.
    - When AIRSEVA_ADMIN_TOKEN is set, requires matching X-Admin-Token via constant-time compare.
    - In production environments, FAILS CLOSED (503) if AIRSEVA_ADMIN_TOKEN is unset.
    - Outside testing/production, restricts tokenless calls strictly to loopback unless
      AIRSEVA_ALLOW_LOCAL_ADMIN=1 is set explicitly.
    """
    origin = req.headers.get("Origin")
    if origin:
        try:
            o_host = urlsplit(origin).netloc.lower()
            r_host = urlsplit(req.host_url).netloc.lower()
            if o_host and r_host and o_host != r_host:
                return jsonify({"error": "Cross-origin request rejected"}), 403
        except Exception:
            return jsonify({"error": "Invalid Origin header"}), 403

    admin_tok = os.environ.get("AIRSEVA_ADMIN_TOKEN", "").strip()
    if admin_tok:
        provided = req.headers.get("X-Admin-Token", "")
        if not hmac.compare_digest(provided, admin_tok):
            return jsonify({"error": "Admin token required"}), 403
        return None

    if is_production_env(app_config):
        return jsonify({
            "error": "Administrative endpoint disabled: AIRSEVA_ADMIN_TOKEN must be configured in production."
        }), 503

    # Non-production: allow local test client and loopback requests; reject remote unauthenticated callers
    is_testing = bool(app_config and app_config.get("TESTING"))
    if not is_testing and not _is_loopback(req.remote_addr):
        return jsonify({"error": "Remote admin access requires AIRSEVA_ADMIN_TOKEN"}), 403

    return None


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by (bucket, client_key)."""

    def __init__(self, max_buckets: int = 2048):
        self._lock = threading.Lock()
        self._hits: Dict[Tuple[str, str], Deque[float]] = {}
        self._max_buckets = max_buckets

    def check(self, bucket: str, client_key: str, limit: int, window_seconds: float) -> Tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - window_seconds
        key = (bucket, client_key or "unknown")
        with self._lock:
            if len(self._hits) > self._max_buckets:
                # Prune oldest stale keys to keep memory bounded
                stale_keys = [k for k, dq in self._hits.items() if not dq or dq[-1] < cutoff]
                for k in stale_keys:
                    self._hits.pop(k, None)
                if len(self._hits) > self._max_buckets:
                    self._hits.clear()
            dq = self._hits.setdefault(key, deque())
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(1, int(window_seconds - (now - dq[0])))
                return False, retry_after
            dq.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


RATE_LIMITER = SlidingWindowRateLimiter()


def _is_trusted_proxy(remote_addr: str) -> bool:
    """Return True only when AIRSEVA_TRUST_PROXY is enabled and peer is an explicitly trusted proxy IP."""
    if os.environ.get("AIRSEVA_TRUST_PROXY", "").strip().lower() not in ("1", "true", "yes"):
        return False
    raw_allow = os.environ.get("AIRSEVA_TRUSTED_PROXIES", "127.0.0.1,::1")
    try:
        peer = ipaddress.ip_address(remote_addr)
    except ValueError:
        return False
    for entry in raw_allow.split(","):
        token = entry.strip()
        if not token:
            continue
        try:
            if "/" in token:
                if peer in ipaddress.ip_network(token, strict=False):
                    return True
            elif peer == ipaddress.ip_address(token):
                return True
        except ValueError:
            continue
    return False


def get_client_ip(req: Request) -> str:
    """
    Resolve client IP safely without trusting spoofable X-Forwarded-For headers.
    Uses direct `req.remote_addr` unless AIRSEVA_TRUST_PROXY=1 AND the immediate peer
    matches AIRSEVA_TRUSTED_PROXIES (default loopback 127.0.0.1,::1). When trusted,
    extracts the client hop strictly from the right using AIRSEVA_TRUSTED_PROXY_HOPS (default 1).
    """
    remote_addr = (req.remote_addr or "").strip() or "local"
    if not _is_trusted_proxy(remote_addr):
        return remote_addr
    xff = req.headers.get("X-Forwarded-For", "").strip()
    if not xff:
        return remote_addr
    try:
        hops = max(1, int(os.environ.get("AIRSEVA_TRUSTED_PROXY_HOPS", "1").strip()))
    except ValueError:
        hops = 1
    parts = [p.strip() for p in xff.split(",") if p.strip()]
    if len(parts) < hops:
        return remote_addr
    candidate = parts[-hops]
    try:
        return str(ipaddress.ip_address(candidate))
    except ValueError:
        return remote_addr


def enforce_rate_limit(req: Request, bucket: str, limit: int, window_seconds: float = 60.0, app_config: Optional[Dict[str, Any]] = None):
    """Apply sliding-window limit unless running unit tests (unless explicitly enabled via AIRSEVA_ENFORCE_RATELIMIT_IN_TEST)."""
    if app_config and app_config.get("TESTING") and os.environ.get("AIRSEVA_ENFORCE_RATELIMIT_IN_TEST") != "1":
        return None
    client_ip = get_client_ip(req)
    allowed, retry_after = RATE_LIMITER.check(bucket, client_ip, limit, window_seconds)
    if not allowed:
        resp = jsonify({"error": "Rate limit exceeded; please retry shortly.", "retry_after_seconds": retry_after})
        resp.status_code = 429
        resp.headers["Retry-After"] = str(retry_after)
        return resp
    return None


def safe_resolve_under(base_dir: str, rel_path: str) -> Optional[str]:
    """Confine a relative path strictly inside base_dir (blocks traversal and symlink escapes)."""
    base_real = os.path.realpath(base_dir)
    cand_real = os.path.realpath(os.path.join(base_real, rel_path))
    if not cand_real.startswith(base_real + os.sep):
        return None
    return cand_real
