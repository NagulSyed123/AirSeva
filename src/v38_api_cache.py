"""
AirSeva V3.8 — Persistent Quota-Aware API Cache & Rate-Limit Backoff Engine.

Resolves Open-Meteo `429 Too Many Requests` and transient API failures cleanly using:
  1. SQLite persistent response cache (`data/ops_cache/api_cache.sqlite`) across worker restarts.
  2. Provider-specific freshness TTLs (forecast: 30m, CAMS: 60m, SILAM: 180m, historical: 30d).
  3. Per-host cooldown persistence & exponential backoff when `HTTP 429` / Minutely quota triggers,
     serving bounded stale-while-rate-limited cache (up to 24h) cleanly labeled with `cache_stale=True`
     rather than spamming upstream APIs or silently failing.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OPS_CACHE_DB = PROJECT_ROOT / "data" / "ops_cache" / "api_cache.sqlite"
_DB_LOCK = threading.Lock()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def init_ops_api_cache(db_path: Path = OPS_CACHE_DB) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with _DB_LOCK, sqlite3.connect(str(db_path), timeout=15) as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS api_response_cache (
                cache_key TEXT PRIMARY KEY,
                host TEXT NOT NULL,
                endpoint_kind TEXT NOT NULL,
                city TEXT,
                fetched_at_utc TEXT NOT NULL,
                expires_at_utc TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS host_rate_limit_state (
                host TEXT PRIMARY KEY,
                blocked_until_utc TEXT NOT NULL,
                backoff_seconds INTEGER NOT NULL,
                last_http_code INTEGER,
                last_error TEXT,
                updated_at_utc TEXT NOT NULL
            )
            """
        )


def _host_cooldown_active(host: str, db_path: Path) -> Optional[Tuple[str, int]]:
    now_iso = _utc_now().isoformat(timespec="seconds")
    with _DB_LOCK, sqlite3.connect(str(db_path), timeout=15) as con:
        row = con.execute(
            "SELECT blocked_until_utc, backoff_seconds FROM host_rate_limit_state WHERE host = ?",
            (host,),
        ).fetchone()
    if row and str(row[0]) > now_iso:
        return str(row[0]), int(row[1])
    return None


def _record_host_rate_limit(host: str, http_code: int, err_msg: str, db_path: Path) -> int:
    with _DB_LOCK, sqlite3.connect(str(db_path), timeout=15) as con:
        row = con.execute(
            "SELECT backoff_seconds FROM host_rate_limit_state WHERE host = ?",
            (host,),
        ).fetchone()
        prev = int(row[0]) if row else 32
        nxt = min(1800, max(65, prev * 2)) if http_code == 429 else min(300, max(30, prev))
        now = _utc_now()
        blocked = (now + timedelta(seconds=nxt)).isoformat(timespec="seconds")
        con.execute(
            """
            INSERT INTO host_rate_limit_state (host, blocked_until_utc, backoff_seconds, last_http_code, last_error, updated_at_utc)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(host) DO UPDATE SET
                blocked_until_utc = excluded.blocked_until_utc,
                backoff_seconds = excluded.backoff_seconds,
                last_http_code = excluded.last_http_code,
                last_error = excluded.last_error,
                updated_at_utc = excluded.updated_at_utc
            """,
            (host, blocked, nxt, http_code, err_msg[:300], now.isoformat(timespec="seconds")),
        )
    return nxt


def _clear_host_cooldown(host: str, db_path: Path) -> None:
    with _DB_LOCK, sqlite3.connect(str(db_path), timeout=15) as con:
        con.execute("DELETE FROM host_rate_limit_state WHERE host = ?", (host,))


def cached_fetch_json(
    cache_key: str,
    host: str,
    endpoint_kind: str,
    fetch_fn: Callable[[], Any],
    ttl_seconds: int = 1800,
    stale_fallback_seconds: int = 86400,
    city: Optional[str] = None,
    db_path: Path = OPS_CACHE_DB,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Quota-aware persistent JSON fetcher returning `(payload, cache_meta)`.
    Respects active host rate-limit cooldowns and falls back cleanly to recent cached payloads.
    """
    init_ops_api_cache(db_path)
    now = _utc_now()
    now_iso = now.isoformat(timespec="seconds")

    with _DB_LOCK, sqlite3.connect(str(db_path), timeout=15) as con:
        row = con.execute(
            "SELECT fetched_at_utc, expires_at_utc, payload_json FROM api_response_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()

    stale_payload = None
    stale_age_sec = None
    if row is not None:
        fetched_iso, exp_iso, p_json = row
        try:
            fetched_dt = datetime.fromisoformat(str(fetched_iso))
            stale_age_sec = max(0, int((now - fetched_dt).total_seconds()))
        except Exception:
            stale_age_sec = 0
        if str(exp_iso) > now_iso:
            return json.loads(p_json), {
                "cache_hit": True,
                "cache_stale": False,
                "cache_age_seconds": stale_age_sec,
                "host": host,
                "endpoint_kind": endpoint_kind,
            }
        if stale_age_sec is not None and stale_age_sec <= stale_fallback_seconds:
            stale_payload = json.loads(p_json)

    cd = _host_cooldown_active(host, db_path)
    if cd is not None:
        if stale_payload is not None:
            return stale_payload, {
                "cache_hit": True,
                "cache_stale": True,
                "cache_age_seconds": stale_age_sec,
                "host": host,
                "endpoint_kind": endpoint_kind,
                "cooldown_until_utc": cd[0],
                "reason": "host_rate_limit_cooldown_stale_served",
            }
        raise RuntimeError(f"Host {host} in rate-limit cooldown until {cd[0]} (backoff={cd[1]}s) and no stale cache.")

    t0 = time.monotonic()
    try:
        data = fetch_fn()
        _clear_host_cooldown(host, db_path)
        exp_iso = (now + timedelta(seconds=ttl_seconds)).isoformat(timespec="seconds")
        with _DB_LOCK, sqlite3.connect(str(db_path), timeout=15) as con:
            con.execute(
                """
                INSERT INTO api_response_cache (cache_key, host, endpoint_kind, city, fetched_at_utc, expires_at_utc, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    host = excluded.host,
                    endpoint_kind = excluded.endpoint_kind,
                    city = excluded.city,
                    fetched_at_utc = excluded.fetched_at_utc,
                    expires_at_utc = excluded.expires_at_utc,
                    payload_json = excluded.payload_json
                """,
                (cache_key, host, endpoint_kind, city, now_iso, exp_iso, json.dumps(data)),
            )
        return data, {
            "cache_hit": False,
            "cache_stale": False,
            "cache_age_seconds": 0,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "host": host,
            "endpoint_kind": endpoint_kind,
        }
    except urllib.error.HTTPError as exc:
        code = int(getattr(exc, "code", 500) or 500)
        _record_host_rate_limit(host, code, str(exc), db_path)
        if stale_payload is not None:
            return stale_payload, {
                "cache_hit": True,
                "cache_stale": True,
                "cache_age_seconds": stale_age_sec,
                "host": host,
                "endpoint_kind": endpoint_kind,
                "http_error": code,
                "reason": "upstream_http_error_stale_served",
            }
        raise
    except Exception as exc:
        msg = str(exc)
        code = 429 if "429" in msg else 503
        _record_host_rate_limit(host, code, msg, db_path)
        if stale_payload is not None:
            return stale_payload, {
                "cache_hit": True,
                "cache_stale": True,
                "cache_age_seconds": stale_age_sec,
                "host": host,
                "endpoint_kind": endpoint_kind,
                "http_error": code,
                "reason": "upstream_error_stale_served",
            }
        raise


def get_api_cache_status(db_path: Path = OPS_CACHE_DB) -> Dict[str, Any]:
    init_ops_api_cache(db_path)
    with _DB_LOCK, sqlite3.connect(str(db_path), timeout=15) as con:
        rows = con.execute(
            "SELECT endpoint_kind, COUNT(*), MAX(fetched_at_utc) FROM api_response_cache GROUP BY endpoint_kind"
        ).fetchall()
        cds = con.execute(
            "SELECT host, blocked_until_utc, backoff_seconds, last_http_code FROM host_rate_limit_state"
        ).fetchall()
    return {
        "cache_db": str(db_path),
        "cached_entries_by_kind": {str(r[0]): {"count": int(r[1]), "latest_utc": str(r[2])} for r in rows},
        "active_host_cooldowns": [
            {"host": str(c[0]), "blocked_until_utc": str(c[1]), "backoff_sec": int(c[2]), "last_http": c[3]}
            for c in cds
        ],
    }
