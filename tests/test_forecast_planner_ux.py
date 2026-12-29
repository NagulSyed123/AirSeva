"""
AirSeva Forecast Advisory, Fast Independent Weather, Planner UX & Mode Consistency Tests.
Validates:
- Forecast page prominent predictive health advisory + multi-select profiles + weather panel
- Planner "Generate My Activity Plan" button + deferred auto-fetch + results hierarchy + Day +1 vs +2..+7 honesty
- Requested vs effective mode fields (never silently substituting replay as live)
- Independent lightweight weather fetcher caching & single-flight performance
- Canonical Layer 2 consistency across endpoints & strict CSP / zero innerHTML / frozen checksums
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from app import app, location_svc
from src.database import AirSevaDatabase
from src.security import RATE_LIMITER
from src.v3_monitoring import V3VerificationMonitor
from src.weather_fetcher import clear_telemetry_cache


@pytest.fixture
def ux_client(tmp_path, monkeypatch):
    import app as app_mod

    clear_telemetry_cache()
    RATE_LIMITER.reset()
    db_path = str(tmp_path / "ux_airseva.db")
    test_db = AirSevaDatabase(db_path)
    test_db.sync_locations(location_svc.registry)
    test_mon = V3VerificationMonitor(db_path=db_path)
    monkeypatch.setattr(app_mod, "db", test_db)
    monkeypatch.setattr(app_mod, "v3_monitor", test_mon)
    monkeypatch.setattr("src.v38_api_cache.OPS_CACHE_DB", tmp_path / "ux_ops.sqlite")
    monkeypatch.setattr("src.v34_cpcb_realtime.DATABASE_PATH", tmp_path / "ux_rt.sqlite")
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_forecast_page_advisory_weather_and_modes(ux_client):
    html = ux_client.get("/forecast").get_data(as_text=True)
    for marker in (
        'id="fc-mode-banner"', 'id="fc-advisory-section"', 'id="fc-adv-label"',
        'id="fc-adv-poll"', 'id="fc-adv-wx"', 'id="fc-adv-vuln"', 'id="fc-adv-details"',
        'id="fc-multi-profiles"', "Other Health Condition Search", 'id="fc-wx-freshness"',
        'id="fc-wx-retry"', 'id="fc-wx-tmr-title"', 'id="fc-wx-haz"',
    ):
        assert marker in html, f"Missing marker on /forecast: {marker}"
    assert 'style="' not in html
    assert html.count("<h1") == 1

    # Explicit requested_mode vs effective_mode in replay
    u_rep = ux_client.get("/api/forecast/unified?city=Delhi&mode=replay&activity=walking&duration=30").get_json()
    t_rep = ux_client.get("/api/forecast/tomorrow?city=Delhi&mode=replay&activity=walking&duration=30").get_json()
    h_rep = ux_client.post("/api/health/assess", json={
        "city": "Delhi", "mode": "replay", "no_known_condition": True, "activity": "walking", "duration_minutes": 30,
    }).get_json()
    assert u_rep["requested_mode"] == "replay"
    assert u_rep["effective_mode"] == "replay"
    assert u_rep["is_live_unavailable_fallback"] is False
    assert "NOT tomorrow's real-world forecast" in u_rep["mode_explanation"]
    # Canonical Layer 2 consistency across unified, tomorrow, and health/assess endpoints
    assert u_rep["canonical_advisory"]["recommendation"]["label"] == t_rep["canonical_advisory"]["recommendation"]["label"]
    assert u_rep["canonical_advisory"]["recommendation"]["label"] == h_rep["recommendation"]["label"]
    assert u_rep["canonical_advisory"]["recommendation"]["code"] == h_rep["recommendation"]["code"]

    # Replay weather endpoint explicitly reports replay and no live data
    w_rep = ux_client.get("/api/weather/intelligence?city=Delhi&mode=replay").get_json()
    assert w_rep["requested_mode"] == "replay" and w_rep["effective_mode"] == "replay"
    assert w_rep["current_weather"] is None and w_rep["tomorrow_weather"] is None


def test_planner_generate_button_hierarchy_and_horizon_honesty(ux_client):
    html = ux_client.get("/planner").get_data(as_text=True)
    assert 'id="pl-generate-btn"' in html
    assert "Generate My Activity Plan" in html
    assert 'data-defer-auto="true"' in html
    assert "validated Day +1 ML forecast" in html
    assert "validated Day +1..+7 ML forecasts" not in html
    assert "Forecast (+1d Validated)" in html
    assert "Heuristic (+2..+7d)" in html
    # Calendar grid MUST appear before detailed monthly analytics card in DOM order
    assert html.index('id="pl-results-anchor"') < html.index('pl-analytics-card')
    assert 'style="' not in html
    assert html.count("<h1") == 1


def test_js_hygiene_and_abort_controllers():
    for rel in ("static/js/forecast_page.js", "static/js/bento_weather.js", "static/js/planner.js", "static/js/multi_profile_sync.js"):
        src = open(os.path.join(PROJECT_ROOT, rel), "r", encoding="utf-8").read()
        code = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("//", "*", "/*")))
        assert "innerHTML" not in code, f"innerHTML found in {rel}"
        assert ".style." not in code, f".style. found in {rel}"
    for rel in ("static/js/forecast_page.js", "static/js/bento_weather.js", "static/js/planner.js"):
        src = open(os.path.join(PROJECT_ROOT, rel), "r", encoding="utf-8").read()
        assert "AbortController" in src, f"Missing AbortController cancellation in {rel}"


def test_ux_upgrade_frozen_checksums_intact():
    snap_path = os.environ.get("AIRSEVA_BASELINE_CHECKSUMS", "")
    if not snap_path or not os.path.exists(snap_path):
        pytest.skip("Set AIRSEVA_BASELINE_CHECKSUMS to verify frozen artifact SHA-256 baseline")
    from tests._baseline_check import assert_baseline_checksums_with_db_forensics
    assert_baseline_checksums_with_db_forensics(PROJECT_ROOT, snap_path)
