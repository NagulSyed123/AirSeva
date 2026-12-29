"""
Phase 9 Functional Enhancement, Scientific Integrity, Security & Accessibility Tests.
Runs completely against isolated temp SQLite databases and mocked external HTTP calls.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from unittest.mock import patch

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from app import app, location_svc
from src.advisory import HEALTH_PROFILES, OUTDOOR_ACTIVITIES, build_personalized_advisory, reconcile_decision_level
from src.database import AirSevaDatabase
from src.forecast_service import (
    build_activity_ics,
    compute_lower_risk_time_windows,
    evaluate_watchlist_alerts,
)
from src.security import RATE_LIMITER, verify_admin_post
from src.weather_fetcher import clear_telemetry_cache


@pytest.fixture
def p9_client(tmp_path, monkeypatch):
    import app as app_mod
    from src.v3_monitoring import V3VerificationMonitor

    clear_telemetry_cache()
    RATE_LIMITER.reset()
    db_path = str(tmp_path / "p9_airseva.db")
    test_db = AirSevaDatabase(db_path)
    test_db.sync_locations(location_svc.registry)
    test_mon = V3VerificationMonitor(db_path=db_path)

    monkeypatch.setattr(app_mod, "db", test_db)
    monkeypatch.setattr(app_mod, "v3_monitor", test_mon)
    monkeypatch.setattr("src.v38_api_cache.OPS_CACHE_DB", tmp_path / "p9_ops_cache.sqlite")
    monkeypatch.setattr("src.v34_cpcb_realtime.DATABASE_PATH", tmp_path / "p9_rt_cpcb.sqlite")
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client, test_db


def test_p9_advisory_profiles_activities_and_no_fake_pm25():
    assert "pregnant" in HEALTH_PROFILES
    assert "school_activities" in OUTDOOR_ACTIVITIES

    # Uncertainty boundary crossing across AQI 200 triggers protective note & flag
    rec = reconcile_decision_level(
        predicted_aqi=185.0,
        predicted_risk_tier=1,
        high_risk_prob=0.12,
        upper_interval_aqi=225.0,
        lower_interval_aqi=145.0,
        health_profile="pregnant",
        activity="school_activities",
        duration_minutes=45,
        intensity="moderate",
    )
    assert rec["uncertainty_crosses_threshold"] is True
    assert 200 in rec["crossed_thresholds"]
    assert rec["action_label"] in ("Reduce exposure or modify activity", "Prefer indoor activity")
    assert rec["source_reliability"] == "reliable_ground"
    assert rec["aqi_severity_band"] == "Moderate"

    # Never invent PM2.5 as dominant pollutant when pollutant data is missing
    adv = build_personalized_advisory(
        location_label="Delhi, Delhi",
        predicted_aqi=170.0,
        predicted_risk_tier=1,
        high_risk_prob=0.05,
        prediction_interval={"low": 140.0, "high": 210.0, "half_width": 35.0, "coverage_pct": 80},
        pollutant_info={"dominant_pollutant": None, "concentrations": {}, "basis": "missing breakdown"},
        health_profile="pregnant",
        activity="walking",
        duration_minutes=30,
        reliability_status="modeled_cams_calibrated",
    )
    assert adv["dominant_pollutant_known"] is False
    assert "PM2.5" not in adv["pollutant_explanation"]
    assert adv["source_reliability"] == "modeled_proxy"
    assert adv["uncertainty_note"] is not None
    assert len(adv["activity_alternatives"]) >= 1


def test_p9_unified_forecast_and_honest_three_windows(p9_client):
    client, _ = p9_client
    u = client.get("/api/forecast/unified?city=Delhi&mode=replay&health_profile=pregnant&activity=school_activities&intensity=vigorous")
    assert u.status_code == 200
    j = u.get_json()
    for field in (
        "city", "state", "observation_date", "target_date", "forecast_issued_at",
        "forecast_horizon", "current_observed_aqi", "predicted_aqi", "cpcb_category",
        "expected_aqi_change", "model_version", "data_source", "data_freshness",
        "feature_availability", "data_reliability", "prediction_interval", "provenance",
        "general_advisory", "sensitive_advisory", "advisory", "pollutant_details",
        "lower_risk_windows", "service_window_availability",
    ):
        assert field in j, f"Missing unified field: {field}"

    # Heuristic Day +2..+7 outlooks MUST NOT masquerade as validated ML predictions
    assert j["weekly_forecasts"][0]["validated_enabled"] is True
    for w in j["weekly_forecasts"][1:]:
        assert w["validated_enabled"] is False
        assert w["is_heuristic_outlook"] is True

    # Replay has no hourly forecast -> honestly marked unavailable (no invented curves)
    assert j["lower_risk_windows"]["available"] is False
    assert j["lower_risk_windows"]["status"] == "unavailable"

    # Morning & Midday endpoints NEVER mislabel 23:00 output as V3.9_0600_Clean / V3.9_1200_Clean execution
    m = client.get("/api/forecast/morning?city=Delhi&mode=replay")
    assert m.status_code == 200
    jm = m.get_json()
    assert jm["service_window"] == "06:00_IST_same_day"
    assert jm["model_executed"] is False
    assert "NOT executed" in jm["model_version"]
    assert jm["reference_next_day_forecast"]["service_window"] == "23:00_IST_next_day"

    md = client.get("/api/forecast/intraday?city=Delhi&mode=replay")
    assert md.status_code == 200
    jmd = md.get_json()
    assert jmd["service_window"] == "12:00_IST_intraday"
    assert jmd["model_executed"] is False
    assert "NOT executed" in jmd["model_version"]


def test_p9_hourly_windows_ics_alerts_and_immutable_revisions(p9_client):
    client, test_db = p9_client

    # Hourly modeled windows from genuine Open-Meteo structure
    hrs = []
    for h in range(6, 22):
        pm25 = 95.0 if h < 12 else (45.0 if h < 17 else 75.0)
        hrs.append({"time": f"2026-12-25T{h:02d}:00", "date": "2026-12-25", "hour": h, "PM2.5": pm25, "PM10": pm25 * 1.6, "O3": 60.0 if 12 <= h < 17 else 25.0, "NO2": 28.0, "SO2": 10.0, "CO": 0.6})
    win = compute_lower_risk_time_windows(hrs, "2026-12-25")
    assert win["available"] is True
    assert win["status"] == "modeled_hourly_cams_proxy"
    assert win["recommended_window_key"] == "afternoon"

    # RFC-5545 .ics export includes recheck reminder
    ics = build_activity_ics("Delhi", "2026-12-25", "Walking", 45, "GO WITH CAUTION", "Proceed with appropriate precautions", 160.0, "V3.8.1_2300_Clean")
    assert "BEGIN:VCALENDAR" in ics and "BEGIN:VALARM" in ics and "Recheck AirSeva" in ics
    resp_ics = client.get("/api/calendar/export.ics?city=Delhi&date=2026-12-25&mode=replay&activity=walking&duration=45")
    assert resp_ics.status_code == 200 and resp_ics.mimetype == "text/calendar"

    # Watchlist alerts emit deduplication keys & respect profile threshold
    alerts = evaluate_watchlist_alerts(
        {
            "Delhi": {"available": True, "aqi": 180.0, "obs_date_ist": "2026-12-24", "source": "ogd", "last_update_ist": "2026-12-24T12:00:00+05:30", "forecast": {"target_date": "2026-12-25", "predicted_aqi": 255.0, "source_tier": "rt_hybrid"}},
            "Kochi": {"available": False, "aqi": None, "obs_date_ist": None, "source": "none", "last_update_ist": None, "forecast": None},
        },
        health_profile="asthma",
    )
    types = {a["type"] for a in alerts}
    assert {"category_deterioration", "significant_change", "profile_threshold_crossing", "stale_or_unavailable"}.issubset(types)
    assert all(a.get("dedup_key") for a in alerts)

    # Immutable append-only revision history (never overwrites original issuance!)
    ok1 = test_db.log_forecast_revision({"city": "Delhi", "target_date": "2026-12-25", "service_window": "23:00_IST_next_day", "model_version": "V3.8.1", "issued_at_utc": "2026-12-24T10:00:00+00:00", "predicted_aqi": 210.0, "interval_low": 185.0, "interval_high": 235.0, "data_source": "rt_hybrid"})
    ok_dup = test_db.log_forecast_revision({"city": "Delhi", "target_date": "2026-12-25", "service_window": "23:00_IST_next_day", "model_version": "V3.8.1", "issued_at_utc": "2026-12-24T10:00:00+00:00", "predicted_aqi": 999.0, "interval_low": 0.0, "interval_high": 500.0, "data_source": "rt_hybrid"})
    ok2 = test_db.log_forecast_revision({"city": "Delhi", "target_date": "2026-12-25", "service_window": "23:00_IST_next_day", "model_version": "V3.8.1", "issued_at_utc": "2026-12-24T17:30:00+00:00", "predicted_aqi": 240.0, "interval_low": 215.0, "interval_high": 265.0, "data_source": "rt_hybrid"})
    assert ok1 is True and ok_dup is False and ok2 is True
    revs = client.get("/api/forecasts/revisions?city=Delhi&target_date=2026-12-25").get_json()["revisions"]
    assert len(revs) == 2 and revs[0]["predicted_aqi"] == 210.0 and revs[1]["predicted_aqi"] == 240.0


def test_p9_reliability_activity_alerts_i18n_and_a11y(p9_client):
    client, _ = p9_client

    assert client.get("/reliability").status_code == 200
    rel = client.get("/api/data/reliability").get_json()
    assert len(rel["data_sources"]) >= 6
    assert rel["window_feature_contracts"]["06:00_IST_same_day"]["execution_status"] != "operational"

    plan = client.get("/api/activity/plan?city=Delhi&mode=replay&health_profile=pregnant&activity=school_activities&duration=40&intensity=moderate")
    assert plan.status_code == 200
    pj = plan.get_json()
    assert pj["plan_advisory"]["action_label"]
    assert len(pj["pollutant_details"]) == 6

    al = client.get("/api/alerts/check?cities=Delhi,Mumbai&health_profile=asthma&mode=replay")
    assert al.status_code == 200 and al.get_json()["background_push_supported"] is False

    for lang in ("en", "hi", "te"):
        ir = client.get(f"/api/i18n/pack?lang={lang}")
        assert ir.status_code == 200 and ir.get_json()["lang"] == lang

    # Only ONE <h1> on /, zero intro overlay splash, dedicated /forecast route live
    home = client.get("/").get_data(as_text=True)
    assert home.count("<h1") == 1
    assert 'id="btn-run-compare"' not in home
    assert 'id="intro-overlay"' not in home
    assert client.get("/forecast").status_code == 200
    assert 'id="av-today-mount"' in home and 'id="av-pred-mount"' in home
    assert 'id="av-today-bar"' in home and 'id="av-pred-bar"' in home
    av_js = open(os.path.join(PROJECT_ROOT, "static", "js", "risk_avatar.js"), "r", encoding="utf-8").read()
    av_code = "\n".join(ln for ln in av_js.splitlines() if not ln.lstrip().startswith(("*", "//", "/*")))
    assert "of 0–500 AQI scale" in av_code and "innerHTML" not in av_code and "lung damage" not in av_code.lower()
    intro_js = open(os.path.join(PROJECT_ROOT, "static", "js", "intro3d.js"), "r", encoding="utf-8").read()
    assert 'setAttribute("inert"' in intro_js and 'e.key === "Tab"' in intro_js


def test_p9_security_fail_closed_in_prod_and_rate_limiter(monkeypatch):
    monkeypatch.delenv("AIRSEVA_ADMIN_TOKEN", raising=False)
    monkeypatch.setenv("AIRSEVA_ENV", "production")
    RATE_LIMITER.reset()
    app.config["TESTING"] = False
    try:
        with app.test_request_context("/api/monitoring/reconcile", method="POST", environ_overrides={"REMOTE_ADDR": "203.0.113.9"}):
            from flask import request
            res = verify_admin_post(request, app.config)
            assert res is not None and res[1] == 503
        # Rate limiter returns 429 once limit exceeded
        monkeypatch.setenv("AIRSEVA_ENFORCE_RATELIMIT_IN_TEST", "1")
        with app.test_client() as c:
            codes = [c.get("/api/i18n/pack?lang=en").status_code for _ in range(95)]
            assert 429 in codes
    finally:
        app.config["TESTING"] = True
        RATE_LIMITER.reset()


def test_p9_xff_spoofing_and_stateless_post_csrf(monkeypatch):
    from flask import request
    from src.security import get_client_ip

    RATE_LIMITER.reset()
    # F-04: Untrusted default ignores spoofed X-Forwarded-For completely
    monkeypatch.delenv("AIRSEVA_TRUST_PROXY", raising=False)
    monkeypatch.setenv("AIRSEVA_ENFORCE_RATELIMIT_IN_TEST", "1")
    with app.test_request_context(
        "/api/i18n/pack?lang=en",
        headers={"X-Forwarded-For": "198.51.100.10"},
        environ_overrides={"REMOTE_ADDR": "203.0.113.5"},
    ):
        assert get_client_ip(request) == "203.0.113.5"

    # Rotating spoofed X-Forwarded-For must NOT bypass rate limiter when proxy trust is off
    with app.test_client() as c:
        codes = [
            c.get(
                "/api/i18n/pack?lang=en",
                headers={"X-Forwarded-For": f"198.51.100.{i % 250}"},
                environ_overrides={"REMOTE_ADDR": "203.0.113.42"},
            ).status_code
            for i in range(95)
        ]
        assert 429 in codes
    RATE_LIMITER.reset()

    # Trusted proxy mode extracts rightmost untrusted hop, ignoring spoofed leftmost value
    monkeypatch.setenv("AIRSEVA_TRUST_PROXY", "1")
    monkeypatch.setenv("AIRSEVA_TRUSTED_PROXIES", "127.0.0.1,::1")
    monkeypatch.setenv("AIRSEVA_TRUSTED_PROXY_HOPS", "1")
    with app.test_request_context(
        "/api/i18n/pack?lang=en",
        headers={"X-Forwarded-For": "9.9.9.9, 198.51.100.77"},
        environ_overrides={"REMOTE_ADDR": "127.0.0.1"},
    ):
        assert get_client_ip(request) == "198.51.100.77"
    # Even with AIRSEVA_TRUST_PROXY=1, an untrusted peer cannot spoof X-Forwarded-For
    with app.test_request_context(
        "/api/i18n/pack?lang=en",
        headers={"X-Forwarded-For": "9.9.9.9"},
        environ_overrides={"REMOTE_ADDR": "203.0.113.99"},
    ):
        assert get_client_ip(request) == "203.0.113.99"

    # F-05: Cross-origin POST rejected on /api/advisory and /api/activity/plan; same-origin & GET preserved
    monkeypatch.delenv("AIRSEVA_ENFORCE_RATELIMIT_IN_TEST", raising=False)
    with app.test_client() as c:
        r_adv_x = c.post(
            "/api/advisory",
            json={"city": "Delhi", "mode": "replay"},
            headers={"Origin": "https://evil.example"},
        )
        assert r_adv_x.status_code == 403
        r_plan_x = c.post(
            "/api/activity/plan",
            json={"city": "Delhi", "mode": "replay"},
            headers={"Origin": "https://evil.example"},
        )
        assert r_plan_x.status_code == 403
        r_adv_ok = c.post(
            "/api/advisory",
            json={"city": "Delhi", "mode": "replay"},
            headers={"Origin": "http://localhost"},
        )
        assert r_adv_ok.status_code in (200, 404, 503) and r_adv_ok.status_code != 403
        r_plan_get = c.get("/api/activity/plan?city=Delhi&mode=replay")
        assert r_plan_get.status_code in (200, 404, 503) and r_plan_get.status_code != 403


def test_p9_frozen_model_checksums_unchanged():
    snap_path = os.environ.get("AIRSEVA_BASELINE_CHECKSUMS", "")
    if not snap_path or not os.path.exists(snap_path):
        pytest.skip("Set AIRSEVA_BASELINE_CHECKSUMS to verify frozen artifact SHA-256 baseline")
    from tests._baseline_check import assert_baseline_checksums_with_db_forensics
    assert_baseline_checksums_with_db_forensics(PROJECT_ROOT, snap_path)
