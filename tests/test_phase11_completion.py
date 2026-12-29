"""
AirSeva Phase 11 Completion Tests:
- Unified Environmental & Health Advisory (combined pollution + weather hazards)
- Missing / stale weather never treated as favorable
- Monthly Calendar weather badges & activity filter
- Standardized provenance schema across ALL major endpoints
- Idempotent duplicate prevention preserving legitimate forecast revisions (temp DB only!)
- Prospective verification rules (<16h/day refused)
- Zero fabricated data / zero fabricated disease probabilities & frozen ML checksum invariance
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from app import app, location_svc
from src.database import AirSevaDatabase
from src.environmental_intelligence import evaluate_weather_hazards, explain_source_discrepancy
from src.health_intelligence import evaluate_health_intelligence
from src.security import RATE_LIMITER
from src.v3_monitoring import V3VerificationMonitor
from src.weather_fetcher import clear_telemetry_cache

FORBIDDEN_PROB_RE = re.compile(
    r"\b\d+(?:\.\d+)?%\s*(?:chance|risk|probability|likelihood)\s+of\s+(?:asthma|cancer|lung\s+damage|copd|stroke|heart\s+attack|disease)",
    re.I,
)
PROV_KEYS = {
    "data_source", "location", "coordinates", "unit", "observation_timestamp",
    "forecast_issuance_timestamp", "target_date", "retrieval_timestamp",
    "freshness_status", "record_status", "quality_status", "warnings",
}


@pytest.fixture
def comp_client(tmp_path, monkeypatch):
    import app as app_mod

    clear_telemetry_cache()
    RATE_LIMITER.reset()
    db_path = str(tmp_path / "comp_airseva.db")
    test_db = AirSevaDatabase(db_path)
    test_db.sync_locations(location_svc.registry)
    test_mon = V3VerificationMonitor(db_path=db_path)
    monkeypatch.setattr(app_mod, "db", test_db)
    monkeypatch.setattr(app_mod, "v3_monitor", test_mon)
    monkeypatch.setattr("src.v38_api_cache.OPS_CACHE_DB", tmp_path / "comp_ops.sqlite")
    monkeypatch.setattr("src.v34_cpcb_realtime.DATABASE_PATH", tmp_path / "comp_rt.sqlite")
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client, test_mon, db_path


def test_unified_weather_and_pollution_advisory_drivers():
    # Low AQI (45) + Thunderstorm -> weather raises recommendation to prefer_indoor!
    storm_wx = {"available": True, "condition": {"hazard": "thunderstorm", "icon": "thunderstorm"}, "temperature_c": 26.0, "wind_speed_kmh": 28.0}
    r_storm = evaluate_health_intelligence(
        city="Kochi", current_aqi=45.0, predicted_aqi=45.0, interval=None,
        current_dominant_pollutant=None, predicted_dominant_pollutant=None, observed_pollutants={},
        profiles=["healthy_adult"], activity_key="jogging", duration_minutes=30,
        reliability_status="reliable_ground", freshness_status="fresh",
        include_exposure_proxy=False, weather_data=storm_wx,
    )
    assert r_storm["recommendation"]["pollution_tier_code"] == "reasonable"
    assert r_storm["recommendation"]["code"] == "prefer_indoor"
    assert r_storm["recommendation"]["weather_elevated_tier"] is True
    assert r_storm["decision_drivers"]["primary_driver"] == "weather"

    # High AQI (340) + Extreme Heat (46 C) -> combined driver
    heat_wx = {"available": True, "condition": {"hazard": None, "icon": "sun"}, "temp_max_c": 46.2, "feels_like_max_c": 47.0}
    r_comb = evaluate_health_intelligence(
        city="Delhi", current_aqi=340.0, predicted_aqi=340.0, interval=None,
        current_dominant_pollutant="PM2.5", predicted_dominant_pollutant=None, observed_pollutants={"PM2.5": 160.0},
        profiles=["asthma"], activity_key="walking", duration_minutes=30,
        reliability_status="reliable_ground", freshness_status="fresh",
        include_exposure_proxy=False, weather_data=heat_wx,
    )
    assert r_comb["recommendation"]["code"] == "prefer_indoor"
    assert r_comb["decision_drivers"]["primary_driver"] == "combined"

    # Strong wind / dense fog caution for cycling
    fog_wx = {"available": True, "condition": {"hazard": "low_visibility_fog", "icon": "fog"}, "visibility_km": 0.3, "wind_gusts_kmh": 44.0}
    ev_fog = evaluate_weather_hazards(fog_wx, activity_key="cycling")
    assert ev_fog["min_tier_code"] == "reduce_postpone"
    assert {h["kind"] for h in ev_fog["hazards"]} >= {"dense_fog", "strong_wind"}

    # Missing weather NEVER treated as favorable!
    r_miss = evaluate_health_intelligence(
        city="Delhi", current_aqi=60.0, predicted_aqi=60.0, interval=None,
        current_dominant_pollutant=None, predicted_dominant_pollutant=None, observed_pollutants={},
        profiles=["healthy_adult"], activity_key="walking", duration_minutes=30,
        reliability_status="reliable_ground", freshness_status="fresh",
        include_exposure_proxy=False, weather_data=None,
    )
    assert r_miss["weather_assessment"]["status"] == "unavailable"
    assert "NOT assumed favorable" in r_miss["decision_drivers"]["weather_reasons"][0]
    assert "weather_unavailable_not_assumed_favorable" in r_miss["provenance_record"]["warnings"]

    # Missing AQI + active severe thunderstorm still warns prefer_indoor
    r_no_aqi_storm = evaluate_health_intelligence(
        city="Mumbai", current_aqi=None, predicted_aqi=None, interval=None,
        current_dominant_pollutant=None, predicted_dominant_pollutant=None, observed_pollutants={},
        profiles=["healthy_adult"], activity_key="walking", duration_minutes=20,
        reliability_status="unavailable", freshness_status="unknown",
        include_exposure_proxy=False, weather_data=storm_wx,
    )
    assert r_no_aqi_storm["recommendation"]["code"] == "prefer_indoor"
    assert not FORBIDDEN_PROB_RE.search(json.dumps(r_comb))


def test_standardized_provenance_and_calendar_activity_ui(comp_client):
    client, _, _ = comp_client

    # Replay mode provenance consistency across endpoints
    def _chk_prov(rec):
        assert isinstance(rec, dict) and PROV_KEYS.issubset(rec.keys()), f"Missing provenance keys: {PROV_KEYS - set((rec or {}).keys())}"

    _chk_prov(client.get("/api/aqi/current?city=Delhi&mode=replay").get_json()["aqi_provenance"])
    _chk_prov(client.get("/api/forecast/unified?city=Delhi&mode=replay").get_json()["provenance_record"])
    _chk_prov(client.get("/api/map/snapshot?mode=replay").get_json()["source_provenance"])
    cal = client.get("/api/calendar?city=Delhi&year=2026&month=10&mode=replay").get_json()
    _chk_prov(cal["provenance_record"])
    # Distant future month MUST NOT invent daily weather badges or AQI
    fut = client.get("/api/calendar?city=Delhi&year=2028&month=7&mode=replay").get_json()
    fut_cells = [c for wk in fut["weeks"] for c in wk if c.get("in_month")]
    assert all("weather_badge" not in c for c in fut_cells)

    an = client.get("/api/analytics/compare?cities=Delhi,Mumbai&mode=replay&days=30").get_json()
    assert len(an["cities"]) >= 2
    _chk_prov(an["cities"][0]["provenance_record"])

    pb = client.get("/api/map/playback/frame?date=2026-10-15").get_json()
    _chk_prov(pb["provenance_record"])

    ha = client.post("/api/health/assess", json={"city": "Delhi", "mode": "replay", "profiles": ["asthma"]}).get_json()
    _chk_prov(ha["provenance_record"])
    assert ha["weather_assessment"]["status"] == "unavailable"

    # Discrepancy helper explains legitimately differing sources cleanly
    msg = explain_source_discrepancy(294.3, "cams_proxy", 366.0, "data_gov_in", "10:00 IST")
    assert "71.7" in msg and "spatial resolution" in msg

    # Calendar HTML & Health HTML contain new controls and zero inline styles
    for route, markers in (
        ("/planner", ("data-cal-act=", 'id="pl-rec-filter"', 'id="pi-provenance"')),
        ("/health-intelligence", ('id="hi-primary-driver"', 'id="hi-drv-wx"', 'id="hi-drv-poll"')),
    ):
        html = client.get(route).get_data(as_text=True)
        for m in markers:
            assert m in html, f"Missing marker {m} in {route}"
        assert 'style="' not in html

    # Static JS hygiene: zero innerHTML / .style. in modified scripts
    for rel in ("static/js/planner.js", "static/js/health_360.js"):
        src = open(os.path.join(PROJECT_ROOT, rel), "r", encoding="utf-8").read()
        code = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("//", "*", "/*")))
        assert "innerHTML" not in code and ".style." not in code


def test_idempotent_duplicate_prevention_and_prospective_rules(comp_client):
    _, mon, db_path = comp_client

    # Identical repeated prediction creates ONLY 1 row (no random UUID bloat!)
    p1 = mon.log_prediction(
        city="Delhi", forecast_date="2026-12-26", horizon=1,
        model_version="V3.9_RT", source_tier="rt_cpcb+cams",
        reliability_status="reliable", predicted_aqi=312.44,
        lower_bound=260.0, upper_bound=365.0,
    )
    p2 = mon.log_prediction(
        city="Delhi", forecast_date="2026-12-26", horizon=1,
        model_version="V3.9_RT", source_tier="rt_cpcb+cams",
        reliability_status="reliable", predicted_aqi=312.42,  # rounds to same 312.4
        lower_bound=260.0, upper_bound=365.0,
    )
    # Genuine revision (different rounded predicted_aqi) MUST be preserved as row 2!
    p3 = mon.log_prediction(
        city="Delhi", forecast_date="2026-12-26", horizon=1,
        model_version="V3.9_RT", source_tier="rt_cpcb+cams",
        reliability_status="reliable", predicted_aqi=329.8,
        lower_bound=275.0, upper_bound=385.0,
    )
    assert p1 == p2 and p1 != p3
    con = sqlite3.connect(db_path)
    cnt = con.execute("SELECT COUNT(*) FROM v3_predictions").fetchone()[0]
    assert cnt == 2

    # Incomplete (<16h/day) OGD hourly records MUST NOT be accepted as verified prospective ground truth
    con.execute("""
        CREATE TABLE IF NOT EXISTS v39_cpcb_hourly_store (
            city TEXT, obs_date_ist TEXT, obs_hour_ist INTEGER, cpcb_aqi REAL
        )
    """)
    for hr in (9, 10, 11):  # only 3 hours (< 16 minimum!)
        con.execute("INSERT INTO v39_cpcb_hourly_store VALUES ('Delhi', '2026-12-23', ?, 350.0)", (hr,))
    con.commit()
    con.close()

    ogd_actuals = mon._load_combined_ground_actuals()
    if ogd_actuals is not None and not ogd_actuals.empty:
        row_23 = ogd_actuals[(ogd_actuals["City"] == "Delhi") & (ogd_actuals["Date"] == "2026-12-23")]
        assert row_23.empty, "Must NOT verify prospective forecast using <16h/day incomplete observations!"


def test_completion_frozen_checksums_intact():
    snap_path = os.environ.get("AIRSEVA_BASELINE_CHECKSUMS", "")
    if not snap_path or not os.path.exists(snap_path):
        pytest.skip("Set AIRSEVA_BASELINE_CHECKSUMS to verify frozen artifact SHA-256 baseline")
    from tests._baseline_check import assert_baseline_checksums_with_db_forensics
    assert_baseline_checksums_with_db_forensics(PROJECT_ROOT, snap_path)
