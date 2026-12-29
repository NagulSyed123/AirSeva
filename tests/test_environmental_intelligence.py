"""
AirSeva Comprehensive Environmental Data Integrity & Weather Intelligence Tests.
Covers WMO weather code-to-icon mapping, day/night classification, unit conversions,
data quality validation (without silent clipping of extremes, preserving AQI=0),
strict current vs forecast weather separation, Weather x Pollution Relationship Explorer,
hourly weather hazards, replay isolation, strict CSP/no-innerHTML, and frozen ML checksums.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from app import app, location_svc
from src.database import AirSevaDatabase
from src.environmental_intelligence import (
    build_provenance_record,
    build_weather_pollution_relationships,
    classify_wmo_weather,
    extract_weather_intelligence,
    validate_aqi_value,
    validate_coords,
    validate_pollutant_readings,
    validate_weather_record,
)
from src.forecast_service import compute_lower_risk_time_windows
from src.security import RATE_LIMITER
from src.weather_fetcher import clear_telemetry_cache

IST = ZoneInfo("Asia/Kolkata")


@pytest.fixture
def env_client(tmp_path, monkeypatch):
    import app as app_mod
    from src.v3_monitoring import V3VerificationMonitor

    clear_telemetry_cache()
    RATE_LIMITER.reset()
    db_path = str(tmp_path / "env_airseva.db")
    test_db = AirSevaDatabase(db_path)
    test_db.sync_locations(location_svc.registry)
    test_mon = V3VerificationMonitor(db_path=db_path)
    monkeypatch.setattr(app_mod, "db", test_db)
    monkeypatch.setattr(app_mod, "v3_monitor", test_mon)
    monkeypatch.setattr("src.v38_api_cache.OPS_CACHE_DB", tmp_path / "env_ops.sqlite")
    monkeypatch.setattr("src.v34_cpcb_realtime.DATABASE_PATH", tmp_path / "env_rt.sqlite")
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_wmo_weather_codes_day_night_and_invalid():
    assert classify_wmo_weather(0, is_day=1)["label"] == "Sunny / Clear"
    assert classify_wmo_weather(0, is_day=1)["icon"] == "sun"
    assert classify_wmo_weather(0, is_day=0)["label"] == "Clear night"
    assert classify_wmo_weather(0, is_day=0)["icon"] == "moon"
    assert classify_wmo_weather(2, is_day=1)["icon"] == "partly_cloudy_day"
    assert classify_wmo_weather(2, is_day=0)["icon"] == "partly_cloudy_night"
    assert classify_wmo_weather(3, is_day=1)["icon"] == "overcast"
    assert classify_wmo_weather(45, is_day=0)["icon"] == "fog"
    assert classify_wmo_weather(51, is_day=1)["icon"] == "drizzle"
    assert classify_wmo_weather(61, is_day=1)["icon"] == "rain"
    assert classify_wmo_weather(65, is_day=1)["hazard"] == "heavy_rain"
    assert classify_wmo_weather(95, is_day=0)["hazard"] == "thunderstorm"
    for bad in (None, "bad", 999, -1, True):
        out = classify_wmo_weather(bad, is_day=1)
        assert out["valid"] is False and out["label"] == "Data unavailable" and out["icon"] == "unavailable"


def test_data_quality_validation_preserves_zero_and_extremes_rejects_invalid():
    # AQI = 0 is valid (NOT missing!) and extreme >500 is flagged without clipping
    z = validate_aqi_value(0)
    assert z["valid"] is True and z["value"] == 0.0
    m = validate_aqi_value(None)
    assert m["valid"] is False and m["status"] == "missing"
    ex = validate_aqi_value(620.5)
    assert ex["valid"] is True and ex["value"] == 620.5 and ex["warnings"]
    assert validate_aqi_value(-12)["valid"] is False
    assert validate_aqi_value(float("nan"))["valid"] is False

    # Pollutant validation: catches negative, NaN, CO unit mismatch (ug/m3 pasted into mg/m3)
    pv = validate_pollutant_readings({
        "PM2.5": 180.0,
        "PM10": -5.0,
        "NO2": float("inf"),
        "SO2": 1800.0,  # extreme preserved with warning
        "CO": 450.0,    # suspected ug/m3 unit mismatch
        "O3": 0.0,      # valid zero preserved
    })
    assert pv["cleaned"]["PM2.5"] == 180.0
    assert pv["cleaned"]["PM10"] is None
    assert pv["cleaned"]["NO2"] is None
    assert pv["cleaned"]["SO2"] == 1800.0
    assert pv["cleaned"]["CO"] is None
    assert pv["cleaned"]["O3"] == 0.0
    assert any("suspected_wrong_unit" in r for r in pv["rejected"])

    # Weather record validation: rejects impossible bounds & flags stale without rewriting timestamp
    ok_c, _ = validate_coords(28.61, 77.21)
    bad_c, c_errs = validate_coords(95.0, 200.0)
    assert ok_c is True and bad_c is False and len(c_errs) == 2

    now_ist = datetime(2026, 12, 25, 12, 0, tzinfo=IST)
    stale_ts = (now_ist - timedelta(hours=5)).isoformat()
    wv = validate_weather_record(
        {
            "observation_time_ist": stale_ts,
            "temperature_c": 22.0,
            "temp_min_c": 25.0,
            "temp_max_c": 20.0,
            "humidity_pct": 140.0,
            "precipitation_probability_pct": -10.0,
            "wind_dir_deg": 400.0,
            "wind_speed_kmh": -3.0,
            "weather_code": 777,
        },
        is_forecast=False,
        now_ist=now_ist,
    )
    assert wv["is_stale"] is True
    assert wv["cleaned"]["observation_time_ist"] == stale_ts  # NEVER altered to look live!
    assert wv["cleaned"]["humidity_pct"] is None
    assert wv["cleaned"]["precipitation_probability_pct"] is None
    assert wv["cleaned"]["wind_dir_deg"] is None
    assert wv["cleaned"]["wind_speed_kmh"] is None
    assert wv["cleaned"]["weather_code"] is None
    assert any("temp_min_exceeds_temp_max" in x for x in wv["issues"])


def test_current_vs_tomorrow_weather_separation_and_hourly_hazards():
    cutoff = datetime(2026, 12, 25, 12, 0, tzinfo=IST)
    wx_payload = {
        "current": {
            "time": "2026-12-25T12:00",
            "temperature_2m": 21.4,
            "apparent_temperature": 20.2,
            "relative_humidity_2m": 58,
            "is_day": 1,
            "precipitation": 0.0,
            "rain": 0.0,
            "weather_code": 2,
            "cloud_cover": 45,
            "surface_pressure": 1015.0,
            "wind_speed_10m": 11.2,
            "wind_gusts_10m": 19.5,
            "wind_direction_10m": 315,
        },
        "hourly": {
            "time": [
                "2026-12-25T12:00", "2026-12-26T08:00", "2026-12-26T09:00", "2026-12-26T10:00",
            ],
            "visibility": [4200, 3500, 3200, 3000],
            "uv_index": [4.3, 1.0, 2.5, 4.0],
            "precipitation_probability": [85, 60, 75, 90],  # high prob MUST NOT flip code=2 to rain!
            "boundary_layer_height": [920, 400, 600, 800],
            "temperature_2m": [21.4, 14.0, 16.0, 18.0],
            "precipitation": [0.0, 0.2, 1.4, 3.0],
            "wind_speed_10m": [11.2, 8.0, 9.0, 12.0],
            "weather_code": [2, 61, 95, 95],
            "is_day": [1, 1, 1, 1],
        },
        "daily": {
            "time": ["2026-12-25", "2026-12-26"],
            "weather_code": [2, 95],
            "temperature_2m_min": [10.5, 11.8],
            "temperature_2m_max": [23.0, 20.4],
            "apparent_temperature_min": [9.0, 10.5],
            "apparent_temperature_max": [22.1, 19.2],
            "sunrise": ["2026-12-25T07:11", "2026-12-26T07:12"],
            "sunset": ["2026-12-25T17:31", "2026-12-26T17:32"],
            "uv_index_max": [4.8, 3.2],
            "precipitation_sum": [0.0, 9.6],
            "precipitation_probability_max": [85, 92],
            "wind_speed_10m_max": [14.0, 24.5],
            "wind_gusts_10m_max": [22.0, 41.0],
            "wind_direction_10m_dominant": [310, 290],
        },
    }
    wi = extract_weather_intelligence(wx_payload, "Delhi", 28.6139, 77.2090, cutoff, cutoff.isoformat())
    cw, tw = wi["current_weather"], wi["tomorrow_weather"]
    # High rain prob (85%) with WMO=2 MUST stay Partly cloudy, NOT rain!
    assert cw["condition"]["label"] == "Partly cloudy"
    assert cw["precipitation_mm"] == 0.0 and cw["precipitation_probability_pct"] == 85
    assert cw["visibility_km"] == 4.2 and cw["boundary_layer_height_m"] == 920
    assert cw["provenance"]["record_status"] in ("modeled", "stale")
    # Tomorrow strictly separated!
    assert tw["target_date"] == "2026-12-26"
    assert tw["condition"]["hazard"] == "thunderstorm"
    assert tw["temp_max_c"] == 20.4 and tw["provenance"]["record_status"] == "forecast"

    # Relationship explorer separates physics from SHAP
    rel = build_weather_pollution_relationships(cw, tw, current_aqi=240.0)
    assert len(rel["items"]) == 6
    assert "SHAP" in rel["disclaimer"] and "not proof of causation" in rel["disclaimer"]

    # Hourly windows integrate genuine thunderstorm hazard
    aq_hrs = [
        {"date": "2026-12-26", "hour": h, "PM2.5": 80.0, "PM10": 140.0, "O3": 30.0, "NO2": 25.0, "SO2": 10.0, "CO": 0.8}
        for h in (8, 9, 10)
    ]
    win = compute_lower_risk_time_windows(aq_hrs, "2026-12-26", forecast_hourly_wx=wi["forecast_hourly_wx"])
    m_win = next(w for w in win["windows"] if w["key"] == "morning")
    assert m_win["available"] is True and m_win["weather_hazard"] == "thunderstorm"


def test_flask_weather_intelligence_replay_isolation_csp_and_checksums(env_client):
    # Unsupported city -> 404
    assert env_client.get("/api/weather/intelligence?city=Atlantis").status_code == 404

    # Historical replay MUST NOT return live current/tomorrow weather
    rep = env_client.get("/api/weather/intelligence?city=Delhi&mode=replay")
    assert rep.status_code == 200
    rj = rep.get_json()
    assert rj["available"] is False and rj["current_weather"] is None and rj["tomorrow_weather"] is None
    assert rj["mode"] == "replay"

    # Dashboard includes verified weather fields & zero inline styles
    dash = env_client.get("/")
    assert dash.status_code == 200
    html = dash.get_data(as_text=True)
    for eid in ("wx-cond-label", "wx-tmr-title", "wx-rel-details", "wx-prov-details", "wx-blh-val", "wx-uv-val", "wx-sun-val"):
        assert eid in html
    assert 'style="' not in html

    # Zero innerHTML / .style. and BLH resets cleanly in replay mode
    js = open(os.path.join(PROJECT_ROOT, "static", "js", "bento_weather.js"), "r", encoding="utf-8").read()
    code = "\n".join(ln for ln in js.splitlines() if not ln.lstrip().startswith(("//", "*", "/*")))
    assert "innerHTML" not in code and ".style." not in code
    assert '"wx-blh-val", "wx-sun-val"' in code

    # Frozen ML artifact checksum invariance (DB forensics documented in docs/DB_CHECKSUM_FORENSICS.md)
    snap_path = os.environ.get("AIRSEVA_BASELINE_CHECKSUMS", "")
    if snap_path and os.path.exists(snap_path):
        from tests._baseline_check import assert_baseline_checksums_with_db_forensics
        assert_baseline_checksums_with_db_forensics(PROJECT_ROOT, snap_path)
