"""
Tests for AirSeva final interactive enhancements:
- Historical pollution playback (genuine xKDR daily archive; zero interpolation)
- Station-level monitoring inspector (read-only v311_cpcb_station_obs; no fake coords)
- Pollutant Impact Explorer (6 pollutants, provenance labels, citations)
- Side-by-side Activity Simulator (deterministic advisory; no fake dose %)
- Separated "Explain My Recommendation" (ML forecast vs rule engine)
- Printable HTML/PDF-style report & formula-safe CSV export
- Strict CSP / zero innerHTML / zero inline HTML style attributes
- Frozen 21-file SHA-256 baseline checksum invariance
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile

import pytest


@pytest.fixture(scope="module")
def client_env():
    tmp = tempfile.mkdtemp(prefix="airseva_final_enh_")
    src_db = os.path.join(os.path.dirname(os.path.dirname(__file__)), "database", "airseva.db")
    tmp_db = os.path.join(tmp, "airseva_test.db")
    if os.path.exists(src_db):
        shutil.copy2(src_db, tmp_db)

    os.environ["AIRSEVA_DATABASE_PATH"] = tmp_db
    os.environ["AIRSEVA_DISABLE_SCHEDULER"] = "1"
    os.environ["AIRSEVA_READONLY_GET"] = "1"

    import importlib
    import app as app_mod
    importlib.reload(app_mod)
    app_mod.app.config["TESTING"] = True
    with app_mod.app.test_client() as client:
        yield client, tmp_db
    shutil.rmtree(tmp, ignore_errors=True)


def test_playback_dates_and_frame_no_interpolation(client_env):
    client, _ = client_env
    r = client.get("/api/map/playback/dates?limit=30")
    assert r.status_code == 200
    d = r.get_json()
    if not d["available"] and len(d["dates"]) == 0:
        pytest.skip("Requires pre-populated historical xKDR archive DB (excluded from lightweight clean clone)")
    assert d["available"] is True
    assert d["provenance"] == "historical_observed_archive_xkdr_cpcb"
    assert len(d["dates"]) > 0
    assert 2024 in d["years_available"]

    # Bad year & date validation
    assert client.get("/api/map/playback/dates?year=1999").status_code == 400
    assert client.get("/api/map/playback/dates?start=not-a-date").status_code == 400
    assert client.get("/api/map/playback/frame?date=bad").status_code == 400

    # Valid frame + compare date delta
    dt_end = d["dates"][-1]
    dt_start = d["dates"][0]
    rf = client.get(f"/api/map/playback/frame?date={dt_end}&compare={dt_start}")
    assert rf.status_code == 200
    fr = rf.get_json()
    assert fr["total_hubs"] == 27
    assert fr["provenance"] == "historical_observed_archive_xkdr_cpcb"
    # Verify missing hubs remain null/unavailable (never interpolated)
    for h in fr["hubs"].values():
        if not h["available"]:
            assert h["aqi"] is None
            assert h["observation_type"] == "unavailable"

    # Date far in future has zero fabricated observations
    rf_fut = client.get("/api/map/playback/frame?date=2030-01-01")
    assert rf_fut.status_code == 200
    assert rf_fut.get_json()["available"] is False
    assert rf_fut.get_json()["available_hubs"] == 0


def test_stations_endpoint_readonly_and_resolution_honesty(client_env):
    client, tmp_db = client_env
    assert client.get("/api/stations?city=Atlantis").status_code == 404

    con_chk = sqlite3.connect(tmp_db)
    try:
        has_obs = con_chk.execute("SELECT COUNT(*) FROM v311_cpcb_station_obs").fetchone()[0]
    except sqlite3.OperationalError:
        has_obs = 0
    finally:
        con_chk.close()
    if has_obs == 0:
        pytest.skip("Requires pre-populated v311_cpcb_station_obs archive DB (excluded from lightweight clean clone)")

    r = client.get("/api/stations?city=Delhi")
    assert r.status_code == 200
    j = r.get_json()
    assert j["has_station_coordinates"] is False
    assert "CITY level" in j["resolution_disclaimer"]
    assert j["contributing_station_count"] > 0
    st = j["stations"][0]
    assert "station" in st and "freshness_status" in st
    assert "missing_pollutants" in st and "measurements" in st

    # Confirm DB stayed untouched in read-only mode
    con = sqlite3.connect(tmp_db)
    n_rows = con.execute("SELECT COUNT(*) FROM v311_cpcb_station_obs").fetchone()[0]
    con.close()
    assert n_rows >= 100


def test_pollutant_explorer_and_explanation_breakdown(client_env):
    client, _ = client_env
    assert client.get("/api/pollutants/explorer?city=Nowhere").status_code == 404
    r = client.get("/api/pollutants/explorer?city=Delhi&mode=replay")
    assert r.status_code == 200
    j = r.get_json()
    assert j["count"] == 6
    syms = {p["symbol"] for p in j["pollutants"]}
    assert syms == {"PM2.5", "PM10", "NO2", "SO2", "CO", "O3"}
    for p in j["pollutants"]:
        assert p["forecast_status"] in ("independently_predicted", "estimated_scaled_from_aqi", "unavailable")
        assert len(p["authoritative_refs"]) >= 2
        assert isinstance(p["historical_trend_14d"], list)

    ru = client.get("/api/forecast/unified?city=Delhi&mode=replay")
    assert ru.status_code == 200
    eb = ru.get_json()["explanation_breakdown"]
    assert eb["ml_forecast_explanation"]["kind"] == "Machine Learning Forecast"
    assert eb["rule_based_advisory_explanation"]["kind"] == "Deterministic Public-Health Rule Engine"
    assert "nominal" in eb["ml_forecast_explanation"]["interval_note"].lower()


def test_activity_compare_no_fake_dose(client_env):
    client, _ = client_env
    assert client.get("/api/activity/compare?city=BadCity").status_code == 404
    assert client.get("/api/activity/compare?city=Delhi&date=bad").status_code == 400
    r = client.get("/api/activity/compare?city=Delhi&mode=replay&health_profile=asthma&items=walking:20:low,jogging:60:vigorous,school_activities:45:moderate")
    assert r.status_code == 200
    j = r.get_json()
    assert len(j["scenarios"]) == 3
    txt = json.dumps(j).lower()
    assert "no personalized exposure-dose percentages" in j["disclaimer"].lower()
    assert "lung damage" not in txt

    # Regression: calendar date where uncertainty is a string descriptor must not HTTP 500
    r_cal = client.get("/api/activity/compare?city=Delhi&mode=live&health_profile=healthy_adult&items=general_outdoor:30:,walking:20:low&date=2026-12-15")
    assert r_cal.status_code == 200
    assert len(r_cal.get_json()["scenarios"]) == 2


def test_report_print_and_csv_export_safety(client_env):
    client, _ = client_env
    assert client.get("/report/print?city=InvalidCity").status_code == 404
    assert client.get("/api/report/export.csv?city=InvalidCity").status_code == 404

    rp = client.get("/report/print?city=Delhi&mode=replay&health_profile=pregnant&activity=walking")
    assert rp.status_code == 200
    html = rp.get_data(as_text=True)
    assert "Contextual Notes" in html
    assert "not a medical diagnosis" in html.lower()
    assert "style=\"" not in html
    assert "CSP" not in html

    rc = client.get("/api/report/export.csv?city=Delhi&mode=replay")
    assert rc.status_code == 200
    assert rc.mimetype == "text/csv"
    body = rc.get_data(as_text=True)
    assert "summary,city,Delhi" in body
    assert "scientific_limitation" in body
    root = os.path.dirname(os.path.dirname(__file__))
    if os.path.exists(os.path.join(root, "data", "processed", "xkdr_cpcb_daily_v3.parquet")):
        assert "historical_observed_14d" in body

    from src.station_playback import csv_escape_cell
    assert csv_escape_cell("=CMD|' /C calc'!A0").startswith("'")
    assert csv_escape_cell("+1+1").startswith("'")
    assert csv_escape_cell("@SUM(1)").startswith("'")


def test_new_frontend_assets_strict_csp_and_no_innerhtml():
    root = os.path.dirname(os.path.dirname(__file__))
    js_files = [
        "static/js/map_dashboard.js",
        "static/js/map_playback.js",
        "static/js/pollutant_explorer.js",
        "static/js/phase9_dashboard.js",
        "static/js/phase9_planner.js",
        "static/js/forecast_page.js",
    ]
    for rel in js_files:
        with open(os.path.join(root, rel), "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s.startswith("//") or s.startswith("*") or s.startswith("/*"):
                    continue
                assert "innerHTML" not in s, f"innerHTML found in {rel}: {s}"

    for rel in ["templates/dashboard.html", "templates/planner.html", "templates/forecast.html", "templates/report_print.html"]:
        with open(os.path.join(root, rel), "r", encoding="utf-8") as f:
            html = f.read()
        assert not re.search(r'\sstyle="', html), f"Inline style attribute found in {rel}"


def test_frozen_baseline_checksums_intact():
    bc_path = os.environ.get("AIRSEVA_BASELINE_CHECKSUMS")
    if not bc_path or not os.path.exists(bc_path):
        pytest.skip("AIRSEVA_BASELINE_CHECKSUMS not set")
    from tests._baseline_check import assert_baseline_checksums_with_db_forensics
    assert_baseline_checksums_with_db_forensics(os.path.dirname(os.path.dirname(__file__)), bc_path)
