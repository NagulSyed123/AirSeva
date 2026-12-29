"""Regression tests for manual review fixes across /, /health-intelligence, and /analytics."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app import app, location_svc
from src.database import AirSevaDatabase
from src.security import RATE_LIMITER
from src.v3_monitoring import V3VerificationMonitor
from src.weather_fetcher import clear_telemetry_cache


@pytest.fixture
def client(tmp_path, monkeypatch):
    import app as app_mod

    clear_telemetry_cache()
    app_mod.clear_env_caches()
    RATE_LIMITER.reset()
    db_path = str(tmp_path / "manual_review_airseva.db")
    test_db = AirSevaDatabase(db_path)
    test_db.sync_locations(location_svc.registry)
    test_mon = V3VerificationMonitor(db_path=db_path)
    monkeypatch.setattr(app_mod, "db", test_db)
    monkeypatch.setattr(app_mod, "v3_monitor", test_mon)
    monkeypatch.setattr("src.v38_api_cache.OPS_CACHE_DB", tmp_path / "mr_ops.sqlite")
    monkeypatch.setattr("src.v34_cpcb_realtime.DATABASE_PATH", tmp_path / "mr_rt.sqlite")
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c
    clear_telemetry_cache()
    app_mod.clear_env_caches()


def test_health_intelligence_kb_label_not_overclaimed(client):
    resp = client.get("/health-intelligence")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "26 evidence-referenced educational entries (awaiting expert clinical review)" in html
    assert "26 reviewed entries" not in html
    assert 'id="hi-applied-meta"' in html
    assert 'id="hi-organ-rel"' in html


def test_health_assess_reuses_env_forecast_and_preserves_profile(client, monkeypatch):
    import app as app_mod

    calls = {"unified": 0}
    orig_unified = app_mod.build_unified_forecast

    def _counting_unified(*args, **kwargs):
        calls["unified"] += 1
        return orig_unified(*args, **kwargs)

    monkeypatch.setattr(app_mod, "build_unified_forecast", _counting_unified)

    # 1) Baseline General Adult (replay mode: zero external network calls, zero prod DB writes)
    r1 = client.post(
        "/api/health/assess",
        json={
            "city": "Delhi",
            "mode": "replay",
            "profiles": [],
            "no_known_condition": True,
            "activity": "walking",
            "duration_minutes": 30,
        },
    )
    assert r1.status_code == 200
    d1 = r1.get_json()
    assert calls["unified"] == 1
    assert d1["applied_selection"]["city"] == "Delhi"
    assert d1["applied_selection"]["no_known_condition"] is True

    # 2) Switch to Cardiovascular Disease EVEN IF caller erroneously passes no_known_condition=True
    r2 = client.post(
        "/api/health/assess",
        json={
            "city": "Delhi",
            "mode": "replay",
            "profiles": ["cardiovascular_disease"],
            "no_known_condition": True,
            "activity": "running",
            "duration_minutes": 45,
        },
    )
    assert r2.status_code == 200
    d2 = r2.get_json()
    assert calls["unified"] == 1, "Profile switch must reuse cached pure-environmental forecast"
    assert d2["applied_selection"]["profiles"] == ["cardiovascular_disease"]
    assert d2["applied_selection"]["no_known_condition"] is False
    assert "advisory_compute_ms" in d2
    eff_profs = " ".join(str(x) for x in (d2.get("active_profiles") or d2.get("applied_selection", {}).get("profiles", []))).lower()
    assert "cardiovascular" in eff_profs

    # 3) Multi-condition Asthma + Cardiovascular still reuses cached forecast (still 1 ML call total)
    r3 = client.post(
        "/api/health/assess",
        json={
            "city": "Delhi",
            "mode": "replay",
            "profiles": ["asthma", "cardiovascular_disease"],
            "no_known_condition": False,
            "activity": "cycling",
            "duration_minutes": 60,
        },
    )
    assert r3.status_code == 200
    d3 = r3.get_json()
    assert calls["unified"] == 1
    assert d3["applied_selection"]["profiles"] == ["asthma", "cardiovascular_disease"]
    assert d3["applied_selection"]["activity"] == "cycling"
    assert d3["applied_selection"]["duration_minutes"] == 60


def test_env_cache_invalidated_on_weather_cache_clear(client, monkeypatch):
    import app as app_mod
    import src.weather_fetcher as wf

    calls = {"unified": 0}
    orig_unified = app_mod.build_unified_forecast

    def _counting_unified(*args, **kwargs):
        calls["unified"] += 1
        return orig_unified(*args, **kwargs)

    monkeypatch.setattr(app_mod, "build_unified_forecast", _counting_unified)

    assert client.get("/api/forecast/tomorrow?city=Delhi&mode=replay").status_code == 200
    assert calls["unified"] == 1
    assert client.get("/api/forecast/tomorrow?city=Delhi&mode=replay").status_code == 200
    assert calls["unified"] == 1
    wf.clear_telemetry_cache()
    assert client.get("/api/forecast/tomorrow?city=Delhi&mode=replay").status_code == 200
    assert calls["unified"] == 2


def test_analytics_amaravati_supported_and_empty_selection_rejected(client):
    locs = client.get("/api/locations")
    assert locs.status_code == 200
    payload = locs.get_json()
    registry = payload.get("registry") or {}
    assert "Amaravati" in registry
    assert registry["Amaravati"].get("supported_for_prediction") is True

    # Single-city valid request for Amaravati (replay)
    cmp_one = client.get("/api/analytics/compare?cities=Amaravati&mode=replay")
    assert cmp_one.status_code == 200
    cj = cmp_one.get_json()
    cities_out = cj.get("cities") or []
    assert [c.get("city") for c in cities_out] == ["Amaravati"]

    # Empty selection must NOT silently substitute Delhi/Patna
    cmp_empty = client.get("/api/analytics/compare?cities=&mode=replay")
    assert cmp_empty.status_code == 400
    assert "1 and 4" in (cmp_empty.get_json() or {}).get("error", "")

    page = client.get("/analytics")
    assert page.status_code == 200
    html = page.get_data(as_text=True)
    assert 'id="an-compare-btn"' in html
    assert "Search &amp; Compare Cities" in html or "Search & Compare Cities" in html
    assert 'id="an-city-suggestions"' in html
    assert 'id="an-applied-banner"' in html


def test_touched_assets_strict_csp_hygiene():
    js_files = [
        BASE_DIR / "static" / "js" / "health_360.js",
        BASE_DIR / "static" / "js" / "analytics.js",
        BASE_DIR / "static" / "js" / "map_dashboard.js",
    ]
    for p in js_files:
        txt = p.read_text(encoding="utf-8")
        assert not re.search(r"\.(innerHTML|outerHTML)\b", txt), f"DOM HTML sink found in {p.name}"
        assert ".style." not in txt, f".style. found in {p.name}"
    html_files = [
        BASE_DIR / "templates" / "health_intelligence.html",
        BASE_DIR / "templates" / "analytics.html",
    ]
    for p in html_files:
        txt = p.read_text(encoding="utf-8")
        assert not re.search(r'\sstyle="', txt), f'inline style= found in {p.name}'
        assert "https://cdn" not in txt and "http://cdn" not in txt, f"external CDN in {p.name}"


def test_friendly_recommendations_consistent_across_surfaces(client):
    from src.health_intelligence import get_friendly_rec_label

    assert get_friendly_rec_label("green") == "You can go outside — normal precautions recommended."
    assert get_friendly_rec_label("yellow") == "You can go outside, but be careful."
    assert get_friendly_rec_label("orange") == "Limit outdoor activities."
    assert get_friendly_rec_label("red") == "Prefer staying indoors."
    assert get_friendly_rec_label("grey") == "Insufficient information to recommend."

    u = client.get("/api/forecast/unified?city=Delhi&mode=replay&health_profile=healthy_adult&activity=walking&duration=30").get_json()
    t = client.get("/api/forecast/tomorrow?city=Delhi&mode=replay&health_profile=healthy_adult&activity=walking&duration=30").get_json()
    h = client.post(
        "/api/health/assess",
        json={
            "city": "Delhi",
            "mode": "replay",
            "profiles": [],
            "no_known_condition": True,
            "activity": "walking",
            "duration_minutes": 30,
        },
    ).get_json()
    v = client.post(
        "/api/voice/query",
        json={"query": "Can I walk in Delhi for 30 minutes?", "lang": "en", "city": "Delhi", "mode": "replay"},
    ).get_json()

    expected_label = h["recommendation"]["friendly_label"]
    expected_tone = h["recommendation"]["tone"]
    assert u["canonical_advisory"]["recommendation"]["friendly_label"] == expected_label
    assert t["canonical_advisory"]["recommendation"]["friendly_label"] == expected_label
    assert u["canonical_advisory"]["recommendation"]["tone"] == expected_tone
    assert expected_label in v["display_text"]
    assert expected_label.rstrip(".") in v["spoken_text"]
    # Current conditions evaluated separately via Layer 2 engine
    cur_rec = u["canonical_advisory"]["current_recommendation"]
    assert cur_rec.get("friendly_label")
    assert "why_short" in cur_rec and "practical_precautions" in cur_rec
    assert "guaranteed completely risk-free" in u["canonical_advisory"]["safety_boundary"]
    # Provenance-aware heading placeholder present in dashboard HTML
    dash_html = client.get("/").get_data(as_text=True)
    assert 'id="curr-card-heading"' in dash_html
    assert "View Detailed Health Advisory" in dash_html
    fc_html = client.get("/forecast").get_data(as_text=True)
    assert 'id="fc-today-rec-box"' in fc_html and 'id="fc-pred-rec-box"' in fc_html
    assert "View Detailed Health Advisory" in fc_html

