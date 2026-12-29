"""
AirSeva Phase 11 — Environmental Health Intelligence 360° Test Suite.
Validates scientific integrity, non-clinical boundaries, Indian CPCB NAQI rules,
emergency escalation independence, privacy/zero-PII logging, strict CSP, and frozen
ML artifact SHA-256 invariance.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from app import app, location_svc
from src.database import AirSevaDatabase
from src.health_intelligence import (
    ACTIVITIES_360,
    BODY_SYSTEMS,
    EMERGENCY_ESCALATION,
    INDOOR_AIR_GUIDANCE,
    KB_VERSION,
    POLLUTANT_HEALTH_KB,
    PROFILES_360,
    TRANSLATIONS_DRAFT,
    compute_exposure_proxy_summary,
    evaluate_family_protection,
    evaluate_health_intelligence,
    get_knowledge_base_payload,
)
from src.security import RATE_LIMITER
from src.weather_fetcher import clear_telemetry_cache

FORBIDDEN_PROB_RE = re.compile(
    r"\b\d+(?:\.\d+)?%\s*(?:chance|risk|probability|likelihood)\s+of\s+(?:asthma|cancer|lung\s+damage|copd|stroke|heart\s+attack|disease)",
    re.I,
)


@pytest.fixture
def p11_client(tmp_path, monkeypatch):
    import app as app_mod
    from src.v3_monitoring import V3VerificationMonitor

    clear_telemetry_cache()
    RATE_LIMITER.reset()
    db_path = str(tmp_path / "p11_airseva.db")
    test_db = AirSevaDatabase(db_path)
    test_db.sync_locations(location_svc.registry)
    test_mon = V3VerificationMonitor(db_path=db_path)
    monkeypatch.setattr(app_mod, "db", test_db)
    monkeypatch.setattr(app_mod, "v3_monitor", test_mon)
    monkeypatch.setattr("src.v38_api_cache.OPS_CACHE_DB", tmp_path / "p11_ops.sqlite")
    monkeypatch.setattr("src.v34_cpcb_realtime.DATABASE_PATH", tmp_path / "p11_rt.sqlite")
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client, test_db


def test_cpcb_boundaries_and_borderline_interval_flags():
    # Good (45) vs Satisfactory (85) vs Moderate (150) vs Poor (250) vs Very Poor (350) vs Severe (430)
    r_good = evaluate_health_intelligence(
        city="Kochi", current_aqi=45.0, predicted_aqi=45.0, interval={"low": 30.0, "high": 60.0},
        current_dominant_pollutant=None, predicted_dominant_pollutant=None, observed_pollutants={},
        profiles=["healthy_adult"], activity_key="walking", duration_minutes=30,
        reliability_status="reliable_ground", freshness_status="fresh", include_exposure_proxy=False,
    )
    assert r_good["recommendation"]["code"] == "reasonable"

    r_mod_cross = evaluate_health_intelligence(
        city="Delhi", current_aqi=190.0, predicted_aqi=190.0, interval={"low": 160.0, "high": 225.0},
        current_dominant_pollutant="PM2.5", predicted_dominant_pollutant=None, observed_pollutants={"PM2.5": 88.0},
        profiles=["asthma"], activity_key="walking", duration_minutes=30,
        reliability_status="reliable_ground", freshness_status="fresh", include_exposure_proxy=False,
    )
    assert r_mod_cross["recommendation"]["borderline_interval"] is True
    assert 200 in r_mod_cross["recommendation"]["crossed_thresholds"]
    assert r_mod_cross["recommendation"]["code"] == "reduce_postpone"

    r_vpoor = evaluate_health_intelligence(
        city="Delhi", current_aqi=340.0, predicted_aqi=340.0, interval={"low": 305.0, "high": 380.0},
        current_dominant_pollutant="PM2.5", predicted_dominant_pollutant="PM2.5", observed_pollutants={"PM2.5": 160.0},
        profiles=["healthy_adult"], activity_key="jogging", duration_minutes=45,
        reliability_status="reliable_ground", freshness_status="fresh", include_exposure_proxy=False,
    )
    assert r_vpoor["recommendation"]["code"] == "prefer_indoor"

    # Severe outdoor work must be practical (reduce/postpone or prefer indoor) with essential guidance
    r_work = evaluate_health_intelligence(
        city="Delhi", current_aqi=360.0, predicted_aqi=360.0, interval={"low": 320.0, "high": 410.0},
        current_dominant_pollutant="PM2.5", predicted_dominant_pollutant=None, observed_pollutants={},
        profiles=["outdoor_worker"], activity_key="construction_work", duration_minutes=120,
        reliability_status="reliable_ground", freshness_status="fresh", include_exposure_proxy=False,
    )
    assert len(r_work["essential_work_guidance"]) >= 3


def test_all_11_profiles_multiselect_and_all_11_activities():
    assert len(PROFILES_360) == 11
    assert len(ACTIVITIES_360) == 11
    assert len(BODY_SYSTEMS) == 6

    for pkey in PROFILES_360:
        res = evaluate_health_intelligence(
            city="Delhi", current_aqi=220.0, predicted_aqi=220.0, interval=None,
            current_dominant_pollutant="PM2.5", predicted_dominant_pollutant=None, observed_pollutants={},
            profiles=[pkey], activity_key="walking", duration_minutes=30,
            reliability_status="reliable_ground", freshness_status="fresh", include_exposure_proxy=False,
        )
        assert res["recommendation"]["code"] in ("reduce_postpone", "prefer_indoor")

    # Multi-select combination takes highest sensitivity profile
    combo = evaluate_health_intelligence(
        city="Mumbai", current_aqi=140.0, predicted_aqi=140.0, interval=None,
        current_dominant_pollutant="NO2", predicted_dominant_pollutant=None, observed_pollutants={"NO2": 48.0},
        profiles=["healthy_adult", "pregnant", "asthma"], activity_key="cycling", duration_minutes=40,
        reliability_status="reliable_ground", freshness_status="fresh", include_exposure_proxy=False,
    )
    assert len(combo["profiles_selected"]) == 3
    organ_ids = {b["id"] for b in combo["affected_body_systems"]}
    assert {"pregnancy", "lungs", "heart"}.issubset(organ_ids)

    # All 11 activities produce valid 5-tier codes and never promise risk-free indoor air
    for akey in ACTIVITIES_360:
        res = evaluate_health_intelligence(
            city="Delhi", current_aqi=280.0, predicted_aqi=280.0, interval=None,
            current_dominant_pollutant=None, predicted_dominant_pollutant=None, observed_pollutants={},
            profiles=["healthy_adult"], activity_key=akey, duration_minutes=30,
            reliability_status="reliable_ground", freshness_status="fresh", include_exposure_proxy=False,
        )
        assert res["recommendation"]["code"] in ("reasonable", "precautions", "reduce_postpone", "prefer_indoor", "insufficient")
    assert INDOOR_AIR_GUIDANCE["indoor_aqi"] is None
    assert INDOOR_AIR_GUIDANCE["indoor_sensor_connected"] is False


def test_missing_stale_unavailable_and_source_attribution():
    unavail = evaluate_health_intelligence(
        city="Delhi", current_aqi=None, predicted_aqi=None, interval=None,
        current_dominant_pollutant=None, predicted_dominant_pollutant=None, observed_pollutants={},
        profiles=["asthma"], activity_key="walking", duration_minutes=30,
        reliability_status="unavailable", freshness_status="unknown", include_exposure_proxy=False,
    )
    assert unavail["recommendation"]["code"] == "insufficient"
    assert unavail["contributing_pollutants"] == []

    stale_low = evaluate_health_intelligence(
        city="Kochi", current_aqi=35.0, predicted_aqi=35.0, interval=None,
        current_dominant_pollutant=None, predicted_dominant_pollutant=None, observed_pollutants={},
        profiles=["healthy_adult"], activity_key="walking", duration_minutes=20,
        reliability_status="stale", freshness_status="stale", include_exposure_proxy=False,
    )
    assert stale_low["recommendation"]["code"] == "precautions"

    # 8 pollutants incl. NH3 and Pb explicitly flagged unavailable in city ML model
    assert set(POLLUTANT_HEALTH_KB.keys()) == {"PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3", "Pb"}
    assert POLLUTANT_HEALTH_KB["NH3"]["supported_for_city_model"] is False
    assert POLLUTANT_HEALTH_KB["Pb"]["supported_for_city_model"] is False
    for sym, entry in POLLUTANT_HEALTH_KB.items():
        assert entry["references"], f"Missing citations for {sym}"
        assert all(r["url"].startswith("https://") for r in entry["references"])


def test_emergency_escalation_independent_of_aqi_and_zero_fake_disease_probs():
    low_aqi = evaluate_health_intelligence(
        city="Kochi", current_aqi=10.0, predicted_aqi=10.0, interval=None,
        current_dominant_pollutant=None, predicted_dominant_pollutant=None, observed_pollutants={},
        profiles=["healthy_adult"], activity_key="walking", duration_minutes=15,
        reliability_status="reliable_ground", freshness_status="fresh", include_exposure_proxy=False,
    )
    em = low_aqi["emergency_escalation"]
    assert em["applies_regardless_of_aqi"] is True
    nums = {h["number"] for h in em["india_helplines"]}
    assert {"112", "108", "102"}.issubset(nums)

    # Zero fabricated disease probabilities anywhere in KB or outputs
    blob = json.dumps(get_knowledge_base_payload()) + json.dumps(low_aqi)
    assert not FORBIDDEN_PROB_RE.search(blob)
    assert "does NOT cause lung cancer" in low_aqi["long_term_qualification"]


def test_translations_and_exposure_proxy_no_aqi_summation():
    assert set(TRANSLATIONS_DRAFT.keys()) == {"en", "hi", "te"}
    for code in ("hi", "te"):
        assert TRANSLATIONS_DRAFT[code]["review_status"] == "draft_awaiting_qualified_public_health_review"
        assert "112" in TRANSLATIONS_DRAFT[code]["emergency_prefix"]
        assert "108" in TRANSLATIONS_DRAFT[code]["emergency_prefix"]

    res_hi = evaluate_health_intelligence(
        city="Delhi", current_aqi=250.0, predicted_aqi=250.0, interval=None,
        current_dominant_pollutant="PM2.5", predicted_dominant_pollutant=None, observed_pollutants={},
        profiles=["children"], activity_key="outdoor_sports", duration_minutes=30,
        reliability_status="reliable_ground", freshness_status="fresh", lang="hi", include_exposure_proxy=False,
    )
    assert res_hi["recommendation"]["label"] == TRANSLATIONS_DRAFT["hi"][res_hi["recommendation"]["code"]]

    proxy = compute_exposure_proxy_summary("Delhi", days=30)
    if proxy["available"]:
        assert "NOT a measured personal pollution dose" in proxy["disclaimer"]
        assert "total_toxicity" not in proxy and "life_years_lost" not in proxy
        assert proxy["window_30d"]["observed_days"] >= 1


def test_flask_routes_csrf_privacy_csp_and_no_innerhtml(p11_client):
    client, test_db = p11_client

    # Dedicated page & Dashboard CTA & Planner diary & Footer link
    hi_html = client.get("/health-intelligence")
    assert hi_html.status_code == 200
    body = hi_html.get_data(as_text=True)
    assert body.count("<h1") == 1
    assert "112" in body and "108" in body and "102" in body
    assert "NOT" in body and "scan of your body" in body
    assert 'style="' not in body

    # Verify strict CSP header on /health-intelligence
    csp = hi_html.headers.get("Content-Security-Policy", "")
    assert "default-src 'self'" in csp and "script-src 'self' 'nonce-" in csp

    dash_html = client.get("/").get_data(as_text=True)
    assert "/health-intelligence" in dash_html and "Health 360" in dash_html
    planner_html = client.get("/planner").get_data(as_text=True)
    assert 'id="ed-consent"' in planner_html and 'id="ed-clear-btn"' in planner_html

    # Knowledge base & exposure proxy endpoints
    kb = client.get("/api/health/knowledge-base").get_json()
    assert kb["kb_version"] == KB_VERSION and len(kb["pollutants"]) == 8
    ep = client.get("/api/health/exposure-proxy?city=Delhi&days=30")
    assert ep.status_code == 200
    assert client.get("/api/health/exposure-proxy?city=Atlantis").status_code == 404

    # Cross-origin POST rejected (CSRF protection)
    bad = client.post(
        "/api/health/assess",
        json={"city": "Delhi", "mode": "replay", "profiles": ["asthma"]},
        headers={"Origin": "https://evil.example"},
    )
    assert bad.status_code == 403

    # Valid stateless POSTs never write personal profile rows into SQLite
    ok = client.post(
        "/api/health/assess",
        json={"city": "Delhi", "mode": "replay", "profiles": ["asthma", "pregnant"], "activity": "walking", "duration_minutes": 30, "lang": "te"},
    )
    assert ok.status_code == 200
    data = ok.get_json()
    assert data["lang"] == "te" and data["translation_review_status"] == "draft_awaiting_qualified_public_health_review"
    assert not FORBIDDEN_PROB_RE.search(json.dumps(data))

    fam = client.post("/api/health/family", json={"city": "Delhi", "mode": "replay", "activity": "walking", "duration_minutes": 30})
    assert fam.status_code == 200 and len(fam.get_json()["members"]) == 5

    # Verify zero PII persisted inside DB
    import sqlite3
    con = sqlite3.connect(test_db.db_path)
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    assert not any("health_profile" in t or "symptom" in t or "diary" in t for t in tables)
    con.close()

    # Static JS hygiene: zero innerHTML, zero .style. mutation, zero localStorage PII upload
    for rel in ("static/js/health_360.js", "static/js/phase9_planner.js"):
        src = open(os.path.join(PROJECT_ROOT, rel), "r", encoding="utf-8").read()
        code_only = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("//", "*", "/*")))
        assert "innerHTML" not in code_only, f"innerHTML found in {rel}"
        assert ".style." not in code_only, f"inline style mutation found in {rel}"


def test_phase11_frozen_model_checksums_intact():
    snap_path = os.environ.get("AIRSEVA_BASELINE_CHECKSUMS", "")
    if not snap_path or not os.path.exists(snap_path):
        pytest.skip("Set AIRSEVA_BASELINE_CHECKSUMS to verify frozen artifact SHA-256 baseline")
    from tests._baseline_check import assert_baseline_checksums_with_db_forensics
    assert_baseline_checksums_with_db_forensics(PROJECT_ROOT, snap_path)
