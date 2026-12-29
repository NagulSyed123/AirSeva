"""
AirSeva Multi-Condition Health Intelligence Engine Tests.
Covers schema validation, extensibility via external JSON, synonym/abbreviation/typo
normalization, ambiguity confirmation prompts, urgent-symptom escalation, unsupported
conditions, "No Known Condition" & "Not Sure", multi-condition compounding, strict CSP,
zero-PII privacy, and frozen ML artifact SHA-256 invariance.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from app import app, location_svc
from src.condition_kb import (
    load_conditions_kb,
    normalize_and_resolve_conditions,
    search_conditions,
    validate_condition_kb,
)
from src.database import AirSevaDatabase
from src.health_intelligence import evaluate_health_intelligence
from src.security import RATE_LIMITER
from src.weather_fetcher import clear_telemetry_cache

FORBIDDEN_PROB_RE = re.compile(
    r"\b\d+(?:\.\d+)?%\s*(?:chance|risk|probability|likelihood)\s+of\s+(?:asthma|cancer|lung\s+damage|copd|stroke|heart\s+attack|disease)",
    re.I,
)


@pytest.fixture
def mc_client(tmp_path, monkeypatch):
    import app as app_mod
    from src.v3_monitoring import V3VerificationMonitor

    clear_telemetry_cache()
    RATE_LIMITER.reset()
    db_path = str(tmp_path / "mc_airseva.db")
    test_db = AirSevaDatabase(db_path)
    test_db.sync_locations(location_svc.registry)
    test_mon = V3VerificationMonitor(db_path=db_path)
    monkeypatch.setattr(app_mod, "db", test_db)
    monkeypatch.setattr(app_mod, "v3_monitor", test_mon)
    monkeypatch.setattr("src.v38_api_cache.OPS_CACHE_DB", tmp_path / "mc_ops.sqlite")
    monkeypatch.setattr("src.v34_cpcb_realtime.DATABASE_PATH", tmp_path / "mc_rt.sqlite")
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client, test_db


def test_condition_kb_schema_and_extensibility(tmp_path):
    kb = load_conditions_kb()
    assert validate_condition_kb(kb) == []
    assert len(kb["conditions"]) >= 25

    # Invalid entries rejected by validator
    bad = copy.deepcopy(kb)
    bad["conditions"][0]["references"] = [{"org": "X", "url": "http://insecure.example", "year": "2024"}]
    bad["conditions"][0]["sensitivity_level"] = 99
    bad["conditions"][0]["pollutant_evidence"]["FAKE_GAS"] = {"strength": "strong", "mechanism": "fake"}
    errs = validate_condition_kb(bad)
    assert any("https://" in e for e in errs)
    assert any("sensitivity_level" in e for e in errs)
    assert any("FAKE_GAS" in e for e in errs)

    # Extensibility proof: add a brand-new condition via JSON without any Python code change
    ext = copy.deepcopy(kb)
    ext["conditions"].append({
        "id": "pulmonary_hypertension",
        "label": "Pulmonary Hypertension",
        "category": "cardiovascular",
        "is_primary_profile": False,
        "sensitivity_level": 2,
        "body_systems": ["lungs", "heart"],
        "synonyms": ["pulmonary arterial hypertension"],
        "abbreviations": ["PAH"],
        "note": "Test fixture reviewed entry.",
        "pollutant_evidence": {"PM2.5": {"strength": "moderate", "mechanism": "Vascular stress test entry."}},
        "precautions": ["Consult specialist."],
        "limitations": "Test fixture only.",
        "evidence_status": "moderate",
        "reviewer_status": "draft_pending_expert_review",
        "review_date": "2026-12-25",
        "references": [{"org": "WHO", "title": "AQG", "url": "https://www.who.int/", "year": "2021"}],
    })
    ext_path = str(tmp_path / "ext_kb.json")
    with open(ext_path, "w", encoding="utf-8") as f:
        json.dump(ext, f)
    res = normalize_and_resolve_conditions(raw_entries=["PAH"], path=ext_path)
    assert "pulmonary_hypertension" in res["confirmed_ids"]


def test_normalization_synonyms_typos_ambiguity_and_unsupported():
    # Exact synonyms & abbreviations
    ex = normalize_and_resolve_conditions(raw_entries=[
        "Reactive Airway Disease", "high BP", "T2DM", "post-MI", "ILD",
    ])
    assert set(ex["confirmed_ids"]) == {
        "asthma", "hypertension", "diabetes", "coronary_artery_disease", "interstitial_lung_disease"
    }
    assert ex["needs_confirmation"] == []
    assert ex["unsupported_or_insufficient"] == []

    # Ambiguous abbreviations MUST ask confirmation
    amb = normalize_and_resolve_conditions(raw_entries=["CF", "BP", "allergy"])
    assert len(amb["needs_confirmation"]) == 3
    cf_item = next(x for x in amb["needs_confirmation"] if x["raw_input"] == "CF")
    cand_ids = {c["id"] for c in cf_item["candidates"]}
    assert {"cystic_fibrosis", "heart_failure"}.issubset(cand_ids)

    # Confirming heart_failure resolves cleanly; rejecting BP keeps it unsupported/general
    resolved_after = normalize_and_resolve_conditions(
        raw_entries=["CF", "BP"],
        confirmed_condition_ids=["heart_failure"],
        rejected_terms=["BP"],
    )
    assert "heart_failure" in resolved_after["confirmed_ids"]
    assert any(u["raw_input"] == "BP" for u in resolved_after["unsupported_or_insufficient"])

    # Fuzzy typo MUST ask confirmation rather than silently diagnosing
    typo = normalize_and_resolve_conditions(raw_entries=["asthama"])
    assert typo["confirmed_ids"] == []
    assert len(typo["needs_confirmation"]) == 1
    assert any(c["id"] == "asthma" for c in typo["needs_confirmation"][0]["candidates"])

    # Unknown condition stays honestly unsupported
    unk = normalize_and_resolve_conditions(raw_entries=["celiac disease", "xylophone syndrome"])
    assert unk["confirmed_ids"] == []
    assert len(unk["unsupported_or_insufficient"]) == 2
    assert all(u["status"] == "unsupported_insufficient_evidence" for u in unk["unsupported_or_insufficient"])

    # Urgent red-flag symptom triggers emergency flag
    urg = normalize_and_resolve_conditions(raw_entries=["chest pain"])
    assert urg["urgent_symptom_detected"] is True


def test_multi_condition_special_options_and_available_pollutant_intersection():
    # No Known Condition (sensitivity 0) vs Not Sure (cautious baseline sensitivity 1)
    r_none = evaluate_health_intelligence(
        city="Delhi", current_aqi=150.0, predicted_aqi=150.0, interval=None,
        current_dominant_pollutant="PM2.5", predicted_dominant_pollutant=None,
        observed_pollutants={"PM2.5": 75.0},
        profiles=[], no_known_condition=True, activity_key="walking", duration_minutes=30,
        reliability_status="reliable_ground", freshness_status="fresh", include_exposure_proxy=False,
    )
    assert r_none["condition_resolution"]["special_selection"] == "no_known_condition"
    assert r_none["recommendation"]["code"] == "precautions"

    r_unsure = evaluate_health_intelligence(
        city="Delhi", current_aqi=150.0, predicted_aqi=150.0, interval=None,
        current_dominant_pollutant="PM2.5", predicted_dominant_pollutant=None,
        observed_pollutants={"PM2.5": 75.0},
        profiles=[], not_sure=True, activity_key="jogging", duration_minutes=45,
        reliability_status="reliable_ground", freshness_status="fresh", include_exposure_proxy=False,
    )
    assert r_unsure["condition_resolution"]["not_sure_active"] is True
    assert r_unsure["recommendation"]["code"] == "reduce_postpone"

    # Multi-condition: predefined + confirmed synonyms + unsupported + missing pollutant honesty
    r_multi = evaluate_health_intelligence(
        city="Mumbai", current_aqi=180.0, predicted_aqi=180.0, interval={"low": 160.0, "high": 215.0},
        current_dominant_pollutant="PM2.5", predicted_dominant_pollutant=None,
        observed_pollutants={"PM2.5": 84.0},
        profiles=["pregnant"],
        custom_conditions=["hypertension", "dry eye", "celiac disease", "chest pain"],
        activity_key="walking", duration_minutes=30,
        reliability_status="reliable_ground", freshness_status="fresh", include_exposure_proxy=False,
    )
    assert r_multi["multi_condition_note"] is not None
    assert "does NOT compute combined risk scores" in r_multi["multi_condition_note"]
    assert r_multi["unsupported_guidance"] is not None and "celiac disease" in r_multi["unsupported_guidance"]
    assert r_multi["urgent_symptom_alert"] is not None and "112" in r_multi["urgent_symptom_alert"]
    assert not FORBIDDEN_PROB_RE.search(json.dumps(r_multi))

    # Check pollutant matrix distinguishes observed PM2.5 vs unavailable CO / Pb
    htn_row = next(m for m in r_multi["condition_pollutant_matrix"] if m["condition_id"] == "hypertension")
    pm_link = next(l for l in htn_row["pollutant_links"] if l["pollutant"] == "PM2.5")
    pb_link = next(l for l in htn_row["pollutant_links"] if l["pollutant"] == "Pb")
    assert pm_link["available_now"] is True and pm_link["observed_value"] == 84.0
    assert pb_link["available_now"] is False and pb_link["supported_in_city_model"] is False

    # Urgent symptom triggers even at AQI 15
    r_low_urg = evaluate_health_intelligence(
        city="Kochi", current_aqi=15.0, predicted_aqi=15.0, interval=None,
        current_dominant_pollutant=None, predicted_dominant_pollutant=None, observed_pollutants={},
        profiles=[], custom_conditions=["cannot breathe"], activity_key="walking", duration_minutes=15,
        reliability_status="reliable_ground", freshness_status="fresh", include_exposure_proxy=False,
    )
    assert r_low_urg["urgent_symptom_alert"] is not None and "108" in r_low_urg["urgent_symptom_alert"]


def test_flask_multi_condition_apis_privacy_csp_and_ui(mc_client):
    client, test_db = mc_client

    # Searchable KB endpoint
    sr = client.get("/api/health/conditions/search?q=HTN")
    assert sr.status_code == 200
    assert any(it["id"] == "hypertension" for it in sr.get_json()["results"])

    sr_amb = client.get("/api/health/conditions/search?q=CF")
    assert sr_amb.status_code == 200 and sr_amb.get_json()["ambiguous"] is not None

    # Resolve endpoint + CSRF origin block
    bad = client.post(
        "/api/health/conditions/resolve",
        json={"custom_conditions": ["CF"]},
        headers={"Origin": "https://attacker.example"},
    )
    assert bad.status_code == 403
    ok_res = client.post("/api/health/conditions/resolve", json={"custom_conditions": ["T2DM", "CF", "unknown condition"]})
    assert ok_res.status_code == 200
    rj = ok_res.get_json()
    assert "diabetes" in rj["confirmed_ids"]
    assert any(x["raw_input"] == "CF" for x in rj["needs_confirmation"])
    assert any(x["raw_input"] == "unknown condition" for x in rj["unsupported_or_insufficient"])

    # Assess endpoint supports multi-select + custom + confirmation + special options
    as_res = client.post("/api/health/assess", json={
        "city": "Delhi",
        "mode": "replay",
        "profiles": ["asthma", "pregnant"],
        "custom_conditions": ["hypertension", "CF", "celiac disease"],
        "activity": "walking",
        "duration_minutes": 30,
    })
    assert as_res.status_code == 200
    aj = as_res.get_json()
    assert aj["multi_condition_note"] is not None
    assert aj["pending_confirmation_notice"] is not None
    assert aj["unsupported_guidance"] is not None

    # Verify zero PII persisted in SQLite
    import sqlite3
    con = sqlite3.connect(test_db.db_path)
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    assert not any("condition" in t or "health_profile" in t or "symptom" in t for t in tables)
    con.close()

    # Templates expose multi-select, No Known Condition, Not Sure & Other Health Condition
    for path in ("/health-intelligence", "/", "/planner"):
        html = client.get(path).get_data(as_text=True)
        assert "No Known Condition" in html and "Not Sure" in html and "Other Health Condition" in html
        assert 'style="' not in html
        assert html.count("<h1") == 1

    # Zero innerHTML / inline style mutation in new JS
    for rel in ("static/js/health_360.js", "static/js/multi_profile_sync.js"):
        src = open(os.path.join(PROJECT_ROOT, rel), "r", encoding="utf-8").read()
        code = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("//", "*", "/*")))
        assert "innerHTML" not in code, f"innerHTML found in {rel}"
        assert ".style." not in code, f".style. found in {rel}"


def test_multi_condition_frozen_checksums_intact():
    snap_path = os.environ.get("AIRSEVA_BASELINE_CHECKSUMS", "")
    if not snap_path or not os.path.exists(snap_path):
        pytest.skip("Set AIRSEVA_BASELINE_CHECKSUMS to verify frozen artifact SHA-256 baseline")
    from tests._baseline_check import assert_baseline_checksums_with_db_forensics
    assert_baseline_checksums_with_db_forensics(PROJECT_ROOT, snap_path)
