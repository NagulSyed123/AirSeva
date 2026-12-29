"""
Isolated tests for AirSeva Independent Prospective Live Champion vs Challenger Evaluation.
Uses tmp_path SQLite DB exclusively — ZERO writes to production database/airseva.db.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from src.prospective_e1_v381 import (
    CHALLENGER_ID,
    CHAMPION_ID,
    DEPLOYED_OPS_ID,
    build_prospective_comparison_report,
    init_prospective_db,
    record_canonical_outcome,
    record_prospective_forecast,
)

IST = ZoneInfo("Asia/Kolkata")


def test_immutable_triggers_and_duplicate_rejection(tmp_path):
    db_p = tmp_path / "prosp_test.db"
    init_prospective_db(db_p)

    res = record_prospective_forecast(
        db_p,
        model_version=CHAMPION_ID,
        model_checksum_sha256="abc123",
        city="Delhi",
        cutoff_tag="2300_IST_strict",
        issued_at_ist=datetime(2026, 12, 27, 22, 55, tzinfo=IST),
        target_date_ist="2026-12-28",
        input_sources=["data_gov_in_cpcb_realtime", "open_meteo_nwp"],
        features_present=240,
        features_total=252,
        predicted_aqi=245.0,
        predicted_category="Poor",
        ci_low_80=221.0,
        ci_high_80=269.0,
        probs={"low": 0.01, "mod": 0.85, "high": 0.14},
        advisory_decision="Limit outdoor activities.",
    )
    assert res["inserted"] is True
    assert res["status"] == "ISSUED"
    assert res["feature_parity_status"] == "FULL_PARITY"

    # Attempt duplicate/overwrite — must preserve original & log audit event
    dup = record_prospective_forecast(
        db_p,
        model_version=CHAMPION_ID,
        model_checksum_sha256="abc123",
        city="Delhi",
        cutoff_tag="2300_IST_strict",
        issued_at_ist=datetime(2026, 12, 27, 22, 58, tzinfo=IST),
        target_date_ist="2026-12-28",
        input_sources=["data_gov_in_cpcb_realtime"],
        features_present=252,
        features_total=252,
        predicted_aqi=310.0,
    )
    assert dup["inserted"] is False
    assert dup["existing_forecast_id"] == res["forecast_id"]

    # Direct SQL UPDATE and DELETE must abort via triggers
    with sqlite3.connect(str(db_p)) as con:
        with pytest.raises(sqlite3.IntegrityError):
            con.execute("UPDATE prospective_eval_forecasts SET predicted_aqi = 999.0")
        with pytest.raises(sqlite3.IntegrityError):
            con.execute("DELETE FROM prospective_eval_forecasts")
        audit_cnt = con.execute(
            "SELECT COUNT(*) FROM prospective_eval_audit_log WHERE event_type='REJECTED_OVERWRITE_ATTEMPT'"
        ).fetchone()[0]
        assert audit_cnt == 1


def test_post_observation_issuance_and_blocked_feature_gap(tmp_path):
    db_p = tmp_path / "prosp_test2.db"
    # Post-observation issuance must raise ValueError
    with pytest.raises(ValueError):
        record_prospective_forecast(
            db_p,
            model_version=CHAMPION_ID,
            model_checksum_sha256="abc",
            city="Mumbai",
            cutoff_tag="2300_IST_strict",
            issued_at_ist=datetime(2026, 12, 28, 0, 1, tzinfo=IST),
            target_date_ist="2026-12-28",
            input_sources=["data_gov_in_cpcb_realtime"],
            features_present=252,
            features_total=252,
            predicted_aqi=120.0,
        )

    # Incomplete E1 features (<90% parity) MUST log BLOCKED_FEATURE_GAP (never fake ISSUED!)
    blk = record_prospective_forecast(
        db_p,
        model_version=CHALLENGER_ID,
        model_checksum_sha256="def456",
        city="Delhi",
        cutoff_tag="2300_IST_strict",
        issued_at_ist=datetime(2026, 12, 27, 22, 55, tzinfo=IST),
        target_date_ist="2026-12-28",
        input_sources=["data_gov_in_cpcb_realtime"],
        features_present=90,
        features_total=384,
        predicted_aqi=None,
        status="ISSUED",
        notes="Missing bg291 stations and 168h tensor",
    )
    assert blk["inserted"] is True
    assert blk["status"] == "BLOCKED_FEATURE_GAP"
    assert blk["feature_parity_status"] == "BLOCKED_MISSING_FEATURES"


def test_ground_truth_gate_suppression_and_milestone_pairing(tmp_path):
    db_p = tmp_path / "prosp_test3.db"
    # Reject <16h incomplete day (use separate date 2026-12-27 so immutable row doesn't collide with 2026-12-28 series)
    r_inc = record_canonical_outcome(
        db_p, city="Delhi", target_date_ist="2026-12-27",
        canonical_source="data_gov_in_cpcb_realtime",
        distinct_hours_obs=12, pollutants_valid_count=4, has_pm25_or_pm10=True, actual_aqi=260.0,
    )
    assert r_inc["validation_status"] == "INVALID_INCOMPLETE_HOURS"

    # Reject replay / modeled ground truth (separate date 2026-12-26)
    r_rep = record_canonical_outcome(
        db_p, city="Mumbai", target_date_ist="2026-12-26",
        canonical_source="cpcb_historical_replay",
        distinct_hours_obs=24, pollutants_valid_count=5, has_pm25_or_pm10=True, actual_aqi=120.0,
    )
    assert r_rep["validation_status"] == "INVALID_NON_CANONICAL_SOURCE"

    # Confirm immutable outcome cannot be overwritten
    r_dup = record_canonical_outcome(
        db_p, city="Delhi", target_date_ist="2026-12-27",
        canonical_source="data_gov_in_cpcb_realtime",
        distinct_hours_obs=24, pollutants_valid_count=4, has_pm25_or_pm10=True, actual_aqi=255.0,
    )
    assert r_dup["inserted"] is False and r_dup["validation_status"] == "INVALID_INCOMPLETE_HOURS"

    # Add 24 verified pairs -> percentages MUST still be suppressed!
    cities = ["Delhi", "Mumbai"]
    base_d = datetime(2026, 12, 28, tzinfo=IST)
    for i in range(24):
        tgt = (base_d + timedelta(days=i)).strftime("%Y-%m-%d")
        iss = base_d + timedelta(days=i - 1, hours=22, minutes=55)
        cty = cities[i % 2]
        actual = 80.0 + (i % 6) * 50.0  # spans <=100, 101-300, >300
        for mv, off in [(CHAMPION_ID, -8.0), (CHALLENGER_ID, -4.0), (DEPLOYED_OPS_ID, -15.0)]:
            record_prospective_forecast(
                db_p, model_version=mv, model_checksum_sha256="chk",
                city=cty, cutoff_tag="2300_IST_strict", issued_at_ist=iss, target_date_ist=tgt,
                input_sources=["data_gov_in_cpcb_realtime"],
                features_present=250 if mv == CHAMPION_ID else (380 if mv == CHALLENGER_ID else 140),
                features_total=252 if mv == CHAMPION_ID else (384 if mv == CHALLENGER_ID else 143),
                predicted_aqi=max(10.0, min(500.0, actual + off)),
                ci_low_80=max(0.0, actual + off - 25.0), ci_high_80=min(500.0, actual + off + 25.0),
                probs={"low": 0.1, "mod": 0.5, "high": 0.4 if actual > 250 else 0.02},
                inference_latency_ms=42.0,
            )
        record_canonical_outcome(
            db_p, city=cty, target_date_ist=tgt,
            canonical_source="data_gov_in_cpcb_realtime",
            distinct_hours_obs=20, pollutants_valid_count=4, has_pm25_or_pm10=True, actual_aqi=actual,
        )

    rep24 = build_prospective_comparison_report(db_p, include_recall=False, bootstrap_B=100)
    assert rep24["counts"]["verified_pairs"] == 24
    assert rep24["percentages_suppressed"] is True
    assert rep24["metrics"] is None
    assert rep24["milestones"][0] == {"target": 25, "reached": False, "monitoring_only": True}

    # Add 25th verified pair -> milestone 25 reached & interim metrics computed (still INCONCLUSIVE!)
    tgt25 = (base_d + timedelta(days=24)).strftime("%Y-%m-%d")
    iss25 = base_d + timedelta(days=23, hours=22, minutes=55)
    for mv, off in [(CHAMPION_ID, -8.0), (CHALLENGER_ID, -4.0)]:
        record_prospective_forecast(
            db_p, model_version=mv, model_checksum_sha256="chk",
            city="Patna", cutoff_tag="2300_IST_strict", issued_at_ist=iss25, target_date_ist=tgt25,
            input_sources=["data_gov_in_cpcb_realtime"],
            features_present=250 if mv == CHAMPION_ID else 380,
            features_total=252 if mv == CHAMPION_ID else 384,
            predicted_aqi=310.0 + off,
            ci_low_80=280.0, ci_high_80=340.0,
            probs={"low": 0.0, "mod": 0.2, "high": 0.8},
            inference_latency_ms=50.0,
        )
    record_canonical_outcome(
        db_p, city="Patna", target_date_ist=tgt25,
        canonical_source="data_gov_in_cpcb_realtime",
        distinct_hours_obs=18, pollutants_valid_count=4, has_pm25_or_pm10=True, actual_aqi=315.0,
    )
    rep25_pub = build_prospective_comparison_report(db_p, include_recall=False, bootstrap_B=100)
    assert rep25_pub["counts"]["verified_pairs"] == 25
    assert rep25_pub["percentages_suppressed"] is False
    assert rep25_pub["milestones"][0]["reached"] is True
    assert rep25_pub["decision"] == "INCONCLUSIVE_CONTINUE_COLLECTION"
    assert "hr_recall_pct" not in rep25_pub["metrics"][CHAMPION_ID]
    assert rep25_pub["paired_bootstrap_ci"]["n_7day_blocks"] >= 2

    # Separate operational tier still suppressed at 24 verified rows
    assert rep25_pub["deployed_ops_separate"]["verified"] == 24
    assert rep25_pub["deployed_ops_separate"]["percentages_suppressed"] is True

    # Full technical report flag exposes recall/FAR cleanly
    rep25_full = build_prospective_comparison_report(db_p, include_recall=True, bootstrap_B=100)
    assert "hr_recall_pct" in rep25_full["metrics"][CHAMPION_ID]
    assert "by_region" in rep25_pub["metrics"][CHAMPION_ID]
    assert "by_season" in rep25_pub["metrics"][CHAMPION_ID]
    assert rep25_pub["operational_reliability"]["forecast_availability_pct"] == 100.0
    assert rep25_pub["counts"]["invalid_outcomes"] == 2
    from src.prospective_e1_v381 import render_milestone_markdown_report
    md = render_milestone_markdown_report(rep25_pub)
    assert "INCONCLUSIVE_CONTINUE_COLLECTION" in md and CHAMPION_ID in md


def test_prospective_api_and_protocol_routes():
    import json
    import app as airseva_app

    client = airseva_app.app.test_client()
    r = client.get("/api/prospective/e1-comparison")
    assert r.status_code == 200
    j = json.loads(r.get_data(as_text=True))
    assert j["champion_id"] == CHAMPION_ID
    assert j["challenger_id"] == CHALLENGER_ID
    assert j["percentages_suppressed"] is True
    assert j["decision"] == "INCONCLUSIVE_CONTINUE_COLLECTION"
    assert client.get("/reports/download/PROSPECTIVE_LIVE_VALIDATION_PROTOCOL.md").status_code == 200
    assert client.get("/reports/download/prospective_protocol_and_manifest.json").status_code == 200
    r_html = client.get("/evaluation")
    assert r_html.status_code == 200
    html = r_html.get_data(as_text=True)
    assert "Prospective Live Champion vs Challenger" in html
    assert 'style="' not in html


def test_strict_2300_cutoff_and_mandatory_feature_enforcement(tmp_path):
    from src.prospective_e1_v381 import FALLBACK_OPS_ID
    from src.v381_live_feature_extractor import classify_v381_feature_family

    db_p = tmp_path / "prosp_strict.db"
    # Post-23:00 observation MUST be rejected even when issued before midnight!
    with pytest.raises(ValueError, match="Strict 23:00 IST violation"):
        record_prospective_forecast(
            db_p,
            model_version=CHAMPION_ID,
            model_checksum_sha256="chk",
            city="Delhi",
            cutoff_tag="2300_IST_strict",
            issued_at_ist=datetime(2026, 12, 27, 23, 15, tzinfo=IST),
            target_date_ist="2026-12-28",
            obs_availability_ts="2026-12-27T23:05:00+05:30",
            input_sources=["data_gov_in_cpcb_realtime"],
            features_present=252,
            features_total=252,
            predicted_aqi=240.0,
        )

    # 96% parity (242/252 >= 90%) MUST still be BLOCKED_FEATURE_GAP when a mandatory feature misses!
    r_mand = record_prospective_forecast(
        db_p,
        model_version=CHAMPION_ID,
        model_checksum_sha256="chk",
        city="Delhi",
        cutoff_tag="2300_IST_strict",
        issued_at_ist=datetime(2026, 12, 27, 22, 55, tzinfo=IST),
        target_date_ist="2026-12-28",
        obs_availability_ts="2026-12-27T22:45:00+05:30",
        input_sources=["data_gov_in_cpcb_realtime"],
        features_present=242,
        features_total=252,
        missing_mandatory_features=["AQI_lag_1"],
        predicted_aqi=240.0,
    )
    assert r_mand["status"] == "BLOCKED_FEATURE_GAP"
    assert r_mand["feature_parity_status"] == "BLOCKED_MISSING_MANDATORY"

    # Separate fallback tier tracked independently from V3.8.1 and E1
    record_prospective_forecast(
        db_p,
        model_version=FALLBACK_OPS_ID,
        model_checksum_sha256="fbchk",
        city="Delhi",
        cutoff_tag="2300_IST_strict",
        issued_at_ist=datetime(2026, 12, 27, 22, 55, tzinfo=IST),
        target_date_ist="2026-12-28",
        obs_availability_ts="2026-12-27T22:45:00+05:30",
        input_sources=["open_meteo_nwp"],
        features_present=90,
        features_total=99,
        predicted_aqi=230.0,
    )
    rep = build_prospective_comparison_report(db_p, include_recall=False)
    assert rep["counts"]["verified_pairs"] == 0
    assert rep["counts"]["blocked_feature_gap"] == 1
    assert rep["fallback_ops_separate"]["issued"] == 1
    assert classify_v381_feature_family("v38_era5_blh_mean_lag5") == "era5_lag5"
    assert classify_v381_feature_family("fire_cnt_350km") == "firms_nrt"
    assert classify_v381_feature_family("v38_sp_near_aqi_20_22") == "spatial_peer"
