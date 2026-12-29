"""
Comprehensive Automated Test Suite for Air Seva (Section 26 Coverage).
"""

import json
import os
import sys
from datetime import datetime, timedelta
from unittest.mock import patch

import pandas as pd
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from app import app, calendar_svc, location_svc, predictor
from config import TEST_START_DATE, TRAIN_END_FEATURE_DATE, VAL_END_FEATURE_DATE, VAL_START_DATE
from src.advisory import build_personalized_advisory, reconcile_decision_level
from src.calendar_service import recommend_best_alternative_day
from src.data_loader import load_raw_datasets
from src.data_quality import assess_data_quality
from src.feature_engineering import build_single_day_feature_dict, build_supervised_dataset
from src.pollutant_forecaster import predict_tomorrow_pollutants
from src.preprocessing import compute_cpcb_aqi_from_hourly, compute_cpcb_indian_aqi, get_cpcb_category
from src.weather_fetcher import (
    _aggregate_open_meteo_hourly_aq,
    _extract_open_meteo_hourly_wx,
    clear_telemetry_cache,
)


@pytest.fixture
def client(tmp_path, monkeypatch):
    import app as app_mod
    from src.database import AirSevaDatabase
    from src.v3_monitoring import V3VerificationMonitor

    clear_telemetry_cache()
    test_db_path = str(tmp_path / "pytest_airseva.db")
    test_db = AirSevaDatabase(test_db_path)
    test_db.sync_locations(location_svc.registry)
    test_mon = V3VerificationMonitor(db_path=test_db_path)

    monkeypatch.setattr(app_mod, "db", test_db)
    monkeypatch.setattr(app_mod, "v3_monitor", test_mon)
    monkeypatch.setattr("src.v38_api_cache.OPS_CACHE_DB", tmp_path / "pytest_ops_cache.sqlite")
    monkeypatch.setattr("src.v34_cpcb_realtime.DATABASE_PATH", tmp_path / "pytest_rt_cpcb.sqlite")
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_cpcb_naqi_boundaries_and_missing_pollutant_handling():
    assert get_cpcb_category(35)["category"] == "Good"
    assert get_cpcb_category(85)["category"] == "Satisfactory"
    assert get_cpcb_category(150)["category"] == "Moderate"
    assert get_cpcb_category(250)["category"] == "Poor"
    assert get_cpcb_category(350)["category"] == "Very Poor"
    assert get_cpcb_category(450)["category"] == "Severe"
    assert get_cpcb_category(None)["category"] == "Data Unavailable"

    # Never substitute default AQI=100 when inputs missing or <3 pollutants
    empty_res = compute_cpcb_indian_aqi({})
    assert empty_res["aqi"] is None
    assert empty_res["meets_cpcb_minimum"] is False

    partial_res = compute_cpcb_indian_aqi({"NO2": 40.0, "SO2": 10.0})
    assert partial_res["aqi"] is None

    valid_res = compute_cpcb_indian_aqi({"PM2.5": 45.0, "PM10": 80.0, "NO2": 30.0})
    assert valid_res["meets_cpcb_minimum"] is True
    assert 50.0 <= valid_res["aqi"] <= 100.0
    assert valid_res["dominant_pollutant"] == "PM10"

    # Official hourly 24h mean (>=16h) & max 8h rolling (CO/O3 >=6/8h) checks
    sparse_hrs = [{"PM2.5": 50.0, "PM10": 70.0, "O3": 120.0} for _ in range(12)]
    sparse_res = compute_cpcb_aqi_from_hourly(sparse_hrs)
    assert sparse_res["aqi"] is None and sparse_res["completeness_ok"] is False

    full_hrs = [{"PM2.5": 40.0, "PM10": 60.0, "O3": (150.0 if 10 <= h < 18 else 20.0), "CO": 0.5} for h in range(24)]
    hourly_naqi = compute_cpcb_aqi_from_hourly(full_hrs)
    assert hourly_naqi["meets_cpcb_minimum"] is True
    assert hourly_naqi["averaging_concentrations"]["O3"] == 150.0  # Max 8h block, not 24h mean!
    assert hourly_naqi["dominant_pollutant"] == "O3"


def test_issuance_cutoff_excludes_future_forecast_hours():
    times = [f"2026-12-15T{h:02d}:00" for h in range(24)]
    aq_json = {
        "hourly": {
            "time": times,
            "pm2_5": [50.0 if h <= 14 else 400.0 for h in range(24)],
            "pm10": [80.0] * 24,
            "nitrogen_dioxide": [25.0] * 24,
            "sulphur_dioxide": [10.0] * 24,
            "carbon_monoxide": [800.0] * 24,
            "ozone": [30.0] * 24,
        }
    }
    wx_json = {
        "hourly": {
            "time": times,
            "temperature_2m": [20.0] * 24, "relative_humidity_2m": [55.0] * 24,
            "dew_point_2m": [11.0] * 24, "surface_pressure": [1010.0] * 24,
            "precipitation": [0.0] * 24, "rain": [0.0] * 24,
            "wind_speed_10m": [5.0] * 24, "wind_gusts_10m": [10.0] * 24,
            "wind_direction_10m": [270.0] * 24, "shortwave_radiation": [200.0] * 24,
            "boundary_layer_height": [120.0 if h <= 14 else 999.0 for h in range(24)],
        }
    }
    daily_aq, completed_hrs, aq_excl = _aggregate_open_meteo_hourly_aq(aq_json, cutoff_ts_str="2026-12-15T14:00")
    daily_wx, latest_blh, wx_excl = _extract_open_meteo_hourly_wx(wx_json, cutoff_ts_str="2026-12-15T14:00")
    assert aq_excl == 9 and wx_excl == 9
    assert len(completed_hrs) == 15
    assert daily_aq[0]["is_partial_day"] is True
    assert daily_aq[0]["completed_hours"] == 15
    assert daily_aq[0]["PM2.5"] == 50.0  # Future 400 ug/m3 strictly excluded!
    assert latest_blh == 120.0  # Strictly cutoff BLH, never future 999m!


def test_data_quality_freshness_stale_and_unsupported():
    fresh_ts = datetime.now().strftime("%Y-%m-%dT%H:%M")
    ok_dq = assess_data_quality(fresh_ts, [], "trained_city", "modeled_atmospheric_estimate")
    assert ok_dq["can_predict"] is True
    assert ok_dq["reliability_status"] == "reliable"

    stale_ts = (datetime.now() - timedelta(hours=72)).strftime("%Y-%m-%dT%H:%M")
    stale_dq = assess_data_quality(stale_ts, [], "trained_city")
    assert stale_dq["can_predict"] is False
    assert stale_dq["reliability_status"] == "unavailable_stale_or_missing"

    miss_crit = assess_data_quality(fresh_ts, ["AQI", "PM2.5"], "trained_city")
    assert miss_crit["can_predict"] is False

    unsup_dq = assess_data_quality(fresh_ts, [], "unsupported")
    assert unsup_dq["can_predict"] is False
    assert unsup_dq["reliability_status"] == "unsupported_location"


def test_timestamp_alignment_zero_leakage_and_inference_consistency():
    raw_cd, raw_wx, _ = load_raw_datasets()
    _, sup_df, audit = build_supervised_dataset(raw_cd, raw_wx, include_horizons=False)

    assert audit["aqi_above_500_count"] == 543
    assert sup_df["AQI"].max() <= 500.0
    assert ((sup_df["Tomorrow_Date"] - sup_df["Date"]) == pd.Timedelta(days=1)).all()
    assert ((sup_df["Date"] - sup_df["Date_lag_1"]) == pd.Timedelta(days=1)).all()
    assert ((sup_df["Date"] - sup_df["Date_lag_7"]) == pd.Timedelta(days=7)).all()

    train_mask = sup_df["Date"] <= pd.to_datetime(TRAIN_END_FEATURE_DATE)
    val_mask = (sup_df["Date"] >= pd.to_datetime(VAL_START_DATE)) & (
        sup_df["Date"] <= pd.to_datetime(VAL_END_FEATURE_DATE)
    )
    assert (sup_df.loc[train_mask, "Tomorrow_Date"] < pd.to_datetime(VAL_START_DATE)).all()
    assert (sup_df.loc[val_mask, "Tomorrow_Date"] < pd.to_datetime(TEST_START_DATE)).all()

    # Single-day inference feature builder consistency without hardcoded NH3/NO/NOx
    ref = "2026-12-08"
    aq_series = [
        {"date": f"2026-12-0{d}", "AQI": 120.0 + d, "PM2.5": 55.0, "PM10": 95.0, "NO2": 25.0, "SO2": 10.0, "CO": 0.9, "O3": 35.0}
        for d in range(1, 9)
    ]
    wx_series = [
        {
            "date": f"2026-12-0{d}",
            "temperature_2m_max": 26.0, "temperature_2m_min": 14.0, "temperature_2m_mean": 20.0,
            "relative_humidity_2m_mean": 60.0, "dew_point_2m_mean": 12.0, "surface_pressure_mean": 1005.0,
            "precipitation_sum": 0.0, "rain_sum": 0.0, "wind_speed_10m_max": 10.0,
            "wind_speed_10m_mean": 6.0, "wind_gusts_10m_max": 15.0, "wind_direction_10m_dominant": 270.0,
            "shortwave_radiation_sum": 14.0,
        }
        for d in range(1, 9)
    ]
    feats, missing = build_single_day_feature_dict(aq_series, wx_series, reference_date=ref)
    assert feats is not None
    assert "NH3" not in feats and "NO" not in feats and "NOx" not in feats
    assert len(missing) == 0


def test_models_intervals_pollutants_and_advisory():
    ms = predictor.metrics_summary
    assert ms["reproduced_v2_benchmark"]["classification_general_accuracy_pct"] == 88.57
    assert ms["reproduced_v2_benchmark"]["classification_sensitive_hr_recall_pct"] == 89.89
    assert ms["reproduced_v2_benchmark"]["regression_r2"] == 0.9095
    assert ms["conformal_uncertainty"]["overlap_samples"] == 0
    assert len(predictor.horizon_conformal) == 7
    assert ms["shap_ensemble_audit"]["max_additivity_error_aqi"] < 1e-4
    assert "gb" not in ms["shap_ensemble_audit"]["active_weights"]
    assert "hgb" in ms["shap_ensemble_audit"]["active_weights"] and "catboost" in ms["shap_ensemble_audit"]["active_weights"]
    assert "SO2" in ms["pollutant_forecasters"]
    assert ms["dominant_pollutant_evaluation"]["evaluated_samples"] > 5000
    assert ms["decision_engine_audit"]["disagreement_rates"]["total_samples"] == 6038
    assert ms["cpcb_vs_cams_validation"]["available"] is True
    assert ms["fresh_holdout_evaluation"]["available"] is True
    assert "v3_evaluation" in ms and ms["equivalent_v1_v2_v3_comparison"]["test_samples"] == 15429

    snap = predictor.get_replay_snapshot("Delhi", preset="latest")
    out = predictor.predict_tomorrow_and_week(
        "Delhi",
        {"state": "Delhi", "supported_for_prediction": True, "coverage_label": "Trained", "coverage_status": "trained_city"},
        snap["features"],
        {"can_predict": True, "reliability_status": "reliable_historical_replay", "observation_type": "historical_cpcb_ground_replay"},
        snap["reference_date"],
        "cpcb_historical_replay",
        snap["reference_date"],
    )
    assert "hgb" in out["shap_explanation"]["method"]
    assert out["shap_explanation"]["additivity_error_aqi"] < 0.01
    assert all("Split-Conformal" in w["prediction_interval"]["method"] for w in out["weekly_forecasts"])

    X = predictor._build_feature_row("Delhi", snap["features"])
    pf = out["pollutant_forecasts"]
    assert pf["predicted_dominant_pollutant"] in ("PM2.5", "PM10", "NO2", "SO2", "CO", "O3")

    # Reconciliation & Personalized health adjustments
    adult_walk = reconcile_decision_level(145.0, 1, 0.05, 190.0, health_profile="healthy_adult", activity="walking", duration_minutes=20)
    asthma_jog = reconcile_decision_level(145.0, 1, 0.05, 190.0, health_profile="asthma", activity="jogging", duration_minutes=60)
    assert adult_walk["recommendation"] == "GO WITH CAUTION"
    assert asthma_jog["recommendation"] == "LIMIT OUTDOOR ACTIVITIES"

    # Regression-classification disagreement protective escalation
    disagree = reconcile_decision_level(235.0, 2, 0.55, 290.0, health_profile="asthma", activity="walking", duration_minutes=30)
    assert disagree["recommendation"] == "STAY INDOORS IF POSSIBLE"

    unavail_adv = build_personalized_advisory("Test", None, None, None, None, {}, reliability_status="unavailable_stale_or_missing")
    assert unavail_adv["recommendation"] == "DATA UNAVAILABLE / UNCERTAIN"


def test_location_registry_and_calendar_integrity():
    states = location_svc.get_states()
    assert len(states) >= 20
    karnataka_cities = location_svc.get_cities("Karnataka")
    assert any(c["city"] == "Bengaluru" for c in karnataka_cities)

    vijay = location_svc.get_location("Vijayawada")
    assert vijay is not None
    assert vijay["supported_for_prediction"] is True
    assert vijay["train_samples"] > 0

    # Past historical 2026 XKDR month vs distant seasonal month separation
    arch_cal = calendar_svc.build_monthly_calendar("Delhi", year=2025, month=11)
    assert arch_cal["summary"]["ground_observed_high_risk_days"] > 0
    assert arch_cal["summary"]["forecast_lower_risk_days"] == 0

    # Verify historical dominant pollutant ranked by CPCB sub-index (NOT raw magnitude PM10 vs PM2.5)
    cells_with_dom = [c for wk in arch_cal["weeks"] for c in wk if c.get("in_month") and c.get("dominant_pollutant")]
    assert any(c["dominant_pollutant"] == "PM2.5" for c in cells_with_dom)

    future_cal = calendar_svc.build_monthly_calendar("Delhi", year=2027, month=6)
    assert future_cal["summary"]["seasonal_outlook_days"] == 30
    assert "Good" in future_cal["seasonal_climatology"]["category_probabilities_pct"]
    assert future_cal["seasonal_climatology"]["observed_days"] > 0
    fut_cells = [c for wk in future_cal["weeks"] for c in wk if c.get("in_month")]
    assert all(c["aqi"] is None for c in fut_cells)  # Strictly never fabricate distant daily AQI
    assert all("Seasonal" in c["information_type"] for c in fut_cells)

    # Alternative day recommender never suggests a worse-AQI day than tomorrow
    sample_wk = [
        {"city": "Test", "horizon_days": 1, "target_date": "2026-12-09", "weekday": "Wednesday", "validated_enabled": True, "predicted_aqi": 140.0, "predicted_risk_tier": 1, "high_risk_probability": 0.03},
        {"city": "Test", "horizon_days": 2, "target_date": "2026-12-10", "weekday": "Thursday", "validated_enabled": True, "predicted_aqi": 187.0, "predicted_risk_tier": 1, "high_risk_probability": 0.05},
    ]
    no_worse = recommend_best_alternative_day(sample_wk, current_target_date="2026-12-09")
    assert no_worse["found"] is False

    cleaner_wk = sample_wk + [
        {"city": "Test", "horizon_days": 3, "target_date": "2026-12-11", "weekday": "Friday", "validated_enabled": True, "predicted_aqi": 78.0, "predicted_risk_tier": 0, "high_risk_probability": 0.01},
    ]
    cleaner = recommend_best_alternative_day(cleaner_wk, current_target_date="2026-12-09")
    assert cleaner["found"] is True
    assert cleaner["best_date"] == "2026-12-11"


def test_flask_pages_security_and_removed_routes(client):
    for route, snippet in [
        ("/", b"Air Seva"),
        ("/planner", b"Monthly Outdoor Activity Planner"),
        ("/evaluation", b"Genuine Model Evaluation"),
        ("/about", b"Scientific Methodology"),
    ]:
        r = client.get(route)
        assert r.status_code == 200
        assert snippet in r.data
        assert "Content-Security-Policy" in r.headers
        assert "'unsafe-inline'" not in r.headers["Content-Security-Policy"]
        assert r.headers.get("X-Frame-Options") == "DENY"

    # Removed unnecessary routes must return 404 & station select must not appear on /
    home_html = client.get("/").data
    assert b'id="dash-station"' not in home_html
    for removed in ("/simulator", "/compare", "/network"):
        assert client.get(removed).status_code == 404


def test_end_to_end_apis_and_offline_handling(client):
    assert client.get("/api/states").status_code == 200
    assert client.get("/api/cities?state=Delhi").status_code == 200
    assert client.get("/api/locations").status_code == 200
    assert client.get("/api/models/evaluation").status_code == 200
    assert client.get("/api/data/status").status_code == 200

    # Unsupported arbitrary city returns 404 & Vijayawada is now XKDR-trained and supported
    assert client.get("/api/forecast/tomorrow?city=UnsupportedTestCity").status_code == 404
    vj = client.get("/api/forecast/tomorrow?city=Vijayawada&mode=replay").get_json()
    assert vj["available"] is True
    assert "airseva-v3" in vj["model_version"]

    # Monitoring verification & immutable prediction logging check
    mon = client.get("/api/monitoring/verification")
    assert mon.status_code == 200
    mj = mon.get_json()
    assert mj["active_registry"]["active_champion"] == "v3"
    # On an isolated empty temp DB, auto-seeding historical Oct-Nov 2026 rows uses airseva_v3_supervised.parquet
    sup_pq = os.path.join(PROJECT_ROOT, "data", "processed", "airseva_v3_supervised.parquet")
    if os.path.exists(sup_pq):
        assert mj["counts"]["verified_forecasts"] > 500
        assert mj["counts"]["pending_verification"] > 0
        assert mj["rolling_30d"]["samples"] > 100
    else:
        assert "verified_forecasts" in mj["counts"]
        assert "pending_verification" in mj["counts"]
        assert "samples" in mj["rolling_30d"]
    assert client.get("/figures/12_cams_domain_calibration.png").status_code == 200

    # Offline simulation in LIVE mode NEVER returns 2020 snapshot as live!
    with patch("src.weather_fetcher._http_get_json", side_effect=TimeoutError("Offline")):
        off = client.get("/api/forecast/tomorrow?city=Delhi&mode=live").get_json()
        assert off["available"] is False
        assert off["data_source"] == "unavailable"
        assert off["advisory"]["recommendation"] == "DATA UNAVAILABLE / UNCERTAIN"

    # Explicit Historical Research Replay returns full prediction, SHAP, pollutants & conformal interval
    rep = client.get("/api/forecast/tomorrow?city=Delhi&mode=replay&health_profile=asthma&activity=jogging&duration=45")
    assert rep.status_code == 200
    rj = rep.get_json()
    assert rj["available"] is True
    assert "replay" in rj["data_source"]
    assert rj["current_instant"]["category"] in ("Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe")
    assert rj["advisory"]["activity"] == "Jogging / Running"
    assert len(rj["weekly_forecasts"]) == 7
    assert "top_contributions" in rj["shap_explanation"]

    wk = client.get("/api/forecast/weekly?city=Delhi&mode=replay")
    assert wk.status_code == 200
    assert len(wk.get_json()["weekly_forecasts"]) == 7

    adv = client.post(
        "/api/advisory",
        data=json.dumps({"city": "Delhi", "mode": "replay", "health_profile": "elderly", "activity": "walking", "duration_minutes": 30}),
        content_type="application/json",
    )
    assert adv.status_code == 200
    assert adv.get_json()["advisory"]["recommendation"] in (
        "GO OUTDOORS", "GO WITH CAUTION", "LIMIT OUTDOOR ACTIVITIES", "STAY INDOORS IF POSSIBLE", "DATA UNAVAILABLE / UNCERTAIN"
    )

    exp = client.get("/api/models/explanation?city=Delhi&mode=replay")
    assert exp.status_code == 200
    assert len(exp.get_json()["global_shap_top20"]) > 0

    cal_day = client.get("/api/calendar/day?city=Delhi&date=2019-11-05")
    assert cal_day.status_code == 200
    assert cal_day.get_json()["day"]["aqi"] is not None


def test_v3_verification_monitoring_and_cams_specialist(client, tmp_path):
    from src.v3_monitoring import V3VerificationMonitor

    # 1. Immutable forecast logging + reconciliation preserves original forecast
    db_tmp = tmp_path / "test_mon.db"
    mon = V3VerificationMonitor(db_path=db_tmp)
    pid = mon.log_prediction(
        city="Delhi",
        forecast_date="2026-12-01",
        horizon=1,
        model_version="airseva-v3.0",
        source_tier="cpcb_ground",
        reliability_status="High",
        predicted_aqi=240.0,
        lower_bound=205.0,
        upper_bound=275.0,
        prediction_id="immutable_test_1",
    )
    assert pid == "immutable_test_1"
    # Second write with same prediction_id must NOT overwrite original forecast
    mon.log_prediction(
        city="Delhi", forecast_date="2026-12-01", horizon=1,
        model_version="airseva-v3.0", source_tier="cpcb_ground", reliability_status="High",
        predicted_aqi=99.0, lower_bound=80.0, upper_bound=120.0, prediction_id="immutable_test_1",
    )
    act_df = pd.DataFrame([{"City": "Delhi", "Date": "2026-12-01", "AQI": 255.0}])
    rec = mon.reconcile_with_actuals(act_df)
    assert rec["reconciled"] == 1
    with mon._connect() as con:
        row = con.execute("SELECT predicted_aqi, actual_aqi, absolute_error, category_correct FROM v3_predictions WHERE prediction_id='immutable_test_1'").fetchone()
    assert row["predicted_aqi"] == 240.0  # Original forecast strictly preserved!
    assert row["actual_aqi"] == 255.0
    assert row["absolute_error"] == 15.0
    assert row["category_correct"] == 1

    # 2. CAMS-to-Tomorrow-CPCB Operational Specialist routing when live telemetry uses Open-Meteo CAMS
    now_past = datetime.now() - timedelta(hours=1)
    ref_day_dt = now_past.date()
    ref_day = ref_day_dt.strftime("%Y-%m-%d")
    ts_str = now_past.strftime("%Y-%m-%dT%H:00")
    daily_aq = [
        {"date": (ref_day_dt - timedelta(days=d)).strftime("%Y-%m-%d"), "AQI": 150.0, "PM2.5": 50.0, "PM10": 85.0, "NO2": 22.0, "SO2": 10.0, "CO": 0.6, "O3": 75.0, "dominant_pollutant": "PM2.5"}
        for d in range(10, -1, -1)
    ]
    daily_wx = [
        {"date": (ref_day_dt - timedelta(days=d)).strftime("%Y-%m-%d"), "temperature_2m_mean": 20.0, "relative_humidity_2m_mean": 60.0, "wind_speed_10m_mean": 5.5, "wind_direction_10m_dominant": 270.0, "rain_sum": 0.0, "surface_pressure_mean": 1012.0}
        for d in range(10, -1, -1)
    ]
    mock_live = {
        "available": True,
        "reference_date": ref_day,
        "source": "open_meteo_cams_and_forecast",
        "observation_type": "modeled_atmospheric_estimate",
        "source_label": "Mocked Live Open-Meteo CAMS",
        "latest_timestamp": ts_str,
        "forecast_issued_at_ist": f"{ts_str}+05:30",
        "observation_cutoff_ist": ts_str,
        "completed_hours_today": int(now_past.hour) + 1,
        "future_hours_excluded": 23 - int(now_past.hour),
        "is_partial_day": True,
        "missing_features": [],
        "features": {"AQI": 150.0, "PM2.5": 50.0},
        "current_instant": {"aqi": 150.0, "category": "Moderate", "pollutants": {"PM2.5": 50.0}, "boundary_layer_height_m": 400.0},
        "daily_aq_series": daily_aq,
        "daily_wx_series": daily_wx,
        "hourly_aq": [{"time": ts_str, "PM2.5": 58.0, "PM10": 90.0, "NO2": 25.0, "CO": 0.7, "O3": 40.0}],
    }
    with patch("app.fetch_recent_city_observations", return_value=mock_live), patch(
        "app.fetch_realtime_cpcb_data_gov",
        return_value={"available": False, "status": "missing_credentials", "cities": {}},
    ):
        r = client.get("/api/forecast/tomorrow?city=Delhi&mode=live&health_profile=asthma")
        assert r.status_code == 200
        j = r.get_json()
        assert j["available"] is True
        assert "cams-specialist" in j["model_version"]
        assert j["data_quality"]["reliability_status"] == "modeled_cams_calibrated"
        assert len(j["weekly_forecasts"]) == 7


def test_v3_classification_feature_parity_and_champion_preserved():
    from src.v3_cls_features import FEATURE_GROUPS, add_classification_features_df, compute_classification_features_for_row, fit_train_priors

    sup_pq = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "processed", "airseva_v3_supervised.parquet")
    if os.path.exists(sup_pq):
        df_all = pd.read_parquet(sup_pq).sort_values(["Date", "City"]).reset_index(drop=True)
        priors = fit_train_priors(df_all[df_all["Date"] <= "2023-12-23"])
        sub = df_all[df_all["City"] == "Delhi"].tail(30).copy().reset_index(drop=True)
        df_fe = add_classification_features_df(sub, priors)
        last_row = df_fe.iloc[-1]
        hist = [{"date": str(r["Date"])[:10], "AQI": float(r["AQI"])} for _, r in df_fe.iloc[-14:].iterrows()]
        single = compute_classification_features_for_row("Delhi", str(last_row["Date"])[:10], last_row.to_dict(), hist, priors)

        all_cols = [c for g in FEATURE_GROUPS.values() for c in g]
        for col in all_cols:
            v1, v2 = last_row[col], single[col]
            if pd.isna(v1) and pd.isna(v2):
                continue
            assert abs(float(v1) - float(v2)) < 1e-6, f"Parity mismatch on {col}: {v1} vs {v2}"

    root = os.path.dirname(os.path.dirname(__file__))
    assert os.path.exists(os.path.join(root, "CLASSIFICATION_OPTIMIZATION_REPORT.md"))
    assert os.path.exists(os.path.join(root, "reports", "classification_opt", "feature_ablation_results.csv"))
    assert os.path.exists(os.path.join(root, "reports", "classification_opt", "task5_model_comparison_test.csv"))
    # Preserved active V3 champion bundle (retired v3_baseline_backup pruned during storage cleanup)
    assert os.path.exists(os.path.join(root, "artifacts", "v3_champion", "v3_classifier_bundle.joblib"))


def test_v32_spatial_station_and_prospective_integrity():
    import json
    from src.v32_spatial_station_pipeline import AIR_BASIN_MAP

    root = os.path.dirname(os.path.dirname(__file__))
    v32_rep = os.path.join(root, "reports", "v32_opt", "v32_final_evaluation.json")
    assert os.path.exists(os.path.join(root, "V32_OPTIMIZATION_REPORT.md"))
    assert os.path.exists(v32_rep)
    assert os.path.exists(os.path.join(root, "reports", "v32_opt", "v32_comparison_all_windows.csv"))
    assert os.path.exists(os.path.join(root, "reports", "figures", "v32_prospective_pr_roc.png"))
    with open(v32_rep, "r") as f:
        rep = json.load(f)
    assert rep["windows"]["prospective_2026_all"]["N"] == 7050
    assert rep["windows"]["untouched_feb_nov_2026"]["N"] == 6331
    assert rep["track1_pareto_promoted"] is False
    # Verify V3.0 champion registry remains intact & untouched
    with open(os.path.join(root, "artifacts", "champion_registry.json"), "r") as f:
        reg = json.load(f)
    assert reg["active_champion"] == "v3"
    assert AIR_BASIN_MAP["Delhi"] == AIR_BASIN_MAP["Gurugram"] == 0


def test_v33_live_parity_firms_and_horizon_separation(monkeypatch):
    from datetime import datetime, timedelta
    from pathlib import Path
    import joblib
    import numpy as np
    import pyarrow.parquet as pq
    from src.v33_live_helpers import extract_v33_live_extras
    from src.v33_fire_pipeline import _haversine_bearing_vec
    from src.v33_cams_specialist import predict_v33_cams_live
    import src.weather_fetcher as wf

    today_dt = datetime.now().replace(hour=18, minute=0, second=0, microsecond=0)
    today_s = today_dt.strftime("%Y-%m-%d")
    tom_s = (today_dt + timedelta(days=1)).strftime("%Y-%m-%d")
    cutoff = today_dt
    aq_times = [f"{today_s}T{h:02d}:00" for h in range(24)]
    wx_times = [f"{today_s}T{h:02d}:00" for h in range(24)] + [f"{tom_s}T{h:02d}:00" for h in range(24)]
    aq_mock = {
        "hourly": {
            "time": aq_times,
            "pm10": [150.0] * 24,
            "pm2_5": [95.0] * 24,
            "carbon_monoxide": [1200.0] * 24,
            "nitrogen_dioxide": [42.0] * 24,
            "sulphur_dioxide": [12.0] * 24,
            "ozone": [35.0] * 24,
            "dust": [28.0] * 24,
            "aerosol_optical_depth": [0.72] * 24,
        },
        "current": {"pm2_5": 95.0, "pm10": 150.0},
    }
    wx_mock = {
        "hourly": {
            "time": wx_times,
            "temperature_2m": [20.0] * 48,
            "relative_humidity_2m": [65.0] * 48,
            "dew_point_2m": [13.0] * 48,
            "surface_pressure": [1012.0] * 48,
            "precipitation": [0.0] * 48,
            "rain": [0.0] * 48,
            "wind_speed_10m": [6.0] * 24 + [9.5] * 24,
            "wind_gusts_10m": [11.0] * 48,
            "wind_direction_10m": [315.0] * 48,
            "shortwave_radiation": [220.0] * 48,
            "boundary_layer_height": [380.0] * 24 + [520.0] * 24,
            "cloud_cover": [15.0] * 48,
        }
    }

    extras = extract_v33_live_extras("Delhi", aq_mock, wx_mock, cutoff_dt_ist=cutoff, fetch_firms=False)
    # Strictly excludes hours > 18:00 (00..18 inclusive = 19 hours!)
    assert len(extras["hourly_aq"]) == 19
    assert all(r["hour"] <= 18 for r in extras["hourly_aq"])
    assert extras["daily_cams_dust"][0]["cams_dust_mean"] == 28.0
    assert extras["daily_blh"][0]["blh_mean"] == 380.0
    assert extras["tomorrow_wx_forecast"]["target_date"] == tom_s
    assert extras["tomorrow_wx_forecast"]["fc_t1_wind_mean"] == 9.5
    assert extras["tomorrow_wx_forecast"]["fc_t1_blh_mean"] == 520.0

    # Mock Open-Meteo network in fetch_recent_city_observations and check full parity keys
    monkeypatch.setattr(wf, "_http_get_json", lambda url, timeout=12: aq_mock if "air-quality" in url else wx_mock)
    live = wf.fetch_recent_city_observations("Delhi", past_days=2)
    assert isinstance(live.get("hourly_aq"), list) and len(live["hourly_aq"]) > 0
    assert "tomorrow_wx_forecast" in live and "daily_blh" in live and "daily_cams_dust" in live
    assert live["future_hours_excluded"]["wx_hours"] > 0

    # Horizon Leakage Guard: 23:00 IST matrix MUST NOT contain morn_* overnight fields
    sup_23 = Path("data/processed/airseva_v33_supervised.parquet")
    sup_06 = Path("data/processed/airseva_v33_morning06_supervised.parquet")
    if sup_23.exists() and sup_06.exists():
        cols_23 = set(pq.read_schema(sup_23).names)
        cols_06 = set(pq.read_schema(sup_06).names)
        assert not any(c.startswith("morn_") for c in cols_23)
        assert {"morn_AQI_00_05", "morn_AQI_04_05", "morn_blh_early_00_05"}.issubset(cols_06)

    # Bearing check: Delhi -> Ludhiana (~30.9N, 75.85E) lies NNW (~320-340 deg)
    dist, brng = _haversine_bearing_vec(28.65, 77.23, np.array([30.90]), np.array([75.85]))
    assert 250.0 <= float(brng[0]) <= 360.0 and 200.0 <= float(dist[0]) <= 350.0

    # Promoted V3.3 CAMS Specialist inference test
    cams_p = Path("artifacts/v3_champion/v3_cams_specialist_bundle.joblib")
    bun = joblib.load(cams_p)
    if bun.get("version") == "v3.3":
        mock_live = {
            "daily_aq_series": [{"date": today_s, "AQI": 180.0, "PM2.5": 84.0, "PM10": 140.0, "NO2": 40.0, "SO2": 12.0, "CO": 1.1, "O3": 35.0}],
            "daily_wx_series": [{"date": today_s, "temperature_2m_mean": 17.5, "relative_humidity_2m_mean": 68.0, "wind_speed_10m_mean": 6.5, "wind_direction_10m_dominant": 310.0, "surface_pressure_mean": 1014.0, "rain_sum": 0.0}],
            "hourly_aq": extras["hourly_aq"],
            "daily_blh": extras["daily_blh"],
            "daily_cams_dust": extras["daily_cams_dust"],
            "tomorrow_wx_forecast": extras["tomorrow_wx_forecast"],
            "live_firms": {"fire_upwind_frp": 120.0, "fire_frp_350km": 240.0, "fire_cnt_150km": 3.0},
        }
        res = predict_v33_cams_live(bun, mock_live, "Delhi", today_s, use_sensitive=False)
        assert 0.0 <= res["pred_aqi"] <= 500.0
        assert abs(float(res["probs"].sum()) - 1.0) < 1e-4
        assert res["risk_tier"] in (0, 1, 2)


# ---------------------------------------------------------------------------
# AirSeva V3.4 — Operational Data Integration, CTM & Morning Updater Tests
# ---------------------------------------------------------------------------

def test_v34_cpcb_realtime_missing_credentials_and_aggregation(monkeypatch):
    from datetime import datetime, timedelta, timezone
    from src.v34_cpcb_realtime import aggregate_data_gov_records, fetch_realtime_cpcb_data_gov

    monkeypatch.delenv("DATA_GOV_IN_API_KEY", raising=False)
    res = fetch_realtime_cpcb_data_gov()
    assert res["available"] is False
    assert res["status"] == "missing_credentials"
    assert "registration_url" in res
    assert res["cities"] == {}

    ist = timezone(timedelta(hours=5, minutes=30))
    now_ist = datetime(2026, 12, 16, 10, 0, 0, tzinfo=ist)
    fresh_ts = (now_ist - timedelta(hours=1)).strftime("%d-%m-%Y %H:%M:%S")
    stale_ts = (now_ist - timedelta(hours=10)).strftime("%d-%m-%Y %H:%M:%S")

    mock_records = [
        {"city": "Gurgaon", "station": "S1", "pollutant_id": "PM2.5", "pollutant_avg": "140", "last_update": fresh_ts, "state": "Haryana"},
        {"city": "Gurgaon", "station": "S1", "pollutant_id": "PM10", "pollutant_avg": "210", "last_update": fresh_ts, "state": "Haryana"},
        {"city": "Gurgaon", "station": "S1", "pollutant_id": "NO2", "pollutant_avg": "45", "last_update": fresh_ts, "state": "Haryana"},
        {"city": "Patna", "station": "P1", "pollutant_id": "PM2.5", "pollutant_avg": "310", "last_update": stale_ts, "state": "Bihar"},
    ]
    agg = aggregate_data_gov_records(mock_records, now_ist=now_ist, max_age_hours=6.0)
    assert "Gurugram" in agg
    assert agg["Gurugram"]["is_stale"] is False
    assert agg["Gurugram"]["sub_indices"]["PM2.5"] == 140.0
    assert agg["Gurugram"]["sub_indices"]["PM10"] == 210.0
    assert agg["Gurugram"]["concentrations"]["PM2.5"] == 71.818 or round(agg["Gurugram"]["concentrations"]["PM2.5"], 2) == 71.82
    assert agg["Gurugram"]["cpcb_aqi"] == 210.0
    assert agg["Gurugram"]["dominant_pollutant"] == "PM10"
    assert "Patna" not in agg  # strictly excludes >6h stale records


def test_v34_silam_ctm_unit_conversion_and_cams_future_split():
    from datetime import datetime, timedelta, timezone
    from src.v34_ctm_fetcher import extract_live_cams_future_forecasts, parse_silam_csv_to_daily

    # 1.0e-7 kg/m3 == 100.0 ug/m3 PM2.5; 2.0e-7 kg/m3 == 200.0 ug/m3 PM10
    csv_txt = (
        "time,latitude[unit=\"degrees_north\"],longitude[unit=\"degrees_east\"],"
        "cnc_PM2_5[unit=\"kg m-3\"],cnc_PM10[unit=\"kg m-3\"],"
        "vmr_NO2_gas[unit=\"mol mol-1\"],vmr_O3_gas[unit=\"mol mol-1\"],"
        "vmr_CO_gas[unit=\"mol mol-1\"],ocd_part_w550[unit=\"1\"],BLH[unit=\"m\"]\n"
        "2026-12-16T18:30:00Z,28.61,77.20,1.0e-7,2.0e-7,2.0e-8,4.0e-8,1.0e-6,0.45,350.0\n"
        "2026-12-17T06:30:00Z,28.61,77.20,1.0e-7,2.0e-7,2.0e-8,4.0e-8,1.0e-6,0.55,650.0\n"
    )
    parsed = parse_silam_csv_to_daily(csv_txt, target_date_ist="2026-12-17", city="Delhi")
    assert parsed is not None
    assert parsed["silam_PM2.5"] == 100.0
    assert parsed["silam_PM10"] == 200.0
    assert parsed["silam_BLH"] == 500.0
    assert parsed["silam_AQI"] > 200.0

    ist = timezone(timedelta(hours=5, minutes=30))
    cutoff = datetime(2026, 12, 16, 12, 0, 0, tzinfo=ist)
    aq_json = {
        "hourly": {
            "time": ["2026-12-16T11:00", "2026-12-16T18:00", "2026-12-17T08:00", "2026-12-18T09:00"],
            "pm2_5": [999.0, 50.0, 80.0, 40.0],
            "pm10": [999.0, 90.0, 140.0, 70.0],
            "carbon_monoxide": [500.0, 600.0, 1200.0, 800.0],
            "nitrogen_dioxide": [20.0, 25.0, 35.0, 18.0],
            "sulphur_dioxide": [10.0, 12.0, 14.0, 8.0],
            "ozone": [30.0, 40.0, 60.0, 35.0],
            "dust": [5.0, 6.0, 10.0, 4.0],
            "aerosol_optical_depth": [0.3, 0.3, 0.5, 0.2],
        }
    }
    outlook = extract_live_cams_future_forecasts(aq_json, cutoff)
    assert "2026-12-16" not in outlook  # same day excluded strictly from future outlook
    assert "2026-12-17" in outlook and "2026-12-18" in outlook
    assert outlook["2026-12-17"]["fc_cams_PM2.5"] == 80.0
    assert outlook["2026-12-17"]["fc_cams_CO"] == 1.2


def test_v34_monitoring_separated_windows_and_morning_idempotence(tmp_path):
    from datetime import datetime, timedelta, timezone
    from src.location_service import LocationService
    from src.predictor import AirSevaPredictor
    from src.v3_monitoring import V3VerificationMonitor
    from src.v34_morning_updater import get_morning_update_status, run_morning_forecast_update

    db_file = tmp_path / "v34_test.db"
    monitor = V3VerificationMonitor(db_path=db_file)
    monitor.log_prediction(
        city="Delhi",
        forecast_date="2026-12-17",
        horizon=1,
        model_version="test-v3.3",
        source_tier="cpcb_ground",
        reliability_status="reliable",
        predicted_aqi=240.0,
        lower_bound=210.0,
        upper_bound=270.0,
        is_backtest=0,
        service_window="23:00_IST_next_day",
    )

    ist = timezone(timedelta(hours=5, minutes=30))
    pre_06 = datetime(2026, 12, 16, 5, 30, 0, tzinfo=ist)
    at_0615 = datetime(2026, 12, 16, 6, 15, 0, tzinfo=ist)
    at_0700 = datetime(2026, 12, 16, 7, 0, 0, tzinfo=ist)

    predictor = AirSevaPredictor()
    loc_svc = LocationService()

    def _mock_fetcher(city, past_days=10):
        snap = predictor.get_replay_snapshot(city, preset="latest")
        f = dict(snap["features"])
        return {
            "available": True,
            "city": city,
            "source": "mock_morning_telemetry",
            "observation_type": "modeled_atmospheric_estimate",
            "source_label": "Mock telemetry",
            "reference_date": "2026-12-15",
            "latest_timestamp": at_0615.isoformat(),
            "is_partial_day": True,
            "features": f,
            "missing_features": [],
            "daily_aq_series": [{"date": "2026-12-15", "AQI": f.get("AQI", 150.0), "PM2.5": f.get("PM2.5", 70.0)}],
            "daily_wx_series": [{"date": "2026-12-15", "temperature_2m_mean": 20.0, "wind_speed_10m_mean": 6.0}],
            "hourly_aq": [],
            "daily_blh": [],
            "daily_cams_dust": [],
            "tomorrow_wx_forecast": {},
            "nwp_daily_outlook": {},
            "cams_daily_outlook": {},
            "live_firms": {},
        }

    # Before 06:00 IST without force -> cleanly refuses issuance
    r_early = run_morning_forecast_update(
        predictor, loc_svc, monitor, _mock_fetcher, cities=["Delhi", "Patna"], force=False, now_ist=pre_06, fetch_realtime_cpcb=False
    )
    assert r_early["status"] == "before_0600_ist_window"
    assert r_early["issued_count"] == 0

    # At 06:15 IST -> issues 2 cities once
    r1 = run_morning_forecast_update(
        predictor, loc_svc, monitor, _mock_fetcher, cities=["Delhi", "Patna"], force=False, now_ist=at_0615, fetch_realtime_cpcb=False
    )
    assert r1["status"] == "completed"
    assert r1["issued_count"] == 2

    # At 07:00 IST -> idempotent skip, zero duplicate inserts
    r2 = run_morning_forecast_update(
        predictor, loc_svc, monitor, _mock_fetcher, cities=["Delhi", "Patna"], force=False, now_ist=at_0700, fetch_realtime_cpcb=False
    )
    assert r2["issued_count"] == 0
    assert r2["skipped_count"] == 2

    st = get_morning_update_status(now_ist=at_0700, db_path=str(db_file))
    assert st["issued_cities_count"] == 2
    assert st["status"] == "completed_today"

    dash = monitor.get_verification_dashboard()
    assert "by_service_window" in dash
    assert "06:00_IST_same_day" in dash["by_service_window"]
    assert "23:00_IST_next_day" in dash["by_service_window"]
    assert dash["by_service_window"]["06:00_IST_same_day"]["total_logged"] == 2


def test_v34_flask_morning_and_data_status_endpoints(client):
    resp_st = client.get("/api/data/status")
    assert resp_st.status_code == 200
    js = resp_st.get_json()
    assert "external_sources" in js
    for src_k in ("data_gov_in_cpcb", "cams_global_open_meteo", "fmi_silam_global_ctm", "iitm_ews_safar"):
        assert src_k in js["external_sources"]
    assert "morning_0600_status" in js

    resp_m = client.get("/api/forecast/morning?city=Delhi&mode=replay")
    assert resp_m.status_code == 200
    jm = resp_m.get_json()
    assert jm["service_window"] == "06:00_IST_same_day"
    assert jm["city"] == "Delhi"

    resp_bad = client.get("/api/forecast/morning?city=NotACity")
    assert resp_bad.status_code == 404


# ---------------------------------------------------------------------------
# AirSeva V3.5 — Operational Source Router, Intraday 12:00 & Preservation Tests
# ---------------------------------------------------------------------------

def test_v35_source_router_and_feature_parity():
    from src.predictor import AirSevaPredictor
    from src.v35_operational_router import apply_operational_source_routing, validate_feature_parity

    predictor = AirSevaPredictor()
    # Replay tier
    r_rep = apply_operational_source_routing("Delhi", "2026-12-17", 210.0, [0.1, 0.7, 0.2], mode="replay")
    assert r_rep["active_source_tier"] == "cpcb_historical_replay"
    assert r_rep["is_live_ground_anchored"] is True
    assert r_rep["fusion_applied"] is False

    # Real-time CPCB + CAMS + SILAM tier
    r_rt = apply_operational_source_routing(
        "Delhi", "2026-12-17", 220.0, [0.1, 0.6, 0.3],
        realtime_cpcb_city={"cpcb_aqi": 310.0, "is_stale": False},
        silam_fc={"silam_AQI": 280.0, "silam_PM2.5": 115.0, "silam_BLH": 300.0},
        wx_fc={"fc_t1_wind_mean": 4.5, "fc_t1_rh_mean": 72.0},
        mode="live",
    )
    assert r_rt["active_source_tier"] == "realtime_cpcb_plus_cams_ctm"
    assert r_rt["is_live_ground_anchored"] is True
    assert r_rt["fusion_applied"] is True
    assert r_rt["adjusted_aqi"] > 200.0

    # CAMS + SILAM hybrid tier (when real-time CPCB unavailable)
    r_cs = apply_operational_source_routing(
        "Delhi", "2026-12-17", 220.0, [0.1, 0.6, 0.3],
        realtime_cpcb_city=None,
        silam_fc={"silam_AQI": 280.0, "silam_PM2.5": 115.0, "silam_PM10": 180.0, "silam_NO2": 40.0, "silam_O3": 140.0, "silam_CO": 1.4, "silam_AOD": 0.6, "silam_BLH": 300.0},
        mode="live",
    )
    assert r_cs["active_source_tier"] == "cams_plus_silam_hybrid"
    assert r_cs["is_modeled_only"] is True
    assert r_cs["fusion_applied"] is True

    # CAMS-only fallback tier
    r_cm = apply_operational_source_routing("Delhi", "2026-12-17", 220.0, [0.1, 0.6, 0.3], realtime_cpcb_city=None, silam_fc=None, mode="live")
    assert r_cm["active_source_tier"] == "cams_modeled"
    assert r_cm["adjusted_aqi"] == 220.0

    # Feature parity check utility
    feats = list(predictor.v3_cams_bundle["features"])
    full_row = {f: 1.0 for f in feats}
    par = validate_feature_parity(feats, full_row)
    assert par["coverage_pct"] == 100.0 and par["missing_count"] == 0


def test_v35_intraday_1200_time_gating_and_flask_endpoints(tmp_path, client):
    from datetime import datetime, timedelta, timezone
    from src.location_service import LocationService
    from src.predictor import AirSevaPredictor
    from src.v3_monitoring import V3VerificationMonitor
    from src.v34_morning_updater import get_intraday_update_status, run_intraday_forecast_update

    db_file = tmp_path / "v35_intraday_test.db"
    monitor = V3VerificationMonitor(db_path=db_file)
    predictor = AirSevaPredictor()
    loc_svc = LocationService()

    ist = timezone(timedelta(hours=5, minutes=30))
    pre_12 = datetime(2026, 12, 16, 11, 30, 0, tzinfo=ist)
    at_1215 = datetime(2026, 12, 16, 12, 15, 0, tzinfo=ist)
    at_1300 = datetime(2026, 12, 16, 13, 0, 0, tzinfo=ist)

    def _mock_fetcher(city, past_days=10):
        snap = predictor.get_replay_snapshot(city, preset="latest")
        f = dict(snap["features"])
        return {
            "available": True, "city": city, "source": "mock_intraday",
            "observation_type": "modeled_atmospheric_estimate", "source_label": "Mock",
            "reference_date": "2026-12-15", "latest_timestamp": at_1215.isoformat(),
            "is_partial_day": True, "features": f, "missing_features": [],
            "daily_aq_series": [{"date": "2026-12-15", "AQI": f.get("AQI", 150.0), "PM2.5": f.get("PM2.5", 70.0)}],
            "daily_wx_series": [{"date": "2026-12-15", "temperature_2m_mean": 22.0, "wind_speed_10m_mean": 6.0}],
            "hourly_aq": [], "daily_blh": [], "daily_cams_dust": [], "tomorrow_wx_forecast": {},
            "nwp_daily_outlook": {}, "cams_daily_outlook": {}, "live_firms": {},
        }

    r_early = run_intraday_forecast_update(
        predictor, loc_svc, monitor, _mock_fetcher, cities=["Delhi", "Mumbai"], force=False, now_ist=pre_12, fetch_realtime_cpcb=False, fetch_silam=False
    )
    assert r_early["status"] == "before_1200_ist_window" and r_early["issued_count"] == 0

    r_ok = run_intraday_forecast_update(
        predictor, loc_svc, monitor, _mock_fetcher, cities=["Delhi", "Mumbai"], force=False, now_ist=at_1215, fetch_realtime_cpcb=False, fetch_silam=False
    )
    assert r_ok["status"] == "completed" and r_ok["issued_count"] == 2

    r_dup = run_intraday_forecast_update(
        predictor, loc_svc, monitor, _mock_fetcher, cities=["Delhi", "Mumbai"], force=False, now_ist=at_1300, fetch_realtime_cpcb=False, fetch_silam=False
    )
    assert r_dup["issued_count"] == 0 and r_dup["skipped_count"] == 2
    assert get_intraday_update_status(now_ist=at_1300, db_path=str(db_file))["issued_cities_count"] == 2

    resp_i = client.get("/api/forecast/intraday?city=Delhi&mode=replay")
    assert resp_i.status_code == 200
    ji = resp_i.get_json()
    assert ji["service_window"] == "12:00_IST_intraday"
    assert ji["operational_routing"]["active_source_tier"] == "cpcb_historical_replay"

    resp_op = client.get("/api/operational/status")
    assert resp_op.status_code == 200
    jo = resp_op.get_json()
    assert jo["source_hierarchy"][0] == "realtime_cpcb_plus_cams_ctm"
    assert "prospective_verification" in jo


def test_v35_reports_and_models_preserved():
    root = os.path.dirname(os.path.dirname(__file__))
    expected = [
        os.path.join(root, "artifacts", "v3_champion", "v3_regressor_bundle.joblib"),
        os.path.join(root, "reports", "v35_opt", "v35_cams_silam_fusion.joblib"),
        os.path.join(root, "reports", "v35_opt", "v35_realtime_cpcb_hybrid.joblib"),
        os.path.join(root, "reports", "v35_opt", "v35_hazard_and_intraday_report.json"),
        os.path.join(root, "reports", "v35_opt", "v35_operational_source_comparison.json"),
    ]
    for p in expected:
        assert os.path.exists(p), f"Missing required preserved/V3.5 asset: {p}"


def test_v36_high_risk_recall_optimization_and_artifacts(client):
    from src.v36_intraday_features import DIWALI_DATES_IST, add_diwali_calendar_features

    # 1. Deterministic IST Diwali calendar feature guard (zero leakage, Target_Date_h1 only)
    df_cal = pd.DataFrame([
        {"Date": "2024-10-30", "Target_Date_h1": "2024-10-31"},
        {"Date": "2024-10-31", "Target_Date_h1": "2024-11-01"},
        {"Date": "2024-06-15", "Target_Date_h1": "2024-06-16"},
        {"Date": "2025-10-19", "Target_Date_h1": "2025-10-20"},
        {"Date": "2026-11-07", "Target_Date_h1": "2026-11-08"},
    ])
    df_out = add_diwali_calendar_features(df_cal)
    assert len(DIWALI_DATES_IST) == 12
    assert list(df_out["v36_is_diwali_day"]) == [1.0, 0.0, 0.0, 1.0, 1.0]
    assert list(df_out["v36_is_diwali_post1"]) == [0.0, 1.0, 0.0, 0.0, 0.0]

    # 2. Required V3.6 artifacts, report & PR/ROC figure preserved alongside V3.5
    root = os.path.dirname(os.path.dirname(__file__))
    v36_rep_path = os.path.join(root, "reports", "v36_opt", "v36_evaluation_report.json")
    for p in (
        os.path.join(root, "V36_FINAL_REPORT.md"),
        os.path.join(root, "reports", "v36_opt", "v36_pr_sweep_val2024.csv"),
        os.path.join(root, "reports", "v36_opt", "v36_val_fn_anatomy.json"),
        os.path.join(root, "reports", "figures", "v36_pr_roc_comparison.png"),
        v36_rep_path,
    ):
        assert os.path.exists(p), f"Missing V3.6 asset: {p}"

    with open(v36_rep_path, "r") as f:
        rep = json.load(f)
    assert rep["promote_v36"] is True
    t_all = rep["splits"]["test_all_2025_2026"]
    assert t_all["V3.6_1200_Frozen_P85"]["general"]["hr_precision"] >= 85.0
    assert t_all["V3.6_1200_Frozen_P85"]["general"]["hr_recall"] > t_all["V3.5_1200_Preserved"]["general"]["hr_recall"]
    assert t_all["V3.6_1200_Frozen_P85"]["r2"] > t_all["V3.5_1200_Preserved"]["r2"]

    unseen = rep["splits"]["unseen12_cpcb_2025_2026"]
    assert unseen["V3.6_1200_Frozen_P85"]["N"] == 7856
    assert unseen["V3.6_1200_Frozen_P85"]["general"]["hr_precision"] >= 85.0
    assert unseen["V3.6_1200_Frozen_P85"]["general"]["hr_recall"] > unseen["V3.5_1200_Preserved"]["general"]["hr_recall"]

    # 3. Flask API & Figure endpoint expose V3.6 read-only assets cleanly
    eval_resp = client.get("/api/models/evaluation")
    assert eval_resp.status_code == 200
    assert eval_resp.get_json()["v36_evaluation"]["promote_v36"] is True
    assert client.get("/figures/v36_pr_roc_comparison.png").status_code == 200

    # 4. Unseen-12 holdout parquet cities remain disjoint from the 27 training cities when present
    unseen_pq = os.path.join(root, "data", "processed", "v36_unseen12_intraday12_holdout.parquet")
    if os.path.exists(unseen_pq):
        import pyarrow.parquet as pq
        from src.xkdr_ingestion import TARGET_CITIES
        u_tbl = pq.read_table(unseen_pq, columns=["City"])
        u_cities = set(u_tbl["City"].to_pylist())
        assert len(u_cities) == 12
        assert u_cities.isdisjoint(set(TARGET_CITIES))


def test_v37_nextday_optimization_and_authenticity(client):
    from src.v37_nextday_features import add_v37_festival_features

    # 1. Deterministic Diwali calendar guard strictly from Target_Date_h1
    df_cal = pd.DataFrame([
        {"Date": "2024-10-29", "Target_Date_h1": "2024-10-30"},
        {"Date": "2024-10-30", "Target_Date_h1": "2024-10-31"},
        {"Date": "2024-10-31", "Target_Date_h1": "2024-11-01"},
        {"Date": "2025-10-19", "Target_Date_h1": "2025-10-20"},
    ])
    df_out = add_v37_festival_features(df_cal)
    assert list(df_out["v37_is_diwali_eve"]) == [1.0, 0.0, 0.0, 0.0]
    assert list(df_out["v37_is_diwali_day"]) == [0.0, 1.0, 0.0, 1.0]
    assert list(df_out["v37_is_diwali_post1"]) == [0.0, 0.0, 1.0, 0.0]
    assert list(df_out["v37_is_diwali_window"]) == [1.0, 1.0, 1.0, 1.0]

    # 2. Required V3.7 deliverables, bundle, diagnostics, operational parity & figures
    root = os.path.dirname(os.path.dirname(__file__))
    rep_path = os.path.join(root, "reports", "v37_opt", "v37_evaluation_report.json")
    ops_path = os.path.join(root, "reports", "v37_opt", "v37_operational_parity_report.json")
    diag_path = os.path.join(root, "reports", "v37_opt", "v37_task1_val_diagnostics.json")
    required_files = (
        os.path.join(root, "V37_NEXTDAY_OPTIMIZATION_REPORT.md"),
        os.path.join(root, "reports", "v37_opt", "v37_model_comparison.csv"),
        os.path.join(root, "reports", "v37_opt", "v37_operational_comparison.csv"),
        os.path.join(root, "reports", "v37_opt", "v37_pr_sweep_val2024.csv"),
        os.path.join(root, "reports", "figures", "v37_pr_roc_comparison.png"),
        os.path.join(root, "reports", "figures", "v37_residuals_and_shap.png"),
        rep_path,
        ops_path,
        diag_path,
    )
    for p in required_files:
        assert os.path.exists(p), f"Missing required V3.7 asset: {p}"

    # 3. Verify zero-synthetic authenticity audit & non-leakage causal features
    with open(diag_path, "r") as f:
        diag = json.load(f)
    for hit in diag["authenticity_audit"]["hits"]:
        assert hit["file"] == "scripts/analyze_v37_2300_diagnostics.py"

    with open(rep_path, "r") as f:
        rep = json.load(f)
    assert rep["promote_v37"] is False
    assert rep["shap_deployed_audit"]["max_additivity_error_aqi"] == 0.0
    t_all = rep["splits"]["test_all_2025_2026"]
    assert t_all["V3.7_2300_Frozen_P85"]["r2"] > t_all["V3.3_2300_Preserved"]["r2"]
    assert t_all["V3.7_2300_Frozen_P85"]["general"]["pr_auc"] > t_all["V3.3_2300_Preserved"]["general"]["pr_auc"]
    assert t_all["V3.7_2300_Frozen_P85"]["sensitive"]["hr_recall"] >= 94.0

    unseen = rep["splits"]["unseen12b_cpcb_2025_2026"]
    assert unseen["V3.7_2300_Frozen_P85"]["N"] == 7993
    assert unseen["V3.7_2300_Frozen_P85"]["r2"] > unseen["V3.3_2300_Preserved"]["r2"]
    assert unseen["V3.7_2300_Frozen_P85"]["general"]["pr_auc"] > unseen["V3.3_2300_Preserved"]["general"]["pr_auc"]
    assert unseen["V3.7_2300_Frozen_P85"]["sensitive"]["hr_recall"] >= 97.0

    # 4. Read-only Flask evaluation & figure endpoints preserve active champion & expose V3.7
    with open(ops_path, "r") as f:
        ops = json.load(f)
    assert ops["N_eval"] == 575

    eval_resp = client.get("/api/models/evaluation")
    assert eval_resp.status_code == 200
    ev = eval_resp.get_json()
    assert ev["v3_verification_monitoring"]["active_registry"]["active_champion"] == "v3"
    assert ev["v37_evaluation"]["promote_v37"] is False
    assert ev["v37_operational_parity"]["N_eval"] == 575
    assert client.get("/figures/v37_pr_roc_comparison.png").status_code == 200
    assert client.get("/figures/v37_residuals_and_shap.png").status_code == 200

    # 5. Unseen-12B holdout cities must remain strictly disjoint from both 27 training cities and V3.6 Unseen-12
    u12b_pq = os.path.join(root, "data", "processed", "v37_unseen12b_nextday23_holdout.parquet")
    if os.path.exists(u12b_pq):
        import pyarrow.parquet as pq
        from src.xkdr_ingestion import TARGET_CITIES
        u12b_cities = set(pq.read_table(u12b_pq, columns=["City"])["City"].to_pylist())
        assert len(u12b_cities) == 12
        assert u12b_cities.isdisjoint(set(TARGET_CITIES))
        u12a_pq = os.path.join(root, "data", "processed", "v36_unseen12_intraday12_holdout.parquet")
        if os.path.exists(u12a_pq):
            u12a_cities = set(pq.read_table(u12a_pq, columns=["City"])["City"].to_pylist())
            assert u12b_cities.isdisjoint(u12a_cities)


def test_v38_leakage_audit_operational_cache_and_recall(client, tmp_path):
    import os
    from datetime import datetime, timedelta, timezone
    import joblib
    import pandas as pd

    from scripts.run_v38_experiments import _assert_zero_h23_leakage
    from src.v38_api_cache import cached_fetch_json, get_api_cache_status
    from src.v38_operational_model import build_v38_ops_live_row, predict_v38_ops_live

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # 1. Task 2 Strict <= 22:59 IST Causal Feature Verification (zero hour==23, zero Day-t ERA5)
    b38_p = os.path.join(root, "reports", "v38_opt", "v38_2300_bundle.joblib")
    assert os.path.exists(b38_p), "V3.8 strict22 bundle missing"
    b38 = joblib.load(b38_p)
    assert len(b38["feats"]) == 252
    _assert_zero_h23_leakage(list(b38["feats"]), allow_day_t_era5=False)

    # 2. Task 1 Quota-Aware SQLite Cache + HTTP 429 Cooldown & Stale Fallback (isolated tmp_path DB)
    c_db = tmp_path / "test_api_cache.sqlite"
    calls = {"n": 0}

    def _ok_fetch():
        calls["n"] += 1
        return {"aqi_val": 142.0, "src": "mock"}

    d1, m1 = cached_fetch_json("k1", "test.host", "mock_provider", _ok_fetch, ttl_seconds=600, db_path=c_db)
    assert m1["cache_hit"] is False and d1["aqi_val"] == 142.0
    d2, m2 = cached_fetch_json("k1", "test.host", "mock_provider", _ok_fetch, ttl_seconds=600, db_path=c_db)
    assert m2["cache_hit"] is True and calls["n"] == 1

    # Simulate expiry + HTTP 429 cooldown with bounded stale fallback
    import sqlite3
    con = sqlite3.connect(str(c_db))
    con.execute("UPDATE api_response_cache SET expires_at_utc = '1970-01-01T00:00:00+00:00' WHERE cache_key = 'k1'")
    con.commit()
    con.close()

    def _rate_limited():
        raise RuntimeError("HTTP 429 Too Many Requests")

    d3, m3 = cached_fetch_json("k1", "test.host", "mock_provider", _rate_limited, ttl_seconds=600, db_path=c_db)
    assert m3["cache_stale"] is True and m3["http_error"] == 429 and d3["aqi_val"] == 142.0
    d4, m4 = cached_fetch_json("k1", "test.host", "mock_provider", _rate_limited, ttl_seconds=600, db_path=c_db)
    assert m4["cache_stale"] is True and "cooldown_until_utc" in m4
    st = get_api_cache_status(db_path=c_db)
    assert len(st["active_host_cooldowns"]) == 1 and st["active_host_cooldowns"][0]["host"] == "test.host"

    # 3. Task 1 Live-Parity Operational Model (zero lag14/lag30 skew, ~100% completed-23:00 parity)
    ops_p = os.path.join(root, "reports", "v38_opt", "v38_ops_live_bundle.joblib")
    assert os.path.exists(ops_p), "V3.8 ops live bundle missing"
    ops_b = joblib.load(ops_p)
    assert not any("lag14" in f or "lag30" in f or "roll14" in f or "roll30" in f for f in ops_b["features"])

    ist = timezone(timedelta(hours=5, minutes=30))
    ref_day = "2026-12-18"
    hours_aq, daily_aq, daily_wx, daily_blh, daily_dust = [], [], [], [], []
    for off in range(-9, 1):
        d_s = (datetime.strptime(ref_day, "%Y-%m-%d") + timedelta(days=off)).strftime("%Y-%m-%d")
        daily_aq.append({"date": d_s, "AQI": 265.0 + off * 3.0, "PM2.5": 115.0 + off, "PM10": 210.0, "NO2": 48.0, "SO2": 14.0, "CO": 1.1, "O3": 42.0})
        daily_wx.append({
            "date": d_s, "temperature_2m_max": 24.0, "temperature_2m_min": 10.0, "temperature_2m_mean": 17.0,
            "relative_humidity_2m_mean": 68.0, "dew_point_2m_mean": 11.0, "surface_pressure_mean": 1015.0,
            "precipitation_sum": 0.0, "rain_sum": 0.0, "wind_speed_10m_max": 9.0, "wind_speed_10m_mean": 4.2,
            "wind_gusts_10m_max": 14.0, "wind_direction_10m_dominant": 285.0, "shortwave_radiation_sum": 14.0,
        })
        daily_blh.append({"Date": d_s, "blh_mean": 420.0, "blh_min": 85.0, "blh_max": 1100.0, "blh_night_mean": 140.0, "blh_day_mean": 820.0, "blh_eve_20_22": 180.0, "blh_eve_20_23": 180.0, "cloud_cover_mean": 18.0})
        daily_dust.append({"Date": d_s, "cams_dust_mean": 22.0, "cams_dust_max": 35.0, "cams_dust_eve": 25.0, "cams_aod_mean": 0.65, "cams_aod_max": 0.85, "cams_aod_eve": 0.72})
        if off == 0:
            for hh in range(0, 23):
                hours_aq.append({
                    "time": f"{d_s}T{hh:02d}:00",
                    "pm2_5": 120.0 + (20.0 if hh >= 20 else 0.0),
                    "pm10": 215.0,
                    "nitrogen_dioxide": 50.0,
                    "carbon_monoxide": 1150.0,
                    "ozone": 38.0,
                })

    mock_live = {
        "available": True, "reference_date": ref_day,
        "daily_aq_series": daily_aq, "daily_wx_series": daily_wx, "hourly_aq": hours_aq,
        "daily_blh": daily_blh, "daily_cams_dust": daily_dust,
        "tomorrow_wx_forecast": {
            "fc_t1_temp_mean": 16.5, "fc_t1_rh_mean": 71.0, "fc_t1_pressure_mean": 1016.0,
            "fc_t1_precip_sum": 0.0, "fc_t1_wind_mean": 3.8, "fc_t1_wind_dir": 290.0, "fc_t1_cloud_mean": 15.0,
            "fc_t1_ws_12_17": 6.4, "fc_t1_ws_18_23": 2.9, "v38_fc_ws_eve_collapse": -3.5,
            "v38_fc_temp_eve_drop": -6.2, "v38_fc_rh_eve_rise": 18.0,
        },
        "live_firms": {"fire_cnt_150km": 3.0, "fire_frp_150km": 18.0, "fire_frp_350km": 42.0, "fire_upwind_frp": 14.0, "fire_upwind_frp_roll3": 12.0, "fire_log_upwind_frp": 2.7},
    }
    x_row = build_v38_ops_live_row(ops_b, mock_live, "Delhi", ref_day)
    assert int(x_row.notna().sum(axis=1).iloc[0]) == len(ops_b["features"])
    ops_out = predict_v38_ops_live(ops_b, mock_live, "Delhi", ref_day, use_sensitive=False)
    assert 0.0 <= ops_out["pred_aqi"] <= 500.0 and ops_out["risk_tier"] in (0, 1, 2)

    # 4. Non-Synthetic Audit across V3.8 files & Disjoint Unseen-12B Strict22h Verification
    for fpath in [
        os.path.join(root, "src", "v38_strict22_pipeline.py"),
        os.path.join(root, "src", "v38_operational_model.py"),
        os.path.join(root, "scripts", "run_v38_experiments.py"),
    ]:
        txt = open(fpath, "r", encoding="utf-8").read().lower()
        assert "smote" not in txt and "adasyn" not in txt and "make_classification" not in txt

    u12b_22 = os.path.join(root, "data", "processed", "v38_unseen12b_nextday22_holdout.parquet")
    if os.path.exists(u12b_22):
        import pyarrow.parquet as pq
        from src.xkdr_ingestion import TARGET_CITIES
        u_cities = set(pq.read_table(u12b_22, columns=["City"])["City"].to_pylist())
        assert len(u_cities) == 12 and u_cities.isdisjoint(set(TARGET_CITIES))

    # 5. Flask API V3.8 Evaluation, Figures, Cache Health & Preservation of Prior Champions
    ev_resp = client.get("/api/models/evaluation")
    assert ev_resp.status_code == 200
    ev_j = ev_resp.get_json()
    assert "v38_evaluation" in ev_j and ev_j["v38_evaluation"]["promote_v38_ground"] is False
    assert ev_j["v38_evaluation"]["shap_deployed_audit"]["max_additivity_error_aqi"] == 0.0
    assert "v38_operational_reliability" in ev_j and len(ev_j["v38_operational_reliability"]["source_availability"]) == 5
    assert ev_j["v36_evaluation"]["promote_v36"] is True  # Intraday V3.6 champion preserved
    assert client.get("/figures/v38_pr_roc_comparison.png").status_code == 200
    assert client.get("/figures/v38_operational_and_recall.png").status_code == 200
    assert "v38_api_cache" in client.get("/api/data/status").get_json()
    assert "v38_api_cache" in client.get("/api/operational/status").get_json()


def test_v381_zero_era5_legacy_retirement_rt_cpcb_and_db_isolation(client, tmp_path, monkeypatch):
    import os
    import sqlite3
    import pandas as pd
    from datetime import datetime, timedelta, timezone
    import joblib
    import src.v34_cpcb_realtime as rt
    import src.weather_fetcher as wf

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # 1. Operational V3.8.1_Ops_Clean bundle: 99 features, zero delayed Day-t ERA5 or h23 leaks
    ops_p = os.path.join(root, "reports", "v38_opt", "v38_ops_live_bundle.joblib")
    assert os.path.exists(ops_p)
    ops_b = joblib.load(ops_p)
    assert ops_b["version"] == "v3.8.1_ops_clean"
    assert ops_b["zero_delayed_era5"] is True
    assert len(ops_b["features"]) == 99
    era5_leak_prefixes = (
        "temperature_2m_", "wind_speed_10m_", "relative_humidity_2m_", "dew_point_2m_",
        "surface_pressure_", "rain_", "precipitation_", "shortwave_radiation_",
        "wind_gusts_10m_", "wind_direction_10m_", "blh_mean", "blh_min", "blh_max",
    )
    leaked_ops_feats = [
        f for f in ops_b["features"]
        if f in ("cams_dust_eve", "cams_aod_eve") or (any(p in f for p in era5_leak_prefixes) and not f.startswith("nwp_t0_"))
    ]
    assert leaked_ops_feats == [], f"Unexpected delayed ERA5/eve feature in V3.8.1_Ops_Clean: {leaked_ops_feats}"

    # 2. Legacy leaked V3.0 / V3.3 / V3.7 models retired from runtime endpoints
    rep = client.get("/api/forecast/tomorrow?city=Delhi&mode=replay")
    assert rep.status_code == 200
    rj = rep.get_json()
    assert rj["available"] is True
    assert rj["model_version"] == "airseva-v3.8.1 (strict22h-ground)"

    morning_rep = client.get("/api/forecast/morning?city=Delhi&mode=replay")
    assert morning_rep.status_code == 200
    mrj = morning_rep.get_json()
    assert mrj["available"] is True
    assert mrj["operational_routing"]["active_source_tier"] == "cpcb_historical_replay"

    # 3. Authenticated RT-CPCB API end-to-end verification (mocked OGD + isolated SQLite DB)
    ist = timezone(timedelta(hours=5, minutes=30))
    now_ist = datetime.now(ist)
    obs_ts = (now_ist - timedelta(hours=1)).strftime("%d-%m-%Y %H:%M:%S")
    today_s = now_ist.strftime("%Y-%m-%d")
    tom_s = (now_ist + timedelta(days=1)).strftime("%Y-%m-%d")
    recs = [
        {"city": "Delhi", "station": "ITO, Delhi - CPCB", "pollutant_id": "PM2.5", "pollutant_avg": "240", "last_update": obs_ts},
        {"city": "Delhi", "station": "ITO, Delhi - CPCB", "pollutant_id": "PM10", "pollutant_avg": "180", "last_update": obs_ts},
        {"city": "Delhi", "station": "ITO, Delhi - CPCB", "pollutant_id": "NO2", "pollutant_avg": "75", "last_update": obs_ts},
    ]
    seen_urls = []

    def _mock_ogd_get(url, timeout=15):
        seen_urls.append(url)
        return {"records": recs, "total": len(recs)}

    monkeypatch.setattr(rt, "get_data_gov_api_key", lambda: "verified_test_api_key_v381")
    monkeypatch.setattr(rt, "_http_get_data_gov_json", _mock_ogd_get)
    rt_db = tmp_path / "rt_cpcb_verify.sqlite"
    rt_res = rt.fetch_realtime_cpcb_data_gov("Delhi", persist_db=True, db_path=rt_db)
    assert rt_res["available"] is True and rt_res["status"] == "ok"
    assert any("api-key=verified_test_api_key_v381" in u for u in seen_urls)
    assert rt_res["cities"]["Delhi"]["cpcb_aqi"] == 240.0
    assert rt_res["cities"]["Delhi"]["dominant_pollutant"] == "PM2.5"
    with sqlite3.connect(rt_db) as rconn:
        cnt = rconn.execute("SELECT COUNT(*) FROM v34_realtime_cpcb_snapshots WHERE city='Delhi'").fetchone()[0]
        assert cnt == 1

    # Mock live CAMS + Open-Meteo NWP + OGD RT-CPCB and confirm routed live forecast in isolated test DB
    all_hrs = [
        (now_ist + timedelta(days=d)).strftime("%Y-%m-%d") + f"T{h:02d}:00"
        for d in range(-9, 2)
        for h in range(24)
    ]
    aq_mock = {
        "hourly": {
            "time": all_hrs,
            "pm2_5": [95.0] * len(all_hrs),
            "pm10": [155.0] * len(all_hrs),
            "nitrogen_dioxide": [45.0] * len(all_hrs),
            "sulphur_dioxide": [14.0] * len(all_hrs),
            "carbon_monoxide": [1100.0] * len(all_hrs),
            "ozone": [38.0] * len(all_hrs),
            "dust": [22.0] * len(all_hrs),
            "aerosol_optical_depth": [0.65] * len(all_hrs),
        }
    }
    wx_mock = {
        "hourly": {
            "time": all_hrs,
            "temperature_2m": [18.0] * len(all_hrs),
            "relative_humidity_2m": [66.0] * len(all_hrs),
            "dew_point_2m": [11.0] * len(all_hrs),
            "surface_pressure": [1014.0] * len(all_hrs),
            "precipitation": [0.0] * len(all_hrs),
            "rain": [0.0] * len(all_hrs),
            "wind_speed_10m": [6.0] * len(all_hrs),
            "wind_gusts_10m": [11.0] * len(all_hrs),
            "wind_direction_10m": [300.0] * len(all_hrs),
            "shortwave_radiation": [180.0] * len(all_hrs),
            "boundary_layer_height": [320.0] * len(all_hrs),
            "cloud_cover": [20.0] * len(all_hrs),
        }
    }
    wf.clear_telemetry_cache()
    orig_rt_fetch = rt.fetch_realtime_cpcb_data_gov
    monkeypatch.setattr(
        rt,
        "fetch_realtime_cpcb_data_gov",
        lambda *a, **kw: orig_rt_fetch(*a, **{**kw, "db_path": kw.get("db_path", rt_db)}),
    )
    monkeypatch.setattr(wf, "_http_get_json", lambda url, timeout=12: aq_mock if "air-quality" in url else wx_mock)
    monkeypatch.setattr("src.v33_live_helpers.fetch_live_firms_features", lambda *a, **kw: {})
    monkeypatch.setattr(
        "src.v34_ctm_fetcher.fetch_silam_point_forecast",
        lambda city, run_date=None, target_date_ist=None, timeout=18: {
            "City": city, "Date": tom_s, "silam_AQI": 230.0, "silam_PM2.5": 99.0,
            "silam_PM10": 170.0, "silam_NO2": 40.0, "silam_O3": 35.0,
            "silam_CO": 1.1, "silam_AOD": 0.5, "silam_BLH": 340.0, "silam_dominant": "PM2.5",
        },
    )
    try:
        live_rt = client.get("/api/forecast/tomorrow?city=Delhi&mode=live")
        assert live_rt.status_code == 200
        lrj = live_rt.get_json()
        assert lrj["available"] is True
        assert lrj["model_version"] == "airseva-v3.9-rt-hybrid (rt-cpcb+cams)"
        assert lrj["operational_routing"]["active_source_tier"] in ("realtime_cpcb_plus_cams", "realtime_cpcb_plus_cams_ctm")
        assert lrj["operational_routing"].get("v39_rt_hybrid_applied") is True

        # Also test full SILAM fusion branch explicitly (clear env cache after swapping SILAM mock)
        wf.clear_telemetry_cache()
        monkeypatch.setattr(
            "app.fetch_silam_live_for_city",
            lambda city, target_date_ist=None, timeout=6: {"silam_AQI": 230.0, "silam_PM2.5": 99.0, "silam_BLH": 340.0},
        )
        live_sil = client.get("/api/forecast/tomorrow?city=Delhi&mode=live")
        assert live_sil.status_code == 200
        lsj = live_sil.get_json()
        assert lsj["model_version"] == "airseva-v3.9-rt-hybrid (rt-cpcb+cams+silam)"
        assert lsj["operational_routing"]["active_source_tier"] == "realtime_cpcb_plus_cams_ctm"
        assert lsj["operational_routing"]["fusion_applied"] is True
    finally:
        wf.clear_telemetry_cache()


def test_v39_realtime_cpcb_hybrid_morning_intraday_and_store(client, tmp_path, monkeypatch):
    import json
    import sqlite3
    import pandas as pd
    from datetime import datetime, timedelta, timezone
    import joblib
    import src.v34_cpcb_realtime as rt
    import src.weather_fetcher as wf
    from src.v3_monitoring import V3VerificationMonitor

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    v39_dir = os.path.join(root, "reports", "v39_opt")

    # 1. Verify OGD `avg_value`/`min_value`/`max_value` schema, deduplication, NA filtering, and incremental store
    ist = timezone(timedelta(hours=5, minutes=30))
    now_ist = datetime.now(ist)
    obs_ts = (now_ist - timedelta(hours=1)).strftime("%d-%m-%Y %H:%M:%S")
    recs = [
        {"city": "Delhi", "station": "ITO, Delhi - CPCB", "pollutant_id": "PM2.5", "avg_value": "285", "min_value": "190", "max_value": "340", "last_update": obs_ts},
        {"city": "Delhi", "station": "ITO, Delhi - CPCB", "pollutant_id": "PM2.5", "avg_value": "285", "min_value": "190", "max_value": "340", "last_update": obs_ts},  # exact duplicate
        {"city": "Delhi", "station": "R K Puram, Delhi - DPCC", "pollutant_id": "PM10", "avg_value": "220", "last_update": obs_ts},
        {"city": "Delhi", "station": "R K Puram, Delhi - DPCC", "pollutant_id": "CO", "avg_value": "40", "last_update": obs_ts},
        {"city": "Delhi", "station": "Mandir Marg", "pollutant_id": "O3", "avg_value": "NA", "last_update": obs_ts},
    ]
    monkeypatch.setattr(rt, "get_data_gov_api_key", lambda: "v39_test_key")
    monkeypatch.setattr(rt, "_http_get_data_gov_json", lambda url, timeout=20: {"records": recs, "total": len(recs)})
    v39_db = tmp_path / "v39_test.db"
    res_ogd = rt.fetch_realtime_cpcb_data_gov("Delhi", persist_db=True, db_path=v39_db, use_cache=False)
    assert res_ogd["available"] is True
    assert res_ogd["quality_audit"]["duplicates_removed"] == 1
    assert res_ogd["quality_audit"]["na_or_invalid_records"] == 1
    assert res_ogd["cities"]["Delhi"]["cpcb_aqi"] == 285.0
    assert res_ogd["cities"]["Delhi"]["concentrations"]["PM2.5"] > 100.0
    with sqlite3.connect(v39_db) as con:
        h_cnt = con.execute("SELECT COUNT(*) FROM v39_cpcb_hourly_store WHERE city='Delhi'").fetchone()[0]
        assert h_cnt == 1
        # Insert a finalized yesterday OGD observation strictly < today_ist and test >=16h reconciliation gate!
        yday = (now_ist - timedelta(days=1)).strftime("%Y-%m-%d")
        con.execute(
            """
            INSERT INTO v39_cpcb_hourly_store (
                fetched_at_utc, city, state, obs_date_ist, obs_hour_ist, last_update_ist,
                station_count, cpcb_aqi, dominant_pollutant, meets_cpcb_minimum,
                sub_indices_json, concentrations_json, station_spread_json, source
            ) VALUES ('t', 'Delhi', 'Delhi', ?, 22, ?, 10, 290.0, 'PM2.5', 1, '{}', '{}', '{}', 'ogd_test')
            """,
            (yday, yday),
        )
        con.commit()

    mon = V3VerificationMonitor(db_path=v39_db)
    mon.log_prediction(
        city="Delhi", forecast_date=yday, horizon=1, model_version="v3.9-test",
        source_tier="realtime_cpcb_plus_cams", reliability_status="High",
        predicted_aqi=275.0, lower_bound=240.0, upper_bound=310.0, is_backtest=0,
        service_window="23:00_IST_next_day", prediction_id="v39_ogd_rec_1",
    )
    orig_dp = "src.v3_monitoring.DATA_PROCESSED_DIR"
    monkeypatch.setattr(orig_dp, tmp_path / "no_xkdr_dir")
    # Partial day (1h < 16h) MUST NOT reconcile
    assert mon.reconcile_with_actuals()["reconciled"] == 0
    # Complete day (16 distinct observed hours) MUST reconcile cleanly
    with sqlite3.connect(v39_db) as con:
        for hh in range(15):
            con.execute(
                """
                INSERT INTO v39_cpcb_hourly_store (
                    fetched_at_utc, city, state, obs_date_ist, obs_hour_ist, last_update_ist,
                    station_count, cpcb_aqi, dominant_pollutant, meets_cpcb_minimum,
                    sub_indices_json, concentrations_json, station_spread_json, source
                ) VALUES ('t', 'Delhi', 'Delhi', ?, ?, ?, 10, 290.0, 'PM2.5', 1, '{}', '{}', '{}', 'ogd_test')
                """,
                (yday, hh, yday),
            )
        con.commit()
    rec_res = mon.reconcile_with_actuals()
    assert rec_res["reconciled"] == 1
    dash = mon.get_verification_dashboard()
    assert dash["counts"]["verified_live_non_backtest"] == 1
    assert "23:00_IST_next_day::realtime_cpcb_plus_cams" in dash["by_source_and_window"]

    # 2. Verify Task 6 clean Zero-ERA5 06:00 & 12:00 bundles + V3.9 RT Hybrid bundle have 0 delayed ERA5/h23 leaks
    from scripts.run_v39_morning_intraday_clean import DELAYED_ERA5_EXACT
    for fname, min_feats in [("v39_0600_clean_bundle.joblib", 350), ("v39_1200_clean_bundle.joblib", 440)]:
        bp = os.path.join(v39_dir, fname)
        assert os.path.exists(bp)
        b = joblib.load(bp)
        assert b["zero_delayed_era5"] is True
        assert len(b["feats"]) >= min_feats
        assert not [c for c in b["feats"] if c in DELAYED_ERA5_EXACT]

    rt_b = joblib.load(os.path.join(v39_dir, "v39_rt_hybrid_bundle.joblib"))
    assert rt_b["zero_delayed_era5"] is True and rt_b["zero_h23_leakage"] is True
    assert not [c for c in rt_b["features"] if c in DELAYED_ERA5_EXACT]

    # 3. Verify evaluation API exposes V3.9 summaries & figure, and morning/intraday expose v39_clean_service_audit
    ev_resp = client.get("/api/models/evaluation")
    assert ev_resp.status_code == 200
    ev_j = ev_resp.get_json()
    for k in ("v39_evaluation", "v39_rt_operational", "v39_task6_audit", "v39_cpcb_connectivity"):
        assert k in ev_j and len(ev_j[k]) > 0
    assert ev_j["v39_evaluation"]["deployed_trees_shap"]["max_tree_additivity_error_aqi"] == 0.0
    assert ev_j["v39_evaluation"]["promote_v39_2300_replay_champion"] is False  # Honest replay preservation
    assert client.get("/figures/v39_pr_roc_comparison.png").status_code == 200

    morn = client.get("/api/forecast/morning?city=Delhi&mode=replay").get_json()
    assert morn["v39_clean_service_audit"]["zero_delayed_era5"] is True
    intr = client.get("/api/forecast/intraday?city=Delhi&mode=replay").get_json()
    assert intr["v39_clean_service_audit"]["zero_delayed_era5"] is True

    # 4. Verify non-synthetic data guarantee across ALL V3.9 scripts
    for rel in [
        "src/v34_cpcb_realtime.py",
        "src/v39_strict22_features.py",
        "src/v39_rt_hybrid_model.py",
        "scripts/run_v39_morning_intraday_clean.py",
        "scripts/run_v39_experiments.py",
    ]:
        code_lines = "\n".join(
            ln for ln in open(os.path.join(root, rel), "r", encoding="utf-8").read().splitlines()
            if not ln.lstrip().startswith("#")
        ).lower()
        assert "imblearn" not in code_lines and "smote(" not in code_lines and "adasyn(" not in code_lines


def test_v310_recall_optimization_and_authenticity():
    """Verify V3.10 FN diagnostics, clean nocturnal/dust features, zero-leakage bundle, preserved morning/intraday, and honest champion gate."""
    import json
    import joblib
    import pandas as pd

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    v310_dir = os.path.join(root, "reports", "v310_recall_opt")

    # 1. Deliverables & figures exist
    for rel in [
        "V310_NEXTDAY_RECALL_OPTIMIZATION_REPORT.md",
        "reports/v310_recall_opt/v310_task1_fn_diagnostics.json",
        "reports/v310_recall_opt/v310_evaluation_report.json",
        "reports/v310_recall_opt/v310_model_comparison.csv",
        "reports/v310_recall_opt/v310_feature_ablation.csv",
        "reports/v310_recall_opt/v310_pareto_frontier_test2526.csv",
        "reports/v310_recall_opt/v310_precision_matched_comparison.csv",
        "reports/v310_recall_opt/v310_city_wise_test2526.csv",
        "reports/v310_recall_opt/v310_seasonal_test2526.csv",
        "reports/v310_recall_opt/v310_feature_importance_top50.csv",
        "reports/figures/v310_pr_roc_pareto_comparison.png",
        "reports/figures/v310_feature_importance_and_seasons.png",
    ]:
        assert os.path.exists(os.path.join(root, rel)), f"Missing V3.10 deliverable: {rel}"

    # 2. Bundle zero-leakage checks when retired V3.10 bundle is present (pruned during storage cleanup)
    b310_path = os.path.join(v310_dir, "v310_2300_recall_bundle.joblib")
    if os.path.exists(b310_path):
        b310 = joblib.load(b310_path)
        feats = list(b310["feats_v310"])
        assert len(feats) >= 340
        for c in feats:
            if c.startswith("v39_") or c.startswith("v310_"):
                assert not any(tok in c for tok in ("_23", "_22_23", "h23", "dust_eve", "aod_eve", "era5", "Tomorrow_", "Target_")), c

    # 3. Morning & intraday clean bundles remain preserved and untouched
    assert os.path.exists(os.path.join(root, "reports", "v39_opt", "v39_0600_clean_bundle.joblib"))
    assert os.path.exists(os.path.join(root, "reports", "v39_opt", "v39_1200_clean_bundle.joblib"))

    # 4. Honest champion preservation, exact SHAP additivity, and non-fabricated live metrics
    ev = json.loads(open(os.path.join(v310_dir, "v310_evaluation_report.json"), "r", encoding="utf-8").read())
    assert ev["promote_v310_2300_replay_champion"] is False
    assert ev["treeshap_reg_cb_v310"]["max_additivity_error_aqi"] == 0.0
    fn_j = json.loads(open(os.path.join(v310_dir, "v310_task1_fn_diagnostics.json"), "r", encoding="utf-8").read())
    assert fn_j["val_2024_summary"]["HR_Pos"] == 371
    assert sum(fn_j["fn_aqi_magnitude_buckets"].values()) == fn_j["val_2024_summary"]["FN"]
    assert pd.read_csv(os.path.join(v310_dir, "v310_pareto_frontier_test2526.csv")).shape[0] >= 30

    # 5. Zero synthetic oversampling in V3.10 code
    for rel in [
        "src/v310_nocturnal_features.py",
        "scripts/analyze_v310_fn_and_inputs.py",
        "scripts/run_v310_recall_optimization.py",
        "scripts/eval_v310_from_bundle.py",
    ]:
        code_lines = "\n".join(
            ln for ln in open(os.path.join(root, rel), "r", encoding="utf-8").read().splitlines()
            if not ln.lstrip().startswith("#")
        ).lower()
        assert "imblearn" not in code_lines and "smote(" not in code_lines and "adasyn(" not in code_lines


def test_v311_continuous_collector_and_diagnostics(client, tmp_path):
    """Verify V3.11 continuous collector, genuine 1/3/7d trends, >=16h reconciliation gate, /api/collector/status, and diagnostics."""
    import sqlite3
    import pandas as pd
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo
    import src.v311_continuous_collector as col
    from src.v3_monitoring import V3VerificationMonitor

    db_file = tmp_path / "v311_test.sqlite"
    col.init_v311_tables(db_file)
    ist = ZoneInfo("Asia/Kolkata")
    now_ref = datetime(2026, 12, 19, 10, 0, tzinfo=ist)

    # 1. Station observation ingestion & deduplication
    recs = [
        {"city": "Delhi", "state": "Delhi", "station": "ITO, Delhi - CPCB", "pollutant_id": "PM2.5", "avg_value": "260", "min_value": "190", "max_value": "340", "last_update": "19-12-2026 09:00:00"},
        {"city": "Delhi", "state": "Delhi", "station": "ITO, Delhi - CPCB", "pollutant_id": "PM2.5", "avg_value": "262", "min_value": "190", "max_value": "340", "last_update": "19-12-2026 09:00:00"},  # dup hour -> upsert
        {"city": "Delhi", "state": "Delhi", "station": "ITO, Delhi - CPCB", "pollutant_id": "PM10", "avg_value": "NA", "last_update": "19-12-2026 09:00:00"},
    ]
    n_up = col.persist_raw_station_observations(recs, db_path=db_file, now_ist=now_ref)
    assert n_up == 2
    with sqlite3.connect(db_file) as con:
        assert con.execute("SELECT COUNT(*) FROM v311_cpcb_station_obs").fetchone()[0] == 1
        val = con.execute("SELECT avg_subindex, conc_estimate FROM v311_cpcb_station_obs").fetchone()
        assert val[0] == 262.0 and val[1] is not None and val[1] > 90.0

    # 2. Honest >=16h reconciliation gate & genuine 1/3/7d trends (no fabricated lags)
    mon = V3VerificationMonitor(db_path=db_file)
    mon.log_prediction(
        city="Delhi", forecast_date="2026-12-18", horizon=1,
        model_version="v3.9-rt-test", source_tier="realtime_cpcb_plus_cams",
        reliability_status="Moderate", predicted_aqi=260.0, lower_bound=230.0, upper_bound=290.0,
        prediction_timestamp="2026-12-17T23:00:00+05:30", prediction_id="p_partial_18", is_backtest=0,
    )
    with sqlite3.connect(db_file) as con:
        # Insert only 4 hours for 2026-12-18 (partial day -> MUST NOT reconcile!)
        for h in (16, 17, 18, 19):
            con.execute(
                "INSERT INTO v39_cpcb_hourly_store (fetched_at_utc, city, state, obs_date_ist, obs_hour_ist, last_update_ist, station_count, cpcb_aqi, dominant_pollutant, meets_cpcb_minimum, sub_indices_json, concentrations_json, station_spread_json, source) VALUES (?, 'Delhi', 'Delhi', '2026-12-18', ?, '2026-12-18T19:00:00+05:30', 30, 280.0, 'PM2.5', 1, '{}', '{}', '{}', 'ogd')",
                (now_ref.isoformat(), h),
            )
        con.commit()
    assert col.reconcile_complete_days_only(db_path=db_file, today_ist="2026-12-19", min_hours=16) == 0
    tr_partial = col.compute_genuine_cpcb_trends(db_path=db_file, reference_date_ist="2026-12-19")
    assert tr_partial.iloc[0]["ready_for_lag7_model"] == False
    assert pd.isna(tr_partial.iloc[0]["aqi_lag7_obs"])

    # Fill 7 complete (>=16h) prior days + today snapshot -> verify genuine lag1/3/7 & reconciliation!
    with sqlite3.connect(db_file) as con:
        con.execute("DELETE FROM v39_cpcb_hourly_store")
        for d_back in range(1, 8):
            ds = (datetime(2026, 12, 19) - timedelta(days=d_back)).strftime("%Y-%m-%d")
            aqi_v = 200.0 + d_back * 10.0
            for h in range(18):
                con.execute(
                    "INSERT OR REPLACE INTO v39_cpcb_hourly_store (fetched_at_utc, city, state, obs_date_ist, obs_hour_ist, last_update_ist, station_count, cpcb_aqi, dominant_pollutant, meets_cpcb_minimum, sub_indices_json, concentrations_json, station_spread_json, source) VALUES (?, 'Delhi', 'Delhi', ?, ?, ?, 30, ?, 'PM2.5', 1, '{}', '{}', '{}', 'ogd')",
                    (now_ref.isoformat(), ds, h, f"{ds}T{h:02d}:00:00+05:30", aqi_v),
                )
        con.execute(
            "INSERT INTO v39_cpcb_hourly_store (fetched_at_utc, city, state, obs_date_ist, obs_hour_ist, last_update_ist, station_count, cpcb_aqi, dominant_pollutant, meets_cpcb_minimum, sub_indices_json, concentrations_json, station_spread_json, source) VALUES (?, 'Delhi', 'Delhi', '2026-12-19', 9, '2026-12-19T09:00:00+05:30', 30, 300.0, 'PM2.5', 1, '{}', '{}', '{}', 'ogd')",
            (now_ref.isoformat(),),
        )
        con.commit()
    assert col.reconcile_complete_days_only(db_path=db_file, today_ist="2026-12-19", min_hours=16) == 1
    tr_full = col.compute_genuine_cpcb_trends(db_path=db_file, reference_date_ist="2026-12-19")
    row = tr_full.iloc[0]
    assert bool(row["ready_for_lag1_model"]) and bool(row["ready_for_lag3_model"]) and bool(row["ready_for_lag7_model"])
    assert row["aqi_lag1_obs"] == 210.0 and row["aqi_lag3_obs"] == 230.0 and row["aqi_lag7_obs"] == 270.0
    assert row["trend_1d_diff"] == 90.0 and row["trend_7d_diff"] == 30.0

    # 3. Flask read-only collector status endpoint works cleanly
    r_st = client.get("/api/collector/status")
    assert r_st.status_code == 200
    sj = r_st.get_json()
    assert "genuine_trend_readiness" in sj and "prospective_verification" in sj

    # 4. Zero synthetic oversampling & diagnostics artifacts exist
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for rel in [
        "reports/v311_ctm_and_collector/v311_delhi_city_boundary_diagnostics.json",
        "reports/v311_ctm_and_collector/v311_delhi_vs_cities_diagnostics.csv",
        "reports/v311_ctm_and_collector/v311_boundary_errors_test2526.csv",
        "reports/v311_ctm_and_collector/v311_summer_monsoon_hr_events_test2526.csv",
    ]:
        assert os.path.exists(os.path.join(root, rel)), f"Missing V3.11 artifact: {rel}"
    for rel in ["src/v311_continuous_collector.py", "scripts/run_hourly_collector.py"]:
        code_lines = "\n".join(
            ln for ln in open(os.path.join(root, rel), "r", encoding="utf-8").read().splitlines()
            if not ln.lstrip().startswith("#")
        ).lower()
        assert "imblearn" not in code_lines and "smote(" not in code_lines and "adasyn(" not in code_lines


def test_v312_challenger_prospective_shadow_and_separation(tmp_path, client):
    """Verify frozen V3.12 Residual challenger, identical-cutoff dual shadow logging, >=16h gate, and API separation."""
    import json
    import sqlite3
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    import joblib
    import pandas as pd

    from src import v312_prospective_eval as p12
    from src.v3_monitoring import V3VerificationMonitor

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # 1. Registry & manifests preserve V3.8.1 as Champion and V3.12 Residual as Challenger
    reg = json.loads(open(os.path.join(root, "artifacts/champion_registry.json"), encoding="utf-8").read())
    assert reg["active_champion"] == "v3"
    assert reg["v312_prospective_shadow"]["champion_replaced"] is False
    assert reg["v312_prospective_shadow"]["tuning_frozen_on_2025_2026"] is True
    chal_path = os.path.join(root, "reports/v312_cams_ads/residual_exp/v312_res_challenger_bundle.joblib")
    assert os.path.exists(chal_path)
    b312 = joblib.load(chal_path)
    assert b312["role"] == "challenger_shadow_only" and b312["tuning_frozen"] is True
    assert len(b312["cols"]) == 126

    # 2. Isolated dual shadow logging at identical cutoff + >=16h reconciliation gate (NO fabrication!)
    db_file = tmp_path / "v312_shadow_test.sqlite"
    from src.v311_continuous_collector import init_v311_tables

    init_v311_tables(db_file)
    p12.init_v312_prospective_tables(db_file)
    ist = ZoneInfo("Asia/Kolkata")
    ref_issue = datetime(2026, 12, 20, 23, 5, tzinfo=ist)

    with sqlite3.connect(db_file) as con:
        # Day t0 = 2026-12-20 with 18 observed hours (0..17) for Delhi + ZERO hours for Patna
        for h in range(18):
            con.execute(
                "INSERT INTO v39_cpcb_hourly_store (fetched_at_utc, city, state, obs_date_ist, obs_hour_ist, last_update_ist, station_count, cpcb_aqi, dominant_pollutant, meets_cpcb_minimum, sub_indices_json, concentrations_json, station_spread_json, source) VALUES (?, 'Delhi', 'Delhi', '2026-12-20', ?, ?, 30, 290.0, 'PM2.5', 1, '{}', ?, '{}', 'ogd')",
                (ref_issue.isoformat(), h, f"2026-12-20T{h:02d}:00:00+05:30", json.dumps({"PM2.5": 115.0, "PM10": 220.0, "NO2": 45.0, "O3": 50.0})),
            )
        # Seed archived t+1 CAMS & NWP forecasts for 2026-12-21
        con.execute(
            "INSERT INTO v311_ctm_forecast_archive (captured_at_utc, issue_date_ist, target_date_ist, city, source, model_run_tag, pred_aqi, pm25, pm10, no2, o3, aod) VALUES (?, '2026-12-20', '2026-12-21', 'Delhi', 'open_meteo_cams_fc', 'test', 315.0, 140.0, 240.0, 50.0, 55.0, 0.7)",
            (ref_issue.isoformat(),),
        )
        con.execute(
            "INSERT INTO v311_ctm_forecast_archive (captured_at_utc, issue_date_ist, target_date_ist, city, source, model_run_tag, ws_mean, ws_12_17, ws_18_23, temp_mean, rh_mean, precip_sum) VALUES (?, '2026-12-20', '2026-12-21', 'Delhi', 'open_meteo_nwp_fc', 'test', 4.5, 6.2, 2.8, 13.0, 68.0, 0.0)",
            (ref_issue.isoformat(),),
        )
        con.commit()

    lres = p12.log_paired_shadow_forecasts(db_path=db_file, now_ist=ref_issue, cities=["Delhi", "Patna"])
    assert lres["ok"] is True
    assert lres["cutoff_tag"] == "2300_IST_strict"
    assert lres["logged_pairs_inserted"] == 1
    assert lres["skipped_no_ground_today"] == 1  # Patna skipped cleanly (no fabricated default!)
    # Re-running at identical cutoff must be idempotent (immutable INSERT OR IGNORE)
    lres2 = p12.log_paired_shadow_forecasts(db_path=db_file, now_ist=ref_issue, cities=["Delhi", "Patna"])
    assert lres2["logged_pairs_inserted"] == 0

    with sqlite3.connect(db_file) as con:
        rows_v3 = con.execute("SELECT model_version, forecast_date, prediction_timestamp, service_window, is_backtest FROM v3_predictions ORDER BY model_version").fetchall()
        assert len(rows_v3) == 2
        assert rows_v3[0][0] == p12.CHAL_MODEL_TAG and rows_v3[1][0] == p12.CHAMP_MODEL_TAG
        assert rows_v3[0][1] == rows_v3[1][1] == "2026-12-21"
        assert rows_v3[0][2] == rows_v3[1][2]  # identical cutoff timestamp
        assert rows_v3[0][3] == rows_v3[1][3] == p12.SHADOW_SERVICE_WINDOW
        assert rows_v3[0][4] == rows_v3[1][4] == 0

        # Insert ONLY 4 observed hours on 2026-12-21 -> MUST NOT reconcile in shadow OR V3VerificationMonitor!
        for h in (1, 2, 3, 4):
            con.execute(
                "INSERT INTO v39_cpcb_hourly_store (fetched_at_utc, city, state, obs_date_ist, obs_hour_ist, last_update_ist, station_count, cpcb_aqi, dominant_pollutant, meets_cpcb_minimum, sub_indices_json, concentrations_json, station_spread_json, source) VALUES (?, 'Delhi', 'Delhi', '2026-12-21', ?, ?, 30, 320.0, 'PM2.5', 1, '{}', '{}', '{}', 'ogd')",
                (ref_issue.isoformat(), h, f"2026-12-21T{h:02d}:00:00+05:30"),
            )
        con.commit()

    assert p12.reconcile_shadow_log(db_path=db_file, today_ist="2026-12-22", min_hours=16)["reconciled_shadow_pairs"] == 0
    mon = V3VerificationMonitor(db_path=db_file)
    assert mon.reconcile_with_actuals()["reconciled"] == 0

    # Complete 16+ hours on 2026-12-21 -> BOTH Champion & Challenger reconcile side-by-side!
    with sqlite3.connect(db_file) as con:
        for h in range(5, 18):
            con.execute(
                "INSERT INTO v39_cpcb_hourly_store (fetched_at_utc, city, state, obs_date_ist, obs_hour_ist, last_update_ist, station_count, cpcb_aqi, dominant_pollutant, meets_cpcb_minimum, sub_indices_json, concentrations_json, station_spread_json, source) VALUES (?, 'Delhi', 'Delhi', '2026-12-21', ?, ?, 30, 320.0, 'PM2.5', 1, '{}', '{}', '{}', 'ogd')",
                (ref_issue.isoformat(), h, f"2026-12-21T{h:02d}:00:00+05:30"),
            )
        con.commit()

    rec_ok = p12.reconcile_shadow_log(db_path=db_file, today_ist="2026-12-22", min_hours=16)
    assert rec_ok["reconciled_shadow_pairs"] == 1 and rec_ok["reconciled_v3_predictions"] == 2
    rep = p12.get_prospective_comparison_report(db_path=db_file)
    assert rep["champion_replaced"] is False
    assert rep["shadow_counts"]["strict_2300_verified"] == 1
    assert rep["shadow_counts"]["strict_2300_full_parity_verified"] == 0  # warmup (no lag7 yet!)
    assert rep["live_prospective_verified_only"]["strict_2300_all_verified"]["samples"] == 1
    assert rep["dev_benchmark_2025_2026_reference"]["label"] == "FROZEN_DEVELOPMENT_BENCHMARK_NOT_LIVE"

    # 3. Read-only Flask endpoint works and keeps live vs dev reference separated
    r_api = client.get("/api/prospective/comparison")
    assert r_api.status_code == 200
    aj = r_api.get_json()
    assert aj["champion_replaced"] is False
    assert "live_prospective_verified_only" in aj and "dev_benchmark_2025_2026_reference" in aj

    # 3b. Updated /evaluation page & /api/models/evaluation expose genuine V3.12 dashboard data (strict RFC 8259 JSON!)
    r_ev_api = client.get("/api/models/evaluation")
    assert r_ev_api.status_code == 200
    raw_ev = r_ev_api.get_data(as_text=True)
    def _reject_nan(tok):
        raise ValueError(f"Non-standard JSON token emitted: {tok}")
    ej = json.loads(raw_ev, parse_constant=_reject_nan)
    for key in ("headline_models", "v312_dashboard_curves", "v312_residual_summary", "v312_prospective_live", "collector_status", "v310_evaluation", "v311_diagnostics"):
        assert key in ej and ej[key], f"Missing {key} in /api/models/evaluation"
    assert len(ej["v312_dashboard_curves"]["splits"]["dev_bench_2025_2026"]["city_wise"]) == 25
    assert len(ej["v312_dashboard_curves"]["splits"]["dev_bench_2025_2026"]["seasonal"]) == 4
    r_ev_html = client.get("/evaluation")
    assert r_ev_html.status_code == 200
    html_txt = r_ev_html.get_data(as_text=True)
    for tok in ("Genuine Model Evaluation", "V3.8.1_2300_Clean", "V3.12_Residual_Challenger", "V3.9_0600_Clean", "V3.9_1200_Clean", "Model History"):
        assert tok in html_txt, f"Missing {tok} in /evaluation"
    assert 'style="' not in html_txt  # strict CSP style-src 'self' compliance!
    assert client.get("/figures/v312_opt1_o3_and_pm25_onset.png").status_code == 200
    assert client.get("/figures/v310_pr_roc_pareto_comparison.png").status_code == 200

    # 4. Zero synthetic oversampling in all V3.12 code files
    for rel in [
        "src/v312_cams_ads_features.py",
        "src/v312_prospective_eval.py",
        "scripts/freeze_v312_challenger_bundle.py",
        "scripts/run_v312_prospective_cycle.py",
        "scripts/run_v312_residual_delta_exp.py",
    ]:
        code_lines = "\n".join(
            ln for ln in open(os.path.join(root, rel), "r", encoding="utf-8").read().splitlines()
            if not ln.lstrip().startswith("#")
        ).lower()
        assert "imblearn" not in code_lines and "smote(" not in code_lines and "adasyn(" not in code_lines


def test_phase6_security_caching_and_ux_regressions(monkeypatch):
    """Phase 6 audit regressions: CSRF/admin guard, download allowlist, cache headers, advisory copy, and .dockerignore."""
    import app as airseva_app

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    client = airseva_app.app.test_client()

    # 1. All 5 primary pages return 200, strict CSP, zero inline style=, and removed routes stay 404
    for route in ("/", "/planner", "/analytics", "/evaluation", "/about"):
        resp = client.get(route)
        assert resp.status_code == 200, route
        assert "Content-Security-Policy" in resp.headers
        assert "style-src 'self'" in resp.headers["Content-Security-Policy"]
        assert resp.headers.get("X-Frame-Options") == "DENY"
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert 'style="' not in resp.get_data(as_text=True), f"Inline style found on {route}"
    for removed in ("/simulator", "/compare", "/network"):
        assert client.get(removed).status_code == 404, removed

    # 2. Cache-Control hygiene: static/figures cacheable, APIs strictly no-store
    r_css = client.get("/static/css/style.css")
    assert r_css.status_code == 200 and "max-age=3600" in r_css.headers.get("Cache-Control", "")
    r_fig = client.get("/figures/v312_opt1_o3_and_pm25_onset.png")
    assert r_fig.status_code == 200 and "max-age=3600" in r_fig.headers.get("Cache-Control", "")
    r_api = client.get("/api/map/snapshot?mode=replay")
    assert r_api.status_code == 200 and "no-store" in r_api.headers.get("Cache-Control", "")

    # 3. Allowlisted report downloads block traversal, .env, and DBs
    assert client.get("/reports/download/ARCHITECTURE.md").status_code == 200
    assert client.get("/reports/download/v38_pr_sweep_val2024.csv").status_code == 200
    for blocked in (".env", "../.env", "..%2f.env", "database/airseva.db", "airseva.db", "nonexistent.md"):
        assert client.get(f"/reports/download/{blocked}").status_code == 404, blocked

    # 4. Phase 4 analytics validation + replay cache consistency
    assert client.get("/api/analytics/compare?cities=Delhi,Mumbai,Bengaluru,Patna,Kolkata").status_code == 400
    assert client.get("/api/analytics/compare?cities=Atlantis").status_code == 404
    r_c1 = client.get("/api/analytics/compare?cities=Delhi,Mumbai&mode=replay&window=2300&days=30")
    r_c2 = client.get("/api/analytics/compare?cities=Delhi,Mumbai&mode=replay&window=2300&days=30")
    assert r_c1.status_code == 200 and r_c2.status_code == 200
    assert r_c1.get_json()["cities"] == r_c2.get_json()["cities"]

    # 5. State-mutating POST endpoints block cross-origin CSRF and enforce optional AIRSEVA_ADMIN_TOKEN
    monkeypatch.setenv("AIRSEVA_ADMIN_TOKEN", "unit-test-admin-secret")
    assert client.post("/api/monitoring/reconcile", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/api/scheduler/morning/run", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/api/monitoring/reconcile").status_code == 403
    assert client.post("/api/monitoring/reconcile", headers={"X-Admin-Token": "wrong"}).status_code == 403
    monkeypatch.delenv("AIRSEVA_ADMIN_TOKEN", raising=False)

    # 6. Advisory phrasing fix: no duplicate "outdoor" wording
    adv_high = build_personalized_advisory(
        location_label="Delhi", predicted_aqi=360.0,
        predicted_risk_tier=2, high_risk_prob=0.9,
        prediction_interval={"low": 330.0, "high": 390.0},
        pollutant_info={"dominant_pollutant": "PM2.5", "concentrations": {"PM2.5": 200.0}},
        health_profile="healthy_adult", activity="general_outdoor",
        duration_minutes=45,
    )
    adv_mod = build_personalized_advisory(
        location_label="Delhi", predicted_aqi=195.0,
        predicted_risk_tier=1, high_risk_prob=0.1,
        prediction_interval={"low": 165.0, "high": 225.0},
        pollutant_info={"dominant_pollutant": "PM2.5", "concentrations": {"PM2.5": 90.0}},
        health_profile="healthy_adult", activity="outdoor_exercise",
        duration_minutes=45,
    )
    for txt in adv_high["precautions"] + adv_mod["precautions"]:
        low = txt.lower()
        assert "outdoor general outdoor" not in low, txt
        assert "outdoor exercise / sports outdoors" not in low, txt

    # 7. .dockerignore blocks secrets, DBs, and heavy local caches from Docker build context
    di_path = os.path.join(root, ".dockerignore")
    assert os.path.isfile(di_path)
    di_txt = open(di_path, "r", encoding="utf-8").read()
    for pat in (".env", ".cdsapirc", "database/*.db", "data/xkdr_cache/"):
        assert pat in di_txt, pat

    # 8. Evaluation bundle exposes Phase 5 sweeps & downloads cleanly
    ev_j = client.get("/api/models/evaluation").get_json()
    assert len(ev_j["threshold_sweeps"]["v381_val2024"]["rows"]) == 41
    assert len(ev_j["threshold_sweeps"]["v310_dev2526"]["rows"]) == 44
    assert len(ev_j["downloadable_reports"]) >= 15
