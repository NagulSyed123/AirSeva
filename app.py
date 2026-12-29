"""
Air Seva — Flask Application & REST API
"Predict the Air. Plan Your Day. Protect Your Health."
Focused 4-page environmental intelligence system:
  /            -> Environmental Dashboard
  /planner     -> Monthly Outdoor Planner
  /evaluation  -> ML Evaluation & Explainability
  /about       -> About & Methodology
"""

import json
import os
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from flask import (
    Flask,
    Response,
    g,
    jsonify,
    render_template,
    request,
    send_from_directory,
)

from config import BASE_DIR, CITY_COORDS, DATA_PROCESSED_DIR, DATA_RAW_DIR, FIGURES_DIR, MODEL_VERSION
from src.advisory import HEALTH_PROFILES, OUTDOOR_ACTIVITIES, build_personalized_advisory
from src.calendar_service import CalendarService
from src.data_quality import assess_data_quality
from src.database import AirSevaDatabase
from src.forecast_service import (
    I18N_PACK,
    audit_window_feature_contract,
    build_activity_ics,
    build_unified_forecast,
    evaluate_watchlist_alerts,
)
from src.condition_kb import normalize_and_resolve_conditions, search_conditions
from src.environmental_intelligence import (
    build_provenance_record,
    build_weather_pollution_relationships,
    classify_wmo_weather,
    explain_source_discrepancy,
)
from src.health_intelligence import (
    compute_exposure_proxy_summary,
    evaluate_family_protection,
    evaluate_health_intelligence,
    get_knowledge_base_payload,
)
from src.location_service import LocationService
from src.predictor import AirSevaPredictor
from src.preprocessing import get_cpcb_category
from src.security import enforce_rate_limit, is_production_env, verify_admin_post
from src.station_playback import (
    build_recommendation_explanation,
    build_report_csv,
    get_city_recent_aqi_series,
    get_city_stations,
    get_playback_dates,
    get_playback_frame,
    get_pollutant_explorer_data,
)
from src.v3_monitoring import V3VerificationMonitor
from src.voice_assistant import handle_voice_query
from src.v34_cpcb_realtime import fetch_realtime_cpcb_data_gov, probe_external_sources_metadata
from src.v34_morning_updater import (
    get_intraday_update_status,
    get_morning_update_status,
    run_intraday_forecast_update,
    run_morning_forecast_update,
    start_background_morning_scheduler,
)
from src.v35_operational_router import apply_operational_source_routing, fetch_silam_live_for_city
from src.v38_api_cache import get_api_cache_status
from src.v311_continuous_collector import get_active_collector_db_path, get_collector_status
from src.v312_prospective_eval import get_prospective_comparison_report
from src.prospective_e1_v381 import build_prospective_comparison_report as build_e1_prospective_report
from src.weather_fetcher import (
    fetch_light_weather_intelligence,
    fetch_recent_city_observations,
    get_telemetry_cache_epoch,
    query_optional_openaq_latest,
    query_optional_xkdr_status,
)

ALLOWED_FIGURES = {
    "classification_comparison.png",
    "threshold_optimization.png",
    "confusion_matrices.png",
    "shap_global_importance.png",
    "multi_horizon_benchmark.png",
    "01_historical_aqi_trends.png",
    "02_actual_vs_predicted_aqi.png",
    "03_future_7day_forecast_benchmark.png",
    "04_pollutant_distributions.png",
    "05_model_comparison.png",
    "06_residual_error_distribution.png",
    "07_walk_forward_learning_curve.png",
    "08_confusion_matrices.png",
    "09_city_wise_performance.png",
    "10_seasonal_performance.png",
    "11_shap_feature_importance.png",
    "12_cams_domain_calibration.png",
    "v34_morning_precision_recall_frontier.png",
    "v34_silam_ctm_operational_benchmark.png",
    "v35_horizon_progression_2300_0600_1200.png",
    "v35_operational_source_tier_benchmark.png",
    "v36_pr_roc_comparison.png",
    "v37_pr_roc_comparison.png",
    "v37_residuals_and_shap.png",
    "v38_pr_roc_comparison.png",
    "v38_operational_and_recall.png",
    "v39_pr_roc_comparison.png",
    "v310_pr_roc_pareto_comparison.png",
    "v310_feature_importance_and_seasons.png",
    "v312_opt1_o3_and_pm25_onset.png",
    "fc_01_actual_vs_predicted_aqi.png",
    "fc_02_regression_r2_rmse_mae.png",
    "fc_03_3class_accuracy_macro_f1_balacc.png",
    "fc_04_residual_distribution_and_bands.png",
    "fc_05_confusion_matrices_counts.png",
    "fc_06_historical_prediction_trend.png",
    "fc_07_forecast_horizon_progression.png",
}

ALLOWED_REPORTS = {
    "PROSPECTIVE_LIVE_VALIDATION_PROTOCOL.md": (os.path.join("docs", "PROSPECTIVE_LIVE_VALIDATION_PROTOCOL.md"), "Prospective Live Validation Protocol (V3.8.1 vs E1)", "Protocol (.md)"),
    "prospective_protocol_and_manifest.json": (os.path.join("reports", "prospective_e1_v381", "prospective_protocol_and_manifest.json"), "Frozen V3.8.1 / E1 / V3.9 SHA-256 Manifest", "Manifest (.json)"),
    "COMPLETE_TECHNICAL_EVALUATION_REPORT.md": (os.path.join("docs", "COMPLETE_TECHNICAL_EVALUATION_REPORT.md"), "Complete Technical Evaluation Report (All Metrics, Recall & Limitations)", "Master Report (.md)"),
    "final_consolidation_summary.json": (os.path.join("reports", "final_consolidation", "final_consolidation_summary.json"), "Final Consolidation Regression & 3-Class Summary", "Evaluation Summary (.json)"),
    "V312_FINAL_EXPERIMENTS_AND_PROSPECTIVE_REPORT.md": ("V312_FINAL_EXPERIMENTS_AND_PROSPECTIVE_REPORT.md", "V3.12 Final Experiments & Prospective Report", "Technical Report (.md)"),
    "V311_CONTINUOUS_COLLECTION_AND_ROOT_CAUSE_REPORT.md": ("V311_CONTINUOUS_COLLECTION_AND_ROOT_CAUSE_REPORT.md", "V3.11 Continuous Collection & Root-Cause Report", "Technical Report (.md)"),
    "V310_NEXTDAY_RECALL_OPTIMIZATION_REPORT.md": ("V310_NEXTDAY_RECALL_OPTIMIZATION_REPORT.md", "V3.10 Next-Day Recall Optimization Report", "Technical Report (.md)"),
    "V39_FINAL_OPERATIONAL_REPORT.md": ("V39_FINAL_OPERATIONAL_REPORT.md", "V3.9 Final Operational Report", "Technical Report (.md)"),
    "V38_OPERATIONAL_RELIABILITY_REPORT.md": ("V38_OPERATIONAL_RELIABILITY_REPORT.md", "V3.8.1 Temporal Audit & Reliability Report", "Technical Report (.md)"),
    "V37_NEXTDAY_OPTIMIZATION_REPORT.md": ("V37_NEXTDAY_OPTIMIZATION_REPORT.md", "V3.7 Next-Day Optimization Report", "Historical Report (.md)"),
    "V36_FINAL_REPORT.md": ("V36_FINAL_REPORT.md", "V3.6 Intraday Optimization Report", "Historical Report (.md)"),
    "V35_FINAL_REPORT.md": ("V35_FINAL_REPORT.md", "V3.5 Final Report", "Historical Report (.md)"),
    "V34_REPORT.md": ("V34_REPORT.md", "V3.4 Morning Update Report", "Historical Report (.md)"),
    "V33_OPTIMIZATION_REPORT.md": ("V33_OPTIMIZATION_REPORT.md", "V3.3 Optimization Report", "Historical Report (.md)"),
    "V32_OPTIMIZATION_REPORT.md": ("V32_OPTIMIZATION_REPORT.md", "V3.2 Optimization Report", "Historical Report (.md)"),
    "CLASSIFICATION_OPTIMIZATION_REPORT.md": ("CLASSIFICATION_OPTIMIZATION_REPORT.md", "V3.1 Classification Optimization Report", "Historical Report (.md)"),
    "ARCHITECTURE.md": ("ARCHITECTURE.md", "System Architecture Overview", "Architecture (.md)"),
    "v312_res_summary.json": (os.path.join("reports", "v312_cams_ads", "residual_exp", "v312_res_summary.json"), "V3.12 Residual ΔAQI Metrics Summary", "Evaluation Summary (.json)"),
    "v312_challenger_manifest.json": (os.path.join("reports", "v312_cams_ads", "residual_exp", "v312_challenger_manifest.json"), "Frozen Champion/Challenger Manifest", "Manifest (.json)"),
    "v39_task6_morning_intraday_audit.json": (os.path.join("reports", "v39_opt", "v39_task6_morning_intraday_audit.json"), "V3.9 Morning & Midday Zero-ERA5 Audit", "Evaluation Summary (.json)"),
    "v38_evaluation_report.json": (os.path.join("reports", "v38_opt", "v38_evaluation_report.json"), "V3.8.1 Evaluation & SHAP Audit", "Evaluation Summary (.json)"),
    "v38_pr_sweep_val2024.csv": (os.path.join("reports", "v38_opt", "v38_pr_sweep_val2024.csv"), "V3.8.1 Val-2024 Threshold Sweep", "Threshold Sweep (.csv)"),
    "v310_pareto_frontier_test2526.csv": (os.path.join("reports", "v310_recall_opt", "v310_pareto_frontier_test2526.csv"), "V3.10 Dev 2025–2026 Pareto Sweep", "Threshold Sweep (.csv)"),
}

app = Flask(__name__, template_folder="templates", static_folder="static")

location_svc = LocationService()
calendar_svc = CalendarService()
predictor = AirSevaPredictor()
db = AirSevaDatabase()
v3_monitor = V3VerificationMonitor()
db.sync_locations(location_svc.registry)


@app.before_request
def _set_csp_nonce():
    g.csp_nonce = secrets.token_urlsafe(16)
    if request.path.startswith("/api/"):
        bucket = "admin" if request.method == "POST" and ("/scheduler/" in request.path or "/reconcile" in request.path or "/record" in request.path) else "api"
        limit = 12 if bucket == "admin" else 90
        rl = enforce_rate_limit(request, bucket=bucket, limit=limit, window_seconds=60.0, app_config=app.config)
        if rl is not None:
            return rl


@app.after_request
def _apply_security_headers(response):
    nonce = getattr(g, "csp_nonce", "")
    csp = (
        f"default-src 'self'; "
        f"script-src 'self' 'nonce-{nonce}'; "
        f"style-src 'self'; "
        f"img-src 'self' data:; "
        f"connect-src 'self'; "
        f"object-src 'none'; "
        f"base-uri 'none'; "
        f"frame-ancestors 'none';"
    )
    response.headers["Content-Security-Policy"] = csp
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), geolocation=(), microphone=(self)"
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    if request.is_secure or request.headers.get("X-Forwarded-Proto", "").lower() == "https":
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    if request.path.startswith("/static/") or request.path.startswith("/figures/"):
        response.headers["Cache-Control"] = "public, max-age=3600"
    elif request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.url_defaults
def _bust_static_cache(endpoint, values):
    """Append file-mtime query version to /static/ URLs so browsers never run stale JS/CSS."""
    if endpoint == "static" and "filename" in values and "v" not in values:
        fp = os.path.join(app.static_folder or "", values["filename"])
        try:
            values["v"] = int(os.path.getmtime(fp))
        except OSError:
            pass


@app.route("/favicon.ico")
def favicon_ico():
    """Minimal inline SVG favicon to prevent noisy 404 requests."""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
        '<rect width="32" height="32" rx="8" fill="#10b981"/>'
        '<path d="M8 14h10a3 3 0 1 0-3-3M7 20h14a3 3 0 1 1-3 3" '
        'fill="none" stroke="#041e14" stroke-width="2.5" stroke-linecap="round"/></svg>'
    )
    return Response(svg, mimetype="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})


def _verify_admin_post():
    """Guard state-mutating admin POST endpoints (CSRF Origin check + fail-closed prod token)."""
    return verify_admin_post(request, app.config)


@app.errorhandler(404)
def _not_found(err):
    if request.path.startswith("/api/") or request.path.startswith("/figures/") or request.path.startswith("/reports/download/"):
        return jsonify({"error": "Requested resource not found"}), 404
    return (
        render_template(
            "error.html",
            code=404,
            title="Page Not Found",
            message="The requested Air Seva page does not exist.",
            active_nav="",
            csp_nonce=getattr(g, "csp_nonce", ""),
        ),
        404,
    )


@app.errorhandler(500)
def _internal_error(err):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Internal prediction service error"}), 500
    return (
        render_template(
            "error.html",
            code=500,
            title="Service Temporarily Unavailable",
            message="An internal forecasting error occurred. Air Seva never displays fabricated estimates.",
            active_nav="",
            csp_nonce=getattr(g, "csp_nonce", ""),
        ),
        500,
    )


# ── Thread-safe pure-environmental caches (ZERO health profiles / user data stored!) ──
_ENV_CACHE_LOCK = threading.Lock()
_ENV_CTX_LOCKS: Dict[str, threading.Lock] = {}
_ENV_CTX_CACHE: Dict[tuple, tuple] = {}
_ENV_FC_CACHE: Dict[tuple, tuple] = {}
_ENV_LIVE_TTL_SEC = 180.0
_ENV_REPLAY_TTL_SEC = 300.0


def clear_env_caches() -> None:
    """Clear pure-environmental telemetry & forecast caches (for tests or manual refresh)."""
    with _ENV_CACHE_LOCK:
        _ENV_CTX_CACHE.clear()
        _ENV_FC_CACHE.clear()


def _get_env_ctx_lock(key: str) -> threading.Lock:
    with _ENV_CACHE_LOCK:
        lk = _ENV_CTX_LOCKS.get(key)
        if lk is None:
            lk = threading.Lock()
            _ENV_CTX_LOCKS[key] = lk
        return lk


def _load_telemetry_context(city: str, mode: str = "live", preset: str = "latest") -> Dict[str, Any]:
    """
    Retrieve verified environmental inputs and assess data quality.
    Uses a thread-safe pure-environmental TTL cache + per-city single-flight lock
    (keyed strictly by city, mode, preset, db/predictor identity — NEVER health profiles)
    so parallel dashboard/advisory/comparison requests never duplicate upstream fetches.
    Strictly distinguishes Live Telemetry vs Explicit Historical Replay (no silent substitution).
    """
    loc_info = location_svc.get_location(city)
    if loc_info is None:
        return {"valid_city": False, "loc_info": None}

    ttl = _ENV_REPLAY_TTL_SEC if mode == "replay" else _ENV_LIVE_TTL_SEC
    wf_epoch = get_telemetry_cache_epoch()
    cache_key = (city, mode, preset, id(db), id(predictor), wf_epoch)
    now_m = time.monotonic()
    with _ENV_CACHE_LOCK:
        hit = _ENV_CTX_CACHE.get(cache_key)
        if hit is not None and (now_m - hit[0]) < ttl:
            return hit[1]

    with _get_env_ctx_lock(f"{city}::{mode}::{preset}"):
        now_m = time.monotonic()
        with _ENV_CACHE_LOCK:
            hit = _ENV_CTX_CACHE.get(cache_key)
            if hit is not None and (now_m - hit[0]) < ttl:
                return hit[1]
        res = _load_telemetry_context_uncached(city, loc_info, mode=mode, preset=preset)
        if res.get("available"):
            with _ENV_CACHE_LOCK:
                if len(_ENV_CTX_CACHE) > 96:
                    _ENV_CTX_CACHE.clear()
                _ENV_CTX_CACHE[cache_key] = (time.monotonic(), res)
        return res


def _load_telemetry_context_uncached(city: str, loc_info: Dict[str, Any], mode: str = "live", preset: str = "latest") -> Dict[str, Any]:

    if mode == "replay":
        snap = predictor.get_replay_snapshot(city, preset=preset)
        if snap is None:
            dq = assess_data_quality(None, ["no_archive_snapshot"], loc_info["coverage_status"], observation_type="historical_replay")
            return {
                "valid_city": True,
                "loc_info": loc_info,
                "available": False,
                "mode": "replay",
                "reference_date": datetime.now().strftime("%Y-%m-%d"),
                "data_source": "cpcb_historical_replay",
                "observation_type": "historical_archive_replay",
                "source_label": "Historical Archive Replay Unavailable for this location",
                "latest_timestamp": None,
                "features": None,
                "data_quality": dq,
                "current_instant": None,
                "daily_aq_series": [],
            }
        # In explicit replay mode, treat archive reference_date cleanly as fresh relative to replay cutoff
        missing = [k for k, v in snap["features"].items() if v is None]
        dq = {
            "can_predict": bool(loc_info["supported_for_prediction"]),
            "reliability_status": "reliable_historical_replay" if loc_info["supported_for_prediction"] else "unsupported_location",
            "freshness_status": f"historical_replay ({snap['reference_date']})",
            "age_hours": 0.0,
            "observation_type": "historical_cpcb_ground_replay",
            "is_partial_day": False,
            "missing_features_count": len(missing),
            "missing_features": missing,
            "city_coverage_status": loc_info["coverage_status"],
            "status_note": f"Explicit Historical Research Replay pinned to {snap['reference_date']} (NOT live weather).",
        }
        return {
            "valid_city": True,
            "loc_info": loc_info,
            "available": True,
            "mode": "replay",
            "reference_date": snap["reference_date"],
            "data_source": f"cpcb_historical_replay_{preset}",
            "observation_type": "historical_cpcb_ground_replay",
            "source_label": f"Historical CPCB Ground Replay ({snap['reference_date']} — Demo/Research Mode)",
            "latest_timestamp": snap["reference_date"],
            "features": snap["features"],
            "data_quality": dq,
            "current_instant": {
                "aqi": snap["features"].get("AQI"),
                "category": (
                    get_cpcb_category(snap["features"].get("AQI"))["category"]
                    if snap["features"].get("AQI") is not None
                    else None
                ),
                "pollutants": {
                    k: snap["features"].get(k)
                    for k in ("PM2.5", "PM10", "NO2", "SO2", "CO", "O3")
                },
                "boundary_layer_height_m": None,
            },
            "daily_aq_series": snap["history"],
            "live_bundle": None,
        }

    # Default: Real-time live Open-Meteo telemetry
    if not loc_info["supported_for_prediction"]:
        dq = assess_data_quality(None, [], "unsupported", observation_type="modeled_atmospheric_estimate")
        return {
            "valid_city": True,
            "loc_info": loc_info,
            "available": False,
            "mode": "live",
            "reference_date": datetime.now().strftime("%Y-%m-%d"),
            "data_source": "unsupported",
            "observation_type": "none",
            "source_label": "Unsupported candidate location (no benchmark training history)",
            "latest_timestamp": None,
            "features": None,
            "data_quality": dq,
            "current_instant": None,
            "daily_aq_series": [],
            "live_bundle": None,
        }

    # Launch Open-Meteo obs + OGD RT-CPCB + FMI SILAM concurrently (3-way parallel cold load)
    from datetime import timedelta as _td
    persist_flag = os.environ.get("AIRSEVA_READONLY_GET", "").strip().lower() not in ("1", "true", "yes")
    now_ist = datetime.now(timezone(_td(hours=5, minutes=30)))
    today_ist_s = now_ist.strftime("%Y-%m-%d")
    tgt_ist_s = (now_ist + _td(days=1)).strftime("%Y-%m-%d")

    def _fetch_rt():
        return fetch_realtime_cpcb_data_gov(target_city=city, persist_db=persist_flag, db_path=v3_monitor.db_path)

    def _fetch_silam():
        try:
            return fetch_silam_live_for_city(city, tgt_ist_s, timeout=5)
        except Exception:
            return None

    rt_cpcb = None
    silam_fc = None
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_live = pool.submit(fetch_recent_city_observations, city, 10)
        f_rt = pool.submit(_fetch_rt)
        f_sil = pool.submit(_fetch_silam)
        live = f_live.result()
        try:
            rt_cpcb = f_rt.result(timeout=18)
        except Exception as exc:
            rt_cpcb = {
                "available": False,
                "status": "timeout",
                "reason": f"Live CPCB OGD snapshot exceeded request budget ({type(exc).__name__}); routed to CAMS fallback.",
                "cities": {},
            }
        try:
            silam_fc = f_sil.result(timeout=8)
        except Exception:
            silam_fc = None

    dq = assess_data_quality(
        live.get("latest_timestamp"),
        live.get("missing_features", []),
        loc_info["coverage_status"],
        observation_type=live.get("observation_type", "unavailable"),
        is_partial_day=live.get("is_partial_day", False),
    )

    if live.get("available") and persist_flag:
        # Persist recent daily observations into SQLite (skipped in read-only GET mode to avoid lock contention)
        wx_map = {w["date"]: w for w in live.get("daily_wx_series", [])}
        blh = (live.get("current_instant") or {}).get("boundary_layer_height_m")
        for aq_rec in live.get("daily_aq_series", [])[-3:]:
            db.save_observation(
                city=city,
                obs_date=aq_rec["date"],
                source=live["source"],
                observation_type=live["observation_type"],
                aq_rec=aq_rec,
                wx_rec=wx_map.get(aq_rec["date"], {}),
                blh=blh if aq_rec["date"] == live["reference_date"] else None,
            )
    if live.get("available"):
        # Strict date-alignment guard: only attach SILAM forecast if reference_date matches today IST
        if live.get("reference_date") and live.get("reference_date") != today_ist_s:
            try:
                alt_tgt_s = (datetime.strptime(live["reference_date"], "%Y-%m-%d") + _td(days=1)).strftime("%Y-%m-%d")
                silam_fc = fetch_silam_live_for_city(city, alt_tgt_s, timeout=5)
            except Exception:
                silam_fc = None
        if isinstance(live.get("features"), dict):
            live["features"]["realtime_cpcb"] = rt_cpcb
            if silam_fc:
                live["features"]["silam_fc"] = silam_fc
    else:
        rt_cpcb = None
        silam_fc = None

    return {
        "valid_city": True,
        "loc_info": loc_info,
        "available": live.get("available", False),
        "mode": "live",
        "reference_date": live["reference_date"],
        "data_source": live["source"],
        "observation_type": live["observation_type"],
        "source_label": live["source_label"],
        "latest_timestamp": live.get("latest_timestamp"),
        "forecast_issued_at_ist": live.get("forecast_issued_at_ist"),
        "observation_cutoff_ist": live.get("observation_cutoff_ist"),
        "completed_hours_today": live.get("completed_hours_today"),
        "future_hours_excluded": live.get("future_hours_excluded"),
        "features": live.get("features"),
        "data_quality": dq,
        "current_instant": live.get("current_instant"),
        "daily_aq_series": live.get("daily_aq_series", []),
        "live_bundle": live if live.get("available") else None,
        "realtime_cpcb": rt_cpcb,
        "silam_fc": silam_fc,
    }


def _parse_advisory_params(src: Dict[str, Any]) -> Dict[str, Any]:
    prof = str(src.get("health_profile", "healthy_adult")).strip()
    if prof not in HEALTH_PROFILES:
        prof = "healthy_adult"
    act = str(src.get("activity", "general_outdoor")).strip()
    if act not in OUTDOOR_ACTIVITIES:
        act = "general_outdoor"
    try:
        dur = max(5, min(720, int(src.get("duration", src.get("duration_minutes", 30)))))
    except (TypeError, ValueError):
        dur = 30
    inten = str(src.get("intensity", "")).strip().lower()
    if inten == "light":
        inten = "low"
    elif inten not in ("low", "moderate", "vigorous"):
        inten = None
    mode = "replay" if str(src.get("mode", "live")).lower() == "replay" else "live"
    preset = "peak" if str(src.get("preset", "latest")).lower() == "peak" else "latest"
    return {
        "health_profile": prof,
        "activity": act,
        "duration_minutes": dur,
        "intensity": inten,
        "mode": mode,
        "preset": preset,
    }


# ---------------------------------------------------------------------------
# Focused 4 Application Pages (Section 23)
# ---------------------------------------------------------------------------

@app.route("/")
def dashboard_view():
    return render_template(
        "dashboard.html",
        active_nav="dashboard",
        locations=location_svc.get_locations_payload(),
        health_profiles=HEALTH_PROFILES,
        activities=OUTDOOR_ACTIVITIES,
        metrics=predictor.metrics_summary,
        csp_nonce=g.csp_nonce,
    )


@app.route("/forecast")
def forecast_view():
    """Dedicated Forecast workspace showing today vs tomorrow, 3 windows, pollutants, hourly proxies & revisions."""
    return render_template(
        "forecast.html",
        active_nav="forecast",
        locations=location_svc.get_locations_payload(),
        health_profiles=HEALTH_PROFILES,
        activities=OUTDOOR_ACTIVITIES,
        csp_nonce=g.csp_nonce,
    )


@app.route("/planner")
def planner_view():
    return render_template(
        "planner.html",
        active_nav="planner",
        locations=location_svc.get_locations_payload(),
        health_profiles=HEALTH_PROFILES,
        activities=OUTDOOR_ACTIVITIES,
        csp_nonce=g.csp_nonce,
    )


def _sanitize_json_rfc(obj: Any) -> Any:
    """Recursively replace non-standard float NaN/Infinity with None for strict RFC 8259 JSON."""
    import math

    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_rfc(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_rfc(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json_rfc(v) for v in obj]
    return obj


def _abs_rel(rel_path: str) -> str:
    return rel_path if os.path.isabs(rel_path) else os.path.join(BASE_DIR, rel_path)


def _load_json_safe(rel_path: str) -> Dict[str, Any]:
    full = _abs_rel(rel_path)
    if not os.path.exists(full):
        return {}
    try:
        with open(full, "r", encoding="utf-8") as f:
            data = json.load(f)
        data = _sanitize_json_rfc(data)
        return data if isinstance(data, dict) else {"items": data}
    except Exception:
        return {}


_CACHE_LOCK = threading.Lock()
_V312_STATIC_CACHE: Dict[str, Any] = {"sig": None, "data": None}
_EVAL_API_STATIC_CACHE: Dict[str, Any] = {"sig": None, "data": None}
_ANALYTICS_REPLAY_CACHE: Dict[tuple, tuple] = {}
_ANALYTICS_CACHE_TTL_SEC = 120.0
_ANALYTICS_CACHE_MAX = 48

_V312_WATCHED_FILES = [
    os.path.join("reports", "v312_cams_ads", "residual_exp", "v312_res_top25_importances.csv"),
    os.path.join("reports", "v312_cams_ads", "opt1", "v312_opt1_o3_regression.csv"),
    os.path.join("reports", "v312_cams_ads", "opt1", "v312_opt1_pm25_onset_specialist.csv"),
    os.path.join("reports", "v312_cams_ads", "v312_init_pm25_onset_results.csv"),
    os.path.join("reports", "v38_opt", "v38_source_feature_availability.csv"),
    os.path.join("reports", "v38_opt", "v38_model_comparison.csv"),
    os.path.join("reports", "v38_opt", "v38_pr_sweep_val2024.csv"),
    os.path.join("reports", "v310_recall_opt", "v310_pareto_frontier_test2526.csv"),
    os.path.join("reports", "v312_cams_ads", "residual_exp", "v312_res_summary.json"),
    os.path.join("reports", "v312_cams_ads", "residual_exp", "v312_challenger_manifest.json"),
    os.path.join("reports", "v312_cams_ads", "opt1", "v312_opt1_summary.json"),
    os.path.join("reports", "v312_cams_ads", "v312_init_summary.json"),
    os.path.join("reports", "v312_prospective", "v312_dashboard_curves.json"),
    os.path.join("reports", "v310_recall_opt", "v310_evaluation_report.json"),
    os.path.join("reports", "v310_recall_opt", "v310_task1_fn_diagnostics.json"),
    os.path.join("reports", "v311_ctm_and_collector", "v311_delhi_city_boundary_diagnostics.json"),
    os.path.join("reports", "v311_ctm_and_collector", "v311_silam_ctm_evaluation.json"),
    os.path.join("artifacts", "champion_registry.json"),
    os.path.join("reports", "v38_opt", "v38_evaluation_report.json"),
    os.path.join("reports", "v39_opt", "v39_task6_morning_intraday_audit.json"),
    os.path.join("reports", "v39_opt", "v39_rt_operational_summary.json"),
    os.path.join("reports", "final_consolidation", "final_consolidation_summary.json"),
]


def _files_mtime_sig(paths):
    sig = []
    for p in paths:
        full = _abs_rel(p)
        try:
            st = os.stat(full)
            sig.append((p, st.st_mtime_ns, st.st_size))
        except OSError:
            sig.append((p, None, None))
    return tuple(sig)


def _build_v312_evaluation_bundle() -> Dict[str, Any]:
    """Assemble verified saved evaluation artifacts (static files mtime-cached with Lock; live always fresh)."""
    import csv

    sig = _files_mtime_sig(_V312_WATCHED_FILES)
    with _CACHE_LOCK:
        if _V312_STATIC_CACHE["sig"] == sig and _V312_STATIC_CACHE["data"] is not None:
            cached_data = _V312_STATIC_CACHE["data"]
        else:
            cached_data = None
    if cached_data is not None:
        return {
            **cached_data,
            "v312_prospective_live": get_prospective_comparison_report(db_path=v3_monitor.db_path),
            "collector_status": get_collector_status(db_path=get_active_collector_db_path(v3_monitor.db_path)),
        }

    res_top25: list = []
    imp_csv = _abs_rel(os.path.join("reports", "v312_cams_ads", "residual_exp", "v312_res_top25_importances.csv"))
    if os.path.exists(imp_csv):
        with open(imp_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                res_top25.append({"feature": row.get("feature", ""), "imp_cb": round(float(row.get("imp_cb", 0.0)), 2)})

    v312_opt1_o3: list = []
    o3_csv = _abs_rel(os.path.join("reports", "v312_cams_ads", "opt1", "v312_opt1_o3_regression.csv"))
    if os.path.exists(o3_csv):
        with open(o3_csv, "r", encoding="utf-8") as f:
            v312_opt1_o3 = list(csv.DictReader(f))

    v312_opt1_onset: list = []
    on_csv = _abs_rel(os.path.join("reports", "v312_cams_ads", "opt1", "v312_opt1_pm25_onset_specialist.csv"))
    if os.path.exists(on_csv):
        with open(on_csv, "r", encoding="utf-8") as f:
            v312_opt1_onset = list(csv.DictReader(f))

    v312_init_pm25: list = []
    in_csv = _abs_rel(os.path.join("reports", "v312_cams_ads", "v312_init_pm25_onset_results.csv"))
    if os.path.exists(in_csv):
        with open(in_csv, "r", encoding="utf-8") as f:
            v312_init_pm25 = list(csv.DictReader(f))

    v38_ops_avail: list = []
    av_csv = _abs_rel(os.path.join("reports", "v38_opt", "v38_source_feature_availability.csv"))
    if os.path.exists(av_csv):
        with open(av_csv, "r", encoding="utf-8") as f:
            v38_ops_avail = list(csv.DictReader(f))

    v38_history_rows: list = []
    h_csv = _abs_rel(os.path.join("reports", "v38_opt", "v38_model_comparison.csv"))
    if os.path.exists(h_csv):
        with open(h_csv, "r", encoding="utf-8") as f:
            v38_history_rows = [
                r for r in csv.DictReader(f)
                if r.get("split") in ("test_all_2025_2026", "unseen12b_cpcb_2025_2026")
            ]

    v312_res_summary = _load_json_safe(os.path.join("reports", "v312_cams_ads", "residual_exp", "v312_res_summary.json"))
    v312_manifest = _load_json_safe(os.path.join("reports", "v312_cams_ads", "residual_exp", "v312_challenger_manifest.json"))
    v312_opt1_summary = _load_json_safe(os.path.join("reports", "v312_cams_ads", "opt1", "v312_opt1_summary.json"))
    v312_init_summary = _load_json_safe(os.path.join("reports", "v312_cams_ads", "v312_init_summary.json"))
    v312_curves = _load_json_safe(os.path.join("reports", "v312_prospective", "v312_dashboard_curves.json"))
    v310_eval = _load_json_safe(os.path.join("reports", "v310_recall_opt", "v310_evaluation_report.json"))
    v310_fn = _load_json_safe(os.path.join("reports", "v310_recall_opt", "v310_task1_fn_diagnostics.json"))
    v311_diag = _load_json_safe(os.path.join("reports", "v311_ctm_and_collector", "v311_delhi_city_boundary_diagnostics.json"))
    v311_silam = _load_json_safe(os.path.join("reports", "v311_ctm_and_collector", "v311_silam_ctm_evaluation.json"))
    reg_info = _load_json_safe(os.path.join("artifacts", "champion_registry.json"))

    # Curated headline comparison table (strictly verbatim from saved reports!)
    v38_eval = _load_json_safe(os.path.join("reports", "v38_opt", "v38_evaluation_report.json"))
    v39_t6 = _load_json_safe(os.path.join("reports", "v39_opt", "v39_task6_morning_intraday_audit.json"))
    v39_rt = _load_json_safe(os.path.join("reports", "v39_opt", "v39_rt_operational_summary.json"))

    res_cls_dev = {
        r["model"]: r for r in v312_res_summary.get("cls_metrics", []) if r.get("split") == "dev_bench_2025_2026"
    }
    res_cls_u12 = {
        r["model"]: r for r in v312_res_summary.get("cls_metrics", []) if r.get("split") == "dev_unseen12b_2025_2026"
    }
    t6_dev = {
        r["model"]: r for r in v39_t6.get("comparison", []) if r.get("split") == "test_all_2025_2026"
    }
    t6_u12 = {
        r["model"]: r for r in v39_t6.get("comparison", []) if r.get("split") == "unseen12_cpcb_2025_2026"
    }

    champ_dev = res_cls_dev.get("V3.8.1_2300_Clean", {})
    chal_dev = res_cls_dev.get("Blend50_ResCAMS_Exc25", {})
    morn_dev = t6_dev.get("V3.9_0600_Clean (0 ERA5 feats, audited)", {})
    mid_dev = t6_dev.get("V3.9_1200_Clean (0 ERA5 feats, audited)", {})

    v38_comp_rows: Dict[str, Dict[str, str]] = {}
    if os.path.exists(h_csv):
        with open(h_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("split") == "test_all_2025_2026":
                    v38_comp_rows[r.get("model", "")] = r
    v38_p85_row = v38_comp_rows.get("V3.8_Strict22h_P85", {})

    def _safe_float(val):
        try:
            return round(float(val), 2) if val not in (None, "", "None") else None
        except (TypeError, ValueError):
            return None

    def _far_from_cm(row: Dict[str, Any]):
        fp, tn = row.get("FP"), row.get("TN")
        if fp is None or tn is None or (fp + tn) <= 0:
            return None
        return round((float(fp) / float(fp + tn)) * 100.0, 2)

    dev_conf = (v312_curves.get("splits") or {}).get("dev_bench_2025_2026", {}).get("conformal_overall", {})

    # Real evenly-spaced threshold sweep CSVs for interactive Threshold vs P/R trade-off chart
    v38_sweep_rows: list = []
    v38_sw_path = os.path.join("reports", "v38_opt", "v38_pr_sweep_val2024.csv")
    if os.path.exists(v38_sw_path):
        with open(v38_sw_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                v38_sweep_rows.append({
                    "t": float(r["t"]),
                    "prec": float(r["hr_prec"]),
                    "rec": float(r["hr_rec"]),
                    "f1": float(r["hr_f1"]),
                    "bal_acc": float(r["bal_acc"]),
                    "macro_f1": float(r["macro_f1"]),
                })
    v310_sweep_rows: list = []
    v310_sw_path = os.path.join("reports", "v310_recall_opt", "v310_pareto_frontier_test2526.csv")
    if os.path.exists(v310_sw_path):
        with open(v310_sw_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                v310_sweep_rows.append({
                    "t": float(r["threshold"]),
                    "prec": float(r["hr_prec_pct"]),
                    "rec": float(r["hr_rec_pct"]),
                    "f1": float(r["hr_f1_pct"]),
                    "bal_acc": float(r["bal_acc_pct"]),
                    "macro_f1": float(r["macro_f1_pct"]),
                })

    downloadable_reports: list = []
    for fname, (rel_path, label, category) in ALLOWED_REPORTS.items():
        abs_p = os.path.abspath(os.path.join(BASE_DIR, rel_path))
        if abs_p.startswith(os.path.abspath(BASE_DIR) + os.sep) and os.path.isfile(abs_p):
            downloadable_reports.append({
                "filename": fname,
                "label": label,
                "category": category,
                "size_kb": round(os.path.getsize(abs_p) / 1024.0, 1),
            })

    headline_models = [
        {
            "role": "Active Next-Day Champion",
            "horizon": "23:00 IST (Day +1)",
            "model": "V3.8.1_2300_Clean",
            "features": 252,
            "r2": champ_dev.get("r2"), "rmse": champ_dev.get("rmse"), "mae": champ_dev.get("mae"),
            "skill_pct": _safe_float(v38_p85_row.get("skill_pct")),
            "cov80": dev_conf.get("v381_cov80"), "hw80": dev_conf.get("v381_hw80"),
            "cov90": dev_conf.get("v381_cov90"), "hw90": dev_conf.get("v381_hw90"),
            "accuracy": champ_dev.get("accuracy"), "balanced_accuracy": champ_dev.get("balanced_accuracy"),
            "macro_f1": champ_dev.get("macro_f1"), "hr_precision": champ_dev.get("hr_precision"),
            "hr_recall": champ_dev.get("hr_recall"), "hr_f1": champ_dev.get("hr_f1"),
            "sens_recall": champ_dev.get("sens_recall"), "roc_auc": champ_dev.get("roc_auc"),
            "pr_auc": champ_dev.get("pr_auc"), "gen_far_pct": _far_from_cm(champ_dev),
            "sens_far_pct": champ_dev.get("sens_far_pct"), "highlight": "champion",
        },
        {
            "role": "Shadow Challenger (Frozen)",
            "horizon": "23:00 IST (Day +1)",
            "model": "V3.12_Residual_Challenger",
            "features": "252 + 126 ΔAQI",
            "r2": chal_dev.get("r2"), "rmse": chal_dev.get("rmse"), "mae": chal_dev.get("mae"),
            "skill_pct": None,
            "cov80": dev_conf.get("v312_cov80"), "hw80": dev_conf.get("v312_hw80"),
            "cov90": dev_conf.get("v312_cov90"), "hw90": dev_conf.get("v312_hw90"),
            "accuracy": chal_dev.get("accuracy"), "balanced_accuracy": chal_dev.get("balanced_accuracy"),
            "macro_f1": chal_dev.get("macro_f1"), "hr_precision": chal_dev.get("hr_precision"),
            "hr_recall": chal_dev.get("hr_recall"), "hr_f1": chal_dev.get("hr_f1"),
            "sens_recall": chal_dev.get("sens_recall"), "roc_auc": chal_dev.get("roc_auc"),
            "pr_auc": chal_dev.get("pr_auc"), "gen_far_pct": _far_from_cm(chal_dev),
            "sens_far_pct": chal_dev.get("sens_far_pct"), "highlight": "challenger",
        },
        {
            "role": "Active Morning Service (Zero-ERA5)",
            "horizon": "06:00 IST (Same Day)",
            "model": "V3.9_0600_Clean",
            "features": 377,
            "r2": morn_dev.get("r2"), "rmse": morn_dev.get("rmse"), "mae": morn_dev.get("mae"),
            "skill_pct": _safe_float(morn_dev.get("skill_pct")),
            "cov80": None, "hw80": None, "cov90": None, "hw90": None,
            "accuracy": morn_dev.get("accuracy"), "balanced_accuracy": morn_dev.get("balanced_accuracy"),
            "macro_f1": morn_dev.get("macro_f1"), "hr_precision": morn_dev.get("hr_precision"),
            "hr_recall": morn_dev.get("hr_recall"), "hr_f1": morn_dev.get("hr_f1"),
            "sens_recall": morn_dev.get("sens_recall"), "roc_auc": None,
            "pr_auc": morn_dev.get("pr_auc"), "gen_far_pct": None,
            "sens_far_pct": None, "highlight": "service",
        },
        {
            "role": "Active Midday Service (Zero-ERA5)",
            "horizon": "12:00 IST (Same Day)",
            "model": "V3.9_1200_Clean",
            "features": 465,
            "r2": mid_dev.get("r2"), "rmse": mid_dev.get("rmse"), "mae": mid_dev.get("mae"),
            "skill_pct": _safe_float(mid_dev.get("skill_pct")),
            "cov80": None, "hw80": None, "cov90": None, "hw90": None,
            "accuracy": mid_dev.get("accuracy"), "balanced_accuracy": mid_dev.get("balanced_accuracy"),
            "macro_f1": mid_dev.get("macro_f1"), "hr_precision": mid_dev.get("hr_precision"),
            "hr_recall": mid_dev.get("hr_recall"), "hr_f1": mid_dev.get("hr_f1"),
            "sens_recall": mid_dev.get("sens_recall"), "roc_auc": None,
            "pr_auc": mid_dev.get("pr_auc"), "gen_far_pct": None,
            "sens_far_pct": None, "highlight": "service",
        },
    ]

    # Separate operational / RT tier rows (Oct 15-Nov 8, 2026 & Test All)
    rt_rows = [r for r in v39_rt.get("results", []) if r.get("window") in ("Test All 2025-2026", "Oct 15-Nov 8, 2026")]

    static_payload = {
        "champion_registry": reg_info,
        "headline_models": headline_models,
        "dev_unseen12b_pair": {
            "champion": res_cls_u12.get("V3.8.1_2300_Clean", {}),
            "challenger": res_cls_u12.get("Blend50_ResCAMS_Exc25", {}),
        },
        "v39_unseen12_midday": t6_u12.get("V3.9_1200_Clean (0 ERA5 feats, audited)", {}),
        "v39_rt_operational_rows": rt_rows,
        "v38_source_availability": v38_ops_avail,
        "v38_history_rows": v38_history_rows,
        "v38_shap_top15": v38_eval.get("shap_deployed_audit", {}),
        "v310_evaluation": {
            "promote_v310_2300_replay_champion": v310_eval.get("promote_v310_2300_replay_champion"),
            "n_feats_v310": v310_eval.get("n_feats_v310"),
            "treeshap_reg_cb_v310": v310_eval.get("treeshap_reg_cb_v310", {}),
            "conformal_test2526": v310_eval.get("conformal_test2526", {}),
            "fn_val2024_summary": v310_fn.get("val_2024_summary", {}),
            "fn_magnitude_buckets": v310_fn.get("fn_aqi_magnitude_buckets", {}),
        },
        "v311_diagnostics": {
            "delhi_vs_all_other_cities": v311_diag.get("delhi_vs_all_other_cities", {}),
            "aqi_category_boundaries_test2526": v311_diag.get("aqi_category_boundaries_test2526", []),
            "summer_monsoon_hr_summary_test2526": v311_diag.get("summer_monsoon_hr_summary_test2526", {}),
            "silam_ctm_evaluation": v311_silam,
        },
        "v312_challenger_manifest": v312_manifest,
        "v312_init_summary": {
            "cams_coverage": v312_init_summary.get("cams_coverage"),
            "pm25_onset_rows": v312_init_pm25,
        },
        "v312_opt1_summary": {
            "baseline_sens_recall_fix": v312_opt1_summary.get("baseline_sens_recall_fix", {}),
            "o3_regression_rows": v312_opt1_o3,
            "pm25_onset_specialist_rows": v312_opt1_onset,
        },
        "v312_residual_summary": {
            "champion_replaced": v312_res_summary.get("champion_replaced", False),
            "protocol_note": v312_res_summary.get("protocol_note", ""),
            "delta_metrics": v312_res_summary.get("delta_metrics", []),
            "cls_metrics": v312_res_summary.get("cls_metrics", []),
            "precision_matched": v312_res_summary.get("precision_matched", []),
            "paired_3class_bootstrap": v312_res_summary.get("paired_3class_bootstrap", {}),
            "top25_delta_importances": res_top25,
        },
        "v312_dashboard_curves": v312_curves,
        "threshold_sweeps": {
            "v381_val2024": {
                "label": "V3.8.1_2300_Clean — Val-Cal-Ext 2024 (N=5,034, HR=166)",
                "frozen_t": 0.57,
                "rows": v38_sweep_rows,
            },
            "v310_dev2526": {
                "label": "V3.10 Experimental — Dev 2025–2026 (N=15,429, HR=449)",
                "frozen_t": 0.494,
                "rows": v310_sweep_rows,
            },
        },
        "final_consolidation": _load_json_safe(os.path.join("reports", "final_consolidation", "final_consolidation_summary.json")),
        "downloadable_reports": downloadable_reports,
    }
    sanitized_static = _sanitize_json_rfc(static_payload)
    with _CACHE_LOCK:
        _V312_STATIC_CACHE["sig"] = sig
        _V312_STATIC_CACHE["data"] = sanitized_static
    return {
        **sanitized_static,
        "v312_prospective_live": _sanitize_json_rfc(get_prospective_comparison_report(db_path=v3_monitor.db_path)),
        "e1_prospective_live": _sanitize_json_rfc(build_e1_prospective_report(include_recall=False)),
        "collector_status": _sanitize_json_rfc(get_collector_status(db_path=get_active_collector_db_path(v3_monitor.db_path))),
    }


@app.route("/analytics")
def analytics_view():
    return render_template(
        "analytics.html",
        active_nav="analytics",
        locations=location_svc.get_locations_payload(),
        health_profiles=HEALTH_PROFILES,
        csp_nonce=g.csp_nonce,
    )


@app.route("/api/analytics/compare")
def api_analytics_compare():
    """
    Read-only multi-city comparison (1-4 supported cities) using consistent forecast issuance
    windows, measurement units (CPCB NAQI & µg/m³ / mg/m³ for CO), and common historical periods.
    Preserves /compare -> 404 and strictly separates live/modeled, forecast, and archive data.
    """
    import math
    import sqlite3

    raw_cities = request.args.get("cities", "Delhi,Mumbai,Bengaluru,Patna")
    seen = []
    for part in raw_cities.split(","):
        c = part.strip()
        if c and c not in seen:
            seen.append(c)
    if not seen or len(seen) > 4:
        return jsonify({"error": "Select between 1 and 4 supported cities to compare."}), 400
    invalid = [c for c in seen if c not in CITY_COORDS]
    if invalid:
        return jsonify({"error": f"Unsupported city/cities: {', '.join(invalid)}"}), 404

    mode = "replay" if request.args.get("mode") == "replay" else "live"
    window_key = request.args.get("window", "2300").strip()
    if window_key not in ("2300", "0600", "1200"):
        return jsonify({"error": "Invalid forecast window; expected 2300, 0600, or 1200."}), 400
    window_map = {
        "2300": ("23:00_IST_next_day", "23:00 IST Next-Day (V3.8.1_2300_Clean)"),
        "0600": ("06:00_IST_same_day", "06:00 IST Morning Contract (V3.9_0600_Clean — research parity audit; ref is 23:00/live)"),
        "1200": ("12:00_IST_intraday", "12:00 IST Intraday Contract (V3.9_1200_Clean — research parity audit; ref is 23:00/live)"),
    }
    service_window, window_label = window_map[window_key]

    try:
        req_days = int(request.args.get("days", "30"))
    except ValueError:
        return jsonify({"error": "days must be an integer (7, 30, 90, or 365)."}), 400
    if req_days not in (7, 30, 90, 365):
        return jsonify({"error": "Unsupported range; expected 7, 30, 90, or 365 days."}), 400

    health_profile = request.args.get("health_profile", "healthy_adult").strip()
    if health_profile not in HEALTH_PROFILES:
        health_profile = "healthy_adult"

    # Short-TTL cache for historical replay ONLY (live mode always freshly queried)
    cache_key = None
    if mode == "replay":
        cache_key = (tuple(seen), window_key, req_days, health_profile)
        with _CACHE_LOCK:
            cached = _ANALYTICS_REPLAY_CACHE.get(cache_key)
        if cached and (time.monotonic() - cached[0]) < _ANALYTICS_CACHE_TTL_SEC:
            return jsonify(cached[1])

    b_clean = (
        predictor.v39_0600_bundle if window_key == "0600"
        else predictor.v39_1200_bundle if window_key == "1200"
        else None
    )
    window_audit = (
        {
            "version": b_clean.get("version"),
            "features_count": len(b_clean.get("feats", [])),
            "zero_delayed_era5": bool(b_clean.get("zero_delayed_era5")),
        }
        if b_clean is not None
        else {"version": "V3.8.1_2300_Clean", "zero_delayed_era5": True}
    )

    # Determine common historical archive overlap across selected cities (actual CPCB records only)
    city_valid_dates: Dict[str, List[str]] = {}
    for city in seen:
        arch = calendar_svc.archive_by_city.get(city, {})
        valid_ds = sorted([d for d, rec in arch.items() if rec.get("aqi") is not None])
        city_valid_dates[city] = valid_ds

    common_start_bound = None
    common_end_bound = None
    non_empty = [ds for ds in city_valid_dates.values() if ds]
    if non_empty:
        common_start_bound = max(ds[0] for ds in non_empty)
        common_end_bound = min(ds[-1] for ds in non_empty)

    max_common_span = 0
    if common_start_bound and common_end_bound and common_end_bound >= common_start_bound:
        d0 = datetime.strptime(common_start_bound, "%Y-%m-%d").date()
        d1 = datetime.strptime(common_end_bound, "%Y-%m-%d").date()
        max_common_span = (d1 - d0).days + 1

    supported_ranges = [r for r in (7, 30, 90, 365) if max_common_span >= r]
    if supported_ranges:
        eff_days = req_days if req_days in supported_ranges else supported_ranges[-1]
        end_dt = datetime.strptime(common_end_bound, "%Y-%m-%d").date()
        from datetime import timedelta as _td
        start_dt = end_dt - _td(days=eff_days - 1)
        period_start = start_dt.isoformat()
        period_end = end_dt.isoformat()
    else:
        eff_days = 0
        period_start = None
        period_end = None

    # Fetch matched observed-vs-predicted rows from SQLite for the common period (read-only)
    matched_by_city: Dict[str, List[Dict[str, Any]]] = {c: [] for c in seen}
    db_path = v3_monitor.db_path
    if period_start and period_end and os.path.exists(db_path):
        try:
            con = sqlite3.connect(db_path)
            con.row_factory = sqlite3.Row
            ph = ",".join(["?"] * len(seen))
            rows = con.execute(
                f"""
                SELECT city, forecast_date, predicted_aqi, actual_aqi, absolute_error,
                       is_backtest, model_version
                FROM v3_predictions
                WHERE city IN ({ph})
                  AND forecast_date BETWEEN ? AND ?
                  AND actual_aqi IS NOT NULL
                  AND predicted_aqi IS NOT NULL
                  AND model_version NOT LIKE '%Challenger%'
                ORDER BY forecast_date ASC
                """,
                (*seen, period_start, period_end),
            ).fetchall()
            con.close()
            for r in rows:
                c = str(r["city"])
                err = round(float(r["predicted_aqi"]) - float(r["actual_aqi"]), 1)
                matched_by_city[c].append({
                    "date": str(r["forecast_date"]),
                    "actual_aqi": round(float(r["actual_aqi"]), 1),
                    "predicted_aqi": round(float(r["predicted_aqi"]), 1),
                    "error": err,
                    "abs_error": round(abs(err), 1),
                    "is_backtest": bool(r["is_backtest"]),
                })
        except Exception:
            pass

    cat_order = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
    cities_out: List[Dict[str, Any]] = []
    common_dates_set = set()

    # Prefetch telemetry contexts in parallel for live mode so 4-city comparisons stay responsive
    ctx_map: Dict[str, Dict[str, Any]] = {}
    if mode == "live" and len(seen) > 1:
        from concurrent.futures import ThreadPoolExecutor

        def _fetch_one(c_name: str):
            return c_name, _load_telemetry_context(c_name, mode="live", preset="latest")

        with ThreadPoolExecutor(max_workers=min(4, len(seen))) as pool:
            for c_name, c_ctx in pool.map(_fetch_one, seen):
                ctx_map[c_name] = c_ctx
    else:
        for city in seen:
            ctx_map[city] = _load_telemetry_context(city, mode=mode, preset="latest")

    for city in seen:
        loc = location_svc.registry.get(city, {})
        ctx = ctx_map[city]
        env_fc = _get_cached_env_forecast(city, mode, "latest", ctx, "23:00_IST_next_day")
        pred_res = _apply_user_advisory(
            env_fc,
            city,
            ctx,
            {
                "health_profile": health_profile,
                "activity": "general_outdoor",
                "duration_minutes": 30,
                "intensity": None,
            },
        )
        inst = ctx.get("current_instant") or {}
        iv = pred_res.get("prediction_interval") or {}
        pf = pred_res.get("pollutant_forecasts") or {}
        adv = pred_res.get("advisory") or {}
        dq = pred_res.get("data_quality") or {}

        obs_aqi = round(float(inst["aqi"]), 1) if inst.get("aqi") is not None else None
        pred_aqi = round(float(pred_res["predicted_aqi"]), 1) if pred_res.get("available") and pred_res.get("predicted_aqi") is not None else None
        delta_aqi = round(pred_aqi - obs_aqi, 1) if (obs_aqi is not None and pred_aqi is not None) else None

        # Historical slice over exact common window (actual CPCB observations only)
        arch = calendar_svc.archive_by_city.get(city, {})
        hist_series = []
        cat_counts = {k: 0 for k in cat_order}
        poll_sums: Dict[str, List[float]] = {p: [] for p in ("PM2.5", "PM10", "NO2", "O3", "SO2", "CO")}
        if period_start and period_end:
            for d_str in sorted(arch.keys()):
                if period_start <= d_str <= period_end:
                    rec = arch[d_str]
                    a_val = rec.get("aqi")
                    if a_val is not None:
                        hist_series.append({"date": d_str, "aqi": a_val})
                        common_dates_set.add(d_str)
                        cat = get_cpcb_category(a_val).get("category")
                        if cat in cat_counts:
                            cat_counts[cat] += 1
                    for p in poll_sums:
                        if rec.get(p) is not None:
                            poll_sums[p].append(float(rec[p]))

        hist_vals = [x["aqi"] for x in hist_series]
        hist_avg = round(sum(hist_vals) / len(hist_vals), 1) if hist_vals else None
        hist_poll_avg = {
            p: round(sum(vs) / len(vs), 2 if p == "CO" else 1) if vs else None
            for p, vs in poll_sums.items()
        }

        m_rows = matched_by_city.get(city, [])
        m_mae = m_rmse = m_bias = None
        if m_rows:
            errs = [x["error"] for x in m_rows]
            m_mae = round(sum(abs(e) for e in errs) / len(errs), 2)
            m_rmse = round(math.sqrt(sum(e * e for e in errs) / len(errs)), 2)
            m_bias = round(sum(errs) / len(errs), 2)

        obs_dom = inst.get("dominant_pollutant")
        if not obs_dom and inst.get("pollutants"):
            try:
                from src.preprocessing import compute_cpcb_indian_aqi
                obs_dom = compute_cpcb_indian_aqi(inst["pollutants"], enforce_minimum_rule=False).get("dominant_pollutant")
            except Exception:
                obs_dom = None

        cities_out.append({
            "city": city,
            "state": loc.get("state") or CITY_COORDS[city]["state"],
            "station_count": loc.get("station_count", 0),
            "available": bool(pred_res.get("available")),
            "mode": mode,
            "observation_type": pred_res.get("observation_type") or "unavailable",
            "data_source": pred_res.get("data_source"),
            "freshness_ts": ctx.get("observation_cutoff_ist") or ctx.get("latest_timestamp"),
            "reliability_status": dq.get("reliability_status"),
            "observed_aqi": obs_aqi,
            "observed_category": inst.get("category"),
            "observed_dominant_pollutant": obs_dom,
            "current_pollutants": inst.get("pollutants") or {},
            "predicted_aqi": pred_aqi,
            "predicted_category": (pred_res.get("cpcb_category") or {}).get("category") if pred_aqi is not None else None,
            "predicted_dominant_pollutant": pf.get("predicted_dominant_pollutant"),
            "delta_aqi": delta_aqi,
            "target_date": pred_res.get("target_date"),
            "issued_at_ist": ctx.get("forecast_issued_at_ist") or pred_res.get("forecast_issued_at"),
            "ci_low": round(float(iv["low"]), 1) if iv.get("low") is not None else None,
            "ci_high": round(float(iv["high"]), 1) if iv.get("high") is not None else None,
            "ci_coverage_pct": iv.get("coverage_pct", 80),
            "high_risk_prob_pct": (pred_res.get("probabilities") or {}).get("high"),
            "model_version": pred_res.get("model_version"),
            "advisory": {
                "recommendation": adv.get("recommendation"),
                "color_key": adv.get("color_key", "grey"),
                "reason": adv.get("reason"),
            },
            "provenance_record": build_provenance_record(
                data_source=str(pred_res.get("data_source") or "unavailable"),
                location=city,
                coordinates={"lat": CITY_COORDS[city]["lat"], "lon": CITY_COORDS[city]["lon"]},
                unit="CPCB NAQI (0–500); PM/NO2/SO2/O3 ug/m3; CO mg/m3",
                observation_timestamp=ctx.get("observation_cutoff_ist") or ctx.get("latest_timestamp"),
                forecast_issuance_timestamp=ctx.get("forecast_issued_at_ist") or pred_res.get("forecast_issued_at"),
                target_date=pred_res.get("target_date"),
                freshness_status=(dq.get("freshness_status") or "unknown"),
                record_status="replay" if mode == "replay" else ("forecast" if pred_aqi is not None else "unavailable"),
                quality_status=str(dq.get("reliability_status") or "unknown"),
                notes="City comparison uses matching horizon/units; historical replay never blended with live forecasts.",
            ),
            "hist_days": len(hist_vals),
            "hist_avg_aqi": hist_avg,
            "hist_series": hist_series,
            "hist_category_counts": cat_counts,
            "hist_pollutant_avg": hist_poll_avg,
            "archive_range": [city_valid_dates[city][0], city_valid_dates[city][-1]] if city_valid_dates[city] else None,
            "matched_eval": {
                "count": len(m_rows),
                "mae": m_mae,
                "rmse": m_rmse,
                "bias": m_bias,
                "contains_backtest": any(x["is_backtest"] for x in m_rows),
            },
        })

    # Automatically calculated comparative insights (genuine data only; zero safety guarantees)
    obs_avail = [c for c in cities_out if c["observed_aqi"] is not None]
    pred_avail = [c for c in cities_out if c["predicted_aqi"] is not None]
    obs_types = sorted({c["observation_type"] for c in obs_avail})
    target_dates = sorted({c["target_date"] for c in pred_avail if c["target_date"]})

    lowest_obs = min(obs_avail, key=lambda x: x["observed_aqi"]) if obs_avail else None
    highest_obs = max(obs_avail, key=lambda x: x["observed_aqi"]) if obs_avail else None
    lowest_pred = min(pred_avail, key=lambda x: x["predicted_aqi"]) if pred_avail else None
    highest_pred = max(pred_avail, key=lambda x: x["predicted_aqi"]) if pred_avail else None

    dom_counts: Dict[str, int] = {}
    for c in obs_avail:
        dp = c.get("observed_dominant_pollutant")
        if dp:
            dom_counts[dp] = dom_counts.get(dp, 0) + 1
    dom_leader = max(dom_counts.items(), key=lambda kv: kv[1]) if dom_counts else None

    deltas = [c for c in cities_out if c["delta_aqi"] is not None]
    biggest_improve = min(deltas, key=lambda x: x["delta_aqi"]) if deltas else None
    biggest_worsen = max(deltas, key=lambda x: x["delta_aqi"]) if deltas else None

    hist_avgs = [c for c in cities_out if c["hist_avg_aqi"] is not None]
    lowest_hist = min(hist_avgs, key=lambda x: x["hist_avg_aqi"]) if hist_avgs else None

    resp_payload = _sanitize_json_rfc({
        "mode": mode,
        "service_window": service_window,
        "window_label": window_label,
        "window_audit": window_audit,
        "health_profile": health_profile,
        "requested_days": req_days,
        "effective_days": eff_days,
        "supported_ranges": supported_ranges,
        "period_start": period_start,
        "period_end": period_end,
        "common_dates": sorted(common_dates_set),
        "comparable_sources_uniform": len(obs_types) <= 1,
        "source_types_present": obs_types,
        "target_dates_present": target_dates,
        "lowest_observed_city": lowest_obs["city"] if lowest_obs else None,
        "lowest_predicted_city": lowest_pred["city"] if lowest_pred else None,
        "insights": {
            "lowest_observed": {"city": lowest_obs["city"], "aqi": lowest_obs["observed_aqi"], "category": lowest_obs["observed_category"]} if lowest_obs else None,
            "highest_observed": {"city": highest_obs["city"], "aqi": highest_obs["observed_aqi"], "category": highest_obs["observed_category"]} if highest_obs else None,
            "lowest_predicted": {"city": lowest_pred["city"], "aqi": lowest_pred["predicted_aqi"], "category": lowest_pred["predicted_category"]} if lowest_pred else None,
            "highest_predicted": {"city": highest_pred["city"], "aqi": highest_pred["predicted_aqi"], "category": highest_pred["predicted_category"]} if highest_pred else None,
            "biggest_improvement": {"city": biggest_improve["city"], "delta": biggest_improve["delta_aqi"]} if (biggest_improve and biggest_improve["delta_aqi"] < 0) else None,
            "biggest_deterioration": {"city": biggest_worsen["city"], "delta": biggest_worsen["delta_aqi"]} if (biggest_worsen and biggest_worsen["delta_aqi"] > 0) else None,
            "dominant_contributor": {"pollutant": dom_leader[0], "city_count": dom_leader[1], "total": len(obs_avail)} if dom_leader else None,
            "lowest_historical_avg": {"city": lowest_hist["city"], "avg_aqi": lowest_hist["hist_avg_aqi"]} if lowest_hist else None,
            "note": "Lowest AQI indicates comparatively lower exposure among available readings, not guaranteed safety. Mixed source types or backtest flags are labeled explicitly.",
        },
        "cities": cities_out,
    })
    if cache_key is not None:
        with _CACHE_LOCK:
            if len(_ANALYTICS_REPLAY_CACHE) >= _ANALYTICS_CACHE_MAX:
                _ANALYTICS_REPLAY_CACHE.clear()
            _ANALYTICS_REPLAY_CACHE[cache_key] = (time.monotonic(), resp_payload)
    return jsonify(resp_payload)


@app.route("/evaluation")
def evaluation_view():
    v312_eval = _build_v312_evaluation_bundle()
    return render_template(
        "evaluation.html",
        active_nav="evaluation",
        metrics=predictor.metrics_summary,
        eval_v312=v312_eval,
        csp_nonce=g.csp_nonce,
    )


@app.route("/about")
def about_view():
    return render_template(
        "about.html",
        active_nav="about",
        csp_nonce=g.csp_nonce,
    )


@app.route("/figures/<path:filename>")
def serve_figure(filename: str):
    if filename not in ALLOWED_FIGURES:
        return jsonify({"error": "Figure not found"}), 404
    return send_from_directory(FIGURES_DIR, filename)


@app.route("/reports/download/<filename>")
def download_report(filename: str):
    """Strictly allowlisted download endpoint for technical evaluation reports (zero credentials/DBs)."""
    entry = ALLOWED_REPORTS.get(filename)
    if not entry:
        return jsonify({"error": "Report not found"}), 404
    rel_path = entry[0]
    base_abs = os.path.abspath(BASE_DIR)
    full_abs = os.path.abspath(os.path.join(base_abs, rel_path))
    if not full_abs.startswith(base_abs + os.sep) or not os.path.isfile(full_abs):
        return jsonify({"error": "Report unavailable"}), 404
    directory, leaf = os.path.split(full_abs)
    inline = str(request.args.get("inline", "")).strip() == "1"
    if inline and leaf.endswith(".md"):
        return send_from_directory(directory, leaf, as_attachment=False, mimetype="text/plain; charset=utf-8")
    mime = "text/markdown; charset=utf-8" if leaf.endswith(".md") else (
        "text/csv; charset=utf-8" if leaf.endswith(".csv") else "application/json; charset=utf-8"
    )
    return send_from_directory(directory, leaf, as_attachment=True, download_name=leaf, mimetype=mime)


# ---------------------------------------------------------------------------
# Backend REST APIs (Section 24)
# ---------------------------------------------------------------------------

@app.route("/health")
def health_check():
    """Lightweight liveness/readiness endpoint for container orchestrators (zero secrets or paths)."""
    db_ok = False
    try:
        import sqlite3
        con = sqlite3.connect(v3_monitor.db_path, timeout=3)
        con.execute("SELECT 1").fetchone()
        con.close()
        db_ok = True
    except Exception:
        db_ok = False
    status_code = 200 if db_ok else 503
    return jsonify({
        "status": "ok" if db_ok else "degraded",
        "service": "airseva",
        "version": "V3.12",
        "active_champion": "V3.8.1_2300_Clean",
        "shadow_challenger": "V3.12_Residual_Challenger",
        "database_ok": db_ok,
        "models_loaded": bool(getattr(predictor, "metrics_summary", None)),
    }), status_code


@app.route("/api/states")
def api_states():
    return jsonify({"states": location_svc.get_states()})


@app.route("/api/cities")
def api_cities():
    state = request.args.get("state")
    return jsonify({"state": state, "cities": location_svc.get_cities(state)})


@app.route("/api/locations")
def api_locations():
    return jsonify({
        **location_svc.get_locations_payload(),
        "health_profiles": HEALTH_PROFILES,
        "activities": OUTDOOR_ACTIVITIES,
    })


_MAP_REPLAY_CACHE: Dict[str, Any] = {"loaded": False, "rows": {}}


def _get_replay_map_rows() -> Dict[str, Dict[str, Any]]:
    with _CACHE_LOCK:
        if _MAP_REPLAY_CACHE["loaded"]:
            return _MAP_REPLAY_CACHE["rows"]
    rows: Dict[str, Dict[str, Any]] = {}
    pq_path = os.path.join(DATA_PROCESSED_DIR, "xkdr_cpcb_daily_v3.parquet")
    if os.path.exists(pq_path):
        try:
            import pandas as pd
            cols = [
                "City", "Date", "AQI", "dominant_pollutant",
                "PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3",
                "sub_idx_PM2.5", "sub_idx_PM10", "sub_idx_NO2", "sub_idx_SO2",
                "sub_idx_CO", "sub_idx_O3", "sub_idx_NH3",
            ]
            df = pd.read_parquet(pq_path)
            keep = [c for c in cols if c in df.columns]
            sub = df[keep].dropna(subset=["AQI"]).sort_values("Date").groupby("City").tail(1)
            for _, r in sub.iterrows():
                city = str(r["City"])
                concs = {}
                subs = {}
                for p in ("PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3"):
                    if p in r and pd.notna(r[p]):
                        concs[p] = round(float(r[p]), 2)
                    sk = f"sub_idx_{p}"
                    if sk in r and pd.notna(r[sk]):
                        subs[p] = round(float(r[sk]), 1)
                aqi_val = round(float(r["AQI"]), 1)
                rows[city] = {
                    "available": True,
                    "aqi": aqi_val,
                    "category": get_cpcb_category(aqi_val).get("category"),
                    "dominant_pollutant": str(r["dominant_pollutant"]) if "dominant_pollutant" in r and pd.notna(r["dominant_pollutant"]) else None,
                    "obs_date_ist": str(r["Date"])[:10],
                    "last_update_ist": str(r["Date"])[:10],
                    "station_count": None,
                    "concentrations": concs,
                    "sub_indices": subs,
                    "observation_type": "historical_cpcb_ground_replay",
                    "source": "xkdr_cpcb_daily_v3",
                }
        except Exception:
            rows = {}
    with _CACHE_LOCK:
        _MAP_REPLAY_CACHE["rows"] = rows
        _MAP_REPLAY_CACHE["loaded"] = True
    return rows


@app.route("/api/map/snapshot")
def api_map_snapshot():
    """Lightweight read-only snapshot of all 27 hubs from local SQLite/Parquet (zero external API calls)."""
    import sqlite3

    mode = "replay" if request.args.get("mode") == "replay" else "live"
    hubs: Dict[str, Dict[str, Any]] = {}
    latest_ts = None

    if mode == "replay":
        replay_rows = _get_replay_map_rows()
        for city, meta in sorted(CITY_COORDS.items()):
            loc = location_svc.registry.get(city, {})
            rec = replay_rows.get(city)
            if rec:
                if latest_ts is None or (rec["last_update_ist"] and rec["last_update_ist"] > latest_ts):
                    latest_ts = rec["last_update_ist"]
                hubs[city] = {
                    "city": city,
                    "state": loc.get("state") or meta["state"],
                    "lat": meta["lat"],
                    "lon": meta["lon"],
                    "station_count_ref": loc.get("station_count", 0),
                    "coverage_status": loc.get("coverage_status"),
                    **rec,
                    "forecast": None,
                }
            else:
                hubs[city] = {
                    "city": city,
                    "state": loc.get("state") or meta["state"],
                    "lat": meta["lat"],
                    "lon": meta["lon"],
                    "station_count_ref": loc.get("station_count", 0),
                    "coverage_status": loc.get("coverage_status"),
                    "available": False,
                    "aqi": None,
                    "category": None,
                    "dominant_pollutant": None,
                    "obs_date_ist": None,
                    "last_update_ist": None,
                    "station_count": 0,
                    "concentrations": {},
                    "sub_indices": {},
                    "observation_type": "unavailable",
                    "source": "none",
                    "forecast": None,
                }
    else:
        live_rows: Dict[str, Dict[str, Any]] = {}
        pred_rows: Dict[str, Dict[str, Any]] = {}
        db_path = v3_monitor.db_path
        col_db_path = str(get_active_collector_db_path(db_path))
        if os.path.exists(col_db_path):
            try:
                con = sqlite3.connect(f"file:{col_db_path}?mode=ro", uri=True)
                con.row_factory = sqlite3.Row
                q = con.execute(
                    """
                    SELECT city, obs_date_ist, obs_hour_ist, last_update_ist,
                           station_count, cpcb_aqi, dominant_pollutant,
                           sub_indices_json, concentrations_json, source
                    FROM v39_cpcb_hourly_store
                    ORDER BY city ASC, obs_date_ist DESC, obs_hour_ist DESC
                    """
                ).fetchall()
                for row in q:
                    c = str(row["city"])
                    if c in live_rows:
                        continue
                    try:
                        concs = json.loads(row["concentrations_json"] or "{}")
                    except Exception:
                        concs = {}
                    try:
                        subs = json.loads(row["sub_indices_json"] or "{}")
                    except Exception:
                        subs = {}
                    aqi_val = float(row["cpcb_aqi"]) if row["cpcb_aqi"] is not None else None
                    ts = row["last_update_ist"] or f"{row['obs_date_ist']}T{int(row['obs_hour_ist'] or 0):02d}:00:00+05:30"
                    if latest_ts is None or (ts and ts > latest_ts):
                        latest_ts = ts
                    live_rows[c] = {
                        "available": aqi_val is not None,
                        "aqi": round(aqi_val, 1) if aqi_val is not None else None,
                        "category": get_cpcb_category(aqi_val).get("category") if aqi_val is not None else None,
                        "dominant_pollutant": row["dominant_pollutant"],
                        "obs_date_ist": row["obs_date_ist"],
                        "obs_hour_ist": row["obs_hour_ist"],
                        "last_update_ist": ts,
                        "station_count": row["station_count"],
                        "concentrations": concs,
                        "sub_indices": subs,
                        "observation_type": "observed_ground_cpcb_realtime" if aqi_val is not None else "unavailable",
                        "source": row["source"] or "data_gov_in_cpcb_realtime",
                    }
                con.close()
            except Exception:
                pass
        if os.path.exists(db_path):
            try:
                pcon = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
                pcon.row_factory = sqlite3.Row
                pq = pcon.execute(
                    """
                    SELECT city, forecast_date, predicted_aqi, lower_bound, upper_bound,
                           model_version, source_tier
                    FROM v3_predictions
                    WHERE is_backtest = 0 AND model_version LIKE '%Champion%'
                    ORDER BY city ASC, forecast_date DESC, prediction_id DESC
                    """
                ).fetchall()
                for row in pq:
                    c = str(row["city"])
                    if c in pred_rows:
                        continue
                    pred_rows[c] = {
                        "target_date": row["forecast_date"],
                        "predicted_aqi": round(float(row["predicted_aqi"]), 1) if row["predicted_aqi"] is not None else None,
                        "low": round(float(row["lower_bound"]), 1) if row["lower_bound"] is not None else None,
                        "high": round(float(row["upper_bound"]), 1) if row["upper_bound"] is not None else None,
                        "model_version": row["model_version"],
                        "source_tier": row["source_tier"],
                    }
                pcon.close()
            except Exception:
                pass

        for city, meta in sorted(CITY_COORDS.items()):
            loc = location_svc.registry.get(city, {})
            rec = live_rows.get(city)
            hubs[city] = {
                "city": city,
                "state": loc.get("state") or meta["state"],
                "lat": meta["lat"],
                "lon": meta["lon"],
                "station_count_ref": loc.get("station_count", 0),
                "coverage_status": loc.get("coverage_status"),
                **(rec if rec else {
                    "available": False,
                    "aqi": None,
                    "category": None,
                    "dominant_pollutant": None,
                    "obs_date_ist": None,
                    "last_update_ist": None,
                    "station_count": 0,
                    "concentrations": {},
                    "sub_indices": {},
                    "observation_type": "unavailable",
                    "source": "none",
                }),
                "forecast": pred_rows.get(city),
                "provenance_record": build_provenance_record(
                    data_source=str((rec or {}).get("source") or "unavailable"),
                    location=city,
                    coordinates={"lat": meta["lat"], "lon": meta["lon"]},
                    unit="CPCB NAQI (0–500)",
                    observation_timestamp=(rec or {}).get("last_update_ist"),
                    target_date=(rec or {}).get("obs_date_ist"),
                    freshness_status="fresh" if (rec or {}).get("available") else "unavailable",
                    record_status="replay" if mode == "replay" else ("observed" if (rec or {}).get("available") else "unavailable"),
                    quality_status="valid" if (rec or {}).get("available") else "unavailable",
                    notes=explain_source_discrepancy(None, "Open-Meteo CAMS proxy", (rec or {}).get("aqi"), (rec or {}).get("source"), (rec or {}).get("last_update_ist")),
                ),
            }

    available_count = sum(1 for h in hubs.values() if h.get("available"))
    return jsonify(_sanitize_json_rfc({
        "mode": mode,
        "total_hubs": len(hubs),
        "available_hubs": available_count,
        "latest_timestamp_ist": latest_ts,
        "source_provenance": build_provenance_record(
            data_source="data.gov.in CPCB Hourly Store (v39_cpcb_hourly_store)" if mode == "live" else "XKDR CPCB Daily Archive (2015–2026)",
            location="India (27 supported hubs)",
            coordinates=None,
            unit="CPCB NAQI (0–500)",
            observation_timestamp=latest_ts,
            freshness_status="fresh" if available_count > 0 else "unavailable",
            record_status="replay" if mode == "replay" else "observed",
            quality_status="valid" if available_count > 0 else "unavailable",
            notes="Station-aggregated map pins may legitimately differ from dashboard gridded CAMS estimates.",
        ),
        "source_note": (
            "Latest authenticated CPCB ground snapshot cached in SQLite (v39_cpcb_hourly_store) + V3.8.1 next-day log. Missing hubs shown as unavailable — zero fabrication."
            if mode == "live"
            else "Latest valid historical CPCB daily ground record per city from XKDR archive (research replay)."
        ),
        "hubs": hubs,
    }))


@app.route("/api/aqi/current")
def api_aqi_current():
    city = request.args.get("city", "Delhi")
    mode = "replay" if request.args.get("mode") == "replay" else "live"
    preset = "peak" if request.args.get("preset") == "peak" else "latest"
    ctx = _load_telemetry_context(city, mode=mode, preset=preset)
    if not ctx["valid_city"]:
        return jsonify({"error": f"Unsupported or unknown city: {city}"}), 404
    return jsonify({
        "available": ctx["available"],
        "city": city,
        "location": ctx["loc_info"],
        "mode": ctx["mode"],
        "data_source": ctx["data_source"],
        "observation_type": ctx["observation_type"],
        "source_label": ctx["source_label"],
        "latest_timestamp": ctx["latest_timestamp"],
        "forecast_issued_at_ist": ctx.get("forecast_issued_at_ist"),
        "observation_cutoff_ist": ctx.get("observation_cutoff_ist"),
        "completed_hours_today": ctx.get("completed_hours_today"),
        "current_instant": ctx["current_instant"],
        "today_weather": (ctx.get("live_bundle") or {}).get("today_weather"),
        "weather_intelligence": (ctx.get("live_bundle") or {}).get("weather_intelligence") if ctx["mode"] == "live" else None,
        "aqi_provenance": (ctx.get("live_bundle") or {}).get("aqi_provenance") if ctx["mode"] == "live" else build_provenance_record(
            data_source="XKDR CPCB Daily Archive",
            location=city,
            coordinates={"lat": CITY_COORDS[city]["lat"], "lon": CITY_COORDS[city]["lon"]},
            unit="CPCB NAQI (0–500)",
            observation_timestamp=ctx.get("latest_timestamp"),
            freshness_status="historical",
            record_status="replay",
            quality_status="valid" if ctx["available"] else "unavailable",
        ),
        "weather_provenance": (((ctx.get("live_bundle") or {}).get("weather_intelligence") or {}).get("current_weather") or {}).get("provenance") if ctx["mode"] == "live" else None,
        "data_validation": (ctx.get("live_bundle") or {}).get("data_validation") if ctx["mode"] == "live" else None,
        "data_quality": ctx["data_quality"],
    })


@app.route("/api/weather/intelligence")
def api_weather_intelligence():
    """
    Fast, independent verified current weather, strictly separated tomorrow forecast weather,
    Weather x Pollution Relationship Explorer, and unified data provenance.
    Decoupled from CAMS AQ, NASA FIRMS, and ML inference when cold; reuses warm live cache.
    In historical replay mode, never substitutes live weather as historical data.
    """
    city = str(request.args.get("city", "Delhi")).strip()
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city: {city}"}), 404
    mode = "replay" if request.args.get("mode") == "replay" else "live"
    coords = {"lat": CITY_COORDS[city]["lat"], "lon": CITY_COORDS[city]["lon"]}

    if mode == "replay":
        return jsonify(_sanitize_json_rfc({
            "available": False,
            "city": city,
            "coordinates": coords,
            "mode": "replay",
            "requested_mode": "replay",
            "effective_mode": "replay",
            "reason": "Historical replay mode — live current weather and tomorrow forecasts are never mixed with past archive snapshots.",
            "current_weather": None,
            "tomorrow_weather": None,
            "relationships": build_weather_pollution_relationships(None, None, None),
            "aqi_provenance": None,
            "data_validation": None,
        }))

    w_bundle = fetch_light_weather_intelligence(city)
    wi = w_bundle.get("weather_intelligence") or {}
    cw = wi.get("current_weather")
    tw = wi.get("tomorrow_weather")
    loc = location_svc.get_location(city) or {}
    return jsonify(_sanitize_json_rfc({
        "available": bool(w_bundle.get("available")),
        "city": city,
        "state": loc.get("state"),
        "coordinates": coords,
        "mode": "live",
        "requested_mode": "live",
        "effective_mode": "live" if w_bundle.get("available") else "unavailable",
        "current_weather": cw,
        "tomorrow_weather": tw,
        "supported_variables": wi.get("supported_variables", []),
        "relationships": build_weather_pollution_relationships(cw, tw, w_bundle.get("current_aqi")),
        "aqi_provenance": w_bundle.get("aqi_provenance"),
        "data_validation": w_bundle.get("data_validation"),
        "forecast_issued_at_ist": w_bundle.get("forecast_issued_at_ist"),
        "observation_cutoff_ist": w_bundle.get("observation_cutoff_ist"),
        "cached": bool(w_bundle.get("cached")),
        "cache_source": w_bundle.get("cache_source"),
        "latency_ms": w_bundle.get("latency_ms"),
        "error": w_bundle.get("error"),
    }))


@app.route("/api/aqi/history")
def api_aqi_history():
    city = request.args.get("city", "Delhi")
    loc_info = location_svc.get_location(city)
    if loc_info is None:
        return jsonify({"error": f"Unsupported city: {city}"}), 404

    source_kind = request.args.get("source", "live")
    if source_kind == "archive":
        arch = calendar_svc.archive_by_city.get(city, {})
        dates = sorted([d for d, r in arch.items() if r.get("aqi") is not None])[-14:]
        rows = [{"date": d, **arch[d]} for d in dates]
        return jsonify({"city": city, "source": "cpcb_historical_archive", "history": rows})

    live = fetch_recent_city_observations(city, past_days=14)
    if not live.get("available"):
        return jsonify({"city": city, "source": "unavailable", "available": False, "history": [], "error": live.get("error")}), 503
    return jsonify({"city": city, "source": live["source"], "available": True, "history": live["daily_aq_series"]})


def _record_forecast_and_revision(result: Dict[str, Any], city: str, service_window: str = "23:00_IST_next_day") -> None:
    """Persist issued operational forecast + append immutable revision entry."""
    routed = result.get("operational_routing") or {}
    eff_aqi = float(routed.get("adjusted_aqi", result["predicted_aqi"]))
    eff_tier = str(routed.get("active_source_tier") or result["data_source"])
    iv = result.get("prediction_interval") or {}
    iv_hw = float(iv.get("half_width") or 35.0)
    lo = round(max(0.0, eff_aqi - iv_hw), 1)
    hi = round(min(500.0, eff_aqi + iv_hw), 1)
    db.log_forecast({
        "city": city,
        "model_version": result["model_version"],
        "reference_date": result["reference_date"],
        "target_date": result["target_date"],
        "horizon_days": 1,
        "predicted_aqi": round(eff_aqi, 1),
        "interval_low": lo,
        "interval_high": hi,
        "predicted_risk_tier": result["predicted_risk_tier"],
        "high_risk_probability": result["probabilities"]["high"] / 100.0,
        "dominant_pollutant": result["pollutant_forecasts"].get("predicted_dominant_pollutant"),
        "pollutant_forecasts": result["pollutant_forecasts"].get("concentrations", {}),
        "recommendation_level": result["advisory"]["recommendation"],
        "data_source": eff_tier,
        "reliability_status": result["data_quality"]["reliability_status"],
    })
    v3_monitor.log_prediction(
        city=city,
        forecast_date=result["target_date"],
        horizon=1,
        model_version=result["model_version"],
        source_tier=eff_tier,
        reliability_status=result["data_quality"]["reliability_status"],
        predicted_aqi=eff_aqi,
        lower_bound=lo,
        upper_bound=hi,
        prediction_timestamp=result["forecast_issued_at"],
        service_window=service_window,
    )
    db.log_forecast_revision({
        "city": city,
        "target_date": result["target_date"],
        "reference_date": result.get("reference_date"),
        "service_window": service_window,
        "model_version": result["model_version"],
        "issued_at_utc": result.get("forecast_issued_at"),
        "issued_at_ist": result.get("forecast_issued_at_ist"),
        "predicted_aqi": round(eff_aqi, 1),
        "interval_low": lo,
        "interval_high": hi,
        "interval_coverage_pct": int(iv.get("coverage_pct") or 80),
        "data_source": eff_tier,
        "feature_availability": result.get("feature_availability") or {},
        "reliability_status": (result.get("data_quality") or {}).get("reliability_status"),
        "provenance": result.get("provenance"),
    })


def _summarize_short_why(full: Dict[str, Any], wx_avail: bool, mode: str, is_current: bool) -> str:
    """Build a crisp, human-readable 1-sentence 'Why?' explanation with zero internal tokens."""
    import re as _re

    dd = full.get("decision_drivers") or {}
    rec = full.get("recommendation") or {}
    parts: List[str] = []
    poll_r = dd.get("pollution_reasons") or []
    if poll_r:
        clean_p = str(poll_r[0])
        clean_p = clean_p.replace("current_observed_or_estimated_aqi", "current reading").replace("tomorrow_predicted_aqi", "tomorrow's forecast")
        clean_p = _re.sub(r"\s*→\s*pollution tier\s*'[^']*'", "", clean_p)
        clean_p = clean_p.replace("AQI (current reading):", "Current AQI is").replace("AQI (tomorrow's forecast):", "Tomorrow's forecast AQI is")
        clean_p = clean_p.replace(", Indian CPCB NAQI", "").strip(" .")
        parts.append(clean_p)
    if rec.get("borderline_interval"):
        parts.append("Forecast range crosses an AQI category boundary")
    wx_r = dd.get("weather_reasons") or []
    if wx_avail and wx_r:
        w0 = str(wx_r[0]).strip(" .")
        if "no active nwp weather safety hazards" not in w0.lower():
            parts.append(w0)
    elif mode == "live" and not wx_avail:
        parts.append("Weather unavailable (pollution-only provisional guidance)")
    vuln_r = dd.get("health_vulnerability_reasons") or []
    if vuln_r:
        v0 = str(vuln_r[0]).split(":")[0].strip(" .")
        if "no elevated condition-specific" not in v0.lower():
            parts.append(v0)
    fresh = str(((full.get("provenance_record") or {}).get("freshness_status") or "")).lower()
    if fresh in ("stale", "delayed"):
        parts.append("Latest data is stale")
    if not parts:
        return "Current archive conditions." if (mode == "replay" and is_current) else "Insufficient environmental inputs to explain."
    return ". ".join(p.strip(" .") for p in parts[:3] if p.strip(" .")) + "."


def _compact_concerns(full: Dict[str, Any]) -> List[str]:
    systems = [str(b.get("label", "")).split("(")[0].strip() for b in (full.get("affected_body_systems") or []) if b.get("label")]
    pollutants = [str(p.get("symbol", "")) for p in (full.get("contributing_pollutants") or []) if p.get("symbol")]
    out: List[str] = []
    if systems:
        out.append(f"Systems affected: {', '.join(systems[:3])}")
    if pollutants:
        out.append(f"Linked pollutants: {', '.join(pollutants[:3])}")
    return out


def _compact_precautions(full: Dict[str, Any]) -> List[str]:
    precs = list(full.get("precautions") or [])
    ess = list(full.get("essential_work_guidance") or [])
    picked: List[str] = []
    for item in precs[:2]:
        if item and item not in picked:
            picked.append(str(item))
    if ess and len(picked) < 2:
        picked.append(str(ess[0]))
    return picked[:2]


def _build_canonical_advisory(city: str, result: Dict[str, Any], ctx: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    """Attach canonical Layer 2 Health Intelligence summaries for BOTH tomorrow AND current conditions."""
    mode = ctx.get("mode", "live")
    prof_raw = str(params.get("health_profile") or "healthy_adult")
    legacy_map = {
        "respiratory": "copd_chronic_lung",
        "pollution_sensitive": "respiratory_allergies",
    }
    no_known = prof_raw == "healthy_adult"
    profs = [] if no_known else [legacy_map.get(prof_raw, prof_raw)]
    inst = ctx.get("current_instant") or {}
    pf = result.get("pollutant_forecasts") or {}
    wi_live = ((ctx.get("live_bundle") or {}).get("weather_intelligence") or {}) if mode == "live" else {}
    wx_curr = wi_live.get("current_weather") if mode == "live" else None
    wx_for_assess = (
        wi_live.get("tomorrow_weather")
        if result.get("available") and (wi_live.get("tomorrow_weather") or {}).get("available")
        else wx_curr
    ) if mode == "live" else None
    coords = {"lat": CITY_COORDS[city]["lat"], "lon": CITY_COORDS[city]["lon"]}

    # 1) Tomorrow / Primary Forecast evaluation (exact existing Layer 2 call)
    full = evaluate_health_intelligence(
        city=city,
        current_aqi=result.get("current_observed_aqi"),
        predicted_aqi=result.get("predicted_aqi") if result.get("available") else None,
        interval=result.get("prediction_interval"),
        current_dominant_pollutant=inst.get("dominant_pollutant"),
        predicted_dominant_pollutant=pf.get("predicted_dominant_pollutant"),
        observed_pollutants=inst.get("pollutants") or {},
        profiles=profs,
        activity_key=params.get("activity") or "walking",
        duration_minutes=params.get("duration_minutes") or 30,
        reliability_status=result.get("data_reliability") or "unavailable",
        freshness_status=result.get("data_freshness") or "unknown",
        ml_high_risk_prob_pct=(result.get("probabilities") or {}).get("high"),
        include_exposure_proxy=False,
        no_known_condition=no_known,
        weather_data=wx_for_assess,
        coordinates=coords,
    )
    wx_avail = bool(wx_for_assess and wx_for_assess.get("available"))

    # 2) Separate Current-Conditions evaluation via the SAME 5-tier Layer 2 engine (zero AQI-only shortcut!)
    cur_aqi = result.get("current_observed_aqi")
    cur_full = evaluate_health_intelligence(
        city=city,
        current_aqi=cur_aqi,
        predicted_aqi=None,
        interval=None,
        current_dominant_pollutant=inst.get("dominant_pollutant"),
        predicted_dominant_pollutant=None,
        observed_pollutants=inst.get("pollutants") or {},
        profiles=profs,
        activity_key=params.get("activity") or "walking",
        duration_minutes=params.get("duration_minutes") or 30,
        reliability_status=(result.get("data_reliability") or "unavailable") if cur_aqi is not None else "unavailable",
        freshness_status=result.get("data_freshness") or "unknown",
        ml_high_risk_prob_pct=None,
        include_exposure_proxy=False,
        no_known_condition=no_known,
        weather_data=wx_curr,
        coordinates=coords,
    )
    wx_curr_avail = bool(wx_curr and wx_curr.get("available"))

    return {
        "recommendation": full.get("recommendation"),
        "decision_drivers": full.get("decision_drivers"),
        "why_concerning": full.get("why_concerning"),
        "why_short": _summarize_short_why(full, wx_avail, mode, False),
        "health_concerns": _compact_concerns(full),
        "practical_precautions": _compact_precautions(full),
        "precautions": full.get("precautions"),
        "safety_boundary": (full.get("recommendation") or {}).get("safety_boundary", ""),
        "medical_disclaimer": full.get("medical_disclaimer"),
        "weather_included": wx_avail,
        "provisional_pollution_only": bool(mode == "live" and not wx_avail),
        "current_recommendation": {
            **(cur_full.get("recommendation") or {}),
            "why_short": _summarize_short_why(cur_full, wx_curr_avail, mode, True),
            "health_concerns": _compact_concerns(cur_full),
            "practical_precautions": _compact_precautions(cur_full),
            "weather_included": wx_curr_avail,
            "provisional_pollution_only": bool(mode == "live" and not wx_curr_avail),
            "freshness_status": result.get("data_freshness") or "unknown",
        },
    }


def _get_cached_env_forecast(city: str, mode: str, preset: str, ctx: Dict[str, Any], service_window: str = "23:00_IST_next_day") -> Dict[str, Any]:
    """
    Cache pure ML environmental forecast strictly by (city, mode, preset, reference_date,
    service_window, model_version, freshness, id(predictor)). NEVER stores health profiles!
    """
    ref_d = ctx.get("reference_date") or ""
    fresh = (ctx.get("data_quality") or {}).get("freshness_status") or ""
    wf_epoch = get_telemetry_cache_epoch()
    fkey = (city, mode, preset, ref_d, service_window, MODEL_VERSION, fresh, id(predictor), wf_epoch)
    ttl = _ENV_REPLAY_TTL_SEC if mode == "replay" else _ENV_LIVE_TTL_SEC
    now_m = time.monotonic()
    with _ENV_CACHE_LOCK:
        hit = _ENV_FC_CACHE.get(fkey)
        if hit is not None and (now_m - hit[0]) < ttl:
            return dict(hit[1])

    with _get_env_ctx_lock(f"fc::{city}::{mode}::{preset}::{service_window}"):
        now_m = time.monotonic()
        with _ENV_CACHE_LOCK:
            hit = _ENV_FC_CACHE.get(fkey)
            if hit is not None and (now_m - hit[0]) < ttl:
                return dict(hit[1])
        base = build_unified_forecast(
            predictor=predictor,
            city=city,
            ctx=ctx,
            health_profile="healthy_adult",
            activity="general_outdoor",
            duration_minutes=30,
            service_window=service_window,
            attach_routing_fn=_attach_operational_routing,
        )
        if base.get("available"):
            with _ENV_CACHE_LOCK:
                if len(_ENV_FC_CACHE) > 96:
                    _ENV_FC_CACHE.clear()
                _ENV_FC_CACHE[fkey] = (time.monotonic(), dict(base))
        return dict(base)


def _apply_user_advisory(env_fc: Dict[str, Any], city: str, ctx: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    """Overlay lightweight deterministic Layer 1 + Layer 2 advisory onto cached env forecast (zero ML re-inference)."""
    out = dict(env_fc)
    # Recompute Layer 1 advisory only if user params differ from default
    if (
        params["health_profile"] != "healthy_adult"
        or params["activity"] != "general_outdoor"
        or params["duration_minutes"] != 30
        or params.get("intensity")
    ):
        pf = out.get("pollutant_forecasts") or {}
        probs = out.get("probabilities") or {}
        rt_map = {"low": 0, "moderate": 1, "high": 2}
        tier_str = out.get("predicted_risk_tier")
        tier_int = tier_str if isinstance(tier_str, int) else rt_map.get(str(tier_str).lower())
        hr_prob = probs.get("high") / 100.0 if probs.get("high") is not None else None
        out["advisory"] = build_personalized_advisory(
            location_label=city,
            predicted_aqi=out.get("predicted_aqi") if out.get("available") else None,
            predicted_risk_tier=tier_int,
            high_risk_prob=hr_prob,
            prediction_interval=out.get("prediction_interval"),
            pollutant_info={
                "dominant_pollutant": pf.get("predicted_dominant_pollutant"),
                "concentrations": pf.get("concentrations") or {},
            },
            health_profile=params["health_profile"],
            activity=params["activity"],
            duration_minutes=params["duration_minutes"],
            intensity=params.get("intensity"),
            reliability_status=out.get("data_reliability", "unavailable"),
            alternative_day_info=out.get("alternative_day"),
        )
    out["explanation_breakdown"] = build_recommendation_explanation(out)
    out["canonical_advisory"] = _build_canonical_advisory(city, out, ctx, params)
    return out


@app.route("/api/forecast/tomorrow")
def api_forecast_tomorrow():
    city = request.args.get("city", "Delhi")
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city: {city}"}), 404

    params = _parse_advisory_params(request.args)
    ctx = _load_telemetry_context(city, mode=params["mode"], preset=params["preset"])
    env_fc = _get_cached_env_forecast(city, params["mode"], params["preset"], ctx, "23:00_IST_next_day")
    result = _apply_user_advisory(env_fc, city, ctx, params)
    readonly_env = os.environ.get("AIRSEVA_READONLY_GET", "").strip().lower() in ("1", "true", "yes")
    record_flag = request.args.get("record", "1").strip().lower() not in ("0", "false", "no")
    if result.get("available") and ctx["mode"] == "live" and record_flag and not readonly_env:
        _record_forecast_and_revision(result, city, service_window="operational_v381_live")
    return jsonify(_sanitize_json_rfc(result))


@app.route("/api/forecast/unified")
def api_forecast_unified():
    """Canonical read-only Phase 9 unified forecast endpoint (never mutates DB on GET)."""
    city = request.args.get("city", "Delhi")
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city: {city}"}), 404
    params = _parse_advisory_params(request.args)
    ctx = _load_telemetry_context(city, mode=params["mode"], preset=params["preset"])
    env_fc = _get_cached_env_forecast(city, params["mode"], params["preset"], ctx, "23:00_IST_next_day")
    result = _apply_user_advisory(env_fc, city, ctx, params)
    result["provenance_record"] = build_provenance_record(
        data_source=str(result.get("data_source") or "unavailable"),
        location=city,
        coordinates={"lat": CITY_COORDS[city]["lat"], "lon": CITY_COORDS[city]["lon"]},
        unit="CPCB NAQI (0–500)",
        observation_timestamp=ctx.get("observation_cutoff_ist") or ctx.get("latest_timestamp"),
        forecast_issuance_timestamp=result.get("forecast_issued_at_ist") or result.get("forecast_issued_at"),
        target_date=result.get("target_date"),
        freshness_status=str(result.get("data_freshness") or "unknown"),
        record_status="replay" if params["mode"] == "replay" else ("forecast" if result.get("available") else "unavailable"),
        quality_status=str(result.get("data_reliability") or "unknown"),
        notes=explain_source_discrepancy(result.get("current_observed_aqi"), str(result.get("data_source") or "dashboard")),
    )
    return jsonify(_sanitize_json_rfc(result))


@app.route("/api/forecasts/record", methods=["POST"])
def api_forecasts_record():
    """Explicit state-mutating endpoint to issue & log an immutable forecast revision."""
    guard = _verify_admin_post()
    if guard is not None:
        return guard
    payload = request.get_json(silent=True) or {}
    city = str(payload.get("city", "Delhi")).strip()
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city: {city}"}), 404
    ctx = _load_telemetry_context(city, mode="live")
    if not ctx.get("available"):
        return jsonify({"available": False, "error": "Live telemetry unavailable"}), 503
    result = build_unified_forecast(
        predictor=predictor,
        city=city,
        ctx=ctx,
        service_window="23:00_IST_next_day",
        attach_routing_fn=_attach_operational_routing,
    )
    if result.get("available"):
        _record_forecast_and_revision(result, city, service_window="operational_v381_live")
    return jsonify({"status": "recorded", "city": city, "target_date": result.get("target_date"), "model_version": result.get("model_version")})


@app.route("/api/forecasts/revisions")
def api_forecasts_revisions():
    """Read-only immutable forecast revision history showing how successive issuances evolved."""
    city = request.args.get("city", "Delhi")
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city: {city}"}), 404
    target_date = (request.args.get("target_date") or "").strip() or None
    if target_date:
        try:
            datetime.strptime(target_date, "%Y-%m-%d")
        except ValueError:
            return jsonify({"error": "target_date must be YYYY-MM-DD"}), 400
    revs = db.get_forecast_revisions(city=city, target_date=target_date, limit=60)
    return jsonify(_sanitize_json_rfc({
        "city": city,
        "target_date": target_date,
        "count": len(revs),
        "revisions": revs,
        "note": "Immutable append-only history: original predictions are never overwritten by later issuances or actuals.",
    }))


def _attach_operational_routing(result: Dict[str, Any], city: str, ctx: Dict[str, Any], mode: str) -> Dict[str, Any]:
    """Attach source-dependent CPCB/CAMS/SILAM operational routing metadata cleanly without altering replay predictions."""
    if not result.get("available"):
        return result
    if mode == "replay":
        routing = apply_operational_source_routing(
            city=city,
            target_date_ist=result.get("target_date", ""),
            cams_pred_aqi=float(result["predicted_aqi"]),
            cams_probs=[0.33, 0.34, 0.33],
            mode="replay",
        )
        return {**result, "operational_routing": routing}

    persist_flag = os.environ.get("AIRSEVA_READONLY_GET", "").strip().lower() not in ("1", "true", "yes")
    rt_cpcb = ctx["realtime_cpcb"] if ctx.get("realtime_cpcb") is not None else fetch_realtime_cpcb_data_gov(target_city=city, persist_db=persist_flag, db_path=v3_monitor.db_path)
    c_rt = (rt_cpcb.get("cities") or {}).get(city) if rt_cpcb.get("available") else None
    is_fresh_rt = bool(c_rt and not c_rt.get("is_stale"))
    silam_fc = ctx.get("silam_fc") or fetch_silam_live_for_city(city, result.get("target_date", ""), timeout=8)
    probs = result.get("probabilities") or {}
    v39_rt_meta = (result.get("data_quality") or {}).get("v39_rt_meta")
    routing = apply_operational_source_routing(
        city=city,
        target_date_ist=result.get("target_date", ""),
        cams_pred_aqi=float(result["predicted_aqi"]),
        cams_probs=[probs.get("low", 33.0) / 100.0, probs.get("moderate", 34.0) / 100.0, probs.get("high", 33.0) / 100.0],
        realtime_cpcb_city=c_rt if is_fresh_rt else None,
        silam_fc=silam_fc,
        wx_fc=(ctx.get("live_bundle") or {}).get("tomorrow_wx_forecast"),
        mode="live",
        v39_rt_meta=v39_rt_meta,
    )
    return {
        **result,
        "operational_routing": routing,
        "realtime_cpcb_status": {k: v for k, v in rt_cpcb.items() if k != "cities"},
        "realtime_cpcb_city": c_rt,
    }


def _serve_window_forecast(city: str, service_window: str, status_fn: Any):
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city: {city}"}), 404
    params = _parse_advisory_params(request.args)
    ctx = _load_telemetry_context(city, mode=params["mode"], preset=params["preset"])
    status_info = status_fn(db_path=v3_monitor.db_path)
    contract = audit_window_feature_contract(predictor, service_window, ctx.get("features"), mode=params["mode"])
    if not ctx.get("available"):
        return jsonify({
            "available": False,
            "city": city,
            "service_window": service_window,
            "window_execution_status": "unavailable_telemetry",
            "model_executed": False,
            "feature_contract_audit": contract,
            "window_status": status_info,
            "morning_0600_status": status_info if service_window == "06:00_IST_same_day" else None,
            "data_quality": ctx.get("data_quality"),
            "error": ctx.get("source_label"),
        }), 503

    # Compute genuine next-day reference ONLY clearly separated — NEVER mislabeled as V3.9_0600 / V3.9_1200!
    next_day_ref = build_unified_forecast(
        predictor=predictor,
        city=city,
        ctx=ctx,
        health_profile=params["health_profile"],
        activity=params["activity"],
        duration_minutes=params["duration_minutes"],
        intensity=params["intensity"],
        service_window="23:00_IST_next_day",
        attach_routing_fn=_attach_operational_routing,
    )
    b_clean = predictor.v39_0600_bundle if service_window == "06:00_IST_same_day" else predictor.v39_1200_bundle
    v39_clean_audit = (
        {
            "version": b_clean.get("version"),
            "zero_delayed_era5": bool(b_clean.get("zero_delayed_era5")),
            "features_count": len(b_clean.get("feats", [])),
            "t_general": b_clean.get("t_general"),
            "t_sensitive": b_clean.get("t_sensitive"),
            "conformal_q90_width": b_clean.get("conformal_q90_width"),
            "execution_status": contract["execution_status"],
            "feature_parity": {
                "present": contract["present_features"],
                "expected": contract["expected_features"],
                "coverage_pct": contract["coverage_pct"],
            },
        }
        if b_clean is not None
        else None
    )
    parity_met = contract["execution_status"] in ("operational", "operational_via_live_router")
    return jsonify(_sanitize_json_rfc({
        "available": True,
        "city": city,
        "state": ctx["loc_info"]["state"],
        "service_window": service_window,
        "model_executed": bool(parity_met and service_window == "23:00_IST_next_day"),
        "window_execution_status": contract["execution_status"],
        "window_status_badge": contract["status_badge"],
        "window_model_label": contract["model_label"],
        "model_version": (
            next_day_ref["model_version"]
            if parity_met and service_window == "23:00_IST_next_day"
            else f"{contract['model_label']} (NOT executed — live feature parity unmet)"
        ),
        "honesty_note": contract["note"],
        "feature_contract_audit": contract,
        "window_status": status_info,
        "morning_0600_status": status_info if service_window == "06:00_IST_same_day" else None,
        "v39_clean_service_audit": v39_clean_audit,
        # Transparently separated next-day reference forecast (explicitly labeled as 23:00/live reference)
        "reference_next_day_forecast": {
            "model_version": next_day_ref["model_version"],
            "service_window": "23:00_IST_next_day",
            "predicted_aqi": next_day_ref.get("predicted_aqi"),
            "cpcb_category": next_day_ref.get("cpcb_category"),
            "prediction_interval": next_day_ref.get("prediction_interval"),
            "target_date": next_day_ref.get("target_date"),
            "provenance": next_day_ref.get("provenance"),
            "advisory": next_day_ref.get("advisory"),
        },
        "operational_routing": next_day_ref.get("operational_routing"),
        "data_quality": next_day_ref.get("data_quality"),
        "cams_daily_outlook": (ctx.get("live_bundle") or {}).get("cams_daily_outlook", {}),
    }))


def _trigger_window_scheduler(runner_fn: Any):
    guard = _verify_admin_post()
    if guard is not None:
        return guard
    payload = request.get_json(silent=True) or {}
    cities = payload.get("cities")
    if cities is not None:
        if not isinstance(cities, list) or any(not isinstance(c, str) for c in cities):
            return jsonify({"error": "'cities' must be a list of valid city strings"}), 400
        invalid = [c for c in cities if c not in CITY_COORDS]
        if invalid:
            return jsonify({"error": f"Unsupported cities: {invalid}"}), 404
    return jsonify(runner_fn(
        predictor=predictor,
        location_svc=location_svc,
        monitor=v3_monitor,
        fetcher_fn=fetch_recent_city_observations,
        cities=cities,
        force=bool(payload.get("force", False)),
    ))


@app.route("/api/forecast/morning")
def api_forecast_morning():
    return _serve_window_forecast(request.args.get("city", "Delhi"), "06:00_IST_same_day", get_morning_update_status)


@app.route("/api/forecast/intraday")
def api_forecast_intraday():
    return _serve_window_forecast(request.args.get("city", "Delhi"), "12:00_IST_intraday", get_intraday_update_status)


@app.route("/api/scheduler/morning/run", methods=["POST"])
def api_scheduler_morning_run():
    return _trigger_window_scheduler(run_morning_forecast_update)


@app.route("/api/scheduler/intraday/run", methods=["POST"])
def api_scheduler_intraday_run():
    return _trigger_window_scheduler(run_intraday_forecast_update)


@app.route("/api/operational/status")
def api_operational_status():
    v35_op_path = _abs_rel(os.path.join("reports", "v35_opt", "v35_operational_source_comparison.json"))
    op_bench = {}
    if os.path.exists(v35_op_path):
        with open(v35_op_path, "r") as f:
            op_bench = json.load(f)
    return jsonify({
        "status": "ok",
        "external_sources": probe_external_sources_metadata(),
        "source_hierarchy": [
            "realtime_cpcb_plus_cams_ctm",
            "cams_plus_silam_hybrid",
            "cams_modeled",
            "cpcb_historical_replay",
        ],
        "morning_0600_status": get_morning_update_status(db_path=v3_monitor.db_path),
        "intraday_1200_status": get_intraday_update_status(db_path=v3_monitor.db_path),
        "v38_api_cache": get_api_cache_status(),
        "prospective_verification": v3_monitor.get_verification_dashboard(),
        "operational_source_benchmark": op_bench,
    })


@app.route("/api/forecast/weekly")
def api_forecast_weekly():
    city = request.args.get("city", "Delhi")
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city: {city}"}), 404

    params = _parse_advisory_params(request.args)
    ctx = _load_telemetry_context(city, mode=params["mode"], preset=params["preset"])
    result = predictor.predict_tomorrow_and_week(
        city=city,
        location_info=ctx["loc_info"],
        raw_features=ctx["features"],
        data_quality=ctx["data_quality"],
        reference_date=ctx["reference_date"],
        data_source=ctx["data_source"],
        latest_observation_timestamp=ctx["latest_timestamp"],
        health_profile=params["health_profile"],
        activity=params["activity"],
        duration_minutes=params["duration_minutes"],
        intensity=params["intensity"],
        live_bundle=ctx.get("live_bundle"),
    )
    return jsonify({
        "available": result["available"],
        "city": city,
        "reference_date": result["reference_date"],
        "data_quality": result["data_quality"],
        "weekly_forecasts": result.get("weekly_forecasts", []),
        "alternative_day": result.get("alternative_day"),
    })


@app.route("/api/advisory", methods=["POST"])
def api_advisory():
    bad = _check_stateless_post_origin()
    if bad is not None:
        return bad
    rl = enforce_rate_limit(request, "advisory", 60, 60.0, app.config)
    if rl is not None:
        return rl
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON payload"}), 400
    city = str(payload.get("city", "Delhi")).strip()
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city: {city}"}), 404

    params = _parse_advisory_params(payload)
    ctx = _load_telemetry_context(city, mode=params["mode"], preset=params["preset"])
    result = predictor.predict_tomorrow_and_week(
        city=city,
        location_info=ctx["loc_info"],
        raw_features=ctx["features"],
        data_quality=ctx["data_quality"],
        reference_date=ctx["reference_date"],
        data_source=ctx["data_source"],
        latest_observation_timestamp=ctx["latest_timestamp"],
        health_profile=params["health_profile"],
        activity=params["activity"],
        duration_minutes=params["duration_minutes"],
        intensity=params["intensity"],
        live_bundle=ctx.get("live_bundle"),
    )
    return jsonify({
        "available": result["available"],
        "city": city,
        "advisory": result["advisory"],
        "data_quality": result["data_quality"],
        "alternative_day": result.get("alternative_day"),
    })


def _cpcb_tone_key(aqi_val: Any) -> str:
    if aqi_val is None:
        return "na"
    try:
        v = float(aqi_val)
    except (TypeError, ValueError):
        return "na"
    if v <= 50:
        return "good"
    if v <= 100:
        return "sat"
    if v <= 200:
        return "mod"
    if v <= 300:
        return "poor"
    if v <= 400:
        return "vpoor"
    return "sev"


def _enrich_calendar_with_analytics(cal: Dict[str, Any], city: str, year: int, month: int, mode: str, live_bundle: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Read-only enrichment of /api/calendar & /api/calendar/day with genuine SQLite matched
    predictions (v3_predictions), live hourly completeness (v39_cpcb_hourly_store),
    strictly separated observed/modeled/forecast statistics, and daily trend series.
    Zero fabrication; historical replay/backtest rows are always labeled explicitly.
    """
    import math
    import sqlite3

    today_dt = datetime.now().date()
    today_iso = today_dt.isoformat()
    prefix = f"{year:04d}-{month:02d}-"

    pred_by_date: Dict[str, Dict[str, Any]] = {}
    shadow_by_date: Dict[str, Dict[str, Any]] = {}
    hourly_obs_by_date: Dict[str, Dict[str, Any]] = {}

    db_path = v3_monitor.db_path
    if os.path.exists(db_path):
        try:
            con = sqlite3.connect(db_path)
            con.row_factory = sqlite3.Row
            p_rows = con.execute(
                """
                SELECT forecast_date, predicted_aqi, lower_bound, upper_bound,
                       actual_aqi, absolute_error, model_version, source_tier,
                       prediction_timestamp, is_backtest, service_window
                FROM v3_predictions
                WHERE city = ? AND forecast_date LIKE ?
                ORDER BY forecast_date ASC, is_backtest ASC, prediction_id DESC
                """,
                (city, f"{prefix}%"),
            ).fetchall()
            for r in p_rows:
                fdate = str(r["forecast_date"])
                mv = str(r["model_version"] or "")
                is_chal = "V3.12" in mv or "Challenger" in mv
                entry = {
                    "predicted_aqi": round(float(r["predicted_aqi"]), 1) if r["predicted_aqi"] is not None else None,
                    "lower_bound": round(float(r["lower_bound"]), 1) if r["lower_bound"] is not None else None,
                    "upper_bound": round(float(r["upper_bound"]), 1) if r["upper_bound"] is not None else None,
                    "actual_aqi": round(float(r["actual_aqi"]), 1) if r["actual_aqi"] is not None else None,
                    "abs_error": round(float(r["absolute_error"]), 1) if r["absolute_error"] is not None else None,
                    "model_version": mv,
                    "source_tier": r["source_tier"],
                    "issued_at": r["prediction_timestamp"],
                    "is_backtest": bool(r["is_backtest"]),
                    "service_window": r["service_window"],
                }
                if is_chal:
                    shadow_by_date.setdefault(fdate, entry)
                else:
                    pred_by_date.setdefault(fdate, entry)

            col_db_p = str(get_active_collector_db_path(v3_monitor.db_path))
            h_con = sqlite3.connect(f"file:{col_db_p}?mode=ro", uri=True)
            h_con.row_factory = sqlite3.Row
            h_rows = h_con.execute(
                """
                SELECT obs_date_ist, COUNT(DISTINCT obs_hour_ist) AS hrs,
                       MAX(obs_hour_ist) AS max_hr, AVG(cpcb_aqi) AS mean_aqi,
                       MAX(last_update_ist) AS last_ts
                FROM v39_cpcb_hourly_store
                WHERE city = ? AND obs_date_ist LIKE ?
                GROUP BY obs_date_ist
                """,
                (city, f"{prefix}%"),
            ).fetchall()
            h_con.close()
            for r in h_rows:
                hourly_obs_by_date[str(r["obs_date_ist"])] = {
                    "hours_obs": int(r["hrs"] or 0),
                    "max_hour_ist": int(r["max_hr"]) if r["max_hr"] is not None else None,
                    "mean_aqi": round(float(r["mean_aqi"]), 1) if r["mean_aqi"] is not None else None,
                    "last_update_ist": r["last_ts"],
                }
            con.close()
        except Exception:
            pass

    arch_city = calendar_svc.archive_by_city.get(city, {})
    cat_order = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
    obs_cats = {k: 0 for k in cat_order}
    obs_vals: List[float] = []
    obs_days_meta: List[Dict[str, Any]] = []
    modeled_vals: List[float] = []
    forecast_vals: List[float] = []
    pending_count = 0
    missing_past_count = 0
    days_in_month = 0
    pairs: List[Dict[str, Any]] = []
    daily_series: List[Dict[str, Any]] = []

    for wk in cal.get("weeks", []):
        for cell in wk:
            if not cell.get("in_month"):
                continue
            days_in_month += 1
            d_str = str(cell.get("date") or "")
            h_lbl = str(cell.get("horizon") or "")
            aqi_val = cell.get("aqi")
            is_today = (d_str == today_iso)
            cell["is_today"] = is_today
            cell["cpcb_category"] = get_cpcb_category(aqi_val).get("category") if aqi_val is not None else None
            cell["cpcb_tone"] = _cpcb_tone_key(aqi_val)

            arch_rec = arch_city.get(d_str) or {}
            if any(arch_rec.get(k) is not None for k in ("temp", "wind", "rain")):
                cell["weather"] = {
                    "temp": arch_rec.get("temp"),
                    "wind": arch_rec.get("wind"),
                    "rain": arch_rec.get("rain"),
                }
            # Attach genuine verified daily weather badge ONLY where real data exists (never fabricate future month weather!)
            if mode == "live" and live_bundle:
                wi = live_bundle.get("weather_intelligence") or {}
                cw_cal = wi.get("current_weather") or {}
                tw_cal = wi.get("tomorrow_weather") or {}
                if d_str == today_iso and cw_cal.get("available"):
                    cell["weather_badge"] = {
                        "icon": (cw_cal.get("condition") or {}).get("icon", "unavailable"),
                        "label": (cw_cal.get("condition") or {}).get("label", "Data unavailable"),
                        "temp_c": cw_cal.get("temperature_c"),
                        "temp_min_c": cw_cal.get("temp_min_c"),
                        "temp_max_c": cw_cal.get("temp_max_c"),
                        "hazard": (cw_cal.get("condition") or {}).get("hazard"),
                        "status": "modeled",
                    }
                elif tw_cal.get("available") and d_str == tw_cal.get("target_date"):
                    cell["weather_badge"] = {
                        "icon": (tw_cal.get("condition") or {}).get("icon", "unavailable"),
                        "label": (tw_cal.get("condition") or {}).get("label", "Data unavailable"),
                        "temp_c": tw_cal.get("temp_max_c"),
                        "temp_min_c": tw_cal.get("temp_min_c"),
                        "temp_max_c": tw_cal.get("temp_max_c"),
                        "hazard": (tw_cal.get("condition") or {}).get("hazard"),
                        "status": "forecast",
                    }
                else:
                    # Check Open-Meteo daily_wx series only for real past/recent days (no weather code invented!)
                    d_wx_map = {str(r.get("date")): r for r in (live_bundle.get("daily_wx_series") or [])}
                    rx = d_wx_map.get(d_str)
                    if rx and rx.get("temperature_2m_mean") is not None:
                        cell["weather_badge"] = {
                            "icon": "unavailable",
                            "label": "NWP daily summary",
                            "temp_c": round(float(rx["temperature_2m_mean"]), 1),
                            "temp_min_c": round(float(rx["temperature_2m_min"]), 1) if rx.get("temperature_2m_min") is not None else None,
                            "temp_max_c": round(float(rx["temperature_2m_max"]), 1) if rx.get("temperature_2m_max") is not None else None,
                            "hazard": None,
                            "status": "modeled",
                        }
            elif cell.get("weather") and cell["weather"].get("temp") is not None:
                cell["weather_badge"] = {
                    "icon": "unavailable",
                    "label": "Archive temp",
                    "temp_c": round(float(cell["weather"]["temp"]), 1),
                    "hazard": None,
                    "status": "historical",
                }
            cell["provenance_record"] = build_provenance_record(
                data_source=str(cell.get("information_type") or "unavailable"),
                location=city,
                coordinates={"lat": CITY_COORDS[city]["lat"], "lon": CITY_COORDS[city]["lon"]},
                unit="CPCB NAQI (0–500)",
                observation_timestamp=cell.get("source_timestamp"),
                target_date=d_str,
                freshness_status="historical" if (d_str < today_iso) else ("fresh" if cell.get("aqi") is not None else "unavailable"),
                record_status="replay" if (mode == "replay" and d_str <= today_iso) else ("forecast" if h_lbl.startswith("Day +") else ("observed" if h_lbl == "Ground Observed" else ("modeled" if h_lbl == "Modeled Estimate" else "unavailable"))),
                quality_status="valid" if cell.get("aqi") is not None else "unavailable",
            )

            pred = pred_by_date.get(d_str)
            shadow = shadow_by_date.get(d_str)
            h_info = hourly_obs_by_date.get(d_str)
            if h_info:
                cell["obs_hours_completed"] = h_info["hours_obs"]
                cell["live_hourly_mean_aqi"] = h_info["mean_aqi"]
                cell["live_hourly_last_ts"] = h_info["last_update_ist"]

            # Classify clean status_kind without mislabeling
            if h_lbl == "Ground Observed" and aqi_val is not None:
                status_kind = "observed"
            elif h_lbl == "Modeled Estimate" and aqi_val is not None:
                status_kind = "modeled"
            elif h_lbl.startswith("Day +") and aqi_val is not None:
                status_kind = "forecast"
            elif h_lbl.startswith("Outlook +") and aqi_val is not None:
                status_kind = "outlook"
            elif h_lbl == "Seasonal Outlook":
                status_kind = "seasonal"
            elif pred is not None and pred.get("actual_aqi") is None and d_str <= today_iso:
                status_kind = "pending"
            elif h_info and h_info["hours_obs"] > 0 and h_info["hours_obs"] < 16 and d_str <= today_iso:
                status_kind = "pending"
            else:
                status_kind = "unavailable"
            cell["status_kind"] = status_kind

            # Attach matched prediction & exact error only when genuinely matched
            if pred is not None:
                obs_for_err = aqi_val if status_kind == "observed" else pred.get("actual_aqi")
                err_signed = None
                err_abs = pred.get("abs_error")
                if obs_for_err is not None and pred.get("predicted_aqi") is not None:
                    err_signed = round(float(pred["predicted_aqi"]) - float(obs_for_err), 1)
                    err_abs = round(abs(err_signed), 1)
                cell["prediction"] = {
                    **pred,
                    "error_pred_minus_actual": err_signed,
                    "abs_error": err_abs,
                }
                if obs_for_err is not None and pred.get("predicted_aqi") is not None:
                    pairs.append({
                        "date": d_str,
                        "observed_aqi": round(float(obs_for_err), 1),
                        "predicted_aqi": pred["predicted_aqi"],
                        "low": pred["lower_bound"],
                        "high": pred["upper_bound"],
                        "error": err_signed,
                        "abs_error": err_abs,
                        "is_backtest": pred["is_backtest"],
                        "model_version": pred["model_version"],
                    })
            if shadow is not None:
                cell["shadow_prediction"] = shadow

            # Strictly separated monthly summaries
            if status_kind == "observed" and aqi_val is not None:
                fv = float(aqi_val)
                obs_vals.append(fv)
                cat = cell["cpcb_category"]
                if cat in obs_cats:
                    obs_cats[cat] += 1
                obs_days_meta.append({"date": d_str, "aqi": fv, "category": cat})
            elif status_kind == "modeled" and aqi_val is not None:
                modeled_vals.append(float(aqi_val))
            elif status_kind == "forecast" and aqi_val is not None:
                forecast_vals.append(float(aqi_val))
            elif status_kind == "pending":
                pending_count += 1
            elif status_kind == "unavailable" and d_str <= today_iso:
                missing_past_count += 1

            p_info = cell.get("pollutant_info") or {}
            daily_series.append({
                "date": d_str,
                "day": cell.get("day"),
                "aqi": aqi_val,
                "status_kind": status_kind,
                "cpcb_category": cell["cpcb_category"],
                "pred_aqi": (cell.get("prediction") or {}).get("predicted_aqi"),
                "pred_low": (cell.get("prediction") or {}).get("lower_bound"),
                "pred_high": (cell.get("prediction") or {}).get("upper_bound"),
                "pred_is_backtest": (cell.get("prediction") or {}).get("is_backtest"),
                "PM2.5": p_info.get("PM2.5"),
                "PM10": p_info.get("PM10"),
                "NO2": p_info.get("NO2"),
                "O3": p_info.get("O3"),
                "SO2": p_info.get("SO2"),
                "CO": p_info.get("CO"),
            })

    best_day = min(obs_days_meta, key=lambda x: x["aqi"]) if obs_days_meta else None
    worst_day = max(obs_days_meta, key=lambda x: x["aqi"]) if obs_days_meta else None

    obs_vs_pred: Dict[str, Any] = {"count": len(pairs), "mae": None, "rmse": None, "bias": None, "contains_backtest": any(p["is_backtest"] for p in pairs), "pairs": pairs}
    if pairs:
        errs = [float(p["error"]) for p in pairs if p["error"] is not None]
        if errs:
            obs_vs_pred["mae"] = round(sum(abs(e) for e in errs) / len(errs), 2)
            obs_vs_pred["rmse"] = round(math.sqrt(sum(e * e for e in errs) / len(errs)), 2)
            obs_vs_pred["bias"] = round(sum(errs) / len(errs), 2)

    if obs_vals:
        s_obs = sorted(obs_vals)
        n_o = len(s_obs)
        med = s_obs[n_o // 2] if n_o % 2 == 1 else (s_obs[n_o // 2 - 1] + s_obs[n_o // 2]) / 2.0
    else:
        med = None

    cal["analytics"] = {
        "mode": mode,
        "today_iso": today_iso,
        "days_in_month": days_in_month,
        "available_years": list(range(2015, max(2027, today_dt.year + 1) + 1)),
        "observed_stats": {
            "observed_days": len(obs_vals),
            "missing_days": missing_past_count,
            "avg_aqi": round(sum(obs_vals) / len(obs_vals), 1) if obs_vals else None,
            "median_aqi": round(med, 1) if med is not None else None,
            "best_day": best_day,
            "worst_day": worst_day,
            "category_counts": obs_cats,
        },
        "modeled_stats": {
            "days": len(modeled_vals),
            "avg_aqi": round(sum(modeled_vals) / len(modeled_vals), 1) if modeled_vals else None,
        },
        "forecast_stats": {
            "days": len(forecast_vals),
            "pending_days": pending_count,
            "avg_aqi": round(sum(forecast_vals) / len(forecast_vals), 1) if forecast_vals else None,
            "min_aqi": round(min(forecast_vals), 1) if forecast_vals else None,
            "max_aqi": round(max(forecast_vals), 1) if forecast_vals else None,
        },
        "obs_vs_pred": obs_vs_pred,
        "daily_series": daily_series,
    }
    return _sanitize_json_rfc(cal)


@app.route("/api/calendar")
def api_calendar():
    city = request.args.get("city", "Delhi")
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city: {city}"}), 404

    year_raw = request.args.get("year")
    month_raw = request.args.get("month")
    try:
        year = int(year_raw) if year_raw else None
        month = int(month_raw) if month_raw else None
    except ValueError:
        return jsonify({"error": "Year and month must be valid integers"}), 400
    if month is not None and not (1 <= month <= 12):
        return jsonify({"error": "Month must be between 1 and 12"}), 400
    if year is not None and not (2014 <= year <= 2030):
        return jsonify({"error": "Year out of valid range"}), 400

    params = _parse_advisory_params(request.args)
    ctx = _load_telemetry_context(city, mode=params["mode"], preset=params["preset"])
    weekly_fcsts = []
    if ctx["available"] and params["mode"] == "live":
        pred_res = build_unified_forecast(
            predictor=predictor,
            city=city,
            ctx=ctx,
            health_profile=params["health_profile"],
            activity=params["activity"],
            duration_minutes=params["duration_minutes"],
            intensity=params["intensity"],
            service_window="23:00_IST_next_day",
            attach_routing_fn=_attach_operational_routing,
        )
        weekly_fcsts = pred_res.get("weekly_forecasts", [])

    cal = calendar_svc.build_monthly_calendar(
        city=city,
        year=year,
        month=month,
        health_profile=params["health_profile"],
        activity=params["activity"],
        duration_minutes=params["duration_minutes"],
        live_bundle=ctx.get("live_bundle"),
        weekly_forecasts=weekly_fcsts,
    )
    cal = _enrich_calendar_with_analytics(cal, city, cal["year"], cal["month"], params["mode"], live_bundle=ctx.get("live_bundle"))
    cal["provenance_record"] = build_provenance_record(
        data_source="XKDR CPCB Archive + Open-Meteo CAMS/NWP + V3.8.1" if params["mode"] == "live" else "XKDR CPCB Daily Archive (2015–2026)",
        location=city,
        coordinates={"lat": CITY_COORDS[city]["lat"], "lon": CITY_COORDS[city]["lon"]},
        unit="CPCB NAQI (0–500); °C",
        observation_timestamp=ctx.get("latest_timestamp"),
        forecast_issuance_timestamp=ctx.get("forecast_issued_at_ist"),
        target_date=f"{cal['year']:04d}-{cal['month']:02d}",
        freshness_status="historical" if params["mode"] == "replay" else ("fresh" if ctx.get("available") else "unavailable"),
        record_status="replay" if params["mode"] == "replay" else "modeled",
        quality_status="valid" if ctx.get("available") else "unavailable",
        notes="Daily weather icons appear ONLY where WMO codes genuinely exist (today & tomorrow live); unsupported future dates remain blank.",
    )
    return jsonify(cal)


@app.route("/api/calendar/day")
def api_calendar_day():
    city = request.args.get("city", "Delhi")
    date_str = request.args.get("date", "").strip()
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city: {city}"}), 404
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d").date()
    except ValueError:
        return jsonify({"error": "Invalid date; expected YYYY-MM-DD"}), 400

    params = _parse_advisory_params(request.args)
    ctx = _load_telemetry_context(city, mode=params["mode"], preset=params["preset"])
    weekly_fcsts = []
    if ctx["available"] and params["mode"] == "live":
        pred_res = build_unified_forecast(
            predictor=predictor,
            city=city,
            ctx=ctx,
            health_profile=params["health_profile"],
            activity=params["activity"],
            duration_minutes=params["duration_minutes"],
            intensity=params["intensity"],
            service_window="23:00_IST_next_day",
            attach_routing_fn=_attach_operational_routing,
        )
        weekly_fcsts = pred_res.get("weekly_forecasts", [])

    cal = calendar_svc.build_monthly_calendar(
        city=city,
        year=dt.year,
        month=dt.month,
        health_profile=params["health_profile"],
        activity=params["activity"],
        duration_minutes=params["duration_minutes"],
        live_bundle=ctx.get("live_bundle"),
        weekly_forecasts=weekly_fcsts,
    )
    cal = _enrich_calendar_with_analytics(cal, city, dt.year, dt.month, params["mode"])
    for wk in cal["weeks"]:
        for cell in wk:
            if cell.get("date") == date_str:
                return jsonify(_sanitize_json_rfc({"city": city, "day": cell, "alternative_day": cal["alternative_day_recommendation"]}))
    return jsonify({"error": "Date not found in calendar"}), 404


@app.route("/api/models/evaluation")
def api_models_evaluation():
    eval_paths = [
        ("v36_evaluation", os.path.join("reports", "v36_opt", "v36_evaluation_report.json")),
        ("v37_evaluation", os.path.join("reports", "v37_opt", "v37_evaluation_report.json")),
        ("v37_operational_parity", os.path.join("reports", "v37_opt", "v37_operational_parity_report.json")),
        ("v38_evaluation", os.path.join("reports", "v38_opt", "v38_evaluation_report.json")),
        ("v38_operational_reliability", os.path.join("reports", "v38_opt", "v38_operational_reliability_summary.json")),
        ("v39_evaluation", os.path.join("reports", "v39_opt", "v39_evaluation_report.json")),
        ("v39_rt_operational", os.path.join("reports", "v39_opt", "v39_rt_operational_summary.json")),
        ("v39_task6_audit", os.path.join("reports", "v39_opt", "v39_task6_morning_intraday_audit.json")),
        ("v39_cpcb_connectivity", os.path.join("reports", "v39_opt", "v39_cpcb_connectivity_report.json")),
    ]
    sig = _files_mtime_sig([p for _, p in eval_paths])
    with _CACHE_LOCK:
        if _EVAL_API_STATIC_CACHE["sig"] == sig and _EVAL_API_STATIC_CACHE["data"] is not None:
            static_eval = _EVAL_API_STATIC_CACHE["data"]
        else:
            static_eval = None
    if static_eval is None:
        static_eval = {}
        for k, rel_p in eval_paths:
            static_eval[k] = _load_json_safe(rel_p)
        with _CACHE_LOCK:
            _EVAL_API_STATIC_CACHE["sig"] = sig
            _EVAL_API_STATIC_CACHE["data"] = static_eval

    v312_eval = _build_v312_evaluation_bundle()
    # Static bundles are already RFC-8259 sanitized inside mtime caches; sanitize only live monitoring dict
    if not hasattr(api_models_evaluation, "_metrics_sanitized"):
        api_models_evaluation._metrics_sanitized = _sanitize_json_rfc(predictor.metrics_summary)
    payload = {
        **api_models_evaluation._metrics_sanitized,
        **static_eval,
        **v312_eval,
        "v3_verification_monitoring": _sanitize_json_rfc(v3_monitor.get_verification_dashboard()),
    }
    return jsonify(payload)


@app.route("/api/monitoring/verification")
def api_monitoring_verification():
    return jsonify(v3_monitor.get_verification_dashboard())


@app.route("/api/monitoring/reconcile", methods=["POST"])
def api_monitoring_reconcile():
    guard = _verify_admin_post()
    if guard is not None:
        return guard
    res = v3_monitor.reconcile_with_actuals()
    return jsonify({"status": "ok", **res})


@app.route("/api/models/explanation")
def api_models_explanation():
    city = request.args.get("city", "Delhi")
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city: {city}"}), 404

    mode = "replay" if request.args.get("mode") == "replay" else "live"
    ctx = _load_telemetry_context(city, mode=mode, preset="latest")
    local_shap = None
    if ctx["available"]:
        pred = predictor.predict_tomorrow_and_week(
            city=city,
            location_info=ctx["loc_info"],
            raw_features=ctx["features"],
            data_quality=ctx["data_quality"],
            reference_date=ctx["reference_date"],
            data_source=ctx["data_source"],
            latest_observation_timestamp=ctx["latest_timestamp"],
            live_bundle=ctx.get("live_bundle"),
        )
        local_shap = pred.get("shap_explanation")

    return jsonify({
        "city": city,
        "mode": mode,
        "global_shap_top20": predictor.metrics_summary.get("shap_global_top20", []),
        "local_shap": local_shap,
    })


@app.route("/api/collector/status")
def api_collector_status():
    return jsonify(get_collector_status(db_path=get_active_collector_db_path(v3_monitor.db_path)))


@app.route("/api/prospective/comparison")
def api_prospective_comparison():
    return jsonify(get_prospective_comparison_report(db_path=v3_monitor.db_path))


@app.route("/api/prospective/e1-comparison")
def api_prospective_e1_comparison():
    """Read-only prospective Champion (V3.8.1) vs Challenger (E1) comparison (recall-free public view)."""
    return jsonify(_sanitize_json_rfc(build_e1_prospective_report(include_recall=False)))


@app.route("/api/data/status")
def api_data_status():
    manifest_path = os.path.join(DATA_RAW_DIR, "provenance_manifest.json")
    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, "r") as f:
            manifest = json.load(f)

    return jsonify({
        "status": "ok",
        "model_version": MODEL_VERSION,
        "database_summary": db.get_status_summary(),
        "v3_verification_counts": v3_monitor.get_verification_dashboard().get("counts"),
        "morning_0600_status": get_morning_update_status(db_path=v3_monitor.db_path),
        "optional_apis": {
            "openaq_v3_configured": query_optional_openaq_latest("Delhi").get("configured"),
            "xkdr_india_configured": query_optional_xkdr_status().get("configured"),
            "data_gov_in_cpcb_configured": bool(probe_external_sources_metadata()["data_gov_in_cpcb"]["credentials_present"]),
        },
        "external_sources": probe_external_sources_metadata(),
        "v38_api_cache": get_api_cache_status(),
        "provenance": manifest,
    })


def _build_reliability_payload() -> Dict[str, Any]:
    """Assemble Data & Reliability Centre metadata (sources, licenses, coverage, parity, collector)."""
    col = get_collector_status(db_path=get_active_collector_db_path(v3_monitor.db_path))
    prosp = get_prospective_comparison_report(db_path=v3_monitor.db_path)
    ext = probe_external_sources_metadata()
    db_sum = db.get_status_summary()
    win_contracts = {
        "23:00_IST_next_day": audit_window_feature_contract(predictor, "23:00_IST_next_day", None, mode="live"),
        "06:00_IST_same_day": audit_window_feature_contract(predictor, "06:00_IST_same_day", None, mode="live"),
        "12:00_IST_intraday": audit_window_feature_contract(predictor, "12:00_IST_intraday", None, mode="live"),
    }
    supported_count = sum(1 for v in location_svc.registry.values() if v.get("supported_for_prediction"))
    return _sanitize_json_rfc({
        "status": "ok",
        "supported_cities_count": supported_count,
        "total_registered_cities": len(location_svc.registry),
        "coverage_disclaimer": (
            f"AirSeva covers {supported_count} selected Indian monitoring hubs — it does NOT claim nationwide India coverage or official CPCB endorsement."
        ),
        "production_admin_guard_active": is_production_env(app.config),
        "data_sources": [
            {
                "name": "xKDR India CPCB Ground Archive (2015–2026)",
                "type": "Historical Ground Observations",
                "license": "Open research dataset (xKDR Forum attribution required)",
                "frequency": "Daily aggregated from hourly CAAQM shards (>=16/24h particulates, 8h CO/O3)",
                "configured": True,
                "status": (
                    "Embedded parquet archive"
                    if getattr(location_svc, "registry_source", "") == "xkdr_parquet"
                    else "Metadata summary embedded (full parquet archive excluded)"
                ),
                "notes": "Primary target truth for training, replay, and calendar climatology.",
            },
            {
                "name": "data.gov.in Real-Time CPCB OGD API",
                "type": "Live Ground Snapshot",
                "license": "Open Government Data (OGD) Platform India",
                "frequency": "Hourly snapshots via collector (resource 3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69)",
                "configured": bool(ext.get("data_gov_in_cpcb", {}).get("credentials_present")),
                "status": (
                    "Key configured"
                    if ext.get("data_gov_in_cpcb", {}).get("credentials_present")
                    else "API key missing (optional — Open-Meteo CAMS fallback active)"
                ),
                "notes": "Snapshots represent rolling published values; >=16 unique hours/day required before daily reconciliation.",
            },
            {
                "name": "Open-Meteo Air Quality (Copernicus CAMS Proxy)",
                "type": "Modeled Atmospheric Estimate / Hourly Forecast",
                "license": "CC BY 4.0 (Open-Meteo & ECMWF/CAMS attribution)",
                "frequency": "Hourly, cached 30 min (stale fallback 24h)",
                "configured": True,
                "status": "Operational (proxy — NOT identical to ADS 00Z)",
                "notes": "Used for live fallback and optional modeled hourly Morning/Afternoon/Evening proxies.",
            },
            {
                "name": "Copernicus ADS CAMS Global Forecasts (00Z t+1)",
                "type": "Archived Chemical Transport Forecast",
                "license": "Copernicus CAMS License (free registration)",
                "frequency": "Historical benchmark chunks (2022–2026-11-07)",
                "configured": os.path.exists(os.path.expanduser("~/.cdsapirc")),
                "status": "Offline benchmark archive",
                "notes": "Domain shift exists between ADS 00Z archive and live Open-Meteo CAMS proxy.",
            },
            {
                "name": "Open-Meteo Numerical Weather Forecast (NWP + BLH)",
                "type": "Meteorological Forecast",
                "license": "CC BY 4.0",
                "frequency": "Hourly, cached 30 min",
                "configured": True,
                "status": "Operational",
                "notes": "Zero delayed ERA5 reanalysis used at live inference time.",
            },
            {
                "name": "FMI SILAM v6.1 Global CTM",
                "type": "Chemical Transport Forecast",
                "license": "Open atmospheric forecast service (FMI attribution)",
                "frequency": "Daily forecast run when reachable",
                "configured": True,
                "status": "Optional live augmentation",
                "notes": "Improves live operational RT-Hybrid slightly when reachable.",
            },
            {
                "name": "NASA FIRMS VIIRS Active Fires",
                "type": "Satellite Fire Observations",
                "license": "NASA Earthdata Open Data",
                "frequency": "Near real-time 7-day window",
                "configured": True,
                "status": "Optional smoke-transport input",
                "notes": "Upwind FRP proxy features; missing records stay NaN.",
            },
        ],
        "window_feature_contracts": win_contracts,
        "collector_status": col,
        "prospective_status": prosp,
        "database_summary": db_sum,
        "v38_api_cache": get_api_cache_status(),
        "future_enhancements": [
            "Ongoing prospective live verification as complete (>=16h/day) paired forecast-observation days accumulate.",
            "Improved extreme-pollution forecasting, adaptive uncertainty intervals on high-AQI episodes, and finer peak ozone modeling.",
            "Live feature-pipeline completion for same-day 06:00/12:00 IST station-spread windows and expanded multi-station city coverage.",
            "Expert clinical and linguistic review of Health Knowledge Base entries and Hindi/Telugu translations.",
        ],
        "data_categories": [
            {"kind": "Fresh Observed", "meaning": "Direct CPCB/OGD station readings within freshness window."},
            {"kind": "Cached", "meaning": "Recently fetched API response served within TTL (not newly polled)."},
            {"kind": "Modeled", "meaning": "Gridded CAMS/SILAM/NWP atmospheric model output (not a station measurement)."},
            {"kind": "Replay", "meaning": "Historical archive snapshot pinned to a past date for research/demo only."},
            {"kind": "Forecast", "meaning": "Model prediction for a future target date (+1d validated; +2..+7d heuristic outlook)."},
        ],
    })


@app.route("/reliability")
def reliability_view():
    return render_template(
        "reliability.html",
        active_nav="reliability",
        rel=_build_reliability_payload(),
        csp_nonce=g.csp_nonce,
    )


@app.route("/api/data/reliability")
def api_data_reliability():
    return jsonify(_build_reliability_payload())


@app.route("/api/activity/plan", methods=["GET", "POST"])
def api_activity_plan():
    """Complete Intelligent Outdoor Activity Planner combining forecast, advisory, hourly windows & alternatives."""
    if request.method == "POST":
        bad = _check_stateless_post_origin()
        if bad is not None:
            return bad
        rl = enforce_rate_limit(request, "activity_plan", 60, 60.0, app.config)
        if rl is not None:
            return rl
    src = (request.get_json(silent=True) or {}) if request.method == "POST" else request.args
    city = str(src.get("city", "Delhi")).strip()
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city: {city}"}), 404
    params = _parse_advisory_params(src)
    req_date = str(src.get("date") or "").strip() or None
    ctx = _load_telemetry_context(city, mode=params["mode"], preset=params["preset"])
    unified = build_unified_forecast(
        predictor=predictor,
        city=city,
        ctx=ctx,
        health_profile=params["health_profile"],
        activity=params["activity"],
        duration_minutes=params["duration_minutes"],
        intensity=params["intensity"],
        service_window="23:00_IST_next_day",
        attach_routing_fn=_attach_operational_routing,
    )
    selected_date = req_date or unified.get("target_date")
    day_provenance = "next_day_validated_forecast"
    day_note = "Uses tomorrow's primary forecast (+1d)."
    if req_date and unified.get("target_date") and req_date != unified.get("target_date"):
        try:
            dt = datetime.strptime(req_date, "%Y-%m-%d").date()
            cal = calendar_svc.build_monthly_calendar(
                city=city, year=dt.year, month=dt.month,
                health_profile=params["health_profile"], activity=params["activity"],
                duration_minutes=params["duration_minutes"], live_bundle=ctx.get("live_bundle"),
                weekly_forecasts=unified.get("weekly_forecasts", []),
            )
            found = next((c for wk in cal.get("weeks", []) for c in wk if c.get("date") == req_date), None)
            if found:
                day_provenance = found.get("information_type", "calendar_lookup")
                day_note = f"Selected date falls under: {day_provenance}."
                if found.get("advisory"):
                    unified["selected_date_advisory"] = found["advisory"]
                unified["selected_date_aqi"] = found.get("aqi")
                unified["selected_date_display"] = found.get("aqi_display")
                unified["selected_date_uncertainty"] = found.get("uncertainty")
        except ValueError:
            return jsonify({"error": "Invalid date format; expected YYYY-MM-DD"}), 400
    return jsonify(_sanitize_json_rfc({
        "city": city,
        "state": ctx["loc_info"]["state"],
        "selected_date": selected_date,
        "selected_date_provenance": day_provenance,
        "selected_date_note": day_note,
        "activity_key": params["activity"],
        "health_profile_key": params["health_profile"],
        "duration_minutes": params["duration_minutes"],
        "intensity": params["intensity"] or OUTDOOR_ACTIVITIES[params["activity"]]["base_intensity"],
        "plan_advisory": unified.get("selected_date_advisory") or unified.get("advisory"),
        "explanation_breakdown": build_recommendation_explanation({
            **unified,
            "advisory": unified.get("selected_date_advisory") or unified.get("advisory"),
        }),
        "lower_risk_windows": unified.get("lower_risk_windows"),
        "pollutant_details": unified.get("pollutant_details"),
        "alternative_day": unified.get("alternative_day"),
        "prediction_interval": unified.get("prediction_interval"),
        "data_quality": unified.get("data_quality"),
        "model_version": unified.get("model_version"),
        "provenance": unified.get("provenance"),
        "forecast_issued_at_ist": unified.get("forecast_issued_at_ist"),
        "revisions": db.get_forecast_revisions(city=city, target_date=selected_date, limit=15),
    }))


@app.route("/api/calendar/export.ics")
def api_calendar_export_ics():
    """Download RFC-5545 .ics event for a planned outdoor activity with a 2-hour recheck reminder."""
    city = request.args.get("city", "Delhi").strip()
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city: {city}"}), 404
    date_str = (request.args.get("date") or "").strip()
    try:
        datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        return jsonify({"error": "date must be YYYY-MM-DD"}), 400
    params = _parse_advisory_params(request.args)
    try:
        start_hr = max(0, min(23, int(request.args.get("hour", "7"))))
    except ValueError:
        start_hr = 7
    ctx = _load_telemetry_context(city, mode=params["mode"], preset=params["preset"])
    unified = build_unified_forecast(
        predictor=predictor,
        city=city,
        ctx=ctx,
        health_profile=params["health_profile"],
        activity=params["activity"],
        duration_minutes=params["duration_minutes"],
        intensity=params["intensity"],
        attach_routing_fn=_attach_operational_routing,
    )
    adv = unified.get("advisory") or {}
    ics = build_activity_ics(
        city=city,
        target_date=date_str,
        activity_label=OUTDOOR_ACTIVITIES[params["activity"]]["label"],
        duration_minutes=params["duration_minutes"],
        recommendation=adv.get("recommendation", "DATA UNAVAILABLE / UNCERTAIN"),
        action_label=adv.get("action_label", "Insufficient reliable information"),
        predicted_aqi=unified.get("predicted_aqi") if date_str == unified.get("target_date") else None,
        model_version=unified.get("model_version", "AirSeva"),
        start_hour_ist=start_hr,
    )
    safe_city = city.replace(" ", "_")
    return Response(
        ics,
        mimetype="text/calendar; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="AirSeva_{safe_city}_{date_str}.ics"'},
    )


@app.route("/api/alerts/check")
def api_alerts_check():
    """Stateless watchlist alert evaluator (zero server-side storage of user health profiles)."""
    raw_cities = (request.args.get("cities") or "").strip()
    cities = [c.strip() for c in raw_cities.split(",") if c.strip() in CITY_COORDS][:10]
    if not cities:
        return jsonify({"alerts": [], "count": 0, "background_push_supported": False, "note": "No valid watchlist cities supplied."})
    prof = request.args.get("health_profile", "healthy_adult").strip()
    if prof not in HEALTH_PROFILES:
        prof = "healthy_adult"
    mode = "replay" if request.args.get("mode") == "replay" else "live"
    snap_resp = api_map_snapshot()
    if isinstance(snap_resp, tuple):
        snap_data = snap_resp[0].get_json()
    else:
        snap_data = snap_resp.get_json()
    hubs = (snap_data or {}).get("hubs") or {}
    subset = {c: hubs[c] for c in cities if c in hubs}
    alerts = evaluate_watchlist_alerts(subset, health_profile=prof)
    return jsonify(_sanitize_json_rfc({
        "mode": mode,
        "health_profile": prof,
        "cities_checked": cities,
        "count": len(alerts),
        "alerts": alerts,
        "background_push_supported": False,
        "notification_note": (
            "Alerts are evaluated only while Air Seva is open or polled in this browser session. "
            "Server-side background push notifications are not configured. "
            "Explicit browser notification permission is requested only if you click Enable Browser Alerts."
        ),
    }))


@app.route("/api/i18n/pack")
def api_i18n_pack():
    """Optional reviewed EN / HI / TE UI labels (default strictly English)."""
    lang = (request.args.get("lang") or "en").strip().lower()
    if lang not in I18N_PACK:
        lang = "en"
    return jsonify({"lang": lang, "available": list(I18N_PACK.keys()), "labels": I18N_PACK[lang]})


@app.route("/api/map/playback/dates")
def api_map_playback_dates():
    """List genuine observed daily archive dates from xkdr_cpcb_daily_v3.parquet (zero interpolation)."""
    raw_year = (request.args.get("year") or "").strip()
    year = None
    if raw_year:
        try:
            year = int(raw_year)
            if year < 2015 or year > 2030:
                return jsonify({"error": "year must be between 2015 and 2030"}), 400
        except ValueError:
            return jsonify({"error": "year must be an integer"}), 400
    start = (request.args.get("start") or "").strip() or None
    end = (request.args.get("end") or "").strip() or None
    for lbl, val in (("start", start), ("end", end)):
        if val:
            try:
                datetime.strptime(val, "%Y-%m-%d")
            except ValueError:
                return jsonify({"error": f"{lbl} must be YYYY-MM-DD"}), 400
    try:
        limit = int(request.args.get("limit", "365"))
    except ValueError:
        limit = 365
    return jsonify(_sanitize_json_rfc(get_playback_dates(year=year, start=start, end=end, limit=limit)))


@app.route("/api/map/playback/frame")
def api_map_playback_frame():
    """Return actual daily CPCB archive readings for all 27 hubs on `date` (missing hubs stay null)."""
    date_str = (request.args.get("date") or "").strip()
    try:
        datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        return jsonify({"error": "date must be YYYY-MM-DD"}), 400
    compare_str = (request.args.get("compare") or "").strip() or None
    if compare_str:
        try:
            datetime.strptime(compare_str, "%Y-%m-%d")
        except ValueError:
            return jsonify({"error": "compare must be YYYY-MM-DD"}), 400
    frame = get_playback_frame(date_str, compare_date=compare_str, city_coords=CITY_COORDS)
    frame["provenance_record"] = build_provenance_record(
        data_source="XKDR CPCB Historical Daily Archive (xkdr_cpcb_daily_v3.parquet)",
        location="India (27 supported hubs)",
        coordinates=None,
        unit="CPCB NAQI (0–500)",
        observation_timestamp=date_str,
        target_date=date_str,
        freshness_status="historical",
        record_status="replay",
        quality_status="valid" if frame.get("available", True) else "unavailable",
        notes="Genuine past daily CPCB records only — missing hubs remain null (zero interpolation).",
    )
    return jsonify(_sanitize_json_rfc(frame))


@app.route("/api/stations")
def api_stations():
    """Read-only inspector for genuine CPCB/OGD monitoring stations cached in v311_cpcb_station_obs."""
    city = (request.args.get("city") or "Delhi").strip()
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city: {city}"}), 404
    reg_cnt = (location_svc.registry.get(city) or {}).get("station_count", 0)
    return jsonify(_sanitize_json_rfc(get_city_stations(str(get_active_collector_db_path(v3_monitor.db_path)), city, registry_count=reg_cnt)))


@app.route("/api/pollutants/explorer")
def api_pollutants_explorer():
    """Return detailed 6-pollutant cards with genuine 14d archive trends, provenance & citations."""
    city = (request.args.get("city") or "Delhi").strip()
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city: {city}"}), 404
    params = _parse_advisory_params(request.args)
    ctx = _load_telemetry_context(city, mode=params["mode"], preset=params["preset"])
    unified = build_unified_forecast(
        predictor=predictor,
        city=city,
        ctx=ctx,
        health_profile=params["health_profile"],
        activity=params["activity"],
        duration_minutes=params["duration_minutes"],
        intensity=params["intensity"],
        service_window="23:00_IST_next_day",
        attach_routing_fn=_attach_operational_routing,
    )
    exp = get_pollutant_explorer_data(
        city=city,
        current_instant=ctx.get("current_instant"),
        pollutant_forecasts=unified.get("pollutant_forecasts"),
        obs_timestamp=ctx.get("latest_timestamp"),
        reliability_status=unified.get("data_reliability"),
        obs_source=ctx.get("data_source"),
        days=14,
    )
    exp["mode"] = params["mode"]
    exp["provenance"] = unified.get("provenance")
    return jsonify(_sanitize_json_rfc(exp))


@app.route("/api/activity/compare")
def api_activity_compare():
    """
    Side-by-side comparison of 2-4 activity/duration/intensity presets using the existing
    deterministic advisory engine (zero fabricated exposure-dose % or medical probabilities).
    """
    from src.advisory import build_personalized_advisory

    city = (request.args.get("city") or "Delhi").strip()
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city: {city}"}), 404
    params = _parse_advisory_params(request.args)
    req_date = (request.args.get("date") or "").strip() or None
    if req_date:
        try:
            datetime.strptime(req_date, "%Y-%m-%d")
        except ValueError:
            return jsonify({"error": "date must be YYYY-MM-DD"}), 400

    raw_items = (request.args.get("items") or "walking:30:low,jogging:30:vigorous,cycling:60:vigorous").strip()
    parsed_items = []
    for tok in raw_items.split(","):
        parts = [p.strip() for p in tok.split(":")]
        if not parts or not parts[0]:
            continue
        act_key = parts[0] if parts[0] in OUTDOOR_ACTIVITIES else "general_outdoor"
        try:
            dur = max(5, min(720, int(parts[1]))) if len(parts) >= 2 and parts[1] else 30
        except ValueError:
            dur = 30
        inten = parts[2].lower() if len(parts) >= 3 and parts[2].lower() in ("low", "moderate", "vigorous") else None
        parsed_items.append((act_key, dur, inten))
        if len(parsed_items) >= 4:
            break
    if not parsed_items:
        return jsonify({"error": "Provide at least one activity preset."}), 400

    ctx = _load_telemetry_context(city, mode=params["mode"], preset=params["preset"])
    unified = build_unified_forecast(
        predictor=predictor,
        city=city,
        ctx=ctx,
        health_profile=params["health_profile"],
        activity=parsed_items[0][0],
        duration_minutes=parsed_items[0][1],
        intensity=parsed_items[0][2],
        service_window="23:00_IST_next_day",
        attach_routing_fn=_attach_operational_routing,
    )

    ref_aqi = unified.get("predicted_aqi") if unified.get("available") else None
    ref_tier = unified.get("predicted_risk_tier")
    ref_prob = (unified.get("probabilities") or {}).get("high", 0.0) / 100.0
    ref_iv = unified.get("prediction_interval")
    ref_date = unified.get("target_date")
    ref_provenance = unified.get("provenance")
    poll_info = {
        "dominant_pollutant": (unified.get("pollutant_forecasts") or {}).get("predicted_dominant_pollutant"),
        "concentrations": (unified.get("pollutant_forecasts") or {}).get("concentrations") or {},
        "basis": (unified.get("pollutant_forecasts") or {}).get("basis", "model inputs"),
    }
    if req_date and unified.get("target_date") and req_date != unified.get("target_date"):
        dt = datetime.strptime(req_date, "%Y-%m-%d").date()
        cal = calendar_svc.build_monthly_calendar(
            city=city, year=dt.year, month=dt.month,
            health_profile=params["health_profile"], activity=parsed_items[0][0],
            duration_minutes=parsed_items[0][1], live_bundle=ctx.get("live_bundle"),
            weekly_forecasts=unified.get("weekly_forecasts", []),
        )
        found = next((c for wk in cal.get("weeks", []) for c in wk if c.get("date") == req_date), None)
        if found and found.get("aqi") is not None:
            ref_aqi = float(found["aqi"])
            ref_tier = None
            ref_prob = None
            raw_u = found.get("uncertainty")
            ref_iv = raw_u if isinstance(raw_u, dict) else (
                found.get("prediction_interval") if isinstance(found.get("prediction_interval"), dict) else None
            )
            ref_date = req_date
            ref_provenance = found.get("information_type", "calendar_lookup")
            # Keep pollutant attribution strictly scoped to the selected date (never bleed tomorrow's PM2.5)
            d_pols = found.get("pollutants") if isinstance(found.get("pollutants"), dict) else {}
            poll_info = {
                "dominant_pollutant": found.get("dominant_pollutant"),
                "concentrations": d_pols,
                "basis": f"calendar record ({ref_date})",
            }
    loc_lbl = f"{city}, {ctx['loc_info']['state']}"
    rel_stat = (unified.get("data_quality") or {}).get("reliability_status", "reliable")

    scenarios = []
    for act_key, dur, inten in parsed_items:
        adv = build_personalized_advisory(
            loc_lbl, ref_aqi, ref_tier, ref_prob, ref_iv, poll_info,
            health_profile=params["health_profile"],
            activity=act_key,
            duration_minutes=dur,
            intensity=inten,
            reliability_status=rel_stat,
            alternative_day_info=unified.get("alternative_day"),
        )
        scenarios.append({
            "activity_key": act_key,
            "activity_label": OUTDOOR_ACTIVITIES[act_key]["label"],
            "duration_minutes": dur,
            "intensity": adv.get("intensity"),
            "recommendation": adv.get("recommendation"),
            "action_label": adv.get("action_label"),
            "color_key": adv.get("color_key"),
            "reason": adv.get("reason"),
            "reconciliation_note": adv.get("reconciliation_note"),
            "uncertainty_note": adv.get("uncertainty_note"),
            "precautions": (adv.get("precautions") or [])[:3],
            "activity_alternatives": (adv.get("activity_alternatives") or [])[:2],
        })

    return jsonify(_sanitize_json_rfc({
        "city": city,
        "state": ctx["loc_info"]["state"],
        "mode": params["mode"],
        "reference_date": ref_date,
        "reference_aqi": ref_aqi,
        "reference_provenance": ref_provenance,
        "health_profile": HEALTH_PROFILES[params["health_profile"]]["label"],
        "prediction_interval": ref_iv,
        "model_version": unified.get("model_version"),
        "disclaimer": (
            "Side-by-side outputs reuse AirSeva's deterministic CPCB/WHO/EPA advisory policy. "
            "No personalized exposure-dose percentages or medical illness probabilities are generated."
        ),
        "scenarios": scenarios,
    }))


def _assemble_report_payload(args) -> Dict[str, Any]:
    city = str(args.get("city", "Delhi")).strip()
    if city not in CITY_COORDS:
        return {}
    params = _parse_advisory_params(args)
    ctx = _load_telemetry_context(city, mode=params["mode"], preset=params["preset"])
    unified = build_unified_forecast(
        predictor=predictor,
        city=city,
        ctx=ctx,
        health_profile=params["health_profile"],
        activity=params["activity"],
        duration_minutes=params["duration_minutes"],
        intensity=params["intensity"],
        service_window="23:00_IST_next_day",
        attach_routing_fn=_attach_operational_routing,
    )
    from zoneinfo import ZoneInfo
    gen_ist = datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(timespec="seconds")
    return {
        **unified,
        "mode": params["mode"],
        "generated_at_ist": gen_ist,
        "historical_14d_aqi": get_city_recent_aqi_series(city, days=14),
        "limitations": [
            "Forecasts are issued at city level (not street- or neighbourhood-level readings); modeled estimates are labeled separately from ground observations.",
            "Conformal intervals reflect nominal calibration coverage rather than a single-day guarantee, and uncertainty increases during severe pollution episodes.",
            "Historical 2025–2026 development benchmarks are strictly separated from live prospective verification (>=16h/day paired observations required).",
            "Environmental exposure guidance only — not a medical diagnosis or guarantee of safety. No personal health inputs are stored server-side.",
            "Full evaluation metrics, empirical limitations, and archived research results are documented in docs/COMPLETE_TECHNICAL_EVALUATION_REPORT.md.",
        ],
    }


@app.route("/report/print")
def report_print_view():
    """Printable PDF-style HTML summary report (use browser Print -> Save as PDF)."""
    city = str(request.args.get("city", "Delhi")).strip()
    if city not in CITY_COORDS:
        return render_template("error.html", code=404, title="Unsupported City", message=f"Unsupported city: {city}", csp_nonce=g.csp_nonce), 404
    rep = _assemble_report_payload(request.args)
    qs = request.query_string.decode("utf-8", errors="ignore")
    csv_url = f"/api/report/export.csv?{qs}" if qs else f"/api/report/export.csv?city={city}"
    return render_template(
        "report_print.html",
        report=_sanitize_json_rfc(rep),
        csv_url=csv_url,
        csp_nonce=g.csp_nonce,
    )


@app.route("/api/report/export.csv")
def api_report_export_csv():
    """Download formula-safe CSV air quality summary report (zero personal data persisted)."""
    city = str(request.args.get("city", "Delhi")).strip()
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city: {city}"}), 404
    rep = _assemble_report_payload(request.args)
    csv_txt = build_report_csv(rep)
    safe_city = city.replace(" ", "_")
    dt_tag = (rep.get("target_date") or datetime.now().strftime("%Y-%m-%d")).replace("/", "-")
    return Response(
        csv_txt,
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="AirSeva_Report_{safe_city}_{dt_tag}.csv"'},
    )


# ── Phase 11: Environmental Health Intelligence 360° (Layer 2 — Stateless, Zero Health Logging) ──

def _check_stateless_post_origin():
    """Block cross-origin CSRF POSTs without requiring admin auth on read-only advisory calculators."""
    from urllib.parse import urlsplit

    origin = request.headers.get("Origin")
    if origin:
        try:
            o_host = urlsplit(origin).netloc.lower()
            r_host = urlsplit(request.host_url).netloc.lower()
            if o_host and r_host and o_host != r_host:
                return jsonify({"error": "Cross-origin POST rejected."}), 403
        except Exception:
            return jsonify({"error": "Invalid Origin header."}), 403
    return None


@app.route("/health-intelligence")
def health_intelligence_view():
    return render_template(
        "health_intelligence.html",
        active_nav="health",
        locations=location_svc.get_locations_payload(),
        kb=get_knowledge_base_payload(),
        csp_nonce=g.csp_nonce,
    )


@app.route("/api/health/knowledge-base")
def api_health_knowledge_base():
    return jsonify(_sanitize_json_rfc(get_knowledge_base_payload()))


@app.route("/api/health/exposure-proxy")
def api_health_exposure_proxy():
    city = str(request.args.get("city", "Delhi")).strip()
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city: {city}"}), 404
    try:
        days = max(7, min(90, int(request.args.get("days", "30"))))
    except ValueError:
        days = 30
    return jsonify(_sanitize_json_rfc(compute_exposure_proxy_summary(city, days=days)))


@app.route("/api/health/conditions/search")
def api_health_conditions_search():
    """Stateless searchable typeahead across the extensible condition KB (zero query logging)."""
    rl = enforce_rate_limit(request, "health_cond_search", 120, 60.0, app.config)
    if rl is not None:
        return rl
    q = str(request.args.get("q", "")).strip()[:80]
    try:
        limit = max(1, min(25, int(request.args.get("limit", "10"))))
    except ValueError:
        limit = 10
    return jsonify(_sanitize_json_rfc(search_conditions(q, limit=limit)))


@app.route("/api/health/conditions/resolve", methods=["POST"])
def api_health_conditions_resolve():
    """Stateless medical-term normalizer, ambiguity detector & typo matcher (zero PII storage)."""
    bad = _check_stateless_post_origin()
    if bad is not None:
        return bad
    rl = enforce_rate_limit(request, "health_cond_resolve", 60, 60.0, app.config)
    if rl is not None:
        return rl
    body = request.get_json(silent=True) or {}
    raw_entries = body.get("custom_conditions") if isinstance(body.get("custom_conditions"), list) else []
    confirmed_ids = body.get("confirmed_condition_ids") if isinstance(body.get("confirmed_condition_ids"), list) else []
    rejected = body.get("rejected_terms") if isinstance(body.get("rejected_terms"), list) else []
    return jsonify(_sanitize_json_rfc(
        normalize_and_resolve_conditions(
            raw_entries=[str(x)[:80] for x in raw_entries[:10]],
            confirmed_condition_ids=[str(x)[:64] for x in confirmed_ids[:20]],
            rejected_terms=[str(x)[:80] for x in rejected[:20]],
        )
    ))


@app.route("/api/health/assess", methods=["POST"])
def api_health_assess():
    """Stateless Layer 2 health assessment — never logs or persists user profiles/symptoms."""
    bad = _check_stateless_post_origin()
    if bad is not None:
        return bad
    rl = enforce_rate_limit(request, "health_assess", 60, 60.0, app.config)
    if rl is not None:
        return rl
    body = request.get_json(silent=True) or {}
    city = str(body.get("city", "Delhi")).strip()
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city: {city}"}), 404
    mode = "replay" if body.get("mode") == "replay" else "live"
    lang = str(body.get("lang", "en")).strip().lower()
    raw_profiles = body.get("profiles") if isinstance(body.get("profiles"), list) else []
    profiles = [str(p).strip()[:64] for p in raw_profiles[:20]]
    custom_conditions = [str(x).strip()[:80] for x in (body.get("custom_conditions") if isinstance(body.get("custom_conditions"), list) else [])[:10]]
    confirmed_ids = [str(x).strip()[:64] for x in (body.get("confirmed_condition_ids") if isinstance(body.get("confirmed_condition_ids"), list) else [])[:20]]
    rejected_terms = [str(x).strip()[:80] for x in (body.get("rejected_terms") if isinstance(body.get("rejected_terms"), list) else [])[:20]]
    no_known = bool(body.get("no_known_condition", False))
    not_sure = bool(body.get("not_sure", False))
    if profiles or confirmed_ids or custom_conditions or not_sure:
        no_known = False
    activity_key = str(body.get("activity", "walking")).strip()
    try:
        duration_min = max(5, min(720, int(body.get("duration_minutes", 30))))
    except (TypeError, ValueError):
        duration_min = 30

    ctx = _load_telemetry_context(city, mode=mode, preset="latest")
    # Reuse cached pure environmental forecast (zero ML re-inference when only profile/activity/duration change!)
    unified = _get_cached_env_forecast(city, mode, "latest", ctx, "23:00_IST_next_day")
    inst = ctx.get("current_instant") or {}
    pf = unified.get("pollutant_forecasts") or {}
    wi_live = ((ctx.get("live_bundle") or {}).get("weather_intelligence") or {}) if mode == "live" else {}
    wx_for_assess = (
        wi_live.get("tomorrow_weather")
        if unified.get("available") and (wi_live.get("tomorrow_weather") or {}).get("available")
        else wi_live.get("current_weather")
    ) if mode == "live" else None
    t_adv = time.monotonic()
    res = evaluate_health_intelligence(
        city=city,
        current_aqi=unified.get("current_observed_aqi"),
        predicted_aqi=unified.get("predicted_aqi") if unified.get("available") else None,
        interval=unified.get("prediction_interval"),
        current_dominant_pollutant=inst.get("dominant_pollutant"),
        predicted_dominant_pollutant=pf.get("predicted_dominant_pollutant"),
        observed_pollutants=inst.get("pollutants") or {},
        profiles=profiles,
        activity_key=activity_key,
        duration_minutes=duration_min,
        reliability_status=unified.get("data_reliability") or "unavailable",
        freshness_status=unified.get("data_freshness") or "unknown",
        ml_high_risk_prob_pct=(unified.get("probabilities") or {}).get("high"),
        lang=lang,
        include_exposure_proxy=True,
        custom_conditions=custom_conditions,
        confirmed_condition_ids=confirmed_ids,
        rejected_terms=rejected_terms,
        no_known_condition=no_known,
        not_sure=not_sure,
        weather_data=wx_for_assess,
        coordinates={"lat": CITY_COORDS[city]["lat"], "lon": CITY_COORDS[city]["lon"]},
    )
    res["advisory_compute_ms"] = round((time.monotonic() - t_adv) * 1000.0, 2)
    res["weather_included"] = bool(wx_for_assess and wx_for_assess.get("available"))
    res["provisional_pollution_only"] = bool(mode == "live" and not res["weather_included"])
    res["applied_selection"] = {
        "city": city,
        "mode": mode,
        "profiles": profiles,
        "confirmed_condition_ids": confirmed_ids,
        "custom_conditions": custom_conditions,
        "no_known_condition": no_known,
        "not_sure": not_sure,
        "activity": activity_key,
        "duration_minutes": duration_min,
        "target_date": unified.get("target_date"),
        "evaluation_basis": (res.get("data_quality") or {}).get("evaluation_basis"),
    }
    return jsonify(_sanitize_json_rfc(res))


@app.route("/api/health/family", methods=["POST"])
def api_health_family():
    """Stateless household comparison — zero server storage or logging of family data."""
    bad = _check_stateless_post_origin()
    if bad is not None:
        return bad
    rl = enforce_rate_limit(request, "health_family", 60, 60.0, app.config)
    if rl is not None:
        return rl
    body = request.get_json(silent=True) or {}
    city = str(body.get("city", "Delhi")).strip()
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city: {city}"}), 404
    mode = "replay" if body.get("mode") == "replay" else "live"
    activity_key = str(body.get("activity", "walking")).strip()
    try:
        duration_min = max(5, min(720, int(body.get("duration_minutes", 30))))
    except (TypeError, ValueError):
        duration_min = 30
    ctx = _load_telemetry_context(city, mode=mode, preset="latest")
    unified = build_unified_forecast(
        predictor=predictor,
        city=city,
        ctx=ctx,
        health_profile="healthy_adult",
        activity="general_outdoor",
        duration_minutes=duration_min,
        service_window="23:00_IST_next_day",
        attach_routing_fn=_attach_operational_routing,
    )
    iv = unified.get("prediction_interval") if isinstance(unified.get("prediction_interval"), dict) else {}
    res = evaluate_family_protection(
        city=city,
        aqi=unified.get("predicted_aqi") if unified.get("available") else unified.get("current_observed_aqi"),
        interval_high=iv.get("high"),
        activity_key=activity_key,
        duration_minutes=duration_min,
        reliability_status=unified.get("data_reliability") or "unavailable",
        member_profiles=body.get("members") if isinstance(body.get("members"), list) else None,
    )
    return jsonify(_sanitize_json_rfc(res))


@app.route("/api/voice/query", methods=["POST"])
def api_voice_query():
    """Stateless, grounded multilingual AirSeva Voice endpoint (zero DB writes, zero audio/health logging)."""
    bad = _check_stateless_post_origin()
    if bad is not None:
        return bad
    rl = enforce_rate_limit(request, "voice_query", 60, 60.0, app.config)
    if rl is not None:
        return rl
    body = request.get_json(silent=True) or {}
    query = str(body.get("query", "")).strip()[:400]
    lang = str(body.get("lang", "en")).strip().lower()
    if lang not in ("en", "hi", "te"):
        lang = "en"
    raw_city = str(body.get("city", "")).strip()
    city = raw_city if raw_city else "Delhi"
    mode = "replay" if body.get("mode") == "replay" else "live"

    def _get_aqi_fc(c: str, m: str) -> Dict[str, Any]:
        ctx = _load_telemetry_context(c, mode=m, preset="latest")
        return _get_cached_env_forecast(c, m, "latest", ctx, "23:00_IST_next_day")

    def _get_wx(c: str, m: str) -> Dict[str, Any]:
        if m == "replay":
            return {"available": False, "reason": "Historical replay mode — live weather is never mixed with past archive snapshots."}
        return fetch_light_weather_intelligence(c)

    def _get_health(payload: Dict[str, Any]) -> Dict[str, Any]:
        c = payload.get("city", "Delhi")
        m = payload.get("mode", "live")
        ctx = _load_telemetry_context(c, mode=m, preset="latest")
        u = _get_cached_env_forecast(c, m, "latest", ctx, "23:00_IST_next_day")
        inst = ctx.get("current_instant") or {}
        pf = u.get("pollutant_forecasts") or {}
        wi_live = ((ctx.get("live_bundle") or {}).get("weather_intelligence") or {}) if m == "live" else {}
        wx_for = (
            wi_live.get("tomorrow_weather")
            if u.get("available") and (wi_live.get("tomorrow_weather") or {}).get("available")
            else wi_live.get("current_weather")
        ) if m == "live" else None
        return evaluate_health_intelligence(
            city=c,
            current_aqi=u.get("current_observed_aqi"),
            predicted_aqi=u.get("predicted_aqi") if u.get("available") else None,
            interval=u.get("prediction_interval"),
            current_dominant_pollutant=inst.get("dominant_pollutant"),
            predicted_dominant_pollutant=pf.get("predicted_dominant_pollutant"),
            observed_pollutants=inst.get("pollutants") or {},
            profiles=payload.get("profiles") or [],
            activity_key=payload.get("activity") or "walking",
            duration_minutes=payload.get("duration_minutes") or 30,
            reliability_status=u.get("data_reliability") or "unavailable",
            freshness_status=u.get("data_freshness") or "unknown",
            ml_high_risk_prob_pct=(u.get("probabilities") or {}).get("high"),
            lang=payload.get("lang", "en"),
            include_exposure_proxy=False,
            custom_conditions=payload.get("custom_conditions") or [],
            no_known_condition=bool(payload.get("no_known_condition", False)),
            not_sure=bool(payload.get("not_sure", False)),
            weather_data=wx_for,
            coordinates={"lat": CITY_COORDS[c]["lat"], "lon": CITY_COORDS[c]["lon"]},
        )

    def _get_hist(c: str) -> Dict[str, Any]:
        arch = calendar_svc.archive_by_city.get(c, {})
        dates = sorted([d for d, r in arch.items() if r.get("aqi") is not None])[-14:]
        return {"city": c, "source": "cpcb_historical_archive", "history": [{"date": d, **arch[d]} for d in dates]}

    res = handle_voice_query(
        query=query,
        requested_lang=lang,
        context_city=city,
        context_mode=mode,
        get_aqi_and_forecast_fn=_get_aqi_fc,
        get_weather_fn=_get_wx,
        get_health_assess_fn=_get_health,
        get_history_fn=_get_hist,
    )
    return jsonify(_sanitize_json_rfc(res))


if os.environ.get("AIRSEVA_DISABLE_SCHEDULER", "").strip().lower() not in ("1", "true", "yes"):
    start_background_morning_scheduler(predictor, location_svc, v3_monitor, fetch_recent_city_observations)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
