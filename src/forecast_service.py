"""
Centralized Unified Forecasting & Decision Support Service for AirSeva (Phase 9).

Single source of truth consumed by Dashboard, Forecast, Monthly Calendar,
Activity Planner, City Comparison, Alerts, and Data & Reliability Centre.

Strict scientific invariants:
- Never modifies or retrains frozen model bundles.
- Never silently substitutes historical replay results for live telemetry.
- Never attaches V3.9_0600_Clean / V3.9_1200_Clean labels to a 23:00 or RT-Hybrid prediction.
- Clearly marks heuristic Day +2..+7 decay outlooks as unvalidated outlooks.
- Clearly marks modeled hourly CAMS windows as hourly proxies (not daily CPCB NAQI).
- Never defaults dominant pollutant to PM2.5 when pollutant evidence is missing.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

from config import CITY_COORDS
from src.advisory import HEALTH_PROFILES, OUTDOOR_ACTIVITIES, build_personalized_advisory
from src.preprocessing import calc_cpcb_sub_index, get_cpcb_category

IST_TZ = ZoneInfo("Asia/Kolkata")

POLLUTANT_METADATA: Dict[str, Dict[str, str]] = {
    "PM2.5": {
        "label": "Fine Particulate Matter (PM2.5)",
        "unit": "ug/m3",
        "avg_rule": "24-hour mean (>=16/24h for CPCB NAQI)",
        "health_note": "Penetrates deep into alveoli; aggravates asthma, COPD, and cardiovascular stress.",
    },
    "PM10": {
        "label": "Coarse Particulate Matter (PM10)",
        "unit": "ug/m3",
        "avg_rule": "24-hour mean (>=16/24h for CPCB NAQI)",
        "health_note": "Irritates upper airways and eyes; spikes during windblown dust and construction.",
    },
    "NO2": {
        "label": "Nitrogen Dioxide (NO2)",
        "unit": "ug/m3",
        "avg_rule": "24-hour mean (>=16/24h for CPCB NAQI)",
        "health_note": "Traffic-corridor irritant associated with bronchial reactivity and asthma flares.",
    },
    "SO2": {
        "label": "Sulfur Dioxide (SO2)",
        "unit": "ug/m3",
        "avg_rule": "24-hour mean (>=16/24h for CPCB NAQI)",
        "health_note": "Can rapidly constrict sensitive airways near industrial or power-generation sources.",
    },
    "O3": {
        "label": "Ground-Level Ozone (O3)",
        "unit": "ug/m3",
        "avg_rule": "Maximum 8-hour rolling mean (>=6/8h for CPCB NAQI)",
        "health_note": "Photochemical pollutant peaking in sunny afternoons; reduces lung efficiency during exertion.",
    },
    "CO": {
        "label": "Carbon Monoxide (CO)",
        "unit": "mg/m3",
        "avg_rule": "Maximum 8-hour rolling mean (>=6/8h for CPCB NAQI)",
        "health_note": "Reduces oxygen delivery under strenuous outdoor exertion near dense traffic.",
    },
}

I18N_PACK: Dict[str, Dict[str, str]] = {
    "en": {
        "lang_name": "English",
        "nav_dashboard": "Dashboard",
        "nav_forecast": "Forecast",
        "nav_planner": "Activity Planner",
        "nav_analytics": "City Comparison",
        "nav_evaluation": "Model Insights",
        "nav_reliability": "Data & Reliability",
        "nav_about": "Methodology",
        "action_proceed": "Proceed with appropriate precautions",
        "action_modify": "Reduce exposure or modify activity",
        "action_indoor": "Prefer indoor activity",
        "action_insufficient": "Insufficient reliable information",
        "disclaimer": "Environmental exposure decision-support tool — not a medical diagnosis or guarantee of safety.",
    },
    "hi": {
        "lang_name": "हिन्दी (Hindi)",
        "nav_dashboard": "डैशबोर्ड",
        "nav_forecast": "पूर्वानुमान",
        "nav_planner": "गतिविधि योजना",
        "nav_analytics": "शहर तुलना",
        "nav_evaluation": "मॉडल विश्लेषण",
        "nav_reliability": "डेटा व विश्वसनीयता",
        "nav_about": "कार्यप्रणाली",
        "action_proceed": "उचित सावधानी के साथ बाहर जाएं",
        "action_modify": "समय या तीव्रता कम करें",
        "action_indoor": "घर के अंदर की गतिविधि को प्राथमिकता दें",
        "action_insufficient": "पर्याप्त विश्वसनीय जानकारी उपलब्ध नहीं",
        "disclaimer": "पर्यावरणीय जोखिम निर्णय-सहायता उपकरण — चिकित्सीय निदान या सुरक्षा की गारंटी नहीं।",
    },
    "te": {
        "lang_name": "తెలుగు (Telugu)",
        "nav_dashboard": "డ్యాష్‌బోర్డ్",
        "nav_forecast": "అంచనా",
        "nav_planner": "కార్యాచరణ ప్లానర్",
        "nav_analytics": "నగరాల పోలిక",
        "nav_evaluation": "మోడల్ విశ్లేషణ",
        "nav_reliability": "డేటా & విశ్వసనీయత",
        "nav_about": "పద్ధతి",
        "action_proceed": "తగిన జాగ్రత్తలతో బయటకు వెళ్లండి",
        "action_modify": "సమయం లేదా తీవ్రతను తగ్గించండి",
        "action_indoor": "ఇంటి లోపలి కార్యకలాపాలను ఎంచుకోండి",
        "action_insufficient": "తగినంత నమ్మదగిన సమాచారం లేదు",
        "disclaimer": "పర్యావరణ ప్రమాద నిర్ణయ-సహాయ సాధనం — వైద్య నిర్ధారణ లేదా భద్రతా హామీ కాదు.",
    },
}


def audit_window_feature_contract(
    predictor: Any,
    service_window: str,
    raw_features: Optional[Dict[str, Any]],
    mode: str = "live",
) -> Dict[str, Any]:
    """
    Compare a model bundle's actual trained feature contract against inputs available right now.
    Prevents attaching morning/midday model labels to predictions produced by another model.
    """
    avail_keys = set(k for k, v in (raw_features or {}).items() if v is not None)
    if service_window == "06:00_IST_same_day":
        bundle = getattr(predictor, "v39_0600_bundle", None)
        label = "V3.9_0600_Clean"
        horizon_desc = "Same-day morning forecast (06:00 IST cutoff, zero delayed ERA5)"
    elif service_window == "12:00_IST_intraday":
        bundle = getattr(predictor, "v39_1200_bundle", None)
        label = "V3.9_1200_Clean"
        horizon_desc = "Same-day midday forecast (12:00 IST cutoff, zero delayed ERA5)"
    else:
        bundle = getattr(predictor, "v381_2300_bundle", None)
        label = "V3.8.1_2300_Clean"
        horizon_desc = "Next-day forecast (23:00 IST cutoff, <=22:59 ground hours)"

    if bundle is None:
        return {
            "service_window": service_window,
            "model_label": label,
            "horizon_description": horizon_desc,
            "bundle_loaded": False,
            "execution_status": "unavailable_bundle_missing",
            "status_badge": "Unavailable",
            "expected_features": 0,
            "present_features": 0,
            "coverage_pct": 0.0,
            "missing_critical_groups": ["model_bundle_not_loaded"],
            "note": f"{label} bundle is not loaded in this runtime environment.",
        }

    req_feats = list(bundle.get("feats") or [])
    n_tot = len(req_feats)
    present = sum(1 for c in req_feats if c in avail_keys)
    cov_pct = round(100.0 * present / max(1, n_tot), 1)

    if service_window in ("06:00_IST_same_day", "12:00_IST_intraday"):
        missing_groups = []
        if any("_active_stns" in c or "_station_std" in c for c in req_feats):
            missing_groups.append("multi_station_spatial_spread")
        if any("_hours_valid" in c for c in req_feats):
            missing_groups.append("continuous_hourly_valid_counts")
        if any(c.startswith("morn_") for c in req_feats):
            missing_groups.append("overnight_00_05_ist_ground_kinetics")
        if service_window == "12:00_IST_intraday":
            missing_groups.append("midday_06_11_ist_ground_kinetics")
        exec_status = "research_only_feature_parity_unmet" if cov_pct < 70.0 else "operational"
        return {
            "service_window": service_window,
            "model_label": label,
            "horizon_description": horizon_desc,
            "bundle_loaded": True,
            "zero_delayed_era5": bool(bundle.get("zero_delayed_era5")),
            "execution_status": exec_status,
            "status_badge": "Unavailable for Live Inference" if exec_status != "operational" else "Operational",
            "expected_features": n_tot,
            "present_features": present,
            "coverage_pct": cov_pct,
            "missing_critical_groups": missing_groups,
            "conformal_q90_width": bundle.get("conformal_q90_width"),
            "t_general": bundle.get("t_general"),
            "t_sensitive": bundle.get("t_sensitive"),
            "note": (
                f"{label} requires {n_tot} historical/hourly station-level features "
                f"(currently {present}/{n_tot} = {cov_pct}% available from live snapshot inputs). "
                "Therefore it is NOT executed on live snapshots and is NEVER mislabeled onto next-day predictions."
                if exec_status != "operational"
                else f"{label} feature contract satisfied for inference."
            ),
        }

    # 23:00 IST next-day window: replay runs V3.8.1 directly; live runs RT-Hybrid / Ops-Clean
    exec_status = "operational" if (mode == "replay" and cov_pct >= 50.0) else "operational_via_live_router"
    return {
        "service_window": service_window,
        "model_label": label,
        "horizon_description": horizon_desc,
        "bundle_loaded": True,
        "execution_status": exec_status,
        "status_badge": "Operational (Replay Champion)" if mode == "replay" else "Operational (Live Router)",
        "expected_features": n_tot,
        "present_features": present,
        "coverage_pct": cov_pct,
        "missing_critical_groups": [] if cov_pct >= 50.0 else ["historical_22h_ground_series"],
        "t_general": bundle.get("t_general"),
        "t_sensitive": bundle.get("t_sensitive"),
        "note": (
            "V3.8.1_2300_Clean executes directly on historical replay snapshots."
            if mode == "replay"
            else "Live 23:00/next-day forecasts route to V3.9_RT_Snapshot_Hybrid (fresh OGD CPCB + CAMS/NWP) or V3.8.1_Ops_Clean fallback."
        ),
    }


def build_pollutant_details(
    current_instant: Optional[Dict[str, Any]],
    pollutant_forecasts: Optional[Dict[str, Any]],
    obs_timestamp: Optional[str],
) -> List[Dict[str, Any]]:
    """Build transparent per-pollutant breakdown separating observed vs independently predicted vs scaled."""
    obs_map = (current_instant or {}).get("pollutants") or {}
    pred_map = (pollutant_forecasts or {}).get("concentrations") or {}
    sub_map = (pollutant_forecasts or {}).get("sub_indices") or {}
    status_map = (pollutant_forecasts or {}).get("forecast_status_by_pollutant") or {}

    rows = []
    for pol, meta in POLLUTANT_METADATA.items():
        obs_val = obs_map.get(pol)
        pred_val = pred_map.get(pol)
        si_val = sub_map.get(pol)
        if si_val is None and obs_val is not None:
            raw_si = calc_cpcb_sub_index(pol, float(obs_val))
            si_val = round(float(raw_si), 1) if raw_si is not None else None
        fc_status = status_map.get(pol) or ("estimated_scaled_from_aqi" if pred_val is not None else "unavailable")
        rows.append({
            "pollutant": pol,
            "name": meta["label"],
            "unit": meta["unit"],
            "averaging_rule": meta["avg_rule"],
            "observed_concentration": obs_val,
            "observation_timestamp": obs_timestamp if obs_val is not None else None,
            "predicted_concentration": pred_val,
            "sub_index": si_val,
            "forecast_status": fc_status,
            "forecast_status_label": (
                "Independently predicted (physical residual ML)"
                if fc_status == "independently_predicted"
                else ("Estimated (scaled from AQI — not independently validated)" if fc_status == "estimated_scaled_from_aqi" else "Unavailable")
            ),
            "health_note": meta["health_note"],
        })
    return rows


def compute_lower_risk_time_windows(
    forecast_hourly_aq: Optional[List[Dict[str, Any]]],
    target_date: str,
    forecast_hourly_wx: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Compare Morning (06-11), Afternoon (12-16), and Evening (17-21) IST using strictly
    future Open-Meteo CAMS hourly forecast concentrations (`forecast_hourly_aq`).
    Explicitly flags results as modeled 1h-mean proxies (NOT validated daily CPCB NAQI).
    """
    if not forecast_hourly_aq:
        return {
            "available": False,
            "target_date": target_date,
            "status": "unavailable",
            "reason": "Hourly CAMS forecast data is unavailable in this mode (offline or historical replay). Air Seva never invents hourly curves from daily AQI.",
            "windows": [],
        }

    buckets = [
        ("morning", "Morning (06:00–11:59 IST)", range(6, 12)),
        ("afternoon", "Afternoon (12:00–16:59 IST)", range(12, 17)),
        ("evening", "Evening (17:00–21:59 IST)", range(17, 22)),
    ]
    rows = []
    for key, label, hrs in buckets:
        matched = [h for h in forecast_hourly_aq if h.get("date") == target_date and h.get("hour") in hrs]
        if len(matched) < 3:
            rows.append({
                "key": key,
                "label": label,
                "available": False,
                "hours_count": len(matched),
                "proxy_index": None,
                "pm25_mean": None,
                "pm10_mean": None,
                "o3_mean": None,
                "no2_mean": None,
                "relative_rank": None,
                "note": "Insufficient forecasted hours for this window.",
            })
            continue

        def _mean(col: str):
            vs = [float(x[col]) for x in matched if x.get(col) is not None]
            return round(sum(vs) / len(vs), 1) if vs else None

        pm25, pm10, o3, no2, so2, co = _mean("PM2.5"), _mean("PM10"), _mean("O3"), _mean("NO2"), _mean("SO2"), _mean("CO")
        sub_proxies = {}
        for pol, val in (("PM2.5", pm25), ("PM10", pm10), ("O3", o3), ("NO2", no2), ("SO2", so2), ("CO", co)):
            if val is not None:
                si = calc_cpcb_sub_index(pol, val)
                if si is not None:
                    sub_proxies[pol] = round(float(si), 1)
        proxy_idx = max(sub_proxies.values()) if sub_proxies else None
        dom = max(sub_proxies, key=sub_proxies.get) if sub_proxies else None
        # Attach genuine hourly weather hazard context if supplied (never invented)
        wx_matched = [w for w in (forecast_hourly_wx or []) if w.get("date") == target_date and w.get("hour") in hrs]
        wx_temp = None
        wx_wind = None
        wx_rprob = None
        wx_hazard = None
        wx_cond = None
        if wx_matched:
            ts_w = [float(x["temperature_c"]) for x in wx_matched if x.get("temperature_c") is not None]
            ws_w = [float(x["wind_speed_kmh"]) for x in wx_matched if x.get("wind_speed_kmh") is not None]
            rp_w = [float(x["precipitation_probability_pct"]) for x in wx_matched if x.get("precipitation_probability_pct") is not None]
            wx_temp = round(sum(ts_w) / len(ts_w), 1) if ts_w else None
            wx_wind = round(sum(ws_w) / len(ws_w), 1) if ws_w else None
            wx_rprob = round(max(rp_w), 0) if rp_w else None
            haz_list = [(x.get("condition") or {}).get("hazard") for x in wx_matched if (x.get("condition") or {}).get("hazard")]
            if "thunderstorm" in haz_list:
                wx_hazard = "thunderstorm"
            elif "heavy_rain" in haz_list:
                wx_hazard = "heavy_rain"
            elif haz_list:
                wx_hazard = haz_list[0]
            mid_cond = wx_matched[len(wx_matched) // 2].get("condition") or {}
            wx_cond = mid_cond.get("label") if mid_cond.get("valid") else None
        rows.append({
            "key": key,
            "label": label,
            "available": proxy_idx is not None,
            "hours_count": len(matched),
            "proxy_index": round(proxy_idx, 1) if proxy_idx is not None else None,
            "proxy_category": get_cpcb_category(proxy_idx)["category"] if proxy_idx is not None else None,
            "weather_label": wx_cond,
            "temp_mean_c": wx_temp,
            "wind_mean_kmh": wx_wind,
            "rain_prob_max_pct": wx_rprob,
            "weather_hazard": wx_hazard,
            "dominant_proxy_pollutant": dom,
            "pm25_mean": pm25,
            "pm10_mean": pm10,
            "o3_mean": o3,
            "no2_mean": no2,
            "relative_rank": None,
            "note": "Modeled CAMS hourly average proxy (not a validated daily CPCB NAQI reading).",
        })

    valid = [r for r in rows if r["available"] and r["proxy_index"] is not None]
    if not valid:
        return {
            "available": False,
            "target_date": target_date,
            "status": "unavailable",
            "reason": f"No complete modeled hourly forecast windows were available for {target_date}.",
            "windows": rows,
        }

    ranked = sorted(valid, key=lambda r: r["proxy_index"])
    for idx, r in enumerate(ranked, start=1):
        r["relative_rank"] = idx
    lowest = ranked[0]
    highest = ranked[-1]
    spread = round(float(highest["proxy_index"]) - float(lowest["proxy_index"]), 1)
    return {
        "available": True,
        "target_date": target_date,
        "status": "modeled_hourly_cams_proxy",
        "recommended_window_key": lowest["key"],
        "recommended_window_label": lowest["label"],
        "spread_proxy_points": spread,
        "disclaimer": (
            "Derived from Open-Meteo CAMS gridded hourly forecasts (1h means, NOT 24h/8h daily CPCB NAQI). "
            "Neither morning nor evening is universally safer—afternoon O3 can peak while morning traps PM2.5. "
            "Always treat this as relative modeled guidance, not a safety guarantee."
        ),
        "windows": rows,
    }


def build_unified_forecast(
    *,
    predictor: Any,
    city: str,
    ctx: Dict[str, Any],
    health_profile: str = "healthy_adult",
    activity: str = "general_outdoor",
    duration_minutes: int = 30,
    intensity: Optional[str] = None,
    service_window: str = "23:00_IST_next_day",
    attach_routing_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Canonical Phase 9 unified forecast response shared by ALL pages & APIs.
    """
    mode = ctx.get("mode", "live")
    issued_utc = datetime.now(timezone.utc).isoformat()
    issued_ist = datetime.now(IST_TZ).isoformat(timespec="seconds")

    result = predictor.predict_tomorrow_and_week(
        city=city,
        location_info=ctx["loc_info"],
        raw_features=ctx["features"],
        data_quality=ctx["data_quality"],
        reference_date=ctx["reference_date"],
        data_source=ctx["data_source"],
        latest_observation_timestamp=ctx["latest_timestamp"],
        health_profile=health_profile,
        activity=activity,
        duration_minutes=duration_minutes,
        intensity=intensity,
        live_bundle=ctx.get("live_bundle"),
    )
    if attach_routing_fn is not None:
        result = attach_routing_fn(result, city, ctx, mode)

    cur_inst = ctx.get("current_instant") or {}
    cur_aqi = cur_inst.get("aqi")
    pred_aqi = result.get("predicted_aqi")
    expected_change = round(float(pred_aqi) - float(cur_aqi), 1) if (pred_aqi is not None and cur_aqi is not None) else None

    # Compute consistent General + Sensitive advisories alongside user-selected advisory
    gen_adv = None
    sen_adv = None
    if result.get("available"):
        poll_info = {
            "dominant_pollutant": (result.get("pollutant_forecasts") or {}).get("predicted_dominant_pollutant"),
            "concentrations": (result.get("pollutant_forecasts") or {}).get("concentrations") or {},
            "basis": (result.get("pollutant_forecasts") or {}).get("basis", "model inputs"),
        }
        loc_lbl = f"{city}, {result.get('state') or ''}".strip(", ")
        rel_stat = (result.get("data_quality") or {}).get("reliability_status", "reliable")
        gen_adv = build_personalized_advisory(
            loc_lbl, pred_aqi, result.get("predicted_risk_tier"),
            (result.get("probabilities") or {}).get("high", 0.0) / 100.0,
            result.get("prediction_interval"), poll_info,
            health_profile="healthy_adult", activity=activity, duration_minutes=duration_minutes,
            intensity=intensity, reliability_status=rel_stat,
            alternative_day_info=result.get("alternative_day"),
        )
        sen_adv = build_personalized_advisory(
            loc_lbl, pred_aqi, result.get("predicted_risk_tier"),
            (result.get("probabilities") or {}).get("high", 0.0) / 100.0,
            result.get("prediction_interval"), poll_info,
            health_profile="asthma", activity=activity, duration_minutes=duration_minutes,
            intensity=intensity, reliability_status=rel_stat,
            alternative_day_info=result.get("alternative_day"),
        )

    # Feature availability summary
    dq = result.get("data_quality") or {}
    v39_meta = dq.get("v39_rt_meta") or {}
    feat_avail = v39_meta.get("feature_parity") or {
        "expected_count": len(getattr(predictor, "all_columns", [])),
        "present_count": len([k for k, v in (ctx.get("features") or {}).items() if v is not None]),
        "missing_count": dq.get("missing_features_count"),
    }
    if feat_avail.get("expected_count") and feat_avail.get("coverage_pct") is None:
        feat_avail["coverage_pct"] = round(100.0 * feat_avail["present_count"] / max(1, feat_avail["expected_count"]), 1)

    win_status = {
        "23:00_IST_next_day": audit_window_feature_contract(predictor, "23:00_IST_next_day", ctx.get("features"), mode=mode),
        "06:00_IST_same_day": audit_window_feature_contract(predictor, "06:00_IST_same_day", ctx.get("features"), mode=mode),
        "12:00_IST_intraday": audit_window_feature_contract(predictor, "12:00_IST_intraday", ctx.get("features"), mode=mode),
    }

    provenance = (
        "historical_cpcb_ground_replay"
        if mode == "replay"
        else ("realtime_cpcb_plus_cams_operational" if v39_meta.get("applied") else "cams_nwp_modeled_operational")
    )

    pollutant_details = build_pollutant_details(
        cur_inst,
        result.get("pollutant_forecasts"),
        ctx.get("latest_timestamp"),
    )
    hourly_windows = compute_lower_risk_time_windows(
        (ctx.get("live_bundle") or {}).get("forecast_hourly_aq") if mode == "live" else None,
        result.get("target_date") or "",
        forecast_hourly_wx=(ctx.get("live_bundle") or {}).get("forecast_hourly_wx") if mode == "live" else None,
    )

    requested_mode = "replay" if mode == "replay" else "live"
    effective_mode = "replay" if requested_mode == "replay" else ("live" if result.get("available") else "unavailable")
    mode_explanation = (
        f"Historical CPCB ground replay pinned to {ctx.get('reference_date')} (NOT tomorrow's real-world forecast)."
        if effective_mode == "replay"
        else (
            "Live operational telemetry active (never silently substituted with historical replay)."
            if effective_mode == "live"
            else "Live forecasting telemetry is currently unavailable. AirSeva does NOT silently substitute historical replay as tomorrow's forecast — switch explicitly to Historical Ground Replay to inspect past archive data."
        )
    )

    return {
        **result,
        "requested_mode": requested_mode,
        "effective_mode": effective_mode,
        "is_live_unavailable_fallback": False,
        "mode_explanation": mode_explanation,
        "observation_date": ctx.get("reference_date"),
        "forecast_issued_at": result.get("forecast_issued_at") or issued_utc,
        "forecast_issued_at_ist": ctx.get("forecast_issued_at_ist") or issued_ist,
        "forecast_horizon": "day_plus_1" if service_window == "23:00_IST_next_day" else service_window,
        "service_window": service_window,
        "current_observed_aqi": cur_aqi,
        "expected_aqi_change": expected_change,
        "data_freshness": dq.get("freshness_status"),
        "feature_availability": feat_avail,
        "data_reliability": dq.get("reliability_status"),
        "provenance": provenance,
        "uncertainty_regime_note": (
            "Conformal intervals are frozen at 2024 calibration widths (overall ~82–92% empirical coverage on dev benchmark). "
            "In Severe pollution episodes (>300 AQI), empirical coverage drops to ~59.5–61.7% vs 90% nominal — never treat intervals as guarantees."
        ),
        "general_advisory": gen_adv,
        "sensitive_advisory": sen_adv,
        "pollutant_details": pollutant_details,
        "lower_risk_windows": hourly_windows,
        "service_window_availability": win_status,
        "current_instant": cur_inst,
        "source_label": ctx.get("source_label"),
        "observation_cutoff_ist": ctx.get("observation_cutoff_ist"),
        "completed_hours_today": ctx.get("completed_hours_today"),
        "future_hours_excluded": ctx.get("future_hours_excluded"),
        "cams_daily_outlook": (ctx.get("live_bundle") or {}).get("cams_daily_outlook", {}),
        "recent_trends": ctx.get("daily_aq_series", []),
    }


def _ics_escape(val: str) -> str:
    return (
        str(val or "")
        .replace("\\", "\\\\")
        .replace(";", "\\;")
        .replace(",", "\\,")
        .replace("\r\n", "\\n")
        .replace("\n", "\\n")
    )


def build_activity_ics(
    city: str,
    target_date: str,
    activity_label: str,
    duration_minutes: int,
    recommendation: str,
    action_label: str,
    predicted_aqi: Optional[float],
    model_version: str,
    start_hour_ist: int = 7,
) -> str:
    """Generate RFC-5545 .ics calendar event with a VALARM reminder to recheck live AQI."""
    dt = datetime.strptime(target_date, "%Y-%m-%d")
    dt_start = dt.replace(hour=max(0, min(23, int(start_hour_ist))), minute=0, second=0)
    dt_end = dt_start + timedelta(minutes=max(15, min(720, int(duration_minutes))))
    # Store as IST UTC-offset converted to UTC for universal calendar import
    start_utc = dt_start.replace(tzinfo=IST_TZ).astimezone(timezone.utc)
    end_utc = dt_end.replace(tzinfo=IST_TZ).astimezone(timezone.utc)
    now_utc = datetime.now(timezone.utc)
    uid_raw = f"{city}|{target_date}|{activity_label}|{start_hour_ist}"
    uid = f"{hashlib.sha256(uid_raw.encode('utf-8')).hexdigest()[:16]}@airseva.local"
    aqi_txt = f"{predicted_aqi:.0f} AQI" if predicted_aqi is not None else "Unavailable"
    summary = f"AirSeva: {activity_label} — {city} ({aqi_txt})"
    desc = (
        f"Planned outdoor activity in {city} on {target_date}.\\n"
        f"Recommendation: {action_label} ({recommendation})\\n"
        f"Predicted AQI at export: {aqi_txt} (Model: {model_version})\\n"
        "IMPORTANT: Air quality changes rapidly. Recheck AirSeva live forecast 2 hours before departure. "
        "This is environmental decision support, not medical advice or a guarantee of safety."
    )
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//AirSeva//Outdoor Activity Planner//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        "BEGIN:VEVENT",
        f"UID:{uid}",
        f"DTSTAMP:{now_utc.strftime('%Y%m%dT%H%M%SZ')}",
        f"DTSTART:{start_utc.strftime('%Y%m%dT%H%M%SZ')}",
        f"DTEND:{end_utc.strftime('%Y%m%dT%H%M%SZ')}",
        f"SUMMARY:{_ics_escape(summary)}",
        f"DESCRIPTION:{desc}",
        f"LOCATION:{_ics_escape(city + ', India')}",
        "BEGIN:VALARM",
        "TRIGGER:-PT2H",
        "ACTION:DISPLAY",
        f"DESCRIPTION:{_ics_escape('Recheck AirSeva forecast for ' + city + ' before outdoor activity.')}",
        "END:VALARM",
        "END:VEVENT",
        "END:VCALENDAR",
    ]
    return "\r\n".join(lines) + "\r\n"


def evaluate_watchlist_alerts(
    city_snapshots: Dict[str, Dict[str, Any]],
    health_profile: str = "healthy_adult",
    previous_predictions: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """
    Generate stateless, deduplicatable alerts for user-saved watchlist cities.
    Never stores health profiles on the server.
    """
    prof = HEALTH_PROFILES.get(health_profile, HEALTH_PROFILES["healthy_adult"])
    thresh = 100.0 if prof["risk_sensitivity"] >= 2 else (150.0 if prof["risk_sensitivity"] == 1 else 200.0)
    prev_map = previous_predictions or {}
    alerts: List[Dict[str, Any]] = []

    for city, snap in sorted(city_snapshots.items()):
        if city not in CITY_COORDS:
            continue
        cur_aqi = snap.get("aqi")
        fc = snap.get("forecast") or {}
        pred_aqi = fc.get("predicted_aqi")
        tgt_date = fc.get("target_date") or snap.get("obs_date_ist") or "unknown"
        src = snap.get("source") or "unavailable"
        issued = snap.get("last_update_ist") or "unknown"

        if not snap.get("available"):
            alerts.append({
                "city": city,
                "type": "stale_or_unavailable",
                "severity": "info",
                "dedup_key": f"{city}|stale|{tgt_date}",
                "target_date": tgt_date,
                "source": src,
                "issued_at": issued,
                "message": f"{city}: fresh monitoring data is currently unavailable — verify locally before outdoor exertion.",
            })
            continue

        if cur_aqi is not None and pred_aqi is not None:
            cur_cat = get_cpcb_category(cur_aqi)["category"]
            pred_cat = get_cpcb_category(pred_aqi)["category"]
            delta = float(pred_aqi) - float(cur_aqi)
            if pred_aqi > cur_aqi and pred_cat != cur_cat:
                alerts.append({
                    "city": city,
                    "type": "category_deterioration",
                    "severity": "warning",
                    "dedup_key": f"{city}|cat_up|{tgt_date}|{pred_cat}",
                    "target_date": tgt_date,
                    "source": fc.get("source_tier") or src,
                    "issued_at": issued,
                    "message": f"{city}: forecast deteriorates from {cur_cat} ({cur_aqi:.0f}) to {pred_cat} ({pred_aqi:.0f}) on {tgt_date}.",
                })
            if abs(delta) >= 50.0:
                direction = "jump" if delta > 0 else "drop"
                alerts.append({
                    "city": city,
                    "type": "significant_change",
                    "severity": "warning" if delta > 0 else "info",
                    "dedup_key": f"{city}|delta|{tgt_date}|{direction}",
                    "target_date": tgt_date,
                    "source": fc.get("source_tier") or src,
                    "issued_at": issued,
                    "message": f"{city}: significant {direction} forecast ({delta:+.0f} AQI) toward {pred_aqi:.0f} on {tgt_date}.",
                })

        if pred_aqi is not None and float(pred_aqi) >= thresh:
            alerts.append({
                "city": city,
                "type": "profile_threshold_crossing",
                "severity": "high" if float(pred_aqi) >= 300.0 else "warning",
                "dedup_key": f"{city}|prof|{health_profile}|{tgt_date}",
                "target_date": tgt_date,
                "source": fc.get("source_tier") or src,
                "issued_at": issued,
                "message": f"{city}: predicted {pred_aqi:.0f} AQI crosses your {prof['label']} alert threshold ({thresh:.0f}) for {tgt_date}.",
            })

        if city in prev_map and pred_aqi is not None and abs(float(pred_aqi) - float(prev_map[city])) >= 25.0:
            alerts.append({
                "city": city,
                "type": "forecast_revision",
                "severity": "info",
                "dedup_key": f"{city}|rev|{tgt_date}|{int(round(float(pred_aqi)))}",
                "target_date": tgt_date,
                "source": fc.get("source_tier") or src,
                "issued_at": issued,
                "message": f"{city}: new forecast revision shifted prediction from {prev_map[city]:.0f} to {pred_aqi:.0f} AQI for {tgt_date}.",
            })

    return alerts
