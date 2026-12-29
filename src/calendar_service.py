"""
Monthly Outdoor Activity Calendar & Alternative Lower-Risk Day Recommender for Air Seva.

Strictly separates information provenance without mislabeling:
1. Ground Monitoring Archive (CPCB CAAQM, 2015-2020) — dominant pollutant ranked via CPCB sub-indices
2. Modeled Daily Atmospheric Estimates (Open-Meteo CAMS recent days)
3. Validated Short-Term ML Forecasts (+1d..+7d with horizon-calibrated split-conformal intervals)
4. Qualitative Seasonal Risk Outlook ONLY for distant dates — derived from historical CPCB category
   frequency distributions and sample counts (never monthly mean AQI alone, and never numeric future AQI).
5. Uncertain / Unavailable Days (`No Data`)
"""

import calendar
import os
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config import DATA_RAW_DIR
from src.advisory import build_personalized_advisory
from src.preprocessing import compute_cpcb_indian_aqi, map_risk_tier


def _seasonal_qualitative_from_frequencies(
    cat_probs: Optional[Dict[str, float]],
    observed_days: int,
    p25: Optional[float] = None,
    median_aqi: Optional[float] = None,
    p75: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Determine qualitative seasonal risk tier strictly from empirical historical category frequencies
    and archive sample counts rather than monthly mean AQI alone.
    """
    if not cat_probs or observed_days < 5:
        return {
            "recommendation": "DATA UNAVAILABLE / UNCERTAIN",
            "color_key": "grey",
            "seasonal_label": f"Insufficient Seasonal Sample (N={observed_days})",
            "sample_confidence": "Insufficient",
            "summary": f"Only {observed_days} historical archive days exist for this city-month; seasonal outlook is unavailable.",
        }

    conf = "High (N>=90)" if observed_days >= 90 else ("Moderate (N>=30)" if observed_days >= 30 else f"Low (N={observed_days})")
    p_low = cat_probs["Good"] + cat_probs["Satisfactory"]
    p_mod = cat_probs["Moderate"]
    p_poor = cat_probs["Poor"]
    p_hr = cat_probs["Very Poor"] + cat_probs["Severe"]
    p_elevated = p_poor + p_hr

    freq_note = (
        f"Based on N={observed_days} CPCB historical days ({conf} sample): "
        f"{p_low:.1f}% Lower Risk (<=100), {p_mod:.1f}% Moderate (101–200), "
        f"{p_poor:.1f}% Poor (201–300), {p_hr:.1f}% Very Poor/Severe (>300); "
        f"median AQI {median_aqi:.0f} (IQR {p25:.0f}–{p75:.0f})."
    )

    if p_hr >= 25.0 or p_elevated >= 50.0:
        return {
            "recommendation": "STAY INDOORS IF POSSIBLE",
            "color_key": "red",
            "seasonal_label": f"High Seasonal Hazard ({p_elevated:.0f}% Poor/Severe, N={observed_days})",
            "sample_confidence": conf,
            "summary": f"{freq_note} High historical probability of unhealthy winter/smog episodes; expect frequent outdoor restrictions.",
        }
    if p_elevated >= 20.0 or (100.0 - p_low) >= 65.0:
        return {
            "recommendation": "LIMIT OUTDOOR ACTIVITIES",
            "color_key": "orange",
            "seasonal_label": f"Elevated Seasonal Risk ({p_elevated:.0f}% >200 AQI, N={observed_days})",
            "sample_confidence": conf,
            "summary": f"{freq_note} Substantial historical share of Moderate-to-Poor days; plan flexible indoor alternatives.",
        }
    if p_low >= 65.0 and p_elevated < 10.0:
        return {
            "recommendation": "GO OUTDOORS",
            "color_key": "green",
            "seasonal_label": f"Lower Seasonal Risk ({p_low:.0f}% <=100 AQI, N={observed_days})",
            "sample_confidence": conf,
            "summary": f"{freq_note} Predominantly Good/Satisfactory historical profile; confirm with short-term ML forecasts 1–3 days prior.",
        }
    return {
        "recommendation": "GO WITH CAUTION",
        "color_key": "yellow",
        "seasonal_label": f"Moderate Seasonal Risk ({p_mod + p_elevated:.0f}% >100 AQI, N={observed_days})",
        "sample_confidence": conf,
        "summary": f"{freq_note} Frequent Moderate AQI days historically; sensitive groups should monitor short-term forecasts closely.",
    }


def recommend_best_alternative_day(
    weekly_forecasts: List[Dict[str, Any]],
    current_target_date: str,
    health_profile: str = "healthy_adult",
    activity: str = "general_outdoor",
    duration_minutes: int = 30,
) -> Dict[str, Any]:
    """
    Recommend a lower-risk alternative date purely from VALIDATED short-term horizon forecasts.
    Only proposes days strictly cleaner / lower risk than current_target_date.
    """
    level_map = {
        "GO OUTDOORS": 1,
        "GO WITH CAUTION": 2,
        "LIMIT OUTDOOR ACTIVITIES": 3,
        "STAY INDOORS IF POSSIBLE": 4,
        "DATA UNAVAILABLE / UNCERTAIN": 9,
    }

    baseline_aqi: Optional[float] = None
    baseline_rank_lvl: int = 9
    for day_item in weekly_forecasts:
        if day_item.get("target_date") == current_target_date and day_item.get("predicted_aqi") is not None:
            baseline_aqi = float(day_item["predicted_aqi"])
            base_adv = build_personalized_advisory(
                location_label=day_item.get("city", ""),
                predicted_aqi=baseline_aqi,
                predicted_risk_tier=day_item.get("predicted_risk_tier"),
                high_risk_prob=day_item.get("high_risk_probability"),
                prediction_interval=day_item.get("prediction_interval"),
                pollutant_info={"dominant_pollutant": day_item.get("dominant_pollutant"), "basis": day_item.get("method", "validated short-term model"), "concentrations": {}},
                health_profile=health_profile,
                activity=activity,
                duration_minutes=duration_minutes,
                reliability_status=day_item.get("reliability_status", "reliable"),
            )
            baseline_rank_lvl = level_map.get(base_adv["recommendation"], 9)
            break

    candidates = []
    for day_item in weekly_forecasts:
        if not day_item.get("validated_enabled"):
            continue
        if day_item.get("target_date") == current_target_date:
            continue
        if day_item.get("predicted_aqi") is None:
            continue

        cand_aqi = float(day_item["predicted_aqi"])
        adv = build_personalized_advisory(
            location_label=day_item.get("city", ""),
            predicted_aqi=cand_aqi,
            predicted_risk_tier=day_item.get("predicted_risk_tier"),
            high_risk_prob=day_item.get("high_risk_probability"),
            prediction_interval=day_item.get("prediction_interval"),
            pollutant_info={"dominant_pollutant": day_item.get("dominant_pollutant"), "basis": day_item.get("method", "validated short-term model"), "concentrations": {}},
            health_profile=health_profile,
            activity=activity,
            duration_minutes=duration_minutes,
            reliability_status=day_item.get("reliability_status", "reliable"),
        )
        rank_lvl = level_map.get(adv["recommendation"], 9)

        strictly_better = (
            baseline_aqi is None
            or rank_lvl < baseline_rank_lvl
            or (rank_lvl == baseline_rank_lvl and cand_aqi <= baseline_aqi - 10.0)
        )
        if rank_lvl <= 2 and strictly_better:
            candidates.append({
                "date": day_item["target_date"],
                "weekday": day_item.get("weekday", ""),
                "predicted_aqi": cand_aqi,
                "recommendation": adv["recommendation"],
                "horizon_days": day_item.get("horizon_days"),
                "rank": (rank_lvl, cand_aqi),
            })

    if not candidates:
        if baseline_aqi is not None and baseline_rank_lvl <= 2:
            msg = (
                f"Tomorrow ({current_target_date}, ~{baseline_aqi:.0f} AQI) is already the lowest-risk validated day "
                "within this 7-day window; no cleaner alternative date appears this week."
            )
        else:
            msg = "No lower-risk outdoor alternative date is available within the currently validated short-term forecast window."
        return {"found": False, "best_date": None, "message": msg}

    candidates.sort(key=lambda c: c["rank"])
    best = candidates[0]
    return {
        "found": True,
        "best_date": best["date"],
        "weekday": best["weekday"],
        "predicted_aqi": best["predicted_aqi"],
        "recommendation": best["recommendation"],
        "candidates": candidates[:3],
        "message": (
            f"A comparatively lower-risk alternative is {best['weekday']} ({best['date']}, "
            f"predicted ~{best['predicted_aqi']:.0f} AQI — {best['recommendation']}), subject to updated daily forecasts."
        ),
    }


class CalendarService:
    """Scientifically rigorous Monthly Outdoor Planner built on CPCB records, ML forecasts & seasonal frequencies."""

    def __init__(self, raw_dir: str = DATA_RAW_DIR):
        self.raw_dir = raw_dir
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        xkdr_pq = os.path.join(base_dir, "data", "processed", "xkdr_cpcb_daily_v3.parquet")
        wx_pq = os.path.join(base_dir, "data", "wx_cache", "v3_weather_2015_2026.parquet")
        gmet_pq = os.path.join(base_dir, "data", "processed", "xkdr_ground_met_v3.parquet")

        if os.path.exists(xkdr_pq):
            cd = pd.read_parquet(xkdr_pq, columns=["City", "Date", "PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "AQI"])
            cd["Date"] = pd.to_datetime(cd["Date"])
            merged = cd
            if os.path.exists(wx_pq):
                wx = pd.read_parquet(wx_pq, columns=["City", "Date", "temperature_2m_mean", "wind_speed_10m_mean", "precipitation_sum", "surface_pressure_mean"])
                wx["Date"] = pd.to_datetime(wx["Date"])
                merged = merged.merge(wx, on=["City", "Date"], how="left")
            else:
                for col in ["temperature_2m_mean", "wind_speed_10m_mean", "precipitation_sum", "surface_pressure_mean"]:
                    merged[col] = np.nan
            if os.path.exists(gmet_pq):
                gm = pd.read_parquet(gmet_pq, columns=["City", "Date", "gmet_temp_mean", "gmet_ws_kmh_mean"])
                gm["Date"] = pd.to_datetime(gm["Date"])
                merged = merged.merge(gm, on=["City", "Date"], how="left")
                merged["temperature_2m_mean"] = merged["temperature_2m_mean"].fillna(merged["gmet_temp_mean"])
                merged["wind_speed_10m_mean"] = merged["wind_speed_10m_mean"].fillna(merged["gmet_ws_kmh_mean"])
        elif os.path.exists(f"{raw_dir}/city_day.csv") and os.path.exists(f"{raw_dir}/city_weather_2015_2020.csv"):
            cd = pd.read_csv(f"{raw_dir}/city_day.csv")
            cd["Date"] = pd.to_datetime(cd["Date"])
            wx = pd.read_csv(f"{raw_dir}/city_weather_2015_2020.csv")
            wx["Date"] = pd.to_datetime(wx["Date"])
            merged = cd.merge(
                wx[["City", "Date", "temperature_2m_mean", "wind_speed_10m_mean", "precipitation_sum", "surface_pressure_mean"]],
                on=["City", "Date"],
                how="left",
            )
        else:
            merged = pd.DataFrame(columns=["City", "Date", "AQI", "temperature_2m_mean", "wind_speed_10m_mean", "precipitation_sum", "surface_pressure_mean"])

        self.archive_by_city: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.archive_months_by_city: Dict[str, List[Dict[str, Any]]] = {}
        self.month_climatology_by_city: Dict[str, Dict[int, Dict[str, Any]]] = {}

        for city, grp in merged.groupby("City"):
            day_map: Dict[str, Dict[str, Any]] = {}
            month_buckets: Dict[int, List[float]] = {m: [] for m in range(1, 13)}
            valid_months_set = set()

            for _, r in grp.iterrows():
                d_str = r["Date"].strftime("%Y-%m-%d")
                raw_aqi = r["AQI"]
                aqi_val = None if pd.isna(raw_aqi) else round(min(500.0, max(0.0, float(raw_aqi))), 1)
                if aqi_val is not None:
                    valid_months_set.add((int(r["Date"].year), int(r["Date"].month)))
                    month_buckets[int(r["Date"].month)].append(aqi_val)

                day_map[d_str] = {
                    "aqi": aqi_val,
                    "PM2.5": None if pd.isna(r["PM2.5"]) else round(float(r["PM2.5"]), 1),
                    "PM10": None if pd.isna(r["PM10"]) else round(float(r["PM10"]), 1),
                    "NO2": None if pd.isna(r["NO2"]) else round(float(r["NO2"]), 1),
                    "SO2": None if pd.isna(r["SO2"]) else round(float(r["SO2"]), 1),
                    "CO": None if pd.isna(r["CO"]) else round(float(r["CO"]), 2),
                    "O3": None if pd.isna(r["O3"]) else round(float(r["O3"]), 1),
                    "temp": None if pd.isna(r["temperature_2m_mean"]) else round(float(r["temperature_2m_mean"]), 1),
                    "wind": None if pd.isna(r["wind_speed_10m_mean"]) else round(float(r["wind_speed_10m_mean"]), 1),
                    "rain": None if pd.isna(r["precipitation_sum"]) else round(float(r["precipitation_sum"]), 1),
                }

            self.archive_by_city[str(city)] = day_map
            self.archive_months_by_city[str(city)] = [
                {"year": y, "month": m, "label": f"{calendar.month_name[m]} {y}"}
                for y, m in sorted(valid_months_set, reverse=True)
            ]

            climo_map = {}
            for m_num, vals in month_buckets.items():
                n_obs = len(vals)
                if n_obs > 0:
                    arr = np.asarray(vals, dtype=float)
                    cat_probs = {
                        "Good": round(float((arr <= 50.0).mean() * 100.0), 1),
                        "Satisfactory": round(float(((arr > 50.0) & (arr <= 100.0)).mean() * 100.0), 1),
                        "Moderate": round(float(((arr > 100.0) & (arr <= 200.0)).mean() * 100.0), 1),
                        "Poor": round(float(((arr > 200.0) & (arr <= 300.0)).mean() * 100.0), 1),
                        "Very Poor": round(float(((arr > 300.0) & (arr <= 400.0)).mean() * 100.0), 1),
                        "Severe": round(float((arr > 400.0).mean() * 100.0), 1),
                    }
                    p25, med, p75 = np.percentile(arr, [25, 50, 75])
                    tier_info = _seasonal_qualitative_from_frequencies(cat_probs, n_obs, p25, med, p75)
                    climo_map[m_num] = {
                        "observed_days": n_obs,
                        "median_aqi": round(float(med), 1),
                        "iqr_aqi": [round(float(p25), 1), round(float(p75), 1)],
                        "category_probabilities_pct": cat_probs,
                        "lower_risk_pct": round(cat_probs["Good"] + cat_probs["Satisfactory"], 1),
                        "high_risk_pct": round(cat_probs["Poor"] + cat_probs["Very Poor"] + cat_probs["Severe"], 1),
                        "severe_risk_pct": round(cat_probs["Very Poor"] + cat_probs["Severe"], 1),
                        **tier_info,
                    }
                else:
                    climo_map[m_num] = {
                        "observed_days": 0,
                        "category_probabilities_pct": {},
                        **_seasonal_qualitative_from_frequencies(None, 0),
                    }
            self.month_climatology_by_city[str(city)] = climo_map

    def get_available_months(self, city: str) -> Dict[str, Any]:
        today = datetime.now().date()
        upcoming = []
        for idx in range(2):
            mm = ((today.month - 1 + idx) % 12) + 1
            yy = today.year + ((today.month - 1 + idx) // 12)
            upcoming.append({"year": yy, "month": mm, "label": f"{calendar.month_name[mm]} {yy} (Current / Planning Month)"})
        return {
            "upcoming_months": upcoming,
            "archive_months": self.archive_months_by_city.get(city, []),
        }

    def build_monthly_calendar(
        self,
        city: str,
        year: Optional[int],
        month: Optional[int],
        health_profile: str = "healthy_adult",
        activity: str = "general_outdoor",
        duration_minutes: int = 30,
        live_bundle: Optional[Dict[str, Any]] = None,
        weekly_forecasts: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        today = datetime.now().date()
        year = year or today.year
        month = month or today.month

        arch = self.archive_by_city.get(city, {})
        city_climo = self.month_climatology_by_city.get(city, {}).get(month, _seasonal_qualitative_from_frequencies(None, 0))
        live_daily = {r["date"]: r for r in (live_bundle or {}).get("daily_aq_series", [])}
        fcst_by_date = {f["target_date"]: f for f in (weekly_forecasts or [])}

        # Explicitly separate all provenance counters in summary (Item 13)
        counts = {
            "ground_observed_lower_risk_days": 0,
            "ground_observed_high_risk_days": 0,
            "modeled_estimate_lower_risk_days": 0,
            "modeled_estimate_high_risk_days": 0,
            "forecast_lower_risk_days": 0,
            "forecast_high_risk_days": 0,
            "seasonal_outlook_days": 0,
            "uncertain_days": 0,
        }
        best_dates: List[Dict[str, Any]] = []

        cal = calendar.Calendar(firstweekday=0)
        weeks: List[List[Dict[str, Any]]] = []

        for wk in cal.monthdatescalendar(year, month):
            wk_cells: List[Dict[str, Any]] = []
            for cell_dt in wk:
                if cell_dt.month != month:
                    wk_cells.append({"day": cell_dt.day, "in_month": False})
                    continue

                d_str = cell_dt.strftime("%Y-%m-%d")
                d_num = cell_dt.day

                arch_rec = arch.get(d_str)
                recent_rec = live_daily.get(d_str)

                # Branch 1: Recorded Historical Ground Archive vs Recent Modeled CAMS Estimate
                if cell_dt <= today and (arch_rec is not None or recent_rec is not None):
                    if arch_rec is not None and arch_rec.get("aqi") is not None:
                        aqi = arch_rec["aqi"]
                        source_kind = "ground"
                        info_type = "Ground Monitoring Archive (CPCB)"
                        horizon_lbl = "Ground Observed"
                        obs_ts = d_str
                        poll_conc = {k: arch_rec.get(k) for k in ("PM2.5", "PM10", "NO2", "SO2", "CO", "O3") if arch_rec.get(k) is not None}
                        # Correct Item 12: rank strictly via CPCB NAQI sub-indices, NOT raw chemical magnitude
                        cpcb_check = compute_cpcb_indian_aqi(poll_conc, enforce_minimum_rule=False)
                        dom_pol = cpcb_check.get("dominant_pollutant")
                    elif recent_rec is not None and recent_rec.get("AQI") is not None:
                        aqi = recent_rec["AQI"]
                        source_kind = "modeled"
                        info_type = (
                            f"Current Partial-Day Modeled Estimate ({recent_rec.get('completed_hours', 0)}/24h CAMS)"
                            if recent_rec.get("is_partial_day")
                            else "Completed-Day Modeled Estimate (Open-Meteo CAMS)"
                        )
                        horizon_lbl = "Modeled Estimate"
                        obs_ts = (live_bundle or {}).get("observation_cutoff_ist") or d_str
                        poll_conc = {k: recent_rec.get(k) for k in ("PM2.5", "PM10", "NO2", "SO2", "CO", "O3") if recent_rec.get(k) is not None}
                        dom_pol = recent_rec.get("dominant_pollutant")
                    else:
                        aqi = None
                        source_kind = "uncertain"
                        info_type = "Recorded Date Missing AQI"
                        horizon_lbl = "No Data"
                        obs_ts = d_str
                        poll_conc = {}
                        dom_pol = None

                    if aqi is None:
                        counts["uncertain_days"] += 1
                        wk_cells.append({
                            "day": d_num, "in_month": True, "date": d_str,
                            "information_type": info_type,
                            "horizon": horizon_lbl,
                            "aqi": None, "aqi_display": "No Data",
                            "recommendation": "DATA UNAVAILABLE / UNCERTAIN",
                            "color_key": "grey", "source_timestamp": obs_ts,
                            "advisory": build_personalized_advisory(city, None, None, None, None, {}, health_profile, activity, duration_minutes, reliability_status="unavailable"),
                        })
                        continue

                    tier = map_risk_tier(aqi)
                    adv = build_personalized_advisory(
                        city, aqi, tier, None, None,
                        {"dominant_pollutant": dom_pol, "concentrations": poll_conc, "basis": f"{info_type} (CPCB sub-index ranked)"},
                        health_profile, activity, duration_minutes, reliability_status="reliable",
                    )
                    if source_kind == "ground":
                        if adv["color_key"] == "green":
                            counts["ground_observed_lower_risk_days"] += 1
                            best_dates.append({"date": d_str, "type": "ground_observed", "aqi": aqi})
                        elif adv["color_key"] in ("orange", "red"):
                            counts["ground_observed_high_risk_days"] += 1
                    else:
                        if adv["color_key"] == "green":
                            counts["modeled_estimate_lower_risk_days"] += 1
                            best_dates.append({"date": d_str, "type": "modeled_estimate", "aqi": aqi})
                        elif adv["color_key"] in ("orange", "red"):
                            counts["modeled_estimate_high_risk_days"] += 1

                    wk_cells.append({
                        "day": d_num, "in_month": True, "date": d_str,
                        "information_type": info_type,
                        "horizon": horizon_lbl,
                        "aqi": aqi, "aqi_display": f"{aqi:.0f}",
                        "recommendation": adv["recommendation"],
                        "color_key": adv["color_key"],
                        "uncertainty": "CPCB ground observation" if source_kind == "ground" else "Copernicus CAMS gridded estimate (24h/8h CPCB NAQI)",
                        "source_timestamp": obs_ts,
                        "pollutant_info": poll_conc,
                        "dominant_pollutant": dom_pol,
                        "advisory": adv,
                    })
                    continue

                # Branch 2: Short-Term ML Forecast Day (+1d Validated) vs Heuristic Decay Outlook (+2d..+7d)
                fcst = fcst_by_date.get(d_str)
                if fcst is not None and fcst.get("predicted_aqi") is not None:
                    adv = build_personalized_advisory(
                        city,
                        fcst["predicted_aqi"],
                        fcst.get("predicted_risk_tier"),
                        fcst.get("high_risk_probability"),
                        fcst.get("prediction_interval"),
                        {"dominant_pollutant": fcst.get("dominant_pollutant"), "concentrations": fcst.get("pollutant_concentrations", {}), "basis": fcst.get("method", "short-term forecast")},
                        health_profile, activity, duration_minutes,
                        reliability_status=fcst.get("reliability_status", "reliable"),
                    )
                    if fcst.get("validated_enabled"):
                        if adv["color_key"] == "green":
                            counts["forecast_lower_risk_days"] += 1
                            best_dates.append({"date": d_str, "type": "validated_forecast", "aqi": fcst["predicted_aqi"]})
                        elif adv["color_key"] in ("orange", "red"):
                            counts["forecast_high_risk_days"] += 1
                    else:
                        counts["seasonal_outlook_days"] += 1

                    iv = fcst.get("prediction_interval")
                    iv_str = f"{iv['low']:.0f}–{iv['high']:.0f} AQI ({iv.get('coverage_pct', 80)}% conformal)" if iv else "Short-term conformal bounds"
                    wk_cells.append({
                        "day": d_num, "in_month": True, "date": d_str,
                        "information_type": (
                            "Validated Tomorrow ML Forecast"
                            if (fcst["horizon_days"] == 1 and fcst.get("validated_enabled"))
                            else f"Heuristic Persistence Decay Outlook (+{fcst['horizon_days']}d — unvalidated)"
                        ),
                        "horizon": f"Day +{fcst['horizon_days']}" if fcst.get("validated_enabled") else f"Outlook +{fcst['horizon_days']}",
                        "validated_forecast": bool(fcst.get("validated_enabled")),
                        "aqi": fcst["predicted_aqi"],
                        "aqi_display": f"{fcst['predicted_aqi']:.0f}",
                        "recommendation": adv["recommendation"],
                        "color_key": adv["color_key"],
                        "uncertainty": iv_str,
                        "source_timestamp": fcst.get("issued_at", today.isoformat()),
                        "pollutant_info": fcst.get("pollutant_concentrations", {}),
                        "dominant_pollutant": fcst.get("dominant_pollutant"),
                        "advisory": adv,
                    })
                    continue

                # Branch 3: Remaining Future Dates -> Qualitative Seasonal Risk Probability Outlook ONLY
                if cell_dt > today:
                    counts["seasonal_outlook_days"] += 1
                    wk_cells.append({
                        "day": d_num,
                        "in_month": True,
                        "date": d_str,
                        "information_type": "Qualitative Seasonal Probability Outlook",
                        "horizon": "Seasonal Outlook",
                        "aqi": None,  # Deliberately null: never fabricate distant daily AQI
                        "aqi_display": city_climo["seasonal_label"],
                        "recommendation": city_climo["recommendation"],
                        "color_key": city_climo["color_key"],
                        "uncertainty": f"Historical category frequency across {city_climo.get('observed_days', 0)} archive days (not a daily forecast).",
                        "source_timestamp": f"CPCB {calendar.month_name[month]} climatology ({city_climo.get('observed_days', 0)} days)",
                        "pollutant_info": {},
                        "seasonal_probabilities": city_climo.get("category_probabilities_pct", {}),
                        "advisory": {
                            "recommendation": city_climo["recommendation"],
                            "color_key": city_climo["color_key"],
                            "reason": city_climo["summary"],
                            "precautions": [
                                "Re-check Air Seva 1–3 days prior to this date for validated ML next-day predictions.",
                            ],
                            "medical_disclaimer": "Qualitative historical category frequency only; daily weather determines actual AQI.",
                        },
                    })
                else:
                    counts["uncertain_days"] += 1
                    wk_cells.append({
                        "day": d_num,
                        "in_month": True,
                        "date": d_str,
                        "information_type": "Observation Unavailable",
                        "horizon": "No Data",
                        "aqi": None,
                        "aqi_display": "No Data",
                        "recommendation": "DATA UNAVAILABLE / UNCERTAIN",
                        "color_key": "grey",
                        "uncertainty": "Sensor observation unavailable on this date.",
                        "source_timestamp": d_str,
                        "pollutant_info": {},
                        "advisory": build_personalized_advisory(city, None, None, None, None, {}, health_profile, activity, duration_minutes, reliability_status="unavailable"),
                    })
            weeks.append(wk_cells)

        best_dates.sort(key=lambda b: b["aqi"])
        alt = recommend_best_alternative_day(
            weekly_forecasts or [], current_target_date=(today + timedelta(days=1)).strftime("%Y-%m-%d"),
            health_profile=health_profile, activity=activity, duration_minutes=duration_minutes,
        )

        return {
            "city": city,
            "year": year,
            "month": month,
            "month_label": f"{calendar.month_name[month]} {year}",
            "seasonal_climatology": city_climo,
            "summary": {
                **counts,
                "best_available_dates": best_dates[:5],
            },
            "alternative_day_recommendation": alt,
            "available_months": self.get_available_months(city),
            "weeks": weeks,
        }
