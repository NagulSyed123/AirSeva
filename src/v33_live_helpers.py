"""
AirSeva V3.3 Live Operational Parity Helpers (`23:00 IST` / Live Forecast & `06:00 IST`).

Ensures live Open-Meteo API payloads (`air-quality-api` + `forecast` + NASA FIRMS NRT)
produce 100% causally strict daily features identical in units, diurnal splits, and timestamps
to the V3.3 offline training datasets (`v33_weather_blh`, `v33_cams_dust`, `v33_firms`).
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import Any, Dict, List

import numpy as np

from src.v33_fire_pipeline import fetch_live_firms_features
from src.v34_ctm_fetcher import extract_live_cams_future_forecasts


def _to_float_or_nan(val: Any) -> float:
    if val is None:
        return float("nan")
    try:
        f = float(val)
        return f if np.isfinite(f) else float("nan")
    except Exception:
        return float("nan")


def extract_v33_live_extras(
    city: str,
    aq_json: Dict[str, Any],
    wx_json: Dict[str, Any],
    cutoff_dt_ist: datetime,
    fetch_firms: bool = True,
) -> Dict[str, Any]:
    """
    Extract strictly causal V3.3 telemetry from Open-Meteo JSON payloads + NASA FIRMS NRT:
      1. `hourly_aq`: completed hourly CAMS pollutant records (`<= cutoff_dt_ist`), fixing
         the missing-key parity bug so `*_eve_cams` and `*_aft_cams` populate in live serving.
      2. `daily_cams_dust`: completed daily `cams_dust_*` and `cams_aod_*` metrics.
      3. `daily_blh`: completed daily `blh_mean`, `blh_min`, `blh_max`, `blh_night_mean`,
         `blh_day_mean`, `blh_eve_20_23`, `blh_early_00_05`, `cloud_cover_mean`.
      4. `tomorrow_wx_forecast`: NWP forecast strictly for `(cutoff_dt_ist + 1 day)` (`t+1`),
         matching `historical-forecast-api` archived columns + `fc_t1_blh_*`.
      5. `live_firms`: key-free NASA FIRMS 7d NRT active-fire upwind FRP & radial counts.
    """
    cutoff_naive = cutoff_dt_ist.replace(tzinfo=None)
    today_str = cutoff_naive.strftime("%Y-%m-%d")
    tomorrow_str = (cutoff_naive + timedelta(days=1)).strftime("%Y-%m-%d")

    # 1 & 2. Completed hourly AQ + CAMS Dust & AOD strictly <= cutoff_dt_ist
    aq_h = aq_json.get("hourly", {}) or {}
    aq_times = aq_h.get("time", []) or []
    completed_hourly_aq: List[Dict[str, Any]] = []
    dust_by_date: Dict[str, Dict[str, List[float]]] = {}

    aq_cols = {
        "pm10": aq_h.get("pm10", []) or [],
        "pm2_5": aq_h.get("pm2_5", []) or [],
        "carbon_monoxide": aq_h.get("carbon_monoxide", []) or [],
        "nitrogen_dioxide": aq_h.get("nitrogen_dioxide", []) or [],
        "sulphur_dioxide": aq_h.get("sulphur_dioxide", []) or [],
        "ozone": aq_h.get("ozone", []) or [],
        "dust": aq_h.get("dust", []) or [],
        "aerosol_optical_depth": aq_h.get("aerosol_optical_depth", []) or [],
    }

    for i, ts_str in enumerate(aq_times):
        try:
            dt_naive = datetime.fromisoformat(str(ts_str)[:16])
        except Exception:
            continue
        if dt_naive > cutoff_naive:
            continue
        d_str = str(ts_str)[:10]
        hr = dt_naive.hour
        rec: Dict[str, Any] = {"time": ts_str, "Date": d_str, "hour": hr}
        for k, arr in aq_cols.items():
            rec[k] = _to_float_or_nan(arr[i]) if i < len(arr) else float("nan")
        completed_hourly_aq.append(rec)

        bucket = dust_by_date.setdefault(
            d_str, {"dust": [], "dust_eve": [], "aod": [], "aod_eve": []}
        )
        if np.isfinite(rec["dust"]):
            bucket["dust"].append(rec["dust"])
            if hr in (20, 21, 22, 23):
                bucket["dust_eve"].append(rec["dust"])
        if np.isfinite(rec["aerosol_optical_depth"]):
            bucket["aod"].append(rec["aerosol_optical_depth"])
            if hr in (20, 21, 22, 23):
                bucket["aod_eve"].append(rec["aerosol_optical_depth"])

    daily_cams_dust: List[Dict[str, Any]] = []
    for d_str in sorted(dust_by_date.keys()):
        b = dust_by_date[d_str]
        daily_cams_dust.append(
            {
                "Date": d_str,
                "cams_dust_mean": round(float(np.mean(b["dust"])), 3) if b["dust"] else None,
                "cams_dust_max": round(float(np.max(b["dust"])), 3) if b["dust"] else None,
                "cams_dust_eve": round(float(np.mean(b["dust_eve"])), 3) if b["dust_eve"] else None,
                "cams_aod_mean": round(float(np.mean(b["aod"])), 4) if b["aod"] else None,
                "cams_aod_max": round(float(np.max(b["aod"])), 4) if b["aod"] else None,
                "cams_aod_eve": round(float(np.mean(b["aod_eve"])), 4) if b["aod_eve"] else None,
            }
        )

    # 3 & 4. Weather BLH + Cloud cover (completed <= cutoff) AND tomorrow NWP forecast (Date == tomorrow_str)
    wx_h = wx_json.get("hourly", {}) or {}
    wx_times = wx_h.get("time", []) or []
    wx_vars = {
        "temperature_2m": wx_h.get("temperature_2m", []) or [],
        "relative_humidity_2m": wx_h.get("relative_humidity_2m", []) or [],
        "surface_pressure": wx_h.get("surface_pressure", []) or [],
        "precipitation": wx_h.get("precipitation", []) or [],
        "wind_speed_10m": wx_h.get("wind_speed_10m", []) or [],
        "wind_direction_10m": wx_h.get("wind_direction_10m", []) or [],
        "boundary_layer_height": wx_h.get("boundary_layer_height", []) or [],
        "cloud_cover": wx_h.get("cloud_cover", []) or [],
    }

    blh_by_date: Dict[str, Dict[str, List[float]]] = {}
    t1_bucket: Dict[str, List[float]] = {k: [] for k in wx_vars}
    t1_sub: Dict[str, List[float]] = {k: [] for k in ("ws_12", "ws_18", "t_12", "t_18", "rh_12", "rh_18")}
    t1_blh_night: List[float] = []
    t1_blh_eve: List[float] = []
    latest_wd_deg = 270.0
    wd_samples_today: List[float] = []

    for i, ts_str in enumerate(wx_times):
        try:
            dt_naive = datetime.fromisoformat(str(ts_str)[:16])
        except Exception:
            continue
        d_str = str(ts_str)[:10]
        hr = dt_naive.hour
        blh_v = _to_float_or_nan(wx_vars["boundary_layer_height"][i]) if i < len(wx_vars["boundary_layer_height"]) else float("nan")
        cc_v = _to_float_or_nan(wx_vars["cloud_cover"][i]) if i < len(wx_vars["cloud_cover"]) else float("nan")
        wd_v = _to_float_or_nan(wx_vars["wind_direction_10m"][i]) if i < len(wx_vars["wind_direction_10m"]) else float("nan")

        if dt_naive <= cutoff_naive:
            bb = blh_by_date.setdefault(
                d_str, {"all": [], "night": [], "day": [], "eve": [], "eve22": [], "early": [], "cc": []}
            )
            if np.isfinite(blh_v):
                bb["all"].append(blh_v)
                if hr in (0, 1, 2, 3, 4, 5, 21, 22, 23):
                    bb["night"].append(blh_v)
                if hr in (11, 12, 13, 14, 15, 16):
                    bb["day"].append(blh_v)
                if hr in (20, 21, 22, 23):
                    bb["eve"].append(blh_v)
                if hr in (20, 21, 22):
                    bb["eve22"].append(blh_v)
                if hr in (0, 1, 2, 3, 4, 5):
                    bb["early"].append(blh_v)
            if np.isfinite(cc_v):
                bb["cc"].append(cc_v)
            if d_str == today_str and np.isfinite(wd_v):
                wd_samples_today.append(wd_v)
        elif d_str == tomorrow_str:
            for k, arr in wx_vars.items():
                val = _to_float_or_nan(arr[i]) if i < len(arr) else float("nan")
                if np.isfinite(val):
                    t1_bucket[k].append(val)
            ws_v = _to_float_or_nan(wx_vars["wind_speed_10m"][i]) if i < len(wx_vars["wind_speed_10m"]) else float("nan")
            tp_v = _to_float_or_nan(wx_vars["temperature_2m"][i]) if i < len(wx_vars["temperature_2m"]) else float("nan")
            rh_v = _to_float_or_nan(wx_vars["relative_humidity_2m"][i]) if i < len(wx_vars["relative_humidity_2m"]) else float("nan")
            if 12 <= hr <= 17:
                if np.isfinite(ws_v):
                    t1_sub["ws_12"].append(ws_v)
                if np.isfinite(tp_v):
                    t1_sub["t_12"].append(tp_v)
                if np.isfinite(rh_v):
                    t1_sub["rh_12"].append(rh_v)
            elif 18 <= hr <= 23:
                if np.isfinite(ws_v):
                    t1_sub["ws_18"].append(ws_v)
                if np.isfinite(tp_v):
                    t1_sub["t_18"].append(tp_v)
                if np.isfinite(rh_v):
                    t1_sub["rh_18"].append(rh_v)
            if np.isfinite(blh_v):
                if hr in (0, 1, 2, 3, 4, 5, 21, 22, 23):
                    t1_blh_night.append(blh_v)
                if hr in (20, 21, 22, 23):
                    t1_blh_eve.append(blh_v)

    daily_blh: List[Dict[str, Any]] = []
    for d_str in sorted(blh_by_date.keys()):
        bb = blh_by_date[d_str]
        daily_blh.append(
            {
                "Date": d_str,
                "blh_mean": round(float(np.mean(bb["all"])), 2) if bb["all"] else None,
                "blh_min": round(float(np.min(bb["all"])), 2) if bb["all"] else None,
                "blh_max": round(float(np.max(bb["all"])), 2) if bb["all"] else None,
                "blh_night_mean": round(float(np.mean(bb["night"])), 2) if bb["night"] else None,
                "blh_day_mean": round(float(np.mean(bb["day"])), 2) if bb["day"] else None,
                "blh_eve_20_23": round(float(np.mean(bb["eve"])), 2) if bb["eve"] else None,
                "blh_eve_20_22": round(float(np.mean(bb["eve22"])), 2) if bb["eve22"] else None,
                "blh_early_00_05": round(float(np.mean(bb["early"])), 2) if bb["early"] else None,
                "blh_hours_valid": len(bb["all"]),
                "cloud_cover_mean": round(float(np.mean(bb["cc"])), 2) if bb["cc"] else None,
            }
        )

    def _cirmean_deg(vals: List[float]) -> float:
        if not vals:
            return 270.0
        rad = np.deg2rad(vals)
        ang = np.degrees(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad))))
        return float((ang + 360.0) % 360.0)

    if wd_samples_today:
        latest_wd_deg = _cirmean_deg(wd_samples_today)

    ws_12 = float(np.mean(t1_sub["ws_12"])) if t1_sub["ws_12"] else None
    ws_18 = float(np.mean(t1_sub["ws_18"])) if t1_sub["ws_18"] else None
    tp_12 = float(np.mean(t1_sub["t_12"])) if t1_sub["t_12"] else None
    tp_18 = float(np.mean(t1_sub["t_18"])) if t1_sub["t_18"] else None
    rh_12 = float(np.mean(t1_sub["rh_12"])) if t1_sub["rh_12"] else None
    rh_18 = float(np.mean(t1_sub["rh_18"])) if t1_sub["rh_18"] else None

    tomorrow_wx_forecast: Dict[str, Any] = {
        "target_date": tomorrow_str,
        "fc_t1_temp_mean": round(float(np.mean(t1_bucket["temperature_2m"])), 2) if t1_bucket["temperature_2m"] else None,
        "fc_t1_temp_max": round(float(np.max(t1_bucket["temperature_2m"])), 2) if t1_bucket["temperature_2m"] else None,
        "fc_t1_temp_min": round(float(np.min(t1_bucket["temperature_2m"])), 2) if t1_bucket["temperature_2m"] else None,
        "fc_t1_rh_mean": round(float(np.mean(t1_bucket["relative_humidity_2m"])), 2) if t1_bucket["relative_humidity_2m"] else None,
        "fc_t1_pressure_mean": round(float(np.mean(t1_bucket["surface_pressure"])), 2) if t1_bucket["surface_pressure"] else None,
        "fc_t1_precip_sum": round(float(np.sum(t1_bucket["precipitation"])), 2) if t1_bucket["precipitation"] else None,
        "fc_t1_wind_mean": round(float(np.mean(t1_bucket["wind_speed_10m"])), 2) if t1_bucket["wind_speed_10m"] else None,
        "fc_t1_wind_max": round(float(np.max(t1_bucket["wind_speed_10m"])), 2) if t1_bucket["wind_speed_10m"] else None,
        "fc_t1_wind_dir": round(_cirmean_deg(t1_bucket["wind_direction_10m"]), 1) if t1_bucket["wind_direction_10m"] else None,
        "fc_t1_cloud_mean": round(float(np.mean(t1_bucket["cloud_cover"])), 2) if t1_bucket["cloud_cover"] else None,
        "fc_t1_blh_mean": round(float(np.mean(t1_bucket["boundary_layer_height"])), 2) if t1_bucket["boundary_layer_height"] else None,
        "fc_t1_blh_night_mean": round(float(np.mean(t1_blh_night)), 2) if t1_blh_night else None,
        "fc_t1_blh_eve_20_23": round(float(np.mean(t1_blh_eve)), 2) if t1_blh_eve else None,
        "fc_t1_ws_12_17": round(ws_12, 2) if ws_12 is not None else None,
        "fc_t1_ws_18_23": round(ws_18, 2) if ws_18 is not None else None,
        "fc_t1_temp_12_17": round(tp_12, 2) if tp_12 is not None else None,
        "fc_t1_temp_18_23": round(tp_18, 2) if tp_18 is not None else None,
        "fc_t1_rh_12_17": round(rh_12, 2) if rh_12 is not None else None,
        "fc_t1_rh_18_23": round(rh_18, 2) if rh_18 is not None else None,
        "v38_fc_ws_eve_collapse": round(ws_18 - ws_12, 2) if (ws_18 is not None and ws_12 is not None) else None,
        "v38_fc_temp_eve_drop": round(tp_12 - tp_18, 2) if (tp_12 is not None and tp_18 is not None) else None,
        "v38_fc_rh_eve_rise": round(rh_18 - rh_12, 2) if (rh_18 is not None and rh_12 is not None) else None,
    }

    # Multi-day daily NWP forecast (target_date t+1..t+3) cleanly separated by date
    nwp_by_date: Dict[str, Dict[str, List[float]]] = {}
    for i, ts_str in enumerate(wx_times):
        try:
            dt_naive = datetime.fromisoformat(str(ts_str)[:16])
        except Exception:
            continue
        if dt_naive <= cutoff_naive:
            continue
        d_str = str(ts_str)[:10]
        nb = nwp_by_date.setdefault(d_str, {k: [] for k in wx_vars})
        for k, arr in wx_vars.items():
            val = _to_float_or_nan(arr[i]) if i < len(arr) else float("nan")
            if np.isfinite(val):
                nb[k].append(val)

    nwp_daily_outlook: Dict[str, Dict[str, Any]] = {}
    for d_str, nb in sorted(nwp_by_date.items()):
        nwp_daily_outlook[d_str] = {
            "fc_temp_mean": round(float(np.mean(nb["temperature_2m"])), 2) if nb["temperature_2m"] else None,
            "fc_rh_mean": round(float(np.mean(nb["relative_humidity_2m"])), 2) if nb["relative_humidity_2m"] else None,
            "fc_pressure_mean": round(float(np.mean(nb["surface_pressure"])), 2) if nb["surface_pressure"] else None,
            "fc_precip_sum": round(float(np.sum(nb["precipitation"])), 2) if nb["precipitation"] else None,
            "fc_wind_mean": round(float(np.mean(nb["wind_speed_10m"])), 2) if nb["wind_speed_10m"] else None,
            "fc_wind_dir": round(_cirmean_deg(nb["wind_direction_10m"]), 1) if nb["wind_direction_10m"] else None,
            "fc_cloud_mean": round(float(np.mean(nb["cloud_cover"])), 2) if nb["cloud_cover"] else None,
            "fc_blh_mean": round(float(np.mean(nb["boundary_layer_height"])), 2) if nb["boundary_layer_height"] else None,
        }

    # 5. Live NASA FIRMS active fire features (strictly fail-safe; skip remote network inside mocked pytest runs)
    live_firms: Dict[str, Any] = {}
    if fetch_firms and not os.environ.get("PYTEST_CURRENT_TEST"):
        try:
            live_firms = fetch_live_firms_features(
                city=city,
                target_date=today_str,
                wind_dir_deg=latest_wd_deg,
                lookback_days=3,
            )
        except Exception:
            live_firms = {
                "fire_upwind_frp": 0.0,
                "fire_frp_350km": 0.0,
                "fire_cnt_150km": 0.0,
                "fire_upwind_frp_roll3": 0.0,
                "fire_log_upwind_frp": 0.0,
            }

    cams_daily_outlook = extract_live_cams_future_forecasts(aq_json, cutoff_dt_ist)

    return {
        "hourly_aq": completed_hourly_aq,
        "daily_cams_dust": daily_cams_dust,
        "daily_blh": daily_blh,
        "tomorrow_wx_forecast": tomorrow_wx_forecast,
        "nwp_daily_outlook": nwp_daily_outlook,
        "cams_daily_outlook": cams_daily_outlook,
        "live_firms": live_firms,
    }
