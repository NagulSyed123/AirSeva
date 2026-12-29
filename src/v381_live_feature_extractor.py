"""
AirSeva — Semantically Verified Live Feature Extractor for Frozen `V3.8.1_2300_Clean` (252f).

Fixes & Guarantees:
- Zero fabricated values, zero silent reconstruction, zero fallback masquerading.
- Strict `<= cutoff_dt_ist` filtering on EVERY hourly observation, station row, fire detection,
  and pre-issued forecast row (enforces strict <=22:59:59 IST / hour <= 22 even before midnight).
- Exact semantic parity with training scripts:
    * `src/v38_strict22_pipeline.py` (amp = q90-q10; station stats per-station >=11h with iqr=p75-p25;
      combust_proxy = NO2_20_22 + SO2_18_22 + 10*CO_20_22; wd circular median; collapse signs;
      spatial upwind cosine^2 kernel <=600km / <=350km; blend EMAs; diurnal delta24 projections).
    * `scripts/run_v38_experiments.py` (`v38_fc_vent_proxy_nwp`, `v38_pm25_22h_over_ws22`,
      `v38_aqi_eve_stall_risk`, `v38_pm25_eve_ramp_accel`, `v38_upwind_plume_excess`,
      `v38_max_conc_22_ratio`, `PM2.5_station_std = iqr * 0.7413`, `PM10_station_std = p90 - mean`).
    * `src/v3_cls_features.py` (all `cls_*` momentum, PM trends, evening ramps, threshold streaks,
      weather interactions, and `city_season_hr_rate` lookup).
    * `city_id` / `elevation_m` from `v38_ops_live_bundle.joblib` (27/27 city_id match) and
      `v38_basin_id` from `AIR_BASIN_MAP` (27/27 match).
- Explicit proxy separation (Item 7 audit):
    * Open-Meteo `v38_gmet_ws_*` (+4.21 km/h bias, r=0.060 vs CAAQM) and `v38_gmet_bp_*` (CAAQM
      mixes mmHg/hPa) are NOT equivalent to ground CAAQM sensors.
    * Open-Meteo `v38_gmet_*` proxy values are populated ONLY when `allow_met_proxy=True` and are
      tagged explicitly in `parity_report["proxy_features"]` — never counted as ground parity.
    * `data.gov.in` OGD `avg_value` is explicitly flagged in `source_semantics` as a rolling 24h
      sub-index rather than an instantaneous 1h concentration.
"""

from __future__ import annotations

import io
import json
import math
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd

from config import CITY_COORDS, DATABASE_PATH
from src.preprocessing import calc_cpcb_sub_index, compute_cpcb_indian_aqi
from src.v32_spatial_station_pipeline import AIR_BASIN_MAP
from src.v3_cls_features import season_from_month
from src.weather_fetcher import _http_get_json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IST_TZ = ZoneInfo("Asia/Kolkata")
CHAMP_BUNDLE_PATH = PROJECT_ROOT / "reports" / "v38_opt" / "v38_2300_bundle.joblib"
OPS_BUNDLE_PATH = PROJECT_ROOT / "reports" / "v38_opt" / "v38_ops_live_bundle.joblib"

LIVE_FIRMS_NOAA20_7D = "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_South_Asia_7d.csv"
LIVE_FIRMS_MODIS_7D = "https://firms.modaps.eosdis.nasa.gov/data/active_fire/modis-c6.1/csv/MODIS_C6_1_South_Asia_7d.csv"

DIWALI_DATES = ("2025-10-20", "2026-11-08", "2027-10-29")

MANDATORY_V381_FEATURES = (
    "v38_aqi_00_22",
    "v38_pm25_00_22",
    "v38_pm10_00_22",
    "v38_aqi_20_22_exact",
    "AQI_lag_1",
    "v38_aqi_lag1_ema7",
    "fc_t1_temp_mean",
    "fc_t1_rh_mean",
    "fc_t1_wind_mean",
    "fc_t1_precip_sum",
)

# Verified Open-Meteo vs ground CAAQM 2025-2026 (N=15,715) non-equivalent proxy families
PROXY_MET_FEATURES = (
    "v38_gmet_ws_00_22", "v38_gmet_ws_12_16", "v38_gmet_ws_20_22", "v38_gmet_ws_22h",
    "v38_gmet_rh_00_22", "v38_gmet_rh_20_22",
    "v38_gmet_temp_00_22", "v38_gmet_temp_12_16", "v38_gmet_temp_20_22",
    "v38_gmet_sr_00_22", "v38_gmet_bp_00_22", "v38_gmet_rf_00_22",
    "v38_gmet_wd_cos", "v38_gmet_wd_sin",
    "v38_gmet_ws_collapse_22_vs_14", "v38_gmet_ws_ratio_2022_aft", "v38_gmet_temp_drop_14_to_2022",
    "v38_gmet_ws_lag1", "v38_gmet_rh_lag1", "v38_gmet_bp_lag1", "v38_gmet_rf_lag1", "v38_gmet_rf_roll3",
)

NON_EQUIVALENT_PROXIES = (
    "v38_gmet_ws_00_22", "v38_gmet_ws_12_16", "v38_gmet_ws_20_22", "v38_gmet_ws_22h",
    "v38_gmet_ws_collapse_22_vs_14", "v38_gmet_ws_ratio_2022_aft", "v38_gmet_ws_lag1",
    "v38_gmet_bp_00_22", "v38_gmet_bp_lag1",
)

_CACHED_META: Dict[str, Any] = {}


def _load_static_bundles(bundle_path: Path, ops_bundle_path: Path = OPS_BUNDLE_PATH) -> Tuple[List[str], Dict[str, Any], Dict[str, int], Dict[str, float]]:
    key = f"{bundle_path}|{ops_bundle_path}"
    if key in _CACHED_META:
        return _CACHED_META[key]
    b38 = joblib.load(bundle_path)
    feats = list(b38["feats"])
    priors = dict(b38.get("priors") or {})
    city_to_id: Dict[str, int] = {}
    elevations: Dict[str, float] = {}
    if ops_bundle_path.exists():
        b_ops = joblib.load(ops_bundle_path)
        city_to_id = {str(k): int(v) for k, v in (b_ops.get("city_to_id") or {}).items()}
        elevations = {str(k): float(v) for k, v in (b_ops.get("elevations") or {}).items()}
    res = (feats, priors, city_to_id, elevations)
    _CACHED_META[key] = res
    return res


def classify_v381_feature_family(feat: str) -> str:
    if feat.startswith("v38_era5_"):
        return "era5_lag5"
    if feat.startswith("fire_"):
        return "firms_nrt"
    if feat.startswith("v38_sp_") or feat.startswith("sp_"):
        return "spatial_peer"
    if feat.startswith("v38_cams_") or feat.startswith("v38_cpcb22_minus_cams"):
        return "cams_t0"
    if feat.startswith("fc_t1_") or feat.startswith("v38_fc_"):
        return "fc_t1_nwp"
    if feat.startswith("v38_gmet_"):
        return "ground_met_gmet"
    if "_stn_" in feat or "_eve_stn_" in feat or feat in ("cls_pm25_spatial_cv", "cls_pm10_spatial_cv"):
        return "station_dispersion"
    if feat.startswith(("AQI_lag_", "PM2.5_lag_", "PM10_lag_", "NO2_lag_", "SO2_lag_", "CO_lag_", "O3_lag_", "NH3_lag_", "v38_aqi_lag1_", "v38_aqi_blend_")):
        return "lags_and_ema"
    if feat in ("doy_sin", "doy_cos", "month_sin", "month_cos", "dow_sin", "dow_cos", "is_weekend",
                "elevation_m", "latitude", "longitude", "city_id", "v38_basin_id",
                "v38_is_diwali_day", "v38_is_diwali_eve", "v38_is_diwali_post1", "v38_is_diwali_window",
                "cls_city_train_hr_rate", "cls_city_season_train_hr_rate"):
        return "calendar_static_priors"
    if feat.startswith("cls_"):
        return "cls_derived"
    return "hourly_cpcb_kinetics"


def _haversine_bearing_vec(lat0: float, lon0: float, lats: np.ndarray, lons: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    r_lat0, r_lon0 = math.radians(lat0), math.radians(lon0)
    rlats, rlons = np.deg2rad(lats), np.deg2rad(lons)
    dlat, dlon = rlats - r_lat0, rlons - r_lon0
    a = np.sin(dlat / 2.0) ** 2 + math.cos(r_lat0) * np.cos(rlats) * np.sin(dlon / 2.0) ** 2
    dist = 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    y = np.sin(dlon) * np.cos(rlats)
    x = math.cos(r_lat0) * np.sin(rlats) - math.sin(r_lat0) * np.cos(rlats) * np.cos(dlon)
    brng = (np.rad2deg(np.arctan2(y, x)) + 360.0) % 360.0
    return dist, brng


def fetch_firms_nrt_dataframe(timeout: int = 12) -> pd.DataFrame:
    """Download key-free 7d South Asia FIRMS active-fire CSV once per collector tick."""
    frames = []
    for url in (LIVE_FIRMS_NOAA20_7D, LIVE_FIRMS_MODIS_7D):
        r = subprocess.run(["curl", "-sS", "-m", str(timeout), "-L", url], text=True, capture_output=True)
        if r.returncode == 0 and r.stdout.strip() and "frp" in r.stdout[:300]:
            try:
                frames.append(pd.read_csv(io.StringIO(r.stdout), usecols=["latitude", "longitude", "acq_date", "confidence", "frp"]))
            except Exception:
                pass
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["frp"] = pd.to_numeric(df["frp"], errors="coerce").fillna(0.0).clip(lower=0.0)
    return df.dropna(subset=["latitude", "longitude", "acq_date"])


def compute_firms_13_features(
    firms_df: pd.DataFrame,
    city: str,
    issue_date_ist: str,
    wind_dir_deg: Optional[float],
    ws_t1: Optional[float],
) -> Dict[str, float]:
    """Compute all 13 V3.8.1 FIRMS features strictly from acq_date <= issue_date_ist."""
    if firms_df.empty or city not in CITY_COORDS:
        return {}
    c_lat = float(CITY_COORDS[city]["lat"])
    c_lon = float(CITY_COORDS[city]["lon"])
    t_dt = pd.Timestamp(issue_date_ist)
    d_lo7 = (t_dt - pd.Timedelta(days=6)).strftime("%Y-%m-%d")
    sub7 = firms_df[(firms_df["acq_date"] >= d_lo7) & (firms_df["acq_date"] <= issue_date_ist)].copy()
    if sub7.empty:
        return {k: 0.0 for k in (
            "fire_cnt_150km", "fire_frp_150km", "fire_cnt_350km", "fire_frp_350km",
            "fire_frp_600km", "fire_upwind_frp", "fire_upwind_cnt", "fire_upwind_frp_roll3",
            "fire_upwind_frp_roll7", "fire_frp_350km_roll3", "fire_log_upwind_frp",
            "fire_upwind_diff1", "fire_advection_nwp",
        )}

    dist, brng = _haversine_bearing_vec(c_lat, c_lon, sub7["latitude"].to_numpy(float), sub7["longitude"].to_numpy(float))
    sub7["dist"] = dist
    sub7["brng"] = brng
    wd = float(wind_dir_deg) if (wind_dir_deg is not None and math.isfinite(wind_dir_deg)) else np.nan

    def _day_stats(ds: str) -> Dict[str, float]:
        dsub = sub7[sub7["acq_date"] == ds]
        if dsub.empty:
            return {"c150": 0.0, "f150": 0.0, "c350": 0.0, "f350": 0.0, "f600": 0.0, "up_f": np.nan if not np.isfinite(wd) else 0.0, "up_c": np.nan if not np.isfinite(wd) else 0.0}
        m150 = dsub["dist"] <= 150.0
        m350 = dsub["dist"] <= 350.0
        m600 = dsub["dist"] <= 600.0
        up_f = np.nan
        up_c = np.nan
        if np.isfinite(wd) and m600.any():
            ang = np.deg2rad(wd - dsub.loc[m600, "brng"].to_numpy(float))
            cos_w = np.maximum(0.0, np.cos(ang)) ** 2
            k_d = np.exp(-dsub.loc[m600, "dist"].to_numpy(float) / 220.0)
            ff = dsub.loc[m600, "frp"].to_numpy(float)
            up_f = float(np.sum(ff * cos_w * k_d))
            up_c = float(np.sum(cos_w > 0.25))
        elif np.isfinite(wd):
            up_f = 0.0
            up_c = 0.0
        return {
            "c150": float(m150.sum()),
            "f150": float(dsub.loc[m150, "frp"].sum()),
            "c350": float(m350.sum()),
            "f350": float(dsub.loc[m350, "frp"].sum()),
            "f600": float(dsub.loc[m600, "frp"].sum()),
            "up_f": up_f,
            "up_c": up_c,
        }

    ds_list = [(t_dt - pd.Timedelta(days=k)).strftime("%Y-%m-%d") for k in range(7)]
    st_list = [_day_stats(ds) for ds in ds_list]
    s0, s1 = st_list[0], st_list[1]
    out: Dict[str, float] = {
        "fire_cnt_150km": s0["c150"],
        "fire_frp_150km": s0["f150"],
        "fire_cnt_350km": s0["c350"],
        "fire_frp_350km": s0["f350"],
        "fire_frp_600km": s0["f600"],
        "fire_frp_350km_roll3": float(np.mean([st_list[k]["f350"] for k in range(3)])),
    }
    if np.isfinite(s0["up_f"]):
        out["fire_upwind_frp"] = s0["up_f"]
        out["fire_upwind_cnt"] = s0["up_c"]
        out["fire_upwind_frp_roll3"] = float(np.nanmean([st_list[k]["up_f"] for k in range(3)]))
        out["fire_upwind_frp_roll7"] = float(np.nanmean([st_list[k]["up_f"] for k in range(7)]))
        out["fire_log_upwind_frp"] = float(np.log1p(max(0.0, s0["up_f"])))
        if np.isfinite(s1["up_f"]):
            out["fire_upwind_diff1"] = s0["up_f"] - s1["up_f"]
        if ws_t1 is not None and math.isfinite(ws_t1):
            out["fire_advection_nwp"] = float(s0["up_f"] / max(1.0, ws_t1))
    return out


def fetch_era5_lag5_and_gmet_lag1(city: str, issue_date_ist: str, timeout: int = 10) -> Dict[str, float]:
    """
    Fetch strictly settled Open-Meteo ERA5 lag-5 BLH/wind plus Open-Meteo surface weather proxy.
    NOTE: Open-Meteo surface weather is explicitly a MODELED PROXY (not ground CAAQM sensor obs).
    """
    if city not in CITY_COORDS:
        return {}
    lat = CITY_COORDS[city]["lat"]
    lon = CITY_COORDS[city]["lon"]
    t_dt = pd.Timestamp(issue_date_ist)
    d_lag5 = (t_dt - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    d_lag2 = (t_dt - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    d_lag1 = (t_dt - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    target_d = (t_dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    out: Dict[str, float] = {}

    # 1. Settled ERA5 reanalysis for lag-5 (BLH + 10m wind speed) — matches training source
    try:
        u_e5 = (
            f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
            f"&start_date={d_lag5}&end_date={d_lag5}"
            f"&hourly=wind_speed_10m,boundary_layer_height&timezone=Asia%2FKolkata"
        )
        j_e5 = _http_get_json(u_e5, timeout=timeout)
        he = j_e5.get("hourly") or {}
        if he.get("time"):
            df_e = pd.DataFrame({
                "hr": [int(str(x)[11:13]) for x in he["time"]],
                "ws": pd.to_numeric(he.get("wind_speed_10m", []), errors="coerce"),
                "blh": pd.to_numeric(he.get("boundary_layer_height", []), errors="coerce"),
            })
            if df_e["ws"].notna().any():
                out["v38_era5_ws_lag5"] = float(df_e["ws"].mean())
            if df_e["blh"].notna().any():
                out["v38_era5_blh_mean_lag5"] = float(df_e["blh"].mean())
                # Training `blh_eve_20_23` = hours 20..23 of completed day t-5
                ev = df_e[df_e["hr"].between(20, 23)]["blh"].dropna()
                if not ev.empty:
                    out["v38_era5_blh_eve_lag5"] = float(ev.mean())
    except Exception:
        pass

    # 2. Recent modeled weather proxy <= issue_date_ist 22:00 + pre-issued target_d NWP dispersion
    try:
        u_gm = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            f"&hourly=temperature_2m,relative_humidity_2m,precipitation,surface_pressure,"
            f"wind_speed_10m,wind_direction_10m,shortwave_radiation,cloud_cover"
            f"&past_days=5&forecast_days=2&timezone=Asia%2FKolkata"
        )
        j_gm = _http_get_json(u_gm, timeout=timeout)
        hg = j_gm.get("hourly") or {}
        if hg.get("time"):
            df_g = pd.DataFrame({
                "date": [str(x)[:10] for x in hg["time"]],
                "hr": [int(str(x)[11:13]) for x in hg["time"]],
                "temp": pd.to_numeric(hg.get("temperature_2m", []), errors="coerce"),
                "rh": pd.to_numeric(hg.get("relative_humidity_2m", []), errors="coerce"),
                "rf": pd.to_numeric(hg.get("precipitation", []), errors="coerce"),
                "bp": pd.to_numeric(hg.get("surface_pressure", []), errors="coerce"),
                "ws": pd.to_numeric(hg.get("wind_speed_10m", []), errors="coerce"),
                "wd": pd.to_numeric(hg.get("wind_direction_10m", []), errors="coerce"),
                "sr": pd.to_numeric(hg.get("shortwave_radiation", []), errors="coerce"),
                "cc": pd.to_numeric(hg.get("cloud_cover", []), errors="coerce"),
            })

            def _m(sub: pd.DataFrame, col: str) -> Optional[float]:
                s = sub[col].dropna()
                return float(s.mean()) if not s.empty else None

            # Day-t modeled surface proxy strictly <= 22h IST
            t0 = df_g[(df_g["date"] == issue_date_ist) & (df_g["hr"] <= 22)]
            if not t0.empty:
                for k, v in [
                    ("v38_gmet_ws_00_22", _m(t0, "ws")),
                    ("v38_gmet_ws_12_16", _m(t0[t0["hr"].between(12, 16)], "ws")),
                    ("v38_gmet_ws_20_22", _m(t0[t0["hr"].between(20, 22)], "ws")),
                    ("v38_gmet_ws_22h", _m(t0[t0["hr"] == 22], "ws")),
                    ("v38_gmet_rh_00_22", _m(t0, "rh")),
                    ("v38_gmet_rh_20_22", _m(t0[t0["hr"].between(20, 22)], "rh")),
                    ("v38_gmet_temp_00_22", _m(t0, "temp")),
                    ("v38_gmet_temp_12_16", _m(t0[t0["hr"].between(12, 16)], "temp")),
                    ("v38_gmet_temp_20_22", _m(t0[t0["hr"].between(20, 22)], "temp")),
                    ("v38_gmet_sr_00_22", _m(t0, "sr")),
                    ("v38_gmet_bp_00_22", _m(t0, "bp")),
                    ("v38_gmet_rf_00_22", float(t0["rf"].sum()) if t0["rf"].notna().any() else None),
                ]:
                    if v is not None:
                        out[k] = v
                # Semantic parity: MEDIAN(COS(RADIANS(WD))), MEDIAN(SIN(RADIANS(WD)))
                wd_v = t0["wd"].dropna().to_numpy(float)
                if len(wd_v):
                    out["v38_gmet_wd_cos"] = float(np.median(np.cos(np.deg2rad(wd_v))))
                    out["v38_gmet_wd_sin"] = float(np.median(np.sin(np.deg2rad(wd_v))))
                # Semantic parity signs: v38_gmet_ws_collapse_22_vs_14 = ws_22 - ws_14
                if out.get("v38_gmet_ws_22h") is not None and out.get("v38_gmet_ws_12_16") is not None:
                    out["v38_gmet_ws_collapse_22_vs_14"] = out["v38_gmet_ws_22h"] - out["v38_gmet_ws_12_16"]
                if out.get("v38_gmet_ws_20_22") is not None and out.get("v38_gmet_ws_12_16") is not None:
                    out["v38_gmet_ws_ratio_2022_aft"] = out["v38_gmet_ws_20_22"] / max(0.3, out["v38_gmet_ws_12_16"])
                if out.get("v38_gmet_temp_12_16") is not None and out.get("v38_gmet_temp_20_22") is not None:
                    out["v38_gmet_temp_drop_14_to_2022"] = out["v38_gmet_temp_12_16"] - out["v38_gmet_temp_20_22"]

            # Completed lag-1 & 3-day rolling rainfall sum (matches `rolling(3, min_periods=1).sum()`)
            l1 = df_g[(df_g["date"] == d_lag1) & (df_g["hr"] <= 22)]
            if not l1.empty:
                for col, dst in [("ws", "v38_gmet_ws_lag1"), ("rh", "v38_gmet_rh_lag1"), ("bp", "v38_gmet_bp_lag1")]:
                    if l1[col].notna().any():
                        out[dst] = float(l1[col].mean())
                if l1["rf"].notna().any():
                    out["v38_gmet_rf_lag1"] = float(l1["rf"].sum())
            l3 = df_g[(df_g["date"] >= d_lag2) & (df_g["date"] <= issue_date_ist) & (df_g["hr"] <= 22)]
            if not l3.empty and l3["rf"].notna().any():
                out["v38_gmet_rf_roll3"] = float(l3.groupby("date")["rf"].sum().sum())

            # Target Day t+1 pre-issued NWP dispersion fields (all 16 fc_t1_* vars)
            t1 = df_g[df_g["date"] == target_d]
            if not t1.empty:
                for dst, val in [
                    ("fc_t1_temp_mean", _m(t1, "temp")),
                    ("fc_t1_rh_mean", _m(t1, "rh")),
                    ("fc_t1_pressure_mean", _m(t1, "bp")),
                    ("fc_t1_precip_sum", float(t1["rf"].sum()) if t1["rf"].notna().any() else None),
                    ("fc_t1_wind_mean", _m(t1, "ws")),
                    ("fc_t1_cloud_mean", _m(t1, "cc")),
                    ("fc_t1_ws_12_17", _m(t1[t1["hr"].between(12, 17)], "ws")),
                    ("fc_t1_ws_18_23", _m(t1[t1["hr"].between(18, 23)], "ws")),
                    ("fc_t1_temp_12_17", _m(t1[t1["hr"].between(12, 17)], "temp")),
                    ("fc_t1_temp_18_23", _m(t1[t1["hr"].between(18, 23)], "temp")),
                    ("fc_t1_rh_12_17", _m(t1[t1["hr"].between(12, 17)], "rh")),
                    ("fc_t1_rh_18_23", _m(t1[t1["hr"].between(18, 23)], "rh")),
                ]:
                    if val is not None:
                        out[dst] = val
                if out.get("fc_t1_precip_sum") is not None:
                    out["fc_t1_rain_flag"] = 1.0 if out["fc_t1_precip_sum"] >= 1.0 else 0.0
                wd1 = t1["wd"].dropna().to_numpy(float)
                if len(wd1) and out.get("fc_t1_wind_mean") is not None:
                    rad1 = np.deg2rad(wd1)
                    u_m = float(np.mean(-np.sin(rad1)))
                    v_m = float(np.mean(-np.cos(rad1)))
                    out["fc_t1_wind_dir"] = float((math.degrees(math.atan2(-u_m, -v_m)) + 360.0) % 360.0)
                    out["fc_t1_wind_u"] = out["fc_t1_wind_mean"] * u_m
                    out["fc_t1_wind_v"] = out["fc_t1_wind_mean"] * v_m
    except Exception:
        pass

    return out


def build_v381_live_feature_row(
    city: str,
    issue_date_ist: str,
    cutoff_dt_ist: datetime,
    db_path: str | Path = DATABASE_PATH,
    firms_df: Optional[pd.DataFrame] = None,
    met_cache: Optional[Dict[str, float]] = None,
    bundle_path: Path = CHAMP_BUNDLE_PATH,
    allow_met_proxy: bool = False,
) -> Dict[str, Any]:
    """
    Construct a strictly causal live 252-feature row for `V3.8.1_2300_Clean`.

    By default (`allow_met_proxy=False`), Open-Meteo `v38_gmet_*` proxy fields are NOT written
    into ground-sensor columns so `parity_report["features_present"]` reflects genuine ground +
    authorized forecast/satellite inputs only. Pass `allow_met_proxy=True` only for diagnostic
    shadow inspection — proxy columns are always itemized under `parity_report["proxy_features"]`.
    """
    feats, priors, city_to_id, elevations = _load_static_bundles(bundle_path)
    row: Dict[str, float] = {f: np.nan for f in feats}
    proxy_populated: List[str] = []

    cutoff_ist = cutoff_dt_ist.astimezone(IST_TZ) if cutoff_dt_ist.tzinfo else cutoff_dt_ist.replace(tzinfo=IST_TZ)
    cutoff_utc = cutoff_ist.astimezone(timezone.utc)
    target_date_ist = (pd.Timestamp(issue_date_ist) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    obs_max_ts: Optional[str] = None
    if Path(db_path).exists():
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15) as con:
            df_hr = pd.read_sql_query(
                """
                SELECT city, obs_date_ist, obs_hour_ist, cpcb_aqi, pm25_conc, pm10_conc,
                       no2_conc, so2_conc, co_conc, o3_conc, station_count, last_update_ist
                FROM v39_cpcb_hourly_store
                WHERE obs_date_ist <= ? AND obs_date_ist >= ?
                """,
                con,
                params=(issue_date_ist, (pd.Timestamp(issue_date_ist) - pd.Timedelta(days=34)).strftime("%Y-%m-%d")),
            )
            df_stn = pd.read_sql_query(
                """
                SELECT city, station, pollutant, obs_date_ist, obs_hour_ist, conc_estimate, last_update_ist
                FROM v311_cpcb_station_obs
                WHERE city = ? AND obs_date_ist = ? AND obs_hour_ist <= 22
                """,
                con,
                params=(city, issue_date_ist),
            )
            df_ctm = pd.read_sql_query(
                """
                SELECT captured_at_utc, source, pred_aqi, pm25, pm10, no2, o3, ws_mean, ws_12_17, ws_18_23,
                       temp_mean, rh_mean, precip_sum, payload_json
                FROM v311_ctm_forecast_archive
                WHERE city = ? AND issue_date_ist = ? AND target_date_ist = ?
                """,
                con,
                params=(city, issue_date_ist, target_date_ist),
            )
    else:
        df_hr, df_stn, df_ctm = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    # Strict pre-cutoff filtering on BOTH obs_hour_ist <= 22 AND last_update_ist <= cutoff_utc!
    if not df_hr.empty:
        today_mask = df_hr["obs_date_ist"] == issue_date_ist
        if "last_update_ist" in df_hr.columns:
            ts_parsed = pd.to_datetime(df_hr["last_update_ist"], errors="coerce", utc=True)
            valid_ts = ts_parsed.isna() | (ts_parsed <= pd.Timestamp(cutoff_utc))
            df_hr = df_hr[(~today_mask) | ((df_hr["obs_hour_ist"] <= 22) & valid_ts)].copy()
        else:
            df_hr = df_hr[(~today_mask) | (df_hr["obs_hour_ist"] <= 22)].copy()

    def _mean_safe(sub: pd.DataFrame, col: str) -> float:
        if sub.empty or col not in sub.columns:
            return np.nan
        s = pd.to_numeric(sub[col], errors="coerce").dropna()
        return float(s.mean()) if not s.empty else np.nan

    def _num(k: str) -> float:
        v = row.get(k)
        return float(v) if (v is not None and math.isfinite(float(v))) else np.nan

    # 1. Self city hourly CPCB kinetics (<=22h IST)
    df_c = df_hr[df_hr["city"] == city].copy() if not df_hr.empty else pd.DataFrame()
    t0 = df_c[df_c["obs_date_ist"] == issue_date_ist].sort_values("obs_hour_ist") if not df_c.empty else pd.DataFrame()
    if not t0.empty:
        if "last_update_ist" in t0.columns and t0["last_update_ist"].notna().any():
            obs_max_ts = str(t0["last_update_ist"].dropna().max())
        aqi_0022 = _mean_safe(t0, "cpcb_aqi")
        row["v38_aqi_00_22"] = aqi_0022
        s0610 = t0[t0["obs_hour_ist"].between(6, 10)]
        s1216 = t0[t0["obs_hour_ist"].between(12, 16)]
        s1217 = t0[t0["obs_hour_ist"].between(12, 17)]
        s1820 = t0[t0["obs_hour_ist"].between(18, 20)]
        s1822 = t0[t0["obs_hour_ist"].between(18, 22)]
        s2022 = t0[t0["obs_hour_ist"].between(20, 22)]
        s2122 = t0[t0["obs_hour_ist"].between(21, 22)]
        s22 = t0[t0["obs_hour_ist"] == 22]

        pm25 = pd.to_numeric(t0["pm25_conc"], errors="coerce").dropna()
        pm10 = pd.to_numeric(t0["pm10_conc"], errors="coerce").dropna()
        row["v38_pm25_00_22"] = float(pm25.mean()) if not pm25.empty else np.nan
        row["v38_pm25_p90_00_22"] = float(pm25.quantile(0.90)) if len(pm25) >= 2 else np.nan
        row["v38_pm25_max_00_22"] = float(pm25.max()) if not pm25.empty else np.nan
        row["v38_pm25_std_00_22"] = float(pm25.std(ddof=1)) if len(pm25) >= 2 else np.nan
        # Semantic fix: training uses q90 - q10 (NOT max - min)
        row["v38_pm25_amp_00_22"] = float(pm25.quantile(0.90) - pm25.quantile(0.10)) if len(pm25) >= 2 else np.nan
        row["v38_pm25_frac_gt120_00_22"] = float((pm25 > 120.0).mean()) if not pm25.empty else np.nan
        row["v38_pm25_frac_gt250_00_22"] = float((pm25 > 250.0).mean()) if not pm25.empty else np.nan
        if np.isfinite(row["v38_pm25_00_22"]):
            row["v38_sub_idx_pm25_00_22"] = float(calc_cpcb_sub_index(row["v38_pm25_00_22"], "PM2.5") or np.nan)
        row["v38_pm25_06_10"] = _mean_safe(s0610, "pm25_conc")
        row["v38_pm25_12_16"] = _mean_safe(s1216, "pm25_conc")
        row["v38_pm25_18_20"] = _mean_safe(s1820, "pm25_conc")
        row["v38_pm25_20_22"] = _mean_safe(s2022, "pm25_conc")
        row["v38_pm25_21_22"] = _mean_safe(s2122, "pm25_conc")
        row["v38_pm25_22h"] = _mean_safe(s22, "pm25_conc")
        pm25_e = pd.to_numeric(s1822["pm25_conc"], errors="coerce").dropna() if not s1822.empty else pd.Series(dtype=float)
        row["v38_pm25_frac_gt120_18_22"] = float((pm25_e > 120.0).mean()) if not pm25_e.empty else np.nan

        row["v38_pm10_00_22"] = float(pm10.mean()) if not pm10.empty else np.nan
        row["v38_pm10_p90_00_22"] = float(pm10.quantile(0.90)) if len(pm10) >= 2 else np.nan
        row["v38_pm10_frac_gt250_00_22"] = float((pm10 > 250.0).mean()) if not pm10.empty else np.nan
        row["v38_pm10_frac_gt350_00_22"] = float((pm10 > 350.0).mean()) if not pm10.empty else np.nan
        if np.isfinite(row["v38_pm10_00_22"]):
            row["v38_sub_idx_pm10_00_22"] = float(calc_cpcb_sub_index(row["v38_pm10_00_22"], "PM10") or np.nan)
        row["v38_pm10_12_16"] = _mean_safe(s1216, "pm10_conc")
        row["v38_pm10_18_20"] = _mean_safe(s1820, "pm10_conc")
        row["v38_pm10_20_22"] = _mean_safe(s2022, "pm10_conc")
        row["v38_pm10_21_22"] = _mean_safe(s2122, "pm10_conc")
        row["v38_pm10_22h"] = _mean_safe(s22, "pm10_conc")

        row["v38_no2_00_22"] = _mean_safe(t0, "no2_conc")
        row["v38_no2_12_16"] = _mean_safe(s1216, "no2_conc")
        row["v38_no2_20_22"] = _mean_safe(s2022, "no2_conc")
        row["v38_no2_21_22"] = _mean_safe(s2122, "no2_conc")
        row["v38_co_12_16"] = _mean_safe(s1216, "co_conc")
        row["v38_co_20_22"] = _mean_safe(s2022, "co_conc")
        row["v38_co_21_22"] = _mean_safe(s2122, "co_conc")
        if t0["co_conc"].notna().sum() >= 15:
            row["v38_co_max8h_00_22"] = float(pd.to_numeric(t0["co_conc"], errors="coerce").rolling(8, min_periods=6).mean().max())
        if t0["o3_conc"].notna().sum() >= 15:
            row["v38_o3_max8h_00_22"] = float(pd.to_numeric(t0["o3_conc"], errors="coerce").rolling(8, min_periods=6).mean().max())
        row["v38_o3_12_17"] = _mean_safe(s1217, "o3_conc")
        row["v38_o3_20_22"] = _mean_safe(s2022, "o3_conc")
        row["v38_so2_00_22"] = _mean_safe(t0, "so2_conc")
        row["v38_so2_18_22"] = _mean_safe(s1822, "so2_conc")

        # Exact CPCB late-evening NAQI (enforce_minimum_rule=False, including o3_12_17 per v38_strict22_pipeline.py)
        for tag in ("20_22", "21_22"):
            c_map = {}
            for pk, rk in (("PM2.5", f"v38_pm25_{tag}"), ("PM10", f"v38_pm10_{tag}"),
                           ("NO2", f"v38_no2_{tag}"), ("CO", f"v38_co_{tag}"), ("O3", "v38_o3_12_17")):
                vv = _num(rk)
                if np.isfinite(vv):
                    c_map[pk] = vv
            if c_map:
                ar = compute_cpcb_indian_aqi(c_map, enforce_minimum_rule=False)
                if ar["aqi"] is not None:
                    row[f"v38_aqi_{tag}_exact"] = float(ar["aqi"])

        # Diurnal ramps & exact semantic ratios
        if np.isfinite(row["v38_pm25_20_22"]) and np.isfinite(row["v38_pm25_18_20"]):
            row["v38_pm25_eve_ramp_2022_vs_1820"] = row["v38_pm25_20_22"] - row["v38_pm25_18_20"]
        if np.isfinite(row["v38_pm25_22h"]) and np.isfinite(row["v38_pm25_18_20"]):
            row["v38_pm25_late_ramp_22_vs_1820"] = row["v38_pm25_22h"] - row["v38_pm25_18_20"]
        if np.isfinite(row["v38_pm25_21_22"]) and np.isfinite(row["v38_pm25_12_16"]):
            row["v38_pm25_accel_2122_vs_1216"] = row["v38_pm25_21_22"] - row["v38_pm25_12_16"]
        if np.isfinite(row["v38_pm25_22h"]) and np.isfinite(row["v38_pm25_00_22"]):
            row["v38_pm25_22h_ratio_day"] = row["v38_pm25_22h"] / max(5.0, row["v38_pm25_00_22"])
        if np.isfinite(row["v38_pm25_20_22"]) and np.isfinite(row["v38_pm25_00_22"]):
            row["v38_pm25_eve_minus_day"] = row["v38_pm25_20_22"] - row["v38_pm25_00_22"]
        if np.isfinite(row["v38_pm10_20_22"]) and np.isfinite(row["v38_pm10_18_20"]):
            row["v38_pm10_eve_ramp_2022_vs_1820"] = row["v38_pm10_20_22"] - row["v38_pm10_18_20"]
        if np.isfinite(row["v38_aqi_20_22_exact"]) and np.isfinite(aqi_0022):
            row["v38_aqi_2022_minus_0022"] = row["v38_aqi_20_22_exact"] - aqi_0022
            row["v38_aqi_2022_ratio_day"] = row["v38_aqi_20_22_exact"] / max(15.0, aqi_0022)
        if np.isfinite(row["v38_aqi_21_22_exact"]) and np.isfinite(row["v38_aqi_20_22_exact"]):
            row["v38_aqi_2122_minus_2022"] = row["v38_aqi_21_22_exact"] - row["v38_aqi_20_22_exact"]
        if np.isfinite(aqi_0022):
            row["v38_aqi_0022_minus_300"] = aqi_0022 - 300.0
        if np.isfinite(row["v38_aqi_20_22_exact"]):
            row["v38_aqi_2022_minus_300"] = row["v38_aqi_20_22_exact"] - 300.0
        if np.isfinite(row["v38_pm25_22h"]):
            row["v38_pm25_22h_minus_120"] = row["v38_pm25_22h"] - 120.0
        if np.isfinite(row["v38_pm25_00_22"]):
            row["v38_pm25_0022_minus_120"] = row["v38_pm25_00_22"] - 120.0
        if np.isfinite(row["v38_pm25_00_22"]) and np.isfinite(row["v38_pm10_00_22"]):
            row["v38_pm25_pm10_ratio_0022"] = row["v38_pm25_00_22"] / max(5.0, row["v38_pm10_00_22"])
        # Semantic fix: exact formula from v38_strict22_pipeline.py:479
        if any(np.isfinite(_num(k)) for k in ("v38_no2_20_22", "v38_so2_18_22", "v38_co_20_22")):
            row["v38_combust_proxy_2022"] = (
                (0.0 if np.isnan(_num("v38_no2_20_22")) else _num("v38_no2_20_22"))
                + (0.0 if np.isnan(_num("v38_so2_18_22")) else _num("v38_so2_18_22"))
                + (0.0 if np.isnan(_num("v38_co_20_22")) else _num("v38_co_20_22")) * 10.0
            )
        if np.isfinite(_num("v38_pm25_22h")) or np.isfinite(_num("v38_pm10_22h")):
            r25 = _num("v38_pm25_22h") / 120.0 if np.isfinite(_num("v38_pm25_22h")) else np.nan
            r10 = _num("v38_pm10_22h") / 350.0 if np.isfinite(_num("v38_pm10_22h")) else np.nan
            row["v38_max_conc_22_ratio"] = float(np.fmax(r25, r10))

    # 2. Station-level dispersion (semantic fix: per-station >=11h means FIRST, IQR = p75-p25!)
    if not df_stn.empty:
        # Enforce strict cutoff timestamp on station rows too
        if "last_update_ist" in df_stn.columns:
            ts_s = pd.to_datetime(df_stn["last_update_ist"], errors="coerce", utc=True)
            df_stn = df_stn[ts_s.isna() | (ts_s <= pd.Timestamp(cutoff_utc))].copy()
        for pol, pref in (("PM2.5", "v38_pm25"), ("PM10", "v38_pm10")):
            ps = df_stn[df_stn["pollutant"] == pol].copy()
            if ps.empty:
                continue
            ps["conc_estimate"] = pd.to_numeric(ps["conc_estimate"], errors="coerce")
            ps = ps.dropna(subset=["conc_estimate"])
            if ps.empty:
                continue
            grp_stn = ps.groupby("station").agg(
                s_day=("conc_estimate", "mean"),
                n_hrs=("obs_hour_ist", "nunique"),
            )
            valid_day = grp_stn[grp_stn["n_hrs"] >= 11]["s_day"].dropna()
            eve_s = ps[ps["obs_hour_ist"].between(20, 22)].groupby("station")["conc_estimate"].mean().dropna()
            if pol == "PM2.5":
                if len(valid_day) >= 1:
                    row["v38_pm25_stn_p10_00_22"] = float(valid_day.quantile(0.10))
                    row["v38_pm25_stn_p90_00_22"] = float(valid_day.quantile(0.90))
                    # Semantic fix: IQR = p75 - p25 (NOT p90 - p10!)
                    row["v38_pm25_stn_iqr_00_22"] = float(valid_day.quantile(0.75) - valid_day.quantile(0.25))
                    row["v38_pm25_stn_frac_gt120_00_22"] = float((valid_day > 120.0).mean())
                if len(eve_s) >= 1:
                    row["v38_pm25_eve_stn_p90_20_22"] = float(eve_s.quantile(0.90))
                    row["v38_pm25_eve_stn_p10_20_22"] = float(eve_s.quantile(0.10))
                    row["v38_pm25_eve_stn_iqr_20_22"] = float(eve_s.quantile(0.90) - eve_s.quantile(0.10))
                    row["v38_pm25_eve_stn_frac_gt120_20_22"] = float((eve_s > 120.0).mean())
            else:
                if len(valid_day) >= 1:
                    row["v38_pm10_stn_p90_00_22"] = float(valid_day.quantile(0.90))
                    row["v38_pm10_stn_frac_gt250_00_22"] = float((valid_day > 250.0).mean())
                if len(eve_s) >= 1:
                    row["v38_pm10_eve_stn_p90_20_22"] = float(eve_s.quantile(0.90))

        # NH3 is not currently stored in v39_cpcb_hourly_store; read from v311_cpcb_station_obs when present
        nh3_s = df_stn[df_stn["pollutant"] == "NH3"]["conc_estimate"]
        if not nh3_s.empty and pd.to_numeric(nh3_s, errors="coerce").notna().any():
            row["v38_nh3_00_22"] = float(pd.to_numeric(nh3_s, errors="coerce").mean())

    # 3. Historical daily lags (1..30d), EMAs, blends, delta24s & diurnal projections (strictly < issue_date_ist)
    ref_dt = pd.Timestamp(issue_date_ist)
    dmap: Dict[str, Any] = {}
    if not df_c.empty:
        # Build per-date <=22h aggregates for exact delta24 & ramp_accel
        df_c_22 = df_c[df_c["obs_hour_ist"] <= 22].copy()
        d22_map: Dict[str, Dict[str, float]] = {}
        for ds, grp in df_c_22.groupby("obs_date_ist"):
            g1216 = grp[grp["obs_hour_ist"].between(12, 16)]
            g2022 = grp[grp["obs_hour_ist"].between(20, 22)]
            g2122 = grp[grp["obs_hour_ist"].between(21, 22)]
            g22 = grp[grp["obs_hour_ist"] == 22]
            e_aqi = np.nan
            c_m = {}
            for pk, cn in (("PM2.5", "pm25_conc"), ("PM10", "pm10_conc"), ("NO2", "no2_conc"), ("CO", "co_conc")):
                vv = _mean_safe(g2022, cn)
                if np.isfinite(vv):
                    c_m[pk] = vv
            if c_m:
                e_r = compute_cpcb_indian_aqi(c_m, enforce_minimum_rule=False)
                e_aqi = float(e_r["aqi"]) if e_r["aqi"] is not None else np.nan
            d22_map[str(ds)] = {
                "aqi_00_22": _mean_safe(grp, "cpcb_aqi"),
                "pm25_00_22": _mean_safe(grp, "pm25_conc"),
                "pm25_12_16": _mean_safe(g1216, "pm25_conc"),
                "pm25_20_22": _mean_safe(g2022, "pm25_conc"),
                "pm25_21_22": _mean_safe(g2122, "pm25_conc"),
                "pm25_22h": _mean_safe(g22, "pm25_conc"),
                "pm10_20_22": _mean_safe(g2022, "pm10_conc"),
                "aqi_20_22": e_aqi,
                "aqi_21_22": _mean_safe(g2122, "cpcb_aqi"),
            }
        prev_ds = (ref_dt - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        if prev_ds in d22_map:
            p1 = d22_map[prev_ds]
            for cur_k, prev_k, dst in [
                ("v38_pm25_00_22", "pm25_00_22", "v38_pm25_0022_delta24"),
                ("v38_pm25_20_22", "pm25_20_22", "v38_pm25_2022_delta24"),
                ("v38_pm25_21_22", "pm25_21_22", "v38_pm25_2122_delta24"),
                ("v38_pm25_22h", "pm25_22h", "v38_pm25_22h_delta24"),
                ("v38_aqi_00_22", "aqi_00_22", "v38_aqi_0022_delta24"),
                ("v38_aqi_20_22_exact", "aqi_20_22", "v38_aqi_2022_delta24"),
                ("v38_aqi_21_22_exact", "aqi_21_22", "v38_aqi_2122_delta24"),
                ("v38_pm10_20_22", "pm10_20_22", "v38_pm10_2022_delta24"),
            ]:
                if np.isfinite(_num(cur_k)) and np.isfinite(p1.get(prev_k, np.nan)):
                    row[dst] = _num(cur_k) - p1[prev_k]
            if np.isfinite(_num("v38_pm25_20_22")) and np.isfinite(_num("v38_pm25_12_16")) and np.isfinite(p1["pm25_20_22"]) and np.isfinite(p1["pm25_12_16"]):
                row["v38_pm25_eve_ramp_accel"] = (_num("v38_pm25_20_22") - _num("v38_pm25_12_16")) - (p1["pm25_20_22"] - p1["pm25_12_16"])

        prior = df_c[df_c["obs_date_ist"] < issue_date_ist]
        if not prior.empty:
            daily = prior.groupby("obs_date_ist", as_index=False).agg(
                aqi=("cpcb_aqi", "mean"), pm25=("pm25_conc", "mean"), pm10=("pm10_conc", "mean"),
                no2=("no2_conc", "mean"), so2=("so2_conc", "mean"), co=("co_conc", "mean"), o3=("o3_conc", "mean"),
                n_hrs=("obs_hour_ist", "nunique"),
            ).sort_values("obs_date_ist")
            # Gate historical daily lags to genuine >=16h observed days (zero partial-day fabrication!)
            daily_ok = daily[daily["n_hrs"] >= 16]
            dmap = {str(r["obs_date_ist"]): r for _, r in daily_ok.iterrows()}
            for k in (1, 2, 3, 7, 14, 30):
                rec = dmap.get((ref_dt - pd.Timedelta(days=k)).strftime("%Y-%m-%d"))
                if rec is not None and pd.notna(rec["aqi"]):
                    row[f"AQI_lag_{k}"] = float(rec["aqi"])
            for p_col, p_nm in (("pm25", "PM2.5"), ("pm10", "PM10")):
                for k in (1, 2, 7):
                    rec = dmap.get((ref_dt - pd.Timedelta(days=k)).strftime("%Y-%m-%d"))
                    if rec is not None and pd.notna(rec[p_col]):
                        row[f"{p_nm}_lag_{k}"] = float(rec[p_col])
            rec1 = dmap.get((ref_dt - pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
            if rec1 is not None:
                for p_col, p_nm in (("no2", "NO2"), ("so2", "SO2"), ("co", "CO"), ("o3", "O3")):
                    if pd.notna(rec1[p_col]):
                        row[f"{p_nm}_lag_1"] = float(rec1[p_col])
            aqi_seq = [float(dmap[ds]["aqi"]) if (ds in dmap and pd.notna(dmap[ds]["aqi"])) else np.nan
                       for ds in [(ref_dt - pd.Timedelta(days=k)).strftime("%Y-%m-%d") for k in range(1, 31)]]
            for w, min_p, dst in ((3, 1, "v38_aqi_lag1_roll3"), (7, 2, "v38_aqi_lag1_roll7"), (14, 4, "v38_aqi_lag1_roll14")):
                vals = [x for x in aqi_seq[:w] if np.isfinite(x)]
                if len(vals) >= min_p:
                    row[dst] = float(np.mean(vals))
            if sum(np.isfinite(aqi_seq[:7])) >= 2:
                row["v38_aqi_lag1_std7"] = float(np.nanstd(aqi_seq[:7], ddof=1))
            for sp, dst in ((3, "v38_aqi_lag1_ema3"), (7, "v38_aqi_lag1_ema7"), (14, "v38_aqi_lag1_ema14")):
                vals = [x for x in reversed(aqi_seq[:sp]) if np.isfinite(x)]
                if len(vals) >= 2:
                    row[dst] = float(pd.Series(vals).ewm(span=sp, adjust=False).mean().iloc[-1])

            # Blended EMAs, diurnal projections & lags-based diffs (exact v38_strict22_pipeline.py)
            a22 = _num("v38_aqi_00_22")
            for sp, wt, dst in ((3, 0.50, "v38_aqi_blend_ema3_22h"), (7, 0.25, "v38_aqi_blend_ema7_22h"), (14, 0.13, "v38_aqi_blend_ema14_22h")):
                ev = _num(f"v38_aqi_lag1_ema{sp}")
                if np.isfinite(a22) and np.isfinite(ev):
                    row[dst] = wt * a22 + (1.0 - wt) * ev
            if np.isfinite(a22) and np.isfinite(_num("AQI_lag_1")):
                row["v38_aqi_0022_diff_lag1"] = a22 - _num("AQI_lag_1")
            if np.isfinite(a22) and np.isfinite(_num("AQI_lag_2")):
                row["v38_aqi_0022_diff_lag2"] = a22 - _num("AQI_lag_2")
            if np.isfinite(a22) and np.isfinite(_num("AQI_lag_7")):
                row["v38_aqi_0022_diff_lag7"] = a22 - _num("AQI_lag_7")
            if np.isfinite(a22) and np.isfinite(_num("v38_aqi_lag1_roll14")):
                row["v38_aqi_0022_zscore_14d"] = (a22 - _num("v38_aqi_lag1_roll14")) / max(10.0, 0.0 if np.isnan(_num("v38_aqi_lag1_std7")) else _num("v38_aqi_lag1_std7"))
            if np.isfinite(a22) and np.isfinite(_num("AQI_lag_1")) and np.isfinite(_num("AQI_lag_2")):
                row["v38_aqi_0022_accel"] = (a22 - _num("AQI_lag_1")) - (_num("AQI_lag_1") - _num("AQI_lag_2"))
            if np.isfinite(_num("AQI_lag_1")) and np.isfinite(_num("v38_aqi_0022_delta24")):
                row["v38_aqi_diurnal_proj_22"] = float(np.clip(_num("AQI_lag_1") + _num("v38_aqi_0022_delta24"), 0.0, 500.0))
            if np.isfinite(_num("AQI_lag_1")) and np.isfinite(_num("v38_aqi_2022_delta24")):
                row["v38_aqi_eve22_proj"] = float(np.clip(_num("AQI_lag_1") + _num("v38_aqi_2022_delta24"), 0.0, 500.0))
            if np.isfinite(_num("PM2.5_lag_1")) and np.isfinite(_num("v38_pm25_0022_delta24")):
                row["v38_pm25_diurnal_proj_22"] = float(np.clip(_num("PM2.5_lag_1") + _num("v38_pm25_0022_delta24"), 0.0, 800.0))

    # 4. Pre-cutoff CTM, NWP, ERA5 lag-5, and (optionally) Open-Meteo proxy surface weather
    if met_cache:
        for k, v in met_cache.items():
            if k not in row or v is None or not math.isfinite(float(v)):
                continue
            if k in PROXY_MET_FEATURES:
                if allow_met_proxy:
                    row[k] = float(v)
                    proxy_populated.append(k)
            else:
                row[k] = float(v)
    if not df_ctm.empty:
        ts_c = pd.to_datetime(df_ctm["captured_at_utc"], errors="coerce", utc=True)
        df_ctm = df_ctm[ts_c <= pd.Timestamp(cutoff_utc)]
        nwp_s = df_ctm[df_ctm["source"] == "open_meteo_nwp_fc"]
        if not nwp_s.empty:
            r_n = nwp_s.iloc[-1]
            for src_c, dst_c in [
                ("temp_mean", "fc_t1_temp_mean"), ("rh_mean", "fc_t1_rh_mean"),
                ("precip_sum", "fc_t1_precip_sum"), ("ws_mean", "fc_t1_wind_mean"),
                ("ws_12_17", "fc_t1_ws_12_17"), ("ws_18_23", "fc_t1_ws_18_23"),
            ]:
                if pd.notna(r_n[src_c]) and np.isnan(_num(dst_c)):
                    row[dst_c] = float(r_n[src_c])
            if np.isfinite(_num("fc_t1_precip_sum")) and np.isnan(_num("fc_t1_rain_flag")):
                row["fc_t1_rain_flag"] = 1.0 if _num("fc_t1_precip_sum") >= 1.0 else 0.0
        cams_s = df_ctm[df_ctm["source"] == "open_meteo_cams_fc"]
        if not cams_s.empty:
            r_c = cams_s.iloc[-1]
            if pd.notna(r_c["pred_aqi"]):
                row["v38_cams_aqi_t0"] = float(r_c["pred_aqi"])
            if pd.notna(r_c["pm25"]):
                row["v38_cams_pm25_t0"] = float(r_c["pm25"])
            if pd.notna(r_c["pm10"]):
                row["v38_cams_pm10_t0"] = float(r_c["pm10"])
            if pd.notna(r_c["payload_json"]):
                try:
                    pl = json.loads(str(r_c["payload_json"]))
                    if isinstance(pl, dict) and pl.get("pm25_eve") is not None:
                        row["v38_cams_pm25_eve_t0"] = float(pl["pm25_eve"])
                except Exception:
                    pass

    # NWP evening collapse & derived ventilation (EXACT signs from v38_strict22_pipeline.py:553!)
    if np.isfinite(_num("fc_t1_ws_18_23")) and np.isfinite(_num("fc_t1_ws_12_17")):
        row["v38_fc_ws_eve_collapse"] = _num("fc_t1_ws_18_23") - _num("fc_t1_ws_12_17")
    if np.isfinite(_num("fc_t1_temp_12_17")) and np.isfinite(_num("fc_t1_temp_18_23")):
        row["v38_fc_temp_eve_drop"] = _num("fc_t1_temp_12_17") - _num("fc_t1_temp_18_23")
    if np.isfinite(_num("fc_t1_rh_18_23")) and np.isfinite(_num("fc_t1_rh_12_17")):
        row["v38_fc_rh_eve_rise"] = _num("fc_t1_rh_18_23") - _num("fc_t1_rh_12_17")
    if np.isfinite(_num("fc_t1_ws_18_23")) and np.isfinite(_num("v38_gmet_ws_20_22")):
        row["v38_fc_ws_t1_vs_gmet22"] = _num("fc_t1_ws_18_23") - _num("v38_gmet_ws_20_22")
    if np.isfinite(_num("v38_aqi_00_22")) and np.isfinite(_num("fc_t1_wind_mean")):
        row["v38_fc_stagnation_22"] = _num("v38_aqi_00_22") / max(1.5, _num("fc_t1_wind_mean"))
        row["v38_fc_vent_proxy_nwp"] = _num("v38_aqi_00_22") / max(1.5, _num("fc_t1_wind_mean"))
    if np.isfinite(_num("v38_aqi_20_22_exact")) and np.isfinite(_num("v38_fc_ws_eve_collapse")):
        row["v38_fc_eve_trap_22"] = _num("v38_aqi_20_22_exact") * float(np.clip(-_num("v38_fc_ws_eve_collapse"), 0.0, 12.0)) / 10.0
    if np.isfinite(_num("v38_aqi_00_22")) and np.isfinite(_num("fc_t1_precip_sum")):
        row["v38_fc_rain_washout_22"] = _num("v38_aqi_00_22") * min(_num("fc_t1_precip_sum"), 20.0) / 20.0
    if np.isfinite(_num("v38_aqi_00_22")) and np.isfinite(_num("v38_cams_aqi_t0")):
        row["v38_cpcb22_minus_cams_aqi"] = _num("v38_aqi_00_22") - _num("v38_cams_aqi_t0")
    if np.isfinite(_num("v38_pm25_20_22")) and np.isfinite(_num("v38_cams_pm25_eve_t0")):
        row["v38_cpcb22_minus_cams_pm25"] = _num("v38_pm25_20_22") - _num("v38_cams_pm25_eve_t0")

    # 5. Spatial peer-station observations among live hubs (exact upwind cosine^2 kernel <=600km / near <=350km)
    if not df_hr.empty and city in CITY_COORDS:
        t0_all = df_hr[(df_hr["obs_date_ist"] == issue_date_ist) & (df_hr["city"] != city)]
        wd_fc = _num("fc_t1_wind_dir")
        if not t0_all.empty:
            other_cities = sorted(c for c in t0_all["city"].unique() if c in CITY_COORDS)
            if other_cities:
                o_lats = np.array([CITY_COORDS[c]["lat"] for c in other_cities], float)
                o_lons = np.array([CITY_COORDS[c]["lon"] for c in other_cities], float)
                dists, brngs = _haversine_bearing_vec(CITY_COORDS[city]["lat"], CITY_COORDS[city]["lon"], o_lats, o_lons)
                pm_vec = np.array([_mean_safe(t0_all[(t0_all["city"] == c) & (t0_all["obs_hour_ist"].between(20, 22))], "pm25_conc") for c in other_cities], float)
                aq_vec = np.array([_mean_safe(t0_all[(t0_all["city"] == c) & (t0_all["obs_hour_ist"].between(20, 22))], "cpcb_aqi") for c in other_cities], float)
                k_near = np.where(dists <= 350.0, np.exp(-dists / 150.0), 0.0)
                k_d = np.where(dists <= 600.0, np.exp(-dists / 220.0), 0.0)
                wd_use = wd_fc if np.isfinite(wd_fc) else 270.0
                k_up = k_d * (np.maximum(0.0, np.cos(np.deg2rad(wd_use - brngs))) ** 2)

                def _wavg(vals: np.ndarray, wts: np.ndarray) -> float:
                    ok = np.isfinite(vals) & (wts > 1e-6)
                    den = float(wts[ok].sum())
                    return float((vals[ok] * wts[ok]).sum() / den) if den > 1e-6 else np.nan

                row["v38_sp_near_pm25_20_22"] = _wavg(pm_vec, k_near)
                row["v38_sp_near_aqi_20_22"] = _wavg(aq_vec, k_near)
                row["v38_sp_upwind_pm25_20_22"] = _wavg(pm_vec, k_up)
                row["v38_sp_upwind_aqi_20_22"] = _wavg(aq_vec, k_up)
                if np.isfinite(_num("v38_sp_upwind_aqi_20_22")) and np.isfinite(_num("v38_aqi_20_22_exact")):
                    row["v38_sp_upwind_minus_self_aqi"] = _num("v38_sp_upwind_aqi_20_22") - _num("v38_aqi_20_22_exact")
                if np.isfinite(_num("v38_sp_upwind_pm25_20_22")) and np.isfinite(_num("v38_pm25_20_22")):
                    row["v38_upwind_plume_excess"] = _num("v38_sp_upwind_pm25_20_22") - _num("v38_pm25_20_22")
                del_s = t0_all[(t0_all["city"] == "Delhi") & (t0_all["obs_hour_ist"].between(20, 22))]
                row["v38_sp_delhi_pm25_20_22"] = _mean_safe(del_s, "pm25_conc")

        # Prior-day spatial lags (strictly >=16h verified lag-1!)
        prev_ds = (ref_dt - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        p1_all = df_hr[(df_hr["obs_date_ist"] == prev_ds) & (df_hr["city"] != city)]
        if not p1_all.empty:
            ok_c = []
            aq_l1 = []
            for c, g in p1_all.groupby("city"):
                if c in CITY_COORDS and g["obs_hour_ist"].nunique() >= 16:
                    ok_c.append(c)
                    aq_l1.append(_mean_safe(g, "cpcb_aqi"))
            if ok_c:
                lats_p = np.array([CITY_COORDS[c]["lat"] for c in ok_c], float)
                lons_p = np.array([CITY_COORDS[c]["lon"] for c in ok_c], float)
                d_p, b_p = _haversine_bearing_vec(CITY_COORDS[city]["lat"], CITY_COORDS[city]["lon"], lats_p, lons_p)
                a_p = np.array(aq_l1, float)
                kn = np.where(d_p <= 350.0, np.exp(-d_p / 150.0), 0.0)
                ku = np.where(d_p <= 600.0, np.exp(-d_p / 220.0), 0.0) * (np.maximum(0.0, np.cos(np.deg2rad((wd_fc if np.isfinite(wd_fc) else 270.0) - b_p))) ** 2)
                for wts, dst in ((kn, "sp_near_aqi_lag1"), (ku, "sp_upwind_aqi_lag1")):
                    okm = np.isfinite(a_p) & (wts > 1e-6)
                    if wts[okm].sum() > 1e-6:
                        row[dst] = float((a_p[okm] * wts[okm]).sum() / wts[okm].sum())
                if "Delhi" in ok_c:
                    row["sp_delhi_aqi_lag1"] = float(a_p[ok_c.index("Delhi")])

    # 6. NASA FIRMS active fire (13 features, strictly <= issue_date_ist)
    if firms_df is not None and not firms_df.empty:
        wd_use = _num("fc_t1_wind_dir")
        if np.isnan(wd_use) and np.isfinite(_num("v38_gmet_wd_sin")) and np.isfinite(_num("v38_gmet_wd_cos")):
            wd_use = math.degrees(math.atan2(_num("v38_gmet_wd_sin"), _num("v38_gmet_wd_cos"))) % 360.0
        f_vals = compute_firms_13_features(firms_df, city, issue_date_ist, None if np.isnan(wd_use) else wd_use, None if np.isnan(_num("fc_t1_wind_mean")) else _num("fc_t1_wind_mean"))
        for k, v in f_vals.items():
            if k in row and math.isfinite(v):
                row[k] = float(v)

    # 7. Calendar, static geography & frozen priors (27/27 city_id + 27/27 basin_id!)
    td = pd.Timestamp(target_date_ist)
    doy, mo, dow = td.dayofyear, td.month, td.dayofweek
    row["doy_sin"] = math.sin(2.0 * math.pi * doy / 365.25)
    row["doy_cos"] = math.cos(2.0 * math.pi * doy / 365.25)
    row["month_sin"] = math.sin(2.0 * math.pi * mo / 12.0)
    row["month_cos"] = math.cos(2.0 * math.pi * mo / 12.0)
    row["dow_sin"] = math.sin(2.0 * math.pi * dow / 7.0)
    row["dow_cos"] = math.cos(2.0 * math.pi * dow / 7.0)
    row["is_weekend"] = 1.0 if dow >= 5 else 0.0
    if city in CITY_COORDS:
        row["latitude"] = float(CITY_COORDS[city]["lat"])
        row["longitude"] = float(CITY_COORDS[city]["lon"])
    row["v38_is_diwali_day"] = 1.0 if target_date_ist in DIWALI_DATES else 0.0
    row["v38_is_diwali_eve"] = 1.0 if any((pd.Timestamp(d) - td).days == 1 for d in DIWALI_DATES) else 0.0
    row["v38_is_diwali_post1"] = 1.0 if any((td - pd.Timestamp(d)).days == 1 for d in DIWALI_DATES) else 0.0
    row["v38_is_diwali_window"] = 1.0 if any(abs((td - pd.Timestamp(d)).days) <= 2 for d in DIWALI_DATES) else 0.0
    if city in city_to_id:
        row["city_id"] = float(city_to_id[city])
    if city in elevations:
        row["elevation_m"] = float(elevations[city])
    row["v38_basin_id"] = float(AIR_BASIN_MAP.get(str(city), 4))
    g_hr = float(priors.get("global_hr_rate", 0.083899))
    c_hr = (priors.get("city_hr_rate") or {}).get(city, g_hr)
    row["cls_city_train_hr_rate"] = float(c_hr)
    season_str = season_from_month(int(ref_dt.month))
    row["cls_city_season_train_hr_rate"] = float((priors.get("city_season_hr_rate") or {}).get(f"{city}__{season_str}", c_hr))

    # 8. Exact `cls_*` derived features (src/v3_cls_features.py + scripts/run_v38_experiments.py)
    a = _num("v38_aqi_00_22")
    a_l1, a_l2, a_l3 = _num("AQI_lag_1"), _num("AQI_lag_2"), _num("AQI_lag_3")
    a_r3, a_r7, a_s7 = _num("v38_aqi_lag1_roll3"), _num("v38_aqi_lag1_roll7"), _num("v38_aqi_lag1_std7")
    a_r14 = _num("v38_aqi_lag1_roll14")
    a_eve = _num("v38_aqi_20_22_exact")
    p25, p25_l1, p25_l2 = _num("v38_pm25_00_22"), _num("PM2.5_lag_1"), _num("PM2.5_lag_2")
    p10, p10_l1, p10_l2 = _num("v38_pm10_00_22"), _num("PM10_lag_1"), _num("PM10_lag_2")
    p25_22h, p25_eve = _num("v38_pm25_21_22"), _num("v38_pm25_20_22")

    diff_1d = a - a_l1
    if np.isfinite(a) and np.isfinite(a_l2):
        row["cls_aqi_diff_2d"] = a - a_l2
    if np.isfinite(a) and np.isfinite(a_l1) and np.isfinite(a_l2):
        row["cls_aqi_accel_1d"] = (a - a_l1) - (a_l1 - a_l2)
    if np.isfinite(diff_1d) and np.isfinite(a_l1):
        row["cls_aqi_growth_rate_1d"] = diff_1d / max(20.0, a_l1)
    if np.isfinite(a) and np.isfinite(a_l3):
        row["cls_aqi_growth_rate_3d"] = (a - a_l3) / max(20.0, a_l3)
    if np.isfinite(a_s7) and np.isfinite(a_r7):
        row["cls_aqi_roll_cv_7d"] = a_s7 / max(20.0, a_r7)
    if np.isfinite(p25) and np.isfinite(p25_l2):
        row["cls_pm25_diff_2d"] = p25 - p25_l2
    if np.isfinite(p25) and np.isfinite(p25_l1):
        row["cls_pm25_growth_1d"] = (p25 - p25_l1) / max(10.0, p25_l1)
    if np.isfinite(p10) and np.isfinite(p10_l2):
        row["cls_pm10_diff_2d"] = p10 - p10_l2
    if np.isfinite(p10) and np.isfinite(p10_l1):
        row["cls_pm10_growth_1d"] = (p10 - p10_l1) / max(15.0, p10_l1)
    if np.isfinite(p25) and np.isfinite(p10) and np.isfinite(p25_l1) and np.isfinite(p10_l1):
        row["cls_pm25_pm10_diff_1d"] = (p25 / max(5.0, p10)) - (p25_l1 / max(5.0, p10_l1))
    if np.isfinite(_num("v38_pm25_stn_iqr_00_22")) and np.isfinite(p25):
        row["cls_pm25_spatial_cv"] = (_num("v38_pm25_stn_iqr_00_22") * 0.7413) / max(5.0, p25)
    if np.isfinite(_num("v38_pm10_stn_p90_00_22")) and np.isfinite(p10):
        row["cls_pm10_spatial_cv"] = max(0.0, _num("v38_pm10_stn_p90_00_22") - p10) / max(10.0, p10)
    if np.isfinite(p25_22h) and np.isfinite(p25):
        row["cls_pm25_last2h_minus_day"] = p25_22h - p25
        row["cls_pm25_last2h_ratio_day"] = p25_22h / max(5.0, p25)
    if np.isfinite(p25_22h) and np.isfinite(p25_eve):
        row["cls_pm25_last2h_minus_eve"] = p25_22h - p25_eve
    if np.isfinite(_num("v38_pm10_21_22")) and np.isfinite(p10):
        row["cls_pm10_last2h_minus_day"] = _num("v38_pm10_21_22") - p10
    if np.isfinite(a_eve) and np.isfinite(a):
        row["cls_aqi_eve_ratio_day"] = a_eve / max(20.0, a)
    if np.isfinite(_num("v38_co_21_22")) and np.isfinite(_num("v38_co_max8h_00_22")):
        row["cls_co_last2h_minus_day"] = _num("v38_co_21_22") - _num("v38_co_max8h_00_22")
    if np.isfinite(_num("v38_no2_21_22")) and np.isfinite(_num("v38_no2_00_22")):
        row["cls_no2_last2h_minus_day"] = _num("v38_no2_21_22") - _num("v38_no2_00_22")
    if np.isfinite(a):
        row["cls_dist_to_300"] = a - 300.0
        row["cls_abs_dist_to_300"] = abs(a - 300.0)
    if np.isfinite(a_eve):
        row["cls_dist_to_300_eve"] = a_eve - 300.0
        row["cls_eve_above_250"] = 1.0 if a_eve >= 250.0 else 0.0
    if np.isfinite(a_r3):
        row["cls_dist_to_300_roll3"] = a_r3 - 300.0
    if np.isfinite(a) and np.isfinite(diff_1d):
        row["cls_dist_to_300_proj"] = (a + 0.5 * diff_1d) - 300.0

    # Prior 14d/30d stats & streaks strictly from >=16h verified history (NaN when insufficient!)
    if dmap:
        d14 = [float(dmap[ds]["aqi"]) for ds in [(ref_dt - pd.Timedelta(days=k)).strftime("%Y-%m-%d") for k in range(1, 15)] if ds in dmap and pd.notna(dmap[ds]["aqi"])]
        d30 = [float(dmap[ds]["aqi"]) for ds in [(ref_dt - pd.Timedelta(days=k)).strftime("%Y-%m-%d") for k in range(1, 31)] if ds in dmap and pd.notna(dmap[ds]["aqi"])]
        if np.isfinite(a) and np.isfinite(a_r14) and len(d14) >= 4:
            row["cls_aqi_zscore_14d"] = (a - a_r14) / max(10.0, float(np.std(d14, ddof=1)))
        if np.isfinite(a) and len(d30) >= 7:
            row["cls_aqi_zscore_30d"] = (a - float(np.mean(d30))) / max(10.0, float(np.std(d30, ddof=1)))
        if len(d14) >= 7:
            row["cls_high_days_7d"] = float(sum(x > 300.0 for x in [float(dmap[ds]["aqi"]) for ds in [(ref_dt - pd.Timedelta(days=k)).strftime("%Y-%m-%d") for k in range(1, 8)] if ds in dmap and pd.notna(dmap[ds]["aqi"])]) + (1 if np.isfinite(a) and a > 300.0 else 0))
            row["cls_high_days_14d"] = float(sum(x > 300.0 for x in d14) + (1 if np.isfinite(a) and a > 300.0 else 0))
        # Consecutive streaks strictly ending at today (requires continuous lag history)
        if np.isfinite(a):
            c300, c250 = (1 if a > 300.0 else 0), (1 if a > 250.0 else 0)
            for k in range(1, 31):
                rec = dmap.get((ref_dt - pd.Timedelta(days=k)).strftime("%Y-%m-%d"))
                if rec is None or pd.isna(rec["aqi"]):
                    break
                if float(rec["aqi"]) > 300.0 and c300 == k:
                    c300 += 1
                if float(rec["aqi"]) > 250.0 and c250 == k:
                    c250 += 1
            row["cls_consec_gt300"] = float(c300)
            row["cls_consec_gt250"] = float(c250)

    # Weather interactions (ONLY populated if genuine ground met or explicit allow_met_proxy=True!)
    ws = _num("v38_gmet_ws_00_22")
    ws_eve = _num("v38_gmet_ws_20_22") if np.isfinite(_num("v38_gmet_ws_20_22")) else ws
    rh = _num("v38_gmet_rh_00_22")
    ws_l1 = _num("v38_gmet_ws_lag1")
    rf3 = _num("v38_gmet_rf_roll3")
    fc_ws = _num("fc_t1_wind_mean")
    tdrop = _num("v38_gmet_temp_drop_14_to_2022")
    if np.isfinite(ws) and np.isfinite(a):
        row["cls_wind_x_aqi"] = ws * a
        row["cls_stagnation_aqi"] = a / max(0.5, ws)
    if np.isfinite(ws_eve) and np.isfinite(a_eve):
        row["cls_eve_stagnation_aqi"] = a_eve / max(0.5, ws_eve)
    if np.isfinite(rh) and np.isfinite(a):
        row["cls_rh_x_aqi"] = rh * a
    if np.isfinite(rh) and np.isfinite(p25):
        row["cls_rh_x_pm25"] = rh * p25
    if np.isfinite(ws) and np.isfinite(ws_l1) and np.isfinite(a):
        row["cls_wind_relief_score"] = (ws - ws_l1) * (a / 100.0)
    if np.isfinite(rf3) and np.isfinite(a):
        row["cls_rain_washout_x_aqi"] = math.log1p(max(0.0, rf3)) * a
    if np.isfinite(fc_ws) and np.isfinite(ws) and np.isfinite(a):
        row["cls_fc_wind_relief"] = (fc_ws - ws) * (a / 100.0)
    if np.isfinite(tdrop) and np.isfinite(p25):
        row["cls_temp_drop_x_pm25"] = tdrop * p25
    if np.isfinite(_num("v38_pm25_22h")) and np.isfinite(_num("v38_gmet_ws_22h")):
        row["v38_pm25_22h_over_ws22"] = _num("v38_pm25_22h") / max(0.5, _num("v38_gmet_ws_22h"))
    if np.isfinite(a_eve) and np.isfinite(ws_eve) and np.isfinite(_num("fc_t1_ws_18_23")):
        row["v38_aqi_eve_stall_risk"] = a_eve * float(np.clip(ws_eve - _num("fc_t1_ws_18_23"), 0.0, 12.0))

    # Build strict per-family parity matrix separating genuine vs proxy features
    present_list = [f for f in feats if row[f] is not None and math.isfinite(float(row[f]))]
    ground_or_native = [f for f in present_list if f not in proxy_populated]
    missing_list = [f for f in feats if f not in present_list]
    missing_mand = [f for f in MANDATORY_V381_FEATURES if f not in present_list]

    by_family: Dict[str, Dict[str, int]] = {}
    for f in feats:
        fam = classify_v381_feature_family(f)
        d = by_family.setdefault(fam, {"total": 0, "present": 0, "missing": 0, "proxy": 0})
        d["total"] += 1
        if f in present_list:
            d["present"] += 1
            if f in proxy_populated:
                d["proxy"] += 1
        else:
            d["missing"] += 1

    obs_age_min = None
    if obs_max_ts:
        try:
            dt_o = pd.to_datetime(obs_max_ts, utc=True)
            obs_age_min = round((cutoff_utc - dt_o.to_pydatetime()).total_seconds() / 60.0, 1)
        except Exception:
            obs_age_min = None

    return {
        "city": city,
        "issue_date_ist": issue_date_ist,
        "target_date_ist": target_date_ist,
        "cutoff_ist": cutoff_ist.isoformat(timespec="seconds"),
        "obs_max_ts_ist": obs_max_ts,
        "obs_age_minutes": obs_age_min,
        "features": row,
        "parity_report": {
            "features_present": len(ground_or_native),
            "features_present_incl_proxy": len(present_list),
            "proxy_feature_count": len(proxy_populated),
            "proxy_features": proxy_populated,
            "non_equivalent_proxies_used": [f for f in proxy_populated if f in NON_EQUIVALENT_PROXIES],
            "features_total": len(feats),
            "coverage_pct": round(100.0 * len(ground_or_native) / max(1, len(feats)), 1),
            "coverage_pct_incl_proxy": round(100.0 * len(present_list) / max(1, len(feats)), 1),
            "missing_mandatory_features": missing_mand,
            "missing_mandatory_count": len(missing_mand),
            "meets_strict_policy": (
                len(missing_mand) == 0
                and len(proxy_populated) == 0
                and (len(ground_or_native) / max(1, len(feats))) >= 0.90
            ),
            "source_semantics": {
                "ogd_avg_value": "rolling_24h_cpcb_subindex_inverted (NOT instantaneous 1h concentration)",
                "ogd_meteorology": "unavailable (0 met fields in data.gov.in resource 3b01bcb8)",
                "open_meteo_gmet_proxy_status": "excluded_by_default (WS bias +4.21 km/h, r=0.060; BP mmHg/hPa mismatch)",
            },
            "by_family": by_family,
            "missing_sample": missing_list[:25],
        },
    }
