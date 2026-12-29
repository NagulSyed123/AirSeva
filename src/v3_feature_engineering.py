"""
V3 Leakage-Free Feature Engineering Pipeline.

Combines clean XKDR hourly-to-daily CPCB records + diurnal dynamics (`xkdr_cpcb_daily_v3.parquet`)
with Open-Meteo ERA5 meteorology, BLH, elevation, and 2019-2026 archived NWP forecasts (`v3_weather_2015_2026.parquet`).
Reindexes every city strictly onto consecutive calendar days (`freq='D'`) before shifting lags, rolling windows,
EMAs, and t+1..t+7 targets, guaranteeing zero cross-city bleed and zero future observation leakage.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import map_risk_tier  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

DAILY_WEATHER_BASE_COLS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "dew_point_2m_mean",
    "surface_pressure_mean",
    "precipitation_sum",
    "rain_sum",
    "wind_speed_10m_max",
    "wind_speed_10m_mean",
    "wind_gusts_10m_max",
    "wind_direction_10m_dominant",
    "shortwave_radiation_sum",
    "cloud_cover_mean",
    "blh_mean",
    "blh_min",
    "blh_max",
    "blh_night_mean",
    "blh_day_mean",
    "elevation_m",
    "latitude",
    "longitude",
]

POLLUTANT_LAG_TARGETS = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3"]


def build_v3_supervised_dataset() -> Dict[str, Any]:
    """Build complete zero-leakage V3 supervised multi-horizon dataset saved as Parquet."""
    t0 = time.time()
    cpcb_pq = DATA_PROCESSED_DIR / "xkdr_cpcb_daily_v3.parquet"
    wx_pq = PROJECT_ROOT / "data" / "wx_cache" / "v3_weather_2015_2026.parquet"
    if not cpcb_pq.exists() or not wx_pq.exists():
        raise FileNotFoundError("Missing xkdr_cpcb_daily_v3.parquet or v3_weather_2015_2026.parquet.")

    df_cpcb = pd.read_parquet(cpcb_pq)
    df_wx = pd.read_parquet(wx_pq)
    gmet_pq = DATA_PROCESSED_DIR / "xkdr_ground_met_v3.parquet"

    # Left join weather & local XKDR station meteorology onto complete per-city daily date span
    df_raw = df_cpcb.merge(df_wx, on=["City", "Date"], how="outer")
    if gmet_pq.exists():
        df_raw = df_raw.merge(pd.read_parquet(gmet_pq), on=["City", "Date"], how="left")
    df_raw["Date_dt"] = pd.to_datetime(df_raw["Date"])
    df_raw = df_raw.sort_values(["City", "Date_dt"]).reset_index(drop=True)

    # Deterministic integer mapping for City (kept fixed alphabetically for reproducibility)
    all_cities = sorted(df_raw["City"].dropna().unique().tolist())
    city_to_id = {c: i for i, c in enumerate(all_cities)}

    city_frames: List[pd.DataFrame] = []
    for city, g in df_raw.groupby("City", sort=True):
        # Strictly reindex onto consecutive daily calendar grid so .shift(k) == exact k calendar days!
        g = g.drop_duplicates(subset=["Date_dt"]).set_index("Date_dt").sort_index()
        full_idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
        g = g.reindex(full_idx)
        g["City"] = city
        g["city_id"] = city_to_id[city]
        g["Date"] = g.index.strftime("%Y-%m-%d")

        # Broadcast static geographic fields cleanly if missing on gap days
        for geo_col in ["elevation_m", "latitude", "longitude"]:
            if geo_col in g.columns:
                g[geo_col] = g[geo_col].ffill().bfill()

        # Track whether today's observation exists & keep persistence imputation cleanly optional for lags
        g["has_today_aqi"] = g["AQI"].notna().astype(int)

        # Cyclical calendar & seasonality features (zero leakage)
        doy = g.index.dayofyear.to_numpy(dtype=float)
        month = g.index.month.to_numpy(dtype=float)
        dow = g.index.dayofweek.to_numpy(dtype=float)
        g["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        g["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        g["month_sin"] = np.sin(2 * np.pi * month / 12.0)
        g["month_cos"] = np.cos(2 * np.pi * month / 12.0)
        g["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
        g["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
        g["is_weekend"] = (dow >= 5).astype(int)

        # Past-only AQI lags (1, 2, 3, 7, 14, 30 days)
        aqi_s = pd.to_numeric(g["AQI"], errors="coerce")
        for lag in [1, 2, 3, 7, 14, 30]:
            g[f"AQI_lag_{lag}"] = aqi_s.shift(lag)

        # Trailing rolling mean, std, min, max, and Exponential Moving Averages (strictly <= day t)
        for win in [3, 7, 14, 30]:
            roll = aqi_s.rolling(win, min_periods=max(1, win // 2))
            g[f"AQI_roll_mean_{win}d"] = roll.mean()
            g[f"AQI_roll_std_{win}d"] = roll.std().fillna(0.0)
            g[f"AQI_roll_min_{win}d"] = roll.min()
            g[f"AQI_roll_max_{win}d"] = roll.max()

        g["AQI_ema_3d"] = aqi_s.ewm(span=3, adjust=False, ignore_na=True).mean()
        g["AQI_ema_7d"] = aqi_s.ewm(span=7, adjust=False, ignore_na=True).mean()
        g["AQI_ema_14d"] = aqi_s.ewm(span=14, adjust=False, ignore_na=True).mean()

        # Pollution momentum & trend indicators
        g["AQI_diff_1d"] = aqi_s - g["AQI_lag_1"]
        g["AQI_diff_3d"] = aqi_s - g["AQI_lag_3"]
        g["AQI_diff_7d"] = aqi_s - g["AQI_lag_7"]
        g["AQI_minus_roll7"] = aqi_s - g["AQI_roll_mean_7d"]
        g["AQI_minus_roll30"] = aqi_s - g["AQI_roll_mean_30d"]
        g["AQI_ema3_minus_ema14"] = g["AQI_ema_3d"] - g["AQI_ema_14d"]

        # Individual core pollutant lags & 3d/7d rolling means + trends
        for p in POLLUTANT_LAG_TARGETS:
            if p not in g.columns:
                continue
            ps = pd.to_numeric(g[p], errors="coerce")
            g[f"{p}_lag_1"] = ps.shift(1)
            g[f"{p}_lag_2"] = ps.shift(2)
            g[f"{p}_lag_7"] = ps.shift(7)
            g[f"{p}_roll_3d"] = ps.rolling(3, min_periods=1).mean()
            g[f"{p}_roll_7d"] = ps.rolling(7, min_periods=2).mean()
            g[f"{p}_diff_1d"] = ps - g[f"{p}_lag_1"]
            g[f"{p}_minus_roll7"] = ps - g[f"{p}_roll_7d"]

        # Speciation & chemical ratios (Day t strictly)
        g["PM25_PM10_ratio"] = pd.to_numeric(g.get("PM2.5"), errors="coerce") / np.clip(pd.to_numeric(g.get("PM10"), errors="coerce"), 1.0, None)
        g["CO_NO2_ratio"] = pd.to_numeric(g.get("CO"), errors="coerce") / np.clip(pd.to_numeric(g.get("NO2"), errors="coerce"), 1.0, None)
        g["SO2_NO2_ratio"] = pd.to_numeric(g.get("SO2"), errors="coerce") / np.clip(pd.to_numeric(g.get("NO2"), errors="coerce"), 1.0, None)
        g["NO_NO2_ratio"] = pd.to_numeric(g.get("NO"), errors="coerce") / np.clip(pd.to_numeric(g.get("NO2"), errors="coerce"), 1.0, None)

        # Observed weather shifts & atmospheric physics (Day t strictly; safely fill ERA5 gaps from XKDR station met)
        t_mean = pd.to_numeric(g.get("temperature_2m_mean"), errors="coerce")
        if "gmet_temp_mean" in g.columns:
            t_mean = t_mean.fillna(pd.to_numeric(g["gmet_temp_mean"], errors="coerce"))
        t_max = pd.to_numeric(g.get("temperature_2m_max"), errors="coerce")
        t_min = pd.to_numeric(g.get("temperature_2m_min"), errors="coerce")
        dew = pd.to_numeric(g.get("dew_point_2m_mean"), errors="coerce")
        ws = pd.to_numeric(g.get("wind_speed_10m_mean"), errors="coerce")
        if "gmet_ws_kmh_mean" in g.columns:
            ws = ws.fillna(pd.to_numeric(g["gmet_ws_kmh_mean"], errors="coerce"))
        wd = pd.to_numeric(g.get("wind_direction_10m_dominant"), errors="coerce")
        press = pd.to_numeric(g.get("surface_pressure_mean"), errors="coerce")
        rain = pd.to_numeric(g.get("rain_sum"), errors="coerce").fillna(0.0)
        blh = pd.to_numeric(g.get("blh_mean"), errors="coerce")
        rh_mean = pd.to_numeric(g.get("relative_humidity_2m_mean"), errors="coerce")
        if "gmet_rh_mean" in g.columns:
            rh_mean = rh_mean.fillna(pd.to_numeric(g["gmet_rh_mean"], errors="coerce"))
        g["temperature_2m_mean"] = t_mean
        g["wind_speed_10m_mean"] = ws
        g["relative_humidity_2m_mean"] = rh_mean

        g["temp_range"] = t_max - t_min
        g["dew_point_spread"] = t_mean - dew
        g["wind_u"] = ws * np.cos(np.deg2rad(wd))
        g["wind_v"] = ws * np.sin(np.deg2rad(wd))
        g["wind_diff_1d"] = ws - ws.shift(1)
        g["pressure_diff_1d"] = press - press.shift(1)
        g["temp_diff_1d"] = t_mean - t_mean.shift(1)
        g["rain_3d_sum"] = rain.rolling(3, min_periods=1).sum()
        g["rain_7d_sum"] = rain.rolling(7, min_periods=1).sum()
        g["blh_diff_1d"] = blh - blh.shift(1)
        g["ventilation_index"] = blh * ws
        g["pm25_stagnation_ratio"] = pd.to_numeric(g.get("PM2.5"), errors="coerce") / np.clip(g["ventilation_index"], 100.0, None)

        # Archived NWP weather forecasts for Day t+1 (strictly issuance-available forecast fields, shifted from t+1 forecast only!)
        fc_map = {
            "fc_temperature_2m_mean": "fc_t1_temp_mean",
            "fc_relative_humidity_2m_mean": "fc_t1_rh_mean",
            "fc_surface_pressure_mean": "fc_t1_pressure_mean",
            "fc_precipitation_sum": "fc_t1_precip_sum",
            "fc_wind_speed_10m_mean": "fc_t1_wind_mean",
            "fc_wind_speed_10m_max": "fc_t1_wind_max",
            "fc_wind_direction_10m_dominant": "fc_t1_wind_dir",
            "fc_cloud_cover_mean": "fc_t1_cloud_cover",
        }
        for src_col, dst_col in fc_map.items():
            if src_col in g.columns:
                g[dst_col] = pd.to_numeric(g[src_col], errors="coerce").shift(-1)

        if "fc_t1_wind_mean" in g.columns:
            g["fc_t1_wind_diff"] = g["fc_t1_wind_mean"] - ws
            g["fc_t1_temp_diff"] = g["fc_t1_temp_mean"] - t_mean
            g["fc_t1_press_diff"] = g["fc_t1_pressure_mean"] - press
            g["fc_t1_rh_diff"] = g["fc_t1_rh_mean"] - rh_mean
            g["fc_t1_wind_u"] = g["fc_t1_wind_mean"] * np.cos(np.deg2rad(g["fc_t1_wind_dir"]))
            g["fc_t1_wind_v"] = g["fc_t1_wind_mean"] * np.sin(np.deg2rad(g["fc_t1_wind_dir"]))

        # Also store Day +2 .. Day +7 archived NWP wind & rain forecasts (multi-horizon weather cues!)
        for h in range(2, 8):
            if "fc_wind_speed_10m_mean" in g.columns:
                g[f"fc_h{h}_wind_mean"] = pd.to_numeric(g["fc_wind_speed_10m_mean"], errors="coerce").shift(-h)
                g[f"fc_h{h}_precip_sum"] = pd.to_numeric(g["fc_precipitation_sum"], errors="coerce").shift(-h)
                g[f"fc_h{h}_temp_mean"] = pd.to_numeric(g["fc_temperature_2m_mean"], errors="coerce").shift(-h)

        # Future Targets (strictly prediction targets — NEVER included in X!)
        for h in range(1, 8):
            g[f"Target_AQI_h{h}"] = aqi_s.shift(-h)
            g[f"Target_Date_h{h}"] = pd.Series(g.index.strftime("%Y-%m-%d"), index=g.index).shift(-h)
        g["Tomorrow_AQI"] = g["Target_AQI_h1"]
        g["Delta_AQI_h1"] = g["Tomorrow_AQI"] - aqi_s
        g["Tomorrow_Risk_Tier"] = g["Tomorrow_AQI"].apply(lambda v: map_risk_tier(v) if pd.notna(v) else np.nan)
        for p in ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "dominant_pollutant"]:
            if p in g.columns:
                g[f"Tomorrow_{p}"] = g[p].shift(-1)

        city_frames.append(g.reset_index(drop=True))

    df_sup = pd.concat(city_frames, ignore_index=True)

    # Filter strictly to rows that have BOTH observed Day-t valid CPCB AQI and next-day target CPCB AQI
    df_valid = df_sup.dropna(subset=["AQI", "Tomorrow_AQI"]).copy().reset_index(drop=True)
    out_pq = DATA_PROCESSED_DIR / "airseva_v3_supervised.parquet"
    df_valid.to_parquet(out_pq, index=False)

    stats = {
        "output_parquet": str(out_pq),
        "total_aligned_supervised_rows": int(len(df_valid)),
        "total_columns": int(len(df_valid.columns)),
        "cities_count": int(df_valid["City"].nunique()),
        "date_range": [str(df_valid["Date"].min()), str(df_valid["Date"].max())],
        "split_counts": {
            "train_2015_2023": int((df_valid["Date"] <= "2023-12-31").sum()),
            "val_opt_2024_h1_to_h2": int(((df_valid["Date"] >= "2024-01-01") & (df_valid["Date"] <= "2024-07-31")).sum()),
            "val_cal_2024_aug_dec": int(((df_valid["Date"] >= "2024-08-01") & (df_valid["Date"] <= "2024-12-30")).sum()),
            "test_untouched_2025_2026": int((df_valid["Date"] >= "2025-01-01").sum()),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (DATA_PROCESSED_DIR / "v3_supervised_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats
