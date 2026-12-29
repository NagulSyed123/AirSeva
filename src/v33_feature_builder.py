"""
AirSeva V3.3 — Unified Feature Engineering & Physical Transport Builder.

Builds TWO strictly horizon-separated supervised feature matrices without future leakage:
  1. `data/processed/airseva_v33_supervised.parquet` (`23:00 IST Next-Day Service`):
     - Base V3.2 supervised features (CPCB lags/diurnal/station quantiles/spatial advection)
     - Complete 2015-2026 ERA5 daily weather & full-column ERA5 BLH (`<= 23:00 IST Day t`)
     - Archived NWP next-day forecasts (`fc_t1_*`, matched on `Target_Date_h1`, `2022-2026`)
     - Open-Meteo CAMS Dust & AOD (`2022-2026`)
     - NASA FIRMS VIIRS active fires & wind-aligned upwind smoke transport (`2015-2025`)
  2. `data/processed/airseva_v33_morning06_supervised.parquet` (`06:00 IST Same-Day Service`):
     - Everything from `23:00 IST` PLUS `00:00..05:59 IST` overnight CPCB ground observations
       (`morn_*_00_05`, `morn_*_04_05`) and `Target_Date_h1`'s `00:00..05:59 IST` ERA5 BLH
       (`morn_blh_early_00_05`), strictly valid at `06:00 IST` on `Target_Date_h1`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.v3_weather_pipeline import WX_CACHE_DIR  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402


def _add_lag_diff(df: pd.DataFrame, col: str, lag_name: str, diff_name: str) -> None:
    """Compute strictly consecutive 1-day calendar diff per City."""
    df[lag_name] = df.groupby("City")[col].shift(1)
    prev_dt = df.groupby("City")["_dt"].shift(1)
    consec = (df["_dt"] - prev_dt).dt.days == 1
    df[diff_name] = np.where(consec & df[col].notna() & df[lag_name].notna(), df[col] - df[lag_name], np.nan)
    df.drop(columns=[lag_name], inplace=True)


def build_v33_supervised_datasets() -> Dict[str, object]:
    t0 = time.time()
    v32_path = DATA_PROCESSED_DIR / "airseva_v32_supervised.parquet"
    wx_path = WX_CACHE_DIR / "v33_weather_blh_2015_2026.parquet"
    dust_path = DATA_PROCESSED_DIR / "v33_cams_dust_aod_2022_2026.parquet"
    firms_path = DATA_PROCESSED_DIR / "v33_firms_city_daily_2015_2025.parquet"
    morn_path = DATA_PROCESSED_DIR / "v33_overnight_00_05_ist.parquet"

    df = pd.read_parquet(v32_path).sort_values(["City", "Date"]).reset_index(drop=True)
    wx = pd.read_parquet(wx_path).drop_duplicates(["City", "Date"]).sort_values(["City", "Date"]).reset_index(drop=True)

    # 1. Merge complete Day-t ERA5 daily weather & BLH (`<=23:00 IST` causal only; NO Target_Date_h1 BLH early!)
    era5_replace_cols = [
        "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
        "relative_humidity_2m_mean", "dew_point_2m_mean", "surface_pressure_mean",
        "precipitation_sum", "rain_sum", "wind_speed_10m_max", "wind_speed_10m_mean",
        "wind_gusts_10m_max", "wind_direction_10m_dominant", "shortwave_radiation_sum",
        "cloud_cover_mean", "blh_mean", "blh_min", "blh_max",
        "blh_night_mean", "blh_day_mean", "blh_eve_20_23", "blh_hours_valid",
    ]
    avail_wx_cols = ["City", "Date"] + [c for c in era5_replace_cols if c in wx.columns]
    wx_t = wx[avail_wx_cols].rename(columns={c: f"__wx_{c}" for c in avail_wx_cols if c not in ("City", "Date")})
    df = df.merge(wx_t, on=["City", "Date"], how="left")
    for c in era5_replace_cols:
        wc = f"__wx_{c}"
        if wc in df.columns:
            if c in df.columns:
                # Prefer freshly backfilled ERA5 complete columns over earlier 18%-sparse values
                df[c] = df[wc].combine_first(df[c])
            else:
                df[c] = df[wc]
            df.drop(columns=[wc], inplace=True)

    # Recompute ERA5-based meteorological derivatives cleanly across 2015-2026
    df["_dt"] = pd.to_datetime(df["Date"])
    df["temp_range"] = df["temperature_2m_max"] - df["temperature_2m_min"]
    wd_rad = np.deg2rad(df["wind_direction_10m_dominant"])
    df["wind_u"] = -df["wind_speed_10m_mean"] * np.sin(wd_rad)
    df["wind_v"] = -df["wind_speed_10m_mean"] * np.cos(wd_rad)
    df["ventilation_index"] = df["blh_mean"] * df["wind_speed_10m_mean"]

    _add_lag_diff(df, "wind_speed_10m_mean", "_tmp_wlag", "wind_diff_1d")
    _add_lag_diff(df, "surface_pressure_mean", "_tmp_plag", "pressure_diff_1d")
    _add_lag_diff(df, "temperature_2m_mean", "_tmp_tlag", "temp_diff_1d")
    _add_lag_diff(df, "blh_mean", "_tmp_blag", "blh_diff_1d")
    if "blh_eve_20_23" in df.columns:
        _add_lag_diff(df, "blh_eve_20_23", "_tmp_belag", "blh_eve_diff_1d")

    df["rain_3d_sum"] = df.groupby("City")["rain_sum"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["rain_7d_sum"] = df.groupby("City")["rain_sum"].transform(lambda s: s.rolling(7, min_periods=1).sum())

    # Physical BLH inversion & ventilation features (`23:00 IST` causal)
    blh_eve_safe = np.maximum(df["blh_eve_20_23"], 30.0) if "blh_eve_20_23" in df.columns else np.maximum(df["blh_night_mean"], 30.0)
    ws_eve_eff = df["gmet_ws_kmh_eve"].combine_first(df["wind_speed_10m_mean"]) if "gmet_ws_kmh_eve" in df.columns else df["wind_speed_10m_mean"]
    df["ventilation_eve_v33"] = df["blh_eve_20_23"] * ws_eve_eff
    df["blh_inversion_ratio"] = np.where(df["blh_day_mean"].notna() & df["blh_eve_20_23"].notna(), df["blh_day_mean"] / blh_eve_safe, np.nan)
    df["blh_eve_drop"] = df["blh_day_mean"] - df["blh_eve_20_23"]
    pm25_eff = df["PM2.5_last2h_22_23"].combine_first(df["PM2.5"])
    df["pm25_x_inv_blh"] = pm25_eff / np.maximum(df["blh_eve_20_23"], 40.0)
    df["aqi_x_inv_vent_v33"] = df["AQI"] / np.maximum(df["blh_eve_20_23"] * np.maximum(df["wind_speed_10m_mean"], 1.0), 150.0)

    # 2. Merge Archived NWP Next-Day Forecasts (matched cleanly on Target_Date_h1 == Date_of_Forecast!)
    fc_cols = {
        "fc_temperature_2m_mean": "fc_t1_temp_mean",
        "fc_relative_humidity_2m_mean": "fc_t1_rh_mean",
        "fc_surface_pressure_mean": "fc_t1_pressure_mean",
        "fc_precipitation_sum": "fc_t1_precip_sum",
        "fc_wind_speed_10m_mean": "fc_t1_wind_mean",
        "fc_wind_direction_10m_dominant": "fc_t1_wind_dir",
        "fc_cloud_cover_mean": "fc_t1_cloud_mean",
    }
    avail_fc = [c for c in fc_cols if c in wx.columns]
    if avail_fc and "Target_Date_h1" in df.columns:
        fc_sub = wx[["City", "Date"] + avail_fc].rename(columns={"Date": "Target_Date_h1", **fc_cols})
        df = df.merge(fc_sub, on=["City", "Target_Date_h1"], how="left")

        df["fc_t1_wind_change"] = df["fc_t1_wind_mean"] - df["wind_speed_10m_mean"]
        df["fc_t1_temp_change"] = df["fc_t1_temp_mean"] - df["temperature_2m_mean"]
        df["fc_t1_press_change"] = df["fc_t1_pressure_mean"] - df["surface_pressure_mean"]
        df["fc_t1_rh_change"] = df["fc_t1_rh_mean"] - df["relative_humidity_2m_mean"]
        df["fc_t1_rain_flag"] = np.where(df["fc_t1_precip_sum"].notna(), (df["fc_t1_precip_sum"] >= 2.0).astype(float), np.nan)
        df["fc_t1_stagnation_risk"] = df["AQI"] / np.maximum(df["fc_t1_wind_mean"], 1.5)
        df["fc_t1_vent_proxy"] = df["blh_eve_20_23"] * df["fc_t1_wind_mean"]
        df["fc_t1_rain_washout"] = df["AQI"] * np.minimum(df["fc_t1_precip_sum"], 20.0) / 20.0
        fc_rad = np.deg2rad(df["fc_t1_wind_dir"])
        df["fc_t1_wind_u"] = -df["fc_t1_wind_mean"] * np.sin(fc_rad)
        df["fc_t1_wind_v"] = -df["fc_t1_wind_mean"] * np.cos(fc_rad)

    # 3. Merge Open-Meteo CAMS Dust & AOD on Day t
    if dust_path.exists():
        dust = pd.read_parquet(dust_path).drop_duplicates(["City", "Date"])
        df = df.merge(dust, on=["City", "Date"], how="left")
        _add_lag_diff(df, "cams_dust_mean", "_tmp_dlag", "cams_dust_diff1")
        _add_lag_diff(df, "cams_aod_mean", "_tmp_alag", "cams_aod_diff1")
        df["cams_dust_pm10_ratio"] = np.where(
            df["cams_dust_mean"].notna() & df["PM10"].notna(),
            df["cams_dust_mean"] / np.maximum(df["PM10"], 5.0),
            np.nan,
        )
        df["cams_aod_x_rh"] = df["cams_aod_mean"] * (df["relative_humidity_2m_mean"] / 100.0)

    # 4. Merge NASA FIRMS Active Fires & Upwind Smoke Advection (`<=22:59 IST` Day t)
    if firms_path.exists():
        fires = pd.read_parquet(firms_path).drop_duplicates(["City", "Date"])
        df = df.merge(fires, on=["City", "Date"], how="left")
        _add_lag_diff(df, "fire_upwind_frp", "_tmp_flag", "fire_upwind_diff1")
        fc_or_obs_ws = df["fc_t1_wind_mean"].combine_first(df["wind_speed_10m_mean"]) if "fc_t1_wind_mean" in df.columns else df["wind_speed_10m_mean"]
        df["fire_smoke_trap_idx"] = (
            np.log1p(df["fire_upwind_frp"])
            * (500.0 / np.maximum(df["blh_eve_20_23"], 60.0))
            / np.maximum(df["wind_speed_10m_mean"], 1.5)
        )
        df["fire_advection_nwp"] = np.log1p(df["fire_upwind_frp"]) / np.maximum(fc_or_obs_ws, 1.5)

    df.drop(columns=["_dt"], inplace=True)
    out_v33 = DATA_PROCESSED_DIR / "airseva_v33_supervised.parquet"
    tmp_v33 = out_v33.with_suffix(".tmp.parquet")
    df.to_parquet(tmp_v33, index=False)
    tmp_v33.replace(out_v33)

    # 5. Separately construct `06:00 IST Same-Day Morning` supervised dataset (Task 3)
    morn_df = pd.read_parquet(morn_path).drop_duplicates(["City", "Target_Date"]).rename(columns={"Target_Date": "Target_Date_h1"})
    df_06 = df.merge(morn_df, on=["City", "Target_Date_h1"], how="left")
    if "blh_early_00_05" in wx.columns:
        blh_early = wx[["City", "Date", "blh_early_00_05"]].rename(
            columns={"Date": "Target_Date_h1", "blh_early_00_05": "morn_blh_early_00_05"}
        )
        df_06 = df_06.merge(blh_early, on=["City", "Target_Date_h1"], how="left")
    else:
        df_06["morn_blh_early_00_05"] = np.nan

    df_06["morn_aqi_minus_prev_day"] = df_06["morn_AQI_04_05"] - df_06["AQI"]
    df_06["morn_aqi_minus_prev_eve"] = df_06["morn_AQI_04_05"] - df_06["AQI_evening_20_23"]
    df_06["morn_pm25_trap"] = df_06["morn_PM25_04_05"] / np.maximum(df_06["morn_blh_early_00_05"], 40.0)
    df_06["morn_ws_drop_vs_prev"] = df_06["morn_WS_04_05"] - df_06["wind_speed_10m_mean"]

    out_06 = DATA_PROCESSED_DIR / "airseva_v33_morning06_supervised.parquet"
    tmp_06 = out_06.with_suffix(".tmp.parquet")
    df_06.to_parquet(tmp_06, index=False)
    tmp_06.replace(out_06)

    # Coverage audit summary across historical periods
    def _cov(sub: pd.DataFrame) -> Dict[str, float]:
        if len(sub) == 0:
            return {}
        return {
            "n_rows": int(len(sub)),
            "blh_pct": round(float(sub["blh_mean"].notna().mean() * 100), 2),
            "era5_temp_pct": round(float(sub["temperature_2m_mean"].notna().mean() * 100), 2),
            "nwp_fc_t1_pct": round(float(sub["fc_t1_wind_mean"].notna().mean() * 100), 2) if "fc_t1_wind_mean" in sub else 0.0,
            "cams_dust_pct": round(float(sub["cams_dust_mean"].notna().mean() * 100), 2) if "cams_dust_mean" in sub else 0.0,
            "firms_fire_pct": round(float(sub["fire_upwind_frp"].notna().mean() * 100), 2) if "fire_upwind_frp" in sub else 0.0,
        }

    coverage_report = {
        "built_in_sec": round(time.time() - t0, 2),
        "v33_2300_shape": [int(df.shape[0]), int(df.shape[1])],
        "v33_0600_shape": [int(df_06.shape[0]), int(df_06.shape[1])],
        "overall": _cov(df),
        "train_2015_2023": _cov(df[df["Target_Date_h1"] <= "2023-12-31"]),
        "val_2024": _cov(df[(df["Target_Date_h1"] >= "2024-01-01") & (df["Target_Date_h1"] <= "2024-12-31")]),
        "test_2025": _cov(df[(df["Target_Date_h1"] >= "2025-01-01") & (df["Target_Date_h1"] <= "2025-12-31")]),
        "test_2026": _cov(df[df["Target_Date_h1"] >= "2026-01-01"]),
        "morning_06h_2025_pct": round(float(df_06[(df_06["Target_Date_h1"] >= "2025-01-01") & (df_06["Target_Date_h1"] <= "2025-12-31")]["morn_AQI_04_05"].notna().mean() * 100), 2),
        "morning_06h_2026_pct": round(float(df_06[df_06["Target_Date_h1"] >= "2026-01-01"]["morn_AQI_04_05"].notna().mean() * 100), 2),
    }
    rep_path = DATA_PROCESSED_DIR / "v33_dataset_coverage_report.json"
    rep_path.write_text(json.dumps(coverage_report, indent=2), encoding="utf-8")
    print(json.dumps(coverage_report, indent=2), flush=True)
    return coverage_report


if __name__ == "__main__":
    build_v33_supervised_datasets()
