"""
Unified feature engineering shared identically by batch training AND live/historical inference.
Strictly past-only feature construction with programmatic anti-leakage calendar assertions.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import CORE_DAILY_POLLUTANTS, POLLUTANT_FEATURE_COLS, WEATHER_FEATURE_COLS
from src.preprocessing import clean_city_day_dataframe, map_risk_tier


def compute_weather_features(wx_df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal daily weather features & trailing 1-to-3 day meteorological shifts."""
    df = wx_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["City", "Date"]).drop_duplicates(["City", "Date"]).reset_index(drop=True)
    gw = df.groupby("City")

    df["temp_diurnal_range"] = df["temperature_2m_max"] - df["temperature_2m_min"]
    df["dewpoint_depression"] = df["temperature_2m_mean"] - df["dew_point_2m_mean"]
    df["wind_dir_sin"] = np.sin(np.deg2rad(df["wind_direction_10m_dominant"]))
    df["wind_dir_cos"] = np.cos(np.deg2rad(df["wind_direction_10m_dominant"]))
    df["pressure_diff_1d"] = df["surface_pressure_mean"] - gw["surface_pressure_mean"].shift(1)
    df["wind_diff_1d"] = df["wind_speed_10m_mean"] - gw["wind_speed_10m_mean"].shift(1)
    df["temp_diff_1d"] = df["temperature_2m_mean"] - gw["temperature_2m_mean"].shift(1)
    df["rain_3d_sum"] = gw["precipitation_sum"].transform(lambda x: x.rolling(3, min_periods=1).sum())
    df["wind_3d_mean"] = gw["wind_speed_10m_mean"].transform(lambda x: x.rolling(3, min_periods=1).mean())
    return df


def build_supervised_dataset(
    raw_city_day: pd.DataFrame,
    raw_weather: pd.DataFrame,
    include_horizons: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Build strictly zero-leakage consecutive daily supervised training table:
    - Continuous freq='D' grid per city (never bridging across unobserved days)
    - Tomorrow targets shifted -1D (plus optional multi-horizon targets -2D..-7D)
    - Strictly past lags (1, 2, 3, 7 days) & trailing rolling averages (shift(1).rolling)
    """
    clean_aq, aq_audit = clean_city_day_dataframe(raw_city_day)

    city_daily_dfs = []
    for city, grp in clean_aq.groupby("City"):
        grp = grp.set_index("Date")
        full_idx = pd.date_range(start=grp.index.min(), end=grp.index.max(), freq="D")
        grp_re = grp.reindex(full_idx)
        grp_re["City"] = city
        grp_re["Date"] = grp_re.index
        city_daily_dfs.append(grp_re)

    daily_df = pd.concat(city_daily_dfs, ignore_index=True).sort_values(["City", "Date"]).reset_index(drop=True)
    g = daily_df.groupby("City")

    # Targets: Next-day AQI, Risk Tier, and individual next-day pollutant targets
    daily_df["Tomorrow_AQI"] = g["AQI"].shift(-1)
    daily_df["Tomorrow_Date"] = g["Date"].shift(-1)
    daily_df["Tomorrow_Risk"] = daily_df["Tomorrow_AQI"].apply(
        lambda x: np.nan if pd.isnull(x) else map_risk_tier(float(x))
    )

    for pol in CORE_DAILY_POLLUTANTS:
        col_safe = pol.replace(".", "")
        daily_df[f"Tomorrow_{col_safe}"] = g[pol].shift(-1)

    if include_horizons:
        for h in range(1, 8):
            daily_df[f"Target_AQI_h{h}"] = g["AQI"].shift(-h)
            daily_df[f"Target_Date_h{h}"] = g["Date"].shift(-h)

    # Strictly causal past lags & trailing rolling means
    for lag in [1, 2, 3, 7]:
        daily_df[f"AQI_lag_{lag}"] = g["AQI"].shift(lag)
        daily_df[f"PM25_lag_{lag}"] = g["PM2.5"].shift(lag)
        daily_df[f"Date_lag_{lag}"] = g["Date"].shift(lag)

    daily_df["AQI_roll_3D"] = g["AQI"].transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())
    daily_df["AQI_roll_7D"] = g["AQI"].transform(lambda x: x.shift(1).rolling(7, min_periods=1).mean())
    daily_df["PM25_roll_3D"] = g["PM2.5"].transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())
    daily_df["PM25_roll_7D"] = g["PM2.5"].transform(lambda x: x.shift(1).rolling(7, min_periods=1).mean())

    daily_df["PM_Ratio"] = (daily_df["PM2.5"] / (daily_df["PM10"] + 1e-4)).clip(0.0, 1.5)
    daily_df["Combustion_Proxy"] = (
        daily_df["NO2"].fillna(0.0) + daily_df["SO2"].fillna(0.0) + daily_df["CO"].fillna(0.0)
    )

    daily_df["Month"] = daily_df["Date"].dt.month
    daily_df["DayOfWeek"] = daily_df["Date"].dt.dayofweek
    daily_df["IsWeekend"] = daily_df["DayOfWeek"].isin([5, 6]).astype(int)
    daily_df["Month_Sin"] = np.sin(2 * np.pi * daily_df["Month"] / 12.0)
    daily_df["Month_Cos"] = np.cos(2 * np.pi * daily_df["Month"] / 12.0)
    daily_df["DayOfWeek_Sin"] = np.sin(2 * np.pi * daily_df["DayOfWeek"] / 7.0)
    daily_df["DayOfWeek_Cos"] = np.cos(2 * np.pi * daily_df["DayOfWeek"] / 7.0)

    wx_feat_df = compute_weather_features(raw_weather)
    daily_merged = daily_df.merge(
        wx_feat_df[["City", "Date"] + WEATHER_FEATURE_COLS],
        on=["City", "Date"],
        how="left",
    )

    sup_df = daily_merged.dropna(subset=["AQI", "Tomorrow_AQI", "AQI_lag_1", "AQI_lag_7"]).reset_index(drop=True)

    # Mandatory calendar integrity assertions
    assert ((sup_df["Tomorrow_Date"] - sup_df["Date"]) == pd.Timedelta(days=1)).all()
    assert ((sup_df["Date"] - sup_df["Date_lag_1"]) == pd.Timedelta(days=1)).all()
    assert ((sup_df["Date"] - sup_df["Date_lag_7"]) == pd.Timedelta(days=7)).all()
    assert sup_df["wind_speed_10m_mean"].isna().sum() == 0

    return daily_merged, sup_df, aq_audit


def build_single_day_feature_dict(
    daily_aq_records: List[Dict[str, Any]],
    daily_wx_records: List[Dict[str, Any]],
    reference_date: str,
) -> Tuple[Optional[Dict[str, Optional[float]]], List[str]]:
    """
    Construct the EXACT training-consistent feature dictionary for a single target prediction issuance day
    from ordered trailing daily AQ records and trailing daily weather records.
    Returns (features_or_None, missing_feature_names). Zero fabricated pollutant defaults.
    """
    if not daily_aq_records or not daily_wx_records:
        return None, ["daily_aq_records", "daily_wx_records"]

    aq_by_date = {r["date"]: r for r in daily_aq_records if r.get("date") <= reference_date}
    wx_by_date = {r["date"]: r for r in daily_wx_records if r.get("date") <= reference_date}
    ref_aq = aq_by_date.get(reference_date)
    ref_wx = wx_by_date.get(reference_date)

    if ref_aq is None or ref_aq.get("AQI") is None or ref_wx is None:
        return None, ["today_aqi_or_weather"]

    ref_dt = pd.to_datetime(reference_date)

    def _lag_val(days_back: int, field: str) -> Optional[float]:
        d_str = (ref_dt - pd.Timedelta(days=days_back)).strftime("%Y-%m-%d")
        rec = aq_by_date.get(d_str)
        if rec is None or rec.get(field) is None:
            return None
        return float(rec[field])

    aqi_today = min(500.0, max(0.0, float(ref_aq["AQI"])))
    aqi_lag_1 = _lag_val(1, "AQI")
    aqi_lag_2 = _lag_val(2, "AQI")
    aqi_lag_3 = _lag_val(3, "AQI")
    aqi_lag_7 = _lag_val(7, "AQI")

    pm25 = ref_aq.get("PM2.5")
    pm10 = ref_aq.get("PM10")
    no2 = ref_aq.get("NO2")
    so2 = ref_aq.get("SO2")
    co = ref_aq.get("CO")
    o3 = ref_aq.get("O3")

    pm25_lag_1 = _lag_val(1, "PM2.5")
    pm25_lag_2 = _lag_val(2, "PM2.5")
    pm25_lag_7 = _lag_val(7, "PM2.5")

    trail_aqi_3 = [v for v in (_lag_val(d, "AQI") for d in (1, 2, 3)) if v is not None]
    trail_aqi_7 = [v for v in (_lag_val(d, "AQI") for d in range(1, 8)) if v is not None]
    trail_pm_3 = [v for v in (_lag_val(d, "PM2.5") for d in (1, 2, 3)) if v is not None]
    trail_pm_7 = [v for v in (_lag_val(d, "PM2.5") for d in range(1, 8)) if v is not None]

    # Weather shifts using strictly reference_date and prior calendar days
    wx_yest = wx_by_date.get((ref_dt - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), {})
    wx_trail_3 = [
        wx_by_date[(ref_dt - pd.Timedelta(days=d)).strftime("%Y-%m-%d")]
        for d in (0, 1, 2)
        if (ref_dt - pd.Timedelta(days=d)).strftime("%Y-%m-%d") in wx_by_date
    ]

    tmax = ref_wx.get("temperature_2m_max")
    tmin = ref_wx.get("temperature_2m_min")
    tmean = ref_wx.get("temperature_2m_mean")
    dewp = ref_wx.get("dew_point_2m_mean")
    rh = ref_wx.get("relative_humidity_2m_mean")
    press = ref_wx.get("surface_pressure_mean")
    precip = ref_wx.get("precipitation_sum")
    rain = ref_wx.get("rain_sum")
    wmax = ref_wx.get("wind_speed_10m_max")
    wmean = ref_wx.get("wind_speed_10m_mean")
    wgust = ref_wx.get("wind_gusts_10m_max")
    wdir = ref_wx.get("wind_direction_10m_dominant")
    srad = ref_wx.get("shortwave_radiation_sum")

    pm_ratio = None
    if pm25 is not None and pm10 is not None:
        pm_ratio = max(0.0, min(1.5, float(pm25) / (float(pm10) + 1e-4)))

    comb_parts = [float(x) for x in (no2, so2, co) if x is not None]
    comb_proxy = sum(comb_parts) if len(comb_parts) == 3 else None

    feat: Dict[str, Optional[float]] = {
        "AQI": round(aqi_today, 2),
        "AQI_lag_1": aqi_lag_1,
        "AQI_lag_2": aqi_lag_2,
        "AQI_lag_3": aqi_lag_3,
        "AQI_lag_7": aqi_lag_7,
        "PM2.5": pm25,
        "PM25_lag_1": pm25_lag_1,
        "PM25_lag_2": pm25_lag_2,
        "PM25_lag_7": pm25_lag_7,
        "PM10": pm10,
        "NO2": no2,
        "CO": co,
        "SO2": so2,
        "O3": o3,
        "PM_Ratio": round(pm_ratio, 4) if pm_ratio is not None else None,
        "Combustion_Proxy": round(comb_proxy, 3) if comb_proxy is not None else None,
        "AQI_roll_3D": round(float(np.mean(trail_aqi_3)), 2) if trail_aqi_3 else None,
        "AQI_roll_7D": round(float(np.mean(trail_aqi_7)), 2) if trail_aqi_7 else None,
        "PM25_roll_3D": round(float(np.mean(trail_pm_3)), 2) if trail_pm_3 else None,
        "PM25_roll_7D": round(float(np.mean(trail_pm_7)), 2) if trail_pm_7 else None,
        "Month_Sin": round(math.sin(2 * math.pi * ref_dt.month / 12.0), 4),
        "Month_Cos": round(math.cos(2 * math.pi * ref_dt.month / 12.0), 4),
        "DayOfWeek_Sin": round(math.sin(2 * math.pi * ref_dt.dayofweek / 7.0), 4),
        "DayOfWeek_Cos": round(math.cos(2 * math.pi * ref_dt.dayofweek / 7.0), 4),
        "IsWeekend": 1.0 if ref_dt.dayofweek in (5, 6) else 0.0,
        "temperature_2m_max": tmax,
        "temperature_2m_min": tmin,
        "temperature_2m_mean": tmean,
        "relative_humidity_2m_mean": rh,
        "dew_point_2m_mean": dewp,
        "surface_pressure_mean": press,
        "precipitation_sum": precip,
        "rain_sum": rain,
        "wind_speed_10m_max": wmax,
        "wind_speed_10m_mean": wmean,
        "wind_gusts_10m_max": wgust,
        "shortwave_radiation_sum": srad,
        "temp_diurnal_range": (round(tmax - tmin, 2) if tmax is not None and tmin is not None else None),
        "dewpoint_depression": (round(tmean - dewp, 2) if tmean is not None and dewp is not None else None),
        "wind_dir_sin": (round(math.sin(math.radians(wdir)), 4) if wdir is not None else None),
        "wind_dir_cos": (round(math.cos(math.radians(wdir)), 4) if wdir is not None else None),
        "pressure_diff_1d": (
            round(press - wx_yest["surface_pressure_mean"], 2)
            if press is not None and wx_yest.get("surface_pressure_mean") is not None
            else None
        ),
        "wind_diff_1d": (
            round(wmean - wx_yest["wind_speed_10m_mean"], 2)
            if wmean is not None and wx_yest.get("wind_speed_10m_mean") is not None
            else None
        ),
        "temp_diff_1d": (
            round(tmean - wx_yest["temperature_2m_mean"], 2)
            if tmean is not None and wx_yest.get("temperature_2m_mean") is not None
            else None
        ),
        "rain_3d_sum": (
            round(sum(float(w["precipitation_sum"]) for w in wx_trail_3 if w.get("precipitation_sum") is not None), 2)
            if wx_trail_3
            else None
        ),
        "wind_3d_mean": (
            round(float(np.mean([float(w["wind_speed_10m_mean"]) for w in wx_trail_3 if w.get("wind_speed_10m_mean") is not None])), 2)
            if any(w.get("wind_speed_10m_mean") is not None for w in wx_trail_3)
            else None
        ),
    }

    missing_cols = [col for col in (POLLUTANT_FEATURE_COLS + WEATHER_FEATURE_COLS) if feat.get(col) is None]
    return feat, missing_cols
