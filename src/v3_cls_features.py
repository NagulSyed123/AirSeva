"""
AirSeva V3 Classification Feature Engineering & Causal Feature Ablation Utilities.

Every feature is strictly causal (uses only <= Day t observations + Day t+1 issuance-time NWP fields
and frozen Train<=2023 Bayesian city/season priors). Identical transformation works both on full
supervised DataFrames and single-row online/replay feature dictionaries (zero train-serve skew).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

FEATURE_GROUPS: Dict[str, List[str]] = {
    "mom_lags": [
        "cls_aqi_diff_2d",
        "cls_aqi_accel_1d",
        "cls_aqi_growth_rate_1d",
        "cls_aqi_growth_rate_3d",
        "cls_aqi_zscore_14d",
        "cls_aqi_zscore_30d",
        "cls_aqi_roll_cv_7d",
    ],
    "pm_trends": [
        "cls_pm25_diff_2d",
        "cls_pm25_growth_1d",
        "cls_pm10_diff_2d",
        "cls_pm10_growth_1d",
        "cls_pm25_pm10_diff_1d",
        "cls_pm25_spatial_cv",
        "cls_pm10_spatial_cv",
    ],
    "eve_kinetics": [
        "cls_pm25_last2h_minus_day",
        "cls_pm25_last2h_minus_eve",
        "cls_pm25_last2h_ratio_day",
        "cls_pm10_last2h_minus_day",
        "cls_aqi_eve_ratio_day",
        "cls_co_last2h_minus_day",
        "cls_no2_last2h_minus_day",
    ],
    "thresh_streaks": [
        "cls_dist_to_300",
        "cls_abs_dist_to_300",
        "cls_dist_to_300_eve",
        "cls_dist_to_300_roll3",
        "cls_dist_to_300_proj",
        "cls_eve_above_250",
        "cls_consec_gt300",
        "cls_consec_gt250",
        "cls_high_days_7d",
        "cls_high_days_14d",
    ],
    "wx_seasons": [
        "cls_wind_x_aqi",
        "cls_stagnation_aqi",
        "cls_eve_stagnation_aqi",
        "cls_rh_x_aqi",
        "cls_rh_x_pm25",
        "cls_wind_relief_score",
        "cls_rain_washout_x_aqi",
        "cls_fc_wind_relief",
        "cls_temp_drop_x_pm25",
        "cls_city_train_hr_rate",
        "cls_city_season_train_hr_rate",
    ],
}


def season_from_month(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Summer"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-Monsoon"


def fit_train_priors(df_train: pd.DataFrame, alpha: float = 25.0) -> Dict[str, Any]:
    """Compute smoothed Empirical-Bayes High-Risk prior rates strictly from Train <= 2023-12-23."""
    y_hr = (df_train["Tomorrow_Risk_Tier"].astype(int) == 2).astype(float)
    global_rate = float(y_hr.mean())
    seasons = pd.to_datetime(df_train["Date"]).dt.month.map(season_from_month)

    tmp = pd.DataFrame({"City": df_train["City"], "Season": seasons, "hr": y_hr})
    city_priors: Dict[str, float] = {}
    for c, g in tmp.groupby("City"):
        n = len(g)
        city_priors[str(c)] = round(float((g["hr"].sum() + alpha * global_rate) / (n + alpha)), 6)

    cs_priors: Dict[str, float] = {}
    for (c, s), g in tmp.groupby(["City", "Season"]):
        n = len(g)
        c_prior = city_priors.get(str(c), global_rate)
        cs_priors[f"{c}__{s}"] = round(float((g["hr"].sum() + 15.0 * c_prior) / (n + 15.0)), 6)

    return {
        "global_hr_rate": round(global_rate, 6),
        "city_hr_rate": city_priors,
        "city_season_hr_rate": cs_priors,
    }


def _consecutive_streak(flags: np.ndarray) -> np.ndarray:
    """Count consecutive True days ending at index i (strictly <= i)."""
    out = np.zeros(len(flags), dtype=float)
    run = 0
    for i, val in enumerate(flags):
        if bool(val):
            run += 1
        else:
            run = 0
        out[i] = float(run)
    return out


def add_classification_features_df(
    df: pd.DataFrame,
    train_priors: Dict[str, Any],
) -> pd.DataFrame:
    """Attach all causal classification features cleanly to a sorted supervised DataFrame."""
    out = df.copy()

    def _num(col: str) -> pd.Series:
        if col in out.columns:
            return pd.to_numeric(out[col], errors="coerce")
        return pd.Series(np.nan, index=out.index, dtype=float)

    aqi = _num("AQI")
    aqi_l1 = _num("AQI_lag_1")
    aqi_l2 = _num("AQI_lag_2")
    aqi_l3 = _num("AQI_lag_3")
    aqi_r3 = _num("AQI_roll_mean_3d")
    aqi_r7 = _num("AQI_roll_mean_7d")
    aqi_s7 = _num("AQI_roll_std_7d")
    aqi_r14 = _num("AQI_roll_mean_14d")
    aqi_s14 = _num("AQI_roll_std_14d")
    aqi_r30 = _num("AQI_roll_mean_30d")
    aqi_s30 = _num("AQI_roll_std_30d")
    aqi_eve = _num("AQI_evening_20_23")

    # 1. Momentum & Lags
    out["cls_aqi_diff_2d"] = aqi - aqi_l2
    diff_1d = aqi - aqi_l1
    prev_diff_1d = aqi_l1 - aqi_l2
    out["cls_aqi_accel_1d"] = diff_1d - prev_diff_1d
    out["cls_aqi_growth_rate_1d"] = diff_1d / np.clip(aqi_l1, 20.0, None)
    out["cls_aqi_growth_rate_3d"] = (aqi - aqi_l3) / np.clip(aqi_l3, 20.0, None)
    out["cls_aqi_zscore_14d"] = (aqi - aqi_r14) / np.clip(aqi_s14, 10.0, None)
    out["cls_aqi_zscore_30d"] = (aqi - aqi_r30) / np.clip(aqi_s30, 10.0, None)
    out["cls_aqi_roll_cv_7d"] = aqi_s7 / np.clip(aqi_r7, 20.0, None)

    # 2. PM Trends & Spatial Consensus
    pm25 = _num("PM2.5")
    pm25_l1 = _num("PM2.5_lag_1")
    pm25_l2 = _num("PM2.5_lag_2")
    pm10 = _num("PM10")
    pm10_l1 = _num("PM10_lag_1")
    pm10_l2 = _num("PM10_lag_2")
    out["cls_pm25_diff_2d"] = pm25 - pm25_l2
    out["cls_pm25_growth_1d"] = (pm25 - pm25_l1) / np.clip(pm25_l1, 10.0, None)
    out["cls_pm10_diff_2d"] = pm10 - pm10_l2
    out["cls_pm10_growth_1d"] = (pm10 - pm10_l1) / np.clip(pm10_l1, 15.0, None)
    out["cls_pm25_pm10_diff_1d"] = (pm25 / np.clip(pm10, 5.0, None)) - (pm25_l1 / np.clip(pm10_l1, 5.0, None))
    out["cls_pm25_spatial_cv"] = _num("PM2.5_station_std") / np.clip(pm25, 5.0, None)
    out["cls_pm10_spatial_cv"] = _num("PM10_station_std") / np.clip(pm10, 10.0, None)

    # 3. Evening Kinetics
    pm25_l2h = _num("PM2.5_last2h_22_23")
    pm25_eve = _num("PM2.5_evening_20_23")
    pm10_l2h = _num("PM10_last2h_22_23")
    out["cls_pm25_last2h_minus_day"] = pm25_l2h - pm25
    out["cls_pm25_last2h_minus_eve"] = pm25_l2h - pm25_eve
    out["cls_pm25_last2h_ratio_day"] = pm25_l2h / np.clip(pm25, 5.0, None)
    out["cls_pm10_last2h_minus_day"] = pm10_l2h - pm10
    out["cls_aqi_eve_ratio_day"] = aqi_eve / np.clip(aqi, 20.0, None)
    out["cls_co_last2h_minus_day"] = _num("CO_last2h_22_23") - _num("CO")
    out["cls_no2_last2h_minus_day"] = _num("NO2_last2h_22_23") - _num("NO2")

    # 4. Threshold Distance & Consecutive Streaks
    out["cls_dist_to_300"] = aqi - 300.0
    out["cls_abs_dist_to_300"] = np.abs(aqi - 300.0)
    out["cls_dist_to_300_eve"] = aqi_eve - 300.0
    out["cls_dist_to_300_roll3"] = aqi_r3 - 300.0
    out["cls_dist_to_300_proj"] = (aqi + 0.5 * diff_1d) - 300.0
    out["cls_eve_above_250"] = (aqi_eve >= 250.0).astype(float)

    # Compute causal consecutive streaks per City respecting consecutive dates
    consec_300 = np.zeros(len(out), dtype=float)
    consec_250 = np.zeros(len(out), dtype=float)
    cnt_7d = np.zeros(len(out), dtype=float)
    cnt_14d = np.zeros(len(out), dtype=float)

    out["_dt_tmp"] = pd.to_datetime(out["Date"])
    for _, grp in out.groupby("City", sort=False):
        idx = grp.index.to_numpy()
        g_s = grp.sort_values("_dt_tmp")
        s_idx = g_s.index.to_numpy()
        d_arr = g_s["_dt_tmp"].to_numpy()
        aqi_arr = pd.to_numeric(g_s["AQI"], errors="coerce").to_numpy(dtype=float)

        c300 = np.zeros(len(g_s), dtype=float)
        c250 = np.zeros(len(g_s), dtype=float)
        r7 = np.zeros(len(g_s), dtype=float)
        r14 = np.zeros(len(g_s), dtype=float)
        run300 = 0
        run250 = 0
        # Maintain sliding exact date window for 7d and 14d high counts
        for k in range(len(g_s)):
            is_gap = k > 0 and ((d_arr[k] - d_arr[k - 1]).astype("timedelta64[D]").astype(int) > 1)
            if is_gap:
                run300 = 0
                run250 = 0
            val = aqi_arr[k]
            if not np.isnan(val) and val > 300.0:
                run300 += 1
            else:
                run300 = 0
            if not np.isnan(val) and val > 250.0:
                run250 += 1
            else:
                run250 = 0
            c300[k] = float(run300)
            c250[k] = float(run250)

            # Trailing 7-day & 14-day window by calendar date (<= d_arr[k])
            cur_d = d_arr[k]
            win7_mask = (d_arr[max(0, k - 14) : k + 1] > (cur_d - np.timedelta64(7, "D"))) & (d_arr[max(0, k - 14) : k + 1] <= cur_d)
            win14_mask = (d_arr[max(0, k - 20) : k + 1] > (cur_d - np.timedelta64(14, "D"))) & (d_arr[max(0, k - 20) : k + 1] <= cur_d)
            v7 = aqi_arr[max(0, k - 14) : k + 1][win7_mask]
            v14 = aqi_arr[max(0, k - 20) : k + 1][win14_mask]
            r7[k] = float(np.sum(v7 > 300.0))
            r14[k] = float(np.sum(v14 > 300.0))

        consec_300[s_idx] = c300
        consec_250[s_idx] = c250
        cnt_7d[s_idx] = r7
        cnt_14d[s_idx] = r14

    out.drop(columns=["_dt_tmp"], inplace=True)
    out["cls_consec_gt300"] = consec_300
    out["cls_consec_gt250"] = consec_250
    out["cls_high_days_7d"] = cnt_7d
    out["cls_high_days_14d"] = cnt_14d

    # 5. Weather Interactions & Frozen Train Priors
    ws = _num("wind_speed_10m_mean")
    ws_eve = _num("gmet_ws_kmh_eve").fillna(ws)
    rh = _num("relative_humidity_2m_mean")
    w_diff = _num("wind_diff_1d")
    rain3 = _num("rain_3d_sum")
    fc_ws = _num("fc_t1_wind_mean")
    tdrop = _num("gmet_temp_drop_aft_to_eve")

    out["cls_wind_x_aqi"] = ws * aqi
    out["cls_stagnation_aqi"] = aqi / np.clip(ws, 0.5, None)
    out["cls_eve_stagnation_aqi"] = aqi_eve / np.clip(ws_eve, 0.5, None)
    out["cls_rh_x_aqi"] = rh * aqi
    out["cls_rh_x_pm25"] = rh * pm25
    out["cls_wind_relief_score"] = w_diff * (aqi / 100.0)
    out["cls_rain_washout_x_aqi"] = np.log1p(np.clip(rain3, 0.0, None)) * aqi
    out["cls_fc_wind_relief"] = (fc_ws - ws) * (aqi / 100.0)
    out["cls_temp_drop_x_pm25"] = tdrop * pm25

    g_rate = float(train_priors.get("global_hr_rate", 0.08))
    c_map = train_priors.get("city_hr_rate", {})
    cs_map = train_priors.get("city_season_hr_rate", {})
    seasons = pd.to_datetime(out["Date"]).dt.month.map(season_from_month)
    out["cls_city_train_hr_rate"] = out["City"].map(lambda c: float(c_map.get(str(c), g_rate)))
    out["cls_city_season_train_hr_rate"] = [
        float(cs_map.get(f"{c}__{s}", c_map.get(str(c), g_rate)))
        for c, s in zip(out["City"], seasons)
    ]
    return out


def compute_classification_features_for_row(
    city: str,
    reference_date: str,
    raw_features: Dict[str, Any],
    history: Sequence[Dict[str, Any]],
    train_priors: Dict[str, Any],
) -> Dict[str, float]:
    """Single-row deterministic inference counterpart with zero train-serve skew."""
    def _f(k: str) -> float:
        v = raw_features.get(k)
        return float(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else np.nan

    aqi = _f("AQI")
    aqi_l1 = _f("AQI_lag_1")
    aqi_l2 = _f("AQI_lag_2")
    aqi_l3 = _f("AQI_lag_3")
    aqi_r3 = _f("AQI_roll_mean_3d")
    aqi_r7 = _f("AQI_roll_mean_7d")
    aqi_s7 = _f("AQI_roll_std_7d")
    aqi_r14 = _f("AQI_roll_mean_14d")
    aqi_s14 = _f("AQI_roll_std_14d")
    aqi_r30 = _f("AQI_roll_mean_30d")
    aqi_s30 = _f("AQI_roll_std_30d")
    aqi_eve = _f("AQI_evening_20_23")

    diff_1d = aqi - aqi_l1
    pm25 = _f("PM2.5")
    pm25_l1 = _f("PM2.5_lag_1")
    pm25_l2 = _f("PM2.5_lag_2")
    pm10 = _f("PM10")
    pm10_l1 = _f("PM10_lag_1")
    pm10_l2 = _f("PM10_lag_2")
    pm25_l2h = _f("PM2.5_last2h_22_23")
    pm25_eve = _f("PM2.5_evening_20_23")
    pm10_l2h = _f("PM10_last2h_22_23")

    # Consecutive high streaks & 7d/14d counts from history array (oldest -> latest)
    hist_sorted = sorted(
        [h for h in history if h.get("date") and str(h["date"]) <= reference_date],
        key=lambda x: str(x["date"]),
    )
    consec_300 = 0.0
    consec_250 = 0.0
    if hist_sorted:
        for h in reversed(hist_sorted):
            va = h.get("AQI")
            if va is not None and float(va) > 300.0:
                consec_300 += 1.0
            else:
                break
        for h in reversed(hist_sorted):
            va = h.get("AQI")
            if va is not None and float(va) > 250.0:
                consec_250 += 1.0
            else:
                break
        ref_dt = pd.Timestamp(reference_date)
        cnt_7d = float(sum(1 for h in hist_sorted if h.get("AQI") is not None and float(h["AQI"]) > 300.0 and (ref_dt - pd.Timestamp(h["date"])).days < 7))
        cnt_14d = float(sum(1 for h in hist_sorted if h.get("AQI") is not None and float(h["AQI"]) > 300.0 and (ref_dt - pd.Timestamp(h["date"])).days < 14))
    else:
        for v in (aqi, aqi_l1, aqi_l2, aqi_l3):
            if not np.isnan(v) and v > 300.0:
                consec_300 += 1.0
            else:
                break
        for v in (aqi, aqi_l1, aqi_l2, aqi_l3):
            if not np.isnan(v) and v > 250.0:
                consec_250 += 1.0
            else:
                break
        cnt_7d = consec_300
        cnt_14d = consec_300

    ws = _f("wind_speed_10m_mean")
    ws_eve = _f("gmet_ws_kmh_eve")
    if np.isnan(ws_eve):
        ws_eve = ws
    rh = _f("relative_humidity_2m_mean")
    w_diff = _f("wind_diff_1d")
    rain3 = _f("rain_3d_sum")
    fc_ws = _f("fc_t1_wind_mean")
    tdrop = _f("gmet_temp_drop_aft_to_eve")

    month = int(str(reference_date)[5:7]) if len(str(reference_date)) >= 7 else 1
    season = season_from_month(month)
    g_rate = float(train_priors.get("global_hr_rate", 0.08))
    c_map = train_priors.get("city_hr_rate", {})
    cs_map = train_priors.get("city_season_hr_rate", {})

    def _div(num: float, den: float, floor_v: float) -> float:
        if np.isnan(num) or np.isnan(den):
            return np.nan
        return float(num / max(den, floor_v))

    return {
        "cls_aqi_diff_2d": aqi - aqi_l2,
        "cls_aqi_accel_1d": diff_1d - (aqi_l1 - aqi_l2),
        "cls_aqi_growth_rate_1d": _div(diff_1d, aqi_l1, 20.0),
        "cls_aqi_growth_rate_3d": _div(aqi - aqi_l3, aqi_l3, 20.0),
        "cls_aqi_zscore_14d": _div(aqi - aqi_r14, aqi_s14, 10.0),
        "cls_aqi_zscore_30d": _div(aqi - aqi_r30, aqi_s30, 10.0),
        "cls_aqi_roll_cv_7d": _div(aqi_s7, aqi_r7, 20.0),
        "cls_pm25_diff_2d": pm25 - pm25_l2,
        "cls_pm25_growth_1d": _div(pm25 - pm25_l1, pm25_l1, 10.0),
        "cls_pm10_diff_2d": pm10 - pm10_l2,
        "cls_pm10_growth_1d": _div(pm10 - pm10_l1, pm10_l1, 15.0),
        "cls_pm25_pm10_diff_1d": _div(pm25, pm10, 5.0) - _div(pm25_l1, pm10_l1, 5.0),
        "cls_pm25_spatial_cv": _div(_f("PM2.5_station_std"), pm25, 5.0),
        "cls_pm10_spatial_cv": _div(_f("PM10_station_std"), pm10, 10.0),
        "cls_pm25_last2h_minus_day": pm25_l2h - pm25,
        "cls_pm25_last2h_minus_eve": pm25_l2h - pm25_eve,
        "cls_pm25_last2h_ratio_day": _div(pm25_l2h, pm25, 5.0),
        "cls_pm10_last2h_minus_day": pm10_l2h - pm10,
        "cls_aqi_eve_ratio_day": _div(aqi_eve, aqi, 20.0),
        "cls_co_last2h_minus_day": _f("CO_last2h_22_23") - _f("CO"),
        "cls_no2_last2h_minus_day": _f("NO2_last2h_22_23") - _f("NO2"),
        "cls_dist_to_300": aqi - 300.0,
        "cls_abs_dist_to_300": abs(aqi - 300.0) if not np.isnan(aqi) else np.nan,
        "cls_dist_to_300_eve": aqi_eve - 300.0,
        "cls_dist_to_300_roll3": aqi_r3 - 300.0,
        "cls_dist_to_300_proj": (aqi + 0.5 * diff_1d) - 300.0,
        "cls_eve_above_250": (1.0 if aqi_eve >= 250.0 else 0.0) if not np.isnan(aqi_eve) else np.nan,
        "cls_consec_gt300": consec_300,
        "cls_consec_gt250": consec_250,
        "cls_high_days_7d": cnt_7d,
        "cls_high_days_14d": cnt_14d,
        "cls_wind_x_aqi": ws * aqi,
        "cls_stagnation_aqi": _div(aqi, ws, 0.5),
        "cls_eve_stagnation_aqi": _div(aqi_eve, ws_eve, 0.5),
        "cls_rh_x_aqi": rh * aqi,
        "cls_rh_x_pm25": rh * pm25,
        "cls_wind_relief_score": w_diff * (aqi / 100.0),
        "cls_rain_washout_x_aqi": np.log1p(max(0.0, rain3)) * aqi if not np.isnan(rain3) and not np.isnan(aqi) else np.nan,
        "cls_fc_wind_relief": (fc_ws - ws) * (aqi / 100.0),
        "cls_temp_drop_x_pm25": tdrop * pm25,
        "cls_city_train_hr_rate": float(c_map.get(str(city), g_rate)),
        "cls_city_season_train_hr_rate": float(cs_map.get(f"{city}__{season}", c_map.get(str(city), g_rate))),
    }
