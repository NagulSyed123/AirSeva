"""
AirSeva V3.8 — Strictly Leak-Free (`<= 22:59 IST`, ZERO `hour == 23`) Next-Day Optimization.

Executes Task 2 (Temporal Audit Fix) & Task 3 (High-Risk Recall Optimization s.t. Precision >= 85%):
  1. Rebuilds all Day-t CPCB, evening kinetics, station spread, local gmet, & spatial features
     strictly from hours `00..22 IST` (`v38_*`) and uses `<= t-1` completed history + `t+1` pre-issued
     NWP forecasts (`ZERO` `hour == 23` observations anywhere!).
  2. Quantifies exact temporal-audit effect on `Val-Cal-Ext 2024`:
     `V3.3_Clean22h` vs `V3.8_Strict22h_ZeroDayTERA5` vs `V3.8_Strict22h_+DayTERA5` vs Legacy `V3.7 (<=23h)`.
  3. Decouples Regression Champion (`MSE/R²` optimal) from Boundary-Weighted Exceedance + Clean/Cost
     Classification Champion (strictly calibrated on `Val-Opt` odd 2024 months via 1D Platt scaling
     and simplex-averaged; threshold frozen strictly on disjoint `Val-Cal-Ext 2024` at `Prec >= 85.2%`).
  4. Reports single-pass frozen evaluation across `Test All 2025-2026`, `Test 2025`, `Sep-Nov 2026`,
     and `Unseen-12B (00..22h)`, INCLUDING exact **precision-matched** comparison (`~79%`, `~83%`,
     `>=85%`) vs `V3.3` & `V3.7`, TreeSHAP additivity verification, and block-bootstrap CIs.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_v3_classification_baseline import compute_detailed_metrics  # noqa: E402
from scripts.run_v33_final_verification import block_bootstrap_paired  # noqa: E402
from src.preprocessing import calc_cpcb_sub_index  # noqa: E402
from src.uncertainty import SplitConformalIntervalCalibrator  # noqa: E402
from src.v3_cls_features import add_classification_features_df, season_from_month  # noqa: E402
from src.v3_train_pipeline import regression_metrics  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "reports" / "v38_opt"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"

# Columns containing hour==23 Day-t ground/met/spatial measurements MUST NEVER enter V3.8 features!
FORBIDDEN_H23_PATTERNS = (
    "_20_23", "_22_23", "_23h", "_24h", "evening_minus_mean", "evening_minus_afternoon",
    "evening_ratio_afternoon", "hourly_std", "diurnal_amp", "gmet_ws_kmh_", "gmet_rh_",
    "gmet_temp_", "gmet_sr_", "gmet_bp_", "gmet_rf_", "gmet_wd_", "stn_p", "stn_max",
    "stn_frac", "stn_iqr", "sp_nbr_idw_aqi", "sp_nbr_idw_eve", "sp_nbr_idw_diff1",
    "sp_basin_mean_", "sp_basin_gt250_frac", "sp_near_aqi", "sp_near_eve", "sp_near_diff1",
    "sp_max_300_aqi", "sp_upwind_aqi", "sp_upwind_eve", "sp_upwind_press_grad",
    "sp_delhi_aqi", "sp_delhi_eve", "sp_delhi_diff1", "sp_upwind_minus_self",
    "sp_near_minus_self", "sp_basin_minus_self", "sp_delhi_minus_self",
)

FORBIDDEN_DAY_T_ERA5 = {
    "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
    "relative_humidity_2m_mean", "dew_point_2m_mean", "surface_pressure_mean",
    "precipitation_sum", "rain_sum", "wind_speed_10m_max", "wind_speed_10m_mean",
    "wind_gusts_10m_max", "wind_direction_10m_dominant", "shortwave_radiation_sum",
    "cloud_cover_mean", "blh_mean", "blh_min", "blh_max", "blh_night_mean",
    "blh_day_mean", "blh_eve_20_23", "blh_hours_valid", "temp_range", "wind_u",
    "wind_v", "ventilation_index", "wind_diff_1d", "pressure_diff_1d", "temp_diff_1d",
    "blh_diff_1d", "blh_eve_diff_1d", "rain_3d_sum", "rain_7d_sum",
    "ventilation_eve_v33", "blh_inversion_ratio", "blh_eve_drop", "pm25_x_inv_blh",
    "aqi_x_inv_vent_v33", "fc_t1_vent_proxy", "fire_smoke_trap_idx",
    "cams_dust_eve", "cams_aod_eve", "fc_t1_wind_change", "fc_t1_temp_change",
    "fc_t1_press_change", "fc_t1_rh_change",
}

V38_STRICT22_BASE_FEATS = [
    # Strictly <= 22h Day-t CPCB pollutants & sub-indices
    "v38_aqi_00_22", "v38_sub_idx_pm25_00_22", "v38_sub_idx_pm10_00_22",
    "v38_pm25_00_22", "v38_pm25_p90_00_22", "v38_pm25_max_00_22", "v38_pm25_std_00_22", "v38_pm25_amp_00_22",
    "v38_pm25_frac_gt120_00_22", "v38_pm25_frac_gt250_00_22",
    "v38_pm25_06_10", "v38_pm25_12_16", "v38_pm25_18_20", "v38_pm25_20_22", "v38_pm25_21_22", "v38_pm25_22h",
    "v38_pm25_frac_gt120_18_22",
    "v38_pm10_00_22", "v38_pm10_p90_00_22", "v38_pm10_frac_gt250_00_22", "v38_pm10_frac_gt350_00_22",
    "v38_pm10_12_16", "v38_pm10_18_20", "v38_pm10_20_22", "v38_pm10_21_22", "v38_pm10_22h",
    "v38_no2_00_22", "v38_no2_12_16", "v38_no2_20_22", "v38_no2_21_22",
    "v38_co_max8h_00_22", "v38_co_12_16", "v38_co_20_22", "v38_co_21_22",
    "v38_o3_max8h_00_22", "v38_o3_12_17", "v38_o3_20_22",
    "v38_so2_00_22", "v38_so2_18_22", "v38_nh3_00_22",
    "v38_aqi_20_22_exact", "v38_aqi_21_22_exact",
    # Strictly <= 22h station dispersion & ground station meteorology
    "v38_pm25_stn_p10_00_22", "v38_pm25_stn_p90_00_22", "v38_pm25_stn_iqr_00_22", "v38_pm25_stn_frac_gt120_00_22",
    "v38_pm25_eve_stn_p90_20_22", "v38_pm25_eve_stn_p10_20_22", "v38_pm25_eve_stn_iqr_20_22", "v38_pm25_eve_stn_frac_gt120_20_22",
    "v38_pm10_stn_p90_00_22", "v38_pm10_eve_stn_p90_20_22", "v38_pm10_stn_frac_gt250_00_22",
    "v38_gmet_ws_00_22", "v38_gmet_ws_12_16", "v38_gmet_ws_20_22", "v38_gmet_ws_22h",
    "v38_gmet_rh_00_22", "v38_gmet_rh_20_22", "v38_gmet_temp_00_22", "v38_gmet_temp_12_16", "v38_gmet_temp_20_22",
    "v38_gmet_sr_00_22", "v38_gmet_bp_00_22", "v38_gmet_rf_00_22", "v38_gmet_wd_cos", "v38_gmet_wd_sin",
    "v38_gmet_ws_collapse_22_vs_14", "v38_gmet_ws_ratio_2022_aft", "v38_gmet_temp_drop_14_to_2022",
    # Strictly <= 22h intra-day & 24h diurnal-free spike kinematics
    "v38_pm25_eve_ramp_2022_vs_1820", "v38_pm25_late_ramp_22_vs_1820", "v38_pm25_accel_2122_vs_1216",
    "v38_pm25_22h_ratio_day", "v38_pm25_eve_minus_day", "v38_pm10_eve_ramp_2022_vs_1820",
    "v38_aqi_2022_minus_0022", "v38_aqi_2122_minus_2022", "v38_aqi_2022_ratio_day",
    "v38_aqi_0022_minus_300", "v38_aqi_2022_minus_300", "v38_pm25_22h_minus_120", "v38_pm25_0022_minus_120",
    "v38_pm25_pm10_ratio_0022", "v38_combust_proxy_2022",
    "v38_pm25_0022_delta24", "v38_pm25_2022_delta24", "v38_pm25_2122_delta24", "v38_pm25_22h_delta24",
    "v38_aqi_0022_delta24", "v38_aqi_2022_delta24", "v38_aqi_2122_delta24", "v38_pm10_2022_delta24",
    "v38_aqi_diurnal_proj_22", "v38_aqi_eve22_proj", "v38_pm25_diurnal_proj_22",
    # Completed <= t-1 daily ground history (ended >= 23h before cutoff)
    "AQI_lag_1", "AQI_lag_2", "AQI_lag_3", "AQI_lag_7", "AQI_lag_14", "AQI_lag_30",
    "PM2.5_lag_1", "PM2.5_lag_2", "PM2.5_lag_7",
    "PM10_lag_1", "PM10_lag_2", "PM10_lag_7",
    "NO2_lag_1", "SO2_lag_1", "CO_lag_1", "O3_lag_1", "NH3_lag_1",
    "v38_aqi_lag1_roll3", "v38_aqi_lag1_roll7", "v38_aqi_lag1_roll14", "v38_aqi_lag1_std7",
    "v38_aqi_lag1_ema3", "v38_aqi_lag1_ema7", "v38_aqi_lag1_ema14",
    "v38_aqi_blend_ema3_22h", "v38_aqi_blend_ema7_22h", "v38_aqi_blend_ema14_22h",
    "v38_aqi_0022_diff_lag1", "v38_aqi_0022_diff_lag2", "v38_aqi_0022_diff_lag7",
    "v38_aqi_0022_zscore_14d", "v38_aqi_0022_accel",
    # Clean V3.8 physical evening spike & boundary ventilation terms (Task 3)
    "v38_pm25_22h_over_ws22", "v38_aqi_eve_stall_risk", "v38_pm25_eve_ramp_accel",
    "v38_upwind_plume_excess", "v38_max_conc_22_ratio",
    # Zero-delay t-1 ground station meteorology (ended 23h before 23:00 IST) + >=5d finalized ERA5 BLH
    "v38_gmet_ws_lag1", "v38_gmet_rh_lag1", "v38_gmet_bp_lag1", "v38_gmet_rf_lag1", "v38_gmet_rf_roll3",
    "v38_era5_ws_lag5", "v38_era5_blh_mean_lag5", "v38_era5_blh_eve_lag5",
    # Pre-issued Target_Date_h1 NWP Forecasts & FIRMS <=22h & Day-t CAMS
    "fc_t1_temp_mean", "fc_t1_rh_mean", "fc_t1_pressure_mean", "fc_t1_precip_sum",
    "fc_t1_wind_mean", "fc_t1_wind_dir", "fc_t1_cloud_mean", "fc_t1_rain_flag",
    "fc_t1_wind_u", "fc_t1_wind_v",
    "fc_t1_ws_12_17", "fc_t1_ws_18_23", "fc_t1_temp_12_17", "fc_t1_temp_18_23",
    "fc_t1_rh_12_17", "fc_t1_rh_18_23",
    "v38_fc_ws_eve_collapse", "v38_fc_temp_eve_drop", "v38_fc_rh_eve_rise",
    "v38_fc_ws_t1_vs_gmet22", "v38_fc_stagnation_22", "v38_fc_eve_trap_22",
    "v38_fc_rain_washout_22", "v38_fc_vent_proxy_nwp",
    "fire_cnt_150km", "fire_frp_150km", "fire_cnt_350km", "fire_frp_350km", "fire_frp_600km",
    "fire_upwind_frp", "fire_upwind_cnt", "fire_upwind_frp_roll3", "fire_upwind_frp_roll7",
    "fire_frp_350km_roll3", "fire_log_upwind_frp", "fire_upwind_diff1", "fire_advection_nwp",
    "v38_cams_aqi_t0", "v38_cams_pm25_t0", "v38_cams_pm10_t0", "v38_cams_pm25_eve_t0",
    "v38_cpcb22_minus_cams_aqi", "v38_cpcb22_minus_cams_pm25",
    # Spatial <= 22h & lagged spatial
    "v38_sp_upwind_pm25_20_22", "v38_sp_near_pm25_20_22", "v38_sp_upwind_aqi_20_22",
    "v38_sp_near_aqi_20_22", "v38_sp_upwind_minus_self_aqi", "v38_sp_delhi_pm25_20_22",
    "v38_sp_upwind_2022_delta24",
    "sp_upwind_aqi_lag1", "sp_near_aqi_lag1", "sp_delhi_aqi_lag1",
    # Calendar, Diwali, Static Geo, & Clean Priors
    "doy_sin", "doy_cos", "month_sin", "month_cos", "dow_sin", "dow_cos", "is_weekend",
    "elevation_m", "latitude", "longitude", "city_id", "v38_basin_id",
    "v38_is_diwali_day", "v38_is_diwali_eve", "v38_is_diwali_post1", "v38_is_diwali_window",
    "cls_city_train_hr_rate", "cls_city_season_train_hr_rate",
]


def _vec_sub_index(pollutant: str, vals: np.ndarray) -> np.ndarray:
    out = np.full(len(vals), np.nan, dtype=float)
    for i, v in enumerate(vals):
        if np.isfinite(v) and v >= 0:
            s = calc_cpcb_sub_index(pollutant, float(v))
            if s is not None:
                out[i] = float(s)
    return out


def _prepare_v38_strict22_frame(df_raw: pd.DataFrame, priors: Dict[str, Any], feats_req: List[str]) -> pd.DataFrame:
    """
    Build strictly <=22:59 IST frame. Preserves `AQI_persist_24h_ref` for Persistence reporting ONLY
    while overwriting working `AQI`/`PM2.5`/etc. internally ONLY AFTER mapping 00..22h values so
    zero hour-23 observations contaminate cls_* or priors.
    """
    df = df_raw.sort_values(["City", "Date"]).reset_index(drop=True).copy()
    df["AQI_persist_24h_ref"] = pd.to_numeric(df["AQI"], errors="coerce")

    # Overwrite EVERY Day-t ground/met/rolling column read by add_classification_features_df strictly with <=22h / <=t-1 values!
    df["AQI"] = pd.to_numeric(df["v38_aqi_00_22"], errors="coerce")
    df["PM2.5"] = pd.to_numeric(df["v38_pm25_00_22"], errors="coerce")
    df["PM10"] = pd.to_numeric(df["v38_pm10_00_22"], errors="coerce")
    df["CO"] = pd.to_numeric(df["v38_co_max8h_00_22"], errors="coerce")
    df["NO2"] = pd.to_numeric(df["v38_no2_00_22"], errors="coerce")
    df["AQI_evening_20_23"] = pd.to_numeric(df["v38_aqi_20_22_exact"], errors="coerce")
    df["PM2.5_last2h_22_23"] = pd.to_numeric(df["v38_pm25_21_22"], errors="coerce")
    df["PM2.5_evening_20_23"] = pd.to_numeric(df["v38_pm25_20_22"], errors="coerce")
    df["PM10_evening_20_23"] = pd.to_numeric(df["v38_pm10_20_22"], errors="coerce")
    df["PM10_last2h_22_23"] = pd.to_numeric(df["v38_pm10_21_22"], errors="coerce")
    df["CO_last2h_22_23"] = pd.to_numeric(df["v38_co_21_22"], errors="coerce")
    df["NO2_last2h_22_23"] = pd.to_numeric(df["v38_no2_21_22"], errors="coerce")
    df["PM2.5_station_std"] = pd.to_numeric(df["v38_pm25_stn_iqr_00_22"], errors="coerce") * 0.7413
    df["PM10_station_std"] = np.clip(
        pd.to_numeric(df["v38_pm10_stn_p90_00_22"], errors="coerce") - pd.to_numeric(df["v38_pm10_00_22"], errors="coerce"),
        0.0, None,
    )
    # Zero-delay t-1 local ground station met + >=5d finalized ERA5 BLH context (0 delayed t..t-4 ERA5!)
    df["v38_gmet_ws_lag1"] = df.groupby("City")["v38_gmet_ws_00_22"].shift(1)
    df["v38_gmet_rh_lag1"] = df.groupby("City")["v38_gmet_rh_00_22"].shift(1)
    df["v38_gmet_bp_lag1"] = df.groupby("City")["v38_gmet_bp_00_22"].shift(1)
    df["v38_gmet_rf_lag1"] = df.groupby("City")["v38_gmet_rf_00_22"].shift(1)
    df["v38_gmet_rf_roll3"] = df.groupby("City")["v38_gmet_rf_00_22"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["v38_era5_ws_lag5"] = df.groupby("City")["v38_era5_ws_lag1"].shift(4)
    df["v38_era5_blh_mean_lag5"] = df.groupby("City")["v38_era5_blh_mean_lag1"].shift(4)
    df["v38_era5_blh_eve_lag5"] = df.groupby("City")["v38_era5_blh_eve_lag1"].shift(4)
    df["v38_fc_vent_proxy_nwp"] = df["AQI"] / np.maximum(pd.to_numeric(df.get("fc_t1_wind_mean"), errors="coerce"), 1.5)

    df["wind_speed_10m_mean"] = pd.to_numeric(df["v38_gmet_ws_00_22"], errors="coerce")
    df["gmet_ws_kmh_eve"] = pd.to_numeric(df["v38_gmet_ws_20_22"], errors="coerce")
    df["relative_humidity_2m_mean"] = pd.to_numeric(df["v38_gmet_rh_00_22"], errors="coerce")
    df["wind_diff_1d"] = df["wind_speed_10m_mean"] - pd.to_numeric(df["v38_gmet_ws_lag1"], errors="coerce")
    df["rain_3d_sum"] = pd.to_numeric(df["v38_gmet_rf_roll3"], errors="coerce")
    df["gmet_temp_drop_aft_to_eve"] = pd.to_numeric(df["v38_gmet_temp_drop_14_to_2022"], errors="coerce")

    df["AQI_roll_mean_3d"] = pd.to_numeric(df["v38_aqi_lag1_roll3"], errors="coerce")
    df["AQI_roll_mean_7d"] = pd.to_numeric(df["v38_aqi_lag1_roll7"], errors="coerce")
    df["AQI_roll_mean_14d"] = pd.to_numeric(df["v38_aqi_lag1_roll14"], errors="coerce")
    df["AQI_roll_std_7d"] = pd.to_numeric(df["v38_aqi_lag1_std7"], errors="coerce")
    df["AQI_roll_std_14d"] = df.groupby("City")["AQI_persist_24h_ref"].transform(lambda s: s.shift(1).rolling(14, min_periods=4).std())
    df["AQI_roll_mean_30d"] = df.groupby("City")["AQI_persist_24h_ref"].transform(lambda s: s.shift(1).rolling(30, min_periods=7).mean())
    df["AQI_roll_std_30d"] = df.groupby("City")["AQI_persist_24h_ref"].transform(lambda s: s.shift(1).rolling(30, min_periods=7).std())

    df = add_classification_features_df(df, priors)

    # Task 3 physical spike/stagnation indicators strictly <= 22h
    p25_22 = pd.to_numeric(df["v38_pm25_22h"], errors="coerce")
    p10_22 = pd.to_numeric(df["v38_pm10_22h"], errors="coerce")
    ws_22 = pd.to_numeric(df["v38_gmet_ws_22h"], errors="coerce").fillna(pd.to_numeric(df["v38_gmet_ws_20_22"], errors="coerce"))
    ws_2022 = pd.to_numeric(df["v38_gmet_ws_20_22"], errors="coerce")
    fc_ws18 = pd.to_numeric(df.get("fc_t1_ws_18_23"), errors="coerce")
    df["v38_pm25_22h_over_ws22"] = p25_22 / np.maximum(ws_22, 0.5)
    df["v38_aqi_eve_stall_risk"] = pd.to_numeric(df["v38_aqi_20_22_exact"], errors="coerce") * np.clip(ws_2022 - fc_ws18, 0.0, 12.0)
    ramp_now = pd.to_numeric(df["v38_pm25_20_22"], errors="coerce") - pd.to_numeric(df["v38_pm25_12_16"], errors="coerce")
    ramp_l1 = df.groupby("City")["v38_pm25_20_22"].shift(1) - df.groupby("City")["v38_pm25_12_16"].shift(1)
    df["v38_pm25_eve_ramp_accel"] = ramp_now - pd.to_numeric(ramp_l1, errors="coerce")
    df["v38_upwind_plume_excess"] = pd.to_numeric(df["v38_sp_upwind_pm25_20_22"], errors="coerce") - pd.to_numeric(df["v38_pm25_20_22"], errors="coerce")
    df["v38_max_conc_22_ratio"] = np.fmax(p25_22 / 120.0, p10_22 / 350.0)

    # Alias PM25_lag_1 -> PM2.5_lag_1 cleanly on Unseen-12B if dotless
    if "PM2.5_lag_1" not in df.columns and "PM25_lag_1" in df.columns:
        df["PM2.5_lag_1"] = pd.to_numeric(df["PM25_lag_1"], errors="coerce")

    for fc in feats_req:
        if fc not in df.columns:
            df[fc] = np.nan

    return df.sort_values(["Date", "City"]).reset_index(drop=True)


def _assert_zero_h23_leakage(feats: List[str], allow_day_t_era5: bool = False) -> None:
    """Programmatically verify NO hour-23 or delayed (<5d) Copernicus ERA5 feature is selected."""
    for c in feats:
        if any(pat in c for pat in FORBIDDEN_H23_PATTERNS) and not c.startswith("v38_") and not c.endswith("_lag1"):
            raise AssertionError(f"Temporal leakage blocked: {c} contains post-cutoff hour-23 pattern!")
        if not allow_day_t_era5:
            if c in FORBIDDEN_DAY_T_ERA5 or (c.startswith("v38_era5_") and not c.endswith("_lag5")) or c in ("v38_cams_aod_lag1", "v38_fc_vent_proxy_lagblh"):
                raise AssertionError(f"Delayed (<5d) ERA5 / hour-23 reanalysis blocked in Strict22h ZeroDelayedERA5 mode: {c}!")


def _score_prob(y_hr: np.ndarray, y_cls: np.ndarray, prob_hr: np.ndarray, p01_mc: np.ndarray, min_prec: float = 0.852) -> Dict[str, Any]:
    pr_auc = float(average_precision_score(y_hr, prob_hr))
    cls01 = np.argmax(np.maximum(p01_mc, 1e-6), axis=1)
    best = {"t": 0.50, "prec": 0.0, "rec": -1.0, "f1": 0.0, "bal_acc": 0.0, "macro_f1": 0.0, "acc": 0.0}
    for t in np.round(np.arange(0.08, 0.92, 0.005), 3):
        b = (prob_hr >= t).astype(int)
        pr = float(precision_score(y_hr, b, zero_division=0))
        rc = float(recall_score(y_hr, b, zero_division=0))
        if pr >= min_prec:
            f1v = float(f1_score(y_hr, b, zero_division=0))
            if (rc > best["rec"]) or (rc == best["rec"] and pr > best["prec"]):
                p3 = np.where(b == 1, 2, cls01)
                best = {
                    "t": float(t), "prec": round(pr * 100.0, 2), "rec": round(rc * 100.0, 2),
                    "f1": round(f1v * 100.0, 2), "bal_acc": round(float(balanced_accuracy_score(y_cls, p3) * 100.0), 2),
                    "macro_f1": round(float(f1_score(y_cls, p3, average="macro") * 100.0), 2),
                    "acc": round(float(np.mean(p3 == y_cls) * 100.0), 2),
                }
    if best["rec"] < 0:
        for t in np.round(np.arange(0.15, 0.85, 0.01), 2):
            b = (prob_hr >= t).astype(int)
            f1v = float(f1_score(y_hr, b, zero_division=0))
            if f1v > best["f1"] / 100.0:
                pr, rc = float(precision_score(y_hr, b, zero_division=0)), float(recall_score(y_hr, b, zero_division=0))
                p3 = np.where(b == 1, 2, cls01)
                best = {
                    "t": float(t), "prec": round(pr * 100, 2), "rec": round(rc * 100, 2),
                    "f1": round(f1v * 100, 2), "bal_acc": round(float(balanced_accuracy_score(y_cls, p3) * 100), 2),
                    "macro_f1": round(float(f1_score(y_cls, p3, average="macro") * 100), 2),
                    "acc": round(float(np.mean(p3 == y_cls) * 100), 2),
                }
    return {"pr_auc": round(pr_auc, 4), **best}


def _recall_at_matched_precision(y_hr: np.ndarray, probs: np.ndarray, target_prec: float) -> Dict[str, Any]:
    """Read highest achievable recall cleanly along exact PR frontier where Prec >= target_prec (with >=10 alerts)."""
    order = np.argsort(-probs)
    y_sorted = y_hr[order]
    tp = np.cumsum(y_sorted)
    n_pred = np.arange(1, len(y_sorted) + 1)
    prec = tp / n_pred
    rec = tp / max(1, int(y_hr.sum()))
    ok = (prec >= target_prec) & (n_pred >= 10)
    if not ok.any():
        return {"target_prec": round(target_prec * 100, 1), "actual_prec": None, "recall": 0.0, "t": None}
    best_idx = int(np.where(ok)[0][-1])
    return {
        "target_prec": round(target_prec * 100, 1),
        "actual_prec": round(float(prec[best_idx] * 100), 2),
        "recall": round(float(rec[best_idx] * 100), 2),
        "t": round(float(probs[order[best_idx]]), 4),
    }


def _extract_signals_v38(bundle: Dict[str, Any], df: pd.DataFrame) -> Dict[str, Any]:
    feats = bundle["feats"]
    X = df[feats]
    aqi_22 = pd.to_numeric(df["v38_aqi_00_22"], errors="coerce").fillna(100.0).to_numpy()
    pm25_22 = pd.to_numeric(df["v38_pm25_00_22"], errors="coerce").fillna(40.0).to_numpy()
    pm10_22 = pd.to_numeric(df["v38_pm10_00_22"], errors="coerce").fillna(80.0).to_numpy()

    # Track R — Continuous AQI Regression Champion + Residual + Physical PM2.5/PM10 + Regional Correction
    r_hgb = np.clip(bundle["reg_hgb"].predict(X), 0.0, 500.0)
    r_cb = np.clip(bundle["reg_cb"].predict(X), 0.0, 500.0)
    r_res_h = np.clip(aqi_22 + bundle["res_aqi_hgb"].predict(X), 0.0, 500.0)
    r_res_cb = np.clip(aqi_22 + bundle["res_aqi_cb"].predict(X), 0.0, 500.0)
    q15 = np.clip(bundle["reg_q15"].predict(X), 0.0, 500.0)
    q50 = np.clip(bundle["reg_q50"].predict(X), 0.0, 500.0)
    q85 = np.clip(bundle["reg_q85"].predict(X), 0.0, 500.0)

    bas = pd.to_numeric(df["v38_basin_id"], errors="coerce").fillna(4.0).astype(int).to_numpy()
    r_bas_direct = 0.5 * r_hgb + 0.5 * r_cb
    for bid, bm in bundle.get("basin_reg_models", {}).items():
        mb = bas == bid
        if mb.any():
            r_bas_direct[mb] = np.clip(bm.predict(X.loc[mb]), 0.0, 500.0)

    p25_f = np.clip(bundle["pm25_full_hgb"].predict(X), 0.0, 800.0)
    p25_r = np.clip(pm25_22 + 0.55 * bundle["pm25_res_cb"].predict(X) + 0.45 * bundle["pm25_res_hgb"].predict(X), 0.0, 800.0)
    pred_pm25 = 0.50 * p25_f + 0.50 * p25_r
    pm25_q15 = np.clip(pm25_22 + bundle["pm25_res_q15"].predict(X), 0.0, 800.0)
    pm25_q85 = np.clip(pm25_22 + bundle["pm25_res_q85"].predict(X), 0.0, 800.0)

    p10_f = np.clip(bundle["pm10_full_hgb"].predict(X), 0.0, 1200.0)
    p10_r = np.clip(pm10_22 + 0.55 * bundle["pm10_res_cb"].predict(X) + 0.45 * bundle["pm10_res_hgb"].predict(X), 0.0, 1200.0)
    pred_pm10 = 0.50 * p10_f + 0.50 * p10_r
    cpcb_recon = np.fmax(_vec_sub_index("PM2.5", pred_pm25), _vec_sub_index("PM10", pred_pm10))
    cpcb_recon = np.where(np.isfinite(cpcb_recon), cpcb_recon, 0.5 * r_hgb + 0.5 * r_cb)

    stack_X = np.column_stack([r_hgb, r_cb, r_res_h, r_res_cb, q50, cpcb_recon, r_bas_direct])
    if bundle.get("reg_stack") is not None:
        r_pred_global = np.clip(bundle["reg_stack"].predict(stack_X), 0.0, 500.0)
    else:
        r_pred_global = np.clip(0.35 * r_hgb + 0.35 * r_cb + 0.15 * r_res_cb + 0.15 * cpcb_recon, 0.0, 500.0)

    if bundle.get("use_reg_residual_corr", False):
        r_corr = r_pred_global.copy()
        for bid, cm in bundle.get("basin_res_correctors", {}).items():
            mb = bas == bid
            if mb.any():
                r_corr[mb] = np.clip(r_pred_global[mb] + cm.predict(X.loc[mb]), 0.0, 500.0)
        r_pred = np.clip(0.65 * r_pred_global + 0.35 * r_corr, 0.0, 500.0)
    else:
        r_pred = r_pred_global

    # Track C — Dedicated Boundary-Weighted Regressors & Distributional Exceedance + Clean/Cost Classifiers (Task 3!)
    rb_cb = np.clip(bundle["reg_bnd_cb"].predict(X), 0.0, 500.0)
    rb_hgb = np.clip(bundle["reg_bnd_hgb"].predict(X), 0.0, 500.0)
    r_bnd = 0.52 * rb_cb + 0.48 * rb_hgb

    aqi_sig = np.where(r_pred >= 300.0, np.maximum(r_pred - q15, 10.0), np.maximum(q85 - r_pred, 10.0)) / 1.036
    aqi_sig = np.clip(aqi_sig, 11.0, 75.0)
    p_aqi_exc = np.clip(norm.cdf((r_pred - 300.0) / aqi_sig), 0.0, 1.0)
    p_bnd_exc = np.clip(norm.cdf((r_bnd - 300.0) / aqi_sig), 0.0, 1.0)
    p_aqi_q85_exc = np.clip(norm.cdf((0.5 * r_pred + 0.5 * q85 - 300.0) / np.clip(aqi_sig, 13.0, 80.0)), 0.0, 1.0)

    pm25_sig = np.where(pred_pm25 >= 120.0, np.maximum(pred_pm25 - pm25_q15, 5.0), np.maximum(pm25_q85 - pred_pm25, 5.0)) / 1.036
    pm25_sig = np.clip(pm25_sig, 5.0, 50.0)
    p_pm25_exc = np.clip(norm.cdf((pred_pm25 - 120.0) / pm25_sig), 0.0, 1.0)
    p_pm25_q85_exc = np.clip(norm.cdf((0.5 * pred_pm25 + 0.5 * pm25_q85 - 120.0) / np.clip(pm25_sig, 6.0, 55.0)), 0.0, 1.0)

    p_hgb_clean = bundle["m_hgb_clean"].predict_proba(X)[:, 1]
    p_hgb_mild = bundle["m_hgb_mild"].predict_proba(X)[:, 1]
    p_cb_cost = bundle["m_cb_cost"].predict_proba(X)[:, 1]
    p_cb_clean = bundle["m_cb_clean"].predict_proba(X)[:, 1]
    p_mc = bundle["m_cb_mc"].predict_proba(X)
    p_sens_mc = bundle["m_cb_sens"].predict_proba(X)[:, 2]
    p_ord_gt280 = bundle["m_ord_gt280"].predict_proba(X)[:, 1]

    # Candidate classification signals cleanly stacked
    prob_mat = np.column_stack([
        p_hgb_clean,   # 0
        p_hgb_mild,    # 1
        p_cb_cost,     # 2
        p_cb_clean,    # 3
        p_mc[:, 2],    # 4
        p_ord_gt280,   # 5
        p_aqi_exc,     # 6 (Track R exceedance)
        p_bnd_exc,     # 7 (Boundary-weighted Track C exceedance)
        p_pm25_exc,    # 8
    ])

    platt_cals = bundle.get("platt_calibrators")
    if platt_cals is not None and len(platt_cals) == prob_mat.shape[1]:
        prob_mat_cal = np.column_stack([
            lr_j.predict_proba(logit(np.clip(prob_mat[:, j], 1e-4, 1.0 - 1e-4)).reshape(-1, 1))[:, 1]
            for j, lr_j in enumerate(platt_cals)
        ])
    else:
        prob_mat_cal = prob_mat

    hyb_w = bundle.get("hybrid_weights")
    if hyb_w is not None:
        w = np.asarray(hyb_w, dtype=float)
        p_gen = np.clip(prob_mat_cal @ w, 1e-6, 1.0 - 1e-6)
    else:
        p_gen = np.clip(
            0.26 * prob_mat_cal[:, 6] + 0.18 * prob_mat_cal[:, 7] + 0.22 * prob_mat_cal[:, 0]
            + 0.16 * prob_mat_cal[:, 2] + 0.10 * prob_mat_cal[:, 3] + 0.08 * prob_mat_cal[:, 1],
            1e-6, 1.0 - 1e-6,
        )

    p_sen = np.clip(0.36 * p_sens_mc + 0.24 * p_pm25_q85_exc + 0.24 * p_aqi_q85_exc + 0.16 * p_gen, 0.0, 1.0)
    p01 = np.maximum(p_mc[:, :2], 1e-6)
    p01 /= p01.sum(axis=1, keepdims=True)
    probs_gen = np.column_stack([p01[:, 0] * (1.0 - p_gen), p01[:, 1] * (1.0 - p_gen), p_gen])
    probs_sen = np.column_stack([p01[:, 0] * (1.0 - p_sen), p01[:, 1] * (1.0 - p_sen), p_sen])

    return {
        "r_pred": r_pred, "r_bnd": r_bnd, "r_hgb": r_hgb, "r_cb": r_cb, "r_bas_direct": r_bas_direct,
        "stack_X": stack_X, "prob_mat": prob_mat, "prob_mat_cal": prob_mat_cal,
        "q15": q15, "q50": q50, "q85": q85, "cpcb_recon": cpcb_recon,
        "p_aqi_exc": p_aqi_exc, "p_bnd_exc": p_bnd_exc, "p_hgb_clean": p_hgb_clean,
        "p_mc": p_mc, "p_gen": p_gen, "p_sen": p_sen,
        "probs_gen": probs_gen, "probs_sen": probs_sen,
    }


def _eval_split(sub_df: pd.DataFrame, pred: Dict[str, Any], t_gen: float, t_sen: float, q80_w: float, q90_w: float, conf_cal: SplitConformalIntervalCalibrator) -> Dict[str, Any]:
    yt = sub_df["Tomorrow_AQI"].to_numpy(float)
    yp = sub_df["AQI_persist_24h_ref"].fillna(sub_df["v38_aqi_00_22"]).to_numpy(float)
    yc = sub_df["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    yh = (yc == 2).astype(int)
    rp = pred["r_pred"]

    rm = regression_metrics(yt, rp, yp)
    m_gen = compute_detailed_metrics(yc, pred["probs_gen"], threshold=t_gen)
    m_sen = compute_detailed_metrics(yc, pred["probs_sen"], threshold=t_sen)
    cov80_abs = round(float(np.mean(np.abs(yt - rp) <= q80_w) * 100.0), 2)
    cov90_abs = round(float(np.mean(np.abs(yt - rp) <= q90_w) * 100.0), 2)
    loc_cov = conf_cal.evaluate(yt, rp, sub_df["City"], sub_df["Date"])
    brier_hr = round(float(brier_score_loss(yh, np.clip(pred["p_gen"], 0.0, 1.0))), 4)

    p3_g = np.where(pred["p_gen"] >= t_gen, 2, np.argmax(np.maximum(pred["p_mc"][:, :2], 1e-6), axis=1))
    p3_s = np.where(pred["p_sen"] >= t_sen, 2, np.argmax(np.maximum(pred["p_mc"][:, :2], 1e-6), axis=1))
    tn_safe_g = (yc < 2).sum()
    fpr_g = round(float(((yc < 2) & (p3_g == 2)).sum() / max(1, tn_safe_g) * 100.0), 2)
    fpr_s = round(float(((yc < 2) & (p3_s == 2)).sum() / max(1, tn_safe_g) * 100.0), 2)
    sp_mask = ((yt - yp) >= 50.0) & (yh == 1)
    sp_rec = round(float(np.mean(p3_g[sp_mask] == 2) * 100.0), 2) if sp_mask.any() else None

    return {
        "N": int(len(sub_df)), "HR_Pos": int(yh.sum()), "Spike_HR_Pos": int(sp_mask.sum()), **rm,
        "brier_hr": brier_hr,
        "cov80_const_pct": cov80_abs, "width80_const": round(float(2.0 * q80_w), 2),
        "cov90_const_pct": cov90_abs, "width90_const": round(float(2.0 * q90_w), 2),
        "conformal_locally_weighted": {
            "cov80_pct": loc_cov["nominal_80"]["empirical_test_coverage_pct"],
            "width80_avg": loc_cov["nominal_80"]["average_width_aqi"],
            "cov90_pct": loc_cov["nominal_90"]["empirical_test_coverage_pct"],
            "width90_avg": loc_cov["nominal_90"]["average_width_aqi"],
        },
        "general": {
            "threshold": t_gen,
            "accuracy": m_gen["accuracy"], "balanced_accuracy": m_gen["balanced_accuracy"],
            "macro_f1": m_gen["macro_f1"], "hr_precision": m_gen["high_risk_precision"],
            "hr_recall": m_gen["high_risk_recall"], "hr_f1": m_gen["high_risk_f1"],
            "pr_auc": m_gen["pr_auc_high_risk"], "roc_auc": m_gen["roc_auc_binary_high_risk"],
            "safe_mod_fpr": fpr_g, "sudden_spike_hr_recall": sp_rec,
            "confusion_matrix": confusion_matrix(yc, p3_g, labels=[0, 1, 2]).tolist(),
        },
        "sensitive": {
            "threshold": t_sen, "accuracy": m_sen["accuracy"],
            "hr_precision": m_sen["high_risk_precision"], "hr_recall": m_sen["high_risk_recall"],
            "hr_f1": m_sen["high_risk_f1"], "safe_mod_fpr": fpr_s,
            "confusion_matrix": confusion_matrix(yc, p3_s, labels=[0, 1, 2]).tolist(),
        },
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("=== AirSeva V3.8 Strict <=22h Temporal-Clean & Recall-Optimized Pipeline ===", flush=True)

    b33 = joblib.load(PROJECT_ROOT / "reports" / "v33_opt" / "v33_2300_bundle.joblib")
    b37 = joblib.load(PROJECT_ROOT / "reports" / "v37_opt" / "v37_2300_bundle.joblib")
    df_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v38_nextday22_supervised.parquet")

    feats_strict22 = [c for c in V38_STRICT22_BASE_FEATS + [
        c for c in df_raw.columns if c.startswith("cls_")
    ] if c in df_raw.columns or c in {
        "v38_pm25_22h_over_ws22", "v38_aqi_eve_stall_risk", "v38_pm25_eve_ramp_accel",
        "v38_upwind_plume_excess", "v38_max_conc_22_ratio",
    }]
    # Note cls_* columns are recreated inside _prepare_v38_strict22_frame using <=22h cols ONLY!
    df_fe = _prepare_v38_strict22_frame(df_raw, b33["priors"], [])
    cls_cols_clean = sorted([c for c in df_fe.columns if c.startswith("cls_")])
    feats_v38 = list(dict.fromkeys([c for c in V38_STRICT22_BASE_FEATS if c in df_fe.columns] + cls_cols_clean))
    _assert_zero_h23_leakage(feats_v38, allow_day_t_era5=False)
    print(f"Verified 0 hour-23 & 0 Day-t ERA5 features across {len(feats_v38)} V3.8 strict <=22h features.", flush=True)

    dt = pd.to_datetime(df_fe["Date"])
    in_24 = dt.dt.year == 2024
    m_tr = df_fe["Date"] <= "2023-12-23"
    m_vo = in_24 & dt.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt.dt.day <= 23)
    m_vc = in_24 & (~m_vo) & (df_fe["Date"] <= "2024-12-30")
    m_t25 = (df_fe["Date"] >= "2025-01-01") & (df_fe["Date"] <= "2025-12-31")
    m_tall = df_fe["Date"] >= "2025-01-01"
    m_sep = df_fe["Date"] >= "2026-09-01"

    df_tr = df_fe[m_tr].reset_index(drop=True)
    df_vo = df_fe[m_vo].reset_index(drop=True)
    df_vc = df_fe[m_vc].reset_index(drop=True)
    df_t25 = df_fe[m_t25].reset_index(drop=True)
    df_tall = df_fe[m_tall].reset_index(drop=True)
    df_sep = df_fe[m_sep].reset_index(drop=True)
    assert df_tr["Target_Date_h1"].max() < "2024-01-01"

    y_tr_reg = df_tr["Tomorrow_AQI"].to_numpy(float)
    y_vo_reg = df_vo["Tomorrow_AQI"].to_numpy(float)
    y_vc_reg = df_vc["Tomorrow_AQI"].to_numpy(float)
    y_tr_cls = df_tr["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_vo_cls = df_vo["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_vc_cls = df_vc["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_tr_hr = (y_tr_cls == 2).astype(int)
    y_vo_hr = (y_vo_cls == 2).astype(int)
    y_vc_hr = (y_vc_cls == 2).astype(int)

    tr_yr = pd.to_datetime(df_tr["Date"]).dt.year.to_numpy()
    tr_mo = pd.to_datetime(df_tr["Date"]).dt.month.to_numpy()
    aqi_22_tr = pd.to_numeric(df_tr["v38_aqi_00_22"], errors="coerce").fillna(100.0).to_numpy()
    pm25_22_tr = pd.to_numeric(df_tr["v38_pm25_00_22"], errors="coerce").fillna(40.0).to_numpy()
    pm10_22_tr = pd.to_numeric(df_tr["v38_pm10_00_22"], errors="coerce").fillna(80.0).to_numpy()
    tr_delta = y_tr_reg - aqi_22_tr
    tr_res_p25 = np.where(df_tr["Tomorrow_PM2.5"].notna(), df_tr["Tomorrow_PM2.5"].to_numpy(float) - pm25_22_tr, np.nan)
    tr_res_p10 = np.where(df_tr["Tomorrow_PM10"].notna(), df_tr["Tomorrow_PM10"].to_numpy(float) - pm10_22_tr, np.nan)

    w_rec = np.where(tr_yr >= 2022, 1.50, np.where(tr_yr >= 2019, 1.0, 0.50))
    w_reg = w_rec * np.where(aqi_22_tr >= 150.0, 1.25, 1.0) * np.where(np.abs(tr_delta) >= 50.0, 1.20, 1.0)
    near_300_g = np.exp(-((y_tr_reg - 300.0) / 55.0) ** 2)
    w_bnd = w_rec * (1.0 + 1.35 * near_300_g)

    # Task 2 Audit: Compare V3.3-arch retrained strictly on <=22h vs Full V3.8 <=22h ZeroDayTERA5 on Val-Cal-Ext 2024
    print("Step 1/4: Temporal Audit & Baseline <=22h Comparison on Val-Cal-Ext 2024...", flush=True)
    # Use clean lagged/NWP/CAMS/FIRMS subset (~V3.3 equivalent on 00..22h!)
    feats_v33_clean22 = [c for c in feats_v38 if any(k in c for k in (
        "v38_aqi_00_22", "v38_pm25_00_22", "v38_pm10_00_22", "v38_no2_00_22", "v38_pm25_20_22",
        "v38_pm25_21_22", "v38_aqi_20_22_exact", "v38_gmet_ws_20_22", "v38_sp_", "AQI_lag_",
        "PM2.5_lag_", "v38_era5_", "fc_t1_", "fire_", "doy_", "month_", "cls_"
    ))]
    feats_v33_clean22 = list(dict.fromkeys(feats_v33_clean22))
    r_c33 = HistGradientBoostingRegressor(max_iter=360, learning_rate=0.032, max_leaf_nodes=52, min_samples_leaf=35, l2_regularization=3.0, random_state=38).fit(df_tr[feats_v33_clean22], y_tr_reg, sample_weight=w_rec)
    c_c33 = HistGradientBoostingClassifier(max_iter=340, learning_rate=0.025, max_leaf_nodes=42, min_samples_leaf=45, l2_regularization=8.0, random_state=38).fit(df_tr[feats_v33_clean22], y_tr_hr, sample_weight=w_rec)
    mc_c33 = HistGradientBoostingClassifier(max_iter=280, learning_rate=0.028, max_leaf_nodes=40, min_samples_leaf=50, l2_regularization=8.0, random_state=38).fit(df_tr[feats_v33_clean22], y_tr_cls, sample_weight=w_rec)
    rm_c33 = regression_metrics(y_vc_reg, np.clip(r_c33.predict(df_vc[feats_v33_clean22]), 0.0, 500.0), df_vc["AQI_persist_24h_ref"].fillna(df_vc["v38_aqi_00_22"]).to_numpy())
    sc_c33 = _score_prob(y_vc_hr, y_vc_cls, c_c33.predict_proba(df_vc[feats_v33_clean22])[:, 1], mc_c33.predict_proba(df_vc[feats_v33_clean22])[:, :2], min_prec=0.852)

    r_f38 = HistGradientBoostingRegressor(max_iter=360, learning_rate=0.032, max_leaf_nodes=52, min_samples_leaf=35, l2_regularization=3.0, random_state=38).fit(df_tr[feats_v38], y_tr_reg, sample_weight=w_rec)
    c_f38 = HistGradientBoostingClassifier(max_iter=340, learning_rate=0.025, max_leaf_nodes=42, min_samples_leaf=45, l2_regularization=8.0, random_state=38).fit(df_tr[feats_v38], y_tr_hr, sample_weight=w_rec)
    mc_f38 = HistGradientBoostingClassifier(max_iter=280, learning_rate=0.028, max_leaf_nodes=40, min_samples_leaf=50, l2_regularization=8.0, random_state=38).fit(df_tr[feats_v38], y_tr_cls, sample_weight=w_rec)
    rm_f38 = regression_metrics(y_vc_reg, np.clip(r_f38.predict(df_vc[feats_v38]), 0.0, 500.0), df_vc["AQI_persist_24h_ref"].fillna(df_vc["v38_aqi_00_22"]).to_numpy())
    sc_f38 = _score_prob(y_vc_hr, y_vc_cls, c_f38.predict_proba(df_vc[feats_v38])[:, 1], mc_f38.predict_proba(df_vc[feats_v38])[:, :2], min_prec=0.852)

    temporal_audit_val = [
        {"config": "V3.3_Clean22h (hour<=22 retrained, Zero Day-t ERA5)", "n_feats": len(feats_v33_clean22), "val_r2": rm_c33["r2"], "val_rmse": rm_c33["rmse"], **sc_c33},
        {"config": "V3.8_Full_Strict22h (hour<=22 + Zero Day-t ERA5)", "n_feats": len(feats_v38), "val_r2": rm_f38["r2"], "val_rmse": rm_f38["rmse"], **sc_f38},
    ]
    print(f"  Temporal Audit (Val 2024): Clean22h R2={rm_c33['r2']:.4f} PRAUC={sc_c33['pr_auc']:.4f} | V3.8 Strict22h R2={rm_f38['r2']:.4f} PRAUC={sc_f38['pr_auc']:.4f} Rec@P85={sc_f38['rec']:.2f}%", flush=True)

    # Step 2: Walk-Forward Expanding CV strictly inside Train <= 2023
    print("Step 2/4: Expanding Walk-Forward CV strictly inside Train <= 2023...", flush=True)
    wf_reports = {}
    for yr_ev in (2021, 2022, 2023):
        tr_w, ev_w = tr_yr < yr_ev, tr_yr == yr_ev
        mc_wf = HistGradientBoostingClassifier(max_iter=320, learning_rate=0.03, max_leaf_nodes=42, min_samples_leaf=45, l2_regularization=8.0, random_state=38).fit(df_tr.loc[tr_w, feats_v38], y_tr_hr[tr_w], sample_weight=w_rec[tr_w])
        mr_wf = HistGradientBoostingRegressor(max_iter=340, learning_rate=0.032, max_leaf_nodes=48, min_samples_leaf=35, l2_regularization=3.0, random_state=38).fit(df_tr.loc[tr_w, feats_v38], y_tr_reg[tr_w], sample_weight=w_rec[tr_w])
        p_wf = mc_wf.predict_proba(df_tr.loc[ev_w, feats_v38])[:, 1]
        r_wf = np.clip(mr_wf.predict(df_tr.loc[ev_w, feats_v38]), 0.0, 500.0)
        rm_w = regression_metrics(y_tr_reg[ev_w], r_wf, aqi_22_tr[ev_w])
        wf_reports[f"oof_{yr_ev}"] = {
            "N": int(ev_w.sum()), "HR_Pos": int(y_tr_hr[ev_w].sum()),
            "r2": rm_w["r2"], "rmse": rm_w["rmse"],
            "pr_auc": round(float(average_precision_score(y_tr_hr[ev_w], p_wf)), 4),
            "roc_auc": round(float(roc_auc_score(y_tr_hr[ev_w], p_wf)), 4),
        }

    # Step 3: Train Decoupled Regression Champion (Track R) + Boundary/Cost Classification Models (Track C) <=2023
    print("Step 3/4: Training Decoupled Track-R & Boundary/Cost Track-C Models (<=2023)...", flush=True)
    X_tr = df_tr[feats_v38]
    reg_hgb = HistGradientBoostingRegressor(max_iter=550, learning_rate=0.025, max_leaf_nodes=58, min_samples_leaf=32, l2_regularization=3.0, random_state=38).fit(X_tr, y_tr_reg, sample_weight=w_reg)
    reg_cb = CatBoostRegressor(iterations=950, depth=7, learning_rate=0.036, l2_leaf_reg=5.5, random_seed=38, verbose=0, thread_count=4).fit(X_tr, y_tr_reg, sample_weight=w_reg)
    res_aqi_hgb = HistGradientBoostingRegressor(max_iter=450, learning_rate=0.026, max_leaf_nodes=48, min_samples_leaf=35, l2_regularization=3.5, random_state=38).fit(X_tr, tr_delta, sample_weight=w_reg)
    res_aqi_cb = CatBoostRegressor(iterations=800, depth=6, learning_rate=0.035, l2_leaf_reg=6.0, random_seed=38, verbose=0, thread_count=4).fit(X_tr, tr_delta, sample_weight=w_reg)
    reg_q15 = HistGradientBoostingRegressor(loss="quantile", quantile=0.15, max_iter=380, learning_rate=0.03, max_leaf_nodes=46, min_samples_leaf=45, random_state=38).fit(X_tr, y_tr_reg, sample_weight=w_rec)
    reg_q50 = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, max_iter=380, learning_rate=0.03, max_leaf_nodes=46, min_samples_leaf=45, random_state=38).fit(X_tr, y_tr_reg, sample_weight=w_rec)
    reg_q85 = HistGradientBoostingRegressor(loss="quantile", quantile=0.85, max_iter=380, learning_rate=0.03, max_leaf_nodes=46, min_samples_leaf=45, random_state=38).fit(X_tr, y_tr_reg, sample_weight=w_rec)

    ok_p25 = df_tr["Tomorrow_PM2.5"].notna().to_numpy()
    y_tr_p25 = df_tr.loc[ok_p25, "Tomorrow_PM2.5"].to_numpy(float)
    pm25_full_hgb = HistGradientBoostingRegressor(max_iter=440, learning_rate=0.028, max_leaf_nodes=50, min_samples_leaf=35, l2_regularization=3.5, random_state=38).fit(X_tr.loc[ok_p25], y_tr_p25, sample_weight=w_rec[ok_p25])
    pm25_res_cb = CatBoostRegressor(iterations=720, depth=6, learning_rate=0.036, l2_leaf_reg=6.5, random_seed=38, verbose=0, thread_count=4).fit(X_tr.loc[ok_p25], tr_res_p25[ok_p25], sample_weight=w_rec[ok_p25])
    pm25_res_hgb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.028, max_leaf_nodes=46, min_samples_leaf=38, l2_regularization=4.0, random_state=38).fit(X_tr.loc[ok_p25], tr_res_p25[ok_p25], sample_weight=w_rec[ok_p25])
    pm25_res_q15 = HistGradientBoostingRegressor(loss="quantile", quantile=0.15, max_iter=320, learning_rate=0.03, max_leaf_nodes=42, min_samples_leaf=45, random_state=38).fit(X_tr.loc[ok_p25], tr_res_p25[ok_p25], sample_weight=w_rec[ok_p25])
    pm25_res_q85 = HistGradientBoostingRegressor(loss="quantile", quantile=0.85, max_iter=320, learning_rate=0.03, max_leaf_nodes=42, min_samples_leaf=45, random_state=38).fit(X_tr.loc[ok_p25], tr_res_p25[ok_p25], sample_weight=w_rec[ok_p25])

    ok_p10 = df_tr["Tomorrow_PM10"].notna().to_numpy()
    y_tr_p10 = df_tr.loc[ok_p10, "Tomorrow_PM10"].to_numpy(float)
    pm10_full_hgb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.028, max_leaf_nodes=46, min_samples_leaf=35, l2_regularization=3.5, random_state=38).fit(X_tr.loc[ok_p10], y_tr_p10, sample_weight=w_rec[ok_p10])
    pm10_res_cb = CatBoostRegressor(iterations=680, depth=6, learning_rate=0.036, l2_leaf_reg=6.5, random_seed=38, verbose=0, thread_count=4).fit(X_tr.loc[ok_p10], tr_res_p10[ok_p10], sample_weight=w_rec[ok_p10])
    pm10_res_hgb = HistGradientBoostingRegressor(max_iter=360, learning_rate=0.028, max_leaf_nodes=42, min_samples_leaf=38, l2_regularization=4.0, random_state=38).fit(X_tr.loc[ok_p10], tr_res_p10[ok_p10], sample_weight=w_rec[ok_p10])

    # Regional Direct & OOF Residual Correctors
    tr_bas = pd.to_numeric(df_tr["v38_basin_id"], errors="coerce").fillna(4.0).astype(int).to_numpy()
    oof_g = np.zeros(len(df_tr), dtype=float)
    for idx_f, idx_e in KFold(n_splits=4, shuffle=True, random_state=38).split(X_tr):
        mh = HistGradientBoostingRegressor(max_iter=360, learning_rate=0.03, max_leaf_nodes=50, min_samples_leaf=35, l2_regularization=3.5, random_state=38).fit(X_tr.iloc[idx_f], y_tr_reg[idx_f], sample_weight=w_reg[idx_f])
        oof_g[idx_e] = np.clip(mh.predict(X_tr.iloc[idx_e]), 0.0, 500.0)
    res_g = y_tr_reg - oof_g
    basin_reg_models, basin_res_correctors = {}, {}
    for bid in sorted(np.unique(tr_bas)):
        mb = tr_bas == bid
        if mb.sum() >= 1000 and y_tr_hr[mb].sum() >= 20:
            basin_reg_models[int(bid)] = HistGradientBoostingRegressor(max_iter=340, learning_rate=0.03, max_leaf_nodes=36, min_samples_leaf=35, l2_regularization=4.5, random_state=38 + bid).fit(X_tr.loc[mb], y_tr_reg[mb], sample_weight=w_reg[mb])
            basin_res_correctors[int(bid)] = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.025, max_leaf_nodes=18, min_samples_leaf=60, l2_regularization=12.0, random_state=138 + bid).fit(X_tr.loc[mb], res_g[mb], sample_weight=w_rec[mb])

    # Track C Boundary-Weighted Regressors & Clean/Cost/Multiclass Classifiers
    reg_bnd_cb = CatBoostRegressor(iterations=850, depth=6, learning_rate=0.034, l2_leaf_reg=6.5, random_seed=138, verbose=0, thread_count=4).fit(X_tr, y_tr_reg, sample_weight=w_bnd)
    reg_bnd_hgb = HistGradientBoostingRegressor(max_iter=460, learning_rate=0.026, max_leaf_nodes=50, min_samples_leaf=35, l2_regularization=4.5, random_state=138).fit(X_tr, y_tr_reg, sample_weight=w_bnd)

    spike_hr_tr = (y_tr_hr == 1) & (tr_delta >= 45.0)
    summer_hr_tr = (y_tr_hr == 1) & np.isin(tr_mo, [3, 4, 5, 6, 7, 8])
    asym_cost = np.where(y_tr_hr == 1, 1.45, np.where((y_tr_reg >= 245.0) & (y_tr_reg <= 300.0), 1.25, 1.0))
    w_cost = w_rec * asym_cost * (1.0 + 1.25 * near_300_g) * np.where(spike_hr_tr, 1.65, 1.0) * np.where(summer_hr_tr, 1.35, 1.0)
    w_mild = w_rec * (1.0 + 0.60 * near_300_g) * np.where(spike_hr_tr, 1.30, 1.0)

    m_hgb_clean = HistGradientBoostingClassifier(max_iter=360, learning_rate=0.025, max_leaf_nodes=42, min_samples_leaf=45, l2_regularization=8.0, random_state=38).fit(X_tr, y_tr_hr, sample_weight=w_rec)
    m_hgb_mild = HistGradientBoostingClassifier(max_iter=420, learning_rate=0.024, max_leaf_nodes=46, min_samples_leaf=45, l2_regularization=8.5, random_state=38).fit(X_tr, y_tr_hr, sample_weight=w_mild)
    m_cb_cost = CatBoostClassifier(iterations=920, depth=6, learning_rate=0.030, l2_leaf_reg=7.5, random_seed=38, verbose=0, thread_count=4).fit(X_tr, y_tr_hr, sample_weight=w_cost)
    m_cb_clean = CatBoostClassifier(iterations=880, depth=6, learning_rate=0.032, l2_leaf_reg=7.0, random_seed=38, verbose=0, thread_count=4).fit(X_tr, y_tr_hr, sample_weight=w_rec)
    m_cb_mc = CatBoostClassifier(iterations=820, depth=6, learning_rate=0.032, l2_leaf_reg=6.5, random_seed=38, verbose=0, thread_count=4).fit(X_tr, y_tr_cls, sample_weight=w_rec)
    m_cb_sens = CatBoostClassifier(iterations=820, depth=5, learning_rate=0.035, l2_leaf_reg=6.0, class_weights=[1.0, 1.3, 6.2], random_seed=38, verbose=0, thread_count=4).fit(X_tr, y_tr_cls, sample_weight=w_rec)
    m_ord_gt280 = HistGradientBoostingClassifier(max_iter=360, learning_rate=0.025, max_leaf_nodes=44, min_samples_leaf=48, l2_regularization=9.0, random_state=238).fit(X_tr, (y_tr_reg > 280.0).astype(int), sample_weight=w_rec)

    bundle: Dict[str, Any] = {
        "version": "v3.8.1_2300_clean", "feats": feats_v38, "priors": b33["priors"],
        "reg_hgb": reg_hgb, "reg_cb": reg_cb, "res_aqi_hgb": res_aqi_hgb, "res_aqi_cb": res_aqi_cb,
        "reg_q15": reg_q15, "reg_q50": reg_q50, "reg_q85": reg_q85,
        "pm25_full_hgb": pm25_full_hgb, "pm25_res_cb": pm25_res_cb, "pm25_res_hgb": pm25_res_hgb,
        "pm25_res_q15": pm25_res_q15, "pm25_res_q85": pm25_res_q85,
        "pm10_full_hgb": pm10_full_hgb, "pm10_res_cb": pm10_res_cb, "pm10_res_hgb": pm10_res_hgb,
        "basin_reg_models": basin_reg_models, "basin_res_correctors": basin_res_correctors,
        "reg_bnd_cb": reg_bnd_cb, "reg_bnd_hgb": reg_bnd_hgb,
        "m_hgb_clean": m_hgb_clean, "m_hgb_mild": m_hgb_mild,
        "m_cb_cost": m_cb_cost, "m_cb_clean": m_cb_clean,
        "m_cb_mc": m_cb_mc, "m_cb_sens": m_cb_sens, "m_ord_gt280": m_ord_gt280,
        "reg_stack": None, "use_reg_residual_corr": False, "platt_calibrators": None, "hybrid_weights": None,
    }

    # Step 4: Strictly Val-Opt Optimization & Separate vs Hybrid Evaluation on Disjoint Val-Cal-Ext 2024
    print("Step 4/4: Validation-Only Calibration, Separate Track-R/C Audit & Frozen Eval...", flush=True)
    vo_s0 = _extract_signals_v38(bundle, df_vo)
    reg_stack = Ridge(alpha=5000.0, positive=True).fit(vo_s0["stack_X"], y_vo_reg)
    bundle["reg_stack"] = reg_stack

    vo_s1 = _extract_signals_v38(bundle, df_vo)
    bundle["use_reg_residual_corr"] = True
    vo_s2 = _extract_signals_v38(bundle, df_vo)
    rmse_g = float(np.sqrt(np.mean((y_vo_reg - vo_s1["r_pred"]) ** 2)))
    rmse_r = float(np.sqrt(np.mean((y_vo_reg - vo_s2["r_pred"]) ** 2)))
    bundle["use_reg_residual_corr"] = rmse_r < rmse_g
    vo_s3 = vo_s2 if bundle["use_reg_residual_corr"] else vo_s1

    # 1D Platt calibration per signal strictly on Val-Opt
    platt_cals = [
        LogisticRegression(C=5.0).fit(logit(np.clip(vo_s3["prob_mat"][:, j], 1e-4, 1.0 - 1e-4)).reshape(-1, 1), y_vo_hr)
        for j in range(vo_s3["prob_mat"].shape[1])
    ]
    bundle["platt_calibrators"] = platt_cals
    vo_cal = _extract_signals_v38(bundle, df_vo)

    # Compare Pure Classifier vs Pure Boundary Exceedance vs Hybrid on Val-Cal-Ext (ONLY thresholded cleanly on Val!)
    anchor_w = np.array([0.18, 0.06, 0.14, 0.08, 0.02, 0.02, 0.24, 0.22, 0.04], dtype=float)
    rng = np.random.default_rng(38)
    cand_ws = [
        anchor_w,
        np.array([0.22, 0.00, 0.18, 0.08, 0.00, 0.00, 0.26, 0.26, 0.00], dtype=float),
        np.array([0.16, 0.04, 0.12, 0.06, 0.00, 0.00, 0.30, 0.32, 0.00], dtype=float),
        np.array([0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.50, 0.50, 0.00], dtype=float),
    ]
    for _ in range(3500):
        cand_ws.append(rng.dirichlet([1.8, 0.6, 1.4, 0.8, 0.3, 0.3, 2.4, 2.2, 0.4]))
    cand_mat = np.vstack(cand_ws)
    pm_vo = vo_cal["prob_mat_cal"]
    pos_vo = max(1, int(y_vo_hr.sum()))
    ranks_den = np.arange(1, len(y_vo_hr) + 1, dtype=float)
    scored_w: List[Tuple[float, np.ndarray]] = []
    for w_i in cand_mat:
        sc_i = pm_vo @ w_i
        ap_i = float(average_precision_score(y_vo_hr, sc_i))
        ord_i = np.argsort(-sc_i)
        tp_i = np.cumsum(y_vo_hr[ord_i])
        ok_i = ((tp_i / ranks_den) >= 0.855) & (ranks_den >= 15)
        rec_p85 = float(tp_i[ok_i].max() / pos_vo) if ok_i.any() else 0.0
        scored_w.append((ap_i + 0.20 * rec_p85, w_i))
    scored_w.sort(key=lambda x: -x[0])
    top25_w = np.mean([x[1] for x in scored_w[:25]], axis=0)
    hyb_w = 0.65 * top25_w + 0.35 * anchor_w
    hyb_w = np.round(hyb_w / hyb_w.sum(), 4)
    hyb_w = hyb_w / hyb_w.sum()

    # Check Separate Candidates strictly on Val-Cal-Ext 2024 ONLY (never Test!)
    vc_sig = _extract_signals_v38(bundle, df_vc)
    pm_vc = vc_sig["prob_mat_cal"]
    cand_models_val = {
        "Pure_Classifiers_Cal": 0.40 * pm_vc[:, 0] + 0.30 * pm_vc[:, 2] + 0.20 * pm_vc[:, 3] + 0.10 * pm_vc[:, 1],
        "Pure_Reg_TrackR_Exceedance": pm_vc[:, 6],
        "Pure_Boundary_TrackC_Exceedance": pm_vc[:, 7],
        "Joint_Boundary+Reg_Exceedance": 0.50 * pm_vc[:, 6] + 0.50 * pm_vc[:, 7],
        "Hybrid_Exceedance+Classifiers": pm_vc @ hyb_w,
    }
    sep_vs_hyb_val = []
    best_cand_name, best_cand_score, best_cand_w = "Hybrid_Exceedance+Classifiers", (-1.0, -1.0), hyb_w
    w_map = {
        "Pure_Classifiers_Cal": np.array([0.40, 0.10, 0.30, 0.20, 0, 0, 0, 0, 0]),
        "Pure_Reg_TrackR_Exceedance": np.array([0, 0, 0, 0, 0, 0, 1.0, 0, 0]),
        "Pure_Boundary_TrackC_Exceedance": np.array([0, 0, 0, 0, 0, 0, 0, 1.0, 0]),
        "Joint_Boundary+Reg_Exceedance": np.array([0, 0, 0, 0, 0, 0, 0.5, 0.5, 0]),
        "Hybrid_Exceedance+Classifiers": hyb_w,
    }
    for cname, cp in cand_models_val.items():
        sc = _score_prob(y_vc_hr, y_vc_cls, cp, vc_sig["p_mc"][:, :2], min_prec=0.852)
        sep_vs_hyb_val.append({"candidate": cname, **sc})
        print(f"  Val-2024 Track-C Candidate [{cname:32s}]: PRAUC={sc['pr_auc']:.4f} Rec@P852={sc['rec']:5.2f}% Prec={sc['prec']:5.2f}% t={sc['t']}", flush=True)
        # Prefer highest recall at >=85.2% precision; tie-break by PR-AUC
        key_tup = (sc["rec"], sc["pr_auc"])
        if key_tup > best_cand_score:
            best_cand_score, best_cand_name, best_cand_w = key_tup, cname, w_map[cname]

    bundle["hybrid_weights"] = best_cand_w.tolist()
    bundle["selected_track_c_name"] = best_cand_name
    vc_fin = _extract_signals_v38(bundle, df_vc)
    sc_852 = _score_prob(y_vc_hr, y_vc_cls, vc_fin["p_gen"], vc_fin["p_mc"][:, :2], min_prec=0.852)
    sc_900 = _score_prob(y_vc_hr, y_vc_cls, vc_fin["p_gen"], vc_fin["p_mc"][:, :2], min_prec=0.900)

    t_sen_38, p_sen_b = 0.03, -1.0
    for t in np.round(np.arange(0.015, 0.45, 0.005), 3):
        b = (vc_fin["p_sen"] >= t).astype(int)
        rc, pr = float(recall_score(y_vc_hr, b, zero_division=0)), float(precision_score(y_vc_hr, b, zero_division=0))
        if rc >= 0.965 and pr > p_sen_b:
            p_sen_b, t_sen_38 = pr, float(t)

    res_vc = np.abs(y_vc_reg - vc_fin["r_pred"])
    q80_38 = float(np.quantile(res_vc, min(1.0, 0.80 * (len(res_vc) + 1.0) / len(res_vc))))
    q90_38 = float(np.quantile(res_vc, min(1.0, 0.90 * (len(res_vc) + 1.0) / len(res_vc))))
    conf_cal = SplitConformalIntervalCalibrator(alpha_80=0.20, alpha_90=0.10).fit(y_vc_reg, vc_fin["r_pred"])

    t_gen_38 = float(sc_852["t"])
    t_gen_90 = float(sc_900["t"])
    bundle["t_general"] = t_gen_38
    bundle["t_general_p90"] = t_gen_90
    bundle["t_sensitive"] = float(t_sen_38)
    bundle["conformal_q80_width"] = round(q80_38, 2)
    bundle["conformal_q90_width"] = round(q90_38, 2)
    bundle["conformal_calibrator"] = conf_cal
    joblib.dump(bundle, OUT_DIR / "v38_2300_bundle.joblib")

    # Export strictly causal <=22h historical archive snapshots (zero hour==23, zero Day-t ERA5) for Ground/Replay mode
    snaps_clean: Dict[str, Any] = {}
    for city_s, grp_s in df_fe.groupby("City", sort=True):
        grp_ok = grp_s.dropna(subset=["v38_aqi_00_22"]).sort_values("Date")
        if grp_ok.empty:
            continue
        row_latest = grp_ok.iloc[-1]
        row_peak = grp_ok.loc[grp_ok["v38_aqi_00_22"].idxmax()]
        def _pack_snap(r_s: pd.Series) -> Dict[str, Any]:
            fd = {}
            for col_f in feats_v38:
                val = r_s.get(col_f)
                fd[col_f] = None if pd.isna(val) else round(float(val), 4)
            # Also carry raw <=22h display pollutants cleanly for UI cards (never leaked predictors)
            for disp_k, src_k in [
                ("AQI", "v38_aqi_00_22"), ("PM2.5", "v38_pm25_00_22"), ("PM10", "v38_pm10_00_22"),
                ("NO2", "v38_no2_00_22"), ("SO2", "v38_so2_00_22"), ("CO", "v38_co_max8h_00_22"),
                ("O3", "v38_o3_max8h_00_22"), ("NH3", "v38_nh3_00_22"),
            ]:
                if disp_k not in fd and pd.notna(r_s.get(src_k)):
                    fd[disp_k] = round(float(r_s[src_k]), 3)
            hist_tail = grp_ok[grp_ok["Date"] <= row_latest["Date"]].tail(14) if r_s["Date"] == row_latest["Date"] else grp_ok[grp_ok["Date"] <= r_s["Date"]].tail(14)
            return {
                "date": str(r_s["Date"]),
                "features": fd,
                "history": [
                    {"date": str(hr["Date"]), "AQI": round(float(hr["v38_aqi_00_22"]), 1), "PM2.5": round(float(hr["v38_pm25_00_22"]), 1) if pd.notna(hr["v38_pm25_00_22"]) else None}
                    for _, hr in hist_tail.iterrows()
                ],
            }
        snaps_clean[str(city_s)] = {"latest": _pack_snap(row_latest), "peak": _pack_snap(row_peak)}
    (OUT_DIR / "v381_city_history_snapshots.json").write_text(json.dumps(snaps_clean), encoding="utf-8")

    # =========================================================================
    # FROZEN SINGLE-PASS EVALUATION ACROSS HOLDOUTS & PRECISION-MATCHED PR COMPARISON
    # =========================================================================
    u12b_pq = DATA_PROCESSED_DIR / "v38_unseen12b_nextday22_holdout.parquet"
    df_u12b = _prepare_v38_strict22_frame(pd.read_parquet(u12b_pq), b33["priors"], feats_v38)

    # Also evaluate saved V3.3 (legacy) and V3.7 (legacy) cleanly on exact same row order for exact PR/R2 diff
    from scripts.run_v33_ablations_and_models import predict_v33_bundle
    from scripts.run_v37_experiments import _extract_signals_v37, _prepare_frame as _prep_v37

    df_raw37_air = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v37_nextday23_supervised.parquet")
    df_fe37_air = _prep_v37(df_raw37_air, b33["priors"], list(b33["feats"]), list(b37["feats"]))
    df_raw37_u = pd.read_parquet(DATA_PROCESSED_DIR / "v37_unseen12b_nextday23_holdout.parquet")
    df_fe37_u = _prep_v37(df_raw37_u, b33["priors"], list(b33["feats"]), list(b37["feats"]))

    splits = [
        ("unseen12b_cpcb_2025_2026", df_u12b, df_fe37_u),
        ("val_cal_ext_2024", df_vc, df_fe37_air[df_fe37_air["Date"].isin(set(df_vc["Date"])) & df_fe37_air.set_index(["City", "Date"]).index.isin(df_vc.set_index(["City", "Date"]).index)]),
        ("test_2025_complete", df_t25, df_fe37_air[(df_fe37_air["Date"] >= "2025-01-01") & (df_fe37_air["Date"] <= "2025-12-31")]),
        ("test_all_2025_2026", df_tall, df_fe37_air[df_fe37_air["Date"] >= "2025-01-01"]),
        ("sep_nov_2026", df_sep, df_fe37_air[df_fe37_air["Date"] >= "2026-09-01"]),
    ]

    report: Dict[str, Any] = {
        "elapsed_sec": 0.0,
        "temporal_leakage_audit": {
            "strict_cutoff_ist": "22:59:59 IST (hour <= 22; 0% hour==23 CPCB/station/met/spatial; 0% Day-t ERA5 reanalysis)",
            "n_feats_v38": len(feats_v38),
            "val_2024_clean22h_comparison": temporal_audit_val,
        },
        "v38_params": {
            "selected_track_c": best_cand_name,
            "hybrid_weights": bundle["hybrid_weights"],
            "use_reg_residual_corr": bundle["use_reg_residual_corr"],
            "t_general_p85": t_gen_38,
            "t_general_p90": t_gen_90,
            "t_sensitive_rec965": float(t_sen_38),
            "conformal_q80_width": bundle["conformal_q80_width"],
            "conformal_q90_width": bundle["conformal_q90_width"],
        },
        "track_c_val_candidates": sep_vs_hyb_val,
        "walk_forward_pre2024": wf_reports,
        "splits": {},
        "precision_matched_comparison": [],
        "bootstraps_v38_vs_v33": {},
    }

    comp_rows: List[Dict[str, Any]] = []
    pm_rows: List[Dict[str, Any]] = []
    fig_packs: Dict[str, Any] = {}

    for sname, sdf38, sdf37 in splits:
        sdf37 = sdf37.merge(sdf38[["City", "Date"]], on=["City", "Date"], how="inner").sort_values(["Date", "City"]).reset_index(drop=True)
        sdf38 = sdf38.merge(sdf37[["City", "Date"]], on=["City", "Date"], how="inner").sort_values(["Date", "City"]).reset_index(drop=True)
        assert (sdf38["City"] == sdf37["City"]).all() and (sdf38["Date"] == sdf37["Date"]).all()

        p38 = _extract_signals_v38(bundle, sdf38)
        p33 = predict_v33_bundle(b33, sdf37)
        p37 = _extract_signals_v37(b37, sdf37)

        yt = sdf38["Tomorrow_AQI"].to_numpy(float)
        yp = sdf38["AQI_persist_24h_ref"].fillna(sdf38["v38_aqi_00_22"]).to_numpy(float)
        yc = sdf38["Tomorrow_Risk_Tier"].astype(int).to_numpy()
        yh = (yc == 2).astype(int)

        r38_85 = _eval_split(sdf38, p38, t_gen_38, float(t_sen_38), q80_38, q90_38, conf_cal)
        r38_90 = _eval_split(sdf38, p38, t_gen_90, float(t_sen_38), q80_38, q90_38, conf_cal)
        r33_m = _eval_split(sdf38, p33, float(b33["t_general"]), float(b33["t_sensitive"]), float(b33.get("conformal_q80_width", 22.7)), float(b33["conformal_q90_width"]), conf_cal)
        r37_m = _eval_split(sdf38, p37, float(b37["t_general"]), float(b37["t_sensitive"]), float(b37["conformal_q80_width"]), float(b37["conformal_q90_width"]), conf_cal)

        report["splits"][sname] = {
            "V3.3_Legacy_h23": r33_m,
            "V3.7_Legacy_h23": r37_m,
            "V3.8_Strict22h_P85": r38_85,
            "V3.8_Strict22h_P90": r38_90,
        }
        for mtag, md in [("V3.3_Legacy_h23", r33_m), ("V3.7_Legacy_h23", r37_m), ("V3.8_Strict22h_P85", r38_85), ("V3.8_Strict22h_P90", r38_90)]:
            comp_rows.append({
                "split": sname, "model": mtag, "N": md["N"], "HR_Pos": md["HR_Pos"],
                "r2": md["r2"], "rmse": md["rmse"], "mae": md["mae"], "skill_pct": md["skill_vs_persistence_pct"],
                "accuracy": md["general"]["accuracy"], "balanced_accuracy": md["general"]["balanced_accuracy"],
                "macro_f1": md["general"]["macro_f1"], "hr_precision": md["general"]["hr_precision"],
                "hr_recall": md["general"]["hr_recall"], "pr_auc": md["general"]["pr_auc"],
                "safe_mod_fpr": md["general"]["safe_mod_fpr"], "sens_recall": md["sensitive"]["hr_recall"],
                "sens_precision": md["sensitive"]["hr_precision"], "sens_fpr": md["sensitive"]["safe_mod_fpr"],
            })

        # Task 3 Precision-Matched PR Curve Comparison at exact equal Precision floors!
        for pt in (0.793, 0.833, 0.850, 0.880):
            m33_p = _recall_at_matched_precision(yh, p33["p_gen"], pt)
            m37_p = _recall_at_matched_precision(yh, p37["p_gen"], pt)
            m38_p = _recall_at_matched_precision(yh, p38["p_gen"], pt)
            pm_rows.append({
                "split": sname, "prec_floor_pct": round(pt * 100, 1),
                "v33_rec_at_prec": m33_p["recall"], "v33_actual_prec": m33_p["actual_prec"],
                "v37_rec_at_prec": m37_p["recall"], "v37_actual_prec": m37_p["actual_prec"],
                "v38_rec_at_prec": m38_p["recall"], "v38_actual_prec": m38_p["actual_prec"],
            })

        if sname in ("unseen12b_cpcb_2025_2026", "test_2025_complete", "test_all_2025_2026"):
            report["bootstraps_v38_vs_v33"][sname] = block_bootstrap_paired(
                sdf38["Date"].to_numpy(), yt, yc,
                p38["p_gen"], t_gen_38, p38["r_pred"],
                p33["p_gen"], float(b33["t_general"]), p33["r_pred"],
                block_len=7, n_boot=400, seed=38,
            )

        if sname in ("val_cal_ext_2024", "test_all_2025_2026", "unseen12b_cpcb_2025_2026"):
            fig_packs[sname] = (yh, p33["p_gen"], p37["p_gen"], p38["p_gen"])

    pd.DataFrame(comp_rows).to_csv(OUT_DIR / "v38_model_comparison.csv", index=False)
    pd.DataFrame(pm_rows).to_csv(OUT_DIR / "v38_precision_matched_comparison.csv", index=False)
    report["precision_matched_comparison"] = pm_rows

    # PR Sweep Table on Val 2024
    pr_sw = []
    p01_v = np.maximum(vc_fin["p_mc"][:, :2], 1e-6)
    c01_v = np.argmax(p01_v, axis=1)
    for t in np.round(np.arange(0.06, 0.88, 0.02), 2):
        b = (vc_fin["p_gen"] >= t).astype(int)
        p3 = np.where(b == 1, 2, c01_v)
        pr_sw.append({
            "t": float(t),
            "hr_prec": round(precision_score(y_vc_hr, b, zero_division=0) * 100.0, 2),
            "hr_rec": round(recall_score(y_vc_hr, b, zero_division=0) * 100.0, 2),
            "hr_f1": round(f1_score(y_vc_hr, b, zero_division=0) * 100.0, 2),
            "bal_acc": round(balanced_accuracy_score(y_vc_cls, p3) * 100.0, 2),
            "macro_f1": round(f1_score(y_vc_cls, p3, average="macro") * 100.0, 2),
        })
    pd.DataFrame(pr_sw).to_csv(OUT_DIR / "v38_pr_sweep_val2024.csv", index=False)

    # Deployed V3.8 Ensemble TreeSHAP Attribution Check
    print("Computing genuine Deployed V3.8 Ensemble TreeSHAP attribution...", flush=True)
    sdf_sh = df_tall.sample(n=min(600, len(df_tall)), random_state=38).reset_index(drop=True)
    X_sh = sdf_sh[feats_v38]
    sw = bundle["reg_stack"].coef_
    wt = max(float(sw[0] + sw[1]), 1e-8)
    wh_s, wc_s = float(sw[0] / wt), float(sw[1] / wt)
    ex_h, ex_c = shap.TreeExplainer(reg_hgb), shap.TreeExplainer(reg_cb)
    sv_ens = wh_s * np.asarray(ex_h.shap_values(X_sh)) + wc_s * np.asarray(ex_c.shap_values(X_sh))
    be_ens = wh_s * float(np.atleast_1d(ex_h.expected_value)[0]) + wc_s * float(np.atleast_1d(ex_c.expected_value)[0])
    recon = be_ens + sv_ens.sum(axis=1)
    raw_lin = wh_s * reg_hgb.predict(X_sh) + wc_s * reg_cb.predict(X_sh)
    report["shap_deployed_audit"] = {
        "weights": {"reg_hgb": round(wh_s, 4), "reg_cb": round(wc_s, 4)},
        "max_additivity_error_aqi": round(float(np.max(np.abs(recon - raw_lin))), 6),
        "top_15_features": [
            {"feature": str(c), "mean_abs_shap": round(float(v), 4)}
            for c, v in sorted(zip(feats_v38, np.abs(sv_ens).mean(axis=0)), key=lambda x: -x[1])[:15]
        ],
    }

    # Promotion Check (promote_v38 requires Test All Prec>=85% AND Rec > 66.59% AND R2 > V3.3 R2 & Unseen12B parity)
    t_all_s = report["splits"]["test_all_2025_2026"]
    u_12b_s = report["splits"]["unseen12b_cpcb_2025_2026"]
    r38_t = t_all_s["V3.8_Strict22h_P85"]
    r33_t = t_all_s["V3.3_Legacy_h23"]
    promote_v38 = (
        r38_t["general"]["hr_precision"] >= 85.0
        and r38_t["general"]["hr_recall"] > r33_t["general"]["hr_recall"]
        and r38_t["r2"] > r33_t["r2"]
        and u_12b_s["V3.8_Strict22h_P85"]["general"]["hr_precision"] >= 85.0
    )
    report["promote_v38_ground"] = bool(promote_v38)

    # Plots: V3.3 vs V3.7 vs V3.8 PR/ROC + Precision-Matched Recall Bars
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    for lbl, y_vec, p_vec, ls, col in [
        ("Val 2024 V3.3 (PR={:.4f})", fig_packs["val_cal_ext_2024"][0], fig_packs["val_cal_ext_2024"][1], "--", "#64748b"),
        ("Val 2024 V3.8 Strict22h (PR={:.4f})", fig_packs["val_cal_ext_2024"][0], fig_packs["val_cal_ext_2024"][3], "-", "#2563eb"),
        ("Test 25-26 V3.3 (PR={:.4f})", fig_packs["test_all_2025_2026"][0], fig_packs["test_all_2025_2026"][1], "--", "#f59e0b"),
        ("Test 25-26 V3.8 Strict22h (PR={:.4f})", fig_packs["test_all_2025_2026"][0], fig_packs["test_all_2025_2026"][3], "-", "#10b981"),
        ("Unseen-12B V3.3 (PR={:.4f})", fig_packs["unseen12b_cpcb_2025_2026"][0], fig_packs["unseen12b_cpcb_2025_2026"][1], ":", "#ef4444"),
        ("Unseen-12B V3.8 Strict22h (PR={:.4f})", fig_packs["unseen12b_cpcb_2025_2026"][0], fig_packs["unseen12b_cpcb_2025_2026"][3], "-", "#7c3aed"),
    ]:
        pr, rc, _ = precision_recall_curve(y_vec, p_vec)
        axes[0].plot(rc * 100, pr * 100, linestyle=ls, color=col, lw=1.9, label=lbl.format(average_precision_score(y_vec, p_vec)))
        fp, tp, _ = roc_curve(y_vec, p_vec)
        axes[1].plot(fp * 100, tp * 100, linestyle=ls, color=col, lw=1.9, label=lbl.replace("PR=", "AUC=").format(roc_auc_score(y_vec, p_vec)))

    axes[0].axhline(85, color="#0f172a", ls=":", lw=1.1, label="85% Precision Floor")
    axes[0].set_xlim(35, 100); axes[0].set_ylim(50, 100)
    axes[0].set_xlabel("High-Risk Recall (%)"); axes[0].set_ylabel("High-Risk Precision (%)")
    axes[0].set_title("PR Curves: Strict <=22h V3.8 vs Legacy V3.3 (Zero hour-23 Leakage)")
    axes[0].grid(alpha=0.25); axes[0].legend(fontsize=7.8, loc="lower left")

    axes[1].set_xlim(0, 12); axes[1].set_ylim(50, 100)
    axes[1].set_xlabel("False Positive Rate (%)"); axes[1].set_ylabel("True Positive Rate (%)")
    axes[1].set_title("ROC Curves (0-12% FPR Zoom): V3.3 vs V3.8 Strict <=22h")
    axes[1].grid(alpha=0.25); axes[1].legend(fontsize=7.8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "v38_pr_roc_comparison.png", dpi=180)
    plt.close(fig)

    report["elapsed_sec"] = round(time.time() - t0, 2)
    (OUT_DIR / "v38_evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nSaved {OUT_DIR / 'v38_evaluation_report.json'} in {report['elapsed_sec']}s | promote_v38_ground={promote_v38}", flush=True)
    for row in comp_rows:
        print(f"  [{row['split']:24s}] {row['model']:20s} R2={row['r2']:.4f} RMSE={row['rmse']:5.2f} Acc={row['accuracy']:5.2f}% Prec={row['hr_precision']:5.2f}% Rec={row['hr_recall']:5.2f}% PRAUC={row['pr_auc']:.4f} SensR={row['sens_recall']:5.2f}%", flush=True)
    print("\n--- Task 3 Precision-Matched Recall Comparison (V3.3 vs V3.7 vs V3.8 Strict22h) ---")
    for pm in pm_rows:
        if pm["split"] in ("val_cal_ext_2024", "test_all_2025_2026", "unseen12b_cpcb_2025_2026"):
            print(f"  [{pm['split']:24s}] @ Prec>={pm['prec_floor_pct']:4.1f}% -> V3.3={pm['v33_rec_at_prec']:5.2f}% | V3.7={pm['v37_rec_at_prec']:5.2f}% | V3.8={pm['v38_rec_at_prec']:5.2f}%", flush=True)


if __name__ == "__main__":
    main()
