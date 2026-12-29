"""
AirSeva V3.3 — Operational CAMS-to-Tomorrow-CPCB Domain-Adapted Specialist (Task 4).

Uses ONLY 100% live-obtainable operational features (Open-Meteo CAMS pollutants,
diurnal eve/aft splits, CAMS Dust & AOD, CAMS lags 1..30d, ERA5 weather + BLH,
NWP t+1 forecasts, NASA FIRMS NRT upwind fires, and frozen <=2024 City-Month domain
adaptation calibration priors).
ZERO daily ground-lag features used, ensuring exact parity with live Flask serving!
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CITY_COORDS  # noqa: E402
from scripts.analyze_v3_classification_baseline import compute_detailed_metrics  # noqa: E402
from src.v3_train_pipeline import regression_metrics  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")
OUT_DIR = PROJECT_ROOT / "reports" / "v33_opt"


def _compute_cams_frame(df_v33: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, Any]]:
    cams = pd.read_parquet(DATA_PROCESSED_DIR / "open_meteo_cams_2022_2026.parquet").copy()
    cams["Date_dt"] = pd.to_datetime(cams["Date"])
    frames: List[pd.DataFrame] = []

    for city, g in cams.groupby("City", sort=True):
        g = (
            g.drop_duplicates("Date_dt")
            .set_index("Date_dt")
            .sort_index()
            .reindex(pd.date_range(g["Date_dt"].min(), g["Date_dt"].max(), freq="D"))
        )
        g["City"] = city
        g["Date"] = g.index.strftime("%Y-%m-%d")
        caqi = pd.to_numeric(g["cams_AQI"], errors="coerce")
        pm25 = pd.to_numeric(g["cams_PM2.5"], errors="coerce")
        pm10 = pd.to_numeric(g["cams_PM10"], errors="coerce")

        for lag in [1, 2, 3, 7, 14, 30]:
            g[f"cams_AQI_lag{lag}"] = caqi.shift(lag)
        for win in [3, 7, 14, 30]:
            mp = max(1, win // 3)
            g[f"cams_AQI_roll{win}"] = caqi.rolling(win, min_periods=mp).mean()
        g["cams_AQI_roll_std_7"] = caqi.rolling(7, min_periods=2).std()
        g["cams_AQI_roll_max_7"] = caqi.rolling(7, min_periods=2).max()
        g["cams_AQI_ema3"] = caqi.ewm(span=3, adjust=False, ignore_na=True).mean()
        g["cams_AQI_ema7"] = caqi.ewm(span=7, adjust=False, ignore_na=True).mean()
        g["cams_AQI_diff1"] = caqi - g["cams_AQI_lag1"]
        g["cams_AQI_diff3"] = caqi - g["cams_AQI_lag3"]
        g["cams_AQI_diff7"] = caqi - g["cams_AQI_lag7"]

        g["cams_PM25_roll3"] = pm25.rolling(3, min_periods=1).mean()
        g["cams_PM25_roll7"] = pm25.rolling(7, min_periods=2).mean()
        g["cams_PM25_diff1"] = pm25 - pm25.shift(1)
        g["cams_PM10_roll3"] = pm10.rolling(3, min_periods=1).mean()
        g["cams_PM10_roll7"] = pm10.rolling(7, min_periods=2).mean()

        eve_25 = pd.to_numeric(g.get("PM2.5_eve_cams"), errors="coerce")
        aft_25 = pd.to_numeric(g.get("PM2.5_aft_cams"), errors="coerce")
        eve_10 = pd.to_numeric(g.get("PM10_eve_cams"), errors="coerce")
        aft_10 = pd.to_numeric(g.get("PM10_aft_cams"), errors="coerce")
        g["cams_PM25_eve_minus_aft"] = eve_25 - aft_25
        g["cams_PM10_eve_minus_aft"] = eve_10 - aft_10
        g["cams_PM25_eve_ratio_day"] = eve_25 / np.maximum(pm25, 2.0)

        frames.append(g.reset_index(drop=True))

    df_cams = pd.concat(frames, ignore_index=True)

    # Strict merge of ONLY weather/BLH/NWP/Dust/FIRMS & targets (NO ground AQI features!)
    live_meta_cols = [
        "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
        "relative_humidity_2m_mean", "dew_point_2m_mean", "surface_pressure_mean",
        "precipitation_sum", "rain_sum", "rain_3d_sum", "rain_7d_sum",
        "wind_speed_10m_max", "wind_speed_10m_mean", "wind_gusts_10m_max",
        "wind_direction_10m_dominant", "wind_u", "wind_v", "wind_diff_1d", "pressure_diff_1d",
        "shortwave_radiation_sum", "cloud_cover_mean",
        "blh_mean", "blh_min", "blh_max", "blh_night_mean", "blh_day_mean",
        "blh_eve_20_23", "blh_inversion_ratio", "blh_diff_1d", "ventilation_index",
        "fc_t1_temp_mean", "fc_t1_rh_mean", "fc_t1_pressure_mean", "fc_t1_precip_sum",
        "fc_t1_wind_mean", "fc_t1_wind_dir", "fc_t1_cloud_mean",
        "fc_t1_wind_change", "fc_t1_temp_change", "fc_t1_press_change",
        "cams_dust_mean", "cams_dust_max", "cams_dust_eve", "cams_aod_mean", "cams_aod_max", "cams_aod_eve",
        "cams_dust_diff1", "cams_aod_diff1",
        "fire_cnt_150km", "fire_frp_150km", "fire_cnt_350km", "fire_frp_350km",
        "fire_upwind_frp", "fire_upwind_cnt", "fire_upwind_frp_roll3", "fire_log_upwind_frp",
        "elevation_m", "latitude", "longitude", "doy_sin", "doy_cos", "month_sin", "month_cos", "city_id",
    ]
    avail_meta = [c for c in live_meta_cols if c in df_v33.columns]
    merged = (
        df_cams.merge(
            df_v33[["City", "Date", "Tomorrow_AQI", "Tomorrow_Risk_Tier", "AQI"] + avail_meta],
            on=["City", "Date"],
            how="inner",
        )
        .dropna(subset=["cams_AQI", "Tomorrow_AQI"])
        .sort_values(["Date", "City"])
        .reset_index(drop=True)
    )

    # Fit strictly <=2024-12-23 City-Month domain-adaptation calibration priors (ZERO leakage!)
    merged["Month"] = pd.to_datetime(merged["Date"]).dt.month
    tr_hist = df_v33[df_v33["Date"] <= "2024-12-23"].copy()
    tr_hist["Month"] = pd.to_datetime(tr_hist["Date"]).dt.month
    tr_cams = merged[merged["Date"] <= "2024-12-23"].copy()

    cm_ground_med = tr_hist.groupby(["City", "Month"])["AQI"].median().to_dict()
    cm_ground_p75 = tr_hist.groupby(["City", "Month"])["AQI"].quantile(0.75).to_dict()
    city_ground_med = tr_hist.groupby("City")["AQI"].median().to_dict()
    global_ground_med = float(tr_hist["AQI"].median())

    tr_cams["ratio"] = tr_cams["AQI"] / np.maximum(tr_cams["cams_AQI"], 20.0)
    tr_cams["bias"] = tr_cams["AQI"] - tr_cams["cams_AQI"]
    cm_ratio = tr_cams.groupby(["City", "Month"])["ratio"].median().clip(0.4, 3.5).to_dict()
    cm_bias = tr_cams.groupby(["City", "Month"])["bias"].median().clip(-120.0, 180.0).to_dict()
    c_ratio = tr_cams.groupby("City")["ratio"].median().clip(0.4, 3.5).to_dict()
    c_bias = tr_cams.groupby("City")["bias"].median().clip(-120.0, 180.0).to_dict()

    cm_keys = list(zip(merged["City"], merged["Month"]))
    merged["cm_ground_median"] = [float(cm_ground_med.get(k, city_ground_med.get(k[0], global_ground_med))) for k in cm_keys]
    merged["cm_ground_p75"] = [float(cm_ground_p75.get(k, city_ground_med.get(k[0], global_ground_med))) for k in cm_keys]
    merged["cm_cams_ratio"] = [float(cm_ratio.get(k, c_ratio.get(k[0], 1.0))) for k in cm_keys]
    merged["cm_cams_bias"] = [float(cm_bias.get(k, c_bias.get(k[0], 0.0))) for k in cm_keys]

    merged["cams_calibrated_aqi"] = np.clip(merged["cams_AQI"] * merged["cm_cams_ratio"], 0.0, 500.0)
    merged["cams_plus_bias_aqi"] = np.clip(merged["cams_AQI"] + merged["cm_cams_bias"], 0.0, 500.0)
    merged["cams_stagnation_blh"] = merged["cams_calibrated_aqi"] / np.maximum(merged["blh_eve_20_23"], 50.0)
    fc_ws_eff = merged["fc_t1_wind_mean"].combine_first(merged["wind_speed_10m_mean"]) if "fc_t1_wind_mean" in merged.columns else merged["wind_speed_10m_mean"]
    merged["cams_fc_vent_proxy"] = merged["cams_calibrated_aqi"] / np.maximum(fc_ws_eff, 1.5)
    merged["cams_fire_x_cal"] = np.log1p(merged["fire_upwind_frp"].fillna(0.0)) * (merged["cams_calibrated_aqi"] / 100.0)

    # Bundle serializable string-keyed lookup dict for Flask serving
    priors = {
        "global_ground_median": global_ground_med,
        "city_ground_median": {str(k): float(v) for k, v in city_ground_med.items()},
        "cm_ground_median": {f"{k[0]}__{int(k[1])}": float(v) for k, v in cm_ground_med.items()},
        "cm_ground_p75": {f"{k[0]}__{int(k[1])}": float(v) for k, v in cm_ground_p75.items()},
        "cm_cams_ratio": {f"{k[0]}__{int(k[1])}": float(v) for k, v in cm_ratio.items()},
        "cm_cams_bias": {f"{k[0]}__{int(k[1])}": float(v) for k, v in cm_bias.items()},
        "city_cams_ratio": {str(k): float(v) for k, v in c_ratio.items()},
        "city_cams_bias": {str(k): float(v) for k, v in c_bias.items()},
    }
    return merged, priors


def build_and_evaluate_v33_cams_specialist() -> Dict[str, Any]:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_v33 = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v33_supervised.parquet")
    df_m, priors = _compute_cams_frame(df_v33)

    excluded = {"City", "Date", "Tomorrow_AQI", "Tomorrow_Risk_Tier", "AQI", "Month", "cams_dominant_pollutant"}
    cams_feats = [c for c in df_m.columns if c not in excluded and pd.api.types.is_numeric_dtype(df_m[c])]

    # 1. Internal chronological Val split within <=2024 to tune blend & thresholds zero-leakage
    sub_tr = df_m[df_m["Date"] <= "2024-06-30"].reset_index(drop=True)
    sub_val = df_m[(df_m["Date"] >= "2024-07-01") & (df_m["Date"] <= "2024-12-23")].reset_index(drop=True)

    r_hgb_v = HistGradientBoostingRegressor(max_iter=450, learning_rate=0.035, max_leaf_nodes=55, min_samples_leaf=28, l2_regularization=4.0, random_state=42).fit(sub_tr[cams_feats], sub_tr["Tomorrow_AQI"])
    r_cb_v = CatBoostRegressor(iterations=700, depth=6, learning_rate=0.04, l2_leaf_reg=6.0, random_seed=42, verbose=0, thread_count=4).fit(sub_tr[cams_feats], sub_tr["Tomorrow_AQI"])
    p_val_hgb = np.clip(r_hgb_v.predict(sub_val[cams_feats]), 0.0, 500.0)
    p_val_cb = np.clip(r_cb_v.predict(sub_val[cams_feats]), 0.0, 500.0)
    best_w, best_rmse = 0.5, 999.0
    for w_h in np.linspace(0.0, 1.0, 11):
        rm = float(np.sqrt(np.mean((w_h * p_val_hgb + (1.0 - w_h) * p_val_cb - sub_val["Tomorrow_AQI"].to_numpy()) ** 2)))
        if rm < best_rmse:
            best_rmse, best_w = rm, float(w_h)

    y_tr_c = sub_tr["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_val_c = sub_val["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    c_hgb_v = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.03, max_leaf_nodes=40, min_samples_leaf=30, l2_regularization=6.0, random_state=42).fit(sub_tr[cams_feats], y_tr_c)
    c_cb_v = CatBoostClassifier(iterations=650, depth=5, learning_rate=0.035, l2_leaf_reg=6.0, random_seed=42, verbose=0, thread_count=4).fit(sub_tr[cams_feats], y_tr_c)
    pr_val = 0.4 * c_hgb_v.predict_proba(sub_val[cams_feats]) + 0.6 * c_cb_v.predict_proba(sub_val[cams_feats])

    # Search thresholds strictly on Val (2024 H2)
    best_gen_t, best_gen_f1 = 0.35, -1.0
    best_sen_t, best_sen_r, best_sen_p = 0.12, -1.0, -1.0
    y_val_hr = (y_val_c == 2).astype(int)
    for t in np.round(np.arange(0.05, 0.70, 0.02), 2):
        dm = compute_detailed_metrics(y_val_c, pr_val, threshold=float(t))
        if dm["high_risk_f1"] > best_gen_f1:
            best_gen_f1, best_gen_t = dm["high_risk_f1"], float(t)
        if dm["high_risk_recall"] >= 88.0 and dm["high_risk_precision"] > best_sen_p:
            best_sen_p, best_sen_r, best_sen_t = dm["high_risk_precision"], dm["high_risk_recall"], float(t)
    if best_sen_p < 0:
        best_sen_t = 0.10

    # 2. Final Fit on Full <=2024-12-23 CAMS Training Split (matching V3.0 window!)
    tr_full = df_m[df_m["Date"] <= "2024-12-23"].reset_index(drop=True)
    te_all = df_m[df_m["Date"] >= "2025-01-01"].reset_index(drop=True)
    te_2025 = df_m[(df_m["Date"] >= "2025-01-01") & (df_m["Date"] <= "2025-12-31")].reset_index(drop=True)
    te_2026_sep_nov = df_m[df_m["Date"] >= "2026-09-01"].reset_index(drop=True)

    tr_yr = pd.to_datetime(tr_full["Date"]).dt.year.to_numpy()
    w_tr = np.where(tr_yr >= 2024, 1.35, np.where(tr_yr >= 2023, 1.0, 0.75))

    reg_hgb = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.032, max_leaf_nodes=55, min_samples_leaf=28, l2_regularization=4.0, random_state=42).fit(tr_full[cams_feats], tr_full["Tomorrow_AQI"], sample_weight=w_tr)
    reg_cb = CatBoostRegressor(iterations=750, depth=6, learning_rate=0.038, l2_leaf_reg=6.0, random_seed=42, verbose=0, thread_count=4).fit(tr_full[cams_feats], tr_full["Tomorrow_AQI"], sample_weight=w_tr)

    y_trf_c = tr_full["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    cls_hgb = HistGradientBoostingClassifier(max_iter=450, learning_rate=0.028, max_leaf_nodes=42, min_samples_leaf=30, l2_regularization=6.0, random_state=42).fit(tr_full[cams_feats], y_trf_c, sample_weight=w_tr)
    cls_cb = CatBoostClassifier(iterations=700, depth=5, learning_rate=0.032, l2_leaf_reg=6.0, random_seed=42, verbose=0, thread_count=4).fit(tr_full[cams_feats], y_trf_c, sample_weight=w_tr)
    cls_cb_sens = CatBoostClassifier(iterations=650, depth=5, learning_rate=0.032, l2_leaf_reg=6.0, class_weights=[1.0, 1.2, 5.0], random_seed=142, verbose=0, thread_count=4).fit(tr_full[cams_feats], y_trf_c, sample_weight=w_tr)

    # Also compare head-to-head against preserved V3.0 CAMS Specialist
    v30_cams = joblib.load(PROJECT_ROOT / "artifacts" / "v3_champion" / "v3_cams_specialist_bundle.joblib")
    v30_feats = v30_cams["features"]

    def _eval_split(sub: pd.DataFrame, tag: str) -> Dict[str, Any]:
        y_t = sub["Tomorrow_AQI"].to_numpy(dtype=float)
        y_c = sub["Tomorrow_Risk_Tier"].astype(int).to_numpy()
        y_pers_raw = sub["cams_AQI"].to_numpy(dtype=float)
        y_pers_cal = sub["cams_calibrated_aqi"].to_numpy(dtype=float)

        # V3.0 baseline prediction
        for fc in v30_feats:
            if fc not in sub.columns:
                sub = sub.copy()
                sub[fc] = np.nan
        p_v30 = np.clip(v30_cams["reg_model"].predict(sub[v30_feats]), 0.0, 500.0)
        pr_v30 = v30_cams["cls_model"].predict_proba(sub[v30_feats])
        m_v30_r = regression_metrics(y_t, p_v30, y_pers_raw)
        m_v30_g = compute_detailed_metrics(y_c, pr_v30, threshold=0.35)
        m_v30_s = compute_detailed_metrics(y_c, pr_v30, threshold=0.10)

        # V3.3 CAMS Specialist prediction
        p_v33 = np.clip(best_w * reg_hgb.predict(sub[cams_feats]) + (1.0 - best_w) * reg_cb.predict(sub[cams_feats]), 0.0, 500.0)
        pr_v33 = 0.4 * cls_hgb.predict_proba(sub[cams_feats]) + 0.6 * cls_cb.predict_proba(sub[cams_feats])
        m_v33_r = regression_metrics(y_t, p_v33, y_pers_cal)
        m_v33_vs_raw = regression_metrics(y_t, p_v33, y_pers_raw)
        m_v33_g = compute_detailed_metrics(y_c, pr_v33, threshold=best_gen_t)
        m_v33_s = compute_detailed_metrics(y_c, 0.5 * pr_v33 + 0.5 * cls_cb_sens.predict_proba(sub[cams_feats]), threshold=best_sen_t)

        return {
            "window": tag,
            "n_samples": int(len(sub)),
            "raw_cams_metrics": regression_metrics(y_t, y_pers_raw, y_pers_raw),
            "calibrated_cams_baseline": regression_metrics(y_t, y_pers_cal, y_pers_raw),
            "v30_cams_specialist": {
                "reg": m_v30_r,
                "cls_general_t035": {k: v for k, v in m_v30_g.items() if k != "confusion_matrix"},
                "cls_sensitive_t010": {k: v for k, v in m_v30_s.items() if k != "confusion_matrix"},
            },
            "v33_cams_specialist": {
                "reg_vs_calibrated_pers": m_v33_r,
                "reg_vs_raw_cams": m_v33_vs_raw,
                "cls_general": {k: v for k, v in m_v33_g.items() if k != "confusion_matrix"},
                "cls_sensitive": {k: v for k, v in m_v33_s.items() if k != "confusion_matrix"},
            },
        }

    eval_2526 = _eval_split(te_all, "2025_2026_all")
    eval_2025 = _eval_split(te_2025, "2025_complete_firms")
    eval_sep_nov_26 = _eval_split(te_2026_sep_nov, "2026_09_to_11_prospective")

    bundle = {
        "version": "v3.3",
        "reg_model": reg_hgb,
        "cls_model": cls_cb,
        "reg_hgb": reg_hgb,
        "reg_cb": reg_cb,
        "reg_hgb_weight": best_w,
        "cls_hgb": cls_hgb,
        "cls_cb": cls_cb,
        "cls_cb_sens": cls_cb_sens,
        "t_general": best_gen_t,
        "t_sensitive": best_sen_t,
        "features": cams_feats,
        "priors": priors,
        "conformal_q80_width": round(float(np.quantile(np.abs(sub_val["Tomorrow_AQI"].to_numpy() - np.clip(best_w * p_val_hgb + (1.0 - best_w) * p_val_cb, 0.0, 500.0)), 0.80)), 2),
        "val_rmse_cams": round(float(best_rmse), 2),
        "city_to_id": dict(zip(df_v33["City"], df_v33["city_id"])),
        "elevations": df_v33.groupby("City")["elevation_m"].first().to_dict(),
        "eval_summary": {
            "2025_2026_all": eval_2526,
            "2025_complete_firms": eval_2025,
            "2026_09_to_11_prospective": eval_sep_nov_26,
        },
    }
    joblib.dump(bundle, OUT_DIR / "v33_cams_specialist_bundle.joblib")

    report = {
        "elapsed_sec": round(time.time() - t0, 2),
        "n_features": len(cams_feats),
        "val_blend_hgb_weight": best_w,
        "val_t_general": best_gen_t,
        "val_t_sensitive": best_sen_t,
        "evaluations": bundle["eval_summary"],
    }
    (OUT_DIR / "v33_cams_specialist_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def build_v33_cams_live_row(
    bundle: Dict[str, Any],
    live_bundle: Dict[str, Any],
    city: str,
    reference_date: str,
) -> pd.DataFrame:
    """
    Assemble the exact V3.3 CAMS Specialist feature vector from live Open-Meteo telemetry
    (`daily_aq_series`, `hourly_aq`, `daily_wx_series`, `daily_blh`, `daily_cams_dust`,
     `tomorrow_wx_forecast`, `live_firms`) with zero train-serve skew.
    """
    aq_map = {str(a.get("date")): a for a in (live_bundle.get("daily_aq_series") or []) if a.get("date")}
    wx_map = {str(w.get("date")): w for w in (live_bundle.get("daily_wx_series") or []) if w.get("date")}
    blh_map = {str(b.get("Date")): b for b in (live_bundle.get("daily_blh") or []) if b.get("Date")}
    dust_map = {str(d.get("Date")): d for d in (live_bundle.get("daily_cams_dust") or []) if d.get("Date")}
    hourly_aq = live_bundle.get("hourly_aq") or []

    ref_dt = pd.Timestamp(reference_date)
    cur_aq = aq_map.get(reference_date, {})
    cur_wx = wx_map.get(reference_date, {})
    cur_blh = blh_map.get(reference_date, {})
    prev_blh = blh_map.get((ref_dt - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), {})
    cur_dust = dust_map.get(reference_date, {})
    prev_dust = dust_map.get((ref_dt - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), {})

    def _f(d: Dict[str, Any], k: str) -> float:
        v = d.get(k)
        try:
            fv = float(v)
            return fv if np.isfinite(fv) else float("nan")
        except Exception:
            return float("nan")

    # Diurnal CAMS evening (20..23h) & afternoon (12..16h) aggregates on reference_date
    eve_vals: Dict[str, List[float]] = {k: [] for k in ["pm2_5", "pm10", "no2", "co", "o3"]}
    aft_vals: Dict[str, List[float]] = {k: [] for k in ["pm2_5", "pm10", "no2", "co", "o3"]}
    col_map = {"pm2_5": "pm2_5", "pm10": "pm10", "no2": "nitrogen_dioxide", "co": "carbon_monoxide", "o3": "ozone"}
    for h in hourly_aq:
        if str(h.get("Date") or str(h.get("time", ""))[:10]) != reference_date:
            continue
        hr = int(h.get("hour", int(str(h.get("time", "0000000000000"))[11:13] or -1)))
        target_dict = eve_vals if hr in (20, 21, 22, 23) else (aft_vals if hr in (12, 13, 14, 15, 16) else None)
        if target_dict is None:
            continue
        for short_k, api_k in col_map.items():
            val = _f(h, api_k)
            if short_k == "co" and np.isfinite(val):
                val = val / 1000.0  # ug/m3 -> mg/m3 parity with CPCB/offline
            if np.isfinite(val):
                target_dict[short_k].append(val)

    def _m(vals: List[float], fallback: float = float("nan")) -> float:
        return float(np.mean(vals)) if vals else fallback

    caqi = _f(cur_aq, "AQI")
    cpm25 = _f(cur_aq, "PM2.5")
    cpm10 = _f(cur_aq, "PM10")

    def _lag_aq(days: int, key: str = "AQI") -> float:
        return _f(aq_map.get((ref_dt - pd.Timedelta(days=days)).strftime("%Y-%m-%d"), {}), key)

    aqi_series_30 = [_lag_aq(d) for d in range(29, -1, -1)]
    aqi_arr = pd.Series(aqi_series_30, dtype=float)
    pm25_7 = pd.Series([_lag_aq(d, "PM2.5") for d in range(6, -1, -1)], dtype=float)
    pm10_7 = pd.Series([_lag_aq(d, "PM10") for d in range(6, -1, -1)], dtype=float)

    eve_25 = _m(eve_vals["pm2_5"])
    aft_25 = _m(aft_vals["pm2_5"])
    eve_10 = _m(eve_vals["pm10"])
    aft_10 = _m(aft_vals["pm10"])

    # Weather & BLH
    ws = _f(cur_wx, "wind_speed_10m_mean")
    wd = _f(cur_wx, "wind_direction_10m_dominant")
    ws_prev = _f(wx_map.get((ref_dt - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), {}), "wind_speed_10m_mean")
    pr_now = _f(cur_wx, "surface_pressure_mean")
    pr_prev = _f(wx_map.get((ref_dt - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), {}), "surface_pressure_mean")
    t_now = _f(cur_wx, "temperature_2m_mean")
    rain_3d = float(np.nansum([_f(wx_map.get((ref_dt - pd.Timedelta(days=d)).strftime("%Y-%m-%d"), {}), "rain_sum") for d in range(3)]))
    rain_7d = float(np.nansum([_f(wx_map.get((ref_dt - pd.Timedelta(days=d)).strftime("%Y-%m-%d"), {}), "rain_sum") for d in range(7)]))

    blh_m = _f(cur_blh, "blh_mean")
    blh_p = _f(prev_blh, "blh_mean")
    blh_day = _f(cur_blh, "blh_day_mean")
    blh_eve = _f(cur_blh, "blh_eve_20_23")

    fc = live_bundle.get("tomorrow_wx_forecast") or {}
    firms = live_bundle.get("live_firms") or {}

    # Priors lookup
    pri = bundle.get("priors", {})
    m_int = int(ref_dt.month)
    cm_k = f"{city}__{m_int}"
    g_med = float(pri.get("global_ground_median", 100.0))
    cm_g_med = float(pri.get("cm_ground_median", {}).get(cm_k, pri.get("city_ground_median", {}).get(city, g_med)))
    cm_g_p75 = float(pri.get("cm_ground_p75", {}).get(cm_k, cm_g_med))
    cm_ratio = float(pri.get("cm_cams_ratio", {}).get(cm_k, pri.get("city_cams_ratio", {}).get(city, 1.0)))
    cm_bias = float(pri.get("cm_cams_bias", {}).get(cm_k, pri.get("city_cams_bias", {}).get(city, 0.0)))

    cams_cal = float(np.clip(caqi * cm_ratio, 0.0, 500.0)) if np.isfinite(caqi) else float("nan")
    cams_pbias = float(np.clip(caqi + cm_bias, 0.0, 500.0)) if np.isfinite(caqi) else float("nan")
    fc_ws = _f(fc, "fc_t1_wind_mean")
    fc_ws_eff = fc_ws if np.isfinite(fc_ws) else ws
    fire_up = _f(firms, "fire_upwind_frp")

    doy = float(ref_dt.dayofyear)
    rad_wd = np.deg2rad(wd) if np.isfinite(wd) else float("nan")

    row: Dict[str, Any] = {
        "cams_PM2.5": cpm25, "cams_PM10": cpm10, "cams_NO2": _f(cur_aq, "NO2"),
        "cams_SO2": _f(cur_aq, "SO2"), "cams_CO": _f(cur_aq, "CO"), "cams_O3": _f(cur_aq, "O3"),
        "cams_AQI": caqi,
        "PM2.5_eve_cams": eve_25, "PM10_eve_cams": eve_10, "NO2_eve_cams": _m(eve_vals["no2"]),
        "CO_eve_cams": _m(eve_vals["co"]), "O3_eve_cams": _m(eve_vals["o3"]),
        "PM2.5_aft_cams": aft_25, "PM10_aft_cams": aft_10, "NO2_aft_cams": _m(aft_vals["no2"]),
        "CO_aft_cams": _m(aft_vals["co"]), "O3_aft_cams": _m(aft_vals["o3"]),
        "cams_PM25_eve_minus_aft": eve_25 - aft_25, "cams_PM10_eve_minus_aft": eve_10 - aft_10,
        "cams_PM25_eve_ratio_day": eve_25 / max(cpm25, 2.0) if np.isfinite(eve_25) and np.isfinite(cpm25) else float("nan"),
        "cams_AQI_lag1": _lag_aq(1), "cams_AQI_lag2": _lag_aq(2), "cams_AQI_lag3": _lag_aq(3),
        "cams_AQI_lag7": _lag_aq(7), "cams_AQI_lag14": _lag_aq(14), "cams_AQI_lag30": _lag_aq(30),
        "cams_AQI_roll3": float(aqi_arr.tail(3).mean()),
        "cams_AQI_roll7": float(aqi_arr.tail(7).mean()),
        "cams_AQI_roll14": float(aqi_arr.tail(14).mean()),
        "cams_AQI_roll30": float(aqi_arr.mean()),
        "cams_AQI_roll_std_7": float(aqi_arr.tail(7).std()) if aqi_arr.tail(7).notna().sum() >= 2 else float("nan"),
        "cams_AQI_roll_max_7": float(aqi_arr.tail(7).max()),
        "cams_AQI_ema3": float(aqi_arr.ewm(span=3, adjust=False, ignore_na=True).mean().iloc[-1]),
        "cams_AQI_ema7": float(aqi_arr.ewm(span=7, adjust=False, ignore_na=True).mean().iloc[-1]),
        "cams_AQI_diff1": caqi - _lag_aq(1), "cams_AQI_diff3": caqi - _lag_aq(3), "cams_AQI_diff7": caqi - _lag_aq(7),
        "cams_PM25_roll3": float(pm25_7.tail(3).mean()), "cams_PM25_roll7": float(pm25_7.mean()),
        "cams_PM25_diff1": cpm25 - _lag_aq(1, "PM2.5"),
        "cams_PM10_roll3": float(pm10_7.tail(3).mean()), "cams_PM10_roll7": float(pm10_7.mean()),
        "temperature_2m_max": _f(cur_wx, "temperature_2m_max"), "temperature_2m_min": _f(cur_wx, "temperature_2m_min"),
        "temperature_2m_mean": t_now, "relative_humidity_2m_mean": _f(cur_wx, "relative_humidity_2m_mean"),
        "dew_point_2m_mean": _f(cur_wx, "dew_point_2m_mean"), "surface_pressure_mean": pr_now,
        "precipitation_sum": _f(cur_wx, "precipitation_sum"), "rain_sum": _f(cur_wx, "rain_sum"),
        "rain_3d_sum": rain_3d, "rain_7d_sum": rain_7d,
        "wind_speed_10m_max": _f(cur_wx, "wind_speed_10m_max"), "wind_speed_10m_mean": ws,
        "wind_gusts_10m_max": _f(cur_wx, "wind_gusts_10m_max"), "wind_direction_10m_dominant": wd,
        "wind_u": float(-ws * np.sin(rad_wd)) if np.isfinite(ws) and np.isfinite(rad_wd) else float("nan"),
        "wind_v": float(-ws * np.cos(rad_wd)) if np.isfinite(ws) and np.isfinite(rad_wd) else float("nan"),
        "wind_diff_1d": ws - ws_prev, "pressure_diff_1d": pr_now - pr_prev,
        "shortwave_radiation_sum": _f(cur_wx, "shortwave_radiation_sum"),
        "cloud_cover_mean": _f(cur_blh, "cloud_cover_mean"),
        "blh_mean": blh_m, "blh_min": _f(cur_blh, "blh_min"), "blh_max": _f(cur_blh, "blh_max"),
        "blh_night_mean": _f(cur_blh, "blh_night_mean"), "blh_day_mean": blh_day,
        "blh_eve_20_23": blh_eve,
        "blh_inversion_ratio": (blh_day / max(blh_eve, 30.0)) if np.isfinite(blh_day) and np.isfinite(blh_eve) else float("nan"),
        "blh_diff_1d": blh_m - blh_p,
        "ventilation_index": (blh_m * ws) if np.isfinite(blh_m) and np.isfinite(ws) else float("nan"),
        "fc_t1_temp_mean": _f(fc, "fc_t1_temp_mean"), "fc_t1_rh_mean": _f(fc, "fc_t1_rh_mean"),
        "fc_t1_pressure_mean": _f(fc, "fc_t1_pressure_mean"), "fc_t1_precip_sum": _f(fc, "fc_t1_precip_sum"),
        "fc_t1_wind_mean": fc_ws, "fc_t1_wind_dir": _f(fc, "fc_t1_wind_dir"), "fc_t1_cloud_mean": _f(fc, "fc_t1_cloud_mean"),
        "fc_t1_wind_change": fc_ws - ws, "fc_t1_temp_change": _f(fc, "fc_t1_temp_mean") - t_now,
        "fc_t1_press_change": _f(fc, "fc_t1_pressure_mean") - pr_now,
        "cams_dust_mean": _f(cur_dust, "cams_dust_mean"), "cams_dust_max": _f(cur_dust, "cams_dust_max"),
        "cams_dust_eve": _f(cur_dust, "cams_dust_eve"), "cams_aod_mean": _f(cur_dust, "cams_aod_mean"),
        "cams_aod_max": _f(cur_dust, "cams_aod_max"), "cams_aod_eve": _f(cur_dust, "cams_aod_eve"),
        "cams_dust_diff1": _f(cur_dust, "cams_dust_mean") - _f(prev_dust, "cams_dust_mean"),
        "cams_aod_diff1": _f(cur_dust, "cams_aod_mean") - _f(prev_dust, "cams_aod_mean"),
        "fire_cnt_150km": _f(firms, "fire_cnt_150km"), "fire_frp_150km": _f(firms, "fire_frp_150km"),
        "fire_cnt_350km": _f(firms, "fire_frp_350km"), "fire_frp_350km": _f(firms, "fire_frp_350km"),
        "fire_upwind_frp": fire_up, "fire_upwind_cnt": _f(firms, "fire_cnt_150km"),
        "fire_upwind_frp_roll3": _f(firms, "fire_upwind_frp_roll3"), "fire_log_upwind_frp": _f(firms, "fire_log_upwind_frp"),
        "elevation_m": float(bundle.get("elevations", {}).get(city, float("nan"))),
        "latitude": float(CITY_COORDS.get(city, {}).get("lat", float("nan"))),
        "longitude": float(CITY_COORDS.get(city, {}).get("lon", float("nan"))),
        "doy_sin": float(np.sin(2.0 * np.pi * doy / 365.25)), "doy_cos": float(np.cos(2.0 * np.pi * doy / 365.25)),
        "month_sin": float(np.sin(2.0 * np.pi * m_int / 12.0)), "month_cos": float(np.cos(2.0 * np.pi * m_int / 12.0)),
        "city_id": int(bundle.get("city_to_id", {}).get(city, 0)),
        "cm_ground_median": cm_g_med, "cm_ground_p75": cm_g_p75,
        "cm_cams_ratio": cm_ratio, "cm_cams_bias": cm_bias,
        "cams_calibrated_aqi": cams_cal, "cams_plus_bias_aqi": cams_pbias,
        "cams_stagnation_blh": (cams_cal / max(blh_eve, 50.0)) if np.isfinite(cams_cal) and np.isfinite(blh_eve) else float("nan"),
        "cams_fc_vent_proxy": (cams_cal / max(fc_ws_eff, 1.5)) if np.isfinite(cams_cal) and np.isfinite(fc_ws_eff) else float("nan"),
        "cams_fire_x_cal": (float(np.log1p(0.0 if not np.isfinite(fire_up) else fire_up)) * (cams_cal / 100.0)) if np.isfinite(cams_cal) else float("nan"),
    }
    feats = bundle["features"]
    return pd.DataFrame([{c: row.get(c, float("nan")) for c in feats}], columns=feats)


def predict_v33_cams_live(
    bundle: Dict[str, Any],
    live_bundle: Dict[str, Any],
    city: str,
    reference_date: str,
    use_sensitive: bool = False,
) -> Dict[str, Any]:
    X_cams = build_v33_cams_live_row(bundle, live_bundle, city, reference_date)
    w_h = float(bundle.get("reg_hgb_weight", 0.5))
    pred_aqi = float(np.clip(w_h * bundle["reg_hgb"].predict(X_cams)[0] + (1.0 - w_h) * bundle["reg_cb"].predict(X_cams)[0], 0.0, 500.0))
    p_base = 0.4 * bundle["cls_hgb"].predict_proba(X_cams)[0] + 0.6 * bundle["cls_cb"].predict_proba(X_cams)[0]
    probs = (0.5 * p_base + 0.5 * bundle["cls_cb_sens"].predict_proba(X_cams)[0]) if use_sensitive else p_base
    probs = np.clip(probs, 0.0, 1.0)
    probs /= max(float(probs.sum()), 1e-8)
    threshold = float(bundle.get("t_sensitive", 0.12) if use_sensitive else bundle.get("t_general", 0.35))
    risk_tier = 2 if float(probs[2]) >= threshold else int(np.argmax(probs[:2]))
    return {
        "X_cams": X_cams,
        "pred_aqi": pred_aqi,
        "probs": probs,
        "threshold": threshold,
        "risk_tier": risk_tier,
        "conformal_q80_width": float(bundle.get("conformal_q80_width", 35.0)),
    }


if __name__ == "__main__":
    build_and_evaluate_v33_cams_specialist()
