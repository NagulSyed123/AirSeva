"""
AirSeva V3.3 — Task 3 & Task 5 Execution Engine:
1. Strict Chronological Feature Ablation (`B0 V3.2 -> +BLH/ERA5 -> +NWP t+1 -> +CAMS Dust/AOD -> +NASA FIRMS`).
2. V3.3 `23:00 IST Next-Day` Full Ensemble Training & Validation-Frozen Thresholding (NO test tuning!).
3. Separate V3.3 `06:00 IST Same-Day Morning` Service (`airseva_v33_morning06_supervised.parquet`) with
   strict horizon separation and head-to-head comparison against `23:00 IST` on identical target dates.
4. Validation-calibrated Split-Conformal Intervals & PR-AUC / ROC-AUC reporting.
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
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, r2_score, roc_auc_score, root_mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_v3_classification_baseline import compute_detailed_metrics  # noqa: E402
from src.v3_cls_features import FEATURE_GROUPS, add_classification_features_df, fit_train_priors  # noqa: E402
from src.v3_train_pipeline import regression_metrics, select_v3_feature_columns  # noqa: E402
from src.v32_spatial_station_pipeline import AIR_BASIN_MAP  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "reports" / "v33_opt"


# Physical feature column definitions for strict V3.3 ablation
ERA5_BLH_V33_COLS = [
    "blh_mean", "blh_min", "blh_max", "blh_night_mean", "blh_day_mean",
    "blh_eve_20_23", "blh_hours_valid", "blh_diff_1d", "blh_eve_diff_1d",
    "ventilation_index", "ventilation_eve_v33", "blh_inversion_ratio",
    "blh_eve_drop", "pm25_x_inv_blh", "aqi_x_inv_vent_v33",
    "cloud_cover_mean",
]
NWP_FC_COLS = [
    "fc_t1_temp_mean", "fc_t1_rh_mean", "fc_t1_pressure_mean", "fc_t1_precip_sum",
    "fc_t1_wind_mean", "fc_t1_wind_dir", "fc_t1_cloud_mean",
    "fc_t1_wind_change", "fc_t1_temp_change", "fc_t1_press_change", "fc_t1_rh_change",
    "fc_t1_rain_flag", "fc_t1_stagnation_risk", "fc_t1_vent_proxy", "fc_t1_rain_washout",
    "fc_t1_wind_u", "fc_t1_wind_v", "cls_fc_wind_relief",
]
CAMS_DUST_COLS = [
    "cams_dust_mean", "cams_dust_max", "cams_dust_eve",
    "cams_aod_mean", "cams_aod_max", "cams_aod_eve",
    "cams_dust_diff1", "cams_aod_diff1", "cams_dust_pm10_ratio", "cams_aod_x_rh",
]
FIRMS_FIRE_COLS = [
    "fire_cnt_150km", "fire_frp_150km", "fire_cnt_350km", "fire_frp_350km", "fire_frp_600km",
    "fire_upwind_frp", "fire_upwind_cnt", "fire_upwind_frp_roll3", "fire_upwind_frp_roll7",
    "fire_frp_350km_roll3", "fire_frp_350km_roll7", "fire_log_upwind_frp", "fire_log_frp_350",
    "fire_upwind_diff1", "fire_smoke_trap_idx", "fire_advection_nwp",
]
MORN_06_COLS = [
    "morn_PM25_00_05", "morn_PM25_04_05", "morn_PM25_p90", "morn_PM25_p10", "morn_PM25_frac_gt120",
    "morn_PM10_00_05", "morn_PM10_04_05", "morn_NO2_00_05", "morn_CO_00_05", "morn_O3_00_05",
    "morn_WS_00_05", "morn_WS_04_05", "morn_RH_00_05", "morn_AT_00_05",
    "morn_AQI_00_05", "morn_AQI_04_05", "morn_blh_early_00_05",
    "morn_aqi_minus_prev_day", "morn_aqi_minus_prev_eve", "morn_pm25_trap", "morn_ws_drop_vs_prev",
]


def _fit_ablation_step(
    df_tr: pd.DataFrame,
    df_vo: pd.DataFrame,
    df_vc: pd.DataFrame,
    df_t25: pd.DataFrame,
    feats: List[str],
    name: str,
    y_tr_reg: np.ndarray,
    y_tr_cls: np.ndarray,
    w_rec: np.ndarray,
    w_bw: np.ndarray,
) -> Dict[str, Any]:
    y_tr_hr = (y_tr_cls == 2).astype(int)
    reg_m = HistGradientBoostingRegressor(max_iter=450, learning_rate=0.03, max_leaf_nodes=56, min_samples_leaf=35, l2_regularization=3.0, random_state=42).fit(df_tr[feats], y_tr_reg, sample_weight=w_rec)
    cls_m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.025, max_leaf_nodes=42, min_samples_leaf=50, l2_regularization=8.0, early_stopping=True, n_iter_no_change=25, random_state=42).fit(df_tr[feats], y_tr_hr, sample_weight=w_bw)
    mc_m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.025, max_leaf_nodes=42, min_samples_leaf=50, l2_regularization=8.0, early_stopping=True, n_iter_no_change=25, random_state=42).fit(df_tr[feats], y_tr_cls, sample_weight=w_rec)

    # Pick single HR threshold maximizing High-Risk F1 strictly on Val-Opt (2024 odd months)
    p_vo = cls_m.predict_proba(df_vo[feats])[:, 1]
    y_vo_hr = (df_vo["Tomorrow_Risk_Tier"].astype(int).to_numpy() == 2).astype(int)
    best_t, best_f1 = 0.50, -1.0
    for t in np.round(np.arange(0.15, 0.75, 0.02), 2):
        f1v = float(f1_score(y_vo_hr, (p_vo >= t).astype(int), zero_division=0))
        if f1v > best_f1:
            best_f1, best_t = f1v, float(t)

    def _eval(sub: pd.DataFrame) -> Dict[str, Any]:
        yt = sub["Tomorrow_AQI"].to_numpy(dtype=float)
        yp = sub["AQI"].to_numpy(dtype=float)
        yc = sub["Tomorrow_Risk_Tier"].astype(int).to_numpy()
        pr_reg = np.clip(reg_m.predict(sub[feats]), 0.0, 500.0)
        p_hr = cls_m.predict_proba(sub[feats])[:, 1]
        p_mc = mc_m.predict_proba(sub[feats])
        p01 = np.maximum(p_mc[:, :2], 1e-6)
        p01 /= p01.sum(axis=1, keepdims=True)
        probs3 = np.column_stack([p01[:, 0] * (1.0 - p_hr), p01[:, 1] * (1.0 - p_hr), p_hr])
        rm = regression_metrics(yt, pr_reg, yp)
        cm = compute_detailed_metrics(yc, probs3, threshold=best_t)
        return {
            "N": int(len(sub)),
            "HR_Pos": int((yc == 2).sum()),
            "val_frozen_t": best_t,
            "reg_r2": rm["r2"],
            "reg_rmse": rm["rmse"],
            "reg_mae": rm["mae"],
            "reg_skill_pct": rm["skill_vs_persistence_pct"],
            "pr_auc": cm["pr_auc_high_risk"],
            "roc_auc": cm["roc_auc_binary_high_risk"],
            "accuracy": cm["accuracy"],
            "macro_f1": cm["macro_f1"],
            "hr_precision": cm["high_risk_precision"],
            "hr_recall": cm["high_risk_recall"],
            "hr_f1": cm["high_risk_f1"],
        }

    return {
        "ablation": name,
        "n_feats": len(feats),
        "val_cal_ext_2024": _eval(df_vc),
        "test_2025_complete": _eval(df_t25),
    }


def _train_v33_service_bundle(
    df_fe: pd.DataFrame,
    feats: List[str],
    m_tr: np.ndarray,
    m_tr_fit: np.ndarray,
    m_tr_es: np.ndarray,
    m_vo: np.ndarray,
    m_vc: np.ndarray,
    service_tag: str,
    priors: Dict[str, Any],
) -> Dict[str, Any]:
    df_tr = df_fe[m_tr].reset_index(drop=True)
    df_fit_sub = df_fe[m_tr_fit].reset_index(drop=True)
    df_es_sub = df_fe[m_tr_es].reset_index(drop=True)
    df_vo = df_fe[m_vo].reset_index(drop=True)
    df_vc = df_fe[m_vc].reset_index(drop=True)

    y_tr_reg = df_tr["Tomorrow_AQI"].to_numpy(dtype=float)
    y_vo_reg = df_vo["Tomorrow_AQI"].to_numpy(dtype=float)
    y_vc_reg = df_vc["Tomorrow_AQI"].to_numpy(dtype=float)
    y_tr_cls = df_tr["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_vo_cls = df_vo["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_vc_cls = df_vc["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_tr_hr = (y_tr_cls == 2).astype(int)
    y_vo_hr = (y_vo_cls == 2).astype(int)
    y_vc_hr = (y_vc_cls == 2).astype(int)

    tr_yr = pd.to_datetime(df_tr["Date"]).dt.year.to_numpy()
    w_rec = np.where(tr_yr >= 2022, 1.45, np.where(tr_yr >= 2019, 1.0, 0.50))
    tr_aqi = pd.to_numeric(df_tr["AQI"], errors="coerce").fillna(100.0).to_numpy()
    w_bw = w_rec * np.where((tr_aqi >= 180.0) & (tr_aqi <= 420.0), 1.6, 1.0)

    print(f"[{service_tag}] Training V3.3 Ensemble (Train={len(df_tr):,}, Feats={len(feats)})...", flush=True)
    reg_hgb = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.028, max_leaf_nodes=60, min_samples_leaf=35, l2_regularization=2.5, random_state=42).fit(df_tr[feats], y_tr_reg, sample_weight=w_rec)
    reg_cb = CatBoostRegressor(iterations=850, depth=7, learning_rate=0.042, l2_leaf_reg=5.5, random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats], y_tr_reg, sample_weight=w_rec)
    reg_q15 = HistGradientBoostingRegressor(loss="quantile", quantile=0.15, max_iter=350, learning_rate=0.035, max_leaf_nodes=48, min_samples_leaf=45, random_state=42).fit(df_tr[feats], y_tr_reg, sample_weight=w_rec)
    reg_q50 = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, max_iter=350, learning_rate=0.035, max_leaf_nodes=48, min_samples_leaf=45, random_state=42).fit(df_tr[feats], y_tr_reg, sample_weight=w_rec)
    reg_q85 = HistGradientBoostingRegressor(loss="quantile", quantile=0.85, max_iter=350, learning_rate=0.035, max_leaf_nodes=48, min_samples_leaf=45, random_state=42).fit(df_tr[feats], y_tr_reg, sample_weight=w_rec)

    tr_basin = df_tr["City"].map(lambda c: AIR_BASIN_MAP.get(c, 4)).to_numpy()
    basin_reg_models: Dict[int, Any] = {}
    basin_cls_models: Dict[int, Any] = {}
    for b_id in sorted(np.unique(tr_basin)):
        mb = tr_basin == b_id
        if mb.sum() >= 1000 and y_tr_hr[mb].sum() >= 25:
            basin_reg_models[int(b_id)] = HistGradientBoostingRegressor(max_iter=350, learning_rate=0.035, max_leaf_nodes=35, min_samples_leaf=30, l2_regularization=3.0, random_state=42 + b_id).fit(df_tr.loc[mb, feats], y_tr_reg[mb], sample_weight=w_rec[mb])
            basin_cls_models[int(b_id)] = CatBoostClassifier(iterations=450, depth=5, learning_rate=0.03, l2_leaf_reg=8.0, random_seed=42 + b_id, verbose=0, thread_count=4).fit(df_tr.loc[mb, feats], y_tr_hr[mb], sample_weight=w_rec[mb])

    cb_es = CatBoostClassifier(iterations=850, depth=5, learning_rate=0.03, l2_leaf_reg=7.0, random_seed=42, verbose=0, thread_count=4).fit(
        df_fit_sub[feats], (df_fit_sub["Tomorrow_Risk_Tier"].astype(int) == 2).astype(int),
        eval_set=(df_es_sub[feats], (df_es_sub["Tomorrow_Risk_Tier"].astype(int) == 2).astype(int)),
        early_stopping_rounds=50,
    )
    cb_iters = max(250, int((cb_es.get_best_iteration() or 400) * 1.15))

    hgb_params = {"learning_rate": 0.018, "max_leaf_nodes": 45, "min_samples_leaf": 60, "l2_regularization": 10.0, "max_iter": 380, "early_stopping": True, "n_iter_no_change": 25, "random_state": 42}
    m_hgb_bw = HistGradientBoostingClassifier(**hgb_params).fit(df_tr[feats], y_tr_hr, sample_weight=w_bw)
    m_cb_hr = CatBoostClassifier(iterations=cb_iters, depth=5, learning_rate=0.03, l2_leaf_reg=7.0, random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats], y_tr_hr, sample_weight=w_rec)
    m_hgb_mc = HistGradientBoostingClassifier(**hgb_params).fit(df_tr[feats], y_tr_cls, sample_weight=w_rec)
    m_cb_mc = CatBoostClassifier(iterations=cb_iters, depth=5, learning_rate=0.03, l2_leaf_reg=6.5, random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats], y_tr_cls, sample_weight=w_rec)
    m_cb_sens = CatBoostClassifier(iterations=cb_iters, depth=5, learning_rate=0.035, l2_leaf_reg=6.0, class_weights=[1.0, 1.3, 5.5], random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats], y_tr_cls, sample_weight=w_rec)

    tr_r7m = pd.to_numeric(df_tr["AQI_roll_max_7d"], errors="coerce").fillna(100.0).to_numpy()
    m_bnd_mask = (tr_aqi >= 140.0) | (tr_r7m >= 180.0)
    w_bnd = w_rec[m_bnd_mask] * np.where((tr_aqi[m_bnd_mask] >= 230.0) & (y_tr_reg[m_bnd_mask] <= 265.0), 1.6, 1.0)
    m_boundary_hgb = HistGradientBoostingClassifier(learning_rate=0.02, max_leaf_nodes=35, min_samples_leaf=50, l2_regularization=12.0, max_iter=350, early_stopping=True, n_iter_no_change=25, random_state=101).fit(df_tr.loc[m_bnd_mask, feats], y_tr_hr[m_bnd_mask], sample_weight=w_bnd)
    m_boundary_cb = CatBoostClassifier(iterations=cb_iters, depth=5, learning_rate=0.028, l2_leaf_reg=10.0, random_seed=101, verbose=0, thread_count=4).fit(df_tr.loc[m_bnd_mask, feats], y_tr_hr[m_bnd_mask], sample_weight=w_bnd)

    bundle: Dict[str, Any] = {
        "version": "v3.3",
        "service_tag": service_tag,
        "feats": feats,
        "priors": priors,
        "reg_hgb": reg_hgb,
        "reg_cb": reg_cb,
        "reg_q15": reg_q15,
        "reg_q50": reg_q50,
        "reg_q85": reg_q85,
        "basin_reg_models": basin_reg_models,
        "basin_cls_models": basin_cls_models,
        "m_hgb_bw": m_hgb_bw,
        "m_cb_hr": m_cb_hr,
        "m_hgb_mc": m_hgb_mc,
        "m_cb_mc": m_cb_mc,
        "m_cb_sens": m_cb_sens,
        "m_boundary_hgb": m_boundary_hgb,
        "m_boundary_cb": m_boundary_cb,
    }

    # Optimize regression basin weight + stack weights & conformal q90 strictly on Val-Opt & Val-Cal-Ext!
    vo_out = predict_v33_bundle(bundle, df_vo)
    vc_out = predict_v33_bundle(bundle, df_vc)

    # Search regression blend weights (w_hgb, w_cb, w_bas) on Val-Opt
    best_r_rmse, best_rw = 999.0, (0.45, 0.35, 0.20)
    for wh in [0.35, 0.45, 0.55]:
        for wb in [0.15, 0.25, 0.35]:
            wc = round(1.0 - wh - wb, 2)
            if wc < 0:
                continue
            pr = np.clip(wh * vo_out["r_hgb"] + wc * vo_out["r_cb"] + wb * vo_out["r_bas"], 0.0, 500.0)
            rm = float(np.sqrt(np.mean((pr - y_vo_reg) ** 2)))
            if rm < best_r_rmse:
                best_r_rmse, best_rw = rm, (wh, wc, wb)
    bundle["reg_weights"] = {"w_hgb": best_rw[0], "w_cb": best_rw[1], "w_bas": best_rw[2]}

    # Fit conformal 90% & 80% half-widths strictly on Val-Cal-Ext residuals!
    p_vc_reg = np.clip(
        best_rw[0] * vc_out["r_hgb"] + best_rw[1] * vc_out["r_cb"] + best_rw[2] * vc_out["r_bas"],
        0.0, 500.0,
    )
    abs_res_vc = np.abs(y_vc_reg - p_vc_reg)
    n_vc = len(abs_res_vc)
    q90 = float(np.quantile(abs_res_vc, min(1.0, 0.90 * (n_vc + 1.0) / n_vc)))
    q80 = float(np.quantile(abs_res_vc, min(1.0, 0.80 * (n_vc + 1.0) / n_vc)))
    bundle["conformal_q90_width"] = round(q90, 2)
    bundle["conformal_q80_width"] = round(q80, 2)

    # Optimize General and Sensitive thresholds strictly on Val-Cal-Ext (NO Test contact!)
    p_vc_gen = vc_out["p_gen"]
    p_vc_sen = 0.55 * vc_out["p_cb_sens"] + 0.45 * vc_out["p_q85_exceed"]
    best_t_gen, best_f1_gen = 0.35, -1.0
    for t in np.round(np.arange(0.16, 0.70, 0.01), 2):
        f1v = float(f1_score(y_vc_hr, (p_vc_gen >= t).astype(int), zero_division=0))
        if f1v > best_f1_gen:
            best_f1_gen, best_t_gen = f1v, float(t)

    # Sensitive mode threshold targeting >=95% Val-Cal-Ext recall with highest precision
    best_t_sen, best_p_sen = 0.10, -1.0
    for t in np.round(np.arange(0.03, 0.45, 0.01), 2):
        pred_s = (p_vc_sen >= t).astype(int)
        rec = float(np.sum((pred_s == 1) & (y_vc_hr == 1)) / max(1, np.sum(y_vc_hr == 1)))
        prec = float(np.sum((pred_s == 1) & (y_vc_hr == 1)) / max(1, np.sum(pred_s == 1)))
        if rec >= 0.95 and prec > best_p_sen:
            best_p_sen, best_t_sen = prec, float(t)
    if best_p_sen < 0:
        best_t_sen = 0.06

    bundle["t_general"] = best_t_gen
    bundle["t_sensitive"] = best_t_sen
    bundle["conformal_val_coverage_90"] = round(float(np.mean(abs_res_vc <= q90) * 100.0), 2)
    return bundle


def predict_v33_bundle(bundle: Dict[str, Any], sub_df: pd.DataFrame) -> Dict[str, Any]:
    feats = bundle["feats"]
    X = sub_df[feats]
    r_hgb = np.clip(bundle["reg_hgb"].predict(X), 0.0, 500.0)
    r_cb = np.clip(bundle["reg_cb"].predict(X), 0.0, 500.0)
    r_glob = 0.5 * r_hgb + 0.5 * r_cb
    q15 = np.clip(bundle["reg_q15"].predict(X), 0.0, 500.0)
    q50 = np.clip(bundle["reg_q50"].predict(X), 0.0, 500.0)
    q85 = np.clip(bundle["reg_q85"].predict(X), 0.0, 500.0)

    q_scale = np.where(q50 >= 300.0, np.maximum(q50 - q15, 10.0), np.maximum(q85 - q50, 10.0)) / 1.036
    p_q_exceed = np.clip(norm.cdf((0.5 * r_glob + 0.5 * q50 - 300.0) / np.clip(q_scale, 10.0, 70.0)), 0.0, 1.0)
    p_q85_exceed = np.clip(norm.cdf((0.5 * r_glob + 0.5 * q85 - 300.0) / np.clip(q_scale, 12.0, 75.0)), 0.0, 1.0)

    basins = sub_df["City"].map(lambda c: AIR_BASIN_MAP.get(c, 4)).to_numpy()
    p_hr_base = 0.5 * bundle["m_hgb_bw"].predict_proba(X)[:, 1] + 0.5 * bundle["m_cb_hr"].predict_proba(X)[:, 1]
    r_bas = r_glob.copy()
    p_c_bas = p_hr_base.copy()
    for b_id, bmod_r in bundle["basin_reg_models"].items():
        mb = basins == b_id
        if mb.any():
            r_bas[mb] = np.clip(bmod_r.predict(X.loc[mb]), 0.0, 500.0)
            p_c_bas[mb] = bundle["basin_cls_models"][b_id].predict_proba(X.loc[mb])[:, 1]

    rw = bundle.get("reg_weights", {"w_hgb": 0.45, "w_cb": 0.35, "w_bas": 0.20})
    r_pred = np.clip(rw["w_hgb"] * r_hgb + rw["w_cb"] * r_cb + rw["w_bas"] * r_bas, 0.0, 500.0)

    p_mc = 0.5 * bundle["m_hgb_mc"].predict_proba(X) + 0.5 * bundle["m_cb_mc"].predict_proba(X)
    p_cb_sens = bundle["m_cb_sens"].predict_proba(X)[:, 2]
    p_bnd = 0.5 * bundle["m_boundary_hgb"].predict_proba(X)[:, 1] + 0.5 * bundle["m_boundary_cb"].predict_proba(X)[:, 1]
    aqi_now = pd.to_numeric(sub_df["AQI"], errors="coerce").fillna(100.0).to_numpy()
    r7m = pd.to_numeric(sub_df["AQI_roll_max_7d"], errors="coerce").fillna(100.0).to_numpy()
    in_corr = (aqi_now >= 140.0) | (r7m >= 180.0)
    p_bnd_eff = np.where(in_corr, p_bnd, p_hr_base)

    p_gen = 0.30 * p_hr_base + 0.20 * p_bnd_eff + 0.15 * p_c_bas + 0.15 * p_mc[:, 2] + 0.20 * p_q_exceed
    p_sen = 0.55 * p_cb_sens + 0.45 * p_q85_exceed

    p01 = np.maximum(p_mc[:, :2], 1e-6)
    p01 /= p01.sum(axis=1, keepdims=True)
    probs_gen = np.column_stack([p01[:, 0] * (1.0 - p_gen), p01[:, 1] * (1.0 - p_gen), p_gen])
    probs_sen = np.column_stack([p01[:, 0] * (1.0 - p_sen), p01[:, 1] * (1.0 - p_sen), p_sen])

    return {
        "r_pred": r_pred,
        "r_hgb": r_hgb,
        "r_cb": r_cb,
        "r_bas": r_bas,
        "p_mc": p_mc,
        "p_hr_base": p_hr_base,
        "p_c_bas": p_c_bas,
        "p_q_exceed": p_q_exceed,
        "p_q85_exceed": p_q85_exceed,
        "p_cb_sens": p_cb_sens,
        "p_gen": p_gen,
        "p_sen": p_sen,
        "probs_gen": probs_gen,
        "probs_sen": probs_sen,
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df23_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v33_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)
    df06_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v33_morning06_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)
    assert not any(c.startswith("morn_") for c in df23_raw.columns), "Leakage guard: morn_* must NOT exist in 23:00 IST matrix!"

    dt = pd.to_datetime(df23_raw["Date"])
    in_24 = dt.dt.year == 2024
    m_tr = df23_raw["Date"] <= "2023-12-23"
    m_tr_fit = df23_raw["Date"] <= "2022-12-23"
    m_tr_es = (df23_raw["Date"] >= "2023-01-01") & (df23_raw["Date"] <= "2023-12-23")
    m_vo = in_24 & dt.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt.dt.day <= 23)
    m_vc = in_24 & (~m_vo) & (df23_raw["Date"] <= "2024-12-30")
    m_t25 = (df23_raw["Date"] >= "2025-01-01") & (df23_raw["Date"] <= "2025-12-31")

    priors = fit_train_priors(df23_raw[m_tr])
    df23_fe = add_classification_features_df(df23_raw, priors)
    df06_fe = add_classification_features_df(df06_raw, priors)

    # Feature sets matching exact ablation steps
    v30_sup_cols = set(pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v3_supervised.parquet").columns)
    v32_sup_cols = set(pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v32_supervised.parquet").columns)
    base_225 = [c for c in select_v3_feature_columns(df23_raw) if c in v30_sup_cols]
    cls_250_extras = FEATURE_GROUPS["wx_seasons"] + FEATURE_GROUPS["pm_trends"] + FEATURE_GROUPS["eve_kinetics"]
    stn_quant_cols = [c for c in df23_raw.columns if c in v32_sup_cols and ("_stn_" in c or c.startswith("gmet_bp") or c.startswith("gmet_rf") or c.startswith("gmet_wd")) and pd.api.types.is_numeric_dtype(df23_raw[c])]
    spatial_cols = [c for c in df23_raw.columns if c in v32_sup_cols and c.startswith("sp_") and pd.api.types.is_numeric_dtype(df23_raw[c])]
    feats_v32_equiv = list(dict.fromkeys(base_225 + cls_250_extras + stn_quant_cols + spatial_cols))

    blh_avail = [c for c in ERA5_BLH_V33_COLS if c in df23_fe.columns and c not in feats_v32_equiv]
    nwp_avail = [c for c in NWP_FC_COLS if c in df23_fe.columns and c not in feats_v32_equiv]
    dust_avail = [c for c in CAMS_DUST_COLS if c in df23_fe.columns]
    firms_avail = [c for c in FIRMS_FIRE_COLS if c in df23_fe.columns]
    morn_avail = [c for c in MORN_06_COLS if c in df06_fe.columns]

    feats_b1 = list(dict.fromkeys(feats_v32_equiv + blh_avail))
    feats_b2 = list(dict.fromkeys(feats_b1 + nwp_avail))
    feats_b3 = list(dict.fromkeys(feats_b2 + dust_avail))
    feats_b4_v33 = list(dict.fromkeys(feats_b3 + firms_avail))
    feats_b5_06 = list(dict.fromkeys(feats_b4_v33 + morn_avail))

    # For baseline B0 ablation fair comparison, use original V3.2 parquet values on same dates!
    df_v32_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v32_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)
    assert (df_v32_raw["Date"] == df23_raw["Date"]).all() and (df_v32_raw["City"] == df23_raw["City"]).all()
    assert (df06_raw["Date"] == df23_raw["Date"]).all() and (df06_raw["City"] == df23_raw["City"]).all()
    df_v32_fe = add_classification_features_df(df_v32_raw, fit_train_priors(df_v32_raw[df_v32_raw["Date"] <= "2023-12-23"]))

    df_tr_v32 = df_v32_fe[df_v32_fe["Date"] <= "2023-12-23"].reset_index(drop=True)
    tr_yr = pd.to_datetime(df_tr_v32["Date"]).dt.year.to_numpy()
    w_rec = np.where(tr_yr >= 2022, 1.45, np.where(tr_yr >= 2019, 1.0, 0.50))
    tr_aqi = pd.to_numeric(df_tr_v32["AQI"], errors="coerce").fillna(100.0).to_numpy()
    w_bw = w_rec * np.where((tr_aqi >= 180.0) & (tr_aqi <= 420.0), 1.6, 1.0)

    print("Running strict V3.3 Chronological Feature Ablations...", flush=True)
    ablation_results = [
        _fit_ablation_step(
            df_v32_fe[m_tr], df_v32_fe[m_vo], df_v32_fe[m_vc], df_v32_fe[m_t25],
            feats_v32_equiv, "B0_V3.2_Baseline_SparseBLH",
            df_tr_v32["Tomorrow_AQI"].to_numpy(dtype=float),
            df_tr_v32["Tomorrow_Risk_Tier"].astype(int).to_numpy(),
            w_rec, w_bw,
        ),
        _fit_ablation_step(
            df23_fe[m_tr], df23_fe[m_vo], df23_fe[m_vc], df23_fe[m_t25],
            feats_b1, "B1_+Complete_ERA5_&_BLH",
            df23_fe.loc[m_tr, "Tomorrow_AQI"].to_numpy(dtype=float),
            df23_fe.loc[m_tr, "Tomorrow_Risk_Tier"].astype(int).to_numpy(),
            w_rec, w_bw,
        ),
        _fit_ablation_step(
            df23_fe[m_tr], df23_fe[m_vo], df23_fe[m_vc], df23_fe[m_t25],
            feats_b2, "B2_+Archived_NWP_t1_Forecasts",
            df23_fe.loc[m_tr, "Tomorrow_AQI"].to_numpy(dtype=float),
            df23_fe.loc[m_tr, "Tomorrow_Risk_Tier"].astype(int).to_numpy(),
            w_rec, w_bw,
        ),
        _fit_ablation_step(
            df23_fe[m_tr], df23_fe[m_vo], df23_fe[m_vc], df23_fe[m_t25],
            feats_b3, "B3_+CAMS_Dust_&_AOD",
            df23_fe.loc[m_tr, "Tomorrow_AQI"].to_numpy(dtype=float),
            df23_fe.loc[m_tr, "Tomorrow_Risk_Tier"].astype(int).to_numpy(),
            w_rec, w_bw,
        ),
        _fit_ablation_step(
            df23_fe[m_tr], df23_fe[m_vo], df23_fe[m_vc], df23_fe[m_t25],
            feats_b4_v33, "B4_Full_V3.3_+NASA_FIRMS_Fires_(23:00_IST)",
            df23_fe.loc[m_tr, "Tomorrow_AQI"].to_numpy(dtype=float),
            df23_fe.loc[m_tr, "Tomorrow_Risk_Tier"].astype(int).to_numpy(),
            w_rec, w_bw,
        ),
        _fit_ablation_step(
            df06_fe[m_tr], df06_fe[m_vo], df06_fe[m_vc], df06_fe[m_t25],
            feats_b5_06, "B5_06:00_IST_SameDay_Morning_(Short_Horizon)",
            df06_fe.loc[m_tr, "Tomorrow_AQI"].to_numpy(dtype=float),
            df06_fe.loc[m_tr, "Tomorrow_Risk_Tier"].astype(int).to_numpy(),
            w_rec, w_bw,
        ),
    ]

    # Train Full V3.3 Ensembles for BOTH explicitly separated issuance services
    bundle_2300 = _train_v33_service_bundle(df23_fe, feats_b4_v33, m_tr, m_tr_fit, m_tr_es, m_vo, m_vc, "23:00_IST_next_day", priors)
    bundle_0600 = _train_v33_service_bundle(df06_fe, feats_b5_06, m_tr, m_tr_fit, m_tr_es, m_vo, m_vc, "06:00_IST_same_day", priors)

    joblib.dump(bundle_2300, OUT_DIR / "v33_2300_bundle.joblib")
    joblib.dump(bundle_0600, OUT_DIR / "v33_0600_bundle.joblib")

    # Save flat ablation CSV
    flat_rows = []
    for r in ablation_results:
        for split_k in ("val_cal_ext_2024", "test_2025_complete"):
            flat_rows.append({"ablation": r["ablation"], "n_feats": r["n_feats"], "split": split_k, **r[split_k]})
    pd.DataFrame(flat_rows).to_csv(OUT_DIR / "v33_feature_ablation.csv", index=False)

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "n_feats_v32": len(feats_v32_equiv),
        "n_feats_v33_2300": len(feats_b4_v33),
        "n_feats_v33_0600": len(feats_b5_06),
        "bundle_2300_params": {
            "reg_weights": bundle_2300["reg_weights"],
            "t_general": bundle_2300["t_general"],
            "t_sensitive": bundle_2300["t_sensitive"],
            "conformal_q90_width": bundle_2300["conformal_q90_width"],
            "conformal_val_cov90": bundle_2300["conformal_val_coverage_90"],
        },
        "bundle_0600_params": {
            "reg_weights": bundle_0600["reg_weights"],
            "t_general": bundle_0600["t_general"],
            "t_sensitive": bundle_0600["t_sensitive"],
            "conformal_q90_width": bundle_0600["conformal_q90_width"],
            "conformal_val_cov90": bundle_0600["conformal_val_coverage_90"],
        },
        "ablations": ablation_results,
    }
    (OUT_DIR / "v33_ablation_and_training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
