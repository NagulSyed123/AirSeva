"""
AirSeva V3.7 — Next-Day (23:00 IST) High-Risk Recall, Spike & Regression Optimization Engine.

Strictly preserves V3.3 (fallback), V3.4 (06:00 IST Morning), V3.5/V3.6 (12:00 IST Intraday), and UI.
Enforces absolute zero-leakage chronological evaluation:
  - Train <= 2023-12-23 (expanding Walk-Forward CV: 2021, 2022, 2023 inside Train only)
  - Val-Opt (2024 odd months <= 23rd, N=3,149): ablation, Ridge stack weights, regional vs global gate,
    and Dirichlet-averaged convex probability hybrid (no overfit meta-learner!)
  - Val-Cal-Ext (disjoint 2024, N=5,194): 80%/90% Split-Conformal intervals & constrained threshold
    optimization (maximize General Recall s.t. Precision >= 85.5%; plus P90 & Sensitive >=96.5% Recall)
  - Frozen Evaluation ONLY ONCE on: Test 2025, Test All 2025-2026, Sep-Nov 2026, & Brand-New Unseen-12B!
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
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, HistGradientBoostingRegressor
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
from scripts.run_v33_ablations_and_models import predict_v33_bundle  # noqa: E402
from scripts.run_v33_final_verification import block_bootstrap_paired  # noqa: E402
from src.preprocessing import calc_cpcb_sub_index  # noqa: E402
from src.uncertainty import SplitConformalIntervalCalibrator  # noqa: E402
from src.v32_spatial_station_pipeline import AIR_BASIN_MAP  # noqa: E402
from src.v3_cls_features import add_classification_features_df, season_from_month  # noqa: E402
from src.v3_train_pipeline import regression_metrics  # noqa: E402
from src.v37_nextday_features import add_v37_festival_features  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "reports" / "v37_opt"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"

# Ordered V3.7 feature groups for strict Task-2 ablation cleanly without leakage
V37_CPCB_23H_COLS: List[str] = [
    "v37_pm25_mean_24h", "v37_pm25_p90_24h", "v37_pm25_max_24h",
    "v37_pm25_frac_gt120_24h", "v37_pm25_frac_gt250_24h",
    "v37_pm25_18_20", "v37_pm25_21_23", "v37_pm25_22h", "v37_pm25_23h", "v37_pm25_frac_gt120_18_23",
    "v37_pm10_mean_24h", "v37_pm10_p90_24h", "v37_pm10_frac_gt250_24h", "v37_pm10_frac_gt350_24h",
    "v37_pm10_18_20", "v37_pm10_21_23", "v37_pm10_23h",
    "v37_no2_21_23", "v37_co_21_23", "v37_o3_12_17", "v37_so2_18_23",
    "v37_gmet_ws_21_23", "v37_gmet_ws_23h", "v37_gmet_rh_21_23", "v37_gmet_at_21_23",
    "v37_aqi_21_23_exact",
    "v37_pm25_21_23_delta24", "v37_pm25_l2h_delta24", "v37_pm25_23h_delta24",
    "v37_pm10_21_23_delta24", "v37_aqi_eve_delta24", "v37_aqi_21_23_delta24",
    "v37_pm25_21_23_roll3", "v37_pm25_21_23_roll7",
    "v37_pm25_eve_ramp_2123_vs_1820", "v37_pm25_23h_vs_1820", "v37_pm25_23h_vs_day",
    "v37_pm25_23h_vs_1216", "v37_pm10_eve_ramp_2123_vs_1820",
    "v37_pm25_diurnal_proj", "v37_pm10_diurnal_proj", "v37_aqi_diurnal_proj", "v37_aqi_late_overshoot",
    "v37_gmet_ws_drop_2123_vs_aft", "v37_gmet_temp_drop_2123_vs_aft", "v37_gmet_pm25_eve_trap",
    "v37_pm25_last2h_minus_120", "v37_pm25_2123_minus_120", "v37_pm25_23h_minus_120",
    "v37_aqi_2123_minus_300", "v37_aqi_diurnal_proj_minus_300", "v37_pm25_diurnal_proj_minus_120",
]

V37_NWP_SUBDAY_COLS: List[str] = [
    "fc_t1_ws_12_17", "fc_t1_temp_12_17", "fc_t1_rh_12_17",
    "fc_t1_ws_18_23", "fc_t1_temp_18_23", "fc_t1_rh_18_23",
    "v37_fc_ws_eve_collapse", "v37_fc_temp_eve_drop", "v37_fc_rh_eve_rise",
    "v37_fc_ws_t1_eve_vs_t0", "v37_fc_vent_eve_proxy", "v37_fc_stagnation_eve",
    "v37_fc_aqi_eve_trap", "v37_fc_pm10_dust_adv",
]

V37_CAMS_FEST_SPATIAL_COLS: List[str] = [
    "v37_cams_aqi_t0", "v37_cams_pm25_t0", "v37_cams_pm10_t0", "v37_cams_pm25_eve_t0",
    "v37_cpcb_minus_cams_aqi", "v37_cpcb_minus_cams_pm25_eve", "v37_cpcb_over_cams_ratio",
    "v37_is_diwali_day", "v37_is_diwali_post1", "v37_is_diwali_eve", "v37_is_diwali_window",
    "v37_sp_upwind_pm25_21_23", "v37_sp_near_pm25_21_23",
    "v37_sp_upwind_eve_delta24", "v37_sp_max300_aqi_eve",
]

V37_ALL_NEW_COLS: List[str] = V37_CPCB_23H_COLS + V37_NWP_SUBDAY_COLS + V37_CAMS_FEST_SPATIAL_COLS

ALL_BASIN_V37: Dict[str, int] = {
    **AIR_BASIN_MAP,
    "Bhiwadi": 0, "Muzaffarnagar": 0,
    "Varanasi": 1, "Prayagraj": 1, "Gaya": 1, "Bhagalpur": 1, "Durgapur": 1, "Gwalior": 1,
    "Jodhpur": 3, "Kota": 3, "Indore": 3, "Navi Mumbai": 3,
}


def _vec_sub_index(pollutant: str, vals: np.ndarray) -> np.ndarray:
    out = np.full(len(vals), np.nan, dtype=float)
    for i, v in enumerate(vals):
        if np.isfinite(v):
            s = calc_cpcb_sub_index(pollutant, max(0.0, float(v)))
            out[i] = 500.0 if s is None else min(500.0, float(s))
    return out


def _prepare_frame(df_in: pd.DataFrame, priors: Dict[str, Any], b33_feats: List[str], full_feats: List[str]) -> pd.DataFrame:
    df = df_in.copy()
    if "cls_dist_to_300" not in df.columns:
        df = add_classification_features_df(df, priors)
    if "v37_is_diwali_window" not in df.columns:
        df = add_v37_festival_features(df)
    df["v37_basin_id"] = df["City"].map(lambda c: float(ALL_BASIN_V37.get(c, 4)))
    for col in set(b33_feats) | set(full_feats):
        if col not in df.columns:
            df[col] = np.nan
    assert not any(c.startswith("morn_") or c.startswith("mid_") for c in df.columns), "Strict 23:00 causality assertion failed!"
    return df


def _score_prob(
    y_hr: np.ndarray,
    y_cls: np.ndarray,
    prob_hr: np.ndarray,
    p01_raw: np.ndarray,
    min_prec: float = 0.855,
    beta_rec: float = 1.0,
) -> Dict[str, Any]:
    pr_auc = float(average_precision_score(y_hr, prob_hr))
    p01 = np.maximum(p01_raw, 1e-6)
    cls01 = np.argmax(p01, axis=1)
    best: Dict[str, Any] = {"rec": -1.0, "prec": 0.0, "f1": 0.0, "t": 0.50, "bal_acc": 0.0, "macro_f1": 0.0, "acc": 0.0}
    for t in np.round(np.arange(0.08, 0.90, 0.005), 3):
        b = (prob_hr >= t).astype(int)
        pr = float(precision_score(y_hr, b, zero_division=0))
        rc = float(recall_score(y_hr, b, zero_division=0))
        if pr >= min_prec:
            f1v = float(f1_score(y_hr, b, zero_division=0))
            if (rc > best["rec"]) or (rc == best["rec"] and pr > best["prec"]):
                p3 = np.where(b == 1, 2, cls01)
                best = {
                    "t": float(t),
                    "prec": round(pr * 100.0, 2),
                    "rec": round(rc * 100.0, 2),
                    "f1": round(f1v * 100.0, 2),
                    "bal_acc": round(float(balanced_accuracy_score(y_cls, p3) * 100.0), 2),
                    "macro_f1": round(float(f1_score(y_cls, p3, average="macro") * 100.0), 2),
                    "acc": round(float(np.mean(p3 == y_cls) * 100.0), 2),
                }
    if best["rec"] < 0:
        # Clean best-F1 fallback when no threshold clears min_prec
        for t in np.round(np.arange(0.15, 0.85, 0.01), 2):
            b = (prob_hr >= t).astype(int)
            f1v = float(f1_score(y_hr, b, zero_division=0))
            if f1v > best["f1"] / 100.0:
                pr = float(precision_score(y_hr, b, zero_division=0))
                rc = float(recall_score(y_hr, b, zero_division=0))
                p3 = np.where(b == 1, 2, cls01)
                best = {
                    "t": float(t), "prec": round(pr * 100, 2), "rec": round(rc * 100, 2),
                    "f1": round(f1v * 100, 2), "bal_acc": round(balanced_accuracy_score(y_cls, p3) * 100, 2),
                    "macro_f1": round(f1_score(y_cls, p3, average="macro") * 100, 2), "acc": round(float(np.mean(p3 == y_cls) * 100), 2),
                }
    return {"pr_auc": round(pr_auc, 4), **best}


def _extract_signals_v37(bundle: Dict[str, Any], df: pd.DataFrame) -> Dict[str, Any]:
    feats = bundle["feats"]
    X = df[feats]
    X_imp = X.fillna(pd.Series(bundle["train_medians"]))
    aqi_t = pd.to_numeric(df["AQI"], errors="coerce").fillna(100.0).to_numpy()
    pm25_t = pd.to_numeric(df["PM2.5"], errors="coerce").fillna(40.0).to_numpy()
    pm10_t = pd.to_numeric(df["PM10"], errors="coerce").fillna(80.0).to_numpy()

    b33_out = predict_v33_bundle(bundle["v33_bundle"], df) if bundle.get("v33_bundle") is not None else None

    # Dual-Domain Numerical AQI Regressors (+ Spike-Focused Residual + Regional Correction)
    r_hgb = np.clip(bundle["reg_hgb"].predict(X), 0.0, 500.0)
    r_cb = np.clip(bundle["reg_cb"].predict(X), 0.0, 500.0)
    r_res_h = np.clip(aqi_t + bundle["res_aqi_hgb"].predict(X), 0.0, 500.0)
    r_res_cb = np.clip(aqi_t + bundle["res_aqi_cb"].predict(X), 0.0, 500.0)
    r_spk_boost = np.clip(aqi_t + bundle["reg_spike_cb"].predict(X), 0.0, 500.0)
    q15 = np.clip(bundle["reg_q15"].predict(X), 0.0, 500.0)
    q50 = np.clip(bundle["reg_q50"].predict(X), 0.0, 500.0)
    q85 = np.clip(bundle["reg_q85"].predict(X), 0.0, 500.0)

    # Regional stratified regressors & residual correctors
    bas = pd.to_numeric(df["v37_basin_id"], errors="coerce").fillna(4.0).astype(int).to_numpy()
    r_bas_direct = 0.5 * r_hgb + 0.5 * r_cb
    for bid, bmod in bundle.get("basin_reg_models", {}).items():
        mb = bas == bid
        if mb.any():
            r_bas_direct[mb] = np.clip(bmod.predict(X.loc[mb]), 0.0, 500.0)

    # Physical PM2.5 + PM10 prediction -> CPCB sub-index reconstruction
    p25_f = np.clip(bundle["pm25_full_hgb"].predict(X), 0.0, 800.0)
    p25_r = np.clip(pm25_t + 0.55 * bundle["pm25_res_cb"].predict(X) + 0.45 * bundle["pm25_res_hgb"].predict(X), 0.0, 800.0)
    pred_pm25 = 0.50 * p25_f + 0.50 * p25_r
    pm25_q15 = np.clip(pm25_t + bundle["pm25_res_q15"].predict(X), 0.0, 800.0)
    pm25_q85 = np.clip(pm25_t + bundle["pm25_res_q85"].predict(X), 0.0, 800.0)

    p10_f = np.clip(bundle["pm10_full_hgb"].predict(X), 0.0, 1200.0)
    p10_r = np.clip(pm10_t + 0.55 * bundle["pm10_res_cb"].predict(X) + 0.45 * bundle["pm10_res_hgb"].predict(X), 0.0, 1200.0)
    pred_pm10 = 0.50 * p10_f + 0.50 * p10_r
    pm10_q15 = np.clip(pm10_t + bundle["pm10_res_q15"].predict(X), 0.0, 1200.0)
    pm10_q85 = np.clip(pm10_t + bundle["pm10_res_q85"].predict(X), 0.0, 1200.0)

    sub_p25 = _vec_sub_index("PM2.5", pred_pm25)
    sub_p10 = _vec_sub_index("PM10", pred_pm10)
    cpcb_recon = np.fmax(sub_p25, sub_p10)
    cpcb_recon = np.where(np.isfinite(cpcb_recon), cpcb_recon, 0.5 * r_hgb + 0.5 * r_cb)

    stack_X = np.column_stack([r_hgb, r_cb, r_res_h, r_res_cb, r_spk_boost, q50, cpcb_recon, r_bas_direct])
    if bundle.get("reg_stack") is not None:
        r_pred37 = np.clip(bundle["reg_stack"].predict(stack_X), 0.0, 500.0)
    else:
        r_pred37 = np.clip(0.32 * r_hgb + 0.34 * r_cb + 0.14 * r_res_cb + 0.12 * cpcb_recon + 0.08 * q50, 0.0, 500.0)

    if bundle.get("use_reg_residual_corr", False):
        r_glob_only = np.clip(bundle["reg_stack_global"].predict(stack_X[:, :7]), 0.0, 500.0) if bundle.get("reg_stack_global") is not None else r_pred37
        r_corr = r_glob_only.copy()
        for bid, corr_m in bundle.get("basin_res_correctors", {}).items():
            mb = bas == bid
            if mb.any():
                r_corr[mb] = np.clip(r_glob_only[mb] + corr_m.predict(X.loc[mb]), 0.0, 500.0)
        r_pred = np.clip(0.65 * r_pred37 + 0.35 * r_corr, 0.0, 500.0)
    else:
        r_pred = r_pred37

    wb = float(bundle.get("v33_reg_blend_w") or 0.0)
    if wb > 0 and b33_out is not None:
        r_pred = np.clip((1.0 - wb) * r_pred + wb * b33_out["r_pred"], 0.0, 500.0)

    # Exceedance probabilities from heteroscedastic AQI, PM2.5, & PM10 quantile intervals
    aqi_sig = np.where(r_pred >= 300.0, np.maximum(r_pred - q15, 10.0), np.maximum(q85 - r_pred, 10.0)) / 1.036
    aqi_sig = np.clip(aqi_sig, 11.0, 75.0)
    p_aqi_exc = np.clip(norm.cdf((r_pred - 300.0) / aqi_sig), 0.0, 1.0)
    p_aqi_q85_exc = np.clip(norm.cdf((0.5 * r_pred + 0.5 * q85 - 300.0) / np.clip(aqi_sig, 13.0, 80.0)), 0.0, 1.0)

    pm25_sig = np.where(pred_pm25 >= 120.0, np.maximum(pred_pm25 - pm25_q15, 5.0), np.maximum(pm25_q85 - pred_pm25, 5.0)) / 1.036
    pm25_sig = np.clip(pm25_sig, 5.0, 50.0)
    p_pm25_exc = np.clip(norm.cdf((pred_pm25 - 120.0) / pm25_sig), 0.0, 1.0)
    p_pm25_q85_exc = np.clip(norm.cdf((0.5 * pred_pm25 + 0.5 * pm25_q85 - 120.0) / np.clip(pm25_sig, 6.0, 55.0)), 0.0, 1.0)

    pm10_sig = np.where(pred_pm10 >= 350.0, np.maximum(pred_pm10 - pm10_q15, 12.0), np.maximum(pm10_q85 - pred_pm10, 12.0)) / 1.036
    pm10_sig = np.clip(pm10_sig, 12.0, 120.0)
    p_pm10_exc = np.clip(norm.cdf((pred_pm10 - 350.0) / pm10_sig), 0.0, 1.0)
    p_poll_exc = np.maximum(p_pm25_exc, p_pm10_exc)
    p_poll_q85_exc = np.maximum(p_pm25_q85_exc, p_pm10_exc)

    # Binary, clean/mild/cost/focal, multiclass, ordinal, and dedicated Spike/Decline classifiers
    p_hgb_clean = bundle["m_hgb_clean"].predict_proba(X)[:, 1]
    p_hgb_mild = bundle["m_hgb_mild"].predict_proba(X)[:, 1]
    p_cb_cost = bundle["m_cb_cost"].predict_proba(X)[:, 1]
    p_cb_clean = bundle["m_cb_clean"].predict_proba(X)[:, 1]
    p_cb_focal = bundle["m_cb_focal"].predict_proba(X)[:, 1]
    p_et_hard = bundle["m_et_hard"].predict_proba(X_imp)[:, 1]
    p_mc = bundle["m_cb_mc"].predict_proba(X)
    p_sens_mc = bundle["m_cb_sens"].predict_proba(X)[:, 2]
    p_ord_gt300 = bundle["m_ord_gt300"].predict_proba(X)[:, 1]
    p_spike50 = bundle["m_spike50"].predict_proba(X)[:, 1]
    p_decline40 = bundle["m_decline40"].predict_proba(X)[:, 1]
    p_v33_gen = b33_out["p_gen"] if b33_out is not None else p_cb_cost

    p_cls_raw = 0.28 * p_hgb_clean + 0.16 * p_hgb_mild + 0.24 * p_cb_cost + 0.14 * p_cb_clean + 0.10 * p_cb_focal + 0.08 * p_ord_gt300

    # Clean 11-signal matrix excluding low-PR-AUC standalone spike noise & coarse PM10 exceedance
    prob_mat = np.column_stack([
        p_hgb_clean,    # 0 (Val PR-AUC ~0.8255)
        p_hgb_mild,     # 1 (moderately border/spike weighted HGB)
        p_cb_cost,      # 2 (cost-sensitive CatBoost ~0.8243)
        p_cb_clean,     # 3 (unweighted clean CatBoost)
        p_cb_focal,     # 4 (OOF focal-weighted CatBoost)
        p_et_hard,      # 5 (mildly weighted ExtraTrees)
        p_mc[:, 2],     # 6 (multiclass High-Risk prob)
        p_ord_gt300,    # 7 (ordinal >280 prob)
        p_aqi_exc,      # 8 (heteroscedastic AQI>300 CDF)
        p_pm25_exc,     # 9 (physical PM2.5>120 CDF)
        p_v33_gen,      # 10 (V3.3 baseline anchor)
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
        p_hyb = np.clip(prob_mat_cal @ w, 1e-6, 1.0 - 1e-6)
    else:
        p_hyb = np.clip(
            0.28 * prob_mat_cal[:, 0] + 0.06 * prob_mat_cal[:, 1] + 0.22 * prob_mat_cal[:, 2] + 0.08 * prob_mat_cal[:, 3]
            + 0.04 * prob_mat_cal[:, 4] + 0.02 * prob_mat_cal[:, 6] + 0.02 * prob_mat_cal[:, 7]
            + 0.26 * prob_mat_cal[:, 8] + 0.02 * prob_mat_cal[:, 9],
            1e-6, 1.0 - 1e-6,
        )

    # Optional gated decline suppression & spike rescue learned ONLY on Val-Opt (NEVER Val-Cal or Test!)
    g_dec = float(bundle.get("gamma_decline") or 0.0)
    g_spk = float(bundle.get("gamma_spike") or 0.0)
    if g_dec > 0 or g_spk > 0:
        dec_pen = np.where((aqi_t >= 250.0) & (p_decline40 >= 0.58), g_dec * (p_decline40 - 0.58) / 0.42, 0.0)
        spk_add = np.where((aqi_t >= 120.0) & (aqi_t <= 285.0) & (p_spike50 >= 0.35), g_spk * (p_spike50 - 0.35) / 0.65, 0.0)
        p_hyb = np.clip(p_hyb * (1.0 - dec_pen) + spk_add * (1.0 - p_hyb), 1e-6, 1.0 - 1e-6)

    basin_shifts = bundle.get("basin_logit_shifts") or {}
    if bundle.get("use_basin_calibration", False) and basin_shifts:
        sh = np.array([float(basin_shifts.get(int(b), 0.0)) for b in bas], dtype=float)
        p_gen = expit(logit(np.clip(p_hyb, 1e-4, 1.0 - 1e-4)) + sh)
    else:
        p_gen = p_hyb

    # Sensitive hazard score integrating upper-quantile AQI/PM exceedance + spike detector + cost-weighted multiclass
    p_sen = np.clip(0.35 * p_sens_mc + 0.25 * p_poll_q85_exc + 0.20 * p_aqi_q85_exc + 0.12 * p_gen + 0.08 * p_spike50, 0.0, 1.0)
    p01 = np.maximum(p_mc[:, :2], 1e-6)
    p01 /= p01.sum(axis=1, keepdims=True)
    probs_gen = np.column_stack([p01[:, 0] * (1.0 - p_gen), p01[:, 1] * (1.0 - p_gen), p_gen])
    probs_sen = np.column_stack([p01[:, 0] * (1.0 - p_sen), p01[:, 1] * (1.0 - p_sen), p_sen])

    return {
        "r_pred": r_pred,
        "r_pred37": r_pred37,
        "r_hgb": r_hgb, "r_cb": r_cb, "r_bas_direct": r_bas_direct,
        "r_spk_boost": r_spk_boost,
        "stack_X": stack_X, "prob_mat": prob_mat, "prob_mat_cal": prob_mat_cal,
        "q15": q15, "q50": q50, "q85": q85,
        "pred_pm25": pred_pm25, "pred_pm10": pred_pm10, "cpcb_recon": cpcb_recon,
        "p_aqi_exc": p_aqi_exc, "p_pm25_exc": p_pm25_exc, "p_pm10_exc": p_pm10_exc, "p_poll_exc": p_poll_exc,
        "p_cls_raw": p_cls_raw, "p_hyb": p_hyb, "p_spike50": p_spike50, "p_decline40": p_decline40,
        "p_mc": p_mc, "p_gen": p_gen, "p_sen": p_sen,
        "probs_gen": probs_gen, "probs_sen": probs_sen,
    }


def _eval_split(sub_df: pd.DataFrame, pred: Dict[str, Any], t_gen: float, t_sen: float, q80_w: float, q90_w: float, conf_cal: SplitConformalIntervalCalibrator) -> Dict[str, Any]:
    yt = sub_df["Tomorrow_AQI"].to_numpy(dtype=float)
    yp = sub_df["AQI"].to_numpy(dtype=float)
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

    # Sudden spike subgroup (Tomorrow_AQI - Today_AQI >= 50)
    sp_mask = ((yt - yp) >= 50.0) & (yh == 1)
    sp_rec = round(float(np.mean(p3_g[sp_mask] == 2) * 100.0), 2) if sp_mask.any() else None

    return {
        "N": int(len(sub_df)),
        "HR_Pos": int(yh.sum()),
        "Spike_HR_Pos": int(sp_mask.sum()),
        **rm,
        "brier_hr": brier_hr,
        "cov80_const_pct": cov80_abs,
        "width80_const": round(float(2.0 * q80_w), 2),
        "cov90_const_pct": cov90_abs,
        "width90_const": round(float(2.0 * q90_w), 2),
        "conformal_locally_weighted": {
            "cov80_pct": loc_cov["nominal_80"]["empirical_test_coverage_pct"],
            "width80_avg": loc_cov["nominal_80"]["average_width_aqi"],
            "cov80_high_poll": loc_cov["nominal_80"]["high_pollution_coverage_pct"],
            "cov90_pct": loc_cov["nominal_90"]["empirical_test_coverage_pct"],
            "width90_avg": loc_cov["nominal_90"]["average_width_aqi"],
            "cov90_high_poll": loc_cov["nominal_90"]["high_pollution_coverage_pct"],
        },
        "general": {
            "threshold": t_gen,
            "accuracy": m_gen["accuracy"],
            "balanced_accuracy": m_gen["balanced_accuracy"],
            "macro_f1": m_gen["macro_f1"],
            "hr_precision": m_gen["high_risk_precision"],
            "hr_recall": m_gen["high_risk_recall"],
            "hr_f1": m_gen["high_risk_f1"],
            "pr_auc": m_gen["pr_auc_high_risk"],
            "roc_auc": m_gen["roc_auc_binary_high_risk"],
            "safe_mod_fpr": fpr_g,
            "sudden_spike_hr_recall": sp_rec,
            "confusion_matrix": confusion_matrix(yc, p3_g, labels=[0, 1, 2]).tolist(),
        },
        "sensitive": {
            "threshold": t_sen,
            "accuracy": m_sen["accuracy"],
            "hr_precision": m_sen["high_risk_precision"],
            "hr_recall": m_sen["high_risk_recall"],
            "hr_f1": m_sen["high_risk_f1"],
            "safe_mod_fpr": fpr_s,
            "confusion_matrix": confusion_matrix(yc, p3_s, labels=[0, 1, 2]).tolist(),
        },
    }


def _make_figures(
    val_pack: Tuple[np.ndarray, np.ndarray, np.ndarray],
    test_pack: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    u12b_pack: Tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    shap_top15: List[Dict[str, Any]],
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    y_v, p33_v, p37_v = val_pack
    y_t, p33_t, p37_t, yt_reg, rp_v37 = test_pack

    # Figure 1: PR & ROC Comparison across Val 2024, Test All 2025-2026, Unseen-12B
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    curves = [
        ("Val 2024 V3.3 (PR-AUC={:.4f})", y_v, p33_v, "--", "#64748b"),
        ("Val 2024 V3.7 (PR-AUC={:.4f})", y_v, p37_v, "-", "#2563eb"),
        ("Test 25-26 V3.3 (PR-AUC={:.4f})", y_t, p33_t, "--", "#f59e0b"),
        ("Test 25-26 V3.7 (PR-AUC={:.4f})", y_t, p37_t, "-", "#10b981"),
    ]
    if u12b_pack is not None:
        y_u, p33_u, p37_u = u12b_pack
        curves.extend([
            ("Unseen-12B V3.3 (PR-AUC={:.4f})", y_u, p33_u, ":", "#dc2626"),
            ("Unseen-12B V3.7 (PR-AUC={:.4f})", y_u, p37_u, "-", "#7c3aed"),
        ])

    for lbl, y_arr, p_arr, ls, col in curves:
        prec, rec, _ = precision_recall_curve(y_arr, p_arr)
        ap = average_precision_score(y_arr, p_arr)
        axes[0].plot(rec * 100.0, prec * 100.0, linestyle=ls, color=col, lw=2.1, label=lbl.format(ap))
        fpr, tpr, _ = roc_curve(y_arr, p_arr)
        ra = roc_auc_score(y_arr, p_arr)
        axes[1].plot(fpr * 100.0, tpr * 100.0, linestyle=ls, color=col, lw=2.1, label=lbl.split(" (")[0] + f" (AUC={ra:.4f})")

    axes[0].axhline(85.0, color="#0f172a", ls=":", lw=1.2, label="Min Precision 85%")
    axes[0].axvline(85.0, color="#be123c", ls=":", lw=1.2, label="Target Recall 85%")
    axes[0].set_xlim(35, 100); axes[0].set_ylim(50, 101)
    axes[0].set_xlabel("High-Risk Recall (%)"); axes[0].set_ylabel("High-Risk Precision (%)")
    axes[0].set_title("Precision-Recall Frontier: V3.3 vs V3.7 (23:00 IST Next-Day)")
    axes[0].grid(alpha=0.25); axes[0].legend(loc="lower left", fontsize=8.0)

    axes[1].set_xlim(0, 12); axes[1].set_ylim(50, 100.5)
    axes[1].set_xlabel("False Positive Rate (%)"); axes[1].set_ylabel("True Positive Rate (%)")
    axes[1].set_title("ROC Curves (0-12% FPR Zoom): V3.3 vs V3.7")
    axes[1].grid(alpha=0.25); axes[1].legend(loc="lower right", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "v37_pr_roc_comparison.png", dpi=170)
    plt.close(fig)

    # Figure 2: Residuals + Deployed TreeSHAP Importance
    fig2, ax2 = plt.subplots(1, 2, figsize=(13.5, 5.2))
    res = yt_reg - rp_v37
    ax2[0].hist(np.clip(res, -120, 120), bins=60, color="#0284c7", alpha=0.85, edgecolor="white")
    ax2[0].axvline(0.0, color="#dc2626", ls="--", lw=1.4)
    ax2[0].set_title(f"V3.7 23:00 IST Test Residuals (N={len(res):,}, Mean={res.mean():.2f}, Med={np.median(res):.2f})")
    ax2[0].set_xlabel("Actual Tomorrow AQI - Predicted AQI"); ax2[0].set_ylabel("Days"); ax2[0].grid(alpha=0.25)

    names = [x["feature"] for x in reversed(shap_top15)]
    vals = [x["mean_abs_shap"] for x in reversed(shap_top15)]
    ax2[1].barh(names, vals, color="#0d9488", alpha=0.9)
    ax2[1].set_title("Deployed V3.7 Ensemble TreeSHAP Top-15 Attribution (23:00 IST)")
    ax2[1].set_xlabel("Mean |SHAP Contribution| (AQI Points)"); ax2[1].grid(axis="x", alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(FIG_DIR / "v37_residuals_and_shap.png", dpi=170)
    plt.close(fig2)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("=== AirSeva V3.7 Next-Day (23:00 IST) Optimization (Strict Zero-Test-Tuning) ===", flush=True)
    b33 = joblib.load(PROJECT_ROOT / "reports" / "v33_opt" / "v33_2300_bundle.joblib")
    df_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v37_nextday23_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)

    b33_feats = list(b33["feats"])
    feats_a0 = list(b33_feats)
    feats_a1 = list(dict.fromkeys(feats_a0 + [c for c in V37_CPCB_23H_COLS if c in df_raw.columns]))
    feats_a2 = list(dict.fromkeys(feats_a1 + [c for c in V37_NWP_SUBDAY_COLS if c in df_raw.columns]))
    feats_37 = list(dict.fromkeys(feats_a2 + [c for c in V37_CAMS_FEST_SPATIAL_COLS if c in df_raw.columns] + ["v37_basin_id"]))

    df_fe = _prepare_frame(df_raw, b33["priors"], b33_feats, feats_37)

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
    print(f"Features: A0(V3.3)={len(feats_a0)}, Full V3.7={len(feats_37)} | Train={len(df_tr):,}, ValOpt={len(df_vo):,}, ValCalExt={len(df_vc):,}", flush=True)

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
    tr_aqi = pd.to_numeric(df_tr["AQI"], errors="coerce").fillna(100.0).to_numpy()
    tr_pm25 = pd.to_numeric(df_tr["PM2.5"], errors="coerce").fillna(40.0).to_numpy()
    tr_pm10 = pd.to_numeric(df_tr["PM10"], errors="coerce").fillna(80.0).to_numpy()
    tr_delta = y_tr_reg - tr_aqi
    tr_res_pm25 = np.where(df_tr["Tomorrow_PM25"].notna(), df_tr["Tomorrow_PM25"].to_numpy(float) - tr_pm25, np.nan)
    tr_res_pm10 = np.where(df_tr["Tomorrow_PM10"].notna(), df_tr["Tomorrow_PM10"].to_numpy(float) - tr_pm10, np.nan)

    # Recency + high-pollution density weight (strictly real observations, zero synthetic sampling)
    w_rec = np.where(tr_yr >= 2022, 1.50, np.where(tr_yr >= 2019, 1.0, 0.50))
    w_reg = w_rec * np.where(tr_aqi >= 150.0, 1.25, 1.0) * np.where(np.abs(tr_delta) >= 50.0, 1.20, 1.0)

    stage1_tmp = OUT_DIR / "_stage1_v37_tmp.joblib"
    if stage1_tmp.exists():
        print("Loaded Stage-1 cache cleanly...", flush=True)
        cache_s1 = joblib.load(stage1_tmp)
        wf_reports = cache_s1["wf_reports"]
        ablation_val = cache_s1["ablation_val"]
        bundle = cache_s1["bundle"]
        if any(k not in bundle for k in ("m_hgb_clean", "m_hgb_mild", "m_cb_clean")):
            X_tr = df_tr[feats_37]
            near_300_g = np.exp(-((y_tr_reg - 300.0) / 50.0) ** 2)
            spike_hr_tr = (y_tr_hr == 1) & (tr_delta >= 45.0)
            w_mild = w_rec * (1.0 + 0.65 * near_300_g) * np.where(spike_hr_tr, 1.35, 1.0)
            print("  Incrementally training clean HGB/CatBoost & mild-weighted HGB classifiers (<=2023)...", flush=True)
            bundle["m_hgb_clean"] = HistGradientBoostingClassifier(max_iter=360, learning_rate=0.025, max_leaf_nodes=42, min_samples_leaf=45, l2_regularization=8.0, random_state=37).fit(X_tr, y_tr_hr, sample_weight=w_rec)
            bundle["m_hgb_mild"] = HistGradientBoostingClassifier(max_iter=420, learning_rate=0.024, max_leaf_nodes=46, min_samples_leaf=45, l2_regularization=8.5, random_state=37).fit(X_tr, y_tr_hr, sample_weight=w_mild)
            bundle["m_cb_clean"] = CatBoostClassifier(iterations=900, depth=6, learning_rate=0.032, l2_leaf_reg=7.0, random_seed=37, verbose=0, thread_count=4).fit(X_tr, y_tr_hr, sample_weight=w_rec)
            joblib.dump({"wf_reports": wf_reports, "ablation_val": ablation_val, "bundle": bundle}, stage1_tmp)
    else:
        # Step 1: Chronological Feature Ablation strictly on Train -> Val-Cal-Ext (2024)
        print("Step 1/5: Running Chronological Task-2 Feature Ablation (Train -> Val 2024 ONLY)...", flush=True)
        ablation_val = []
        for tag, flist in [
            ("A0_V3.3_Base_Features", feats_a0),
            ("A1_+00_23h_CPCB_&_DiurnalDelta", feats_a1),
            ("A2_+PreIssued_SubDay_NWP", feats_a2),
            ("A3_+CAMS_t0_Diwali_&_Spatial23h (V3.7)", feats_37),
        ]:
            m_r = HistGradientBoostingRegressor(max_iter=360, learning_rate=0.032, max_leaf_nodes=52, min_samples_leaf=35, l2_regularization=3.0, random_state=37).fit(df_tr[flist], y_tr_reg, sample_weight=w_rec)
            m_c = HistGradientBoostingClassifier(max_iter=340, learning_rate=0.025, max_leaf_nodes=42, min_samples_leaf=45, l2_regularization=8.0, random_state=37).fit(df_tr[flist], y_tr_hr, sample_weight=w_rec)
            m_mc_a = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.028, max_leaf_nodes=40, min_samples_leaf=50, l2_regularization=8.0, random_state=37).fit(df_tr[flist], y_tr_cls, sample_weight=w_rec)
            pr_vc = np.clip(m_r.predict(df_vc[flist]), 0.0, 500.0)
            pc_vc = m_c.predict_proba(df_vc[flist])[:, 1]
            pmc_vc = m_mc_a.predict_proba(df_vc[flist])
            rm_a = regression_metrics(y_vc_reg, pr_vc, df_vc["AQI"].to_numpy(float))
            sc_a = _score_prob(y_vc_hr, y_vc_cls, pc_vc, pmc_vc[:, :2], min_prec=0.855)
            ablation_val.append({"step": tag, "n_feats": len(flist), "reg_r2": rm_a["r2"], "reg_rmse": rm_a["rmse"], **sc_a})
            print(f"  {tag:40s} | Val R2={rm_a['r2']:.4f} RMSE={rm_a['rmse']:.2f} PRAUC={sc_a['pr_auc']:.4f} Rec@P855={sc_a['rec']:.2f}% (Prec={sc_a['prec']:.2f}%)", flush=True)

        # Step 2: Expanding-Window Walk-Forward CV strictly inside Train <= 2023 (2021, 2022, 2023)
        print("Step 2/5: Walk-Forward Expanding CV inside Train <= 2023 (2021, 2022, 2023)...", flush=True)
        wf_reports = {}
        for yr_ev in (2021, 2022, 2023):
            tr_w = tr_yr < yr_ev
            ev_w = tr_yr == yr_ev
            mc_wf = HistGradientBoostingClassifier(max_iter=320, learning_rate=0.03, max_leaf_nodes=42, min_samples_leaf=45, l2_regularization=8.0, random_state=37).fit(df_tr.loc[tr_w, feats_37], y_tr_hr[tr_w], sample_weight=w_rec[tr_w])
            mr_wf = HistGradientBoostingRegressor(max_iter=340, learning_rate=0.032, max_leaf_nodes=48, min_samples_leaf=35, l2_regularization=3.0, random_state=37).fit(df_tr.loc[tr_w, feats_37], y_tr_reg[tr_w], sample_weight=w_rec[tr_w])
            p_wf = mc_wf.predict_proba(df_tr.loc[ev_w, feats_37])[:, 1]
            r_wf = np.clip(mr_wf.predict(df_tr.loc[ev_w, feats_37]), 0.0, 500.0)
            rm_w = regression_metrics(y_tr_reg[ev_w], r_wf, tr_aqi[ev_w])
            wf_reports[f"oof_{yr_ev}"] = {
                "N": int(ev_w.sum()), "HR_Pos": int(y_tr_hr[ev_w].sum()),
                "r2": rm_w["r2"], "rmse": rm_w["rmse"],
                "pr_auc": round(float(average_precision_score(y_tr_hr[ev_w], p_wf)), 4),
                "roc_auc": round(float(roc_auc_score(y_tr_hr[ev_w], p_wf)), 4),
            }
            print(f"  Walk-Forward {yr_ev}: N={ev_w.sum():,}, HR+={y_tr_hr[ev_w].sum()}, R2={rm_w['r2']:.4f}, RMSE={rm_w['rmse']:.2f}, PR-AUC={wf_reports[f'oof_{yr_ev}']['pr_auc']:.4f}", flush=True)

        # Step 3: Dual-Domain Regression + Dedicated Spike Residual + Physical PM2.5/PM10 + Regional Experts
        print("Step 3/5: Training Dual-Domain AQI/PM2.5/PM10, Quantiles, Spike/Decline & Regional Experts...", flush=True)
        X_tr = df_tr[feats_37]
        train_medians = X_tr.median(numeric_only=True).to_dict()

        reg_hgb = HistGradientBoostingRegressor(max_iter=550, learning_rate=0.025, max_leaf_nodes=58, min_samples_leaf=32, l2_regularization=3.0, random_state=37).fit(X_tr, y_tr_reg, sample_weight=w_reg)
        reg_cb = CatBoostRegressor(iterations=950, depth=7, learning_rate=0.036, l2_leaf_reg=5.5, random_seed=37, verbose=0, thread_count=4).fit(X_tr, y_tr_reg, sample_weight=w_reg)
        res_aqi_hgb = HistGradientBoostingRegressor(max_iter=450, learning_rate=0.026, max_leaf_nodes=48, min_samples_leaf=35, l2_regularization=3.5, random_state=37).fit(X_tr, tr_delta, sample_weight=w_reg)
        res_aqi_cb = CatBoostRegressor(iterations=800, depth=6, learning_rate=0.035, l2_leaf_reg=6.0, random_seed=37, verbose=0, thread_count=4).fit(X_tr, tr_delta, sample_weight=w_reg)

        # Dedicated sudden-surge regression emphasizing large spikes & underpredicted summer/evening events
        w_spk_reg = w_rec * np.where(tr_delta >= 45.0, 2.6, 1.0) * np.where(tr_mo.isin([3, 4, 5, 6, 7, 8]) if hasattr(tr_mo, "isin") else np.isin(tr_mo, [3, 4, 5, 6, 7, 8]) & (tr_delta >= 35.0), 1.6, 1.0)
        reg_spike_cb = CatBoostRegressor(iterations=750, depth=6, learning_rate=0.034, l2_leaf_reg=7.0, random_seed=137, verbose=0, thread_count=4).fit(X_tr, tr_delta, sample_weight=w_spk_reg)

        reg_q15 = HistGradientBoostingRegressor(loss="quantile", quantile=0.15, max_iter=400, learning_rate=0.03, max_leaf_nodes=46, min_samples_leaf=45, random_state=37).fit(X_tr, y_tr_reg, sample_weight=w_rec)
        reg_q50 = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, max_iter=400, learning_rate=0.03, max_leaf_nodes=46, min_samples_leaf=45, random_state=37).fit(X_tr, y_tr_reg, sample_weight=w_rec)
        reg_q85 = HistGradientBoostingRegressor(loss="quantile", quantile=0.85, max_iter=400, learning_rate=0.03, max_leaf_nodes=46, min_samples_leaf=45, random_state=37).fit(X_tr, y_tr_reg, sample_weight=w_rec)

        # Physical PM2.5 & PM10 multi-task concentration regressors + quantiles
        ok_p25 = df_tr["Tomorrow_PM25"].notna().to_numpy()
        y_tr_p25 = df_tr.loc[ok_p25, "Tomorrow_PM25"].to_numpy(float)
        pm25_full_hgb = HistGradientBoostingRegressor(max_iter=450, learning_rate=0.028, max_leaf_nodes=52, min_samples_leaf=35, l2_regularization=3.5, random_state=37).fit(X_tr.loc[ok_p25], y_tr_p25, sample_weight=w_rec[ok_p25])
        pm25_res_cb = CatBoostRegressor(iterations=750, depth=6, learning_rate=0.036, l2_leaf_reg=6.5, random_seed=37, verbose=0, thread_count=4).fit(X_tr.loc[ok_p25], tr_res_pm25[ok_p25], sample_weight=w_rec[ok_p25])
        pm25_res_hgb = HistGradientBoostingRegressor(max_iter=420, learning_rate=0.028, max_leaf_nodes=48, min_samples_leaf=38, l2_regularization=4.0, random_state=37).fit(X_tr.loc[ok_p25], tr_res_pm25[ok_p25], sample_weight=w_rec[ok_p25])
        pm25_res_q15 = HistGradientBoostingRegressor(loss="quantile", quantile=0.15, max_iter=350, learning_rate=0.03, max_leaf_nodes=42, min_samples_leaf=45, random_state=37).fit(X_tr.loc[ok_p25], tr_res_pm25[ok_p25], sample_weight=w_rec[ok_p25])
        pm25_res_q85 = HistGradientBoostingRegressor(loss="quantile", quantile=0.85, max_iter=350, learning_rate=0.03, max_leaf_nodes=42, min_samples_leaf=45, random_state=37).fit(X_tr.loc[ok_p25], tr_res_pm25[ok_p25], sample_weight=w_rec[ok_p25])

        ok_p10 = df_tr["Tomorrow_PM10"].notna().to_numpy()
        y_tr_p10 = df_tr.loc[ok_p10, "Tomorrow_PM10"].to_numpy(float)
        pm10_full_hgb = HistGradientBoostingRegressor(max_iter=420, learning_rate=0.028, max_leaf_nodes=48, min_samples_leaf=35, l2_regularization=3.5, random_state=37).fit(X_tr.loc[ok_p10], y_tr_p10, sample_weight=w_rec[ok_p10])
        pm10_res_cb = CatBoostRegressor(iterations=700, depth=6, learning_rate=0.036, l2_leaf_reg=6.5, random_seed=37, verbose=0, thread_count=4).fit(X_tr.loc[ok_p10], tr_res_pm10[ok_p10], sample_weight=w_rec[ok_p10])
        pm10_res_hgb = HistGradientBoostingRegressor(max_iter=380, learning_rate=0.028, max_leaf_nodes=44, min_samples_leaf=38, l2_regularization=4.0, random_state=37).fit(X_tr.loc[ok_p10], tr_res_pm10[ok_p10], sample_weight=w_rec[ok_p10])
        pm10_res_q15 = HistGradientBoostingRegressor(loss="quantile", quantile=0.15, max_iter=320, learning_rate=0.03, max_leaf_nodes=40, min_samples_leaf=45, random_state=37).fit(X_tr.loc[ok_p10], tr_res_pm10[ok_p10], sample_weight=w_rec[ok_p10])
        pm10_res_q85 = HistGradientBoostingRegressor(loss="quantile", quantile=0.85, max_iter=320, learning_rate=0.03, max_leaf_nodes=40, min_samples_leaf=45, random_state=37).fit(X_tr.loc[ok_p10], tr_res_pm10[ok_p10], sample_weight=w_rec[ok_p10])

        # Regional basin direct models + OOF residual correctors (Task 5!)
        tr_bas = pd.to_numeric(df_tr["v37_basin_id"], errors="coerce").fillna(4.0).astype(int).to_numpy()
        basin_reg_models: Dict[int, Any] = {}
        basin_res_correctors: Dict[int, Any] = {}
        # Honest OOF global predictions inside Train for fitting regional residual correctors
        oof_glob_r = np.zeros(len(df_tr), dtype=float)
        kf_r = KFold(n_splits=4, shuffle=True, random_state=37)
        for idx_f, idx_e in kf_r.split(X_tr):
            mh = HistGradientBoostingRegressor(max_iter=380, learning_rate=0.03, max_leaf_nodes=50, min_samples_leaf=35, l2_regularization=3.5, random_state=37).fit(X_tr.iloc[idx_f], y_tr_reg[idx_f], sample_weight=w_reg[idx_f])
            oof_glob_r[idx_e] = np.clip(mh.predict(X_tr.iloc[idx_e]), 0.0, 500.0)
        res_global_tr = y_tr_reg - oof_glob_r
        for bid in sorted(np.unique(tr_bas)):
            mb = tr_bas == bid
            if mb.sum() >= 1000 and y_tr_hr[mb].sum() >= 20:
                basin_reg_models[int(bid)] = HistGradientBoostingRegressor(max_iter=360, learning_rate=0.03, max_leaf_nodes=36, min_samples_leaf=35, l2_regularization=4.5, random_state=37 + bid).fit(X_tr.loc[mb], y_tr_reg[mb], sample_weight=w_reg[mb])
                basin_res_correctors[int(bid)] = HistGradientBoostingRegressor(max_iter=160, learning_rate=0.025, max_leaf_nodes=18, min_samples_leaf=60, l2_regularization=12.0, random_state=137 + bid).fit(X_tr.loc[mb], res_global_tr[mb], sample_weight=w_rec[mb])

        # Step 4: Honest Train-OOF Hard/Border/Spike Weighting + Cost-Sensitive & Focal Classifiers
        print("Step 4/5: Training Cost-Sensitive, OOF-Focal, Hard-Border & Spike/Decline Classifiers (<=2023)...", flush=True)
        oof_p_tr = np.zeros(len(df_tr), dtype=float)
        for idx_f, idx_e in KFold(n_splits=3, shuffle=True, random_state=37).split(X_tr):
            mc_f = HistGradientBoostingClassifier(max_iter=280, learning_rate=0.03, max_leaf_nodes=42, min_samples_leaf=45, l2_regularization=8.0, random_state=37).fit(X_tr.iloc[idx_f], y_tr_hr[idx_f], sample_weight=w_rec[idx_f])
            oof_p_tr[idx_e] = mc_f.predict_proba(X_tr.iloc[idx_e])[:, 1]

        near_300_g = np.exp(-((y_tr_reg - 300.0) / 50.0) ** 2)
        spike_hr_tr = (y_tr_hr == 1) & (tr_delta >= 45.0)
        summer_hr_tr = (y_tr_hr == 1) & np.isin(tr_mo, [3, 4, 5, 6, 7, 8])
        asym_cost = np.where(y_tr_hr == 1, 1.50, np.where((y_tr_reg >= 245.0) & (y_tr_reg <= 300.0), 1.25, 1.0))
        w_cost = w_rec * asym_cost * (1.0 + 1.40 * near_300_g) * np.where(spike_hr_tr, 1.85, 1.0) * np.where(summer_hr_tr, 1.45, 1.0)
        focal_term = np.where(y_tr_hr == 1, np.power(np.clip(1.0 - oof_p_tr, 0.05, 1.0), 1.5), np.power(np.clip(oof_p_tr, 0.05, 1.0), 1.15))
        w_focal = w_rec * (0.45 + 1.65 * focal_term) * np.where(spike_hr_tr, 1.60, 1.0)
        w_mild = w_rec * (1.0 + 0.65 * near_300_g) * np.where(spike_hr_tr, 1.35, 1.0)

        m_hgb_clean = HistGradientBoostingClassifier(max_iter=360, learning_rate=0.025, max_leaf_nodes=42, min_samples_leaf=45, l2_regularization=8.0, random_state=37).fit(X_tr, y_tr_hr, sample_weight=w_rec)
        m_hgb_mild = HistGradientBoostingClassifier(max_iter=420, learning_rate=0.024, max_leaf_nodes=46, min_samples_leaf=45, l2_regularization=8.5, random_state=37).fit(X_tr, y_tr_hr, sample_weight=w_mild)
        m_cb_cost = CatBoostClassifier(iterations=950, depth=6, learning_rate=0.030, l2_leaf_reg=7.5, random_seed=37, verbose=0, thread_count=4).fit(X_tr, y_tr_hr, sample_weight=w_cost)
        m_cb_clean = CatBoostClassifier(iterations=900, depth=6, learning_rate=0.032, l2_leaf_reg=7.0, random_seed=37, verbose=0, thread_count=4).fit(X_tr, y_tr_hr, sample_weight=w_rec)
        m_cb_focal = CatBoostClassifier(iterations=900, depth=6, learning_rate=0.030, l2_leaf_reg=8.0, random_seed=137, verbose=0, thread_count=4).fit(X_tr, y_tr_hr, sample_weight=w_focal)
        X_tr_imp = X_tr.fillna(pd.Series(train_medians))
        m_et_hard = ExtraTreesClassifier(n_estimators=160, max_depth=18, max_features=0.35, min_samples_leaf=6, n_jobs=-1, random_state=37).fit(X_tr_imp, y_tr_hr, sample_weight=w_mild)
        m_cb_mc = CatBoostClassifier(iterations=850, depth=6, learning_rate=0.032, l2_leaf_reg=6.5, random_seed=37, verbose=0, thread_count=4).fit(X_tr, y_tr_cls, sample_weight=w_rec)
        m_cb_sens = CatBoostClassifier(iterations=850, depth=5, learning_rate=0.035, l2_leaf_reg=6.0, class_weights=[1.0, 1.3, 6.2], random_seed=37, verbose=0, thread_count=4).fit(X_tr, y_tr_cls, sample_weight=w_rec)
        m_ord_gt300 = HistGradientBoostingClassifier(max_iter=380, learning_rate=0.025, max_leaf_nodes=44, min_samples_leaf=48, l2_regularization=9.0, random_state=237).fit(X_tr, (y_tr_reg > 280.0).astype(int), sample_weight=w_rec)

        # Dedicated Sudden Spike (Delta >= +50 & Tomorrow >= 250) & Sharp Decline (Delta <= -45 & Today >= 240)
        y_tr_spk50 = ((tr_delta >= 50.0) & (y_tr_reg >= 250.0)).astype(int)
        y_tr_dec40 = ((-tr_delta >= 45.0) & (tr_aqi >= 240.0)).astype(int)
        m_spike50 = CatBoostClassifier(iterations=650, depth=5, learning_rate=0.032, l2_leaf_reg=8.0, class_weights=[1.0, 2.5], random_seed=337, verbose=0, thread_count=4).fit(X_tr, y_tr_spk50, sample_weight=w_rec)
        m_decline40 = HistGradientBoostingClassifier(max_iter=320, learning_rate=0.028, max_leaf_nodes=36, min_samples_leaf=45, l2_regularization=8.0, random_state=437).fit(X_tr, y_tr_dec40, sample_weight=w_rec)

        bundle = {
            "version": "v3.7",
            "service_tag": "23:00_IST_next_day",
            "feats": feats_37,
            "priors": b33["priors"],
            "train_medians": train_medians,
            "v33_bundle": b33,
            "v33_reg_blend_w": 0.0,
            "use_reg_residual_corr": False,
            "use_basin_calibration": False,
            "gamma_decline": 0.0, "gamma_spike": 0.0,
            "hybrid_weights": None,
            "basin_logit_shifts": {},
            "reg_hgb": reg_hgb, "reg_cb": reg_cb,
            "res_aqi_hgb": res_aqi_hgb, "res_aqi_cb": res_aqi_cb, "reg_spike_cb": reg_spike_cb,
            "reg_q15": reg_q15, "reg_q50": reg_q50, "reg_q85": reg_q85,
            "pm25_full_hgb": pm25_full_hgb, "pm25_res_cb": pm25_res_cb, "pm25_res_hgb": pm25_res_hgb, "pm25_res_q15": pm25_res_q15, "pm25_res_q85": pm25_res_q85,
            "pm10_full_hgb": pm10_full_hgb, "pm10_res_cb": pm10_res_cb, "pm10_res_hgb": pm10_res_hgb, "pm10_res_q15": pm10_res_q15, "pm10_res_q85": pm10_res_q85,
            "basin_reg_models": basin_reg_models, "basin_res_correctors": basin_res_correctors,
            "reg_stack": None, "reg_stack_global": None,
            "m_hgb_clean": m_hgb_clean, "m_hgb_mild": m_hgb_mild,
            "m_cb_cost": m_cb_cost, "m_cb_clean": m_cb_clean, "m_cb_focal": m_cb_focal,
            "m_et_hard": m_et_hard,
            "m_cb_mc": m_cb_mc, "m_cb_sens": m_cb_sens, "m_ord_gt300": m_ord_gt300,
            "m_spike50": m_spike50, "m_decline40": m_decline40,
        }
        joblib.dump({"wf_reports": wf_reports, "ablation_val": ablation_val, "bundle": bundle}, stage1_tmp)

    # =========================================================================
    # Step 5: Validation-Only Meta-Weighting, Task-5 Regional Check, Calibration & Constrained Thresholds
    # =========================================================================
    print("Step 5/5: Validation-Only Optimization, Conformal Calibration & Frozen Evaluation...", flush=True)
    vo_s = _extract_signals_v37(bundle, df_vo)
    bundle["reg_stack_global"] = Ridge(alpha=300.0, positive=True, fit_intercept=True).fit(vo_s["stack_X"][:, :7], y_vo_reg)
    bundle["reg_stack"] = Ridge(alpha=300.0, positive=True, fit_intercept=True).fit(vo_s["stack_X"], y_vo_reg)

    # Task 5: Compare Global vs Global+Basin Residual Correction vs V3.3 Blend strictly on Val-Opt + Val-Cal
    vo_s_g = _extract_signals_v37({**bundle, "use_reg_residual_corr": False}, df_vo)
    vo_s_r = _extract_signals_v37({**bundle, "use_reg_residual_corr": True}, df_vo)
    rmse_vo_g = float(np.sqrt(np.mean((y_vo_reg - vo_s_g["r_pred37"]) ** 2)))
    rmse_vo_r = float(np.sqrt(np.mean((y_vo_reg - vo_s_r["r_pred"]) ** 2)))
    bundle["use_reg_residual_corr"] = bool(rmse_vo_r < rmse_vo_g - 0.05)

    vo_s2 = _extract_signals_v37(bundle, df_vo)
    v33_vo = predict_v33_bundle(b33, df_vo)
    best_wb, best_vo_rmse = 0.0, 1e9
    for wb in (0.0, 0.15, 0.25, 0.35):
        rb = (1.0 - wb) * vo_s2["r_pred"] + wb * v33_vo["r_pred"]
        rmv = float(np.sqrt(np.mean((y_vo_reg - rb) ** 2)))
        if rmv < best_vo_rmse:
            best_vo_rmse, best_wb = rmv, wb
    bundle["v33_reg_blend_w"] = best_wb
    vo_s3 = _extract_signals_v37(bundle, df_vo)

    # Record Task 5 Model Comparison strictly on Val-Cal-Ext
    vc_s0 = _extract_signals_v37(bundle, df_vc)
    y_vc_p = df_vc["AQI"].to_numpy(float)
    task5_val_comp = [
        {"architecture": "V3.7 Global Reg (HGB+CB Balanced)", **regression_metrics(y_vc_reg, 0.5 * vc_s0["r_hgb"] + 0.5 * vc_s0["r_cb"], y_vc_p)},
        {"architecture": "V3.7 Regional Stratified Direct", **regression_metrics(y_vc_reg, vc_s0["r_bas_direct"], y_vc_p)},
        {"architecture": "V3.7 Physical PM2.5/PM10 CPCB Recon", **regression_metrics(y_vc_reg, vc_s0["cpcb_recon"], y_vc_p)},
        {"architecture": "V3.7 Selected Reg Ensemble", **regression_metrics(y_vc_reg, vc_s0["r_pred"], y_vc_p)},
    ]

    # Scalar 1D Platt-calibration per signal strictly on Val-Opt so scales match (AQI_exc vs weighted CB!)
    platt_cals = [
        LogisticRegression(C=5.0).fit(logit(np.clip(vo_s3["prob_mat"][:, j], 1e-4, 1.0 - 1e-4)).reshape(-1, 1), y_vo_hr)
        for j in range(vo_s3["prob_mat"].shape[1])
    ]
    bundle["platt_calibrators"] = platt_cals
    vo_s3_cal = _extract_signals_v37(bundle, df_vo)

    # Dirichlet Simplex Averaging strictly on Val-Opt calibrated probabilities (prevents overfitting!)
    # 11 clean calibrated signals: [HGBclean, HGBmild, CBcost, CBclean, CBfocal, EThard, MC2, Ord300, AQIex, PM25ex, V33]
    anchor_w = np.array([0.28, 0.06, 0.22, 0.08, 0.04, 0.00, 0.02, 0.02, 0.26, 0.02, 0.00], dtype=float)
    rng = np.random.default_rng(37)
    cand_ws = [
        anchor_w,
        np.array([0.30, 0.00, 0.25, 0.10, 0.00, 0.00, 0.00, 0.00, 0.35, 0.00, 0.00], dtype=float),
        np.array([0.26, 0.08, 0.20, 0.10, 0.04, 0.00, 0.02, 0.02, 0.26, 0.02, 0.00], dtype=float),
        np.array([0.32, 0.04, 0.24, 0.08, 0.02, 0.00, 0.00, 0.02, 0.28, 0.00, 0.00], dtype=float),
    ]
    for _ in range(3500):
        cand_ws.append(rng.dirichlet([2.8, 0.8, 2.2, 1.0, 0.6, 0.2, 0.4, 0.4, 2.6, 0.4, 0.2]))
    cand_mat = np.vstack(cand_ws)
    pm_vo = vo_s3_cal["prob_mat_cal"]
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
        scored_w.append((ap_i + 0.15 * rec_p85, w_i))
    scored_w.sort(key=lambda x: -x[0])
    top25_w = np.mean([x[1] for x in scored_w[:25]], axis=0)
    hyb_w = 0.65 * top25_w + 0.35 * anchor_w
    hyb_w = np.round(hyb_w / hyb_w.sum(), 4)
    hyb_w = hyb_w / hyb_w.sum()
    bundle["hybrid_weights"] = hyb_w.tolist()

    # Tune gated Spike rescue & Decline suppression strictly on Val-Opt (2024 H1 odd months)
    vo_s4 = _extract_signals_v37(bundle, df_vo)
    vo_aqi = pd.to_numeric(df_vo["AQI"], errors="coerce").fillna(100.0).to_numpy()
    best_gsd, best_vo_ap = (0.0, 0.0), float(average_precision_score(y_vo_hr, vo_s4["p_hyb"]))
    for gd in (0.0, 0.10, 0.20):
        for gs in (0.0, 0.10, 0.20, 0.30):
            dec_p = np.where((vo_aqi >= 250.0) & (vo_s4["p_decline40"] >= 0.58), gd * (vo_s4["p_decline40"] - 0.58) / 0.42, 0.0)
            spk_a = np.where((vo_aqi >= 120.0) & (vo_aqi <= 285.0) & (vo_s4["p_spike50"] >= 0.35), gs * (vo_s4["p_spike50"] - 0.35) / 0.65, 0.0)
            sc_v = np.clip(vo_s4["p_hyb"] * (1.0 - dec_p) + spk_a * (1.0 - vo_s4["p_hyb"]), 1e-6, 1.0 - 1e-6)
            ap_v = float(average_precision_score(y_vo_hr, sc_v))
            if ap_v > best_vo_ap + 0.0005:
                best_vo_ap, best_gsd = ap_v, (gd, gs)
    bundle["gamma_decline"], bundle["gamma_spike"] = best_gsd

    # Empirical-Bayes Basin logit shift learned strictly on Val-Opt (min 20 HR positives per basin)
    vo_s5 = _extract_signals_v37(bundle, df_vo)
    vo_bas = pd.to_numeric(df_vo["v37_basin_id"], errors="coerce").fillna(4.0).astype(int).to_numpy()
    basin_shifts: Dict[int, float] = {}
    for bid in np.unique(vo_bas):
        mb = vo_bas == bid
        if y_vo_hr[mb].sum() >= 20:
            base_lgt = logit(np.clip(vo_s5["p_hyb"][mb], 1e-4, 1.0 - 1e-4))
            y_b = y_vo_hr[mb]
            sh = float(np.clip(np.log((y_b.mean() + 1e-4) / (1 - y_b.mean() + 1e-4)) - np.log((expit(base_lgt).mean() + 1e-4) / (1 - expit(base_lgt).mean() + 1e-4)), -0.30, 0.30))
            sh *= float(y_b.sum() / (y_b.sum() + 45.0))
            basin_shifts[int(bid)] = round(sh, 4)
        else:
            basin_shifts[int(bid)] = 0.0
    bundle["basin_logit_shifts"] = basin_shifts

    # Global vs Regional Calibration Gate strictly on disjoint Val-Cal-Ext
    v33_vc = predict_v33_bundle(b33, df_vc)
    bundle["use_basin_calibration"] = False
    vc_glob = _extract_signals_v37(bundle, df_vc)
    sc_glob = _score_prob(y_vc_hr, y_vc_cls, vc_glob["p_gen"], vc_glob["p_mc"][:, :2], min_prec=0.852)

    bundle["use_basin_calibration"] = True
    vc_reg = _extract_signals_v37(bundle, df_vc)
    sc_reg = _score_prob(y_vc_hr, y_vc_cls, vc_reg["p_gen"], vc_reg["p_mc"][:, :2], min_prec=0.852)

    use_reg = (sc_reg["rec"] > sc_glob["rec"]) and (sc_reg["pr_auc"] >= sc_glob["pr_auc"])
    bundle["use_basin_calibration"] = bool(use_reg)
    vc_fin = vc_reg if use_reg else vc_glob

    # Constrained Pareto Threshold Optimization on Val-Cal-Ext ONLY
    sc_v33_852 = _score_prob(y_vc_hr, y_vc_cls, v33_vc["p_gen"], v33_vc["p_mc"][:, :2], min_prec=0.852)
    sc_852 = _score_prob(y_vc_hr, y_vc_cls, vc_fin["p_gen"], vc_fin["p_mc"][:, :2], min_prec=0.852)
    sc_865 = _score_prob(y_vc_hr, y_vc_cls, vc_fin["p_gen"], vc_fin["p_mc"][:, :2], min_prec=0.865)
    sc_900 = _score_prob(y_vc_hr, y_vc_cls, vc_fin["p_gen"], vc_fin["p_mc"][:, :2], min_prec=0.900)

    pr_sweep_val = []
    p01_vc = np.maximum(vc_fin["p_mc"][:, :2], 1e-6)
    cls01_vc = np.argmax(p01_vc, axis=1)
    for t in np.round(np.arange(0.06, 0.86, 0.02), 2):
        b = (vc_fin["p_gen"] >= t).astype(int)
        p3 = np.where(b == 1, 2, cls01_vc)
        pr_sweep_val.append({
            "t": float(t),
            "hr_prec": round(precision_score(y_vc_hr, b, zero_division=0) * 100.0, 2),
            "hr_rec": round(recall_score(y_vc_hr, b, zero_division=0) * 100.0, 2),
            "hr_f1": round(f1_score(y_vc_hr, b, zero_division=0) * 100.0, 2),
            "bal_acc": round(balanced_accuracy_score(y_vc_cls, p3) * 100.0, 2),
            "macro_f1": round(f1_score(y_vc_cls, p3, average="macro") * 100.0, 2),
        })
    pd.DataFrame(pr_sweep_val).to_csv(OUT_DIR / "v37_pr_sweep_val2024.csv", index=False)

    # Sensitive threshold targeting >= 96.5% Val recall cleanly
    t_sen_37, p_sen_b = 0.04, -1.0
    for t in np.round(np.arange(0.02, 0.45, 0.005), 3):
        b = (vc_fin["p_sen"] >= t).astype(int)
        rc = float(recall_score(y_vc_hr, b, zero_division=0))
        pr = float(precision_score(y_vc_hr, b, zero_division=0))
        if rc >= 0.965 and pr > p_sen_b:
            p_sen_b, t_sen_37 = pr, float(t)

    # Calibration of 80% and 90% Split-Conformal Intervals strictly on disjoint Val-Cal-Ext
    res_vc = np.abs(y_vc_reg - vc_fin["r_pred"])
    q80_37 = float(np.quantile(res_vc, min(1.0, 0.80 * (len(res_vc) + 1.0) / len(res_vc))))
    q90_37 = float(np.quantile(res_vc, min(1.0, 0.90 * (len(res_vc) + 1.0) / len(res_vc))))
    conf_cal = SplitConformalIntervalCalibrator(alpha_80=0.20, alpha_90=0.10).fit(y_vc_reg, vc_fin["r_pred"])

    t_gen_37 = float(sc_852["t"])
    t_gen_90 = float(sc_900["t"])
    bundle["t_general"] = t_gen_37
    bundle["t_general_p90"] = t_gen_90
    bundle["t_sensitive"] = float(t_sen_37)
    bundle["conformal_q80_width"] = round(q80_37, 2)
    bundle["conformal_q90_width"] = round(q90_37, 2)
    bundle["conformal_calibrator"] = conf_cal
    joblib.dump(bundle, OUT_DIR / "v37_2300_bundle.joblib")

    print("\n--- Validation-Only (2024) Ablation & Freezing Summary ---")
    print(f"V3.3 Base @ Val>=85.2% : {sc_v33_852}")
    print(f"V3.7 Glob Hybrid @85.2%: {sc_glob}")
    print(f"V3.7 Reg Hybrid @85.2% : {sc_reg} -> RegCal={use_reg}, RegResCorr={bundle['use_reg_residual_corr']}, V33Blend={best_wb}, SpikeGate={(bundle['gamma_decline'], bundle['gamma_spike'])}")
    print(f"Hybrid weights [HGBc,HGBm,CBc,CBcl,CBf,ETm,MC2,Ord,AQIex,PM25ex,V33]: {bundle['hybrid_weights']}")
    print(f"Frozen Thresholds: t_gen(>=85.2%)={t_gen_37:.3f}, t_gen(>=90%)={t_gen_90:.3f}, t_sens={t_sen_37:.3f}, q80=+-{q80_37:.2f}, q90=+-{q90_37:.2f}", flush=True)

    # =========================================================================
    # FROZEN SINGLE-PASS EVALUATION ON INDEPENDENT & UNTOUCHED HOLDOUTS
    # =========================================================================
    u12b_pq = DATA_PROCESSED_DIR / "v37_unseen12b_nextday23_holdout.parquet"
    splits: List[Tuple[str, pd.DataFrame]] = [
        ("val_cal_ext_2024", df_vc),
        ("test_2025_complete", df_t25),
        ("test_all_2025_2026", df_tall),
        ("sep_nov_2026", df_sep),
    ]
    if u12b_pq.exists():
        df_u12b_raw = pd.read_parquet(u12b_pq).sort_values(["Date", "City"]).reset_index(drop=True)
        df_u12b = _prepare_frame(df_u12b_raw, b33["priors"], b33_feats, feats_37)
        splits.insert(0, ("unseen12b_cpcb_2025_2026", df_u12b))

    report: Dict[str, Any] = {
        "elapsed_sec": 0.0,
        "v37_params": {
            "n_feats_v33": len(feats_a0),
            "n_feats_v37": len(feats_37),
            "v33_reg_blend_w": best_wb,
            "use_reg_residual_corr": bundle["use_reg_residual_corr"],
            "use_basin_calibration": bool(use_reg),
            "basin_logit_shifts": basin_shifts,
            "gamma_decline": bundle["gamma_decline"],
            "gamma_spike": bundle["gamma_spike"],
            "hybrid_weights": bundle["hybrid_weights"],
            "t_general_val_prec852": t_gen_37,
            "t_general_val_prec900": t_gen_90,
            "t_sensitive_val_rec965": float(t_sen_37),
            "conformal_q80_width": bundle["conformal_q80_width"],
            "conformal_q90_width": bundle["conformal_q90_width"],
        },
        "walk_forward_pre2024": wf_reports,
        "feature_ablation_val_cal_ext": ablation_val,
        "task5_model_arch_val_cal_ext": task5_val_comp,
        "val_2024_points": {
            "v33_base_p852": sc_v33_852,
            "v37_global_p852": sc_glob,
            "v37_regional_p852": sc_reg,
            "v37_p865": sc_865,
            "v37_p900": sc_900,
            "pr_curve_sweep": pr_sweep_val,
        },
        "splits": {},
        "bootstraps_v37_vs_v33": {},
    }

    preds_cache: Dict[str, Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any]]] = {}
    comp_csv_rows: List[Dict[str, Any]] = []
    for sname, sdf in splits:
        p33 = predict_v33_bundle(b33, sdf)
        p37 = _extract_signals_v37(bundle, sdf)
        preds_cache[sname] = (sdf, p33, p37)

        # Evaluate Persistence + V3.3 Preserved (t=0.40) + V3.7 P85 + V3.7 P90
        yt = sdf["Tomorrow_AQI"].to_numpy(float)
        yp = sdf["AQI"].to_numpy(float)
        yc = sdf["Tomorrow_Risk_Tier"].astype(int).to_numpy()
        pers_r = regression_metrics(yt, yp, yp)
        pers_p3 = (yp > 300.0).astype(int) * 2 + ((yp > 100.0) & (yp <= 300.0)).astype(int)
        pers_hr_prec = round(precision_score((yc == 2).astype(int), (yp > 300.0).astype(int), zero_division=0) * 100.0, 2)
        pers_hr_rec = round(recall_score((yc == 2).astype(int), (yp > 300.0).astype(int), zero_division=0) * 100.0, 2)

        r33 = _eval_split(sdf, p33, float(b33["t_general"]), float(b33["t_sensitive"]), float(b33.get("conformal_q80_width", 22.7)), float(b33["conformal_q90_width"]), conf_cal)
        r37_85 = _eval_split(sdf, p37, t_gen_37, float(t_sen_37), q80_37, q90_37, conf_cal)
        r37_90 = _eval_split(sdf, p37, t_gen_90, float(t_sen_37), q80_37, q90_37, conf_cal)

        report["splits"][sname] = {
            "Persistence": {**pers_r, "accuracy": round(float((pers_p3 == yc).mean() * 100.0), 2), "hr_precision": pers_hr_prec, "hr_recall": pers_hr_rec},
            "V3.3_2300_Preserved": r33,
            "V3.7_2300_Frozen_P85": r37_85,
            "V3.7_2300_Frozen_P90": r37_90,
        }
        for mtag, md in [("V3.3_2300_Preserved", r33), ("V3.7_2300_Frozen_P85", r37_85), ("V3.7_2300_Frozen_P90", r37_90)]:
            comp_csv_rows.append({
                "split": sname, "model": mtag, "N": md["N"], "HR_Pos": md["HR_Pos"],
                "r2": md["r2"], "rmse": md["rmse"], "mae": md["mae"], "skill_pct": md["skill_vs_persistence_pct"],
                "accuracy": md["general"]["accuracy"], "balanced_accuracy": md["general"]["balanced_accuracy"],
                "macro_f1": md["general"]["macro_f1"], "hr_precision": md["general"]["hr_precision"],
                "hr_recall": md["general"]["hr_recall"], "hr_f1": md["general"]["hr_f1"],
                "pr_auc": md["general"]["pr_auc"], "roc_auc": md["general"]["roc_auc"],
                "safe_mod_fpr": md["general"]["safe_mod_fpr"], "sens_recall": md["sensitive"]["hr_recall"],
                "sens_precision": md["sensitive"]["hr_precision"], "cov90_const": md["cov90_const_pct"],
            })

        if sname in ("unseen12b_cpcb_2025_2026", "test_2025_complete", "test_all_2025_2026"):
            report["bootstraps_v37_vs_v33"][sname] = block_bootstrap_paired(
                sdf["Date"].to_numpy(), yt, yc,
                p37["p_gen"], t_gen_37, p37["r_pred"],
                p33["p_gen"], float(b33["t_general"]), p33["r_pred"],
                block_len=7, n_boot=400, seed=37,
            )

    pd.DataFrame(comp_csv_rows).to_csv(OUT_DIR / "v37_model_comparison.csv", index=False)

    # City-wise & Season-wise breakdowns across Test All and Brand-New Unseen-12B
    for sname in ("unseen12b_cpcb_2025_2026", "test_all_2025_2026"):
        if sname not in preds_cache:
            continue
        sdf, p33, p37 = preds_cache[sname]
        yt = sdf["Tomorrow_AQI"].to_numpy(float)
        yp = sdf["AQI"].to_numpy(float)
        yc = sdf["Tomorrow_Risk_Tier"].astype(int).to_numpy()
        yh = (yc == 2).astype(int)
        b33_bin = (p33["p_gen"] >= float(b33["t_general"])).astype(int)
        b37_bin = (p37["p_gen"] >= t_gen_37).astype(int)

        city_rows = []
        for city, idx_g in sdf.groupby("City").groups.items():
            ix = np.array(list(idx_g))
            yt_c, rp_c, yp_c = yt[ix], p37["r_pred"][ix], yp[ix]
            rm_c = regression_metrics(yt_c, rp_c, yp_c)
            city_rows.append({
                "city": city, "N": int(len(ix)), "HR_Pos": int(yh[ix].sum()),
                "v33_prec": round(precision_score(yh[ix], b33_bin[ix], zero_division=0) * 100, 1) if (yh[ix].sum() > 0 or b33_bin[ix].sum() > 0) else 100.0,
                "v33_rec": round(recall_score(yh[ix], b33_bin[ix], zero_division=0) * 100, 1) if yh[ix].sum() > 0 else None,
                "v37_prec": round(precision_score(yh[ix], b37_bin[ix], zero_division=0) * 100, 1) if (yh[ix].sum() > 0 or b37_bin[ix].sum() > 0) else 100.0,
                "v37_rec": round(recall_score(yh[ix], b37_bin[ix], zero_division=0) * 100, 1) if yh[ix].sum() > 0 else None,
                "v37_r2": rm_c["r2"], "v37_rmse": rm_c["rmse"], "v37_mae": rm_c["mae"], "v37_skill_pct": rm_c["skill_vs_persistence_pct"],
                "v37_cov90_pct": round(float(np.mean(np.abs(yt_c - rp_c) <= q90_37) * 100.0), 1),
            })
        city_df = pd.DataFrame(city_rows).sort_values(["HR_Pos", "N"], ascending=[False, False])
        city_df.to_csv(OUT_DIR / f"v37_city_wise_{sname}.csv", index=False)
        report[f"city_breakdown_{sname}"] = city_df.to_dict(orient="records")

        # Season-wise breakdown
        seasons = pd.to_datetime(sdf["Date"]).dt.month.map(season_from_month).to_numpy()
        seas_rows = []
        for s_lbl in ("Winter", "Post-Monsoon", "Summer", "Monsoon"):
            ix = np.where(seasons == s_lbl)[0]
            if len(ix) == 0:
                continue
            rm_s = regression_metrics(yt[ix], p37["r_pred"][ix], yp[ix])
            seas_rows.append({
                "season": s_lbl, "N": int(len(ix)), "HR_Pos": int(yh[ix].sum()),
                "v33_rec": round(recall_score(yh[ix], b33_bin[ix], zero_division=0) * 100, 1) if yh[ix].sum() > 0 else None,
                "v37_prec": round(precision_score(yh[ix], b37_bin[ix], zero_division=0) * 100, 1) if b37_bin[ix].sum() > 0 else 100.0,
                "v37_rec": round(recall_score(yh[ix], b37_bin[ix], zero_division=0) * 100, 1) if yh[ix].sum() > 0 else None,
                "v37_r2": rm_s["r2"], "v37_rmse": rm_s["rmse"],
            })
        report[f"season_breakdown_{sname}"] = seas_rows

    # Genuine Deployed-Ensemble TreeSHAP Attribution across representative Test All rows
    print("Computing genuine Deployed V3.7 Ensemble TreeSHAP attribution...", flush=True)
    sdf_t, p33_t, p37_t = preds_cache["test_all_2025_2026"]
    shap_sample = sdf_t.sample(n=min(600, len(sdf_t)), random_state=37).reset_index(drop=True)
    X_sh = shap_sample[feats_37]
    sw_coef = bundle["reg_stack"].coef_
    w_tot = max(float(sw_coef[0] + sw_coef[1]), 1e-8)
    w_sh_hgb, w_sh_cb = float(sw_coef[0] / w_tot), float(sw_coef[1] / w_tot)
    exp_hgb = shap.TreeExplainer(bundle["reg_hgb"])
    exp_cb = shap.TreeExplainer(bundle["reg_cb"])
    sv_hgb = np.asarray(exp_hgb.shap_values(X_sh))
    sv_cb = np.asarray(exp_cb.shap_values(X_sh))
    sv_ens = w_sh_hgb * sv_hgb + w_sh_cb * sv_cb
    base_ens = w_sh_hgb * float(np.atleast_1d(exp_hgb.expected_value)[0]) + w_sh_cb * float(np.atleast_1d(exp_cb.expected_value)[0])
    recon_ens = base_ens + sv_ens.sum(axis=1)
    true_comb = w_sh_hgb * bundle["reg_hgb"].predict(X_sh) + w_sh_cb * bundle["reg_cb"].predict(X_sh)
    shap_add_err = float(np.max(np.abs(recon_ens - true_comb)))
    mean_abs_sv = np.mean(np.abs(sv_ens), axis=0)
    shap_top20 = [
        {"feature": feats_37[i], "mean_abs_shap": round(float(mean_abs_sv[i]), 4)}
        for i in np.argsort(-mean_abs_sv)[:20]
    ]
    report["shap_deployed_audit"] = {
        "weights": {"reg_hgb": round(w_sh_hgb, 4), "reg_cb": round(w_sh_cb, 4)},
        "sample_rows": int(len(shap_sample)),
        "max_additivity_error_aqi": round(shap_add_err, 6),
        "top_20_features": shap_top20,
    }

    # Plots
    sdf_v, p33_v, p37_v = preds_cache["val_cal_ext_2024"]
    u12b_p = None
    if "unseen12b_cpcb_2025_2026" in preds_cache:
        su, pu33, pu37 = preds_cache["unseen12b_cpcb_2025_2026"]
        u12b_p = ((su["Tomorrow_Risk_Tier"].astype(int).to_numpy() == 2).astype(int), pu33["p_gen"], pu37["p_gen"])
    _make_figures(
        ((sdf_v["Tomorrow_Risk_Tier"].astype(int).to_numpy() == 2).astype(int), p33_v["p_gen"], p37_v["p_gen"]),
        ((sdf_t["Tomorrow_Risk_Tier"].astype(int).to_numpy() == 2).astype(int), p33_t["p_gen"], p37_t["p_gen"], sdf_t["Tomorrow_AQI"].to_numpy(float), p37_t["r_pred"]),
        u12b_p,
        shap_top20[:15],
    )

    # Promotion Gate against Preserved V3.3 (Task 10!)
    t_res = report["splits"]["test_all_2025_2026"]
    u_res = report["splits"].get("unseen12b_cpcb_2025_2026", {})
    r37_ta = t_res["V3.7_2300_Frozen_P85"]
    r33_ta = t_res["V3.3_2300_Preserved"]
    promoted = (
        r37_ta["general"]["hr_precision"] >= 85.0
        and r37_ta["general"]["hr_recall"] > r33_ta["general"]["hr_recall"]
        and r37_ta["general"]["macro_f1"] > r33_ta["general"]["macro_f1"]
        and r37_ta["r2"] > r33_ta["r2"]
        and (
            not u_res
            or (
                u_res["V3.7_2300_Frozen_P85"]["general"]["hr_precision"] >= 85.0
                and u_res["V3.7_2300_Frozen_P85"]["general"]["hr_recall"] >= u_res["V3.3_2300_Preserved"]["general"]["hr_recall"]
            )
        )
    )
    report["promote_v37"] = bool(promoted)
    report["elapsed_sec"] = round(time.time() - t0, 2)
    (OUT_DIR / "v37_evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nSaved {OUT_DIR / 'v37_evaluation_report.json'} in {report['elapsed_sec']}s | promote_v37={promoted}", flush=True)
    for sname, _ in splits:
        sr = report["splits"][sname]
        r3 = sr["V3.3_2300_Preserved"]
        r7 = sr["V3.7_2300_Frozen_P85"]
        r7_90 = sr["V3.7_2300_Frozen_P90"]
        print(
            f"[{sname} N={r7['N']} HR={r7['HR_Pos']} (SpkHR={r7['Spike_HR_Pos']})]\n"
            f"  V3.3 Preserved (t=0.40) : R2={r3['r2']:.4f} RMSE={r3['rmse']:.2f} MAE={r3['mae']:.2f} Acc={r3['general']['accuracy']:.2f}% BalAcc={r3['general']['balanced_accuracy']:.2f}% MacroF1={r3['general']['macro_f1']:.2f}% Prec={r3['general']['hr_precision']:.2f}% Rec={r3['general']['hr_recall']:.2f}% SpkRec={r3['general']['sudden_spike_hr_recall']}% PRAUC={r3['general']['pr_auc']:.4f} SensR={r3['sensitive']['hr_recall']:.2f}%\n"
            f"  V3.7 Frozen-P85         : R2={r7['r2']:.4f} RMSE={r7['rmse']:.2f} MAE={r7['mae']:.2f} Acc={r7['general']['accuracy']:.2f}% BalAcc={r7['general']['balanced_accuracy']:.2f}% MacroF1={r7['general']['macro_f1']:.2f}% Prec={r7['general']['hr_precision']:.2f}% Rec={r7['general']['hr_recall']:.2f}% SpkRec={r7['general']['sudden_spike_hr_recall']}% PRAUC={r7['general']['pr_auc']:.4f} SensR={r7['sensitive']['hr_recall']:.2f}%\n"
            f"  V3.7 Frozen-P90         : R2={r7_90['r2']:.4f} RMSE={r7_90['rmse']:.2f} MAE={r7_90['mae']:.2f} Acc={r7_90['general']['accuracy']:.2f}% BalAcc={r7_90['general']['balanced_accuracy']:.2f}% MacroF1={r7_90['general']['macro_f1']:.2f}% Prec={r7_90['general']['hr_precision']:.2f}% Rec={r7_90['general']['hr_recall']:.2f}% SpkRec={r7_90['general']['sudden_spike_hr_recall']}% PRAUC={r7_90['general']['pr_auc']:.4f} SensR={r7_90['sensitive']['hr_recall']:.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
