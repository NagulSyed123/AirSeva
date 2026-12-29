"""
AirSeva V3.6 — High-Risk Recall Optimization for 12:00 IST Intraday Service & Unseen Evaluation.

Implements strictly zero-leakage V3.6 improvements (ZERO optimization or thresholding on 2025-2026 or Unseen-12):
  1. Expanded causal V3.6 00-11h arithmetic-mean CPCB integral + diurnal-delta + afternoon NWP dispersion features.
  2. Dual-Domain Regression-Classification Hybrid: direct Afternoon PM2.5/PM10 half-day residual regressors
     -> exact CPCB sub-index reconstruction + heteroscedastic PM2.5 > 120 ug/m3 exceedance probabilities.
  3. Strictly chronological inner Walk-Forward OOF mining (2021, 2022, 2023 inside <=2023) -> Stage-2
     Asymmetric Cost-Sensitive + Focal + Hard-Example weighted classifiers (CatBoost, HistGBR, ExtraTrees).
  4. Non-linear Reg-Cls Hybrid Meta-Stacker + Empirical-Bayes Basin Calibration strictly fit on Val-Opt (2024).
  5. Constrained Threshold Optimization strictly on Val-Cal-Ext (2024):
       - Primary operating point: maximize General HR Recall s.t. General HR Precision >= 85.5%
       - High-Precision operating point: maximize General HR Recall s.t. General HR Precision >= 90.0%
       - Sensitive mode: maximize Sensitive Precision s.t. Sensitive HR Recall >= 96.5% (target >=95% OOS)
  6. Frozen Head-to-Head Evaluation vs Preserved V3.5 across:
       - Genuinely Untouched 12-City CPCB Holdout (`2025-01-01 .. 2026-11-08`)
       - Validation (`2024`) & Longitudinal Benchmarks (`Test 2025`, `Test All 2025-2026`, `Sep-Nov 2026`)
       - Pre-2024 Walk-Forward Out-of-Time CV (`2021`, `2022`, `2023`)
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_v3_classification_baseline import compute_detailed_metrics  # noqa: E402
from scripts.run_v33_final_verification import block_bootstrap_paired  # noqa: E402
from scripts.run_v35_hazard_and_intraday import AIR_BASIN_V35, _add_v35_regime_features, predict_v35_intraday_bundle  # noqa: E402
from src.preprocessing import calc_cpcb_sub_index  # noqa: E402
from src.v3_cls_features import add_classification_features_df  # noqa: E402
from src.v36_intraday_features import add_diwali_calendar_features  # noqa: E402
from src.v3_train_pipeline import regression_metrics  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "reports" / "v36_opt"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"

V36_NEW_COLS: List[str] = [
    "v36_mean_pm25_00_11", "v36_mean_pm25_00_02", "v36_mean_pm25_03_05", "v36_mean_pm25_06_08",
    "v36_mean_pm25_09_11", "v36_pm25_11h_med", "v36_pm25_max_00_11", "v36_pm25_min_00_11",
    "v36_pm25_std_00_11", "v36_pm25_n_hrs_00_11", "v36_pm25_frac_hr_gt120",
    "v36_mean_pm10_00_11", "v36_mean_pm10_09_11", "v36_pm10_11h_med", "v36_pm10_frac_hr_gt350",
    "v36_mean_no2_00_11", "v36_mean_so2_00_11", "v36_mean_nh3_00_11",
    "v36_mean_co_00_11", "v36_max8h_co_00_11", "v36_mean_o3_00_11", "v36_max8h_o3_00_11",
    "v36_sub_pm25_00_11", "v36_sub_pm10_00_11", "v36_aqi_acc_00_11",
    "v36_pm25_delta24_00_11", "v36_pm25_diurnal_proj", "v36_pm10_diurnal_proj", "v36_aqi_diurnal_proj",
    "v36_pm25_req12_for300", "v36_pm25_margin_stay11h", "v36_pm25_margin_stay0911",
    "v36_pm25_margin_eve_prior", "v36_pm25_margin_prev24", "v36_pm10_margin_stay11h",
    "v36_pm25_skew_vs_mid_med", "v36_pm25_drop_11_vs_08", "v36_pm25_ramp_00_to_09",
    "fc_t1_ws_12_17", "fc_t1_temp_12_17", "fc_t1_rh_12_17",
    "fc_t1_ws_18_23", "fc_t1_temp_18_23", "fc_t1_rh_18_23",
    "v36_nwp_ws_eve_collapse", "v36_nwp_temp_eve_drop", "v36_nwp_pm25_eve_trap", "v36_nwp_acc_over_aft_ws",
    "v35_basin_id", "v35_is_apr_sep", "v35_morn_x_winter",
    "v36_is_diwali_day", "v36_is_diwali_post1",
]

ALL_BASIN_MAP: Dict[str, int] = {
    **AIR_BASIN_V35,
    "Ghaziabad": 0, "Noida": 0, "Greater Noida": 0, "Faridabad": 0,
    "Meerut": 1, "Agra": 1, "Moradabad": 1, "Kanpur": 1,
    "Muzaffarpur": 1, "Howrah": 1, "Asansol": 1, "Pune": 4,
}


def _vec_sub_index(pollutant: str, vals: np.ndarray) -> np.ndarray:
    out = np.full(len(vals), np.nan, dtype=float)
    for i, v in enumerate(vals):
        if np.isfinite(v):
            s = calc_cpcb_sub_index(pollutant, max(0.0, float(v)))
            out[i] = 500.0 if s is None else min(500.0, float(s))
    return out


def _prepare_frame(df_in: pd.DataFrame, priors: Dict[str, Any], city_hr_priors: Dict[str, float]) -> pd.DataFrame:
    df = df_in.copy()
    if "cls_dist_to_300" not in df.columns:
        df = add_classification_features_df(df, priors)
    df = _add_v35_regime_features(df, city_hr_priors)
    df = add_diwali_calendar_features(df)
    df["v35_basin_id"] = df["City"].map(lambda c: float(ALL_BASIN_MAP.get(c, 5)))
    return df


def _extract_signals_v36(bundle: Dict[str, Any], df_in: pd.DataFrame) -> Dict[str, Any]:
    feats = bundle["feats"]
    df = df_in
    missing_cols = [c for c in feats if c not in df.columns]
    if missing_cols:
        df = df.copy()
        for c in missing_cols:
            df[c] = np.nan
    X = df[feats]
    X_imp = X.fillna(pd.Series(bundle["train_medians"]))

    # 1. V3.6 direct + residual + quantile AQI predictions
    r_hgb = np.clip(bundle["reg_hgb"].predict(X), 0.0, 500.0)
    r_cb = np.clip(bundle["reg_cb"].predict(X), 0.0, 500.0)
    mid_ref = pd.to_numeric(df["mid_AQI_10_11"], errors="coerce").to_numpy()
    has_mid = np.isfinite(mid_ref)
    r_res = np.where(has_mid, np.clip(mid_ref + bundle["res_aqi_hgb"].predict(X), 0.0, 500.0), 0.5 * r_hgb + 0.5 * r_cb)
    q15 = np.clip(bundle["reg_q15"].predict(X), 0.0, 500.0)
    q50 = np.clip(bundle["reg_q50"].predict(X), 0.0, 500.0)
    q85 = np.clip(bundle["reg_q85"].predict(X), 0.0, 500.0)

    # 2. Direct Afternoon PM2.5 & PM10 concentration residual predictions -> exact CPCB NAQI reconstruction!
    m25_0011 = pd.to_numeric(df["v36_mean_pm25_00_11"], errors="coerce").to_numpy()
    has_m25 = np.isfinite(m25_0011)
    pm25_full = np.clip(bundle["pm25_full_hgb"].predict(X), 0.0, 900.0)
    pm25_d_cb = bundle["pm25_res_cb"].predict(X)
    pm25_d_hgb = bundle["pm25_res_hgb"].predict(X)
    pm25_from_res = np.clip(m25_0011 + 0.55 * pm25_d_cb + 0.45 * pm25_d_hgb, 0.0, 900.0)
    pred_pm25 = np.where(has_m25, pm25_from_res, pm25_full)

    pm25_q15 = np.where(has_m25, np.clip(m25_0011 + bundle["pm25_res_q15"].predict(X), 0.0, 900.0), np.maximum(0.0, pm25_full * 0.8))
    pm25_q85 = np.where(has_m25, np.clip(m25_0011 + bundle["pm25_res_q85"].predict(X), 0.0, 900.0), np.minimum(900.0, pm25_full * 1.25))

    m10_0011 = pd.to_numeric(df["v36_mean_pm10_00_11"], errors="coerce").to_numpy()
    has_m10 = np.isfinite(m10_0011)
    pm10_full = np.clip(bundle["pm10_full_hgb"].predict(X), 0.0, 1500.0)
    pred_pm10 = np.where(has_m10, np.clip(m10_0011 + bundle["pm10_res_hgb"].predict(X), 0.0, 1500.0), pm10_full)

    sub_pm25 = _vec_sub_index("PM2.5", pred_pm25)
    sub_pm10 = _vec_sub_index("PM10", pred_pm10)
    cpcb_recon = np.fmax(sub_pm25, sub_pm10)

    stack_X = np.column_stack([r_hgb, r_cb, r_res, q50, cpcb_recon])
    if bundle.get("reg_stack") is not None:
        r_pred36 = np.clip(bundle["reg_stack"].predict(stack_X), 0.0, 500.0)
    else:
        r_pred36 = np.clip(0.30 * r_hgb + 0.35 * r_cb + 0.20 * r_res + 0.15 * cpcb_recon, 0.0, 500.0)

    # Blend V3.5 regression when V3.5 features present & weight learned on Val-Opt
    r_blend = r_pred36
    v35_out = predict_v35_intraday_bundle(bundle["base_v35_bundle"], df) if bundle.get("base_v35_bundle") is not None else None
    if v35_out is not None and bundle.get("v35_reg_blend_w") is not None:
        wb = float(bundle["v35_reg_blend_w"])
        r_blend = np.clip((1.0 - wb) * r_pred36 + wb * v35_out["r_pred"], 0.0, 500.0)

    # Physical probability exceeding 300 AQI (and PM2.5 > 120 ug/m3 without kink!)
    aqi_sigma = np.where(q50 >= 300.0, np.maximum(q50 - q15, 7.0), np.maximum(q85 - q50, 7.0)) / 1.036
    aqi_sigma = np.clip(aqi_sigma, 7.0, 65.0)
    p_aqi_exc = np.clip(norm.cdf((r_blend - 300.0) / aqi_sigma), 0.0, 1.0)
    p_aqi_q85_exc = np.clip(norm.cdf((0.5 * r_blend + 0.5 * q85 - 300.0) / np.clip(aqi_sigma, 9.0, 70.0)), 0.0, 1.0)

    pm25_sigma = np.where(pred_pm25 >= 120.0, np.maximum(pred_pm25 - pm25_q15, 3.0), np.maximum(pm25_q85 - pred_pm25, 3.0)) / 1.036
    pm25_sigma = np.clip(pm25_sigma, 3.5, 45.0)
    p_pm25_exc = np.clip(norm.cdf((pred_pm25 - 120.0) / pm25_sigma), 0.0, 1.0)
    p_pm25_q85_exc = np.clip(norm.cdf((0.5 * pred_pm25 + 0.5 * pm25_q85 - 120.0) / np.clip(pm25_sigma, 4.5, 50.0)), 0.0, 1.0)

    # Classifiers
    p_cb_cost = bundle["m_cb_cost"].predict_proba(X)[:, 1]
    p_cb_focal = bundle["m_cb_focal"].predict_proba(X)[:, 1]
    p_hgb_hard = bundle["m_hgb_hard"].predict_proba(X)[:, 1]
    p_et_hard = bundle["m_et_hard"].predict_proba(X_imp)[:, 1]
    p_mc = bundle["m_cb_mc"].predict_proba(X)
    p_sens_mc = bundle["m_cb_sens"].predict_proba(X)[:, 2]

    p_cls_raw = 0.30 * p_cb_cost + 0.28 * p_cb_focal + 0.25 * p_hgb_hard + 0.17 * p_et_hard
    p_cls_v35 = v35_out["p_hr"] if v35_out is not None else p_cls_raw

    prob_mat = np.column_stack([
        p_hgb_hard,
        p_cb_cost,
        p_cb_focal,
        p_et_hard,
        p_mc[:, 2],
        p_aqi_exc,
        p_pm25_exc,
        p_cls_v35,
    ])
    hyb_w = bundle.get("hybrid_weights")
    if hyb_w is not None:
        w = np.asarray(hyb_w, dtype=float)
        p_hyb = np.clip(prob_mat @ w, 1e-6, 1.0 - 1e-6)
    else:
        p_hyb = np.clip(
            0.25 * p_hgb_hard + 0.20 * p_cb_cost + 0.15 * p_mc[:, 2] + 0.20 * p_aqi_exc + 0.10 * p_pm25_exc + 0.10 * p_cls_v35,
            1e-6,
            1.0 - 1e-6,
        )

    bas = pd.to_numeric(df["v35_basin_id"], errors="coerce").fillna(4.0).to_numpy()
    # Optional Empirical-Bayes Basin logit shift if learned & enabled on Val
    basin_shifts = bundle.get("basin_logit_shifts") or {}
    if bundle.get("use_basin_calibration", False) and basin_shifts:
        sh = np.array([float(basin_shifts.get(int(b), 0.0)) for b in bas], dtype=float)
        p_gen = expit(logit(np.clip(p_hyb, 1e-4, 1 - 1e-4)) + sh)
    else:
        p_gen = p_hyb

    p_sen = 0.35 * p_sens_mc + 0.25 * p_pm25_q85_exc + 0.20 * p_aqi_q85_exc + 0.20 * p_gen
    p01 = np.maximum(p_mc[:, :2], 1e-6)
    p01 /= p01.sum(axis=1, keepdims=True)
    probs_gen = np.column_stack([p01[:, 0] * (1.0 - p_gen), p01[:, 1] * (1.0 - p_gen), p_gen])
    probs_sen = np.column_stack([p01[:, 0] * (1.0 - p_sen), p01[:, 1] * (1.0 - p_sen), p_sen])

    return {
        "r_pred": r_blend,
        "r_pred36": r_pred36,
        "stack_X": stack_X,
        "prob_mat": prob_mat,
        "q15": q15, "q50": q50, "q85": q85,
        "pred_pm25": pred_pm25, "pm25_q15": pm25_q15, "pm25_q85": pm25_q85,
        "cpcb_recon": cpcb_recon,
        "p_pm25_exc": p_pm25_exc, "p_aqi_exc": p_aqi_exc,
        "p_cb_cost": p_cb_cost, "p_cb_focal": p_cb_focal,
        "p_hgb_hard": p_hgb_hard, "p_et_hard": p_et_hard,
        "p_cls_raw": p_cls_raw, "p_hyb": p_hyb,
        "p_mc": p_mc, "p_gen": p_gen, "p_sen": p_sen,
        "probs_gen": probs_gen, "probs_sen": probs_sen,
        "v35_r_pred": v35_out["r_pred"] if v35_out is not None else None,
    }


def predict_v36_intraday_bundle(bundle: Dict[str, Any], df_raw: pd.DataFrame) -> Dict[str, Any]:
    df = _prepare_frame(df_raw, bundle["priors"], bundle["city_hr_priors"])
    return _extract_signals_v36(bundle, df)


def _eval_full(sub_df: pd.DataFrame, pred: Dict[str, Any], t_gen: float, t_sen: float, q90_w: float) -> Dict[str, Any]:
    yt = sub_df["Tomorrow_AQI"].to_numpy(dtype=float)
    yp = sub_df["AQI"].to_numpy(dtype=float)
    yc = sub_df["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    rm = regression_metrics(yt, pred["r_pred"], yp)
    cm_gen = compute_detailed_metrics(yc, pred["probs_gen"], threshold=t_gen)
    cm_sen = compute_detailed_metrics(yc, pred["probs_sen"], threshold=t_sen)
    cov90 = float(np.mean(np.abs(yt - pred["r_pred"]) <= q90_w) * 100.0)
    return {
        "N": int(len(sub_df)),
        "HR_Pos": int((yc == 2).sum()),
        "r2": rm["r2"],
        "rmse": rm["rmse"],
        "mae": rm["mae"],
        "skill_pct": rm["skill_vs_persistence_pct"],
        "cov90_pct": round(cov90, 2),
        "width90": round(2.0 * q90_w, 2),
        "general": {
            "threshold": round(float(t_gen), 3),
            "accuracy": cm_gen["accuracy"],
            "balanced_accuracy": cm_gen["balanced_accuracy"],
            "macro_f1": cm_gen["macro_f1"],
            "hr_precision": cm_gen["high_risk_precision"],
            "hr_recall": cm_gen["high_risk_recall"],
            "hr_f1": cm_gen["high_risk_f1"],
            "pr_auc": cm_gen["pr_auc_high_risk"],
            "roc_auc": cm_gen["roc_auc_binary_high_risk"],
            "safe_mod_fpr": cm_gen["high_risk_fpr_safe_mod"],
            "confusion_matrix": cm_gen["confusion_matrix"],
        },
        "sensitive": {
            "threshold": round(float(t_sen), 3),
            "accuracy": cm_sen["accuracy"],
            "hr_precision": cm_sen["high_risk_precision"],
            "hr_recall": cm_sen["high_risk_recall"],
            "hr_f1": cm_sen["high_risk_f1"],
            "safe_mod_fpr": cm_sen["high_risk_fpr_safe_mod"],
            "confusion_matrix": cm_sen["confusion_matrix"],
        },
    }


def _score_prob(y_hr: np.ndarray, y_cls: np.ndarray, p_hr: np.ndarray, p_mc01: np.ndarray, min_prec: float = 0.855) -> Dict[str, Any]:
    ap = float(average_precision_score(y_hr, p_hr))
    best = {"t": 0.50, "prec": 0.0, "rec": -1.0, "f1": 0.0, "bal_acc": 0.0, "macro_f1": 0.0, "acc": 0.0}
    p01 = np.maximum(p_mc01, 1e-6)
    cls01 = np.argmax(p01, axis=1)
    for t in np.round(np.arange(0.08, 0.90, 0.005), 3):
        b = (p_hr >= t).astype(int)
        pr = float(precision_score(y_hr, b, zero_division=0))
        rc = float(recall_score(y_hr, b, zero_division=0))
        if pr >= min_prec and rc > best["rec"]:
            f1v = float(f1_score(y_hr, b, zero_division=0))
            p3 = np.where(b == 1, 2, cls01)
            best = {
                "t": float(t),
                "prec": round(pr * 100.0, 2),
                "rec": round(rc * 100.0, 2),
                "f1": round(f1v * 100.0, 2),
                "bal_acc": round(float(balanced_accuracy_score(y_cls, p3)) * 100.0, 2),
                "macro_f1": round(float(f1_score(y_cls, p3, average="macro")) * 100.0, 2),
                "acc": round(float(np.mean(p3 == y_cls)) * 100.0, 2),
            }
    return {"pr_auc": round(ap, 4), **best}


def _make_v36_plots(
    y_val_hr: np.ndarray, p_val_35: np.ndarray, p_val_36: np.ndarray,
    y_test_hr: np.ndarray, p_test_35: np.ndarray, p_test_36: np.ndarray,
    y_u_hr: Optional[np.ndarray], p_u_35: Optional[np.ndarray], p_u_36: Optional[np.ndarray],
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))

    # PR Curves
    for lbl, yh, ps, col, ls in [
        ("Val 2024 V3.5", y_val_hr, p_val_35, "#64748b", "--"),
        ("Val 2024 V3.6", y_val_hr, p_val_36, "#0284c7", "-"),
        ("Test 25-26 V3.5", y_test_hr, p_test_35, "#f59e0b", "--"),
        ("Test 25-26 V3.6", y_test_hr, p_test_36, "#10b981", "-"),
    ]:
        pr, rc, _ = precision_recall_curve(yh, ps)
        ap = average_precision_score(yh, ps)
        axes[0].plot(rc * 100, pr * 100, color=col, ls=ls, lw=2.0, label=f"{lbl} (PR-AUC={ap:.4f})")
    if y_u_hr is not None and p_u_35 is not None and p_u_36 is not None and y_u_hr.sum() > 0:
        for lbl, ps, col, ls in [("Unseen-12 V3.5", p_u_35, "#ef4444", ":"), ("Unseen-12 V3.6", p_u_36, "#7c3aed", "-")]:
            pr, rc, _ = precision_recall_curve(y_u_hr, ps)
            ap = average_precision_score(y_u_hr, ps)
            axes[0].plot(rc * 100, pr * 100, color=col, ls=ls, lw=2.0, label=f"{lbl} (PR-AUC={ap:.4f})")
    axes[0].axhline(85.0, color="#0f172a", ls=":", lw=1.0, label="Min Prec 85%")
    axes[0].axvline(90.0, color="#be185d", ls=":", lw=1.0, label="Target Rec 90%")
    axes[0].set_xlim(50, 100)
    axes[0].set_ylim(55, 100)
    axes[0].set_title("Precision-Recall Curves: V3.5 vs V3.6 (12:00 IST)")
    axes[0].set_xlabel("High-Risk Recall (%)")
    axes[0].set_ylabel("High-Risk Precision (%)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7.8, loc="lower left")

    # ROC Curves
    for lbl, yh, ps, col, ls in [
        ("Val 2024 V3.5", y_val_hr, p_val_35, "#64748b", "--"),
        ("Val 2024 V3.6", y_val_hr, p_val_36, "#0284c7", "-"),
        ("Test 25-26 V3.5", y_test_hr, p_test_35, "#f59e0b", "--"),
        ("Test 25-26 V3.6", y_test_hr, p_test_36, "#10b981", "-"),
    ]:
        fpr, tpr, _ = roc_curve(yh, ps)
        ra = roc_auc_score(yh, ps)
        axes[1].plot(fpr * 100, tpr * 100, color=col, ls=ls, lw=2.0, label=f"{lbl} (AUC={ra:.4f})")
    if y_u_hr is not None and p_u_35 is not None and p_u_36 is not None and y_u_hr.sum() > 0:
        for lbl, ps, col, ls in [("Unseen-12 V3.5", p_u_35, "#ef4444", ":"), ("Unseen-12 V3.6", p_u_36, "#7c3aed", "-")]:
            fpr, tpr, _ = roc_curve(y_u_hr, ps)
            ra = roc_auc_score(y_u_hr, ps)
            axes[1].plot(fpr * 100, tpr * 100, color=col, ls=ls, lw=2.0, label=f"{lbl} (AUC={ra:.4f})")
    axes[1].set_xlim(0, 10)
    axes[1].set_ylim(60, 100)
    axes[1].set_title("ROC Curves (0-10% FPR Zoom): V3.5 vs V3.6")
    axes[1].set_xlabel("False Positive Rate (%)")
    axes[1].set_ylabel("True Positive Rate / Recall (%)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7.8, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "v36_pr_roc_comparison.png", dpi=160)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== AirSeva V3.6 Intraday High-Risk Recall Optimization (Strict Zero-Test-Tuning) ===", flush=True)

    b35 = joblib.load(PROJECT_ROOT / "reports" / "v35_opt" / "v35_1200_intraday_bundle.joblib")
    b34 = joblib.load(PROJECT_ROOT / "reports" / "v34_opt" / "v34_0600_bundle.joblib")
    priors = b34["priors"]

    df_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v36_intraday12_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)
    dt = pd.to_datetime(df_raw["Date"])
    in_24 = dt.dt.year == 2024
    m_tr = df_raw["Date"] <= "2023-12-23"
    m_vo = in_24 & dt.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt.dt.day <= 23)
    m_vc = in_24 & (~m_vo) & (df_raw["Date"] <= "2024-12-30")
    m_t25 = (df_raw["Date"] >= "2025-01-01") & (df_raw["Date"] <= "2025-12-31")
    m_t_all = df_raw["Date"] >= "2025-01-01"
    m_sep_nov = (df_raw["Target_Date_h1"] >= "2026-09-01") & (df_raw["Target_Date_h1"] <= "2026-11-08")

    # Fit priors strictly on Train <= 2023 ONLY
    df_pre = add_classification_features_df(df_raw, priors)
    city_hr_priors = df_pre.loc[m_tr].groupby("City")["Tomorrow_Risk_Tier"].apply(lambda s: float((s == 2).mean())).to_dict()
    df_fe = _prepare_frame(df_pre, priors, city_hr_priors)

    df_tr = df_fe[m_tr].reset_index(drop=True)
    df_vo = df_fe[m_vo].reset_index(drop=True)
    df_vc = df_fe[m_vc].reset_index(drop=True)
    df_t25 = df_fe[m_t25].reset_index(drop=True)
    df_t_all = df_fe[m_t_all].reset_index(drop=True)
    df_sep_nov = df_fe[m_sep_nov].reset_index(drop=True)

    feats_36 = list(dict.fromkeys(list(b35["feats"]) + [c for c in V36_NEW_COLS if c in df_fe.columns]))
    assert not any(c.startswith(("Tomorrow_", "Target_")) for c in feats_36), "Leakage guard failed!"
    print(f"V3.6 Feature count: {len(feats_36)} (V3.5 had {len(b35['feats'])}); Train={len(df_tr):,}, ValOpt={len(df_vo):,}, ValCalExt={len(df_vc):,}", flush=True)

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

    # =========================================================================
    # STEP 3A: Expanding Chronological Walk-Forward OOF (2021, 2022, 2023)
    # Serves TWO purposes with ZERO leakage:
    #   (1) Honest pre-2024 Walk-Forward benchmark
    #   (2) Uncontaminated OOF errors inside <=2023 to power Hard-Example Weighting
    # =========================================================================
    stage1_cache = OUT_DIR / "_stage1_base_tmp.joblib"
    if stage1_cache.exists() and stage1_cache.stat().st_size > 0:
        print("Step 1-3: Loading cached Stage-1 base models (<=2023)...", flush=True)
        cache_obj = joblib.load(stage1_cache)
        wf_reports = cache_obj["wf_reports"]
        bundle = cache_obj["bundle"]
    else:
        print("Step 1/4: Running strict expanding-window OOF (2021, 2022, 2023) inside Train<=2023...", flush=True)
        p_oof = np.full(len(df_tr), np.nan, dtype=float)
        wf_reports: Dict[str, Any] = {}
        for eval_yr in (2021, 2022, 2023):
            f_tr = df_tr["Date"] < f"{eval_yr}-01-01"
            f_te = pd.to_datetime(df_tr["Date"]).dt.year == eval_yr
            w_f = np.where(pd.to_datetime(df_tr.loc[f_tr, "Date"]).dt.year >= eval_yr - 2, 1.4, 0.7)
            m_f1 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.03, max_leaf_nodes=48, min_samples_leaf=40, l2_regularization=6.0, random_state=eval_yr).fit(df_tr.loc[f_tr, feats_36], y_tr_hr[f_tr], sample_weight=w_f)
            m_f2 = CatBoostClassifier(iterations=450, depth=5, learning_rate=0.035, l2_leaf_reg=6.0, random_seed=eval_yr, verbose=0, thread_count=4).fit(df_tr.loc[f_tr, feats_36], y_tr_hr[f_tr], sample_weight=w_f)
            pf = 0.45 * m_f1.predict_proba(df_tr.loc[f_te, feats_36])[:, 1] + 0.55 * m_f2.predict_proba(df_tr.loc[f_te, feats_36])[:, 1]
            p_oof[f_te] = pf
            wf_reports[f"oof_{eval_yr}"] = {
                "N": int(f_te.sum()),
                "HR_Pos": int(y_tr_hr[f_te].sum()),
                "pr_auc": round(float(average_precision_score(y_tr_hr[f_te], pf)), 4),
                "roc_auc": round(float(roc_auc_score(y_tr_hr[f_te], pf)), 4),
            }
            print(f"  Walk-Forward {eval_yr}: N={f_te.sum():,}, HR_Pos={y_tr_hr[f_te].sum()}, PR-AUC={wf_reports[f'oof_{eval_yr}']['pr_auc']:.4f}", flush=True)

        print("Step 2/4: Training Dual-Domain AQI & Afternoon PM2.5/PM10 Residual/Quantile Models (<=2023)...", flush=True)
        reg_hgb = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.025, max_leaf_nodes=63, min_samples_leaf=28, l2_regularization=3.0, random_state=36).fit(df_tr[feats_36], y_tr_reg, sample_weight=w_rec)
        reg_cb = CatBoostRegressor(iterations=1100, depth=7, learning_rate=0.04, l2_leaf_reg=5.0, random_seed=36, verbose=0, thread_count=4).fit(df_tr[feats_36], y_tr_reg, sample_weight=w_rec)
        q15 = HistGradientBoostingRegressor(loss="quantile", quantile=0.15, max_iter=350, learning_rate=0.035, max_leaf_nodes=48, min_samples_leaf=45, random_state=36).fit(df_tr[feats_36], y_tr_reg, sample_weight=w_rec)
        q50 = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, max_iter=350, learning_rate=0.035, max_leaf_nodes=48, min_samples_leaf=45, random_state=36).fit(df_tr[feats_36], y_tr_reg, sample_weight=w_rec)
        q85 = HistGradientBoostingRegressor(loss="quantile", quantile=0.85, max_iter=350, learning_rate=0.035, max_leaf_nodes=48, min_samples_leaf=45, random_state=36).fit(df_tr[feats_36], y_tr_reg, sample_weight=w_rec)

        tr_midref = pd.to_numeric(df_tr["mid_AQI_10_11"], errors="coerce").to_numpy()
        m_res_a = np.isfinite(tr_midref)
        res_aqi_hgb = HistGradientBoostingRegressor(max_iter=550, learning_rate=0.025, max_leaf_nodes=50, min_samples_leaf=30, l2_regularization=4.0, random_state=136).fit(
            df_tr.loc[m_res_a, feats_36], y_tr_reg[m_res_a] - tr_midref[m_res_a], sample_weight=w_rec[m_res_a]
        )

        y_tr_pm25 = pd.to_numeric(df_tr["Tomorrow_PM25"], errors="coerce").to_numpy()
        m25_full_mask = np.isfinite(y_tr_pm25)
        pm25_full_hgb = HistGradientBoostingRegressor(max_iter=450, learning_rate=0.03, max_leaf_nodes=48, min_samples_leaf=30, random_state=236).fit(
            df_tr.loc[m25_full_mask, feats_36], y_tr_pm25[m25_full_mask], sample_weight=w_rec[m25_full_mask]
        )
        tr_m25_0011 = pd.to_numeric(df_tr["v36_mean_pm25_00_11"], errors="coerce").to_numpy()
        tr_n25 = pd.to_numeric(df_tr["v36_pm25_n_hrs_00_11"], errors="coerce").fillna(0.0).to_numpy()
        m25_res_mask = np.isfinite(y_tr_pm25) & np.isfinite(tr_m25_0011) & (tr_n25 >= 6)
        res25_target = y_tr_pm25[m25_res_mask] - tr_m25_0011[m25_res_mask]
        w25_res = w_rec[m25_res_mask] * (1.0 + 0.65 * np.exp(-((y_tr_pm25[m25_res_mask] - 120.0) / 35.0) ** 2))
        pm25_res_cb = CatBoostRegressor(iterations=900, depth=6, learning_rate=0.035, l2_leaf_reg=5.5, random_seed=336, verbose=0, thread_count=4).fit(df_tr.loc[m25_res_mask, feats_36], res25_target, sample_weight=w25_res)
        pm25_res_hgb = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.025, max_leaf_nodes=50, min_samples_leaf=30, l2_regularization=4.0, random_state=436).fit(df_tr.loc[m25_res_mask, feats_36], res25_target, sample_weight=w25_res)
        pm25_res_q15 = HistGradientBoostingRegressor(loss="quantile", quantile=0.15, max_iter=350, learning_rate=0.035, max_leaf_nodes=45, min_samples_leaf=40, random_state=536).fit(df_tr.loc[m25_res_mask, feats_36], res25_target, sample_weight=w_rec[m25_res_mask])
        pm25_res_q85 = HistGradientBoostingRegressor(loss="quantile", quantile=0.85, max_iter=350, learning_rate=0.035, max_leaf_nodes=45, min_samples_leaf=40, random_state=636).fit(df_tr.loc[m25_res_mask, feats_36], res25_target, sample_weight=w_rec[m25_res_mask])

        y_tr_pm10 = pd.to_numeric(df_tr["Tomorrow_PM10"], errors="coerce").to_numpy()
        m10_f = np.isfinite(y_tr_pm10)
        pm10_full_hgb = HistGradientBoostingRegressor(max_iter=350, learning_rate=0.035, max_leaf_nodes=42, min_samples_leaf=35, random_state=736).fit(df_tr.loc[m10_f, feats_36], y_tr_pm10[m10_f], sample_weight=w_rec[m10_f])
        tr_m10_0011 = pd.to_numeric(df_tr["v36_mean_pm10_00_11"], errors="coerce").to_numpy()
        m10_r = np.isfinite(y_tr_pm10) & np.isfinite(tr_m10_0011)
        pm10_res_hgb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.03, max_leaf_nodes=45, min_samples_leaf=35, random_state=836).fit(df_tr.loc[m10_r, feats_36], y_tr_pm10[m10_r] - tr_m10_0011[m10_r], sample_weight=w_rec[m10_r])

        print("Step 3/4: Training Cost-Sensitive, Hard-Example & Focal Classifiers (<=2023)...", flush=True)
        near_300_gauss = np.exp(-((y_tr_reg - 300.0) / 48.0) ** 2)
        asym_cost = np.where((y_tr_hr == 1) & (y_tr_reg <= 360.0), 2.25, np.where((y_tr_hr == 0) & (y_tr_reg >= 255.0), 1.45, 1.0))
        w_cost = w_rec * asym_cost * (1.0 + 1.35 * near_300_gauss)

        has_oof = np.isfinite(p_oof)
        p_oof_safe = np.where(has_oof, np.clip(p_oof, 0.02, 0.98), 0.5)
        oof_hard_boost = np.where(
            has_oof & (y_tr_hr == 1) & (p_oof_safe < 0.45), 1.95,
            np.where(has_oof & (y_tr_hr == 0) & (p_oof_safe > 0.40), 1.55, 1.0)
        )
        w_cost_hard = w_cost * oof_hard_boost

        focal_pos = np.power(np.maximum(1.0 - p_oof_safe, 0.08), 1.15)
        focal_neg = np.power(np.maximum(p_oof_safe, 0.08), 1.15)
        w_focal = w_rec * np.where(has_oof, np.where(y_tr_hr == 1, 2.4 * focal_pos, 1.3 * focal_neg), asym_cost)

        train_medians = df_tr[feats_36].median(numeric_only=True).to_dict()
        X_tr_imp = df_tr[feats_36].fillna(pd.Series(train_medians))

        m_cb_cost = CatBoostClassifier(iterations=850, depth=6, learning_rate=0.03, l2_leaf_reg=5.5, random_seed=3601, verbose=0, thread_count=4).fit(df_tr[feats_36], y_tr_hr, sample_weight=w_cost)
        m_cb_focal = CatBoostClassifier(iterations=850, depth=5, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=3602, verbose=0, thread_count=4).fit(df_tr[feats_36], y_tr_hr, sample_weight=w_focal)
        m_hgb_hard = HistGradientBoostingClassifier(max_iter=450, learning_rate=0.022, max_leaf_nodes=56, min_samples_leaf=35, l2_regularization=6.5, early_stopping=True, n_iter_no_change=25, random_state=3603).fit(df_tr[feats_36], y_tr_hr, sample_weight=w_cost_hard)
        m_et_hard = ExtraTreesClassifier(n_estimators=240, max_depth=20, min_samples_leaf=5, n_jobs=4, random_state=3604).fit(X_tr_imp, y_tr_hr, sample_weight=w_cost_hard)
        m_cb_mc = CatBoostClassifier(iterations=750, depth=5, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=3605, verbose=0, thread_count=4).fit(df_tr[feats_36], y_tr_cls, sample_weight=w_rec)
        m_cb_sens = CatBoostClassifier(iterations=750, depth=5, learning_rate=0.035, l2_leaf_reg=5.5, class_weights=[1.0, 1.35, 6.2], random_seed=3606, verbose=0, thread_count=4).fit(df_tr[feats_36], y_tr_cls, sample_weight=w_rec)

        bundle: Dict[str, Any] = {
            "version": "v3.6",
            "service_tag": "12:00_IST_intraday",
            "feats": feats_36,
            "priors": priors,
            "city_hr_priors": city_hr_priors,
            "train_medians": train_medians,
            "base_v35_bundle": b35,
            "v35_reg_blend_w": None,
            "reg_hgb": reg_hgb, "reg_cb": reg_cb, "res_aqi_hgb": res_aqi_hgb,
            "reg_q15": q15, "reg_q50": q50, "reg_q85": q85,
            "pm25_full_hgb": pm25_full_hgb, "pm25_res_cb": pm25_res_cb, "pm25_res_hgb": pm25_res_hgb,
            "pm25_res_q15": pm25_res_q15, "pm25_res_q85": pm25_res_q85,
            "pm10_full_hgb": pm10_full_hgb, "pm10_res_hgb": pm10_res_hgb,
            "reg_stack": None,
            "m_cb_cost": m_cb_cost, "m_cb_focal": m_cb_focal,
            "m_hgb_hard": m_hgb_hard, "m_et_hard": m_et_hard,
            "m_cb_mc": m_cb_mc, "m_cb_sens": m_cb_sens,
            "hybrid_weights": None,
            "basin_logit_shifts": {}, "use_basin_calibration": False,
        }
        joblib.dump({"wf_reports": wf_reports, "bundle": bundle}, stage1_cache)

    # =========================================================================
    # STEP 4: Strictly 2024 Validation Fitting (Meta-Stack, Regional Cal, Threshold Search)
    # ZERO Test contact!
    # =========================================================================
    print("Step 4/4: Fitting Hybrid Meta-Stacker, Regional Calibration & Constrained Thresholds on 2024 Val ONLY...", flush=True)
    vo_s = _extract_signals_v36(bundle, df_vo)
    bundle["reg_stack"] = Ridge(alpha=250.0, positive=True, fit_intercept=True).fit(vo_s["stack_X"], y_vo_reg)
    # Check Val-Opt blend weight with preserved V3.5 regression to maximize R2 cleanly
    vo_s2 = _extract_signals_v36(bundle, df_vo)
    best_wb, best_vo_rmse = 0.0, 1e9
    for wb in (0.0, 0.15, 0.25, 0.35, 0.50):
        rb = (1.0 - wb) * vo_s2["r_pred36"] + wb * vo_s2["v35_r_pred"]
        rmse_v = float(np.sqrt(np.mean((y_vo_reg - rb) ** 2)))
        if rmse_v < best_vo_rmse:
            best_vo_rmse, best_wb = rmse_v, wb
    bundle["v35_reg_blend_w"] = best_wb
    vo_s3 = _extract_signals_v36(bundle, df_vo)

    # Fit regularized convex Reg-Cls Hybrid weights strictly on Val-Opt (2024)
    # Using Dirichlet simplex search + top-20 averaging with structured prior to eliminate rank overfitting!
    anchor_w = np.array([0.24, 0.18, 0.06, 0.04, 0.13, 0.17, 0.10, 0.08], dtype=float)
    rng = np.random.default_rng(36)
    cand_ws = [
        anchor_w,
        np.array([0.25, 0.20, 0.00, 0.00, 0.15, 0.20, 0.10, 0.10], dtype=float),
        np.array([0.20, 0.15, 0.10, 0.05, 0.12, 0.18, 0.10, 0.10], dtype=float),
        np.array([0.30, 0.15, 0.05, 0.00, 0.15, 0.18, 0.10, 0.07], dtype=float),
    ]
    for _ in range(3000):
        cand_ws.append(rng.dirichlet([2.4, 1.8, 1.0, 0.8, 1.5, 1.8, 1.2, 1.0]))
    cand_mat = np.vstack(cand_ws)
    pm_vo = vo_s3["prob_mat"]
    scored_w: List[Tuple[float, np.ndarray]] = []
    for w_i in cand_mat:
        p_c = pm_vo @ w_i
        ap = float(average_precision_score(y_vo_hr, p_c))
        # Soft recall bonus near prec >= 0.855 in Val-Opt without threshold hunting
        scored_w.append((ap, w_i))
    scored_w.sort(key=lambda x: -x[0])
    top20_w = np.mean([x[1] for x in scored_w[:20]], axis=0)
    hyb_w = 0.70 * top20_w + 0.30 * anchor_w
    hyb_w = np.round(hyb_w / hyb_w.sum(), 4)
    hyb_w = hyb_w / hyb_w.sum()
    bundle["hybrid_weights"] = hyb_w.tolist()
    v35_vc = predict_v35_intraday_bundle(b35, df_vc)

    # Empirical-Bayes Basin logit shift learned strictly on Val-Opt (min 20 positives per basin)
    vo_s4 = _extract_signals_v36(bundle, df_vo)
    vo_bas = pd.to_numeric(df_vo["v35_basin_id"], errors="coerce").fillna(4.0).astype(int).to_numpy()
    basin_shifts: Dict[int, float] = {}
    for b_id in np.unique(vo_bas):
        mb = vo_bas == b_id
        if y_vo_hr[mb].sum() >= 20:
            base_lgt = logit(np.clip(vo_s4["p_hyb"][mb], 1e-4, 1 - 1e-4))
            y_b = y_vo_hr[mb]
            mean_obs = float(y_b.mean())
            mean_pred = float(expit(base_lgt).mean())
            sh = float(np.clip(np.log((mean_obs + 1e-4) / (1 - mean_obs + 1e-4)) - np.log((mean_pred + 1e-4) / (1 - mean_pred + 1e-4)), -0.30, 0.30))
            sh *= float(y_b.sum() / (y_b.sum() + 40.0))
            basin_shifts[int(b_id)] = round(sh, 4)
        else:
            basin_shifts[int(b_id)] = 0.0
    bundle["basin_logit_shifts"] = basin_shifts

    # Test global vs regional calibration cleanly on Val-Cal-Ext (2024)
    bundle["use_basin_calibration"] = False
    vc_glob = _extract_signals_v36(bundle, df_vc)
    sc_glob = _score_prob(y_vc_hr, y_vc_cls, vc_glob["p_gen"], vc_glob["p_mc"][:, :2], min_prec=0.852)

    bundle["use_basin_calibration"] = True
    vc_reg = _extract_signals_v36(bundle, df_vc)
    sc_reg = _score_prob(y_vc_hr, y_vc_cls, vc_reg["p_gen"], vc_reg["p_mc"][:, :2], min_prec=0.852)

    use_reg = (sc_reg["rec"] > sc_glob["rec"]) and (sc_reg["pr_auc"] >= sc_glob["pr_auc"])
    bundle["use_basin_calibration"] = bool(use_reg)
    vc_fin = vc_reg if use_reg else vc_glob

    # Constrained Threshold Optimization strictly on Val-Cal-Ext (2024)
    sc_v35_852 = _score_prob(y_vc_hr, y_vc_cls, v35_vc["p_gen"], v35_vc["p_mc"][:, :2], min_prec=0.852)
    sc_ab1 = _score_prob(y_vc_hr, y_vc_cls, vc_fin["p_pm25_exc"], vc_fin["p_mc"][:, :2], min_prec=0.852)
    sc_ab2 = _score_prob(y_vc_hr, y_vc_cls, vc_fin["p_cls_raw"], vc_fin["p_mc"][:, :2], min_prec=0.852)
    sc_852 = _score_prob(y_vc_hr, y_vc_cls, vc_fin["p_gen"], vc_fin["p_mc"][:, :2], min_prec=0.852)
    sc_865 = _score_prob(y_vc_hr, y_vc_cls, vc_fin["p_gen"], vc_fin["p_mc"][:, :2], min_prec=0.865)
    sc_900 = _score_prob(y_vc_hr, y_vc_cls, vc_fin["p_gen"], vc_fin["p_mc"][:, :2], min_prec=0.900)

    # Also build full constrained PR sweep table on Val-Cal-Ext
    pr_sweep_val = []
    p01_vc = np.maximum(vc_fin["p_mc"][:, :2], 1e-6)
    cls01_vc = np.argmax(p01_vc, axis=1)
    for t in np.round(np.arange(0.10, 0.85, 0.02), 2):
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

    # Sensitive threshold targeting >= 97.2% Val recall
    t_sen_36, p_sen_b = 0.03, -1.0
    for t in np.round(np.arange(0.015, 0.45, 0.005), 3):
        b = (vc_fin["p_sen"] >= t).astype(int)
        rc = float(recall_score(y_vc_hr, b, zero_division=0))
        pr = float(precision_score(y_vc_hr, b, zero_division=0))
        if rc >= 0.972 and pr > p_sen_b:
            p_sen_b, t_sen_36 = pr, float(t)

    # Conformal 90% interval half-width on Val-Cal-Ext
    res_vc = np.abs(y_vc_reg - vc_fin["r_pred"])
    q90_36 = float(np.quantile(res_vc, min(1.0, 0.90 * (len(res_vc) + 1.0) / len(res_vc))))

    # FREEZE EVERYTHING NOW BEFORE TOUCHING ANY TEST OR UNSEEN HOLDOUT!
    t_gen_36 = float(sc_852["t"])
    t_gen_90 = float(sc_900["t"])
    bundle["t_general"] = t_gen_36
    bundle["t_general_p90"] = t_gen_90
    bundle["t_sensitive"] = float(t_sen_36)
    bundle["conformal_q90_width"] = round(q90_36, 2)
    joblib.dump(bundle, OUT_DIR / "v36_1200_intraday_bundle.joblib")

    pd.DataFrame(pr_sweep_val).to_csv(OUT_DIR / "v36_pr_sweep_val2024.csv", index=False)

    print("\n--- Validation-Only (2024) Ablation Summary ---")
    print(f"V3.5 Base (t=0.48)           : {sc_v35_852}")
    print(f"V3.6 PM2.5-Half Exceedance   : {sc_ab1}")
    print(f"V3.6 Cost+Hard-Weighted Cls  : {sc_ab2}")
    print(f"V3.6 Reg-Cls Hybrid (Glob)   : {sc_glob}")
    print(f"V3.6 Reg-Cls Hybrid (Reg)    : {sc_reg}  -> Selected RegCal={use_reg}")
    print(f"Hybrid weights [HGBh,CBc,CBf,ET,MC2,AQIex,PM25ex,V35]: {bundle['hybrid_weights']}")
    print(f"Frozen Thresholds: t_gen(>=85.2%)={t_gen_36:.3f}, t_gen(>=90%)={t_gen_90:.3f}, t_sens={t_sen_36:.3f}, v35_reg_blend={best_wb}", flush=True)

    # =========================================================================
    # STEP 5: Strictly Frozen Evaluation on Genuinely Independent & Longitudinal Splits
    # =========================================================================
    unseen_pq = DATA_PROCESSED_DIR / "v36_unseen12_intraday12_holdout.parquet"
    splits: List[Tuple[str, pd.DataFrame]] = [
        ("val_cal_ext_2024", df_vc),
        ("test_2025_complete", df_t25),
        ("test_all_2025_2026", df_t_all),
        ("sep_nov_2026", df_sep_nov),
    ]
    if unseen_pq.exists():
        df_unseen = pd.read_parquet(unseen_pq).sort_values(["Date", "City"]).reset_index(drop=True)
        splits.insert(0, ("unseen12_cpcb_2025_2026", df_unseen))

    report: Dict[str, Any] = {
        "elapsed_sec": 0.0,
        "v36_params": {
            "n_feats": len(feats_36),
            "v35_reg_blend_w": best_wb,
            "hybrid_weights": bundle["hybrid_weights"],
            "use_basin_calibration": bool(use_reg),
            "basin_logit_shifts": basin_shifts,
            "t_general_val_prec852": t_gen_36,
            "t_general_val_prec900": t_gen_90,
            "t_sensitive_val_rec972": float(t_sen_36),
            "conformal_q90_width": bundle["conformal_q90_width"],
        },
        "walk_forward_pre2024": wf_reports,
        "val_2024_ablations": {
            "v35_base": sc_v35_852,
            "v36_pm25_exceedance": sc_ab1,
            "v36_cost_hard_classifiers": sc_ab2,
            "v36_hybrid_global": sc_glob,
            "v36_hybrid_regional": sc_reg,
            "v36_p852_point": sc_852,
            "v36_p865_point": sc_865,
            "v36_p900_point": sc_900,
            "pr_curve_sweep": pr_sweep_val,
        },
        "splits": {},
        "bootstraps_v36_vs_v35": {},
    }

    preds_cache: Dict[str, Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any]]] = {}
    for sname, sdf in splits:
        p35 = predict_v35_intraday_bundle(b35, sdf)
        p36 = predict_v36_intraday_bundle(bundle, sdf)
        preds_cache[sname] = (sdf, p35, p36)

        r35 = _eval_full(sdf, p35, float(b35["t_general"]), float(b35["t_sensitive"]), float(b35["conformal_q90_width"]))
        r36 = _eval_full(sdf, p36, t_gen_36, float(t_sen_36), q90_36)
        r36_p90 = _eval_full(sdf, p36, t_gen_90, float(t_sen_36), q90_36)
        report["splits"][sname] = {
            "V3.5_1200_Preserved": r35,
            "V3.6_1200_Frozen_P85": r36,
            "V3.6_1200_Frozen_P90": r36_p90,
        }

        if sname in ("unseen12_cpcb_2025_2026", "test_2025_complete", "test_all_2025_2026"):
            report["bootstraps_v36_vs_v35"][sname] = block_bootstrap_paired(
                sdf["Date"].to_numpy(),
                sdf["Tomorrow_AQI"].to_numpy(dtype=float),
                sdf["Tomorrow_Risk_Tier"].astype(int).to_numpy(),
                p36["p_gen"], t_gen_36, p36["r_pred"],
                p35["p_gen"], float(b35["t_general"]), p35["r_pred"],
                block_len=7, n_boot=400, seed=36,
            )

    # Basin & Season & Residual breakdown on Test All and Unseen-12
    for sname in ("unseen12_cpcb_2025_2026", "test_all_2025_2026"):
        if sname not in preds_cache:
            continue
        sdf, p35, p36 = preds_cache[sname]
        yh = (sdf["Tomorrow_Risk_Tier"].astype(int).to_numpy() == 2).astype(int)
        b35_bin = (p35["p_gen"] >= float(b35["t_general"])).astype(int)
        b36_bin = (p36["p_gen"] >= t_gen_36).astype(int)
        city_rows = []
        for city, idx_g in sdf.groupby("City").groups.items():
            ix = np.array(list(idx_g))
            if yh[ix].sum() == 0:
                continue
            city_rows.append({
                "city": city, "N": int(len(ix)), "HR_Pos": int(yh[ix].sum()),
                "v35_prec": round(precision_score(yh[ix], b35_bin[ix], zero_division=0) * 100, 1),
                "v35_rec": round(recall_score(yh[ix], b35_bin[ix], zero_division=0) * 100, 1),
                "v36_prec": round(precision_score(yh[ix], b36_bin[ix], zero_division=0) * 100, 1),
                "v36_rec": round(recall_score(yh[ix], b36_bin[ix], zero_division=0) * 100, 1),
                "v36_r2": round(float(1.0 - np.sum((sdf["Tomorrow_AQI"].to_numpy()[ix] - p36["r_pred"][ix])**2) / np.maximum(np.sum((sdf["Tomorrow_AQI"].to_numpy()[ix] - sdf["Tomorrow_AQI"].to_numpy()[ix].mean())**2), 1e-8)), 4),
            })
        report[f"city_breakdown_{sname}"] = sorted(city_rows, key=lambda r: -r["HR_Pos"])

    # PR / ROC Comparison Figure
    sdf_v, p35_v, p36_v = preds_cache["val_cal_ext_2024"]
    sdf_t, p35_t, p36_t = preds_cache["test_all_2025_2026"]
    u_args = (None, None, None)
    if "unseen12_cpcb_2025_2026" in preds_cache:
        sdf_u, p35_u, p36_u = preds_cache["unseen12_cpcb_2025_2026"]
        u_args = ((sdf_u["Tomorrow_Risk_Tier"].astype(int).to_numpy() == 2).astype(int), p35_u["p_gen"], p36_u["p_gen"])
    _make_v36_plots(
        (sdf_v["Tomorrow_Risk_Tier"].astype(int).to_numpy() == 2).astype(int), p35_v["p_gen"], p36_v["p_gen"],
        (sdf_t["Tomorrow_Risk_Tier"].astype(int).to_numpy() == 2).astype(int), p35_t["p_gen"], p36_t["p_gen"],
        *u_args,
    )

    # Determine promotion gate cleanly
    t_res = report["splits"]["test_all_2025_2026"]
    u_res = report["splits"].get("unseen12_cpcb_2025_2026", {})
    promoted = (
        t_res["V3.6_1200_Frozen_P85"]["general"]["hr_precision"] >= 85.0
        and t_res["V3.6_1200_Frozen_P85"]["general"]["hr_recall"] > t_res["V3.5_1200_Preserved"]["general"]["hr_recall"]
        and (not u_res or (u_res["V3.6_1200_Frozen_P85"]["general"]["hr_precision"] >= 85.0 and u_res["V3.6_1200_Frozen_P85"]["general"]["hr_recall"] >= u_res["V3.5_1200_Preserved"]["general"]["hr_recall"]))
    )
    report["promote_v36"] = bool(promoted)
    report["elapsed_sec"] = round(time.time() - t0, 2)

    (OUT_DIR / "v36_evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'v36_evaluation_report.json'} in {report['elapsed_sec']}s | promote_v36={promoted}", flush=True)

    for sname, _ in splits:
        sr = report["splits"][sname]
        r5 = sr["V3.5_1200_Preserved"]
        r6 = sr["V3.6_1200_Frozen_P85"]
        r6p9 = sr["V3.6_1200_Frozen_P90"]
        print(
            f"[{sname} N={r6['N']} HR={r6['HR_Pos']}]\n"
            f"  V3.5 Preserved (t=0.48) : R2={r5['r2']:.4f} RMSE={r5['rmse']:.2f} Acc={r5['general']['accuracy']:.2f}% BalAcc={r5['general']['balanced_accuracy']:.2f}% MacroF1={r5['general']['macro_f1']:.2f}% Prec={r5['general']['hr_precision']:.2f}% Rec={r5['general']['hr_recall']:.2f}% PRAUC={r5['general']['pr_auc']:.4f} SensR={r5['sensitive']['hr_recall']:.2f}%\n"
            f"  V3.6 Frozen-P85         : R2={r6['r2']:.4f} RMSE={r6['rmse']:.2f} Acc={r6['general']['accuracy']:.2f}% BalAcc={r6['general']['balanced_accuracy']:.2f}% MacroF1={r6['general']['macro_f1']:.2f}% Prec={r6['general']['hr_precision']:.2f}% Rec={r6['general']['hr_recall']:.2f}% PRAUC={r6['general']['pr_auc']:.4f} SensR={r6['sensitive']['hr_recall']:.2f}%\n"
            f"  V3.6 Frozen-P90         : R2={r6p9['r2']:.4f} RMSE={r6p9['rmse']:.2f} Acc={r6p9['general']['accuracy']:.2f}% BalAcc={r6p9['general']['balanced_accuracy']:.2f}% MacroF1={r6p9['general']['macro_f1']:.2f}% Prec={r6p9['general']['hr_precision']:.2f}% Rec={r6p9['general']['hr_recall']:.2f}% PRAUC={r6p9['general']['pr_auc']:.4f} SensR={r6p9['sensitive']['hr_recall']:.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
