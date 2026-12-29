"""
AirSeva V3.10 — Advanced Next-Day (23:00 IST) High-Risk Recall Optimization.

Reuses frozen V3.8.1_2300_Clean (`b38`, trained strictly <= 2023-12-23),
V3.9_RT_Snapshot_Hybrid (`b39_rt`), V3.9_RT_CPCB_Only (`b39_cp`), and V3.8.1_Ops_Clean (`b38_ops`).
Zero retraining of Morning (06:00 IST) or Intraday (12:00 IST) models!
Zero hour==23 observations, zero cams_dust_eve, zero delayed (<5d) ERA5, zero SMOTE/synthetic data,
zero test-set optimization.

Splits (strictly chronological):
  - Train:        <= 2023-12-23 (target <= 2023-12-24; 4-fold inner Group/Year KFold for focal OOF)
  - Val-Opt:      2024 odd months day <= 23 (N=3,149) -> ablation, stacker weights, calibration
  - Val-Cal-Ext:  2024 remaining <= 2024-12-23 (N=5,034) -> model selection & frozen thresholds
  - Holdout Benchmarks (SINGLE-PASS FROZEN EVALUATION):
      * Test Complete 2025 (N=8,379, HR=329)
      * Test All 2025–2026 (N=15,429, HR=449)
      * Sep–Nov 2026 (N=1,573, HR=21)
      * Unseen-12B 2025–2026 (N=7,993, HR=194)
      * Oct 15–Nov 8, 2026 Operational CTM (N=575, HR=20)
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
from sklearn.isotonic import IsotonicRegression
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
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import FIGURES_DIR  # noqa: E402
from scripts.analyze_v3_classification_baseline import compute_detailed_metrics  # noqa: E402
from scripts.run_v33_final_verification import block_bootstrap_paired  # noqa: E402
from scripts.run_v38_experiments import (  # noqa: E402
    _assert_zero_h23_leakage,
    _extract_signals_v38,
    _prepare_v38_strict22_frame,
    _recall_at_matched_precision,
    _score_prob,
)
from scripts.run_v39_experiments import V39_24H22_NEW_COLS, _extract_v39_2300_signals  # noqa: E402
from src.uncertainty import SplitConformalIntervalCalibrator  # noqa: E402
from src.v310_nocturnal_features import (  # noqa: E402
    V310_NOCTURNAL_CACHE,
    V310_U12B_NOCTURNAL_CACHE,
    enrich_with_v310_features,
)
from src.v32_spatial_station_pipeline import AIR_BASIN_MAP  # noqa: E402
from src.v38_operational_model import _build_ops_frame, _predict_ops_bundle  # noqa: E402
from src.v39_rt_hybrid_model import _extract_rt_signals, build_rt_snapshot_feature_frame  # noqa: E402
from src.v39_strict22_features import (  # noqa: E402
    V39_24H22_CACHE,
    V39_U12B_24H22_CACHE,
    enrich_with_v39_strict22_features,
)
from src.v3_cls_features import season_from_month  # noqa: E402
from src.v3_train_pipeline import regression_metrics  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "reports" / "v310_recall_opt"
BUNDLE_V310 = OUT_DIR / "v310_2300_recall_bundle.joblib"

V310_NOC_COLS = [
    "v310_no_00_22", "v310_no_12_16", "v310_no_20_22", "v310_no_22h",
    "v310_nox_00_22", "v310_nox_12_16", "v310_nox_20_22", "v310_nox_22h",
    "v310_benz_00_22", "v310_benz_20_22", "v310_tol_00_22", "v310_tol_20_22",
    "v310_no_over_no2_2022", "v310_no_eve_ramp", "v310_nox_eve_ramp",
    "v310_no_2022_delta24", "v310_nox_2022_delta24", "v310_benz_2022_delta24",
    "v310_pm25_slope_17_22", "v310_pm25_slope_12_17", "v310_pm25_slope_accel",
    "v310_pm10_slope_17_22", "v310_no_slope_17_22", "v310_at_slope_15_22",
    "v310_gmet_calm_frac_18_22", "v310_gmet_calm_frac_00_22", "v310_gmet_rh_12_16",
    "v310_gmet_rh_gt75_18_22", "v310_gmet_sr_peak", "v310_gmet_rh_surge_eve",
    "v310_pm25_frac_gt150_18_22", "v310_pm25_frac_gt200_18_22",
    "v310_pm10_frac_gt250_18_22", "v310_pm10_frac_gt350_18_22",
    "v310_pm25_stn_p75_20_22", "v310_pm25_stn_max_20_22",
    "v310_pm25_stn_frac_gt150_20_22", "v310_pm25_stn_frac_gt180_20_22",
    "v310_pm25_stn_p90_22h", "v310_pm10_stn_p90_22h",
    "v310_pm10_stn_frac_gt300_20_22", "v310_pm10_stn_frac_gt350_20_22",
    "v310_no_stn_p90_20_22", "v310_no_x_calm", "v310_pm25_slope_x_aqi",
    "v310_sp_upwind_pm10_20_22", "v310_sp_upwind_no_20_22",
]

V310_DUST_FIRE_COLS = [
    "v310_cams_dust_mean", "v310_cams_dust_max", "v310_cams_aod_mean", "v310_cams_aod_max",
    "v310_cams_dust_diff1", "v310_cams_aod_diff1", "v310_cams_dust_log",
    "v310_dust_storm_idx", "v310_dust_plus_pm10_proxy",
    "v310_cams_dust_lag1", "v310_cams_aod_lag1",
    "v310_fire_upwind_roll7", "v310_fire_log_350",
    "v310_pm25_eve_over_fc_ws18", "v310_fc_ws_drop_x_pm25_22",
]

QUANTILES = [0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.85, 0.90, 0.95]


def _assert_v310_clean(feats: List[str]) -> None:
    b38_check = [c for c in feats if not c.startswith("v39_") and not c.startswith("v310_")]
    _assert_zero_h23_leakage(b38_check, allow_day_t_era5=False)
    bad = [
        c for c in feats
        if (c.startswith("v39_") or c.startswith("v310_"))
        and any(p in c for p in ("_23", "_22_23", "h23", "dust_eve", "aod_eve", "era5", "Tomorrow_", "Target_"))
    ]
    if bad:
        raise AssertionError(f"V3.10 temporal leakage check failed: {bad}")


def _regime_mask(df: pd.DataFrame) -> np.ndarray:
    a22 = pd.to_numeric(df["v38_aqi_00_22"], errors="coerce").fillna(-1.0).to_numpy()
    aeve = pd.to_numeric(df["v38_aqi_20_22_exact"], errors="coerce").fillna(-1.0).to_numpy()
    al1 = pd.to_numeric(df["AQI_lag_1"], errors="coerce").fillna(-1.0).to_numpy()
    return (a22 >= 120.0) | (aeve >= 150.0) | (al1 >= 150.0)


def _quantile_exceedance_prob(q_mat: np.ndarray, thresh: float = 300.0) -> np.ndarray:
    """Exact non-Gaussian tail exceedance probability 1 - F(thresh) from sorted multi-quantile knots."""
    qs = np.asarray(QUANTILES, dtype=float)
    qm = np.sort(np.clip(q_mat, 0.0, 500.0), axis=1)
    probs = np.empty(qm.shape[0], dtype=float)
    for i in range(qm.shape[0]):
        row = qm[i]
        if thresh <= row[0]:
            # Left linear tail using slope of lowest two knots (capped at 0.995)
            spread = max(row[1] - row[0], 10.0)
            cdf = max(0.005, qs[0] - (row[0] - thresh) * (qs[1] - qs[0]) / spread)
        elif thresh >= row[-1]:
            spread = max(row[-1] - row[-2], 12.0)
            cdf = min(0.999, qs[-1] + (thresh - row[-1]) * (qs[-1] - qs[-2]) / spread)
        else:
            cdf = float(np.interp(thresh, row, qs))
        probs[i] = float(np.clip(1.0 - cdf, 1e-4, 1.0 - 1e-4))
    return probs


def _extract_v310_signals(bundle: Dict[str, Any], b38: Dict[str, Any], df: pd.DataFrame) -> Dict[str, Any]:
    s38 = _extract_signals_v38(b38, df)
    feats = bundle["feats_v310"]
    df_p = df
    miss = [c for c in feats if c not in df_p.columns]
    if miss:
        df_p = df_p.copy()
        for c in miss:
            df_p[c] = np.nan
    X = df_p[feats]

    a22 = pd.to_numeric(df_p["v38_aqi_00_22"], errors="coerce").fillna(100.0).to_numpy()
    reg_mask = _regime_mask(df_p)
    bas = df_p["City"].map(lambda c: AIR_BASIN_MAP.get(str(c), 5)).to_numpy()
    is_igp_ind = np.isin(bas, [0, 1, 2])

    # New V3.10 Regression predictions stacked cleanly with frozen b38 stack_X (7 cols)
    r_cb310 = np.clip(bundle["reg_cb_v310"].predict(X), 0.0, 500.0)
    r_hgb310 = np.clip(bundle["reg_hgb_v310"].predict(X), 0.0, 500.0)
    r_res310 = np.clip(a22 + bundle["res_cb_v310"].predict(X), 0.0, 500.0)
    r_bnd310 = np.clip(bundle["reg_bnd_cb_v310"].predict(X), 0.0, 500.0)
    r_q_mat = np.column_stack([bundle["q_models"][q].predict(X) for q in QUANTILES])
    r_q50_310 = np.clip(r_q_mat[:, QUANTILES.index(0.50)], 0.0, 500.0)
    r_q85_310 = np.clip(r_q_mat[:, QUANTILES.index(0.85)], 0.0, 500.0)
    r_q15_310 = np.clip(r_q_mat[:, 0], 0.0, 500.0)

    stack_X = np.column_stack([s38["stack_X"], r_cb310, r_hgb310, r_res310, r_q50_310])
    if bundle.get("reg_stack") is not None:
        r_pred = np.clip(bundle["reg_stack"].predict(stack_X), 0.0, 500.0)
    else:
        r_pred = np.clip(0.55 * s38["r_pred"] + 0.45 * (0.45 * r_cb310 + 0.30 * r_hgb310 + 0.25 * r_res310), 0.0, 500.0)

    # Non-Gaussian quantile exceedance & Gaussian exceedance from V3.10 regression
    p_qexc = _quantile_exceedance_prob(r_q_mat, thresh=300.0)
    sig_310 = np.where(r_pred >= 300.0, np.maximum(r_pred - r_q15_310, 12.0), np.maximum(r_q85_310 - r_pred, 12.0)) / 1.036
    sig_310 = np.clip(sig_310, 11.0, 75.0)
    p_rexc310 = np.clip(norm.cdf((r_pred - 300.0) / sig_310), 1e-4, 1.0 - 1e-4)
    p_bexc310 = np.clip(norm.cdf((r_bnd310 - 300.0) / sig_310), 1e-4, 1.0 - 1e-4)
    p_q85_exc = np.clip(norm.cdf((0.5 * r_pred + 0.5 * r_q85_310 - 300.0) / np.clip(sig_310, 13.0, 80.0)), 1e-4, 1.0 - 1e-4)

    # Dedicated recall specialists (all strictly trained <= 2023-12-23)
    p_cb_cost = bundle["sp_cb_cost"].predict_proba(X)[:, 1]
    p_hgb_cost = bundle["sp_hgb_cost"].predict_proba(X)[:, 1]
    p_cb_hard = bundle["sp_cb_hard"].predict_proba(X)[:, 1]
    p_hgb_hard = bundle["sp_hgb_hard"].predict_proba(X)[:, 1]
    p_cb_focal = bundle["sp_cb_focal"].predict_proba(X)[:, 1]
    p_hgb_focal = bundle["sp_hgb_focal"].predict_proba(X)[:, 1]
    p_cb_spike = bundle["sp_cb_spike_dust"].predict_proba(X)[:, 1]
    p_ord_250 = bundle["sp_ord_250"].predict_proba(X)[:, 1]
    p_ord_280 = bundle["sp_ord_280"].predict_proba(X)[:, 1]
    p_ord_320 = bundle["sp_ord_320"].predict_proba(X)[:, 1]
    p_cb_sens310 = bundle["sp_cb_sens"].predict_proba(X)[:, 2]

    # Regime-conditional specialists (100% splits dedicated to elevated AQI regime; soft fallback outside)
    p_cb_regm = np.full(len(X), 0.002, dtype=float)
    p_hgb_regm = np.full(len(X), 0.002, dtype=float)
    if reg_mask.any():
        p_cb_regm[reg_mask] = bundle["sp_cb_regime"].predict_proba(X.loc[reg_mask])[:, 1]
        p_hgb_regm[reg_mask] = bundle["sp_hgb_regime"].predict_proba(X.loc[reg_mask])[:, 1]
    # Preserve non-zero signal outside regime for unexpected monsoon/dust storms
    p_cb_regm = np.where(reg_mask, p_cb_regm, np.minimum(s38["p_gen"], 0.15))
    p_hgb_regm = np.where(reg_mask, p_hgb_regm, np.minimum(s38["p_gen"], 0.15))

    # Hierarchical Regional Specialists (IGP+EastInd vs Non-IGP)
    p_regional = np.empty(len(X), dtype=float)
    if is_igp_ind.any():
        p_regional[is_igp_ind] = bundle["sp_reg_igp"].predict_proba(X.loc[is_igp_ind])[:, 1]
    if (~is_igp_ind).any():
        p_regional[~is_igp_ind] = bundle["sp_reg_non_igp"].predict_proba(X.loc[~is_igp_ind])[:, 1]

    # Unified signal matrix (9 frozen b38 signals + 14 new V3.10 signals = 23 signals)
    sig_names = [
        "b38_hgb_clean", "b38_hgb_mild", "b38_cb_cost", "b38_cb_clean", "b38_mc_hr",
        "b38_ord_gt280", "b38_p_aqi_exc", "b38_p_bnd_exc", "b38_p_pm25_exc",
        "v310_cb_cost", "v310_hgb_cost", "v310_cb_hard", "v310_hgb_hard",
        "v310_cb_focal", "v310_hgb_focal", "v310_cb_regime", "v310_hgb_regime",
        "v310_cb_spike_dust", "v310_p_qexc", "v310_p_rexc", "v310_p_bexc",
        "v310_ord_280", "v310_regional",
    ]
    prob_mat = np.column_stack([
        s38["prob_mat"],
        p_cb_cost, p_hgb_cost, p_cb_hard, p_hgb_hard,
        p_cb_focal, p_hgb_focal, p_cb_regm, p_hgb_regm,
        p_cb_spike, p_qexc, p_rexc310, p_bexc310,
        p_ord_280, p_regional,
    ])
    return {
        "s38": s38,
        "stack_X": stack_X,
        "r_pred": r_pred,
        "r_cb310": r_cb310, "r_hgb310": r_hgb310, "r_res310": r_res310,
        "q15": r_q15_310, "q50": r_q50_310, "q85": r_q85_310,
        "q_mat": r_q_mat,
        "p_ord_250": p_ord_250, "p_ord_320": p_ord_320,
        "p_q85_exc": p_q85_exc,
        "p_cb_sens310": p_cb_sens310,
        "sig_names": sig_names,
        "prob_mat": prob_mat,
        "p_mc": s38["p_mc"],
    }


def _apply_combiner(
    prob_mat: np.ndarray,
    cal_bundle: Dict[str, Any],
    cities: pd.Series,
    mode: str,
) -> np.ndarray:
    cals = cal_bundle["platt_cals"]
    pcal = np.column_stack([
        cals[j].predict_proba(logit(np.clip(prob_mat[:, j], 1e-4, 1.0 - 1e-4)).reshape(-1, 1))[:, 1]
        for j in range(prob_mat.shape[1])
    ])
    if mode == "b38_reused":
        w38 = np.asarray(cal_bundle["w_b38"], dtype=float)
        p = np.clip(pcal[:, :9] @ w38, 1e-6, 1.0 - 1e-6)
    elif mode == "simplex_ap_rec":
        w = np.asarray(cal_bundle["w_simplex"], dtype=float)
        p = np.clip(pcal @ w, 1e-6, 1.0 - 1e-6)
    elif mode == "logit_meta_lr":
        lx = logit(np.clip(prob_mat[:, cal_bundle["meta_idx"]], 1e-4, 1.0 - 1e-4))
        p = np.clip(cal_bundle["meta_lr"].predict_proba(lx)[:, 1], 1e-6, 1.0 - 1e-6)
    elif mode == "hierarchical_blend":
        w_h = np.asarray(cal_bundle["w_hier"], dtype=float)
        p = np.clip(pcal @ w_h, 1e-6, 1.0 - 1e-6)
    elif mode == "hierarchical_basin_cal":
        w_h = np.asarray(cal_bundle["w_hier"], dtype=float)
        pg = np.clip(pcal @ w_h, 1e-4, 1.0 - 1e-4)
        sh = cal_bundle["basin_shifts"]
        bas = cities.map(lambda c: AIR_BASIN_MAP.get(str(c), 5)).to_numpy()
        p = np.clip(expit(logit(pg) + np.array([float(sh.get(int(b), 0.0)) for b in bas])), 1e-6, 1.0 - 1e-6)
    elif mode == "best_single":
        idx_s = int(cal_bundle["best_single_idx"])
        p = np.clip(pcal[:, idx_s], 1e-6, 1.0 - 1e-6)
    else:
        raise ValueError(mode)
    return p


def _eval_full(
    split_name: str,
    model_name: str,
    df_sub: pd.DataFrame,
    r_pred: np.ndarray,
    p_gen: np.ndarray,
    p_sen: np.ndarray,
    p_mc: np.ndarray,
    t_gen: float,
    t_sen: float,
    p_col: str = "v38_aqi_00_22",
) -> Dict[str, Any]:
    yt = df_sub["Tomorrow_AQI"].to_numpy(float)
    yc = df_sub["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    yh = (yc == 2).astype(int)
    yp = pd.to_numeric(df_sub[p_col], errors="coerce").fillna(df_sub.get("AQI", 100.0)).to_numpy(float)
    rm = regression_metrics(yt, r_pred, yp)

    p01 = np.maximum(p_mc[:, :2], 1e-6)
    p01 = p01 / p01.sum(axis=1, keepdims=True)
    probs_gen = np.column_stack([p01[:, 0] * (1.0 - p_gen), p01[:, 1] * (1.0 - p_gen), p_gen])
    probs_sen = np.column_stack([p01[:, 0] * (1.0 - p_sen), p01[:, 1] * (1.0 - p_sen), p_sen])

    cm_g = compute_detailed_metrics(yc, probs_gen, threshold=t_gen)
    cm_s = compute_detailed_metrics(yc, probs_sen, threshold=t_sen)
    bg = (p_gen >= t_gen).astype(int)
    bs = (p_sen >= t_sen).astype(int)
    p3_g = np.where(bg == 1, 2, np.argmax(p01, axis=1))
    cm_bin = confusion_matrix(yh, bg, labels=[0, 1]).tolist()
    cm_sbin = confusion_matrix(yh, bs, labels=[0, 1]).tolist()
    tn, fp, fn, tp = cm_bin[0][0], cm_bin[0][1], cm_bin[1][0], cm_bin[1][1]
    sp_mask = ((yt - yp) >= 50.0) & (yh == 1)
    sp_rec = round(float(np.mean(bg[sp_mask] == 1) * 100.0), 2) if sp_mask.any() else None
    brier = round(float(brier_score_loss(yh, np.clip(p_gen, 0.0, 1.0))), 4)

    return {
        "split": split_name,
        "model": model_name,
        "N": int(len(yt)),
        "HR_Pos": int(yh.sum()),
        "r2": rm["r2"],
        "rmse": rm["rmse"],
        "mae": rm["mae"],
        "skill_vs_persist_pct": rm["skill_vs_persistence_pct"],
        "accuracy": cm_g["accuracy"],
        "balanced_accuracy": cm_g["balanced_accuracy"],
        "macro_f1": cm_g["macro_f1"],
        "hr_precision": cm_g["high_risk_precision"],
        "hr_recall": cm_g["high_risk_recall"],
        "hr_f1": cm_g["high_risk_f1"],
        "pr_auc": cm_g["pr_auc_high_risk"],
        "roc_auc": cm_g.get("roc_auc_binary_high_risk"),
        "brier_hr": brier,
        "t_gen": round(float(t_gen), 4),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "gen_fpr_pct": round(float(fp / max(1, tn + fp) * 100.0), 2),
        "spike_hr_pos": int(sp_mask.sum()),
        "spike_hr_recall_pct": sp_rec,
        "sens_recall": cm_s["high_risk_recall"],
        "sens_precision": cm_s["high_risk_precision"],
        "sens_fpr_pct": round(float(cm_sbin[0][1] / max(1, cm_sbin[0][0] + cm_sbin[0][1]) * 100.0), 2),
        "t_sen": round(float(t_sen), 4),
        "binary_cm_general": cm_bin,
        "binary_cm_sensitive": cm_sbin,
        "cm_3class_general": confusion_matrix(yc, p3_g, labels=[0, 1, 2]).tolist(),
    }


def _find_best_threshold_pareto(y_hr: np.ndarray, y_cls: np.ndarray, p_gen: np.ndarray, p01: np.ndarray, min_prec: float = 0.852) -> Dict[str, Any]:
    cls01 = np.argmax(np.maximum(p01, 1e-6), axis=1)
    best = {"t": 0.50, "prec": 0.0, "rec": -1.0, "f1": 0.0, "bal_acc": 0.0, "macro_f1": 0.0, "acc": 0.0}
    for t in np.round(np.arange(0.05, 0.95, 0.004), 4):
        b = (p_gen >= t).astype(int)
        if b.sum() < 10:
            continue
        pr = float(precision_score(y_hr, b, zero_division=0))
        rc = float(recall_score(y_hr, b, zero_division=0))
        if pr >= min_prec:
            f1v = float(f1_score(y_hr, b, zero_division=0))
            if (rc > best["rec"]) or (rc == best["rec"] and f1v > best["f1"]):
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
        return _score_prob(y_hr, y_cls, p_gen, p01, min_prec=0.80)
    return {"pr_auc": round(float(average_precision_score(y_hr, p_gen)), 4), **best}


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR = Path(FIGURES_DIR)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("=== AirSeva V3.10 Next-Day High-Risk Recall Optimization (Reusing Frozen V3.8.1 + V3.9) ===", flush=True)

    # Load FROZEN saved bundles (0 scratch retraining of V3.8.1, V3.9, 06:00, or 12:00!)
    b38 = joblib.load(PROJECT_ROOT / "reports" / "v38_opt" / "v38_2300_bundle.joblib")
    b39_2300 = joblib.load(PROJECT_ROOT / "reports" / "v39_opt" / "v39_2300_bundle.joblib")
    b38_ops = joblib.load(PROJECT_ROOT / "reports" / "v38_opt" / "v38_ops_live_bundle.joblib")
    b39_rt = joblib.load(PROJECT_ROOT / "reports" / "v39_opt" / "v39_rt_hybrid_bundle.joblib")
    b39_cp = joblib.load(PROJECT_ROOT / "reports" / "v39_opt" / "v39_rt_cpcb_only_bundle.joblib")
    priors = b38["priors"]

    # Build strict <= 22:59 IST enriched feature tables (27 cities + Unseen-12B)
    df_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v38_nextday22_supervised.parquet")
    df_k24 = pd.read_parquet(V39_24H22_CACHE)
    df_noc = pd.read_parquet(V310_NOCTURNAL_CACHE)
    df_enr = enrich_with_v39_strict22_features(df_raw, df_k24)
    df_enr = enrich_with_v310_features(df_enr, df_noc)

    feats_b38 = list(b38["feats"])
    feats_v39 = list(dict.fromkeys(feats_b38 + [c for c in V39_24H22_NEW_COLS if c in df_enr.columns]))
    feats_noc = list(dict.fromkeys(feats_v39 + [c for c in V310_NOC_COLS if c in df_enr.columns]))
    feats_v310 = list(dict.fromkeys(feats_noc + [c for c in V310_DUST_FIRE_COLS if c in df_enr.columns]))
    _assert_v310_clean(feats_v310)
    print(f"Leakage audit PASSED: {len(feats_v310)} features (base b38={len(feats_b38)}, +v39={len(feats_v39)-len(feats_b38)}, +noc={len(feats_noc)-len(feats_v39)}, +dust/fire={len(feats_v310)-len(feats_noc)})", flush=True)

    df_fe = _prepare_v38_strict22_frame(df_enr, priors, feats_v310).sort_values(["Date", "City"]).reset_index(drop=True)

    # Strictly chronological splits matching V3.8.1 exactly!
    dt = pd.to_datetime(df_fe["Date"])
    in_24 = dt.dt.year == 2024
    m_tr = df_fe["Date"] <= "2023-12-23"
    m_vo = in_24 & dt.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt.dt.day <= 23)
    m_vc = in_24 & (~m_vo) & (df_fe["Date"] <= "2024-12-23")
    m_t25 = (df_fe["Date"] >= "2025-01-01") & (df_fe["Date"] <= "2025-12-31")
    m_tall = df_fe["Date"] >= "2025-01-01"
    m_sep = (df_fe["Target_Date_h1"] >= "2026-09-01") & (df_fe["Target_Date_h1"] <= "2026-11-08")

    df_tr = df_fe[m_tr].reset_index(drop=True)
    df_vo = df_fe[m_vo].reset_index(drop=True)
    df_vc = df_fe[m_vc].reset_index(drop=True)
    df_t25 = df_fe[m_t25].reset_index(drop=True)
    df_tall = df_fe[m_tall].reset_index(drop=True)
    df_sep = df_fe[m_sep].reset_index(drop=True)
    assert df_tr["Target_Date_h1"].max() < "2024-01-01", "Train leaks into 2024!"

    y_tr_r = df_tr["Tomorrow_AQI"].to_numpy(float)
    y_tr_c = df_tr["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_tr_h = (y_tr_c == 2).astype(int)
    y_vo_r = df_vo["Tomorrow_AQI"].to_numpy(float)
    y_vo_c = df_vo["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_vo_h = (y_vo_c == 2).astype(int)
    y_vc_r = df_vc["Tomorrow_AQI"].to_numpy(float)
    y_vc_c = df_vc["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_vc_h = (y_vc_c == 2).astype(int)

    tr_yr = pd.to_datetime(df_tr["Date"]).dt.year.to_numpy()
    tr_mo = pd.to_datetime(df_tr["Date"]).dt.month.to_numpy()
    a22_tr = pd.to_numeric(df_tr["v38_aqi_00_22"], errors="coerce").fillna(100.0).to_numpy()
    a24_tr = pd.to_numeric(df_tr.get("v39_aqi_24h_to_22"), errors="coerce").fillna(pd.Series(a22_tr)).to_numpy()
    dust_tr = pd.to_numeric(df_tr.get("v310_cams_dust_max"), errors="coerce").fillna(0.0).to_numpy()
    d_tr = y_tr_r - a22_tr
    near300_tr = np.exp(-((y_tr_r - 300.0) / 50.0) ** 2)
    w_rec = np.where(tr_yr >= 2022, 1.50, np.where(tr_yr >= 2019, 1.0, 0.50))

    # =========================================================================
    # STEP 1: Fast Feature Ablation strictly on Val-Opt -> Val-Cal-Ext 2024
    # =========================================================================
    print("Step 1/5: Feature Ablation (<=2023 Train -> Val-Cal-Ext 2024)...", flush=True)
    ablation_rows: List[Dict[str, Any]] = []
    for tag, fcols in [
        ("A0_V3.8.1_Base", feats_b38),
        ("A1_+V3.9_24h_to_22", feats_v39),
        ("A2_+V3.10_Nocturnal_Chem_Slope_Stn22", feats_noc),
        ("A3_+V3.10_Dust_AOD_Fire7_Interactions", feats_v310),
    ]:
        mr = HistGradientBoostingRegressor(max_iter=360, learning_rate=0.030, max_leaf_nodes=50, min_samples_leaf=32, l2_regularization=3.5, random_state=310).fit(df_tr[fcols], y_tr_r, sample_weight=w_rec)
        mc = HistGradientBoostingClassifier(max_iter=340, learning_rate=0.026, max_leaf_nodes=44, min_samples_leaf=40, l2_regularization=7.5, random_state=310).fit(df_tr[fcols], y_tr_h, sample_weight=w_rec)
        rp_vc = np.clip(mr.predict(df_vc[fcols]), 0.0, 500.0)
        p_vc = mc.predict_proba(df_vc[fcols])[:, 1]
        rm_vc = regression_metrics(y_vc_r, rp_vc, df_vc["v38_aqi_00_22"].to_numpy(float))
        sc_vc = _find_best_threshold_pareto(y_vc_h, y_vc_c, p_vc, np.ones((len(df_vc), 2)) * 0.5, min_prec=0.852)
        ablation_rows.append({"config": tag, "n_feats": len(fcols), "val_r2": rm_vc["r2"], "val_rmse": rm_vc["rmse"], **sc_vc})
        print(f"  {tag:40s} ({len(fcols):3d}f): Val R²={rm_vc['r2']:.4f} RMSE={rm_vc['rmse']:.2f} PR-AUC={sc_vc['pr_auc']:.4f} Rec@P85={sc_vc['rec']:.2f}%", flush=True)

    # =========================================================================
    # STEP 2: Train 10 Focused V3.10 Recall Specialists (strictly <= 2023-12-23)
    # =========================================================================
    print("Step 2/5: Training 10 Recall-Focused Specialists strictly on Train <= 2023-12-23...", flush=True)
    X_tr = df_tr[feats_v310]
    w_reg = w_rec * np.where(a22_tr >= 145.0, 1.25, 1.0) * np.where(np.abs(d_tr) >= 45.0, 1.20, 1.0)
    w_bnd = w_rec * (1.0 + 1.50 * near300_tr)

    # Asymmetric cost weighting (no SMOTE/synthetic!)
    is_summer = np.isin(tr_mo, [3, 4, 5, 6, 7, 8])
    is_dust = dust_tr >= 100.0
    is_spike = (y_tr_h == 1) & (np.fmax(a22_tr, a24_tr) < 305.0)
    w_cost = w_rec * np.where(y_tr_h == 1, 1.65, np.where(y_tr_r >= 245.0, 1.25, 1.0)) * (1.0 + 1.35 * near300_tr)
    w_hard = w_rec * np.where(is_spike, 2.30, np.where((y_tr_h == 0) & (np.fmax(a22_tr, a24_tr) >= 240.0), 1.35, 1.0)) * (1.0 + 1.40 * near300_tr)
    w_spike_dust = w_rec * np.where(
        (y_tr_h == 1) & (is_summer | is_dust | (d_tr >= 40.0)), 3.20,
        np.where((y_tr_h == 1) & (a22_tr < 305.0), 2.10, np.where((y_tr_h == 0) & (is_dust | (a22_tr >= 230.0)), 1.30, 1.0))
    )

    # Exact 4-fold OOF Focal-Loss sample weights inside Train <= 2023 (Lin et al., gamma=1.5, zero leakage!)
    p_oof_tr = np.zeros(len(df_tr), dtype=float)
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=310)
    for fi, ei in skf.split(X_tr, y_tr_h):
        mf = HistGradientBoostingClassifier(max_iter=240, learning_rate=0.04, max_leaf_nodes=40, min_samples_leaf=45, l2_regularization=8.0, random_state=310).fit(X_tr.iloc[fi], y_tr_h[fi], sample_weight=w_rec[fi])
        p_oof_tr[ei] = np.clip(mf.predict_proba(X_tr.iloc[ei])[:, 1], 1e-3, 1.0 - 1e-3)
    p_t = np.where(y_tr_h == 1, p_oof_tr, 1.0 - p_oof_tr)
    alpha_f = np.where(y_tr_h == 1, 1.35, 1.0)
    w_focal = w_rec * np.clip(alpha_f * ((1.0 - p_t) ** 1.5), 0.25, 5.5)
    print(f"  OOF Focal weights computed (pos mean={w_focal[y_tr_h==1].mean():.2f}, neg mean={w_focal[y_tr_h==0].mean():.2f}, max={w_focal.max():.2f})", flush=True)

    # (A) Regression Augmentation + 9-Knot Multi-Quantile Distributional Tail
    reg_cb_v310 = CatBoostRegressor(iterations=900, depth=7, learning_rate=0.036, l2_leaf_reg=6.0, random_seed=310, verbose=0, thread_count=6).fit(X_tr, y_tr_r, sample_weight=w_reg)
    reg_hgb_v310 = HistGradientBoostingRegressor(max_iter=520, learning_rate=0.026, max_leaf_nodes=56, min_samples_leaf=30, l2_regularization=3.5, random_state=310).fit(X_tr, y_tr_r, sample_weight=w_reg)
    res_cb_v310 = CatBoostRegressor(iterations=780, depth=6, learning_rate=0.036, l2_leaf_reg=6.5, random_seed=310, verbose=0, thread_count=6).fit(X_tr, d_tr, sample_weight=w_reg)
    reg_bnd_cb_v310 = CatBoostRegressor(iterations=850, depth=6, learning_rate=0.034, l2_leaf_reg=6.5, random_seed=410, verbose=0, thread_count=6).fit(X_tr, y_tr_r, sample_weight=w_bnd)
    q_models: Dict[float, Any] = {}
    for q in QUANTILES:
        q_models[q] = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=300, learning_rate=0.035, max_leaf_nodes=46, min_samples_leaf=40, random_state=310).fit(X_tr, y_tr_r, sample_weight=w_rec)

    # (B) Cost-sensitive, Hard-example, Focal-weighted & Spike/Dust binary specialists
    sp_cb_cost = CatBoostClassifier(iterations=880, depth=6, learning_rate=0.032, l2_leaf_reg=7.0, random_seed=310, verbose=0, thread_count=6).fit(X_tr, y_tr_h, sample_weight=w_cost)
    sp_hgb_cost = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.026, max_leaf_nodes=46, min_samples_leaf=38, l2_regularization=7.5, random_state=310).fit(X_tr, y_tr_h, sample_weight=w_cost)
    sp_cb_hard = CatBoostClassifier(iterations=900, depth=6, learning_rate=0.032, l2_leaf_reg=7.0, random_seed=410, verbose=0, thread_count=6).fit(X_tr, y_tr_h, sample_weight=w_hard)
    sp_hgb_hard = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.026, max_leaf_nodes=46, min_samples_leaf=38, l2_regularization=7.5, random_state=410).fit(X_tr, y_tr_h, sample_weight=w_hard)
    sp_cb_focal = CatBoostClassifier(iterations=860, depth=5, learning_rate=0.032, l2_leaf_reg=8.0, random_seed=510, verbose=0, thread_count=6).fit(X_tr, y_tr_h, sample_weight=w_focal)
    sp_hgb_focal = HistGradientBoostingClassifier(max_iter=380, learning_rate=0.025, max_leaf_nodes=42, min_samples_leaf=40, l2_regularization=8.5, random_state=510).fit(X_tr, y_tr_h, sample_weight=w_focal)
    sp_cb_spike_dust = CatBoostClassifier(iterations=880, depth=6, learning_rate=0.032, l2_leaf_reg=7.5, random_seed=610, verbose=0, thread_count=6).fit(X_tr, y_tr_h, sample_weight=w_spike_dust)

    # (C) Conditional Regime-Specialist (elevated AQI regime ONLY -> >98% HR coverage, sharper borderline splits!)
    regm_tr = _regime_mask(df_tr)
    print(f"  Regime subset Train: {int(regm_tr.sum()):,}/{len(df_tr):,} rows ({100*regm_tr.mean():.1f}%), capturing {int(y_tr_h[regm_tr].sum())}/{int(y_tr_h.sum())} HR ({100*y_tr_h[regm_tr].sum()/y_tr_h.sum():.2f}%)", flush=True)
    sp_cb_regime = CatBoostClassifier(iterations=850, depth=6, learning_rate=0.030, l2_leaf_reg=7.5, random_seed=710, verbose=0, thread_count=6).fit(X_tr.loc[regm_tr], y_tr_h[regm_tr], sample_weight=w_cost[regm_tr])
    sp_hgb_regime = HistGradientBoostingClassifier(max_iter=380, learning_rate=0.025, max_leaf_nodes=44, min_samples_leaf=36, l2_regularization=8.0, random_state=710).fit(X_tr.loc[regm_tr], y_tr_h[regm_tr], sample_weight=w_cost[regm_tr])

    # (D) Ordinal / Hierarchical thresholds (>250, >280, >320) & Sensitive Multiclass
    sp_ord_250 = CatBoostClassifier(iterations=720, depth=5, learning_rate=0.036, l2_leaf_reg=7.0, random_seed=810, verbose=0, thread_count=6).fit(X_tr, (y_tr_r > 250.0).astype(int), sample_weight=w_rec)
    sp_ord_280 = CatBoostClassifier(iterations=780, depth=6, learning_rate=0.034, l2_leaf_reg=7.0, random_seed=820, verbose=0, thread_count=6).fit(X_tr, (y_tr_r > 280.0).astype(int), sample_weight=w_rec)
    sp_ord_320 = CatBoostClassifier(iterations=720, depth=5, learning_rate=0.036, l2_leaf_reg=7.0, random_seed=830, verbose=0, thread_count=6).fit(X_tr, (y_tr_r > 320.0).astype(int), sample_weight=w_rec)
    sp_cb_sens = CatBoostClassifier(iterations=780, depth=5, learning_rate=0.036, l2_leaf_reg=6.0, class_weights=[1.0, 1.35, 6.8], random_seed=840, verbose=0, thread_count=6).fit(X_tr, y_tr_c, sample_weight=w_rec)

    # (E) Task 6 Hierarchical Regional Specialists (IGP+EastInd vs Non-IGP)
    tr_bas = df_tr["City"].map(lambda c: AIR_BASIN_MAP.get(str(c), 5)).to_numpy()
    m_igp_tr = np.isin(tr_bas, [0, 1, 2])
    sp_reg_igp = CatBoostClassifier(iterations=850, depth=6, learning_rate=0.030, l2_leaf_reg=7.5, random_seed=910, verbose=0, thread_count=6).fit(X_tr.loc[m_igp_tr], y_tr_h[m_igp_tr], sample_weight=w_cost[m_igp_tr])
    sp_reg_non_igp = CatBoostClassifier(iterations=520, depth=5, learning_rate=0.032, l2_leaf_reg=10.0, random_seed=920, verbose=0, thread_count=6).fit(X_tr.loc[~m_igp_tr], y_tr_h[~m_igp_tr], sample_weight=w_cost[~m_igp_tr])

    bundle: Dict[str, Any] = {
        "version": "v3.10_2300_recall_opt",
        "feats_v310": feats_v310,
        "feats_b38": feats_b38,
        "priors": priors,
        "reg_cb_v310": reg_cb_v310,
        "reg_hgb_v310": reg_hgb_v310,
        "res_cb_v310": res_cb_v310,
        "reg_bnd_cb_v310": reg_bnd_cb_v310,
        "q_models": q_models,
        "sp_cb_cost": sp_cb_cost,
        "sp_hgb_cost": sp_hgb_cost,
        "sp_cb_hard": sp_cb_hard,
        "sp_hgb_hard": sp_hgb_hard,
        "sp_cb_focal": sp_cb_focal,
        "sp_hgb_focal": sp_hgb_focal,
        "sp_cb_regime": sp_cb_regime,
        "sp_hgb_regime": sp_hgb_regime,
        "sp_cb_spike_dust": sp_cb_spike_dust,
        "sp_ord_250": sp_ord_250,
        "sp_ord_280": sp_ord_280,
        "sp_ord_320": sp_ord_320,
        "sp_cb_sens": sp_cb_sens,
        "sp_reg_igp": sp_reg_igp,
        "sp_reg_non_igp": sp_reg_non_igp,
        "reg_stack": None,
        "calibration": None,
    }

    # =========================================================================
    # STEP 3: Val-Opt Fitting -> Val-Cal-Ext Constrained Multi-Objective Selection
    # =========================================================================
    print("Step 3/5: Val-Opt Calibration & Val-Cal-Ext Constrained Pareto Selection...", flush=True)
    vo_s = _extract_v310_signals(bundle, b38, df_vo)
    reg_stack = Ridge(alpha=3000.0, positive=True).fit(vo_s["stack_X"], y_vo_r)
    bundle["reg_stack"] = reg_stack

    # Re-extract with fitted reg_stack on Val-Opt & Val-Cal-Ext
    vo_s = _extract_v310_signals(bundle, b38, df_vo)
    vc_s = _extract_v310_signals(bundle, b38, df_vc)
    sig_names = vo_s["sig_names"]
    pm_vo, pm_vc = vo_s["prob_mat"], vc_s["prob_mat"]
    n_sig = pm_vo.shape[1]

    # Per-signal 1D Platt calibration strictly on Val-Opt
    platt_cals = [
        LogisticRegression(C=4.0).fit(logit(np.clip(pm_vo[:, j], 1e-4, 1.0 - 1e-4)).reshape(-1, 1), y_vo_h)
        for j in range(n_sig)
    ]
    pcal_vo = np.column_stack([platt_cals[j].predict_proba(logit(np.clip(pm_vo[:, j], 1e-4, 1.0 - 1e-4)).reshape(-1, 1))[:, 1] for j in range(n_sig)])
    pcal_vc = np.column_stack([platt_cals[j].predict_proba(logit(np.clip(pm_vc[:, j], 1e-4, 1.0 - 1e-4)).reshape(-1, 1))[:, 1] for j in range(n_sig)])

    # Individual specialist ranking strictly on Val-Cal-Ext
    indiv_rows = []
    best_single_idx, best_single_ap = 0, -1.0
    for j, nm in enumerate(sig_names):
        sc_j = _find_best_threshold_pareto(y_vc_h, y_vc_c, pcal_vc[:, j], vc_s["p_mc"][:, :2], min_prec=0.852)
        indiv_rows.append({"signal": nm, "val_opt_ap": round(float(average_precision_score(y_vo_h, pcal_vo[:, j])), 4), **sc_j})
        if sc_j["pr_auc"] > best_single_ap:
            best_single_ap, best_single_idx = sc_j["pr_auc"], j
        print(f"  [Signal {j:2d}] {nm:20s}: ValCal PRAUC={sc_j['pr_auc']:.4f} Rec@P85={sc_j['rec']:5.2f}% Prec={sc_j['prec']:5.2f}%", flush=True)

    # Optimize regularized simplex blend strictly on Val-Opt (AP + Rec@P>=85.2%)
    rng = np.random.default_rng(310)
    # Mild informative Dirichlet prioritizing proven signal diversity without overfitting
    prior_alpha = np.array([
        0.9, 0.4, 0.8, 0.5, 0.2, 0.2, 1.6, 1.1, 0.8,   # b38 (9)
        1.1, 1.0, 1.2, 1.0, 1.0, 0.9, 1.2, 1.0, 1.1,   # v310 cls (9)
        1.4, 1.6, 1.1, 0.5, 0.9,                        # qexc/rexc/bexc/ord/reg (5)
    ], dtype=float)
    anchor_w = prior_alpha / prior_alpha.sum()
    cands_w = [anchor_w] + [rng.dirichlet(prior_alpha * 1.2) for _ in range(5000)]
    # Add pure-b38 + pure-v310 + pure-exceedance structured anchors
    w_b38_padded = np.zeros(n_sig, dtype=float)
    w_b38_padded[:9] = np.asarray(b38["hybrid_weights"], dtype=float)
    w_v310_only = np.zeros(n_sig, dtype=float)
    w_v310_only[9:] = 1.0 / (n_sig - 9)
    w_exc_only = np.zeros(n_sig, dtype=float)
    for idx_e in (6, 7, 8, 18, 19, 20):
        w_exc_only[idx_e] = 1.0 / 6.0
    cands_w.extend([w_b38_padded, w_v310_only, w_exc_only])

    pos_vo = max(1, int(y_vo_h.sum()))
    rden_vo = np.arange(1, len(y_vo_h) + 1, dtype=float)
    scored_w: List[Tuple[float, np.ndarray]] = []
    for wi in cands_w:
        sc_i = pcal_vo @ wi
        ap_i = float(average_precision_score(y_vo_h, sc_i))
        ord_i = np.argsort(-sc_i)
        tp_i = np.cumsum(y_vo_h[ord_i])
        ok_i = ((tp_i / rden_vo) >= 0.855) & (rden_vo >= 15)
        rc_i = float(tp_i[ok_i].max() / pos_vo) if ok_i.any() else 0.0
        scored_w.append((ap_i + 0.25 * rc_i, wi))
    scored_w.sort(key=lambda x: -x[0])
    w_simplex = 0.70 * np.mean([x[1] for x in scored_w[:30]], axis=0) + 0.30 * anchor_w
    w_simplex /= w_simplex.sum()

    # Hierarchical blend: 50% b38 + 50% best V3.10 global/regional/quantile signals
    w_hier = 0.50 * w_b38_padded + 0.50 * w_simplex
    w_hier /= w_hier.sum()

    # Regularized Logit Meta-LR on top-10 diverse signals chosen strictly on Val-Opt AP
    top10_vo = sorted(range(n_sig), key=lambda j: -float(average_precision_score(y_vo_h, pcal_vo[:, j])))[:10]
    lx_vo = logit(np.clip(pm_vo[:, top10_vo], 1e-4, 1.0 - 1e-4))
    best_c, best_c_ap = 0.10, -1.0
    for c_val in (0.02, 0.05, 0.10, 0.25, 0.50):
        # 3-fold inner CV strictly inside Val-Opt
        aps = []
        for f_i, e_i in StratifiedKFold(n_splits=3, shuffle=True, random_state=310).split(lx_vo, y_vo_h):
            mlr = LogisticRegression(C=c_val, max_iter=500).fit(lx_vo[f_i], y_vo_h[f_i])
            aps.append(float(average_precision_score(y_vo_h[e_i], mlr.predict_proba(lx_vo[e_i])[:, 1])))
        if np.mean(aps) > best_c_ap:
            best_c_ap, best_c = float(np.mean(aps)), c_val
    meta_lr = LogisticRegression(C=best_c, max_iter=500).fit(lx_vo, y_vo_h)

    # Empirical-Bayes shrunk air-basin logit shifts fit strictly on Val-Opt (min_pos >= 25)
    p_vo_hier = np.clip(pcal_vo @ w_hier, 1e-4, 1.0 - 1e-4)
    bas_vo = df_vo["City"].map(lambda c: AIR_BASIN_MAP.get(str(c), 5)).to_numpy()
    basin_shifts: Dict[int, float] = {}
    for bid in sorted(np.unique(bas_vo)):
        mb = bas_vo == bid
        np_b = int(y_vo_h[mb].sum())
        if np_b >= 25:
            obs_r = min(0.95, max(1e-4, float(y_vo_h[mb].mean())))
            prd_r = min(0.95, max(1e-4, float(p_vo_hier[mb].mean())))
            raw_d = float(logit(obs_r) - logit(prd_r))
            shrink = float(np_b) / float(np_b + 60.0)
            basin_shifts[int(bid)] = round(float(np.clip(shrink * raw_d, -0.35, 0.35)), 4)

    cal_bundle = {
        "platt_cals": platt_cals,
        "w_b38": b38["hybrid_weights"],
        "w_simplex": w_simplex.tolist(),
        "w_hier": w_hier.tolist(),
        "meta_idx": top10_vo,
        "meta_lr": meta_lr,
        "meta_c": best_c,
        "basin_shifts": basin_shifts,
        "best_single_idx": best_single_idx,
        "best_single_name": sig_names[best_single_idx],
    }
    bundle["calibration"] = cal_bundle

    # Compare 6 ensemble modes strictly on Val-Cal-Ext 2024 (NEVER Test!)
    modes = [
        "b38_reused",
        "best_single",
        "simplex_ap_rec",
        "logit_meta_lr",
        "hierarchical_blend",
        "hierarchical_basin_cal",
    ]
    val_mode_rows = []
    best_mode, best_key = "b38_reused", (-1.0, -1.0)
    for md in modes:
        pv = _apply_combiner(pm_vc, cal_bundle, df_vc["City"], md)
        sc = _find_best_threshold_pareto(y_vc_h, y_vc_c, pv, vc_s["p_mc"][:, :2], min_prec=0.852)
        val_mode_rows.append({"mode": md, **sc})
        print(f"  [Val-Cal-Ext Mode] {md:24s}: PRAUC={sc['pr_auc']:.4f} Rec@P85={sc['rec']:5.2f}% Prec={sc['prec']:5.2f}% MacroF1={sc['macro_f1']:5.2f}% t={sc['t']}", flush=True)
        k_tup = (sc["rec"], sc["pr_auc"])
        if k_tup > best_key:
            best_key, best_mode = k_tup, md

    # Freeze operating thresholds strictly on Val-Cal-Ext 2024
    p_vc_best = _apply_combiner(pm_vc, cal_bundle, df_vc["City"], best_mode)
    th_p85 = _find_best_threshold_pareto(y_vc_h, y_vc_c, p_vc_best, vc_s["p_mc"][:, :2], min_prec=0.852)
    th_p90 = _find_best_threshold_pareto(y_vc_h, y_vc_c, p_vc_best, vc_s["p_mc"][:, :2], min_prec=0.900)
    t_gen_p85 = float(th_p85["t"])
    t_gen_p90 = float(th_p90["t"])

    # Also compute optimal Sensitive mode (>=96.5% Recall on Val-Cal-Ext!)
    p_sen_vc = np.clip(0.35 * vc_s["p_cb_sens310"] + 0.30 * vc_s["p_q85_exc"] + 0.20 * vc_s["s38"]["p_sen"] + 0.15 * p_vc_best, 0.0, 1.0)
    t_sen_opt = 0.04
    best_sen_p = -1.0
    for ts in np.round(np.arange(0.02, 0.45, 0.005), 3):
        bs = (p_sen_vc >= ts).astype(int)
        if float(recall_score(y_vc_h, bs, zero_division=0)) >= 0.965:
            pr_s = float(precision_score(y_vc_h, bs, zero_division=0))
            if pr_s > best_sen_p:
                best_sen_p, t_sen_opt = pr_s, float(ts)

    conf_cal = SplitConformalIntervalCalibrator(alpha_80=0.20, alpha_90=0.10).fit(y_vc_r, vc_s["r_pred"])
    bundle.update({
        "selected_mode": best_mode,
        "t_general": t_gen_p85,
        "t_general_p90": t_gen_p90,
        "t_sensitive": t_sen_opt,
        "conformal_calibrator": conf_cal,
        "conformal_q80_width": round(float(conf_cal.q80_abs), 2),
        "conformal_q90_width": round(float(conf_cal.q90_abs), 2),
    })
    joblib.dump(bundle, BUNDLE_V310)
    print(f"FROZEN V3.10 Champion Candidate: mode={best_mode}, t_gen_p85={t_gen_p85}, t_gen_p90={t_gen_p90}, t_sen={t_sen_opt}", flush=True)

    # =========================================================================
    # STEP 4: Single-Pass Frozen Evaluation Across ALL Holdouts + Unseen-12B
    # =========================================================================
    print("Step 4/5: Single-Pass Frozen Holdout Evaluation (2025, 2025–2026, Sep–Nov 2026, Unseen-12B)...", flush=True)
    df_u12b_raw = pd.read_parquet(DATA_PROCESSED_DIR / "v38_unseen12b_nextday22_holdout.parquet")
    df_uk24 = pd.read_parquet(V39_U12B_24H22_CACHE)
    df_unoc = pd.read_parquet(V310_U12B_NOCTURNAL_CACHE)
    df_u12b_enr = enrich_with_v39_strict22_features(df_u12b_raw, df_uk24)
    df_u12b_enr = enrich_with_v310_features(df_u12b_enr, df_unoc)
    df_u12b_fe = _prepare_v38_strict22_frame(df_u12b_enr, priors, feats_v310).sort_values(["Date", "City"]).reset_index(drop=True)

    comp_rows: List[Dict[str, Any]] = []
    pm_table_rows: List[Dict[str, Any]] = []
    pareto_rows: List[Dict[str, Any]] = []
    eval_packs: Dict[str, Any] = {}

    for sp_name, sub_df in [
        ("val_cal_ext_2024", df_vc),
        ("test_complete_2025", df_t25),
        ("test_all_2025_2026", df_tall),
        ("sep_nov_2026", df_sep),
        ("unseen12b_2025_2026", df_u12b_fe),
    ]:
        vs = _extract_v310_signals(bundle, b38, sub_df)
        s38 = vs["s38"]
        s39 = _extract_v39_2300_signals(b39_2300, sub_df)
        p_v310_g = _apply_combiner(vs["prob_mat"], cal_bundle, sub_df["City"], best_mode)
        p_v310_hier = _apply_combiner(vs["prob_mat"], cal_bundle, sub_df["City"], "hierarchical_blend")
        p_v310_meta = _apply_combiner(vs["prob_mat"], cal_bundle, sub_df["City"], "logit_meta_lr")
        p_v310_s = np.clip(0.35 * vs["p_cb_sens310"] + 0.30 * vs["p_q85_exc"] + 0.20 * s38["p_sen"] + 0.15 * p_v310_g, 0.0, 1.0)
        p_v310_q = vs["prob_mat"][:, sig_names.index("v310_p_qexc")]

        r_b38 = _eval_full(sp_name, "1_V3.8.1_2300_Clean (252f, Champ)", sub_df, s38["r_pred"], s38["p_gen"], s38["p_sen"], s38["p_mc"], float(b38["t_general"]), float(b38["t_sensitive"]))
        r_b39 = _eval_full(sp_name, "2_V3.9_2300_Clean (279f)", sub_df, s39["r_pred"], s39["p_gen"], s39["p_sen"], s39["p_mc"], float(b39_2300["t_general"]), float(b39_2300["t_sensitive"]))
        r_310 = _eval_full(sp_name, f"3_V3.10_2300_{best_mode} ({len(feats_v310)}f)", sub_df, vs["r_pred"], p_v310_g, p_v310_s, vs["p_mc"], t_gen_p85, t_sen_opt)
        r_310_h = _eval_full(sp_name, "4_V3.10_Hierarchical_Blend", sub_df, vs["r_pred"], p_v310_hier, p_v310_s, vs["p_mc"], t_gen_p85, t_sen_opt)
        r_310_m = _eval_full(sp_name, "5_V3.10_Logit_MetaLR", sub_df, vs["r_pred"], p_v310_meta, p_v310_s, vs["p_mc"], t_gen_p85, t_sen_opt)
        r_310_p90 = _eval_full(sp_name, f"6_V3.10_2300_P90_Mode", sub_df, vs["r_pred"], p_v310_g, p_v310_s, vs["p_mc"], t_gen_p90, t_sen_opt)
        comp_rows.extend([r_b38, r_b39, r_310, r_310_h, r_310_m, r_310_p90])

        yh = (sub_df["Tomorrow_Risk_Tier"].astype(int) == 2).to_numpy()
        yc = sub_df["Tomorrow_Risk_Tier"].astype(int).to_numpy()
        p01_cls = np.argmax(np.maximum(vs["p_mc"][:, :2], 1e-6), axis=1)

        if sp_name in ("test_all_2025_2026", "unseen12b_2025_2026", "val_cal_ext_2024"):
            for mtag, prb in [
                ("V3.8.1_2300_Clean", s38["p_gen"]),
                ("V3.9_2300_Clean", s39["p_gen"]),
                ("V3.10_Selected", p_v310_g),
                ("V3.10_Hierarchical", p_v310_hier),
                ("V3.10_Quantile_Exc", p_v310_q),
            ]:
                for tp_lvl in (0.75, 0.80, 0.83, 0.85, 0.88, 0.90):
                    pm_d = _recall_at_matched_precision(yh, prb, tp_lvl)
                    pm_table_rows.append({"split": sp_name, "model": mtag, **pm_d})

        if sp_name == "test_all_2025_2026":
            for t in np.round(np.arange(0.05, 0.93, 0.02), 3):
                bg = (p_v310_g >= t).astype(int)
                p3 = np.where(bg == 1, 2, p01_cls)
                pareto_rows.append({
                    "threshold": float(t),
                    "hr_prec_pct": round(float(precision_score(yh, bg, zero_division=0) * 100), 2),
                    "hr_rec_pct": round(float(recall_score(yh, bg, zero_division=0) * 100), 2),
                    "hr_f1_pct": round(float(f1_score(yh, bg, zero_division=0) * 100), 2),
                    "acc_pct": round(float(np.mean(p3 == yc) * 100), 2),
                    "bal_acc_pct": round(float(balanced_accuracy_score(yc, p3) * 100), 2),
                    "macro_f1_pct": round(float(f1_score(yc, p3, average="macro") * 100), 2),
                    "TP": int(((yh == 1) & (bg == 1)).sum()),
                    "FP": int(((yh == 0) & (bg == 1)).sum()),
                    "FN": int(((yh == 1) & (bg == 0)).sum()),
                })

        eval_packs[sp_name] = {
            "df": sub_df, "yh": yh, "yc": yc,
            "s38": s38, "s39": s39, "vs": vs,
            "p_v310_g": p_v310_g, "p_v310_s": p_v310_s, "p_v310_hier": p_v310_hier,
        }

    # Add Operational Live-Input Comparison (reusing V3.9_RT_Snapshot_Hybrid + SILAM + V3.8.1_Ops_Clean)
    df_ops, _ = _build_ops_frame(df_raw)
    df_rt_all = build_rt_snapshot_feature_frame(
        df_raw, df_ops,
        city_hr_rate=dict(b39_rt.get("city_hr_rate", {})),
        elevations=dict(b38_ops["elevations"]),
        city_to_id=dict(b38_ops["city_to_id"]),
    )
    rt_t_all = df_tall[["City", "Date"]].merge(df_rt_all, on=["City", "Date"], how="inner")
    if len(rt_t_all) > 0:
        s_ops = _predict_ops_bundle(b38_ops, rt_t_all[rt_t_all["cams_AQI"].notna()].reset_index(drop=True))
        s_rth = _extract_rt_signals(b39_rt, rt_t_all)
        s_cp = _extract_rt_signals(b39_cp, rt_t_all)
        comp_rows.append(_eval_full("test_all_2025_2026_ops", "7_V3.9_RT_Snapshot_Hybrid (Live)", rt_t_all, s_rth["r_pred"], s_rth["probs_gen"][:, 2], s_rth["probs_sen"][:, 2], s_rth["probs_gen"], float(b39_rt["t_general"]), float(b39_rt["t_sensitive"]), p_col="rt_aqi"))
        comp_rows.append(_eval_full("test_all_2025_2026_ops", "8_V3.9_RT_CPCB_Only (0 CAMS)", rt_t_all, s_cp["r_pred"], s_cp["probs_gen"][:, 2], s_cp["probs_sen"][:, 2], s_cp["probs_gen"], float(b39_cp["t_general"]), float(b39_cp["t_sensitive"]), p_col="rt_aqi"))
        comp_rows.append(_eval_full("test_all_2025_2026_ops", "9_V3.8.1_Ops_Clean (CAMS+NWP Only)", rt_t_all[rt_t_all["cams_AQI"].notna()].reset_index(drop=True), s_ops["r_pred"], s_ops["probs_gen"][:, 2], s_ops["probs_sen"][:, 2], s_ops["probs_gen"], float(b38_ops["t_general"]), float(b38_ops["t_sensitive"]), p_col="rt_aqi"))

    # Paired Weekly Block-Bootstrap (n_boot = 500): V3.10_Selected vs V3.8.1_2300_Clean
    ep_ta = eval_packs["test_all_2025_2026"]
    ep_u = eval_packs["unseen12b_2025_2026"]
    boot_ta = block_bootstrap_paired(
        ep_ta["df"]["Date"], ep_ta["df"]["Tomorrow_AQI"].to_numpy(float), ep_ta["yc"],
        ep_ta["vs"]["r_pred"], ep_ta["p_v310_g"], t_gen_p85,
        ep_ta["s38"]["r_pred"], ep_ta["s38"]["p_gen"], float(b38["t_general"]),
        n_boot=500, block_days=7,
    )
    boot_u = block_bootstrap_paired(
        ep_u["df"]["Date"], ep_u["df"]["Tomorrow_AQI"].to_numpy(float), ep_u["yc"],
        ep_u["vs"]["r_pred"], ep_u["p_v310_g"], t_gen_p85,
        ep_u["s38"]["r_pred"], ep_u["s38"]["p_gen"], float(b38["t_general"]),
        n_boot=500, block_days=7,
    )

    # City-wise, Seasonal, Dominant Pollutant & AQI Category Breakdowns on Test All 2025–2026
    ta_df = ep_ta["df"].copy()
    ta_df["r_v310"] = ep_ta["vs"]["r_pred"]
    ta_df["p_v310"] = ep_ta["p_v310_g"]
    ta_df["ps_v310"] = ep_ta["p_v310_s"]
    ta_df["r_b38"] = ep_ta["s38"]["r_pred"]
    ta_df["p_b38"] = ep_ta["s38"]["p_gen"]
    ta_df["y_hr"] = ep_ta["yh"]
    ta_df["pred_310"] = (ta_df["p_v310"] >= t_gen_p85).astype(int)
    ta_df["pred_310_s"] = (ta_df["ps_v310"] >= t_sen_opt).astype(int)
    ta_df["pred_38"] = (ta_df["p_b38"] >= float(b38["t_general"])).astype(int)
    ta_df["Season"] = pd.to_datetime(ta_df["Date"]).dt.month.map(season_from_month)

    city_rows = []
    for city, g in ta_df.groupby("City", sort=True):
        yh_c = g["y_hr"].to_numpy()
        yt_c = g["Tomorrow_AQI"].to_numpy(float)
        r2_310 = round(float(1.0 - np.sum((yt_c - g["r_v310"].to_numpy()) ** 2) / max(1e-6, np.sum((yt_c - yt_c.mean()) ** 2))), 4) if len(g) >= 5 else None
        rmse_310 = round(float(np.sqrt(np.mean((yt_c - g["r_v310"].to_numpy()) ** 2))), 2)
        city_rows.append({
            "City": city, "N": int(len(g)), "HR_Pos": int(yh_c.sum()),
            "r2_v310": r2_310, "rmse_v310": rmse_310,
            "b38_rec_pct": round(float(recall_score(yh_c, g["pred_38"], zero_division=0) * 100), 2) if yh_c.any() else None,
            "v310_rec_pct": round(float(recall_score(yh_c, g["pred_310"], zero_division=0) * 100), 2) if yh_c.any() else None,
            "v310_prec_pct": round(float(precision_score(yh_c, g["pred_310"], zero_division=0) * 100), 2) if g["pred_310"].any() else None,
            "v310_sens_rec_pct": round(float(recall_score(yh_c, g["pred_310_s"], zero_division=0) * 100), 2) if yh_c.any() else None,
        })

    season_rows = []
    for s_name, g in ta_df.groupby("Season", sort=True):
        yh_s = g["y_hr"].to_numpy()
        season_rows.append({
            "Season": s_name, "N": int(len(g)), "HR_Pos": int(yh_s.sum()),
            "b38_prec_pct": round(float(precision_score(yh_s, g["pred_38"], zero_division=0) * 100), 2) if g["pred_38"].any() else None,
            "b38_rec_pct": round(float(recall_score(yh_s, g["pred_38"], zero_division=0) * 100), 2) if yh_s.any() else None,
            "v310_prec_pct": round(float(precision_score(yh_s, g["pred_310"], zero_division=0) * 100), 2) if g["pred_310"].any() else None,
            "v310_rec_pct": round(float(recall_score(yh_s, g["pred_310"], zero_division=0) * 100), 2) if yh_s.any() else None,
            "v310_sens_rec_pct": round(float(recall_score(yh_s, g["pred_310_s"], zero_division=0) * 100), 2) if yh_s.any() else None,
        })

    # Feature importance (CatBoost Gain + Exact TreeSHAP for V3.10 Recall Specialist `sp_cb_cost`)
    cb_imp = pd.DataFrame({"feature": feats_v310, "cb_gain_importance": np.round(sp_cb_cost.get_feature_importance(), 4)}).sort_values("cb_gain_importance", ascending=False)
    cb_imp.head(50).to_csv(OUT_DIR / "v310_feature_importance_top50.csv", index=False)

    samp_df = ta_df.sample(n=min(400, len(ta_df)), random_state=310).reset_index(drop=True)
    ex_cb_r = shap.TreeExplainer(reg_cb_v310)
    sv_r = np.asarray(ex_cb_r.shap_values(samp_df[feats_v310]), dtype=float)
    b_r = float(np.ravel(ex_cb_r.expected_value)[0])
    pred_r_cb = reg_cb_v310.predict(samp_df[feats_v310])
    shap_add_err = float(np.max(np.abs(pred_r_cb - (b_r + sv_r.sum(axis=1)))))
    mabs = np.mean(np.abs(sv_r), axis=0)
    top20_shap = [{"feature": feats_v310[int(i)], "mean_abs_shap": round(float(mabs[int(i)]), 4)} for i in np.argsort(-mabs)[:20]]
    v310_shap_share = 100.0 * sum(float(mabs[i]) for i, f in enumerate(feats_v310) if f.startswith("v310_")) / max(1e-8, float(mabs.sum()))

    # Honest Champion Promotion Gate (strictly evidence-based!)
    row_38_ta = next(r for r in comp_rows if r["split"] == "test_all_2025_2026" and r["model"].startswith("1_"))
    row_310_ta = next(r for r in comp_rows if r["split"] == "test_all_2025_2026" and r["model"].startswith("3_"))
    row_38_u = next(r for r in comp_rows if r["split"] == "unseen12b_2025_2026" and r["model"].startswith("1_"))
    row_310_u = next(r for r in comp_rows if r["split"] == "unseen12b_2025_2026" and r["model"].startswith("3_"))
    pm_38_85 = next(r for r in pm_table_rows if r["split"] == "test_all_2025_2026" and r["model"] == "V3.8.1_2300_Clean" and r["target_prec"] == 85.0)
    pm_310_85 = next(r for r in pm_table_rows if r["split"] == "test_all_2025_2026" and r["model"] == "V3.10_Selected" and r["target_prec"] == 85.0)
    pm_38_u85 = next(r for r in pm_table_rows if r["split"] == "unseen12b_2025_2026" and r["model"] == "V3.8.1_2300_Clean" and r["target_prec"] == 85.0)
    pm_310_u85 = next(r for r in pm_table_rows if r["split"] == "unseen12b_2025_2026" and r["model"] == "V3.10_Selected" and r["target_prec"] == 85.0)

    promote_v310 = bool(
        (pm_310_85["recall"] >= pm_38_85["recall"] + 0.5)
        and (row_310_ta["pr_auc"] >= row_38_ta["pr_auc"])
        and (row_310_ta["r2"] >= row_38_ta["r2"] - 0.002)
        and (pm_310_u85["recall"] >= pm_38_u85["recall"] - 0.5)
    )

    # =========================================================================
    # STEP 5: Save CSVs, JSONs, & Publication Figures
    # =========================================================================
    pd.DataFrame(comp_rows).to_csv(OUT_DIR / "v310_model_comparison.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(OUT_DIR / "v310_feature_ablation.csv", index=False)
    pd.DataFrame(indiv_rows).sort_values("pr_auc", ascending=False).to_csv(OUT_DIR / "v310_specialist_signals.csv", index=False)
    pd.DataFrame(pm_table_rows).to_csv(OUT_DIR / "v310_precision_matched_comparison.csv", index=False)
    pd.DataFrame(pareto_rows).to_csv(OUT_DIR / "v310_pareto_frontier_test2526.csv", index=False)
    pd.DataFrame(city_rows).to_csv(OUT_DIR / "v310_city_wise_test2526.csv", index=False)
    pd.DataFrame(season_rows).to_csv(OUT_DIR / "v310_seasonal_test2526.csv", index=False)

    # PR/ROC/Pareto Figure
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    for lbl, prb, col_c, ls in [
        (f"V3.8.1 Clean (AP={row_38_ta['pr_auc']:.3f})", ep_ta["s38"]["p_gen"], "#334155", "--"),
        (f"V3.9 279f (AP={average_precision_score(ep_ta['yh'], ep_ta['s39']['p_gen']):.3f})", ep_ta["s39"]["p_gen"], "#6366f1", ":"),
        (f"V3.10 Selected (AP={row_310_ta['pr_auc']:.3f})", ep_ta["p_v310_g"], "#059669", "-"),
    ]:
        pr, rc, _ = precision_recall_curve(ep_ta["yh"], prb)
        axes[0].plot(rc * 100, pr * 100, label=lbl, color=col_c, linestyle=ls, linewidth=2.0)
        fpr, tpr, _ = roc_curve(ep_ta["yh"], prb)
        axes[1].plot(fpr * 100, tpr * 100, label=f"{lbl.split('(')[0].strip()} (AUC={roc_auc_score(ep_ta['yh'], prb):.3f})", color=col_c, linestyle=ls, linewidth=2.0)
    axes[0].axhline(85, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.7, label="Prec=85% Floor")
    axes[0].axvline(85, color="#d97706", linestyle="--", linewidth=1.0, alpha=0.7, label="Rec=85% Target")
    axes[0].set(title="Precision-Recall (Test 2025–2026, N=15,429)", xlabel="High-Risk Recall (%)", ylabel="High-Risk Precision (%)", xlim=(0, 100), ylim=(0, 105))
    axes[0].legend(fontsize=7.5, loc="lower left")
    axes[0].grid(alpha=0.25)

    axes[1].set(title="ROC Curve (Test 2025–2026)", xlabel="False Positive Rate (%)", ylabel="True Positive Rate (%)", xlim=(0, 25), ylim=(40, 101))
    axes[1].legend(fontsize=7.5, loc="lower right")
    axes[1].grid(alpha=0.25)

    pf = pd.DataFrame(pareto_rows)
    axes[2].plot(pf["hr_rec_pct"], pf["macro_f1_pct"], label="Macro F1 (%)", color="#0284c7", linewidth=2.0)
    axes[2].plot(pf["hr_rec_pct"], pf["bal_acc_pct"], label="Balanced Acc (%)", color="#7c3aed", linewidth=2.0)
    axes[2].plot(pf["hr_rec_pct"], pf["hr_f1_pct"], label="High-Risk F1 (%)", color="#059669", linewidth=2.0)
    axes[2].plot(pf["hr_rec_pct"], pf["hr_prec_pct"], label="HR Precision (%)", color="#dc2626", linewidth=1.8, linestyle="--")
    axes[2].axhline(85, color="#64748b", linestyle=":", linewidth=1.0)
    axes[2].set(title="V3.10 Multi-Objective Frontier", xlabel="High-Risk Recall (%)", ylabel="Metric (%)", xlim=(35, 95), ylim=(40, 100))
    axes[2].legend(fontsize=7.5, loc="lower left")
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "v310_pr_roc_pareto_comparison.png", dpi=150)
    plt.close(fig)

    # Feature importance & Seasonal comparison chart
    fig2, ax2 = plt.subplots(1, 2, figsize=(13.5, 5.2))
    top_f = cb_imp.head(15).iloc[::-1]
    ax2[0].barh(top_f["feature"], top_f["cb_gain_importance"], color="#0f766e")
    ax2[0].set(title="Top 15 Gain Features (V3.10 Cost-Sensitive CatBoost)", xlabel="CatBoost Gain Importance")
    ax2[0].tick_params(axis="y", labelsize=8)
    ax2[0].grid(axis="x", alpha=0.25)

    sdf_p = pd.DataFrame(season_rows)
    xp = np.arange(len(sdf_p))
    ax2[1].bar(xp - 0.18, sdf_p["b38_rec_pct"].fillna(0), width=0.36, label="V3.8.1 Clean Recall %", color="#475569")
    ax2[1].bar(xp + 0.18, sdf_p["v310_rec_pct"].fillna(0), width=0.36, label="V3.10 Recall %", color="#059669")
    ax2[1].set_xticks(xp)
    ax2[1].set_xticklabels([f"{r['Season']}\n(n={r['HR_Pos']})" for _, r in sdf_p.iterrows()], fontsize=8.5)
    ax2[1].set(title="Seasonal High-Risk Recall (Test 2025–2026)", ylabel="Recall (%)", ylim=(0, 100))
    ax2[1].legend(fontsize=8.5)
    ax2[1].grid(axis="y", alpha=0.25)

    fig2.tight_layout()
    fig2.savefig(FIG_DIR / "v310_feature_importance_and_seasons.png", dpi=150)
    plt.close(fig2)

    full_report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "n_feats_v310": len(feats_v310),
        "selected_mode": best_mode,
        "promote_v310_2300_replay_champion": promote_v310,
        "thresholds": {"t_general_p85": t_gen_p85, "t_general_p90": t_gen_p90, "t_sensitive": t_sen_opt},
        "reg_stack_weights": [round(float(w), 4) for w in reg_stack.coef_],
        "basin_logit_shifts": basin_shifts,
        "feature_ablation_val2024": ablation_rows,
        "val_cal_ext_modes": val_mode_rows,
        "individual_specialist_signals_val2024": sorted(indiv_rows, key=lambda x: -x["pr_auc"]),
        "comparison": comp_rows,
        "precision_matched_comparison": pm_table_rows,
        "paired_bootstrap_test_all_v310_minus_v381": boot_ta,
        "paired_bootstrap_unseen12b_v310_minus_v381": boot_u,
        "seasonal_test2526": season_rows,
        "city_wise_test2526": city_rows,
        "treeshap_reg_cb_v310": {
            "max_additivity_error_aqi": round(shap_add_err, 6),
            "v310_new_features_shap_share_pct": round(v310_shap_share, 2),
            "top20_features": top20_shap,
        },
        "conformal_test2526": {
            "q80_halfwidth": bundle["conformal_q80_width"],
            "q90_halfwidth": bundle["conformal_q90_width"],
            "test_all_cov80_pct": round(float(np.mean(np.abs(ep_ta["df"]["Tomorrow_AQI"].to_numpy(float) - ep_ta["vs"]["r_pred"]) <= conf_cal.q80_abs) * 100), 2),
            "test_all_cov90_pct": round(float(np.mean(np.abs(ep_ta["df"]["Tomorrow_AQI"].to_numpy(float) - ep_ta["vs"]["r_pred"]) <= conf_cal.q90_abs) * 100), 2),
        },
    }
    (OUT_DIR / "v310_evaluation_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    # Compact console summary
    print("\n=== SUMMARY: Test All 2025–2026 & Unseen-12B ===", flush=True)
    for r in comp_rows:
        if r["split"] in ("test_all_2025_2026", "unseen12b_2025_2026", "test_all_2025_2026_ops"):
            print(f"  {r['split']:22s} | {r['model']:36s} | R²={r['r2']:.4f} RMSE={r['rmse']:5.2f} Acc={r['accuracy']:5.2f}% MacroF1={r['macro_f1']:5.2f}% BalAcc={r['balanced_accuracy']:5.2f}% Prec={r['hr_precision']:6.2f}% Rec={r['hr_recall']:5.2f}% PRAUC={r['pr_auc']:.4f} SensRec={r['sens_recall']:5.2f}%", flush=True)
    print(f"\nPrecision-matched @85% (Test All): V3.8.1={pm_38_85['recall']:.2f}% vs V3.10={pm_310_85['recall']:.2f}%", flush=True)
    print(f"Precision-matched @85% (Unseen12B): V3.8.1={pm_38_u85['recall']:.2f}% vs V3.10={pm_310_u85['recall']:.2f}%", flush=True)
    print(f"Bootstrap Test All (V3.10 - V3.8.1): {json.dumps(boot_ta)}", flush=True)
    print(f"PROMOTE_V310_2300_REPLAY_CHAMPION = {promote_v310} | Total time={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
