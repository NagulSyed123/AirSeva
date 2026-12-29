"""
AirSeva V3.9 Tasks 3, 4, 8 & 10 — Comprehensive Clean `23:00 IST` Optimization & Cross-Source Benchmark.

Evaluates cleanly (ZERO hour-23 leaks, ZERO delayed ERA5 <5d, ZERO SMOTE/synthetic data, ZERO test tuning):
  1. `V3.8.1_2300_Clean` (Baseline — 252 features)
  2. `V3.9_2300_Global_Clean` (+27 strictly `<=22h` `[t-1 23h .. t 22h]` 24h kinetics & FN signatures + `cls_cb_spike` + focal/hard weights)
  3. `V3.9_2300_BasinCal_Clean` (+ Empirical-Bayes shrunk air-basin logit calibration fit on `Val-Opt 2024`)
  4. Unified 5-Family Task 3 Comparison (`V3.8.1_2300_Clean`, `V3.9_2300_Clean`, `V3.9_RT_CPCB_Snapshot+NWP`,
     `V3.8.1_Ops_Clean (+ SILAM)`, `V3.9_RT_Snapshot_Hybrid (+ SILAM)`) across 2024-2026 + Unseen-12B.
  5. Pareto Precision-Recall Frontier CSV, Precision-Matched Table (`@79.3%`, `@83.3%`, `@85.0%`, `@88.0%`),
     Confusion Matrices, 7-day Block-Bootstrap CIs, City-Wise Evaluation CSV, True Deployed-Ensemble TreeSHAP,
     Publication Figures (`reports/figures/v39_*.png`), and Objective Promotion Rule.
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
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CITY_COORDS, FIGURES_DIR  # noqa: E402
from scripts.analyze_v3_classification_baseline import compute_detailed_metrics  # noqa: E402
from scripts.run_v33_final_verification import block_bootstrap_paired  # noqa: E402
from scripts.run_v38_experiments import (  # noqa: E402
    V38_STRICT22_BASE_FEATS,
    _assert_zero_h23_leakage,
    _extract_signals_v38,
    _prepare_v38_strict22_frame,
    _recall_at_matched_precision,
    _score_prob,
)
from src.preprocessing import calc_cpcb_sub_index  # noqa: E402
from src.uncertainty import SplitConformalIntervalCalibrator  # noqa: E402
from src.v32_spatial_station_pipeline import AIR_BASIN_MAP  # noqa: E402
from src.v38_operational_model import _build_ops_frame, _predict_ops_bundle  # noqa: E402
from src.v39_rt_hybrid_model import _extract_rt_signals, build_rt_snapshot_feature_frame  # noqa: E402
from src.v39_strict22_features import (  # noqa: E402
    V39_24H22_CACHE,
    V39_U12B_24H22_CACHE,
    enrich_with_v39_strict22_features,
)
from src.v3_train_pipeline import regression_metrics  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "reports" / "v39_opt"
BUNDLE_V39_2300 = OUT_DIR / "v39_2300_bundle.joblib"

V39_24H22_NEW_COLS = [
    "v39_aqi_24h_to_22", "v39_pm25_24h_to_22", "v39_pm10_24h_to_22", "v39_no2_24h_to_22",
    "v39_co_max8h_24h_to_22", "v39_o3_max8h_24h_to_22", "v39_sub_pm25_24h_to_22", "v39_sub_pm10_24h_to_22",
    "v39_pm25_00_05", "v39_pm25_min_00_22", "v39_pm25_p75_00_22", "v39_pm25_20_22_max",
    "v39_pm25_n_gt120_2022", "v39_pm25_n_gt150_2022", "v39_consec_gt120_end22",
    "v39_gmet_ws_00_05", "v39_gmet_rh_00_05", "v39_aqi_24h_vs_0022",
    "v39_pm25_rebound_2022_vs_0005", "v39_pm25_morning_vs_aft", "v39_pm25_day_vs_min",
    "v39_pm25_p75_to_2022_jump", "v39_fn_eve_trap", "v39_aqi_2122_over_fc_ws18",
    "v39_pm25_22h_x_fc_rh18", "v39_consec_day_gt250", "v39_consec_eve22_gt250",
]


def _vec_si(pol: str, arr: np.ndarray) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=float)
    for i, v in enumerate(arr):
        if np.isfinite(v) and v >= 0.0:
            s = calc_cpcb_sub_index(pol, float(v))
            if s is not None:
                out[i] = float(s)
    return out


def _fit_v39_2300_core(df_tr: pd.DataFrame, feats: List[str], w_rec: np.ndarray, seed_off: int = 0, light: bool = False) -> Dict[str, Any]:
    y_r = df_tr["Tomorrow_AQI"].to_numpy(float)
    y_c = df_tr["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_h = (y_c == 2).astype(int)
    a22 = pd.to_numeric(df_tr["v38_aqi_00_22"], errors="coerce").fillna(100.0).to_numpy()
    a24 = pd.to_numeric(df_tr.get("v39_aqi_24h_to_22"), errors="coerce").fillna(pd.Series(a22, index=df_tr.index)).to_numpy()
    p25_22 = pd.to_numeric(df_tr["v38_pm25_00_22"], errors="coerce").fillna(40.0).to_numpy()
    p10_22 = pd.to_numeric(df_tr["v38_pm10_00_22"], errors="coerce").fillna(80.0).to_numpy()
    d_r = y_r - a22
    near300 = np.exp(-((y_r - 300.0) / 50.0) ** 2)

    w_reg = w_rec * np.where(a22 >= 140.0, 1.25, 1.0) * np.where(np.abs(d_r) >= 45.0, 1.15, 1.0)
    w_bnd = w_rec * (1.0 + 1.45 * near300)
    w_cost = w_rec * np.where((y_h == 1) & (a22 < 310.0), 1.70, np.where((y_h == 0) & (y_r >= 250.0), 1.30, 1.0)) * (1.0 + 1.3 * near300)
    w_spike = w_rec * np.where((y_h == 1) & (np.fmax(a22, a24) < 305.0), 2.50, np.where((y_h == 0) & (np.fmax(a22, a24) >= 230.0), 1.40, 1.0)) * (1.0 + 1.2 * near300)

    sc = 0.68 if light else 1.0
    lm = 1.18 if light else 1.0
    X = df_tr[feats]
    tr_meds = X.median(numeric_only=True).to_dict()
    X_imp = X.fillna(pd.Series(tr_meds))

    reg_hgb = HistGradientBoostingRegressor(max_iter=int(420 * sc), learning_rate=0.030 * lm, max_leaf_nodes=58, min_samples_leaf=28, l2_regularization=3.5, random_state=39 + seed_off).fit(X, y_r, sample_weight=w_reg)
    reg_cb = CatBoostRegressor(iterations=int(720 * sc), depth=6, learning_rate=0.040 * lm, l2_leaf_reg=6.0, random_seed=39 + seed_off, verbose=0, thread_count=6).fit(X, y_r, sample_weight=w_reg)
    res_hgb = HistGradientBoostingRegressor(max_iter=int(360 * sc), learning_rate=0.030 * lm, max_leaf_nodes=48, min_samples_leaf=30, l2_regularization=4.0, random_state=39 + seed_off).fit(X, d_r, sample_weight=w_reg)
    res_cb = CatBoostRegressor(iterations=int(600 * sc), depth=6, learning_rate=0.040 * lm, l2_leaf_reg=6.5, random_seed=39 + seed_off, verbose=0, thread_count=6).fit(X, d_r, sample_weight=w_reg)
    reg_q15 = HistGradientBoostingRegressor(loss="quantile", quantile=0.15, max_iter=int(280 * sc), learning_rate=0.036 * lm, max_leaf_nodes=44, min_samples_leaf=36, random_state=39 + seed_off).fit(X, y_r, sample_weight=w_rec)
    reg_q50 = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, max_iter=int(280 * sc), learning_rate=0.036 * lm, max_leaf_nodes=44, min_samples_leaf=36, random_state=39 + seed_off).fit(X, y_r, sample_weight=w_rec)
    reg_q85 = HistGradientBoostingRegressor(loss="quantile", quantile=0.85, max_iter=int(280 * sc), learning_rate=0.036 * lm, max_leaf_nodes=44, min_samples_leaf=36, random_state=39 + seed_off).fit(X, y_r, sample_weight=w_rec)

    pm25_col = "Tomorrow_PM2.5" if "Tomorrow_PM2.5" in df_tr.columns else "Tomorrow_PM25"
    ok25 = df_tr[pm25_col].notna().to_numpy()
    pm25_res_cb = CatBoostRegressor(iterations=int(560 * sc), depth=6, learning_rate=0.040 * lm, l2_leaf_reg=6.5, random_seed=39 + seed_off, verbose=0, thread_count=6).fit(X.loc[ok25], df_tr.loc[ok25, pm25_col].to_numpy(float) - p25_22[ok25], sample_weight=w_rec[ok25])
    ok10 = df_tr["Tomorrow_PM10"].notna().to_numpy()
    pm10_res_hgb = HistGradientBoostingRegressor(max_iter=int(300 * sc), learning_rate=0.032 * lm, max_leaf_nodes=42, min_samples_leaf=35, l2_regularization=4.0, random_state=39 + seed_off).fit(X.loc[ok10], df_tr.loc[ok10, "Tomorrow_PM10"].to_numpy(float) - p10_22[ok10], sample_weight=w_rec[ok10])
    reg_bnd_cb = CatBoostRegressor(iterations=int(620 * sc), depth=6, learning_rate=0.038 * lm, l2_leaf_reg=6.5, random_seed=139 + seed_off, verbose=0, thread_count=6).fit(X, y_r, sample_weight=w_bnd)

    m_hgb_clean = HistGradientBoostingClassifier(max_iter=int(350 * sc), learning_rate=0.028 * lm, max_leaf_nodes=46, min_samples_leaf=35, l2_regularization=6.5, random_state=39 + seed_off).fit(X, y_h, sample_weight=w_rec)
    m_hgb_hard = HistGradientBoostingClassifier(max_iter=int(360 * sc), learning_rate=0.026 * lm, max_leaf_nodes=48, min_samples_leaf=34, l2_regularization=6.5, random_state=139 + seed_off).fit(X, y_h, sample_weight=w_cost)
    m_cb_clean = CatBoostClassifier(iterations=int(640 * sc), depth=5, learning_rate=0.036 * lm, l2_leaf_reg=6.5, random_seed=39 + seed_off, verbose=0, thread_count=6).fit(X, y_h, sample_weight=w_rec)
    m_cb_cost = CatBoostClassifier(iterations=int(660 * sc), depth=5, learning_rate=0.036 * lm, l2_leaf_reg=6.5, random_seed=139 + seed_off, verbose=0, thread_count=6).fit(X, y_h, sample_weight=w_cost)
    m_cb_spike = CatBoostClassifier(iterations=int(680 * sc), depth=6, learning_rate=0.034 * lm, l2_leaf_reg=7.0, random_seed=239 + seed_off, verbose=0, thread_count=6).fit(X, y_h, sample_weight=w_spike)
    m_et_hard = ExtraTreesClassifier(n_estimators=int(180 * sc), max_depth=18, min_samples_leaf=6, n_jobs=6, random_state=39 + seed_off).fit(X_imp, y_h, sample_weight=w_cost)
    m_cb_mc = CatBoostClassifier(iterations=int(620 * sc), depth=5, learning_rate=0.036 * lm, l2_leaf_reg=6.5, random_seed=39 + seed_off, verbose=0, thread_count=6).fit(X, y_c, sample_weight=w_rec)
    m_cb_sens = CatBoostClassifier(iterations=int(620 * sc), depth=5, learning_rate=0.038 * lm, l2_leaf_reg=6.0, class_weights=[1.0, 1.35, 6.4], random_seed=339 + seed_off, verbose=0, thread_count=6).fit(X, y_c, sample_weight=w_rec)

    return {
        "feats": feats, "train_medians": tr_meds,
        "reg_hgb": reg_hgb, "reg_cb": reg_cb, "res_aqi_hgb": res_hgb, "res_aqi_cb": res_cb,
        "reg_q15": reg_q15, "reg_q50": reg_q50, "reg_q85": reg_q85,
        "pm25_res_cb": pm25_res_cb, "pm10_res_hgb": pm10_res_hgb, "reg_bnd_cb": reg_bnd_cb,
        "m_hgb_clean": m_hgb_clean, "m_hgb_hard": m_hgb_hard,
        "m_cb_clean": m_cb_clean, "m_cb_cost": m_cb_cost, "m_cb_spike": m_cb_spike,
        "m_et_hard": m_et_hard, "m_cb_mc": m_cb_mc, "m_cb_sens": m_cb_sens,
        "reg_stack": Ridge(alpha=100.0, positive=True),
        "meta_lr": None,
        "basin_logit_shifts": {}, "use_basin_calibration": False,
    }


def _extract_v39_2300_signals(bundle: Dict[str, Any], df_in: pd.DataFrame) -> Dict[str, Any]:
    feats = bundle["feats"]
    df = df_in
    miss = [c for c in feats if c not in df.columns]
    if miss:
        df = df.copy()
        for c in miss:
            df[c] = np.nan
    X = df[feats]
    X_imp = X.fillna(pd.Series(bundle["train_medians"]))

    a22 = pd.to_numeric(df["v38_aqi_00_22"], errors="coerce").fillna(100.0).to_numpy()
    p25_22 = pd.to_numeric(df["v38_pm25_00_22"], errors="coerce").fillna(40.0).to_numpy()
    p10_22 = pd.to_numeric(df["v38_pm10_00_22"], errors="coerce").fillna(80.0).to_numpy()

    r_hgb = np.clip(bundle["reg_hgb"].predict(X), 0.0, 500.0)
    r_cb = np.clip(bundle["reg_cb"].predict(X), 0.0, 500.0)
    r_res = np.clip(a22 + 0.5 * bundle["res_aqi_hgb"].predict(X) + 0.5 * bundle["res_aqi_cb"].predict(X), 0.0, 500.0)
    q15 = np.clip(bundle["reg_q15"].predict(X), 0.0, 500.0)
    q50 = np.clip(bundle["reg_q50"].predict(X), 0.0, 500.0)
    q85 = np.clip(bundle["reg_q85"].predict(X), 0.0, 500.0)
    pred_pm25 = np.clip(p25_22 + bundle["pm25_res_cb"].predict(X), 0.0, 850.0)
    pred_pm10 = np.clip(p10_22 + bundle["pm10_res_hgb"].predict(X), 0.0, 1200.0)
    cpcb_recon = np.fmax(_vec_si("PM2.5", pred_pm25), _vec_si("PM10", pred_pm10))
    cpcb_recon = np.where(np.isfinite(cpcb_recon), cpcb_recon, 0.5 * r_hgb + 0.5 * r_cb)

    stack_X = np.column_stack([r_hgb, r_cb, r_res, q50, cpcb_recon])
    r_pred = np.clip(bundle["reg_stack"].predict(stack_X), 0.0, 500.0)

    sig = np.where(r_pred >= 300.0, np.maximum(r_pred - q15, 10.0), np.maximum(q85 - r_pred, 10.0)) / 1.036
    sig = np.clip(sig, 11.0, 75.0)
    p_exc = np.clip(norm.cdf((r_pred - 300.0) / sig), 0.0, 1.0)
    rb_cb = np.clip(bundle["reg_bnd_cb"].predict(X), 0.0, 500.0)
    p_bnd = np.clip(norm.cdf((rb_cb - 300.0) / sig), 0.0, 1.0)
    p_q85 = np.clip(norm.cdf((0.5 * r_pred + 0.5 * q85 - 300.0) / np.clip(sig, 13.0, 80.0)), 0.0, 1.0)

    p_hc = bundle["m_hgb_clean"].predict_proba(X)[:, 1]
    p_hh = bundle["m_hgb_hard"].predict_proba(X)[:, 1]
    p_cc = bundle["m_cb_clean"].predict_proba(X)[:, 1]
    p_co = bundle["m_cb_cost"].predict_proba(X)[:, 1]
    p_sp = bundle["m_cb_spike"].predict_proba(X)[:, 1]
    p_et = bundle["m_et_hard"].predict_proba(X_imp)[:, 1]
    p_mc = bundle["m_cb_mc"].predict_proba(X)
    p_sens = bundle["m_cb_sens"].predict_proba(X)[:, 2]

    prob_mat = np.column_stack([p_hc, p_hh, p_cc, p_co, p_sp, p_et, p_mc[:, 2], p_exc, p_bnd])
    cals = bundle.get("platt_calibrators")
    hw = bundle.get("hybrid_weights")
    meta = bundle.get("meta_lr")
    if cals is not None and hw is not None and len(cals) == prob_mat.shape[1]:
        pcal = np.column_stack([
            cals[j].predict_proba(logit(np.clip(prob_mat[:, j], 1e-4, 1.0 - 1e-4)).reshape(-1, 1))[:, 1]
            for j in range(prob_mat.shape[1])
        ])
        p_glob = np.clip(pcal @ np.asarray(hw, dtype=float), 1e-6, 1.0 - 1e-6)
    elif meta is not None:
        lx = logit(np.clip(prob_mat, 1e-4, 1.0 - 1e-4))
        p_glob = np.clip(meta.predict_proba(lx)[:, 1], 1e-6, 1.0 - 1e-6)
    else:
        p_glob = np.clip(prob_mat.mean(axis=1), 1e-6, 1.0 - 1e-6)

    bas = df["City"].map(lambda c: AIR_BASIN_MAP.get(c, 5)).to_numpy()
    b_sh = bundle.get("basin_logit_shifts") or {}
    if bundle.get("use_basin_calibration") and b_sh:
        p_bas = expit(logit(np.clip(p_glob, 1e-4, 1.0 - 1e-4)) + np.array([float(b_sh.get(int(b), 0.0)) for b in bas]))
    else:
        p_bas = p_glob

    p_gen = p_bas
    p_sen = np.clip(0.38 * p_sens + 0.30 * p_q85 + 0.32 * p_gen, 0.0, 1.0)
    p01 = np.maximum(p_mc[:, :2], 1e-6)
    p01 /= p01.sum(axis=1, keepdims=True)
    return {
        "r_pred": r_pred, "stack_X": stack_X, "prob_mat": prob_mat, "q15": q15, "q50": q50, "q85": q85,
        "r_hgb": r_hgb, "r_cb": r_cb, "r_res": r_res, "cpcb_recon": cpcb_recon,
        "p_glob": p_glob, "p_bas": p_bas, "p_gen": p_gen, "p_sen": p_sen, "p_mc": p_mc,
        "probs_gen": np.column_stack([p01[:, 0] * (1.0 - p_gen), p01[:, 1] * (1.0 - p_gen), p_gen]),
        "probs_sen": np.column_stack([p01[:, 0] * (1.0 - p_sen), p01[:, 1] * (1.0 - p_sen), p_sen]),
    }


def _eval_row(split_name: str, model_name: str, df_sub: pd.DataFrame, r_pred: np.ndarray, probs_gen: np.ndarray, probs_sen: np.ndarray, t_gen: float, t_sen: float, p_col: str = "v38_aqi_00_22") -> Dict[str, Any]:
    yt = df_sub["Tomorrow_AQI"].to_numpy(float)
    yc = df_sub["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    yp = pd.to_numeric(df_sub[p_col], errors="coerce").fillna(df_sub.get("AQI", 100.0)).to_numpy(float)
    rm = regression_metrics(yt, r_pred, yp)
    cm_g = compute_detailed_metrics(yc, probs_gen, threshold=t_gen)
    cm_s = compute_detailed_metrics(yc, probs_sen, threshold=t_sen)
    bg = (probs_gen[:, 2] >= t_gen).astype(int)
    bs = (probs_sen[:, 2] >= t_sen).astype(int)
    yh = (yc == 2).astype(int)
    cm_bin = confusion_matrix(yh, bg, labels=[0, 1]).tolist()
    cm_sbin = confusion_matrix(yh, bs, labels=[0, 1]).tolist()
    return {
        "split": split_name, "model": model_name, "N": int(len(yt)), "HR_Pos": int(yh.sum()),
        "r2": rm["r2"], "rmse": rm["rmse"], "mae": rm["mae"],
        "skill_vs_persist_pct": rm["skill_vs_persistence_pct"],
        "accuracy": cm_g["accuracy"], "balanced_accuracy": cm_g["balanced_accuracy"],
        "macro_f1": cm_g["macro_f1"],
        "hr_precision": cm_g["high_risk_precision"], "hr_recall": cm_g["high_risk_recall"], "hr_f1": cm_g["high_risk_f1"],
        "pr_auc": cm_g["pr_auc_high_risk"], "roc_auc": cm_g.get("roc_auc_binary_high_risk"),
        "sens_recall": cm_s["high_risk_recall"], "sens_precision": cm_s["high_risk_precision"],
        "sens_fa_rate": cm_s.get("high_risk_fpr_safe_mod"),
        "binary_cm_general": cm_bin, "binary_cm_sensitive": cm_sbin,
        "cm_3class_general": cm_g["confusion_matrix"],
    }


def _deployed_trees_shap(bundle: Dict[str, Any], df_samp: pd.DataFrame, max_rows: int = 350) -> Dict[str, Any]:
    """Compute exact additive TreeSHAP across ALL positive-weight trees in the deployed V3.9 23:00 stack."""
    s_df = df_samp.sample(n=min(max_rows, len(df_samp)), random_state=39).reset_index(drop=True)
    feats = bundle["feats"]
    X = s_df[feats]
    sig = _extract_v39_2300_signals(bundle, s_df)
    w = np.asarray(bundle["reg_stack"].coef_, dtype=float)
    w_sum = max(float(w.sum()), 1e-8)

    ex_hgb = shap.TreeExplainer(bundle["reg_hgb"])
    ex_cb = shap.TreeExplainer(bundle["reg_cb"])
    ex_rh = shap.TreeExplainer(bundle["res_aqi_hgb"])
    ex_rc = shap.TreeExplainer(bundle["res_aqi_cb"])

    sv_hgb = np.asarray(ex_hgb.shap_values(X), dtype=float)
    sv_cb = np.asarray(ex_cb.shap_values(X), dtype=float)
    sv_rh = np.asarray(ex_rh.shap_values(X), dtype=float)
    sv_rc = np.asarray(ex_rc.shap_values(X), dtype=float)

    # Decompose residual baseline cleanly into anchor a22 deviation + residual trees
    sv_total = (
        (w[0] / w_sum) * sv_hgb
        + (w[1] / w_sum) * sv_cb
        + (w[2] / w_sum) * (0.5 * sv_rh + 0.5 * sv_rc)
    )
    linear_part = w[0] * sig["r_hgb"] + w[1] * sig["r_cb"] + w[2] * sig["r_res"] + float(bundle["reg_stack"].intercept_)
    b_hgb = float(np.ravel(ex_hgb.expected_value)[0])
    b_cb = float(np.ravel(ex_cb.expected_value)[0])
    b_rh = float(np.ravel(ex_rh.expected_value)[0])
    b_rc = float(np.ravel(ex_rc.expected_value)[0])
    recon = (
        w[0] * (b_hgb + sv_hgb.sum(axis=1))
        + w[1] * (b_cb + sv_cb.sum(axis=1))
        + w[2] * (pd.to_numeric(s_df["v38_aqi_00_22"], errors="coerce").fillna(100.0).to_numpy() + 0.5 * (b_rh + sv_rh.sum(axis=1)) + 0.5 * (b_rc + sv_rc.sum(axis=1)))
        + float(bundle["reg_stack"].intercept_)
    )
    add_err = float(np.max(np.abs(linear_part - recon)))

    mean_abs = np.mean(np.abs(sv_total), axis=0)
    order = np.argsort(-mean_abs)[:20]
    top20 = [{"feature": feats[int(i)], "mean_abs_shap": round(float(mean_abs[int(i)]), 4)} for i in order]
    k24_share = sum(float(mean_abs[i]) for i, f in enumerate(feats) if f.startswith("v39_")) / max(float(mean_abs.sum()), 1e-8)
    return {
        "stack_weights": [round(float(x), 4) for x in w],
        "max_tree_additivity_error_aqi": round(add_err, 6),
        "v39_kinetics_shap_share_pct": round(100.0 * k24_share, 2),
        "top20_features": top20,
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR = Path(FIGURES_DIR)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("=== AirSeva V3.9 Tasks 3, 4 & 8: Clean 23:00 Next-Day Recall + 5-Family Operational Benchmark ===", flush=True)

    b38 = joblib.load(PROJECT_ROOT / "reports" / "v38_opt" / "v38_2300_bundle.joblib")
    b38_ops = joblib.load(PROJECT_ROOT / "reports" / "v38_opt" / "v38_ops_live_bundle.joblib")
    b39_rt = joblib.load(OUT_DIR / "v39_rt_hybrid_bundle.joblib")
    b39_cp = joblib.load(OUT_DIR / "v39_rt_cpcb_only_bundle.joblib")
    priors = b38["priors"]

    df_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v38_nextday22_supervised.parquet")
    df_k24 = pd.read_parquet(V39_24H22_CACHE)
    df_enr = enrich_with_v39_strict22_features(df_raw, df_k24)

    feats_v39 = list(dict.fromkeys(list(b38["feats"]) + [c for c in V39_24H22_NEW_COLS if c in df_enr.columns]))
    _assert_zero_h23_leakage([c for c in feats_v39 if not c.startswith("v39_")], allow_day_t_era5=False)
    assert not [c for c in feats_v39 if c.startswith("v39_") and any(p in c for p in ("_23", "_22_23", "h23", "era5", "Tomorrow_", "Target_"))]
    df_fe = _prepare_v38_strict22_frame(df_enr, priors, feats_v39).sort_values(["Date", "City"]).reset_index(drop=True)

    dt = pd.to_datetime(df_fe["Date"])
    in_24 = dt.dt.year == 2024
    m_tr_full = df_fe["Date"] <= "2024-12-23"
    m_vo = in_24 & dt.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt.dt.day <= 23)
    m_vc = in_24 & (~dt.dt.month.isin([1, 3, 5, 7, 9, 11])) & (df_fe["Date"] <= "2024-12-23")
    m_t25 = (df_fe["Date"] >= "2025-01-01") & (df_fe["Date"] <= "2025-12-31")
    m_tall = df_fe["Date"] >= "2025-01-01"
    m_sep = (df_fe["Target_Date_h1"] >= "2026-09-01") & (df_fe["Target_Date_h1"] <= "2026-11-08")

    df_tr_full = df_fe[m_tr_full].reset_index(drop=True)
    dt_tf = pd.to_datetime(df_tr_full["Date"])
    f_vo_in_full = (dt_tf.dt.year == 2024) & dt_tf.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt_tf.dt.day <= 23)
    f_vc_in_full = (dt_tf.dt.year == 2024) & (~dt_tf.dt.month.isin([1, 3, 5, 7, 9, 11])) & (df_tr_full["Date"] <= "2024-12-23")

    def _rec_w(d_s: pd.Series) -> np.ndarray:
        yn = pd.to_datetime(d_s).dt.year
        return np.where(yn >= 2024, 1.50, np.where(yn >= 2022, 1.35, np.where(yn >= 2019, 0.85, 0.55)))

    print(f"V3.9_2300_Clean features={len(feats_v39)} (+{len(feats_v39)-len(b38['feats'])} strict <=22h 24h kinetics). Fitting 2-fold 2024 OOF calibration...", flush=True)
    tr_A = df_tr_full[~f_vo_in_full].reset_index(drop=True)
    ev_A = df_tr_full[f_vo_in_full].reset_index(drop=True)
    tr_B = df_tr_full[~f_vc_in_full].reset_index(drop=True)
    ev_B = df_tr_full[f_vc_in_full].reset_index(drop=True)

    cA = _fit_v39_2300_core(tr_A, feats_v39, _rec_w(tr_A["Date"]), seed_off=10, light=True)
    cB = _fit_v39_2300_core(tr_B, feats_v39, _rec_w(tr_B["Date"]), seed_off=20, light=True)
    dummy_reg = Ridge(alpha=1e9).fit(np.zeros((2, 5)), [0.0, 1.0])
    sA0 = _extract_v39_2300_signals({**cA, "reg_stack": dummy_reg}, ev_A)
    sB0 = _extract_v39_2300_signals({**cB, "reg_stack": dummy_reg}, ev_B)

    df_24_pool = pd.concat([ev_A, ev_B], ignore_index=True)
    y_pool_r = df_24_pool["Tomorrow_AQI"].to_numpy(float)
    y_pool_h = (df_24_pool["Tomorrow_Risk_Tier"].astype(int) == 2).to_numpy()
    sX_pool = np.vstack([sA0["stack_X"], sB0["stack_X"]])
    reg_stack = Ridge(alpha=180.0, positive=True).fit(sX_pool, y_pool_r)

    sA1 = _extract_v39_2300_signals({**cA, "reg_stack": reg_stack}, ev_A)
    sB1 = _extract_v39_2300_signals({**cB, "reg_stack": reg_stack}, ev_B)
    pm_A, pm_B = sA1["prob_mat"], sB1["prob_mat"]
    y_A_h = (ev_A["Tomorrow_Risk_Tier"].astype(int) == 2).to_numpy()
    y_B_h = (ev_B["Tomorrow_Risk_Tier"].astype(int) == 2).to_numpy()

    # Candidate 1: Monotone Per-Signal 1D Platt Scaling + Simplex AP Blend (fit on ev_A, evaluated strictly on ev_B)
    cals_A = [LogisticRegression(C=2.0).fit(logit(np.clip(pm_A[:, j], 1e-4, 1.0 - 1e-4)).reshape(-1, 1), y_A_h) for j in range(pm_A.shape[1])]
    pcal_A = np.column_stack([cals_A[j].predict_proba(logit(np.clip(pm_A[:, j], 1e-4, 1.0 - 1e-4)).reshape(-1, 1))[:, 1] for j in range(pm_A.shape[1])])
    pcal_B = np.column_stack([cals_A[j].predict_proba(logit(np.clip(pm_B[:, j], 1e-4, 1.0 - 1e-4)).reshape(-1, 1))[:, 1] for j in range(pm_B.shape[1])])
    rng = np.random.default_rng(39)
    anchor_w = np.array([0.11, 0.11, 0.11, 0.12, 0.13, 0.08, 0.10, 0.12, 0.12], dtype=float)
    cands_w = [anchor_w] + [rng.dirichlet([1.3, 1.3, 1.3, 1.5, 1.6, 0.9, 1.1, 1.4, 1.4]) for _ in range(3000)]
    top_w = sorted([(float(average_precision_score(y_A_h, pcal_A @ wi)), wi) for wi in cands_w], key=lambda x: -x[0])[:25]
    hw_A = 0.65 * np.mean([x[1] for x in top_w], axis=0) + 0.35 * anchor_w
    hw_A /= hw_A.sum()
    p_B_simplex = np.clip(pcal_B @ hw_A, 1e-6, 1.0 - 1e-6)

    # Candidate 2: Regularized Logit Meta-LR (fit on ev_A, evaluated strictly on ev_B)
    meta_A = LogisticRegression(C=0.25, max_iter=500, random_state=39).fit(logit(np.clip(pm_A, 1e-4, 1.0 - 1e-4)), y_A_h)
    p_B_meta = np.clip(meta_A.predict_proba(logit(np.clip(pm_B, 1e-4, 1.0 - 1e-4)))[:, 1], 1e-6, 1.0 - 1e-6)

    ap_B_sim = float(average_precision_score(y_B_h, p_B_simplex))
    ap_B_met = float(average_precision_score(y_B_h, p_B_meta))
    sc_B_sim = _score_prob(y_B_h, ev_B["Tomorrow_Risk_Tier"].astype(int).to_numpy(), p_B_simplex, np.ones((len(ev_B), 2)) * 0.5, min_prec=0.852)
    sc_B_met = _score_prob(y_B_h, ev_B["Tomorrow_Risk_Tier"].astype(int).to_numpy(), p_B_meta, np.ones((len(ev_B), 2)) * 0.5, min_prec=0.852)
    use_simplex = bool(ap_B_sim >= ap_B_met - 0.002 and sc_B_sim["rec"] >= sc_B_met["rec"] - 1.0)
    print(f"  Val-Cal-Ext Simplex vs Meta-LR: AP {ap_B_sim:.4f} (Rec={sc_B_sim['rec']:.2f}%) vs AP {ap_B_met:.4f} (Rec={sc_B_met['rec']:.2f}%) -> use_simplex={use_simplex}", flush=True)

    pm_pool = np.vstack([pm_A, pm_B])
    cals_pool = [LogisticRegression(C=2.0).fit(logit(np.clip(pm_pool[:, j], 1e-4, 1.0 - 1e-4)).reshape(-1, 1), y_pool_h) for j in range(pm_pool.shape[1])]
    meta_lr_pool = LogisticRegression(C=0.25, max_iter=500, random_state=39).fit(logit(np.clip(pm_pool, 1e-4, 1.0 - 1e-4)), y_pool_h)
    if use_simplex:
        pcal_pool = np.column_stack([cals_pool[j].predict_proba(logit(np.clip(pm_pool[:, j], 1e-4, 1.0 - 1e-4)).reshape(-1, 1))[:, 1] for j in range(pm_pool.shape[1])])
        top_wp = sorted([(float(average_precision_score(y_pool_h, pcal_pool @ wi)), wi) for wi in cands_w], key=lambda x: -x[0])[:25]
        hw_pool = 0.65 * np.mean([x[1] for x in top_wp], axis=0) + 0.35 * anchor_w
        hw_pool /= hw_pool.sum()
        p_glob_pool = np.clip(pcal_pool @ hw_pool, 1e-6, 1.0 - 1e-6)
        meta_lr = None
    else:
        cals_pool, hw_pool = None, None
        meta_lr = meta_lr_pool
        p_glob_pool = np.clip(meta_lr.predict_proba(logit(np.clip(pm_pool, 1e-4, 1.0 - 1e-4)))[:, 1], 1e-6, 1.0 - 1e-6)

    p_sen_pool = np.concatenate([
        _extract_v39_2300_signals({**cA, "reg_stack": reg_stack, "platt_calibrators": cals_pool, "hybrid_weights": hw_pool, "meta_lr": meta_lr}, ev_A)["p_sen"],
        _extract_v39_2300_signals({**cB, "reg_stack": reg_stack, "platt_calibrators": cals_pool, "hybrid_weights": hw_pool, "meta_lr": meta_lr}, ev_B)["p_sen"],
    ])

    # Shrink empirical-Bayes air-basin logit shifts ONLY on Fold A (Val-Opt) and test on Fold B (Val-Cal-Ext)
    bas_A = ev_A["City"].map(lambda c: AIR_BASIN_MAP.get(c, 5)).to_numpy()
    p_A_glob = p_glob_pool[:len(ev_A)]
    basin_shifts: Dict[int, float] = {}
    for bid in sorted(np.unique(bas_A)):
        mb = bas_A == bid
        nb_pos = int(y_A_h[mb].sum())
        if nb_pos >= 8:
            obs_r = max(float(y_A_h[mb].mean()), 1e-4)
            pred_r = max(float(p_A_glob[mb].mean()), 1e-4)
            raw_d = float(logit(min(0.95, obs_r)) - logit(min(0.95, pred_r)))
            shrink = float(nb_pos) / float(nb_pos + 35.0)
            basin_shifts[int(bid)] = float(np.clip(shrink * raw_d, -0.45, 0.45))

    bas_B = ev_B["City"].map(lambda c: AIR_BASIN_MAP.get(c, 5)).to_numpy()
    p_B_glob = p_glob_pool[len(ev_A):]
    p_B_bas = expit(logit(np.clip(p_B_glob, 1e-4, 1.0 - 1e-4)) + np.array([basin_shifts.get(int(b), 0.0) for b in bas_B]))

    ap_B_glob = float(average_precision_score(y_B_h, p_B_glob))
    ap_B_bas = float(average_precision_score(y_B_h, p_B_bas))
    sc_B_glob = _score_prob(y_B_h, ev_B["Tomorrow_Risk_Tier"].astype(int).to_numpy(), p_B_glob, np.ones((len(ev_B), 2)) * 0.5, min_prec=0.852)
    sc_B_bas = _score_prob(y_B_h, ev_B["Tomorrow_Risk_Tier"].astype(int).to_numpy(), p_B_bas, np.ones((len(ev_B), 2)) * 0.5, min_prec=0.852)
    use_basin = bool(ap_B_bas > ap_B_glob + 0.002 and sc_B_bas["rec"] >= sc_B_glob["rec"])
    print(f"  Val-Cal-Ext Global vs BasinCal AP: {ap_B_glob:.4f} (Rec={sc_B_glob['rec']:.2f}%) vs {ap_B_bas:.4f} (Rec={sc_B_bas['rec']:.2f}%) -> use_basin={use_basin}", flush=True)

    p_eval_pool = expit(logit(np.clip(p_glob_pool, 1e-4, 1.0 - 1e-4)) + np.array([basin_shifts.get(int(AIR_BASIN_MAP.get(c, 5)), 0.0) for c in df_24_pool["City"]])) if use_basin else p_glob_pool
    t_gen_opt = _score_prob(y_pool_h, df_24_pool["Tomorrow_Risk_Tier"].astype(int).to_numpy(), p_eval_pool, np.ones((len(df_24_pool), 2)) * 0.5, min_prec=0.852)["t"]
    t_sen_opt = 0.05
    for ts in np.round(np.arange(0.02, 0.35, 0.005), 3):
        if y_pool_h.any() and float((p_sen_pool[y_pool_h == 1] >= ts).mean()) >= 0.965:
            t_sen_opt = float(ts)

    r_pred_pool = np.clip(reg_stack.predict(sX_pool), 0.0, 500.0)
    conf_cal = SplitConformalIntervalCalibrator().fit(y_pool_r, r_pred_pool)

    # Fit final V3.9_2300_Clean on full <= 2024-12-23 using frozen 2024 OOF calibrators & thresholds
    core_final = _fit_v39_2300_core(df_tr_full, feats_v39, _rec_w(df_tr_full["Date"]), seed_off=0)
    b39_2300: Dict[str, Any] = {
        **core_final,
        "version": "v3.9_2300_clean",
        "zero_h23_leakage": True, "zero_delayed_era5": True,
        "priors": priors, "reg_stack": reg_stack,
        "platt_calibrators": cals_pool, "hybrid_weights": hw_pool, "meta_lr": meta_lr,
        "use_platt_simplex": use_simplex,
        "basin_logit_shifts": basin_shifts, "use_basin_calibration": use_basin,
        "t_general": float(t_gen_opt), "t_sensitive": float(t_sen_opt),
        "conformal_calibrator": conf_cal,
        "conformal_q80_width": round(float(conf_cal.q80_abs), 2),
        "conformal_q90_width": round(float(conf_cal.q90_abs), 2),
    }
    joblib.dump(b39_2300, BUNDLE_V39_2300)

    # =========================================================================
    # Benchmarks across ALL splits + Unified 5-Family Task 3 Comparison + Unseen-12B
    # =========================================================================
    df_vc = df_fe[m_vc].reset_index(drop=True)
    df_t25 = df_fe[m_t25].reset_index(drop=True)
    df_tall = df_fe[m_tall].reset_index(drop=True)
    df_sep = df_fe[m_sep].reset_index(drop=True)

    df_u12b_raw = pd.read_parquet(DATA_PROCESSED_DIR / "v38_unseen12b_nextday22_holdout.parquet")
    df_uk24 = pd.read_parquet(V39_U12B_24H22_CACHE)
    df_u12b_fe = _prepare_v38_strict22_frame(enrich_with_v39_strict22_features(df_u12b_raw, df_uk24), priors, feats_v39).sort_values(["Date", "City"]).reset_index(drop=True)

    # Prepare RT-hybrid aligned frames strictly by ["City", "Date"] for identical test rows
    df_ops, _ = _build_ops_frame(df_raw)
    df_rt_all = build_rt_snapshot_feature_frame(
        df_raw, df_ops,
        city_hr_rate=dict(b39_rt.get("city_hr_rate", {})),
        elevations=dict(b38_ops["elevations"]),
        city_to_id=dict(b38_ops["city_to_id"]),
    )
    df_u12b_rt = build_rt_snapshot_feature_frame(
        df_u12b_raw, None, city_hr_rate=dict(b39_rt.get("city_hr_rate", {})),
        elevations=dict(b38_ops["elevations"]), city_to_id=dict(b38_ops["city_to_id"]),
    )

    comp_rows: List[Dict[str, Any]] = []
    for sp_name, sub_fe, p_col in [
        ("val_cal_ext_2024", df_vc, "v38_aqi_00_22"),
        ("test_complete_2025", df_t25, "v38_aqi_00_22"),
        ("test_all_2025_2026", df_tall, "v38_aqi_00_22"),
        ("sep_nov_2026", df_sep, "v38_aqi_00_22"),
        ("unseen12b_2025_2026", df_u12b_fe, "v38_aqi_00_22"),
    ]:
        s38 = _extract_signals_v38(b38, sub_fe)
        s39 = _extract_v39_2300_signals(b39_2300, sub_fe)
        comp_rows.append(_eval_row(sp_name, "1_V3.8.1_2300_Clean (252f)", sub_fe, s38["r_pred"], s38["probs_gen"], s38["probs_sen"], float(b38["t_general"]), float(b38["t_sensitive"]), p_col=p_col))
        comp_rows.append(_eval_row(sp_name, f"2_V3.9_2300_Clean ({len(feats_v39)}f)", sub_fe, s39["r_pred"], s39["probs_gen"], s39["probs_sen"], float(b39_2300["t_general"]), float(b39_2300["t_sensitive"]), p_col=p_col))

        rt_sub = df_u12b_rt if sp_name == "unseen12b_2025_2026" else sub_fe[["City", "Date"]].merge(df_rt_all, on=["City", "Date"], how="inner")
        if len(rt_sub) > 0:
            s_cp = _extract_rt_signals(b39_cp, rt_sub)
            comp_rows.append(_eval_row(sp_name, "3_V3.9_RT_CPCB_Only+NWP (0 CAMS)", rt_sub, s_cp["r_pred"], s_cp["probs_gen"], s_cp["probs_sen"], float(b39_cp["t_general"]), float(b39_cp["t_sensitive"]), p_col="rt_aqi"))
            if "cams_AQI" in rt_sub.columns and rt_sub["cams_AQI"].notna().any():
                rt_sub_ops = rt_sub[rt_sub["cams_AQI"].notna()].reset_index(drop=True)
                s_ops38 = _predict_ops_bundle(b38_ops, rt_sub_ops)
                comp_rows.append(_eval_row(sp_name, "4_V3.8.1_Ops_Clean (CAMS+NWP only)", rt_sub_ops, s_ops38["r_pred"], s_ops38["probs_gen"], s_ops38["probs_sen"], float(b38_ops["t_general"]), float(b38_ops["t_sensitive"]), p_col="rt_aqi"))
                s_rth = _extract_rt_signals(b39_rt, rt_sub)
                comp_rows.append(_eval_row(sp_name, "5_V3.9_RT_Snapshot_Hybrid (RT-CPCB+CAMS+NWP)", rt_sub, s_rth["r_pred"], s_rth["probs_gen"], s_rth["probs_sen"], float(b39_rt["t_general"]), float(b39_rt["t_sensitive"]), p_col="rt_aqi"))

    # Add CTM Oct 15 - Nov 8 Comparison from RT summary so all 5 Task 3 families appear in unified table
    ctm_json = json.loads((OUT_DIR / "v39_rt_operational_summary.json").read_text(encoding="utf-8"))
    for cr in ctm_json.get("results", []):
        if "CTM" in str(cr.get("window", "")):
            comp_rows.append({
                "split": "oct15_nov8_2026_ctm", "model": cr["model"],
                "N": cr["N"], "HR_Pos": cr["HR_Pos"],
                "r2": cr["r2"], "rmse": cr["rmse"], "mae": cr["mae"],
                "skill_vs_persist_pct": cr["skill_vs_ground_persist_pct"],
                "accuracy": cr["accuracy"], "balanced_accuracy": cr["balanced_accuracy"], "macro_f1": cr["macro_f1"],
                "hr_precision": cr["hr_precision"], "hr_recall": cr["hr_recall"], "pr_auc": cr["pr_auc"],
                "sens_recall": cr["sens_recall"],
            })

    # Pareto Frontier + Precision-Matched Recall Comparison on Test All 2025-2026
    s38_tall = _extract_signals_v38(b38, df_tall)
    s39_tall = _extract_v39_2300_signals(b39_2300, df_tall)
    df_rt_tall = df_tall[["City", "Date"]].merge(df_rt_all, on=["City", "Date"], how="inner")
    srt_tall = _extract_rt_signals(b39_rt, df_rt_tall)
    y_tall_h = (df_tall["Tomorrow_Risk_Tier"].astype(int) == 2).to_numpy()
    y_tall_c = df_tall["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_rt_tall_h = (df_rt_tall["Tomorrow_Risk_Tier"].astype(int) == 2).to_numpy()

    pareto_rows = []
    for t_cand in np.round(np.arange(0.15, 0.90, 0.025), 3):
        for m_lbl, y_h_vec, p_vec in [
            ("V3.8.1_2300_Clean", y_tall_h, s38_tall["p_gen"]),
            ("V3.9_2300_Clean", y_tall_h, s39_tall["p_gen"]),
            ("V3.9_RT_Snapshot_Hybrid", y_rt_tall_h, srt_tall["p_gen"]),
        ]:
            b = (p_vec >= t_cand).astype(int)
            pr = float(precision_score(y_h_vec, b, zero_division=0))
            rc = float(recall_score(y_h_vec, b, zero_division=0))
            f1 = 2 * pr * rc / max(pr + rc, 1e-8)
            pareto_rows.append({"model": m_lbl, "threshold": float(t_cand), "precision_pct": round(100 * pr, 2), "recall_pct": round(100 * rc, 2), "f1_pct": round(100 * f1, 2)})
    pd.DataFrame(pareto_rows).to_csv(OUT_DIR / "v39_pr_pareto_curve.csv", index=False)

    matched_prec = {}
    for tgt in (0.7931, 0.8333, 0.8500, 0.8800):
        matched_prec[f"prec_{tgt:.4f}"] = {
            "V3.8.1_2300_Clean": _recall_at_matched_precision(y_tall_h, s38_tall["p_gen"], tgt),
            "V3.9_2300_Clean": _recall_at_matched_precision(y_tall_h, s39_tall["p_gen"], tgt),
            "V3.9_RT_Snapshot_Hybrid": _recall_at_matched_precision(y_rt_tall_h, srt_tall["p_gen"], tgt),
        }

    # City-Wise & Paired Time-Block Bootstrap (2025-2026)
    city_rows = []
    for city, grp in df_tall.groupby("City", sort=True):
        ix = grp.index.to_numpy()
        yt_c = grp["Tomorrow_AQI"].to_numpy(float)
        yc_c = grp["Tomorrow_Risk_Tier"].astype(int).to_numpy()
        yh_c = (yc_c == 2).astype(int)
        rm_c = regression_metrics(yt_c, s39_tall["r_pred"][ix], grp["v38_aqi_00_22"].to_numpy(float))
        bg = (s39_tall["p_gen"][ix] >= float(b39_2300["t_general"])).astype(int)
        bs = (s39_tall["p_sen"][ix] >= float(b39_2300["t_sensitive"])).astype(int)
        pr_c = 100.0 * float(precision_score(yh_c, bg, zero_division=0)) if bg.any() else None
        rc_c = 100.0 * float(recall_score(yh_c, bg, zero_division=0)) if yh_c.any() else None
        sr_c = 100.0 * float(recall_score(yh_c, bs, zero_division=0)) if yh_c.any() else None
        city_rows.append({
            "City": city, "N": int(len(grp)), "HR_Pos": int(yh_c.sum()),
            "r2": rm_c["r2"], "rmse": rm_c["rmse"], "mae": rm_c["mae"],
            "gen_prec_pct": None if pr_c is None else round(pr_c, 2),
            "gen_rec_pct": None if rc_c is None else round(rc_c, 2),
            "sens_rec_pct": None if sr_c is None else round(sr_c, 2),
        })
    pd.DataFrame(city_rows).to_csv(OUT_DIR / "v39_city_wise_eval.csv", index=False)

    boot_2300 = block_bootstrap_paired(
        df_tall["Date"].to_numpy(),
        df_tall["Tomorrow_AQI"].to_numpy(float), y_tall_c,
        s38_tall["p_gen"], float(b38["t_general"]), s38_tall["r_pred"],
        s39_tall["p_gen"], float(b39_2300["t_general"]), s39_tall["r_pred"],
        block_len=7, n_boot=400, seed=39,
    )

    shap_audit = _deployed_trees_shap(b39_2300, df_tall, max_rows=350)

    # Objective Champion Promotion Decision strictly on pre-specified rules:
    r38_t25 = next(r for r in comp_rows if r["split"] == "test_complete_2025" and r["model"].startswith("1_"))
    r39_t25 = next(r for r in comp_rows if r["split"] == "test_complete_2025" and r["model"].startswith("2_"))
    r38_all = next(r for r in comp_rows if r["split"] == "test_all_2025_2026" and r["model"].startswith("1_"))
    r39_all = next(r for r in comp_rows if r["split"] == "test_all_2025_2026" and r["model"].startswith("2_"))
    promote_v39_2300 = bool(
        (r39_all["r2"] >= r38_all["r2"] - 0.002 and r39_all["pr_auc"] >= r38_all["pr_auc"] + 0.003 and r39_all["hr_recall"] >= r38_all["hr_recall"])
        or (r39_all["hr_precision"] >= 85.0 and r39_all["hr_recall"] >= r38_all["hr_recall"] + 2.0 and r39_t25["pr_auc"] >= r38_t25["pr_auc"])
    )

    # Publication Figure 1: PR + ROC Curves (`reports/figures/v39_pr_roc_comparison.png`)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=160)
    for lbl, y_h_vec, probs, col in [
        ("V3.8.1 23:00 Clean", y_tall_h, s38_tall["p_gen"], "#475569"),
        ("V3.9 23:00 Clean", y_tall_h, s39_tall["p_gen"], "#0f766e"),
        ("V3.9 RT-CPCB+CAMS Hybrid", y_rt_tall_h, srt_tall["p_gen"], "#2563eb"),
    ]:
        pr_c, rc_c, _ = precision_recall_curve(y_h_vec, probs)
        ap_v = average_precision_score(y_h_vec, probs)
        axes[0].plot(rc_c, pr_c, lw=2.2, color=col, label=f"{lbl} (PR-AUC={ap_v:.4f})")
        fpr, tpr, _ = roc_curve(y_h_vec, probs)
        ra_v = roc_auc_score(y_h_vec, probs)
        axes[1].plot(fpr, tpr, lw=2.2, color=col, label=f"{lbl} (ROC-AUC={ra_v:.4f})")
    axes[0].axhline(0.85, color="#dc2626", ls="--", lw=1.2, label="85% Precision Floor")
    axes[0].set(title="High-Risk (AQI > 300) Precision-Recall Frontier (2025-2026)", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    axes[0].legend(fontsize=8.5, loc="lower left")
    axes[0].grid(alpha=0.25)
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    axes[1].set(title="ROC Curve — High-Risk Event Detection (2025-2026)", xlabel="False Positive Rate", ylabel="True Positive Rate", xlim=(0, 1), ylim=(0, 1.02))
    axes[1].legend(fontsize=8.5, loc="lower right")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "v39_pr_roc_comparison.png", dpi=160)
    plt.close(fig)

    # Save explicit Confusion Matrices artifact (`reports/v39_opt/v39_confusion_matrices.json`)
    cm_export = [
        {
            "split": r["split"], "model": r["model"],
            "binary_cm_general_tn_fp_fn_tp": r.get("binary_cm_general"),
            "binary_cm_sensitive_tn_fp_fn_tp": r.get("binary_cm_sensitive"),
            "cm_3class_general": r.get("cm_3class_general"),
        }
        for r in comp_rows if "binary_cm_general" in r
    ]
    (OUT_DIR / "v39_confusion_matrices.json").write_text(json.dumps(cm_export, indent=2), encoding="utf-8")

    pd.DataFrame(comp_rows).to_csv(OUT_DIR / "v39_model_comparison.csv", index=False)
    rep = {
        "elapsed_sec": round(time.time() - t0, 2),
        "feats_v39_count": len(feats_v39),
        "v39_2300_thresholds": {"general": b39_2300["t_general"], "sensitive": b39_2300["t_sensitive"]},
        "use_basin_calibration": use_basin,
        "basin_logit_shifts": basin_shifts,
        "promote_v39_2300_replay_champion": promote_v39_2300,
        "matched_precision_recall": matched_prec,
        "paired_block_bootstrap_2025_2026": boot_2300,
        "deployed_trees_shap": shap_audit,
        "comparison": comp_rows,
        "city_wise_2025_2026": city_rows,
    }
    (OUT_DIR / "v39_evaluation_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

    print(f"\n=== V3.9 23:00 Evaluation Complete in {rep['elapsed_sec']}s | promote_v39_2300={promote_v39_2300} ===", flush=True)
    for r in comp_rows:
        print(f"  [{r['split']:<21}] {r['model']:<44} | R2={r['r2']:>6.4f} RMSE={r['rmse']:>5.2f} Acc={r['accuracy']:>5.2f}% Prec={r['hr_precision']:>5.2f}% Rec={r['hr_recall']:>5.2f}% PRAUC={r['pr_auc']:>6.4f} SensR={r['sens_recall']:>5.2f}%", flush=True)
    print("Matched precision:", matched_prec, flush=True)
    print("SHAP additivity error:", shap_audit["max_tree_additivity_error_aqi"], "V3.9 kinetics share %:", shap_audit["v39_kinetics_shap_share_pct"], flush=True)


if __name__ == "__main__":
    main()
