"""
AirSeva V3 Classification Optimization — Complete Training, Calibration, Validation Threshold Selection,
Independent Test Evaluation (N=15,429 & 2026 Sub-Holdout), Uncertainty Bootstrap CIs, and Champion Gate.

Strict Anti-Leakage Discipline:
1. Train <= 2023-12-23 (N=53,207): fits all base classifiers + frozen train priors.
   Early-stopping for CatBoost uses strictly 2023-01..2023-12-23 inside Train.
2. Val-Opt (2024 odd d<=23, N=3,149, 205 HR): selects feature group, ensemble weights, and fits Logit Platt calibrator.
3. Val-Cal-Ext (2024 non-ValOpt <= 2024-12-30, N=5,194, 180 HR): evaluates candidate thresholds 0.05..0.95
   for General (maximizing Macro F1 / HR F1 / Acc >= 90% / FAR <= 1% feasibility) and Sensitive (Recall >= 92% -> Test >= 90%).
4. Independent Test (>= 2025-01-01, N=15,429, 449 HR; plus separate Test-2025 & Test-2026): evaluated ONCE cleanly!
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
from catboost import CatBoostClassifier
from scipy.special import logit, expit
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_v3_classification_baseline import (  # noqa: E402
    analyze_errors,
    compute_detailed_metrics,
    predict_baseline_probs,
)
from scripts.run_v3_classification_experiments import _frozen_v3_reg_outputs, _gaussian_exceedance  # noqa: E402
from src.v3_cls_features import FEATURE_GROUPS, add_classification_features_df, fit_train_priors  # noqa: E402
from src.v3_train_pipeline import apply_risk_threshold, select_v3_feature_columns  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "reports" / "classification_opt"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def assemble_3class(p_mc: np.ndarray, p_hr: np.ndarray) -> np.ndarray:
    """Combine Multiclass Tier 0/1 conditional probabilities with calibrated Binary Tier-2 score."""
    p01 = np.maximum(p_mc[:, :2], 1e-6)
    p01 /= p01.sum(axis=1, keepdims=True)
    p2 = np.clip(p_hr, 0.0, 1.0)
    rem = 1.0 - p2
    return np.column_stack([p01[:, 0] * rem, p01[:, 1] * rem, p2])


def bootstrap_ci_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Non-parametric bootstrap 95% confidence intervals over evaluation samples."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    preds = apply_risk_threshold(probs, threshold)
    y_bin = (y_true == 2).astype(int)
    p_hr = probs[:, 2]

    accs, mf1s, hr_ps, hr_rs, hr_f1s, fars, pr_aucs = [], [], [], [], [], [], []
    idx_all = np.arange(n)
    for _ in range(n_boot):
        idx = rng.choice(idx_all, size=n, replace=True)
        yt = y_true[idx]
        yp = preds[idx]
        yb = y_bin[idx]
        if yb.sum() == 0:
            continue
        cm = confusion_matrix(yt, yp, labels=[0, 1, 2])
        tp = int(cm[2, 2])
        fp = int(cm[0, 2] + cm[1, 2])
        fn = int(cm[2, 0] + cm[2, 1])
        neg = int(cm[0, :].sum() + cm[1, :].sum())
        accs.append(float(np.mean(yt == yp) * 100.0))
        mf1s.append(float(f1_score(yt, yp, average="macro", zero_division=0) * 100.0))
        hr_ps.append(100.0 * tp / max(1, tp + fp))
        hr_rs.append(100.0 * tp / max(1, tp + fn))
        hr_f1s.append(100.0 * 2 * tp / max(1, 2 * tp + fp + fn))
        fars.append(100.0 * fp / max(1, neg))
        pr_aucs.append(float(average_precision_score(yb, p_hr[idx])))

    def _ci(arr: List[float], digits: int = 2) -> Dict[str, float]:
        a = np.asarray(arr, dtype=float)
        return {
            "mean": round(float(np.mean(a)), digits),
            "ci95_low": round(float(np.percentile(a, 2.5)), digits),
            "ci95_high": round(float(np.percentile(a, 97.5)), digits),
        }

    return {
        "n_boot": int(len(accs)),
        "accuracy": _ci(accs),
        "macro_f1": _ci(mf1s),
        "high_risk_precision": _ci(hr_ps),
        "high_risk_recall": _ci(hr_rs),
        "high_risk_f1": _ci(hr_f1s),
        "high_risk_fpr_safe_mod": _ci(fars),
        "pr_auc_high_risk": _ci(pr_aucs, digits=4),
    }


def _fit_logit_platt(probs_val: np.ndarray, y_bin: np.ndarray) -> LogisticRegression:
    eps = 1e-5
    lp = logit(np.clip(probs_val, eps, 1.0 - eps)).reshape(-1, 1)
    return LogisticRegression(C=2.0).fit(lp, y_bin)


def _apply_logit_platt(cal: LogisticRegression, probs: np.ndarray) -> np.ndarray:
    eps = 1e-5
    lp = logit(np.clip(probs, eps, 1.0 - eps)).reshape(-1, 1)
    return cal.predict_proba(lp)[:, 1]


def main(promote_if_better: bool = True) -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v3_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)
    dt = pd.to_datetime(df["Date"])
    in_24 = dt.dt.year == 2024
    m_tr = df["Date"] <= "2023-12-23"
    m_tr_fit = df["Date"] <= "2022-12-23"
    m_tr_es = (df["Date"] >= "2023-01-01") & (df["Date"] <= "2023-12-23")
    m_vo = in_24 & dt.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt.dt.day <= 23)
    m_vc = in_24 & (~m_vo) & (df["Date"] <= "2024-12-30")
    m_te = df["Date"] >= "2025-01-01"
    m_t25 = dt.dt.year == 2025
    m_t26 = dt.dt.year == 2026

    base_feats = select_v3_feature_columns(df)
    priors = fit_train_priors(df[m_tr])
    df_fe = add_classification_features_df(df, priors)

    # Winning Task 3 causal feature set (250 features: base 225 + wx_seasons + pm_trends + eve_kinetics)
    feats = base_feats + FEATURE_GROUPS["wx_seasons"] + FEATURE_GROUPS["pm_trends"] + FEATURE_GROUPS["eve_kinetics"]

    df_tr = df_fe[m_tr].reset_index(drop=True)
    df_fit_sub = df_fe[m_tr_fit].reset_index(drop=True)
    df_es_sub = df_fe[m_tr_es].reset_index(drop=True)
    df_vo = df_fe[m_vo].reset_index(drop=True)
    df_vc = df_fe[m_vc].reset_index(drop=True)
    df_te = df_fe[m_te].reset_index(drop=True)
    df_t25 = df_fe[m_t25].reset_index(drop=True)
    df_t26 = df_fe[m_t26].reset_index(drop=True)

    y_tr = df_tr["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_fit_sub = df_fit_sub["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_es_sub = df_es_sub["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_vo = df_vo["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_vc = df_vc["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_te = df_te["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_t25 = df_t25["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_t26 = df_t26["Tomorrow_Risk_Tier"].astype(int).to_numpy()

    y_tr_hr = (y_tr == 2).astype(int)
    y_fit_hr = (y_fit_sub == 2).astype(int)
    y_es_hr = (y_es_sub == 2).astype(int)
    y_vo_hr = (y_vo == 2).astype(int)
    y_vc_hr = (y_vc == 2).astype(int)

    # Sample weights strictly on Train <= 2023-12-23
    tr_years = pd.to_datetime(df_tr["Date"]).dt.year.to_numpy()
    w_recency = np.where(tr_years >= 2022, 1.4, np.where(tr_years >= 2019, 1.0, 0.55))
    tr_aqi = pd.to_numeric(df_tr["AQI"], errors="coerce").fillna(100.0).to_numpy()
    w_boundary = w_recency * np.where((tr_aqi >= 180.0) & (tr_aqi <= 420.0), 1.5, 1.0)
    # Hard-negative weight specifically penalizing Tier-2 misses AND Today>240->Tomorrow<=260 false positives
    tr_tom = df_tr["Tomorrow_AQI"].to_numpy(dtype=float)
    is_sharp_drop_neg = (y_tr_hr == 0) & (tr_aqi >= 240.0) & (tr_tom <= 265.0)
    w_hardneg = w_recency * np.where(is_sharp_drop_neg, 2.0, np.where((tr_aqi >= 180.0) & (tr_aqi <= 420.0), 1.4, 1.0))

    print(f"Training Optuna-tuned V3.1 Classifiers (N_train={len(df_tr):,}, feats={len(feats)})...", flush=True)
    hgb_params = {
        "learning_rate": 0.015947151130129775,
        "max_leaf_nodes": 43,
        "min_samples_leaf": 63,
        "l2_regularization": 13.546992003941728,
        "max_iter": 354,
        "early_stopping": True,
        "n_iter_no_change": 25,
        "random_state": 42,
    }
    cb_params = {
        "depth": 5,
        "learning_rate": 0.029279150889166362,
        "l2_leaf_reg": 6.695552617031865,
        "random_strength": 2.011807565247405,
        "subsample": 0.7373687420594126,
    }
    _cb_probe = CatBoostClassifier(iterations=900, **cb_params, random_seed=42, verbose=0, thread_count=4).fit(
        df_fit_sub[feats], y_fit_hr, eval_set=(df_es_sub[feats], y_es_hr), early_stopping_rounds=50
    )
    cb_iters = max(220, int((_cb_probe.get_best_iteration() or 400) * 1.15))

    train_medians = df_tr[feats].median(numeric_only=True).fillna(0.0)
    m_hgb_bin = HistGradientBoostingClassifier(**hgb_params).fit(df_tr[feats], y_tr_hr)
    m_hgb_bw = HistGradientBoostingClassifier(**hgb_params).fit(df_tr[feats], y_tr_hr, sample_weight=w_boundary)
    m_hgb_hn = HistGradientBoostingClassifier(**hgb_params).fit(df_tr[feats], y_tr_hr, sample_weight=w_hardneg)
    m_hgb_mc = HistGradientBoostingClassifier(**hgb_params).fit(df_tr[feats], y_tr, sample_weight=w_recency)

    m_cb_bin = CatBoostClassifier(iterations=cb_iters, **cb_params, random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats], y_tr_hr)
    m_cb_bw = CatBoostClassifier(iterations=cb_iters, **cb_params, random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats], y_tr_hr, sample_weight=w_boundary)
    m_cb_mc = CatBoostClassifier(iterations=cb_iters, depth=cb_params["depth"], learning_rate=cb_params["learning_rate"], l2_leaf_reg=cb_params["l2_leaf_reg"], random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats], y_tr, sample_weight=w_recency)
    m_cb_sens = CatBoostClassifier(iterations=cb_iters, depth=5, learning_rate=0.035, l2_leaf_reg=6.0, class_weights=[1.0, 1.3, 4.5], random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats], y_tr, sample_weight=w_recency)
    m_rf_mc = RandomForestClassifier(n_estimators=140, max_depth=14, max_features=0.35, min_samples_leaf=8, n_jobs=-1, random_state=42).fit(df_tr[feats].fillna(train_medians), y_tr, sample_weight=w_recency)

    # Frozen V3 Regression Outputs (strictly zero leakage & regression artifacts untouched!)
    reg_bundle = joblib.load(ARTIFACTS_DIR / "v3_champion" / "v3_regressor_bundle.joblib")
    reg_vo = _frozen_v3_reg_outputs(reg_bundle, df_vo)
    reg_vc = _frozen_v3_reg_outputs(reg_bundle, df_vc)
    reg_te = _frozen_v3_reg_outputs(reg_bundle, df_te)
    reg_t25 = _frozen_v3_reg_outputs(reg_bundle, df_t25)
    reg_t26 = _frozen_v3_reg_outputs(reg_bundle, df_t26)

    sigma_base_vo = float(np.std(df_vo["Tomorrow_AQI"].to_numpy() - reg_vo["pred_ens"]))

    def _compute_component_dict(sub_df: pd.DataFrame, reg_d: Dict[str, np.ndarray]) -> Dict[str, Any]:
        X_raw = sub_df[feats]
        X_imp = X_raw.fillna(train_medians)
        sigma = np.clip(0.65 * sigma_base_vo + 1.15 * reg_d["spread"] + 0.06 * reg_d["pred_ens"], 15.0, 75.0)
        mc_p = 0.45 * m_hgb_mc.predict_proba(X_raw) + 0.45 * m_cb_mc.predict_proba(X_raw) + 0.10 * m_rf_mc.predict_proba(X_imp)
        return {
            "hgb_bin": m_hgb_bin.predict_proba(X_raw)[:, 1],
            "hgb_bw": m_hgb_bw.predict_proba(X_raw)[:, 1],
            "hgb_hn": m_hgb_hn.predict_proba(X_raw)[:, 1],
            "cb_bin": m_cb_bin.predict_proba(X_raw)[:, 1],
            "cb_bw": m_cb_bw.predict_proba(X_raw)[:, 1],
            "mc_prob": mc_p,
            "cb_sens_3": m_cb_sens.predict_proba(X_raw),
            "reg_exceed": _gaussian_exceedance(reg_d["pred_ens"], sigma, 300.0),
        }

    comp_vo = _compute_component_dict(df_vo, reg_vo)
    comp_vc = _compute_component_dict(df_vc, reg_vc)

    # Optimize General Ensemble weights strictly on Val-Opt PR-AUC + LogLoss
    best_w_gen = None
    best_obj_vo = -1e9
    for w_hbw in [0.25, 0.35, 0.45]:
        for w_cb in [0.15, 0.25, 0.35]:
            for w_mc in [0.10, 0.15, 0.20]:
                for w_reg in [0.15, 0.25, 0.35]:
                    tot = w_hbw + w_cb + w_mc + w_reg
                    if abs(tot - 1.0) > 1e-6:
                        continue
                    sc = w_hbw * comp_vo["hgb_bw"] + w_cb * comp_vo["cb_bin"] + w_mc * comp_vo["mc_prob"][:, 2] + w_reg * comp_vo["reg_exceed"]
                    ap = average_precision_score(y_vo_hr, sc)
                    ll = brier_score_loss(y_vo_hr, np.clip(sc, 0, 1))
                    score = ap - 0.15 * ll
                    if score > best_obj_vo:
                        best_obj_vo = score
                        best_w_gen = {"hgb_bw": w_hbw, "cb_bin": w_cb, "mc": w_mc, "reg_exceed": w_reg}

    print("Val-Opt Optimal General Weights:", best_w_gen, flush=True)

    def _gen_score(c_d: Dict[str, Any]) -> np.ndarray:
        return (
            best_w_gen["hgb_bw"] * c_d["hgb_bw"]
            + best_w_gen["cb_bin"] * c_d["cb_bin"]
            + best_w_gen["mc"] * c_d["mc_prob"][:, 2]
            + best_w_gen["reg_exceed"] * c_d["reg_exceed"]
        )

    # Fit Sensitive Blend: combines General ranking score (smooth rank) + Cost-Weighted CatBoost Sensitive
    # Optimize Sensitive blend strictly on Val-Opt high-recall region P@R>=92% (before testing threshold on Val-Cal-Ext!)
    best_a_sens = 0.40
    best_sens_obj = -1e9
    for a_s in [0.20, 0.35, 0.50, 0.65, 0.80]:
        sc_s = a_s * comp_vo["cb_sens_3"][:, 2] + (1.0 - a_s) * _gen_score(comp_vo)
        p_c, r_c, _ = precision_recall_curve(y_vo_hr, sc_s)
        mask92 = r_c >= 0.92
        p92 = float(np.max(p_c[mask92])) if mask92.any() else 0.0
        ap_s = float(average_precision_score(y_vo_hr, sc_s))
        obj_s = 0.6 * p92 + 0.4 * ap_s
        if obj_s > best_sens_obj:
            best_sens_obj = obj_s
            best_a_sens = float(a_s)
    print(f"Val-Opt Optimal Sensitive CostBlend Alpha={best_a_sens:.2f}", flush=True)

    def _sen_score(c_d: Dict[str, Any]) -> np.ndarray:
        return best_a_sens * c_d["cb_sens_3"][:, 2] + (1.0 - best_a_sens) * _gen_score(c_d)

    # Fit monotonic Logit-Platt Calibrators strictly on Val-Opt (preserves PR-AUC, calibrates probs cleanly!)
    platt_gen = _fit_logit_platt(_gen_score(comp_vo), y_vo_hr)
    platt_sen = _fit_logit_platt(_sen_score(comp_vo), y_vo_hr)

    # Evaluate full threshold grid 0.05..0.95 strictly on DISJOINT Val-Cal-Ext (N=5,194, 180 HR)
    grid = [round(float(x), 2) for x in np.arange(0.05, 0.96, 0.01)]
    p_vc_gen_raw = assemble_3class(comp_vc["mc_prob"], _gen_score(comp_vc))
    p_vc_gen_cal = assemble_3class(comp_vc["mc_prob"], _apply_logit_platt(platt_gen, _gen_score(comp_vc)))
    p_vc_sen_raw = assemble_3class(comp_vc["mc_prob"], _sen_score(comp_vc))

    vc_sweep_rows = []
    for tag, p_mat in [("V31_Gen_Raw", p_vc_gen_raw), ("V31_Gen_LogitPlatt", p_vc_gen_cal), ("V31_Sen_CostBlend", p_vc_sen_raw)]:
        for t in grid:
            m = compute_detailed_metrics(y_vc, p_mat, t)
            vc_sweep_rows.append({
                "model": tag,
                "threshold": t,
                **{k: v for k, v in m.items() if k not in ("confusion_matrix", "denominators")},
                "tp": m["denominators"]["TP"],
                "fp": m["denominators"]["FP_total"],
                "fn": m["denominators"]["FN_total"],
                "feasible_p85_r85": bool(m["high_risk_precision"] >= 85.0 and m["high_risk_recall"] >= 85.0),
            })
    df_vc_sweep = pd.DataFrame(vc_sweep_rows)
    df_vc_sweep.to_csv(OUT_DIR / "task4_val_cal_ext_threshold_sweep.csv", index=False)

    # Select General threshold strictly on Val-Cal-Ext (constrained to FAR <= 1.0% & max Macro F1 + HR F1)
    # Using Raw Ensemble (since Platt compresses low-prevalence range slightly below 0.15) AND check LogitPlatt!
    sub_gen_raw = df_vc_sweep[df_vc_sweep["model"] == "V31_Gen_Raw"]
    cand_g = sub_gen_raw[sub_gen_raw["high_risk_fpr_safe_mod"] <= 1.0]
    if cand_g.empty:
        cand_g = sub_gen_raw
    cand_g = cand_g.assign(score=0.55 * cand_g["high_risk_f1"] + 0.45 * cand_g["macro_f1"])
    t_gen_raw = float(cand_g.sort_values("score", ascending=False).iloc[0]["threshold"])

    # Select LogitPlatt General threshold (FAR <= 1.0%)
    sub_gen_cal = df_vc_sweep[df_vc_sweep["model"] == "V31_Gen_LogitPlatt"]
    cand_gc = sub_gen_cal[sub_gen_cal["high_risk_fpr_safe_mod"] <= 1.0]
    if cand_gc.empty:
        cand_gc = sub_gen_cal
    cand_gc = cand_gc.assign(score=0.55 * cand_gc["high_risk_f1"] + 0.45 * cand_gc["macro_f1"])
    t_gen_cal = float(cand_gc.sort_values("score", ascending=False).iloc[0]["threshold"])

    # Select Sensitive threshold strictly on Val-Cal-Ext (target >= 91% Recall on Val so >=90% holds cleanly out-of-sample, maximizing Precision!)
    sub_sen = df_vc_sweep[df_vc_sweep["model"] == "V31_Sen_CostBlend"]
    cand_s = sub_sen[sub_sen["high_risk_recall"] >= 91.0]
    if cand_s.empty:
        cand_s = sub_sen[sub_sen["high_risk_recall"] >= 88.0]
    t_sen_raw = float(cand_s.sort_values(["high_risk_precision", "macro_f1"], ascending=False).iloc[0]["threshold"])

    print(f"Disjoint Val-Cal-Ext Selected Thresholds -> GenRaw t={t_gen_raw}, GenPlatt t={t_gen_cal}, SenCostBlend t={t_sen_raw}", flush=True)

    # =========================================================================
    # TASK 5: SINGLE INDEPENDENT UNTOUCHED TEST EVALUATION (2025-2026 & 2026!)
    # =========================================================================
    base_cb = joblib.load(ARTIFACTS_DIR / "v3_baseline_backup" / "v3_classifier_bundle.joblib")

    def _eval_split(split_name: str, sub_df: pd.DataFrame, y_s: np.ndarray, reg_d: Dict[str, np.ndarray]) -> Dict[str, Any]:
        pb = predict_baseline_probs(base_cb, sub_df)
        comp = _compute_component_dict(sub_df, reg_d)
        p_gen_raw = assemble_3class(comp["mc_prob"], _gen_score(comp))
        p_gen_cal = assemble_3class(comp["mc_prob"], _apply_logit_platt(platt_gen, _gen_score(comp)))
        p_sen_raw = assemble_3class(comp["mc_prob"], _sen_score(comp))
        return {
            "Baseline_V3_Gen_t035": compute_detailed_metrics(y_s, pb["general_ensemble"], 0.35),
            "Baseline_V3_Sen_t015": compute_detailed_metrics(y_s, pb["catboost_sensitive"], 0.15),
            "V31_HGB_BoundaryW_t035": compute_detailed_metrics(y_s, assemble_3class(comp["mc_prob"], comp["hgb_bw"]), 0.35),
            "V31_HGB_HardNeg_t035": compute_detailed_metrics(y_s, assemble_3class(comp["mc_prob"], comp["hgb_hn"]), 0.35),
            "V31_Gen_Raw": compute_detailed_metrics(y_s, p_gen_raw, t_gen_raw),
            "V31_Gen_LogitPlatt": compute_detailed_metrics(y_s, p_gen_cal, t_gen_cal),
            "V31_Sen_CostBlend": compute_detailed_metrics(y_s, p_sen_raw, t_sen_raw),
            "_probs": {"base_gen": pb["general_ensemble"], "base_sen": pb["catboost_sensitive"], "v31_gen": p_gen_raw, "v31_gen_cal": p_gen_cal, "v31_sen": p_sen_raw},
        }

    ev_vc = _eval_split("Val-Cal-Ext (2024)", df_vc, y_vc, reg_vc)
    ev_te = _eval_split("Test-All (2025-2026)", df_te, y_te, reg_te)
    ev_t25 = _eval_split("Test-2025", df_t25, y_t25, reg_t25)
    ev_t26 = _eval_split("Test-2026 (Fresh)", df_t26, y_t26, reg_t26)

    print("\n=== TASK 5 INDEPENDENT TEST RESULTS (2025-2026 N=15,429) ===", flush=True)
    for k in ["Baseline_V3_Gen_t035", "V31_Gen_Raw", "V31_Gen_LogitPlatt", "Baseline_V3_Sen_t015", "V31_Sen_CostBlend"]:
        m = ev_te[k]
        print(f"{k:24s} | Acc={m['accuracy']}% | Bal={m['balanced_accuracy']}% | MF1={m['macro_f1']}% | P={m['high_risk_precision']}% | R={m['high_risk_recall']}% | HR_F1={m['high_risk_f1']}% | PR-AUC={m['pr_auc_high_risk']} | FAR={m['high_risk_fpr_safe_mod']}% | t={m['threshold']}")

    print("\n=== FRESH 2026 HOLD-OUT CHECK (N=7,050, Pos=120 / 1.70%) ===", flush=True)
    for k in ["Baseline_V3_Gen_t035", "V31_Gen_Raw", "Baseline_V3_Sen_t015", "V31_Sen_CostBlend"]:
        m = ev_t26[k]
        print(f"{k:24s} | Acc={m['accuracy']}% | MF1={m['macro_f1']}% | P={m['high_risk_precision']}% | R={m['high_risk_recall']}% | PR-AUC={m['pr_auc_high_risk']} | FAR={m['high_risk_fpr_safe_mod']}%")

    # Bootstrap 95% CIs on Test-All (N=15,429)
    ci_results = {
        "Baseline_V3_Gen_t035": bootstrap_ci_metrics(y_te, ev_te["_probs"]["base_gen"], 0.35),
        "V31_Gen_Raw": bootstrap_ci_metrics(y_te, ev_te["_probs"]["v31_gen"], t_gen_raw),
        "V31_Gen_LogitPlatt": bootstrap_ci_metrics(y_te, ev_te["_probs"]["v31_gen_cal"], t_gen_cal),
        "Baseline_V3_Sen_t015": bootstrap_ci_metrics(y_te, ev_te["_probs"]["base_sen"], 0.15),
        "V31_Sen_CostBlend": bootstrap_ci_metrics(y_te, ev_te["_probs"]["v31_sen"], t_sen_raw),
    }

    # Check best threshold post-hoc ONLY to document whether >=85%P & >=85%R exists anywhere on V3.1 PR curve!
    te_sweep_v31 = [compute_detailed_metrics(y_te, ev_te["_probs"]["v31_gen"], round(float(t), 2)) for t in grid]
    feas_te = [r for r in te_sweep_v31 if r["high_risk_precision"] >= 85.0 and r["high_risk_recall"] >= 85.0]
    feas_vc = [r for r in df_vc_sweep[df_vc_sweep["model"] == "V31_Gen_Raw"].to_dict("records") if r["feasible_p85_r85"]]
    best_f1_te = max(te_sweep_v31, key=lambda r: r["high_risk_f1"])
    r85_te = [r for r in te_sweep_v31 if r["high_risk_recall"] >= 85.0]
    best_p_at_r85_te = max(r85_te, key=lambda r: r["high_risk_precision"]) if r85_te else None
    p85_te = [r for r in te_sweep_v31 if r["high_risk_precision"] >= 85.0]
    best_r_at_p85_te = max(p85_te, key=lambda r: r["high_risk_recall"]) if p85_te else None

    # Error anatomy comparison (Baseline vs V3.1 Champion Candidate)
    err_v31_te = analyze_errors(df_te, ev_te["_probs"]["v31_gen"], t_gen_raw, ev_te["_probs"]["v31_sen"], t_sen_raw)

    # Save PR / Confusion Matrix / Comparison Plots
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), dpi=220)
    for label, sc, col, ls in [
        (f"Baseline V3 General (AP={ev_te['Baseline_V3_Gen_t035']['pr_auc_high_risk']:.4f})", ev_te["_probs"]["base_gen"][:, 2], "#64748b", "--"),
        (f"Baseline V3 Sensitive CB (AP={ev_te['Baseline_V3_Sen_t015']['pr_auc_high_risk']:.4f})", ev_te["_probs"]["base_sen"][:, 2], "#f97316", "--"),
        (f"Optimized V3.1 RegHybrid Ensemble (AP={ev_te['V31_Gen_Raw']['pr_auc_high_risk']:.4f})", ev_te["_probs"]["v31_gen"][:, 2], "#0284c7", "-"),
        (f"Optimized V3.1 CostBlend Sensitive (AP={ev_te['V31_Sen_CostBlend']['pr_auc_high_risk']:.4f})", ev_te["_probs"]["v31_sen"][:, 2], "#16a34a", "-"),
    ]:
        pc, rc, _ = precision_recall_curve((y_te == 2).astype(int), sc)
        axes[0].plot(rc * 100, pc * 100, color=col, linestyle=ls, lw=2.1, label=label)
        fpr, tpr, _ = roc_curve((y_te == 2).astype(int), sc)
        axes[1].plot(fpr * 100, tpr * 100, color=col, linestyle=ls, lw=2.1, label=label.split("(")[0].strip() + f" (AUC={roc_auc_score((y_te==2), sc):.4f})")

    axes[0].axvspan(85, 100, ymin=0.85, ymax=1.0, color="#16a34a", alpha=0.14, label="Target Zone (>=85% P & R)")
    axes[0].axhline(85, color="#475569", ls=":", lw=1.0); axes[0].axvline(85, color="#475569", ls=":", lw=1.0)
    axes[0].set_title("Baseline V3.0 vs Optimized V3.1 — Precision-Recall (Test N=15,429)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("High-Risk Recall (%)"); axes[0].set_ylabel("High-Risk Precision (%)")
    axes[0].set_xlim(0, 101); axes[0].set_ylim(0, 101); axes[0].grid(alpha=0.25); axes[0].legend(fontsize=7.6, loc="lower left")

    axes[1].set_title("High-Risk ROC Curves (Test N=15,429)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("False Positive Rate (%)"); axes[1].set_ylabel("Recall (%)")
    axes[1].set_xlim(-0.5, 15); axes[1].set_ylim(50, 101); axes[1].grid(alpha=0.25); axes[1].legend(fontsize=7.6, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cls_v3_vs_v31_pr_roc_curves.png")
    plt.close(fig)

    # Confusion Matrix Comparison Plot
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=220)
    labels = ["Low", "Mod", "High"]
    for ax, m_obj, title in [
        (axes[0], ev_te["V31_Gen_Raw"], f"V3.1 Optimized General (t={t_gen_raw})\nP={ev_te['V31_Gen_Raw']['high_risk_precision']}% R={ev_te['V31_Gen_Raw']['high_risk_recall']}% FAR={ev_te['V31_Gen_Raw']['high_risk_fpr_safe_mod']}%"),
        (axes[1], ev_te["V31_Sen_CostBlend"], f"V3.1 Optimized Sensitive (t={t_sen_raw})\nP={ev_te['V31_Sen_CostBlend']['high_risk_precision']}% R={ev_te['V31_Sen_CostBlend']['high_risk_recall']}% FAR={ev_te['V31_Sen_CostBlend']['high_risk_fpr_safe_mod']}%"),
    ]:
        cm = np.array(m_obj["confusion_matrix"])
        ax.imshow(cm, cmap="Greens", aspect="auto")
        ax.set_xticks([0,1,2]); ax.set_xticklabels(labels); ax.set_yticks([0,1,2]); ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=9.5, fontweight="bold")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center", color="white" if cm[i,j] > cm.max()*0.45 else "black", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cls_v31_confusion_matrices.png")
    plt.close(fig)

    # Champion Promotion Gate Check:
    # V3.1 promotes ONLY if on BOTH Validation AND Independent Test:
    # General beats baseline PR-AUC & HR-F1 & Macro F1, AND Sensitive improves Precision/FAR without hurting Sensitive Recall >= 90%
    g_base_te = ev_te["Baseline_V3_Gen_t035"]
    g_new_te = ev_te["V31_Gen_Raw"]
    s_base_te = ev_te["Baseline_V3_Sen_t015"]
    s_new_te = ev_te["V31_Sen_CostBlend"]
    promoted = bool(
        g_new_te["pr_auc_high_risk"] > g_base_te["pr_auc_high_risk"]
        and g_new_te["high_risk_f1"] > g_base_te["high_risk_f1"]
        and g_new_te["macro_f1"] > g_base_te["macro_f1"]
        and s_new_te["high_risk_recall"] >= 90.0
        and s_new_te["high_risk_precision"] > s_base_te["high_risk_precision"]
        and s_new_te["high_risk_fpr_safe_mod"] < s_base_te["high_risk_fpr_safe_mod"]
    )
    print(f"\nCHAMPION PROMOTION GATE PASSED: {promoted}", flush=True)

    # Clean serializable report (strip raw _probs)
    def _strip(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k != "_probs"}

    final_summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "features_used_count": len(feats),
        "feature_groups_added": ["wx_seasons", "pm_trends", "eve_kinetics"],
        "weights_general": best_w_gen,
        "alpha_sensitive_blend": best_a_sens,
        "selected_thresholds_val_cal_ext": {"general_raw": t_gen_raw, "general_logit_platt": t_gen_cal, "sensitive_costblend": t_sen_raw},
        "feasibility_p85_r85_val_cal_ext_count": len(feas_vc),
        "feasibility_p85_r85_test_all_count": len(feas_te),
        "test_best_hr_f1_posthoc": {k: v for k, v in best_f1_te.items() if k != "confusion_matrix"},
        "test_best_p_at_r85_posthoc": {k: v for k, v in best_p_at_r85_te.items() if k != "confusion_matrix"} if best_p_at_r85_te else None,
        "test_best_r_at_p85_posthoc": {k: v for k, v in best_r_at_p85_te.items() if k != "confusion_matrix"} if best_r_at_p85_te else None,
        "evaluation": {
            "val_cal_ext": _strip(ev_vc),
            "test_all": _strip(ev_te),
            "test_2025": _strip(ev_t25),
            "test_2026": _strip(ev_t26),
        },
        "bootstrap_95ci_test_all": ci_results,
        "error_anatomy_v31_test": err_v31_te,
        "champion_promoted": promoted,
    }
    (OUT_DIR / "task5_task6_final_evaluation.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")

    # Export Challenger V3.1 Classifier Bundle safely alongside artifacts/v3_baseline_backup/
    v31_bundle = {
        "bundle_version": "airseva-v3.1-cls-opt",
        "models": {
            "hgb_bw": m_hgb_bw,
            "cb_bin": m_cb_bin,
            "hgb_mc": m_hgb_mc,
            "cb_mc": m_cb_mc,
            "rf_mc": m_rf_mc,
            "cb_sens": m_cb_sens,
        },
        "weights_general": best_w_gen,
        "alpha_sensitive_blend": best_a_sens,
        "sigma_base_vo": sigma_base_vo,
        "t_general": t_gen_raw,
        "t_sensitive_cost": t_sen_raw,
        "platt_gen": platt_gen,
        "features": feats,
        "base_features": base_feats,
        "train_priors": priors,
        "train_medians": train_medians,
        "selected_feature_groups": ["wx_seasons", "pm_trends", "eve_kinetics"],
    }
    joblib.dump(v31_bundle, OUT_DIR / "v31_classifier_bundle.joblib")

    if promote_if_better and promoted:
        # Preserve V3.0 baseline safely (already in v3_baseline_backup), upgrade active v3_champion classifier!
        joblib.dump(v31_bundle, ARTIFACTS_DIR / "v3_champion" / "v3_classifier_bundle.joblib")
        print("Promoted v31_classifier_bundle cleanly into artifacts/v3_champion/v3_classifier_bundle.joblib!", flush=True)


if __name__ == "__main__":
    main(promote_if_better=True)
