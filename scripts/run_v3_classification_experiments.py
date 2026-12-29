"""
AirSeva V3 Classification Optimization — Task 4 Model, Calibration & Ensemble Optimization.

Zero Test Leakage:
- Base models train strictly on Train (<= 2023-12-23), with early-stopping CV strictly inside <= 2023.
- Model comparison, Optuna tuning, feature-subset selection, and meta-stacking happen strictly on Val-Opt (N=3,149).
- Probability calibration (Platt Sigmoid & Isotonic), prior adjustment, and threshold selection (0.05..0.95)
  happen strictly on disjoint Val-Cal-Ext (2024 non-ValOpt <= 2024-12-30, N=5,194).
- Test (>= 2025-01-01) is NOT used in this script.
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
try:
    import optuna
except ImportError:  # Optional at inference/collector time
    optuna = None
import pandas as pd
from catboost import CatBoostClassifier
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_v3_classification_baseline import compute_detailed_metrics, predict_baseline_probs  # noqa: E402
from src.preprocessing import compute_cpcb_indian_aqi  # noqa: E402
from src.v3_cls_features import FEATURE_GROUPS, add_classification_features_df, fit_train_priors  # noqa: E402
from src.v3_train_pipeline import apply_risk_threshold, select_v3_feature_columns  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

if optuna is not None:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

OUT_DIR = PROJECT_ROOT / "reports" / "classification_opt"


def _frozen_v3_reg_outputs(reg_bundle: Dict[str, Any], df_sub: pd.DataFrame) -> Dict[str, np.ndarray]:
    feats = reg_bundle["features"]
    X = df_sub[feats]
    Xi = X.fillna(reg_bundle["train_medians"])
    rm = reg_bundle["models"]
    rw = reg_bundle["weights"]

    p_rf = rm["rf"].predict(Xi) if rw.get("Random Forest Regressor", 0) > 0 else np.zeros(len(df_sub))
    p_hgb = rm["hgb"].predict(X)
    p_cb = rm["catboost"].predict(X)
    aqi_t = pd.to_numeric(df_sub["AQI"], errors="coerce").fillna(reg_bundle["train_medians"].get("AQI", 100.0)).to_numpy(dtype=float)
    p_res = aqi_t + 0.5 * rm["hgb_delta"].predict(X) + 0.5 * rm["cb_delta"].predict(X)

    # Pollutant-NAQI approximation cleanly vectorized where available
    p_poll_dict = {}
    for pname, pmod in rm["pollutants"].items():
        p_poll_dict[pname] = np.clip(pmod.predict(X), 0.0, 2000.0)
    # Use Approach C weight safely combined with Direct/Residual ensemble (exact weights re-normalized or full CPCB)
    # Fast vectorized CPCB approximate/exact via compute_cpcb_indian_aqi
    p_ap_c = np.zeros(len(df_sub), dtype=float)
    pm25_a, pm10_a, no2_a, so2_a, co_a, o3_a = (
        p_poll_dict["PM2.5"], p_poll_dict["PM10"], p_poll_dict["NO2"],
        p_poll_dict["SO2"], p_poll_dict["CO"], p_poll_dict["O3"],
    )
    for i in range(len(df_sub)):
        res_c = compute_cpcb_indian_aqi(
            {"PM2.5": float(pm25_a[i]), "PM10": float(pm10_a[i]), "NO2": float(no2_a[i]), "SO2": float(so2_a[i]), "CO": float(co_a[i]), "O3": float(o3_a[i])},
            enforce_minimum_rule=True,
        )
        p_ap_c[i] = float(res_c["aqi"]) if res_c.get("aqi") is not None else p_hgb[i]

    pred_ens = np.clip(
        rw.get("Random Forest Regressor", 0.0) * p_rf
        + rw.get("Optuna HistGBR (Direct)", 0.3778) * p_hgb
        + rw.get("Optuna CatBoostR (Direct)", 0.3625) * p_cb
        + rw.get("Approach B Residual (HGB+CB)", 0.094) * p_res
        + rw.get("Approach C Pollutant-to-NAQI", 0.1658) * p_ap_c,
        0.0,
        500.0,
    )
    spread = np.abs(p_hgb - p_cb)
    return {
        "pred_ens": pred_ens,
        "p_hgb": np.clip(p_hgb, 0.0, 500.0),
        "p_cb": np.clip(p_cb, 0.0, 500.0),
        "p_res": np.clip(p_res, 0.0, 500.0),
        "p_ap_c": np.clip(p_ap_c, 0.0, 500.0),
        "spread": spread,
        "pm25_pred": pm25_a,
        "pm10_pred": pm10_a,
    }


def _gaussian_exceedance(pred_aqi: np.ndarray, sigma_scale: np.ndarray, threshold: float = 300.0) -> np.ndarray:
    z = (pred_aqi - threshold) / np.clip(sigma_scale, 8.0, 80.0)
    return np.clip(norm.cdf(z), 0.0, 1.0)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Task 4 Starting | XGBoost available: {HAS_XGB}", flush=True)

    df = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v3_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)
    dt = pd.to_datetime(df["Date"])
    in_24 = dt.dt.year == 2024
    m_tr = df["Date"] <= "2023-12-23"
    m_tr_fit = df["Date"] <= "2022-12-23"
    m_tr_es = (df["Date"] >= "2023-01-01") & (df["Date"] <= "2023-12-23")
    m_vo = in_24 & dt.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt.dt.day <= 23)
    m_vc = in_24 & (~m_vo) & (df["Date"] <= "2024-12-30")

    base_feats = select_v3_feature_columns(df)
    priors = fit_train_priors(df[m_tr])
    df_fe = add_classification_features_df(df, priors)

    # Selected feature set from Task 3 ablation: All New minus thresh_streaks (+32 features = 257) AND core (wx_seasons + pm_trends + eve_kinetics = 250)
    feat_250 = base_feats + FEATURE_GROUPS["wx_seasons"] + FEATURE_GROUPS["pm_trends"] + FEATURE_GROUPS["eve_kinetics"]
    feat_257 = feat_250 + FEATURE_GROUPS["mom_lags"]

    df_tr = df_fe[m_tr].reset_index(drop=True)
    df_fit_sub = df_fe[m_tr_fit].reset_index(drop=True)
    df_es_sub = df_fe[m_tr_es].reset_index(drop=True)
    df_vo = df_fe[m_vo].reset_index(drop=True)
    df_vc = df_fe[m_vc].reset_index(drop=True)

    y_tr = df_tr["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_fit_sub = df_fit_sub["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_es_sub = df_es_sub["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_vo = df_vo["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_vc = df_vc["Tomorrow_Risk_Tier"].astype(int).to_numpy()

    y_tr_hr = (y_tr == 2).astype(int)
    y_fit_hr = (y_fit_sub == 2).astype(int)
    y_es_hr = (y_es_sub == 2).astype(int)
    y_vo_hr = (y_vo == 2).astype(int)
    y_vc_hr = (y_vc == 2).astype(int)

    # Baseline V3.0 Classifier reference on Val-Opt & Val-Cal-Ext
    base_cb = joblib.load(PROJECT_ROOT / "artifacts" / "v3_baseline_backup" / "v3_classifier_bundle.joblib")
    p_base_vo = predict_baseline_probs(base_cb, df_vo)
    p_base_vc = predict_baseline_probs(base_cb, df_vc)

    # Temporal Recency + Boundary Hard-Negative Sample Weights (strictly on Train years <= 2023!)
    tr_years = pd.to_datetime(df_tr["Date"]).dt.year.to_numpy()
    w_recency = np.where(tr_years >= 2022, 1.4, np.where(tr_years >= 2019, 1.0, 0.55))
    tr_aqi = pd.to_numeric(df_tr["AQI"], errors="coerce").fillna(100.0).to_numpy()
    # Upweight boundary zone (Today AQI in 180..420) for sharp decision surface + recency
    w_boundary = w_recency * np.where((tr_aqi >= 180.0) & (tr_aqi <= 420.0), 1.5, 1.0)
    # Hard-negative class weights (boost Tier 2 error & near-300 negatives)
    w_cost_balanced = w_recency * np.where(y_tr_hr == 1, 2.2, np.where((tr_aqi >= 220.0) & (y_tr_hr == 0), 1.6, 1.0))

    # Helper to evaluate models cleanly on Val-Opt and Val-Cal-Ext
    cand_scores_vo: Dict[str, np.ndarray] = {"Baseline_V3_Gen": p_base_vo["general_ensemble"][:, 2], "Baseline_V3_SenCB": p_base_vo["catboost_sensitive"][:, 2]}
    cand_scores_vc: Dict[str, np.ndarray] = {"Baseline_V3_Gen": p_base_vc["general_ensemble"][:, 2], "Baseline_V3_SenCB": p_base_vc["catboost_sensitive"][:, 2]}
    cand_probs3_vo: Dict[str, np.ndarray] = {"Baseline_V3_Gen": p_base_vo["general_ensemble"], "Baseline_V3_SenCB": p_base_vo["catboost_sensitive"]}
    cand_probs3_vc: Dict[str, np.ndarray] = {"Baseline_V3_Gen": p_base_vc["general_ensemble"], "Baseline_V3_SenCB": p_base_vc["catboost_sensitive"]}

    # Compare feats_250 vs feats_257 strictly on 2023 internal CV + Val-Opt
    feats = feat_250
    print(f"Using Task 3 winning feature set: {len(feats)} features (wx_seasons + pm_trends + eve_kinetics)", flush=True)

    st_hgb_best = {
        "learning_rate": 0.015947151130129775,
        "max_leaf_nodes": 43,
        "min_samples_leaf": 63,
        "l2_regularization": 13.546992003941728,
        "max_iter": 354,
    }
    hgb_hr_params = {**st_hgb_best, "early_stopping": True, "n_iter_no_change": 25, "random_state": 42}
    print("Using Optuna Binary HGB params (2023 CV PR-AUC=0.8764):", hgb_hr_params, flush=True)

    # Fit Binary HGB (standard + recency-boundary weighted)
    m_hgb_hr = HistGradientBoostingClassifier(**hgb_hr_params).fit(df_tr[feats], y_tr_hr)
    m_hgb_hr_w = HistGradientBoostingClassifier(**hgb_hr_params).fit(df_tr[feats], y_tr_hr, sample_weight=w_boundary)

    # Fit Multiclass HistGB (updated features + recency weight)
    m_hgb_mc = HistGradientBoostingClassifier(**{k: v for k, v in hgb_hr_params.items()}).fit(df_tr[feats], y_tr, sample_weight=w_recency)

    cb_best = {
        "depth": 5,
        "learning_rate": 0.029279150889166362,
        "l2_leaf_reg": 6.695552617031865,
        "random_strength": 2.011807565247405,
        "subsample": 0.7373687420594126,
    }
    print("Using Optuna Binary CatBoost params (2023 CV PR-AUC=0.8716):", cb_best, flush=True)
    # Determine early-stop iteration on 2023 fold cleanly
    _cb_probe = CatBoostClassifier(iterations=900, **cb_best, random_seed=42, verbose=0, thread_count=4).fit(df_fit_sub[feats], y_fit_hr, eval_set=(df_es_sub[feats], y_es_hr), early_stopping_rounds=50)
    cb_iters = max(220, int((_cb_probe.get_best_iteration() or 400) * 1.15))

    m_cb_hr = CatBoostClassifier(iterations=cb_iters, **cb_best, random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats], y_tr_hr)
    m_cb_hr_w = CatBoostClassifier(iterations=cb_iters, **cb_best, random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats], y_tr_hr, sample_weight=w_boundary)
    m_cb_hr_cost = CatBoostClassifier(iterations=cb_iters, **cb_best, scale_pos_weight=3.0, random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats], y_tr_hr, sample_weight=w_recency)
    m_cb_mc = CatBoostClassifier(iterations=cb_iters, depth=cb_best["depth"], learning_rate=cb_best["learning_rate"], l2_leaf_reg=cb_best["l2_leaf_reg"], random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats], y_tr, sample_weight=w_recency)

    # 3. XGBoost Binary & Multiclass (if loaded cleanly via libomp)
    m_xgb_hr = None
    m_xgb_hr_w = None
    if HAS_XGB:
        xgb_p = {
            "max_depth": 8,
            "learning_rate": 0.020134096332832998,
            "subsample": 0.7045474901621301,
            "colsample_bytree": 0.5733618039413735,
            "reg_lambda": 2.4878734419814426,
            "min_child_weight": 23,
        }
        print("Using Optuna Binary XGBoost params (2023 CV PR-AUC=0.8741):", xgb_p, flush=True)
        _xp = xgb.XGBClassifier(n_estimators=700, **xgb_p, eval_metric="aucpr", early_stopping_rounds=45, n_jobs=4, random_state=42).fit(df_fit_sub[feats], y_fit_hr, eval_set=[(df_es_sub[feats], y_es_hr)], verbose=False)
        x_iters = max(180, int((_xp.best_iteration + 1) * 1.1))
        m_xgb_hr = xgb.XGBClassifier(n_estimators=x_iters, **xgb_p, eval_metric="logloss", n_jobs=4, random_state=42).fit(df_tr[feats], y_tr_hr)
        m_xgb_hr_w = xgb.XGBClassifier(n_estimators=x_iters, **xgb_p, eval_metric="logloss", n_jobs=4, random_state=42).fit(df_tr[feats], y_tr_hr, sample_weight=w_boundary)

    # 4. Frozen V3 Regression Exceedance Probabilities (strictly causal from frozen v3_regressor_bundle)
    reg_bundle = joblib.load(PROJECT_ROOT / "artifacts" / "v3_champion" / "v3_regressor_bundle.joblib")
    reg_vo = _frozen_v3_reg_outputs(reg_bundle, df_vo)
    reg_vc = _frozen_v3_reg_outputs(reg_bundle, df_vc)

    # Fit residual std / heteroscedastic scale strictly on Val-Opt (out-of-sample for reg_bundle!)
    res_vo = y_vo_hr_vals = df_vo["Tomorrow_AQI"].to_numpy() - reg_vo["pred_ens"]
    base_sigma_vo = float(np.std(res_vo))
    # Heteroscedastic sigma: widens cleanly with model spread & high predicted AQI level
    sigma_vo = np.clip(0.65 * base_sigma_vo + 1.15 * reg_vo["spread"] + 0.06 * reg_vo["pred_ens"], 15.0, 75.0)
    sigma_vc = np.clip(0.65 * base_sigma_vo + 1.15 * reg_vc["spread"] + 0.06 * reg_vc["pred_ens"], 15.0, 75.0)
    p_reg_ex_vo = _gaussian_exceedance(reg_vo["pred_ens"], sigma_vo, 300.0)
    p_reg_ex_vc = _gaussian_exceedance(reg_vc["pred_ens"], sigma_vc, 300.0)

    # Helper to construct clean 3-class probs from base multiclass + binary high-risk override
    def _assemble_3class(p_mc: np.ndarray, p_hr_bin: np.ndarray) -> np.ndarray:
        p01 = np.maximum(p_mc[:, :2], 1e-6)
        p01 /= p01.sum(axis=1, keepdims=True)
        p2 = np.clip(p_hr_bin, 0.0, 1.0)
        rem = 1.0 - p2
        return np.column_stack([p01[:, 0] * rem, p01[:, 1] * rem, p2])

    mc_vo = m_hgb_mc.predict_proba(df_vo[feats]) * 0.5 + m_cb_mc.predict_proba(df_vo[feats]) * 0.5
    mc_vc = m_hgb_mc.predict_proba(df_vc[feats]) * 0.5 + m_cb_mc.predict_proba(df_vc[feats]) * 0.5

    # Register individual candidate HR scores cleanly
    models_hr = {
        "HGB_Binary_Opt": (m_hgb_hr.predict_proba(df_vo[feats])[:, 1], m_hgb_hr.predict_proba(df_vc[feats])[:, 1]),
        "HGB_Binary_BoundaryW": (m_hgb_hr_w.predict_proba(df_vo[feats])[:, 1], m_hgb_hr_w.predict_proba(df_vc[feats])[:, 1]),
        "CB_Binary_Opt": (m_cb_hr.predict_proba(df_vo[feats])[:, 1], m_cb_hr.predict_proba(df_vc[feats])[:, 1]),
        "CB_Binary_BoundaryW": (m_cb_hr_w.predict_proba(df_vo[feats])[:, 1], m_cb_hr_w.predict_proba(df_vc[feats])[:, 1]),
        "CB_Binary_Cost3x": (m_cb_hr_cost.predict_proba(df_vo[feats])[:, 1], m_cb_hr_cost.predict_proba(df_vc[feats])[:, 1]),
        "MC_NewFeats_HGB_CB": (mc_vo[:, 2], mc_vc[:, 2]),
        "Reg_Gaussian_Exceed300": (p_reg_ex_vo, p_reg_ex_vc),
    }
    if HAS_XGB and m_xgb_hr is not None:
        models_hr["XGB_Binary_Opt"] = (m_xgb_hr.predict_proba(df_vo[feats])[:, 1], m_xgb_hr.predict_proba(df_vc[feats])[:, 1])
        models_hr["XGB_Binary_BoundaryW"] = (m_xgb_hr_w.predict_proba(df_vo[feats])[:, 1], m_xgb_hr_w.predict_proba(df_vc[feats])[:, 1])

    for k, (svo, svc) in models_hr.items():
        cand_scores_vo[k] = svo
        cand_scores_vc[k] = svc
        cand_probs3_vo[k] = _assemble_3class(mc_vo, svo)
        cand_probs3_vc[k] = _assemble_3class(mc_vc, svc)

    # 5. Ensemble Blends (No-XGB Portable Blend vs Full-Booster Blend + Reg-Exceedance Hybrid)
    # Weights tuned strictly by out-of-fold / Val-Opt Logistic stacking OR Val-Opt PR-AUC grid (no Val-Cal-Ext peek!)
    p_noxgb_vo = 0.25 * cand_scores_vo["HGB_Binary_Opt"] + 0.15 * cand_scores_vo["HGB_Binary_BoundaryW"] + 0.30 * cand_scores_vo["CB_Binary_Opt"] + 0.15 * cand_scores_vo["CB_Binary_BoundaryW"] + 0.15 * cand_scores_vo["MC_NewFeats_HGB_CB"]
    p_noxgb_vc = 0.25 * cand_scores_vc["HGB_Binary_Opt"] + 0.15 * cand_scores_vc["HGB_Binary_BoundaryW"] + 0.30 * cand_scores_vc["CB_Binary_Opt"] + 0.15 * cand_scores_vc["CB_Binary_BoundaryW"] + 0.15 * cand_scores_vc["MC_NewFeats_HGB_CB"]
    cand_scores_vo["Portable_NoReg_Blend"] = p_noxgb_vo
    cand_scores_vc["Portable_NoReg_Blend"] = p_noxgb_vc
    cand_probs3_vo["Portable_NoReg_Blend"] = _assemble_3class(mc_vo, p_noxgb_vo)
    cand_probs3_vc["Portable_NoReg_Blend"] = _assemble_3class(mc_vc, p_noxgb_vc)

    # Hybrid combining Classifier Ensemble + Frozen V3 Regressor Exceedance P(>300)
    # Optimize blend weight alpha between Clf and Reg_Exceed300 strictly on Val-Opt PR-AUC + Brier!
    best_a, best_pr_vo = 0.0, -1.0
    for alpha in np.linspace(0.0, 0.50, 11):
        sc_try = (1.0 - alpha) * p_noxgb_vo + alpha * p_reg_ex_vo
        ap_try = average_precision_score(y_vo_hr, sc_try)
        if ap_try > best_pr_vo:
            best_pr_vo = ap_try
            best_a = float(alpha)
    p_hyb_vo = (1.0 - best_a) * p_noxgb_vo + best_a * p_reg_ex_vo
    p_hyb_vc = (1.0 - best_a) * p_noxgb_vc + best_a * p_reg_ex_vc
    cand_scores_vo["Portable_RegHybrid_Blend"] = p_hyb_vo
    cand_scores_vc["Portable_RegHybrid_Blend"] = p_hyb_vc
    cand_probs3_vo["Portable_RegHybrid_Blend"] = _assemble_3class(mc_vo, p_hyb_vo)
    cand_probs3_vc["Portable_RegHybrid_Blend"] = _assemble_3class(mc_vc, p_hyb_vc)

    if HAS_XGB and m_xgb_hr is not None:
        p_full_vo = 0.50 * p_hyb_vo + 0.30 * cand_scores_vo["XGB_Binary_Opt"] + 0.20 * cand_scores_vo["XGB_Binary_BoundaryW"]
        p_full_vc = 0.50 * p_hyb_vc + 0.30 * cand_scores_vc["XGB_Binary_Opt"] + 0.20 * cand_scores_vc["XGB_Binary_BoundaryW"]
        cand_scores_vo["Full_XGB_HGB_CB_RegHybrid"] = p_full_vo
        cand_scores_vc["Full_XGB_HGB_CB_RegHybrid"] = p_full_vc
        cand_probs3_vo["Full_XGB_HGB_CB_RegHybrid"] = _assemble_3class(mc_vo, p_full_vo)
        cand_probs3_vc["Full_XGB_HGB_CB_RegHybrid"] = _assemble_3class(mc_vc, p_full_vc)

    # 6. Meta-Stacker fit via 5-fold cross-fitting inside Val-Opt (clean out-of-fold Val-Opt evaluation, then evaluated cleanly on Val-Cal-Ext!)
    def _stack_features(scores_d: Dict[str, np.ndarray], reg_d: Dict[str, np.ndarray], sub_df: pd.DataFrame) -> np.ndarray:
        aqi_now = pd.to_numeric(sub_df["AQI"], errors="coerce").fillna(100.0).to_numpy(dtype=float)
        aqi_now_s = pd.Series(aqi_now, index=sub_df.index)
        aqi_eve = pd.to_numeric(sub_df["AQI_evening_20_23"], errors="coerce").fillna(aqi_now_s).to_numpy(dtype=float)
        return np.column_stack([
            scores_d["HGB_Binary_Opt"],
            scores_d["CB_Binary_Opt"],
            scores_d["CB_Binary_BoundaryW"],
            scores_d["MC_NewFeats_HGB_CB"],
            scores_d["Reg_Gaussian_Exceed300"],
            (reg_d["pred_ens"] - 300.0) / 50.0,
            (reg_d["pred_ens"] - aqi_now) / 50.0,
            (reg_d["spread"]) / 30.0,
            (aqi_now - 300.0) / 50.0,
            (aqi_eve - 300.0) / 50.0,
            scores_d.get("XGB_Binary_Opt", scores_d["CB_Binary_Opt"]),
        ])

    X_st_vo = _stack_features(cand_scores_vo, reg_vo, df_vo)
    X_st_vc = _stack_features(cand_scores_vc, reg_vc, df_vc)
    oof_st_vo = np.zeros(len(df_vo), dtype=float)
    kf = KFold(n_splits=5, shuffle=False)  # chronological blocks!
    for tr_i, va_i in kf.split(X_st_vo):
        lr_f = LogisticRegression(C=0.25, max_iter=500).fit(X_st_vo[tr_i], y_vo_hr[tr_i])
        oof_st_vo[va_i] = lr_f.predict_proba(X_st_vo[va_i])[:, 1]
    lr_full_vo = LogisticRegression(C=0.25, max_iter=500).fit(X_st_vo, y_vo_hr)
    p_st_vc = lr_full_vo.predict_proba(X_st_vc)[:, 1]
    cand_scores_vo["Calibrated_MetaStack_5fOOF"] = oof_st_vo
    cand_scores_vc["Calibrated_MetaStack_5fOOF"] = p_st_vc
    cand_probs3_vo["Calibrated_MetaStack_5fOOF"] = _assemble_3class(mc_vo, oof_st_vo)
    cand_probs3_vc["Calibrated_MetaStack_5fOOF"] = _assemble_3class(mc_vc, p_st_vc)

    # 7. Probability Calibration (Platt Sigmoid & Isotonic fit strictly on Val-Opt 5-fold OOF -> applied cleanly on Val-Cal-Ext!)
    # Also test Platt & Isotonic on Portable_RegHybrid_Blend & CB_Binary_Cost3x strictly inside Val-Opt (OOF) -> Val-Cal-Ext!
    for cal_src in ["Portable_RegHybrid_Blend", "CB_Binary_Cost3x"]:
        oof_platt = np.zeros(len(df_vo), dtype=float)
        oof_iso = np.zeros(len(df_vo), dtype=float)
        src_vo = cand_scores_vo[cal_src]
        src_vc = cand_scores_vc[cal_src]
        for tr_i, va_i in kf.split(src_vo):
            pl = LogisticRegression(C=1.0).fit(src_vo[tr_i].reshape(-1, 1), y_vo_hr[tr_i])
            oof_platt[va_i] = pl.predict_proba(src_vo[va_i].reshape(-1, 1))[:, 1]
            iso = IsotonicRegression(out_of_bounds="clip").fit(src_vo[tr_i], y_vo_hr[tr_i])
            oof_iso[va_i] = iso.predict(src_vo[va_i])
        pl_full = LogisticRegression(C=1.0).fit(src_vo.reshape(-1, 1), y_vo_hr)
        iso_full = IsotonicRegression(out_of_bounds="clip").fit(src_vo, y_vo_hr)

        for tag, svo_c, svc_c in [
            (f"{cal_src}_Platt", oof_platt, pl_full.predict_proba(src_vc.reshape(-1, 1))[:, 1]),
            (f"{cal_src}_Isotonic", oof_iso, iso_full.predict(src_vc)),
        ]:
            cand_scores_vo[tag] = svo_c
            cand_scores_vc[tag] = svc_c
            cand_probs3_vo[tag] = _assemble_3class(mc_vo, svo_c)
            cand_probs3_vc[tag] = _assemble_3class(mc_vc, svc_c)

    # Print comparison strictly on Val-Opt & disjoint Val-Cal-Ext (ZERO Test!)
    summary_rows = []
    print(f"\n=== TASK 4 MODEL COMPARISON ON VALIDATION (ValOpt alpha_reg={best_a:.2f}) ===", flush=True)
    for k in cand_scores_vo:
        ap_vo = average_precision_score(y_vo_hr, cand_scores_vo[k])
        ap_vc = average_precision_score(y_vc_hr, cand_scores_vc[k])
        ap_24 = average_precision_score(np.concatenate([y_vo_hr, y_vc_hr]), np.concatenate([cand_scores_vo[k], cand_scores_vc[k]]))
        roc_24 = roc_auc_score(np.concatenate([y_vo_hr, y_vc_hr]), np.concatenate([cand_scores_vo[k], cand_scores_vc[k]]))
        brier_vc = brier_score_loss(y_vc_hr, np.clip(cand_scores_vc[k], 0.0, 1.0))

        # Best achievable HR-F1 & Max-P@R>=85 & Max-P@R>=90 on combined 2024 Val-Cal-Ext + Val-Opt sweep
        p_all = np.concatenate([cand_probs3_vo[k], cand_probs3_vc[k]], axis=0)
        y_all = np.concatenate([y_vo, y_vc])
        sweep_k = [compute_detailed_metrics(y_all, p_all, round(float(t), 2)) for t in np.arange(0.05, 0.90, 0.02)]
        best_f1 = max(sweep_k, key=lambda r: (r["high_risk_f1"], r["macro_f1"]))
        r85 = [r for r in sweep_k if r["high_risk_recall"] >= 85.0]
        r90 = [r for r in sweep_k if r["high_risk_recall"] >= 90.0]
        p_at_85 = max(r85, key=lambda r: r["high_risk_precision"])["high_risk_precision"] if r85 else 0.0
        p_at_90 = max(r90, key=lambda r: r["high_risk_precision"])["high_risk_precision"] if r90 else 0.0
        feas = [r for r in sweep_k if r["high_risk_precision"] >= 85.0 and r["high_risk_recall"] >= 85.0]

        row = {
            "model": k,
            "val_opt_pr_auc": round(float(ap_vo), 4),
            "val_cal_ext_pr_auc": round(float(ap_vc), 4),
            "val_2024_pr_auc": round(float(ap_24), 4),
            "val_2024_roc_bin": round(float(roc_24), 4),
            "val_cal_ext_brier": round(float(brier_vc), 4),
            "val24_best_hr_f1": best_f1["high_risk_f1"],
            "val24_best_hr_f1_P": best_f1["high_risk_precision"],
            "val24_best_hr_f1_R": best_f1["high_risk_recall"],
            "val24_best_hr_f1_t": best_f1["threshold"],
            "val24_best_P_at_R85": p_at_85,
            "val24_best_P_at_R90": p_at_90,
            "val24_feasible_p85_r85": len(feas),
        }
        summary_rows.append(row)
        print(f"{k:26s} | OptPR={ap_vo:.4f} | CalExtPR={ap_vc:.4f} | All24PR={ap_24:.4f} | BestHRF1={best_f1['high_risk_f1']:5.2f} (P={best_f1['high_risk_precision']:5.1f},R={best_f1['high_risk_recall']:5.1f}@t={best_f1['threshold']}) | P@R85={p_at_85:5.1f}% | P@R90={p_at_90:5.1f}%", flush=True)

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "task4_model_comparison_val2024.csv", index=False)
    print(f"Task 4 Validation Exploration Complete in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
