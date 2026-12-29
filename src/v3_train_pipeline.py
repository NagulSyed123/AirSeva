"""
V3 Comprehensive Model Training, Optuna Chronological HPO, Approach Comparison,
Threshold Optimization, Multi-Horizon Forecasting, and Equivalent V1-vs-V2-vs-V3 Benchmark.

Strictly preserves existing V2 production bundles under artifacts/ and writes all challenger
artifacts and comparative evaluation metrics to artifacts/v3_challenger/ first.
Zero test leakage: Test (>= 2025-01-01) is untouched during imputation, Optuna tuning,
ensemble weighting, threshold search, and conformal calibration.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
try:
    import optuna
except ImportError:  # Optional at inference/collector time; only required for HPO training
    optuna = None
import pandas as pd
import shap
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CITY_COORDS  # noqa: E402
from src.preprocessing import compute_cpcb_indian_aqi, map_risk_tier  # noqa: E402
from src.uncertainty import SplitConformalIntervalCalibrator  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

ARTIFACTS_V3_DIR = PROJECT_ROOT / "artifacts" / "v3_challenger"
if optuna is not None:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)

THRESHOLDS = [0.12, 0.15, 0.18, 0.20, 0.25, 0.30, 0.35, 0.40, 0.42, 0.45, 0.50, 0.55, 0.60]

# Strict non-feature columns (identifiers + future ground targets + non-aligned future fields)
NON_FEATURE_PREFIXES = (
    "Tomorrow_",
    "Target_",
    "Delta_AQI_",
)
NON_FEATURE_EXACT = {
    "City",
    "Date",
    "AQI_Bucket",
    "AQI_raw",
    "AQI_capped_flag",
    "Risk_Tier",
    "dominant_pollutant",
    "secondary_pollutant",
}


def select_v3_feature_columns(df: pd.DataFrame) -> List[str]:
    """Select strictly causal (<= day t observations + t+1 issuance-time NWP forecasts) numeric features."""
    cols: List[str] = []
    # Also exclude fc_raw day-t unshifted forecasts except fc_t1_* and fc_h2..h7_* (shifted safely to forecasts!)
    #Wait: unshifted fc_* IS forecast for Day t issued earlier; fine or redundant with ERA5_t, keep only fc_t1_* & ERA5_t & gmet_* & CPCB_t & lags
    for c in df.columns:
        if c in NON_FEATURE_EXACT or c.startswith(NON_FEATURE_PREFIXES):
            continue
        if c.startswith("fc_") and not (c.startswith("fc_t1_") or c.startswith("fc_h")):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_pers: np.ndarray) -> Dict[str, Any]:
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_pred, dtype=float), 0.0, 500.0)
    y_b = np.asarray(y_pers, dtype=float)
    abs_err = np.abs(y_t - y_p)
    rmse = float(root_mean_squared_error(y_t, y_p))
    p_rmse = float(root_mean_squared_error(y_t, y_b))
    skill = float(100.0 * (1.0 - rmse / max(p_rmse, 1e-6)))
    return {
        "mae": round(float(mean_absolute_error(y_t, y_p)), 2),
        "mse": round(float(mean_squared_error(y_t, y_p)), 2),
        "rmse": round(rmse, 2),
        "medae": round(float(np.median(abs_err)), 2),
        "r2": round(float(r2_score(y_t, y_p)), 4),
        "persistence_rmse": round(p_rmse, 2),
        "skill_vs_persistence_pct": round(skill, 2),
        "within_10_aqi_pct": round(float(np.mean(abs_err <= 10.0) * 100.0), 2),
        "within_20_aqi_pct": round(float(np.mean(abs_err <= 20.0) * 100.0), 2),
    }


def apply_risk_threshold(probs: np.ndarray, high_threshold: float = 0.50) -> np.ndarray:
    """Multiclass risk classification with calibrated High-Risk decision threshold."""
    preds = np.argmax(probs, axis=1).copy()
    mask_high = probs[:, 2] >= high_threshold
    preds[mask_high] = 2
    mask_not_high = (~mask_high) & (preds == 2)
    preds[mask_not_high] = np.where(
        probs[mask_not_high, 1] >= probs[mask_not_high, 0], 1, 0
    )
    return preds


def classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray | None,
    preds_override: np.ndarray | None = None,
    high_threshold: float = 0.50,
) -> Dict[str, Any]:
    y_t = np.asarray(y_true, dtype=int)
    y_p = preds_override if preds_override is not None else apply_risk_threshold(probs, high_threshold)
    cm = confusion_matrix(y_t, y_p, labels=[0, 1, 2])
    hr_fnr = float(100.0 * (1.0 - recall_score(y_t == 2, y_p == 2, zero_division=0)))
    tn_hr = int(cm[:2, :2].sum())
    fp_hr = int(cm[:2, 2].sum())
    hr_fpr = float(100.0 * fp_hr / max(1, tn_hr + fp_hr))

    roc_macro = None
    brier = None
    if probs is not None:
        try:
            roc_macro = round(float(roc_auc_score(y_t, probs, multi_class="ovr", average="macro")), 4)
            onehot = np.eye(3)[y_t]
            brier = round(float(np.mean(np.sum((probs - onehot) ** 2, axis=1))), 4)
        except Exception:
            pass

    return {
        "accuracy": round(float(accuracy_score(y_t, y_p) * 100.0), 2),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_t, y_p) * 100.0), 2),
        "macro_f1": round(float(f1_score(y_t, y_p, average="macro", zero_division=0) * 100.0), 2),
        "weighted_f1": round(float(f1_score(y_t, y_p, average="weighted", zero_division=0) * 100.0), 2),
        "macro_precision": round(float(precision_score(y_t, y_p, average="macro", zero_division=0) * 100.0), 2),
        "macro_recall": round(float(recall_score(y_t, y_p, average="macro", zero_division=0) * 100.0), 2),
        "high_risk_precision": round(float(precision_score(y_t == 2, y_p == 2, zero_division=0) * 100.0), 2),
        "high_risk_recall": round(float(recall_score(y_t == 2, y_p == 2, zero_division=0) * 100.0), 2),
        "high_risk_f1": round(float(f1_score(y_t == 2, y_p == 2, zero_division=0) * 100.0), 2),
        "high_risk_fnr": round(hr_fnr, 2),
        "high_risk_fpr": round(hr_fpr, 2),
        "roc_auc_macro_ovr": roc_macro,
        "brier_score": brier,
        "confusion_matrix": cm.tolist(),
    }


def run_v3_training_and_benchmark(n_optuna_trials: int = 18) -> Dict[str, Any]:
    """Execute complete Phase 5-8 V3 training, Optuna HPO, evaluation, and V1-vs-V2-vs-V3 comparison."""
    if optuna is None:
        raise ImportError("optuna is required for run_v3_training_and_benchmark(); install optuna in a training env.")
    t0 = time.time()
    sup_pq = DATA_PROCESSED_DIR / "airseva_v3_supervised.parquet"
    df = pd.read_parquet(sup_pq).sort_values(["Date", "City"]).reset_index(drop=True)

    # Zero-overlap chronological split (Train <= 2023-12-23, Test >= 2025-01-01;
    # 2024 seasonally-balanced into odd months [1..23] Val-Opt vs even months [1..21] Val-Cal
    # with >=7-day embargo between switches so Target_AQI_h7 never crosses partitions).
    df_train = df[df["Date"] <= "2023-12-23"].copy().reset_index(drop=True)
    dt_col = pd.to_datetime(df["Date"])
    in_2024 = dt_col.dt.year == 2024
    is_odd_m = dt_col.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt_col.dt.day <= 23)
    is_even_m = dt_col.dt.month.isin([2, 4, 6, 8, 10, 12]) & (dt_col.dt.day <= 21)
    df_val_opt = df[in_2024 & is_odd_m].copy().reset_index(drop=True)
    df_val_cal = df[in_2024 & is_even_m].copy().reset_index(drop=True)
    df_test = df[df["Date"] >= "2025-01-01"].copy().reset_index(drop=True)

    assert str(df_train["Target_Date_h7"].dropna().max()) < "2024-01-01", "Train h7 leakage!"
    assert str(df_val_cal["Target_Date_h7"].dropna().max()) < "2025-01-01", "Val-Cal h7 leakage!"
    assert not set(zip(df_val_opt["City"], df_val_opt["Date"])).intersection(set(zip(df_val_cal["City"], df_val_cal["Date"])))

    feat_cols = select_v3_feature_columns(df)
    print(f"V3 Dataset Ready: total={len(df):,}, train={len(df_train):,}, val_opt={len(df_val_opt):,}, val_cal={len(df_val_cal):,}, test={len(df_test):,}, features={len(feat_cols)}")

    # Compute training-only medians for imputation-sensitive models (Ridge/RF/GB/LogReg)
    train_medians = df_train[feat_cols].median(numeric_only=True).fillna(0.0)

    X_tr_raw = df_train[feat_cols]
    X_vo_raw = df_val_opt[feat_cols]
    X_vc_raw = df_val_cal[feat_cols]
    X_te_raw = df_test[feat_cols]

    X_tr_imp = X_tr_raw.fillna(train_medians)
    X_vo_imp = X_vo_raw.fillna(train_medians)
    X_vc_imp = X_vc_raw.fillna(train_medians)
    X_te_imp = X_te_raw.fillna(train_medians)

    y_tr_reg = df_train["Tomorrow_AQI"].to_numpy(dtype=float)
    y_vo_reg = df_val_opt["Tomorrow_AQI"].to_numpy(dtype=float)
    y_vc_reg = df_val_cal["Tomorrow_AQI"].to_numpy(dtype=float)
    y_te_reg = df_test["Tomorrow_AQI"].to_numpy(dtype=float)

    y_tr_delta = df_train["Delta_AQI_h1"].to_numpy(dtype=float)
    p_te = df_test["AQI"].to_numpy(dtype=float)
    p_vo = df_val_opt["AQI"].to_numpy(dtype=float)
    p_vc = df_val_cal["AQI"].to_numpy(dtype=float)

    y_tr_cls = df_train["Tomorrow_Risk_Tier"].to_numpy(dtype=int)
    y_vo_cls = df_val_opt["Tomorrow_Risk_Tier"].to_numpy(dtype=int)
    y_vc_cls = df_val_cal["Tomorrow_Risk_Tier"].to_numpy(dtype=int)
    y_te_cls = df_test["Tomorrow_Risk_Tier"].to_numpy(dtype=int)

    # =========================================================================
    # 1. EXPANDING WALK-FORWARD CHRONOLOGICAL CV (strictly inside 2015-2023)
    # =========================================================================
    wf_folds = [
        ("2021 Fold", "2020-12-23", "2021-01-01", "2021-12-23"),
        ("2022 Fold", "2021-12-23", "2022-01-01", "2022-12-23"),
        ("2023 Fold", "2022-12-23", "2023-01-01", "2023-12-23"),
    ]
    wf_records = []
    for fname, tr_end, ev_s, ev_e in wf_folds:
        f_tr = df_train[df_train["Date"] <= tr_end]
        f_ev = df_train[(df_train["Date"] >= ev_s) & (df_train["Date"] <= ev_e)]
        hgb_f = HistGradientBoostingRegressor(max_iter=350, learning_rate=0.05, max_leaf_nodes=63, random_state=42)
        hgb_f.fit(f_tr[feat_cols], f_tr["Tomorrow_AQI"])
        pred_f = np.clip(hgb_f.predict(f_ev[feat_cols]), 0.0, 500.0)
        rm = regression_metrics(f_ev["Tomorrow_AQI"].values, pred_f, f_ev["AQI"].values)
        wf_records.append({"fold": fname, "train_n": int(len(f_tr)), "eval_n": int(len(f_ev)), **rm})
        print(f"  Walk-Forward {fname}: R2={rm['r2']}, RMSE={rm['rmse']}, Skill={rm['skill_vs_persistence_pct']}%")

    # =========================================================================
    # 2. OPTUNA HYPERPARAMETER OPTIMIZATION (on Chronological 2023 CV + Val-Opt 2024)
    # =========================================================================
    print(f"Running Optuna HPO ({n_optuna_trials} trials each) on chronological validation...")
    cv_tr = df_train[df_train["Date"] <= "2022-12-23"]
    cv_ev = df_train[(df_train["Date"] >= "2023-01-01") & (df_train["Date"] <= "2023-12-23")]

    def obj_hgb_reg(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.09, log=True),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 31, 127),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 20, 80),
            "l2_regularization": trial.suggest_float("l2_regularization", 0.1, 10.0, log=True),
            "max_iter": trial.suggest_int("max_iter", 300, 650),
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 20,
            "random_state": 42,
        }
        m = HistGradientBoostingRegressor(**params)
        m.fit(cv_tr[feat_cols], cv_tr["Tomorrow_AQI"])
        p = np.clip(m.predict(cv_ev[feat_cols]), 0.0, 500.0)
        return float(root_mean_squared_error(cv_ev["Tomorrow_AQI"], p))

    st_hgb_reg = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    st_hgb_reg.enqueue_trial({"learning_rate": 0.02635, "max_leaf_nodes": 60, "min_samples_leaf": 52, "l2_regularization": 0.73, "max_iter": 402})
    st_hgb_reg.optimize(obj_hgb_reg, n_trials=n_optuna_trials)
    best_hgb_reg_params = {**st_hgb_reg.best_params, "early_stopping": True, "validation_fraction": 0.1, "n_iter_no_change": 25, "random_state": 42}
    print(f"  Optuna Best HistGBR CV23 RMSE={st_hgb_reg.best_value:.3f}: {st_hgb_reg.best_params}", flush=True)

    def obj_cb_reg(trial: optuna.Trial) -> float:
        params = {
            "iterations": trial.suggest_int("iterations", 500, 1000),
            "depth": trial.suggest_int("depth", 5, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.09, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 12.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "random_seed": 42,
            "verbose": 0,
            "thread_count": 4,
        }
        m = CatBoostRegressor(**params)
        m.fit(cv_tr[feat_cols], cv_tr["Tomorrow_AQI"], eval_set=(cv_ev[feat_cols], cv_ev["Tomorrow_AQI"]), early_stopping_rounds=50)
        p = np.clip(m.predict(cv_ev[feat_cols]), 0.0, 500.0)
        return float(root_mean_squared_error(cv_ev["Tomorrow_AQI"], p))

    st_cb_reg = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    st_cb_reg.enqueue_trial({"iterations": 616, "depth": 8, "learning_rate": 0.0726, "l2_leaf_reg": 1.78, "subsample": 0.7545})
    st_cb_reg.optimize(obj_cb_reg, n_trials=max(5, n_optuna_trials // 2))
    best_cb_reg_params = {**st_cb_reg.best_params, "random_seed": 42, "verbose": 0, "thread_count": 4}
    print(f"  Optuna Best CatBoostR CV23 RMSE={st_cb_reg.best_value:.3f}: {st_cb_reg.best_params}", flush=True)

    # =========================================================================
    # 3. TRAIN CANDIDATE REGRESSION MODELS & APPROACHES A / B / C (on Train 2015-2023)
    # =========================================================================
    print("Training Regression Models (Approach A Direct, Approach B Residual, Ridge/RF/HGB/CB)...", flush=True)
    scaler_r = StandardScaler().fit(X_tr_imp)
    X_tr_sc = np.clip(np.nan_to_num(scaler_r.transform(X_tr_imp), nan=0.0, posinf=10.0, neginf=-10.0), -25.0, 25.0)
    X_vo_sc = np.clip(np.nan_to_num(scaler_r.transform(X_vo_imp), nan=0.0, posinf=10.0, neginf=-10.0), -25.0, 25.0)
    X_te_sc = np.clip(np.nan_to_num(scaler_r.transform(X_te_imp), nan=0.0, posinf=10.0, neginf=-10.0), -25.0, 25.0)
    ridge_reg = Ridge(alpha=50.0).fit(X_tr_sc, y_tr_reg)
    print("  Fitted Ridge.", flush=True)
    rf_reg = RandomForestRegressor(n_estimators=120, max_depth=14, max_features=0.35, min_samples_leaf=10, n_jobs=-1, random_state=42).fit(X_tr_imp, y_tr_reg)
    print("  Fitted RandomForestRegressor.", flush=True)
    hgb_reg = HistGradientBoostingRegressor(**best_hgb_reg_params).fit(X_tr_raw, y_tr_reg)
    cb_reg = CatBoostRegressor(**best_cb_reg_params).fit(X_tr_raw, y_tr_reg, eval_set=(X_vo_raw, y_vo_reg), early_stopping_rounds=60)
    print("  Fitted Optuna HistGBR & CatBoostR.", flush=True)

    # Approach B: Residual Delta AQI (predict Tomorrow_AQI - Today_AQI)
    hgb_delta = HistGradientBoostingRegressor(**best_hgb_reg_params).fit(X_tr_raw, y_tr_delta)
    cb_delta = CatBoostRegressor(**best_cb_reg_params).fit(X_tr_raw, y_tr_delta, eval_set=(X_vo_raw, y_vo_reg - p_vo), early_stopping_rounds=60)
    print("  Fitted Approach B Residual models.", flush=True)

    # Collect Val-Opt & Test predictions cleanly
    reg_preds_vo = {
        "Persistence Baseline": p_vo,
        "Ridge Regression": np.clip(ridge_reg.predict(X_vo_sc), 0, 500),
        "Random Forest Regressor": np.clip(rf_reg.predict(X_vo_imp), 0, 500),
        "Optuna HistGBR (Direct)": np.clip(hgb_reg.predict(X_vo_raw), 0, 500),
        "Optuna CatBoostR (Direct)": np.clip(cb_reg.predict(X_vo_raw), 0, 500),
        "Approach B Residual (HGB+CB)": np.clip(p_vo + 0.5 * hgb_delta.predict(X_vo_raw) + 0.5 * cb_delta.predict(X_vo_raw), 0, 500),
    }
    reg_preds_te = {
        "Persistence Baseline": p_te,
        "Ridge Regression": np.clip(ridge_reg.predict(X_te_sc), 0, 500),
        "Random Forest Regressor": np.clip(rf_reg.predict(X_te_imp), 0, 500),
        "Optuna HistGBR (Direct)": np.clip(hgb_reg.predict(X_te_raw), 0, 500),
        "Optuna CatBoostR (Direct)": np.clip(cb_reg.predict(X_te_raw), 0, 500),
        "Approach B Residual (HGB+CB)": np.clip(p_te + 0.5 * hgb_delta.predict(X_te_raw) + 0.5 * cb_delta.predict(X_te_raw), 0, 500),
    }

    # Approach C: Individual Pollutant-to-NAQI Forecasters (predict Tomorrow PM2.5, PM10, NO2, SO2, CO, O3 -> official CPCB NAQI)
    print("Training Approach C: Pollutant-Specific Forecasters (PM2.5, PM10, NO2, SO2, CO, O3)...")
    poll_models = {}
    poll_eval = []
    pred_poll_vo = {}
    pred_poll_te = {}
    for pname in ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]:
        tcol = f"Tomorrow_{pname}"
        tr_sub = df_train.dropna(subset=[tcol])
        vo_sub = df_val_opt.dropna(subset=[tcol])
        te_sub = df_test.dropna(subset=[tcol])
        mod_p = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=20, l2_regularization=2.0, random_state=42)
        mod_p.fit(tr_sub[feat_cols], tr_sub[tcol])
        p_vo_all = np.clip(mod_p.predict(X_vo_raw), 0.0, 2000.0)
        p_te_all = np.clip(mod_p.predict(X_te_raw), 0.0, 2000.0)
        pred_poll_vo[pname] = p_vo_all
        pred_poll_te[pname] = p_te_all

        p_te_sub = np.clip(mod_p.predict(te_sub[feat_cols]), 0.0, 2000.0)
        y_te_sub = te_sub[tcol].to_numpy(dtype=float)
        pers_sub = te_sub[pname].fillna(tr_sub[pname].median()).to_numpy(dtype=float)
        rmse_m = float(root_mean_squared_error(y_te_sub, p_te_sub))
        rmse_p = float(root_mean_squared_error(y_te_sub, pers_sub))
        poll_models[pname] = mod_p
        poll_eval.append({
            "pollutant": pname,
            "train_samples": int(len(tr_sub)),
            "test_samples": int(len(te_sub)),
            "mae": round(float(mean_absolute_error(y_te_sub, p_te_sub)), 2),
            "rmse": round(rmse_m, 2),
            "persistence_rmse": round(rmse_p, 2),
            "r2": round(float(r2_score(y_te_sub, p_te_sub)), 4),
            "skill_vs_persistence_pct": round(float(100.0 * (1.0 - rmse_m / max(rmse_p, 1e-6))), 2),
        })

    # Reconstruct Approach C AQI & dominant pollutant from predicted pollutants
    def _derive_cpcb_aqi_series(p_dict_arrays: Dict[str, np.ndarray], n_rows: int) -> Tuple[np.ndarray, List[str]]:
        aqis = np.zeros(n_rows, dtype=float)
        doms: List[str] = []
        for i in range(n_rows):
            res = compute_cpcb_indian_aqi({p: float(p_dict_arrays[p][i]) for p in ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]}, enforce_minimum_rule=True)
            aqis[i] = float(res["aqi"]) if res["aqi"] is not None else np.nan
            doms.append(res.get("dominant_pollutant") or "PM2.5")
        return aqis, doms

    ap_c_vo, _ = _derive_cpcb_aqi_series(pred_poll_vo, len(df_val_opt))
    ap_c_te, dom_pred_te = _derive_cpcb_aqi_series(pred_poll_te, len(df_test))
    reg_preds_vo["Approach C Pollutant-to-NAQI"] = np.where(np.isnan(ap_c_vo), p_vo, ap_c_vo)
    reg_preds_te["Approach C Pollutant-to-NAQI"] = np.where(np.isnan(ap_c_te), p_te, ap_c_te)

    # Evaluate Dominant Pollutant Prediction Accuracy (Approach C vs Persistence)
    dom_true_mask = df_test["Tomorrow_dominant_pollutant"].notna().to_numpy()
    dom_true = df_test.loc[dom_true_mask, "Tomorrow_dominant_pollutant"].astype(str).tolist()
    dom_p_eval = [d for d, m in zip(dom_pred_te, dom_true_mask) if m]
    dom_pers = df_test.loc[dom_true_mask, "dominant_pollutant"].astype(str).tolist()
    dom_acc = round(100.0 * sum(a == b for a, b in zip(dom_true, dom_p_eval)) / max(1, len(dom_true)), 2)
    dom_pers_acc = round(100.0 * sum(a == b for a, b in zip(dom_true, dom_pers)) / max(1, len(dom_true)), 2)

    # Weighted & Stacking Ensemble Search STRICTLY ON Val-Opt (2024)
    base_keys = ["Random Forest Regressor", "Optuna HistGBR (Direct)", "Optuna CatBoostR (Direct)", "Approach B Residual (HGB+CB)", "Approach C Pollutant-to-NAQI"]
    VO_mat = np.column_stack([reg_preds_vo[k] for k in base_keys])
    VC_mat = np.column_stack([
        np.clip(rf_reg.predict(X_vc_imp), 0, 500),
        np.clip(hgb_reg.predict(X_vc_raw), 0, 500),
        np.clip(cb_reg.predict(X_vc_raw), 0, 500),
        np.clip(p_vc + 0.5 * hgb_delta.predict(X_vc_raw) + 0.5 * cb_delta.predict(X_vc_raw), 0, 500),
        _derive_cpcb_aqi_series({p: np.clip(poll_models[p].predict(X_vc_raw), 0.0, 2000.0) for p in poll_models}, len(df_val_cal))[0],
    ])
    TE_mat = np.column_stack([reg_preds_te[k] for k in base_keys])

    # Non-negative Ridge Stacking Regressor fitted ONLY on Val-Opt (2024 H1)
    stack_reg_meta = Ridge(alpha=500.0, positive=True).fit(VO_mat, y_vo_reg)
    raw_w = stack_reg_meta.coef_
    norm_w = raw_w / max(raw_w.sum(), 1e-8)
    reg_weights = {k: round(float(w), 4) for k, w in zip(base_keys, norm_w)}
    print("  Val-Opt Normalized Ensemble Weights (Reg):", reg_weights)

    reg_preds_vo["V3 Weighted Ensemble"] = np.clip(VO_mat @ norm_w, 0, 500)
    reg_preds_te["V3 Weighted Ensemble"] = np.clip(TE_mat @ norm_w, 0, 500)
    pred_vc_ens = np.clip(VC_mat @ norm_w, 0, 500)

    reg_preds_vo["V3 Stacking Meta-Regressor"] = np.clip(stack_reg_meta.predict(VO_mat), 0, 500)
    reg_preds_te["V3 Stacking Meta-Regressor"] = np.clip(stack_reg_meta.predict(TE_mat), 0, 500)

    # Pick winning regressor cleanly on Val-Opt RMSE (Zero test peek!)
    val_reg_scores = {k: root_mean_squared_error(y_vo_reg, v) for k, v in reg_preds_vo.items() if k != "Persistence Baseline"}
    winner_reg_name = min(val_reg_scores, key=val_reg_scores.get)
    print(f"  Val-Opt Regression Winner: {winner_reg_name} (Val-Opt RMSE={val_reg_scores[winner_reg_name]:.3f})")

    reg_comparison_table = []
    for k, pred_te_arr in reg_preds_te.items():
        rm = regression_metrics(y_te_reg, pred_te_arr, p_te)
        reg_comparison_table.append({"model": k, **rm, "val_opt_rmse": round(float(root_mean_squared_error(y_vo_reg, reg_preds_vo[k])), 2)})

    # =========================================================================
    # 4. OPTUNA & MULTI-MODEL CLASSIFICATION + ORDINAL STACKING (Val-Opt Tuned)
    # =========================================================================
    print("Training Classification Models & Ordinal Regression-Augmented Stacking...")
    # Optuna quick HPO on HistGradientBoostingClassifier (2023 CV inside Train)
    def obj_hgb_cls(trial: optuna.Trial) -> float:
        m = HistGradientBoostingClassifier(
            learning_rate=trial.suggest_float("learning_rate", 0.025, 0.09, log=True),
            max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 31, 95),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 20, 75),
            l2_regularization=trial.suggest_float("l2_regularization", 0.1, 8.0, log=True),
            max_iter=trial.suggest_int("max_iter", 250, 550),
            early_stopping=True,
            n_iter_no_change=20,
            random_state=42,
        )
        m.fit(cv_tr[feat_cols], cv_tr["Tomorrow_Risk_Tier"].astype(int))
        probs = m.predict_proba(cv_ev[feat_cols])
        return float(f1_score(cv_ev["Tomorrow_Risk_Tier"].astype(int), np.argmax(probs, axis=1), average="macro"))

    st_hgb_cls = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    st_hgb_cls.optimize(obj_hgb_cls, n_trials=max(10, n_optuna_trials // 2))
    best_hgb_cls_params = {**st_hgb_cls.best_params, "early_stopping": True, "n_iter_no_change": 20, "random_state": 42}

    scaler_c = StandardScaler().fit(X_tr_imp)
    X_tr_csc = np.clip(np.nan_to_num(scaler_c.transform(X_tr_imp), nan=0.0, posinf=10.0, neginf=-10.0), -25.0, 25.0)
    X_vo_csc = np.clip(np.nan_to_num(scaler_c.transform(X_vo_imp), nan=0.0, posinf=10.0, neginf=-10.0), -25.0, 25.0)
    X_te_csc = np.clip(np.nan_to_num(scaler_c.transform(X_te_imp), nan=0.0, posinf=10.0, neginf=-10.0), -25.0, 25.0)
    lr_clf = LogisticRegression(max_iter=400, C=0.5).fit(X_tr_csc, y_tr_cls)
    rf_clf = RandomForestClassifier(n_estimators=120, max_depth=14, max_features=0.35, min_samples_leaf=8, n_jobs=-1, random_state=42).fit(X_tr_imp, y_tr_cls)
    hgb_clf = HistGradientBoostingClassifier(**best_hgb_cls_params).fit(X_tr_raw, y_tr_cls)
    cb_clf = CatBoostClassifier(
        iterations=900, depth=6, learning_rate=0.05, l2_leaf_reg=5.0, random_seed=42, verbose=0, thread_count=4
    ).fit(X_tr_raw, y_tr_cls, eval_set=(X_vo_raw, y_vo_cls), early_stopping_rounds=50)

    # Ordinal binary decomposition classifiers (P(AQI > 100) and P(AQI > 300)) for sharp tier probabilities
    y_tr_gt100 = (y_tr_reg > 100.0).astype(int)
    y_tr_gt300 = (y_tr_reg > 300.0).astype(int)
    ord_gt100 = HistGradientBoostingClassifier(**best_hgb_cls_params).fit(X_tr_raw, y_tr_gt100)
    ord_gt300 = HistGradientBoostingClassifier(**best_hgb_cls_params).fit(X_tr_raw, y_tr_gt300)

    # Collect probabilities on Val-Opt & Test
    probs_vo = {
        "Logistic Regression": lr_clf.predict_proba(X_vo_csc),
        "Random Forest Classifier": rf_clf.predict_proba(X_vo_imp),
        "Optuna HistGB Classifier": hgb_clf.predict_proba(X_vo_raw),
        "CatBoost Classifier": cb_clf.predict_proba(X_vo_raw),
    }
    probs_te = {
        "Logistic Regression": lr_clf.predict_proba(X_te_csc),
        "Random Forest Classifier": rf_clf.predict_proba(X_te_imp),
        "Optuna HistGB Classifier": hgb_clf.predict_proba(X_te_raw),
        "CatBoost Classifier": cb_clf.predict_proba(X_te_raw),
    }

    # Build Ordinal-Probability Matrix P(<=100), P(101..300), P(>300) cleanly
    def _ordinal_probs(X_in: pd.DataFrame) -> np.ndarray:
        p100 = ord_gt100.predict_proba(X_in)[:, 1]
        p300 = np.minimum(p100, ord_gt300.predict_proba(X_in)[:, 1])
        p0 = np.clip(1.0 - p100, 0.0, 1.0)
        p2 = np.clip(p300, 0.0, 1.0)
        p1 = np.clip(p100 - p2, 0.0, 1.0)
        s = np.maximum(p0 + p1 + p2, 1e-8)
        return np.column_stack([p0 / s, p1 / s, p2 / s])

    probs_vo["Ordinal Binary Decomposition"] = _ordinal_probs(X_vo_raw)
    probs_te["Ordinal Binary Decomposition"] = _ordinal_probs(X_te_raw)

    # Find optimal classification ensemble weights strictly on Val-Opt (grid over RF, HGB, CB, Ordinal)
    best_w_cls = None
    best_val_loss = 1e9
    for w_h in [0.2, 0.3, 0.4, 0.5]:
        for w_c in [0.2, 0.3, 0.4, 0.5]:
            for w_o in [0.1, 0.2, 0.3]:
                w_r = round(1.0 - (w_h + w_c + w_o), 2)
                if w_r < 0:
                    continue
                blend = w_r * probs_vo["Random Forest Classifier"] + w_h * probs_vo["Optuna HistGB Classifier"] + w_c * probs_vo["CatBoost Classifier"] + w_o * probs_vo["Ordinal Binary Decomposition"]
                onehot_v = np.eye(3)[y_vo_cls]
                brier_v = float(np.mean(np.sum((blend - onehot_v) ** 2, axis=1)))
                if brier_v < best_val_loss:
                    best_val_loss = brier_v
                    best_w_cls = {"rf": w_r, "hgb": w_h, "catboost": w_c, "ordinal": w_o}

    def _blend_cls_probs(p_dict: Dict[str, np.ndarray]) -> np.ndarray:
        return (
            best_w_cls["rf"] * p_dict["Random Forest Classifier"]
            + best_w_cls["hgb"] * p_dict["Optuna HistGB Classifier"]
            + best_w_cls["catboost"] * p_dict["CatBoost Classifier"]
            + best_w_cls["ordinal"] * p_dict["Ordinal Binary Decomposition"]
        )

    probs_vo["V3 Weighted Ensemble"] = _blend_cls_probs(probs_vo)
    probs_te["V3 Weighted Ensemble"] = _blend_cls_probs(probs_te)

    # Stacking Meta-Classifier combining base class probs + Val predicted AQI features (fit strictly on Val-Opt)
    def _build_stack_X(p_dict: Dict[str, np.ndarray], pred_reg: np.ndarray, aqi_today: np.ndarray) -> np.ndarray:
        return np.column_stack([
            p_dict["Random Forest Classifier"],
            p_dict["Optuna HistGB Classifier"],
            p_dict["CatBoost Classifier"],
            p_dict["Ordinal Binary Decomposition"],
            pred_reg / 500.0,
            (pred_reg - 100.0) / 100.0,
            (pred_reg - 300.0) / 100.0,
            (pred_reg - aqi_today) / 100.0,
        ])

    X_st_vo = _build_stack_X(probs_vo, reg_preds_vo[winner_reg_name], p_vo)
    X_st_te = _build_stack_X(probs_te, reg_preds_te[winner_reg_name], p_te)
    stack_clf_meta = LogisticRegression(max_iter=500, C=0.5).fit(X_st_vo, y_vo_cls)
    probs_te["V3 Regression-Stacking Classifier"] = stack_clf_meta.predict_proba(X_st_te)
    probs_vo["V3 Regression-Stacking Classifier"] = stack_clf_meta.predict_proba(X_st_vo)

    # Select threshold cleanly on Val-Opt across candidate grid (0.20..0.60)
    # Note: evaluate threshold sweep using Weighted Ensemble (cleanly avoids Val-Opt self-fit bias of stacking)
    sweep_rows = []
    for t in THRESHOLDS:
        m_t = classification_metrics(y_vo_cls, probs_vo["V3 Weighted Ensemble"], high_threshold=t)
        sweep_rows.append({"threshold": t, **{k: v for k, v in m_t.items() if k != "confusion_matrix"}})
    df_sweep = pd.DataFrame(sweep_rows)
    # General mode: maximize (accuracy + macro_f1) / 2 constrained cleanly to t >= 0.35
    df_gen = df_sweep[df_sweep["threshold"] >= 0.35]
    df_gen = df_gen.assign(gen_score=0.5 * df_gen["accuracy"] + 0.5 * df_gen["macro_f1"])
    t_gen = float(df_gen.sort_values("gen_score", ascending=False).iloc[0]["threshold"])
    # Sensitive mode: prioritize High-Risk Recall >= 95% (keep precision >= 40% where achievable)
    cand_sen = df_sweep[(df_sweep["high_risk_recall"] >= 90.0) & (df_sweep["high_risk_precision"] >= 40.0)]
    if cand_sen.empty:
        cand_sen = df_sweep
    cand_95 = cand_sen[cand_sen["high_risk_recall"] >= 95.0]
    if not cand_95.empty:
        t_sen = float(cand_95.sort_values(["macro_f1", "high_risk_precision"], ascending=False).iloc[0]["threshold"])
    else:
        t_sen = float(cand_sen.sort_values(["high_risk_recall", "macro_f1"], ascending=False).iloc[0]["threshold"])

    print(f"  Val-Opt Selected Thresholds -> General t={t_gen}, Sensitive t={t_sen}")

    cls_comparison_table = []
    # Persistence classification baseline
    pers_cls_te = np.array([map_risk_tier(v) for v in p_te], dtype=int)
    cls_comparison_table.append({"model": "Persistence Baseline", **{k: v for k, v in classification_metrics(y_te_cls, None, preds_override=pers_cls_te).items() if k != "confusion_matrix"}})
    for k, p_mat in probs_te.items():
        if k == "V3 Weighted Ensemble":
            m_g = classification_metrics(y_te_cls, p_mat, high_threshold=t_gen)
            m_s = classification_metrics(y_te_cls, p_mat, high_threshold=t_sen)
            cls_comparison_table.append({"model": f"{k} — General (t={t_gen})", **{kk: vv for kk, vv in m_g.items() if kk != "confusion_matrix"}})
            cls_comparison_table.append({"model": f"{k} — Sensitive (t={t_sen})", **{kk: vv for kk, vv in m_s.items() if kk != "confusion_matrix"}})
        else:
            m_d = classification_metrics(y_te_cls, p_mat, high_threshold=0.50)
            cls_comparison_table.append({"model": f"{k} (t=0.50)", **{kk: vv for kk, vv in m_d.items() if kk != "confusion_matrix"}})

    # =========================================================================
    # 5. MULTI-HORIZON DIRECT FORECASTERS (Day +1 .. Day +7) + SPLIT-CONFORMAL
    # =========================================================================
    print("Training Independent Direct Multi-Horizon Models (Day +1 .. Day +7) & Split-Conformal Intervals...")
    horizon_models = {}
    horizon_calibrators = {}
    horizon_eval = []
    for h in range(1, 8):
        tcol_h = f"Target_AQI_h{h}"
        tr_h = df_train.dropna(subset=[tcol_h])
        vc_h = df_val_cal.dropna(subset=[tcol_h])
        te_h = df_test.dropna(subset=[tcol_h])

        if h == 1:
            pred_vc_h = pred_vc_ens
            pred_te_h = reg_preds_te[winner_reg_name]
            mod_h = {"hgb": hgb_reg, "cb": cb_reg, "weights": reg_weights}
        else:
            mh = HistGradientBoostingRegressor(max_iter=420, learning_rate=0.045, max_leaf_nodes=63, min_samples_leaf=25, l2_regularization=2.0, random_state=42 + h)
            mh.fit(tr_h[feat_cols], tr_h[tcol_h])
            pred_vc_h = np.clip(mh.predict(vc_h[feat_cols]), 0.0, 500.0)
            pred_te_h = np.clip(mh.predict(te_h[feat_cols]), 0.0, 500.0)
            mod_h = mh

        cal_h = SplitConformalIntervalCalibrator(alpha_80=0.20, alpha_90=0.10)
        cal_h.fit(vc_h[tcol_h].to_numpy(dtype=float), pred_vc_h)
        conformal_eval_h = cal_h.evaluate(
            te_h[tcol_h].to_numpy(dtype=float),
            pred_te_h,
            cities=te_h["City"].reset_index(drop=True),
            dates=te_h["Date"].reset_index(drop=True),
        )

        rm_h = regression_metrics(te_h[tcol_h].to_numpy(dtype=float), pred_te_h, te_h["AQI"].to_numpy(dtype=float))
        horizon_models[h] = mod_h
        horizon_calibrators[h] = cal_h
        horizon_eval.append({
            "horizon_days": h,
            "horizon": f"Day +{h}",
            "test_samples": int(len(te_h)),
            "val_cal_samples": int(len(vc_h)),
            **rm_h,
            "conformal_80_coverage_pct": conformal_eval_h["nominal_80"]["empirical_test_coverage_pct"],
            "conformal_80_width_aqi": conformal_eval_h["nominal_80"]["average_width_aqi"],
            "conformal_90_coverage_pct": conformal_eval_h["nominal_90"]["empirical_test_coverage_pct"],
            "conformal_90_width_aqi": conformal_eval_h["nominal_90"]["average_width_aqi"],
            "validated_enabled": bool(rm_h["skill_vs_persistence_pct"] > 0.0),
        })
        print(f"  Day +{h}: R2={rm_h['r2']}, RMSE={rm_h['rmse']} (Pers={rm_h['persistence_rmse']}), Skill=+{rm_h['skill_vs_persistence_pct']}%, Cov80={horizon_eval[-1]['conformal_80_coverage_pct']}%")

    # =========================================================================
    # 6. APPLES-TO-APPLES BENCHMARK: V1 vs V2 CHAMPION vs V3 CHALLENGER ON EXACT SAME UNSEEN TEST
    # =========================================================================
    print("Running Equivalent V1 vs V2 Champion vs V3 Challenger Benchmark on Identical 2025-2026 Ground CPCB Test...")
    v2_reg_bundle = joblib.load(PROJECT_ROOT / "artifacts" / "regression" / "airseva_regressor_bundle.joblib")
    v2_clf_bundle = joblib.load(PROJECT_ROOT / "artifacts" / "classification" / "airseva_classifier_bundle.joblib")

    # Map V3 df_test columns onto exact V2 schema (missing NOx/Benzene/Toluene/NH3 filled with V2 train_medians cleanly)
    def _build_v2_matrix(df_src: pd.DataFrame, bundle: Dict[str, Any]) -> pd.DataFrame:
        cols_req = bundle["all_columns"]
        base_cols = bundle["both_cols"]
        meds = bundle["train_medians"]
        X_tmp = pd.DataFrame(index=df_src.index)
        for col in base_cols:
            if col in df_src.columns:
                X_tmp[col] = pd.to_numeric(df_src[col], errors="coerce")
            elif col == "wind_speed_mean" and "wind_speed_10m_mean" in df_src.columns:
                X_tmp[col] = pd.to_numeric(df_src["wind_speed_10m_mean"], errors="coerce")
            else:
                X_tmp[col] = np.nan
        X_tmp = X_tmp.fillna(meds)
        for city_col in [c for c in cols_req if c.startswith("city_")]:
            cname = city_col[len("city_"):]
            X_tmp[city_col] = (df_src["City"] == cname).astype(float)
        for col in cols_req:
            if col not in X_tmp.columns:
                X_tmp[col] = 0.0
        return X_tmp[cols_req].fillna(0.0)

    X_v2_reg_te = _build_v2_matrix(df_test, v2_reg_bundle)
    v2_reg_pred_te = np.clip(
        sum(wt * v2_reg_bundle["models"][k].predict(X_v2_reg_te) for k, wt in v2_reg_bundle["weights"].items() if wt > 0),
        0.0,
        500.0,
    )
    X_v2_clf_te = _build_v2_matrix(df_test, v2_clf_bundle)
    v2_clf_probs_te = sum(wt * v2_clf_bundle["models"][k].predict_proba(X_v2_clf_te) for k, wt in v2_clf_bundle["weights"].items() if wt > 0)

    # Also train a faithful V1 Baseline (Pollutants-only GB, no meteorology/BLH) on 2015-2023 -> 2025-2026 Test
    v1_poll_feats = [c for c in feat_cols if any(c.startswith(p) for p in ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "AQI"]) and "evening" not in c and "afternoon" not in c and "morning" not in c and "stagnation" not in c]
    v1_gb_reg = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, max_leaf_nodes=31, random_state=42).fit(df_train[v1_poll_feats], y_tr_reg)
    v1_gb_cls = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=31, random_state=42).fit(df_train[v1_poll_feats], y_tr_cls)
    v1_reg_pred_te = np.clip(v1_gb_reg.predict(df_test[v1_poll_feats]), 0.0, 500.0)
    v1_clf_probs_te = v1_gb_cls.predict_proba(df_test[v1_poll_feats])

    equivalent_v1_v2_v3 = {
        "identical_test_dataset": "Untouched XKDR CPCB Ground Test (2025-01-01 .. 2026-11-07)",
        "test_samples": int(len(df_test)),
        "cities": int(df_test["City"].nunique()),
        "regression": [
            {"version": "Persistence Baseline", **regression_metrics(y_te_reg, p_te, p_te)},
            {"version": "V1 Baseline (Pollutants-Only)", **regression_metrics(y_te_reg, v1_reg_pred_te, p_te)},
            {"version": "V2 Production Champion (Evaluated on 2025-2026 XKDR)", **regression_metrics(y_te_reg, v2_reg_pred_te, p_te)},
            {"version": f"V3 Challenger ({winner_reg_name})", **regression_metrics(y_te_reg, reg_preds_te[winner_reg_name], p_te)},
        ],
        "classification": [
            {"version": "Persistence Baseline", **{k: v for k, v in classification_metrics(y_te_cls, None, preds_override=pers_cls_te).items() if k != "confusion_matrix"}},
            {"version": "V1 Baseline (t=0.50)", **{k: v for k, v in classification_metrics(y_te_cls, v1_clf_probs_te, high_threshold=0.50).items() if k != "confusion_matrix"}},
            {"version": "V2 Champion — General (t=0.45)", **{k: v for k, v in classification_metrics(y_te_cls, v2_clf_probs_te, high_threshold=0.45).items() if k != "confusion_matrix"}},
            {"version": "V2 Champion — Sensitive (t=0.30)", **{k: v for k, v in classification_metrics(y_te_cls, v2_clf_probs_te, high_threshold=0.30).items() if k != "confusion_matrix"}},
            {"version": f"V3 Challenger — General (t={t_gen})", **{k: v for k, v in classification_metrics(y_te_cls, probs_te["V3 Weighted Ensemble"], high_threshold=t_gen).items() if k != "confusion_matrix"}},
            {"version": f"V3 Challenger — Sensitive (t={t_sen})", **{k: v for k, v in classification_metrics(y_te_cls, probs_te["V3 Weighted Ensemble"], high_threshold=t_sen).items() if k != "confusion_matrix"}},
        ],
    }

    # =========================================================================
    # 7. SUBGROUP AUDITS (City, State, Season, Category, Missing Inputs, SHAP)
    # =========================================================================
    print("Computing City, State, Season, Category, Missing-Input Robustness & Deployed-Ensemble SHAP...")
    pred_winner_te = reg_preds_te[winner_reg_name]
    probs_ens_te = probs_te["V3 Weighted Ensemble"]
    pred_gen_te = apply_risk_threshold(probs_ens_te, t_gen)
    pred_sen_te = apply_risk_threshold(probs_ens_te, t_sen)

    df_eval = df_test[["City", "Date"]].copy()
    df_eval["State"] = df_eval["City"].map(lambda c: CITY_COORDS.get(c, {}).get("state", "Unknown"))
    df_eval["y_reg"] = y_te_reg
    df_eval["p_reg"] = pred_winner_te
    df_eval["pers"] = p_te
    df_eval["y_cls"] = y_te_cls
    df_eval["p_gen"] = pred_gen_te
    df_eval["p_sen"] = pred_sen_te
    dt_te = pd.to_datetime(df_eval["Date"])
    m_num = dt_te.dt.month
    df_eval["Season"] = np.where(m_num.isin([12, 1, 2]), "Winter", np.where(m_num.isin([3, 4, 5]), "Summer", np.where(m_num.isin([6, 7, 8, 9]), "Monsoon", "Post-Monsoon")))

    city_audit = []
    for city, g in df_eval.groupby("City"):
        rm = regression_metrics(g["y_reg"].values, g["p_reg"].values, g["pers"].values)
        mg = classification_metrics(g["y_cls"].values, None, preds_override=g["p_gen"].values)
        ms = classification_metrics(g["y_cls"].values, None, preds_override=g["p_sen"].values)
        city_audit.append({
            "city": city,
            "state": str(g["State"].iloc[0]),
            "test_samples": int(len(g)),
            "high_risk_support": int((g["y_cls"] == 2).sum()),
            **rm,
            "acc_general": mg["accuracy"],
            "macro_f1_general": mg["macro_f1"],
            "high_risk_recall_sensitive": ms["high_risk_recall"],
            "high_risk_precision_sensitive": ms["high_risk_precision"],
        })

    season_audit = []
    for seas, g in df_eval.groupby("Season"):
        rm = regression_metrics(g["y_reg"].values, g["p_reg"].values, g["pers"].values)
        mg = classification_metrics(g["y_cls"].values, None, preds_override=g["p_gen"].values)
        season_audit.append({"season": seas, "samples": int(len(g)), "high_risk_support": int((g["y_cls"] == 2).sum()), **rm, "acc_general": mg["accuracy"]})

    # Missing-Input Robustness Simulation (e.g., if evening hourly / BLH / PM10 are unavailable on test day)
    missing_scenarios = {}
    for sname, drop_pats in [
        ("Missing PM10 & sub_idx_PM10", [c for c in feat_cols if c.startswith("PM10") or c == "sub_idx_PM10"]),
        ("Missing Boundary Layer Height (BLH)", [c for c in feat_cols if "blh" in c or "ventilation" in c]),
        ("Missing Diurnal Evening Features", [c for c in feat_cols if "evening" in c or "afternoon" in c or "morning" in c or "last2h" in c]),
    ]:
        X_m = X_te_raw.copy()
        for col in drop_pats:
            if col in X_m.columns:
                X_m[col] = np.nan
        X_m_imp = X_m.fillna(train_medians)
        pm_te = np.clip(
            sum(
                wt * (
                    rf_reg.predict(X_m_imp) if k == "Random Forest Regressor"
                    else hgb_reg.predict(X_m) if k == "Optuna HistGBR (Direct)"
                    else cb_reg.predict(X_m) if k == "Optuna CatBoostR (Direct)"
                    else p_te + 0.5 * hgb_delta.predict(X_m) + 0.5 * cb_delta.predict(X_m) if "Residual" in k
                    else reg_preds_te[k]
                )
                for k, wt in reg_weights.items() if wt > 0
            ),
            0.0,
            500.0,
        )
        missing_scenarios[sname] = regression_metrics(y_te_reg, pm_te, p_te)

    # Deployed-Ensemble SHAP (weighted HistGBR + CatBoost TreeExplainers matching active ensemble weights)
    rng = np.random.default_rng(42)
    shap_idx = rng.choice(len(X_te_raw), size=min(800, len(X_te_raw)), replace=False)
    X_shap = X_te_raw.iloc[shap_idx]
    shap_cb = np.abs(shap.TreeExplainer(cb_reg).shap_values(X_shap))
    try:
        shap_hgb = np.abs(shap.TreeExplainer(hgb_reg).shap_values(X_shap))
    except Exception:
        shap_hgb = shap_cb
    w_h_s = max(float(reg_weights.get("Optuna HistGBR (Direct)", 0.5)), 0.0)
    w_c_s = max(float(reg_weights.get("Optuna CatBoostR (Direct)", 0.4)), 0.0)
    w_tot = max(w_h_s + w_c_s, 1e-6)
    shap_comb = (w_h_s * np.mean(shap_hgb, axis=0) + w_c_s * np.mean(shap_cb, axis=0)) / w_tot
    shap_importance = sorted(
        [{"feature": col, "mean_abs_shap": round(float(val), 4)} for col, val in zip(feat_cols, shap_comb)],
        key=lambda d: d["mean_abs_shap"],
        reverse=True,
    )

    # Save challenger bundles safely under artifacts/v3_challenger/ (WITHOUT overwriting V2!)
    ARTIFACTS_V3_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "models": {"rf": rf_reg, "hgb": hgb_reg, "catboost": cb_reg, "hgb_delta": hgb_delta, "cb_delta": cb_delta, "pollutants": poll_models, "stack_meta": stack_reg_meta},
            "weights": reg_weights,
            "winner_name": winner_reg_name,
            "features": feat_cols,
            "train_medians": train_medians,
            "horizon_models": horizon_models,
            "horizon_calibrators": horizon_calibrators,
        },
        ARTIFACTS_V3_DIR / "v3_regressor_bundle.joblib",
    )
    joblib.dump(
        {
            "models": {"rf": rf_clf, "hgb": hgb_clf, "catboost": cb_clf, "ord_gt100": ord_gt100, "ord_gt300": ord_gt300, "stack_meta": stack_clf_meta},
            "weights": best_w_cls,
            "t_general": t_gen,
            "t_sensitive": t_sen,
            "features": feat_cols,
            "train_medians": train_medians,
        },
        ARTIFACTS_V3_DIR / "v3_classifier_bundle.joblib",
    )

    report = {
        "version": "AirSeva V3.0 Challenger",
        "elapsed_sec": round(time.time() - t0, 2),
        "dataset": {
            "total_rows": int(len(df)),
            "features_count": len(feat_cols),
            "train_samples": int(len(df_train)),
            "val_opt_samples": int(len(df_val_opt)),
            "val_cal_samples": int(len(df_val_cal)),
            "test_samples": int(len(df_test)),
            "split_dates": {
                "train_end": "2023-12-23",
                "val_opt": "2024 odd months (Jan/Mar/May/Jul/Sep/Nov days 1-23)",
                "val_cal": "2024 even months (Feb/Apr/Jun/Aug/Oct/Dec days 1-21)",
                "test": ["2025-01-01", str(df_test["Date"].max())],
            },
        },
        "optuna_best_params": {"hgb_reg": st_hgb_reg.best_params, "catboost_reg": st_cb_reg.best_params, "hgb_cls": st_hgb_cls.best_params},
        "walk_forward_cv": wf_records,
        "regression_weights": reg_weights,
        "winner_reg_name": winner_reg_name,
        "regression_comparison": reg_comparison_table,
        "classification_weights": best_w_cls,
        "thresholds": {"general": t_gen, "sensitive": t_sen},
        "threshold_sweep_val_opt": df_sweep.to_dict(orient="records"),
        "classification_comparison": cls_comparison_table,
        "dominant_pollutant_eval": {"test_top1_accuracy_pct": dom_acc, "persistence_top1_accuracy_pct": dom_pers_acc},
        "pollutant_forecasters": poll_eval,
        "multi_horizon_evaluation": horizon_eval,
        "equivalent_v1_v2_v3_comparison": equivalent_v1_v2_v3,
        "city_wise_test": city_audit,
        "season_wise_test": season_audit,
        "missing_input_robustness": missing_scenarios,
        "shap_top25": shap_importance[:25],
    }
    (ARTIFACTS_V3_DIR / "v3_evaluation_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
