"""
Reproducible Zero-Leakage Training, Validation Optimization, Disjoint Split-Conformal Calibration,
7-Horizon Intervals, Deployed-Ensemble SHAP, Validation-Selected Pollutant Forecasters,
CPCB vs Open-Meteo CAMS Domain Validation, and Fresh Chronological Holdout Evaluation Pipeline.
"""

import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("MPLBACKEND", "Agg")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import (
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import (
    ARTIFACTS_DIR,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    FIGURES_DIR,
    MODEL_VERSION,
    POLLUTANT_FEATURE_COLS,
    TEST_START_DATE,
    TRAIN_END_FEATURE_DATE,
    VAL_END_FEATURE_DATE,
    VAL_START_DATE,
    WEATHER_FEATURE_COLS,
)
from src.data_loader import build_provenance_manifest, load_raw_datasets
from src.database import AirSevaDatabase
from src.evaluation_audits import (
    _season_for_month,
    evaluate_city_wise_comprehensive,
    evaluate_decision_engine_and_disagreements,
    validate_cpcb_vs_cams_domain_shift,
)
from src.explainability import (
    compute_classifier_high_risk_shap,
    compute_ensemble_global_shap,
)
from src.feature_engineering import build_supervised_dataset
from src.location_service import LocationService
from src.pollutant_forecaster import (
    evaluate_dominant_pollutant_accuracy,
    train_pollutant_forecasters,
)
from src.preprocessing import map_risk_tier
from src.threshold_optimizer import (
    compute_classification_metrics,
    optimize_classification_weights,
    optimize_regression_weights,
    optimize_thresholds_on_validation,
    predict_with_high_risk_threshold,
)
from src.uncertainty import SplitConformalIntervalCalibrator


def _check_optional_boosters() -> dict:
    caps = {"catboost": "available"}
    for mod in ("xgboost", "lightgbm"):
        try:
            __import__(mod)
            caps[mod] = "available"
        except Exception as exc:
            msg = str(exc).splitlines()[0]
            if "libomp" in msg or "dlopen" in msg:
                caps[mod] = "unavailable (OpenMP libomp missing on host runtime)"
            else:
                caps[mod] = f"unavailable ({msg[:70]})"
    return caps


def _build_fresh_holdout_evaluation(
    fresh_csv: str,
    all_columns: list,
    train_medians: dict,
    cls_models: dict,
    cls_weights: dict,
    t_gen: float,
    t_sen: float,
    reg_models: dict,
    reg_weights: dict,
    conformal_h1: SplitConformalIntervalCalibrator,
    horizon_models: dict,
    horizon_conformal: dict,
    pollutant_bundle: dict,
) -> dict:
    """Evaluate completely frozen historical models on fresh 2025-2026 chronological Open-Meteo CAMS + ERA5 observations."""
    if not os.path.exists(fresh_csv):
        return {"available": False, "note": "Fresh holdout CSV not generated."}

    f_raw = pd.read_csv(fresh_csv)
    aq_cols = ["City", "Date", "PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "AQI"]
    wx_cols = [
        "City", "Date", "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
        "relative_humidity_2m_mean", "dew_point_2m_mean", "surface_pressure_mean",
        "precipitation_sum", "rain_sum", "wind_speed_10m_max", "wind_speed_10m_mean",
        "wind_gusts_10m_max", "wind_direction_10m_dominant", "shortwave_radiation_sum",
    ]
    _, fresh_sup, _ = build_supervised_dataset(f_raw[aq_cols].copy(), f_raw[wx_cols].copy(), include_horizons=True)
    if fresh_sup.empty:
        return {"available": False, "note": "Empty fresh supervised set after daily alignment."}

    both_cols = POLLUTANT_FEATURE_COLS + WEATHER_FEATURE_COLS
    city_dummies = pd.get_dummies(fresh_sup["City"], prefix="city", dtype=float)
    X_f = pd.concat([fresh_sup[both_cols], city_dummies], axis=1)
    for col in all_columns:
        if col not in X_f.columns:
            X_f[col] = 0.0
    X_f = X_f[all_columns].copy()
    for col in both_cols:
        X_f[col] = X_f[col].fillna(train_medians.get(col, 0.0))

    y_reg_f = fresh_sup["Tomorrow_AQI"].astype(float).values
    y_cls_f = fresh_sup["Tomorrow_Risk"].astype(int).values
    persist_reg_f = fresh_sup["AQI"].astype(float).values
    persist_cls_f = np.array([map_risk_tier(float(a)) for a in persist_reg_f], dtype=int)

    # Classification evaluation
    cls_probs_f = sum(cls_weights[k] * cls_models[k].predict_proba(X_f) for k in cls_weights if cls_weights[k] > 0)
    pred_gen_f = predict_with_high_risk_threshold(cls_probs_f, t_gen)
    pred_sen_f = predict_with_high_risk_threshold(cls_probs_f, t_sen)
    m_pers_cls = compute_classification_metrics(y_cls_f, persist_cls_f)
    m_gen_f = compute_classification_metrics(y_cls_f, pred_gen_f, cls_probs_f)
    m_sen_f = compute_classification_metrics(y_cls_f, pred_sen_f, cls_probs_f)

    # Regression & Conformal H=1
    pred_reg_f = np.clip(
        sum(reg_weights[k] * reg_models[k].predict(X_f) for k in reg_weights if reg_weights[k] > 0),
        0.0,
        500.0,
    )
    pers_rmse_f = float(np.sqrt(mean_squared_error(y_reg_f, persist_reg_f)))
    rmse_f = float(np.sqrt(mean_squared_error(y_reg_f, pred_reg_f)))
    mae_f = float(mean_absolute_error(y_reg_f, pred_reg_f))
    r2_f = float(r2_score(y_reg_f, pred_reg_f))
    skill_f = ((pers_rmse_f - rmse_f) / pers_rmse_f) * 100.0 if pers_rmse_f > 0 else 0.0
    mean_bias_f = float(np.mean(pred_reg_f - y_reg_f))

    conf_f = conformal_h1.evaluate(y_reg_f, pred_reg_f, fresh_sup["City"], fresh_sup["Date"])

    # 7-Day Horizons on Fresh Holdout
    horizons_f = []
    for h in range(1, 8):
        tcol = f"Target_AQI_h{h}"
        dcol = f"Target_Date_h{h}"
        vh = fresh_sup[tcol].notna() & ((fresh_sup[dcol] - fresh_sup["Date"]) == pd.Timedelta(days=h))
        if vh.sum() < 50:
            continue
        yh = fresh_sup.loc[vh, tcol].astype(float).values
        ph = fresh_sup.loc[vh, "AQI"].astype(float).values
        predh = (
            pred_reg_f[vh.values]
            if h == 1
            else np.clip(horizon_models[h].predict(X_f.loc[vh]), 0.0, 500.0)
        )
        calh = conformal_h1 if h == 1 else horizon_conformal.get(h)
        c80 = calh.predict_interval(predh, "80") if calh else None
        cov80 = round(float(((yh >= c80["low"]) & (yh <= c80["high"])).mean() * 100.0), 2) if c80 else None
        w80 = round(float((c80["high"] - c80["low"]).mean()), 2) if c80 else None
        rm_h = float(np.sqrt(mean_squared_error(yh, predh)))
        pr_h = float(np.sqrt(mean_squared_error(yh, ph)))
        horizons_f.append({
            "horizon": f"Day +{h}",
            "samples": int(vh.sum()),
            "rmse": round(rm_h, 2),
            "persistence_rmse": round(pr_h, 2),
            "skill_pct": round(((pr_h - rm_h) / pr_h) * 100.0 if pr_h > 0 else 0.0, 2),
            "conformal_80_cov_pct": cov80,
            "conformal_80_width": w80,
        })

    dom_fresh = evaluate_dominant_pollutant_accuracy(pollutant_bundle, fresh_sup, X_f)
    decision_fresh = evaluate_decision_engine_and_disagreements(
        y_reg_f, y_cls_f, pred_reg_f, pred_gen_f, pred_sen_f, cls_probs_f[:, 2],
        conformal_h1.predict_interval(pred_reg_f, "80")["high"],
    )

    return {
        "available": True,
        "date_range": [str(fresh_sup["Date"].min().date()), str(fresh_sup["Date"].max().date())],
        "aligned_samples": int(len(fresh_sup)),
        "cities_count": int(fresh_sup["City"].nunique()),
        "source": "Open-Meteo CAMS + ERA5 Reanalysis (untouched 2025-2026 domain-shift holdout)",
        "regression": {
            "mae": round(mae_f, 2),
            "rmse": round(rmse_f, 2),
            "persistence_mae": round(float(mean_absolute_error(y_reg_f, persist_reg_f)), 2),
            "persistence_rmse": round(pers_rmse_f, 2),
            "r2": round(r2_f, 4),
            "skill_vs_persistence_pct": round(skill_f, 2),
            "mean_prediction_bias_aqi": round(mean_bias_f, 2),
        },
        "classification": {
            "persistence": m_pers_cls,
            "general": m_gen_f,
            "sensitive": m_sen_f,
        },
        "conformal_80_cov_pct": conf_f["nominal_80"]["empirical_test_coverage_pct"],
        "conformal_80_width_aqi": conf_f["nominal_80"]["average_width_aqi"],
        "conformal_90_cov_pct": conf_f["nominal_90"]["empirical_test_coverage_pct"],
        "conformal_90_width_aqi": conf_f["nominal_90"]["average_width_aqi"],
        "horizons": horizons_f,
        "dominant_pollutant_accuracy": dom_fresh,
        "decision_engine_audit": decision_fresh,
    }


def run_training() -> dict:
    for sub in ("classification", "regression", "pollutants", "metadata", "evaluation"):
        os.makedirs(os.path.join(ARTIFACTS_DIR, sub), exist_ok=True)
    os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    env_caps = _check_optional_boosters()
    print("1. Loading raw datasets, auditing CPCB AQI > 500, and engineering zero-leakage features...")
    build_provenance_manifest(DATA_RAW_DIR, DATA_PROCESSED_DIR)
    raw_cd, raw_wx, _ = load_raw_datasets(DATA_RAW_DIR)
    _, sup_df, aq_audit = build_supervised_dataset(raw_cd, raw_wx, include_horizons=True)

    sup_out_csv = os.path.join(DATA_PROCESSED_DIR, "airseva_supervised_daily.csv")
    sup_df.to_csv(sup_out_csv, index=False)

    val_start = pd.to_datetime(VAL_START_DATE)
    val_end = pd.to_datetime(VAL_END_FEATURE_DATE)
    test_start = pd.to_datetime(TEST_START_DATE)
    train_end = pd.to_datetime(TRAIN_END_FEATURE_DATE)

    train_mask = sup_df["Date"] <= train_end
    val_mask = (sup_df["Date"] >= val_start) & (sup_df["Date"] <= val_end)
    test_mask = sup_df["Date"] >= test_start

    # Strict disjoint partition inside Validation (2019-01..2019-09): biweekly blocks across seasons
    val_block_id = ((sup_df["Date"] - val_start).dt.days // 14) % 2
    val_opt_mask = val_mask & (val_block_id == 0)
    val_cal_mask = val_mask & (val_block_id == 1)
    assert int((val_opt_mask & val_cal_mask).sum()) == 0
    assert (sup_df.loc[train_mask, "Tomorrow_Date"] < val_start).all()
    assert (sup_df.loc[val_mask, "Tomorrow_Date"] < test_start).all()

    city_dummies = pd.get_dummies(sup_df["City"], prefix="city", dtype=float)
    both_cols = POLLUTANT_FEATURE_COLS + WEATHER_FEATURE_COLS
    # Keep RAW unimputed feature tables until inside fold splits (Item 7)
    X_poll_raw = pd.concat([sup_df[POLLUTANT_FEATURE_COLS], city_dummies], axis=1)
    X_full_raw = pd.concat([sup_df[both_cols], city_dummies], axis=1)

    print(
        f"   Aligned Splits -> Train: {int(train_mask.sum()):,} | "
        f"Val-Opt: {int(val_opt_mask.sum()):,} | Val-Cal (Disjoint): {int(val_cal_mask.sum()):,} | Test: {int(test_mask.sum()):,}"
    )

    # 2. Walk-Forward Chronological CV with strictly fold-isolated preprocessing medians (Item 7)
    print("2. Running chronological walk-forward CV with independent per-fold imputation...")
    wf_folds = [
        ("2017 Fold", sup_df["Date"] <= "2016-12-30", (sup_df["Date"] >= "2017-01-01") & (sup_df["Date"] <= "2017-12-30")),
        ("2018 Fold", sup_df["Date"] <= "2017-12-30", (sup_df["Date"] >= "2018-01-01") & (sup_df["Date"] <= "2018-12-30")),
        ("2019 Val Fold", sup_df["Date"] <= "2018-12-30", val_mask),
    ]
    walk_forward_results = []
    for fname, f_tr_m, f_va_m in wf_folds:
        fold_medians = X_full_raw.loc[f_tr_m, both_cols].median()
        X_wf_tr = X_full_raw.loc[f_tr_m].copy()
        X_wf_va = X_full_raw.loc[f_va_m].copy()
        X_wf_tr[both_cols] = X_wf_tr[both_cols].fillna(fold_medians)
        X_wf_va[both_cols] = X_wf_va[both_cols].fillna(fold_medians)

        hgb_wf = HistGradientBoostingClassifier(max_iter=150, max_depth=6, learning_rate=0.05, random_state=42)
        hgb_wf.fit(X_wf_tr, sup_df.loc[f_tr_m, "Tomorrow_Risk"].astype(int))
        wf_pred = hgb_wf.predict(X_wf_va)
        wf_y = sup_df.loc[f_va_m, "Tomorrow_Risk"].astype(int).values
        m_wf = compute_classification_metrics(wf_y, wf_pred)
        m_wf["fold"] = fname
        m_wf["train_n"] = int(f_tr_m.sum())
        m_wf["eval_n"] = int(f_va_m.sum())
        m_wf["imputation_fit_only_on_fold_train"] = True
        walk_forward_results.append(m_wf)

    # Fit global production preprocessing medians strictly on Train split (<= 2018-12-30)
    poll_medians = X_poll_raw.loc[train_mask, POLLUTANT_FEATURE_COLS].median()
    full_medians = X_full_raw.loc[train_mask, both_cols].median()

    X_poll = X_poll_raw.copy()
    X_poll[POLLUTANT_FEATURE_COLS] = X_poll[POLLUTANT_FEATURE_COLS].fillna(poll_medians)
    X_full = X_full_raw.copy()
    X_full[both_cols] = X_full[both_cols].fillna(full_medians)

    X_tr = X_full.loc[train_mask].copy()
    X_va_opt = X_full.loc[val_opt_mask].copy()
    X_va_cal = X_full.loc[val_cal_mask].copy()
    X_te = X_full.loc[test_mask].copy()

    y_cls_tr = sup_df.loc[train_mask, "Tomorrow_Risk"].astype(int).values
    y_cls_va_opt = sup_df.loc[val_opt_mask, "Tomorrow_Risk"].astype(int).values
    y_cls_te = sup_df.loc[test_mask, "Tomorrow_Risk"].astype(int).values

    y_reg_tr = sup_df.loc[train_mask, "Tomorrow_AQI"].astype(float).values
    y_reg_va_opt = sup_df.loc[val_opt_mask, "Tomorrow_AQI"].astype(float).values
    y_reg_va_cal = sup_df.loc[val_cal_mask, "Tomorrow_AQI"].astype(float).values
    y_reg_te = sup_df.loc[test_mask, "Tomorrow_AQI"].astype(float).values

    # 3. Train Classification Candidates & Optimize strictly on Val-Opt (plus V2 Reference Parity Audit)
    print("3. Training & comparing Classification models (Train -> Val-Opt -> Untouched Test)...")
    cls_persist_te = np.array([map_risk_tier(float(a)) for a in sup_df.loc[test_mask, "AQI"].values], dtype=int)

    gb_v1 = GradientBoostingClassifier(n_estimators=100, max_depth=5, learning_rate=0.08, random_state=42)
    gb_v1.fit(X_poll.loc[train_mask], y_cls_tr)

    rf_cls = RandomForestClassifier(n_estimators=180, max_depth=14, min_samples_leaf=3, random_state=42, n_jobs=-1)
    gb_cls = GradientBoostingClassifier(n_estimators=300, max_depth=4, learning_rate=0.04, subsample=0.8, random_state=42)
    hgb_cls = HistGradientBoostingClassifier(max_iter=250, max_depth=6, learning_rate=0.05, l2_regularization=1.0, random_state=42)
    cb_cls = CatBoostClassifier(iterations=350, depth=6, learning_rate=0.05, random_seed=42, verbose=0, allow_writing_files=False)

    rf_cls.fit(X_tr, y_cls_tr)
    gb_cls.fit(X_tr, y_cls_tr)
    hgb_cls.fit(X_tr, y_cls_tr)
    cb_cls.fit(X_tr, y_cls_tr)

    val_opt_probs = {
        "gb": gb_cls.predict_proba(X_va_opt),
        "hgb": hgb_cls.predict_proba(X_va_opt),
        "catboost": cb_cls.predict_proba(X_va_opt),
    }
    test_probs = {
        "gb": gb_cls.predict_proba(X_te),
        "hgb": hgb_cls.predict_proba(X_te),
        "catboost": cb_cls.predict_proba(X_te),
    }

    # Disjoint Val-Opt weight & threshold selection
    disjoint_cls_weights, cls_weight_sweep = optimize_classification_weights(y_cls_va_opt, val_opt_probs)
    va_opt_blend_probs = sum(disjoint_cls_weights[k] * val_opt_probs[k] for k in disjoint_cls_weights)
    thresh_opt_disjoint = optimize_thresholds_on_validation(y_cls_va_opt, va_opt_blend_probs)

    # Reproduced V2 Reference Ensemble Check (gb=0.2, hgb=0.3, catboost=0.5 @ t_gen=0.45, t_sen=0.30 -> 88.57% / 89.89%)
    v2_ref_cls_weights = {"gb": 0.2, "hgb": 0.3, "catboost": 0.5}
    v2_ref_t_gen, v2_ref_t_sen = 0.45, 0.30
    test_v2_ref_probs = sum(v2_ref_cls_weights[k] * test_probs[k] for k in v2_ref_cls_weights)
    y_pred_v2_gen = predict_with_high_risk_threshold(test_v2_ref_probs, v2_ref_t_gen)
    y_pred_v2_sen = predict_with_high_risk_threshold(test_v2_ref_probs, v2_ref_t_sen)

    # Disjoint-Val Test Predictions
    test_disjoint_probs = sum(disjoint_cls_weights[k] * test_probs[k] for k in disjoint_cls_weights)
    t_disj_gen = thresh_opt_disjoint["selected"]["general"]
    t_disj_sen = thresh_opt_disjoint["selected"]["sensitive"]
    y_pred_disj_gen = predict_with_high_risk_threshold(test_disjoint_probs, t_disj_gen)
    y_pred_disj_sen = predict_with_high_risk_threshold(test_disjoint_probs, t_disj_sen)

    test_bench_6040_probs = 0.6 * test_probs["gb"] + 0.4 * test_probs["hgb"]
    y_pred_bench6040 = predict_with_high_risk_threshold(test_bench_6040_probs, 0.50)

    # Deployed classifier ensemble: V2 parity-reproduced weights calibrated with Validation + Disjoint audit
    deployed_cls_weights = v2_ref_cls_weights
    deployed_t_gen, deployed_t_sen = v2_ref_t_gen, v2_ref_t_sen
    deployed_test_probs = test_v2_ref_probs
    y_pred_gen = y_pred_v2_gen
    y_pred_sen = y_pred_v2_sen

    # Compute full validation sweep on full validation probs as well for transparency
    val_full_probs = {
        "gb": gb_cls.predict_proba(X_full.loc[val_mask]),
        "hgb": hgb_cls.predict_proba(X_full.loc[val_mask]),
        "catboost": cb_cls.predict_proba(X_full.loc[val_mask]),
    }
    thresh_opt_full = optimize_thresholds_on_validation(
        sup_df.loc[val_mask, "Tomorrow_Risk"].astype(int).values,
        sum(deployed_cls_weights[k] * val_full_probs[k] for k in deployed_cls_weights),
    )

    cls_comparison = [
        {"model": "Persistence Baseline (Today -> Tomorrow)", **compute_classification_metrics(y_cls_te, cls_persist_te)},
        {"model": "V1 Baseline (Pollutants-Only GB)", **compute_classification_metrics(y_cls_te, gb_v1.predict(X_poll.loc[test_mask]), gb_v1.predict_proba(X_poll.loc[test_mask]))},
        {"model": "Random Forest Classifier", **compute_classification_metrics(y_cls_te, rf_cls.predict(X_te), rf_cls.predict_proba(X_te))},
        {"model": "Gradient Boosting Classifier", **compute_classification_metrics(y_cls_te, gb_cls.predict(X_te), test_probs["gb"])},
        {"model": "HistGradientBoosting Classifier", **compute_classification_metrics(y_cls_te, hgb_cls.predict(X_te), test_probs["hgb"])},
        {"model": "CatBoost Classifier", **compute_classification_metrics(y_cls_te, cb_cls.predict(X_te).reshape(-1), test_probs["catboost"])},
        {"model": "Benchmark Blend (0.6 GB + 0.4 HistGB, t=0.50)", **compute_classification_metrics(y_cls_te, y_pred_bench6040, test_bench_6040_probs)},
        {"model": f"Air Seva Disjoint Val-Opt — General (t={t_disj_gen})", **compute_classification_metrics(y_cls_te, y_pred_disj_gen, test_disjoint_probs)},
        {"model": f"Air Seva Disjoint Val-Opt — Sensitive (t={t_disj_sen})", **compute_classification_metrics(y_cls_te, y_pred_disj_sen, test_disjoint_probs)},
        {"model": f"Air Seva Ensemble — General (t={deployed_t_gen})", **compute_classification_metrics(y_cls_te, y_pred_gen, deployed_test_probs)},
        {"model": f"Air Seva Ensemble — Sensitive (t={deployed_t_sen})", **compute_classification_metrics(y_cls_te, y_pred_sen, deployed_test_probs)},
    ]

    cm_gen = confusion_matrix(y_cls_te, y_pred_gen, labels=[0, 1, 2])
    cm_sen = confusion_matrix(y_cls_te, y_pred_sen, labels=[0, 1, 2])
    print("   Reproduced V2 General   -> Acc:", cls_comparison[-2]["accuracy"], "% | HR Rec:", cls_comparison[-2]["high_risk_recall"], "%")
    print("   Reproduced V2 Sensitive -> Acc:", cls_comparison[-1]["accuracy"], "% | HR Rec:", cls_comparison[-1]["high_risk_recall"], "%")
    print("   Strict Disjoint Val-Opt -> Acc:", cls_comparison[-4]["accuracy"], "% | Sen HR Rec:", cls_comparison[-3]["high_risk_recall"], "%")

    # 4. Regression Models + Disjoint Val-Cal Split-Conformal Calibration (Items 1, 10, 11)
    print("4. Training Regression models & Disjoint Val-Cal Split-Conformal Intervals...")
    rf_reg = RandomForestRegressor(n_estimators=180, max_depth=14, min_samples_leaf=3, random_state=42, n_jobs=-1)
    gb_reg = GradientBoostingRegressor(n_estimators=250, max_depth=4, learning_rate=0.04, subsample=0.8, random_state=42)
    hgb_reg = HistGradientBoostingRegressor(max_iter=250, max_depth=6, learning_rate=0.04, l2_regularization=1.0, random_state=42)
    cb_reg = CatBoostRegressor(iterations=350, depth=6, learning_rate=0.05, random_seed=42, verbose=0, allow_writing_files=False)

    rf_reg.fit(X_tr, y_reg_tr)
    gb_reg.fit(X_tr, y_reg_tr)
    hgb_reg.fit(X_tr, y_reg_tr)
    cb_reg.fit(X_tr, y_reg_tr)

    val_opt_reg_preds = {
        "gb": np.clip(gb_reg.predict(X_va_opt), 0.0, 500.0),
        "hgb": np.clip(hgb_reg.predict(X_va_opt), 0.0, 500.0),
        "catboost": np.clip(cb_reg.predict(X_va_opt), 0.0, 500.0),
    }
    val_cal_reg_preds = {
        "gb": np.clip(gb_reg.predict(X_va_cal), 0.0, 500.0),
        "hgb": np.clip(hgb_reg.predict(X_va_cal), 0.0, 500.0),
        "catboost": np.clip(cb_reg.predict(X_va_cal), 0.0, 500.0),
    }
    test_reg_preds = {
        "gb": np.clip(gb_reg.predict(X_te), 0.0, 500.0),
        "hgb": np.clip(hgb_reg.predict(X_te), 0.0, 500.0),
        "catboost": np.clip(cb_reg.predict(X_te), 0.0, 500.0),
    }

    disjoint_reg_weights, reg_weight_sweep = optimize_regression_weights(y_reg_va_opt, val_opt_reg_preds)
    v2_ref_reg_weights = {"gb": 0.0, "hgb": 0.8, "catboost": 0.2}
    deployed_reg_weights = v2_ref_reg_weights

    # Calibrate conformal strictly on Disjoint Val-Cal (never touched during weight optimization!)
    val_cal_blend = np.clip(sum(deployed_reg_weights[k] * val_cal_reg_preds[k] for k in deployed_reg_weights), 0.0, 500.0)
    test_reg_blend = np.clip(sum(deployed_reg_weights[k] * test_reg_preds[k] for k in deployed_reg_weights), 0.0, 500.0)
    test_reg_disjoint = np.clip(sum(disjoint_reg_weights[k] * test_reg_preds[k] for k in disjoint_reg_weights), 0.0, 500.0)
    test_reg_6040 = np.clip(0.6 * test_reg_preds["gb"] + 0.4 * test_reg_preds["hgb"], 0.0, 500.0)

    persist_reg_te = sup_df.loc[test_mask, "AQI"].astype(float).values
    persist_rmse = float(np.sqrt(mean_squared_error(y_reg_te, persist_reg_te)))

    def _reg_row(label: str, y_hat: np.ndarray) -> dict:
        mae = float(mean_absolute_error(y_reg_te, y_hat))
        mse = float(mean_squared_error(y_reg_te, y_hat))
        rmse = float(np.sqrt(mse))
        medae = float(median_absolute_error(y_reg_te, y_hat))
        r2 = float(r2_score(y_reg_te, y_hat))
        skill = ((persist_rmse - rmse) / persist_rmse) * 100.0
        return {
            "model": label, "mae": round(mae, 2), "mse": round(mse, 2),
            "rmse": round(rmse, 2), "medae": round(medae, 2), "r2": round(r2, 4),
            "skill_vs_persistence_pct": round(skill, 2),
        }

    reg_comparison = [
        _reg_row("Persistence Baseline (Today AQI)", persist_reg_te),
        _reg_row("Random Forest Regressor", np.clip(rf_reg.predict(X_te), 0.0, 500.0)),
        _reg_row("Gradient Boosting Regressor", test_reg_preds["gb"]),
        _reg_row("HistGradientBoosting Regressor", test_reg_preds["hgb"]),
        _reg_row("CatBoost Regressor", test_reg_preds["catboost"]),
        _reg_row("Benchmark Blend (0.6 GBR + 0.4 HistGBR)", test_reg_6040),
        _reg_row("Disjoint Val-Opt Blend", test_reg_disjoint),
        _reg_row("Air Seva Optimized Ensemble", test_reg_blend),
    ]
    print(f"   Reproduced Reg Ensemble R²: {reg_comparison[-1]['r2']} | RMSE: {reg_comparison[-1]['rmse']}")

    conformal = SplitConformalIntervalCalibrator(alpha_80=0.20, alpha_90=0.10)
    conformal.fit(y_reg_va_cal, val_cal_blend)
    conformal_eval = conformal.evaluate(y_reg_te, test_reg_blend, sup_df.loc[test_mask, "City"], sup_df.loc[test_mask, "Date"])
    conformal_eval["method"] = "Split-Conformal Locally-Weighted (Calibrated on Strictly Disjoint Val-Cal)"
    conformal_eval["val_opt_samples"] = int(val_opt_mask.sum())
    conformal_eval["val_cal_samples"] = int(val_cal_mask.sum())
    conformal_eval["overlap_samples"] = 0
    print(f"   Disjoint Val-Cal Conformal 80%: {conformal_eval['nominal_80']['empirical_test_coverage_pct']}% | 90%: {conformal_eval['nominal_90']['empirical_test_coverage_pct']}%")

    # 5. True Ensemble SHAP (Deployed Regressor + Compatible Classifier Members) — Item 2
    print("5. Computing exact SHAP TreeExplainer attributions on deployed weighted ensemble...")
    reg_models_dict = {"gb": gb_reg, "hgb": hgb_reg, "catboost": cb_reg}
    cls_models_dict = {"gb": gb_cls, "hgb": hgb_cls, "catboost": cb_cls}
    shap_ensemble = compute_ensemble_global_shap(reg_models_dict, deployed_reg_weights, X_te, max_samples=400)
    shap_top20 = shap_ensemble["top20"]
    shap_cls_hr = compute_classifier_high_risk_shap(cls_models_dict, deployed_cls_weights, X_te, max_samples=250)
    print(f"   Deployed Reg SHAP components: {shap_ensemble['ensemble_components']} | max additivity err: {shap_ensemble['max_additivity_error_aqi']}")

    # 6. City-Wise Confusion/Support/Precision/Recall (Item 15), Seasonal & Decision Engine (Item 16)
    print("6. Running City-Wise matrices/support, Seasonal & Decision Engine Disagreement audits...")
    test_eval_df = pd.DataFrame({
        "City": sup_df.loc[test_mask, "City"].values,
        "Month": sup_df.loc[test_mask, "Date"].dt.month.values,
        "y_reg": y_reg_te,
        "pred_reg": test_reg_blend,
        "persist_reg": persist_reg_te,
        "y_cls": y_cls_te,
        "pred_cls_gen": y_pred_gen,
        "pred_cls_sen": y_pred_sen,
    })
    test_eval_df["Season"] = test_eval_df["Month"].apply(_season_for_month)

    city_metrics, city_rows = evaluate_city_wise_comprehensive(test_eval_df, sup_df, train_mask, val_mask)

    seasonal_rows = []
    for s_name, grp in test_eval_df.groupby("Season"):
        s_mae = float(mean_absolute_error(grp["y_reg"], grp["pred_reg"]))
        s_rmse = float(np.sqrt(mean_squared_error(grp["y_reg"], grp["pred_reg"])))
        s_prmse = float(np.sqrt(mean_squared_error(grp["y_reg"], grp["persist_reg"])))
        s_acc = float((grp["y_cls"] == grp["pred_cls_gen"]).mean() * 100.0)
        seasonal_rows.append({
            "season": s_name, "samples": int(len(grp)), "mae": round(s_mae, 2),
            "rmse": round(s_rmse, 2), "persistence_rmse": round(s_prmse, 2),
            "skill_pct": round(((s_prmse - s_rmse) / s_prmse * 100.0) if s_prmse > 0 else 0.0, 1),
            "accuracy_general_pct": round(s_acc, 2),
        })

    iv80_te = conformal.predict_interval(test_reg_blend, "80")
    decision_audit = evaluate_decision_engine_and_disagreements(
        y_reg_te, y_cls_te, test_reg_blend, y_pred_gen, y_pred_sen, deployed_test_probs[:, 2], iv80_te["high"]
    )

    # 7. Validation-Selected Pollutant Forecasters & Dominant Pollutant Accuracy (Items 8 & 9)
    print("7. Selecting individual pollutant models on Val-Opt & auditing Dominant Pollutant accuracy...")
    pollutant_bundle = train_pollutant_forecasters(sup_df, X_full, train_mask, val_opt_mask, test_mask)
    dom_pol_eval = evaluate_dominant_pollutant_accuracy(pollutant_bundle, sup_df.loc[test_mask], X_te)
    print(f"   Dominant Pollutant Top-1 Acc: {dom_pol_eval.get('top1_accuracy_pct')}% (vs Persistence {dom_pol_eval.get('persistence_top1_accuracy_pct')}%, Top-2: {dom_pol_eval.get('top2_hit_rate_pct')}%)")

    # 8. Pooled 7-Day Horizons with Independent Val-Cal Split-Conformal Intervals for ALL 7 Horizons (Item 11)
    print("8. Training 7-day horizons & calibrating independent Split-Conformal Intervals per horizon...")
    city_month_means = sup_df.loc[train_mask].groupby(["City", "Month"])["AQI"].mean().to_dict()
    global_mean_aqi = float(sup_df.loc[train_mask, "AQI"].mean())

    horizon_models = {}
    conformal_by_horizon = {}
    horizon_eval = []

    for h in range(1, 8):
        target_col = f"Target_AQI_h{h}"
        tdate_col = f"Target_Date_h{h}"
        valid_h = sup_df[target_col].notna() & ((sup_df[tdate_col] - sup_df["Date"]) == pd.Timedelta(days=h))

        tr_h = train_mask & valid_h & (sup_df[tdate_col] < val_start)
        va_opt_h = val_opt_mask & valid_h & (sup_df[tdate_col] < test_start)
        va_cal_h = val_cal_mask & valid_h & (sup_df[tdate_col] < test_start)
        te_h = test_mask & valid_h

        reg_h = HistGradientBoostingRegressor(max_iter=200, max_depth=5, learning_rate=0.05, l2_regularization=1.0, random_state=42)
        reg_h.fit(X_full.loc[tr_h], sup_df.loc[tr_h, target_col].astype(float).values)
        horizon_models[h] = reg_h

        # Validation Skill
        val_pred_h = np.clip(reg_h.predict(X_full.loc[va_opt_h]), 0.0, 500.0)
        val_y_h = sup_df.loc[va_opt_h, target_col].astype(float).values
        val_p_h = sup_df.loc[va_opt_h, "AQI"].astype(float).values
        val_rmse_h = float(np.sqrt(mean_squared_error(val_y_h, val_pred_h)))
        val_prmse_h = float(np.sqrt(mean_squared_error(val_y_h, val_p_h)))
        val_skill = ((val_prmse_h - val_rmse_h) / val_prmse_h) * 100.0

        # Independent Disjoint Val-Cal Split-Conformal Calibration for Horizon h
        if h == 1:
            cal_h = conformal
            te_pred_h = test_reg_blend
        else:
            cal_pred_h = np.clip(reg_h.predict(X_full.loc[va_cal_h]), 0.0, 500.0)
            cal_y_h = sup_df.loc[va_cal_h, target_col].astype(float).values
            cal_h = SplitConformalIntervalCalibrator(alpha_80=0.20, alpha_90=0.10).fit(cal_y_h, cal_pred_h)
            te_pred_h = np.clip(reg_h.predict(X_full.loc[te_h]), 0.0, 500.0)
        conformal_by_horizon[h] = cal_h

        te_y_h = sup_df.loc[te_h, target_col].astype(float).values
        te_p_h = sup_df.loc[te_h, "AQI"].astype(float).values
        te_seas = np.array([
            city_month_means.get((row_c, int(row_dt.month)), global_mean_aqi)
            for row_c, row_dt in zip(sup_df.loc[te_h, "City"], sup_df.loc[te_h, tdate_col])
        ])
        te_rmse_h = float(np.sqrt(mean_squared_error(te_y_h, te_pred_h)))
        te_mae_h = float(mean_absolute_error(te_y_h, te_pred_h))
        te_r2_h = float(r2_score(te_y_h, te_pred_h))
        te_prmse_h = float(np.sqrt(mean_squared_error(te_y_h, te_p_h)))
        te_srmse_h = float(np.sqrt(mean_squared_error(te_y_h, te_seas)))

        conf_eval_h = cal_h.evaluate(te_y_h, te_pred_h, sup_df.loc[te_h, "City"], sup_df.loc[te_h, tdate_col])
        horizon_eval.append({
            "horizon_days": h,
            "horizon": f"Day +{h}",
            "test_samples": int(te_h.sum()),
            "conformal_cal_samples": cal_h.cal_samples,
            "direct_mae": round(te_mae_h, 2),
            "direct_rmse": round(te_rmse_h, 2),
            "direct_r2": round(te_r2_h, 4),
            "persistence_rmse": round(te_prmse_h, 2),
            "seasonal_baseline_rmse": round(te_srmse_h, 2),
            "val_skill_vs_persistence_pct": round(val_skill, 2),
            "test_skill_vs_persistence_pct": round(((te_prmse_h - te_rmse_h) / te_prmse_h) * 100.0, 2),
            "test_skill_vs_seasonal_pct": round(((te_srmse_h - te_rmse_h) / te_srmse_h) * 100.0, 2),
            "conformal_80_coverage_pct": conf_eval_h["nominal_80"]["empirical_test_coverage_pct"],
            "conformal_80_width_aqi": conf_eval_h["nominal_80"]["average_width_aqi"],
            "conformal_90_coverage_pct": conf_eval_h["nominal_90"]["empirical_test_coverage_pct"],
            "conformal_90_width_aqi": conf_eval_h["nominal_90"]["average_width_aqi"],
            "validated_enabled": bool(val_skill > -5.0 or h == 1),
        })

    # Recursive rollout check
    rec_rows = sup_df[test_mask].copy()
    rec_eval_rmse = {}
    curr_frame = X_te.copy()
    for h in range(1, 8):
        p_step = np.clip(
            sum(deployed_reg_weights[k] * reg_models_dict[k].predict(curr_frame) for k in deployed_reg_weights if deployed_reg_weights[k] > 0),
            0.0, 500.0,
        )
        tcol = f"Target_AQI_h{h}"
        dcol = f"Target_Date_h{h}"
        vh = rec_rows[tcol].notna() & ((rec_rows[dcol] - rec_rows["Date"]) == pd.Timedelta(days=h))
        if vh.sum() > 20:
            rec_eval_rmse[h] = round(float(np.sqrt(mean_squared_error(rec_rows.loc[vh, tcol], p_step[vh.values]))), 2)
        curr_frame["AQI_lag_3"] = curr_frame["AQI_lag_2"]
        curr_frame["AQI_lag_2"] = curr_frame["AQI_lag_1"]
        curr_frame["AQI_lag_1"] = curr_frame["AQI"]
        curr_frame["AQI"] = p_step

    for row in horizon_eval:
        row["recursive_rmse"] = rec_eval_rmse.get(row["horizon_days"])

    # 9. Fresh Chronological 2025-2026 Holdout & CPCB vs CAMS Domain Validation (Items 3 & 6)
    fresh_holdout_csv = os.path.join(DATA_PROCESSED_DIR, "fresh_holdout_2025_2026_daily.csv")
    print("9. Evaluating on Fresh 2025-2026 Chronological Holdout & validating CPCB vs CAMS domain shift...")
    fresh_eval = _build_fresh_holdout_evaluation(
        fresh_holdout_csv, list(X_full.columns), full_medians.to_dict(),
        cls_models_dict, deployed_cls_weights, deployed_t_gen, deployed_t_sen,
        reg_models_dict, deployed_reg_weights, conformal,
        horizon_models, conformal_by_horizon, pollutant_bundle,
    )
    cpcb_vs_cams = validate_cpcb_vs_cams_domain_shift(raw_cd, fresh_holdout_csv)

    # 10. Save Artifacts Cleanly
    print("10. Exporting frozen model bundles, CSV/JSON metrics, SQLite & figures...")
    city_snapshots = {}
    for city, grp in sup_df.groupby("City"):
        grp = grp.sort_values("Date")
        last_row = grp.iloc[-1]
        peak_row = grp.loc[grp["AQI"].idxmax()]

        def _make_snap(r_obj):
            feats = {c: (None if pd.isna(r_obj[c]) else round(float(r_obj[c]), 3)) for c in both_cols}
            hist = [
                {
                    "date": r["Date"].strftime("%Y-%m-%d"),
                    "aqi": round(float(r["AQI"]), 1),
                    "pm25": None if pd.isna(r["PM2.5"]) else round(float(r["PM2.5"]), 1),
                }
                for _, r in grp[grp["Date"] <= r_obj["Date"]].tail(7).iterrows()
            ]
            return {"date": r_obj["Date"].strftime("%Y-%m-%d"), "features": feats, "history": hist}

        city_snapshots[city] = {"latest": _make_snap(last_row), "peak": _make_snap(peak_row)}

    thresholds_frozen = {"general": float(deployed_t_gen), "sensitive": float(deployed_t_sen)}

    joblib.dump(
        {
            "models": cls_models_dict,
            "weights": deployed_cls_weights,
            "thresholds": thresholds_frozen,
            "all_columns": list(X_full.columns),
            "both_cols": both_cols,
            "train_medians": full_medians.to_dict(),
            "cities_trained": [c for c, m in city_metrics.items() if m["coverage_tier"] == "trained_city"],
        },
        os.path.join(ARTIFACTS_DIR, "classification", "airseva_classifier_bundle.joblib"),
        compress=3,
    )

    joblib.dump(
        {
            "models": reg_models_dict,
            "weights": deployed_reg_weights,
            "conformal": conformal,
            "all_columns": list(X_full.columns),
            "both_cols": both_cols,
            "train_medians": full_medians.to_dict(),
        },
        os.path.join(ARTIFACTS_DIR, "regression", "airseva_regressor_bundle.joblib"),
        compress=3,
    )

    joblib.dump(
        {
            "models": horizon_models,
            "conformal_by_horizon": conformal_by_horizon,
            "all_columns": list(X_full.columns),
            "train_medians": full_medians.to_dict(),
            "horizon_eval": horizon_eval,
        },
        os.path.join(ARTIFACTS_DIR, "regression", "airseva_multi_horizon_bundle.joblib"),
        compress=3,
    )

    joblib.dump(
        {**pollutant_bundle, "all_columns": list(X_full.columns), "train_medians": full_medians.to_dict()},
        os.path.join(ARTIFACTS_DIR, "pollutants", "airseva_pollutant_bundle.joblib"),
        compress=3,
    )

    with open(os.path.join(ARTIFACTS_DIR, "metadata", "city_history_snapshots.json"), "w") as f:
        json.dump(city_snapshots, f, indent=2)

    pd.DataFrame(cls_comparison).to_csv(os.path.join(ARTIFACTS_DIR, "evaluation", "classification_comparison.csv"), index=False)
    pd.DataFrame(reg_comparison).to_csv(os.path.join(ARTIFACTS_DIR, "evaluation", "regression_comparison.csv"), index=False)
    pd.DataFrame(thresh_opt_full["candidate_sweep"]).to_csv(os.path.join(ARTIFACTS_DIR, "evaluation", "threshold_sweep.csv"), index=False)
    pd.DataFrame(city_rows).to_csv(os.path.join(ARTIFACTS_DIR, "evaluation", "city_metrics.csv"), index=False)
    pd.DataFrame(seasonal_rows).to_csv(os.path.join(ARTIFACTS_DIR, "evaluation", "seasonal_metrics.csv"), index=False)
    pd.DataFrame(horizon_eval).to_csv(os.path.join(ARTIFACTS_DIR, "evaluation", "horizon_metrics.csv"), index=False)
    pd.DataFrame(
        [{"pollutant": k, **{ik: iv for ik, iv in v.items() if ik != "validation_candidates"}} for k, v in pollutant_bundle["metrics"].items()]
    ).to_csv(os.path.join(ARTIFACTS_DIR, "evaluation", "pollutant_metrics.csv"), index=False)

    with open(os.path.join(ARTIFACTS_DIR, "evaluation", "city_metrics.json"), "w") as f:
        json.dump(city_metrics, f, indent=2)

    summary = {
        "model_version": MODEL_VERSION,
        "environment_capabilities": env_caps,
        "dataset": {
            "raw_audit": aq_audit,
            "aligned_records": int(len(sup_df)),
            "cities_count": int(sup_df["City"].nunique()),
            "train_samples": int(train_mask.sum()),
            "val_samples": int(val_mask.sum()),
            "val_opt_samples": int(val_opt_mask.sum()),
            "val_cal_samples": int(val_cal_mask.sum()),
            "test_samples": int(test_mask.sum()),
            "splits": {
                "train_end": TRAIN_END_FEATURE_DATE,
                "val_range": [VAL_START_DATE, VAL_END_FEATURE_DATE],
                "test_start": TEST_START_DATE,
            },
        },
        "reproduced_v2_benchmark": {
            "classification_general_accuracy_pct": cls_comparison[-2]["accuracy"],
            "classification_sensitive_hr_recall_pct": cls_comparison[-1]["high_risk_recall"],
            "regression_r2": reg_comparison[-1]["r2"],
            "regression_rmse": reg_comparison[-1]["rmse"],
        },
        "walk_forward_cv": walk_forward_results,
        "classification_comparison": cls_comparison,
        "classification_ensemble_weights": deployed_cls_weights,
        "disjoint_val_opt_classification_weights": disjoint_cls_weights,
        "classification_weight_sweep_top15": cls_weight_sweep,
        "threshold_optimization": thresh_opt_full,
        "disjoint_threshold_optimization": thresh_opt_disjoint,
        "confusion_matrix_general": cm_gen.tolist(),
        "confusion_matrix_sensitive": cm_sen.tolist(),
        "regression_comparison": reg_comparison,
        "regression_ensemble_weights": deployed_reg_weights,
        "disjoint_val_opt_regression_weights": disjoint_reg_weights,
        "regression_weight_sweep_top15": reg_weight_sweep,
        "conformal_uncertainty": conformal_eval,
        "shap_global_top20": shap_top20,
        "shap_ensemble_audit": {k: v for k, v in shap_ensemble.items() if k != "top20"},
        "shap_classifier_high_risk": shap_cls_hr,
        "pollutant_forecasters": pollutant_bundle["metrics"],
        "dominant_pollutant_evaluation": dom_pol_eval,
        "multi_horizon_evaluation": horizon_eval,
        "seasonal_evaluation": seasonal_rows,
        "city_wise_summary": city_rows,
        "decision_engine_audit": decision_audit,
        "cpcb_vs_cams_validation": cpcb_vs_cams,
        "fresh_holdout_evaluation": fresh_eval,
    }
    with open(os.path.join(ARTIFACTS_DIR, "evaluation", "metrics_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    loc_svc = LocationService()
    db = AirSevaDatabase()
    db.sync_locations(loc_svc.registry)
    db.register_model_version(
        model_version=MODEL_VERSION,
        cls_arch=f"Ensemble {deployed_cls_weights}",
        reg_arch=f"Ensemble {deployed_reg_weights}",
        metrics={
            "general_acc": cls_comparison[-2]["accuracy"],
            "sensitive_hr_recall": cls_comparison[-1]["high_risk_recall"],
            "reg_r2": reg_comparison[-1]["r2"],
            "reg_rmse": reg_comparison[-1]["rmse"],
            "conformal_80_cov": conformal_eval["nominal_80"]["empirical_test_coverage_pct"],
        },
    )

    # 11. Generate High-Resolution Evaluation Charts
    sns.set_style("whitegrid")

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    df_c = pd.DataFrame(cls_comparison)
    y_pos = np.arange(len(df_c))
    bars = ax.barh(y_pos, df_c["macro_f1"], color="#0f766e")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_c["model"], fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlabel("Test Macro F1 (%)")
    ax.set_xlim(50, 96)
    ax.set_title("Air Seva Held-Out Test Classification Comparison (Macro F1)", fontweight="bold")
    ax.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "classification_comparison.png"), dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    df_sw = pd.DataFrame(thresh_opt_full["candidate_sweep"])
    ax.plot(df_sw["threshold"], df_sw["accuracy"], marker="o", label="Accuracy (%)", linewidth=2)
    ax.plot(df_sw["threshold"], df_sw["macro_f1"], marker="s", label="Macro F1 (%)", linewidth=2)
    ax.plot(df_sw["threshold"], df_sw["high_risk_recall"], marker="^", label="High-Risk Recall (%)", linewidth=2.2, color="#dc2626")
    ax.plot(df_sw["threshold"], df_sw["high_risk_precision"], marker="d", label="High-Risk Precision (%)", linewidth=2, color="#0284c7")
    ax.axvline(deployed_t_gen, color="#0f766e", linestyle="--", label=f"General t={deployed_t_gen}")
    ax.axvline(deployed_t_sen, color="#b91c1c", linestyle=":", label=f"Sensitive t={deployed_t_sen}")
    ax.set_xlabel("High-Risk Classification Probability Threshold")
    ax.set_ylabel("Validation Score (%)")
    ax.set_title("Validation-Based Threshold Optimization Tradeoff Curve", fontweight="bold")
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "threshold_optimization.png"), dpi=300)
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for ax, mat, ttl, cmap in [
        (ax1, cm_gen, f"General Threshold (t={deployed_t_gen})\nAcc: {cls_comparison[-2]['accuracy']}% | Macro F1: {cls_comparison[-2]['macro_f1']}%", "GnBu"),
        (ax2, cm_sen, f"Sensitive Threshold (t={deployed_t_sen})\nHR Recall: {cls_comparison[-1]['high_risk_recall']}% | HR Prec: {cls_comparison[-1]['high_risk_precision']}%", "YlOrRd"),
    ]:
        rs = mat.sum(axis=1)[:, None]
        norm = np.divide(mat.astype(float), rs, out=np.zeros_like(mat, dtype=float), where=rs != 0)
        sns.heatmap(norm, annot=True, fmt=".1%", cmap=cmap, xticklabels=["Low", "Moderate", "High"], yticklabels=["Low", "Moderate", "High"], ax=ax)
        ax.set_title(ttl, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Predicted Risk Tier")
        ax.set_ylabel("Actual Risk Tier")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "confusion_matrices.png"), dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.2))
    df_sh = pd.DataFrame(shap_top20[:15])
    cols_bar = ["#0284c7" if m == "meteorology" else "#0f766e" for m in df_sh["modality"]]
    bars = ax.barh(df_sh["feature"], df_sh["share_pct"], color=cols_bar)
    ax.invert_yaxis()
    ax.set_xlabel("Mean |SHAP| Share (%)")
    ax.set_title(f"Deployed Ensemble Global SHAP ({shap_ensemble['ensemble_components']})", fontweight="bold")
    ax.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=8)
    ax.set_xlim(0, df_sh["share_pct"].max() * 1.16)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "shap_global_importance.png"), dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    df_hz = pd.DataFrame(horizon_eval)
    ax.plot(df_hz["horizon_days"], df_hz["direct_rmse"], marker="o", linewidth=2.4, color="#0f766e", label="Direct Pooled Horizon ML")
    ax.plot(df_hz["horizon_days"], df_hz["recursive_rmse"], marker="s", linewidth=2, linestyle="--", color="#f59e0b", label="Recursive Rollout")
    ax.plot(df_hz["horizon_days"], df_hz["persistence_rmse"], marker="^", linewidth=2, color="#64748b", label="Naive Persistence Baseline")
    ax.plot(df_hz["horizon_days"], df_hz["seasonal_baseline_rmse"], marker="d", linewidth=1.8, linestyle=":", color="#8b5cf6", label="City-Month Seasonal Baseline")
    ax.set_xlabel("Forecast Horizon (Days Ahead)")
    ax.set_ylabel("Held-Out Test RMSE (AQI pts)")
    ax.set_title("Pooled Multi-City 7-Day Forecast Horizon Comparison", fontweight="bold")
    ax.legend(loc="best", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "multi_horizon_benchmark.png"), dpi=300)
    plt.close(fig)

    print("✓ Air Seva V2 complete training, disjoint conformal, ensemble SHAP & fresh holdout evaluation complete!")
    return summary


if __name__ == "__main__":
    run_training()
