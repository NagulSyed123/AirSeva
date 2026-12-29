"""
AirSeva V3.5 — Task 2 Optimization:
1. V3.5 `06:00 IST` Morning Uncertainty-Aware + Regional Hazard Classifier & >=95% Sensitive Margin Calibration
   (built atop V3.4 Morning ensemble cleanly, fitting ONLY additional regional/ExtraTrees specialists on <=2023
   and calibrating strictly on 2024 Validation splits — ZERO Test contact!).
2. Optional Separate V3.5 `12:00 IST` Intraday Service (`airseva_v35_intraday12_supervised.parquet`) using strictly
   `06:00..11:59 IST` rush-hour & boundary-layer breakup telemetry, quantifying exactly how much daytime-spike
   error resolves by midday.
3. Paired 7-day moving-block bootstrap confidence intervals vs V3.4.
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
from scipy.special import logit
from scipy.stats import norm
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_v3_classification_baseline import compute_detailed_metrics  # noqa: E402
from scripts.run_v33_ablations_and_models import predict_v33_bundle  # noqa: E402
from scripts.run_v33_final_verification import block_bootstrap_paired  # noqa: E402
from scripts.run_v34_morning_models import predict_v34_morning_bundle  # noqa: E402
from src.v3_cls_features import add_classification_features_df  # noqa: E402
from src.v3_train_pipeline import regression_metrics  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "reports" / "v35_opt"

AIR_BASIN_V35: Dict[str, int] = {
    "Delhi": 0, "Gurugram": 0,
    "Chandigarh": 1, "Amritsar": 1, "Jaipur": 1, "Lucknow": 1, "Patna": 1, "Kolkata": 1, "Jorapokhar": 1,
    "Talcher": 2, "Brajrajnagar": 2,  # East Industrial Coal Belt (separated from NE Hills!)
    "Guwahati": 3, "Aizawl": 3, "Shillong": 3,
    "Ahmedabad": 4, "Mumbai": 4, "Bhopal": 4,
    "Hyderabad": 5, "Bengaluru": 5, "Chennai": 5, "Amaravati": 5, "Vijayawada": 5,
    "Visakhapatnam": 5, "Thiruvananthapuram": 5, "Coimbatore": 5, "Ernakulam": 5, "Kochi": 5,
}

V35_INTRADAY_COLS: List[str] = [
    "mid_PM25_06_11", "mid_PM25_08_09", "mid_PM25_10_11", "mid_PM25_11h", "mid_PM25_p90", "mid_PM25_frac_gt120",
    "mid_PM10_06_11", "mid_PM10_10_11", "mid_PM10_11h",
    "mid_NO2_06_11", "mid_NO2_10_11", "mid_CO_06_11", "mid_CO_10_11", "mid_O3_06_11", "mid_O3_10_11",
    "mid_WS_06_11", "mid_WS_10_11", "mid_RH_06_11", "mid_RH_10_11", "mid_AT_06_11", "mid_AT_10_11",
    "mid_active_stns_06_11", "mid_AQI_06_11", "mid_AQI_10_11", "mid_AQI_11h",
    "mid_pm25_11_vs_0611", "mid_pm25_1011_vs_0809", "mid_aqi_1011_vs_0611",
    "sp_mid_upwind_aqi_10_11", "sp_mid_basin_mean_10_11", "sp_mid_delhi_10_11", "sp_mid_upwind_minus_self",
    "mid_aqi_change_vs_05h", "mid_aqi_mean_00_11", "mid_pm25_vent_ratio",
    "mid_ws_pickup_vs_05h", "mid_rh_drop_vs_0405", "mid_at_warmup_vs_0405", "mid_aqi_over_nwp_wind",
]


def _add_v35_regime_features(df_in: pd.DataFrame, city_hr_priors: Dict[str, float]) -> pd.DataFrame:
    df = df_in.copy()
    mo = pd.to_datetime(df["Target_Date_h1"]).dt.month
    df["v35_basin_id"] = df["City"].map(lambda c: float(AIR_BASIN_V35.get(c, 5)))
    df["v35_is_apr_sep"] = mo.isin([4, 5, 6, 7, 8, 9]).astype(float)
    df["v35_city_hr_prior"] = df["City"].map(lambda c: float(city_hr_priors.get(c, 0.02)))
    df["v35_morn_x_winter"] = pd.to_numeric(df["morn_AQI_04_05"], errors="coerce").fillna(100.0) * (1.0 - 0.5 * df["v35_is_apr_sep"])
    return df


def _v35_0600_meta_matrix(base_v34_out: Dict[str, Any], p_reg_aware: np.ndarray, p_et: np.ndarray, df_sub: pd.DataFrame) -> np.ndarray:
    def _lgt(p: np.ndarray) -> np.ndarray:
        return logit(np.clip(p, 1e-4, 1.0 - 1e-4))

    r_pred = base_v34_out["r_pred"]
    q85 = base_v34_out["q85"]
    q15 = base_v34_out["q15"]
    q_w = np.clip(q85 - q15, 5.0, 200.0)
    morn_aqi = pd.to_numeric(df_sub["morn_AQI_04_05"], errors="coerce").fillna(120.0).to_numpy()
    mo = pd.to_datetime(df_sub["Target_Date_h1"]).dt.month
    is_apr_sep = mo.isin([4, 5, 6, 7, 8, 9]).astype(float).to_numpy()
    bas = df_sub["City"].map(lambda c: AIR_BASIN_V35.get(c, 5)).to_numpy()
    is_igp_ncr = (bas <= 1).astype(float)
    is_coal = (bas == 2).astype(float)

    return np.column_stack([
        _lgt(base_v34_out["p_v33_raw"]),
        _lgt(base_v34_out["p_meta"]),
        _lgt(p_reg_aware),
        _lgt(p_et),
        _lgt(base_v34_out["p_q_exceed"]),
        _lgt(base_v34_out["p_q85_exceed"]),
        (r_pred - 300.0) / 45.0,
        (q85 - 300.0) / 45.0,
        q_w / 40.0,
        (morn_aqi - 300.0) / 70.0,
        is_apr_sep,
        is_igp_ncr,
        is_coal,
    ])


def predict_v35_morning_bundle(bundle: Dict[str, Any], df_fe_in: pd.DataFrame) -> Dict[str, Any]:
    df_fe = _add_v35_regime_features(df_fe_in, bundle["city_hr_priors"])
    b34 = bundle["base_v34_bundle"]
    out34 = predict_v34_morning_bundle(b34, df_fe)

    f_reg = bundle["reg_aware_feats"]
    p_reg_aware = bundle["m_cb_reg_aware"].predict_proba(df_fe[f_reg])[:, 1]
    X_imp = df_fe[f_reg].fillna(pd.Series(bundle["train_medians"]))
    p_et = bundle["m_et_hr"].predict_proba(X_imp)[:, 1]

    mx = _v35_0600_meta_matrix(out34, p_reg_aware, p_et, df_fe)
    p_meta35 = bundle["meta35_lr"].predict_proba(mx)[:, 1]
    a35 = float(bundle["meta35_alpha"])
    p_gen = a35 * p_meta35 + (1.0 - a35) * out34["p_gen"]

    # Uncertainty-aware Sensitive hazard score combining cost-weighted CatBoost + q85 exceedance + meta35
    p_sen = 0.40 * out34["p_cb_sens"] + 0.35 * out34["p_q85_exceed"] + 0.25 * p_gen
    p01 = np.maximum(out34["p_mc"][:, :2], 1e-6)
    p01 /= p01.sum(axis=1, keepdims=True)
    probs_gen = np.column_stack([p01[:, 0] * (1.0 - p_gen), p01[:, 1] * (1.0 - p_gen), p_gen])
    probs_sen = np.column_stack([p01[:, 0] * (1.0 - p_sen), p01[:, 1] * (1.0 - p_sen), p_sen])

    return {
        **out34,
        "p_reg_aware": p_reg_aware,
        "p_et": p_et,
        "p_meta35": p_meta35,
        "p_gen": p_gen,
        "p_sen": p_sen,
        "probs_gen": probs_gen,
        "probs_sen": probs_sen,
    }


def predict_v35_intraday_bundle(bundle: Dict[str, Any], df_fe: pd.DataFrame) -> Dict[str, Any]:
    feats = bundle["feats"]
    X = df_fe[feats]
    r_hgb = np.clip(bundle["reg_hgb"].predict(X), 0.0, 500.0)
    r_cb = np.clip(bundle["reg_cb"].predict(X), 0.0, 500.0)
    q15 = np.clip(bundle["reg_q15"].predict(X), 0.0, 500.0)
    q50 = np.clip(bundle["reg_q50"].predict(X), 0.0, 500.0)
    q85 = np.clip(bundle["reg_q85"].predict(X), 0.0, 500.0)

    mid_ref = pd.to_numeric(df_fe["mid_AQI_10_11"], errors="coerce").to_numpy()
    has_mid = np.isfinite(mid_ref)
    r_res = np.where(has_mid, np.clip(mid_ref + bundle["res_hgb"].predict(X), 0.0, 500.0), 0.5 * r_hgb + 0.5 * r_cb)

    stack_X = np.column_stack([r_hgb, r_cb, r_res, q50])
    if bundle.get("reg_stack_ridge") is not None:
        r_pred = np.clip(bundle["reg_stack_ridge"].predict(stack_X), 0.0, 500.0)
    else:
        r_pred = np.clip(0.35 * r_hgb + 0.40 * r_cb + 0.25 * r_res, 0.0, 500.0)

    q_scale = np.where(q50 >= 300.0, np.maximum(q50 - q15, 8.0), np.maximum(q85 - q50, 8.0)) / 1.036
    p_q_exc = np.clip(norm.cdf((r_pred - 300.0) / np.clip(q_scale, 8.0, 65.0)), 0.0, 1.0)
    p_q85_exc = np.clip(norm.cdf((0.5 * r_pred + 0.5 * q85 - 300.0) / np.clip(q_scale, 10.0, 70.0)), 0.0, 1.0)

    p_hr = 0.45 * bundle["m_hgb_bw"].predict_proba(X)[:, 1] + 0.55 * bundle["m_cb_hr"].predict_proba(X)[:, 1]
    p_mc = bundle["m_cb_mc"].predict_proba(X)
    p_cb_sens = bundle["m_cb_sens"].predict_proba(X)[:, 2]

    if bundle.get("meta_lr") is not None:
        mx = np.column_stack([
            logit(np.clip(p_hr, 1e-4, 1 - 1e-4)),
            logit(np.clip(p_mc[:, 2], 1e-4, 1 - 1e-4)),
            logit(np.clip(p_q_exc, 1e-4, 1 - 1e-4)),
            (r_pred - 300.0) / 40.0,
            (q85 - 300.0) / 45.0,
            (np.nan_to_num(mid_ref, nan=120.0) - 300.0) / 70.0,
        ])
        p_gen = 0.6 * bundle["meta_lr"].predict_proba(mx)[:, 1] + 0.4 * p_hr
    else:
        p_gen = 0.65 * p_hr + 0.35 * p_q_exc

    p_sen = 0.45 * p_cb_sens + 0.35 * p_q85_exc + 0.20 * p_gen
    p01 = np.maximum(p_mc[:, :2], 1e-6)
    p01 /= p01.sum(axis=1, keepdims=True)
    return {
        "r_pred": r_pred,
        "stack_X": stack_X,
        "q15": q15, "q50": q50, "q85": q85,
        "p_hr": p_hr, "p_mc": p_mc, "p_q_exc": p_q_exc, "p_q85_exc": p_q85_exc,
        "p_cb_sens": p_cb_sens, "p_gen": p_gen, "p_sen": p_sen,
        "probs_gen": np.column_stack([p01[:, 0] * (1.0 - p_gen), p01[:, 1] * (1.0 - p_gen), p_gen]),
        "probs_sen": np.column_stack([p01[:, 0] * (1.0 - p_sen), p01[:, 1] * (1.0 - p_sen), p_sen]),
    }


def _eval_split(sub_df: pd.DataFrame, pred: Dict[str, Any], t_gen: float, t_sen: float, q90_w: float) -> Dict[str, Any]:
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
            "threshold": round(float(t_gen), 2),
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
            "threshold": round(float(t_sen), 2),
            "accuracy": cm_sen["accuracy"],
            "hr_precision": cm_sen["high_risk_precision"],
            "hr_recall": cm_sen["high_risk_recall"],
            "hr_f1": cm_sen["high_risk_f1"],
            "safe_mod_fpr": cm_sen["high_risk_fpr_safe_mod"],
            "confusion_matrix": cm_sen["confusion_matrix"],
        },
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df35_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v35_intraday12_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)
    b34 = joblib.load(PROJECT_ROOT / "reports" / "v34_opt" / "v34_0600_bundle.joblib")
    b33_23 = joblib.load(PROJECT_ROOT / "reports" / "v33_opt" / "v33_2300_bundle.joblib")
    priors = b34["priors"]

    dt = pd.to_datetime(df35_raw["Date"])
    in_24 = dt.dt.year == 2024
    m_tr = df35_raw["Date"] <= "2023-12-23"
    m_vo = in_24 & dt.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt.dt.day <= 23)
    m_vc = in_24 & (~m_vo) & (df35_raw["Date"] <= "2024-12-30")
    m_t25 = (df35_raw["Date"] >= "2025-01-01") & (df35_raw["Date"] <= "2025-12-31")
    m_t_all = df35_raw["Date"] >= "2025-01-01"
    m_sep_nov = (df35_raw["Target_Date_h1"] >= "2026-09-01") & (df35_raw["Target_Date_h1"] <= "2026-11-08")

    df35_fe = add_classification_features_df(df35_raw, priors)
    city_hr_priors = df35_fe.loc[m_tr].groupby("City")["Tomorrow_Risk_Tier"].apply(lambda s: float((s == 2).mean())).to_dict()
    df35_fe = _add_v35_regime_features(df35_fe, city_hr_priors)

    df_tr = df35_fe[m_tr].reset_index(drop=True)
    df_vo = df35_fe[m_vo].reset_index(drop=True)
    df_vc = df35_fe[m_vc].reset_index(drop=True)
    df_t25 = df35_fe[m_t25].reset_index(drop=True)
    df_t_all = df35_fe[m_t_all].reset_index(drop=True)
    df_sep_nov = df35_fe[m_sep_nov].reset_index(drop=True)

    y_tr_reg = df_tr["Tomorrow_AQI"].to_numpy(dtype=float)
    y_vo_reg = df_vo["Tomorrow_AQI"].to_numpy(dtype=float)
    y_vc_reg = df_vc["Tomorrow_AQI"].to_numpy(dtype=float)
    y_tr_cls = df_tr["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_tr_hr = (y_tr_cls == 2).astype(int)
    y_vo_hr = (df_vo["Tomorrow_Risk_Tier"].astype(int).to_numpy() == 2).astype(int)
    y_vc_hr = (df_vc["Tomorrow_Risk_Tier"].astype(int).to_numpy() == 2).astype(int)

    tr_yr = pd.to_datetime(df_tr["Date"]).dt.year.to_numpy()
    w_rec = np.where(tr_yr >= 2022, 1.45, np.where(tr_yr >= 2019, 1.0, 0.50))
    tr_aqi = pd.to_numeric(df_tr["AQI"], errors="coerce").fillna(100.0).to_numpy()
    tr_morn = pd.to_numeric(df_tr["morn_AQI_04_05"], errors="coerce").fillna(100.0).to_numpy()

    # =========================================================================
    # PART A: V3.5 06:00 IST Uncertainty & Regional Hazard Calibrator
    # =========================================================================
    print("=== Step 3A: Training V3.5 06:00 Regional/ExtraTrees Hazard Specialists (Train<=2023) ===", flush=True)
    feats_reg_aware = list(dict.fromkeys(list(b34["feats"]) + ["v35_basin_id", "v35_is_apr_sep", "v35_city_hr_prior", "v35_morn_x_winter"]))
    assert not any(c.startswith(("Tomorrow_", "Target_")) for c in feats_reg_aware)

    # Upweight borderline [210..360] events and summer/industrial transition spikes strictly in Train
    tr_mo = pd.to_datetime(df_tr["Target_Date_h1"]).dt.month
    w_reg_hr = w_rec * np.where((tr_morn >= 210.0) & (tr_morn <= 390.0), 1.75, 1.0) * np.where(tr_mo.isin([4, 5, 6, 10]), 1.35, 1.0)
    m_cb_reg_aware = CatBoostClassifier(
        iterations=750, depth=6, learning_rate=0.03, l2_leaf_reg=6.5, random_seed=3501, verbose=0, thread_count=4
    ).fit(df_tr[feats_reg_aware], y_tr_hr, sample_weight=w_reg_hr)

    train_medians = df_tr[feats_reg_aware].median(numeric_only=True).to_dict()
    X_tr_imp = df_tr[feats_reg_aware].fillna(pd.Series(train_medians))
    m_et_hr = ExtraTreesClassifier(
        n_estimators=220, max_depth=18, min_samples_leaf=8, class_weight="balanced_subsample", n_jobs=4, random_state=3502
    ).fit(X_tr_imp, y_tr_hr)

    vo_34 = predict_v34_morning_bundle(b34, df_vo)
    vo_ra = m_cb_reg_aware.predict_proba(df_vo[feats_reg_aware])[:, 1]
    vo_et = m_et_hr.predict_proba(df_vo[feats_reg_aware].fillna(pd.Series(train_medians)))[:, 1]
    mx_vo = _v35_0600_meta_matrix(vo_34, vo_ra, vo_et, df_vo)
    meta35_lr = LogisticRegression(C=0.20, max_iter=500, random_state=35).fit(mx_vo, y_vo_hr)

    bundle_06_v35: Dict[str, Any] = {
        "version": "v3.5",
        "service_tag": "06:00_IST_same_day",
        "base_v34_bundle": b34,
        "feats": feats_reg_aware,
        "reg_aware_feats": feats_reg_aware,
        "city_hr_priors": city_hr_priors,
        "train_medians": train_medians,
        "m_cb_reg_aware": m_cb_reg_aware,
        "m_et_hr": m_et_hr,
        "meta35_lr": meta35_lr,
        "meta35_alpha": 0.50,
    }

    # Select alpha on Val-Cal-Ext PR-AUC before threshold search (ZERO Test contact!)
    best_a35, best_ap35 = 0.0, -1.0
    vc_34 = predict_v34_morning_bundle(b34, df_vc)
    vc_ra = m_cb_reg_aware.predict_proba(df_vc[feats_reg_aware])[:, 1]
    vc_et = m_et_hr.predict_proba(df_vc[feats_reg_aware].fillna(pd.Series(train_medians)))[:, 1]
    mx_vc = _v35_0600_meta_matrix(vc_34, vc_ra, vc_et, df_vc)
    vc_meta35 = meta35_lr.predict_proba(mx_vc)[:, 1]
    for alpha in [0.0, 0.25, 0.40, 0.55, 0.70, 0.85, 1.0]:
        p_try = alpha * vc_meta35 + (1.0 - alpha) * vc_34["p_gen"]
        ap = float(average_precision_score(y_vc_hr, p_try))
        if ap > best_ap35:
            best_ap35, best_a35 = ap, float(alpha)
    bundle_06_v35["meta35_alpha"] = best_a35

    vc_35 = predict_v35_morning_bundle(bundle_06_v35, df_vc)
    # Threshold search strictly on Val-Cal-Ext (2024): max Recall s.t. Val Prec >= 85.0%
    p_vc_g = vc_35["p_gen"]
    t_gen_850, r_gen_850 = 0.50, -1.0
    t_gen_845, r_gen_845 = 0.46, -1.0
    for t in np.round(np.arange(0.20, 0.75, 0.01), 2):
        pr = float(precision_score(y_vc_hr, (p_vc_g >= t).astype(int), zero_division=0))
        rc = float(recall_score(y_vc_hr, (p_vc_g >= t).astype(int), zero_division=0))
        if pr >= 0.850 and rc > r_gen_850:
            r_gen_850, t_gen_850 = rc, float(t)
        if pr >= 0.845 and rc > r_gen_845:
            r_gen_845, t_gen_845 = rc, float(t)

    # Uncertainty-Aware Sensitive Threshold strictly on Val-Cal-Ext targeting >= 96.5% Val Recall!
    p_vc_s = vc_35["p_sen"]
    t_sen_v35, p_sen_best = 0.05, -1.0
    for t in np.round(np.arange(0.02, 0.45, 0.005), 3):
        pred_s = (p_vc_s >= t).astype(int)
        rc = float(recall_score(y_vc_hr, pred_s, zero_division=0))
        pr = float(precision_score(y_vc_hr, pred_s, zero_division=0))
        if rc >= 0.965 and pr > p_sen_best:
            p_sen_best, t_sen_v35 = pr, float(t)
    if p_sen_best < 0:
        t_sen_v35 = 0.04

    bundle_06_v35["t_general"] = float(t_gen_845)
    bundle_06_v35["t_general_val_prec850"] = float(t_gen_850)
    bundle_06_v35["t_sensitive"] = float(t_sen_v35)
    bundle_06_v35["conformal_q90_width"] = float(b34["conformal_q90_width"])
    joblib.dump(bundle_06_v35, OUT_DIR / "v35_0600_bundle.joblib")

    # =========================================================================
    # PART B: Optional V3.5 Intraday 12:00 IST Forecast Update Service
    # =========================================================================
    print("=== Step 3B: Training Separate V3.5 Intraday 12:00 IST Service (06-11h features) ===", flush=True)
    feats_12 = list(dict.fromkeys(list(b34["feats"]) + [c for c in V35_INTRADAY_COLS if c in df35_fe.columns]))
    assert not any(c.startswith(("Tomorrow_", "Target_")) for c in feats_12)

    reg12_hgb = HistGradientBoostingRegressor(max_iter=550, learning_rate=0.025, max_leaf_nodes=63, min_samples_leaf=30, l2_regularization=3.0, random_state=42).fit(df_tr[feats_12], y_tr_reg, sample_weight=w_rec)
    reg12_cb = CatBoostRegressor(iterations=1000, depth=7, learning_rate=0.04, l2_leaf_reg=5.0, random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats_12], y_tr_reg, sample_weight=w_rec)
    q12_15 = HistGradientBoostingRegressor(loss="quantile", quantile=0.15, max_iter=350, learning_rate=0.035, max_leaf_nodes=48, min_samples_leaf=45, random_state=42).fit(df_tr[feats_12], y_tr_reg, sample_weight=w_rec)
    q12_50 = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, max_iter=350, learning_rate=0.035, max_leaf_nodes=48, min_samples_leaf=45, random_state=42).fit(df_tr[feats_12], y_tr_reg, sample_weight=w_rec)
    q12_85 = HistGradientBoostingRegressor(loss="quantile", quantile=0.85, max_iter=350, learning_rate=0.035, max_leaf_nodes=48, min_samples_leaf=45, random_state=42).fit(df_tr[feats_12], y_tr_reg, sample_weight=w_rec)

    tr_midref = pd.to_numeric(df_tr["mid_AQI_10_11"], errors="coerce").to_numpy()
    m_res12 = np.isfinite(tr_midref)
    res12_hgb = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.025, max_leaf_nodes=50, min_samples_leaf=35, l2_regularization=4.0, random_state=242).fit(df_tr.loc[m_res12, feats_12], y_tr_reg[m_res12] - tr_midref[m_res12], sample_weight=w_rec[m_res12])

    w12_bw = w_rec * np.where((tr_aqi >= 170.0) | (np.nan_to_num(tr_midref, nan=0.0) >= 180.0), 1.65, 1.0)
    m12_hgb_bw = HistGradientBoostingClassifier(learning_rate=0.02, max_leaf_nodes=48, min_samples_leaf=50, l2_regularization=8.0, max_iter=400, early_stopping=True, n_iter_no_change=25, random_state=42).fit(df_tr[feats_12], y_tr_hr, sample_weight=w12_bw)
    m12_cb_hr = CatBoostClassifier(iterations=750, depth=5, learning_rate=0.03, l2_leaf_reg=6.5, random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats_12], y_tr_hr, sample_weight=w_rec)
    m12_cb_mc = CatBoostClassifier(iterations=750, depth=5, learning_rate=0.03, l2_leaf_reg=6.5, random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats_12], y_tr_cls, sample_weight=w_rec)
    m12_cb_sens = CatBoostClassifier(iterations=750, depth=5, learning_rate=0.035, l2_leaf_reg=6.0, class_weights=[1.0, 1.3, 5.5], random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats_12], y_tr_cls, sample_weight=w_rec)

    bundle_12: Dict[str, Any] = {
        "version": "v3.5",
        "service_tag": "12:00_IST_intraday",
        "feats": feats_12,
        "priors": priors,
        "reg_hgb": reg12_hgb, "reg_cb": reg12_cb, "res_hgb": res12_hgb,
        "reg_q15": q12_15, "reg_q50": q12_50, "reg_q85": q12_85,
        "m_hgb_bw": m12_hgb_bw, "m_cb_hr": m12_cb_hr, "m_cb_mc": m12_cb_mc, "m_cb_sens": m12_cb_sens,
        "reg_stack_ridge": None, "meta_lr": None,
    }
    vo12 = predict_v35_intraday_bundle(bundle_12, df_vo)
    bundle_12["reg_stack_ridge"] = Ridge(alpha=300.0, positive=True, fit_intercept=True).fit(vo12["stack_X"], y_vo_reg)
    vo12_s = predict_v35_intraday_bundle(bundle_12, df_vo)
    mx12_vo = np.column_stack([
        logit(np.clip(vo12_s["p_hr"], 1e-4, 1 - 1e-4)),
        logit(np.clip(vo12_s["p_mc"][:, 2], 1e-4, 1 - 1e-4)),
        logit(np.clip(vo12_s["p_q_exc"], 1e-4, 1 - 1e-4)),
        (vo12_s["r_pred"] - 300.0) / 40.0,
        (vo12_s["q85"] - 300.0) / 45.0,
        (np.nan_to_num(pd.to_numeric(df_vo["mid_AQI_10_11"], errors="coerce").to_numpy(), nan=120.0) - 300.0) / 70.0,
    ])
    bundle_12["meta_lr"] = LogisticRegression(C=0.25, max_iter=500, random_state=42).fit(mx12_vo, y_vo_hr)

    vc12 = predict_v35_intraday_bundle(bundle_12, df_vc)
    res12_vc = np.abs(y_vc_reg - vc12["r_pred"])
    q90_12 = float(np.quantile(res12_vc, min(1.0, 0.90 * (len(res12_vc) + 1.0) / len(res12_vc))))
    bundle_12["conformal_q90_width"] = round(q90_12, 2)

    t12_gen, r12_best = 0.45, -1.0
    t12_f1_best, f1_12_max = 0.45, -1.0
    for t in np.round(np.arange(0.15, 0.75, 0.01), 2):
        pr = float(precision_score(y_vc_hr, (vc12["p_gen"] >= t).astype(int), zero_division=0))
        rc = float(recall_score(y_vc_hr, (vc12["p_gen"] >= t).astype(int), zero_division=0))
        f1v = float(f1_score(y_vc_hr, (vc12["p_gen"] >= t).astype(int), zero_division=0))
        if f1v > f1_12_max:
            f1_12_max, t12_f1_best = f1v, float(t)
        if pr >= 0.865 and rc > r12_best:
            r12_best, t12_gen = rc, float(t)
    t12_sen, p12_sen = 0.08, -1.0
    for t in np.round(np.arange(0.02, 0.45, 0.01), 2):
        rc = float(recall_score(y_vc_hr, (vc12["p_sen"] >= t).astype(int), zero_division=0))
        pr = float(precision_score(y_vc_hr, (vc12["p_sen"] >= t).astype(int), zero_division=0))
        if rc >= 0.965 and pr > p12_sen:
            p12_sen, t12_sen = pr, float(t)
    bundle_12["t_general"] = float(t12_gen)
    bundle_12["t_general_f1_opt"] = float(t12_f1_best)
    bundle_12["t_sensitive"] = float(t12_sen)
    joblib.dump(bundle_12, OUT_DIR / "v35_1200_intraday_bundle.joblib")

    # =========================================================================
    # PART C: Comprehensive Frozen Comparison (23:00 vs 06:00 V3.4/V3.5 vs 12:00 Intraday)
    # =========================================================================
    splits = [
        ("val_cal_ext_2024", df_vc),
        ("test_2025_complete", df_t25),
        ("test_all_2025_2026", df_t_all),
        ("sep_nov_2026", df_sep_nov),
    ]
    report: Dict[str, Any] = {
        "elapsed_sec": round(time.time() - t0, 2),
        "v35_0600_params": {
            "meta35_alpha": best_a35,
            "t_general_val_prec845": bundle_06_v35["t_general"],
            "t_general_val_prec850": bundle_06_v35["t_general_val_prec850"],
            "t_sensitive_val_rec965": bundle_06_v35["t_sensitive"],
        },
        "v35_1200_intraday_params": {
            "n_feats": len(feats_12),
            "t_general_val_prec865": bundle_12["t_general"],
            "t_general_f1_opt": bundle_12["t_general_f1_opt"],
            "t_sensitive_val_rec965": bundle_12["t_sensitive"],
            "conformal_q90_width": bundle_12["conformal_q90_width"],
        },
        "splits": {},
        "bootstrap_0600_v35_vs_v34": {},
        "bootstrap_1200_vs_0600_v34": {},
    }

    for sname, sdf in splits:
        p23 = predict_v33_bundle(b33_23, sdf)
        p34 = predict_v34_morning_bundle(b34, sdf)
        p35 = predict_v35_morning_bundle(bundle_06_v35, sdf)
        p12 = predict_v35_intraday_bundle(bundle_12, sdf)

        res23 = _eval_split(sdf, p23, float(b33_23["t_general"]), float(b33_23["t_sensitive"]), float(b33_23["conformal_q90_width"]))
        res34_46 = _eval_split(sdf, p34, 0.46, float(b34["t_sensitive"]), float(b34["conformal_q90_width"]))
        res34_49 = _eval_split(sdf, p34, 0.49, float(b34["t_sensitive"]), float(b34["conformal_q90_width"]))
        res35_45 = _eval_split(sdf, p35, bundle_06_v35["t_general"], bundle_06_v35["t_sensitive"], bundle_06_v35["conformal_q90_width"])
        res35_50 = _eval_split(sdf, p35, bundle_06_v35["t_general_val_prec850"], bundle_06_v35["t_sensitive"], bundle_06_v35["conformal_q90_width"])
        res12 = _eval_split(sdf, p12, bundle_12["t_general"], bundle_12["t_sensitive"], q90_12)

        report["splits"][sname] = {
            "V3.3_2300_NextDay_preserved": res23,
            "V3.4_0600_Morning_t046_preserved": res34_46,
            "V3.4_0600_Morning_t049_preserved": res34_49,
            "V3.5_0600_Morning_UncReg_p845": res35_45,
            "V3.5_0600_Morning_UncReg_p850": res35_50,
            "V3.5_1200_Intraday_Optional": res12,
        }
        if sname in ("test_2025_complete", "test_all_2025_2026"):
            report["bootstrap_0600_v35_vs_v34"][sname] = block_bootstrap_paired(
                sdf["Date"].to_numpy(),
                sdf["Tomorrow_AQI"].to_numpy(dtype=float),
                sdf["Tomorrow_Risk_Tier"].astype(int).to_numpy(),
                p35["p_gen"], bundle_06_v35["t_general"], p35["r_pred"],
                p34["p_gen"], 0.46, p34["r_pred"],
                block_len=7, n_boot=400, seed=42,
            )
            report["bootstrap_1200_vs_0600_v34"][sname] = block_bootstrap_paired(
                sdf["Date"].to_numpy(),
                sdf["Tomorrow_AQI"].to_numpy(dtype=float),
                sdf["Tomorrow_Risk_Tier"].astype(int).to_numpy(),
                p12["p_gen"], bundle_12["t_general"], p12["r_pred"],
                p34["p_gen"], 0.46, p34["r_pred"],
                block_len=7, n_boot=400, seed=42,
            )

    (OUT_DIR / "v35_hazard_and_intraday_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'v35_hazard_and_intraday_report.json'} in {round(time.time()-t0,1)}s!", flush=True)
    for sp in ("val_cal_ext_2024", "test_2025_complete", "test_all_2025_2026", "sep_nov_2026"):
        s = report["splits"][sp]
        r34, r35, r12 = s["V3.4_0600_Morning_t046_preserved"], s["V3.5_0600_Morning_UncReg_p845"], s["V3.5_1200_Intraday_Optional"]
        print(
            f"[{sp}]\n"
            f"  V3.4 06:00 (t=0.46):  R2={r34['r2']:.4f} Acc={r34['general']['accuracy']:.2f}% Prec={r34['general']['hr_precision']:.2f}% Rec={r34['general']['hr_recall']:.2f}% F1={r34['general']['hr_f1']:.2f}% PRAUC={r34['general']['pr_auc']:.4f} SensR={r34['sensitive']['hr_recall']:.2f}%\n"
            f"  V3.5 06:00 (Reg/Unc): R2={r35['r2']:.4f} Acc={r35['general']['accuracy']:.2f}% Prec={r35['general']['hr_precision']:.2f}% Rec={r35['general']['hr_recall']:.2f}% F1={r35['general']['hr_f1']:.2f}% PRAUC={r35['general']['pr_auc']:.4f} SensR={r35['sensitive']['hr_recall']:.2f}%\n"
            f"  V3.5 12:00 Intraday:  R2={r12['r2']:.4f} Acc={r12['general']['accuracy']:.2f}% Prec={r12['general']['hr_precision']:.2f}% Rec={r12['general']['hr_recall']:.2f}% F1={r12['general']['hr_f1']:.2f}% PRAUC={r12['general']['pr_auc']:.4f} SensR={r12['sensitive']['hr_recall']:.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
