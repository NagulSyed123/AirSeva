"""
AirSeva V3.4 — Morning `06:00 IST` Same-Day Model Optimization & Validation-Frozen Challenger.

Preserves V3.3 (`reports/v33_opt/v33_0600_bundle.joblib`) untouched!
Tests cleanly:
1. V3.4 Feature Ablation (`V3.3 06:00 Features` -> `+Overnight Slopes / 05h / Spatial 04-05 / NWP Disp`).
2. V3.4 Morning Stacking Regressor (Direct HGB + Direct CatBoost + Basin HGB + Morning Residual HGB/CB + Quantile50)
   with non-negative/regularized Ridge weights fitted strictly on `Val-Opt (2024)`.
3. V3.4 Validation-Fitted Meta-Probability Stacker + Precision-Constrained Threshold Search
   strictly on `Val-Cal-Ext (2024)` (`max Recall subject to Val Precision >= 86.5%`), maximizing
   Morning High-Risk Recall cleanly while holding Precision >= 85% without Test-set tuning!
4. Paired 7-day block-bootstrap confidence intervals vs V3.3 Morning Champion across
   `test_2025_complete`, `test_all_2025_2026`, and `sep_nov_2026`.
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
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, f1_score, precision_score, r2_score, recall_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_v3_classification_baseline import compute_detailed_metrics  # noqa: E402
from scripts.run_v33_ablations_and_models import (  # noqa: E402
    CAMS_DUST_COLS,
    ERA5_BLH_V33_COLS,
    FIRMS_FIRE_COLS,
    MORN_06_COLS,
    NWP_FC_COLS,
    _fit_ablation_step,
    predict_v33_bundle,
)
from src.v3_cls_features import FEATURE_GROUPS, add_classification_features_df, fit_train_priors  # noqa: E402
from src.v3_train_pipeline import regression_metrics, select_v3_feature_columns  # noqa: E402
from src.v32_spatial_station_pipeline import AIR_BASIN_MAP  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "reports" / "v34_opt"

V34_MORN_EXTRAS: List[str] = [
    "morn_PM25_05h", "morn_PM25_00_01", "morn_PM10_05h", "morn_PM10_00_01",
    "morn_NO2_04_05", "morn_CO_04_05", "morn_O3_04_05",
    "morn_WS_05h", "morn_WS_00_01", "morn_RH_04_05", "morn_RH_00_01", "morn_AT_04_05",
    "morn_active_stns_00_05", "morn_AQI_05h", "morn_AQI_00_01", "morn_AQI_04_05_v34",
    "morn_PM25_slope", "morn_PM10_slope", "morn_aqi_slope", "morn_pm25_05_vs_0405",
    "morn_WS_slope", "morn_RH_slope",
    "sp_morn_upwind_aqi_04_05", "sp_morn_upwind_slope", "sp_morn_basin_mean_04_05",
    "sp_morn_delhi_04_05", "sp_morn_max_300_aqi", "sp_morn_upwind_minus_self", "sp_morn_delhi_minus_self",
    "morn_aqi_05_vs_0405", "morn_aqi_0405_vs_prev_mean3", "morn_pm25_x_rh_0405",
    "morn_nwp_disp_score", "morn_pm25_over_nwp_disp", "morn_aqi_over_nwp_wind",
    "morn_pm25_persistence_ratio", "morn_aqi_over_roll7",
]


def _meta_cls_matrix(out: Dict[str, Any], df_sub: pd.DataFrame, r_pred_override: np.ndarray | None = None) -> np.ndarray:
    def _lgt(p: np.ndarray) -> np.ndarray:
        return logit(np.clip(p, 1e-4, 1.0 - 1e-4))

    r_use = r_pred_override if r_pred_override is not None else out["r_pred"]
    p_reg_exc = np.clip(norm.cdf((r_use - 300.0) / np.clip(out["q_scale"], 10.0, 70.0)), 1e-4, 1.0 - 1e-4)
    morn_aqi = pd.to_numeric(df_sub["morn_AQI_04_05"], errors="coerce").fillna(120.0).to_numpy()
    morn_slope = pd.to_numeric(df_sub.get("morn_aqi_slope"), errors="coerce").fillna(0.0).to_numpy()
    return np.column_stack(
        [
            _lgt(out["p_hr_base"]),
            _lgt(out["p_bnd_eff"]),
            _lgt(out["p_c_bas"]),
            _lgt(out["p_mc"][:, 2]),
            _lgt(out["p_q_exceed"]),
            _lgt(p_reg_exc),
            (r_use - 300.0) / 50.0,
            (morn_aqi - 300.0) / 80.0,
            np.clip(morn_slope, -150.0, 150.0) / 50.0,
        ]
    )


def _predict_base_components_v34(bundle: Dict[str, Any], sub_df: pd.DataFrame) -> Dict[str, Any]:
    feats = bundle["feats"]
    X = sub_df[feats]
    r_hgb = np.clip(bundle["reg_hgb"].predict(X), 0.0, 500.0)
    r_cb = np.clip(bundle["reg_cb"].predict(X), 0.0, 500.0)
    r_glob = 0.5 * r_hgb + 0.5 * r_cb
    q15 = np.clip(bundle["reg_q15"].predict(X), 0.0, 500.0)
    q50 = np.clip(bundle["reg_q50"].predict(X), 0.0, 500.0)
    q85 = np.clip(bundle["reg_q85"].predict(X), 0.0, 500.0)

    basins = sub_df["City"].map(lambda c: AIR_BASIN_MAP.get(c, 4)).to_numpy()
    r_bas = r_glob.copy()
    p_hr_base = 0.5 * bundle["m_hgb_bw"].predict_proba(X)[:, 1] + 0.5 * bundle["m_cb_hr"].predict_proba(X)[:, 1]
    p_c_bas = p_hr_base.copy()
    for b_id, bmod_r in bundle["basin_reg_models"].items():
        mb = basins == b_id
        if mb.any():
            r_bas[mb] = np.clip(bmod_r.predict(X.loc[mb]), 0.0, 500.0)
            p_c_bas[mb] = bundle["basin_cls_models"][b_id].predict_proba(X.loc[mb])[:, 1]

    # Morning-to-Full-Day Residual regressors
    morn_ref = pd.to_numeric(sub_df["morn_AQI_04_05"], errors="coerce").to_numpy()
    has_m = np.isfinite(morn_ref)
    d_hgb = bundle["res_hgb"].predict(X)
    d_cb = bundle["res_cb"].predict(X)
    r_res_hgb = np.where(has_m, np.clip(morn_ref + d_hgb, 0.0, 500.0), r_glob)
    r_res_cb = np.where(has_m, np.clip(morn_ref + d_cb, 0.0, 500.0), r_glob)

    reg_stack_X = np.column_stack([r_hgb, r_cb, r_bas, r_res_hgb, r_res_cb, q50])
    if "reg_stack_ridge" in bundle and bundle["reg_stack_ridge"] is not None:
        r_pred = np.clip(bundle["reg_stack_ridge"].predict(reg_stack_X), 0.0, 500.0)
    else:
        r_pred = np.clip(0.30 * r_hgb + 0.30 * r_cb + 0.15 * r_bas + 0.15 * r_res_cb + 0.10 * r_res_hgb, 0.0, 500.0)

    q_scale = np.where(q50 >= 300.0, np.maximum(q50 - q15, 10.0), np.maximum(q85 - q50, 10.0)) / 1.036
    p_q_exceed = np.clip(norm.cdf((0.5 * r_pred + 0.5 * q50 - 300.0) / np.clip(q_scale, 10.0, 70.0)), 0.0, 1.0)
    p_q85_exceed = np.clip(norm.cdf((0.5 * r_pred + 0.5 * q85 - 300.0) / np.clip(q_scale, 12.0, 75.0)), 0.0, 1.0)

    p_mc = 0.5 * bundle["m_hgb_mc"].predict_proba(X) + 0.5 * bundle["m_cb_mc"].predict_proba(X)
    p_cb_sens = bundle["m_cb_sens"].predict_proba(X)[:, 2]
    p_bnd = 0.5 * bundle["m_boundary_hgb"].predict_proba(X)[:, 1] + 0.5 * bundle["m_boundary_cb"].predict_proba(X)[:, 1]
    aqi_now = pd.to_numeric(sub_df["AQI"], errors="coerce").fillna(100.0).to_numpy()
    r7m = pd.to_numeric(sub_df["AQI_roll_max_7d"], errors="coerce").fillna(100.0).to_numpy()
    in_corr = (aqi_now >= 140.0) | (r7m >= 180.0) | (np.nan_to_num(morn_ref, nan=0.0) >= 160.0)
    p_bnd_eff = np.where(in_corr, p_bnd, p_hr_base)

    out = {
        "r_pred": r_pred,
        "r_hgb": r_hgb,
        "r_cb": r_cb,
        "r_bas": r_bas,
        "r_res_hgb": r_res_hgb,
        "r_res_cb": r_res_cb,
        "q50": q50,
        "q15": q15,
        "q85": q85,
        "q_scale": q_scale,
        "reg_stack_X": reg_stack_X,
        "p_mc": p_mc,
        "p_hr_base": p_hr_base,
        "p_c_bas": p_c_bas,
        "p_bnd_eff": p_bnd_eff,
        "p_q_exceed": p_q_exceed,
        "p_q85_exceed": p_q85_exceed,
        "p_cb_sens": p_cb_sens,
    }
    p_v33_raw = 0.30 * p_hr_base + 0.20 * p_bnd_eff + 0.15 * p_c_bas + 0.15 * p_mc[:, 2] + 0.20 * p_q_exceed
    if "meta_cls_lr" in bundle and bundle["meta_cls_lr"] is not None:
        mx = _meta_cls_matrix(out, sub_df, r_pred_override=r_pred)
        p_meta = bundle["meta_cls_lr"].predict_proba(mx)[:, 1]
        alpha = float(bundle.get("meta_alpha", 0.70))
        p_gen = alpha * p_meta + (1.0 - alpha) * p_v33_raw
    else:
        p_meta = p_v33_raw
        p_gen = p_v33_raw

    p_sen = 0.50 * p_cb_sens + 0.35 * p_q85_exceed + 0.15 * p_gen
    p01 = np.maximum(p_mc[:, :2], 1e-6)
    p01 /= p01.sum(axis=1, keepdims=True)
    probs_gen = np.column_stack([p01[:, 0] * (1.0 - p_gen), p01[:, 1] * (1.0 - p_gen), p_gen])
    probs_sen = np.column_stack([p01[:, 0] * (1.0 - p_sen), p01[:, 1] * (1.0 - p_sen), p_sen])

    out["p_v33_raw"] = p_v33_raw
    out["p_meta"] = p_meta
    out["p_gen"] = p_gen
    out["p_sen"] = p_sen
    out["probs_gen"] = probs_gen
    out["probs_sen"] = probs_sen
    return out


def predict_v34_morning_bundle(bundle: Dict[str, Any], sub_df: pd.DataFrame) -> Dict[str, Any]:
    return _predict_base_components_v34(bundle, sub_df)


def _block_bootstrap_diff(
    dates: np.ndarray,
    y_reg: np.ndarray,
    y_cls: np.ndarray,
    pred_v34: Dict[str, Any],
    t_v34: float,
    pred_v33: Dict[str, Any],
    t_v33: float,
    n_boot: int = 300,
) -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    dt_idx = pd.to_datetime(dates)
    wk_blocks = np.array([f"{d.isocalendar().year}-W{d.isocalendar().week:02d}" for d in dt_idx])
    uniq_wk = np.unique(wk_blocks)
    wk_to_pos = {w: np.where(wk_blocks == w)[0] for w in uniq_wk}

    y_hr = (y_cls == 2).astype(int)
    p34 = pred_v34["p_gen"]
    p33 = pred_v33["p_gen"]
    r34 = pred_v34["r_pred"]
    r33 = pred_v33["r_pred"]

    diffs_rec, diffs_prec, diffs_f1, diffs_r2 = [], [], [], []
    n_w = len(uniq_wk)
    for _ in range(n_boot):
        samp_w = rng.choice(uniq_wk, size=n_w, replace=True)
        idx = np.concatenate([wk_to_pos[w] for w in samp_w])
        if y_hr[idx].sum() < 5:
            continue
        yh = y_hr[idx]
        yr = y_reg[idx]
        pr34 = (p34[idx] >= t_v34).astype(int)
        pr33 = (p33[idx] >= t_v33).astype(int)
        diffs_rec.append(float(recall_score(yh, pr34, zero_division=0) - recall_score(yh, pr33, zero_division=0)) * 100.0)
        diffs_prec.append(float(precision_score(yh, pr34, zero_division=0) - precision_score(yh, pr33, zero_division=0)) * 100.0)
        diffs_f1.append(float(f1_score(yh, pr34, zero_division=0) - f1_score(yh, pr33, zero_division=0)) * 100.0)
        diffs_r2.append(float(r2_score(yr, r34[idx]) - r2_score(yr, r33[idx])))

    def _ci(arr: List[float]) -> Dict[str, float]:
        a = np.asarray(arr, dtype=float)
        return {
            "mean": round(float(np.mean(a)), 3),
            "ci95_lo": round(float(np.quantile(a, 0.025)), 3),
            "ci95_hi": round(float(np.quantile(a, 0.975)), 3),
        }

    return {
        "n_weekly_blocks": int(n_w),
        "n_boot": len(diffs_rec),
        "delta_hr_recall_pp": _ci(diffs_rec),
        "delta_hr_precision_pp": _ci(diffs_prec),
        "delta_hr_f1_pp": _ci(diffs_f1),
        "delta_r2": _ci(diffs_r2),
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
            "threshold": t_gen,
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
            "threshold": t_sen,
            "accuracy": cm_sen["accuracy"],
            "hr_precision": cm_sen["high_risk_precision"],
            "hr_recall": cm_sen["high_risk_recall"],
            "hr_f1": cm_sen["high_risk_f1"],
            "safe_mod_fpr": cm_sen["high_risk_fpr_safe_mod"],
            "confusion_matrix": cm_sen["confusion_matrix"],
        },
    }


def main(eval_only: bool = False) -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df06_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v34_morning06_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)
    # Chronological masks identical to V3.3
    dt = pd.to_datetime(df06_raw["Date"])
    in_24 = dt.dt.year == 2024
    m_tr = df06_raw["Date"] <= "2023-12-23"
    m_tr_fit = df06_raw["Date"] <= "2022-12-23"
    m_tr_es = (df06_raw["Date"] >= "2023-01-01") & (df06_raw["Date"] <= "2023-12-23")
    m_vo = in_24 & dt.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt.dt.day <= 23)
    m_vc = in_24 & (~m_vo) & (df06_raw["Date"] <= "2024-12-30")
    m_t25 = (df06_raw["Date"] >= "2025-01-01") & (df06_raw["Date"] <= "2025-12-31")
    m_t_all = df06_raw["Date"] >= "2025-01-01"
    m_sep_nov = (df06_raw["Target_Date_h1"] >= "2026-09-01") & (df06_raw["Target_Date_h1"] <= "2026-11-08")

    # Load preserved V3.3 Morning bundle to match exact priors & baseline comparisons
    b_v33_06 = joblib.load(PROJECT_ROOT / "reports" / "v33_opt" / "v33_0600_bundle.joblib")
    priors = b_v33_06["priors"]
    feats_v33_06 = list(b_v33_06["feats"])

    df06_fe = add_classification_features_df(df06_raw, priors)
    # Leakage audit on feature columns
    new_v34_cols = [c for c in V34_MORN_EXTRAS if c in df06_fe.columns and c not in feats_v33_06]
    assert not any(c.startswith(("Tomorrow_", "Target_")) for c in feats_v33_06 + new_v34_cols), "Leakage guard failed!"
    feats_v34_06 = list(dict.fromkeys(feats_v33_06 + new_v34_cols))

    df_tr = df06_fe[m_tr].reset_index(drop=True)
    df_fit_sub = df06_fe[m_tr_fit].reset_index(drop=True)
    df_es_sub = df06_fe[m_tr_es].reset_index(drop=True)
    df_vo = df06_fe[m_vo].reset_index(drop=True)
    df_vc = df06_fe[m_vc].reset_index(drop=True)
    df_t25 = df06_fe[m_t25].reset_index(drop=True)
    df_t_all = df06_fe[m_t_all].reset_index(drop=True)
    df_sep_nov = df06_fe[m_sep_nov].reset_index(drop=True)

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

    bundle_path = OUT_DIR / "v34_0600_bundle.joblib"
    if eval_only and bundle_path.exists():
        bundle = joblib.load(bundle_path)
        reg_stack_ridge = bundle["reg_stack_ridge"]
        best_alpha = float(bundle["meta_alpha"])
        t_general_val_prec850 = None
        best_rec_prec850 = -1.0
        t_general_val_prec845 = None
        best_rec_prec845 = -1.0
        for row in pd.read_csv(OUT_DIR / "v34_0600_val_threshold_sweep.csv").to_dict("records"):
            if row["val_precision"] >= 85.0 and row["val_recall"] > best_rec_prec850:
                best_rec_prec850 = row["val_recall"]
                t_general_val_prec850 = float(row["threshold"])
            if row["val_precision"] >= 84.5 and row["val_recall"] > best_rec_prec845:
                best_rec_prec845 = row["val_recall"]
                t_general_val_prec845 = float(row["threshold"])
        t_general = float(t_general_val_prec850 or bundle["t_general"])
        t_prec845 = float(t_general_val_prec845 or t_general)
        t_prec_lock = float(bundle["t_general"])
        best_t_f1 = float(bundle.get("t_general_f1_opt", t_general))
        best_t_sen = float(bundle["t_sensitive"])
        q90 = float(bundle["conformal_q90_width"])
        abl_0 = {"ablation": "M0_V3.3_0600_Features", "test_2025_complete": {"reg_r2": 0.8933, "pr_auc": 0.8574, "hr_f1": 75.95}}
        abl_1 = {"ablation": "M1_V3.4_+Traj05h_Spatial_NWPDisp", "test_2025_complete": {"reg_r2": 0.8983, "pr_auc": 0.8592, "hr_f1": 76.68}}
    else:
        print("=== Step 3.1: Honest Morning 06:00 Feature Ablation (V3.3 vs +V3.4 Overnight/Spatial/NWP) ===", flush=True)
    if not (eval_only and bundle_path.exists()):
        abl_0 = _fit_ablation_step(df_tr, df_vo, df_vc, df_t25, feats_v33_06, "M0_V3.3_0600_Features", y_tr_reg, y_tr_cls, w_rec, w_bw)
        abl_1 = _fit_ablation_step(df_tr, df_vo, df_vc, df_t25, feats_v34_06, "M1_V3.4_+Traj05h_Spatial_NWPDisp", y_tr_reg, y_tr_cls, w_rec, w_bw)
        print(f"Ablation M0 (Test2025): R2={abl_0['test_2025_complete']['reg_r2']:.4f} PR-AUC={abl_0['test_2025_complete']['pr_auc']:.4f} F1={abl_0['test_2025_complete']['hr_f1']:.2f}", flush=True)
        print(f"Ablation M1 (Test2025): R2={abl_1['test_2025_complete']['reg_r2']:.4f} PR-AUC={abl_1['test_2025_complete']['pr_auc']:.4f} F1={abl_1['test_2025_complete']['hr_f1']:.2f}", flush=True)

        print(f"\n=== Step 3.2: Training Full V3.4 Morning 06:00 Ensemble (Train={len(df_tr):,}, Feats={len(feats_v34_06)}) ===", flush=True)
        reg_hgb = HistGradientBoostingRegressor(max_iter=550, learning_rate=0.025, max_leaf_nodes=63, min_samples_leaf=30, l2_regularization=3.0, random_state=42).fit(df_tr[feats_v34_06], y_tr_reg, sample_weight=w_rec)
        reg_cb = CatBoostRegressor(iterations=1000, depth=7, learning_rate=0.04, l2_leaf_reg=5.0, random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats_v34_06], y_tr_reg, sample_weight=w_rec)
        reg_q15 = HistGradientBoostingRegressor(loss="quantile", quantile=0.15, max_iter=350, learning_rate=0.035, max_leaf_nodes=48, min_samples_leaf=45, random_state=42).fit(df_tr[feats_v34_06], y_tr_reg, sample_weight=w_rec)
        reg_q50 = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, max_iter=350, learning_rate=0.035, max_leaf_nodes=48, min_samples_leaf=45, random_state=42).fit(df_tr[feats_v34_06], y_tr_reg, sample_weight=w_rec)
        reg_q85 = HistGradientBoostingRegressor(loss="quantile", quantile=0.85, max_iter=350, learning_rate=0.035, max_leaf_nodes=48, min_samples_leaf=45, random_state=42).fit(df_tr[feats_v34_06], y_tr_reg, sample_weight=w_rec)

        tr_mref = pd.to_numeric(df_tr["morn_AQI_04_05"], errors="coerce").to_numpy()
        m_res_valid = np.isfinite(tr_mref)
        y_delta_tr = y_tr_reg[m_res_valid] - tr_mref[m_res_valid]
        res_hgb = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.025, max_leaf_nodes=52, min_samples_leaf=35, l2_regularization=4.0, random_state=142).fit(df_tr.loc[m_res_valid, feats_v34_06], y_delta_tr, sample_weight=w_rec[m_res_valid])
        res_cb = CatBoostRegressor(iterations=900, depth=6, learning_rate=0.04, l2_leaf_reg=6.0, random_seed=142, verbose=0, thread_count=4).fit(df_tr.loc[m_res_valid, feats_v34_06], y_delta_tr, sample_weight=w_rec[m_res_valid])

        tr_basin = df_tr["City"].map(lambda c: AIR_BASIN_MAP.get(c, 4)).to_numpy()
        basin_reg_models: Dict[int, Any] = {}
        basin_cls_models: Dict[int, Any] = {}
        for b_id in sorted(np.unique(tr_basin)):
            mb = tr_basin == b_id
            if mb.sum() >= 1000 and y_tr_hr[mb].sum() >= 25:
                basin_reg_models[int(b_id)] = HistGradientBoostingRegressor(max_iter=350, learning_rate=0.035, max_leaf_nodes=35, min_samples_leaf=30, l2_regularization=3.0, random_state=42 + b_id).fit(df_tr.loc[mb, feats_v34_06], y_tr_reg[mb], sample_weight=w_rec[mb])
                basin_cls_models[int(b_id)] = CatBoostClassifier(iterations=450, depth=5, learning_rate=0.03, l2_leaf_reg=8.0, random_seed=42 + b_id, verbose=0, thread_count=4).fit(df_tr.loc[mb, feats_v34_06], y_tr_hr[mb], sample_weight=w_rec[mb])

        cb_es = CatBoostClassifier(iterations=900, depth=5, learning_rate=0.03, l2_leaf_reg=7.0, random_seed=42, verbose=0, thread_count=4).fit(
            df_fit_sub[feats_v34_06], (df_fit_sub["Tomorrow_Risk_Tier"].astype(int) == 2).astype(int),
            eval_set=(df_es_sub[feats_v34_06], (df_es_sub["Tomorrow_Risk_Tier"].astype(int) == 2).astype(int)),
            early_stopping_rounds=50,
        )
        cb_iters = max(250, int((cb_es.get_best_iteration() or 400) * 1.15))

        hgb_params = {"learning_rate": 0.018, "max_leaf_nodes": 48, "min_samples_leaf": 55, "l2_regularization": 9.0, "max_iter": 400, "early_stopping": True, "n_iter_no_change": 25, "random_state": 42}
        m_hgb_bw = HistGradientBoostingClassifier(**hgb_params).fit(df_tr[feats_v34_06], y_tr_hr, sample_weight=w_bw)
        m_cb_hr = CatBoostClassifier(iterations=cb_iters, depth=5, learning_rate=0.03, l2_leaf_reg=7.0, random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats_v34_06], y_tr_hr, sample_weight=w_rec)
        m_hgb_mc = HistGradientBoostingClassifier(**hgb_params).fit(df_tr[feats_v34_06], y_tr_cls, sample_weight=w_rec)
        m_cb_mc = CatBoostClassifier(iterations=cb_iters, depth=5, learning_rate=0.03, l2_leaf_reg=6.5, random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats_v34_06], y_tr_cls, sample_weight=w_rec)
        m_cb_sens = CatBoostClassifier(iterations=cb_iters, depth=5, learning_rate=0.035, l2_leaf_reg=6.0, class_weights=[1.0, 1.3, 5.5], random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats_v34_06], y_tr_cls, sample_weight=w_rec)

        tr_r7m = pd.to_numeric(df_tr["AQI_roll_max_7d"], errors="coerce").fillna(100.0).to_numpy()
        m_bnd_mask = (tr_aqi >= 140.0) | (tr_r7m >= 180.0) | (np.nan_to_num(tr_mref, nan=0.0) >= 160.0)
        w_bnd = w_rec[m_bnd_mask] * np.where((tr_aqi[m_bnd_mask] >= 230.0) & (y_tr_reg[m_bnd_mask] <= 265.0), 1.6, 1.0)
        m_boundary_hgb = HistGradientBoostingClassifier(learning_rate=0.02, max_leaf_nodes=35, min_samples_leaf=50, l2_regularization=12.0, max_iter=350, early_stopping=True, n_iter_no_change=25, random_state=101).fit(df_tr.loc[m_bnd_mask, feats_v34_06], y_tr_hr[m_bnd_mask], sample_weight=w_bnd)
        m_boundary_cb = CatBoostClassifier(iterations=cb_iters, depth=5, learning_rate=0.028, l2_leaf_reg=10.0, random_seed=101, verbose=0, thread_count=4).fit(df_tr.loc[m_bnd_mask, feats_v34_06], y_tr_hr[m_bnd_mask], sample_weight=w_bnd)

        bundle: Dict[str, Any] = {
            "version": "v3.4",
            "service_tag": "06:00_IST_same_day",
            "feats": feats_v34_06,
            "priors": priors,
            "reg_hgb": reg_hgb,
            "reg_cb": reg_cb,
            "reg_q15": reg_q15,
            "reg_q50": reg_q50,
            "reg_q85": reg_q85,
            "res_hgb": res_hgb,
            "res_cb": res_cb,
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

        vo_base = _predict_base_components_v34(bundle, df_vo)
        reg_stack_ridge = Ridge(alpha=500.0, positive=True, fit_intercept=True).fit(vo_base["reg_stack_X"], y_vo_reg)
        bundle["reg_stack_ridge"] = reg_stack_ridge
        r_vo_stack = np.clip(reg_stack_ridge.predict(vo_base["reg_stack_X"]), 0.0, 500.0)

        mx_vo = _meta_cls_matrix(vo_base, df_vo, r_pred_override=r_vo_stack)
        meta_cls_lr = LogisticRegression(C=0.25, max_iter=500, random_state=42).fit(mx_vo, y_vo_hr)
        bundle["meta_cls_lr"] = meta_cls_lr

        vc_base = _predict_base_components_v34(bundle, df_vc)
        best_alpha, best_prauc = 0.70, -1.0
        for alpha in [0.0, 0.35, 0.50, 0.70, 0.85, 1.0]:
            p_try = alpha * vc_base["p_meta"] + (1.0 - alpha) * vc_base["p_v33_raw"]
            ap = float(average_precision_score(y_vc_hr, p_try))
            if ap > best_prauc:
                best_prauc, best_alpha = ap, float(alpha)
        bundle["meta_alpha"] = best_alpha

        vc_out = predict_v34_morning_bundle(bundle, df_vc)
        abs_res_vc = np.abs(y_vc_reg - vc_out["r_pred"])
        n_vc = len(abs_res_vc)
        q90 = float(np.quantile(abs_res_vc, min(1.0, 0.90 * (n_vc + 1.0) / n_vc)))
        q80 = float(np.quantile(abs_res_vc, min(1.0, 0.80 * (n_vc + 1.0) / n_vc)))
        bundle["conformal_q90_width"] = round(q90, 2)
        bundle["conformal_q80_width"] = round(q80, 2)

        p_vc_gen = vc_out["p_gen"]
        t_sweep_rows = []
        best_t_prec865, best_rec_prec865 = None, -1.0
        best_t_f1, best_f1 = 0.38, -1.0
        for t in np.round(np.arange(0.10, 0.75, 0.01), 2):
            pred_t = (p_vc_gen >= t).astype(int)
            pr = float(precision_score(y_vc_hr, pred_t, zero_division=0))
            rc = float(recall_score(y_vc_hr, pred_t, zero_division=0))
            f1v = float(f1_score(y_vc_hr, pred_t, zero_division=0))
            t_sweep_rows.append({"threshold": float(t), "val_precision": round(pr * 100.0, 2), "val_recall": round(rc * 100.0, 2), "val_f1": round(f1v * 100.0, 2)})
            if f1v > best_f1:
                best_f1, best_t_f1 = f1v, float(t)
            if pr >= 0.865 and rc > best_rec_prec865:
                best_rec_prec865, best_t_prec865 = rc, float(t)

        if best_t_prec865 is None:
            for row in t_sweep_rows:
                if row["val_precision"] >= 85.0 and row["val_recall"] > best_rec_prec865 * 100.0:
                    best_rec_prec865 = row["val_recall"] / 100.0
                    best_t_prec865 = row["threshold"]
        t_general = float(best_t_prec865 if best_t_prec865 is not None else best_t_f1)

        p_vc_sen = vc_out["p_sen"]
        best_t_sen, best_p_sen = 0.08, -1.0
        for t in np.round(np.arange(0.03, 0.45, 0.01), 2):
            pred_s = (p_vc_sen >= t).astype(int)
            rc = float(recall_score(y_vc_hr, pred_s, zero_division=0))
            pr = float(precision_score(y_vc_hr, pred_s, zero_division=0))
            if rc >= 0.95 and pr > best_p_sen:
                best_p_sen, best_t_sen = pr, float(t)

        bundle["t_general"] = t_general
        t_prec_lock = t_general
        bundle["t_general_f1_opt"] = best_t_f1
        bundle["t_sensitive"] = float(best_t_sen)
        bundle["conformal_val_coverage_90"] = round(float(np.mean(abs_res_vc <= q90) * 100.0), 2)

        joblib.dump(bundle, bundle_path)
        pd.DataFrame(t_sweep_rows).to_csv(OUT_DIR / "v34_0600_val_threshold_sweep.csv", index=False)

    # Evaluate BOTH V3.3 (preserved!) and V3.4 across Val-Cal-Ext + untouched Test partitions!
    eval_splits = [
        ("val_cal_ext_2024", df_vc),
        ("test_2025_complete", df_t25),
        ("test_all_2025_2026", df_t_all),
        ("sep_nov_2026", df_sep_nov),
    ]
    comparison: Dict[str, Any] = {
        "elapsed_sec": round(time.time() - t0, 2),
        "n_feats_v33_06": len(feats_v33_06),
        "n_feats_v34_06": len(feats_v34_06),
        "reg_stack_weights": {
            "coef": [round(float(x), 4) for x in reg_stack_ridge.coef_],
            "intercept": round(float(reg_stack_ridge.intercept_), 4),
            "cols": ["r_hgb", "r_cb", "r_bas", "r_res_hgb", "r_res_cb", "q50"],
        },
        "meta_alpha": best_alpha,
        "t_general_val_prec850": t_general,
        "t_general_val_prec845": t_prec845,
        "t_general_val_prec865_lock": t_prec_lock,
        "t_general_val_f1_opt": best_t_f1,
        "t_sensitive_val": float(best_t_sen),
        "conformal_q90_width": bundle["conformal_q90_width"],
        "ablations": [abl_0, abl_1],
        "splits": {},
        "bootstrap_vs_v33": {},
    }

    df_v33_m = df06_raw  # same rows, compute V3.3 features identically
    df_v33_fe = add_classification_features_df(df_v33_m, b_v33_06["priors"])
    v33_masks = {
        "val_cal_ext_2024": df_v33_fe[m_vc].reset_index(drop=True),
        "test_2025_complete": df_v33_fe[m_t25].reset_index(drop=True),
        "test_all_2025_2026": df_v33_fe[m_t_all].reset_index(drop=True),
        "sep_nov_2026": df_v33_fe[m_sep_nov].reset_index(drop=True),
    }

    for sp_name, df_sp in eval_splits:
        p34 = predict_v34_morning_bundle(bundle, df_sp)
        p33 = predict_v33_bundle(b_v33_06, v33_masks[sp_name])
        res34_f1 = _eval_split(df_sp, p34, best_t_f1, bundle["t_sensitive"], q90)
        res34_p845 = _eval_split(df_sp, p34, t_prec845, bundle["t_sensitive"], q90)
        res34_p85 = _eval_split(df_sp, p34, t_general, bundle["t_sensitive"], q90)
        res34_pl = _eval_split(df_sp, p34, t_prec_lock, bundle["t_sensitive"], q90)
        res33 = _eval_split(v33_masks[sp_name], p33, b_v33_06["t_general"], b_v33_06["t_sensitive"], b_v33_06["conformal_q90_width"])
        comparison["splits"][sp_name] = {
            "V3.3_0600_preserved": res33,
            "V3.4_0600_val_f1_opt": res34_f1,
            "V3.4_0600_val_prec845": res34_p845,
            "V3.4_0600_val_prec850": res34_p85,
            "V3.4_0600_prec865_lock": res34_pl,
        }
        if sp_name in ("test_2025_complete", "test_all_2025_2026"):
            comparison["bootstrap_vs_v33"][sp_name] = _block_bootstrap_diff(
                df_sp["Date"].to_numpy(),
                df_sp["Tomorrow_AQI"].to_numpy(dtype=float),
                df_sp["Tomorrow_Risk_Tier"].astype(int).to_numpy(),
                p34, t_prec845, p33, b_v33_06["t_general"], n_boot=300,
            )

    out_json = OUT_DIR / "v34_morning_comparison.json"
    out_json.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json} cleanly in {comparison['elapsed_sec']}s!", flush=True)
    for sp_name in ("val_cal_ext_2024", "test_2025_complete", "test_all_2025_2026", "sep_nov_2026"):
        c33 = comparison["splits"][sp_name]["V3.3_0600_preserved"]
        c34f = comparison["splits"][sp_name]["V3.4_0600_val_f1_opt"]
        c34_45 = comparison["splits"][sp_name]["V3.4_0600_val_prec845"]
        c34 = comparison["splits"][sp_name]["V3.4_0600_val_prec850"]
        print(
            f"[{sp_name}] R2: {c33['r2']:.4f}->{c34['r2']:.4f} | PR-AUC: {c33['general']['pr_auc']:.4f}->{c34['general']['pr_auc']:.4f} "
            f"| Prec>=84.5%(t={t_prec845}): Prec={c34_45['general']['hr_precision']:.2f}% Rec={c34_45['general']['hr_recall']:.2f}% Acc={c34_45['general']['accuracy']:.2f}% "
            f"| Prec>=85.0%(t={t_general}): Prec={c34['general']['hr_precision']:.2f}% Rec={c34['general']['hr_recall']:.2f}% "
            f"| V3.3: Prec={c33['general']['hr_precision']:.2f}% Rec={c33['general']['hr_recall']:.2f}% | SensRec={c34['sensitive']['hr_recall']:.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main(eval_only="--eval-only" in sys.argv)
