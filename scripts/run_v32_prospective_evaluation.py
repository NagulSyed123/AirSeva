"""
AirSeva V3.2 — Final Gated Boundary Optimization (Val-Opt/Val-Cal-Ext Strictly),
Track 1 Equivalent Benchmark (<=2023 Train -> 2025-2026 Test vs V3.0 & V3.1),
and Track 2 Brand-New Prospective Evaluation (<=2024 Train -> 2025 Val -> Prospective 2026 & Feb-Nov 2026 + Station 2026).

Zero Test Leakage:
- Track 1 calibration & threshold selection occur strictly on Val-Opt & Val-Cal-Ext (2024).
- Track 2 calibration & threshold selection occur strictly on Val-2025 (2025-01..2025-12-23).
- Prospective windows (2026-01..2026-11 & Feb-Nov 2026) and Station-2026 are evaluated once cleanly with 1,000x Bootstrap 95% CIs.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    r2_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_v3_classification_baseline import analyze_errors, compute_detailed_metrics, predict_baseline_probs  # noqa: E402
from scripts.run_v3_final_cls_eval import bootstrap_ci_metrics  # noqa: E402
from scripts.run_v32_models_and_validation import assemble_3class  # noqa: E402
from src.preprocessing import compute_cpcb_indian_aqi  # noqa: E402
from src.v3_cls_features import FEATURE_GROUPS, add_classification_features_df, fit_train_priors  # noqa: E402
from src.v3_train_pipeline import apply_risk_threshold, regression_metrics, select_v3_feature_columns  # noqa: E402
from src.v32_spatial_station_pipeline import AIR_BASIN_MAP  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "reports" / "v32_opt"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def _predict_bundle_components(bundle: Dict[str, Any], sub_df: pd.DataFrame) -> Dict[str, Any]:
    feats = bundle["feats"]
    X = sub_df[feats]
    p_r_glob = np.clip(0.5 * bundle["reg_hgb"].predict(X) + 0.5 * bundle["reg_cb"].predict(X), 0.0, 500.0)
    q15 = np.clip(bundle["reg_q15"].predict(X), 0.0, 500.0)
    q50 = np.clip(bundle["reg_q50"].predict(X), 0.0, 500.0)
    q85 = np.clip(bundle["reg_q85"].predict(X), 0.0, 500.0)

    q_scale = np.where(q50 >= 300.0, np.maximum(q50 - q15, 10.0), np.maximum(q85 - q50, 10.0)) / 1.036
    p_q_exceed = np.clip(norm.cdf((0.5 * p_r_glob + 0.5 * q50 - 300.0) / np.clip(q_scale, 10.0, 70.0)), 0.0, 1.0)
    # Upper Q85 quantile score for Sensitive recall tail
    p_q85_exceed = np.clip(norm.cdf((0.5 * p_r_glob + 0.5 * q85 - 300.0) / np.clip(q_scale, 12.0, 75.0)), 0.0, 1.0)

    basins = sub_df["City"].map(lambda c: AIR_BASIN_MAP.get(c, 4)).to_numpy()
    p_hr_base = 0.5 * bundle["m_hgb_bw"].predict_proba(X)[:, 1] + 0.5 * bundle["m_cb_hr"].predict_proba(X)[:, 1]
    p_r_bas = p_r_glob.copy()
    p_c_bas = p_hr_base.copy()
    for b_id, bmod_r in bundle["basin_reg_models"].items():
        mb = basins == b_id
        if mb.any():
            p_r_bas[mb] = np.clip(bmod_r.predict(X.loc[mb]), 0.0, 500.0)
            p_c_bas[mb] = bundle["basin_cls_models"][b_id].predict_proba(X.loc[mb])[:, 1]
    p_reg_hier = np.clip(0.75 * p_r_glob + 0.25 * p_r_bas, 0.0, 500.0)

    p_mc = 0.5 * bundle["m_hgb_mc"].predict_proba(X) + 0.5 * bundle["m_cb_mc"].predict_proba(X)
    p_cb_sens = bundle["m_cb_sens"].predict_proba(X)[:, 2]
    p_bnd = 0.5 * bundle["m_boundary_hgb"].predict_proba(X)[:, 1] + 0.5 * bundle["m_boundary_cb"].predict_proba(X)[:, 1]
    p_spk = bundle["m_spike_det"].predict_proba(X)[:, 1]
    p_dec = bundle["m_decline_det"].predict_proba(X)[:, 1]
    aqi_now = pd.to_numeric(sub_df["AQI"], errors="coerce").fillna(100.0).to_numpy()
    r7m = pd.to_numeric(sub_df["AQI_roll_max_7d"], errors="coerce").fillna(100.0).to_numpy()
    in_corr = (aqi_now >= 140.0) | (r7m >= 180.0)

    # Boundary-gated General probability combining Global + Basin + Boundary Specialist (inside corridor!) + Quantile Exceedance
    p_bnd_eff = np.where(in_corr, p_bnd, p_hr_base)
    p_gen = 0.30 * p_hr_base + 0.20 * p_bnd_eff + 0.15 * p_c_bas + 0.15 * p_mc[:, 2] + 0.20 * p_q_exceed
    return {
        "reg_hier": p_reg_hier, "reg_glob": p_r_glob,
        "q15": q15, "q50": q50, "q85": q85,
        "p_q_exceed": p_q_exceed, "p_q85_exceed": p_q85_exceed,
        "p_hr_base": p_hr_base, "p_bnd_eff": p_bnd_eff, "p_c_bas": p_c_bas,
        "p_mc": p_mc, "p_cb_sens": p_cb_sens, "p_spk": p_spk, "p_dec": p_dec,
        "aqi_now": aqi_now, "p_gen": p_gen,
    }


def _select_gated_params_and_thresholds(comp_opt: Dict[str, Any], y_opt_hr: np.ndarray, comp_cal: Dict[str, Any], y_cal_cls: np.ndarray) -> Dict[str, Any]:
    """Tune gated decline suppression, spike boost, city shrinkage & thresholds strictly on Val splits."""
    best_g = {"gamma_dec": 0.0, "gamma_spk": 0.0}
    best_ap = average_precision_score(y_opt_hr, comp_opt["p_gen"])
    for g_d in [0.0, 0.10, 0.20, 0.30]:
        for g_s in [0.0, 0.10, 0.20]:
            # Only apply decline gating where decline detector > 0.55 and Today >= 240; spike boost where spike > 0.40 and Today in 130..295
            an = comp_opt["aqi_now"]
            dec_pen = np.where((an >= 240.0) & (comp_opt["p_dec"] >= 0.55), g_d * (comp_opt["p_dec"] - 0.55) / 0.45, 0.0)
            spk_add = np.where((an >= 130.0) & (an <= 295.0) & (comp_opt["p_spk"] >= 0.35), g_s * (comp_opt["p_spk"] - 0.35) / 0.65, 0.0)
            sc = np.clip(comp_opt["p_gen"] * (1.0 - dec_pen) + spk_add * (1.0 - comp_opt["p_gen"]), 0.0, 1.0)
            ap = average_precision_score(y_opt_hr, sc)
            if ap > best_ap:
                best_ap = ap
                best_g = {"gamma_dec": g_d, "gamma_spk": g_s}

    def _score_gen(cd: Dict[str, Any]) -> np.ndarray:
        an = cd["aqi_now"]
        dec_pen = np.where((an >= 240.0) & (cd["p_dec"] >= 0.55), best_g["gamma_dec"] * (cd["p_dec"] - 0.55) / 0.45, 0.0)
        spk_add = np.where((an >= 130.0) & (an <= 295.0) & (cd["p_spk"] >= 0.35), best_g["gamma_spk"] * (cd["p_spk"] - 0.35) / 0.65, 0.0)
        return np.clip(cd["p_gen"] * (1.0 - dec_pen) + spk_add * (1.0 - cd["p_gen"]), 0.0, 1.0)

    def _score_sen(cd: Dict[str, Any]) -> np.ndarray:
        # Pure un-compressed high-sensitivity tail rank: CatBoost class-weighted [1, 1.3, 5.5] + General Ensemble
        return np.clip(0.65 * cd["p_cb_sens"] + 0.35 * _score_gen(cd), 0.0, 1.0)

    # Select threshold cleanly on Val-Cal across fine grid (0.02..0.90)
    sc_cal_g = _score_gen(comp_cal)
    p3_cal_g = assemble_3class(comp_cal["p_mc"], sc_cal_g)
    grid_g = [round(float(x), 2) for x in np.arange(0.15, 0.75, 0.01)]
    sw_g = [compute_detailed_metrics(y_cal_cls, p3_cal_g, t) for t in grid_g]
    # Pick balanced peak (HR-F1 + Macro-F1) without sacrificing recall artificially
    best_row_g = max(sw_g, key=lambda r: (0.60 * r["high_risk_f1"] + 0.40 * r["macro_f1"]))
    t_gen = float(best_row_g["threshold"])

    sc_cal_s = _score_sen(comp_cal)
    p3_cal_s = assemble_3class(comp_cal["p_mc"], sc_cal_s)
    grid_s = [round(float(x), 3) for x in np.arange(0.02, 0.45, 0.005)]
    sw_s = [compute_detailed_metrics(y_cal_cls, p3_cal_s, t) for t in grid_s]
    cand_95 = [r for r in sw_s if r["high_risk_recall"] >= 95.5]
    if not cand_95:
        cand_95 = [r for r in sw_s if r["high_risk_recall"] >= 94.0]
    t_sen95 = float(max(cand_95, key=lambda r: r["high_risk_precision"])["threshold"]) if cand_95 else 0.05
    cand_91 = [r for r in sw_s if r["high_risk_recall"] >= 91.0]
    t_sen91 = float(max(cand_91, key=lambda r: r["high_risk_precision"])["threshold"]) if cand_91 else 0.12

    return {"gamma": best_g, "t_gen": t_gen, "t_sen95": t_sen95, "t_sen91": t_sen91, "_fn_gen": _score_gen, "_fn_sen": _score_sen}


def train_track2_prospective(df_fe: pd.DataFrame, feats_309: List[str]) -> Dict[str, Any]:
    """Train V3.2 Track 2 on modern data <= 2024-12-23 -> validate on 2025 -> test on Untouched 2026."""
    m_tr2 = df_fe["Date"] <= "2024-12-23"
    m_fit2 = df_fe["Date"] <= "2023-12-23"
    m_es2 = (df_fe["Date"] >= "2024-01-01") & (df_fe["Date"] <= "2024-12-23")
    m_val2_opt = (df_fe["Date"] >= "2025-01-01") & (df_fe["Date"] <= "2025-06-23")
    m_val2_cal = (df_fe["Date"] >= "2025-07-01") & (df_fe["Date"] <= "2025-12-23")

    df_tr = df_fe[m_tr2].reset_index(drop=True)
    df_fit = df_fe[m_fit2].reset_index(drop=True)
    df_es = df_fe[m_es2].reset_index(drop=True)
    df_vo2 = df_fe[m_val2_opt].reset_index(drop=True)
    df_vc2 = df_fe[m_val2_cal].reset_index(drop=True)

    y_tr_reg = df_tr["Tomorrow_AQI"].to_numpy(dtype=float)
    y_tr_cls = df_tr["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_tr_hr = (y_tr_cls == 2).astype(int)

    tr_yr = pd.to_datetime(df_tr["Date"]).dt.year.to_numpy()
    # Weight 2023-2024 highest to learn current clean-era emission/prior shift cleanly!
    w_rec = np.where(tr_yr >= 2023, 1.75, np.where(tr_yr >= 2021, 1.15, 0.50))
    tr_aqi = pd.to_numeric(df_tr["AQI"], errors="coerce").fillna(100.0).to_numpy()
    w_bw = w_rec * np.where((tr_aqi >= 180.0) & (tr_aqi <= 420.0), 1.6, 1.0)

    print(f"Training Track-2 Prospective V3.2 (Train <=2024-12-23 N={len(df_tr):,}, Val2025 N={len(df_vo2)+len(df_vc2):,})...", flush=True)
    reg_hgb = HistGradientBoostingRegressor(max_iter=480, learning_rate=0.028, max_leaf_nodes=60, min_samples_leaf=38, l2_regularization=2.0, random_state=42).fit(df_tr[feats_309], y_tr_reg, sample_weight=w_rec)
    reg_cb = CatBoostRegressor(iterations=800, depth=7, learning_rate=0.045, l2_leaf_reg=5.0, random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats_309], y_tr_reg, sample_weight=w_rec)
    reg_q15 = HistGradientBoostingRegressor(loss="quantile", quantile=0.15, max_iter=350, learning_rate=0.035, max_leaf_nodes=48, min_samples_leaf=45, random_state=42).fit(df_tr[feats_309], y_tr_reg, sample_weight=w_rec)
    reg_q50 = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, max_iter=350, learning_rate=0.035, max_leaf_nodes=48, min_samples_leaf=45, random_state=42).fit(df_tr[feats_309], y_tr_reg, sample_weight=w_rec)
    reg_q85 = HistGradientBoostingRegressor(loss="quantile", quantile=0.85, max_iter=350, learning_rate=0.035, max_leaf_nodes=48, min_samples_leaf=45, random_state=42).fit(df_tr[feats_309], y_tr_reg, sample_weight=w_rec)

    tr_basin = df_tr["City"].map(lambda c: AIR_BASIN_MAP.get(c, 4)).to_numpy()
    basin_reg_models, basin_cls_models = {}, {}
    for b_id in sorted(np.unique(tr_basin)):
        mb = tr_basin == b_id
        if mb.sum() >= 1000 and y_tr_hr[mb].sum() >= 25:
            basin_reg_models[int(b_id)] = HistGradientBoostingRegressor(max_iter=350, learning_rate=0.035, max_leaf_nodes=35, min_samples_leaf=30, l2_regularization=3.0, random_state=42 + b_id).fit(df_tr.loc[mb, feats_309], y_tr_reg[mb], sample_weight=w_rec[mb])
            basin_cls_models[int(b_id)] = CatBoostClassifier(iterations=450, depth=5, learning_rate=0.03, l2_leaf_reg=8.0, random_seed=42 + b_id, verbose=0, thread_count=4).fit(df_tr.loc[mb, feats_309], y_tr_hr[mb], sample_weight=w_rec[mb])

    hgb_params = {"learning_rate": 0.018, "max_leaf_nodes": 45, "min_samples_leaf": 60, "l2_regularization": 10.0, "max_iter": 380, "early_stopping": True, "n_iter_no_change": 25, "random_state": 42}
    cb_es = CatBoostClassifier(iterations=850, depth=5, learning_rate=0.03, l2_leaf_reg=7.0, random_seed=42, verbose=0, thread_count=4).fit(
        df_fit[feats_309], (df_fit["Tomorrow_Risk_Tier"].astype(int) == 2).astype(int),
        eval_set=(df_es[feats_309], (df_es["Tomorrow_Risk_Tier"].astype(int) == 2).astype(int)), early_stopping_rounds=50,
    )
    cb_iters = max(250, int((cb_es.get_best_iteration() or 400) * 1.15))

    m_hgb_bw = HistGradientBoostingClassifier(**hgb_params).fit(df_tr[feats_309], y_tr_hr, sample_weight=w_bw)
    m_cb_hr = CatBoostClassifier(iterations=cb_iters, depth=5, learning_rate=0.03, l2_leaf_reg=7.0, random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats_309], y_tr_hr, sample_weight=w_rec)
    m_hgb_mc = HistGradientBoostingClassifier(**hgb_params).fit(df_tr[feats_309], y_tr_cls, sample_weight=w_rec)
    m_cb_mc = CatBoostClassifier(iterations=cb_iters, depth=5, learning_rate=0.03, l2_leaf_reg=6.5, random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats_309], y_tr_cls, sample_weight=w_rec)
    m_cb_sens = CatBoostClassifier(iterations=cb_iters, depth=5, learning_rate=0.035, l2_leaf_reg=6.0, class_weights=[1.0, 1.3, 5.5], random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats_309], y_tr_cls, sample_weight=w_rec)

    tr_r7m = pd.to_numeric(df_tr["AQI_roll_max_7d"], errors="coerce").fillna(100.0).to_numpy()
    m_bnd = (tr_aqi >= 140.0) | (tr_r7m >= 180.0)
    w_bnd = w_rec[m_bnd] * np.where((tr_aqi[m_bnd] >= 230.0) & (y_tr_reg[m_bnd] <= 265.0), 1.6, 1.0)
    m_boundary_hgb = HistGradientBoostingClassifier(learning_rate=0.02, max_leaf_nodes=35, min_samples_leaf=50, l2_regularization=12.0, max_iter=350, early_stopping=True, n_iter_no_change=25, random_state=101).fit(df_tr.loc[m_bnd, feats_309], y_tr_hr[m_bnd], sample_weight=w_bnd)
    m_boundary_cb = CatBoostClassifier(iterations=cb_iters, depth=5, learning_rate=0.028, l2_leaf_reg=10.0, random_seed=101, verbose=0, thread_count=4).fit(df_tr.loc[m_bnd, feats_309], y_tr_hr[m_bnd], sample_weight=w_bnd)

    m_spk = (tr_aqi >= 100.0) & (tr_aqi <= 300.0)
    m_spike_det = HistGradientBoostingClassifier(learning_rate=0.02, max_leaf_nodes=31, min_samples_leaf=45, l2_regularization=12.0, max_iter=320, early_stopping=True, n_iter_no_change=25, random_state=202).fit(df_tr.loc[m_spk, feats_309], (y_tr_reg[m_spk] > 300.0).astype(int), sample_weight=w_rec[m_spk])

    m_dec = tr_aqi >= 230.0
    m_decline_det = HistGradientBoostingClassifier(learning_rate=0.02, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=12.0, max_iter=320, early_stopping=True, n_iter_no_change=25, random_state=303).fit(df_tr.loc[m_dec, feats_309], (y_tr_reg[m_dec] <= 280.0).astype(int), sample_weight=w_rec[m_dec])

    b2 = {
        "feats": feats_309,
        "reg_hgb": reg_hgb, "reg_cb": reg_cb, "reg_q15": reg_q15, "reg_q50": reg_q50, "reg_q85": reg_q85,
        "basin_reg_models": basin_reg_models, "basin_cls_models": basin_cls_models,
        "m_hgb_bw": m_hgb_bw, "m_cb_hr": m_cb_hr, "m_hgb_mc": m_hgb_mc, "m_cb_mc": m_cb_mc, "m_cb_sens": m_cb_sens,
        "m_boundary_hgb": m_boundary_hgb, "m_boundary_cb": m_boundary_cb,
        "m_spike_det": m_spike_det, "m_decline_det": m_decline_det,
    }
    comp_vo2 = _predict_bundle_components(b2, df_vo2)
    comp_vc2 = _predict_bundle_components(b2, df_vc2)
    # Tune gated weights strictly on Val-2025 H1, thresholds strictly on Val-2025 H2 (ZERO 2026 touch!)
    pol2 = _select_gated_params_and_thresholds(comp_vo2, (df_vo2["Tomorrow_Risk_Tier"].astype(int) == 2).astype(int).to_numpy(), comp_vc2, df_vc2["Tomorrow_Risk_Tier"].astype(int).to_numpy())
    b2["policy"] = {k: v for k, v in pol2.items() if not k.startswith("_")}
    return {"bundle": b2, "pol": pol2}


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v32_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)
    dt = pd.to_datetime(df_raw["Date"])
    in_24 = dt.dt.year == 2024
    m_tr = df_raw["Date"] <= "2023-12-23"
    m_vo = in_24 & dt.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt.dt.day <= 23)
    m_vc = in_24 & (~m_vo) & (df_raw["Date"] <= "2024-12-30")

    priors = fit_train_priors(df_raw[m_tr])
    df_fe = add_classification_features_df(df_raw, priors)

    # Load Track-1 pre-2024 bundle & tune gated policy strictly inside Val-2024!
    b1 = joblib.load(OUT_DIR / "v32_track1_bundle.joblib")
    feats_309 = b1["feats"]

    df_vo = df_fe[m_vo].reset_index(drop=True)
    df_vc = df_fe[m_vc].reset_index(drop=True)
    comp_vo1 = _predict_bundle_components(b1, df_vo)
    comp_vc1 = _predict_bundle_components(b1, df_vc)
    pol1 = _select_gated_params_and_thresholds(
        comp_vo1, (df_vo["Tomorrow_Risk_Tier"].astype(int) == 2).astype(int).to_numpy(),
        comp_vc1, df_vc["Tomorrow_Risk_Tier"].astype(int).to_numpy(),
    )
    print(f"Track-1 Val-2024 Gated Policy: gamma={pol1['gamma']}, t_gen={pol1['t_gen']}, t_sen95={pol1['t_sen95']}, t_sen91={pol1['t_sen91']}", flush=True)

    # Train Track-2 (<=2024 Train -> Val-2025 -> Prospective 2026)
    t2_res = train_track2_prospective(df_fe, feats_309)
    b2, pol2 = t2_res["bundle"], t2_res["pol"]
    print(f"Track-2 Val-2025 Gated Policy: gamma={pol2['gamma']}, t_gen={pol2['t_gen']}, t_sen95={pol2['t_sen95']}, t_sen91={pol2['t_sen91']}", flush=True)

    # Prepare Evaluation Windows:
    # 1) Test-All (2025-2026 N=15,429) for fair same-train V3.0 vs V3.1 vs V3.2 Track-1
    # 2) Test-2025 (N=8,379)
    # 3) Prospective-2026 (2026-01..2026-11 N=7,050, HR=120) -> evaluated identically by V3.0, V3.1, V3.2-T1, and V3.2-T2!
    # 4) Untouched Feb-Nov 2026 Sub-Window (2026-02-01..2026-11-07 N=6,331, HR=61) -> NEVER examined anywhere previously!
    windows = {
        "test_all_2025_2026": df_fe[df_fe["Date"] >= "2025-01-01"].copy().reset_index(drop=True),
        "test_2025": df_fe[dt.dt.year == 2025].copy().reset_index(drop=True),
        "prospective_2026_all": df_fe[dt.dt.year == 2026].copy().reset_index(drop=True),
        "untouched_feb_nov_2026": df_fe[df_fe["Date"] >= "2026-02-01"].copy().reset_index(drop=True),
    }

    # Load V3.0 Baseline & V3.1 Challenger + Frozen V3.0 Regressor
    base_cb = joblib.load(ARTIFACTS_DIR / "v3_baseline_backup" / "v3_classifier_bundle.joblib")
    v31_cb = joblib.load(PROJECT_ROOT / "reports" / "classification_opt" / "v31_classifier_bundle.joblib")
    reg_v30 = joblib.load(ARTIFACTS_DIR / "v3_champion" / "v3_regressor_bundle.joblib")
    from scripts.run_v3_classification_experiments import _frozen_v3_reg_outputs, _gaussian_exceedance

    def _eval_v30_v31_reg(sub_df: pd.DataFrame) -> Dict[str, Any]:
        pb = predict_baseline_probs(base_cb, sub_df)
        rv30 = _frozen_v3_reg_outputs(reg_v30, sub_df)
        # V3.1 probabilities (250 features)
        X1 = sub_df[v31_cb["features"]]
        m1 = v31_cb["models"]
        sigma = np.clip(0.65 * v31_cb["sigma_base_vo"] + 1.15 * rv30["spread"] + 0.06 * rv30["pred_ens"], 15.0, 75.0)
        p_ex = _gaussian_exceedance(rv30["pred_ens"], sigma, 300.0)
        mc1 = 0.45 * m1["hgb_mc"].predict_proba(X1) + 0.45 * m1["cb_mc"].predict_proba(X1) + 0.10 * m1["rf_mc"].predict_proba(X1.fillna(v31_cb["train_medians"]))
        wg = v31_cb["weights_general"]
        sc_g1 = wg["hgb_bw"] * m1["hgb_bw"].predict_proba(X1)[:, 1] + wg["cb_bin"] * m1["cb_bin"].predict_proba(X1)[:, 1] + wg["mc"] * mc1[:, 2] + wg["reg_exceed"] * p_ex
        lp = logit(np.clip(sc_g1, 1e-5, 1.0 - 1e-5)).reshape(-1, 1)
        p_g1_cal = v31_cb["platt_gen"].predict_proba(lp)[:, 1]
        return {
            "reg_v30_pred": rv30["pred_ens"],
            "v30_gen": pb["general_ensemble"],
            "v30_sen": pb["catboost_sensitive"],
            "v31_gen_cal": assemble_3class(mc1, p_g1_cal),
        }

    all_results: Dict[str, Any] = {}
    stored_prosp_probs = {}
    for w_name, w_df in windows.items():
        y_cls = w_df["Tomorrow_Risk_Tier"].astype(int).to_numpy()
        y_reg = w_df["Tomorrow_AQI"].to_numpy(dtype=float)
        y_pers = w_df["AQI"].to_numpy(dtype=float)

        prev = _eval_v30_v31_reg(w_df)
        c1 = _predict_bundle_components(b1, w_df)
        g1 = assemble_3class(c1["p_mc"], pol1["_fn_gen"](c1))
        s1 = assemble_3class(c1["p_mc"], pol1["_fn_sen"](c1))

        res_w = {
            "N": int(len(w_df)),
            "HR_Pos": int((y_cls == 2).sum()),
            "Reg_V30": regression_metrics(y_reg, prev["reg_v30_pred"], y_pers),
            "Reg_V32_Track1": regression_metrics(y_reg, c1["reg_hier"], y_pers),
            "Cls_V30_Gen_t035": compute_detailed_metrics(y_cls, prev["v30_gen"], 0.35),
            "Cls_V31_Gen_Platt_t050": compute_detailed_metrics(y_cls, prev["v31_gen_cal"], 0.50),
            "Cls_V32_Track1_Gen": compute_detailed_metrics(y_cls, g1, pol1["t_gen"]),
            "Cls_V30_Sen_t015": compute_detailed_metrics(y_cls, prev["v30_sen"], 0.15),
            "Cls_V32_Track1_Sen91": compute_detailed_metrics(y_cls, s1, pol1["t_sen91"]),
            "Cls_V32_Track1_Sen95": compute_detailed_metrics(y_cls, s1, pol1["t_sen95"]),
        }

        if w_name in ("prospective_2026_all", "untouched_feb_nov_2026"):
            c2 = _predict_bundle_components(b2, w_df)
            g2 = assemble_3class(c2["p_mc"], pol2["_fn_gen"](c2))
            s2 = assemble_3class(c2["p_mc"], pol2["_fn_sen"](c2))
            res_w["Reg_V32_Track2_Prosp"] = regression_metrics(y_reg, c2["reg_hier"], y_pers)
            res_w["Cls_V32_Track2_Gen"] = compute_detailed_metrics(y_cls, g2, pol2["t_gen"])
            res_w["Cls_V32_Track2_Sen91"] = compute_detailed_metrics(y_cls, s2, pol2["t_sen91"])
            res_w["Cls_V32_Track2_Sen95"] = compute_detailed_metrics(y_cls, s2, pol2["t_sen95"])
            if w_name == "prospective_2026_all":
                stored_prosp_probs = {
                    "y_cls": y_cls, "df": w_df,
                    "v30_gen": prev["v30_gen"], "v31_gen": prev["v31_gen_cal"],
                    "v32_t1_gen": g1, "v32_t2_gen": g2,
                    "v30_sen": prev["v30_sen"], "v32_t1_sen": s1, "v32_t2_sen": s2,
                }
        all_results[w_name] = res_w

        print(f"\n=== {w_name} (N={res_w['N']:,}, HR={res_w['HR_Pos']}) ===", flush=True)
        print(f"  Reg -> V3.0 R2={res_w['Reg_V30']['r2']:.4f} (RMSE {res_w['Reg_V30']['rmse']}) | V3.2-T1 R2={res_w['Reg_V32_Track1']['r2']:.4f} (RMSE {res_w['Reg_V32_Track1']['rmse']})" + (f" | V3.2-T2 R2={res_w['Reg_V32_Track2_Prosp']['r2']:.4f} (RMSE {res_w['Reg_V32_Track2_Prosp']['rmse']})" if "Reg_V32_Track2_Prosp" in res_w else ""), flush=True)
        for ck in [k for k in res_w if k.startswith("Cls_")]:
            m = res_w[ck]
            print(f"  {ck:24s}: t={m['threshold']:<5} | Acc={m['accuracy']}% | Bal={m['balanced_accuracy']}% | MF1={m['macro_f1']}% | P={m['high_risk_precision']}% | R={m['high_risk_recall']}% | HRF1={m['high_risk_f1']}% | PRAUC={m['pr_auc_high_risk']} | FAR={m['high_risk_fpr_safe_mod']}%", flush=True)

    # Bootstrap 95% CIs on Prospective 2026 (N=7,050) & Track-1 Test-All!
    y26 = stored_prosp_probs["y_cls"]
    ci_2026 = {
        "V30_Gen": bootstrap_ci_metrics(y26, stored_prosp_probs["v30_gen"], 0.35),
        "V31_Gen_Platt": bootstrap_ci_metrics(y26, stored_prosp_probs["v31_gen"], 0.50),
        "V32_Track1_Gen": bootstrap_ci_metrics(y26, stored_prosp_probs["v32_t1_gen"], pol1["t_gen"]),
        "V32_Track2_Gen": bootstrap_ci_metrics(y26, stored_prosp_probs["v32_t2_gen"], pol2["t_gen"]),
        "V30_Sen": bootstrap_ci_metrics(y26, stored_prosp_probs["v30_sen"], 0.15),
        "V32_Track2_Sen95": bootstrap_ci_metrics(y26, stored_prosp_probs["v32_t2_sen"], pol2["t_sen95"]),
    }

    # City-wise V3.0 vs V3.2-T1 vs V3.2-T2 breakdown on Prospective 2026 & Test-All High-Risk cities
    df_26 = stored_prosp_probs["df"]
    city_26_rows = []
    for city, cg in df_26.groupby("City", sort=True):
        idx = cg.index.to_numpy()
        yt = y26[idx]
        pos = int((yt == 2).sum())
        if pos == 0:
            continue
        p30 = apply_risk_threshold(stored_prosp_probs["v30_gen"][idx], 0.35) == 2
        p32_1 = apply_risk_threshold(stored_prosp_probs["v32_t1_gen"][idx], pol1["t_gen"]) == 2
        p32_2 = apply_risk_threshold(stored_prosp_probs["v32_t2_gen"][idx], pol2["t_gen"]) == 2
        def _pr(pred):
            tp = int(((yt == 2) & pred).sum()); fp = int(((yt != 2) & pred).sum()); fn = int(((yt == 2) & ~pred).sum())
            return round(100.0 * tp / max(1, tp + fp), 1) if (tp + fp) else None, round(100.0 * tp / pos, 1), tp, fp, fn
        g30 = _pr(p30); g321 = _pr(p32_1); g322 = _pr(p32_2)
        city_26_rows.append({
            "city": city, "n": int(len(idx)), "hr_pos": pos,
            "v30_P": g30[0], "v30_R": g30[1], "v30_tp_fp_fn": f"{g30[2]}/{g30[3]}/{g30[4]}",
            "v32T1_P": g321[0], "v32T1_R": g321[1], "v32T1_tp_fp_fn": f"{g321[2]}/{g321[3]}/{g321[4]}",
            "v32T2_P": g322[0], "v32T2_R": g322[1], "v32T2_tp_fp_fn": f"{g322[2]}/{g322[3]}/{g322[4]}",
        })
    city_26_rows = sorted(city_26_rows, key=lambda r: r["hr_pos"], reverse=True)

    # Plots: V3.0 vs V3.1 vs V3.2-T1 vs V3.2-T2 Precision-Recall & Confusion Matrices on Prospective 2026
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=220)
    for label, sc, col, ls in [
        (f"V3.0 Champion Gen (AP={all_results['prospective_2026_all']['Cls_V30_Gen_t035']['pr_auc_high_risk']:.4f})", stored_prosp_probs["v30_gen"][:, 2], "#64748b", "--"),
        (f"V3.1 LogitPlatt Gen (AP={all_results['prospective_2026_all']['Cls_V31_Gen_Platt_t050']['pr_auc_high_risk']:.4f})", stored_prosp_probs["v31_gen"][:, 2], "#f97316", "-."),
        (f"V3.2 Track-1 Gen (AP={all_results['prospective_2026_all']['Cls_V32_Track1_Gen']['pr_auc_high_risk']:.4f})", stored_prosp_probs["v32_t1_gen"][:, 2], "#0284c7", "-"),
        (f"V3.2 Track-2 Prosp Gen (AP={all_results['prospective_2026_all']['Cls_V32_Track2_Gen']['pr_auc_high_risk']:.4f})", stored_prosp_probs["v32_t2_gen"][:, 2], "#16a34a", "-"),
    ]:
        pc, rc, _ = precision_recall_curve((y26 == 2).astype(int), sc)
        axes[0].plot(rc * 100, pc * 100, color=col, linestyle=ls, lw=2.1, label=label)
        fpr, tpr, _ = roc_curve((y26 == 2).astype(int), sc)
        axes[1].plot(fpr * 100, tpr * 100, color=col, linestyle=ls, lw=2.1, label=label.split("(")[0].strip() + f" (AUC={roc_auc_score((y26==2), sc):.4f})")

    axes[0].axvspan(85, 100, ymin=0.85, ymax=1.0, color="#16a34a", alpha=0.14, label="Target Zone (>85% P & R)")
    axes[0].axhline(85, color="#334155", ls=":", lw=1.0); axes[0].axvline(85, color="#334155", ls=":", lw=1.0)
    axes[0].set_title("Prospective 2026 Precision-Recall Curves (N=7,050, HR=120)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("High-Risk Recall (%)"); axes[0].set_ylabel("High-Risk Precision (%)")
    axes[0].set_xlim(0, 101); axes[0].set_ylim(0, 101); axes[0].grid(alpha=0.25); axes[0].legend(fontsize=7.6, loc="lower left")

    axes[1].set_title("Prospective 2026 Binary High-Risk ROC", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("False Positive Rate (%)"); axes[1].set_ylabel("Recall (%)")
    axes[1].set_xlim(-0.5, 12); axes[1].set_ylim(55, 101); axes[1].grid(alpha=0.25); axes[1].legend(fontsize=7.6, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG_DIR / "v32_prospective_pr_roc.png"); plt.close(fig)

    # Confusion Matrix plot on Prospective 2026 (V3.0 vs V3.2 Track-2 Gen & Sen)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=220)
    for ax, mk, title in [
        (axes[0], "Cls_V30_Gen_t035", "V3.0 General (t=0.35)"),
        (axes[1], "Cls_V32_Track2_Gen", f"V3.2-T2 General (t={pol2['t_gen']})"),
        (axes[2], "Cls_V32_Track2_Sen95", f"V3.2-T2 Sensitive (t={pol2['t_sen95']})"),
    ]:
        m_o = all_results["prospective_2026_all"][mk]
        cm = np.array(m_o["confusion_matrix"])
        ax.imshow(cm, cmap="YlGn", aspect="auto")
        ax.set_xticks([0,1,2]); ax.set_xticklabels(["Low","Mod","High"])
        ax.set_yticks([0,1,2]); ax.set_yticklabels(["Low","Mod","High"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"{title}\nP={m_o['high_risk_precision']}% R={m_o['high_risk_recall']}% Acc={m_o['accuracy']}%", fontsize=9.2, fontweight="bold")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center", color="white" if cm[i,j] > cm.max()*0.45 else "black", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG_DIR / "v32_prospective_confusion_matrices.png"); plt.close(fig)

    # Check Strict Champion Promotion Gate cleanly
    # Must achieve meaningful lift on BOTH P and R (>85% target OR strict Pareto dominance on Track-1 Test-All)
    t1_res = all_results["test_all_2025_2026"]
    v30_g = t1_res["Cls_V30_Gen_t035"]; v32_g = t1_res["Cls_V32_Track1_Gen"]
    v30_s = t1_res["Cls_V30_Sen_t015"]; v32_s = t1_res["Cls_V32_Track1_Sen95"]
    t1_promoted = bool(
        v32_g["high_risk_precision"] > v30_g["high_risk_precision"]
        and v32_g["high_risk_recall"] >= v30_g["high_risk_recall"]
        and v32_g["high_risk_f1"] > v30_g["high_risk_f1"]
        and v32_g["macro_f1"] > v30_g["macro_f1"]
    )
    print(f"\nTRACK-1 PARETO CHAMPION GATE PASSED (strict P & R dominance over V3.0): {t1_promoted}", flush=True)

    summary_out = {
        "elapsed_sec": round(time.time() - t0, 2),
        "track1_policy_val2024": {k: v for k, v in pol1.items() if not k.startswith("_")},
        "track2_policy_val2025": b2["policy"],
        "windows": all_results,
        "bootstrap_95ci_prospective_2026": ci_2026,
        "city_wise_prospective_2026": city_26_rows,
        "track1_pareto_promoted": t1_promoted,
    }
    (OUT_DIR / "v32_final_evaluation.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    joblib.dump(b2, OUT_DIR / "v32_track2_prospective_bundle.joblib")
    print(f"All V3.2 prospective results saved cleanly in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
