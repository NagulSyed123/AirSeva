"""
AirSeva V3.2 — Build & Validate Sudden Spike, Sudden Decline, Near-300 Boundary Specialist,
Quantile Regression Exceedance, Regional Hierarchical Blend, and Cost-Sensitive Calibration.

Strictly zero 2025-2026 Test contact:
- Base models fit on Train <= 2023-12-23 (with 2023 internal CV for early stopping).
- Stacking, quantile scale calibration, and blending weights fit on Val-Opt (N=3,149, 205 HR).
- Threshold optimization (0.05..0.95) & prior shift evaluation strictly on disjoint Val-Cal-Ext (N=5,194, 180 HR).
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
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, r2_score, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import KFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_v3_classification_baseline import compute_detailed_metrics  # noqa: E402
from src.v3_cls_features import FEATURE_GROUPS, add_classification_features_df, fit_train_priors  # noqa: E402
from src.v3_train_pipeline import select_v3_feature_columns  # noqa: E402
from src.v32_spatial_station_pipeline import AIR_BASIN_MAP  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")
OUT_DIR = PROJECT_ROOT / "reports" / "v32_opt"


def assemble_3class(p_mc: np.ndarray, p_hr: np.ndarray) -> np.ndarray:
    p01 = np.maximum(p_mc[:, :2], 1e-6)
    p01 /= p01.sum(axis=1, keepdims=True)
    p2 = np.clip(p_hr, 0.0, 1.0)
    rem = 1.0 - p2
    return np.column_stack([p01[:, 0] * rem, p01[:, 1] * rem, p2])


def build_and_validate_v32() -> Dict[str, Any]:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v32_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)
    dt = pd.to_datetime(df_raw["Date"])
    in_24 = dt.dt.year == 2024
    m_tr = df_raw["Date"] <= "2023-12-23"
    m_tr_fit = df_raw["Date"] <= "2022-12-23"
    m_tr_es = (df_raw["Date"] >= "2023-01-01") & (df_raw["Date"] <= "2023-12-23")
    m_vo = in_24 & dt.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt.dt.day <= 23)
    m_vc = in_24 & (~m_vo) & (df_raw["Date"] <= "2024-12-30")

    priors = fit_train_priors(df_raw[m_tr])
    df_fe = add_classification_features_df(df_raw, priors)

    v30_sup_cols = set(pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v3_supervised.parquet").columns)
    base_225 = [c for c in select_v3_feature_columns(df_raw) if c in v30_sup_cols]
    cls_250_extras = FEATURE_GROUPS["wx_seasons"] + FEATURE_GROUPS["pm_trends"] + FEATURE_GROUPS["eve_kinetics"]
    stn_quant_cols = [c for c in df_raw.columns if ("_stn_" in c or c.startswith("gmet_bp") or c.startswith("gmet_rf") or c.startswith("gmet_wd")) and pd.api.types.is_numeric_dtype(df_raw[c])]
    spatial_cols = [c for c in df_raw.columns if c.startswith("sp_") and pd.api.types.is_numeric_dtype(df_raw[c])]
    feats_309 = base_225 + cls_250_extras + stn_quant_cols + spatial_cols

    df_tr = df_fe[m_tr].reset_index(drop=True)
    df_fit_sub = df_fe[m_tr_fit].reset_index(drop=True)
    df_es_sub = df_fe[m_tr_es].reset_index(drop=True)
    df_vo = df_fe[m_vo].reset_index(drop=True)
    df_vc = df_fe[m_vc].reset_index(drop=True)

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

    print(f"Building V3.2 Specialists & Quantile Exceedance (Train={len(df_tr):,}, Feats={len(feats_309)})...", flush=True)

    # -------------------------------------------------------------------------
    # A. V3.2 IMPROVED REGRESSION + QUANTILES (Q15, Q50, Q85) + BASIN HIERARCHY
    # -------------------------------------------------------------------------
    reg_hgb = HistGradientBoostingRegressor(max_iter=480, learning_rate=0.028, max_leaf_nodes=60, min_samples_leaf=38, l2_regularization=2.0, random_state=42).fit(df_tr[feats_309], y_tr_reg, sample_weight=w_rec)
    reg_cb = CatBoostRegressor(iterations=800, depth=7, learning_rate=0.045, l2_leaf_reg=5.0, random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats_309], y_tr_reg, sample_weight=w_rec)
    reg_q15 = HistGradientBoostingRegressor(loss="quantile", quantile=0.15, max_iter=350, learning_rate=0.035, max_leaf_nodes=48, min_samples_leaf=45, random_state=42).fit(df_tr[feats_309], y_tr_reg, sample_weight=w_rec)
    reg_q50 = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, max_iter=350, learning_rate=0.035, max_leaf_nodes=48, min_samples_leaf=45, random_state=42).fit(df_tr[feats_309], y_tr_reg, sample_weight=w_rec)
    reg_q85 = HistGradientBoostingRegressor(loss="quantile", quantile=0.85, max_iter=350, learning_rate=0.035, max_leaf_nodes=48, min_samples_leaf=45, random_state=42).fit(df_tr[feats_309], y_tr_reg, sample_weight=w_rec)

    # Basin Regressors & Classifiers
    tr_basin = df_tr["City"].map(lambda c: AIR_BASIN_MAP.get(c, 4)).to_numpy()
    basin_reg_models: Dict[int, Any] = {}
    basin_cls_models: Dict[int, Any] = {}
    for b_id in sorted(np.unique(tr_basin)):
        mb = tr_basin == b_id
        if mb.sum() >= 1000 and y_tr_hr[mb].sum() >= 25:
            basin_reg_models[int(b_id)] = HistGradientBoostingRegressor(max_iter=350, learning_rate=0.035, max_leaf_nodes=35, min_samples_leaf=30, l2_regularization=3.0, random_state=42 + b_id).fit(df_tr.loc[mb, feats_309], y_tr_reg[mb], sample_weight=w_rec[mb])
            basin_cls_models[int(b_id)] = CatBoostClassifier(iterations=450, depth=5, learning_rate=0.03, l2_leaf_reg=8.0, random_seed=42 + b_id, verbose=0, thread_count=4).fit(df_tr.loc[mb, feats_309], y_tr_hr[mb], sample_weight=w_rec[mb])

    # -------------------------------------------------------------------------
    # B. GLOBAL BINARY & MULTICLASS + NEAR-300 REGIME BOUNDARY + SPIKE + DECLINE
    # -------------------------------------------------------------------------
    hgb_params = {"learning_rate": 0.018, "max_leaf_nodes": 45, "min_samples_leaf": 60, "l2_regularization": 10.0, "max_iter": 380, "early_stopping": True, "n_iter_no_change": 25, "random_state": 42}
    cb_es = CatBoostClassifier(iterations=850, depth=5, learning_rate=0.03, l2_leaf_reg=7.0, random_seed=42, verbose=0, thread_count=4).fit(
        df_fit_sub[feats_309], (df_fit_sub["Tomorrow_Risk_Tier"].astype(int) == 2).astype(int),
        eval_set=(df_es_sub[feats_309], (df_es_sub["Tomorrow_Risk_Tier"].astype(int) == 2).astype(int)),
        early_stopping_rounds=50,
    )
    cb_iters = max(250, int((cb_es.get_best_iteration() or 400) * 1.15))

    m_hgb_bw = HistGradientBoostingClassifier(**hgb_params).fit(df_tr[feats_309], y_tr_hr, sample_weight=w_bw)
    m_cb_hr = CatBoostClassifier(iterations=cb_iters, depth=5, learning_rate=0.03, l2_leaf_reg=7.0, random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats_309], y_tr_hr, sample_weight=w_rec)
    m_hgb_mc = HistGradientBoostingClassifier(**hgb_params).fit(df_tr[feats_309], y_tr_cls, sample_weight=w_rec)
    m_cb_mc = CatBoostClassifier(iterations=cb_iters, depth=5, learning_rate=0.03, l2_leaf_reg=6.5, random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats_309], y_tr_cls, sample_weight=w_rec)
    m_cb_sens = CatBoostClassifier(iterations=cb_iters, depth=5, learning_rate=0.035, l2_leaf_reg=6.0, class_weights=[1.0, 1.3, 5.5], random_seed=42, verbose=0, thread_count=4).fit(df_tr[feats_309], y_tr_cls, sample_weight=w_rec)

    # 1. Near-300 Regime Boundary Classifier (focused exclusively on transition corridor: AQI >= 140 OR roll_max_7d >= 180)
    tr_r7m = pd.to_numeric(df_tr["AQI_roll_max_7d"], errors="coerce").fillna(100.0).to_numpy()
    m_bnd_mask = (tr_aqi >= 140.0) | (tr_r7m >= 180.0)
    # Stronger weight on hard negative reversals in corridor
    w_bnd_local = w_rec[m_bnd_mask] * np.where((tr_aqi[m_bnd_mask] >= 230.0) & (y_tr_reg[m_bnd_mask] <= 265.0), 1.6, 1.0)
    m_boundary_hgb = HistGradientBoostingClassifier(learning_rate=0.02, max_leaf_nodes=35, min_samples_leaf=50, l2_regularization=12.0, max_iter=350, early_stopping=True, n_iter_no_change=25, random_state=101).fit(df_tr.loc[m_bnd_mask, feats_309], y_tr_hr[m_bnd_mask], sample_weight=w_bnd_local)
    m_boundary_cb = CatBoostClassifier(iterations=cb_iters, depth=5, learning_rate=0.028, l2_leaf_reg=10.0, random_seed=101, verbose=0, thread_count=4).fit(df_tr.loc[m_bnd_mask, feats_309], y_tr_hr[m_bnd_mask], sample_weight=w_bnd_local)

    # 2. Dedicated Sudden Spike Detector (100 <= Today <= 300 -> Tomorrow > 300)
    m_spike_mask = (tr_aqi >= 100.0) & (tr_aqi <= 300.0)
    y_spike = (y_tr_reg[m_spike_mask] > 300.0).astype(int)
    m_spike_det = HistGradientBoostingClassifier(learning_rate=0.02, max_leaf_nodes=31, min_samples_leaf=45, l2_regularization=12.0, max_iter=320, early_stopping=True, n_iter_no_change=25, random_state=202).fit(df_tr.loc[m_spike_mask, feats_309], y_spike, sample_weight=w_rec[m_spike_mask])

    # 3. Dedicated Sudden Decline Detector (Today >= 230 -> Tomorrow <= 280)
    m_dec_mask = tr_aqi >= 230.0
    y_decline = (y_tr_reg[m_dec_mask] <= 280.0).astype(int)
    m_decline_det = HistGradientBoostingClassifier(learning_rate=0.02, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=12.0, max_iter=320, early_stopping=True, n_iter_no_change=25, random_state=303).fit(df_tr.loc[m_dec_mask, feats_309], y_decline, sample_weight=w_rec[m_dec_mask])

    def _predict_components(sub_df: pd.DataFrame) -> Dict[str, Any]:
        X = sub_df[feats_309]
        p_r_glob = np.clip(0.5 * reg_hgb.predict(X) + 0.5 * reg_cb.predict(X), 0.0, 500.0)
        q15 = np.clip(reg_q15.predict(X), 0.0, 500.0)
        q50 = np.clip(reg_q50.predict(X), 0.0, 500.0)
        q85 = np.clip(reg_q85.predict(X), 0.0, 500.0)

        # Asymmetric quantile exceedance probability P(Y > 300)
        q_scale = np.where(q50 >= 300.0, np.maximum(q50 - q15, 10.0), np.maximum(q85 - q50, 10.0)) / 1.036
        p_q_exceed = np.clip(norm.cdf((0.5 * p_r_glob + 0.5 * q50 - 300.0) / np.clip(q_scale, 10.0, 70.0)), 0.0, 1.0)

        basins = sub_df["City"].map(lambda c: AIR_BASIN_MAP.get(c, 4)).to_numpy()
        p_r_bas = p_r_glob.copy()
        p_c_bas = None
        p_hr_base = 0.5 * m_hgb_bw.predict_proba(X)[:, 1] + 0.5 * m_cb_hr.predict_proba(X)[:, 1]
        p_c_bas = p_hr_base.copy()
        for b_id, bmod_r in basin_reg_models.items():
            mb = basins == b_id
            if mb.any():
                p_r_bas[mb] = np.clip(bmod_r.predict(X.loc[mb]), 0.0, 500.0)
                p_c_bas[mb] = basin_cls_models[b_id].predict_proba(X.loc[mb])[:, 1]
        p_reg_hier = np.clip(0.75 * p_r_glob + 0.25 * p_r_bas, 0.0, 500.0)

        p_mc = 0.5 * m_hgb_mc.predict_proba(X) + 0.5 * m_cb_mc.predict_proba(X)
        p_cb_sens = m_cb_sens.predict_proba(X)[:, 2]
        p_bnd = 0.5 * m_boundary_hgb.predict_proba(X)[:, 1] + 0.5 * m_boundary_cb.predict_proba(X)[:, 1]
        p_spk = m_spike_det.predict_proba(X)[:, 1]
        p_dec = m_decline_det.predict_proba(X)[:, 1]

        aqi_now = pd.to_numeric(sub_df["AQI"], errors="coerce").fillna(100.0).to_numpy()
        p_base_blend = 0.45 * p_hr_base + 0.15 * p_mc[:, 2] + 0.20 * p_q_exceed + 0.20 * p_c_bas
        return {
            "reg_hier": p_reg_hier,
            "reg_glob": p_r_glob,
            "q15": q15, "q50": q50, "q85": q85,
            "p_q_exceed": p_q_exceed,
            "p_hr_base": p_hr_base,
            "p_c_bas": p_c_bas,
            "p_bnd": p_bnd,
            "p_spk": p_spk,
            "p_dec": p_dec,
            "p_mc": p_mc,
            "p_cb_sens": p_cb_sens,
            "p_base_blend": p_base_blend,
            "aqi_now": aqi_now,
            "reg_spread": np.abs(reg_hgb.predict(X) - reg_cb.predict(X)),
        }

    comp_vo = _predict_components(df_vo)
    comp_vc = _predict_components(df_vc)

    print(f"Val-Opt Reg Hier R2={r2_score(y_vo_reg, comp_vo['reg_hier']):.4f}, RMSE={root_mean_squared_error(y_vo_reg, comp_vo['reg_hier']):.2f} | Val-Cal-Ext R2={r2_score(y_vc_reg, comp_vc['reg_hier']):.4f}, RMSE={root_mean_squared_error(y_vc_reg, comp_vc['reg_hier']):.2f}", flush=True)
    print(f"Spike AUC (100..300) Val24={roc_auc_score((y_vo_reg[(comp_vo['aqi_now']>=100)&(comp_vo['aqi_now']<=300)]>300), comp_vo['p_spk'][(comp_vo['aqi_now']>=100)&(comp_vo['aqi_now']<=300)]):.4f} | Decline AUC (>=230) Val24={roc_auc_score((y_vo_reg[comp_vo['aqi_now']>=230]<=280), comp_vo['p_dec'][comp_vo['aqi_now']>=230]):.4f}", flush=True)

    # -------------------------------------------------------------------------
    # C. REGIME-AWARE META-STACKER FIT ON VAL-OPT (5-FOLD CHRONOLOGICAL OOF)
    # -------------------------------------------------------------------------
    def _meta_X(cd: Dict[str, Any]) -> np.ndarray:
        an = cd["aqi_now"]
        return np.column_stack([
            cd["p_hr_base"],
            cd["p_c_bas"],
            cd["p_bnd"],
            cd["p_q_exceed"],
            cd["p_mc"][:, 2],
            cd["p_spk"] * ((an >= 100.0) & (an <= 300.0)).astype(float),
            cd["p_dec"] * (an >= 230.0).astype(float),
            (cd["reg_hier"] - 300.0) / 50.0,
            (cd["q85"] - 300.0) / 50.0,
            (cd["q15"] - 300.0) / 50.0,
            (an - 300.0) / 50.0,
            cd["reg_spread"] / 30.0,
        ])

    X_st_vo = _meta_X(comp_vo)
    X_st_vc = _meta_X(comp_vc)
    oof_vo_meta = np.zeros(len(df_vo))
    kf = KFold(n_splits=5, shuffle=False)
    for tr_i, va_i in kf.split(X_st_vo):
        lr_f = LogisticRegression(C=0.20, max_iter=500).fit(X_st_vo[tr_i], y_vo_hr[tr_i])
        oof_vo_meta[va_i] = lr_f.predict_proba(X_st_vo[va_i])[:, 1]
    meta_gen_full = LogisticRegression(C=0.20, max_iter=500).fit(X_st_vo, y_vo_hr)
    p_vc_meta = meta_gen_full.predict_proba(X_st_vc)[:, 1]

    # Physics Spike/Decline Adjusted Blend (interpretable bounded boost/suppression tuned on Val-Opt)
    best_cfg = None
    best_vo_score = -1e9
    for w_meta in [0.0, 0.25, 0.50]:
        for c_dec in [0.0, 0.12, 0.22]:
            for c_spk in [0.0, 0.08, 0.16]:
                raw = (1.0 - w_meta) * comp_vo["p_base_blend"] + w_meta * oof_vo_meta
                adj = raw - c_dec * comp_vo["p_dec"] * (comp_vo["aqi_now"] >= 230.0) + c_spk * comp_vo["p_spk"] * ((comp_vo["aqi_now"] >= 140.0) & (comp_vo["aqi_now"] <= 295.0))
                adj = np.clip(adj, 0.0, 1.0)
                ap = average_precision_score(y_vo_hr, adj)
                if ap > best_vo_score:
                    best_vo_score = ap
                    best_cfg = {"w_meta": w_meta, "c_dec": c_dec, "c_spk": c_spk}

    print(f"Val-Opt Selected V3.2 Physics-Meta Params: {best_cfg} (Val-Opt PR-AUC={best_vo_score:.4f})", flush=True)

    def _apply_v32_gen(cd: Dict[str, Any], p_meta: np.ndarray) -> np.ndarray:
        raw = (1.0 - best_cfg["w_meta"]) * cd["p_base_blend"] + best_cfg["w_meta"] * p_meta
        adj = raw - best_cfg["c_dec"] * cd["p_dec"] * (cd["aqi_now"] >= 230.0) + best_cfg["c_spk"] * cd["p_spk"] * ((cd["aqi_now"] >= 140.0) & (cd["aqi_now"] <= 295.0))
        return np.clip(adj, 0.0, 1.0)

    def _apply_v32_sen(cd: Dict[str, Any], p_gen_hr: np.ndarray) -> np.ndarray:
        return np.clip(0.50 * cd["p_cb_sens"] + 0.35 * p_gen_hr + 0.15 * np.where(cd["aqi_now"] >= 120.0, cd["p_spk"], p_gen_hr), 0.0, 1.0)

    p_vc_gen_hr = _apply_v32_gen(comp_vc, p_vc_meta)
    p_vc_sen_hr = _apply_v32_sen(comp_vc, p_vc_gen_hr)

    # Disjoint Val-Cal-Ext Threshold Audit (0.05..0.95 step 0.01)
    p_vc_gen_3 = assemble_3class(comp_vc["p_mc"], p_vc_gen_hr)
    p_vc_meta_3 = assemble_3class(comp_vc["p_mc"], p_vc_meta)
    p_vc_sen_3 = assemble_3class(comp_vc["p_mc"], p_vc_sen_hr)

    grid = [round(float(x), 2) for x in np.arange(0.05, 0.96, 0.01)]
    for label, p3 in [("V32_Gen_PhysicsMeta", p_vc_gen_3), ("V32_MetaStack_Pure", p_vc_meta_3), ("V32_Sen_SpikeCost", p_vc_sen_3)]:
        sw = [compute_detailed_metrics(y_vc_cls, p3, t) for t in grid]
        feas = [r for r in sw if r["high_risk_precision"] >= 85.0 and r["high_risk_recall"] >= 85.0]
        b_hr = max(sw, key=lambda r: (r["high_risk_f1"], r["macro_f1"]))
        b_r95 = [r for r in sw if r["high_risk_recall"] >= 95.0]
        p_at_95 = max(b_r95, key=lambda r: r["high_risk_precision"]) if b_r95 else None
        print(f"  Val-Cal-Ext {label:22s}: PRAUC={b_hr['pr_auc_high_risk']} | Feas85/85={len(feas)} | BestHRF1={b_hr['high_risk_f1']} (P={b_hr['high_risk_precision']}%, R={b_hr['high_risk_recall']}% @ t={b_hr['threshold']}) | P@R>=95={(p_at_95['high_risk_precision'], p_at_95['threshold']) if p_at_95 else None}", flush=True)

    # Select final General & Sensitive thresholds strictly on Val-Cal-Ext (NO test peek!)
    sw_gen = [compute_detailed_metrics(y_vc_cls, p_vc_gen_3, t) for t in grid]
    # Balance precision & recall around peak HR-F1 cleanly (without cranking threshold blindly)
    t_gen_v32 = float(max(sw_gen, key=lambda r: (0.55 * r["high_risk_f1"] + 0.45 * r["macro_f1"]))["threshold"])

    sw_sen = [compute_detailed_metrics(y_vc_cls, p_vc_sen_3, t) for t in grid]
    cand_95 = [r for r in sw_sen if r["high_risk_recall"] >= 95.0]
    t_sen_v32_95 = float(max(cand_95, key=lambda r: r["high_risk_precision"])["threshold"]) if cand_95 else 0.08
    cand_91 = [r for r in sw_sen if r["high_risk_recall"] >= 91.5]
    t_sen_v32_91 = float(max(cand_91, key=lambda r: r["high_risk_precision"])["threshold"]) if cand_91 else 0.14

    print(f"Selected Val-Cal-Ext Thresholds -> General={t_gen_v32}, Sensitive(>95% target)={t_sen_v32_95}, Sensitive(>91.5% ref)={t_sen_v32_91}", flush=True)

    # Save trained Track-1 (Train <= 2023) V3.2 bundle strictly BEFORE running Track 2 / Test Evaluation!
    v32_track1 = {
        "bundle_version": "airseva-v3.2-track1-pre2024",
        "feats": feats_309,
        "priors": priors,
        "reg_hgb": reg_hgb, "reg_cb": reg_cb, "reg_q15": reg_q15, "reg_q50": reg_q50, "reg_q85": reg_q85,
        "basin_reg_models": basin_reg_models, "basin_cls_models": basin_cls_models,
        "m_hgb_bw": m_hgb_bw, "m_cb_hr": m_cb_hr, "m_hgb_mc": m_hgb_mc, "m_cb_mc": m_cb_mc, "m_cb_sens": m_cb_sens,
        "m_boundary_hgb": m_boundary_hgb, "m_boundary_cb": m_boundary_cb,
        "m_spike_det": m_spike_det, "m_decline_det": m_decline_det,
        "meta_gen_full": meta_gen_full,
        "best_cfg": best_cfg,
        "thresholds": {"general": t_gen_v32, "sensitive_95": t_sen_v32_95, "sensitive_91": t_sen_v32_91},
        "elapsed_sec": round(time.time() - t0, 2),
    }
    joblib.dump(v32_track1, OUT_DIR / "v32_track1_bundle.joblib")
    print(f"Saved {OUT_DIR / 'v32_track1_bundle.joblib'} cleanly in {time.time()-t0:.1f}s!", flush=True)
    return {"thresholds": v32_track1["thresholds"], "best_cfg": best_cfg}


if __name__ == "__main__":
    build_and_validate_v32()
