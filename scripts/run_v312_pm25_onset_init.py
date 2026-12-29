"""
AirSeva V3.12 — Initial Controlled Experiment (2022–2026 CAMS ADS 00Z t+1, PM2.5-Onset Priority).

Design Constraints:
- Uses ONLY completed 2022–2026 CAMS ADS chunks (`20/20` sfc, `19/20` ml137; genuine NaN for `2022Q2`).
- Fixed sensible defaults (ZERO hyperparameter sweep / ZERO Optuna / ZERO Dirichlet search).
- ZERO synthetic data, ZERO SMOTE/ADASYN, ZERO temporal leakage (calendar-verified merge_asof <= t-1
  for causal bias; ablated WITH vs WITHOUT causal bias!).
- Preserves ALL existing champion bundles (`V3.8.1_2300_Clean`, `V3.9_0600_Clean`, `V3.9_1200_Clean`,
  `V3.9_RT_Snapshot_Hybrid`), UI, and `AirSeva.zip` untouched.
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
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.special import logit
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_v33_final_verification import block_bootstrap_paired  # noqa: E402
from scripts.run_v38_experiments import (  # noqa: E402
    _assert_zero_h23_leakage,
    _extract_signals_v38,
    _prepare_v38_strict22_frame,
    _recall_at_matched_precision,
)
from src.preprocessing import calc_cpcb_sub_index  # noqa: E402
from src.v310_nocturnal_features import (  # noqa: E402
    V310_NOCTURNAL_CACHE,
    V310_U12B_NOCTURNAL_CACHE,
    enrich_with_v310_features,
)
from src.v312_cams_ads_features import (  # noqa: E402
    CAMS_ADS_DAILY_CACHE,
    attach_cams_ads_features,
)
from src.v39_strict22_features import (  # noqa: E402
    V39_24H22_CACHE,
    V39_U12B_24H22_CACHE,
    enrich_with_v39_strict22_features,
)
from src.v3_train_pipeline import regression_metrics  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "reports" / "v312_cams_ads"
BIAS_COLS = {
    "cads_city_bias_30d_s2", "cads_aqi_t1_bias_corr", "cads_city_ratio_30d_s2", "cads_aqi_t1_ratio_corr",
    "cads_pm25_bias_30d_s2", "cads_pm25_bias_corr", "cads_pm25_ratio_30d_s2", "cads_pm25_ratio_corr",
}


def _assert_clean_v312(feats: List[str]) -> None:
    non_cads = [c for c in feats if not c.startswith("cads_") and not c.startswith("v39_") and not c.startswith("v310_")]
    _assert_zero_h23_leakage(non_cads, allow_day_t_era5=False)
    bad = [
        c for c in feats
        if c.startswith("cads_")
        and any(p in c for p in ("_23", "h23", "dust_eve", "aod_eve", "era5", "Tomorrow_", "Target_"))
    ]
    if bad:
        raise AssertionError(f"Leakage check failed on V3.12 features: {bad}")


def _find_thr(y_h: np.ndarray, prob: np.ndarray, min_prec: float = 0.852) -> float:
    best_t, best_r = 0.50, -1.0
    for t in np.round(np.arange(0.08, 0.94, 0.005), 3):
        b = (prob >= t).astype(int)
        if b.sum() < 15:
            continue
        if float(precision_score(y_h, b, zero_division=0)) >= min_prec:
            r = float(recall_score(y_h, b, zero_division=0))
            if r > best_r:
                best_r, best_t = r, float(t)
    if best_r < 0:
        best_f = -1.0
        for t in np.round(np.arange(0.15, 0.85, 0.01), 2):
            f = float(f1_score(y_h, (prob >= t).astype(int), zero_division=0))
            if f > best_f:
                best_f, best_t = f, float(t)
    return best_t


def _find_sens_thr(y_h: np.ndarray, prob: np.ndarray, min_rec: float = 0.95) -> float:
    best_t = 0.05
    for t in np.round(np.arange(0.02, 0.55, 0.005), 3):
        if float(recall_score(y_h, (prob >= t).astype(int), zero_division=0)) >= min_rec:
            best_t = float(t)
    return best_t


def _eval_pm25_binary_and_onset(
    y_pm25: np.ndarray,
    p25_pred: np.ndarray,
    p_gt120: np.ndarray,
    pm25_t0: np.ndarray,
    thr: float,
    thr_onset: float,
) -> Dict[str, Any]:
    ok = np.isfinite(y_pm25) & np.isfinite(p25_pred)
    y = y_pm25[ok]
    pr = np.clip(p25_pred[ok], 0.0, 999.0)
    pp = np.clip(p_gt120[ok], 1e-6, 1.0 - 1e-6)
    t0 = pm25_t0[ok]
    yh = (y > 120.0).astype(int)
    bg = (pp >= thr).astype(int)
    rm = {
        "r2": float(r2_score(y, pr)),
        "rmse": float(np.sqrt(mean_squared_error(y, pr))),
        "mae": float(mean_absolute_error(y, pr)),
    }

    # Pollution-onset subset: Day t <= 120 -> evaluates true new crossing > 120 ug/m3!
    m_risk = np.isfinite(t0) & (t0 <= 120.0)
    yo = yh[m_risk]
    po = pp[m_risk]
    # Also abrupt crossing >= +25 ug/m3 jump
    m_jump = m_risk & (yh == 1) & ((y - t0) >= 25.0)
    # Alert rate on clean t0<=120 days at threshold thr
    b_o_gen = (po >= thr).astype(int)
    b_o_sens = (po >= thr_onset).astype(int)
    return {
        "N": int(ok.sum()),
        "PM25_gt120": int(yh.sum()),
        "pm25_r2": round(float(rm["r2"]), 4),
        "pm25_rmse": round(float(rm["rmse"]), 2),
        "pm25_mae": round(float(rm["mae"]), 2),
        "pm25_bias": round(float(np.mean(pr - y)), 2),
        "gt120_pr_auc": round(float(average_precision_score(yh, pp)), 4) if yh.sum() else None,
        "gt120_roc_auc": round(float(roc_auc_score(yh, pp)), 4) if 0 < yh.sum() < len(yh) else None,
        "gt120_prec": round(float(precision_score(yh, bg, zero_division=0) * 100), 2),
        "gt120_rec": round(float(recall_score(yh, bg, zero_division=0) * 100), 2),
        "gt120_f1": round(float(f1_score(yh, bg, zero_division=0) * 100), 2),
        "onset_N_t0_le120": int(m_risk.sum()),
        "onset_pos": int(yo.sum()),
        "onset_pr_auc": round(float(average_precision_score(yo, po)), 4) if yo.sum() else None,
        "onset_rec_at_gen_thr": round(float(recall_score(yo, b_o_gen, zero_division=0) * 100), 2) if yo.sum() else None,
        "onset_prec_at_gen_thr": round(float(precision_score(yo, b_o_gen, zero_division=0) * 100), 2) if yo.sum() else None,
        "onset_tp_at_gen_thr": int((yo & b_o_gen).sum()),
        "onset_rec_at_sens_thr": round(float(recall_score(yo, b_o_sens, zero_division=0) * 100), 2) if yo.sum() else None,
        "onset_far_at_sens_thr": round(float(((yo == 0) & (b_o_sens == 1)).sum() / max(1, (yo == 0).sum()) * 100), 2),
        "abrupt_jump25_pos": int(m_jump.sum()),
        "abrupt_jump25_rec_gen": round(float((pp[m_jump] >= thr).mean() * 100), 2) if m_jump.any() else None,
        "thr_gen": round(float(thr), 3),
        "thr_sens": round(float(thr_onset), 3),
    }


def _eval_aqi(y_r: np.ndarray, y_c: np.ndarray, pred_r: np.ndarray, p_hr: np.ndarray, p_mc01: np.ndarray, t_gen: float, t_sens: float, onset_mask: np.ndarray) -> Dict[str, Any]:
    y_h = (y_c == 2).astype(int)
    pr_c = np.clip(pred_r, 0.0, 500.0)
    rm = {
        "r2": float(r2_score(y_r, pr_c)),
        "rmse": float(np.sqrt(mean_squared_error(y_r, pr_c))),
        "mae": float(mean_absolute_error(y_r, pr_c)),
    }
    cls01 = np.argmax(np.maximum(p_mc01, 1e-6), axis=1)
    bg = (p_hr >= t_gen).astype(int)
    bs = (p_hr >= t_sens).astype(int)
    p3 = np.where(bg == 1, 2, cls01)
    tn, fp, fn, tp = confusion_matrix(y_h, bg, labels=[0, 1]).ravel()
    tns, fps, _, _ = confusion_matrix(y_h, bs, labels=[0, 1]).ravel()
    om = onset_mask & (y_h == 1)
    return {
        "N": int(len(y_r)), "HR_Pos": int(y_h.sum()),
        "r2": round(float(rm["r2"]), 4), "rmse": round(float(rm["rmse"]), 2), "mae": round(float(rm["mae"]), 2),
        "accuracy": round(float(np.mean(p3 == y_c) * 100), 2),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_c, p3) * 100), 2),
        "macro_f1": round(float(f1_score(y_c, p3, average="macro") * 100), 2),
        "hr_precision": round(float(precision_score(y_h, bg, zero_division=0) * 100), 2),
        "hr_recall": round(float(recall_score(y_h, bg, zero_division=0) * 100), 2),
        "hr_f1": round(float(f1_score(y_h, bg, zero_division=0) * 100), 2),
        "pr_auc": round(float(average_precision_score(y_h, p_hr)), 4) if y_h.sum() else None,
        "sens_recall": round(float(recall_score(y_h, bs, zero_division=0) * 100), 2),
        "sens_far_pct": round(float(fps / max(1, tns + fps) * 100), 2),
        "pm25_onset_hr_pos": int(om.sum()),
        "pm25_onset_hr_rec": round(float(bg[om].mean() * 100), 2) if om.any() else None,
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "t_gen": round(float(t_gen), 3), "t_sens": round(float(t_sens), 3),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== AirSeva V3.12 — Initial Controlled PM2.5-Onset Experiment (2022–2026 CAMS 00Z t+1) ===", flush=True)

    cams_daily = pd.read_parquet(CAMS_ADS_DAILY_CACHE)
    b38 = joblib.load(PROJECT_ROOT / "reports" / "v38_opt" / "v38_2300_bundle.joblib")
    priors, b38_feats = b38["priors"], list(b38["feats"])

    df_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v38_nextday22_supervised.parquet")
    df_enr = enrich_with_v310_features(
        enrich_with_v39_strict22_features(df_raw, pd.read_parquet(V39_24H22_CACHE)),
        pd.read_parquet(V310_NOCTURNAL_CACHE),
    )
    df_enr, cads_all_cols = attach_cams_ads_features(df_enr, cams_daily, include_causal_bias=True)
    df_fe = _prepare_v38_strict22_frame(df_enr, priors, b38_feats).sort_values(["Date", "City"]).reset_index(drop=True)

    u_raw = pd.read_parquet(DATA_PROCESSED_DIR / "v38_unseen12b_nextday22_holdout.parquet")
    u_enr = enrich_with_v310_features(
        enrich_with_v39_strict22_features(u_raw, pd.read_parquet(V39_U12B_24H22_CACHE)),
        pd.read_parquet(V310_U12B_NOCTURNAL_CACHE),
    )
    # Cold-start honesty on Unseen-12B: compare with include_causal_bias=True (strictly Target_Date_h1 <= Date-1)
    u_enr, _ = attach_cams_ads_features(u_enr, cams_daily, include_causal_bias=True)
    df_u = _prepare_v38_strict22_frame(u_enr, priors, b38_feats).sort_values(["Date", "City"]).reset_index(drop=True)

    # Feature sets (clean zero-leakage assertions)
    cads_active_all = [c for c in sorted(set(cads_all_cols)) if c in df_fe.columns and df_fe.loc[df_fe["Date"].between("2022-01-01", "2023-12-23"), c].notna().mean() >= 0.05]
    cads_nobias = [c for c in cads_active_all if c not in BIAS_COLS]
    cads_withbias = list(cads_active_all)
    feats_base = list(b38_feats)
    feats_nobias = list(dict.fromkeys(b38_feats + cads_nobias))
    feats_bias = list(dict.fromkeys(b38_feats + cads_withbias))
    _assert_clean_v312(feats_nobias)
    _assert_clean_v312(feats_bias)
    print(f"Features | Base={len(feats_base)} | +CAMS_NoBias={len(feats_nobias)} (+{len(cads_nobias)}) | +CAMS_CausalBias={len(feats_bias)} (+{len(cads_withbias)})", flush=True)

    for fc in feats_bias:
        if fc not in df_u.columns:
            df_u[fc] = np.nan

    # Chronological splits
    dt = pd.to_datetime(df_fe["Date"])
    m_tr22 = (df_fe["Date"] >= "2022-01-01") & (df_fe["Date"] <= "2023-12-23") & df_fe["cads_pm25_mean"].notna()
    m_trfh = df_fe["Date"] <= "2023-12-23"
    in_24 = dt.dt.year == 2024
    m_vo = in_24 & dt.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt.dt.day <= 23)
    m_vc = in_24 & (~m_vo) & (df_fe["Date"] <= "2024-12-23")
    m_t25 = (df_fe["Date"] >= "2025-01-01") & (df_fe["Date"] <= "2025-12-31")
    m_tall = df_fe["Date"] >= "2025-01-01"

    tr22 = df_fe[m_tr22].reset_index(drop=True)
    trfh = df_fe[m_trfh].reset_index(drop=True)
    vo = df_fe[m_vo].reset_index(drop=True)
    vc = df_fe[m_vc].reset_index(drop=True)
    t25 = df_fe[m_t25].reset_index(drop=True)
    tall = df_fe[m_tall].reset_index(drop=True)
    print(f"Splits | Tr22-23={len(tr22)} (HR={int((tr22['Tomorrow_Risk_Tier']==2).sum())}) | TrFH15-23={len(trfh)} (HR={int((trfh['Tomorrow_Risk_Tier']==2).sum())}) | ValOpt={len(vo)} | ValCalExt={len(vc)} | Test25={len(t25)} | TestAll={len(tall)} | Unseen12B={len(df_u)}", flush=True)

    def _X(d: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        return d[cols].apply(pd.to_numeric, errors="coerce")

    # =========================================================================
    # PART 1: Controlled PM2.5 Pollution-Onset Experiment (Fixed Defaults!)
    # =========================================================================
    def _fit_pm25_pair(d_tr: pd.DataFrame, cols: List[str], label: str) -> Dict[str, Any]:
        m_ok = d_tr["Tomorrow_PM2.5"].notna().to_numpy()
        X_ok = _X(d_tr.loc[m_ok], cols)
        y_ok = d_tr.loc[m_ok, "Tomorrow_PM2.5"].to_numpy(float)
        yb_ok = (y_ok > 120.0).astype(int)
        # Mild boundary emphasis for onset stability (zero synthetic data!)
        w_ok = np.where((y_ok >= 90.0) & (y_ok <= 160.0), 1.8, 1.0)
        cb_r = CatBoostRegressor(iterations=800, depth=6, learning_rate=0.04, l2_leaf_reg=6.0, random_seed=312, verbose=0, thread_count=-1).fit(X_ok, y_ok)
        cb_c = CatBoostClassifier(iterations=800, depth=6, learning_rate=0.04, l2_leaf_reg=6.0, random_seed=312, verbose=0, thread_count=-1).fit(X_ok, yb_ok, sample_weight=w_ok)
        return {"label": label, "cols": cols, "reg": cb_r, "cls": cb_c}

    print("\n[Part 1] Training 4 controlled PM2.5 models (fixed defaults, zero tuning)...", flush=True)
    pm_models = [
        _fit_pm25_pair(tr22, feats_base, "PM25_Base_NoCAMS_22_23"),
        _fit_pm25_pair(tr22, feats_nobias, "PM25_PlusCAMS_NoBias_22_23"),
        _fit_pm25_pair(tr22, feats_bias, "PM25_PlusCAMS_CausalBias_22_23"),
        _fit_pm25_pair(trfh, feats_nobias, "PM25_FullHist_CAMS_NoBias_15_23"),
        _fit_pm25_pair(trfh, feats_bias, "PM25_FullHist_CAMS_CausalBias_15_23"),
    ]

    pm_rows = []
    pm_test_preds = {}
    for mod in pm_models:
        cols = mod["cols"]
        # Calibrate exceedance blend strictly on Val-Opt 2024
        X_vo = _X(vo, cols)
        r_vo = np.clip(mod["reg"].predict(X_vo), 0.0, 999.0)
        y_vo = vo["Tomorrow_PM2.5"].to_numpy(float)
        ok_vo = np.isfinite(y_vo)
        sig_vo = float(np.clip(np.std(y_vo[ok_vo] - r_vo[ok_vo]), 12.0, 45.0))
        pe_vo = norm.cdf((r_vo - 120.0) / sig_vo)
        pc_vo = mod["cls"].predict_proba(X_vo)[:, 1]
        p_vo = 0.50 * pc_vo + 0.50 * pe_vo
        # Thresholds frozen strictly on Val-Cal-Ext 2024
        X_vc = _X(vc, cols)
        r_vc = np.clip(mod["reg"].predict(X_vc), 0.0, 999.0)
        p_vc = 0.50 * mod["cls"].predict_proba(X_vc)[:, 1] + 0.50 * norm.cdf((r_vc - 120.0) / sig_vo)
        y_vc = vc["Tomorrow_PM2.5"].to_numpy(float)
        ok_vc = np.isfinite(y_vc)
        yh_vc = (y_vc[ok_vc] > 120.0).astype(int)
        thr_g = _find_thr(yh_vc, p_vc[ok_vc], min_prec=0.852)
        thr_s = _find_sens_thr(yh_vc, p_vc[ok_vc], min_rec=0.95)

        for sp_nm, d_sp in [("val_cal_ext_2024", vc), ("test_all_2025_2026", tall), ("unseen12b_2025_2026", df_u)]:
            Xs = _X(d_sp, cols)
            rs = np.clip(mod["reg"].predict(Xs), 0.0, 999.0)
            ps = 0.50 * mod["cls"].predict_proba(Xs)[:, 1] + 0.50 * norm.cdf((rs - 120.0) / sig_vo)
            ys = pd.to_numeric(d_sp["Tomorrow_PM2.5"], errors="coerce").to_numpy(float)
            t0p = pd.to_numeric(d_sp["v38_pm25_00_22"], errors="coerce").to_numpy(float)
            ev = _eval_pm25_binary_and_onset(ys, rs, ps, t0p, thr_g, thr_s)
            pm_rows.append({"split": sp_nm, "model": mod["label"], **ev})
            if sp_nm == "test_all_2025_2026":
                pm_test_preds[mod["label"]] = {"r": rs, "p": ps, "thr_g": thr_g, "thr_s": thr_s}

    # Top 15 CAMS features for PM2.5 FullHist CausalBias classifier
    m_fh_best = pm_models[-1]
    imp_pm = pd.DataFrame({
        "feature": m_fh_best["cols"],
        "imp_reg": m_fh_best["reg"].get_feature_importance(),
        "imp_cls": m_fh_best["cls"].get_feature_importance(),
    }).sort_values("imp_cls", ascending=False)
    imp_cads_pm = imp_pm[imp_pm["feature"].str.startswith("cads_")].head(20)

    # =========================================================================
    # PART 2: Next-Day AQI > 300 & Numerical AQI vs Frozen V3.8.1_2300_Clean
    # =========================================================================
    print("[Part 2] Training initial Full-History V3.12 AQI models (no bias vs causal bias)...", flush=True)
    y_fh_r = trfh["Tomorrow_AQI"].to_numpy(float)
    y_fh_h = (trfh["Tomorrow_Risk_Tier"].astype(int) == 2).to_numpy()

    def _fit_aqi_fh(cols: List[str], label: str) -> Dict[str, Any]:
        Xf = _X(trfh, cols)
        rcb = CatBoostRegressor(iterations=1000, depth=6, learning_rate=0.04, l2_leaf_reg=6.0, random_seed=312, verbose=0, thread_count=-1).fit(Xf, y_fh_r)
        ccb = CatBoostClassifier(iterations=1000, depth=6, learning_rate=0.04, l2_leaf_reg=6.0, random_seed=312, verbose=0, thread_count=-1).fit(Xf, y_fh_h)
        return {"label": label, "cols": cols, "reg": rcb, "cls": ccb}

    aq_nb = _fit_aqi_fh(feats_nobias, "V3.12_Init_FullHist_NoBias")
    aq_cb = _fit_aqi_fh(feats_bias, "V3.12_Init_FullHist_CausalBias")

    # Frozen V3.8.1 baseline & PM2.5-onset exceedance signal from PM2.5 models
    pm_nb_fh = pm_models[3]
    pm_cb_fh = pm_models[4]

    def _pack_aqi(d: pd.DataFrame) -> Dict[str, Any]:
        s38 = _extract_signals_v38(b38, d)
        p_v38 = np.clip(np.asarray(s38["p_gen"], dtype=float), 1e-6, 1.0 - 1e-6)
        r_v38 = np.asarray(s38["r_pred"], dtype=float)
        r_nb = np.clip(aq_nb["reg"].predict(_X(d, aq_nb["cols"])), 0.0, 500.0)
        p_nb = np.clip(aq_nb["cls"].predict_proba(_X(d, aq_nb["cols"]))[:, 1], 1e-6, 1.0 - 1e-6)
        r_cb = np.clip(aq_cb["reg"].predict(_X(d, aq_cb["cols"])), 0.0, 500.0)
        p_cb = np.clip(aq_cb["cls"].predict_proba(_X(d, aq_cb["cols"]))[:, 1], 1e-6, 1.0 - 1e-6)
        # PM2.5 > 120 exceedance from PM2.5-onset specialist
        r_pm_nb = np.clip(pm_nb_fh["reg"].predict(_X(d, pm_nb_fh["cols"])), 0.0, 999.0)
        p_pm_nb = np.clip(pm_nb_fh["cls"].predict_proba(_X(d, pm_nb_fh["cols"]))[:, 1], 1e-6, 1.0 - 1e-6)
        r_pm_cb = np.clip(pm_cb_fh["reg"].predict(_X(d, pm_cb_fh["cols"])), 0.0, 999.0)
        p_pm_cb = np.clip(pm_cb_fh["cls"].predict_proba(_X(d, pm_cb_fh["cols"]))[:, 1], 1e-6, 1.0 - 1e-6)
        return {
            "r_v38": r_v38, "p_v38": p_v38, "p_mc01": np.asarray(s38["p_mc"], dtype=float)[:, :2],
            "r_nb": r_nb, "p_nb": p_nb, "r_cb": r_cb, "p_cb": p_cb,
            "r_pm_nb": r_pm_nb, "p_pm_nb": p_pm_nb, "r_pm_cb": r_pm_cb, "p_pm_cb": p_pm_cb,
            "has_cads": d["cads_pm25_mean"].notna().to_numpy(),
            "onset_mask": (pd.to_numeric(d["v38_pm25_00_22"], errors="coerce") <= 120.0).fillna(False).to_numpy(),
        }

    p_vo = _pack_aqi(vo)
    p_vc = _pack_aqi(vc)
    y_vo_r = vo["Tomorrow_AQI"].to_numpy(float)
    y_vo_h = (vo["Tomorrow_Risk_Tier"].astype(int) == 2).to_numpy()
    y_vc_c = vc["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_vc_h = (y_vc_c == 2).astype(int)

    # Fixed 1D Platt calibration per signal strictly on Val-Opt 2024 (NO search!)
    def _platt(x_vo: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
        lr = LogisticRegression(C=4.0).fit(logit(np.clip(x_vo, 1e-4, 1.0 - 1e-4)).reshape(-1, 1), y_vo_h)
        return np.clip(lr.predict_proba(logit(np.clip(x_eval, 1e-4, 1.0 - 1e-4)).reshape(-1, 1))[:, 1], 1e-6, 1.0 - 1e-6)

    # Simple fixed 40/40/20 blend (V3.8.1 / V3.12_AQI / V3.12_PM25_Onset) — ZERO tuning!
    def _modes(pk: Dict[str, Any]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        # Regress blends fitted on Val-Opt via Ridge (positive=True)
        return {
            "V3.8.1_2300_Clean": (pk["r_v38"], pk["p_v38"]),
            "V3.12_Init_FullHist_NoBias": (pk["r_nb"], _platt(p_vo["p_nb"], pk["p_nb"])),
            "V3.12_Init_FullHist_CausalBias": (pk["r_cb"], _platt(p_vo["p_cb"], pk["p_cb"])),
            "V3.12_Init_Blend_NoBias": (
                np.clip(0.50 * pk["r_v38"] + 0.50 * pk["r_nb"], 0.0, 500.0),
                0.45 * pk["p_v38"] + 0.35 * _platt(p_vo["p_nb"], pk["p_nb"]) + 0.20 * _platt(p_vo["p_pm_nb"], pk["p_pm_nb"]),
            ),
            "V3.12_Init_Blend_CausalBias": (
                np.clip(0.50 * pk["r_v38"] + 0.50 * pk["r_cb"], 0.0, 500.0),
                0.45 * pk["p_v38"] + 0.35 * _platt(p_vo["p_cb"], pk["p_cb"]) + 0.20 * _platt(p_vo["p_pm_cb"], pk["p_pm_cb"]),
            ),
        }

    m_vc = _modes(p_vc)
    t_gen_map, t_sens_map = {}, {}
    aq_rows = []
    for nm, (r_arr, p_arr) in m_vc.items():
        if nm == "V3.8.1_2300_Clean":
            tg, ts = float(b38["t_general"]), float(b38["t_sensitive"])
        else:
            tg = _find_thr(y_vc_h, p_arr, min_prec=0.852)
            ts = _find_sens_thr(y_vc_h, p_arr, min_rec=0.95)
        t_gen_map[nm], t_sens_map[nm] = tg, ts
        aq_rows.append({"split": "val_cal_ext_2024", "model": nm, **_eval_aqi(vc["Tomorrow_AQI"].to_numpy(float), y_vc_c, r_arr, p_arr, p_vc["p_mc01"], tg, ts, p_vc["onset_mask"])})

    boot_out = {}
    pm_match_rows = []
    for sp_nm, d_sp in [("test_complete_2025", t25), ("test_all_2025_2026", tall), ("unseen12b_2025_2026", df_u)]:
        pk = _pack_aqi(d_sp)
        ms = _modes(pk)
        yr = d_sp["Tomorrow_AQI"].to_numpy(float)
        yc = d_sp["Tomorrow_Risk_Tier"].astype(int).to_numpy()
        yh = (yc == 2).astype(int)
        for nm, (r_arr, p_arr) in ms.items():
            aq_rows.append({"split": sp_nm, "model": nm, **_eval_aqi(yr, yc, r_arr, p_arr, pk["p_mc01"], t_gen_map[nm], t_sens_map[nm], pk["onset_mask"])})
            if sp_nm in ("test_all_2025_2026", "unseen12b_2025_2026"):
                pm85 = _recall_at_matched_precision(yh, p_arr, 0.85)
                pm83 = _recall_at_matched_precision(yh, p_arr, 0.83)
                pm_match_rows.append({"split": sp_nm, "model": nm, "rec_at_p85": pm85["recall"], "prec_at_p85": pm85["actual_prec"], "rec_at_p83": pm83["recall"]})
        if sp_nm == "test_all_2025_2026":
            for nm in ("V3.12_Init_Blend_NoBias", "V3.12_Init_Blend_CausalBias", "V3.12_Init_FullHist_NoBias"):
                boot_out[f"{nm}_vs_V381"] = block_bootstrap_paired(
                    dates=d_sp["Date"].to_numpy(), y_true_reg=yr, y_true_cls=yh,
                    p_hr_a=ms[nm][1], t_a=t_gen_map[nm], r_a=ms[nm][0],
                    p_hr_b=ms["V3.8.1_2300_Clean"][1], t_b=t_gen_map["V3.8.1_2300_Clean"], r_b=ms["V3.8.1_2300_Clean"][0],
                    block_len=7, n_boot=1500, seed=312,
                )
            # Check O3-dominant HR events (19 events)
            gt_o3 = pd.to_numeric(d_sp["Tomorrow_O3"], errors="coerce").to_numpy(float)
            m_o3_hr = (yr > 300) & np.isfinite(gt_o3) & (gt_o3 > 168)
            o3_hr_cmp = {
                "n_events": int(m_o3_hr.sum()),
                **{nm: int((ms[nm][1][m_o3_hr] >= t_gen_map[nm]).sum()) for nm in ms},
            }

    # Save tables & JSON summary (NO champion replacement, NO zip overwrite!)
    pd.DataFrame(pm_rows).to_csv(OUT_DIR / "v312_init_pm25_onset_results.csv", index=False)
    pd.DataFrame(aq_rows).to_csv(OUT_DIR / "v312_init_aqi_comparison.csv", index=False)
    pd.DataFrame(pm_match_rows).to_csv(OUT_DIR / "v312_init_precision_matched.csv", index=False)
    imp_cads_pm.to_csv(OUT_DIR / "v312_init_top_cams_pm25_importances.csv", index=False)

    summary = {
        "experiment": "V3.12 Initial Controlled PM2.5-Onset Experiment (2022-2026 CAMS ADS 00Z t+1)",
        "cams_coverage": "SFC 20/20 quarters (100.0%), ML137 19/20 quarters (94.86%, 2022Q2 genuinely NaN)",
        "tuning": "None (fixed CatBoost defaults, simple fixed 45/35/20 blend, Val-Opt Platt only, Val-Cal-Ext threshold)",
        "pm25_onset_results": pm_rows,
        "aqi_comparison": aq_rows,
        "precision_matched": pm_match_rows,
        "o3_hr_tp_test_all": o3_hr_cmp,
        "paired_bootstrap_test_all": boot_out,
        "top_cams_pm25_importances": imp_cads_pm.to_dict(orient="records"),
        "champion_replaced": False,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "v312_init_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== PART 1: PM2.5 (>120 & SUDDEN ONSET) RESULTS (Test All 2025–2026 & Unseen-12B) ===")
    df_pm = pd.DataFrame(pm_rows)
    print(df_pm[df_pm["split"].isin(["test_all_2025_2026", "unseen12b_2025_2026"])][
        ["split", "model", "pm25_r2", "pm25_rmse", "gt120_pr_auc", "gt120_prec", "gt120_rec", "onset_pr_auc", "onset_rec_at_gen_thr", "onset_prec_at_gen_thr", "abrupt_jump25_rec_gen"]
    ].to_string(index=False))

    print("\n=== PART 2: AQI > 300 & REGRESSION COMPARISON (Test All 2025–2026 & Unseen-12B) ===")
    df_aq = pd.DataFrame(aq_rows)
    print(df_aq[df_aq["split"].isin(["test_all_2025_2026", "unseen12b_2025_2026"])][
        ["split", "model", "r2", "rmse", "accuracy", "balanced_accuracy", "macro_f1", "hr_precision", "hr_recall", "pr_auc", "sens_recall", "pm25_onset_hr_rec"]
    ].to_string(index=False))

    print("\n=== PRECISION-MATCHED RECALL ===")
    print(pd.DataFrame(pm_match_rows).to_string(index=False))
    print("\n=== O3-HR EVENTS (N=%d) ===" % o3_hr_cmp["n_events"], o3_hr_cmp)
    print(f"\nDONE in {time.time()-t0:.1f}s (existing champions UNTOUCHED).")


if __name__ == "__main__":
    main()
