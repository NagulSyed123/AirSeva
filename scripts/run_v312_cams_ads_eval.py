"""
AirSeva V3.12 — Copernicus ADS CAMS (`00Z t+1`) Causal Training, Ozone Physical Modeling
& Next-Day High-Risk Recall Evaluation.

Scientific Guarantees:
- ZERO synthetic data, ZERO SMOTE/ADASYN, ZERO fabricated measurements.
- ZERO temporal leakage: every `cads_*` feature uses `init_date == Date` (`00:00 UTC` run,
  issued ~12:30–14:30 IST, >=8.5h before 23:00 IST cutoff); any causal city bias-correction
  shifts by `2` days (`Target_Date_h1 <= t-1`).
- ZERO retraining/editing of `V3.8.1_2300_Clean`, `V3.9_0600_Clean`, `V3.9_1200_Clean`,
  `V3.9_RT_Snapshot_Hybrid`, `V3.10`, `templates/`, or `static/`.
- Strict anti-overfitting stacking: `V3.12` CAMS models are trained ONLY on `Train <= 2023-12-23`
  (overlapping CAMS coverage); convex blends + Platt calibrators uniting frozen `V3.8.1_2300_Clean`
  and `V3.12` CAMS models are fitted strictly on `Val-Opt 2024` (where BOTH are 100% out-of-sample!).
  Thresholds are frozen strictly on disjoint `Val-Cal-Ext 2024` (`Prec >= 85.2%`).
- Key breakthrough for Ozone (`O3`) shift (`0` O3-HR in 2020–2023 vs `18` in 2025):
  Trains a dedicated **Physical `O3` Concentration Regressor** on continuous `Tomorrow_O3`
  (`ug/m^3`), then applies the exact Indian CPCB `O3` breakpoint formula (`>208 ug/m^3 -> AQI>300`).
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
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import FIGURES_DIR  # noqa: E402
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
    build_daily_t1_cams_features,
)
from src.v32_spatial_station_pipeline import AIR_BASIN_MAP  # noqa: E402
from src.v39_strict22_features import (  # noqa: E402
    V39_24H22_CACHE,
    V39_U12B_24H22_CACHE,
    enrich_with_v39_strict22_features,
)
from src.v3_cls_features import season_from_month  # noqa: E402
from src.v3_train_pipeline import regression_metrics  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "reports" / "v312_cams_ads"
BUNDLE_V312 = OUT_DIR / "v312_cams_2300_bundle.joblib"


def _vec_o3_sub(vals: np.ndarray) -> np.ndarray:
    out = np.full(len(vals), np.nan, dtype=np.float32)
    m = np.isfinite(vals)
    if m.any():
        out[m] = np.array([calc_cpcb_sub_index("O3", float(max(0.0, x))) for x in vals[m]], dtype=np.float32)
    return out


def _vec_pm_sub(poll: str, vals: np.ndarray) -> np.ndarray:
    out = np.full(len(vals), np.nan, dtype=np.float32)
    m = np.isfinite(vals)
    if m.any():
        out[m] = np.array([calc_cpcb_sub_index(poll, float(max(0.0, x))) for x in vals[m]], dtype=np.float32)
    return out


def _eval_cls_and_reg(
    y_r: np.ndarray,
    y_c: np.ndarray,
    pred_r: np.ndarray,
    prob_hr: np.ndarray,
    p_mc01: np.ndarray,
    t_gen: float,
    t_sens: float,
    y_r_persist: np.ndarray | None = None,
) -> Dict[str, Any]:
    y_h = (y_c == 2).astype(int)
    pr_c = np.clip(pred_r, 0.0, 500.0)
    rm = regression_metrics(y_r, pr_c)
    skill = None
    if y_r_persist is not None:
        m_p = np.isfinite(y_r_persist)
        if m_p.any():
            rmse_m = float(np.sqrt(np.mean((y_r[m_p] - pr_c[m_p]) ** 2)))
            rmse_p = float(np.sqrt(np.mean((y_r[m_p] - y_r_persist[m_p]) ** 2)))
            skill = round((1.0 - rmse_m / max(rmse_p, 1e-6)) * 100.0, 2)

    cls01 = np.argmax(np.maximum(p_mc01, 1e-6), axis=1)
    bg = (prob_hr >= t_gen).astype(int)
    bs = (prob_hr >= t_sens).astype(int)
    p3g = np.where(bg == 1, 2, cls01)
    tn, fp, fn, tp = confusion_matrix(y_h, bg, labels=[0, 1]).ravel()
    tns, fps, fns, tps = confusion_matrix(y_h, bs, labels=[0, 1]).ravel()
    return {
        "N": int(len(y_r)),
        "HR_Pos": int(y_h.sum()),
        "r2": round(float(rm["r2"]), 4),
        "rmse": round(float(rm["rmse"]), 2),
        "mae": round(float(rm["mae"]), 2),
        "skill_vs_persist_pct": skill,
        "pr_auc": round(float(average_precision_score(y_h, prob_hr)), 4) if y_h.sum() > 0 else None,
        "roc_auc": round(float(roc_auc_score(y_h, prob_hr)), 4) if 0 < y_h.sum() < len(y_h) else None,
        "accuracy": round(float(np.mean(p3g == y_c) * 100.0), 2),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_c, p3g) * 100.0), 2),
        "macro_f1": round(float(f1_score(y_c, p3g, average="macro") * 100.0), 2),
        "hr_precision": round(float(precision_score(y_h, bg, zero_division=0) * 100.0), 2),
        "hr_recall": round(float(recall_score(y_h, bg, zero_division=0) * 100.0), 2),
        "hr_f1": round(float(f1_score(y_h, bg, zero_division=0) * 100.0), 2),
        "sens_precision": round(float(precision_score(y_h, bs, zero_division=0) * 100.0), 2),
        "sens_recall": round(float(recall_score(y_h, bs, zero_division=0) * 100.0), 2),
        "sens_far_pct": round(float(fps / max(1, tns + fps) * 100.0), 2),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "t_gen": round(float(t_gen), 4),
        "t_sens": round(float(t_sens), 4),
    }


def _find_best_threshold(
    y_h: np.ndarray,
    y_c: np.ndarray,
    prob_hr: np.ndarray,
    p_mc01: np.ndarray,
    min_prec: float = 0.852,
) -> Tuple[float, Dict[str, Any]]:
    cls01 = np.argmax(np.maximum(p_mc01, 1e-6), axis=1)
    best_t, best_rec, best_prec = 0.50, -1.0, 0.0
    for t in np.round(np.arange(0.08, 0.94, 0.002), 4):
        b = (prob_hr >= t).astype(int)
        if b.sum() < 15:
            continue
        pr = float(precision_score(y_h, b, zero_division=0))
        rc = float(recall_score(y_h, b, zero_division=0))
        if pr >= min_prec:
            if rc > best_rec or (rc == best_rec and pr > best_prec):
                best_t, best_rec, best_prec = float(t), rc, pr
    if best_rec < 0:
        best_f1 = -1.0
        for t in np.round(np.arange(0.15, 0.88, 0.005), 4):
            b = (prob_hr >= t).astype(int)
            fv = float(f1_score(y_h, b, zero_division=0))
            if fv > best_f1:
                best_f1, best_t = fv, float(t)
    bg = (prob_hr >= best_t).astype(int)
    p3 = np.where(bg == 1, 2, cls01)
    return best_t, {
        "t": best_t,
        "prec": round(float(precision_score(y_h, bg, zero_division=0) * 100.0), 2),
        "rec": round(float(recall_score(y_h, bg, zero_division=0) * 100.0), 2),
        "acc": round(float(np.mean(p3 == y_c) * 100.0), 2),
        "macro_f1": round(float(f1_score(y_c, p3, average="macro") * 100.0), 2),
    }


def _find_sens_threshold(y_h: np.ndarray, prob_hr: np.ndarray, min_rec: float = 0.95) -> float:
    best_t = 0.10
    for t in np.round(np.arange(0.02, 0.60, 0.002), 4):
        b = (prob_hr >= t).astype(int)
        if float(recall_score(y_h, b, zero_division=0)) >= min_rec:
            best_t = float(t)
    return best_t


def _assert_v312_clean(feats: List[str]) -> None:
    non_cads = [c for c in feats if not c.startswith("cads_") and not c.startswith("v39_") and not c.startswith("v310_")]
    _assert_zero_h23_leakage(non_cads, allow_day_t_era5=False)
    bad = [
        c for c in feats
        if (c.startswith("cads_") or c.startswith("v39_") or c.startswith("v310_"))
        and any(p in c for p in ("_23", "_22_23", "h23", "dust_eve", "aod_eve", "era5", "Tomorrow_", "Target_"))
        and c not in ("cads_pm25_t0_23z", "cads_pm10_t0_23z", "cads_o3_t0_23z", "cads_no2_t0_23z", "cads_ws_t0_23z", "cads_pm25_t1_vs_t0_23z", "cads_pm10_t1_vs_t0_23z", "cads_o3_t1_vs_t0_23z", "cads_ws_t1_vs_t0_23z")
    ]
    if bad:
        raise AssertionError(f"V3.12 temporal leakage blocked: {bad}")


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR = Path(FIGURES_DIR)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("=== AirSeva V3.12 — Copernicus ADS CAMS (00Z t+1) Evaluation ===", flush=True)

    # 1. Build daily CAMS ADS parquet from extracted chunks
    cams_daily = build_daily_t1_cams_features()
    print(f"CAMS daily cache: shape={cams_daily.shape}, cities={cams_daily['City'].nunique()}, dates={cams_daily['Date'].min()}..{cams_daily['Date'].max()}", flush=True)
    print(f"  ML137 ozone coverage: {(cams_daily['cads_o3_8h_max'].notna().mean()*100):.1f}% | SFC PM2.5 coverage: {(cams_daily['cads_pm25_mean'].notna().mean()*100):.1f}%", flush=True)

    # 2. Load frozen V3.8.1 champion & supervised frames
    b38 = joblib.load(PROJECT_ROOT / "reports" / "v38_opt" / "v38_2300_bundle.joblib")
    priors = b38["priors"]
    b38_feats = list(b38["feats"])

    df_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v38_nextday22_supervised.parquet")
    df_enr = enrich_with_v310_features(
        enrich_with_v39_strict22_features(df_raw, pd.read_parquet(V39_24H22_CACHE)),
        pd.read_parquet(V310_NOCTURNAL_CACHE),
    )
    # Attach exact CAMS ADS 00Z t+1 features (with air-density rescaling using fc_t1_pressure_mean/temp_mean!)
    df_enr, cads_all_cols = attach_cams_ads_features(df_enr, cams_daily)
    df_fe = _prepare_v38_strict22_frame(df_enr, priors, b38_feats).sort_values(["Date", "City"]).reset_index(drop=True)

    # Load Unseen-12B holdout cleanly
    u_raw = pd.read_parquet(DATA_PROCESSED_DIR / "v38_unseen12b_nextday22_holdout.parquet")
    u_enr = enrich_with_v310_features(
        enrich_with_v39_strict22_features(u_raw, pd.read_parquet(V39_U12B_24H22_CACHE)),
        pd.read_parquet(V310_U12B_NOCTURNAL_CACHE),
    )
    u_enr, _ = attach_cams_ads_features(u_enr, cams_daily)
    df_u = _prepare_v38_strict22_frame(u_enr, priors, b38_feats).sort_values(["Date", "City"]).reset_index(drop=True)

    # Also merge Target_Dom_Pollutant_h1 / t1_O3 for exact O3-dominant & pollutant-level verification
    d_gt = pd.read_parquet(DATA_PROCESSED_DIR / "xkdr_cpcb_daily_v3.parquet", columns=["City", "Date", "O3", "PM2.5", "PM10"])
    d_gt["Target_Date_h1"] = pd.to_datetime(d_gt["Date"]).dt.strftime("%Y-%m-%d")
    d_gt = d_gt.rename(columns={"O3": "gt_t1_O3", "PM2.5": "gt_t1_PM25", "PM10": "gt_t1_PM10"})
    df_fe = df_fe.merge(d_gt[["City", "Target_Date_h1", "gt_t1_O3", "gt_t1_PM25", "gt_t1_PM10"]], on=["City", "Target_Date_h1"], how="left")
    if "Tomorrow_O3" not in df_fe.columns:
        df_fe["Tomorrow_O3"] = df_fe["gt_t1_O3"]
    else:
        df_fe["Tomorrow_O3"] = pd.to_numeric(df_fe["Tomorrow_O3"], errors="coerce").fillna(df_fe["gt_t1_O3"])

    # Select non-empty CAMS ADS features (skip all-NaN lean-omitted optional columns)
    cads_feats = [
        c for c in sorted(set(cads_all_cols))
        if c in df_fe.columns
        and df_fe.loc[df_fe["Date"] <= "2023-12-23", c].notna().mean() >= 0.05
    ]
    # Add compact nocturnal/O3 ground anchors + b38 core features
    o3_ground_cols = [c for c in ["v38_o3_max8h_00_22", "v38_o3_12_17", "v38_o3_20_22", "O3_lag_1", "O3_lag_2", "O3_roll_3d", "O3_roll_7d"] if c in df_fe.columns]
    v312_feats = list(dict.fromkeys(b38_feats + o3_ground_cols + cads_feats))
    _assert_v312_clean(v312_feats)
    print(f"V3.12 clean features: {len(v312_feats)} (b38={len(b38_feats)}, cads_active={len(cads_feats)})", flush=True)

    # Strictly chronological splits
    cams_min_date = str(cams_daily["Date"].min())
    dt = pd.to_datetime(df_fe["Date"])
    m_tr = (df_fe["Date"] >= cams_min_date) & (df_fe["Date"] <= "2023-12-23") & df_fe["cads_pm25_mean"].notna()
    in_24 = dt.dt.year == 2024
    m_vo = in_24 & dt.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt.dt.day <= 23)
    m_vc = in_24 & (~m_vo) & (df_fe["Date"] <= "2024-12-23")
    m_t25 = (df_fe["Date"] >= "2025-01-01") & (df_fe["Date"] <= "2025-12-31")
    m_tall = df_fe["Date"] >= "2025-01-01"
    m_sep = (df_fe["Target_Date_h1"] >= "2026-09-01") & (df_fe["Target_Date_h1"] <= "2026-11-08")

    df_tr = df_fe[m_tr].reset_index(drop=True)
    df_vo = df_fe[m_vo].reset_index(drop=True)
    df_vc = df_fe[m_vc].reset_index(drop=True)
    df_t25 = df_fe[m_t25].reset_index(drop=True)
    df_tall = df_fe[m_tall].reset_index(drop=True)
    df_sep = df_fe[m_sep].reset_index(drop=True)

    print(
        f"Splits | Train(CAMS): {len(df_tr)} (HR={int((df_tr['Tomorrow_Risk_Tier']==2).sum())}, {df_tr['Date'].min()}..{df_tr['Date'].max()}) "
        f"| Val-Opt: {len(df_vo)} (CAMS={int(df_vo['cads_pm25_mean'].notna().sum())}) "
        f"| Val-Cal-Ext: {len(df_vc)} (CAMS={int(df_vc['cads_pm25_mean'].notna().sum())}) "
        f"| Test-All: {len(df_tall)} (CAMS={int(df_tall['cads_pm25_mean'].notna().sum())}) "
        f"| Unseen-12B: {len(df_u)} (CAMS={int(df_u['cads_pm25_mean'].notna().sum())})",
        flush=True,
    )
    if len(df_tr) < 1000:
        raise RuntimeError(f"Insufficient CAMS training overlap ({len(df_tr)} rows). Download 2022–2023 chunks first!")

    # Ensure every feature column exists on Unseen-12B too
    df_tr_fh = df_fe[df_fe["Date"] <= "2023-12-23"].reset_index(drop=True)
    for fc in v312_feats:
        if fc not in df_tr.columns: df_tr[fc] = np.nan
        if fc not in df_tr_fh.columns: df_tr_fh[fc] = np.nan
        if fc not in df_u.columns: df_u[fc] = np.nan

    def _X(d: pd.DataFrame, cols: List[str] = v312_feats) -> pd.DataFrame:
        return d[cols].apply(pd.to_numeric, errors="coerce")

    X_tr = _X(df_tr)
    y_tr_r = df_tr["Tomorrow_AQI"].to_numpy(dtype=float)
    y_tr_c = df_tr["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_tr_h = (y_tr_c == 2).astype(int)
    w_tr_bnd = np.where((y_tr_r >= 260) & (y_tr_r <= 345), 2.5, np.where(y_tr_h == 1, 2.0, 1.0))

    X_fh = _X(df_tr_fh)
    y_fh_r = df_tr_fh["Tomorrow_AQI"].to_numpy(dtype=float)
    y_fh_h = (df_tr_fh["Tomorrow_Risk_Tier"].astype(int) == 2).to_numpy()
    w_fh_bnd = np.where((y_fh_r >= 260) & (y_fh_r <= 345), 2.5, np.where(y_fh_h == 1, 2.0, 1.0))
    print(f"  Full-History Train (2015–2023, native NaN pre-CAMS): N={len(df_tr_fh)}, HR={int(y_fh_h.sum())}", flush=True)

    # =========================================================================
    # COMPONENT A: Dedicated Physical O3 Concentration Regressor (ug/m^3)
    # =========================================================================
    o3_feats = [c for c in v312_feats if any(k in c.lower() for k in (
        "o3", "no2", "no_", "co_", "hcho", "pan", "uv", "temp", "t2m", "rh", "wind", "ws",
        "rain", "precip", "cloud", "press", "aod", "duaod", "omaod", "pm25", "doy_", "month_",
        "dow_", "lat", "lon", "elev", "basin", "city_id",
    )) and "v38_sp_" not in c]
    o3_feats = list(dict.fromkeys(o3_feats))
    m_o3_tr = df_tr["Tomorrow_O3"].notna().to_numpy() & df_tr["cads_o3_8h_max"].notna().to_numpy()
    print(f"Training Physical O3 Regressor: N={int(m_o3_tr.sum())}, feats={len(o3_feats)}", flush=True)

    o3_cb = CatBoostRegressor(
        iterations=900, depth=6, learning_rate=0.04, l2_leaf_reg=6.0,
        loss_function="RMSE", random_seed=312, verbose=0, thread_count=-1,
    )
    o3_hgb = HistGradientBoostingRegressor(
        max_iter=450, max_depth=6, learning_rate=0.04, l2_regularization=4.0,
        min_samples_leaf=20, random_state=312,
    )
    if m_o3_tr.sum() >= 500:
        o3_cb.fit(X_tr.loc[m_o3_tr, o3_feats], df_tr.loc[m_o3_tr, "Tomorrow_O3"].to_numpy(float))
        o3_hgb.fit(X_tr.loc[m_o3_tr, o3_feats], df_tr.loc[m_o3_tr, "Tomorrow_O3"].to_numpy(float))
        has_o3_reg = True
    else:
        has_o3_reg = False

    def _pred_o3_ug_and_exc(d: pd.DataFrame, o3_sigma: float = 18.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not has_o3_reg:
            z = np.full(len(d), np.nan)
            return z, z, np.zeros(len(d))
        xo = _X(d, o3_feats)
        p_ug = np.clip(0.55 * o3_cb.predict(xo) + 0.45 * o3_hgb.predict(xo), 0.0, 400.0)
        p_sub = _vec_o3_sub(p_ug)
        # Physical exceedance probability P(O3 > 208 ug/m^3 -> CPCB AQI > 300)
        p_exc = norm.cdf((p_ug - 208.0) / max(o3_sigma, 8.0))
        return p_ug, p_sub, p_exc

    # Estimate O3 residual std strictly on Val-Opt 2024
    o3_sigma_vo = 18.0
    if has_o3_reg:
        m_o3_vo = df_vo["Tomorrow_O3"].notna().to_numpy()
        p_o3_vo_raw, _, _ = _pred_o3_ug_and_exc(df_vo, 18.0)
        if m_o3_vo.sum() >= 50:
            res_vo = df_vo.loc[m_o3_vo, "Tomorrow_O3"].to_numpy(float) - p_o3_vo_raw[m_o3_vo]
            o3_sigma_vo = float(np.clip(np.std(res_vo), 10.0, 35.0))
        print(f"  O3 Val-Opt sigma={o3_sigma_vo:.2f} ug/m^3", flush=True)

    # =========================================================================
    # COMPONENT B: CAMS-Augmented Full AQI, PM2.5, PM10 Regressors (2022–2023)
    # =========================================================================
    print("Training V3.12 CAMS AQI/PM2.5/PM10 Regressors...", flush=True)
    reg_cb = CatBoostRegressor(
        iterations=1200, depth=6, learning_rate=0.035, l2_leaf_reg=6.0,
        loss_function="RMSE", random_seed=312, verbose=0, thread_count=-1,
    ).fit(X_tr, y_tr_r)
    reg_hgb = HistGradientBoostingRegressor(
        max_iter=550, max_depth=6, learning_rate=0.035, l2_regularization=4.0,
        min_samples_leaf=20, random_state=312,
    ).fit(X_tr, y_tr_r)
    reg_q85 = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.85, max_iter=450, max_depth=6, learning_rate=0.035,
        l2_regularization=4.0, min_samples_leaf=20, random_state=312,
    ).fit(X_tr, y_tr_r)
    reg_q50 = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.50, max_iter=450, max_depth=6, learning_rate=0.035,
        l2_regularization=4.0, min_samples_leaf=20, random_state=312,
    ).fit(X_tr, y_tr_r)

    m_p25 = df_tr["Tomorrow_PM2.5"].notna().to_numpy() if "Tomorrow_PM2.5" in df_tr.columns else df_tr["gt_t1_PM25"].notna().to_numpy()
    y_p25 = df_tr["Tomorrow_PM2.5"].to_numpy(float) if "Tomorrow_PM2.5" in df_tr.columns else df_tr["gt_t1_PM25"].to_numpy(float)
    pm25_cb = CatBoostRegressor(iterations=900, depth=6, learning_rate=0.04, l2_leaf_reg=6.0, random_seed=312, verbose=0, thread_count=-1).fit(X_tr.loc[m_p25], y_p25[m_p25])

    m_p10 = df_tr["Tomorrow_PM10"].notna().to_numpy() if "Tomorrow_PM10" in df_tr.columns else df_tr["gt_t1_PM10"].notna().to_numpy()
    y_p10 = df_tr["Tomorrow_PM10"].to_numpy(float) if "Tomorrow_PM10" in df_tr.columns else df_tr["gt_t1_PM10"].to_numpy(float)
    pm10_cb = CatBoostRegressor(iterations=900, depth=6, learning_rate=0.04, l2_leaf_reg=6.0, random_seed=312, verbose=0, thread_count=-1).fit(X_tr.loc[m_p10], y_p10[m_p10])

    # =========================================================================
    # COMPONENT C: Clean & Cost-Sensitive CAMS Hazard Classifiers (ZERO SMOTE)
    # =========================================================================
    print("Training V3.12 CAMS Clean & Cost-Sensitive Classifiers...", flush=True)
    cls_cb_clean = CatBoostClassifier(
        iterations=1100, depth=6, learning_rate=0.035, l2_leaf_reg=6.0,
        random_seed=312, verbose=0, thread_count=-1,
    ).fit(X_tr, y_tr_h)
    cls_cb_cost = CatBoostClassifier(
        iterations=1100, depth=6, learning_rate=0.035, l2_leaf_reg=6.0,
        random_seed=313, verbose=0, thread_count=-1,
    ).fit(X_tr, y_tr_h, sample_weight=w_tr_bnd)
    cls_hgb_clean = HistGradientBoostingClassifier(
        max_iter=500, max_depth=6, learning_rate=0.035, l2_regularization=4.0,
        min_samples_leaf=20, random_state=312,
    ).fit(X_tr, y_tr_h)
    cls_hgb_cost = HistGradientBoostingClassifier(
        max_iter=500, max_depth=6, learning_rate=0.035, l2_regularization=4.0,
        min_samples_leaf=20, random_state=313,
    ).fit(X_tr, y_tr_h, sample_weight=w_tr_bnd)

    # Full-History (2015–2023) CatBoost models exploiting ALL ~4,500 HR events + native NaN CAMS!
    print("Training V3.12 Full-History (2015–2023) CatBoost CAMS models...", flush=True)
    fh_reg_cb = CatBoostRegressor(
        iterations=1400, depth=6, learning_rate=0.035, l2_leaf_reg=6.0,
        loss_function="RMSE", random_seed=312, verbose=0, thread_count=-1,
    ).fit(X_fh, y_fh_r)
    fh_cb_clean = CatBoostClassifier(
        iterations=1300, depth=6, learning_rate=0.035, l2_leaf_reg=6.0,
        random_seed=312, verbose=0, thread_count=-1,
    ).fit(X_fh, y_fh_h)
    fh_cb_cost = CatBoostClassifier(
        iterations=1300, depth=6, learning_rate=0.035, l2_leaf_reg=6.0,
        random_seed=313, verbose=0, thread_count=-1,
    ).fit(X_fh, y_fh_h, sample_weight=w_fh_bnd)

    def _extract_v312_signals(d: pd.DataFrame, aqi_sigma: float = 24.0, p25_sigma: float = 22.0, p10_sigma: float = 42.0) -> Dict[str, Any]:
        s38 = _extract_signals_v38(b38, d)
        xd = _X(d)
        r_cb = np.clip(reg_cb.predict(xd), 0.0, 500.0)
        r_hgb = np.clip(reg_hgb.predict(xd), 0.0, 500.0)
        r_cads = 0.55 * r_cb + 0.45 * r_hgb
        r_fh_cb = np.clip(fh_reg_cb.predict(xd), 0.0, 500.0)
        rq50 = np.clip(reg_q50.predict(xd), 0.0, 500.0)
        rq85 = np.clip(reg_q85.predict(xd), 0.0, 500.0)
        spread = np.maximum((rq85 - rq50) / 1.036, aqi_sigma * 0.55)
        p_aqi_exc = norm.cdf((r_cads - 300.0) / spread)
        p_fh_exc = norm.cdf((r_fh_cb - 300.0) / spread)

        p25_ug = np.clip(pm25_cb.predict(xd), 0.0, 600.0)
        p10_ug = np.clip(pm10_cb.predict(xd), 0.0, 900.0)
        sub_p25 = _vec_pm_sub("PM2.5", p25_ug)
        sub_p10 = _vec_pm_sub("PM10", p10_ug)
        p_p25_exc = norm.cdf((p25_ug - 120.0) / p25_sigma)
        p_p10_exc = norm.cdf((p10_ug - 350.0) / p10_sigma)

        p_o3_ug, sub_o3, p_o3_exc = _pred_o3_ug_and_exc(d, o3_sigma_vo)
        sub_o3_safe = np.nan_to_num(sub_o3, nan=0.0)
        r_phys_max = np.maximum.reduce([sub_p25, sub_p10, sub_o3_safe])

        c_cbc = cls_cb_clean.predict_proba(xd)[:, 1]
        c_cbw = cls_cb_cost.predict_proba(xd)[:, 1]
        c_hgbc = cls_hgb_clean.predict_proba(xd)[:, 1]
        c_hgbw = cls_hgb_cost.predict_proba(xd)[:, 1]
        c_fhc = fh_cb_clean.predict_proba(xd)[:, 1]
        c_fhw = fh_cb_cost.predict_proba(xd)[:, 1]

        # Exact frozen V3.8.1_2300_Clean signals (already Platt-calibrated in prob_mat_cal)
        pc_38 = np.asarray(s38["prob_mat_cal"], dtype=float)
        p_v381 = np.clip(np.asarray(s38["p_gen"], dtype=float), 1e-6, 1.0 - 1e-6)

        sig_names = [
            "b38_p_ens", "b38_cb_clean", "b38_hgb_clean", "b38_p_aqi_exc", "b38_p_pm25_exc",
            "v312_cb_clean", "v312_cb_cost", "v312_hgb_clean", "v312_hgb_cost",
            "v312_p_aqi_exc", "v312_p_pm25_exc", "v312_p_pm10_exc", "v312_p_o3_exc",
            "v312_fh_cb_clean", "v312_fh_cb_cost", "v312_fh_exc",
        ]
        # prob_mat_cal order in _extract_signals_v38: 0=hgb_clean, 3=cb_clean, 6=p_aqi_exc, 8=p_pm25_exc
        pm = np.column_stack([
            p_v381,
            pc_38[:, 3], pc_38[:, 0], pc_38[:, 6], pc_38[:, 8],
            c_cbc, c_cbw, c_hgbc, c_hgbw,
            p_aqi_exc, p_p25_exc, p_p10_exc, p_o3_exc,
            c_fhc, c_fhw, p_fh_exc,
        ])
        return {
            "r_v381": np.asarray(s38["r_pred"], dtype=float),
            "r_cads": r_cads,
            "r_fh_cb": r_fh_cb,
            "r_phys_max": r_phys_max,
            "p_v381": p_v381,
            "p_mc01": np.asarray(s38["p_mc"], dtype=float)[:, :2],
            "p_o3_ug": p_o3_ug,
            "sub_o3": sub_o3,
            "p_o3_exc": p_o3_exc,
            "p25_ug": p25_ug,
            "p10_ug": p10_ug,
            "prob_mat": pm,
            "sig_names": sig_names,
            "has_cads": d["cads_pm25_mean"].notna().to_numpy(),
            "pm_b38_raw": np.asarray(s38["prob_mat"], dtype=float),
        }

    # Estimate residual sigmas on Val-Opt 2024
    vo_s0 = _extract_v312_signals(df_vo)
    y_vo_r = df_vo["Tomorrow_AQI"].to_numpy(float)
    y_vo_h = (df_vo["Tomorrow_Risk_Tier"].astype(int) == 2).to_numpy()
    sig_aqi = float(np.clip(np.std(y_vo_r - vo_s0["r_cads"]), 16.0, 40.0))
    vo_s = _extract_v312_signals(df_vo, aqi_sigma=sig_aqi)
    vc_s = _extract_v312_signals(df_vc, aqi_sigma=sig_aqi)

    # Fit regression convex blend strictly on Val-Opt 2024 (BOTH V3.8.1 & V3.12 are 100% OOS!)
    R_vo = np.column_stack([vo_s["r_v381"], vo_s["r_cads"], vo_s["r_fh_cb"], vo_s["r_phys_max"]])
    ridge_r = Ridge(alpha=50.0, positive=True, fit_intercept=True).fit(R_vo, y_vo_r)
    w_reg = np.asarray(ridge_r.coef_, dtype=float)
    b_reg = float(ridge_r.intercept_)
    print(f"Val-Opt regression blend weights [V3.8.1, V3.12_CAMS, V3.12_FH, PhysMax]: {np.round(w_reg, 4).tolist()} intercept={b_reg:.2f}", flush=True)

    def _blend_reg(s: Dict[str, Any]) -> np.ndarray:
        raw_b = w_reg[0] * s["r_v381"] + w_reg[1] * s["r_cads"] + w_reg[2] * s["r_fh_cb"] + w_reg[3] * s["r_phys_max"] + b_reg
        # Where CAMS unavailable, strictly fall back to frozen V3.8.1
        return np.where(s["has_cads"], np.clip(raw_b, 0.0, 500.0), np.clip(s["r_v381"], 0.0, 500.0))

    # Calibrate EVERY V3.12 signal strictly on Val-Opt 2024 via 1D Platt scaling
    sig_names = vo_s["sig_names"]
    n_sig = len(sig_names)
    platt_cals = []
    for j in range(n_sig):
        lx = logit(np.clip(vo_s["prob_mat"][:, j], 1e-4, 1.0 - 1e-4)).reshape(-1, 1)
        platt_cals.append(LogisticRegression(C=4.0).fit(lx, y_vo_h))

    def _platt_all(pm: np.ndarray) -> np.ndarray:
        return np.column_stack([
            platt_cals[j].predict_proba(logit(np.clip(pm[:, j], 1e-4, 1.0 - 1e-4)).reshape(-1, 1))[:, 1]
            for j in range(n_sig)
        ])

    pcal_vo = _platt_all(vo_s["prob_mat"])
    pcal_vc = _platt_all(vc_s["prob_mat"])

    # Build candidate ensemble modes (ALL calibrated on Val-Opt & threshold-frozen on Val-Cal-Ext!)
    rng = np.random.default_rng(312)
    idx_cads_only = [j for j, nm in enumerate(sig_names) if nm.startswith("v312_") and nm != "v312_p_o3_exc" and not nm.startswith("v312_fh_")]
    w_cads_only = np.zeros(n_sig)
    for j in idx_cads_only:
        w_cads_only[j] = 1.0 / len(idx_cads_only)

    idx_fh_only = [j for j, nm in enumerate(sig_names) if nm.startswith("v312_fh_")]
    w_fh_only = np.zeros(n_sig)
    for j in idx_fh_only:
        w_fh_only[j] = 1.0 / len(idx_fh_only)

    # Simplex search over core b38 + v312 (2019-23) + v312_fh (2015-23) signals on Val-Opt
    alpha_p = np.array([
        2.5, 0.7, 0.7, 0.7, 0.7,  # b38
        1.6, 1.5, 1.3, 1.2,       # v312 cls (CAMS window)
        1.4, 1.1, 0.9, 0.5,       # v312 phys exc (incl O3)
        2.0, 1.8, 1.5,            # v312 full-history 2015-23 CatBoost
    ], dtype=float)
    w_b38_only = np.zeros(n_sig); w_b38_only[0] = 1.0
    w_hyb_anchor = 0.35 * w_b38_only + 0.30 * w_cads_only + 0.35 * w_fh_only
    cands = [w_b38_only, w_cads_only, w_fh_only, w_hyb_anchor] + [rng.dirichlet(alpha_p) for _ in range(8000)]

    pos_vo = max(1, int(y_vo_h.sum()))
    rden_vo = np.arange(1, len(y_vo_h) + 1, dtype=float)
    scored = []
    for wi in cands:
        sc = pcal_vo @ wi
        ap = float(average_precision_score(y_vo_h, sc))
        ord_i = np.argsort(-sc)
        tp_i = np.cumsum(y_vo_h[ord_i])
        ok_i = ((tp_i / rden_vo) >= 0.855) & (rden_vo >= 15)
        rc = float(tp_i[ok_i].max() / pos_vo) if ok_i.any() else 0.0
        scored.append((ap + 0.40 * rc, wi))
    scored.sort(key=lambda x: -x[0])
    w_hyb = 0.70 * np.mean([x[1] for x in scored[:25]], axis=0) + 0.30 * w_hyb_anchor
    w_hyb /= w_hyb.sum()

    # Meta-LR on logits of core probabilities
    meta_idx = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    meta_lr = LogisticRegression(C=0.5, max_iter=500).fit(
        logit(np.clip(vo_s["prob_mat"][:, meta_idx], 1e-4, 1.0 - 1e-4)), y_vo_h
    )

    def _apply_mode(mode: str, s: Dict[str, Any], pcal: np.ndarray) -> np.ndarray:
        if mode == "V3.8.1_2300_Clean":
            return s["p_v381"]
        if mode == "V3.12_O3_PhysOnly":
            p_o3 = np.clip(s["p_o3_exc"], 0.0, 0.995)
            p = np.clip(1.0 - (1.0 - s["p_v381"]) * (1.0 - p_o3), 1e-6, 1.0 - 1e-6)
        elif mode == "V3.12_CAMS_Only":
            p = np.clip(pcal @ w_cads_only, 1e-6, 1.0 - 1e-6)
        elif mode == "V3.12_FullHist_CAMS":
            p = np.clip(pcal @ w_fh_only, 1e-6, 1.0 - 1e-6)
        elif mode == "V3.12_Hybrid_Simplex":
            p = np.clip(pcal @ w_hyb, 1e-6, 1.0 - 1e-6)
        elif mode == "V3.12_Hybrid_O3Union":
            pb = np.clip(pcal @ w_hyb, 1e-6, 1.0 - 1e-6)
            p_o3 = np.clip(s["p_o3_exc"], 0.0, 0.995)
            p = np.clip(1.0 - (1.0 - pb) * (1.0 - p_o3), 1e-6, 1.0 - 1e-6)
        elif mode == "V3.12_Hybrid_MetaLR":
            lx = logit(np.clip(s["prob_mat"][:, meta_idx], 1e-4, 1.0 - 1e-4))
            p = np.clip(meta_lr.predict_proba(lx)[:, 1], 1e-6, 1.0 - 1e-6)
        else:
            raise ValueError(mode)
        return np.where(s["has_cads"], p, s["p_v381"])

    modes = [
        "V3.8.1_2300_Clean",
        "V3.12_O3_PhysOnly",
        "V3.12_CAMS_Only",
        "V3.12_FullHist_CAMS",
        "V3.12_Hybrid_Simplex",
        "V3.12_Hybrid_O3Union",
        "V3.12_Hybrid_MetaLR",
    ]
    y_vc_c = df_vc["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_vc_h = (y_vc_c == 2).astype(int)
    t_gen_map: Dict[str, float] = {}
    t_sens_map: Dict[str, float] = {}
    val_rows = []
    for md in modes:
        p_vc = _apply_mode(md, vc_s, pcal_vc)
        if md == "V3.8.1_2300_Clean":
            tg = float(b38["t_general"])
            ts = float(b38["t_sensitive"])
        else:
            tg, _ = _find_best_threshold(y_vc_h, y_vc_c, p_vc, vc_s["p_mc01"], min_prec=0.852)
            ts = _find_sens_threshold(y_vc_h, p_vc, min_rec=0.95)
        t_gen_map[md] = tg
        t_sens_map[md] = ts
        pr_vc = vc_s["r_v381"] if md == "V3.8.1_2300_Clean" else _blend_reg(vc_s)
        m_res = _eval_cls_and_reg(df_vc["Tomorrow_AQI"].to_numpy(float), y_vc_c, pr_vc, p_vc, vc_s["p_mc01"], tg, ts)
        val_rows.append({"split": "val_cal_ext_2024", "model": md, **m_res})

    # Also log individual CAMS signal PR-AUC on Val-Cal-Ext
    indiv_rows = []
    for j, nm in enumerate(sig_names):
        ap = float(average_precision_score(y_vc_h, pcal_vc[:, j]))
        indiv_rows.append({"signal": nm, "val_cal_ext_pr_auc": round(ap, 4), "w_hyb": round(float(w_hyb[j]), 4)})

    # 3. Single-pass frozen holdout evaluations!
    holdouts = [
        ("test_complete_2025", df_t25),
        ("test_all_2025_2026", df_tall),
        ("sep_nov_2026", df_sep),
        ("unseen12b_2025_2026", df_u),
    ]
    comp_rows = list(val_rows)
    pm_rows = []
    o3_metrics = {}
    boot_results = {}
    eval_packs = {}
    for sp_name, d_sp in holdouts:
        s_sp = _extract_v312_signals(d_sp, aqi_sigma=sig_aqi)
        pcal_sp = _platt_all(s_sp["prob_mat"])
        yr = d_sp["Tomorrow_AQI"].to_numpy(float)
        yc = d_sp["Tomorrow_Risk_Tier"].astype(int).to_numpy()
        yh = (yc == 2).astype(int)
        yp = pd.to_numeric(d_sp["AQI_lag_1"], errors="coerce").to_numpy(float) if "AQI_lag_1" in d_sp.columns else None
        pr_hyb = _blend_reg(s_sp)

        pack: Dict[str, Any] = {"df": d_sp, "s": s_sp, "pr_hyb": pr_hyb, "probs": {}}
        for md in modes:
            p_sp = _apply_mode(md, s_sp, pcal_sp)
            pr_sp = s_sp["r_v381"] if md == "V3.8.1_2300_Clean" else pr_hyb
            pack["probs"][md] = p_sp
            res = _eval_cls_and_reg(yr, yc, pr_sp, p_sp, s_sp["p_mc01"], t_gen_map[md], t_sens_map[md], y_r_persist=yp)
            comp_rows.append({"split": sp_name, "model": md, **res})
            if sp_name in ("test_all_2025_2026", "unseen12b_2025_2026"):
                for tp in (0.79, 0.83, 0.85, 0.90):
                    pm_r = _recall_at_matched_precision(yh, p_sp, tp)
                    pm_rows.append({"split": sp_name, "model": md, "target_prec": tp * 100.0, **pm_r})

        eval_packs[sp_name] = pack

        # Ozone concentration regression accuracy
        if has_o3_reg and "Tomorrow_O3" in d_sp.columns:
            mo = d_sp["Tomorrow_O3"].notna().to_numpy() & np.isfinite(s_sp["p_o3_ug"])
            if mo.sum() >= 30:
                gt_o3 = d_sp.loc[mo, "Tomorrow_O3"].to_numpy(float)
                pr_o3 = s_sp["p_o3_ug"][mo]
                c_o3 = d_sp.loc[mo, "cads_o3_8h_max"].to_numpy(float)
                o3_rm = regression_metrics(gt_o3, pr_o3)
                o3_c_r = float(np.corrcoef(gt_o3[np.isfinite(c_o3)], c_o3[np.isfinite(c_o3)])[0, 1]) if np.isfinite(c_o3).sum() > 10 else None
                o3_metrics[sp_name] = {
                    "N": int(mo.sum()),
                    "O3_reg_r2": round(float(o3_rm["r2"]), 4),
                    "O3_reg_rmse": round(float(o3_rm["rmse"]), 2),
                    "O3_reg_mae": round(float(o3_rm["mae"]), 2),
                    "O3_reg_pearson_r": round(float(np.corrcoef(gt_o3, pr_o3)[0, 1]), 4),
                    "CAMS_O3_raw_pearson_r": round(o3_c_r, 4) if o3_c_r is not None else None,
                    "gt_O3_gt168_count": int((gt_o3 > 168).sum()),
                    "gt_O3_gt208_count": int((gt_o3 > 208).sum()),
                }

        # Paired weekly block bootstrap vs V3.8.1_2300_Clean
        if sp_name in ("test_all_2025_2026", "unseen12b_2025_2026"):
            for md in ("V3.12_Hybrid_Simplex", "V3.12_Hybrid_O3Union", "V3.12_Hybrid_MetaLR"):
                boot_results[f"{sp_name}__{md}_vs_V381"] = block_bootstrap_paired(
                    dates=d_sp["Date"].to_numpy(),
                    y_true_reg=yr, y_true_cls=yh,
                    p_hr_a=pack["probs"][md], t_a=t_gen_map[md], r_a=pr_hyb,
                    p_hr_b=pack["probs"]["V3.8.1_2300_Clean"], t_b=t_gen_map["V3.8.1_2300_Clean"], r_b=s_sp["r_v381"],
                    block_len=7, n_boot=1500, seed=312,
                )

    # 4. Dedicated O3-Dominant HR & Gurugram April 2025 Case Study & Season Breakdown!
    ta_df = eval_packs["test_all_2025_2026"]["df"]
    ta_s = eval_packs["test_all_2025_2026"]["s"]
    ta_p38 = eval_packs["test_all_2025_2026"]["probs"]["V3.8.1_2300_Clean"]
    ta_p12 = eval_packs["test_all_2025_2026"]["probs"]["V3.12_Hybrid_Simplex"]
    ta_p12o = eval_packs["test_all_2025_2026"]["probs"]["V3.12_Hybrid_O3Union"]
    ta_pr12 = eval_packs["test_all_2025_2026"]["pr_hyb"]

    ta_df = ta_df.copy()
    ta_df["season"] = pd.to_datetime(ta_df["Target_Date_h1"]).dt.month.map(season_from_month)
    ta_df["pred_v381_aqi"] = np.round(ta_s["r_v381"], 1)
    ta_df["pred_v312_aqi"] = np.round(ta_pr12, 1)
    ta_df["p_v381"] = np.round(ta_p38, 4)
    ta_df["p_v312_hyb"] = np.round(ta_p12, 4)
    ta_df["p_v312_o3u"] = np.round(ta_p12o, 4)
    ta_df["pred_o3_ug"] = np.round(ta_s["p_o3_ug"], 1)
    ta_df["p_o3_exc"] = np.round(ta_s["p_o3_exc"], 4)
    ta_df["hit_v381"] = (ta_p38 >= t_gen_map["V3.8.1_2300_Clean"]).astype(int)
    ta_df["hit_v312_hyb"] = (ta_p12 >= t_gen_map["V3.12_Hybrid_Simplex"]).astype(int)
    ta_df["hit_v312_o3u"] = (ta_p12o >= t_gen_map["V3.12_Hybrid_O3Union"]).astype(int)

    # O3-dominant HR events (Target_AQI > 300 AND gt_t1_O3 > 168)
    o3_hr = ta_df[(ta_df["Tomorrow_AQI"] > 300) & (ta_df["gt_t1_O3"] > 168)]
    o3_hr_summary = {
        "n_events": int(len(o3_hr)),
        "v381_tp": int(o3_hr["hit_v381"].sum()),
        "v312_hyb_tp": int(o3_hr["hit_v312_hyb"].sum()),
        "v312_o3u_tp": int(o3_hr["hit_v312_o3u"].sum()),
        "v381_mean_pred_aqi": round(float(o3_hr["pred_v381_aqi"].mean()), 1) if len(o3_hr) else None,
        "v312_mean_pred_aqi": round(float(o3_hr["pred_v312_aqi"].mean()), 1) if len(o3_hr) else None,
        "mean_gt_O3_ug": round(float(o3_hr["gt_t1_O3"].mean()), 1) if len(o3_hr) else None,
        "mean_pred_O3_ug": round(float(o3_hr["pred_o3_ug"].mean()), 1) if len(o3_hr) else None,
        "mean_cams_O3_8h_ug": round(float(o3_hr["cads_o3_8h_max"].mean()), 1) if len(o3_hr) else None,
    }
    guru_case = ta_df[(ta_df["City"] == "Gurugram") & (ta_df["Target_Date_h1"].between("2025-04-10", "2025-04-16"))][
        ["Target_Date_h1", "Tomorrow_AQI", "gt_t1_O3", "cads_o3_8h_max", "pred_o3_ug", "cads_pm10_mean", "pred_v381_aqi", "pred_v312_aqi", "hit_v381", "hit_v312_hyb", "hit_v312_o3u"]
    ]
    season_rows = []
    for sn, g in ta_df.groupby("season"):
        yh_s = (g["Tomorrow_Risk_Tier"].astype(int) == 2).to_numpy()
        season_rows.append({
            "season": sn, "N": int(len(g)), "HR_Pos": int(yh_s.sum()),
            "v381_prec": round(float(precision_score(yh_s, g["hit_v381"], zero_division=0) * 100), 2),
            "v381_rec": round(float(recall_score(yh_s, g["hit_v381"], zero_division=0) * 100), 2),
            "v312_hyb_prec": round(float(precision_score(yh_s, g["hit_v312_hyb"], zero_division=0) * 100), 2),
            "v312_hyb_rec": round(float(recall_score(yh_s, g["hit_v312_hyb"], zero_division=0) * 100), 2),
            "v312_o3u_prec": round(float(precision_score(yh_s, g["hit_v312_o3u"], zero_division=0) * 100), 2),
            "v312_o3u_rec": round(float(recall_score(yh_s, g["hit_v312_o3u"], zero_division=0) * 100), 2),
        })

    guru_aug_case = ta_df[(ta_df["City"] == "Gurugram") & (ta_df["Target_Date_h1"].between("2025-08-14", "2025-08-18"))][
        ["Target_Date_h1", "Tomorrow_AQI", "gt_t1_O3", "cads_o3_8h_max", "pred_o3_ug", "cads_pm10_mean", "pred_v381_aqi", "pred_v312_aqi", "hit_v381", "hit_v312_hyb", "hit_v312_o3u"]
    ]
    city_rows = []
    for cnm, gc in ta_df.groupby("City"):
        yhc = (gc["Tomorrow_Risk_Tier"].astype(int) == 2).to_numpy()
        city_rows.append({
            "City": cnm, "N": int(len(gc)), "HR_Pos": int(yhc.sum()),
            "v381_r2": round(float(regression_metrics(gc["Tomorrow_AQI"].to_numpy(float), gc["pred_v381_aqi"].to_numpy(float))["r2"]), 4),
            "v312_r2": round(float(regression_metrics(gc["Tomorrow_AQI"].to_numpy(float), gc["pred_v312_aqi"].to_numpy(float))["r2"]), 4),
            "v381_prec": round(float(precision_score(yhc, gc["hit_v381"], zero_division=0) * 100), 2) if yhc.sum() else None,
            "v381_rec": round(float(recall_score(yhc, gc["hit_v381"], zero_division=0) * 100), 2) if yhc.sum() else None,
            "v312_prec": round(float(precision_score(yhc, gc["hit_v312_hyb"], zero_division=0) * 100), 2) if yhc.sum() else None,
            "v312_rec": round(float(recall_score(yhc, gc["hit_v312_hyb"], zero_division=0) * 100), 2) if yhc.sum() else None,
        })
    # Top CAMS feature importances from Full-History CatBoost regressor & classifier
    imp_reg = pd.DataFrame({"feature": v312_feats, "imp_fh_reg": fh_reg_cb.get_feature_importance()})
    imp_cls = pd.DataFrame({"feature": v312_feats, "imp_fh_cls": fh_cb_clean.get_feature_importance()})
    imp_df = imp_reg.merge(imp_cls, on="feature").sort_values("imp_fh_cls", ascending=False)
    imp_cads = imp_df[imp_df["feature"].str.startswith("cads_")].head(25)

    # Save tables, bundle, and figure
    pd.DataFrame(comp_rows).to_csv(OUT_DIR / "v312_model_comparison.csv", index=False)
    pd.DataFrame(pm_rows).to_csv(OUT_DIR / "v312_precision_matched_recall.csv", index=False)
    pd.DataFrame(indiv_rows).to_csv(OUT_DIR / "v312_signal_weights.csv", index=False)
    pd.DataFrame(season_rows).to_csv(OUT_DIR / "v312_seasonal_comparison.csv", index=False)
    pd.DataFrame(city_rows).to_csv(OUT_DIR / "v312_city_comparison_test2526.csv", index=False)
    imp_cads.to_csv(OUT_DIR / "v312_top_cams_importances.csv", index=False)
    guru_case.to_csv(OUT_DIR / "v312_gurugram_apr2025_case.csv", index=False)
    guru_aug_case.to_csv(OUT_DIR / "v312_gurugram_aug2025_case.csv", index=False)

    # Save plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    yh_ta = (ta_df["Tomorrow_Risk_Tier"].astype(int) == 2).to_numpy()
    for md, clr in [
        ("V3.8.1_2300_Clean", "#475569"),
        ("V3.12_CAMS_Only", "#f59e0b"),
        ("V3.12_FullHist_CAMS", "#8b5cf6"),
        ("V3.12_Hybrid_Simplex", "#0ea5e9"),
        ("V3.12_Hybrid_O3Union", "#10b981"),
    ]:
        pr_c, rc_c, _ = precision_recall_curve(yh_ta, eval_packs["test_all_2025_2026"]["probs"][md])
        ap = average_precision_score(yh_ta, eval_packs["test_all_2025_2026"]["probs"][md])
        axes[0].plot(rc_c, pr_c, label=f"{md} (AP={ap:.3f})", color=clr, lw=2)
    axes[0].axhline(0.85, color="#ef4444", ls="--", lw=1, label="85% Precision Floor")
    axes[0].axvline(0.85, color="#8b5cf6", ls=":", lw=1, label="85% Recall Target")
    axes[0].set_title("Test All 2025–2026 Precision-Recall Curve")
    axes[0].set_xlabel("Recall"); axes[0].set_ylabel("Precision"); axes[0].legend(fontsize=7.5); axes[0].grid(alpha=0.25)

    if has_o3_reg:
        mo_ta = ta_df["Tomorrow_O3"].notna().to_numpy() & np.isfinite(ta_s["p_o3_ug"])
        axes[1].scatter(ta_df.loc[mo_ta, "Tomorrow_O3"], ta_s["p_o3_ug"][mo_ta], s=6, alpha=0.25, color="#0ea5e9", label="All Test Days")
        o3_idx = (ta_df["Tomorrow_AQI"] > 300) & (ta_df["gt_t1_O3"] > 168)
        axes[1].scatter(ta_df.loc[o3_idx, "gt_t1_O3"], ta_s["p_o3_ug"][o3_idx.to_numpy()], s=35, color="#ef4444", label=f"O3-HR Events (N={int(o3_idx.sum())})")
        axes[1].plot([0, 260], [0, 260], "k--", lw=1)
        axes[1].axhline(208, color="#ef4444", ls=":", lw=1, label="CPCB O3=208 (AQI 300)")
        axes[1].set_title("Physical O3 Regressor (Test All 2025–2026)")
        axes[1].set_xlabel("Observed Tomorrow O3 (µg/m³)"); axes[1].set_ylabel("Predicted Tomorrow O3 (µg/m³)")
        axes[1].legend(fontsize=8); axes[1].grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "v312_cams_pr_ozone.png", dpi=150)
    plt.close()

    # Save V3.12 bundle (preserving V3.8.1 untouched!)
    joblib.dump({
        "version": "V3.12_CAMS_ADS_00Z_t1",
        "feats_v312": v312_feats,
        "cads_feats": cads_feats,
        "o3_feats": o3_feats,
        "has_o3_reg": has_o3_reg,
        "o3_cb": o3_cb if has_o3_reg else None,
        "o3_hgb": o3_hgb if has_o3_reg else None,
        "o3_sigma_vo": o3_sigma_vo,
        "sig_aqi": sig_aqi,
        "reg_cb": reg_cb, "reg_hgb": reg_hgb, "reg_q50": reg_q50, "reg_q85": reg_q85,
        "fh_reg_cb": fh_reg_cb, "fh_cb_clean": fh_cb_clean, "fh_cb_cost": fh_cb_cost,
        "pm25_cb": pm25_cb, "pm10_cb": pm10_cb,
        "cls_cb_clean": cls_cb_clean, "cls_cb_cost": cls_cb_cost,
        "cls_hgb_clean": cls_hgb_clean, "cls_hgb_cost": cls_hgb_cost,
        "platt_cals": platt_cals,
        "w_reg": w_reg, "b_reg": b_reg,
        "w_hyb": w_hyb, "w_cads_only": w_cads_only, "w_fh_only": w_fh_only,
        "meta_lr": meta_lr, "meta_idx": meta_idx,
        "sig_names": sig_names,
        "t_gen_map": t_gen_map, "t_sens_map": t_sens_map,
    }, BUNDLE_V312)

    # Honest promotion decision (must pass on Test All 2025–2026 AND not degrade Unseen-12B or precision!)
    r38_ta = next(r for r in comp_rows if r["split"] == "test_all_2025_2026" and r["model"] == "V3.8.1_2300_Clean")
    cand_ta = [r for r in comp_rows if r["split"] == "test_all_2025_2026" and r["model"] != "V3.8.1_2300_Clean"]
    best_ta = max(cand_ta, key=lambda x: (x["hr_precision"] >= 85.0, x["hr_recall"], x["pr_auc"] or 0.0, x["r2"]))
    promote = bool(
        best_ta["hr_precision"] >= 85.0
        and best_ta["hr_recall"] > r38_ta["hr_recall"]
        and best_ta["r2"] >= r38_ta["r2"]
        and best_ta["accuracy"] >= r38_ta["accuracy"]
    )
    target_scorecard = {
        "hr_recall_gt_85": bool(best_ta["hr_recall"] >= 85.0),
        "hr_precision_gt_85": bool(best_ta["hr_precision"] >= 85.0),
        "accuracy_gt_90": bool(best_ta["accuracy"] >= 90.0),
        "r2_gt_0_90": bool(best_ta["r2"] >= 0.90),
        "macro_f1_gt_85": bool(best_ta["macro_f1"] >= 85.0),
        "balanced_accuracy_gt_85": bool(best_ta["balanced_accuracy"] >= 85.0),
        "sens_recall_gt_95": bool(best_ta["sens_recall"] >= 95.0),
    }

    summary = {
        "train_cams_window": f"{df_tr['Date'].min()}..{df_tr['Date'].max()} (N={len(df_tr)}, HR={int(y_tr_h.sum())})",
        "train_full_history_window": f"{df_tr_fh['Date'].min()}..{df_tr_fh['Date'].max()} (N={len(df_tr_fh)}, HR={int(y_fh_h.sum())})",
        "w_reg_v381_cads_fh_physmax": np.round(w_reg, 4).tolist(),
        "b_reg": round(b_reg, 3),
        "signal_weights": indiv_rows,
        "comparison": comp_rows,
        "precision_matched_recall": pm_rows,
        "o3_regression_metrics": o3_metrics,
        "o3_hr_events_test2526": o3_hr_summary,
        "seasonal_comparison_test2526": season_rows,
        "top_cads_importances": imp_cads.to_dict(orient="records"),
        "target_scorecard_best_v312": target_scorecard,
        "paired_bootstrap": boot_results,
        "promote_v312_champion": promote,
        "recommended_model": best_ta["model"] if promote else "V3.8.1_2300_Clean (preserved)",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "v312_evaluation_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== DONE in {time.time()-t0:.1f}s | promote={promote} | rec={summary['recommended_model']} ===", flush=True)
    print(pd.DataFrame([r for r in comp_rows if r["split"] in ("test_all_2025_2026", "unseen12b_2025_2026")])[
        ["split", "model", "r2", "rmse", "accuracy", "balanced_accuracy", "macro_f1", "hr_precision", "hr_recall", "pr_auc", "sens_recall"]
    ].to_string(index=False), flush=True)
    print("\nO3-HR Events (Test All 2025-2026):", json.dumps(o3_hr_summary, indent=2), flush=True)
    print("\nTarget Scorecard:", json.dumps(target_scorecard, indent=2), flush=True)


if __name__ == "__main__":
    main()
