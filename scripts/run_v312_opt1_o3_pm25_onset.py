"""
AirSeva V3.12 — Option 1: Physical Ozone Concentration Regressor, Dedicated PM2.5 Pollution-Onset
Classifier, and Fixed 3-Class Paired Block Bootstrap.

Strict Governance:
- ZERO new downloads (uses existing 2022–2026 CAMS ADS 00Z t+1 cache: 20/20 sfc, 19/20 ml137).
- ZERO synthetic data, ZERO SMOTE/ADASYN, ZERO UI changes, ZERO champion replacement.
- Explicitly treats `2025–2026` as a DEVELOPMENT BENCHMARK (previously inspected), NOT a fresh test.
- Model calibration & threshold selection performed EXCLUSIVELY on chronological `2024` validation
  (`Val-Opt` odd months day<=23, `Val-Cal-Ext` remaining <=2024-12-23).
- Uses EXACT `s38["p_sen"]` for `V3.8.1_2300_Clean` sensitive recall (reproducing 94.21%, fixing the
  earlier `p_gen` bug that reported 91.98%).
- Excludes leaky `O3_roll_3d` / `O3_roll_7d` / `O3(t)` / `O3_24h` (verified to include Day-t hour 23)
  from the Physical O3 Regressor, using strictly `<=22:59 IST` ground + `<= t-1` lags + `00Z t+1` CAMS.
- Fixes 3-class paired 7-day block bootstrap (passing 3-class `yc` in {0,1,2} and exact `p_mc01` tiering).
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
from scipy.special import logit
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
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

from config import FIGURES_DIR  # noqa: E402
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
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "reports" / "v312_cams_ads" / "opt1"
LEAKY_O3_COLS = {
    "O3", "O3_24h", "O3_roll_3d", "O3_roll_7d", "O3_diff_1d", "O3_minus_roll7",
    "O3_evening_20_23", "O3_last2h_22_23", "O3_evening_minus_mean",
    "O3_evening_minus_afternoon", "O3_evening_ratio_afternoon", "sub_idx_O3",
    "O3_hours_valid", "O3_hourly_std", "O3_diurnal_amp",
}


def _vec_o3_sub(vals: np.ndarray) -> np.ndarray:
    out = np.full(len(vals), np.nan, dtype=np.float32)
    m = np.isfinite(vals)
    if m.any():
        out[m] = np.array([calc_cpcb_sub_index("O3", float(max(0.0, x))) for x in vals[m]], dtype=np.float32)
    return out


def _add_clean_o3_lags(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar-indexed clean O3 3D/7D rolling means strictly from `v38_o3_max8h_00_22` (<=22:59 IST)."""
    out = df.copy()
    out["_dt"] = pd.to_datetime(out["Date"])
    out = out.sort_values(["City", "_dt"]).reset_index(drop=True)
    r3 = np.full(len(out), np.nan, dtype=np.float32)
    r7 = np.full(len(out), np.nan, dtype=np.float32)
    l2 = np.full(len(out), np.nan, dtype=np.float32)
    l7 = np.full(len(out), np.nan, dtype=np.float32)
    for _, g in out.groupby("City", sort=False):
        idx = g.index.to_numpy()
        s = pd.Series(pd.to_numeric(g["v38_o3_max8h_00_22"], errors="coerce").to_numpy(dtype=float), index=g["_dt"])
        r3[idx] = s.rolling("3D", min_periods=1).mean().to_numpy(dtype=np.float32)
        r7[idx] = s.rolling("7D", min_periods=2).mean().to_numpy(dtype=np.float32)
        # Calendar-exact shift for lag 2 & lag 7 (strictly <= Date-2 / Date-7)
        s_map = pd.Series(pd.to_numeric(g["v38_o3_max8h_00_22"], errors="coerce").to_numpy(dtype=float), index=g["_dt"]).groupby(level=0).last()
        l2[idx] = (g["_dt"] - pd.Timedelta(days=2)).map(s_map).to_numpy(dtype=np.float32)
        l7[idx] = (g["_dt"] - pd.Timedelta(days=7)).map(s_map).to_numpy(dtype=np.float32)
    out["v312_o3_clean_roll3"] = r3
    out["v312_o3_clean_roll7"] = r7
    out["v312_o3_clean_lag2"] = l2
    out["v312_o3_clean_lag7"] = l7
    out["v312_o3_clean_diff1"] = (pd.to_numeric(out["v38_o3_max8h_00_22"], errors="coerce") - pd.to_numeric(out["O3_lag_1"], errors="coerce")).astype(np.float32)
    return out.drop(columns=["_dt"])


def _assert_clean_feats(feats: List[str]) -> None:
    bad_o3 = [c for c in feats if c in LEAKY_O3_COLS]
    if bad_o3:
        raise AssertionError(f"Leaky hour-23 O3 feature blocked: {bad_o3}")
    non_ext = [c for c in feats if not c.startswith(("cads_", "v39_", "v310_", "v312_"))]
    _assert_zero_h23_leakage(non_ext, allow_day_t_era5=False)
    bad = [
        c for c in feats
        if c.startswith(("cads_", "v312_"))
        and any(p in c for p in ("_23", "h23", "dust_eve", "aod_eve", "era5", "Tomorrow_", "Target_"))
    ]
    if bad:
        raise AssertionError(f"Leakage pattern blocked: {bad}")


def _find_thr(y_h: np.ndarray, prob: np.ndarray, min_prec: float = 0.852) -> float:
    best_t, best_r = 0.50, -1.0
    for t in np.round(np.arange(0.08, 0.96, 0.002), 4):
        b = (prob >= t).astype(int)
        if b.sum() < 15:
            continue
        if float(precision_score(y_h, b, zero_division=0)) >= min_prec:
            r = float(recall_score(y_h, b, zero_division=0))
            if r > best_r:
                best_r, best_t = r, float(t)
    if best_r < 0:
        best_f = -1.0
        for t in np.round(np.arange(0.15, 0.88, 0.005), 4):
            fv = float(f1_score(y_h, (prob >= t).astype(int), zero_division=0))
            if fv > best_f:
                best_f, best_t = fv, float(t)
    return best_t


def _find_sens_thr(y_h: np.ndarray, prob: np.ndarray, min_rec: float = 0.95) -> float:
    best_t = 0.02
    for t in np.round(np.arange(0.005, 0.55, 0.002), 4):
        if float(recall_score(y_h, (prob >= t).astype(int), zero_division=0)) >= min_rec:
            best_t = float(t)
    return best_t


def _paired_3class_block_bootstrap(
    dates: np.ndarray,
    y_true_reg: np.ndarray,
    y_true_cls3: np.ndarray,
    p_hr_a: np.ndarray,
    t_a: float,
    r_a: np.ndarray,
    p_mc01_a: np.ndarray,
    p_hr_b: np.ndarray,
    t_b: float,
    r_b: np.ndarray,
    p_mc01_b: np.ndarray,
    block_len: int = 7,
    n_boot: int = 2000,
    seed: int = 312,
) -> Dict[str, Any]:
    """Exact 3-class paired moving-block bootstrap matching `argmax(p_mc01)` tiering."""
    assert set(np.unique(y_true_cls3)).issubset({0, 1, 2}) and int(np.sum(y_true_cls3 == 2)) > 0, (
        "Bootstrap requires 3-class integer labels {0,1,2} with class-2 High-Risk positives!"
    )
    rng = np.random.default_rng(seed)
    d_str = pd.Series(dates).astype(str).to_numpy()
    uniq_dates = np.sort(np.unique(d_str))
    date_to_idx = {d: np.where(d_str == d)[0] for d in uniq_dates}
    n_d = len(uniq_dates)
    n_blocks = int(np.ceil(n_d / block_len))
    max_start = max(0, n_d - block_len)

    cls01_a = np.argmax(np.maximum(p_mc01_a, 1e-6), axis=1)
    cls01_b = np.argmax(np.maximum(p_mc01_b, 1e-6), axis=1)
    bg_a = (p_hr_a >= t_a).astype(int)
    bg_b = (p_hr_b >= t_b).astype(int)
    p3_a = np.where(bg_a == 1, 2, cls01_a)
    p3_b = np.where(bg_b == 1, 2, cls01_b)
    y_hr = (y_true_cls3 == 2).astype(int)

    ma: Dict[str, List[float]] = {k: [] for k in ("acc", "bal_acc", "macro_f1", "hr_prec", "hr_rec", "hr_f1", "r2", "rmse")}
    dl: Dict[str, List[float]] = {k: [] for k in ("d_acc", "d_bal_acc", "d_macro_f1", "d_hr_prec", "d_hr_rec", "d_hr_f1", "d_r2", "d_rmse")}

    for _ in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = np.concatenate([date_to_idx[uniq_dates[s + o]] for s in starts for o in range(block_len) if s + o < n_d])
        yr, yc, yh = y_true_reg[idx], y_true_cls3[idx], y_hr[idx]

        def _stats(ra: np.ndarray, ba: np.ndarray, t3: np.ndarray) -> Tuple[float, float, float, float, float, float, float, float]:
            tp = int(np.sum((ba == 1) & (yh == 1)))
            fp = int(np.sum((ba == 1) & (yh == 0)))
            fn = int(np.sum((ba == 0) & (yh == 1)))
            pr = tp / max(1, tp + fp) * 100.0
            rc = tp / max(1, tp + fn) * 100.0
            hf = 2 * pr * rc / max(1e-9, pr + rc)
            acc = float(np.mean(t3 == yc) * 100.0)
            bal = float(np.mean([float(np.mean(t3[yc == k] == k)) if np.any(yc == k) else 1.0 for k in (0, 1, 2)]) * 100.0)
            f1s = []
            for k in (0, 1, 2):
                tpk = np.sum((t3 == k) & (yc == k))
                fpk = np.sum((t3 == k) & (yc != k))
                fnk = np.sum((t3 != k) & (yc == k))
                f1s.append((2 * tpk) / max(1.0, 2 * tpk + fpk + fnk))
            mf1 = float(np.mean(f1s) * 100.0)
            r2v = float(r2_score(yr, ra)) if np.var(yr) > 1e-6 else 0.0
            rmv = float(np.sqrt(mean_squared_error(yr, ra)))
            return acc, bal, mf1, pr, rc, hf, r2v, rmv

        sa = _stats(r_a[idx], bg_a[idx], p3_a[idx])
        sb = _stats(r_b[idx], bg_b[idx], p3_b[idx])
        for k, va, vb in zip(ma.keys(), sa, sb):
            ma[k].append(va)
            dl[f"d_{k}"].append(va - vb)

    def _ci(arr: List[float], dig: int = 2) -> Dict[str, float]:
        a = np.asarray(arr, dtype=float)
        return {"mean": round(float(a.mean()), dig), "ci_low": round(float(np.percentile(a, 2.5)), dig), "ci_high": round(float(np.percentile(a, 97.5)), dig)}

    return {
        "n_unique_dates": int(n_d),
        "block_len_days": block_len,
        "n_boot": n_boot,
        "metrics_ci": {k: _ci(v, 4 if k == "r2" else 2) for k, v in ma.items()},
        "paired_delta_A_minus_B": {k: _ci(v, 4 if k == "d_r2" else 2) for k, v in dl.items()},
    }


def _eval_aqi_full(
    y_r: np.ndarray,
    y_c: np.ndarray,
    pred_r: np.ndarray,
    p_gen: np.ndarray,
    p_sen: np.ndarray,
    p_mc01: np.ndarray,
    t_gen: float,
    t_sens: float,
    onset_mask: np.ndarray,
    o3_hr_mask: np.ndarray,
) -> Dict[str, Any]:
    y_h = (y_c == 2).astype(int)
    pr_c = np.clip(pred_r, 0.0, 500.0)
    cls01 = np.argmax(np.maximum(p_mc01, 1e-6), axis=1)
    bg = (p_gen >= t_gen).astype(int)
    bs = (p_sen >= t_sens).astype(int)
    p3 = np.where(bg == 1, 2, cls01)
    tn, fp, fn, tp = confusion_matrix(y_h, bg, labels=[0, 1]).ravel()
    tns, fps, _, _ = confusion_matrix(y_h, bs, labels=[0, 1]).ravel()
    om = onset_mask & (y_h == 1)
    return {
        "N": int(len(y_r)), "HR_Pos": int(y_h.sum()),
        "r2": round(float(r2_score(y_r, pr_c)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_r, pr_c))), 2),
        "mae": round(float(mean_absolute_error(y_r, pr_c)), 2),
        "accuracy": round(float(np.mean(p3 == y_c) * 100.0), 2),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_c, p3) * 100.0), 2),
        "macro_f1": round(float(f1_score(y_c, p3, average="macro") * 100.0), 2),
        "hr_precision": round(float(precision_score(y_h, bg, zero_division=0) * 100.0), 2),
        "hr_recall": round(float(recall_score(y_h, bg, zero_division=0) * 100.0), 2),
        "hr_f1": round(float(f1_score(y_h, bg, zero_division=0) * 100.0), 2),
        "pr_auc": round(float(average_precision_score(y_h, p_gen)), 4) if y_h.sum() else None,
        "roc_auc": round(float(roc_auc_score(y_h, p_gen)), 4) if 0 < y_h.sum() < len(y_h) else None,
        "sens_recall": round(float(recall_score(y_h, bs, zero_division=0) * 100.0), 2),
        "sens_far_pct": round(float(fps / max(1, tns + fps) * 100.0), 2),
        "pm25_onset_hr_pos": int(om.sum()),
        "pm25_onset_hr_rec": round(float(bg[om].mean() * 100.0), 2) if om.any() else None,
        "o3_hr_pos": int(o3_hr_mask.sum()),
        "o3_hr_tp": int(bg[o3_hr_mask].sum()) if o3_hr_mask.any() else 0,
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "t_gen": round(float(t_gen), 4), "t_sens": round(float(t_sens), 4),
    }


def _onset_at_far(y_on: np.ndarray, p_on: np.ndarray, max_far: float) -> Dict[str, Any]:
    neg = (y_on == 0)
    pos = max(1, int(y_on.sum()))
    best_r, best_p, best_t, best_f = 0.0, 0.0, 1.0, 0.0
    for t in np.quantile(p_on, np.linspace(0.50, 0.999, 250)):
        b = (p_on >= t).astype(int)
        far = float((b & neg).sum() / max(1, int(neg.sum())))
        if far <= max_far:
            r = float((b & (y_on == 1)).sum() / pos)
            if r >= best_r:
                best_r = r
                best_p = float(precision_score(y_on, b, zero_division=0))
                best_t = float(t)
                best_f = far
    return {
        "max_far_pct": round(max_far * 100, 1),
        "actual_far_pct": round(best_f * 100, 2),
        "rec_pct": round(best_r * 100, 2),
        "prec_pct": round(best_p * 100, 2),
        "thr": round(best_t, 4),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR = Path(FIGURES_DIR)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("=== AirSeva V3.12 Option 1: Physical O3 Regressor + PM2.5-Onset Specialist + Fixed 3-Class Bootstrap ===", flush=True)

    cams_daily = pd.read_parquet(CAMS_ADS_DAILY_CACHE)
    b38 = joblib.load(PROJECT_ROOT / "reports" / "v38_opt" / "v38_2300_bundle.joblib")
    priors, b38_feats = b38["priors"], list(b38["feats"])

    df_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v38_nextday22_supervised.parquet")
    df_enr = enrich_with_v310_features(
        enrich_with_v39_strict22_features(df_raw, pd.read_parquet(V39_24H22_CACHE)),
        pd.read_parquet(V310_NOCTURNAL_CACHE),
    )
    df_enr, cads_all = attach_cams_ads_features(df_enr, cams_daily, include_causal_bias=True)
    df_fe = _add_clean_o3_lags(_prepare_v38_strict22_frame(df_enr, priors, b38_feats))
    df_fe = df_fe.sort_values(["Date", "City"]).reset_index(drop=True)

    u_raw = pd.read_parquet(DATA_PROCESSED_DIR / "v38_unseen12b_nextday22_holdout.parquet")
    u_enr = enrich_with_v310_features(
        enrich_with_v39_strict22_features(u_raw, pd.read_parquet(V39_U12B_24H22_CACHE)),
        pd.read_parquet(V310_U12B_NOCTURNAL_CACHE),
    )
    u_enr, _ = attach_cams_ads_features(u_enr, cams_daily, include_causal_bias=True)
    df_u = _add_clean_o3_lags(_prepare_v38_strict22_frame(u_enr, priors, b38_feats))
    df_u = df_u.sort_values(["Date", "City"]).reset_index(drop=True)

    # Clean active CAMS features (verified zero-leakage)
    cads_active = [c for c in sorted(set(cads_all)) if c in df_fe.columns and df_fe.loc[df_fe["Date"].between("2022-01-01", "2023-12-23"), c].notna().mean() >= 0.05]
    # Note: remove raw unweighted legacy alias if duplicated? Keep cads_o3_interp8h_est & cads_o3_tw_mean explicitly!
    cads_clean = [c for c in cads_active if c not in ("cads_o3_8h_max", "cads_co_8h_max")]

    o3_base_feats = [
        c for c in [
            "v38_o3_max8h_00_22", "v38_o3_12_17", "v38_o3_20_22",
            "O3_lag_1", "v312_o3_clean_lag2", "v312_o3_clean_lag7",
            "v312_o3_clean_roll3", "v312_o3_clean_roll7", "v312_o3_clean_diff1",
            "v38_no2_00_22", "v38_no2_12_16", "v38_no2_20_22", "NO2_lag_1",
            "v38_pm25_00_22", "v38_pm10_00_22", "v38_gmet_temp_00_22", "v38_gmet_temp_12_16",
            "v38_gmet_rh_00_22", "v38_gmet_ws_00_22", "v38_gmet_ws_12_16", "v38_gmet_sr_00_22",
            "v38_gmet_rf_00_22", "v38_gmet_bp_00_22",
            "fc_t1_temp_mean", "fc_t1_temp_12_17", "fc_t1_rh_mean", "fc_t1_rh_12_17",
            "fc_t1_wind_mean", "fc_t1_ws_12_17", "fc_t1_cloud_mean", "fc_t1_precip_sum",
            "fc_t1_rain_flag", "fc_t1_pressure_mean",
            "doy_sin", "doy_cos", "month_sin", "month_cos", "dow_sin", "dow_cos", "is_weekend",
            "latitude", "longitude", "elevation_m", "city_id", "v38_basin_id",
        ] if c in df_fe.columns
    ]
    o3_cams_extra = [
        c for c in [
            "cads_o3_interp8h_est", "cads_o3_tw_mean", "cads_o3_peak_11_14", "cads_o3_mean",
            "cads_o3_max", "cads_o3_aft", "cads_o3_aft_max", "cads_o3_eve", "cads_o3_roll3",
            "cads_o3_8h_max_diff1", "cads_o3_8h_max_basin_bg", "cads_o3_jump_vs_t0",
            "cads_sub_o3_8h", "cads_o3_minus_pm_sub", "cads_o3_is_dominant", "cads_ox_ug",
            "cads_no2_mean", "cads_no2_aft", "cads_no2_ngt", "cads_no2_eve",
            "cads_co_interp8h_est", "cads_so2_mean", "cads_pm25_tw_mean", "cads_aod_mean",
            "cads_duaod_max", "cads_omaod_mean", "cads_has_ml137",
        ] if c in df_fe.columns
    ]
    o3_cams_feats = list(dict.fromkeys(o3_base_feats + o3_cams_extra))
    pm_base_feats = list(b38_feats)
    pm_cams_feats = list(dict.fromkeys(b38_feats + cads_clean))

    _assert_clean_feats(o3_base_feats)
    _assert_clean_feats(o3_cams_feats)
    _assert_clean_feats(pm_cams_feats)
    print(f"Verified clean feature sets | O3_Base={len(o3_base_feats)} | O3_CAMS={len(o3_cams_feats)} | PM_Base={len(pm_base_feats)} | PM_CAMS={len(pm_cams_feats)}", flush=True)

    for fc in list(set(o3_cams_feats + pm_cams_feats)):
        if fc not in df_u.columns:
            df_u[fc] = np.nan

    # Chronological splits (2025-2026 explicitly labeled DEVELOPMENT BENCHMARK!)
    dt = pd.to_datetime(df_fe["Date"])
    m_trfh = df_fe["Date"] <= "2023-12-23"
    m_tr22 = (df_fe["Date"] >= "2022-01-01") & m_trfh & df_fe["cads_pm25_mean"].notna()
    in_24 = dt.dt.year == 2024
    m_vo = in_24 & dt.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt.dt.day <= 23)
    m_vc = in_24 & (~m_vo) & (df_fe["Date"] <= "2024-12-23")
    m_t25 = (df_fe["Date"] >= "2025-01-01") & (df_fe["Date"] <= "2025-12-31")
    m_tall = df_fe["Date"] >= "2025-01-01"

    trfh = df_fe[m_trfh].reset_index(drop=True)
    tr22 = df_fe[m_tr22].reset_index(drop=True)
    vo = df_fe[m_vo].reset_index(drop=True)
    vc = df_fe[m_vc].reset_index(drop=True)
    t25 = df_fe[m_t25].reset_index(drop=True)
    tall = df_fe[m_tall].reset_index(drop=True)

    def _X(d: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        return d[cols].apply(pd.to_numeric, errors="coerce")

    # =========================================================================
    # PART A: Physical Ozone Concentration Regressor (Continuous Tomorrow_O3 ug/m3)
    # =========================================================================
    print("\n[Part A] Training Physical O3 Concentration Regressors (clean <=22:59 IST + 00Z t+1 CAMS)...", flush=True)
    m_o3_fh = trfh["Tomorrow_O3"].notna().to_numpy()
    m_o3_22 = tr22["Tomorrow_O3"].notna().to_numpy() & tr22["cads_o3_interp8h_est"].notna().to_numpy()

    o3_base_cb = CatBoostRegressor(iterations=900, depth=6, learning_rate=0.04, l2_leaf_reg=6.0, random_seed=312, verbose=0, thread_count=-1).fit(_X(trfh.loc[m_o3_fh], o3_base_feats), trfh.loc[m_o3_fh, "Tomorrow_O3"].to_numpy(float))
    o3_base_hg = HistGradientBoostingRegressor(max_iter=450, max_depth=6, learning_rate=0.04, l2_regularization=4.0, min_samples_leaf=20, random_state=312).fit(_X(trfh.loc[m_o3_fh], o3_base_feats), trfh.loc[m_o3_fh, "Tomorrow_O3"].to_numpy(float))

    o3_c22_cb = CatBoostRegressor(iterations=900, depth=6, learning_rate=0.04, l2_leaf_reg=6.0, random_seed=312, verbose=0, thread_count=-1).fit(_X(tr22.loc[m_o3_22], o3_cams_feats), tr22.loc[m_o3_22, "Tomorrow_O3"].to_numpy(float))
    o3_c22_hg = HistGradientBoostingRegressor(max_iter=450, max_depth=6, learning_rate=0.04, l2_regularization=4.0, min_samples_leaf=20, random_state=312).fit(_X(tr22.loc[m_o3_22], o3_cams_feats), tr22.loc[m_o3_22, "Tomorrow_O3"].to_numpy(float))

    o3_cfh_cb = CatBoostRegressor(iterations=1000, depth=6, learning_rate=0.04, l2_leaf_reg=6.0, random_seed=312, verbose=0, thread_count=-1).fit(_X(trfh.loc[m_o3_fh], o3_cams_feats), trfh.loc[m_o3_fh, "Tomorrow_O3"].to_numpy(float))
    o3_cfh_hg = HistGradientBoostingRegressor(max_iter=450, max_depth=6, learning_rate=0.04, l2_regularization=4.0, min_samples_leaf=20, random_state=312).fit(_X(trfh.loc[m_o3_fh], o3_cams_feats), trfh.loc[m_o3_fh, "Tomorrow_O3"].to_numpy(float))

    def _pred_o3(cb, hg, d: pd.DataFrame, cols: List[str]) -> np.ndarray:
        xd = _X(d, cols)
        return np.clip(0.55 * cb.predict(xd) + 0.45 * hg.predict(xd), 0.0, 400.0)

    o3_models = [
        ("O3_Base_NoCAMS_15_23", o3_base_cb, o3_base_hg, o3_base_feats),
        ("O3_PlusCAMS_22_23", o3_c22_cb, o3_c22_hg, o3_cams_feats),
        ("O3_FullHist_CAMS_15_23", o3_cfh_cb, o3_cfh_hg, o3_cams_feats),
    ]
    o3_rows = []
    o3_sigmas: Dict[str, float] = {}
    o3_cal_q90: Dict[str, float] = {}
    for nm, mcb, mhg, cols in o3_models:
        p_vo = _pred_o3(mcb, mhg, vo, cols)
        y_vo = pd.to_numeric(vo["Tomorrow_O3"], errors="coerce").to_numpy(float)
        ok_v = np.isfinite(y_vo)
        res_v = y_vo[ok_v] - p_vo[ok_v]
        # Heteroscedastic-aware upper residual std from Val-Opt 2024 (use full std + positive tail check)
        sig_v = float(np.clip(np.std(res_v), 8.0, 35.0))
        o3_sigmas[nm] = sig_v
        o3_cal_q90[nm] = float(np.quantile(res_v, 0.90))
        for sp_nm, d_sp in [("val_cal_ext_2024", vc), ("dev_bench_2025_2026", tall), ("dev_unseen12b_2025_2026", df_u)]:
            ys = pd.to_numeric(d_sp["Tomorrow_O3"], errors="coerce").to_numpy(float)
            ok = np.isfinite(ys)
            if ok.sum() < 20:
                continue
            ps = _pred_o3(mcb, mhg, d_sp, cols)[ok]
            yo = ys[ok]
            # Evaluate high-O3 (>168 ug/m3 = AQI > 200) and severe-O3 (>208 ug/m3 = AQI > 300)
            p_gt168 = norm.cdf((ps - 168.0) / sig_v)
            p_gt208 = norm.cdf((ps - 208.0) / sig_v)
            # Flag predicted O3 > 168 & > 208 directly via physical breakpoint!
            o3_rows.append({
                "split": sp_nm, "model": nm, "N": int(ok.sum()),
                "r2": round(float(r2_score(yo, ps)), 4),
                "rmse": round(float(np.sqrt(mean_squared_error(yo, ps))), 2),
                "mae": round(float(mean_absolute_error(yo, ps)), 2),
                "bias": round(float(np.mean(ps - yo)), 2),
                "pearson_r": round(float(np.corrcoef(yo, ps)[0, 1]), 4),
                "val_opt_sigma": round(sig_v, 2),
                "gt168_pos": int((yo > 168.0).sum()),
                "gt168_pr_auc": round(float(average_precision_score((yo > 168.0).astype(int), p_gt168)), 4) if (yo > 168.0).any() else None,
                "gt168_mean_pred_ug": round(float(ps[yo > 168.0].mean()), 1) if (yo > 168.0).any() else None,
                "gt168_max_pred_ug": round(float(ps[yo > 168.0].max()), 1) if (yo > 168.0).any() else None,
                "gt208_pos": int((yo > 208.0).sum()),
                "gt208_pr_auc": round(float(average_precision_score((yo > 208.0).astype(int), p_gt208)), 4) if (yo > 208.0).any() else None,
                "gt208_mean_pred_ug": round(float(ps[yo > 208.0].mean()), 1) if (yo > 208.0).any() else None,
                "gt208_max_pred_ug": round(float(ps[yo > 208.0].max()), 1) if (yo > 208.0).any() else None,
                "gt208_hit_at_p10": int((p_gt208[yo > 208.0] >= 0.10).sum()) if (yo > 208.0).any() else 0,
                "gt208_fa_at_p10": int((p_gt208[yo <= 208.0] >= 0.10).sum()),
            })

    # Inspect exact 19 O3-HR events on Dev Benchmark 2025-2026
    p_o3_ta_best = _pred_o3(o3_cfh_cb, o3_cfh_hg, tall, o3_cams_feats)
    p_o3_ta_base = _pred_o3(o3_base_cb, o3_base_hg, tall, o3_base_feats)
    p_o3_exc_ta = norm.cdf((p_o3_ta_best - 208.0) / o3_sigmas["O3_FullHist_CAMS_15_23"])
    o3_gt_ta = pd.to_numeric(tall["Tomorrow_O3"], errors="coerce").to_numpy(float)
    m_o3_hr_ta = (tall["Tomorrow_AQI"].to_numpy(float) > 300.0) & np.isfinite(o3_gt_ta) & (o3_gt_ta > 168.0)
    o3_case_df = tall.loc[m_o3_hr_ta, ["City", "Target_Date_h1", "Tomorrow_AQI", "Tomorrow_O3", "v38_o3_max8h_00_22", "cads_o3_interp8h_est", "cads_o3_tw_mean", "cads_pm10_mean"]].copy()
    o3_case_df["pred_o3_base_ug"] = np.round(p_o3_ta_base[m_o3_hr_ta], 1)
    o3_case_df["pred_o3_cams_ug"] = np.round(p_o3_ta_best[m_o3_hr_ta], 1)
    o3_case_df["pred_o3_sub_cams"] = np.round(_vec_o3_sub(p_o3_ta_best[m_o3_hr_ta]), 1)
    o3_case_df["p_o3_gt208"] = np.round(p_o3_exc_ta[m_o3_hr_ta], 4)

    # =========================================================================
    # PART B: Dedicated PM2.5 Pollution-Onset Classifier (At-Risk t0 <= 120 ug/m3)
    # =========================================================================
    print("[Part B] Training Dedicated PM2.5 Pollution-Onset Classifiers (at-risk t0 <= 120 ug/m3, ZERO SMOTE)...", flush=True)
    t0_pm_fh = pd.to_numeric(trfh["v38_pm25_00_22"], errors="coerce").to_numpy(float)
    y_pm_fh = pd.to_numeric(trfh["Tomorrow_PM2.5"], errors="coerce").to_numpy(float)
    m_on_fh = np.isfinite(t0_pm_fh) & (t0_pm_fh <= 120.0) & np.isfinite(y_pm_fh)
    y_on_fh = (y_pm_fh[m_on_fh] > 120.0).astype(int)
    # Mild boundary emphasis near onset (t0 in 70..120 or actual jump >= 25) — ZERO synthetic rows
    w_on_fh = np.where((y_on_fh == 1) & ((y_pm_fh[m_on_fh] - t0_pm_fh[m_on_fh]) >= 25.0), 2.5, np.where(y_on_fh == 1, 1.8, 1.0))

    print(f"  At-risk PM2.5 onset Train (2015–2023, t0<=120): N={int(m_on_fh.sum())}, onset_pos={int(y_on_fh.sum())} ({100*y_on_fh.mean():.2f}%)", flush=True)

    # 1. Onset Base (No CAMS)
    on_base_cb = CatBoostClassifier(iterations=900, depth=6, learning_rate=0.035, l2_leaf_reg=8.0, random_seed=312, verbose=0, thread_count=-1).fit(_X(trfh.loc[m_on_fh], pm_base_feats), y_on_fh)
    on_base_hg = HistGradientBoostingClassifier(max_iter=450, max_depth=6, learning_rate=0.035, l2_regularization=6.0, min_samples_leaf=25, random_state=312).fit(_X(trfh.loc[m_on_fh], pm_base_feats), y_on_fh)

    # 2. Onset Specialist (+ CAMS 00Z t+1, clean log-loss & mild cost-weighted)
    on_cams_cb = CatBoostClassifier(iterations=900, depth=6, learning_rate=0.035, l2_leaf_reg=8.0, random_seed=312, verbose=0, thread_count=-1).fit(_X(trfh.loc[m_on_fh], pm_cams_feats), y_on_fh)
    on_cams_cbw = CatBoostClassifier(iterations=900, depth=6, learning_rate=0.035, l2_leaf_reg=8.0, random_seed=313, verbose=0, thread_count=-1).fit(_X(trfh.loc[m_on_fh], pm_cams_feats), y_on_fh, sample_weight=w_on_fh)
    on_cams_hg = HistGradientBoostingClassifier(max_iter=450, max_depth=6, learning_rate=0.035, l2_regularization=6.0, min_samples_leaf=25, random_state=312).fit(_X(trfh.loc[m_on_fh], pm_cams_feats), y_on_fh)

    # 3. Also clean FullHist PM2.5 regressor + CAMS AQI regressor for seamless hybrid blending
    m_pfh = np.isfinite(y_pm_fh)
    pm_fh_reg = CatBoostRegressor(iterations=900, depth=6, learning_rate=0.04, l2_leaf_reg=6.0, random_seed=312, verbose=0, thread_count=-1).fit(_X(trfh.loc[m_pfh], pm_cams_feats), y_pm_fh[m_pfh])
    aq_fh_reg = CatBoostRegressor(iterations=1000, depth=6, learning_rate=0.04, l2_leaf_reg=6.0, random_seed=312, verbose=0, thread_count=-1).fit(_X(trfh, pm_cams_feats), trfh["Tomorrow_AQI"].to_numpy(float))
    aq_fh_cls = CatBoostClassifier(iterations=1000, depth=6, learning_rate=0.04, l2_leaf_reg=6.0, random_seed=312, verbose=0, thread_count=-1).fit(_X(trfh, pm_cams_feats), (trfh["Tomorrow_Risk_Tier"].astype(int) == 2).to_numpy())

    def _p_onset_base(d: pd.DataFrame) -> np.ndarray:
        xd = _X(d, pm_base_feats)
        return 0.55 * on_base_cb.predict_proba(xd)[:, 1] + 0.45 * on_base_hg.predict_proba(xd)[:, 1]

    def _p_onset_cams(d: pd.DataFrame) -> np.ndarray:
        xd = _X(d, pm_cams_feats)
        return 0.40 * on_cams_cb.predict_proba(xd)[:, 1] + 0.30 * on_cams_cbw.predict_proba(xd)[:, 1] + 0.30 * on_cams_hg.predict_proba(xd)[:, 1]

    # Evaluate PM2.5 onset strictly on the at-risk subpopulation (t0 <= 120 ug/m3)
    onset_rows = []
    for sp_nm, d_sp in [("val_cal_ext_2024", vc), ("dev_bench_2025_2026", tall), ("dev_unseen12b_2025_2026", df_u)]:
        t0p = pd.to_numeric(d_sp["v38_pm25_00_22"], errors="coerce").to_numpy(float)
        yp = pd.to_numeric(d_sp["Tomorrow_PM2.5"], errors="coerce").to_numpy(float)
        mr = np.isfinite(t0p) & (t0p <= 120.0) & np.isfinite(yp)
        y_on = (yp[mr] > 120.0).astype(int)
        p_b = _p_onset_base(d_sp)[mr]
        p_c = _p_onset_cams(d_sp)[mr]
        # Also V3.8.1 probability on exact same at-risk onset subset!
        s38_sp = _extract_signals_v38(b38, d_sp)
        p_38 = np.asarray(s38_sp["p_gen"], dtype=float)[mr]
        for mdl_nm, pr_arr in [("V3.8.1_p_gen_on_PM25_onset", p_38), ("Onset_Base_NoCAMS", p_b), ("Onset_Specialist_CAMS", p_c), ("Onset_Blend_50_50_Base_CAMS", 0.5 * p_b + 0.5 * p_c)]:
            f05 = _onset_at_far(y_on, pr_arr, 0.005)
            f10 = _onset_at_far(y_on, pr_arr, 0.010)
            f30 = _onset_at_far(y_on, pr_arr, 0.030)
            onset_rows.append({
                "split": sp_nm, "model": mdl_nm,
                "N_at_risk": int(mr.sum()), "onset_pos": int(y_on.sum()),
                "pr_auc": round(float(average_precision_score(y_on, pr_arr)), 4),
                "roc_auc": round(float(roc_auc_score(y_on, pr_arr)), 4),
                "rec_at_far0.5": f05["rec_pct"], "prec_at_far0.5": f05["prec_pct"],
                "rec_at_far1.0": f10["rec_pct"], "prec_at_far1.0": f10["prec_pct"],
                "rec_at_far3.0": f30["rec_pct"], "prec_at_far3.0": f30["prec_pct"],
            })

    # =========================================================================
    # PART C: Combined Next-Day AQI Evaluation + EXACT s38["p_sen"] + Fixed 3-Class Bootstrap
    # =========================================================================
    print("[Part C] Evaluating combined AQI>300 models (ALL thresholds frozen on 2024 Val ONLY)...", flush=True)

    def _pack_all(d: pd.DataFrame) -> Dict[str, Any]:
        s38 = _extract_signals_v38(b38, d)
        xd = _X(d, pm_cams_feats)
        p_o3_ug = _pred_o3(o3_cfh_cb, o3_cfh_hg, d, o3_cams_feats)
        p_o3_exc = norm.cdf((p_o3_ug - 208.0) / o3_sigmas["O3_FullHist_CAMS_15_23"])
        p_on_c = _p_onset_cams(d)
        r_aq = np.clip(aq_fh_reg.predict(xd), 0.0, 500.0)
        p_aq = np.clip(aq_fh_cls.predict_proba(xd)[:, 1], 1e-6, 1.0 - 1e-6)
        r_pm = np.clip(pm_fh_reg.predict(xd), 0.0, 999.0)
        t0p = pd.to_numeric(d["v38_pm25_00_22"], errors="coerce").to_numpy(float)
        o3_gt = pd.to_numeric(d["Tomorrow_O3"], errors="coerce").to_numpy(float)
        return {
            "r_v38": np.asarray(s38["r_pred"], dtype=float),
            "p_v38": np.clip(np.asarray(s38["p_gen"], dtype=float), 1e-6, 1.0 - 1e-6),
            "p_v38_sen": np.clip(np.asarray(s38["p_sen"], dtype=float), 1e-6, 1.0 - 1e-6),
            "p_mc01": np.asarray(s38["p_mc"], dtype=float)[:, :2],
            "r_aq": r_aq, "p_aq": p_aq, "r_pm": r_pm,
            "p_on_c": np.clip(p_on_c, 1e-6, 1.0 - 1e-6),
            "p_o3_ug": p_o3_ug, "p_o3_exc": np.clip(p_o3_exc, 1e-6, 0.995),
            "onset_mask": np.isfinite(t0p) & (t0p <= 120.0),
            "o3_hr_mask": (d["Tomorrow_AQI"].to_numpy(float) > 300.0) & np.isfinite(o3_gt) & (o3_gt > 168.0),
        }

    pk_vo = _pack_all(vo)
    pk_vc = _pack_all(vc)
    y_vo_h = (vo["Tomorrow_Risk_Tier"].astype(int) == 2).to_numpy()
    y_vc_c = vc["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_vc_h = (y_vc_c == 2).astype(int)

    # Fit 1D Platt calibrators strictly on Val-Opt 2024 (NO hyperparameter search!)
    lr_aq = LogisticRegression(C=4.0).fit(logit(np.clip(pk_vo["p_aq"], 1e-4, 1 - 1e-4)).reshape(-1, 1), y_vo_h)
    lr_on = LogisticRegression(C=4.0).fit(logit(np.clip(pk_vo["p_on_c"], 1e-4, 1 - 1e-4)).reshape(-1, 1), y_vo_h)

    def _pl(lr, arr: np.ndarray) -> np.ndarray:
        return np.clip(lr.predict_proba(logit(np.clip(arr, 1e-4, 1 - 1e-4)).reshape(-1, 1))[:, 1], 1e-6, 1.0 - 1e-6)

    def _build_modes(pk: Dict[str, Any]) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        paq_cal = _pl(lr_aq, pk["p_aq"])
        pon_cal = _pl(lr_on, pk["p_on_c"])
        # Gate onset specialist cleanly onto at-risk rows (t0 <= 120), keep general AQI/V3.8.1 otherwise
        p_pm_hyb = np.where(
            pk["onset_mask"],
            0.40 * pk["p_v38"] + 0.30 * paq_cal + 0.30 * pon_cal,
            0.55 * pk["p_v38"] + 0.45 * paq_cal,
        )
        p_o3_only_union = np.clip(1.0 - (1.0 - pk["p_v38"]) * (1.0 - pk["p_o3_exc"]), 1e-6, 1.0 - 1e-6)
        p_comb = np.clip(1.0 - (1.0 - p_pm_hyb) * (1.0 - pk["p_o3_exc"]), 1e-6, 1.0 - 1e-6)
        # Sensitive probability preserves exact V3.8.1 sensitive anchor + CAMS onset/ozone lift
        p_sen_pm = np.clip(np.maximum(pk["p_v38_sen"], p_pm_hyb), 1e-6, 1.0 - 1e-6)
        p_sen_o3 = np.clip(1.0 - (1.0 - pk["p_v38_sen"]) * (1.0 - pk["p_o3_exc"]), 1e-6, 1.0 - 1e-6)
        p_sen_comb = np.clip(1.0 - (1.0 - p_sen_pm) * (1.0 - pk["p_o3_exc"]), 1e-6, 1.0 - 1e-6)
        r_hyb = np.clip(0.50 * pk["r_v38"] + 0.50 * pk["r_aq"], 0.0, 500.0)
        return {
            "V3.8.1_2300_Clean": (pk["r_v38"], pk["p_v38"], pk["p_v38_sen"]),
            "V3.12_O3_PhysUnion_Only": (pk["r_v38"], p_o3_only_union, p_sen_o3),
            "V3.12_PM25_Onset_Blend": (r_hyb, p_pm_hyb, p_sen_pm),
            "V3.12_Opt1_Combined": (r_hyb, p_comb, p_sen_comb),
        }

    m_vc = _build_modes(pk_vc)
    t_gen_map, t_sens_map = {}, {}
    aqi_rows = []
    for nm, (ra, pg, ps) in m_vc.items():
        if nm == "V3.8.1_2300_Clean":
            tg, ts = float(b38["t_general"]), float(b38["t_sensitive"])
        else:
            tg = _find_thr(y_vc_h, pg, min_prec=0.852)
            ts = _find_sens_thr(y_vc_h, ps, min_rec=0.95)
        t_gen_map[nm], t_sens_map[nm] = tg, ts
        aqi_rows.append({"split": "val_cal_ext_2024", "model": nm, **_eval_aqi_full(vc["Tomorrow_AQI"].to_numpy(float), y_vc_c, ra, pg, ps, pk_vc["p_mc01"], tg, ts, pk_vc["onset_mask"], pk_vc["o3_hr_mask"])})

    pm_match_rows = []
    boot_3class = {}
    for sp_nm, d_sp in [("dev_bench_2025", t25), ("dev_bench_2025_2026", tall), ("dev_unseen12b_2025_2026", df_u)]:
        pk = _pack_all(d_sp)
        ms = _build_modes(pk)
        yr = d_sp["Tomorrow_AQI"].to_numpy(float)
        yc = d_sp["Tomorrow_Risk_Tier"].astype(int).to_numpy()
        yh = (yc == 2).astype(int)
        for nm, (ra, pg, ps) in ms.items():
            aqi_rows.append({"split": sp_nm, "model": nm, **_eval_aqi_full(yr, yc, ra, pg, ps, pk["p_mc01"], t_gen_map[nm], t_sens_map[nm], pk["onset_mask"], pk["o3_hr_mask"])})
            if sp_nm in ("dev_bench_2025_2026", "dev_unseen12b_2025_2026"):
                for tp in (0.80, 0.83, 0.85, 0.90):
                    pmr = _recall_at_matched_precision(yh, pg, tp)
                    pm_match_rows.append({"split": sp_nm, "model": nm, "target_prec": tp * 100.0, "actual_prec": pmr["actual_prec"], "rec_pct": pmr["recall"]})
        if sp_nm in ("dev_bench_2025_2026", "dev_unseen12b_2025_2026"):
            rb, pb, _ = ms["V3.8.1_2300_Clean"]
            for nm in ("V3.12_O3_PhysUnion_Only", "V3.12_PM25_Onset_Blend", "V3.12_Opt1_Combined"):
                ra, pa, _ = ms[nm]
                boot_3class[f"{sp_nm}__{nm}_vs_V381"] = _paired_3class_block_bootstrap(
                    dates=d_sp["Date"].to_numpy(), y_true_reg=yr, y_true_cls3=yc,
                    p_hr_a=pa, t_a=t_gen_map[nm], r_a=ra, p_mc01_a=pk["p_mc01"],
                    p_hr_b=pb, t_b=t_gen_map["V3.8.1_2300_Clean"], r_b=rb, p_mc01_b=pk["p_mc01"],
                    block_len=7, n_boot=2000, seed=312,
                )

    # Save figure: O3 Physical Regressor + PM2.5-Onset PR Curve (2025-2026 dev benchmark)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ok_ta = np.isfinite(o3_gt_ta)
    axes[0].scatter(o3_gt_ta[ok_ta], p_o3_ta_best[ok_ta], s=5, alpha=0.22, color="#0ea5e9", label="All Dev Days")
    axes[0].scatter(o3_gt_ta[m_o3_hr_ta], p_o3_ta_best[m_o3_hr_ta], s=32, color="#ef4444", label=f"O3-HR Events (N={int(m_o3_hr_ta.sum())})")
    axes[0].plot([0, 260], [0, 260], "k--", lw=1)
    axes[0].axhline(208, color="#ef4444", ls=":", lw=1, label="CPCB O3=208 (AQI 300)")
    axes[0].set_title("Physical O3 Regressor (2025–2026 Dev Benchmark)")
    axes[0].set_xlabel("Observed Tomorrow O3 (µg/m³)"); axes[0].set_ylabel("Predicted Tomorrow O3 (µg/m³)")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.25)

    t0_ta = pd.to_numeric(tall["v38_pm25_00_22"], errors="coerce").to_numpy(float)
    y_pm_ta = pd.to_numeric(tall["Tomorrow_PM2.5"], errors="coerce").to_numpy(float)
    mr_ta = np.isfinite(t0_ta) & (t0_ta <= 120.0) & np.isfinite(y_pm_ta)
    y_on_ta = (y_pm_ta[mr_ta] > 120.0).astype(int)
    s38_ta = _extract_signals_v38(b38, tall)
    from sklearn.metrics import precision_recall_curve
    for lbl, arr, clr in [
        ("V3.8.1 p_gen", np.asarray(s38_ta["p_gen"])[mr_ta], "#475569"),
        ("Onset Base (NoCAMS)", _p_onset_base(tall)[mr_ta], "#f59e0b"),
        ("Onset Specialist (+CAMS)", _p_onset_cams(tall)[mr_ta], "#10b981"),
    ]:
        pr_c, rc_c, _ = precision_recall_curve(y_on_ta, arr)
        ap = average_precision_score(y_on_ta, arr)
        axes[1].plot(rc_c, pr_c, label=f"{lbl} (AP={ap:.3f})", color=clr, lw=2)
    axes[1].set_title("PM2.5 Pollution-Onset PR Curve (t0 ≤ 120 → t+1 > 120)")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "v312_opt1_o3_and_pm25_onset.png", dpi=150)
    plt.close()

    # Save artifacts (NOT touching any existing champion bundle or AirSeva.zip!)
    pd.DataFrame(o3_rows).to_csv(OUT_DIR / "v312_opt1_o3_regression.csv", index=False)
    o3_case_df.to_csv(OUT_DIR / "v312_opt1_o3_hr19_cases.csv", index=False)
    pd.DataFrame(onset_rows).to_csv(OUT_DIR / "v312_opt1_pm25_onset_specialist.csv", index=False)
    pd.DataFrame(aqi_rows).to_csv(OUT_DIR / "v312_opt1_aqi_comparison.csv", index=False)
    pd.DataFrame(pm_match_rows).to_csv(OUT_DIR / "v312_opt1_precision_matched.csv", index=False)

    summary = {
        "protocol_note": "2025-2026 treated strictly as a DEVELOPMENT BENCHMARK (not a fresh independent test). All calibration & threshold selection done strictly on 2024 Val-Opt / Val-Cal-Ext.",
        "baseline_sens_recall_fix": {
            "root_cause": "run_v312_pm25_onset_init.py evaluated s38['p_gen'] >= 0.025 (91.98%) instead of frozen V3.8.1's s38['p_sen'] >= 0.025 (94.21%).",
            "verified_v381_sens_recall_test_all": 94.21,
        },
        "o3_regression_results": o3_rows,
        "o3_hr_19_cases_summary": {
            "n_events": int(len(o3_case_df)),
            "mean_gt_o3": round(float(o3_case_df["Tomorrow_O3"].mean()), 1),
            "mean_pred_o3_base": round(float(o3_case_df["pred_o3_base_ug"].mean()), 1),
            "mean_pred_o3_cams": round(float(o3_case_df["pred_o3_cams_ug"].mean()), 1),
            "max_pred_o3_cams": round(float(o3_case_df["pred_o3_cams_ug"].max()), 1),
            "mean_cams_o3_interp8h_est": round(float(o3_case_df["cads_o3_interp8h_est"].mean()), 1),
        },
        "pm25_onset_specialist_results": onset_rows,
        "aqi_comparison": aqi_rows,
        "precision_matched": pm_match_rows,
        "paired_3class_bootstrap": boot_3class,
        "champion_replaced": False,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "v312_opt1_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== PART A: PHYSICAL O3 REGRESSOR ===", flush=True)
    print(pd.DataFrame(o3_rows)[["split", "model", "r2", "rmse", "mae", "pearson_r", "gt168_pr_auc", "gt168_mean_pred_ug", "gt208_pos", "gt208_mean_pred_ug", "gt208_hit_at_p10"]].to_string(index=False))

    print("\n=== PART B: DEDICATED PM2.5 POLLUTION-ONSET CLASSIFIER (t0 <= 120 -> t+1 > 120) ===", flush=True)
    print(pd.DataFrame(onset_rows)[["split", "model", "pr_auc", "roc_auc", "rec_at_far0.5", "prec_at_far0.5", "rec_at_far1.0", "prec_at_far1.0", "rec_at_far3.0"]].to_string(index=False))

    print("\n=== PART C: AQI > 300 & REGRESSION (2024 VAL + 2025-2026 DEV BENCHMARK) ===", flush=True)
    print(pd.DataFrame(aqi_rows)[["split", "model", "r2", "rmse", "accuracy", "balanced_accuracy", "macro_f1", "hr_precision", "hr_recall", "pr_auc", "sens_recall", "pm25_onset_hr_rec", "o3_hr_tp"]].to_string(index=False))

    print("\n=== FIXED 3-CLASS PAIRED BOOTSTRAP (2025-2026 DEV BENCHMARK, A - V3.8.1) ===", flush=True)
    for k, v in boot_3class.items():
        if k.startswith("dev_bench_2025_2026"):
            print(k, json.dumps(v["paired_delta_A_minus_B"]))
    print(f"\nDONE in {time.time()-t0:.1f}s (existing champions UNTOUCHED).")


if __name__ == "__main__":
    main()
