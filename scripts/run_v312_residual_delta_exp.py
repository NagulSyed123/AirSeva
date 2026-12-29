"""
AirSeva V3.12 — Final Controlled Residual AQI (ΔAQI = Tomorrow_AQI - v38_aqi_00_22) Experiment.

Focus:
- Sudden AQI increases (`ΔAQI >= +40`) and sudden AQI decreases (`ΔAQI <= -40`).
- Uses ONLY existing clean `<=22:59 IST` CPCB ground, overnight/evening & pre-issued `t+1` weather,
  and existing `2022–2026` CAMS ADS `00Z t+1` pollutant forecast changes (ZERO new downloads,
  ZERO synthetic data, ZERO SMOTE, ZERO hyperparameter search, ZERO hour-23 leakage).
- Preserves `V3.8.1_2300_Clean` as the frozen classification champion (`champion_replaced = false`).
- Chronological validation ONLY (`Val-Opt 2024` residual sigma & Platt; `Val-Cal-Ext 2024` threshold
  at `Prec >= 85.2%`); `2025–2026` explicitly reported as a DEVELOPMENT BENCHMARK.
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
from catboost import CatBoostRegressor
from scipy.special import logit
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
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

from scripts.run_v312_opt1_o3_pm25_onset import (  # noqa: E402
    _assert_clean_feats,
    _find_sens_thr,
    _find_thr,
    _paired_3class_block_bootstrap,
)
from scripts.run_v38_experiments import (  # noqa: E402
    _extract_signals_v38,
    _prepare_v38_strict22_frame,
    _recall_at_matched_precision,
)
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

OUT_DIR = PROJECT_ROOT / "reports" / "v312_cams_ads" / "residual_exp"


def _eval_delta_reg(y_true_aqi: np.ndarray, aqi_t0: np.ndarray, pred_aqi: np.ndarray) -> Dict[str, Any]:
    """Evaluate full AQI plus sudden increase (Δ>=+40) & decrease (Δ<=-40) accuracy."""
    ok = np.isfinite(y_true_aqi) & np.isfinite(aqi_t0) & np.isfinite(pred_aqi)
    yt, t0, pr = y_true_aqi[ok], aqi_t0[ok], np.clip(pred_aqi[ok], 0.0, 500.0)
    dt_true = yt - t0
    dt_pred = pr - t0

    m_up40 = dt_true >= 40.0
    m_dn40 = dt_true <= -40.0
    m_up25 = dt_true >= 25.0
    m_dn25 = dt_true <= -25.0
    m_big = m_up40 | m_dn40

    def _sub(mask: np.ndarray, sign_req: int | None = None) -> Dict[str, Any]:
        if mask.sum() == 0:
            return {"n": 0, "rmse": None, "mae": None, "bias": None, "dir_acc": None}
        e = pr[mask] - yt[mask]
        da = None
        if sign_req == 1:
            da = round(float(np.mean(dt_pred[mask] > 0.0) * 100.0), 2)
        elif sign_req == -1:
            da = round(float(np.mean(dt_pred[mask] < 0.0) * 100.0), 2)
        else:
            da = round(float(np.mean(np.sign(dt_pred[mask]) == np.sign(dt_true[mask])) * 100.0), 2)
        return {
            "n": int(mask.sum()),
            "rmse": round(float(np.sqrt(np.mean(e ** 2))), 2),
            "mae": round(float(np.mean(np.abs(e))), 2),
            "bias": round(float(np.mean(e)), 2),
            "dir_acc": da,
        }

    return {
        "N": int(ok.sum()),
        "r2": round(float(r2_score(yt, pr)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(yt, pr))), 2),
        "mae": round(float(mean_absolute_error(yt, pr)), 2),
        "delta_r": round(float(np.corrcoef(dt_true, dt_pred)[0, 1]), 4),
        "up40": _sub(m_up40, 1),
        "dn40": _sub(m_dn40, -1),
        "big40": _sub(m_big, None),
        "up25_dir_acc": round(float(np.mean(dt_pred[m_up25] > 0.0) * 100.0), 2) if m_up25.any() else None,
        "dn25_dir_acc": round(float(np.mean(dt_pred[m_dn25] < 0.0) * 100.0), 2) if m_dn25.any() else None,
    }


def _eval_cls(y_r: np.ndarray, y_c: np.ndarray, pred_r: np.ndarray, p_gen: np.ndarray, p_sen: np.ndarray, p_mc01: np.ndarray, t_gen: float, t_sens: float) -> Dict[str, Any]:
    y_h = (y_c == 2).astype(int)
    pr_c = np.clip(pred_r, 0.0, 500.0)
    cls01 = np.argmax(np.maximum(p_mc01, 1e-6), axis=1)
    bg = (p_gen >= t_gen).astype(int)
    bs = (p_sen >= t_sens).astype(int)
    p3 = np.where(bg == 1, 2, cls01)
    tn, fp, fn, tp = confusion_matrix(y_h, bg, labels=[0, 1]).ravel()
    tns, fps, _, _ = confusion_matrix(y_h, bs, labels=[0, 1]).ravel()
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
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "t_gen": round(float(t_gen), 4), "t_sens": round(float(t_sens), 4),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== AirSeva V3.12 — Controlled Residual ΔAQI Regression Experiment ===", flush=True)

    cams_daily = pd.read_parquet(CAMS_ADS_DAILY_CACHE)
    b38 = joblib.load(PROJECT_ROOT / "reports" / "v38_opt" / "v38_2300_bundle.joblib")
    priors, b38_feats = b38["priors"], list(b38["feats"])

    df_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v38_nextday22_supervised.parquet")
    df_enr = enrich_with_v310_features(
        enrich_with_v39_strict22_features(df_raw, pd.read_parquet(V39_24H22_CACHE)),
        pd.read_parquet(V310_NOCTURNAL_CACHE),
    )
    df_enr, _ = attach_cams_ads_features(df_enr, cams_daily, include_causal_bias=True)
    df_fe = _prepare_v38_strict22_frame(df_enr, priors, b38_feats).sort_values(["Date", "City"]).reset_index(drop=True)

    u_raw = pd.read_parquet(DATA_PROCESSED_DIR / "v38_unseen12b_nextday22_holdout.parquet")
    u_enr = enrich_with_v310_features(
        enrich_with_v39_strict22_features(u_raw, pd.read_parquet(V39_U12B_24H22_CACHE)),
        pd.read_parquet(V310_U12B_NOCTURNAL_CACHE),
    )
    u_enr, _ = attach_cams_ads_features(u_enr, cams_daily, include_causal_bias=True)
    df_u = _prepare_v38_strict22_frame(u_enr, priors, b38_feats).sort_values(["Date", "City"]).reset_index(drop=True)

    # Curated causal feature groups: ground (<=22:59 IST), overnight/pre-issued weather, pollutant forecast changes
    base_delta_feats = [
        c for c in [
            # Causal ground state & evening trajectory (<=22:59 IST)
            "v38_aqi_00_22", "v38_aqi_20_22_exact", "v38_aqi_21_22_exact",
            "v38_pm25_00_22", "v38_pm25_20_22", "v38_pm25_22h", "v38_pm10_00_22", "v38_pm10_20_22",
            "v38_pm25_eve_ramp_2022_vs_1820", "v38_pm25_late_ramp_22_vs_1820", "v38_pm25_accel_2122_vs_1216",
            "v38_pm25_0022_delta24", "v38_pm25_2022_delta24", "v38_pm25_22h_delta24",
            "v38_aqi_0022_delta24", "v38_aqi_2022_delta24", "v38_aqi_2122_delta24",
            "v38_aqi_0022_diff_lag1", "v38_aqi_0022_diff_lag2", "v38_aqi_0022_zscore_14d", "v38_aqi_0022_accel",
            "v38_aqi_lag1_roll3", "v38_aqi_lag1_roll7", "v38_aqi_lag1_ema3", "AQI_lag_1", "AQI_lag_7",
            "v38_o3_max8h_00_22", "v38_o3_12_17", "v38_no2_00_22", "v38_no2_20_22",
            "v310_pm25_slope_17_22", "v310_pm25_slope_accel", "v310_pm10_slope_17_22", "v310_no_eve_ramp",
            "v38_sp_upwind_pm25_20_22", "v38_sp_upwind_minus_self_aqi", "v38_upwind_plume_excess",
            "fire_upwind_frp", "fire_upwind_frp_roll3", "fire_advection_nwp",
            # Overnight / evening / t-1 ground weather + pre-issued t+1 NWP weather
            "v38_gmet_ws_00_22", "v38_gmet_ws_12_16", "v38_gmet_ws_20_22", "v38_gmet_ws_22h",
            "v38_gmet_ws_collapse_22_vs_14", "v38_gmet_ws_ratio_2022_aft",
            "v38_gmet_rh_00_22", "v38_gmet_rh_20_22", "v38_gmet_temp_00_22", "v38_gmet_temp_drop_14_to_2022",
            "v38_gmet_rf_00_22", "v38_gmet_bp_00_22", "v38_gmet_ws_lag1", "v38_gmet_rf_lag1",
            "v310_gmet_calm_frac_18_22", "v310_gmet_rh_gt75_18_22", "v310_gmet_rh_surge_eve",
            "fc_t1_wind_mean", "fc_t1_ws_12_17", "fc_t1_ws_18_23", "fc_t1_wind_u", "fc_t1_wind_v",
            "fc_t1_temp_mean", "fc_t1_rh_mean", "fc_t1_precip_sum", "fc_t1_rain_flag",
            "fc_t1_cloud_mean", "fc_t1_pressure_mean",
            "v38_fc_ws_eve_collapse", "v38_fc_temp_eve_drop", "v38_fc_rh_eve_rise",
            "v38_fc_ws_t1_vs_gmet22", "v38_fc_stagnation_22", "v38_fc_eve_trap_22",
            "v38_fc_rain_washout_22", "v38_fc_vent_proxy_nwp",
            # Calendar, geography & Diwali
            "doy_sin", "doy_cos", "month_sin", "month_cos", "dow_sin", "dow_cos", "is_weekend",
            "v38_basin_id", "city_id", "elevation_m", "latitude", "longitude", "v38_is_diwali_window",
        ] if c in df_fe.columns
    ]
    cams_delta_extra = [
        c for c in [
            # Pollutant forecast changes (CAMS 00Z t+1 vs ground t0 & vs prior-day CAMS t0!)
            "cads_aqi_jump_vs_t0", "cads_aqi_pm_jump_vs_t0", "cads_aqi_ratio_vs_t0",
            "cads_pm25_jump_vs_t0", "cads_pm25_ratio_vs_t0", "cads_pm25_sub_jump_vs_t0",
            "cads_pm10_jump_vs_t0", "cads_o3_jump_vs_t0",
            "cads_aqi_t1_diff1", "cads_pm25_mean_diff1", "cads_pm10_mean_diff1",
            "cads_o3_8h_max_diff1", "cads_duaod_max_diff1", "cads_aod_mean_diff1",
            "cads_smoke_aod_diff1", "cads_no2_mean_diff1", "cads_so2_mean_diff1",
            # Level & diurnal forecast anchors (time-aware, verified zero-leakage)
            "cads_pm25_tw_mean", "cads_pm10_tw_mean", "cads_o3_tw_mean", "cads_o3_interp8h_est",
            "cads_pm25_ngt", "cads_pm25_eve", "cads_pm25_ngt_minus_aft", "cads_pm25_eve_minus_ngt",
            "cads_pm10_eve", "cads_no2_ngt", "cads_aod_max", "cads_duaod_max", "cads_omaod_mean",
            "cads_pm25_mean_basin_bg", "cads_pm10_mean_basin_bg", "cads_duaod_max_basin_bg",
            "cads_aqi_t1_bias_corr", "cads_aqi_t1_ratio_corr", "cads_pm25_bias_corr", "cads_pm25_ratio_corr",
        ] if c in df_fe.columns
    ]
    cams_delta_feats = list(dict.fromkeys(base_delta_feats + cams_delta_extra))
    _assert_clean_feats(base_delta_feats)
    _assert_clean_feats(cams_delta_feats)
    print(f"Verified clean delta features | Base={len(base_delta_feats)} | +CAMS_Changes={len(cams_delta_feats)} (+{len(cams_delta_extra)})", flush=True)

    for fc in cams_delta_feats:
        if fc not in df_u.columns:
            df_u[fc] = np.nan

    # Chronological splits (strictly 2024 Val for calibration/thresholds; 2025-2026 = Dev Benchmark!)
    dt = pd.to_datetime(df_fe["Date"])
    m_trfh = (df_fe["Date"] <= "2023-12-23") & df_fe["v38_aqi_00_22"].notna()
    m_tr22 = (df_fe["Date"] >= "2022-01-01") & m_trfh & df_fe["cads_pm25_mean"].notna()
    in_24 = dt.dt.year == 2024
    m_vo = in_24 & dt.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt.dt.day <= 23)
    m_vc = in_24 & (~m_vo) & (df_fe["Date"] <= "2024-12-23")
    m_tall = df_fe["Date"] >= "2025-01-01"

    trfh = df_fe[m_trfh].reset_index(drop=True)
    tr22 = df_fe[m_tr22].reset_index(drop=True)
    vo = df_fe[m_vo].reset_index(drop=True)
    vc = df_fe[m_vc].reset_index(drop=True)
    tall = df_fe[m_tall].reset_index(drop=True)

    def _X(d: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        return d[cols].apply(pd.to_numeric, errors="coerce")

    def _fit_res_pair(d_tr: pd.DataFrame, cols: List[str], label: str, weight_big: bool = False) -> Dict[str, Any]:
        y_dt = (d_tr["Tomorrow_AQI"].to_numpy(float) - pd.to_numeric(d_tr["v38_aqi_00_22"], errors="coerce").to_numpy(float))
        sw = np.where(np.abs(y_dt) >= 40.0, 2.0, 1.0) if weight_big else None
        Xtr = _X(d_tr, cols)
        cb = CatBoostRegressor(iterations=900, depth=6, learning_rate=0.04, l2_leaf_reg=6.0, random_seed=312, verbose=0, thread_count=-1)
        hg = HistGradientBoostingRegressor(max_iter=450, max_depth=6, learning_rate=0.04, l2_regularization=4.0, min_samples_leaf=20, random_state=312)
        if sw is not None:
            cb.fit(Xtr, y_dt, sample_weight=sw)
            hg.fit(Xtr, y_dt, sample_weight=sw)
        else:
            cb.fit(Xtr, y_dt)
            hg.fit(Xtr, y_dt)
        return {"label": label, "cols": cols, "cb": cb, "hg": hg}

    print("Training 4 controlled residual ΔAQI models (fixed defaults, ZERO tuning)...", flush=True)
    models = [
        _fit_res_pair(tr22, base_delta_feats, "Res_Base_NoCAMS_22_23", False),
        _fit_res_pair(tr22, cams_delta_feats, "Res_PlusCAMS_22_23", False),
        _fit_res_pair(trfh, base_delta_feats, "Res_Base_NoCAMS_15_23", False),
        _fit_res_pair(trfh, cams_delta_feats, "Res_PlusCAMS_15_23", False),
        _fit_res_pair(trfh, cams_delta_feats, "Res_PlusCAMS_JumpWt_15_23", True),
    ]

    def _pred_aqi(mod: Dict[str, Any], d: pd.DataFrame, r_fallback: np.ndarray) -> np.ndarray:
        t0_a = pd.to_numeric(d["v38_aqi_00_22"], errors="coerce").to_numpy(float)
        X = _X(d, mod["cols"])
        dt_hat = 0.55 * mod["cb"].predict(X) + 0.45 * mod["hg"].predict(X)
        return np.where(np.isfinite(t0_a), np.clip(t0_a + dt_hat, 0.0, 500.0), r_fallback)

    # Pre-extract frozen V3.8.1 signals on Val-Opt, Val-Cal-Ext, Dev 2025-2026, Unseen-12B
    s38_vo = _extract_signals_v38(b38, vo)
    s38_vc = _extract_signals_v38(b38, vc)
    s38_ta = _extract_signals_v38(b38, tall)
    s38_u = _extract_signals_v38(b38, df_u)

    # Part 1: Sudden increase (Δ>=+40) & decrease (Δ<=-40) residual regression evaluation
    delta_rows = []
    reg_preds: Dict[str, Dict[str, np.ndarray]] = {"val_cal_ext_2024": {}, "dev_bench_2025_2026": {}, "dev_unseen12b_2025_2026": {}}
    reg_preds["val_cal_ext_2024"]["V3.8.1_2300_Clean"] = np.asarray(s38_vc["r_pred"], dtype=float)
    reg_preds["dev_bench_2025_2026"]["V3.8.1_2300_Clean"] = np.asarray(s38_ta["r_pred"], dtype=float)
    reg_preds["dev_unseen12b_2025_2026"]["V3.8.1_2300_Clean"] = np.asarray(s38_u["r_pred"], dtype=float)

    vo_preds = {"V3.8.1_2300_Clean": np.asarray(s38_vo["r_pred"], dtype=float)}
    for mod in models:
        vo_preds[mod["label"]] = _pred_aqi(mod, vo, np.asarray(s38_vo["r_pred"], dtype=float))
        reg_preds["val_cal_ext_2024"][mod["label"]] = _pred_aqi(mod, vc, np.asarray(s38_vc["r_pred"], dtype=float))
        reg_preds["dev_bench_2025_2026"][mod["label"]] = _pred_aqi(mod, tall, np.asarray(s38_ta["r_pred"], dtype=float))
        reg_preds["dev_unseen12b_2025_2026"][mod["label"]] = _pred_aqi(mod, df_u, np.asarray(s38_u["r_pred"], dtype=float))

    # Fixed 50/50 regression blend of V3.8.1 + Res_PlusCAMS_15_23
    for sp_nm, s38_sp in [("val_cal_ext_2024", s38_vc), ("dev_bench_2025_2026", s38_ta), ("dev_unseen12b_2025_2026", s38_u)]:
        reg_preds[sp_nm]["Blend50_V381_Plus_ResCAMS"] = np.clip(0.50 * np.asarray(s38_sp["r_pred"], dtype=float) + 0.50 * reg_preds[sp_nm]["Res_PlusCAMS_15_23"], 0.0, 500.0)
        reg_preds[sp_nm]["Blend50_V381_Plus_ResJumpWt"] = np.clip(0.50 * np.asarray(s38_sp["r_pred"], dtype=float) + 0.50 * reg_preds[sp_nm]["Res_PlusCAMS_JumpWt_15_23"], 0.0, 500.0)
    vo_preds["Blend50_V381_Plus_ResCAMS"] = np.clip(0.50 * vo_preds["V3.8.1_2300_Clean"] + 0.50 * vo_preds["Res_PlusCAMS_15_23"], 0.0, 500.0)
    vo_preds["Blend50_V381_Plus_ResJumpWt"] = np.clip(0.50 * vo_preds["V3.8.1_2300_Clean"] + 0.50 * vo_preds["Res_PlusCAMS_JumpWt_15_23"], 0.0, 500.0)

    for sp_nm, d_sp in [("val_cal_ext_2024", vc), ("dev_bench_2025_2026", tall), ("dev_unseen12b_2025_2026", df_u)]:
        yr = d_sp["Tomorrow_AQI"].to_numpy(float)
        t0_a = pd.to_numeric(d_sp["v38_aqi_00_22"], errors="coerce").to_numpy(float)
        for nm, pr in reg_preds[sp_nm].items():
            ev = _eval_delta_reg(yr, t0_a, pr)
            delta_rows.append({
                "split": sp_nm, "model": nm, "r2": ev["r2"], "rmse": ev["rmse"], "mae": ev["mae"],
                "delta_r": ev["delta_r"],
                "up40_n": ev["up40"]["n"], "up40_rmse": ev["up40"]["rmse"], "up40_bias": ev["up40"]["bias"], "up40_dir_acc": ev["up40"]["dir_acc"],
                "dn40_n": ev["dn40"]["n"], "dn40_rmse": ev["dn40"]["rmse"], "dn40_bias": ev["dn40"]["bias"], "dn40_dir_acc": ev["dn40"]["dir_acc"],
                "big40_rmse": ev["big40"]["rmse"], "big40_dir_acc": ev["big40"]["dir_acc"],
                "up25_dir_acc": ev["up25_dir_acc"], "dn25_dir_acc": ev["dn25_dir_acc"],
            })

    # Part 2: Evaluate whether residual regression improves HR Recall @ Prec >= 85%
    y_vo_r = vo["Tomorrow_AQI"].to_numpy(float)
    y_vo_h = (vo["Tomorrow_Risk_Tier"].astype(int) == 2).to_numpy()
    y_vc_c = vc["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_vc_h = (y_vc_c == 2).astype(int)

    cls_cands = [
        ("V3.8.1_2300_Clean", "V3.8.1_2300_Clean", 0.0),
        ("Blend50_ResCAMS_Exc25", "Blend50_V381_Plus_ResCAMS", 0.25),
        ("Blend50_ResCAMS_Exc40", "Blend50_V381_Plus_ResCAMS", 0.40),
        ("Blend50_ResJumpWt_Exc25", "Blend50_V381_Plus_ResJumpWt", 0.25),
        ("Res_PlusCAMS_15_23_ExcOnly", "Res_PlusCAMS_15_23", 1.0),
    ]
    cls_rows = []
    pm_rows = []
    boot_out = {}
    t_gen_map, t_sens_map = {}, {}
    prob_store: Dict[str, Dict[str, np.ndarray]] = {"val_cal_ext_2024": {}, "dev_bench_2025_2026": {}, "dev_unseen12b_2025_2026": {}}

    for lbl, r_key, w_exc in cls_cands:
        if w_exc == 0.0:
            p_vc_g = np.asarray(s38_vc["p_gen"], dtype=float)
            p_ta_g = np.asarray(s38_ta["p_gen"], dtype=float)
            p_u_g = np.asarray(s38_u["p_gen"], dtype=float)
            p_vc_s = np.asarray(s38_vc["p_sen"], dtype=float)
            p_ta_s = np.asarray(s38_ta["p_sen"], dtype=float)
            p_u_s = np.asarray(s38_u["p_sen"], dtype=float)
            tg, ts = float(b38["t_general"]), float(b38["t_sensitive"])
        else:
            # Estimate residual sigma & 1D Platt calibration strictly on Val-Opt 2024
            r_vo = vo_preds[r_key]
            sig_v = float(np.clip(np.std(y_vo_r - r_vo), 16.0, 40.0))
            pe_vo = np.clip(norm.cdf((r_vo - 300.0) / sig_v), 1e-4, 1.0 - 1e-4)
            lr = LogisticRegression(C=4.0).fit(logit(pe_vo).reshape(-1, 1), y_vo_h)

            def _p_blend(r_arr: np.ndarray, p_base: np.ndarray) -> np.ndarray:
                pe = np.clip(norm.cdf((r_arr - 300.0) / sig_v), 1e-4, 1.0 - 1e-4)
                pc = lr.predict_proba(logit(pe).reshape(-1, 1))[:, 1]
                return np.clip((1.0 - w_exc) * p_base + w_exc * pc, 1e-6, 1.0 - 1e-6)

            p_vc_g = _p_blend(reg_preds["val_cal_ext_2024"][r_key], np.asarray(s38_vc["p_gen"], dtype=float))
            p_ta_g = _p_blend(reg_preds["dev_bench_2025_2026"][r_key], np.asarray(s38_ta["p_gen"], dtype=float))
            p_u_g = _p_blend(reg_preds["dev_unseen12b_2025_2026"][r_key], np.asarray(s38_u["p_gen"], dtype=float))
            p_vc_s = np.maximum(np.asarray(s38_vc["p_sen"], dtype=float), p_vc_g)
            p_ta_s = np.maximum(np.asarray(s38_ta["p_sen"], dtype=float), p_ta_g)
            p_u_s = np.maximum(np.asarray(s38_u["p_sen"], dtype=float), p_u_g)
            # Freeze thresholds strictly on Val-Cal-Ext 2024
            tg = _find_thr(y_vc_h, p_vc_g, min_prec=0.852)
            ts = _find_sens_thr(y_vc_h, p_vc_s, min_rec=0.95)

        t_gen_map[lbl], t_sens_map[lbl] = tg, ts
        prob_store["val_cal_ext_2024"][lbl] = p_vc_g
        prob_store["dev_bench_2025_2026"][lbl] = p_ta_g
        prob_store["dev_unseen12b_2025_2026"][lbl] = p_u_g

        for sp_nm, d_sp, pg, ps, s38_sp in [
            ("val_cal_ext_2024", vc, p_vc_g, p_vc_s, s38_vc),
            ("dev_bench_2025_2026", tall, p_ta_g, p_ta_s, s38_ta),
            ("dev_unseen12b_2025_2026", df_u, p_u_g, p_u_s, s38_u),
        ]:
            yr = d_sp["Tomorrow_AQI"].to_numpy(float)
            yc = d_sp["Tomorrow_Risk_Tier"].astype(int).to_numpy()
            yh = (yc == 2).astype(int)
            cls_rows.append({"split": sp_nm, "model": lbl, **_eval_cls(yr, yc, reg_preds[sp_nm][r_key], pg, ps, np.asarray(s38_sp["p_mc"], dtype=float)[:, :2], tg, ts)})
            if sp_nm in ("dev_bench_2025_2026", "dev_unseen12b_2025_2026"):
                for tp in (0.83, 0.85, 0.90):
                    pmr = _recall_at_matched_precision(yh, pg, tp)
                    pm_rows.append({"split": sp_nm, "model": lbl, "target_prec": tp * 100, "actual_prec": pmr["actual_prec"], "rec_pct": pmr["recall"]})

    # Fixed 3-class paired 7-day block bootstrap vs frozen V3.8.1_2300_Clean
    for sp_nm, d_sp, s38_sp in [("dev_bench_2025_2026", tall, s38_ta), ("dev_unseen12b_2025_2026", df_u, s38_u)]:
        yr = d_sp["Tomorrow_AQI"].to_numpy(float)
        yc = d_sp["Tomorrow_Risk_Tier"].astype(int).to_numpy()
        mc01 = np.asarray(s38_sp["p_mc"], dtype=float)[:, :2]
        for lbl, r_key, w_exc in cls_cands[1:4]:
            boot_out[f"{sp_nm}__{lbl}_vs_V381"] = _paired_3class_block_bootstrap(
                dates=d_sp["Date"].to_numpy(), y_true_reg=yr, y_true_cls3=yc,
                p_hr_a=prob_store[sp_nm][lbl], t_a=t_gen_map[lbl], r_a=reg_preds[sp_nm][r_key], p_mc01_a=mc01,
                p_hr_b=prob_store[sp_nm]["V3.8.1_2300_Clean"], t_b=t_gen_map["V3.8.1_2300_Clean"], r_b=reg_preds[sp_nm]["V3.8.1_2300_Clean"], p_mc01_b=mc01,
                block_len=7, n_boot=2000, seed=312,
            )

    # Top ΔAQI CAMS vs weather/ground importances from Res_PlusCAMS_15_23
    m_rc = models[3]
    imp_df = pd.DataFrame({"feature": m_rc["cols"], "imp_cb": m_rc["cb"].get_feature_importance()}).sort_values("imp_cb", ascending=False)
    imp_df.head(25).to_csv(OUT_DIR / "v312_res_top25_importances.csv", index=False)
    pd.DataFrame(delta_rows).to_csv(OUT_DIR / "v312_res_delta_metrics.csv", index=False)
    pd.DataFrame(cls_rows).to_csv(OUT_DIR / "v312_res_cls_metrics.csv", index=False)
    pd.DataFrame(pm_rows).to_csv(OUT_DIR / "v312_res_precision_matched.csv", index=False)

    summary = {
        "experiment": "V3.12 Controlled Residual ΔAQI Regression (Preserving V3.8.1 Classification Champion)",
        "champion_replaced": False,
        "protocol_note": "2025-2026 treated strictly as a DEVELOPMENT BENCHMARK. Chronological 2024 Val used exclusively for calibration and threshold selection.",
        "delta_metrics": delta_rows,
        "cls_metrics": cls_rows,
        "precision_matched": pm_rows,
        "paired_3class_bootstrap": boot_out,
        "top25_delta_importances": imp_df.head(25).to_dict(orient="records"),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "v312_res_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== PART 1: SUDDEN ΔAQI INCREASES (+40) & DECREASES (-40) ===")
    df_d = pd.DataFrame(delta_rows)
    print(df_d[df_d["split"].isin(["dev_bench_2025_2026", "dev_unseen12b_2025_2026"])][
        ["split", "model", "r2", "rmse", "delta_r", "up40_rmse", "up40_bias", "up40_dir_acc", "dn40_rmse", "dn40_bias", "dn40_dir_acc", "big40_rmse"]
    ].to_string(index=False))

    print("\n=== PART 2: HIGH-RISK (>300) RECALL @ P>=85% CHECK ===")
    df_c = pd.DataFrame(cls_rows)
    print(df_c[df_c["split"].isin(["val_cal_ext_2024", "dev_bench_2025_2026", "dev_unseen12b_2025_2026"])][
        ["split", "model", "r2", "rmse", "accuracy", "balanced_accuracy", "macro_f1", "hr_precision", "hr_recall", "pr_auc", "sens_recall"]
    ].to_string(index=False))

    print("\n=== PRECISION-MATCHED RECALL (Dev 2025-2026 & Unseen-12B) ===")
    df_p = pd.DataFrame(pm_rows)
    print(df_p[df_p["target_prec"] == 85.0].to_string(index=False))

    print("\n=== 3-CLASS PAIRED BOOTSTRAP (Dev 2025-2026, A - V3.8.1) ===")
    for k, v in boot_out.items():
        if k.startswith("dev_bench_2025_2026"):
            print(k, json.dumps(v["paired_delta_A_minus_B"]))
    print(f"\nDONE in {time.time()-t0:.1f}s (V3.8.1 champion PRESERVED untouched).")


if __name__ == "__main__":
    main()
