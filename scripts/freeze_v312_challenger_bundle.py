"""
Freeze AirSeva V3.12 Residual ΔAQI Challenger (`Blend50_ResCAMS_Exc25`).

Strict Protocol:
- ZERO further tuning on 2025-2026 development benchmark.
- Trains strictly on `<= 2023-12-23` using fixed defaults from `run_v312_residual_delta_exp.py`.
- Fits residual sigma & 1D Platt exceedance calibration strictly on `Val-Opt 2024` (odd months, d<=23).
- Freezes `t_gen`, `t_sens`, and split-conformal 80%/90% half-widths strictly on `Val-Cal-Ext 2024`
  (even months + Dec, d<=23).
- NEVER modifies `reports/v38_opt/v38_2300_bundle.joblib` (frozen Champion).
- Records SHA-256 digests of BOTH Champion and Challenger in `v312_challenger_manifest.json`.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.special import logit
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_v312_opt1_o3_pm25_onset import (  # noqa: E402
    _assert_clean_feats,
    _find_sens_thr,
    _find_thr,
)
from scripts.run_v38_experiments import (  # noqa: E402
    _extract_signals_v38,
    _prepare_v38_strict22_frame,
)
from src.v310_nocturnal_features import V310_NOCTURNAL_CACHE, enrich_with_v310_features  # noqa: E402
from src.v312_cams_ads_features import CAMS_ADS_DAILY_CACHE, attach_cams_ads_features  # noqa: E402
from src.v39_strict22_features import V39_24H22_CACHE, enrich_with_v39_strict22_features  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")

CHAMP_PATH = PROJECT_ROOT / "reports" / "v38_opt" / "v38_2300_bundle.joblib"
OUT_DIR = PROJECT_ROOT / "reports" / "v312_cams_ads" / "residual_exp"
CHAL_PATH = OUT_DIR / "v312_res_challenger_bundle.joblib"
MANIFEST_PATH = OUT_DIR / "v312_challenger_manifest.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _conformal_hw(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    resid = np.abs(y_true - y_pred)
    n = len(resid)
    q_lvl = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(resid, q_lvl))


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Freezing V3.12 Residual ΔAQI Challenger (Blend50_ResCAMS_Exc25) ===", flush=True)

    b38 = joblib.load(CHAMP_PATH)
    priors, b38_feats = b38["priors"], list(b38["feats"])
    cams_daily = pd.read_parquet(CAMS_ADS_DAILY_CACHE)

    df_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v38_nextday22_supervised.parquet")
    df_enr = enrich_with_v310_features(
        enrich_with_v39_strict22_features(df_raw, pd.read_parquet(V39_24H22_CACHE)),
        pd.read_parquet(V310_NOCTURNAL_CACHE),
    )
    df_enr, _ = attach_cams_ads_features(df_enr, cams_daily, include_causal_bias=True)
    df_fe = _prepare_v38_strict22_frame(df_enr, priors, b38_feats).sort_values(["Date", "City"]).reset_index(drop=True)

    # Exact feature list from scripts/run_v312_residual_delta_exp.py (zero changes, zero tuning!)
    base_delta_feats: List[str] = [
        c for c in [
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
            "doy_sin", "doy_cos", "month_sin", "month_cos", "dow_sin", "dow_cos", "is_weekend",
            "v38_basin_id", "city_id", "elevation_m", "latitude", "longitude", "v38_is_diwali_window",
        ] if c in df_fe.columns
    ]
    cams_delta_extra: List[str] = [
        c for c in [
            "cads_aqi_jump_vs_t0", "cads_aqi_pm_jump_vs_t0", "cads_aqi_ratio_vs_t0",
            "cads_pm25_jump_vs_t0", "cads_pm25_ratio_vs_t0", "cads_pm25_sub_jump_vs_t0",
            "cads_pm10_jump_vs_t0", "cads_o3_jump_vs_t0",
            "cads_aqi_t1_diff1", "cads_pm25_mean_diff1", "cads_pm10_mean_diff1",
            "cads_o3_8h_max_diff1", "cads_duaod_max_diff1", "cads_aod_mean_diff1",
            "cads_smoke_aod_diff1", "cads_no2_mean_diff1", "cads_so2_mean_diff1",
            "cads_pm25_tw_mean", "cads_pm10_tw_mean", "cads_o3_tw_mean", "cads_o3_interp8h_est",
            "cads_pm25_ngt", "cads_pm25_eve", "cads_pm25_ngt_minus_aft", "cads_pm25_eve_minus_ngt",
            "cads_pm10_eve", "cads_no2_ngt", "cads_aod_max", "cads_duaod_max", "cads_omaod_mean",
            "cads_pm25_mean_basin_bg", "cads_pm10_mean_basin_bg", "cads_duaod_max_basin_bg",
            "cads_aqi_t1_bias_corr", "cads_aqi_t1_ratio_corr", "cads_pm25_bias_corr", "cads_pm25_ratio_corr",
        ] if c in df_fe.columns
    ]
    cols = list(dict.fromkeys(base_delta_feats + cams_delta_extra))
    _assert_clean_feats(cols)

    # Strictly train <=2023-12-23; calibrate strictly on 2024 Val-Opt & Val-Cal-Ext (ZERO 2025-2026 access!)
    dt = pd.to_datetime(df_fe["Date"])
    m_trfh = (df_fe["Date"] <= "2023-12-23") & df_fe["v38_aqi_00_22"].notna()
    in_24 = dt.dt.year == 2024
    m_vo = in_24 & dt.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt.dt.day <= 23)
    m_vc = in_24 & (~m_vo) & (df_fe["Date"] <= "2024-12-23")

    trfh = df_fe[m_trfh].reset_index(drop=True)
    vo = df_fe[m_vo].reset_index(drop=True)
    vc = df_fe[m_vc].reset_index(drop=True)

    y_dt = trfh["Tomorrow_AQI"].to_numpy(float) - pd.to_numeric(trfh["v38_aqi_00_22"], errors="coerce").to_numpy(float)
    Xtr = trfh[cols].apply(pd.to_numeric, errors="coerce")

    cb = CatBoostRegressor(
        iterations=900, depth=6, learning_rate=0.04, l2_leaf_reg=6.0,
        random_seed=312, verbose=0, thread_count=-1,
    )
    hg = HistGradientBoostingRegressor(
        max_iter=450, max_depth=6, learning_rate=0.04, l2_regularization=4.0,
        min_samples_leaf=20, random_state=312,
    )
    cb.fit(Xtr, y_dt)
    hg.fit(Xtr, y_dt)

    def _pred_res(d: pd.DataFrame, r_fb: np.ndarray) -> np.ndarray:
        t0_a = pd.to_numeric(d["v38_aqi_00_22"], errors="coerce").to_numpy(float)
        X = d[cols].apply(pd.to_numeric, errors="coerce")
        dt_hat = 0.55 * cb.predict(X) + 0.45 * hg.predict(X)
        return np.where(np.isfinite(t0_a), np.clip(t0_a + dt_hat, 0.0, 500.0), r_fb)

    s38_vo = _extract_signals_v38(b38, vo)
    s38_vc = _extract_signals_v38(b38, vc)

    r_vo_res = _pred_res(vo, np.asarray(s38_vo["r_pred"], dtype=float))
    r_vo_b50 = np.clip(0.50 * np.asarray(s38_vo["r_pred"], dtype=float) + 0.50 * r_vo_res, 0.0, 500.0)
    r_vc_res = _pred_res(vc, np.asarray(s38_vc["r_pred"], dtype=float))
    r_vc_b50 = np.clip(0.50 * np.asarray(s38_vc["r_pred"], dtype=float) + 0.50 * r_vc_res, 0.0, 500.0)

    y_vo_r = vo["Tomorrow_AQI"].to_numpy(float)
    y_vo_h = (vo["Tomorrow_Risk_Tier"].astype(int) == 2).to_numpy()
    y_vc_r = vc["Tomorrow_AQI"].to_numpy(float)
    y_vc_h = (vc["Tomorrow_Risk_Tier"].astype(int) == 2).to_numpy()

    sig_v = float(np.clip(np.std(y_vo_r - r_vo_b50), 16.0, 40.0))
    pe_vo = np.clip(norm.cdf((r_vo_b50 - 300.0) / sig_v), 1e-4, 1.0 - 1e-4)
    platt_lr = LogisticRegression(C=4.0).fit(logit(pe_vo).reshape(-1, 1), y_vo_h)

    w_exc = 0.25
    pe_vc = np.clip(norm.cdf((r_vc_b50 - 300.0) / sig_v), 1e-4, 1.0 - 1e-4)
    pc_vc = platt_lr.predict_proba(logit(pe_vc).reshape(-1, 1))[:, 1]
    p_vc_g = np.clip((1.0 - w_exc) * np.asarray(s38_vc["p_gen"], dtype=float) + w_exc * pc_vc, 1e-6, 1.0 - 1e-6)
    p_vc_s = np.maximum(np.asarray(s38_vc["p_sen"], dtype=float), p_vc_g)

    t_gen = float(_find_thr(y_vc_h, p_vc_g, min_prec=0.852))
    t_sens = float(_find_sens_thr(y_vc_h, p_vc_s, min_rec=0.95))
    q80 = _conformal_hw(y_vc_r, r_vc_b50, 0.20)
    q90 = _conformal_hw(y_vc_r, r_vc_b50, 0.10)

    val_metrics = {
        "N": int(len(vc)),
        "HR_Pos": int(y_vc_h.sum()),
        "r2": round(float(r2_score(y_vc_r, r_vc_b50)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_vc_r, r_vc_b50))), 2),
        "mae": round(float(mean_absolute_error(y_vc_r, r_vc_b50)), 2),
        "hr_precision": round(float(precision_score(y_vc_h, p_vc_g >= t_gen, zero_division=0) * 100.0), 2),
        "hr_recall": round(float(recall_score(y_vc_h, p_vc_g >= t_gen, zero_division=0) * 100.0), 2),
        "sens_recall": round(float(recall_score(y_vc_h, p_vc_s >= t_sens, zero_division=0) * 100.0), 2),
        "conformal_q80_hw": round(q80, 2),
        "conformal_q90_hw": round(q90, 2),
    }

    bundle = {
        "version": "V3.12_Residual_Challenger (Blend50_ResCAMS_Exc25)",
        "role": "challenger_shadow_only",
        "champion_dependency_sha256": _sha256(CHAMP_PATH),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_cutoff_date": "2023-12-23",
        "train_rows": int(len(trfh)),
        "val_opt_rows": int(len(vo)),
        "val_cal_ext_rows": int(len(vc)),
        "cols": cols,
        "w_cb": 0.55,
        "w_hg": 0.45,
        "w_blend_v381": 0.50,
        "w_exc": w_exc,
        "cb": cb,
        "hg": hg,
        "sig_v": sig_v,
        "platt_lr": platt_lr,
        "t_general": t_gen,
        "t_sensitive": t_sens,
        "conformal_q80_hw": q80,
        "conformal_q90_hw": q90,
        "val_cal_ext_2024_metrics": val_metrics,
        "tuning_frozen": True,
    }
    joblib.dump(bundle, CHAL_PATH, compress=3)

    manifest = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "tuning_frozen_on_2025_2026": True,
        "champion_replaced": False,
        "champion": {
            "version": "V3.8.1_2300_Clean",
            "path": str(CHAMP_PATH.relative_to(PROJECT_ROOT)),
            "sha256": _sha256(CHAMP_PATH),
            "n_features": len(b38_feats),
            "t_general": float(b38["t_general"]),
            "t_sensitive": float(b38["t_sensitive"]),
            "conformal_q80_hw": round(float(b38["conformal_q80_width"]), 2),
            "conformal_q90_hw": round(float(b38["conformal_q90_width"]), 2),
        },
        "challenger": {
            "version": "V3.12_Residual_Challenger (Blend50_ResCAMS_Exc25)",
            "path": str(CHAL_PATH.relative_to(PROJECT_ROOT)),
            "sha256": _sha256(CHAL_PATH),
            "n_delta_features": len(cols),
            "train_rows": int(len(trfh)),
            "train_cutoff_date": "2023-12-23",
            "sig_v": round(sig_v, 4),
            "w_blend_v381": 0.50,
            "w_exc": w_exc,
            "t_general": round(t_gen, 4),
            "t_sensitive": round(t_sens, 4),
            "conformal_q80_hw": round(q80, 2),
            "conformal_q90_hw": round(q90, 2),
            "val_cal_ext_2024_metrics": val_metrics,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved challenger bundle: {CHAL_PATH} ({CHAL_PATH.stat().st_size / 1e6:.2f} MB)")
    print(f"Val-Cal-Ext 2024 verification: {json.dumps(val_metrics)}")
    print(f"t_gen={t_gen:.4f}, t_sens={t_sens:.4f}, sig_v={sig_v:.4f}")
    print(f"Champion SHA-256:   {manifest['champion']['sha256'][:16]}...")
    print(f"Challenger SHA-256: {manifest['challenger']['sha256'][:16]}...")


if __name__ == "__main__":
    main()
