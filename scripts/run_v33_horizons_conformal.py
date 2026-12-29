"""
AirSeva V3.3 — Independent 7-Horizon Forecasting & Per-Horizon Conformal Calibration.

Trains horizon-specific direct AQI forecasters (`h = 1..7`) using V3.3 complete ERA5+BLH,
NASA FIRMS smoke advection, CAMS Dust/AOD, AND archived NWP forecast for Target_Date_h{k},
strictly calibrating split-conformal 80% and 90% intervals independently per horizon on
Validation (2024) before single evaluation on 2025 Complete & 2025-2026 Held-Out Test.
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
from sklearn.ensemble import HistGradientBoostingRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_v33_ablations_and_models import (  # noqa: E402
    CAMS_DUST_COLS,
    ERA5_BLH_V33_COLS,
    FIRMS_FIRE_COLS,
    NWP_FC_COLS,
)
from src.v3_cls_features import FEATURE_GROUPS, add_classification_features_df, fit_train_priors  # noqa: E402
from src.v3_train_pipeline import regression_metrics, select_v3_feature_columns  # noqa: E402
from src.v3_weather_pipeline import WX_CACHE_DIR  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "reports" / "v33_opt"


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v33_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)
    wx = pd.read_parquet(WX_CACHE_DIR / "v33_weather_blh_2015_2026.parquet").drop_duplicates(["City", "Date"])
    priors = fit_train_priors(df_raw[df_raw["Date"] <= "2023-12-23"])
    df = add_classification_features_df(df_raw, priors)

    v30_sup_cols = set(pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v3_supervised.parquet").columns)
    v32_sup_cols = set(pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v32_supervised.parquet").columns)
    base_225 = [c for c in select_v3_feature_columns(df_raw) if c in v30_sup_cols]
    cls_250_extras = FEATURE_GROUPS["wx_seasons"] + FEATURE_GROUPS["pm_trends"] + FEATURE_GROUPS["eve_kinetics"]
    stn_quant = [c for c in df_raw.columns if c in v32_sup_cols and ("_stn_" in c or c.startswith("gmet_bp") or c.startswith("gmet_rf") or c.startswith("gmet_wd")) and pd.api.types.is_numeric_dtype(df_raw[c])]
    sp_cols = [c for c in df_raw.columns if c in v32_sup_cols and c.startswith("sp_") and pd.api.types.is_numeric_dtype(df_raw[c])]
    base_feats = list(dict.fromkeys(
        base_225 + cls_250_extras + stn_quant + sp_cols
        + [c for c in ERA5_BLH_V33_COLS if c in df.columns]
        + [c for c in CAMS_DUST_COLS if c in df.columns]
        + [c for c in FIRMS_FIRE_COLS if c in df.columns]
    ))

    fc_map = {
        "fc_temperature_2m_mean": "fc_h_temp_mean",
        "fc_relative_humidity_2m_mean": "fc_h_rh_mean",
        "fc_surface_pressure_mean": "fc_h_pressure_mean",
        "fc_precipitation_sum": "fc_h_precip_sum",
        "fc_wind_speed_10m_mean": "fc_h_wind_mean",
        "fc_wind_direction_10m_dominant": "fc_h_wind_dir",
        "fc_cloud_cover_mean": "fc_h_cloud_mean",
    }
    fc_lookup = wx[["City", "Date"] + [k for k in fc_map if k in wx.columns]].copy()

    m_tr = df["Date"] <= "2023-12-23"
    m_val = (df["Date"] >= "2024-01-01") & (df["Date"] <= "2024-12-30")
    m_t25 = (df["Date"] >= "2025-01-01") & (df["Date"] <= "2025-12-31")
    m_all = df["Date"] >= "2025-01-01"

    tr_yr = pd.to_datetime(df.loc[m_tr, "Date"]).dt.year.to_numpy()
    w_tr = np.where(tr_yr >= 2022, 1.45, np.where(tr_yr >= 2019, 1.0, 0.50))

    rows: List[Dict[str, Any]] = []
    horizon_conformal: Dict[int, Dict[str, Any]] = {}

    for h in range(1, 8):
        tgt_aqi_col = f"Target_AQI_h{h}"
        tgt_date_col = f"Target_Date_h{h}"
        if tgt_aqi_col not in df.columns or tgt_date_col not in df.columns:
            continue

        # Merge archived NWP weather forecast specifically valid for Target_Date_h{h}
        sub_fc = fc_lookup.rename(columns={"Date": tgt_date_col, **fc_map})
        df_h = df.merge(sub_fc, on=["City", tgt_date_col], how="left")
        fc_h_cols = [v for v in fc_map.values() if v in df_h.columns]
        df_h["fc_h_wind_change"] = df_h["fc_h_wind_mean"] - df_h["wind_speed_10m_mean"]
        df_h["fc_h_stagnation"] = df_h["AQI"] / np.maximum(df_h["fc_h_wind_mean"], 1.5)
        feats_h = list(dict.fromkeys(base_feats + fc_h_cols + ["fc_h_wind_change", "fc_h_stagnation"]))

        tr_mask = m_tr & df_h[tgt_aqi_col].notna()
        val_mask = m_val & df_h[tgt_aqi_col].notna()
        t25_mask = m_t25 & df_h[tgt_aqi_col].notna()
        all_mask = m_all & df_h[tgt_aqi_col].notna()

        mod = HistGradientBoostingRegressor(
            max_iter=420,
            learning_rate=0.03,
            max_leaf_nodes=50,
            min_samples_leaf=38,
            l2_regularization=3.5,
            random_state=42 + h,
        ).fit(df_h.loc[tr_mask, feats_h], df_h.loc[tr_mask, tgt_aqi_col], sample_weight=w_tr[tr_mask[m_tr].to_numpy()])

        # Independent Conformal Interval Calibration strictly on Val 2024
        p_val = np.clip(mod.predict(df_h.loc[val_mask, feats_h]), 0.0, 500.0)
        abs_val = np.abs(df_h.loc[val_mask, tgt_aqi_col].to_numpy(dtype=float) - p_val)
        n_v = len(abs_val)
        q80 = float(np.quantile(abs_val, min(1.0, 0.80 * (n_v + 1.0) / n_v)))
        q90 = float(np.quantile(abs_val, min(1.0, 0.90 * (n_v + 1.0) / n_v)))

        horizon_conformal[h] = {"q80_half_width": round(q80, 2), "q90_half_width": round(q90, 2), "val_N": int(n_v)}

        for s_tag, sm in [("test_2025_complete", t25_mask), ("test_all_2025_2026", all_mask)]:
            yt = df_h.loc[sm, tgt_aqi_col].to_numpy(dtype=float)
            yp = df_h.loc[sm, "AQI"].to_numpy(dtype=float)
            pr = np.clip(mod.predict(df_h.loc[sm, feats_h]), 0.0, 500.0)
            rm = regression_metrics(yt, pr, yp)
            err = np.abs(yt - pr)
            cov80 = round(float(np.mean(err <= q80) * 100.0), 2)
            cov90 = round(float(np.mean(err <= q90) * 100.0), 2)
            rows.append({
                "horizon_days": h,
                "service": "23:00_IST",
                "split": s_tag,
                "N": int(len(yt)),
                "r2": rm["r2"],
                "rmse": rm["rmse"],
                "mae": rm["mae"],
                "medae": rm["medae"],
                "skill_vs_persistence_pct": rm["skill_vs_persistence_pct"],
                "conformal_q80_hw": round(q80, 2),
                "empirical_cov80_pct": cov80,
                "conformal_q90_hw": round(q90, 2),
                "empirical_cov90_pct": cov90,
            })

    pd.DataFrame(rows).to_csv(OUT_DIR / "v33_horizon_conformal_eval.csv", index=False)
    out = {"elapsed_sec": round(time.time() - t0, 2), "horizon_conformal": horizon_conformal, "results": rows}
    (OUT_DIR / "v33_horizon_conformal_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
