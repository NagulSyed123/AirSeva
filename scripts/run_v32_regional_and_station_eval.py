"""
AirSeva V3.2 — Feature Group Ablation (Station Quantiles + Causal Spatial Advection + Ground Met),
Regional/Basin vs Global vs Hierarchical Models, and Station-Level Forecasting Experiment.

Zero 2025-2026 Test Leakage: ALL feature, regional, and hierarchical comparisons use
Train <= 2023-12-23 (with 2023 internal CV) -> 2024 Val-Opt & Val-Cal-Ext ONLY!
Station-Level Forecasting trains on 2021-2023 -> Val 2024 -> evaluates bottom-up station->city aggregation on 2024 Val!
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score, root_mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_v3_classification_baseline import compute_detailed_metrics  # noqa: E402
from src.preprocessing import calc_cpcb_sub_index, compute_cpcb_indian_aqi, map_risk_tier  # noqa: E402
from src.v3_cls_features import FEATURE_GROUPS, add_classification_features_df, fit_train_priors  # noqa: E402
from src.v3_train_pipeline import select_v3_feature_columns  # noqa: E402
from src.v32_spatial_station_pipeline import AIR_BASIN_MAP  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")
OUT_DIR = PROJECT_ROOT / "reports" / "v32_opt"


def run_ablation_and_regional() -> None:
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

    # Partition column sets cleanly
    v30_sup_cols = set(pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v3_supervised.parquet", columns=None).columns)
    base_225 = [c for c in select_v3_feature_columns(df_raw) if c in v30_sup_cols]
    cls_250_extras = FEATURE_GROUPS["wx_seasons"] + FEATURE_GROUPS["pm_trends"] + FEATURE_GROUPS["eve_kinetics"]
    stn_quant_cols = [c for c in df_raw.columns if ("_stn_" in c or c.startswith("gmet_bp") or c.startswith("gmet_rf") or c.startswith("gmet_wd")) and pd.api.types.is_numeric_dtype(df_raw[c])]
    spatial_cols = [c for c in df_raw.columns if c.startswith("sp_") and pd.api.types.is_numeric_dtype(df_raw[c])]

    print(f"Feature Counts -> Base225={len(base_225)}, V31Extras={len(cls_250_extras)}, StnQuant+Met={len(stn_quant_cols)}, SpatialAdv={len(spatial_cols)}", flush=True)

    df_tr = df_fe[m_tr].reset_index(drop=True)
    df_fit_sub = df_fe[m_tr_fit].reset_index(drop=True)
    df_es_sub = df_fe[m_tr_es].reset_index(drop=True)
    df_vo = df_fe[m_vo].reset_index(drop=True)
    df_vc = df_fe[m_vc].reset_index(drop=True)
    df_va = pd.concat([df_vo, df_vc], ignore_index=True)

    y_tr_reg = df_tr["Tomorrow_AQI"].to_numpy(dtype=float)
    y_vo_reg = df_vo["Tomorrow_AQI"].to_numpy(dtype=float)
    y_vc_reg = df_vc["Tomorrow_AQI"].to_numpy(dtype=float)
    y_va_reg = np.concatenate([y_vo_reg, y_vc_reg])

    y_tr_cls = df_tr["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_vo_cls = df_vo["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_vc_cls = df_vc["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_va_cls = np.concatenate([y_vo_cls, y_vc_cls])

    y_tr_hr = (y_tr_cls == 2).astype(int)
    y_va_hr = (y_va_cls == 2).astype(int)
    y_vc_hr = (y_vc_cls == 2).astype(int)

    # Recency + boundary sample weight strictly on Train <= 2023
    tr_yr = pd.to_datetime(df_tr["Date"]).dt.year.to_numpy()
    w_rec = np.where(tr_yr >= 2022, 1.4, np.where(tr_yr >= 2019, 1.0, 0.55))
    tr_aqi = pd.to_numeric(df_tr["AQI"], errors="coerce").fillna(100.0).to_numpy()
    w_bw = w_rec * np.where((tr_aqi >= 180.0) & (tr_aqi <= 420.0), 1.5, 1.0)

    # 1. FEATURE ABLATION FOR BOTH REGRESSION (R2/RMSE) & CLASSIFICATION (PR-AUC / HR-F1) ON 2024 VAL
    configs = [
        ("V3.0_Base_225", base_225),
        ("V3.1_Base_250", base_225 + cls_250_extras),
        ("V3.2_Plus_StnQuantiles", base_225 + cls_250_extras + stn_quant_cols),
        ("V3.2_Plus_SpatialTransport", base_225 + cls_250_extras + spatial_cols),
        ("V3.2_Full_Quant+Spatial", base_225 + cls_250_extras + stn_quant_cols + spatial_cols),
    ]

    abl_rows = []
    cached_full_preds = {}
    for name, fcols in configs:
        # Reg (HGB + CB blend)
        reg_h = HistGradientBoostingRegressor(max_iter=420, learning_rate=0.03, max_leaf_nodes=55, min_samples_leaf=40, l2_regularization=2.0, random_state=42).fit(df_tr[fcols], y_tr_reg, sample_weight=w_rec)
        reg_c = CatBoostRegressor(iterations=650, depth=7, learning_rate=0.05, l2_leaf_reg=5.0, random_seed=42, verbose=0, thread_count=4).fit(df_tr[fcols], y_tr_reg, sample_weight=w_rec)
        pr_va_reg = np.clip(0.5 * reg_h.predict(df_va[fcols]) + 0.5 * reg_c.predict(df_va[fcols]), 0.0, 500.0)

        # Cls Binary (HGB_BW + CB_Opt)
        cls_h = HistGradientBoostingClassifier(learning_rate=0.02, max_leaf_nodes=45, min_samples_leaf=60, l2_regularization=10.0, max_iter=360, early_stopping=True, n_iter_no_change=25, random_state=42).fit(df_tr[fcols], y_tr_hr, sample_weight=w_bw)
        cls_c = CatBoostClassifier(iterations=450, depth=5, learning_rate=0.03, l2_leaf_reg=7.0, random_seed=42, verbose=0, thread_count=4).fit(df_tr[fcols], y_tr_hr, sample_weight=w_rec)
        p_va_hr = 0.5 * cls_h.predict_proba(df_va[fcols])[:, 1] + 0.5 * cls_c.predict_proba(df_va[fcols])[:, 1]
        p_vc_hr = 0.5 * cls_h.predict_proba(df_vc[fcols])[:, 1] + 0.5 * cls_c.predict_proba(df_vc[fcols])[:, 1]

        pr_auc_24 = average_precision_score(y_va_hr, p_va_hr)
        pr_auc_vc = average_precision_score(y_vc_hr, p_vc_hr)
        r2_24 = r2_score(y_va_reg, pr_va_reg)
        rmse_24 = root_mean_squared_error(y_va_reg, pr_va_reg)

        # Best HR-F1 on Val-2024
        mc_dummy = np.column_stack([np.full(len(p_va_hr), 0.5), np.full(len(p_va_hr), 0.5), p_va_hr])
        # Build clean binary threshold check for tier 2
        best_hrf1, best_p, best_r, best_t = 0.0, 0.0, 0.0, 0.35
        for t in np.arange(0.15, 0.65, 0.02):
            yp = (p_va_hr >= t).astype(int)
            tp = int(((y_va_hr == 1) & (yp == 1)).sum())
            fp = int(((y_va_hr == 0) & (yp == 1)).sum())
            fn = int(((y_va_hr == 1) & (yp == 0)).sum())
            p_v = 100.0 * tp / max(1, tp + fp)
            r_v = 100.0 * tp / max(1, tp + fn)
            f1_v = 100.0 * 2 * tp / max(1, 2 * tp + fp + fn)
            if f1_v > best_hrf1:
                best_hrf1, best_p, best_r, best_t = f1_v, p_v, r_v, round(float(t), 2)

        row = {
            "config": name, "n_feats": len(fcols),
            "val24_reg_r2": round(float(r2_24), 4), "val24_reg_rmse": round(float(rmse_24), 2),
            "val24_pr_auc": round(float(pr_auc_24), 4), "valcalext_pr_auc": round(float(pr_auc_vc), 4),
            "val24_best_hr_f1": round(best_hrf1, 2), "best_P": round(best_p, 1), "best_R": round(best_r, 1), "at_t": best_t,
        }
        abl_rows.append(row)
        print(f"  {name:26s} | n={len(fcols):3d} | R2={r2_24:.4f} RMSE={rmse_24:5.2f} | Val24_PRAUC={pr_auc_24:.4f} | CalExt_PRAUC={pr_auc_vc:.4f} | BestHRF1={best_hrf1:5.2f} (P={best_p:4.1f},R={best_r:4.1f}@{best_t})", flush=True)
        if name == "V3.2_Full_Quant+Spatial":
            cached_full_preds = {"reg_va": pr_va_reg, "hr_va": p_va_hr, "feats": fcols}

    # 2. REQUIREMENT #2: REGIONAL / BASIN VS GLOBAL POOLED VS HIERARCHICAL BLEND ON VAL-2024
    print("\n=== REGIONAL / BASIN VS GLOBAL VS HIERARCHICAL BLEND (VAL-2024) ===", flush=True)
    full_feats = cached_full_preds["feats"]
    tr_basin = df_tr["City"].map(lambda c: AIR_BASIN_MAP.get(c, 4)).to_numpy()
    va_basin = df_va["City"].map(lambda c: AIR_BASIN_MAP.get(c, 4)).to_numpy()

    reg_basin_va = np.zeros(len(df_va), dtype=float)
    cls_basin_va = np.zeros(len(df_va), dtype=float)
    # Train separate models per air basin cleanly (using global fallback if basin < 1000 rows)
    for b_id in sorted(np.unique(tr_basin)):
        m_b_tr = tr_basin == b_id
        m_b_va = va_basin == b_id
        if m_b_tr.sum() < 500 or y_tr_hr[m_b_tr].sum() < 15:
            reg_basin_va[m_b_va] = cached_full_preds["reg_va"][m_b_va]
            cls_basin_va[m_b_va] = cached_full_preds["hr_va"][m_b_va]
            continue
        rb = HistGradientBoostingRegressor(max_iter=350, learning_rate=0.035, max_leaf_nodes=35, min_samples_leaf=30, l2_regularization=3.0, random_state=42 + b_id).fit(df_tr.loc[m_b_tr, full_feats], y_tr_reg[m_b_tr], sample_weight=w_rec[m_b_tr])
        cb_b = CatBoostClassifier(iterations=400, depth=5, learning_rate=0.03, l2_leaf_reg=8.0, random_seed=42 + b_id, verbose=0, thread_count=4).fit(df_tr.loc[m_b_tr, full_feats], y_tr_hr[m_b_tr], sample_weight=w_rec[m_b_tr])
        reg_basin_va[m_b_va] = np.clip(rb.predict(df_va.loc[m_b_va, full_feats]), 0.0, 500.0)
        cls_basin_va[m_b_va] = cb_b.predict_proba(df_va.loc[m_b_va, full_feats])[:, 1]

    # Hierarchical Blend (tune blend weight strictly on Val-Opt!)
    n_vo = len(df_vo)
    best_wb, best_hier_pr = 0.0, -1.0
    for wb in [0.0, 0.15, 0.25, 0.35, 0.50, 0.70, 1.0]:
        sc_vo = (1.0 - wb) * cached_full_preds["hr_va"][:n_vo] + wb * cls_basin_va[:n_vo]
        ap_v = average_precision_score(y_va_hr[:n_vo], sc_vo)
        if ap_v > best_hier_pr:
            best_hier_pr = ap_v
            best_wb = wb

    reg_hier_va = 0.75 * cached_full_preds["reg_va"] + 0.25 * reg_basin_va
    cls_hier_va = (1.0 - best_wb) * cached_full_preds["hr_va"] + best_wb * cls_basin_va
    for tag, r_p, c_p in [
        ("Global_Pooled_V32", cached_full_preds["reg_va"], cached_full_preds["hr_va"]),
        ("Basin_Specific_Only", reg_basin_va, cls_basin_va),
        (f"Hierarchical_Global+Basin(w={best_wb:.2f})", reg_hier_va, cls_hier_va),
    ]:
        print(f"  {tag:36s} | R2={r2_score(y_va_reg, r_p):.4f} RMSE={root_mean_squared_error(y_va_reg, r_p):5.2f} | Val24_PRAUC={average_precision_score(y_va_hr, c_p):.4f} | CalExt_PRAUC={average_precision_score(y_vc_hr, c_p[n_vo:]):.4f}", flush=True)

    # Check IGP-NW (Delhi + Gurugram + Chandigarh + Amritsar + Jaipur) specifically!
    m_igp = np.isin(df_va["City"].values, ["Delhi", "Gurugram", "Chandigarh", "Amritsar", "Jaipur"])
    print(f"  -> IGP_NW Basin (N={m_igp.sum()}, HR={y_va_hr[m_igp].sum()}): Global PR-AUC={average_precision_score(y_va_hr[m_igp], cached_full_preds['hr_va'][m_igp]):.4f} | Basin PR-AUC={average_precision_score(y_va_hr[m_igp], cls_basin_va[m_igp]):.4f} | Hier PR-AUC={average_precision_score(y_va_hr[m_igp], cls_hier_va[m_igp]):.4f}", flush=True)

    # 3. REQUIREMENT #4: STATION-LEVEL FORECASTING & BOTTOM-UP STATION->CITY AGGREGATION (VAL-2024)
    print("\n=== STATION-LEVEL FORECASTING EXPERIMENT (MULTI-STATION CITIES, 2021-2023 TRAIN -> 2024 VAL) ===", flush=True)
    df_stn = pd.read_parquet(DATA_PROCESSED_DIR / "v32_station_level_2021_2026.parquet")
    # Compute approximate Station NAQI from station pollutants (PM2.5, PM10, NO2, SO2, CO, O3) for active stations with >= 400 days
    stn_counts = df_stn.groupby("station_id")["Date"].count()
    keep_stns = stn_counts[stn_counts >= 400].index
    df_stn = df_stn[df_stn["station_id"].isin(keep_stns)].sort_values(["station_id", "Date"]).reset_index(drop=True)

    # Vectorized fast particulate+gases station sub-index -> station NAQI
    pm25_s = pd.to_numeric(df_stn["stn_PM25"], errors="coerce")
    pm10_s = pd.to_numeric(df_stn["stn_PM10"], errors="coerce")
    no2_s = pd.to_numeric(df_stn["stn_NO2"], errors="coerce")
    valid_cnt = pm25_s.notna().astype(int) + pm10_s.notna().astype(int) + no2_s.notna().astype(int) + df_stn["stn_SO2"].notna().astype(int) + df_stn["stn_CO"].notna().astype(int) + df_stn["stn_O3"].notna().astype(int)
    has_pm = pm25_s.notna() | pm10_s.notna()
    df_stn["stn_AQI"] = [
        compute_cpcb_indian_aqi({"PM2.5": a, "PM10": b, "NO2": c, "SO2": d, "CO": e, "O3": f}, enforce_minimum_rule=True)["aqi"]
        if (ok_pm and vc >= 2) else np.nan
        for a, b, c, d, e, f, ok_pm, vc in zip(
            pm25_s.fillna(-1).replace(-1, np.nan),
            pm10_s.fillna(-1).replace(-1, np.nan),
            no2_s.fillna(-1).replace(-1, np.nan),
            df_stn["stn_SO2"], df_stn["stn_CO"], df_stn["stn_O3"],
            has_pm, valid_cnt,
        )
    ]

    # Build strict daily lag/evening/city-context features per station
    df_stn["Date_dt"] = pd.to_datetime(df_stn["Date"])
    stn_frames = []
    city_map_aqi = df_raw.set_index(["City", "Date"])[["AQI", "AQI_evening_20_23", "wind_speed_10m_mean", "relative_humidity_2m_mean", "temperature_2m_mean"]].to_dict("index")
    # Merge city context cleanly
    df_city_ctx = df_raw[["City", "Date", "AQI", "AQI_evening_20_23", "wind_speed_10m_mean", "relative_humidity_2m_mean", "temperature_2m_mean", "Tomorrow_AQI", "Tomorrow_Risk_Tier"]].rename(
        columns={"AQI": "city_AQI", "AQI_evening_20_23": "city_AQI_eve", "Tomorrow_AQI": "city_Tomorrow_AQI", "Tomorrow_Risk_Tier": "city_Tomorrow_Risk_Tier"}
    )
    df_stn = df_stn.merge(df_city_ctx, on=["City", "Date"], how="inner")
    for sid, sg in df_stn.groupby("station_id", sort=False):
        sg = sg.drop_duplicates("Date_dt").set_index("Date_dt").sort_index()
        idx = pd.date_range(sg.index.min(), sg.index.max(), freq="D")
        sg = sg.reindex(idx)
        sg["station_id"] = sid
        sg["City"] = sg["City"].ffill().bfill()
        sg["Date"] = sg.index.strftime("%Y-%m-%d")
        sa = pd.to_numeric(sg["stn_AQI"], errors="coerce")
        sg["stn_AQI_lag1"] = sa.shift(1)
        sg["stn_AQI_lag2"] = sa.shift(2)
        sg["stn_AQI_roll3"] = sa.rolling(3, min_periods=1).mean()
        sg["stn_AQI_roll7"] = sa.rolling(7, min_periods=2).mean()
        sg["stn_PM25_eve_minus_day"] = pd.to_numeric(sg["stn_PM25_eve"], errors="coerce") - pd.to_numeric(sg["stn_PM25"], errors="coerce")
        sg["stn_PM25_l2h_minus_day"] = pd.to_numeric(sg["stn_PM25_l2h"], errors="coerce") - pd.to_numeric(sg["stn_PM25"], errors="coerce")
        sg["stn_minus_city"] = sa - pd.to_numeric(sg["city_AQI"], errors="coerce")
        sg["stn_Tomorrow_AQI"] = sa.shift(-1)
        sg["doy_sin"] = np.sin(2 * np.pi * sg.index.dayofyear / 365.25)
        sg["doy_cos"] = np.cos(2 * np.pi * sg.index.dayofyear / 365.25)
        stn_frames.append(sg.reset_index(drop=True))

    df_stn_sup = pd.concat(stn_frames, ignore_index=True).dropna(subset=["stn_AQI", "stn_Tomorrow_AQI", "city_Tomorrow_AQI"]).reset_index(drop=True)
    stn_feats = [
        "stn_AQI", "stn_PM25", "stn_PM10", "stn_NO2", "stn_PM25_eve", "stn_PM25_l2h", "stn_PM10_eve",
        "stn_AQI_lag1", "stn_AQI_lag2", "stn_AQI_roll3", "stn_AQI_roll7", "stn_PM25_eve_minus_day",
        "stn_PM25_l2h_minus_day", "stn_minus_city", "city_AQI", "city_AQI_eve", "wind_speed_10m_mean",
        "relative_humidity_2m_mean", "temperature_2m_mean", "doy_sin", "doy_cos",
    ]
    tr_s = df_stn_sup[df_stn_sup["Date"] <= "2023-12-23"]
    va_s = df_stn_sup[(df_stn_sup["Date"] >= "2024-01-01") & (df_stn_sup["Date"] <= "2024-12-30")].copy()

    m_stn_reg = HistGradientBoostingRegressor(max_iter=350, learning_rate=0.04, max_leaf_nodes=55, min_samples_leaf=30, random_state=42).fit(tr_s[stn_feats], tr_s["stn_Tomorrow_AQI"])
    va_s["stn_pred_AQI"] = np.clip(m_stn_reg.predict(va_s[stn_feats]), 0.0, 500.0)

    stn_r2 = r2_score(va_s["stn_Tomorrow_AQI"], va_s["stn_pred_AQI"])
    stn_rmse = root_mean_squared_error(va_s["stn_Tomorrow_AQI"], va_s["stn_pred_AQI"])
    stn_pers_rmse = root_mean_squared_error(va_s["stn_Tomorrow_AQI"], va_s["stn_AQI"])
    print(f"  Station-Level Forecast (Val-2024, N={len(va_s):,} across {va_s['station_id'].nunique()} stns): R2={stn_r2:.4f} | RMSE={stn_rmse:.2f} (Pers={stn_pers_rmse:.2f})", flush=True)

    # Bottom-up station median -> city AQI prediction vs Direct Global City V3.2 on identical 9-city 2024 rows!
    city_agg_stn = va_s.groupby(["City", "Date"], as_index=False).agg(
        bu_pred_aqi=("stn_pred_AQI", "median"),
        bu_p90_aqi=("stn_pred_AQI", lambda x: float(np.percentile(x, 90))),
        bu_frac_gt300=("stn_pred_AQI", lambda x: float(np.mean(x > 300.0))),
        true_city_aqi=("city_Tomorrow_AQI", "first"),
        true_city_hr=("city_Tomorrow_Risk_Tier", lambda s: int(s.iloc[0] == 2)),
    )
    df_va_map = df_va[["City", "Date"]].copy()
    df_va_map["global_pred_aqi"] = cached_full_preds["reg_va"]
    df_va_map["global_hr_prob"] = cached_full_preds["hr_va"]
    comp_bu = city_agg_stn.merge(df_va_map, on=["City", "Date"], how="inner")
    bu_r2 = r2_score(comp_bu["true_city_aqi"], comp_bu["bu_pred_aqi"])
    bu_rmse = root_mean_squared_error(comp_bu["true_city_aqi"], comp_bu["bu_pred_aqi"])
    gl_r2 = r2_score(comp_bu["true_city_aqi"], comp_bu["global_pred_aqi"])
    gl_rmse = root_mean_squared_error(comp_bu["true_city_aqi"], comp_bu["global_pred_aqi"])
    blend_bu_gl = 0.75 * comp_bu["global_pred_aqi"] + 0.25 * comp_bu["bu_pred_aqi"]
    print(f"  Bottom-Up Station-Median->City (9 cities, N={len(comp_bu):,}): BottomUp R2={bu_r2:.4f} RMSE={bu_rmse:.2f} | Direct City R2={gl_r2:.4f} RMSE={gl_rmse:.2f} | Blend(75/25) R2={r2_score(comp_bu['true_city_aqi'], blend_bu_gl):.4f} RMSE={root_mean_squared_error(comp_bu['true_city_aqi'], blend_bu_gl):.2f}", flush=True)
    print(f"  9-City HR PR-AUC: Global={average_precision_score(comp_bu['true_city_hr'], comp_bu['global_hr_prob']):.4f} | Station-BottomUp frac>300={average_precision_score(comp_bu['true_city_hr'], 0.75*comp_bu['global_hr_prob'] + 0.25*comp_bu['bu_frac_gt300']):.4f}", flush=True)

    pd.DataFrame(abl_rows).to_csv(OUT_DIR / "v32_feature_ablation_val2024.csv", index=False)
    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    run_ablation_and_regional()
