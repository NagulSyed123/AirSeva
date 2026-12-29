"""
AirSeva V3.11 — Quantitative Root-Cause Diagnostics:
  1. Why Delhi achieves >90% Precision & Recall while other Indian hubs struggle
     (station density, HR prevalence, lag-1 autocorrelation, volatility IQR, jump rate, pollutant mix).
  2. Weak Summer & Monsoon high-risk event audit (exact events missed & physical drivers).
  3. AQI Category-Boundary error anatomy across ALL 5 CPCB boundaries (50, 100, 200, 300, 400).
  4. Side-by-side comparison of Cost-Sensitive vs Regional/Hierarchical vs Regression-Classification Hybrid
     approaches (strictly reusing frozen V3.8.1 + V3.10 evaluation artifacts — zero redundant tuning).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import precision_score, r2_score, recall_score, root_mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_v310_recall_optimization import _extract_v310_signals  # noqa: E402
from scripts.run_v38_experiments import _extract_signals_v38, _prepare_v38_strict22_frame  # noqa: E402
from src.v310_nocturnal_features import V310_NOCTURNAL_CACHE, enrich_with_v310_features  # noqa: E402
from src.v32_spatial_station_pipeline import AIR_BASIN_MAP  # noqa: E402
from src.v39_strict22_features import V39_24H22_CACHE, enrich_with_v39_strict22_features  # noqa: E402
from src.v3_cls_features import season_from_month  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

OUT_DIR = PROJECT_ROOT / "reports" / "v311_ctm_and_collector"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    b38 = joblib.load(PROJECT_ROOT / "reports" / "v38_opt" / "v38_2300_bundle.joblib")
    b310 = joblib.load(PROJECT_ROOT / "reports" / "v310_recall_opt" / "v310_2300_recall_bundle.joblib")

    df_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v38_nextday22_supervised.parquet")
    df_enr = enrich_with_v310_features(
        enrich_with_v39_strict22_features(df_raw, pd.read_parquet(V39_24H22_CACHE)),
        pd.read_parquet(V310_NOCTURNAL_CACHE),
    )
    df_fe = _prepare_v38_strict22_frame(df_enr, b38["priors"], list(b310["feats_v310"])).sort_values(["Date", "City"]).reset_index(drop=True)

    # Full Test All 2025-2026 (`N=15,429, HR=449`)
    df_ta = df_fe[df_fe["Date"] >= "2025-01-01"].reset_index(drop=True)
    s38 = _extract_signals_v38(b38, df_ta)
    t_gen = float(b38["t_general"])
    t_sen = float(b38["t_sensitive"])
    df_ta["r_pred"] = s38["r_pred"]
    df_ta["p_gen"] = s38["p_gen"]
    df_ta["p_sen"] = s38["p_sen"]
    df_ta["y_hr"] = (df_ta["Tomorrow_Risk_Tier"].astype(int) == 2).astype(int)
    df_ta["pred_hr"] = (df_ta["p_gen"] >= t_gen).astype(int)
    df_ta["pred_sen"] = (df_ta["p_sen"] >= t_sen).astype(int)
    df_ta["Season"] = pd.to_datetime(df_ta["Date"]).dt.month.map(season_from_month)
    df_ta["delta_true"] = df_ta["Tomorrow_AQI"] - pd.to_numeric(df_ta["v38_aqi_00_22"], errors="coerce")
    df_ta["err"] = df_ta["r_pred"] - df_ta["Tomorrow_AQI"]
    df_ta["abs_err"] = df_ta["err"].abs()

    # Load actual station counts from XKDR daily table
    xk = pd.read_parquet(DATA_PROCESSED_DIR / "xkdr_cpcb_daily_v3.parquet", columns=["City", "Date", "PM2.5_active_stns", "PM10_active_stns"])
    xk_test = xk[xk["Date"] >= "2025-01-01"].groupby("City")["PM2.5_active_stns"].median().to_dict()
    tr_hr_counts = df_fe[df_fe["Date"] <= "2023-12-23"].groupby("City")["Tomorrow_Risk_Tier"].apply(lambda s: int((s == 2).sum())).to_dict()

    # 1. City-wise structural predictability decomposition (Delhi vs rest)
    city_rows: List[Dict[str, Any]] = []
    for city, g in df_ta.groupby("City", sort=True):
        g = g.sort_values("Date")
        yt = g["Tomorrow_AQI"].to_numpy(float)
        yp = pd.to_numeric(g["v38_aqi_00_22"], errors="coerce").to_numpy(float)
        rp = g["r_pred"].to_numpy(float)
        yh = g["y_hr"].to_numpy(int)
        ok = np.isfinite(yt) & np.isfinite(yp)
        ac1 = float(np.corrcoef(yt[ok], yp[ok])[0, 1]) if ok.sum() > 10 and np.std(yp[ok]) > 1e-6 else np.nan
        d_ok = yt[ok] - yp[ok]
        iqr_d = float(np.percentile(d_ok, 75) - np.percentile(d_ok, 25)) if len(d_ok) > 10 else np.nan
        r2_v = float(r2_score(yt, rp)) if len(yt) >= 10 else np.nan
        rmse_v = float(root_mean_squared_error(yt, rp))
        rmse_p = float(root_mean_squared_error(yt[ok], yp[ok])) if ok.any() else np.nan
        skill_p = (1.0 - rmse_v / rmse_p) * 100.0 if (np.isfinite(rmse_p) and rmse_p > 1e-6) else np.nan
        hr_pos = int(yh.sum())
        hr_pct = 100.0 * hr_pos / max(1, len(yh))
        hr_df = g[g["y_hr"] == 1]
        pct_hr_spike50 = float((hr_df["delta_true"] >= 50.0).mean() * 100.0) if len(hr_df) else np.nan
        pct_hr_border315 = float((hr_df["Tomorrow_AQI"] <= 315.0).mean() * 100.0) if len(hr_df) else np.nan
        pct_hr_pm25 = float((hr_df["Tomorrow_dominant_pollutant"] == "PM2.5").mean() * 100.0) if len(hr_df) else np.nan
        pct_hr_winter = float(hr_df["Season"].isin(["Winter", "Post-Monsoon"]).mean() * 100.0) if len(hr_df) else np.nan
        med_stns = float(xk_test.get(city, np.nan))
        prec_c = float(precision_score(yh, g["pred_hr"], zero_division=0) * 100.0) if g["pred_hr"].sum() > 0 else np.nan
        rec_c = float(recall_score(yh, g["pred_hr"], zero_division=0) * 100.0) if hr_pos > 0 else np.nan
        srec_c = float(recall_score(yh, g["pred_sen"], zero_division=0) * 100.0) if hr_pos > 0 else np.nan
        city_rows.append({
            "City": city,
            "Basin_ID": int(AIR_BASIN_MAP.get(city, 5)),
            "N_Test": int(len(g)),
            "Median_Active_Stns": round(med_stns, 1) if np.isfinite(med_stns) else None,
            "Train_HR_Count": int(tr_hr_counts.get(city, 0)),
            "Test_HR_Pos": hr_pos,
            "Test_HR_Prevalence_pct": round(hr_pct, 2),
            "Persist_Corr_r": round(ac1, 4) if np.isfinite(ac1) else None,
            "Delta_IQR_AQI": round(iqr_d, 1) if np.isfinite(iqr_d) else None,
            "R2_V381": round(r2_v, 4) if np.isfinite(r2_v) else None,
            "RMSE_V381": round(rmse_v, 2),
            "RMSE_Persist": round(rmse_p, 2) if np.isfinite(rmse_p) else None,
            "Skill_vs_Persist_pct": round(skill_p, 2) if np.isfinite(skill_p) else None,
            "HR_Gen_Prec_pct": round(prec_c, 2) if np.isfinite(prec_c) else None,
            "HR_Gen_Rec_pct": round(rec_c, 2) if np.isfinite(rec_c) else None,
            "HR_Sens_Rec_pct": round(srec_c, 2) if np.isfinite(srec_c) else None,
            "HR_Jump_ge50_pct": round(pct_hr_spike50, 1) if np.isfinite(pct_hr_spike50) else None,
            "HR_Border_301_315_pct": round(pct_hr_border315, 1) if np.isfinite(pct_hr_border315) else None,
            "HR_PM25_Dom_pct": round(pct_hr_pm25, 1) if np.isfinite(pct_hr_pm25) else None,
            "HR_Winter_PostMon_pct": round(pct_hr_winter, 1) if np.isfinite(pct_hr_winter) else None,
        })

    c_df = pd.DataFrame(city_rows).sort_values("Test_HR_Pos", ascending=False)
    c_df.to_csv(OUT_DIR / "v311_delhi_vs_cities_diagnostics.csv", index=False)

    # Spearman correlations across active cities (explaining mathematically why Delhi >90%!)
    def _sp(col_x: str, col_y: str, sub: pd.DataFrame) -> Dict[str, Any]:
        ok_m = sub[[col_x, col_y]].dropna()
        if len(ok_m) < 5:
            return {"rho": None, "p": None, "n": len(ok_m)}
        rho, pval = spearmanr(ok_m[col_x], ok_m[col_y])
        return {"rho": round(float(rho), 3), "p": round(float(pval), 4), "n": int(len(ok_m))}

    hr_cities = c_df[c_df["Test_HR_Pos"] >= 3].copy()
    correlations = {
        "stns_vs_r2_all25": _sp("Median_Active_Stns", "R2_V381", c_df),
        "persist_corr_vs_r2_all25": _sp("Persist_Corr_r", "R2_V381", c_df),
        "stns_vs_hr_rec_ge3hr": _sp("Median_Active_Stns", "HR_Gen_Rec_pct", hr_cities),
        "train_hr_vs_hr_rec_ge3hr": _sp("Train_HR_Count", "HR_Gen_Rec_pct", hr_cities),
        "hr_prevalence_vs_hr_rec_ge3hr": _sp("Test_HR_Prevalence_pct", "HR_Gen_Rec_pct", hr_cities),
        "persist_corr_vs_hr_rec_ge3hr": _sp("Persist_Corr_r", "HR_Gen_Rec_pct", hr_cities),
        "spike50_rate_vs_hr_rec_ge3hr": _sp("HR_Jump_ge50_pct", "HR_Gen_Rec_pct", hr_cities),
        "winter_share_vs_hr_rec_ge3hr": _sp("HR_Winter_PostMon_pct", "HR_Gen_Rec_pct", hr_cities),
    }

    # 2. AQI Category-Boundary Error Anatomy (50, 100, 200, 300, 400)
    def _cat_idx(x: float) -> int:
        if x <= 50: return 0
        if x <= 100: return 1
        if x <= 200: return 2
        if x <= 300: return 3
        if x <= 400: return 4
        return 5

    yt_all = df_ta["Tomorrow_AQI"].to_numpy(float)
    rp_all = df_ta["r_pred"].to_numpy(float)
    cat_t = np.array([_cat_idx(v) for v in yt_all])
    cat_p = np.array([_cat_idx(v) for v in rp_all])
    boundary_rows = []
    for bnd in (50, 100, 200, 300, 400):
        m15 = np.abs(yt_all - bnd) <= 15
        m30 = np.abs(yt_all - bnd) <= 30
        lo_t = (yt_all > bnd) & (yt_all <= bnd + 25)
        hi_t = (yt_all <= bnd) & (yt_all > bnd - 25)
        boundary_rows.append({
            "boundary_aqi": bnd,
            "n_within_15": int(m15.sum()),
            "mae_within_15": round(float(np.mean(np.abs(rp_all[m15] - yt_all[m15]))), 2) if m15.any() else None,
            "bias_within_15": round(float(np.mean(rp_all[m15] - yt_all[m15])), 2) if m15.any() else None,
            "miss_rate_just_above_25_pct": round(float(np.mean(rp_all[lo_t] <= bnd) * 100.0), 2) if lo_t.any() else None,
            "false_alarm_just_below_25_pct": round(float(np.mean(rp_all[hi_t] > bnd) * 100.0), 2) if hi_t.any() else None,
            "n_just_above_25": int(lo_t.sum()),
            "n_just_below_25": int(hi_t.sum()),
            "exact_cat_acc_within_30_pct": round(float(np.mean(cat_t[m30] == cat_p[m30]) * 100.0), 2) if m30.any() else None,
        })
    pd.DataFrame(boundary_rows).to_csv(OUT_DIR / "v311_boundary_errors_test2526.csv", index=False)

    # 3. Summer & Monsoon High-Risk Event Audit (Test All 2025-2026)
    sm = df_ta[(df_ta["y_hr"] == 1) & (df_ta["Season"].isin(["Summer", "Monsoon"]))].copy()
    sm_cols = [
        "City", "Date", "Target_Date_h1", "Season", "v38_aqi_00_22", "v38_aqi_20_22_exact",
        "Tomorrow_AQI", "delta_true", "Tomorrow_dominant_pollutant", "r_pred", "p_gen",
        "pred_hr", "pred_sen", "cams_dust_mean", "cams_dust_max", "fc_t1_wind_mean", "fc_t1_precip_sum",
    ]
    sm_avail = [c for c in sm_cols if c in sm.columns]
    sm[sm_avail].sort_values(["Season", "Tomorrow_AQI"], ascending=[True, False]).to_csv(
        OUT_DIR / "v311_summer_monsoon_hr_events_test2526.csv", index=False
    )
    sm_summary = {}
    for sn in ("Summer", "Monsoon"):
        sub = sm[sm["Season"] == sn]
        if len(sub):
            sm_summary[sn] = {
                "HR_Pos": int(len(sub)),
                "TP_Gen": int(sub["pred_hr"].sum()),
                "FN_Gen": int((sub["pred_hr"] == 0).sum()),
                "TP_Sens": int(sub["pred_sen"].sum()),
                "Top_Cities": sub["City"].value_counts().head(5).to_dict(),
                "Dominant_Pollutants": sub["Tomorrow_dominant_pollutant"].value_counts(dropna=False).to_dict(),
                "Median_T0_22_AQI": round(float(sub["v38_aqi_00_22"].median()), 1),
                "Median_True_AQI": round(float(sub["Tomorrow_AQI"].median()), 1),
                "Median_Delta_Jump": round(float(sub["delta_true"].median()), 1),
                "Median_Dust_Max": round(float(pd.to_numeric(sub["cams_dust_max"], errors="coerce").median()), 1),
                "Pct_Jump_ge50": round(float((sub["delta_true"] >= 50.0).mean() * 100.0), 1),
                "Pct_Start_lt200": round(float((sub["v38_aqi_00_22"] < 200.0).mean() * 100.0), 1),
            }

    # 4. Clean Paradigm Comparison: Cost-Sensitive vs Regional vs Regression-Classification Hybrid
    v310_sig = pd.read_csv(PROJECT_ROOT / "reports" / "v310_recall_opt" / "v310_specialist_signals.csv")
    v310_cmp = pd.read_csv(PROJECT_ROOT / "reports" / "v310_recall_opt" / "v310_model_comparison.csv")
    paradigm_test = v310_cmp[v310_cmp["split"] == "test_all_2025_2026"][
        ["model", "r2", "rmse", "accuracy", "balanced_accuracy", "macro_f1", "hr_precision", "hr_recall", "hr_f1", "pr_auc", "spike_hr_recall_pct", "sens_recall"]
    ].to_dict(orient="records")

    summary = {
        "delhi_vs_all_other_cities": {
            "delhi": c_df[c_df["City"] == "Delhi"].to_dict(orient="records")[0],
            "non_delhi_hr_ge3_median": {
                "median_stns": round(float(hr_cities[hr_cities["City"] != "Delhi"]["Median_Active_Stns"].median()), 1),
                "median_train_hr": int(hr_cities[hr_cities["City"] != "Delhi"]["Train_HR_Count"].median()),
                "median_persist_corr_r": round(float(hr_cities[hr_cities["City"] != "Delhi"]["Persist_Corr_r"].median()), 4),
                "median_r2": round(float(hr_cities[hr_cities["City"] != "Delhi"]["R2_V381"].median()), 4),
                "median_hr_gen_rec_pct": round(float(hr_cities[hr_cities["City"] != "Delhi"]["HR_Gen_Rec_pct"].median()), 2),
                "median_hr_jump_ge50_pct": round(float(hr_cities[hr_cities["City"] != "Delhi"]["HR_Jump_ge50_pct"].median()), 1),
            },
            "spearman_correlations": correlations,
        },
        "aqi_category_boundaries_test2526": boundary_rows,
        "summer_monsoon_hr_summary_test2526": sm_summary,
        "paradigm_comparison_test2526": paradigm_test,
        "val_cal_ext_individual_signal_top8": v310_sig.head(8).to_dict(orient="records"),
    }
    (OUT_DIR / "v311_delhi_city_boundary_diagnostics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
