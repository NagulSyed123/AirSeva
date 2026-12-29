"""
AirSeva V3.10 — Task 1 False-Negative Diagnostic & Task 2 Operational Input Audit.

Strict Evaluation Discipline:
  - Runs FN/FP/residual/near-300 diagnostics EXCLUSIVELY on `Val 2024` (<= 2024-12-23,
    100% unseen by V3.8.1_2300_Clean's base learners!) and `Train <= 2023`.
  - Post-hoc `t+1` realized ERA5 wind / BLH / rain errors are computed STRICTLY for
    explaining *why* missed hazardous days happened (unpredictable NWP wind-drop / inversion),
    NEVER passed into any model feature matrix!
  - Checks real-time `data.gov.in` OGD API on current IST timestamp (`2026-12-19`),
    reconciles any finalized `2026-12-18` observations in `v39_cpcb_hourly_store`,
    and reports exact live `verified_live_non_backtest` counts honestly.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_v38_experiments import _extract_signals_v38, _prepare_v38_strict22_frame  # noqa: E402
from src.v32_spatial_station_pipeline import AIR_BASIN_MAP  # noqa: E402
from src.v34_cpcb_realtime import (  # noqa: E402
    V39_INCREMENTAL_STORE_PQ,
    fetch_realtime_cpcb_data_gov,
    get_data_gov_api_key,
)
from src.v3_cls_features import season_from_month  # noqa: E402
from src.v3_monitoring import V3VerificationMonitor  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

OUT_DIR = PROJECT_ROOT / "reports" / "v310_recall_opt"

BASIN_NAMES = {
    0: "NCR_NW_IGP",
    1: "Central_East_IGP",
    2: "East_Industrial_Odisha_JH",
    3: "West_Arid_Coastal",
    4: "Central_Plateau_NE",
    5: "South_Peninsular_Coastal",
}

INDUSTRIAL_CITIES = {"Talcher", "Brajrajnagar", "Jorapokhar"}


def _safe_med(s: pd.Series) -> Any:
    sv = pd.to_numeric(s, errors="coerce").dropna()
    return round(float(sv.median()), 2) if len(sv) else None


def _safe_mean(s: pd.Series) -> Any:
    sv = pd.to_numeric(s, errors="coerce").dropna()
    return round(float(sv.mean()), 2) if len(sv) else None


def run_fn_diagnostics() -> Dict[str, Any]:
    b38 = joblib.load(PROJECT_ROOT / "reports" / "v38_opt" / "v38_2300_bundle.joblib")
    df_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v38_nextday22_supervised.parquet")
    df_fe = _prepare_v38_strict22_frame(df_raw, b38["priors"], b38["feats"])

    # Merge POST-HOC t+1 realized weather (DIAGNOSTIC ONLY — NEVER USED FOR MODELING!)
    wx_pq = PROJECT_ROOT / "data" / "wx_cache" / "v33_weather_blh_2015_2026.parquet"
    wx_t1 = pd.read_parquet(wx_pq)[
        ["City", "Date", "wind_speed_10m_mean", "blh_mean", "blh_eve_20_23", "blh_night_mean", "precipitation_sum", "relative_humidity_2m_mean", "temperature_2m_min"]
    ].drop_duplicates(["City", "Date"]).rename(
        columns={
            "Date": "Target_Date_h1",
            "wind_speed_10m_mean": "_diag_t1_era5_ws",
            "blh_mean": "_diag_t1_era5_blh_mean",
            "blh_eve_20_23": "_diag_t1_era5_blh_eve",
            "blh_night_mean": "_diag_t1_era5_blh_night",
            "precipitation_sum": "_diag_t1_era5_rain",
            "relative_humidity_2m_mean": "_diag_t1_era5_rh",
            "temperature_2m_min": "_diag_t1_era5_tmin",
        }
    )

    dt = pd.to_datetime(df_fe["Date"])
    in_24 = (dt.dt.year == 2024) & (df_fe["Date"] <= "2024-12-23")
    m_vc = in_24 & (~dt.dt.month.isin([1, 3, 5, 7, 9, 11]))
    df_v = df_fe[in_24].reset_index(drop=True)
    df_v = df_v.merge(wx_t1, on=["City", "Target_Date_h1"], how="left")

    sig = _extract_signals_v38(b38, df_v)
    t_gen = float(b38["t_general"])
    t_sen = float(b38["t_sensitive"])

    df_v["r_pred"] = sig["r_pred"]
    df_v["q85"] = sig["q85"]
    df_v["q15"] = sig["q15"]
    df_v["p_gen"] = sig["p_gen"]
    df_v["p_sen"] = sig["p_sen"]
    df_v["p_aqi_exc"] = sig["p_aqi_exc"]
    df_v["p_bnd_exc"] = sig["p_bnd_exc"]
    df_v["y_hr"] = (df_v["Tomorrow_Risk_Tier"].astype(int) == 2).astype(int)
    df_v["pred_hr"] = (df_v["p_gen"] >= t_gen).astype(int)
    df_v["pred_sen"] = (df_v["p_sen"] >= t_sen).astype(int)
    df_v["outcome"] = np.where(
        (df_v["y_hr"] == 1) & (df_v["pred_hr"] == 1), "TP",
        np.where((df_v["y_hr"] == 1) & (df_v["pred_hr"] == 0), "FN",
        np.where((df_v["y_hr"] == 0) & (df_v["pred_hr"] == 1), "FP", "TN"))
    )
    df_v["Season"] = pd.to_datetime(df_v["Date"]).dt.month.map(season_from_month)
    df_v["Basin"] = df_v["City"].map(lambda c: BASIN_NAMES.get(AIR_BASIN_MAP.get(c, 5), "Other"))
    df_v["aqi_t0_22"] = pd.to_numeric(df_v["v38_aqi_00_22"], errors="coerce")
    df_v["aqi_eve_2022"] = pd.to_numeric(df_v["v38_aqi_20_22_exact"], errors="coerce")
    df_v["delta_true_22"] = df_v["Tomorrow_AQI"] - df_v["aqi_t0_22"]
    df_v["residual"] = df_v["Tomorrow_AQI"] - df_v["r_pred"]
    # Post-hoc NWP forecast surprise (actual t+1 wind minus NWP t+1 wind forecast)
    df_v["_diag_ws_surprise"] = df_v["_diag_t1_era5_ws"] - pd.to_numeric(df_v["fc_t1_wind_mean"], errors="coerce")
    df_v["_diag_blh_drop_t1"] = df_v["_diag_t1_era5_blh_eve"] - pd.to_numeric(df_v["v38_era5_blh_eve_lag5"], errors="coerce")

    fn = df_v[df_v["outcome"] == "FN"].copy()
    tp = df_v[df_v["outcome"] == "TP"].copy()
    fp = df_v[df_v["outcome"] == "FP"].copy()
    hr = df_v[df_v["y_hr"] == 1].copy()

    # Exact primary failure taxonomy (mutually exclusive first-match attribution)
    def _tag_fn(r: pd.Series) -> str:
        if float(r.get("v38_is_diwali_window") or 0) == 1.0:
            return "festival_diwali_window"
        if pd.notna(r.get("delta_true_22")) and float(r["delta_true_22"]) >= 50.0:
            if pd.notna(r.get("_diag_ws_surprise")) and float(r["_diag_ws_surprise"]) <= -2.0:
                return "sudden_spike_unexpected_wind_drop"
            if pd.notna(r.get("fire_upwind_frp")) and float(r["fire_upwind_frp"]) >= 300.0:
                return "sudden_spike_fire_transport"
            if pd.notna(r.get("_diag_t1_era5_blh_eve")) and float(r["_diag_t1_era5_blh_eve"]) <= 80.0:
                return "sudden_spike_severe_inversion_blh"
            return "sudden_spike_local_or_overnight"
        if r["City"] in INDUSTRIAL_CITIES:
            return "industrial_corridor_underpred"
        if pd.notna(r.get("Tomorrow_AQI")) and float(r["Tomorrow_AQI"]) <= 325.0:
            return "near_300_borderline_301_325"
        if pd.notna(r.get("_diag_ws_surprise")) and float(r["_diag_ws_surprise"]) <= -2.0:
            return "unexpected_wind_reduction"
        if pd.notna(r.get("aqi_eve_2022")) and float(r["aqi_eve_2022"]) >= 300.0:
            return "missed_despite_eve22_gt300"
        return "other_underprediction"

    fn["fn_primary_cause"] = fn.apply(_tag_fn, axis=1)
    cause_counts = fn["fn_primary_cause"].value_counts().to_dict()

    # Exact AQI magnitude buckets of missed High-Risk events
    aqi_buckets = {
        "301_315": int(((fn["Tomorrow_AQI"] > 300) & (fn["Tomorrow_AQI"] <= 315)).sum()),
        "315_330": int(((fn["Tomorrow_AQI"] > 315) & (fn["Tomorrow_AQI"] <= 330)).sum()),
        "330_350": int(((fn["Tomorrow_AQI"] > 330) & (fn["Tomorrow_AQI"] <= 350)).sum()),
        "350_400": int(((fn["Tomorrow_AQI"] > 350) & (fn["Tomorrow_AQI"] <= 400)).sum()),
        "gt_400": int((fn["Tomorrow_AQI"] > 400).sum()),
    }

    # Check how many FNs were caught by Sensitive mode or by Q85 >= 300 or Eve22 >= 300
    diagnostic_signals = {
        "fn_caught_by_sensitive_mode": int((fn["pred_sen"] == 1).sum()),
        "fn_with_q85_ge_300": int((fn["q85"] >= 300.0).sum()),
        "fn_with_r_pred_275_to_300": int(((fn["r_pred"] >= 275.0) & (fn["r_pred"] < 300.0)).sum()),
        "fn_with_r_pred_250_to_275": int(((fn["r_pred"] >= 250.0) & (fn["r_pred"] < 275.0)).sum()),
        "fn_with_r_pred_lt_250": int((fn["r_pred"] < 250.0).sum()),
        "fn_with_eve22_aqi_ge_300": int((fn["aqi_eve_2022"] >= 300.0).sum()),
        "fn_with_eve22_aqi_ge_330": int((fn["aqi_eve_2022"] >= 330.0).sum()),
        "fn_with_delta_true_ge_30": int((fn["delta_true_22"] >= 30.0).sum()),
        "fn_with_delta_true_ge_50": int((fn["delta_true_22"] >= 50.0).sum()),
        "fn_with_delta_true_ge_80": int((fn["delta_true_22"] >= 80.0).sum()),
        "fn_with_t0_aqi_lt_250": int((fn["aqi_t0_22"] < 250.0).sum()),
        "fn_with_t0_aqi_lt_200": int((fn["aqi_t0_22"] < 200.0).sum()),
        "fn_with_posthoc_ws_drop_ge_2kmh": int((fn["_diag_ws_surprise"] <= -2.0).sum()),
        "fn_with_posthoc_blh_eve_le_80m": int((fn["_diag_t1_era5_blh_eve"] <= 80.0).sum()),
        "fn_with_fire_upwind_frp_ge_300": int((pd.to_numeric(fn["fire_upwind_frp"], errors="coerce") >= 300.0).sum()),
        "fn_in_diwali_window": int((pd.to_numeric(fn["v38_is_diwali_window"], errors="coerce") == 1.0).sum()),
        "fn_in_industrial_cities": int(fn["City"].isin(INDUSTRIAL_CITIES).sum()),
        "fn_with_upwind_aqi_gt_self_plus_30": int((pd.to_numeric(fn["v38_sp_upwind_minus_self_aqi"], errors="coerce") >= 30.0).sum()),
        "fp_with_eve22_aqi_ge_300": int((fp["aqi_eve_2022"] >= 300.0).sum()),
        "fp_with_delta_true_le_minus50": int((fp["delta_true_22"] <= -50.0).sum()),
        "fp_with_posthoc_ws_surge_ge_2kmh": int((fp["_diag_ws_surprise"] >= 2.0).sum()),
        "fp_with_posthoc_t1_rain_gt_1mm": int((fp["_diag_t1_era5_rain"] > 1.0).sum()),
    }

    # Check exact PR frontier ceiling on FULL 2024 (unseen base learners) and Val-Cal-Ext 2024
    def _pr_table(sub: pd.DataFrame) -> List[Dict[str, Any]]:
        yh = sub["y_hr"].to_numpy()
        p = sub["p_gen"].to_numpy()
        rows = []
        for target_p in (0.70, 0.75, 0.80, 0.83, 0.85, 0.88, 0.90):
            order = np.argsort(-p)
            ys = yh[order]
            tp_c = np.cumsum(ys)
            n_c = np.arange(1, len(ys) + 1)
            pr = tp_c / n_c
            rc = tp_c / max(1, int(yh.sum()))
            ok = (pr >= target_p) & (n_c >= 10)
            if ok.any():
                idx = int(np.where(ok)[0][-1])
                rows.append({
                    "target_prec_pct": round(target_p * 100, 1),
                    "actual_prec_pct": round(float(pr[idx] * 100), 2),
                    "recall_pct": round(float(rc[idx] * 100), 2),
                    "t": round(float(p[order[idx]]), 4),
                    "TP": int(tp_c[idx]),
                    "FP": int(n_c[idx] - tp_c[idx]),
                    "FN": int(yh.sum() - tp_c[idx]),
                })
        return rows

    by_city = hr.groupby("City").agg(
        HR_Pos=("y_hr", "count"),
        TP=("outcome", lambda s: int((s == "TP").sum())),
        FN=("outcome", lambda s: int((s == "FN").sum())),
        Med_True_AQI=("Tomorrow_AQI", "median"),
        Med_T0_22_AQI=("aqi_t0_22", "median"),
        Med_Eve22_AQI=("aqi_eve_2022", "median"),
        Med_Pred_AQI=("r_pred", "median"),
        Med_Residual=("residual", "median"),
        Med_Delta_True=("delta_true_22", "median"),
    ).reset_index()
    by_city["Recall_pct"] = np.round(by_city["TP"] / np.maximum(by_city["HR_Pos"], 1) * 100.0, 2)
    by_city["FN_Rate_pct"] = np.round(by_city["FN"] / np.maximum(by_city["HR_Pos"], 1) * 100.0, 2)
    by_city = by_city.sort_values("FN", ascending=False)

    by_season = hr.groupby("Season").agg(
        HR_Pos=("y_hr", "count"),
        TP=("outcome", lambda s: int((s == "TP").sum())),
        FN=("outcome", lambda s: int((s == "FN").sum())),
        Med_True_AQI=("Tomorrow_AQI", "median"),
        Med_Pred_AQI=("r_pred", "median"),
        Med_Delta_True=("delta_true_22", "median"),
    ).reset_index()
    by_season["Recall_pct"] = np.round(by_season["TP"] / np.maximum(by_season["HR_Pos"], 1) * 100.0, 2)

    by_basin = hr.groupby("Basin").agg(
        HR_Pos=("y_hr", "count"),
        TP=("outcome", lambda s: int((s == "TP").sum())),
        FN=("outcome", lambda s: int((s == "FN").sum())),
        Med_True_AQI=("Tomorrow_AQI", "median"),
        Med_Pred_AQI=("r_pred", "median"),
    ).reset_index()
    by_basin["Recall_pct"] = np.round(by_basin["TP"] / np.maximum(by_basin["HR_Pos"], 1) * 100.0, 2)

    by_dom = hr.groupby("Tomorrow_dominant_pollutant", dropna=False).agg(
        HR_Pos=("y_hr", "count"),
        TP=("outcome", lambda s: int((s == "TP").sum())),
        FN=("outcome", lambda s: int((s == "FN").sum())),
    ).reset_index()
    by_dom["Recall_pct"] = np.round(by_dom["TP"] / np.maximum(by_dom["HR_Pos"], 1) * 100.0, 2)

    compare_cols = [
        "aqi_t0_22", "aqi_eve_2022", "v38_aqi_21_22_exact", "v38_pm25_22h", "v38_pm25_stn_p90_00_22",
        "v38_pm25_eve_stn_p90_20_22", "v38_pm25_eve_ramp_2022_vs_1820", "v38_pm25_22h_over_ws22",
        "v38_gmet_ws_20_22", "v38_gmet_ws_22h", "v38_gmet_rh_20_22", "v38_gmet_temp_drop_14_to_2022",
        "fc_t1_wind_mean", "fc_t1_ws_12_17", "fc_t1_ws_18_23", "v38_fc_ws_eve_collapse", "fc_t1_precip_sum",
        "fire_upwind_frp", "v38_sp_upwind_minus_self_aqi", "v38_sp_delhi_pm25_20_22",
        "r_pred", "residual", "delta_true_22", "p_gen",
        "_diag_t1_era5_ws", "_diag_ws_surprise", "_diag_t1_era5_blh_eve", "_diag_t1_era5_rain",
    ]
    med_table = {
        c: {"FN": _safe_med(fn[c]), "TP": _safe_med(tp[c]), "FP": _safe_med(fp[c])}
        for c in compare_cols if c in df_v.columns
    }

    # Check non-HR days in Train <= 2023 + Val 2024 to quantify how many HR events occur with a22 < 120 / 150
    df_tr = df_fe[df_fe["Date"] <= "2023-12-23"]
    tr_hr = df_tr[df_tr["Tomorrow_Risk_Tier"].astype(int) == 2]
    regime_stats = {
        "train_total": int(len(df_tr)),
        "train_hr_total": int(len(tr_hr)),
        "train_hr_with_a22_ge_100": int((pd.to_numeric(tr_hr["v38_aqi_00_22"], errors="coerce") >= 100).sum()),
        "train_hr_with_a22_ge_130": int((pd.to_numeric(tr_hr["v38_aqi_00_22"], errors="coerce") >= 130).sum()),
        "train_hr_with_a22_ge_150": int((pd.to_numeric(tr_hr["v38_aqi_00_22"], errors="coerce") >= 150).sum()),
        "train_hr_with_a22_missing": int(pd.to_numeric(tr_hr["v38_aqi_00_22"], errors="coerce").isna().sum()),
        "val24_total": int(len(df_v)),
        "val24_hr_total": int(len(hr)),
        "val24_hr_with_a22_ge_100": int((hr["aqi_t0_22"] >= 100).sum()),
        "val24_hr_with_a22_ge_130": int((hr["aqi_t0_22"] >= 130).sum()),
        "val24_hr_with_a22_ge_150": int((hr["aqi_t0_22"] >= 150).sum()),
        "val24_hr_with_a22_missing": int(hr["aqi_t0_22"].isna().sum()),
    }

    # Detailed CSV of all FN and FP cases for inspection
    cols_export = [
        "City", "Date", "Target_Date_h1", "Season", "Basin", "outcome",
        "Tomorrow_AQI", "Tomorrow_dominant_pollutant", "r_pred", "q15", "q85", "residual",
        "p_gen", "p_sen", "p_aqi_exc", "p_bnd_exc", "aqi_t0_22", "aqi_eve_2022",
        "delta_true_22", "fc_t1_wind_mean", "fc_t1_ws_18_23", "v38_fc_ws_eve_collapse",
        "fire_upwind_frp", "v38_is_diwali_window",
        "_diag_t1_era5_ws", "_diag_ws_surprise", "_diag_t1_era5_blh_eve", "_diag_t1_era5_rain",
    ]
    fn_fp_export = pd.concat([fn.assign(cause=fn["fn_primary_cause"]), fp.assign(cause="false_positive")], ignore_index=True)
    fn_fp_export[[c for c in cols_export if c in fn_fp_export.columns] + ["cause"]].sort_values(
        ["outcome", "Tomorrow_AQI"], ascending=[True, False]
    ).to_csv(OUT_DIR / "v310_val2024_fn_fp_cases.csv", index=False)

    # Check live OGD status on 2026-12-19 & incremental store counts
    ogd_live = fetch_realtime_cpcb_data_gov(persist_db=True)
    ogd_summary = {
        "api_key_configured": bool(get_data_gov_api_key()),
        "status": ogd_live.get("status"),
        "available": ogd_live.get("available"),
        "raw_records_fetched": ogd_live.get("raw_records_fetched"),
        "total_reported": ogd_live.get("total_reported"),
        "pages_fetched": ogd_live.get("pages_fetched"),
        "quality_audit": ogd_live.get("quality_audit"),
        "cache_meta": ogd_live.get("cache_meta"),
        "cities_covered_count": len(ogd_live.get("cities") or {}),
        "cities_covered": sorted((ogd_live.get("cities") or {}).keys()),
    }

    with sqlite3.connect(str(PROJECT_ROOT / "database" / "airseva.db")) as con:
        store_by_date_hr = con.execute(
            "SELECT obs_date_ist, obs_hour_ist, COUNT(DISTINCT city), COUNT(*) FROM v39_cpcb_hourly_store GROUP BY 1, 2 ORDER BY 1, 2"
        ).fetchall()
    ledger = V3VerificationMonitor().get_verification_dashboard()

    report: Dict[str, Any] = {
        "diagnostic_split": "Val 2024 (<= 2024-12-23, 100% unseen by V3.8.1_2300_Clean base learners; Train <= 2023-12-23 used for regime coverage)",
        "val_2024_summary": {
            "N": int(len(df_v)),
            "HR_Pos": int(df_v["y_hr"].sum()),
            "TP": int(len(tp)), "FN": int(len(fn)), "FP": int(len(fp)), "TN": int((df_v["outcome"] == "TN").sum()),
            "r2": round(float(r2_score(df_v["Tomorrow_AQI"], df_v["r_pred"])), 4),
            "rmse": round(float(root_mean_squared_error(df_v["Tomorrow_AQI"], df_v["r_pred"])), 2),
            "pr_auc": round(float(average_precision_score(df_v["y_hr"], df_v["p_gen"])), 4),
            "roc_auc": round(float(roc_auc_score(df_v["y_hr"], df_v["p_gen"])), 4),
            "gen_prec_pct": round(float(precision_score(df_v["y_hr"], df_v["pred_hr"], zero_division=0) * 100), 2),
            "gen_rec_pct": round(float(recall_score(df_v["y_hr"], df_v["pred_hr"], zero_division=0) * 100), 2),
            "sens_rec_pct": round(float(recall_score(df_v["y_hr"], df_v["pred_sen"], zero_division=0) * 100), 2),
        },
        "fn_primary_cause_taxonomy": cause_counts,
        "fn_aqi_magnitude_buckets": aqi_buckets,
        "diagnostic_flags": diagnostic_signals,
        "regime_coverage": regime_stats,
        "pr_frontier_val2024_all": _pr_table(df_v),
        "pr_frontier_val_cal_ext": _pr_table(df_v[m_vc.loc[in_24].to_numpy()] if len(m_vc.loc[in_24]) == len(df_v) else df_v),
        "by_city": by_city.to_dict(orient="records"),
        "by_season": by_season.to_dict(orient="records"),
        "by_basin": by_basin.to_dict(orient="records"),
        "by_dominant_pollutant": by_dom.to_dict(orient="records"),
        "medians_FN_TP_FP": med_table,
        "live_ogd_2026_12_19": ogd_summary,
        "v39_cpcb_hourly_store_buckets": [
            {"date": r[0], "hour_ist": r[1], "distinct_cities": r[2], "rows": r[3]} for r in store_by_date_hr
        ],
        "prospective_ledger_summary": {
            "total_logged": ledger.get("total_logged"),
            "verified_forecasts": ledger.get("verified_forecasts"),
            "verified_backtest": ledger.get("verified_backtest"),
            "pending_verification": ledger.get("pending_verification"),
            "verified_live_non_backtest": ledger.get("verified_live_non_backtest"),
        },
    }
    return report


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rep = run_fn_diagnostics()
    (OUT_DIR / "v310_task1_fn_diagnostics.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    pd.DataFrame(rep["by_city"]).to_csv(OUT_DIR / "v310_fn_by_city_val2024.csv", index=False)
    print(json.dumps({
        "val_2024_summary": rep["val_2024_summary"],
        "fn_primary_cause_taxonomy": rep["fn_primary_cause_taxonomy"],
        "fn_aqi_magnitude_buckets": rep["fn_aqi_magnitude_buckets"],
        "diagnostic_flags": rep["diagnostic_flags"],
        "regime_coverage": rep["regime_coverage"],
        "pr_frontier_val2024_all": rep["pr_frontier_val2024_all"],
        "by_season": rep["by_season"],
        "by_basin": rep["by_basin"],
        "live_ogd_2026_12_19": rep["live_ogd_2026_12_19"],
        "store_buckets": rep["v39_cpcb_hourly_store_buckets"],
        "ledger": rep["prospective_ledger_summary"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
