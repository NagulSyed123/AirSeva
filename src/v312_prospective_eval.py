"""
AirSeva V3.12 — Paired Prospective Shadow Logging & Live Evaluation Engine.

Preserves `V3.8.1_2300_Clean` as the frozen Champion and runs `V3.12_Residual_Challenger`
(`Blend50_ResCAMS_Exc25`) side-by-side in shadow mode on genuinely new ground observations
with IDENTICAL forecast cutoffs.

Zero Fabrication & Zero Leakage Guarantees:
- Never invents missing ground hours, missing pollutants, missing lags, or fake AQI defaults.
- Strictly separates:
  1. `cutoff_tag = '2300_IST_strict'` (issued at 23:00 IST using <=22:59 IST ground data)
     vs `'pre23_shadow_snapshot'` (smoke/manual snapshot outside 23:00 IST).
  2. `parity_status = 'full_2300_parity'` (>=16h observed today + genuine lag7 + NWP t+1)
     vs `'warmup_partial_history'` (honestly logged during initial 1-7d collection warmup).
  3. Live verified metrics (`is_backtest=0`, post-cutoff >=16h complete days ONLY)
     vs frozen `2025-2026` development benchmark reference.
- Immutable logging (`INSERT OR IGNORE` / `UNIQUE(issue_date_ist, target_date_ist, city, cutoff_tag)`).
- Reconciles BOTH models together strictly against identical complete days (`>=16` unique IST hours).
"""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import norm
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
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CITY_COORDS, DATABASE_PATH  # noqa: E402
from scripts.run_v38_experiments import _extract_signals_v38  # noqa: E402
from src.preprocessing import calc_cpcb_sub_index, get_cpcb_category, map_risk_tier  # noqa: E402
from src.v3_monitoring import V3VerificationMonitor  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

IST_TZ = ZoneInfo("Asia/Kolkata")
CHAMP_BUNDLE_PATH = PROJECT_ROOT / "reports" / "v38_opt" / "v38_2300_bundle.joblib"
CHAL_BUNDLE_PATH = PROJECT_ROOT / "reports" / "v312_cams_ads" / "residual_exp" / "v312_res_challenger_bundle.joblib"
DEV_SUMMARY_PATH = PROJECT_ROOT / "reports" / "v312_cams_ads" / "residual_exp" / "v312_res_summary.json"
PROSPECTIVE_REPORT_PATH = PROJECT_ROOT / "reports" / "v312_prospective" / "v312_prospective_live_status.json"
PROSPECTIVE_SHADOW_PQ = DATA_PROCESSED_DIR / "v312_prospective_shadow_log.parquet"

CHAMP_MODEL_TAG = "V3.8.1_2300_Clean_Champion"
CHAL_MODEL_TAG = "V3.12_Residual_Challenger"
SHADOW_SERVICE_WINDOW = "23:00_IST_prospective_shadow"
PRE23_SERVICE_WINDOW = "pre23_IST_shadow_snapshot"

_CACHE_BUNDLES: Dict[str, Any] = {}


def _load_bundles(
    champ_path: Path = CHAMP_BUNDLE_PATH,
    chal_path: Path = CHAL_BUNDLE_PATH,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    key = f"{champ_path}|{chal_path}"
    if key not in _CACHE_BUNDLES:
        _CACHE_BUNDLES[key] = (joblib.load(champ_path), joblib.load(chal_path))
    return _CACHE_BUNDLES[key]


def init_v312_prospective_tables(db_path: str | Path = DATABASE_PATH) -> None:
    """Create immutable dual shadow-logging table without touching existing tables."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path), timeout=15) as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS v312_prospective_shadow_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                logged_at_utc TEXT NOT NULL,
                cutoff_ist TEXT NOT NULL,
                cutoff_tag TEXT NOT NULL,
                issue_date_ist TEXT NOT NULL,
                target_date_ist TEXT NOT NULL,
                city TEXT NOT NULL,
                source_tier TEXT NOT NULL,
                cams_source TEXT NOT NULL,
                nwp_t1_available INTEGER NOT NULL,
                ground_hours_obs_t0 INTEGER NOT NULL,
                ground_aqi_t0 REAL,
                lag1_obs_ready INTEGER NOT NULL,
                lag7_obs_ready INTEGER NOT NULL,
                champ_feats_present INTEGER NOT NULL,
                champ_feats_total INTEGER NOT NULL,
                chal_feats_present INTEGER NOT NULL,
                chal_feats_total INTEGER NOT NULL,
                parity_status TEXT NOT NULL,
                v381_pred_aqi REAL NOT NULL,
                v381_p_gen REAL NOT NULL,
                v381_p_sen REAL NOT NULL,
                v381_pred_hr_gen INTEGER NOT NULL,
                v381_pred_hr_sen INTEGER NOT NULL,
                v381_lo80 REAL,
                v381_hi80 REAL,
                v381_lo90 REAL,
                v381_hi90 REAL,
                v312_delta_hat REAL,
                v312_pred_aqi REAL NOT NULL,
                v312_p_gen REAL NOT NULL,
                v312_p_sen REAL NOT NULL,
                v312_pred_hr_gen INTEGER NOT NULL,
                v312_pred_hr_sen INTEGER NOT NULL,
                v312_lo80 REAL,
                v312_hi80 REAL,
                v312_lo90 REAL,
                v312_hi90 REAL,
                actual_aqi REAL,
                actual_hours_obs INTEGER,
                actual_source TEXT,
                verified_at_utc TEXT,
                UNIQUE(issue_date_ist, target_date_ist, city, cutoff_tag)
            );
            """
        )
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_v312_shadow_target ON v312_prospective_shadow_log(target_date_ist, cutoff_tag, city);"
        )
        con.commit()


def _parse_json_safe(s: Any) -> Dict[str, Any]:
    if not s or not isinstance(s, str):
        return {}
    try:
        out = json.loads(s)
        return out if isinstance(out, dict) else {}
    except Exception:
        return {}


def _is_diwali_window(target_date_str: str) -> float:
    # Deterministic calendar windows (2025-2027), never uses observations
    diwali_dates = ["2025-10-20", "2026-11-08", "2027-10-29"]
    td = pd.Timestamp(target_date_str)
    for ds in diwali_dates:
        if abs((td - pd.Timestamp(ds)).days) <= 2:
            return 1.0
    return 0.0


def _build_city_causal_row(
    city: str,
    issue_date_ist: str,
    target_date_ist: str,
    max_hour_t0: int,
    df_city_hist: pd.DataFrame,
    ctm_map: Dict[Tuple[str, str, str], Dict[str, Any]],
    priors: Dict[str, Any],
    b38_feats: Sequence[str],
    chal_cols: Sequence[str],
) -> Optional[Dict[str, Any]]:
    """Construct one strictly causal feature row from genuine observed store + archived t+1 forecasts."""
    today_sub = df_city_hist[
        (df_city_hist["obs_date_ist"] == issue_date_ist) & (df_city_hist["obs_hour_ist"] <= max_hour_t0)
    ].sort_values("obs_hour_ist")
    if today_sub.empty or today_sub["cpcb_aqi"].dropna().empty:
        return None

    t0_hours = int(today_sub["obs_hour_ist"].nunique())
    t0_aqi_vals = pd.to_numeric(today_sub["cpcb_aqi"], errors="coerce")
    aqi_00_22 = float(t0_aqi_vals.mean()) if t0_aqi_vals.notna().any() else np.nan
    if not np.isfinite(aqi_00_22):
        return None

    row: Dict[str, Any] = {c: np.nan for c in set(b38_feats).union(chal_cols)}
    row["City"] = city
    row["Date"] = issue_date_ist
    row["Target_Date_h1"] = target_date_ist
    row["v38_aqi_00_22"] = aqi_00_22

    # Evening & exact late-hour ground slices (<= max_hour_t0)
    s_20_22 = today_sub[today_sub["obs_hour_ist"].between(20, 22)]
    s_21_22 = today_sub[today_sub["obs_hour_ist"].between(21, 22)]
    s_18_20 = today_sub[today_sub["obs_hour_ist"].between(18, 20)]
    s_12_16 = today_sub[today_sub["obs_hour_ist"].between(12, 16)]
    s_22h = today_sub[today_sub["obs_hour_ist"] == 22]

    def _m(sub: pd.DataFrame, col: str) -> float:
        vals = pd.to_numeric(sub[col], errors="coerce").dropna() if (not sub.empty and col in sub.columns) else pd.Series(dtype=float)
        return float(vals.mean()) if not vals.empty else np.nan

    row["v38_aqi_20_22_exact"] = _m(s_20_22, "cpcb_aqi")
    row["v38_aqi_21_22_exact"] = _m(s_21_22, "cpcb_aqi")
    row["v38_pm25_00_22"] = _m(today_sub, "pm25_conc")
    row["v38_pm25_20_22"] = _m(s_20_22, "pm25_conc")
    row["v38_pm25_22h"] = _m(s_22h, "pm25_conc")
    row["v38_pm10_00_22"] = _m(today_sub, "pm10_conc")
    row["v38_pm10_20_22"] = _m(s_20_22, "pm10_conc")
    row["v38_no2_00_22"] = _m(today_sub, "no2_conc")
    row["v38_no2_20_22"] = _m(s_20_22, "no2_conc")
    row["v38_o3_12_17"] = _m(today_sub[today_sub["obs_hour_ist"].between(12, 17)], "o3_conc")
    if "o3_conc" in today_sub.columns and today_sub["o3_conc"].notna().sum() >= 6:
        o3_ser = pd.to_numeric(today_sub["o3_conc"], errors="coerce")
        row["v38_o3_max8h_00_22"] = float(o3_ser.rolling(8, min_periods=6).mean().max())

    # Evening trajectory ramps & slopes (strictly observed hours only)
    pm25_1820 = _m(s_18_20, "pm25_conc")
    pm25_1216 = _m(s_12_16, "pm25_conc")
    pm25_2122 = _m(s_21_22, "pm25_conc")
    if np.isfinite(row["v38_pm25_20_22"]) and np.isfinite(pm25_1820):
        row["v38_pm25_eve_ramp_2022_vs_1820"] = row["v38_pm25_20_22"] - pm25_1820
    if np.isfinite(row["v38_pm25_22h"]) and np.isfinite(pm25_1820):
        row["v38_pm25_late_ramp_22_vs_1820"] = row["v38_pm25_22h"] - pm25_1820
    if np.isfinite(pm25_2122) and np.isfinite(pm25_1216):
        row["v38_pm25_accel_2122_vs_1216"] = pm25_2122 - pm25_1216

    eve_17_22 = today_sub[today_sub["obs_hour_ist"].between(17, 22)]
    for col_src, col_dst in [("pm25_conc", "v310_pm25_slope_17_22"), ("pm10_conc", "v310_pm10_slope_17_22")]:
        ev_ok = eve_17_22.dropna(subset=[col_src])
        if ev_ok["obs_hour_ist"].nunique() >= 3:
            row[col_dst] = float(np.polyfit(ev_ok["obs_hour_ist"].to_numpy(float), ev_ok[col_src].to_numpy(float), 1)[0])

    # Genuine prior-day lags from observed store ONLY (NO fabrication!)
    ref_dt = pd.Timestamp(issue_date_ist)
    prior_hist = df_city_hist[df_city_hist["obs_date_ist"] < issue_date_ist].copy()
    lag_vals: Dict[int, float] = {}
    if not prior_hist.empty:
        daily_p = (
            prior_hist.groupby("obs_date_ist", as_index=False)
            .agg(n_hrs=("obs_hour_ist", "nunique"), aqi_mean=("cpcb_aqi", "mean"), pm25_mean=("pm25_conc", "mean"))
        )
        d_map = {str(r["obs_date_ist"]): r for _, r in daily_p.iterrows()}
        for k in range(1, 15):
            ds = (ref_dt - pd.Timedelta(days=k)).strftime("%Y-%m-%d")
            rec = d_map.get(ds)
            if rec is not None and pd.notna(rec["aqi_mean"]):
                lag_vals[k] = float(rec["aqi_mean"])
        if 1 in lag_vals:
            row["AQI_lag_1"] = lag_vals[1]
            row["v38_aqi_0022_diff_lag1"] = aqi_00_22 - lag_vals[1]
            row["v38_aqi_0022_delta24"] = aqi_00_22 - lag_vals[1]
            ds1 = (ref_dt - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            if pd.notna(d_map[ds1]["pm25_mean"]) and np.isfinite(row["v38_pm25_00_22"]):
                row["v38_pm25_0022_delta24"] = row["v38_pm25_00_22"] - float(d_map[ds1]["pm25_mean"])
        if 2 in lag_vals:
            row["v38_aqi_0022_diff_lag2"] = aqi_00_22 - lag_vals[2]
        if 7 in lag_vals:
            row["AQI_lag_7"] = lag_vals[7]
        l3 = [lag_vals[k] for k in (1, 2, 3) if k in lag_vals]
        if len(l3) >= 2:
            row["v38_aqi_lag1_roll3"] = float(np.mean(l3))
        l7 = [lag_vals[k] for k in range(1, 8) if k in lag_vals]
        if len(l7) >= 5:
            row["v38_aqi_lag1_roll7"] = float(np.mean(l7))
        if len(l7) >= 7:
            row["v38_aqi_lag1_ema3"] = float(pd.Series(list(reversed(l7))).ewm(span=3, adjust=False).mean().iloc[-1])

    lag1_ready = int(1 in lag_vals)
    lag7_ready = int(len([k for k in range(1, 8) if k in lag_vals]) >= 7)

    # Pre-issued NWP t+1 forecast features
    nwp = ctm_map.get((issue_date_ist, target_date_ist, "open_meteo_nwp_fc"))
    nwp_ok = 0
    if nwp:
        nwp_ok = 1
        row["fc_t1_wind_mean"] = nwp.get("ws_mean", np.nan)
        row["fc_t1_ws_12_17"] = nwp.get("ws_12_17", np.nan)
        row["fc_t1_ws_18_23"] = nwp.get("ws_18_23", np.nan)
        row["fc_t1_temp_mean"] = nwp.get("temp_mean", np.nan)
        row["fc_t1_rh_mean"] = nwp.get("rh_mean", np.nan)
        pr_s = nwp.get("precip_sum", np.nan)
        row["fc_t1_precip_sum"] = pr_s
        if pr_s is not None and np.isfinite(pr_s):
            row["fc_t1_rain_flag"] = float(1.0 if pr_s >= 1.0 else 0.0)
        ws12, ws18 = row["fc_t1_ws_12_17"], row["fc_t1_ws_18_23"]
        if ws12 is not None and ws18 is not None and np.isfinite(ws12) and np.isfinite(ws18):
            row["v38_fc_ws_eve_collapse"] = float(ws12 - ws18)

    # Pre-issued Open-Meteo CAMS t+1 proxy features (explicitly labeled open_meteo_cams_proxy!)
    cams = ctm_map.get((issue_date_ist, target_date_ist, "open_meteo_cams_fc"))
    cams_source = "unavailable"
    if cams:
        cams_source = "open_meteo_cams_proxy"
        pm25_c = cams.get("pm25", np.nan)
        pm10_c = cams.get("pm10", np.nan)
        o3_c = cams.get("o3", np.nan)
        aqi_c = cams.get("pred_aqi", np.nan)
        if pm25_c is not None and np.isfinite(pm25_c):
            row["cads_pm25_tw_mean"] = float(pm25_c)
            if np.isfinite(row["v38_pm25_00_22"]):
                row["cads_pm25_jump_vs_t0"] = float(pm25_c - row["v38_pm25_00_22"])
                row["cads_pm25_ratio_vs_t0"] = float(pm25_c / max(row["v38_pm25_00_22"], 1.0))
                sub_p_c = calc_cpcb_sub_index("PM2.5", float(pm25_c))
                sub_p_0 = calc_cpcb_sub_index("PM2.5", float(row["v38_pm25_00_22"]))
                row["cads_pm25_sub_jump_vs_t0"] = float(sub_p_c - sub_p_0)
        if pm10_c is not None and np.isfinite(pm10_c):
            row["cads_pm10_tw_mean"] = float(pm10_c)
            if np.isfinite(row["v38_pm10_00_22"]):
                row["cads_pm10_jump_vs_t0"] = float(pm10_c - row["v38_pm10_00_22"])
        if o3_c is not None and np.isfinite(o3_c):
            row["cads_o3_tw_mean"] = float(o3_c)
            if np.isfinite(row["v38_o3_max8h_00_22"]):
                row["cads_o3_jump_vs_t0"] = float(o3_c - row["v38_o3_max8h_00_22"])
        if aqi_c is not None and np.isfinite(aqi_c):
            row["cads_aqi_jump_vs_t0"] = float(aqi_c - aqi_00_22)
            row["cads_aqi_ratio_vs_t0"] = float(aqi_c / max(aqi_00_22, 1.0))
        if cams.get("aod") is not None and np.isfinite(cams["aod"]):
            row["cads_aod_max"] = float(cams["aod"])
        # Prior-day CAMS diff1 only if prior day archive genuinely exists
        prev_issue = (ref_dt - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        prev_cams = ctm_map.get((prev_issue, issue_date_ist, "open_meteo_cams_fc"))
        if prev_cams:
            if aqi_c is not None and prev_cams.get("pred_aqi") is not None:
                row["cads_aqi_t1_diff1"] = float(aqi_c - prev_cams["pred_aqi"])
            if pm25_c is not None and prev_cams.get("pm25") is not None:
                row["cads_pm25_mean_diff1"] = float(pm25_c - prev_cams["pm25"])
            if pm10_c is not None and prev_cams.get("pm10") is not None:
                row["cads_pm10_mean_diff1"] = float(pm10_c - prev_cams["pm10"])

    # Deterministic calendar, city coordinates, basin & Diwali indicators
    doy = float(ref_dt.dayofyear)
    mon = float(ref_dt.month)
    dow = float(ref_dt.dayofweek)
    row["doy_sin"] = float(np.sin(2 * np.pi * doy / 365.25))
    row["doy_cos"] = float(np.cos(2 * np.pi * doy / 365.25))
    row["month_sin"] = float(np.sin(2 * np.pi * mon / 12.0))
    row["month_cos"] = float(np.cos(2 * np.pi * mon / 12.0))
    row["dow_sin"] = float(np.sin(2 * np.pi * dow / 7.0))
    row["dow_cos"] = float(np.cos(2 * np.pi * dow / 7.0))
    row["is_weekend"] = float(1.0 if dow >= 5 else 0.0)
    row["v38_is_diwali_window"] = _is_diwali_window(target_date_ist)

    meta = CITY_COORDS.get(city, {})
    row["latitude"] = float(meta["lat"]) if "lat" in meta else np.nan
    row["longitude"] = float(meta["lon"]) if "lon" in meta else np.nan
    city_map = priors.get("city_map", {}) if isinstance(priors, dict) else {}
    basin_map = priors.get("basin_map", {}) if isinstance(priors, dict) else {}
    city_basin = priors.get("city_basin", {}) if isinstance(priors, dict) else {}
    row["city_id"] = float(city_map[city]) if city in city_map else -1.0
    if city in city_basin:
        bn = city_basin[city]
        row["v38_basin_id"] = float(basin_map.get(bn, -1))
    else:
        row["v38_basin_id"] = float(-1)

    return {
        "row": row,
        "ground_hours_obs_t0": t0_hours,
        "ground_aqi_t0": round(aqi_00_22, 2),
        "lag1_obs_ready": lag1_ready,
        "lag7_obs_ready": lag7_ready,
        "cams_source": cams_source,
        "nwp_t1_available": nwp_ok,
    }


def log_paired_shadow_forecasts(
    db_path: str | Path = DATABASE_PATH,
    now_ist: Optional[datetime] = None,
    cutoff_tag_override: Optional[str] = None,
    cities: Optional[Sequence[str]] = None,
    champ_path: Path = CHAMP_BUNDLE_PATH,
    chal_path: Path = CHAL_BUNDLE_PATH,
    min_hours_full_parity: int = 16,
) -> Dict[str, Any]:
    """
    Generate and immutably log paired Champion (`V3.8.1_2300_Clean`) vs Challenger
    (`V3.12_Residual_Challenger`) `t+1` forecasts at IDENTICAL cutoffs.
    """
    init_v312_prospective_tables(db_path)
    if not champ_path.exists() or not chal_path.exists():
        return {"ok": False, "error": "missing_champion_or_challenger_bundle"}

    ref_now = now_ist or datetime.now(IST_TZ)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=IST_TZ)

    issue_d = ref_now.strftime("%Y-%m-%d")
    target_d = (ref_now + timedelta(days=1)).strftime("%Y-%m-%d")
    if cutoff_tag_override:
        cutoff_tag = cutoff_tag_override
        max_h = 22 if cutoff_tag == "2300_IST_strict" else int(min(22, ref_now.hour))
    elif ref_now.hour == 23:
        cutoff_tag = "2300_IST_strict"
        max_h = 22
    else:
        cutoff_tag = "pre23_shadow_snapshot"
        max_h = int(min(22, ref_now.hour))

    svc_win = SHADOW_SERVICE_WINDOW if cutoff_tag == "2300_IST_strict" else PRE23_SERVICE_WINDOW
    cutoff_ist_str = ref_now.isoformat(timespec="seconds")
    logged_utc = datetime.now(timezone.utc).isoformat()

    b38, b312 = _load_bundles(champ_path, chal_path)
    b38_feats = list(b38["feats"])
    chal_cols = list(b312["cols"])
    priors = b38.get("priors", {})

    with sqlite3.connect(str(db_path), timeout=15) as con:
        has_h = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='v39_cpcb_hourly_store'").fetchone()
        if not has_h:
            return {"ok": True, "logged_pairs": 0, "skipped_no_ground_today": 0, "reason": "no_hourly_store"}
        df_h = pd.read_sql_query(
            """
            SELECT city, obs_date_ist, obs_hour_ist, cpcb_aqi, concentrations_json, station_count
            FROM v39_cpcb_hourly_store
            WHERE obs_date_ist <= ? AND obs_date_ist >= ?
            ORDER BY city, obs_date_ist, obs_hour_ist
            """,
            con,
            params=(issue_d, (pd.Timestamp(issue_d) - pd.Timedelta(days=16)).strftime("%Y-%m-%d")),
        )
        has_ctm = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='v311_ctm_forecast_archive'").fetchone()
        df_ctm = pd.read_sql_query(
            """
            SELECT issue_date_ist, target_date_ist, city, source, pred_aqi, pm25, pm10, no2, o3, co,
                   dust, aod, blh, ws_mean, ws_12_17, ws_18_23, temp_mean, rh_mean, precip_sum
            FROM v311_ctm_forecast_archive
            WHERE issue_date_ist IN (?, ?)
            """,
            con,
            params=(issue_d, (pd.Timestamp(issue_d) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")),
        ) if has_ctm else pd.DataFrame()

    if df_h.empty:
        return {"ok": True, "logged_pairs": 0, "skipped_no_ground_today": 0, "reason": "empty_hourly_store"}

    # Parse concentrations_json cleanly
    conc_parsed = df_h["concentrations_json"].map(_parse_json_safe)
    df_h["pm25_conc"] = conc_parsed.map(lambda d: d.get("PM2.5"))
    df_h["pm10_conc"] = conc_parsed.map(lambda d: d.get("PM10"))
    df_h["no2_conc"] = conc_parsed.map(lambda d: d.get("NO2"))
    df_h["o3_conc"] = conc_parsed.map(lambda d: d.get("O3"))
    for cc in ("cpcb_aqi", "pm25_conc", "pm10_conc", "no2_conc", "o3_conc"):
        df_h[cc] = pd.to_numeric(df_h[cc], errors="coerce")

    ctm_by_city: Dict[str, Dict[Tuple[str, str, str], Dict[str, Any]]] = {}
    if not df_ctm.empty:
        for _, r in df_ctm.iterrows():
            ctm_by_city.setdefault(str(r["city"]), {})[
                (str(r["issue_date_ist"]), str(r["target_date_ist"]), str(r["source"]))
            ] = r.to_dict()

    target_cities = list(cities) if cities else sorted(df_h["city"].unique().tolist())
    built_rows: List[Dict[str, Any]] = []
    meta_rows: List[Dict[str, Any]] = []
    skipped_no_t0 = 0
    for city in target_cities:
        g_c = df_h[df_h["city"] == city]
        if g_c.empty:
            skipped_no_t0 += 1
            continue
        res = _build_city_causal_row(
            city=city, issue_date_ist=issue_d, target_date_ist=target_d, max_hour_t0=max_h,
            df_city_hist=g_c, ctm_map=ctm_by_city.get(city, {}), priors=priors,
            b38_feats=b38_feats, chal_cols=chal_cols,
        )
        if res is None:
            skipped_no_t0 += 1
            continue
        built_rows.append(res["row"])
        meta_rows.append({k: v for k, v in res.items() if k != "row"})

    if not built_rows:
        return {
            "ok": True, "cutoff_tag": cutoff_tag, "issue_date_ist": issue_d,
            "target_date_ist": target_d, "logged_pairs": 0, "skipped_no_ground_today": skipped_no_t0,
        }

    df_in = pd.DataFrame(built_rows)
    for c in b38_feats:
        if c not in df_in.columns:
            df_in[c] = np.nan
    for c in chal_cols:
        if c not in df_in.columns:
            df_in[c] = np.nan

    # Run BOTH frozen models on the exact same cutoff snapshot
    s38 = _extract_signals_v38(b38, df_in)
    r38 = np.clip(np.asarray(s38["r_pred"], dtype=float), 0.0, 500.0)
    p38_g = np.clip(np.asarray(s38["p_gen"], dtype=float), 1e-6, 1.0 - 1e-6)
    p38_s = np.clip(np.asarray(s38["p_sen"], dtype=float), 1e-6, 1.0 - 1e-6)

    X_chal = df_in[chal_cols].apply(pd.to_numeric, errors="coerce")
    dt_hat = float(b312["w_cb"]) * b312["cb"].predict(X_chal) + float(b312["w_hg"]) * b312["hg"].predict(X_chal)
    t0_arr = pd.to_numeric(df_in["v38_aqi_00_22"], errors="coerce").to_numpy(float)
    r_res = np.where(np.isfinite(t0_arr), np.clip(t0_arr + dt_hat, 0.0, 500.0), r38)
    w_b = float(b312["w_blend_v381"])
    r312 = np.clip(w_b * r38 + (1.0 - w_b) * r_res, 0.0, 500.0)

    pe = np.clip(norm.cdf((r312 - 300.0) / float(b312["sig_v"])), 1e-4, 1.0 - 1e-4)
    pc = b312["platt_lr"].predict_proba(logit(pe).reshape(-1, 1))[:, 1]
    w_exc = float(b312["w_exc"])
    p312_g = np.clip((1.0 - w_exc) * p38_g + w_exc * pc, 1e-6, 1.0 - 1e-6)
    p312_s = np.maximum(p38_s, p312_g)

    q80_38, q90_38 = float(b38["conformal_q80_width"]), float(b38["conformal_q90_width"])
    q80_12, q90_12 = float(b312["conformal_q80_hw"]), float(b312["conformal_q90_hw"])
    t38_g, t38_s = float(b38["t_general"]), float(b38["t_sensitive"])
    t12_g, t12_s = float(b312["t_general"]), float(b312["t_sensitive"])

    mon = V3VerificationMonitor(db_path=db_path)
    shadow_inserts: List[tuple] = []
    n_v3_logged = 0

    for i, mr in enumerate(meta_rows):
        city = str(df_in.loc[i, "City"])
        c_pres = int(df_in.loc[i, b38_feats].notna().sum())
        ch_pres = int(df_in.loc[i, chal_cols].notna().sum())
        full_par = (
            cutoff_tag == "2300_IST_strict"
            and mr["ground_hours_obs_t0"] >= min_hours_full_parity
            and mr["lag7_obs_ready"] == 1
            and mr["nwp_t1_available"] == 1
        )
        par_status = "full_2300_parity" if full_par else "warmup_partial_history"
        src_tier = (
            "rt_cpcb_plus_open_meteo_cams_proxy"
            if mr["cams_source"] == "open_meteo_cams_proxy"
            else "rt_cpcb_only_no_cams"
        )
        rel_status = "Moderate-High (full parity)" if full_par else "Warmup (partial history)"

        lo80_38, hi80_38 = round(float(np.clip(r38[i] - q80_38, 0.0, 500.0)), 2), round(float(np.clip(r38[i] + q80_38, 0.0, 500.0)), 2)
        lo90_38, hi90_38 = round(float(np.clip(r38[i] - q90_38, 0.0, 500.0)), 2), round(float(np.clip(r38[i] + q90_38, 0.0, 500.0)), 2)
        lo80_12, hi80_12 = round(float(np.clip(r312[i] - q80_12, 0.0, 500.0)), 2), round(float(np.clip(r312[i] + q80_12, 0.0, 500.0)), 2)
        lo90_12, hi90_12 = round(float(np.clip(r312[i] - q90_12, 0.0, 500.0)), 2), round(float(np.clip(r312[i] + q90_12, 0.0, 500.0)), 2)

        shadow_inserts.append((
            logged_utc, cutoff_ist_str, cutoff_tag, issue_d, target_d, city,
            src_tier, mr["cams_source"], int(mr["nwp_t1_available"]),
            int(mr["ground_hours_obs_t0"]), mr["ground_aqi_t0"],
            int(mr["lag1_obs_ready"]), int(mr["lag7_obs_ready"]),
            c_pres, len(b38_feats), ch_pres, len(chal_cols), par_status,
            round(float(r38[i]), 2), round(float(p38_g[i]), 5), round(float(p38_s[i]), 5),
            int(p38_g[i] >= t38_g), int(p38_s[i] >= t38_s), lo80_38, hi80_38, lo90_38, hi90_38,
            round(float(dt_hat[i]), 2), round(float(r312[i]), 2),
            round(float(p312_g[i]), 5), round(float(p312_s[i]), 5),
            int(p312_g[i] >= t12_g), int(p312_s[i] >= t12_s), lo80_12, hi80_12, lo90_12, hi90_12,
        ))

        slug = city.lower().replace(" ", "_")
        mon.log_prediction(
            city=city, forecast_date=target_d, horizon=1,
            model_version=CHAMP_MODEL_TAG, source_tier=src_tier, reliability_status=rel_status,
            predicted_aqi=float(r38[i]), lower_bound=lo80_38, upper_bound=hi80_38,
            prediction_timestamp=cutoff_ist_str,
            prediction_id=f"sh_v381_{cutoff_tag}_{slug}_{issue_d}_{target_d}",
            is_backtest=0, service_window=svc_win,
        )
        mon.log_prediction(
            city=city, forecast_date=target_d, horizon=1,
            model_version=CHAL_MODEL_TAG, source_tier=src_tier, reliability_status=rel_status,
            predicted_aqi=float(r312[i]), lower_bound=lo80_12, upper_bound=hi80_12,
            prediction_timestamp=cutoff_ist_str,
            prediction_id=f"sh_v312_{cutoff_tag}_{slug}_{issue_d}_{target_d}",
            is_backtest=0, service_window=svc_win,
        )
        n_v3_logged += 2

    with sqlite3.connect(str(db_path), timeout=15) as con:
        cur = con.executemany(
            """
            INSERT OR IGNORE INTO v312_prospective_shadow_log (
                logged_at_utc, cutoff_ist, cutoff_tag, issue_date_ist, target_date_ist, city,
                source_tier, cams_source, nwp_t1_available,
                ground_hours_obs_t0, ground_aqi_t0, lag1_obs_ready, lag7_obs_ready,
                champ_feats_present, champ_feats_total, chal_feats_present, chal_feats_total, parity_status,
                v381_pred_aqi, v381_p_gen, v381_p_sen, v381_pred_hr_gen, v381_pred_hr_sen,
                v381_lo80, v381_hi80, v381_lo90, v381_hi90,
                v312_delta_hat, v312_pred_aqi, v312_p_gen, v312_p_sen, v312_pred_hr_gen, v312_pred_hr_sen,
                v312_lo80, v312_hi80, v312_lo90, v312_hi90
            ) VALUES (
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?
            )
            """,
            shadow_inserts,
        )
        con.commit()
        inserted_new = int(cur.rowcount if cur.rowcount is not None and cur.rowcount >= 0 else 0)

    return {
        "ok": True,
        "cutoff_tag": cutoff_tag,
        "cutoff_ist": cutoff_ist_str,
        "issue_date_ist": issue_d,
        "target_date_ist": target_d,
        "candidate_cities": len(target_cities),
        "logged_pairs_inserted": inserted_new,
        "logged_pairs_evaluated": len(shadow_inserts),
        "v3_predictions_attempted": n_v3_logged,
        "skipped_no_ground_today": skipped_no_t0,
        "parity_counts": {
            "full_2300_parity": sum(1 for r in shadow_inserts if r[17] == "full_2300_parity"),
            "warmup_partial_history": sum(1 for r in shadow_inserts if r[17] == "warmup_partial_history"),
        },
    }


def reconcile_shadow_log(
    db_path: str | Path = DATABASE_PATH,
    today_ist: Optional[str] = None,
    min_hours: int = 16,
) -> Dict[str, Any]:
    """
    Reconcile BOTH Champion & Challenger strictly against identical complete prior days
    (`target_date_ist < today_ist` AND `>= min_hours` distinct observed IST hours).
    """
    init_v312_prospective_tables(db_path)
    ref_today = today_ist or datetime.now(IST_TZ).strftime("%Y-%m-%d")
    now_utc = datetime.now(timezone.utc).isoformat()

    actual_map: Dict[Tuple[str, str], Tuple[float, int, str]] = {}
    with sqlite3.connect(str(db_path), timeout=15) as con:
        has_h = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='v39_cpcb_hourly_store'").fetchone()
        if has_h:
            df_ogd = pd.read_sql_query(
                """
                SELECT city, obs_date_ist, AVG(cpcb_aqi) AS aqi, COUNT(DISTINCT obs_hour_ist) AS n_hrs
                FROM v39_cpcb_hourly_store
                WHERE obs_date_ist < ? AND cpcb_aqi IS NOT NULL
                GROUP BY city, obs_date_ist
                HAVING COUNT(DISTINCT obs_hour_ist) >= ?
                """,
                con,
                params=(ref_today, int(min_hours)),
            )
            for _, r in df_ogd.iterrows():
                actual_map[(str(r["city"]), str(r["obs_date_ist"]))] = (
                    round(float(r["aqi"]), 2), int(r["n_hrs"]), "ogd_cpcb_complete_16h"
                )

    updated = 0
    with sqlite3.connect(str(db_path), timeout=15) as con:
        pending = con.execute(
            "SELECT id, city, target_date_ist FROM v312_prospective_shadow_log WHERE actual_aqi IS NULL"
        ).fetchall()
        for row_id, city, target_d in pending:
            key = (str(city), str(target_d))
            if key not in actual_map:
                continue
            act_aqi, act_hrs, act_src = actual_map[key]
            con.execute(
                """
                UPDATE v312_prospective_shadow_log
                SET actual_aqi = ?, actual_hours_obs = ?, actual_source = ?, verified_at_utc = ?
                WHERE id = ? AND actual_aqi IS NULL
                """,
                (act_aqi, act_hrs, act_src, now_utc, row_id),
            )
            updated += 1
        con.commit()

    # Keep v3_predictions ledger in sync strictly on complete >=16h days too
    v3_rec = 0
    if actual_map:
        df_act = pd.DataFrame(
            [{"City": c, "Date": d, "AQI": v[0]} for (c, d), v in actual_map.items()]
        )
        v3_res = V3VerificationMonitor(db_path=db_path).reconcile_with_actuals(df_act)
        v3_rec = int(v3_res.get("reconciled", 0)) if isinstance(v3_res, dict) else 0

    return {
        "reconciled_shadow_pairs": updated,
        "reconciled_v3_predictions": v3_rec,
        "checked_pending_pairs": len(pending),
        "complete_ground_days_available": len(actual_map),
        "min_hours_required": int(min_hours),
    }


def _score_model_slice(df: pd.DataFrame, prefix: str) -> Dict[str, Any]:
    if df.empty:
        return {"samples": 0}
    y = df["actual_aqi"].to_numpy(float)
    p = np.clip(df[f"{prefix}_pred_aqi"].to_numpy(float), 0.0, 500.0)
    y_c = np.array([map_risk_tier(v) for v in y], dtype=int)
    p_c = np.array([map_risk_tier(v) for v in p], dtype=int)
    y_h = (y_c == 2).astype(int)
    pg = df[f"{prefix}_p_gen"].to_numpy(float)
    bg = df[f"{prefix}_pred_hr_gen"].to_numpy(int)
    bs = df[f"{prefix}_pred_hr_sen"].to_numpy(int)

    cov80 = cov90 = None
    m80 = df[f"{prefix}_lo80"].notna() & df[f"{prefix}_hi80"].notna()
    if m80.any():
        cov80 = round(float(np.mean((df.loc[m80, "actual_aqi"] >= df.loc[m80, f"{prefix}_lo80"]) & (df.loc[m80, "actual_aqi"] <= df.loc[m80, f"{prefix}_hi80"])) * 100.0), 2)
    m90 = df[f"{prefix}_lo90"].notna() & df[f"{prefix}_hi90"].notna()
    if m90.any():
        cov90 = round(float(np.mean((df.loc[m90, "actual_aqi"] >= df.loc[m90, f"{prefix}_lo90"]) & (df.loc[m90, "actual_aqi"] <= df.loc[m90, f"{prefix}_hi90"])) * 100.0), 2)

    t0_ok = df["ground_aqi_t0"].notna()
    delta_r = None
    pers_rmse = None
    if t0_ok.sum() >= 3:
        dt_t = df.loc[t0_ok, "actual_aqi"].to_numpy(float) - df.loc[t0_ok, "ground_aqi_t0"].to_numpy(float)
        dt_p = p[t0_ok.to_numpy()] - df.loc[t0_ok, "ground_aqi_t0"].to_numpy(float)
        if np.std(dt_t) > 1e-6 and np.std(dt_p) > 1e-6:
            delta_r = round(float(np.corrcoef(dt_t, dt_p)[0, 1]), 4)
        pers_rmse = round(float(np.sqrt(np.mean(dt_t ** 2))), 2)

    rmse_val = float(np.sqrt(mean_squared_error(y, p)))
    tn, fp, fn, tp = confusion_matrix(y_h, bg, labels=[0, 1]).ravel()
    tns, fps, _, _ = confusion_matrix(y_h, bs, labels=[0, 1]).ravel()
    return {
        "samples": int(len(df)),
        "hr_positives": int(y_h.sum()),
        "r2": round(float(r2_score(y, p)), 4) if len(df) >= 3 and np.std(y) > 1e-6 else None,
        "rmse": round(rmse_val, 2),
        "mae": round(float(mean_absolute_error(y, p)), 2),
        "skill_vs_persistence_pct": round((1.0 - rmse_val / pers_rmse) * 100.0, 2) if (pers_rmse and pers_rmse > 1e-6) else None,
        "delta_r": delta_r,
        "accuracy_pct": round(float(np.mean(p_c == y_c) * 100.0), 2),
        "balanced_acc_pct": round(float(balanced_accuracy_score(y_c, p_c) * 100.0), 2) if len(np.unique(y_c)) >= 2 else None,
        "macro_f1_pct": round(float(f1_score(y_c, p_c, average="macro", zero_division=0) * 100.0), 2),
        "hr_precision_pct": round(float(precision_score(y_h, bg, zero_division=0) * 100.0), 2) if (bg.sum() or y_h.sum()) else None,
        "hr_recall_pct": round(float(recall_score(y_h, bg, zero_division=0) * 100.0), 2) if y_h.sum() else None,
        "hr_f1_pct": round(float(f1_score(y_h, bg, zero_division=0) * 100.0), 2) if y_h.sum() else None,
        "pr_auc": round(float(average_precision_score(y_h, pg)), 4) if y_h.sum() else None,
        "sens_recall_pct": round(float(recall_score(y_h, bs, zero_division=0) * 100.0), 2) if y_h.sum() else None,
        "sens_far_pct": round(float(fps / max(1, tns + fps) * 100.0), 2),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "cov80_pct": cov80,
        "cov90_pct": cov90,
    }


def _paired_summary(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {"samples": 0, "status": "pending_complete_16h_ground_observations", "champion_v381": {"samples": 0}, "challenger_v312_residual": {"samples": 0}, "delta_challenger_minus_champion": {}}
    c = _score_model_slice(df, "v381")
    h = _score_model_slice(df, "v312")
    deltas: Dict[str, Optional[float]] = {}
    for k in ("rmse", "mae", "r2", "accuracy_pct", "hr_precision_pct", "hr_recall_pct", "sens_recall_pct"):
        if c.get(k) is not None and h.get(k) is not None:
            deltas[f"d_{k}"] = round(float(h[k]) - float(c[k]), 4 if k == "r2" else 2)
    return {
        "samples": int(len(df)),
        "status": "verified_live_complete_16h",
        "champion_v381": c,
        "challenger_v312_residual": h,
        "delta_challenger_minus_champion": deltas,
    }


def get_prospective_comparison_report(
    db_path: str | Path = DATABASE_PATH,
    export_json: bool = False,
    export_parquet: bool = False,
) -> Dict[str, Any]:
    """Return strictly separated live prospective Champion vs Challenger report alongside frozen dev reference."""
    init_v312_prospective_tables(db_path)
    with sqlite3.connect(str(db_path), timeout=15) as con:
        df = pd.read_sql_query(
            "SELECT * FROM v312_prospective_shadow_log ORDER BY issue_date_ist DESC, cutoff_tag, city ASC",
            con,
        )

    if export_parquet and not df.empty:
        PROSPECTIVE_SHADOW_PQ.parent.mkdir(parents=True, exist_ok=True)
        tmp = PROSPECTIVE_SHADOW_PQ.with_suffix(".tmp.parquet")
        df.to_parquet(tmp, index=False)
        tmp.replace(PROSPECTIVE_SHADOW_PQ)

    ver = df[df["actual_aqi"].notna()].copy() if not df.empty else pd.DataFrame()
    pend = df[df["actual_aqi"].isna()].copy() if not df.empty else pd.DataFrame()

    s23_full = ver[(ver["cutoff_tag"] == "2300_IST_strict") & (ver["parity_status"] == "full_2300_parity")] if not ver.empty else pd.DataFrame()
    s23_all = ver[ver["cutoff_tag"] == "2300_IST_strict"] if not ver.empty else pd.DataFrame()
    spre_all = ver[ver["cutoff_tag"] == "pre23_shadow_snapshot"] if not ver.empty else pd.DataFrame()

    # Frozen 2025-2026 development benchmark reference (NEVER mixed into live metrics!)
    dev_ref: Dict[str, Any] = {"available": False}
    if DEV_SUMMARY_PATH.exists():
        raw_d = json.loads(DEV_SUMMARY_PATH.read_text(encoding="utf-8"))
        dev_ref = {
            "available": True,
            "label": "FROZEN_DEVELOPMENT_BENCHMARK_NOT_LIVE",
            "tuning_frozen": True,
            "dev_bench_2025_2026": [
                r for r in raw_d.get("cls_metrics", [])
                if r.get("split") == "dev_bench_2025_2026" and r.get("model") in ("V3.8.1_2300_Clean", "Blend50_ResCAMS_Exc25")
            ],
            "unseen12b_2025_2026": [
                r for r in raw_d.get("cls_metrics", [])
                if r.get("split") == "dev_unseen12b_2025_2026" and r.get("model") in ("V3.8.1_2300_Clean", "Blend50_ResCAMS_Exc25")
            ],
        }

    manifest_path = PROJECT_ROOT / "reports" / "v312_cams_ads" / "residual_exp" / "v312_challenger_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "champion_model": CHAMP_MODEL_TAG,
        "challenger_model": CHAL_MODEL_TAG,
        "champion_replaced": False,
        "tuning_frozen_on_2025_2026": True,
        "registry_manifest": manifest,
        "shadow_counts": {
            "total_paired_rows": int(len(df)),
            "pending_pairs": int(len(pend)),
            "verified_live_pairs": int(len(ver)),
            "strict_2300_pending": int((pend["cutoff_tag"] == "2300_IST_strict").sum()) if not pend.empty else 0,
            "strict_2300_verified": int(len(s23_all)),
            "strict_2300_full_parity_verified": int(len(s23_full)),
            "pre23_snapshot_pending": int((pend["cutoff_tag"] == "pre23_shadow_snapshot").sum()) if not pend.empty else 0,
            "pre23_snapshot_verified": int(len(spre_all)),
        },
        "live_prospective_verified_only": {
            "note": "Strictly live post-cutoff observations with >=16 unique observed IST hours. NEVER mixed with 2025-2026 development benchmark.",
            "strict_2300_full_parity": _paired_summary(s23_full),
            "strict_2300_all_verified": _paired_summary(s23_all),
            "pre23_shadow_snapshot_verified": _paired_summary(spre_all),
            "all_verified_paired": _paired_summary(ver),
        },
        "recent_shadow_sample": (
            df[[
                "issue_date_ist", "target_date_ist", "cutoff_tag", "city", "parity_status",
                "ground_hours_obs_t0", "ground_aqi_t0", "cams_source",
                "champ_feats_present", "champ_feats_total", "chal_feats_present", "chal_feats_total",
                "v381_pred_aqi", "v381_p_gen", "v312_pred_aqi", "v312_delta_hat", "v312_p_gen",
                "actual_aqi", "actual_hours_obs",
            ]].head(15).to_dict(orient="records")
            if not df.empty else []
        ),
        "dev_benchmark_2025_2026_reference": dev_ref,
    }

    if export_json:
        PROSPECTIVE_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        PROSPECTIVE_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
