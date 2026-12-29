"""
AirSeva V3.4 — Chemical-Transport Forecast (FMI SILAM v6.1 + Open-Meteo CAMS Global) Fetcher.

Integrates two open key-free future atmospheric composition forecast sources cleanly:
1. FMI SILAM Global CTM (`silam_glob_v6_1_sfc` THREDDS NCSS):
   - Archived `00:00Z` forecast model runs (`2026-09-07` .. current) for exact zero-leakage
     prospective validation of future `t+1` pollutant forecasts (`cnc_PM2_5`, `cnc_PM10`,
     `vmr_NO2_gas`, `vmr_O3_gas`, `vmr_CO_gas`, `ocd_part_w550`, `BLH`).
   - Live rolling forecast runs (`silam_glob_v6_1_sfc_best.ncd` / latest RUN).
2. Open-Meteo CAMS Global Composition (`air-quality-api`, `forecast_days=4`):
   - Live hourly/daily future `t+1..t+3` CAMS forecasts (`fc_cams_t1_*`), cleanly separated
     from historical `<= cutoff_dt_ist` CAMS telemetry.
"""

from __future__ import annotations

import io
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config import CITY_COORDS
from src.preprocessing import compute_cpcb_indian_aqi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SILAM_CACHE_DIR = PROJECT_ROOT / "data" / "silam_cache"

SILAM_NCSS_RUN_BASE = "https://thredds.silam.fmi.fi/thredds/ncss/grid/silam_glob_v6_1_sfc/runs/silam_glob_v6_1_sfc_RUN_{run_date}T00:00:00Z"
SILAM_NCSS_BEST = "https://thredds.silam.fmi.fi/thredds/ncss/grid/silam_glob_v6_1_sfc/silam_glob_v6_1_sfc_best.ncd"
SILAM_VARS = "cnc_PM2_5,cnc_PM10,vmr_NO2_gas,vmr_O3_gas,vmr_CO_gas,ocd_part_w550,BLH"


def parse_silam_csv_to_daily(csv_text: str, target_date_ist: str, city: str) -> Optional[Dict[str, Any]]:
    """
    Parse FMI SILAM NCSS CSV output and convert SI chemical units into Indian CPCB units:
      - cnc_PM2_5, cnc_PM10: kg/m3 -> ug/m3 (* 1e9)
      - vmr_NO2_gas: mol/mol -> ~ug/m3 at STP (* 1e9 * 1.88)
      - vmr_O3_gas: mol/mol -> ~ug/m3 at STP (* 1e9 * 1.96)
      - vmr_CO_gas: mol/mol -> ~mg/m3 at STP (* 1e6 * 1.145)
      - ocd_part_w550: AOD (dimensionless)
      - BLH: meters
    """
    if not csv_text or "cnc_PM2_5" not in csv_text[:400]:
        return None
    df = pd.read_csv(io.StringIO(csv_text))
    if df.empty or "time" not in df.columns:
        return None

    col_map = {}
    for c in df.columns:
        base = c.split("[")[0].strip()
        col_map[c] = base
    df = df.rename(columns=col_map)

    ts_utc = pd.to_datetime(df["time"], utc=True, errors="coerce")
    ts_ist = ts_utc + pd.Timedelta(hours=5, minutes=30)
    df["Date_IST"] = ts_ist.dt.strftime("%Y-%m-%d")
    sub = df[df["Date_IST"] == target_date_ist].copy()
    if sub.empty:
        sub = df.copy()

    pm25 = pd.to_numeric(sub.get("cnc_PM2_5"), errors="coerce") * 1e9
    pm10 = pd.to_numeric(sub.get("cnc_PM10"), errors="coerce") * 1e9
    no2 = pd.to_numeric(sub.get("vmr_NO2_gas"), errors="coerce") * 1e9 * 1.88
    o3 = pd.to_numeric(sub.get("vmr_O3_gas"), errors="coerce") * 1e9 * 1.96
    co = pd.to_numeric(sub.get("vmr_CO_gas"), errors="coerce") * 1e6 * 1.145
    aod = pd.to_numeric(sub.get("ocd_part_w550"), errors="coerce")
    blh = pd.to_numeric(sub.get("BLH"), errors="coerce")

    conc = {
        "PM2.5": float(pm25.mean()) if pm25.notna().any() else None,
        "PM10": float(pm10.mean()) if pm10.notna().any() else None,
        "NO2": float(no2.mean()) if no2.notna().any() else None,
        "O3": float(o3.max()) if o3.notna().any() else None,
        "CO": float(co.max()) if co.notna().any() else None,
    }
    clean_conc = {k: round(v, 3) for k, v in conc.items() if v is not None and np.isfinite(v)}
    naqi = compute_cpcb_indian_aqi(clean_conc, enforce_minimum_rule=False)

    return {
        "City": city,
        "Date": target_date_ist,
        "silam_PM2.5": round(float(pm25.mean()), 2) if pm25.notna().any() else np.nan,
        "silam_PM2.5_max": round(float(pm25.max()), 2) if pm25.notna().any() else np.nan,
        "silam_PM10": round(float(pm10.mean()), 2) if pm10.notna().any() else np.nan,
        "silam_NO2": round(float(no2.mean()), 2) if no2.notna().any() else np.nan,
        "silam_O3": round(float(o3.max()), 2) if o3.notna().any() else np.nan,
        "silam_CO": round(float(co.max()), 3) if co.notna().any() else np.nan,
        "silam_AOD": round(float(aod.mean()), 4) if aod.notna().any() else np.nan,
        "silam_BLH": round(float(blh.mean()), 1) if blh.notna().any() else np.nan,
        "silam_AQI": float(naqi["aqi"]) if naqi["aqi"] is not None else np.nan,
        "silam_dominant": naqi.get("dominant_pollutant"),
    }


def fetch_silam_point_forecast(
    city: str,
    run_date: Optional[str],
    target_date_ist: str,
    timeout: int = 18,
) -> Optional[Dict[str, Any]]:
    """
    Fetch FMI SILAM point forecast strictly for `target_date_ist`.
    If `run_date` is specified (`YYYY-MM-DD`), queries historical `RUN_{run_date}T00:00:00Z`
    predicting `target_date_ist` (= run_date + 1 day) for zero-leakage retrospective validation.
    """
    if city not in CITY_COORDS:
        return None
    lat = CITY_COORDS[city]["lat"]
    lon = CITY_COORDS[city]["lon"]
    t_dt = pd.Timestamp(target_date_ist)
    t_start_utc = (t_dt - pd.Timedelta(days=1)).strftime("%Y-%m-%dT18:00:00Z")
    t_end_utc = t_dt.strftime("%Y-%m-%dT18:00:00Z")

    base = SILAM_NCSS_RUN_BASE.format(run_date=run_date) if run_date else SILAM_NCSS_BEST
    var_q = "&".join(f"var={v}" for v in SILAM_VARS.split(","))
    url = (
        f"{base}?{var_q}&latitude={lat}&longitude={lon}"
        f"&time_start={t_start_utc}&time_end={t_end_utc}&timeStride=3&accept=csv"
    )
    r = subprocess.run(["curl", "-sS", "-L", "-m", str(timeout), url], text=True, capture_output=True)
    if r.returncode != 0:
        return None
    return parse_silam_csv_to_daily(r.stdout, target_date_ist=target_date_ist, city=city)


def download_silam_archived_runs(
    start_target_date: str = "2026-09-08",
    end_target_date: str = "2026-11-08",
    max_workers: int = 12,
) -> pd.DataFrame:
    """
    Download and cache archived zero-leakage FMI SILAM `00Z` issued `t+1` CTM forecasts
    (`Target_Date_h1` from `start_target_date` to `end_target_date`) across all 27 Indian cities.
    Note: for `Target_Date = d`, strictly queries `RUN_{d-1}T00:00:00Z`!
    """
    SILAM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_pq = PROJECT_ROOT / "data" / "processed" / "v34_silam_ctm_sep_nov_2026.parquet"
    cities = sorted(CITY_COORDS.keys())
    dates = pd.date_range(start_target_date, end_target_date, freq="D")

    rows: List[Dict[str, Any]] = []
    # Cache per target date Parquet to stay fully resumable
    for td in dates:
        td_str = td.strftime("%Y-%m-%d")
        day_pq = SILAM_CACHE_DIR / f"silam_t1_{td_str}.parquet"
        if day_pq.exists() and day_pq.stat().st_size > 0:
            rows.append(pd.read_parquet(day_pq))
            continue
        run_str = (td - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        day_recs: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(fetch_silam_point_forecast, c, run_str, td_str, 18) for c in cities]
            for f in as_completed(futs):
                rec = f.result()
                if rec:
                    day_recs.append(rec)
        if day_recs:
            df_d = pd.DataFrame(day_recs)
            tmp = day_pq.with_suffix(".tmp.parquet")
            df_d.to_parquet(tmp, index=False)
            tmp.replace(day_pq)
            rows.append(df_d)
            print(f"SILAM cached {td_str} (from 00Z run {run_str}): {len(df_d)}/27 cities", flush=True)

    if not rows:
        return pd.DataFrame()
    df_all = pd.concat(rows, ignore_index=True).drop_duplicates(["City", "Date"]).sort_values(["Date", "City"]).reset_index(drop=True)
    tmp_out = out_pq.with_suffix(".tmp.parquet")
    df_all.to_parquet(tmp_out, index=False)
    tmp_out.replace(out_pq)
    print(f"Saved {out_pq}: {len(df_all):,} rows", flush=True)
    return df_all


def extract_live_cams_future_forecasts(
    aq_json: Dict[str, Any],
    cutoff_dt_ist: datetime,
) -> Dict[str, Dict[str, Any]]:
    """
    Extract future `t+1..t+3` daily CAMS composition forecasts strictly > `cutoff_dt_ist`
    from Open-Meteo `air-quality-api?forecast_days=4` JSON.
    """
    cutoff_naive = cutoff_dt_ist.replace(tzinfo=None)
    today_str = cutoff_naive.strftime("%Y-%m-%d")
    aq_h = aq_json.get("hourly", {}) or {}
    times = aq_h.get("time", []) or []
    buckets: Dict[str, Dict[str, List[float]]] = {}

    fields = ["pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide", "sulphur_dioxide", "ozone", "dust", "aerosol_optical_depth"]
    arrays = {k: aq_h.get(k, []) or [] for k in fields}

    for i, ts_str in enumerate(times):
        try:
            dt_naive = datetime.fromisoformat(str(ts_str)[:16])
        except Exception:
            continue
        d_str = str(ts_str)[:10]
        if dt_naive <= cutoff_naive or d_str <= today_str:
            continue
        b = buckets.setdefault(d_str, {k: [] for k in fields})
        for k in fields:
            arr = arrays[k]
            if i < len(arr) and arr[i] is not None:
                try:
                    fv = float(arr[i])
                    if np.isfinite(fv):
                        b[k].append(fv)
                except Exception:
                    pass

    out: Dict[str, Dict[str, Any]] = {}
    for d_str in sorted(buckets.keys()):
        b = buckets[d_str]
        co_mg = float(np.mean(b["carbon_monoxide"]) / 1000.0) if b["carbon_monoxide"] else None
        conc = {
            "PM2.5": float(np.mean(b["pm2_5"])) if b["pm2_5"] else None,
            "PM10": float(np.mean(b["pm10"])) if b["pm10"] else None,
            "NO2": float(np.mean(b["nitrogen_dioxide"])) if b["nitrogen_dioxide"] else None,
            "SO2": float(np.mean(b["sulphur_dioxide"])) if b["sulphur_dioxide"] else None,
            "CO": co_mg,
            "O3": float(np.max(b["ozone"])) if b["ozone"] else None,
        }
        clean_conc = {k: round(v, 3) for k, v in conc.items() if v is not None and np.isfinite(v)}
        naqi = compute_cpcb_indian_aqi(clean_conc, enforce_minimum_rule=False)
        out[d_str] = {
            "fc_cams_AQI": float(naqi["aqi"]) if naqi["aqi"] is not None else None,
            "fc_cams_dominant": naqi.get("dominant_pollutant"),
            "fc_cams_PM2.5": round(clean_conc["PM2.5"], 2) if "PM2.5" in clean_conc else None,
            "fc_cams_PM10": round(clean_conc["PM10"], 2) if "PM10" in clean_conc else None,
            "fc_cams_NO2": round(clean_conc["NO2"], 2) if "NO2" in clean_conc else None,
            "fc_cams_SO2": round(clean_conc["SO2"], 2) if "SO2" in clean_conc else None,
            "fc_cams_CO": round(clean_conc["CO"], 3) if "CO" in clean_conc else None,
            "fc_cams_O3": round(clean_conc["O3"], 2) if "O3" in clean_conc else None,
            "fc_cams_dust": round(float(np.mean(b["dust"])), 2) if b["dust"] else None,
            "fc_cams_aod": round(float(np.mean(b["aerosol_optical_depth"])), 4) if b["aerosol_optical_depth"] else None,
        }
    return out
