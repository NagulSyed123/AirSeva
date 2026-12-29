"""
AirSeva V3.8 — Strictly Causal `23:00 IST` (`00:00–22:59 IST`, hour <= 22) Pipeline.

Fixes ALL Task-2 temporal leakage identified in the V3.0–V3.7 audit:
  1. Excludes `hour == 23` (`23:00:00..23:59:59 IST`) across EVERY Day-t CPCB pollutant,
     NAQI, sub-index, evening kinetic (`18..20h`, `20..22h`, `21..22h`, `22h`), station quantile,
     ground-station meteorology (`v38_gmet_*_00_22`), and cross-city spatial neighbor aggregate.
  2. Keeps `Tomorrow_AQI` (`Target_Date_h1` full `00..23h` official CPCB NAQI) AND completed
     prior days (`t-1 .. t-30`) uncorrupted, computing strictly lagged `t-1` EMAs/rolls separately
     from Day-t `00..22h` observations.
  3. Provides causal `t-1` ERA5/BLH/CAMS lags alongside Day-t `00..22h` local meteorology +
     pre-issued `Target_Date_h1` NWP dispersion forecasts + deterministic Diwali calendar +
     `ist_hour <= 22` NASA FIRMS upwind smoke.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CITY_COORDS  # noqa: E402
from src.preprocessing import calc_cpcb_sub_index, compute_cpcb_indian_aqi  # noqa: E402
from src.v32_spatial_station_pipeline import AIR_BASIN_MAP, _haversine_and_bearing_matrix  # noqa: E402
from src.v36_intraday_features import NWP_EVE_CACHE  # noqa: E402
from src.v37_nextday_features import CAMS_DAY_T_CACHE, add_v37_festival_features  # noqa: E402
from src.xkdr_ingestion import (  # noqa: E402
    DATA_PROCESSED_DIR,
    HARD_SENSOR_BOUNDS,
    MEAS_CACHE_DIR,
    TARGET_CITIES,
)

V38_HOURLY_22_CACHE = DATA_PROCESSED_DIR / "v38_cpcb_00_22_kinetics.parquet"
V38_SUPERVISED_PQ = DATA_PROCESSED_DIR / "airseva_v38_nextday22_supervised.parquet"

_POLLUTANT_SQL_STD = {
    "PM2.5": "PM2.5",
    "PM10": "PM10",
    "NO2": "NO2",
    "SO2": "SO2",
    "CO": "CO",
    "Ozone": "O3",
    "NH3": "NH3",
}


def extract_v38_00_22_from_glob(
    parquet_glob: str,
    cities: Sequence[str],
    con: Optional[duckdb.DuckDBPyConnection] = None,
) -> pd.DataFrame:
    """
    Scan XKDR CPCB CAAQM hourly records strictly with `EXTRACT(HOUR FROM collected_at_ist) BETWEEN 0 AND 22`
    (`00:00..22:59 IST`), strictly excluding post-cutoff `hour == 23` (`23:00..23:59 IST`).
    """
    own_con = con is None
    if own_con:
        con = duckdb.connect(":memory:")
        con.execute("PRAGMA threads=4;")

    city_sql = ", ".join(f"'{c.replace(chr(39), chr(39) * 2)}'" for c in cities)
    pm25_lo, pm25_hi = HARD_SENSOR_BOUNDS["PM2.5"]
    pm10_lo, pm10_hi = HARD_SENSOR_BOUNDS["PM10"]
    no2_lo, no2_hi = HARD_SENSOR_BOUNDS["NO2"]
    co_lo, co_hi = HARD_SENSOR_BOUNDS["CO"]
    o3_lo, o3_hi = HARD_SENSOR_BOUNDS["Ozone"]
    so2_lo, so2_hi = HARD_SENSOR_BOUNDS["SO2"]
    nh3_lo, nh3_hi = HARD_SENSOR_BOUNDS["NH3"]

    # Step 1: Hourly city median matrix strictly for hours 0..22 IST (for 23h NAQI & max-8h CO/O3)
    hr_tbl = con.execute(
        f"""
        SELECT
            city_name AS City,
            CAST(collected_at_ist AS DATE)::VARCHAR AS Date,
            EXTRACT(HOUR FROM collected_at_ist)::INT AS hour,
            parameter_name AS param,
            MEDIAN(value) AS val_med
        FROM read_parquet('{parquet_glob}')
        WHERE source = 'cpcb_caaqm'
          AND city_name IN ({city_sql})
          AND EXTRACT(HOUR FROM collected_at_ist)::INT BETWEEN 0 AND 22
          AND parameter_name IN ('PM2.5', 'PM10', 'NO2', 'CO', 'Ozone', 'SO2', 'NH3')
          AND (
            (parameter_name = 'PM2.5' AND value BETWEEN {pm25_lo} AND {pm25_hi})
            OR (parameter_name = 'PM10' AND value BETWEEN {pm10_lo} AND {pm10_hi})
            OR (parameter_name = 'NO2' AND value BETWEEN {no2_lo} AND {no2_hi})
            OR (parameter_name = 'CO' AND value BETWEEN {co_lo} AND {co_hi})
            OR (parameter_name = 'Ozone' AND value BETWEEN {o3_lo} AND {o3_hi})
            OR (parameter_name = 'SO2' AND value BETWEEN {so2_lo} AND {so2_hi})
            OR (parameter_name = 'NH3' AND value BETWEEN {nh3_lo} AND {nh3_hi})
          )
        GROUP BY 1, 2, 3, 4
        ORDER BY 1, 2, 3, 4
        """
    ).fetchdf()

    # Step 2: Rich sub-daily pollutant & meteorology aggregates strictly 0..22 IST
    k_df = con.execute(
        f"""
        WITH hr_all AS (
            SELECT
                city_name AS City,
                CAST(collected_at_ist AS DATE)::VARCHAR AS Date,
                EXTRACT(HOUR FROM collected_at_ist)::INT AS hour,
                parameter_name,
                MEDIAN(value) AS val_med
            FROM read_parquet('{parquet_glob}')
            WHERE source = 'cpcb_caaqm'
              AND city_name IN ({city_sql})
              AND EXTRACT(HOUR FROM collected_at_ist)::INT BETWEEN 0 AND 22
              AND parameter_name IN ('PM2.5', 'PM10', 'NO2', 'CO', 'Ozone', 'SO2', 'NH3', 'WS', 'RH', 'AT', 'SR', 'BP', 'WD', 'RF', 'TOT-RF')
              AND (
                (parameter_name = 'PM2.5' AND value BETWEEN {pm25_lo} AND {pm25_hi})
                OR (parameter_name = 'PM10' AND value BETWEEN {pm10_lo} AND {pm10_hi})
                OR (parameter_name = 'NO2' AND value BETWEEN {no2_lo} AND {no2_hi})
                OR (parameter_name = 'CO' AND value BETWEEN {co_lo} AND {co_hi})
                OR (parameter_name = 'Ozone' AND value BETWEEN {o3_lo} AND {o3_hi})
                OR (parameter_name = 'SO2' AND value BETWEEN {so2_lo} AND {so2_hi})
                OR (parameter_name = 'NH3' AND value BETWEEN {nh3_lo} AND {nh3_hi})
                OR (parameter_name = 'WS' AND value BETWEEN 0 AND 60)
                OR (parameter_name = 'RH' AND value BETWEEN 0 AND 100)
                OR (parameter_name = 'AT' AND value BETWEEN -25 AND 55)
                OR (parameter_name = 'SR' AND value BETWEEN 0 AND 1600)
                OR (parameter_name = 'BP' AND value BETWEEN 500 AND 1100)
                OR (parameter_name = 'WD' AND value BETWEEN 0 AND 360)
                OR (parameter_name IN ('RF', 'TOT-RF') AND value BETWEEN 0 AND 500)
              )
            GROUP BY 1, 2, 3, 4
        )
        SELECT
            City,
            Date,
            -- PM2.5 strictly <= 22h
            AVG(CASE WHEN parameter_name='PM2.5' THEN val_med END) AS v38_pm25_00_22,
            QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN val_med END, 0.90) AS v38_pm25_p90_00_22,
            MAX(CASE WHEN parameter_name='PM2.5' THEN val_med END) AS v38_pm25_max_00_22,
            STDDEV_SAMP(CASE WHEN parameter_name='PM2.5' THEN val_med END) AS v38_pm25_std_00_22,
            (QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN val_med END, 0.90) - QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN val_med END, 0.10)) AS v38_pm25_amp_00_22,
            AVG(CASE WHEN parameter_name='PM2.5' THEN CASE WHEN val_med > 120.0 THEN 1.0 ELSE 0.0 END END) AS v38_pm25_frac_gt120_00_22,
            AVG(CASE WHEN parameter_name='PM2.5' THEN CASE WHEN val_med > 250.0 THEN 1.0 ELSE 0.0 END END) AS v38_pm25_frac_gt250_00_22,
            AVG(CASE WHEN parameter_name='PM2.5' AND hour BETWEEN 6 AND 10 THEN val_med END) AS v38_pm25_06_10,
            AVG(CASE WHEN parameter_name='PM2.5' AND hour BETWEEN 12 AND 16 THEN val_med END) AS v38_pm25_12_16,
            AVG(CASE WHEN parameter_name='PM2.5' AND hour BETWEEN 18 AND 20 THEN val_med END) AS v38_pm25_18_20,
            AVG(CASE WHEN parameter_name='PM2.5' AND hour BETWEEN 20 AND 22 THEN val_med END) AS v38_pm25_20_22,
            AVG(CASE WHEN parameter_name='PM2.5' AND hour BETWEEN 21 AND 22 THEN val_med END) AS v38_pm25_21_22,
            MAX(CASE WHEN parameter_name='PM2.5' AND hour = 22 THEN val_med END) AS v38_pm25_22h,
            AVG(CASE WHEN parameter_name='PM2.5' AND hour BETWEEN 18 AND 22 THEN CASE WHEN val_med > 120.0 THEN 1.0 ELSE 0.0 END END) AS v38_pm25_frac_gt120_18_22,

            -- PM10 strictly <= 22h
            AVG(CASE WHEN parameter_name='PM10' THEN val_med END) AS v38_pm10_00_22,
            QUANTILE_CONT(CASE WHEN parameter_name='PM10' THEN val_med END, 0.90) AS v38_pm10_p90_00_22,
            AVG(CASE WHEN parameter_name='PM10' THEN CASE WHEN val_med > 250.0 THEN 1.0 ELSE 0.0 END END) AS v38_pm10_frac_gt250_00_22,
            AVG(CASE WHEN parameter_name='PM10' THEN CASE WHEN val_med > 350.0 THEN 1.0 ELSE 0.0 END END) AS v38_pm10_frac_gt350_00_22,
            AVG(CASE WHEN parameter_name='PM10' AND hour BETWEEN 12 AND 16 THEN val_med END) AS v38_pm10_12_16,
            AVG(CASE WHEN parameter_name='PM10' AND hour BETWEEN 18 AND 20 THEN val_med END) AS v38_pm10_18_20,
            AVG(CASE WHEN parameter_name='PM10' AND hour BETWEEN 20 AND 22 THEN val_med END) AS v38_pm10_20_22,
            AVG(CASE WHEN parameter_name='PM10' AND hour BETWEEN 21 AND 22 THEN val_med END) AS v38_pm10_21_22,
            MAX(CASE WHEN parameter_name='PM10' AND hour = 22 THEN val_med END) AS v38_pm10_22h,

            -- Trace gases strictly <= 22h
            AVG(CASE WHEN parameter_name='NO2' THEN val_med END) AS v38_no2_00_22,
            AVG(CASE WHEN parameter_name='NO2' AND hour BETWEEN 12 AND 16 THEN val_med END) AS v38_no2_12_16,
            AVG(CASE WHEN parameter_name='NO2' AND hour BETWEEN 20 AND 22 THEN val_med END) AS v38_no2_20_22,
            AVG(CASE WHEN parameter_name='NO2' AND hour BETWEEN 21 AND 22 THEN val_med END) AS v38_no2_21_22,
            AVG(CASE WHEN parameter_name='CO' AND hour BETWEEN 12 AND 16 THEN val_med END) AS v38_co_12_16,
            AVG(CASE WHEN parameter_name='CO' AND hour BETWEEN 20 AND 22 THEN val_med END) AS v38_co_20_22,
            AVG(CASE WHEN parameter_name='CO' AND hour BETWEEN 21 AND 22 THEN val_med END) AS v38_co_21_22,
            AVG(CASE WHEN parameter_name='Ozone' AND hour BETWEEN 12 AND 17 THEN val_med END) AS v38_o3_12_17,
            AVG(CASE WHEN parameter_name='Ozone' AND hour BETWEEN 20 AND 22 THEN val_med END) AS v38_o3_20_22,
            AVG(CASE WHEN parameter_name='SO2' THEN val_med END) AS v38_so2_00_22,
            AVG(CASE WHEN parameter_name='SO2' AND hour BETWEEN 18 AND 22 THEN val_med END) AS v38_so2_18_22,
            AVG(CASE WHEN parameter_name='NH3' THEN val_med END) AS v38_nh3_00_22,

            -- Ground station meteorology strictly 0..22h (WS stored in m/s -> *3.6 km/h)
            AVG(CASE WHEN parameter_name='WS' THEN val_med * 3.6 END) AS v38_gmet_ws_00_22,
            AVG(CASE WHEN parameter_name='WS' AND hour BETWEEN 12 AND 16 THEN val_med * 3.6 END) AS v38_gmet_ws_12_16,
            AVG(CASE WHEN parameter_name='WS' AND hour BETWEEN 20 AND 22 THEN val_med * 3.6 END) AS v38_gmet_ws_20_22,
            MAX(CASE WHEN parameter_name='WS' AND hour = 22 THEN val_med * 3.6 END) AS v38_gmet_ws_22h,
            AVG(CASE WHEN parameter_name='RH' THEN val_med END) AS v38_gmet_rh_00_22,
            AVG(CASE WHEN parameter_name='RH' AND hour BETWEEN 20 AND 22 THEN val_med END) AS v38_gmet_rh_20_22,
            AVG(CASE WHEN parameter_name='AT' THEN val_med END) AS v38_gmet_temp_00_22,
            AVG(CASE WHEN parameter_name='AT' AND hour BETWEEN 12 AND 16 THEN val_med END) AS v38_gmet_temp_12_16,
            AVG(CASE WHEN parameter_name='AT' AND hour BETWEEN 20 AND 22 THEN val_med END) AS v38_gmet_temp_20_22,
            AVG(CASE WHEN parameter_name='SR' THEN val_med END) AS v38_gmet_sr_00_22,
            AVG(CASE WHEN parameter_name='BP' THEN val_med END) AS v38_gmet_bp_00_22,
            SUM(CASE WHEN parameter_name IN ('RF', 'TOT-RF') THEN val_med ELSE 0.0 END) AS v38_gmet_rf_00_22,
            MEDIAN(CASE WHEN parameter_name='WD' THEN COS(RADIANS(val_med)) END) AS v38_gmet_wd_cos,
            MEDIAN(CASE WHEN parameter_name='WD' THEN SIN(RADIANS(val_med)) END) AS v38_gmet_wd_sin
        FROM hr_all
        GROUP BY 1, 2
        ORDER BY 1, 2
        """
    ).fetchdf()

    # Step 3: Station quantiles strictly 0..22h & 20..22h
    stn_df = con.execute(
        f"""
        WITH stn_hr AS (
            SELECT
                city_name AS City,
                station_id,
                CAST(collected_at_ist AS DATE)::VARCHAR AS Date,
                parameter_name,
                AVG(CASE WHEN EXTRACT(HOUR FROM collected_at_ist)::INT BETWEEN 0 AND 22 THEN value END) AS s_day,
                AVG(CASE WHEN EXTRACT(HOUR FROM collected_at_ist)::INT BETWEEN 20 AND 22 THEN value END) AS s_eve,
                COUNT(CASE WHEN EXTRACT(HOUR FROM collected_at_ist)::INT BETWEEN 0 AND 22 THEN 1 END) AS n_hrs
            FROM read_parquet('{parquet_glob}')
            WHERE source = 'cpcb_caaqm'
              AND city_name IN ({city_sql})
              AND EXTRACT(HOUR FROM collected_at_ist)::INT BETWEEN 0 AND 22
              AND parameter_name IN ('PM2.5', 'PM10')
              AND (
                (parameter_name = 'PM2.5' AND value BETWEEN {pm25_lo} AND {pm25_hi})
                OR (parameter_name = 'PM10' AND value BETWEEN {pm10_lo} AND {pm10_hi})
              )
            GROUP BY 1, 2, 3, 4
            HAVING COUNT(CASE WHEN EXTRACT(HOUR FROM collected_at_ist)::INT BETWEEN 0 AND 22 THEN 1 END) >= 11
        )
        SELECT
            City,
            Date,
            QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN s_day END, 0.10) AS v38_pm25_stn_p10_00_22,
            QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN s_day END, 0.90) AS v38_pm25_stn_p90_00_22,
            (QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN s_day END, 0.75) - QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN s_day END, 0.25)) AS v38_pm25_stn_iqr_00_22,
            AVG(CASE WHEN parameter_name='PM2.5' THEN CASE WHEN s_day > 120.0 THEN 1.0 ELSE 0.0 END END) AS v38_pm25_stn_frac_gt120_00_22,
            QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN s_eve END, 0.90) AS v38_pm25_eve_stn_p90_20_22,
            QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN s_eve END, 0.10) AS v38_pm25_eve_stn_p10_20_22,
            AVG(CASE WHEN parameter_name='PM2.5' AND s_eve IS NOT NULL THEN CASE WHEN s_eve > 120.0 THEN 1.0 ELSE 0.0 END END) AS v38_pm25_eve_stn_frac_gt120_20_22,
            QUANTILE_CONT(CASE WHEN parameter_name='PM10' THEN s_day END, 0.90) AS v38_pm10_stn_p90_00_22,
            QUANTILE_CONT(CASE WHEN parameter_name='PM10' THEN s_eve END, 0.90) AS v38_pm10_eve_stn_p90_20_22,
            AVG(CASE WHEN parameter_name='PM10' THEN CASE WHEN s_day > 250.0 THEN 1.0 ELSE 0.0 END END) AS v38_pm10_stn_frac_gt250_00_22
        FROM stn_hr
        GROUP BY 1, 2
        """
    ).fetchdf()

    if own_con:
        con.close()

    if k_df.empty:
        return k_df

    # Compute exact 00..22h CPCB NAQI (min 15/23h; CO/O3 max 8h rolling ending 7..22) per (City, Date)
    naqi_frames: List[pd.DataFrame] = []
    for city, c_grp in hr_tbl.groupby("City", sort=True):
        c_dates = sorted(c_grp["Date"].unique())
        idx = pd.MultiIndex.from_product([c_dates, range(23)], names=["Date", "hour"])
        piv = c_grp.pivot(index=["Date", "hour"], columns="param", values="val_med").reindex(idx)
        nd = len(c_dates)
        sub_c = pd.DataFrame({"City": city, "Date": c_dates})

        def _gmat(col: str) -> np.ndarray:
            if col not in piv.columns:
                return np.full((nd, 23), np.nan, dtype=np.float64)
            return piv[col].to_numpy(dtype=np.float64).reshape(nd, 23)

        mats: Dict[str, np.ndarray] = {}
        for rk, sk in _POLLUTANT_SQL_STD.items():
            m = _gmat(rk)
            vh = np.sum(~np.isnan(m), axis=1)
            with np.errstate(invalid="ignore"):
                m_avg = np.nanmean(m, axis=1)
            if sk in {"CO", "O3"}:
                rolls = []
                for end_h in range(7, 23):  # Strictly <= 22h!
                    w = m[:, end_h - 7 : end_h + 1]
                    vc = np.sum(~np.isnan(w), axis=1)
                    with np.errstate(invalid="ignore"):
                        wm = np.nanmean(w, axis=1)
                    rolls.append(np.where(vc >= 6, wm, np.nan))
                stk = np.column_stack(rolls)
                has8 = np.sum(~np.isnan(stk), axis=1) >= 1
                with np.errstate(invalid="ignore"):
                    mx8 = np.nanmax(stk, axis=1)
                sub_c[f"__p_{sk}"] = np.where((vh >= 15) & has8, mx8, np.nan)
            else:
                sub_c[f"__p_{sk}"] = np.where(vh >= 15, m_avg, np.nan)
            mats[sk] = m

        naqi_22 = np.full(nd, np.nan, dtype=float)
        sub_pm25 = np.full(nd, np.nan, dtype=float)
        sub_pm10 = np.full(nd, np.nan, dtype=float)
        recs = sub_c.to_dict(orient="records")
        for i, row in enumerate(recs):
            pd_d = {sk: (None if pd.isna(row[f"__p_{sk}"]) else float(row[f"__p_{sk}"])) for sk in _POLLUTANT_SQL_STD.values()}
            res = compute_cpcb_indian_aqi(pd_d, enforce_minimum_rule=True)
            if res["aqi"] is not None:
                naqi_22[i] = float(res["aqi"])
            subs = res.get("sub_indices") or {}
            if "PM2.5" in subs:
                sub_pm25[i] = float(subs["PM2.5"])
            if "PM10" in subs:
                sub_pm10[i] = float(subs["PM10"])

        out_c = pd.DataFrame({
            "City": city,
            "Date": c_dates,
            "v38_aqi_00_22": np.round(naqi_22, 2),
            "v38_sub_idx_pm25_00_22": np.round(sub_pm25, 2),
            "v38_sub_idx_pm10_00_22": np.round(sub_pm10, 2),
            "v38_co_max8h_00_22": np.round(sub_c["__p_CO"].to_numpy(float), 4),
            "v38_o3_max8h_00_22": np.round(sub_c["__p_O3"].to_numpy(float), 4),
        })
        naqi_frames.append(out_c)

    naqi_df = pd.concat(naqi_frames, ignore_index=True)
    out = k_df.merge(stn_df, on=["City", "Date"], how="left").merge(naqi_df, on=["City", "Date"], how="left")
    out["v38_pm25_eve_stn_iqr_20_22"] = out["v38_pm25_eve_stn_p90_20_22"] - out["v38_pm25_eve_stn_p10_20_22"]

    # Instantaneous late-evening CPCB NAQI strictly <= 22h (`20-22h` and `21-22h`)
    for tag, suf in [("20_22", "20_22"), ("21_22", "21_22")]:
        p25 = pd.to_numeric(out[f"v38_pm25_{suf}"], errors="coerce").to_numpy()
        p10 = pd.to_numeric(out[f"v38_pm10_{suf}"], errors="coerce").to_numpy()
        no2 = pd.to_numeric(out[f"v38_no2_{suf}"], errors="coerce").to_numpy()
        co = pd.to_numeric(out[f"v38_co_{suf}"], errors="coerce").to_numpy()
        o3 = pd.to_numeric(out["v38_o3_12_17"], errors="coerce").to_numpy()
        arr_aqi = np.full(len(out), np.nan, dtype=float)
        for i in range(len(out)):
            conc = {}
            if np.isfinite(p25[i]):
                conc["PM2.5"] = float(p25[i])
            if np.isfinite(p10[i]):
                conc["PM10"] = float(p10[i])
            if np.isfinite(no2[i]):
                conc["NO2"] = float(no2[i])
            if np.isfinite(co[i]):
                conc["CO"] = float(co[i])
            if np.isfinite(o3[i]):
                conc["O3"] = float(o3[i])
            if conc:
                r = compute_cpcb_indian_aqi(conc, enforce_minimum_rule=False)
                if r["aqi"] is not None:
                    arr_aqi[i] = float(r["aqi"])
        out[f"v38_aqi_{tag}_exact"] = arr_aqi

    return out.sort_values(["City", "Date"]).reset_index(drop=True)


def compute_v38_spatial_20_22(
    df: pd.DataFrame,
    ref_df: Optional[pd.DataFrame] = None,
    ref_cities: Sequence[str] = TARGET_CITIES,
) -> pd.DataFrame:
    """Strictly Day-t <=22:59 IST spatial upwind/nearby carryover from `20..22h` PM2.5 and AQI."""
    out = df.copy()
    cities_ref = sorted(c for c in ref_cities if c in CITY_COORDS)
    dist_mat, bear_mat = _haversine_and_bearing_matrix(cities_ref)
    ref_idx = {c: i for i, c in enumerate(cities_ref)}
    delhi_i = ref_idx.get("Delhi")

    src = ref_df if ref_df is not None else out
    all_dates = sorted(set(out["Date"].unique()) | set(src["Date"].unique()))
    d_idx = {d: i for i, d in enumerate(all_dates)}
    nd, nr = len(all_dates), len(cities_ref)

    g_pm25 = np.full((nd, nr), np.nan, dtype=float)
    g_aqi = np.full((nd, nr), np.nan, dtype=float)
    sub_s = src[src["City"].isin(ref_idx)]
    di = sub_s["Date"].map(d_idx).to_numpy()
    ci = sub_s["City"].map(ref_idx).to_numpy()
    g_pm25[di, ci] = pd.to_numeric(sub_s["v38_pm25_20_22"], errors="coerce").to_numpy()
    g_aqi[di, ci] = pd.to_numeric(sub_s["v38_aqi_20_22_exact"], errors="coerce").to_numpy()

    own_coords = {str(r["City"]): (float(r["latitude"]), float(r["longitude"])) for _, r in out[["City", "latitude", "longitude"]].dropna().drop_duplicates("City").iterrows()}
    wd_col = "fc_t1_wind_dir" if "fc_t1_wind_dir" in out.columns else "wind_direction_10m_dominant"

    sp_up_pm = np.full(len(out), np.nan, dtype=float)
    sp_nr_pm = np.full(len(out), np.nan, dtype=float)
    sp_up_aq = np.full(len(out), np.nan, dtype=float)
    sp_nr_aq = np.full(len(out), np.nan, dtype=float)
    sp_dl_pm = np.full(len(out), np.nan, dtype=float)

    for city, idxs in out.groupby("City").groups.items():
        ix = np.asarray(list(idxs))
        dates_c = out.loc[ix, "Date"].to_numpy()
        d_rows = np.array([d_idx[str(d)] for d in dates_c])
        self_pm = pd.to_numeric(out.loc[ix, "v38_pm25_20_22"], errors="coerce").to_numpy()

        if city in ref_idx:
            si = ref_idx[city]
            dc = dist_mat[si]
            bc = bear_mat[si]
            is_self = np.arange(nr) == si
        else:
            lat, lon = own_coords.get(str(city), (float(CITY_COORDS.get(city, {}).get("lat", 28.6)), float(CITY_COORDS.get(city, {}).get("lon", 77.2))))
            dc = np.array([math.hypot((lat - CITY_COORDS[rc]["lat"]) * 111.0, (lon - CITY_COORDS[rc]["lon"]) * 111.0 * math.cos(math.radians(lat))) for rc in cities_ref])
            bc = np.array([(math.degrees(math.atan2(math.sin(math.radians(CITY_COORDS[rc]["lon"] - lon)) * math.cos(math.radians(CITY_COORDS[rc]["lat"])), math.cos(math.radians(lat)) * math.sin(math.radians(CITY_COORDS[rc]["lat"])) - math.sin(math.radians(lat)) * math.cos(math.radians(CITY_COORDS[rc]["lat"])) * math.cos(math.radians(CITY_COORDS[rc]["lon"] - lon)))) + 360.0) % 360.0 for rc in cities_ref])
            is_self = dc < 1.0

        valid_r = (~is_self) & (dc <= 600.0)
        if not valid_r.any():
            continue

        wd_c = pd.to_numeric(out.loc[ix, wd_col], errors="coerce").fillna(270.0).to_numpy()
        pm_mat = g_pm25[d_rows]
        aq_mat = g_aqi[d_rows]

        k_d = np.where(valid_r, np.exp(-dc / 220.0), 0.0)[None, :]
        k_n = np.where((~is_self) & (dc <= 350.0), np.exp(-dc / 150.0), 0.0)[None, :]
        ang = np.deg2rad(wd_c[:, None] - bc[None, :])
        k_u = k_d * (np.maximum(0.0, np.cos(ang)) ** 2)

        def _wavg(mat: np.ndarray, wts: np.ndarray) -> np.ndarray:
            ok = np.isfinite(mat) & (wts > 1e-6)
            ws = np.where(ok, wts, 0.0)
            den = ws.sum(axis=1)
            num = np.where(ok, mat * ws, 0.0).sum(axis=1)
            return np.where(den > 1e-6, num / np.maximum(den, 1e-8), np.nan)

        sp_up_pm[ix] = _wavg(pm_mat, k_u)
        sp_nr_pm[ix] = _wavg(pm_mat, k_n)
        sp_up_aq[ix] = _wavg(aq_mat, k_u)
        sp_nr_aq[ix] = _wavg(aq_mat, k_n)
        if delhi_i is not None:
            sp_dl_pm[ix] = pm_mat[:, delhi_i]

        _ = self_pm

    out["v38_sp_upwind_pm25_20_22"] = sp_up_pm
    out["v38_sp_near_pm25_20_22"] = sp_nr_pm
    out["v38_sp_upwind_aqi_20_22"] = sp_up_aq
    out["v38_sp_near_aqi_20_22"] = sp_nr_aq
    out["v38_sp_upwind_minus_self_aqi"] = sp_up_aq - pd.to_numeric(out["v38_aqi_20_22_exact"], errors="coerce")
    out["v38_sp_delhi_pm25_20_22"] = sp_dl_pm
    return out


def enrich_with_v38_strict22_features(
    df_base: pd.DataFrame,
    df_h22: pd.DataFrame,
    df_nwp_ae: Optional[pd.DataFrame],
    df_cams: Optional[pd.DataFrame],
    ref_h22: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Build clean `<= 22:59 IST` feature engineering strictly free of `hour == 23`.
    Computes strictly prior-day (`lag >= 1`) EMAs & rolls separately from Day-t `00..22h` kinetics.
    """
    df = df_base.copy()

    # Drop any old v37_* cols if present so zero hour-23 col accidentally carries forward
    drop_37 = [c for c in df.columns if c.startswith("v37_")]
    if drop_37:
        df = df.drop(columns=drop_37)

    df = df.merge(df_h22, on=["City", "Date"], how="left")

    # Local <=22h met collapse & thermal shifts
    ws_14 = pd.to_numeric(df["v38_gmet_ws_12_16"], errors="coerce")
    ws_22 = pd.to_numeric(df["v38_gmet_ws_22h"], errors="coerce")
    ws_2022 = pd.to_numeric(df["v38_gmet_ws_20_22"], errors="coerce")
    at_14 = pd.to_numeric(df["v38_gmet_temp_12_16"], errors="coerce")
    at_2022 = pd.to_numeric(df["v38_gmet_temp_20_22"], errors="coerce")
    df["v38_gmet_ws_collapse_22_vs_14"] = ws_22 - ws_14
    df["v38_gmet_ws_ratio_2022_aft"] = ws_2022 / np.clip(ws_14, 0.3, None)
    df["v38_gmet_temp_drop_14_to_2022"] = at_14 - at_2022

    # Clean Day-t <=22h intra-day ramps & spike precursors
    p25_d = pd.to_numeric(df["v38_pm25_00_22"], errors="coerce")
    p25_14 = pd.to_numeric(df["v38_pm25_12_16"], errors="coerce")
    p25_1820 = pd.to_numeric(df["v38_pm25_18_20"], errors="coerce")
    p25_2022 = pd.to_numeric(df["v38_pm25_20_22"], errors="coerce")
    p25_2122 = pd.to_numeric(df["v38_pm25_21_22"], errors="coerce")
    p25_22 = pd.to_numeric(df["v38_pm25_22h"], errors="coerce")
    aqi_22 = pd.to_numeric(df["v38_aqi_00_22"], errors="coerce")
    aqi_2022 = pd.to_numeric(df["v38_aqi_20_22_exact"], errors="coerce")
    aqi_2122 = pd.to_numeric(df["v38_aqi_21_22_exact"], errors="coerce")

    df["v38_pm25_eve_ramp_2022_vs_1820"] = p25_2022 - p25_1820
    df["v38_pm25_late_ramp_22_vs_1820"] = p25_22 - p25_1820
    df["v38_pm25_accel_2122_vs_1216"] = p25_2122 - p25_14
    df["v38_pm25_22h_ratio_day"] = p25_22 / np.clip(p25_d, 5.0, None)
    df["v38_pm25_eve_minus_day"] = p25_2022 - p25_d
    df["v38_pm10_eve_ramp_2022_vs_1820"] = pd.to_numeric(df["v38_pm10_20_22"], errors="coerce") - pd.to_numeric(df["v38_pm10_18_20"], errors="coerce")
    df["v38_aqi_2022_minus_0022"] = aqi_2022 - aqi_22
    df["v38_aqi_2122_minus_2022"] = aqi_2122 - aqi_2022
    df["v38_aqi_2022_ratio_day"] = aqi_2022 / np.clip(aqi_22, 15.0, None)
    df["v38_aqi_0022_minus_300"] = aqi_22 - 300.0
    df["v38_aqi_2022_minus_300"] = aqi_2022 - 300.0
    df["v38_pm25_22h_minus_120"] = p25_22 - 120.0
    df["v38_pm25_0022_minus_120"] = p25_d - 120.0
    df["v38_pm25_pm10_ratio_0022"] = p25_d / np.clip(pd.to_numeric(df["v38_pm10_00_22"], errors="coerce"), 5.0, None)
    df["v38_combust_proxy_2022"] = (
        pd.to_numeric(df["v38_no2_20_22"], errors="coerce").fillna(0.0)
        + pd.to_numeric(df["v38_so2_18_22"], errors="coerce").fillna(0.0)
        + pd.to_numeric(df["v38_co_20_22"], errors="coerce").fillna(0.0) * 10.0
    )

    # Strictly consecutive 24h calendar lags & completed <= t-1 history (ZERO Day-t hour-23 bleed!)
    df["_dt"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["City", "_dt"]).reset_index(drop=True)
    prev_dt = df.groupby("City")["_dt"].shift(1)
    is_consec = (df["_dt"] - prev_dt).dt.days == 1

    # Complete <= t-1 daily rolls/EMAs using strictly AQI_lag_1..AQI_lag_30 (yesterday ended at 23:59 yesterday!)
    aqi_l1 = pd.to_numeric(df["AQI_lag_1"], errors="coerce")
    aqi_l2 = pd.to_numeric(df["AQI_lag_2"], errors="coerce")
    aqi_l3 = pd.to_numeric(df["AQI_lag_3"], errors="coerce")
    aqi_l7 = pd.to_numeric(df["AQI_lag_7"], errors="coerce")
    g_l1 = df.groupby("City")["AQI_lag_1"]
    df["v38_aqi_lag1_roll3"] = g_l1.transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["v38_aqi_lag1_roll7"] = g_l1.transform(lambda s: s.rolling(7, min_periods=2).mean())
    df["v38_aqi_lag1_roll14"] = g_l1.transform(lambda s: s.rolling(14, min_periods=4).mean())
    df["v38_aqi_lag1_std7"] = g_l1.transform(lambda s: s.rolling(7, min_periods=2).std()).fillna(0.0)
    df["v38_aqi_lag1_ema3"] = g_l1.transform(lambda s: s.ewm(span=3, adjust=False, ignore_na=True).mean())
    df["v38_aqi_lag1_ema7"] = g_l1.transform(lambda s: s.ewm(span=7, adjust=False, ignore_na=True).mean())
    df["v38_aqi_lag1_ema14"] = g_l1.transform(lambda s: s.ewm(span=14, adjust=False, ignore_na=True).mean())

    # 100% hour-22-safe blended multi-day EMAs (`0.33 * v38_aqi_00_22 + 0.67 * v38_aqi_lag1_ema3` -> ~3d EMA free of hr 23!)
    df["v38_aqi_blend_ema3_22h"] = np.where(aqi_22.notna() & df["v38_aqi_lag1_ema3"].notna(), 0.50 * aqi_22 + 0.50 * df["v38_aqi_lag1_ema3"], aqi_22.combine_first(df["v38_aqi_lag1_ema3"]))
    df["v38_aqi_blend_ema7_22h"] = np.where(aqi_22.notna() & df["v38_aqi_lag1_ema7"].notna(), 0.25 * aqi_22 + 0.75 * df["v38_aqi_lag1_ema7"], aqi_22.combine_first(df["v38_aqi_lag1_ema7"]))
    df["v38_aqi_blend_ema14_22h"] = np.where(aqi_22.notna() & df["v38_aqi_lag1_ema14"].notna(), 0.13 * aqi_22 + 0.87 * df["v38_aqi_lag1_ema14"], aqi_22.combine_first(df["v38_aqi_lag1_ema14"]))
    df["v38_aqi_0022_diff_lag1"] = aqi_22 - aqi_l1
    df["v38_aqi_0022_diff_lag2"] = aqi_22 - aqi_l2
    df["v38_aqi_0022_diff_lag7"] = aqi_22 - aqi_l7
    df["v38_aqi_0022_zscore_14d"] = (aqi_22 - df["v38_aqi_lag1_roll14"]) / np.clip(df["v38_aqi_lag1_std7"], 10.0, None)
    df["v38_aqi_0022_accel"] = (aqi_22 - aqi_l1) - (aqi_l1 - aqi_l2)

    def _d24(col: str) -> np.ndarray:
        s = pd.to_numeric(df[col], errors="coerce")
        lag = df.groupby("City")[col].shift(1)
        return np.where(is_consec, (s - lag).to_numpy(float), np.nan)

    df["v38_pm25_0022_delta24"] = _d24("v38_pm25_00_22")
    df["v38_pm25_2022_delta24"] = _d24("v38_pm25_20_22")
    df["v38_pm25_2122_delta24"] = _d24("v38_pm25_21_22")
    df["v38_pm25_22h_delta24"] = _d24("v38_pm25_22h")
    df["v38_aqi_0022_delta24"] = _d24("v38_aqi_00_22")
    df["v38_aqi_2022_delta24"] = _d24("v38_aqi_20_22_exact")
    df["v38_aqi_2122_delta24"] = _d24("v38_aqi_21_22_exact")
    df["v38_pm10_2022_delta24"] = _d24("v38_pm10_20_22")

    # Diurnal-adjusted baseline projections free of hour 23
    df["v38_aqi_diurnal_proj_22"] = np.clip(aqi_l1 + df["v38_aqi_0022_delta24"], 0.0, 500.0)
    df["v38_aqi_eve22_proj"] = np.clip(aqi_l1 + df["v38_aqi_2022_delta24"], 0.0, 500.0)
    pm25_l1_col = "PM2.5_lag_1" if "PM2.5_lag_1" in df.columns else "PM25_lag_1"
    pm25_l1_s = pd.to_numeric(df.get(pm25_l1_col), errors="coerce") if pm25_l1_col in df.columns else pd.Series(np.nan, index=df.index)
    df["v38_pm25_diurnal_proj_22"] = np.clip(pm25_l1_s + df["v38_pm25_0022_delta24"], 0.0, 800.0)

    # Completed yesterday ERA5 / BLH shifts (100% <= t-1, ZERO hour-23 ERA5 leakage!)
    for ec, alias in [
        ("wind_speed_10m_mean", "v38_era5_ws_lag1"),
        ("surface_pressure_mean", "v38_era5_press_lag1"),
        ("relative_humidity_2m_mean", "v38_era5_rh_lag1"),
        ("precipitation_sum", "v38_era5_precip_lag1"),
        ("blh_mean", "v38_era5_blh_mean_lag1"),
        ("blh_eve_20_23", "v38_era5_blh_eve_lag1"),
        ("cams_aod_mean", "v38_cams_aod_lag1"),
    ]:
        if ec in df.columns:
            val_l1 = pd.to_numeric(df.groupby("City")[ec].shift(1), errors="coerce")
            df[alias] = np.where(is_consec, val_l1.to_numpy(float), np.nan)

    # Pre-issued Target_Date_h1 NWP dispersion forecasts
    if df_nwp_ae is not None and not df_nwp_ae.empty:
        nwp_cols = [c for c in ("fc_t1_ws_12_17", "fc_t1_ws_18_23", "fc_t1_temp_12_17", "fc_t1_temp_18_23", "fc_t1_rh_12_17", "fc_t1_rh_18_23") if c in df_nwp_ae.columns]
        drop_old = [c for c in nwp_cols if c in df.columns]
        if drop_old:
            df = df.drop(columns=drop_old)
        nwp_m = df_nwp_ae[["City", "Date"] + nwp_cols].drop_duplicates(["City", "Date"]).rename(columns={"Date": "Target_Date_h1"})
        df = df.merge(nwp_m, on=["City", "Target_Date_h1"], how="left")

    ws_12 = pd.to_numeric(df.get("fc_t1_ws_12_17"), errors="coerce")
    ws_18 = pd.to_numeric(df.get("fc_t1_ws_18_23"), errors="coerce")
    t_12 = pd.to_numeric(df.get("fc_t1_temp_12_17"), errors="coerce")
    t_18 = pd.to_numeric(df.get("fc_t1_temp_18_23"), errors="coerce")
    rh_12 = pd.to_numeric(df.get("fc_t1_rh_12_17"), errors="coerce")
    rh_18 = pd.to_numeric(df.get("fc_t1_rh_18_23"), errors="coerce")

    df["v38_fc_ws_eve_collapse"] = ws_18 - ws_12
    df["v38_fc_temp_eve_drop"] = t_12 - t_18
    df["v38_fc_rh_eve_rise"] = rh_18 - rh_12
    df["v38_fc_ws_t1_vs_gmet22"] = ws_18 - ws_2022
    df["v38_fc_stagnation_22"] = aqi_22 / np.maximum(pd.to_numeric(df.get("fc_t1_wind_mean"), errors="coerce"), 1.5)
    df["v38_fc_eve_trap_22"] = aqi_2022 * np.clip(-df["v38_fc_ws_eve_collapse"], 0.0, 12.0) / 10.0
    df["v38_fc_rain_washout_22"] = aqi_22 * np.minimum(pd.to_numeric(df.get("fc_t1_precip_sum"), errors="coerce"), 20.0) / 20.0
    df["v38_fc_vent_proxy_lagblh"] = pd.to_numeric(df.get("v38_era5_blh_eve_lag1"), errors="coerce") * pd.to_numeric(df.get("fc_t1_wind_mean"), errors="coerce")

    # Day-t CAMS divergence vs strictly <= 22h CPCB
    if df_cams is not None and not df_cams.empty:
        cams_sub = df_cams[["City", "Date", "cams_AQI", "cams_PM2.5", "cams_PM10", "PM2.5_eve_cams"]].drop_duplicates(["City", "Date"]).rename(
            columns={"cams_AQI": "v38_cams_aqi_t0", "cams_PM2.5": "v38_cams_pm25_t0", "cams_PM10": "v38_cams_pm10_t0", "PM2.5_eve_cams": "v38_cams_pm25_eve_t0"}
        )
        df = df.merge(cams_sub, on=["City", "Date"], how="left")
    else:
        for col_c, src_c in [("v38_cams_aqi_t0", "cams_AQI"), ("v38_cams_pm25_t0", "cams_PM2.5"), ("v38_cams_pm10_t0", "cams_PM10"), ("v38_cams_pm25_eve_t0", "PM2.5_eve_cams")]:
            if src_c in df.columns and col_c not in df.columns:
                df[col_c] = pd.to_numeric(df[src_c], errors="coerce")

    df["v38_cpcb22_minus_cams_aqi"] = aqi_22 - pd.to_numeric(df.get("v38_cams_aqi_t0"), errors="coerce")
    df["v38_cpcb22_minus_cams_pm25"] = p25_2022 - pd.to_numeric(df.get("v38_cams_pm25_eve_t0"), errors="coerce")

    # Deterministic Diwali & season features strictly from Target_Date_h1
    df = add_v37_festival_features(df)
    df["v38_is_diwali_day"] = df["v37_is_diwali_day"]
    df["v38_is_diwali_eve"] = df["v37_is_diwali_eve"]
    df["v38_is_diwali_post1"] = df["v37_is_diwali_post1"]
    df["v38_is_diwali_window"] = df["v37_is_diwali_window"]
    df["v38_basin_id"] = df["City"].map(lambda c: AIR_BASIN_MAP.get(str(c), 4)).astype(float)
    df.drop(columns=[c for c in df.columns if c.startswith("v37_")], inplace=True)

    # Spatial 20-22h neighbor carryover
    df = compute_v38_spatial_20_22(df, ref_df=ref_h22, ref_cities=TARGET_CITIES)
    is_c2 = (df["_dt"] - df.groupby("City")["_dt"].shift(1)).dt.days == 1
    df["v38_sp_upwind_2022_delta24"] = np.where(is_c2, df["v38_sp_upwind_pm25_20_22"] - df.groupby("City")["v38_sp_upwind_pm25_20_22"].shift(1), np.nan)

    df.drop(columns=["_dt"], inplace=True)
    return df


def build_v38_27city_dataset() -> pd.DataFrame:
    t0 = time.time()
    con = duckdb.connect(":memory:")
    con.execute("PRAGMA threads=4;")

    if V38_HOURLY_22_CACHE.exists() and V38_HOURLY_22_CACHE.stat().st_size > 0:
        df_h22 = pd.read_parquet(V38_HOURLY_22_CACHE)
    else:
        frames = []
        for yr in range(2015, 2027):
            if not sorted(MEAS_CACHE_DIR.glob(f"{yr}_*.parquet")):
                continue
            f_y = extract_v38_00_22_from_glob(str(MEAS_CACHE_DIR / f"{yr}_*.parquet"), TARGET_CITIES, con=con)
            if not f_y.empty:
                frames.append(f_y)
        df_h22 = pd.concat(frames, ignore_index=True).drop_duplicates(["City", "Date"]).sort_values(["City", "Date"]).reset_index(drop=True)
        tmp = V38_HOURLY_22_CACHE.with_suffix(".tmp.parquet")
        df_h22.to_parquet(tmp, index=False)
        tmp.replace(V38_HOURLY_22_CACHE)
        print(f"Extracted V3.8 00..22h CPCB kinetics ({len(df_h22):,} rows) in {time.time() - t0:.1f}s", flush=True)
    con.close()

    df_nwp_ae = pd.read_parquet(NWP_EVE_CACHE) if NWP_EVE_CACHE.exists() else pd.DataFrame()
    df_cams = pd.read_parquet(CAMS_DAY_T_CACHE) if CAMS_DAY_T_CACHE.exists() else pd.DataFrame()
    df_v33 = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v33_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)
    assert not any(c.startswith("morn_") for c in df_v33.columns)

    df_v38 = enrich_with_v38_strict22_features(df_v33, df_h22, df_nwp_ae, df_cams)
    tmp_out = V38_SUPERVISED_PQ.with_suffix(".tmp.parquet")
    df_v38.to_parquet(tmp_out, index=False)
    tmp_out.replace(V38_SUPERVISED_PQ)
    print(f"Saved {V38_SUPERVISED_PQ}: {df_v38.shape[0]:,} rows x {df_v38.shape[1]} cols in {time.time() - t0:.1f}s", flush=True)
    return df_v38


if __name__ == "__main__":
    build_v38_27city_dataset()
