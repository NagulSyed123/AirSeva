"""
AirSeva V3.7 — Strictly Causal 23:00 IST Next-Day Physical Features & Night-Carry Advection.

Builds `data/processed/airseva_v37_nextday23_supervised.parquet` atop `airseva_v33_supervised.parquet`
with ZERO future ground or reanalysis leakage (`<= 23:59 IST Day t` observations + pre-issued
`Target_Date_h1` NWP forecasts + deterministic IST festival calendar).

Key scientific additions diagnosed directly from V3.3 Val-2024 False Negatives (`48` missed HR days,
where `33 / 48` were sudden next-day surges `delta >= +50` AQI and `4` were Diwali fireworks shocks):
  1. Sub-evening & late-night CPCB hourly kinetics (`18..20h`, `21..23h`, `22h`, `23h` exact medians,
     `24h` arithmetic means vs daily medians, evening ramp `21-23h - 18-20h`, late-night overshoot
     `v37_aqi_21_23_exact - AQI`).
  2. Exact same-hour 24h diurnal-free night deltas (`21-23h(t) - 21-23h(t-1)` and `22-23h(t) - 22-23h(t-1)`)
     + diurnal-adjusted physical baseline projections (`PM2.5 + delta24`, `AQI + eve_delta24`).
  3. Local CPCB hourly surface wind/temperature collapse (`21-23h` vs `12-16h`) & evening trap index.
  4. Strictly pre-issued afternoon->evening NWP dispersion shifts for `Target_Date_h1` (`fc_t1_ws_12_17`,
     `fc_t1_ws_18_23`, wind-collapse forecast `v37_fc_ws_eve_collapse`, thermal drop `v37_fc_temp_eve_drop`,
     evening humidity rise, Summer dry-wind dust advection, and evening stagnation projection).
  5. Day-t CAMS-vs-CPCB ground divergence (`AQI(t) - cams_AQI(t)`) + deterministic Diwali festival flags.
  6. Causal 21-23h spatial night-carry advection across AirSeva-27 monitoring hubs.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CITY_COORDS  # noqa: E402
from src.preprocessing import calc_cpcb_sub_index, compute_cpcb_indian_aqi  # noqa: E402
from src.v32_spatial_station_pipeline import AIR_BASIN_MAP, _haversine_and_bearing_matrix  # noqa: E402
from src.v36_intraday_features import (  # noqa: E402
    DIWALI_DATES_IST,
    NWP_EVE_CACHE,
    add_diwali_calendar_features,
)
from src.xkdr_ingestion import DATA_PROCESSED_DIR, HARD_SENSOR_BOUNDS, MEAS_CACHE_DIR, TARGET_CITIES  # noqa: E402

V37_HOURLY_23_CACHE = DATA_PROCESSED_DIR / "v37_cpcb_00_23_kinetics.parquet"
CAMS_DAY_T_CACHE = DATA_PROCESSED_DIR / "open_meteo_cams_2022_2026.parquet"
_DIWALI_EVE_SET = {
    (pd.Timestamp(d) - pd.Timedelta(days=1)).strftime("%Y-%m-%d") for d in DIWALI_DATES_IST
}


def add_v37_festival_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach deterministic Diwali eve/day/post1 calendar indicators strictly from Target_Date_h1."""
    out = add_diwali_calendar_features(df)
    if "Target_Date_h1" in out.columns:
        td = pd.to_datetime(out["Target_Date_h1"], errors="coerce")
    else:
        td = pd.to_datetime(out["Date"], errors="coerce") + pd.Timedelta(days=1)
    td_str = td.dt.strftime("%Y-%m-%d")
    out["v37_is_diwali_day"] = out["v36_is_diwali_day"].astype(float)
    out["v37_is_diwali_post1"] = out["v36_is_diwali_post1"].astype(float)
    out["v37_is_diwali_eve"] = td_str.isin(_DIWALI_EVE_SET).astype(float)
    out["v37_is_diwali_window"] = (
        (out["v37_is_diwali_day"] > 0.5)
        | (out["v37_is_diwali_post1"] > 0.5)
        | (out["v37_is_diwali_eve"] > 0.5)
    ).astype(float)
    return out


def extract_v37_00_23_from_glob(
    parquet_glob: str,
    cities: Sequence[str],
    con: Optional[duckdb.DuckDBPyConnection] = None,
) -> pd.DataFrame:
    """
    Scan XKDR CPCB CAAQM hourly records strictly on calendar Day t (`hours 0..23 IST`)
    to extract exact hourly-median 24h means, 18-20h vs 21-23h vs 23h trajectories, and
    21-23h CPCB meteorology. Never touches any hour on `t+1`.
    """
    own_con = con is None
    if own_con:
        con = duckdb.connect(":memory:")
        con.execute("PRAGMA threads=4;")

    city_sql = ", ".join(f"'{c.replace(chr(39), chr(39)*2)}'" for c in cities)
    pm25_lo, pm25_hi = HARD_SENSOR_BOUNDS["PM2.5"]
    pm10_lo, pm10_hi = HARD_SENSOR_BOUNDS["PM10"]
    no2_lo, no2_hi = HARD_SENSOR_BOUNDS["NO2"]
    co_lo, co_hi = HARD_SENSOR_BOUNDS["CO"]
    o3_lo, o3_hi = HARD_SENSOR_BOUNDS["Ozone"]
    so2_lo, so2_hi = HARD_SENSOR_BOUNDS["SO2"]

    # Step A: hourly city medians matching CPCB hourly-station aggregation strictly per (City, Date, hour, param)
    hm_df = con.execute(
        f"""
        WITH hr_med AS (
            SELECT
                city_name AS City,
                CAST(collected_at_ist AS DATE)::VARCHAR AS Date,
                EXTRACT(HOUR FROM collected_at_ist)::INT AS hour,
                parameter_name,
                MEDIAN(value) AS val_med
            FROM read_parquet('{parquet_glob}')
            WHERE source = 'cpcb_caaqm'
              AND city_name IN ({city_sql})
              AND parameter_name IN ('PM2.5', 'PM10', 'NO2', 'CO', 'Ozone', 'SO2', 'WS', 'RH', 'AT')
              AND (
                (parameter_name = 'PM2.5' AND value BETWEEN {pm25_lo} AND {pm25_hi})
                OR (parameter_name = 'PM10' AND value BETWEEN {pm10_lo} AND {pm10_hi})
                OR (parameter_name = 'NO2' AND value BETWEEN {no2_lo} AND {no2_hi})
                OR (parameter_name = 'CO' AND value BETWEEN {co_lo} AND {co_hi})
                OR (parameter_name = 'Ozone' AND value BETWEEN {o3_lo} AND {o3_hi})
                OR (parameter_name = 'SO2' AND value BETWEEN {so2_lo} AND {so2_hi})
                OR (parameter_name = 'WS' AND value BETWEEN 0 AND 40)
                OR (parameter_name = 'RH' AND value BETWEEN 0 AND 100)
                OR (parameter_name = 'AT' AND value BETWEEN -15 AND 55)
              )
            GROUP BY city_name, Date, hour, parameter_name
        )
        SELECT
            City,
            Date,
            AVG(CASE WHEN parameter_name='PM2.5' THEN val_med END) AS v37_pm25_mean_24h,
            QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN val_med END, 0.90) AS v37_pm25_p90_24h,
            MAX(CASE WHEN parameter_name='PM2.5' THEN val_med END) AS v37_pm25_max_24h,
            AVG(CASE WHEN parameter_name='PM2.5' THEN CASE WHEN val_med > 120.0 THEN 1.0 ELSE 0.0 END END) AS v37_pm25_frac_gt120_24h,
            AVG(CASE WHEN parameter_name='PM2.5' THEN CASE WHEN val_med > 250.0 THEN 1.0 ELSE 0.0 END END) AS v37_pm25_frac_gt250_24h,
            AVG(CASE WHEN parameter_name='PM2.5' AND hour BETWEEN 18 AND 20 THEN val_med END) AS v37_pm25_18_20,
            AVG(CASE WHEN parameter_name='PM2.5' AND hour BETWEEN 21 AND 23 THEN val_med END) AS v37_pm25_21_23,
            MAX(CASE WHEN parameter_name='PM2.5' AND hour = 22 THEN val_med END) AS v37_pm25_22h,
            MAX(CASE WHEN parameter_name='PM2.5' AND hour = 23 THEN val_med END) AS v37_pm25_23h,
            AVG(CASE WHEN parameter_name='PM2.5' AND hour BETWEEN 18 AND 23 THEN CASE WHEN val_med > 120.0 THEN 1.0 ELSE 0.0 END END) AS v37_pm25_frac_gt120_18_23,

            AVG(CASE WHEN parameter_name='PM10' THEN val_med END) AS v37_pm10_mean_24h,
            QUANTILE_CONT(CASE WHEN parameter_name='PM10' THEN val_med END, 0.90) AS v37_pm10_p90_24h,
            AVG(CASE WHEN parameter_name='PM10' THEN CASE WHEN val_med > 250.0 THEN 1.0 ELSE 0.0 END END) AS v37_pm10_frac_gt250_24h,
            AVG(CASE WHEN parameter_name='PM10' THEN CASE WHEN val_med > 350.0 THEN 1.0 ELSE 0.0 END END) AS v37_pm10_frac_gt350_24h,
            AVG(CASE WHEN parameter_name='PM10' AND hour BETWEEN 18 AND 20 THEN val_med END) AS v37_pm10_18_20,
            AVG(CASE WHEN parameter_name='PM10' AND hour BETWEEN 21 AND 23 THEN val_med END) AS v37_pm10_21_23,
            MAX(CASE WHEN parameter_name='PM10' AND hour = 23 THEN val_med END) AS v37_pm10_23h,

            AVG(CASE WHEN parameter_name='NO2' AND hour BETWEEN 21 AND 23 THEN val_med END) AS v37_no2_21_23,
            AVG(CASE WHEN parameter_name='CO' AND hour BETWEEN 21 AND 23 THEN val_med END) AS v37_co_21_23,
            AVG(CASE WHEN parameter_name='Ozone' AND hour BETWEEN 12 AND 17 THEN val_med END) AS v37_o3_12_17,
            AVG(CASE WHEN parameter_name='SO2' AND hour BETWEEN 18 AND 23 THEN val_med END) AS v37_so2_18_23,

            -- WS from XKDR CAAQM is stored in m/s -> * 3.6 = km/h matching `gmet_ws_kmh_*`
            AVG(CASE WHEN parameter_name='WS' AND hour BETWEEN 21 AND 23 THEN val_med * 3.6 END) AS v37_gmet_ws_21_23,
            MAX(CASE WHEN parameter_name='WS' AND hour = 23 THEN val_med * 3.6 END) AS v37_gmet_ws_23h,
            AVG(CASE WHEN parameter_name='RH' AND hour BETWEEN 21 AND 23 THEN val_med END) AS v37_gmet_rh_21_23,
            AVG(CASE WHEN parameter_name='AT' AND hour BETWEEN 21 AND 23 THEN val_med END) AS v37_gmet_at_21_23
        FROM hr_med
        GROUP BY City, Date
        ORDER BY City, Date
        """
    ).fetchdf()

    if own_con:
        con.close()

    if hm_df.empty:
        return hm_df

    # Compute exact 21-23h CPCB AQI across available late-night species
    p25 = pd.to_numeric(hm_df["v37_pm25_21_23"], errors="coerce").to_numpy()
    p10 = pd.to_numeric(hm_df["v37_pm10_21_23"], errors="coerce").to_numpy()
    no2 = pd.to_numeric(hm_df["v37_no2_21_23"], errors="coerce").to_numpy()
    co = pd.to_numeric(hm_df["v37_co_21_23"], errors="coerce").to_numpy()
    o3 = pd.to_numeric(hm_df["v37_o3_12_17"], errors="coerce").to_numpy()
    aqi_21_23 = np.full(len(hm_df), np.nan, dtype=float)
    for i in range(len(hm_df)):
        conc: Dict[str, float] = {}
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
                aqi_21_23[i] = float(r["aqi"])
    hm_df["v37_aqi_21_23_exact"] = aqi_21_23
    return hm_df


def compute_v37_spatial_evening_carry(
    df: pd.DataFrame,
    ref_hourly_df: Optional[pd.DataFrame] = None,
    ref_daily_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Compute strictly Day-t causal spatial 21-23h PM2.5 & diurnal-free evening surge advection
    using existing AirSeva-27 cities as physical neighbor anchors. Zero future rows read.
    """
    out = df.copy()
    ref_cities = sorted(CITY_COORDS.keys())
    c_to_idx = {c: i for i, c in enumerate(ref_cities)}
    n_ref = len(ref_cities)
    dist_ref, brng_ref = _haversine_and_bearing_matrix(ref_cities)

    dates = sorted(out["Date"].dropna().unique())
    n_d = len(dates)
    d_to_idx = {d: k for k, d in enumerate(dates)}

    # Build reference grid arrays [n_d, n_ref] from ref_hourly_df / df itself
    src_df = ref_hourly_df if ref_hourly_df is not None else out
    g_pm25_2123 = np.full((n_d, n_ref), np.nan, dtype=float)
    g_eve_delta = np.full((n_d, n_ref), np.nan, dtype=float)
    g_aqi_eve = np.full((n_d, n_ref), np.nan, dtype=float)
    g_wd = np.full((n_d, n_ref), np.nan, dtype=float)

    sub_s = src_df[src_df["City"].isin(c_to_idx) & src_df["Date"].isin(d_to_idx)]
    di_s = sub_s["Date"].map(d_to_idx).to_numpy()
    ci_s = sub_s["City"].map(c_to_idx).to_numpy()
    if "v37_pm25_21_23" in sub_s.columns:
        g_pm25_2123[di_s, ci_s] = pd.to_numeric(sub_s["v37_pm25_21_23"], errors="coerce").to_numpy()

    d_src = ref_daily_df if ref_daily_df is not None else out
    sub_d = d_src[d_src["City"].isin(c_to_idx) & d_src["Date"].isin(d_to_idx)]
    di_d = sub_d["Date"].map(d_to_idx).to_numpy()
    ci_d = sub_d["City"].map(c_to_idx).to_numpy()
    if "AQI_evening_20_23" in sub_d.columns:
        g_aqi_eve[di_d, ci_d] = pd.to_numeric(sub_d["AQI_evening_20_23"], errors="coerce").to_numpy()
    if "v37_aqi_eve_delta24" in sub_d.columns:
        g_eve_delta[di_d, ci_d] = pd.to_numeric(sub_d["v37_aqi_eve_delta24"], errors="coerce").to_numpy()
    if "wind_direction_10m_dominant" in sub_d.columns:
        g_wd[di_d, ci_d] = pd.to_numeric(sub_d["wind_direction_10m_dominant"], errors="coerce").to_numpy()

    # Group rows in `out` by unique City coordinate
    sp_up_pm25 = np.full(len(out), np.nan, dtype=float)
    sp_near_pm25 = np.full(len(out), np.nan, dtype=float)
    sp_up_delta = np.full(len(out), np.nan, dtype=float)
    sp_max300_eve = np.full(len(out), np.nan, dtype=float)

    row_di = out["Date"].map(d_to_idx).to_numpy()
    for city, grp in out.groupby("City", sort=False):
        ix = grp.index.to_numpy()
        d_ix = row_di[ix]
        if city in CITY_COORDS:
            lat1, lon1 = float(CITY_COORDS[city]["lat"]), float(CITY_COORDS[city]["lon"])
        else:
            lat1 = float(pd.to_numeric(grp["latitude"], errors="coerce").dropna().iloc[0]) if grp["latitude"].notna().any() else 26.0
            lon1 = float(pd.to_numeric(grp["longitude"], errors="coerce").dropna().iloc[0]) if grp["longitude"].notna().any() else 78.0

        # Distance & bearing from `city` TO each AirSeva-27 reference city j
        lat1_r, lon1_r = math.radians(lat1), math.radians(lon1)
        dists = np.full(n_ref, 1e9, dtype=float)
        brngs = np.zeros(n_ref, dtype=float)
        for j, cj in enumerate(ref_cities):
            if cj == city:
                continue
            lat2_r = math.radians(float(CITY_COORDS[cj]["lat"]))
            lon2_r = math.radians(float(CITY_COORDS[cj]["lon"]))
            dlat, dlon = lat2_r - lat1_r, lon2_r - lon1_r
            a = math.sin(dlat / 2) ** 2 + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2) ** 2
            dists[j] = 2.0 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))
            x = math.sin(dlon) * math.cos(lat2_r)
            y = math.cos(lat1_r) * math.sin(lat2_r) - math.sin(lat1_r) * math.cos(lat2_r) * math.cos(dlon)
            brngs[j] = (math.degrees(math.atan2(x, y)) + 360.0) % 360.0

        w_near = np.where((dists > 1.0) & (dists <= 450.0), np.exp(-dists / 180.0), 0.0)
        m300 = (dists > 1.0) & (dists <= 300.0)
        wd_row = pd.to_numeric(grp.get("fc_t1_wind_dir"), errors="coerce").combine_first(
            pd.to_numeric(grp.get("wind_direction_10m_dominant"), errors="coerce")
        ).to_numpy()

        pm_mat = g_pm25_2123[d_ix]  # [n_grp, n_ref]
        dl_mat = g_eve_delta[d_ix]
        aq_mat = g_aqi_eve[d_ix]

        ok_pm = ~np.isnan(pm_mat)
        wn = w_near[None, :] * ok_pm
        den = wn.sum(axis=1)
        sp_near_pm25[ix] = np.where(den > 1e-8, np.nansum(np.where(ok_pm, pm_mat, 0.0) * wn, axis=1) / np.maximum(den, 1e-8), np.nan)

        if m300.any():
            sub_aq = np.where((~np.isnan(aq_mat)) & m300[None, :], aq_mat, -1.0)
            mx = np.max(sub_aq, axis=1)
            sp_max300_eve[ix] = np.where(mx >= 0, mx, np.nan)

        # Upwind weighting aligned with wind direction
        ang_diff = np.abs(((brngs[None, :] - wd_row[:, None] + 180.0) % 360.0) - 180.0)
        cos_align = np.where(np.isnan(wd_row[:, None]), 0.5, np.maximum(0.0, np.cos(np.deg2rad(ang_diff))))
        w_up = np.where((dists > 1.0) & (dists <= 700.0), np.exp(-dists / 260.0), 0.0)[None, :] * (0.20 + 0.80 * cos_align)
        wu_pm = w_up * ok_pm
        du_pm = wu_pm.sum(axis=1)
        sp_up_pm25[ix] = np.where(du_pm > 1e-8, np.nansum(np.where(ok_pm, pm_mat, 0.0) * wu_pm, axis=1) / np.maximum(du_pm, 1e-8), sp_near_pm25[ix])

        ok_dl = ~np.isnan(dl_mat)
        wu_dl = w_up * ok_dl
        du_dl = wu_dl.sum(axis=1)
        sp_up_delta[ix] = np.where(du_dl > 1e-8, np.nansum(np.where(ok_dl, dl_mat, 0.0) * wu_dl, axis=1) / np.maximum(du_dl, 1e-8), np.nan)

    out["v37_sp_upwind_pm25_21_23"] = sp_up_pm25
    out["v37_sp_near_pm25_21_23"] = sp_near_pm25
    out["v37_sp_upwind_eve_delta24"] = sp_up_delta
    out["v37_sp_max300_aqi_eve"] = sp_max300_eve
    return out


def enrich_with_v37_nextday_features(
    df_base: pd.DataFrame,
    df_hourly_23: pd.DataFrame,
    df_nwp_ae: Optional[pd.DataFrame],
    df_cams_t0: Optional[pd.DataFrame],
    df_daily_targets: Optional[pd.DataFrame] = None,
    ref_hourly_23: Optional[pd.DataFrame] = None,
    ref_daily_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Attach strictly 23:00 IST causal Day-t kinetics, diurnal deltas, NWP shifts, CAMS t0 & Diwali."""
    df = df_base.copy()
    df["Date"] = df["Date"].astype(str).str.slice(0, 10)
    if "Target_Date_h1" in df.columns:
        df["Target_Date_h1"] = df["Target_Date_h1"].astype(str).str.slice(0, 10)

    # 1. Merge Day-t 00..23h physical CPCB hourly kinetics (strictly <= 23:59 IST Day t!)
    h23 = df_hourly_23.drop_duplicates(["City", "Date"]).copy()
    keep_h = [c for c in h23.columns if c not in ("City", "Date") and c not in df.columns]
    if keep_h:
        df = df.merge(h23[["City", "Date"] + keep_h], on=["City", "Date"], how="left")

    # Ensure strictly consecutive 24h same-hour night deltas (`t` - `t-1` where exact 1-day gap)
    df = df.sort_values(["City", "Date"]).reset_index(drop=True)
    df["_dt"] = pd.to_datetime(df["Date"])
    prev_dt = df.groupby("City")["_dt"].shift(1)
    consec = (df["_dt"] - prev_dt).dt.days == 1

    def _d24(col: str) -> pd.Series:
        s = pd.to_numeric(df.get(col), errors="coerce")
        lag = s.groupby(df["City"]).shift(1)
        return pd.Series(np.where(consec & s.notna() & lag.notna(), s - lag, np.nan), index=df.index, dtype=float)

    df["v37_pm25_21_23_delta24"] = _d24("v37_pm25_21_23")
    df["v37_pm25_l2h_delta24"] = _d24("PM2.5_last2h_22_23")
    df["v37_pm25_23h_delta24"] = _d24("v37_pm25_23h")
    df["v37_pm10_21_23_delta24"] = _d24("v37_pm10_21_23")
    df["v37_aqi_eve_delta24"] = _d24("AQI_evening_20_23")
    df["v37_aqi_21_23_delta24"] = _d24("v37_aqi_21_23_exact")

    # Trailing 3d/7d late-night means strictly <= Day t
    p2123 = pd.to_numeric(df["v37_pm25_21_23"], errors="coerce")
    df["v37_pm25_21_23_roll3"] = p2123.groupby(df["City"]).transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["v37_pm25_21_23_roll7"] = p2123.groupby(df["City"]).transform(lambda s: s.rolling(7, min_periods=2).mean())
    df.drop(columns=["_dt"], inplace=True)

    # Derived evening ramp, diurnal projection, local surface met trap & threshold margins
    p25_d = pd.to_numeric(df["PM2.5"], errors="coerce")
    p10_d = pd.to_numeric(df["PM10"], errors="coerce")
    aqi_d = pd.to_numeric(df["AQI"], errors="coerce")
    p25_1820 = pd.to_numeric(df["v37_pm25_18_20"], errors="coerce")
    p25_23h = pd.to_numeric(df["v37_pm25_23h"], errors="coerce")
    p25_aft = pd.to_numeric(df["PM2.5_afternoon_12_16"], errors="coerce")
    p25_l2h = pd.to_numeric(df["PM2.5_last2h_22_23"], errors="coerce")
    aqi_2123 = pd.to_numeric(df["v37_aqi_21_23_exact"], errors="coerce")

    df["v37_pm25_eve_ramp_2123_vs_1820"] = p2123 - p25_1820
    df["v37_pm25_23h_vs_1820"] = p25_23h - p25_1820
    df["v37_pm25_23h_vs_day"] = p25_23h - p25_d
    df["v37_pm25_23h_vs_1216"] = p25_23h - p25_aft
    df["v37_pm10_eve_ramp_2123_vs_1820"] = pd.to_numeric(df["v37_pm10_21_23"], errors="coerce") - pd.to_numeric(df["v37_pm10_18_20"], errors="coerce")

    df["v37_pm25_diurnal_proj"] = p25_d + df["v37_pm25_21_23_delta24"].fillna(df["v37_pm25_l2h_delta24"])
    df["v37_pm10_diurnal_proj"] = p10_d + df["v37_pm10_21_23_delta24"]
    df["v37_aqi_diurnal_proj"] = aqi_d + df["v37_aqi_eve_delta24"]
    df["v37_aqi_late_overshoot"] = aqi_2123 - aqi_d

    ws_2123 = pd.to_numeric(df["v37_gmet_ws_21_23"], errors="coerce")
    rh_2123 = pd.to_numeric(df["v37_gmet_rh_21_23"], errors="coerce")
    at_2123 = pd.to_numeric(df["v37_gmet_at_21_23"], errors="coerce")
    df["v37_gmet_ws_drop_2123_vs_aft"] = ws_2123 - pd.to_numeric(df.get("gmet_ws_kmh_aft"), errors="coerce")
    df["v37_gmet_temp_drop_2123_vs_aft"] = pd.to_numeric(df.get("gmet_temp_aft"), errors="coerce") - at_2123
    df["v37_gmet_pm25_eve_trap"] = p2123 * (rh_2123.fillna(65.0) / 100.0) / np.maximum(ws_2123, 1.5)

    # Near-300 threshold physical distance
    df["v37_pm25_last2h_minus_120"] = p25_l2h - 120.0
    df["v37_pm25_2123_minus_120"] = p2123 - 120.0
    df["v37_pm25_23h_minus_120"] = p25_23h - 120.0
    df["v37_aqi_2123_minus_300"] = aqi_2123 - 300.0
    df["v37_aqi_diurnal_proj_minus_300"] = df["v37_aqi_diurnal_proj"] - 300.0
    df["v37_pm25_diurnal_proj_minus_120"] = df["v37_pm25_diurnal_proj"] - 120.0

    # 2. Merge pre-issued sub-day afternoon->evening NWP forecast for Target_Date_h1 (2022-2026)
    if df_nwp_ae is not None and not df_nwp_ae.empty and "Target_Date_h1" in df.columns:
        nwp_ren = df_nwp_ae.drop_duplicates(["City", "Date"]).rename(columns={"Date": "Target_Date_h1"})
        keep_n = [c for c in nwp_ren.columns if c not in ("City", "Target_Date_h1") and c not in df.columns]
        if keep_n:
            df = df.merge(nwp_ren[["City", "Target_Date_h1"] + keep_n], on=["City", "Target_Date_h1"], how="left")

    ws_12_17 = pd.to_numeric(df.get("fc_t1_ws_12_17"), errors="coerce")
    ws_18_23 = pd.to_numeric(df.get("fc_t1_ws_18_23"), errors="coerce")
    rh_12_17 = pd.to_numeric(df.get("fc_t1_rh_12_17"), errors="coerce")
    rh_18_23 = pd.to_numeric(df.get("fc_t1_rh_18_23"), errors="coerce")
    t_12_17 = pd.to_numeric(df.get("fc_t1_temp_12_17"), errors="coerce")
    t_18_23 = pd.to_numeric(df.get("fc_t1_temp_18_23"), errors="coerce")
    fc_wmean = pd.to_numeric(df.get("fc_t1_wind_mean"), errors="coerce")
    fc_precip = pd.to_numeric(df.get("fc_t1_precip_sum"), errors="coerce")

    df["v37_fc_ws_eve_collapse"] = ws_18_23 - ws_12_17
    df["v37_fc_temp_eve_drop"] = t_12_17 - t_18_23
    df["v37_fc_rh_eve_rise"] = rh_18_23 - rh_12_17
    df["v37_fc_ws_t1_eve_vs_t0"] = ws_18_23 - pd.to_numeric(df.get("wind_speed_10m_mean"), errors="coerce")
    df["v37_fc_vent_eve_proxy"] = pd.to_numeric(df.get("blh_eve_20_23"), errors="coerce") * ws_18_23
    df["v37_fc_stagnation_eve"] = p2123.fillna(p25_l2h) * (rh_18_23 / 100.0) / np.maximum(ws_18_23, 1.5)
    df["v37_fc_aqi_eve_trap"] = aqi_2123 / np.maximum(ws_18_23, 1.5)
    df["v37_fc_pm10_dust_adv"] = p10_d * np.maximum(fc_wmean - pd.to_numeric(df.get("wind_speed_10m_mean"), errors="coerce"), 0.0) * (1.0 - np.clip(fc_precip.fillna(0.0), 0.0, 5.0) / 5.0)

    # 3. Merge Day-t CAMS modeled composition (strictly <= Day t on ["City", "Date"], NEVER Target_Date_h1!)
    if df_cams_t0 is not None and not df_cams_t0.empty:
        cams_ren = df_cams_t0.drop_duplicates(["City", "Date"]).rename(columns={
            "cams_AQI": "v37_cams_aqi_t0",
            "cams_PM2.5": "v37_cams_pm25_t0",
            "cams_PM10": "v37_cams_pm10_t0",
            "PM2.5_eve_cams": "v37_cams_pm25_eve_t0",
        })
        c_cols = [c for c in ("v37_cams_aqi_t0", "v37_cams_pm25_t0", "v37_cams_pm10_t0", "v37_cams_pm25_eve_t0") if c in cams_ren.columns and c not in df.columns]
        if c_cols:
            df = df.merge(cams_ren[["City", "Date"] + c_cols], on=["City", "Date"], how="left")
    c_aqi = pd.to_numeric(df.get("v37_cams_aqi_t0"), errors="coerce")
    c_pm_eve = pd.to_numeric(df.get("v37_cams_pm25_eve_t0"), errors="coerce")
    df["v37_cpcb_minus_cams_aqi"] = aqi_d - c_aqi
    df["v37_cpcb_minus_cams_pm25_eve"] = pd.to_numeric(df.get("PM2.5_evening_20_23"), errors="coerce") - c_pm_eve
    df["v37_cpcb_over_cams_ratio"] = aqi_d / np.maximum(c_aqi, 15.0)

    # 4. Deterministic festival flags (Target_Date_h1)
    df = add_v37_festival_features(df)

    # 5. Spatial 21-23h night-carry advection across AirSeva-27 reference network
    df = compute_v37_spatial_evening_carry(df, ref_hourly_df=ref_hourly_23, ref_daily_df=ref_daily_df)

    # 6. Physical daily targets for training/eval ONLY (Tomorrow_PM25, Tomorrow_PM10, Tomorrow_Spike)
    if df_daily_targets is not None and not df_daily_targets.empty and "Target_Date_h1" in df.columns:
        tg = df_daily_targets[["City", "Date", "PM2.5", "PM10"]].drop_duplicates(["City", "Date"]).rename(
            columns={"Date": "Target_Date_h1", "PM2.5": "Tomorrow_PM25", "PM10": "Tomorrow_PM10"}
        )
        for col in ("Tomorrow_PM25", "Tomorrow_PM10"):
            if col in df.columns:
                df.drop(columns=[col], inplace=True)
        df = df.merge(tg, on=["City", "Target_Date_h1"], how="left")

    df = df.sort_values(["Date", "City"]).reset_index(drop=True)
    assert not any(c.startswith("morn_") or c.startswith("mid_") or c.startswith("v36_mean") for c in df.columns), "Causality guard failed!"
    return df


def build_v37_27city_dataset() -> pd.DataFrame:
    t0 = time.time()
    con = duckdb.connect(":memory:")
    con.execute("PRAGMA threads=4;")

    if V37_HOURLY_23_CACHE.exists() and V37_HOURLY_23_CACHE.stat().st_size > 0:
        df_h23 = pd.read_parquet(V37_HOURLY_23_CACHE)
    else:
        frames = []
        for yr in range(2015, 2027):
            yr_files = sorted(MEAS_CACHE_DIR.glob(f"{yr}_*.parquet"))
            if not yr_files:
                continue
            f_y = extract_v37_00_23_from_glob(str(MEAS_CACHE_DIR / f"{yr}_*.parquet"), TARGET_CITIES, con=con)
            if not f_y.empty:
                frames.append(f_y)
        df_h23 = pd.concat(frames, ignore_index=True).drop_duplicates(["City", "Date"]).sort_values(["City", "Date"]).reset_index(drop=True)
        tmp = V37_HOURLY_23_CACHE.with_suffix(".tmp.parquet")
        df_h23.to_parquet(tmp, index=False)
        tmp.replace(V37_HOURLY_23_CACHE)
        print(f"Extracted V3.7 00..23h CPCB kinetics ({len(df_h23):,} rows) in {time.time()-t0:.1f}s", flush=True)
    con.close()

    df_nwp_ae = pd.read_parquet(NWP_EVE_CACHE) if NWP_EVE_CACHE.exists() else pd.DataFrame()
    df_cams = pd.read_parquet(CAMS_DAY_T_CACHE) if CAMS_DAY_T_CACHE.exists() else pd.DataFrame()
    df_daily = pd.read_parquet(DATA_PROCESSED_DIR / "xkdr_cpcb_daily_v3.parquet", columns=["City", "Date", "PM2.5", "PM10"])

    df_v33 = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v33_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)
    assert not any(c.startswith("morn_") for c in df_v33.columns)

    df_v37 = enrich_with_v37_nextday_features(df_v33, df_h23, df_nwp_ae, df_cams, df_daily)
    out_pq = DATA_PROCESSED_DIR / "airseva_v37_nextday23_supervised.parquet"
    tmp_out = out_pq.with_suffix(".tmp.parquet")
    df_v37.to_parquet(tmp_out, index=False)
    tmp_out.replace(out_pq)
    print(f"Saved {out_pq}: {df_v37.shape[0]:,} rows x {df_v37.shape[1]} cols in {time.time()-t0:.1f}s", flush=True)
    return df_v37


if __name__ == "__main__":
    build_v37_27city_dataset()
