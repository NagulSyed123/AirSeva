"""
AirSeva V3.10 — Strictly Causal (hour <= 22 IST, ZERO hour==23, ZERO delayed ERA5)
Nocturnal Inversion Chemistry, Evening Slope & Station-22h Tail Extractor.

Extracts untapped signals from local cached XKDR CPCB CAAQM hourly Parquet files:
  1. Fresh-emission / nocturnal inversion tracers (`NO`, `NOx`, `Benzene`, `Toluene`):
     - `v310_no_00_22`, `v310_no_20_22`, `v310_no_22h`, `v310_no_over_no2_2022` (classic inversion proxy!)
     - `v310_nox_00_22`, `v310_nox_20_22`, `v310_benz_00_22`, `v310_benz_20_22`, `v310_tol_00_22`
     - `v310_no_eve_ramp`, `v310_nox_eve_ramp`
  2. Multi-hour evening concentration kinetics (strictly `14..22h` / `17..22h`):
     - OLS linear slope `d(PM2.5)/dt` (`17..22h`, `12..17h`, acceleration)
     - OLS linear slope `d(PM10)/dt` (`17..22h`)
     - Hours `18..22h` calm wind (`WS <= 1.5 m/s`) & high RH (`>= 75%`)
     - Evening `RH` surge (`20..22h - 12..16h`) & `WS` calm fraction (`00..22h`)
  3. Extreme station-level tail at late evening (`20..22h` & `22h` specifically):
     - `v310_pm25_stn_p75_20_22`, `v310_pm25_stn_max_20_22`, `v310_pm25_stn_frac_gt150_20_22`,
       `v310_pm25_stn_frac_gt180_20_22`, `v310_pm10_stn_frac_gt350_20_22`,
       `v310_pm25_stn_p90_22h`, `v310_pm10_stn_p90_22h`, `v310_no_stn_p90_20_22`
  4. Cross-city regional PM10 dust + NOx upwind carryover (`<= 22h`) to catch Summer dust storms
     (e.g., Jaipur/Gurugram/Delhi) and NCR/IGP winter inversion coupling.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CITY_COORDS  # noqa: E402
from src.v32_spatial_station_pipeline import _haversine_and_bearing_matrix  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR, HARD_SENSOR_BOUNDS, MEAS_CACHE_DIR, TARGET_CITIES  # noqa: E402

V310_NOCTURNAL_CACHE = DATA_PROCESSED_DIR / "v310_cpcb_nocturnal_00_22.parquet"
V310_U12B_NOCTURNAL_CACHE = DATA_PROCESSED_DIR / "v310_unseen12b_nocturnal_00_22.parquet"


def extract_v310_nocturnal_from_glob(
    parquet_glob: str,
    cities: Sequence[str],
    con: Optional[duckdb.DuckDBPyConnection] = None,
) -> pd.DataFrame:
    own_con = con is None
    if own_con:
        con = duckdb.connect(":memory:")
        con.execute("PRAGMA threads=4;")

    city_sql = ", ".join(f"'{c.replace(chr(39), chr(39) * 2)}'" for c in cities)
    pm25_lo, pm25_hi = HARD_SENSOR_BOUNDS["PM2.5"]
    pm10_lo, pm10_hi = HARD_SENSOR_BOUNDS["PM10"]
    no_lo, no_hi = HARD_SENSOR_BOUNDS["NO"]
    nox_lo, nox_hi = HARD_SENSOR_BOUNDS["NOx"]
    no2_lo, no2_hi = HARD_SENSOR_BOUNDS["NO2"]
    bz_lo, bz_hi = HARD_SENSOR_BOUNDS["Benzene"]
    tl_lo, tl_hi = HARD_SENSOR_BOUNDS["Toluene"]

    # 1. City-hour median kinetics strictly hour 0..22 IST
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
              AND parameter_name IN ('PM2.5', 'PM10', 'NO', 'NOx', 'NO2', 'Benzene', 'Toluene', 'WS', 'RH', 'SR', 'BP', 'AT')
              AND (
                (parameter_name = 'PM2.5' AND value BETWEEN {pm25_lo} AND {pm25_hi})
                OR (parameter_name = 'PM10' AND value BETWEEN {pm10_lo} AND {pm10_hi})
                OR (parameter_name = 'NO' AND value BETWEEN {no_lo} AND {no_hi})
                OR (parameter_name = 'NOx' AND value BETWEEN {nox_lo} AND {nox_hi})
                OR (parameter_name = 'NO2' AND value BETWEEN {no2_lo} AND {no2_hi})
                OR (parameter_name = 'Benzene' AND value BETWEEN {bz_lo} AND {bz_hi})
                OR (parameter_name = 'Toluene' AND value BETWEEN {tl_lo} AND {tl_hi})
                OR (parameter_name = 'WS' AND value BETWEEN 0 AND 60)
                OR (parameter_name = 'RH' AND value BETWEEN 0 AND 100)
                OR (parameter_name = 'SR' AND value BETWEEN 0 AND 1600)
                OR (parameter_name = 'BP' AND value BETWEEN 500 AND 1100)
                OR (parameter_name = 'AT' AND value BETWEEN -25 AND 55)
              )
            GROUP BY 1, 2, 3, 4
        )
        SELECT
            City,
            Date,
            -- Fresh emission / inversion chemistry (NO, NOx, Benzene, Toluene) strictly <=22h
            AVG(CASE WHEN parameter_name='NO' THEN val_med END) AS v310_no_00_22,
            AVG(CASE WHEN parameter_name='NO' AND hour BETWEEN 12 AND 16 THEN val_med END) AS v310_no_12_16,
            AVG(CASE WHEN parameter_name='NO' AND hour BETWEEN 20 AND 22 THEN val_med END) AS v310_no_20_22,
            MAX(CASE WHEN parameter_name='NO' AND hour = 22 THEN val_med END) AS v310_no_22h,
            AVG(CASE WHEN parameter_name='NOx' THEN val_med END) AS v310_nox_00_22,
            AVG(CASE WHEN parameter_name='NOx' AND hour BETWEEN 12 AND 16 THEN val_med END) AS v310_nox_12_16,
            AVG(CASE WHEN parameter_name='NOx' AND hour BETWEEN 20 AND 22 THEN val_med END) AS v310_nox_20_22,
            MAX(CASE WHEN parameter_name='NOx' AND hour = 22 THEN val_med END) AS v310_nox_22h,
            AVG(CASE WHEN parameter_name='Benzene' THEN val_med END) AS v310_benz_00_22,
            AVG(CASE WHEN parameter_name='Benzene' AND hour BETWEEN 20 AND 22 THEN val_med END) AS v310_benz_20_22,
            AVG(CASE WHEN parameter_name='Toluene' THEN val_med END) AS v310_tol_00_22,
            AVG(CASE WHEN parameter_name='Toluene' AND hour BETWEEN 20 AND 22 THEN val_med END) AS v310_tol_20_22,

            -- OLS slopes & diurnal acceleration strictly <= 22h
            REGR_SLOPE(CASE WHEN parameter_name='PM2.5' AND hour BETWEEN 17 AND 22 THEN val_med END,
                       CASE WHEN parameter_name='PM2.5' AND hour BETWEEN 17 AND 22 THEN hour::DOUBLE END) AS v310_pm25_slope_17_22,
            REGR_SLOPE(CASE WHEN parameter_name='PM2.5' AND hour BETWEEN 12 AND 17 THEN val_med END,
                       CASE WHEN parameter_name='PM2.5' AND hour BETWEEN 12 AND 17 THEN hour::DOUBLE END) AS v310_pm25_slope_12_17,
            REGR_SLOPE(CASE WHEN parameter_name='PM10' AND hour BETWEEN 17 AND 22 THEN val_med END,
                       CASE WHEN parameter_name='PM10' AND hour BETWEEN 17 AND 22 THEN hour::DOUBLE END) AS v310_pm10_slope_17_22,
            REGR_SLOPE(CASE WHEN parameter_name='NO' AND hour BETWEEN 17 AND 22 THEN val_med END,
                       CASE WHEN parameter_name='NO' AND hour BETWEEN 17 AND 22 THEN hour::DOUBLE END) AS v310_no_slope_17_22,
            REGR_SLOPE(CASE WHEN parameter_name='AT' AND hour BETWEEN 15 AND 22 THEN val_med END,
                       CASE WHEN parameter_name='AT' AND hour BETWEEN 15 AND 22 THEN hour::DOUBLE END) AS v310_at_slope_15_22,

            -- Evening persistence & calm-wind / fog / radiation proxies strictly <= 22h
            AVG(CASE WHEN parameter_name='WS' AND hour BETWEEN 18 AND 22 THEN CASE WHEN val_med <= 1.5 THEN 1.0 ELSE 0.0 END END) AS v310_gmet_calm_frac_18_22,
            AVG(CASE WHEN parameter_name='WS' THEN CASE WHEN val_med <= 1.5 THEN 1.0 ELSE 0.0 END END) AS v310_gmet_calm_frac_00_22,
            AVG(CASE WHEN parameter_name='RH' AND hour BETWEEN 12 AND 16 THEN val_med END) AS v310_gmet_rh_12_16,
            AVG(CASE WHEN parameter_name='RH' AND hour BETWEEN 18 AND 22 THEN CASE WHEN val_med >= 75.0 THEN 1.0 ELSE 0.0 END END) AS v310_gmet_rh_gt75_18_22,
            MAX(CASE WHEN parameter_name='SR' AND hour BETWEEN 10 AND 15 THEN val_med END) AS v310_gmet_sr_peak,
            AVG(CASE WHEN parameter_name='PM2.5' AND hour BETWEEN 18 AND 22 THEN CASE WHEN val_med > 150.0 THEN 1.0 ELSE 0.0 END END) AS v310_pm25_frac_gt150_18_22,
            AVG(CASE WHEN parameter_name='PM2.5' AND hour BETWEEN 18 AND 22 THEN CASE WHEN val_med > 200.0 THEN 1.0 ELSE 0.0 END END) AS v310_pm25_frac_gt200_18_22,
            AVG(CASE WHEN parameter_name='PM10' AND hour BETWEEN 18 AND 22 THEN CASE WHEN val_med > 250.0 THEN 1.0 ELSE 0.0 END END) AS v310_pm10_frac_gt250_18_22,
            AVG(CASE WHEN parameter_name='PM10' AND hour BETWEEN 18 AND 22 THEN CASE WHEN val_med > 350.0 THEN 1.0 ELSE 0.0 END END) AS v310_pm10_frac_gt350_18_22,
            AVG(CASE WHEN parameter_name='NO2' AND hour BETWEEN 20 AND 22 THEN val_med END) AS _v310_no2_20_22_tmp
        FROM hr_all
        GROUP BY 1, 2
        ORDER BY 1, 2
        """
    ).fetchdf()

    # 2. Extreme late-evening station-level tail (20..22h & 22h specifically!)
    st_df = con.execute(
        f"""
        WITH stn_e AS (
            SELECT
                city_name AS City,
                station_id,
                CAST(collected_at_ist AS DATE)::VARCHAR AS Date,
                parameter_name,
                AVG(CASE WHEN EXTRACT(HOUR FROM collected_at_ist)::INT BETWEEN 20 AND 22 THEN value END) AS s_eve,
                MAX(CASE WHEN EXTRACT(HOUR FROM collected_at_ist)::INT = 22 THEN value END) AS s_22
            FROM read_parquet('{parquet_glob}')
            WHERE source = 'cpcb_caaqm'
              AND city_name IN ({city_sql})
              AND EXTRACT(HOUR FROM collected_at_ist)::INT BETWEEN 20 AND 22
              AND parameter_name IN ('PM2.5', 'PM10', 'NO')
              AND (
                (parameter_name = 'PM2.5' AND value BETWEEN {pm25_lo} AND {pm25_hi})
                OR (parameter_name = 'PM10' AND value BETWEEN {pm10_lo} AND {pm10_hi})
                OR (parameter_name = 'NO' AND value BETWEEN {no_lo} AND {no_hi})
              )
            GROUP BY 1, 2, 3, 4
        )
        SELECT
            City,
            Date,
            QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN s_eve END, 0.75) AS v310_pm25_stn_p75_20_22,
            MAX(CASE WHEN parameter_name='PM2.5' THEN s_eve END) AS v310_pm25_stn_max_20_22,
            AVG(CASE WHEN parameter_name='PM2.5' AND s_eve IS NOT NULL THEN CASE WHEN s_eve > 150.0 THEN 1.0 ELSE 0.0 END END) AS v310_pm25_stn_frac_gt150_20_22,
            AVG(CASE WHEN parameter_name='PM2.5' AND s_eve IS NOT NULL THEN CASE WHEN s_eve > 180.0 THEN 1.0 ELSE 0.0 END END) AS v310_pm25_stn_frac_gt180_20_22,
            QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN s_22 END, 0.90) AS v310_pm25_stn_p90_22h,
            QUANTILE_CONT(CASE WHEN parameter_name='PM10' THEN s_22 END, 0.90) AS v310_pm10_stn_p90_22h,
            AVG(CASE WHEN parameter_name='PM10' AND s_eve IS NOT NULL THEN CASE WHEN s_eve > 300.0 THEN 1.0 ELSE 0.0 END END) AS v310_pm10_stn_frac_gt300_20_22,
            AVG(CASE WHEN parameter_name='PM10' AND s_eve IS NOT NULL THEN CASE WHEN s_eve > 350.0 THEN 1.0 ELSE 0.0 END END) AS v310_pm10_stn_frac_gt350_20_22,
            QUANTILE_CONT(CASE WHEN parameter_name='NO' THEN s_eve END, 0.90) AS v310_no_stn_p90_20_22
        FROM stn_e
        GROUP BY 1, 2
        """
    ).fetchdf()

    if own_con:
        con.close()
    if k_df.empty:
        return pd.DataFrame()

    out = k_df.merge(st_df, on=["City", "Date"], how="left")
    out["v310_no_over_no2_2022"] = out["v310_no_20_22"] / np.clip(out["_v310_no2_20_22_tmp"], 3.0, None)
    out["v310_no_eve_ramp"] = out["v310_no_20_22"] - out["v310_no_12_16"]
    out["v310_nox_eve_ramp"] = out["v310_nox_20_22"] - out["v310_nox_12_16"]
    out["v310_pm25_slope_accel"] = out["v310_pm25_slope_17_22"] - out["v310_pm25_slope_12_17"]
    out.drop(columns=["_v310_no2_20_22_tmp"], inplace=True)
    return out.sort_values(["City", "Date"]).reset_index(drop=True)


def enrich_with_v310_features(
    df_in: pd.DataFrame,
    df_noc: pd.DataFrame,
    ref_df: Optional[pd.DataFrame] = None,
    ref_cities: Sequence[str] = TARGET_CITIES,
) -> pd.DataFrame:
    """
    Merge nocturnal inversion chemistry + slopes + station tails + CAUSAL CAMS dust/AOD
    + 7d fire persistence + regional PM10 upwind dust transport (strictly <= 22:59 IST).
    """
    df = df_in.copy()
    n_cols = [c for c in df_noc.columns if c not in ("City", "Date")]
    drop_old = [c for c in n_cols if c in df.columns]
    if drop_old:
        df = df.drop(columns=drop_old)
    df = df.merge(df_noc, on=["City", "Date"], how="left").sort_values(["City", "Date"]).reset_index(drop=True)

    # Causal RH surge & evening inversion trapping interactions
    df["v310_gmet_rh_surge_eve"] = pd.to_numeric(df.get("v38_gmet_rh_20_22"), errors="coerce") - pd.to_numeric(df.get("v310_gmet_rh_12_16"), errors="coerce")
    df["v310_no_x_calm"] = pd.to_numeric(df.get("v310_no_20_22"), errors="coerce") * pd.to_numeric(df.get("v310_gmet_calm_frac_18_22"), errors="coerce")
    df["v310_pm25_slope_x_aqi"] = np.clip(pd.to_numeric(df.get("v310_pm25_slope_17_22"), errors="coerce"), -20.0, 50.0) * (
        pd.to_numeric(df.get("v38_aqi_20_22_exact"), errors="coerce").fillna(100.0) / 100.0
    )

    # Strictly causal 24h deltas on NO/NOx & Dust/AOD + Summer Dust-Storm signature!
    df["_dt"] = pd.to_datetime(df["Date"])
    prev_dt = df.groupby("City")["_dt"].shift(1)
    is_consec = (df["_dt"] - prev_dt).dt.days == 1
    for src_c, dst_c in [
        ("v310_no_20_22", "v310_no_2022_delta24"),
        ("v310_nox_20_22", "v310_nox_2022_delta24"),
        ("v310_benz_20_22", "v310_benz_2022_delta24"),
    ]:
        if src_c in df.columns:
            l1 = pd.to_numeric(df.groupby("City")[src_c].shift(1), errors="coerce")
            df[dst_c] = np.where(is_consec, (pd.to_numeric(df[src_c], errors="coerce") - l1).to_numpy(float), np.nan)

    # Causal CAMS Dust & AOD features (live Open-Meteo AQ serves dust & aerosol_optical_depth same-day!)
    d_mean = pd.to_numeric(df.get("cams_dust_mean"), errors="coerce")
    d_max = pd.to_numeric(df.get("cams_dust_max"), errors="coerce")
    aod_m = pd.to_numeric(df.get("cams_aod_mean"), errors="coerce")
    aod_x = pd.to_numeric(df.get("cams_aod_max"), errors="coerce")
    df["v310_cams_dust_mean"] = d_mean
    df["v310_cams_dust_max"] = d_max
    df["v310_cams_aod_mean"] = aod_m
    df["v310_cams_aod_max"] = aod_x
    df["v310_cams_dust_diff1"] = np.where(is_consec, (d_mean - df.groupby("City")["cams_dust_mean"].shift(1)).to_numpy(float), np.nan) if "cams_dust_mean" in df.columns else np.nan
    df["v310_cams_aod_diff1"] = np.where(is_consec, (aod_m - df.groupby("City")["cams_aod_mean"].shift(1)).to_numpy(float), np.nan) if "cams_aod_mean" in df.columns else np.nan
    df["v310_cams_dust_log"] = np.log1p(np.clip(d_max, 0.0, None))
    # Dust storm risk interaction: high CAMS dust * forecast wind speed (advection!) or PM10 surge
    fc_ws = pd.to_numeric(df.get("fc_t1_wind_mean"), errors="coerce").fillna(6.0)
    pm10_22 = pd.to_numeric(df.get("v38_pm10_00_22"), errors="coerce")
    df["v310_dust_storm_idx"] = np.log1p(np.clip(d_max, 0.0, None)) * np.clip(fc_ws, 2.0, 25.0) / 10.0
    df["v310_dust_plus_pm10_proxy"] = np.clip(d_mean, 0.0, None) * 0.5 + pm10_22.fillna(0.0)
    # Historical lagged CAMS dust/AOD (100% prior day, zero hour-23)
    df["v310_cams_dust_lag1"] = np.where(is_consec, df.groupby("City")["cams_dust_mean"].shift(1).to_numpy(float), np.nan) if "cams_dust_mean" in df.columns else np.nan
    df["v310_cams_aod_lag1"] = np.where(is_consec, df.groupby("City")["cams_aod_mean"].shift(1).to_numpy(float), np.nan) if "cams_aod_mean" in df.columns else np.nan
    # Fire 7d persistence (previously dropped in b38)
    df["v310_fire_upwind_roll7"] = pd.to_numeric(df.get("fire_upwind_frp_roll7"), errors="coerce")
    df["v310_fire_log_350"] = pd.to_numeric(df.get("fire_log_frp_350"), errors="coerce")
    # Interaction: Evening PM2.5 near 120 * forecast calm + winter/post-monsoon seasonality
    p25_2022 = pd.to_numeric(df.get("v38_pm25_20_22"), errors="coerce")
    ws_18 = pd.to_numeric(df.get("fc_t1_ws_18_23"), errors="coerce")
    ws_12 = pd.to_numeric(df.get("fc_t1_ws_12_17"), errors="coerce")
    df["v310_pm25_eve_over_fc_ws18"] = p25_2022 / np.maximum(ws_18, 0.8)
    df["v310_fc_ws_drop_x_pm25_22"] = p25_2022 * np.clip(ws_12 - ws_18, 0.0, 12.0) / 10.0

    # Upwind PM10 (dust storm transport) & NOx (urban plume) strictly <= 22h
    cities_ref = sorted(c for c in ref_cities if c in CITY_COORDS)
    dist_mat, bear_mat = _haversine_and_bearing_matrix(cities_ref)
    ref_idx = {c: i for i, c in enumerate(cities_ref)}
    src = ref_df if ref_df is not None else df
    all_dates = sorted(set(df["Date"].unique()) | set(src["Date"].unique()))
    d_idx = {d: i for i, d in enumerate(all_dates)}
    nd, nr = len(all_dates), len(cities_ref)
    g_pm10 = np.full((nd, nr), np.nan, dtype=float)
    g_no = np.full((nd, nr), np.nan, dtype=float)
    sub_s = src[src["City"].isin(ref_idx)]
    di = sub_s["Date"].map(d_idx).to_numpy()
    ci = sub_s["City"].map(ref_idx).to_numpy()
    if "v38_pm10_20_22" in sub_s.columns:
        g_pm10[di, ci] = pd.to_numeric(sub_s["v38_pm10_20_22"], errors="coerce").to_numpy()
    if "v310_no_20_22" in sub_s.columns:
        g_no[di, ci] = pd.to_numeric(sub_s["v310_no_20_22"], errors="coerce").to_numpy()

    own_coords = {
        str(r["City"]): (float(r["latitude"]), float(r["longitude"]))
        for _, r in df[["City", "latitude", "longitude"]].dropna().drop_duplicates("City").iterrows()
    }
    sp_up_pm10 = np.full(len(df), np.nan, dtype=float)
    sp_up_no = np.full(len(df), np.nan, dtype=float)
    for city, idxs in df.groupby("City").groups.items():
        ix = np.asarray(list(idxs))
        d_rows = np.array([d_idx[str(d)] for d in df.loc[ix, "Date"]], dtype=int)
        if city in ref_idx:
            si = ref_idx[city]
            dc, bc = dist_mat[si], bear_mat[si]
            is_self = np.arange(nr) == si
        else:
            lat, lon = own_coords.get(str(city), (28.6, 77.2))
            dc = np.array([math.hypot((lat - CITY_COORDS[rc]["lat"]) * 111.0, (lon - CITY_COORDS[rc]["lon"]) * 111.0 * math.cos(math.radians(lat))) for rc in cities_ref])
            bc = np.array([(math.degrees(math.atan2(math.sin(math.radians(CITY_COORDS[rc]["lon"] - lon)) * math.cos(math.radians(CITY_COORDS[rc]["lat"])), math.cos(math.radians(lat)) * math.sin(math.radians(CITY_COORDS[rc]["lat"])) - math.sin(math.radians(lat)) * math.cos(math.radians(CITY_COORDS[rc]["lat"])) * math.cos(math.radians(CITY_COORDS[rc]["lon"] - lon)))) + 360.0) % 360.0 for rc in cities_ref])
            is_self = dc < 1.0
        valid_r = (~is_self) & (dc <= 600.0)
        if not valid_r.any():
            continue
        wd_c = pd.to_numeric(df.loc[ix, "fc_t1_wind_dir"], errors="coerce").fillna(270.0).to_numpy()
        k_d = np.where(valid_r, np.exp(-dc / 220.0), 0.0)[None, :]
        k_u = k_d * (np.maximum(0.0, np.cos(np.deg2rad(wd_c[:, None] - bc[None, :]))) ** 2)

        def _wa(mat: np.ndarray) -> np.ndarray:
            ok = np.isfinite(mat) & (k_u > 1e-6)
            ws = np.where(ok, k_u, 0.0)
            den = ws.sum(axis=1)
            return np.where(den > 1e-6, np.where(ok, mat * ws, 0.0).sum(axis=1) / np.maximum(den, 1e-8), np.nan)

        sp_up_pm10[ix] = _wa(g_pm10[d_rows])
        sp_up_no[ix] = _wa(g_no[d_rows])

    df["v310_sp_upwind_pm10_20_22"] = sp_up_pm10
    df["v310_sp_upwind_no_20_22"] = sp_up_no
    df.drop(columns=["_dt"], inplace=True)
    return df


def build_and_cache_v310_nocturnal() -> None:
    t0 = time.time()
    con = duckdb.connect(":memory:")
    con.execute("PRAGMA threads=4;")

    if not (V310_NOCTURNAL_CACHE.exists() and V310_NOCTURNAL_CACHE.stat().st_size > 0):
        frames = []
        for yr in range(2015, 2027):
            if not sorted(MEAS_CACHE_DIR.glob(f"{yr}_*.parquet")):
                continue
            f_y = extract_v310_nocturnal_from_glob(str(MEAS_CACHE_DIR / f"{yr}_*.parquet"), TARGET_CITIES, con=con)
            if not f_y.empty:
                frames.append(f_y)
                print(f"  V3.10 nocturnal {yr}: {len(f_y):,} rows ({time.time()-t0:.1f}s)", flush=True)
        df_out = pd.concat(frames, ignore_index=True).drop_duplicates(["City", "Date"]).sort_values(["City", "Date"]).reset_index(drop=True)
        tmp = V310_NOCTURNAL_CACHE.with_suffix(".tmp.parquet")
        df_out.to_parquet(tmp, index=False)
        tmp.replace(V310_NOCTURNAL_CACHE)
        print(f"Saved {V310_NOCTURNAL_CACHE}: {len(df_out):,} rows x {df_out.shape[1]} cols in {time.time()-t0:.1f}s", flush=True)

    u12b_p = DATA_PROCESSED_DIR / "v38_unseen12b_nextday22_holdout.parquet"
    if u12b_p.exists() and not (V310_U12B_NOCTURNAL_CACHE.exists() and V310_U12B_NOCTURNAL_CACHE.stat().st_size > 0):
        import shutil
        from scripts.build_v37_unseen_holdout import UNSEEN12B_CITIES, _stream_xkdr_unseen12b

        tmp_meas = Path("/tmp/v310_unseen12b_meas")
        _stream_xkdr_unseen12b(tmp_meas, start_ym="2024_11")
        df_u = extract_v310_nocturnal_from_glob(str(tmp_meas / "*.parquet"), UNSEEN12B_CITIES, con=con)
        shutil.rmtree(tmp_meas, ignore_errors=True)
        if not df_u.empty:
            df_u = df_u.drop_duplicates(["City", "Date"]).sort_values(["City", "Date"]).reset_index(drop=True)
            tmp_u = V310_U12B_NOCTURNAL_CACHE.with_suffix(".tmp.parquet")
            df_u.to_parquet(tmp_u, index=False)
            tmp_u.replace(V310_U12B_NOCTURNAL_CACHE)
            print(f"Saved {V310_U12B_NOCTURNAL_CACHE}: {len(df_u):,} rows in {time.time()-t0:.1f}s", flush=True)

    con.close()


if __name__ == "__main__":
    build_and_cache_v310_nocturnal()
