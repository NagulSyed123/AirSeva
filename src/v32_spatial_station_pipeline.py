"""
AirSeva V3.2 Spatial Transport, Intra-City Station Quantiles & Station-Level Extraction Pipeline.

Builds cleanly from cached local XKDR Parquet shards (`152.47M` hourly CPCB rows) with zero external API calls:
1. Station-distribution intraday & daily quantiles per city (`p10, p25, p75, p90, max, IQR, hotspot fraction >120 ug/m3`).
2. Ground barometric pressure, wind direction, and local rainfall extras (`BP, WD, RF`).
3. Causal cross-city & upwind wind-advection transport features (`upwind_advected_aqi`, `upwind_minus_self_aqi`,
   `nbr_nearest_aqi`, `nbr_nearest_eve_aqi`, `nbr_idw_aqi_400`, `basin_mean_aqi`, `self_minus_basin_aqi`).
4. Station-level daily CPCB panel (`2021-2026`) across multi-station cities for bottom-up station vs city evaluation.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CITY_COORDS  # noqa: E402
from src.preprocessing import compute_cpcb_indian_aqi, map_risk_tier  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR, MEAS_CACHE_DIR, TARGET_CITIES  # noqa: E402

AIR_BASIN_MAP: Dict[str, int] = {
    # 0: IGP North-West (Winter Inversion & Stubble Transport)
    "Delhi": 0, "Gurugram": 0, "Chandigarh": 0, "Amritsar": 0, "Jaipur": 0,
    # 1: IGP Central & East
    "Lucknow": 1, "Patna": 1, "Kolkata": 1, "Jorapokhar": 1,
    # 2: Eastern Industrial & North-East
    "Talcher": 2, "Brajrajnagar": 2, "Guwahati": 2, "Aizawl": 2, "Shillong": 2,
    # 3: West & Central Arid/Coastal
    "Ahmedabad": 3, "Mumbai": 3, "Bhopal": 3,
    # 4: Peninsular & South Coastal
    "Hyderabad": 4, "Bengaluru": 4, "Chennai": 4, "Amaravati": 4, "Vijayawada": 4,
    "Visakhapatnam": 4, "Thiruvananthapuram": 4, "Coimbatore": 4, "Ernakulam": 4, "Kochi": 4,
}


def _haversine_and_bearing_matrix(cities: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Return pairwise distance (km) and forward bearing matrix (deg from North, i -> j)."""
    n = len(cities)
    dist = np.full((n, n), 1e9, dtype=float)
    bearing = np.zeros((n, n), dtype=float)
    R = 6371.0
    for i, c1 in enumerate(cities):
        lat1 = math.radians(float(CITY_COORDS[c1]["lat"]))
        lon1 = math.radians(float(CITY_COORDS[c1]["lon"]))
        for j, c2 in enumerate(cities):
            if i == j:
                continue
            lat2 = math.radians(float(CITY_COORDS[c2]["lat"]))
            lon2 = math.radians(float(CITY_COORDS[c2]["lon"]))
            dlat = lat2 - lat1
            dlon = lon2 - lon1
            a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
            dist[i, j] = 2.0 * R * math.asin(min(1.0, math.sqrt(a)))
            x = math.sin(dlon) * math.cos(lat2)
            y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
            brng = (math.degrees(math.atan2(x, y)) + 360.0) % 360.0
            bearing[i, j] = brng
    return dist, bearing


def extract_station_quantiles_and_extras(con: duckdb.DuckDBPyConnection) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Extract station-level spatial distributions & daily station panels cleanly via DuckDB."""
    t0 = time.time()
    city_filter = ", ".join(f"'{c}'" for c in TARGET_CITIES)
    q_frames = []
    wx_frames = []
    stn_daily_frames = []

    for yr in range(2015, 2027):
        yr_files = sorted(MEAS_CACHE_DIR.glob(f"{yr}_*.parquet"))
        if not yr_files:
            continue
        in_glob = str(MEAS_CACHE_DIR / f"{yr}_*.parquet")

        # 1. Per-station daily & evening (20-23h) PM2.5 / PM10, then summarize cross-station spread per city-day
        df_st = con.execute(
            f"""
            WITH stn_day AS (
                SELECT
                    city_name,
                    station_id,
                    CAST(collected_at_ist AS DATE)::VARCHAR AS Date,
                    parameter_name,
                    AVG(value) AS stn_day_mean,
                    AVG(CASE WHEN EXTRACT(HOUR FROM collected_at_ist) >= 20 THEN value ELSE NULL END) AS stn_eve_mean,
                    COUNT(*) AS n_hrs
                FROM read_parquet('{in_glob}')
                WHERE source = 'cpcb_caaqm'
                  AND city_name IN ({city_filter})
                  AND parameter_name IN ('PM2.5', 'PM10', 'NO2', 'CO', 'Ozone')
                  AND (
                    (parameter_name = 'PM2.5' AND value BETWEEN 0 AND 2500)
                    OR (parameter_name = 'PM10' AND value BETWEEN 0 AND 3500)
                    OR (parameter_name = 'NO2' AND value BETWEEN 0 AND 1500)
                    OR (parameter_name = 'CO' AND value BETWEEN 0 AND 100)
                    OR (parameter_name = 'Ozone' AND value BETWEEN 0 AND 1000)
                  )
                GROUP BY city_name, station_id, Date, parameter_name
                HAVING COUNT(*) >= 12
            )
            SELECT
                city_name AS City,
                Date,
                QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN stn_day_mean ELSE NULL END, 0.10) AS PM25_stn_p10,
                QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN stn_day_mean ELSE NULL END, 0.25) AS PM25_stn_p25,
                QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN stn_day_mean ELSE NULL END, 0.75) AS PM25_stn_p75,
                QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN stn_day_mean ELSE NULL END, 0.90) AS PM25_stn_p90,
                MAX(CASE WHEN parameter_name='PM2.5' THEN stn_day_mean ELSE NULL END) AS PM25_stn_max,
                AVG(CASE WHEN parameter_name='PM2.5' THEN CASE WHEN stn_day_mean > 120.0 THEN 1.0 ELSE 0.0 END ELSE NULL END) AS PM25_stn_frac_gt120,
                QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN stn_eve_mean ELSE NULL END, 0.90) AS PM25_eve_stn_p90,
                QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN stn_eve_mean ELSE NULL END, 0.10) AS PM25_eve_stn_p10,
                AVG(CASE WHEN parameter_name='PM2.5' AND stn_eve_mean IS NOT NULL THEN CASE WHEN stn_eve_mean > 120.0 THEN 1.0 ELSE 0.0 END ELSE NULL END) AS PM25_eve_stn_frac_gt120,
                QUANTILE_CONT(CASE WHEN parameter_name='PM10' THEN stn_day_mean ELSE NULL END, 0.10) AS PM10_stn_p10,
                QUANTILE_CONT(CASE WHEN parameter_name='PM10' THEN stn_day_mean ELSE NULL END, 0.90) AS PM10_stn_p90,
                QUANTILE_CONT(CASE WHEN parameter_name='PM10' THEN stn_eve_mean ELSE NULL END, 0.90) AS PM10_eve_stn_p90,
                AVG(CASE WHEN parameter_name='PM10' THEN CASE WHEN stn_day_mean > 250.0 THEN 1.0 ELSE 0.0 END ELSE NULL END) AS PM10_stn_frac_gt250
            FROM stn_day
            GROUP BY city_name, Date
            """
        ).fetchdf()
        q_frames.append(df_st)

        # 2. Ground extra meteorology (BP, RF/TOT-RF, WD)
        df_ex = con.execute(
            f"""
            SELECT
                city_name AS City,
                CAST(collected_at_ist AS DATE)::VARCHAR AS Date,
                MEDIAN(CASE WHEN parameter_name = 'BP' AND value BETWEEN 500 AND 1100 THEN value ELSE NULL END) AS gmet_bp_mean,
                SUM(CASE WHEN parameter_name IN ('RF', 'TOT-RF') AND value BETWEEN 0 AND 500 THEN value ELSE 0.0 END) AS gmet_rf_raw,
                MEDIAN(CASE WHEN parameter_name = 'WD' AND value BETWEEN 0 AND 360 THEN COS(RADIANS(value)) ELSE NULL END) AS gmet_wd_cos,
                MEDIAN(CASE WHEN parameter_name = 'WD' AND value BETWEEN 0 AND 360 THEN SIN(RADIANS(value)) ELSE NULL END) AS gmet_wd_sin
            FROM read_parquet('{in_glob}')
            WHERE source = 'cpcb_caaqm'
              AND city_name IN ({city_filter})
              AND parameter_name IN ('BP', 'RF', 'TOT-RF', 'WD')
            GROUP BY city_name, Date
            """
        ).fetchdf()
        wx_frames.append(df_ex)

        # 3. Individual station daily table for 2021-2026 (Requirement #4: Station-Level Forecasting Experiment)
        if yr >= 2021:
            df_sd = con.execute(
                f"""
                SELECT
                    city_name AS City,
                    station_id,
                    ANY_VALUE(station_name) AS station_name,
                    CAST(collected_at_ist AS DATE)::VARCHAR AS Date,
                    MEDIAN(CASE WHEN parameter_name='PM2.5' AND value BETWEEN 0 AND 2500 THEN value ELSE NULL END) AS stn_PM25,
                    MEDIAN(CASE WHEN parameter_name='PM10' AND value BETWEEN 0 AND 3500 THEN value ELSE NULL END) AS stn_PM10,
                    MEDIAN(CASE WHEN parameter_name='NO2' AND value BETWEEN 0 AND 1500 THEN value ELSE NULL END) AS stn_NO2,
                    MEDIAN(CASE WHEN parameter_name='SO2' AND value BETWEEN 0 AND 2000 THEN value ELSE NULL END) AS stn_SO2,
                    MEDIAN(CASE WHEN parameter_name='CO' AND value BETWEEN 0 AND 100 THEN value ELSE NULL END) AS stn_CO,
                    MEDIAN(CASE WHEN parameter_name='Ozone' AND value BETWEEN 0 AND 1000 THEN value ELSE NULL END) AS stn_O3,
                    MEDIAN(CASE WHEN parameter_name='PM2.5' AND EXTRACT(HOUR FROM collected_at_ist) >= 20 AND value BETWEEN 0 AND 2500 THEN value ELSE NULL END) AS stn_PM25_eve,
                    MEDIAN(CASE WHEN parameter_name='PM2.5' AND EXTRACT(HOUR FROM collected_at_ist) >= 22 AND value BETWEEN 0 AND 2500 THEN value ELSE NULL END) AS stn_PM25_l2h,
                    MEDIAN(CASE WHEN parameter_name='PM10' AND EXTRACT(HOUR FROM collected_at_ist) >= 20 AND value BETWEEN 0 AND 3500 THEN value ELSE NULL END) AS stn_PM10_eve
                FROM read_parquet('{in_glob}')
                WHERE source = 'cpcb_caaqm'
                  AND city_name IN ('Delhi', 'Mumbai', 'Patna', 'Lucknow', 'Jaipur', 'Kolkata', 'Gurugram', 'Chandigarh', 'Guwahati')
                  AND parameter_name IN ('PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'Ozone')
                GROUP BY city_name, station_id, Date
                """
            ).fetchdf()
            stn_daily_frames.append(df_sd)

    df_quant = pd.concat(q_frames, ignore_index=True).drop_duplicates(["City", "Date"])
    df_quant["PM25_stn_iqr"] = df_quant["PM25_stn_p75"] - df_quant["PM25_stn_p25"]
    df_quant["PM25_eve_stn_iqr"] = df_quant["PM25_eve_stn_p90"] - df_quant["PM25_eve_stn_p10"]
    df_quant["PM10_stn_iqr"] = df_quant["PM10_stn_p90"] - df_quant["PM10_stn_p10"]

    df_extra = pd.concat(wx_frames, ignore_index=True).drop_duplicates(["City", "Date"])
    df_quant = df_quant.merge(df_extra, on=["City", "Date"], how="outer")

    df_stn_all = pd.concat(stn_daily_frames, ignore_index=True) if stn_daily_frames else pd.DataFrame()
    print(f"Extracted station quantiles ({len(df_quant):,} city-days) & 2021-2026 station panel ({len(df_stn_all):,} stn-days) in {time.time()-t0:.1f}s")
    return df_quant, df_stn_all


def build_causal_spatial_transport(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly Day-t causal regional/upwind advection and neighbor pollution transport features."""
    t0 = time.time()
    cities = sorted(CITY_COORDS.keys())
    c_to_idx = {c: i for i, c in enumerate(cities)}
    n_c = len(cities)
    dist_km, bearing_deg = _haversine_and_bearing_matrix(cities)

    dates = sorted(df["Date"].dropna().unique())
    n_d = len(dates)
    d_to_idx = {d: k for k, d in enumerate(dates)}

    # Pivot core Day-t state arrays [n_d, n_c] strictly from Day-t observations!
    grid_aqi = np.full((n_d, n_c), np.nan, dtype=float)
    grid_eve = np.full((n_d, n_c), np.nan, dtype=float)
    grid_l2h = np.full((n_d, n_c), np.nan, dtype=float)
    grid_diff1 = np.full((n_d, n_c), np.nan, dtype=float)
    grid_wd = np.full((n_d, n_c), np.nan, dtype=float)
    grid_ws = np.full((n_d, n_c), np.nan, dtype=float)
    grid_fc_wd = np.full((n_d, n_c), np.nan, dtype=float)
    grid_press = np.full((n_d, n_c), np.nan, dtype=float)

    di = df["Date"].map(d_to_idx).to_numpy()
    ci = df["City"].map(c_to_idx).to_numpy()
    grid_aqi[di, ci] = pd.to_numeric(df["AQI"], errors="coerce").to_numpy()
    grid_eve[di, ci] = pd.to_numeric(df["AQI_evening_20_23"], errors="coerce").to_numpy()
    grid_l2h[di, ci] = pd.to_numeric(df["PM2.5_last2h_22_23"], errors="coerce").to_numpy()
    grid_diff1[di, ci] = pd.to_numeric(df["AQI_diff_1d"], errors="coerce").to_numpy()
    grid_wd[di, ci] = pd.to_numeric(df["wind_direction_10m_dominant"], errors="coerce").to_numpy()
    grid_ws[di, ci] = pd.to_numeric(df["wind_speed_10m_mean"], errors="coerce").to_numpy()
    if "fc_t1_wind_dir" in df.columns:
        grid_fc_wd[di, ci] = pd.to_numeric(df["fc_t1_wind_dir"], errors="coerce").to_numpy()
    grid_press[di, ci] = pd.to_numeric(df["surface_pressure_mean"], errors="coerce").to_numpy()

    # Precompute isotropic inverse-distance kernels (cutoff 650km and 300km, diagonal=0)
    w_idw_650 = np.where((dist_km > 1.0) & (dist_km <= 650.0), 1.0 / np.maximum(dist_km, 25.0), 0.0)
    w_near_300 = np.where((dist_km > 1.0) & (dist_km <= 300.0), 1.0 / np.maximum(dist_km, 25.0), 0.0)
    exp_k350 = np.where((dist_km > 1.0) & (dist_km <= 900.0), np.exp(-dist_km / 350.0), 0.0)

    basin_ids = np.array([AIR_BASIN_MAP.get(c, 4) for c in cities])
    same_basin = (basin_ids[:, None] == basin_ids[None, :]) & (np.arange(n_c)[:, None] != np.arange(n_c)[None, :])
    delhi_idx = c_to_idx.get("Delhi", 10)
    igp_nw_mask = np.isin(cities, ["Delhi", "Gurugram", "Chandigarh", "Amritsar", "Jaipur"])

    def _wavg(vals: np.ndarray, weights: np.ndarray) -> np.ndarray:
        valid = ~np.isnan(vals)
        w_eff = weights * valid
        den = w_eff.sum(axis=-1)
        num = np.nansum(np.where(valid, vals, 0.0) * w_eff, axis=-1)
        return np.where(den > 1e-8, num / np.maximum(den, 1e-8), np.nan)

    # Vectorized over dates x target city i!
    nbr_idw_aqi = _wavg(grid_aqi[:, None, :], w_idw_650[None, :, :])
    nbr_idw_eve = _wavg(grid_eve[:, None, :], w_idw_650[None, :, :])
    nbr_idw_diff1 = _wavg(grid_diff1[:, None, :], w_idw_650[None, :, :])

    # Basin average excluding self
    basin_aqi = _wavg(grid_aqi[:, None, :], same_basin[None, :, :].astype(float))
    basin_eve = _wavg(grid_eve[:, None, :], same_basin[None, :, :].astype(float))
    is_gt250 = np.where(np.isnan(grid_aqi), np.nan, (grid_aqi > 250.0).astype(float))
    basin_gt250_frac = _wavg(is_gt250[:, None, :], same_basin[None, :, :].astype(float))

    # Nearest valid neighbor AQI, max neighbor inside 300km, and Delhi reference (Gaussian decay)
    near_aqi = np.full((n_d, n_c), np.nan)
    near_eve = np.full((n_d, n_c), np.nan)
    near_diff1 = np.full((n_d, n_c), np.nan)
    max_300_aqi = np.full((n_d, n_c), np.nan)
    upwind_aqi = np.full((n_d, n_c), np.nan)
    upwind_eve = np.full((n_d, n_c), np.nan)
    upwind_press_grad = np.full((n_d, n_c), np.nan)

    # Sort neighbor indices once for each city i
    order_nbr = [np.argsort(dist_km[i]) for i in range(n_c)]
    for i in range(n_c):
        nbrs_all = [j for j in order_nbr[i] if j != i]
        nbrs_300 = [j for j in nbrs_all if dist_km[i, j] <= 300.0]

        # Nearest available neighbor on each day
        sub_aq = grid_aqi[:, nbrs_all]
        valid_mask = ~np.isnan(sub_aq)
        has_any = valid_mask.any(axis=1)
        first_col = np.argmax(valid_mask, axis=1)
        rows = np.arange(n_d)
        nn_idx = np.array(nbrs_all)[first_col]
        near_aqi[has_any, i] = grid_aqi[rows[has_any], nn_idx[has_any]]
        near_eve[has_any, i] = grid_eve[rows[has_any], nn_idx[has_any]]
        near_diff1[has_any, i] = grid_diff1[rows[has_any], nn_idx[has_any]]

        if nbrs_300:
            sub3 = grid_aqi[:, nbrs_300]
            all_nan = np.isnan(sub3).all(axis=1)
            max_300_aqi[~all_nan, i] = np.nanmax(sub3[~all_nan], axis=1)

        # Upwind Advection strictly aligned with Day t wind direction (prefer NWP t+1 wind dir if available else Day t wind dir)
        wd_eff = np.where(~np.isnan(grid_fc_wd[:, i]), grid_fc_wd[:, i], grid_wd[:, i])
        # Cosine similarity between incoming wind direction (deg from N) and bearing from city i to source city j
        ang_diff_rad = np.deg2rad(wd_eff[:, None] - bearing_deg[i][None, :])
        cos_pos = np.maximum(0.0, np.cos(ang_diff_rad)) ** 2
        w_up = cos_pos * exp_k350[i][None, :]
        upwind_aqi[:, i] = _wavg(grid_aqi, w_up)
        upwind_eve[:, i] = _wavg(grid_eve, w_up)
        p_up = _wavg(grid_press, w_up)
        upwind_press_grad[:, i] = p_up - grid_press[:, i]

    # Map back onto DataFrame exact (di, ci) indices cleanly
    out_cols = pd.DataFrame(
        {
            "sp_basin_id": basin_ids[ci].astype(float),
            "sp_nbr_idw_aqi": nbr_idw_aqi[di, ci],
            "sp_nbr_idw_eve": nbr_idw_eve[di, ci],
            "sp_nbr_idw_diff1": nbr_idw_diff1[di, ci],
            "sp_basin_mean_aqi": basin_aqi[di, ci],
            "sp_basin_mean_eve": basin_eve[di, ci],
            "sp_basin_gt250_frac": basin_gt250_frac[di, ci],
            "sp_near_aqi": near_aqi[di, ci],
            "sp_near_eve": near_eve[di, ci],
            "sp_near_diff1": near_diff1[di, ci],
            "sp_max_300_aqi": max_300_aqi[di, ci],
            "sp_upwind_aqi": upwind_aqi[di, ci],
            "sp_upwind_eve": upwind_eve[di, ci],
            "sp_upwind_press_grad": upwind_press_grad[di, ci],
            "sp_delhi_aqi": grid_aqi[di, delhi_idx],
            "sp_delhi_eve": grid_eve[di, delhi_idx],
            "sp_delhi_diff1": grid_diff1[di, delhi_idx],
        },
        index=df.index,
    )
    self_aqi = pd.to_numeric(df["AQI"], errors="coerce")
    self_eve = pd.to_numeric(df["AQI_evening_20_23"], errors="coerce")
    out_cols["sp_upwind_minus_self_aqi"] = out_cols["sp_upwind_aqi"] - self_aqi
    out_cols["sp_upwind_minus_self_eve"] = out_cols["sp_upwind_eve"] - self_eve
    out_cols["sp_near_minus_self_aqi"] = out_cols["sp_near_aqi"] - self_aqi
    out_cols["sp_near_minus_self_eve"] = out_cols["sp_near_eve"] - self_eve
    out_cols["sp_basin_minus_self_aqi"] = out_cols["sp_basin_mean_aqi"] - self_aqi
    # Zero out Delhi self leakage cleanly? Note when City == Delhi, sp_delhi_aqi == self_AQI, sp_delhi_minus_self = 0.0 (causal!)
    out_cols["sp_delhi_minus_self_aqi"] = out_cols["sp_delhi_aqi"] - self_aqi
    out_cols["sp_delhi_minus_self_eve"] = out_cols["sp_delhi_eve"] - self_eve
    print(f"Built causal cross-city advection & spatial transport features ({out_cols.shape[1]} cols) in {time.time()-t0:.1f}s")
    return out_cols


def build_v32_datasets() -> Dict[str, Any]:
    con = duckdb.connect()
    df_quant, df_stn_all = extract_station_quantiles_and_extras(con)
    df_quant.to_parquet(DATA_PROCESSED_DIR / "v32_station_quantiles_2015_2026.parquet", index=False)
    if not df_stn_all.empty:
        df_stn_all.to_parquet(DATA_PROCESSED_DIR / "v32_station_level_2021_2026.parquet", index=False)

    df_sup = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v3_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)
    # Merge station quantiles & extra ground meteorology onto supervised frame
    df_v32 = df_sup.merge(df_quant, on=["City", "Date"], how="left")
    # Fill station quantile spreads cleanly with daily median & skewness indicators
    pm25 = pd.to_numeric(df_v32["PM2.5"], errors="coerce")
    pm25_eve = pd.to_numeric(df_v32["PM2.5_evening_20_23"], errors="coerce")
    df_v32["PM25_stn_p90_minus_med"] = pd.to_numeric(df_v32["PM25_stn_p90"], errors="coerce") - pm25
    df_v32["PM25_stn_med_minus_p10"] = pm25 - pd.to_numeric(df_v32["PM25_stn_p10"], errors="coerce")
    df_v32["PM25_eve_stn_p90_minus_med"] = pd.to_numeric(df_v32["PM25_eve_stn_p90"], errors="coerce") - pm25_eve
    df_v32["PM25_eve_stn_p90_ratio"] = pd.to_numeric(df_v32["PM25_eve_stn_p90"], errors="coerce") / np.clip(pm25, 5.0, None)

    # Fill missing daily ground wind/rain extras & compute lagged meteorological transport
    df_v32 = df_v32.sort_values(["City", "Date"]).reset_index(drop=True)
    for gcol in ["PM25_stn_p90", "PM25_eve_stn_p90", "PM25_stn_frac_gt120", "PM25_eve_stn_frac_gt120"]:
        s = pd.to_numeric(df_v32[gcol], errors="coerce")
        df_v32[f"{gcol}_diff1"] = s - df_v32.groupby("City")[gcol].shift(1)

    bp_s = pd.to_numeric(df_v32["gmet_bp_mean"], errors="coerce")
    df_v32["gmet_bp_diff_1d"] = bp_s - df_v32.groupby("City")["gmet_bp_mean"].shift(1)

    # Sort back by Date, City & add Causal Cross-City Spatial / Wind Advection Features
    df_v32 = df_v32.sort_values(["Date", "City"]).reset_index(drop=True)
    sp_df = build_causal_spatial_transport(df_v32)
    df_v32 = pd.concat([df_v32, sp_df], axis=1)

    # Multi-day spatial momentum strictly <= Day t
    df_v32 = df_v32.sort_values(["City", "Date"]).reset_index(drop=True)
    for spc in ["sp_upwind_aqi", "sp_near_aqi", "sp_delhi_aqi"]:
        df_v32[f"{spc}_lag1"] = df_v32.groupby("City")[spc].shift(1)
        df_v32[f"{spc}_trend1"] = df_v32[spc] - df_v32[f"{spc}_lag1"]
    df_v32 = df_v32.sort_values(["Date", "City"]).reset_index(drop=True)

    out_pq = DATA_PROCESSED_DIR / "airseva_v32_supervised.parquet"
    tmp_pq = out_pq.with_suffix(".tmp.parquet")
    df_v32.to_parquet(tmp_pq, index=False)
    tmp_pq.replace(out_pq)
    print(f"Saved {out_pq} ({df_v32.shape[0]:,} rows x {df_v32.shape[1]} cols)")
    return {"rows": int(len(df_v32)), "cols": int(df_v32.shape[1]), "station_rows": int(len(df_stn_all))}


if __name__ == "__main__":
    build_v32_datasets()
