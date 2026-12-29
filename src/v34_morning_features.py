"""
AirSeva V3.4 — Enhanced 06:00 IST Overnight Trajectory, Spatial Spillover, Daytime NWP Dispersion,
and Operational SILAM CTM Benchmark Panel Builder.

Strict causality guarantee:
  - Every `morn_*` and `sp_morn_*` feature for row `(Date = t, Target_Date_h1 = t+1)` is computed
    exclusively from XKDR CPCB CAAQM hourly records at `00:00..05:59 IST` on calendar date `t+1`.
    Hours >= 06:00 IST on `t+1` are NEVER read for predictors.
  - Every `fc_t1_*` daytime extreme & solar dispersion feature is taken from archived Open-Meteo
    `historical-forecast-api` NWP forecasts for `Target_Date_h1 = t+1` (`2022-2026`, NaN prior to 2022).
  - Every `silam_*` CTM feature for `Target_Date_h1 = d` is taken strictly from the prior-day
    `RUN_{d-1}T00:00:00Z` FMI SILAM Global CTM run (`t+1` forecast).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List

import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CITY_COORDS  # noqa: E402
from src.preprocessing import compute_cpcb_indian_aqi  # noqa: E402
from src.v32_spatial_station_pipeline import AIR_BASIN_MAP, _haversine_and_bearing_matrix  # noqa: E402
from src.v3_weather_pipeline import WX_CACHE_DIR  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR, MEAS_CACHE_DIR, TARGET_CITIES  # noqa: E402

V34_MORN_CACHE = DATA_PROCESSED_DIR / "v34_overnight_trajectory_00_05_ist.parquet"


def extract_v34_overnight_trajectory() -> pd.DataFrame:
    """Extract hourly overnight trajectory (00–01h, 04–05h, exact 05h IST) & station count via DuckDB."""
    t0 = time.time()
    con = duckdb.connect()
    city_filter = ", ".join(f"'{c}'" for c in TARGET_CITIES)
    frames: List[pd.DataFrame] = []

    for yr in range(2015, 2027):
        yr_files = sorted(MEAS_CACHE_DIR.glob(f"{yr}_*.parquet"))
        if not yr_files:
            continue
        in_glob = str(MEAS_CACHE_DIR / f"{yr}_*.parquet")
        df_y = con.execute(
            f"""
            SELECT
                city_name AS City,
                CAST(collected_at_ist AS DATE)::VARCHAR AS Date,
                MEDIAN(CASE WHEN parameter_name='PM2.5' AND EXTRACT(HOUR FROM collected_at_ist) = 5 AND value BETWEEN 0 AND 2500 THEN value END) AS morn_PM25_05h,
                MEDIAN(CASE WHEN parameter_name='PM2.5' AND EXTRACT(HOUR FROM collected_at_ist) IN (0,1) AND value BETWEEN 0 AND 2500 THEN value END) AS morn_PM25_00_01,
                MEDIAN(CASE WHEN parameter_name='PM2.5' AND EXTRACT(HOUR FROM collected_at_ist) IN (4,5) AND value BETWEEN 0 AND 2500 THEN value END) AS morn_PM25_04_05_v34,
                MEDIAN(CASE WHEN parameter_name='PM10'  AND EXTRACT(HOUR FROM collected_at_ist) = 5 AND value BETWEEN 0 AND 3500 THEN value END) AS morn_PM10_05h,
                MEDIAN(CASE WHEN parameter_name='PM10'  AND EXTRACT(HOUR FROM collected_at_ist) IN (0,1) AND value BETWEEN 0 AND 3500 THEN value END) AS morn_PM10_00_01,
                MEDIAN(CASE WHEN parameter_name='PM10'  AND EXTRACT(HOUR FROM collected_at_ist) IN (4,5) AND value BETWEEN 0 AND 3500 THEN value END) AS morn_PM10_04_05_v34,
                MEDIAN(CASE WHEN parameter_name='NO2'   AND EXTRACT(HOUR FROM collected_at_ist) IN (4,5) AND value BETWEEN 0 AND 1500 THEN value END) AS morn_NO2_04_05,
                MEDIAN(CASE WHEN parameter_name='NO2'   AND EXTRACT(HOUR FROM collected_at_ist) IN (0,1) AND value BETWEEN 0 AND 1500 THEN value END) AS morn_NO2_00_01,
                MEDIAN(CASE WHEN parameter_name='CO'    AND EXTRACT(HOUR FROM collected_at_ist) IN (4,5) AND value BETWEEN 0 AND 100  THEN value END) AS morn_CO_04_05,
                MEDIAN(CASE WHEN parameter_name='CO'    AND EXTRACT(HOUR FROM collected_at_ist) IN (0,1) AND value BETWEEN 0 AND 100  THEN value END) AS morn_CO_00_01,
                MEDIAN(CASE WHEN parameter_name='Ozone' AND EXTRACT(HOUR FROM collected_at_ist) IN (4,5) AND value BETWEEN 0 AND 1000 THEN value END) AS morn_O3_04_05,
                MEDIAN(CASE WHEN parameter_name='WS'    AND EXTRACT(HOUR FROM collected_at_ist) = 5 AND value BETWEEN 0 AND 50   THEN value END) AS morn_WS_05h,
                MEDIAN(CASE WHEN parameter_name='WS'    AND EXTRACT(HOUR FROM collected_at_ist) IN (0,1) AND value BETWEEN 0 AND 50   THEN value END) AS morn_WS_00_01,
                MEDIAN(CASE WHEN parameter_name='WS'    AND EXTRACT(HOUR FROM collected_at_ist) IN (4,5) AND value BETWEEN 0 AND 50   THEN value END) AS morn_WS_04_05_v34,
                MEDIAN(CASE WHEN parameter_name='RH'    AND EXTRACT(HOUR FROM collected_at_ist) IN (4,5) AND value BETWEEN 0 AND 100  THEN value END) AS morn_RH_04_05,
                MEDIAN(CASE WHEN parameter_name='RH'    AND EXTRACT(HOUR FROM collected_at_ist) IN (0,1) AND value BETWEEN 0 AND 100  THEN value END) AS morn_RH_00_01,
                MEDIAN(CASE WHEN parameter_name='AT'    AND EXTRACT(HOUR FROM collected_at_ist) IN (4,5) AND value BETWEEN -10 AND 55  THEN value END) AS morn_AT_04_05,
                COUNT(DISTINCT CASE WHEN parameter_name='PM2.5' AND value BETWEEN 0 AND 2500 THEN station_id END)::DOUBLE AS morn_active_stns_00_05
            FROM read_parquet('{in_glob}')
            WHERE source = 'cpcb_caaqm'
              AND city_name IN ({city_filter})
              AND EXTRACT(HOUR FROM collected_at_ist) BETWEEN 0 AND 5
              AND parameter_name IN ('PM2.5','PM10','NO2','CO','Ozone','WS','RH','AT')
            GROUP BY city_name, Date
            """
        ).fetchdf()
        frames.append(df_y)

    df = pd.concat(frames, ignore_index=True).drop_duplicates(["City", "Date"]).sort_values(["City", "Date"]).reset_index(drop=True)

    # Compute exact CPCB-formula instantaneous overnight AQIs for 05h, 00-01h, and 04-05h
    def _calc_aqi_series(pm25_c: str, pm10_c: str, no2_c: str, co_c: str, o3_c: str | None) -> np.ndarray:
        vals = np.full(len(df), np.nan, dtype=float)
        p25 = pd.to_numeric(df[pm25_c], errors="coerce").to_numpy()
        p10 = pd.to_numeric(df[pm10_c], errors="coerce").to_numpy()
        no2 = pd.to_numeric(df[no2_c], errors="coerce").to_numpy()
        co = pd.to_numeric(df[co_c], errors="coerce").to_numpy()
        o3 = pd.to_numeric(df[o3_c], errors="coerce").to_numpy() if o3_c else np.full(len(df), np.nan)
        for i in range(len(df)):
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
                res = compute_cpcb_indian_aqi(conc, enforce_minimum_rule=False)
                if res["aqi"] is not None:
                    vals[i] = float(res["aqi"])
        return vals

    df["morn_AQI_05h"] = _calc_aqi_series("morn_PM25_05h", "morn_PM10_05h", "morn_NO2_04_05", "morn_CO_04_05", "morn_O3_04_05")
    df["morn_AQI_00_01"] = _calc_aqi_series("morn_PM25_00_01", "morn_PM10_00_01", "morn_NO2_00_01", "morn_CO_00_01", None)
    df["morn_AQI_04_05_v34"] = _calc_aqi_series("morn_PM25_04_05_v34", "morn_PM10_04_05_v34", "morn_NO2_04_05", "morn_CO_04_05", "morn_O3_04_05")

    df["morn_PM25_slope"] = df["morn_PM25_04_05_v34"] - df["morn_PM25_00_01"]
    df["morn_PM10_slope"] = df["morn_PM10_04_05_v34"] - df["morn_PM10_00_01"]
    df["morn_aqi_slope"] = df["morn_AQI_04_05_v34"] - df["morn_AQI_00_01"]
    df["morn_pm25_05_vs_0405"] = df["morn_PM25_05h"] - df["morn_PM25_04_05_v34"]
    df["morn_WS_slope"] = df["morn_WS_04_05_v34"] - df["morn_WS_00_01"]
    df["morn_RH_slope"] = df["morn_RH_04_05"] - df["morn_RH_00_01"]

    df = df.drop(columns=["morn_PM25_04_05_v34", "morn_PM10_04_05_v34", "morn_WS_04_05_v34", "morn_NO2_00_01", "morn_CO_00_01"])
    tmp = V34_MORN_CACHE.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(V34_MORN_CACHE)
    print(f"Extracted V3.4 overnight trajectory ({len(df):,} city-mornings, {df.shape[1]} cols) in {time.time()-t0:.1f}s -> {V34_MORN_CACHE}", flush=True)
    return df


def compute_overnight_spatial_spillover(df_sup: pd.DataFrame) -> pd.DataFrame:
    """
    Compute cross-city upwind/basin overnight (04-05h IST on `Target_Date_h1`) AQI spillover
    aligned strictly using `fc_t1_wind_dir` (NWP) or `wind_direction_10m_dominant`.
    """
    t0 = time.time()
    cities = sorted(CITY_COORDS.keys())
    c_to_idx = {c: i for i, c in enumerate(cities)}
    n_c = len(cities)
    dist_km, bearing_deg = _haversine_and_bearing_matrix(cities)

    dates = sorted(df_sup["Target_Date_h1"].dropna().unique())
    d_to_idx = {d: k for k, d in enumerate(dates)}
    n_d = len(dates)

    grid_morn = np.full((n_d, n_c), np.nan, dtype=float)
    grid_slope = np.full((n_d, n_c), np.nan, dtype=float)
    grid_wd = np.full((n_d, n_c), np.nan, dtype=float)

    di = df_sup["Target_Date_h1"].map(d_to_idx).to_numpy()
    ci = df_sup["City"].map(c_to_idx).to_numpy()
    morn_ref = np.where(df_sup["morn_AQI_04_05_v34"].notna(), df_sup["morn_AQI_04_05_v34"], df_sup["morn_AQI_04_05"])
    grid_morn[di, ci] = morn_ref
    grid_slope[di, ci] = pd.to_numeric(df_sup["morn_aqi_slope"], errors="coerce").to_numpy()
    wd_s = df_sup["fc_t1_wind_dir"].combine_first(df_sup["wind_direction_10m_dominant"]) if "fc_t1_wind_dir" in df_sup.columns else df_sup["wind_direction_10m_dominant"]
    grid_wd[di, ci] = pd.to_numeric(wd_s, errors="coerce").to_numpy()

    exp_k350 = np.where((dist_km > 1.0) & (dist_km <= 900.0), np.exp(-dist_km / 350.0), 0.0)
    basin_ids = np.array([AIR_BASIN_MAP.get(c, 4) for c in cities])
    same_basin = (basin_ids[:, None] == basin_ids[None, :]) & (np.arange(n_c)[:, None] != np.arange(n_c)[None, :])
    delhi_idx = c_to_idx.get("Delhi", 10)

    def _wavg(vals: np.ndarray, weights: np.ndarray) -> np.ndarray:
        valid = ~np.isnan(vals)
        w_eff = weights * valid
        den = w_eff.sum(axis=-1)
        num = np.nansum(np.where(valid, vals, 0.0) * w_eff, axis=-1)
        return np.where(den > 1e-8, num / np.maximum(den, 1e-8), np.nan)

    basin_morn = _wavg(grid_morn[:, None, :], same_basin[None, :, :].astype(float))
    upwind_morn = np.full((n_d, n_c), np.nan, dtype=float)
    upwind_slope = np.full((n_d, n_c), np.nan, dtype=float)
    max300_morn = np.full((n_d, n_c), np.nan, dtype=float)

    order_nbr = [np.argsort(dist_km[i]) for i in range(n_c)]
    for i in range(n_c):
        nbrs_300 = [j for j in order_nbr[i] if j != i and dist_km[i, j] <= 300.0]
        if nbrs_300:
            sub3 = grid_morn[:, nbrs_300]
            all_nan = np.isnan(sub3).all(axis=1)
            max300_morn[~all_nan, i] = np.nanmax(sub3[~all_nan], axis=1)

        ang_diff_rad = np.deg2rad(grid_wd[:, i : i + 1] - bearing_deg[i][None, :])
        cos_pos = np.maximum(0.0, np.cos(ang_diff_rad)) ** 2
        w_up = cos_pos * exp_k350[i][None, :]
        upwind_morn[:, i] = _wavg(grid_morn, w_up)
        upwind_slope[:, i] = _wavg(grid_slope, w_up)

    self_morn = pd.to_numeric(pd.Series(morn_ref, index=df_sup.index), errors="coerce")
    out = pd.DataFrame(
        {
            "sp_morn_upwind_aqi_04_05": upwind_morn[di, ci],
            "sp_morn_upwind_slope": upwind_slope[di, ci],
            "sp_morn_basin_mean_04_05": basin_morn[di, ci],
            "sp_morn_delhi_04_05": grid_morn[di, delhi_idx],
            "sp_morn_max_300_aqi": max300_morn[di, ci],
        },
        index=df_sup.index,
    )
    out["sp_morn_upwind_minus_self"] = out["sp_morn_upwind_aqi_04_05"] - self_morn
    out["sp_morn_delhi_minus_self"] = out["sp_morn_delhi_04_05"] - self_morn
    print(f"Built overnight 04-05h spatial spillover ({out.shape[1]} cols) in {time.time()-t0:.1f}s", flush=True)
    return out


def build_v34_morning06_dataset() -> pd.DataFrame:
    df_v33_m = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v33_morning06_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)
    df_traj = V34_MORN_CACHE if V34_MORN_CACHE.exists() else None
    df_t = pd.read_parquet(df_traj) if df_traj else extract_v34_overnight_trajectory()

    # Merge strictly on (City, Target_Date_h1 == Date) so overnight hours are 00..05 IST of target morning!
    df_t_ren = df_t.rename(columns={"Date": "Target_Date_h1"})
    new_m_cols = [c for c in df_t_ren.columns if c not in ("City", "Target_Date_h1") and c not in df_v33_m.columns]
    df_v34 = df_v33_m.merge(df_t_ren[["City", "Target_Date_h1"] + new_m_cols], on=["City", "Target_Date_h1"], how="left")

    sp_cols = compute_overnight_spatial_spillover(df_v34)
    for col in sp_cols.columns:
        df_v34[col] = sp_cols[col].to_numpy()

    # Merge daytime NWP extreme & solar dispersion features for Target_Date_h1 (2022-2026)
    nwp_pq = WX_CACHE_DIR / "v34_nwp_daily_extremes_2022_2026.parquet"
    if nwp_pq.exists():
        df_nwp = pd.read_parquet(nwp_pq).rename(
            columns={
                "Date": "Target_Date_h1",
                "fc_temperature_2m_max": "fc_t1_temp_max",
                "fc_temperature_2m_min": "fc_t1_temp_min",
                "fc_wind_speed_10m_max": "fc_t1_wind_max",
                "fc_wind_gusts_10m_max": "fc_t1_wind_gust_max",
                "fc_shortwave_radiation_sum": "fc_t1_sr_sum",
            }
        )
        nwp_cols = ["fc_t1_temp_max", "fc_t1_temp_min", "fc_t1_wind_max", "fc_t1_wind_gust_max", "fc_t1_sr_sum"]
        df_v34 = df_v34.drop(columns=[c for c in nwp_cols if c in df_v34.columns], errors="ignore")
        df_v34 = df_v34.merge(df_nwp[["City", "Target_Date_h1"] + nwp_cols], on=["City", "Target_Date_h1"], how="left")

        df_v34["fc_t1_diurnal_range"] = df_v34["fc_t1_temp_max"] - df_v34["fc_t1_temp_min"]
        df_v34["fc_t1_gust_factor"] = df_v34["fc_t1_wind_gust_max"] / np.maximum(df_v34["fc_t1_wind_mean"], 1.0)
        df_v34["morn_pm25_x_nwp_disp"] = df_v34["morn_PM25_04_05"] / np.maximum(df_v34["fc_t1_wind_max"] * np.maximum(df_v34["fc_t1_sr_sum"], 2.0), 5.0)
        df_v34["morn_aqi_x_inv_gust"] = df_v34["morn_AQI_04_05"] / np.maximum(df_v34["fc_t1_wind_gust_max"], 3.0)

    # Morning dispersion & persistence interactions (purely <= 05:59 IST + NWP t+1 already present in V3.3)
    df_v34["morn_aqi_05_vs_0405"] = df_v34["morn_AQI_05h"] - df_v34["morn_AQI_04_05"]
    df_v34["morn_aqi_0405_vs_prev_mean3"] = df_v34["morn_AQI_04_05"] - df_v34["AQI_roll_mean_3d"]
    df_v34["morn_pm25_x_rh_0405"] = df_v34["morn_PM25_04_05"] * (pd.to_numeric(df_v34["morn_RH_04_05"], errors="coerce") / 100.0)
    # Cloud-modulated daytime heating proxy combined with NWP wind & early BLH
    nwp_wind = pd.to_numeric(df_v34.get("fc_t1_wind_mean"), errors="coerce")
    nwp_cloud = pd.to_numeric(df_v34.get("fc_t1_cloud_mean"), errors="coerce")
    solar_clear = np.clip(100.0 - nwp_cloud, 10.0, 100.0) / 100.0
    blh_early = pd.to_numeric(df_v34.get("morn_blh_early_00_05"), errors="coerce")
    df_v34["morn_nwp_disp_score"] = nwp_wind * solar_clear * np.sqrt(np.maximum(blh_early.fillna(80.0), 20.0))
    df_v34["morn_pm25_over_nwp_disp"] = pd.to_numeric(df_v34["morn_PM25_04_05"], errors="coerce") / np.maximum(df_v34["morn_nwp_disp_score"], 5.0)
    df_v34["morn_aqi_over_nwp_wind"] = pd.to_numeric(df_v34["morn_AQI_04_05"], errors="coerce") / np.maximum(nwp_wind, 1.5)
    df_v34["morn_pm25_persistence_ratio"] = pd.to_numeric(df_v34["morn_PM25_04_05"], errors="coerce") / np.maximum(pd.to_numeric(df_v34["PM2.5_roll_3d"], errors="coerce"), 5.0)
    df_v34["morn_aqi_over_roll7"] = pd.to_numeric(df_v34["morn_AQI_04_05"], errors="coerce") / np.maximum(pd.to_numeric(df_v34["AQI_roll_mean_7d"], errors="coerce"), 10.0)

    df_v34 = df_v34.sort_values(["Date", "City"]).reset_index(drop=True)
    out_pq = DATA_PROCESSED_DIR / "airseva_v34_morning06_supervised.parquet"
    tmp = out_pq.with_suffix(".tmp.parquet")
    df_v34.to_parquet(tmp, index=False)
    tmp.replace(out_pq)
    print(f"Saved {out_pq}: {df_v34.shape[0]:,} rows x {df_v34.shape[1]} cols", flush=True)
    return df_v34


def build_v34_operational_ctm_panel() -> pd.DataFrame:
    """
    Join archived zero-leakage FMI SILAM Global CTM `00Z` `t+1` forecasts (`2026-09-08 .. 2026-11-08`)
    against true XKDR CPCB ground observations & daily ground pollutants (`Target_Date_h1`),
    creating the causal prospective CTM evaluation benchmark `v34_operational_ctm_panel.parquet`.
    """
    silam_pq = DATA_PROCESSED_DIR / "v34_silam_ctm_sep_nov_2026.parquet"
    if not silam_pq.exists():
        raise FileNotFoundError(f"Missing {silam_pq} — run scripts/download_v34_datasets.py first.")
    df_silam = pd.read_parquet(silam_pq).rename(columns={"Date": "Target_Date_h1"})

    df_sup = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v34_morning06_supervised.parquet")
    sub_sup = df_sup[df_sup["Target_Date_h1"].between("2026-09-08", "2026-11-08")].copy()

    # Also attach true observed Target_Date_h1 ground pollutants from xkdr_cpcb_daily_v3.parquet for pollutant-level evaluation!
    df_daily = pd.read_parquet(
        DATA_PROCESSED_DIR / "xkdr_cpcb_daily_v3.parquet",
        columns=["City", "Date", "PM2.5", "PM10", "NO2", "CO", "O3", "SO2", "AQI", "dominant_pollutant"],
    ).rename(
        columns={
            "Date": "Target_Date_h1",
            "PM2.5": "Target_PM2.5",
            "PM10": "Target_PM10",
            "NO2": "Target_NO2",
            "CO": "Target_CO",
            "O3": "Target_O3",
            "SO2": "Target_SO2",
            "AQI": "Target_CPCB_AQI",
            "dominant_pollutant": "Target_Dominant_Pollutant",
        }
    )

    merged = sub_sup.merge(df_silam, on=["City", "Target_Date_h1"], how="inner")
    merged = merged.merge(df_daily, on=["City", "Target_Date_h1"], how="left")
    merged = merged.sort_values(["Target_Date_h1", "City"]).reset_index(drop=True)

    out_pq = DATA_PROCESSED_DIR / "v34_operational_ctm_panel.parquet"
    tmp = out_pq.with_suffix(".tmp.parquet")
    merged.to_parquet(tmp, index=False)
    tmp.replace(out_pq)
    print(f"Saved {out_pq}: {len(merged):,} aligned CTM-to-CPCB rows ({merged['Target_Date_h1'].min()} .. {merged['Target_Date_h1'].max()})", flush=True)
    return merged


if __name__ == "__main__":
    extract_v34_overnight_trajectory()
    build_v34_morning06_dataset()
    if (DATA_PROCESSED_DIR / "v34_silam_ctm_sep_nov_2026.parquet").exists():
        build_v34_operational_ctm_panel()
