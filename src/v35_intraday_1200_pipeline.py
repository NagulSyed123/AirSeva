"""
AirSeva V3.5 — Optional Intraday (`12:00 IST`) Feature Pipeline (`airseva_v35_intraday12_supervised.parquet`).

Strictly causal at `12:00 IST` on `Target_Date_h1`:
  - Uses ONLY hours `06:00..11:59 IST` on `Target_Date_h1` (`EXTRACT(HOUR FROM collected_at_ist) BETWEEN 6 AND 11`),
    combined with prior `00:00..05:59 IST` overnight trajectory (`v34_morning06_supervised`) and Day `t` history.
  - Hours `>= 12:00 IST` on `Target_Date_h1` are NEVER read into any feature.
  - Evaluated strictly SEPARATELY from `23:00 IST` Next-Day and `06:00 IST` Morning services.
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
from src.xkdr_ingestion import DATA_PROCESSED_DIR, MEAS_CACHE_DIR, TARGET_CITIES  # noqa: E402

V35_MID_CACHE = DATA_PROCESSED_DIR / "v35_midday_06_11_ist.parquet"


def extract_v35_midday_06_11() -> pd.DataFrame:
    """Extract strictly causal 06:00-11:59 IST rush-hour & boundary-layer breakup features via DuckDB."""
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
                MEDIAN(CASE WHEN parameter_name='PM2.5' AND EXTRACT(HOUR FROM collected_at_ist) BETWEEN 6 AND 11 AND value BETWEEN 0 AND 2500 THEN value END) AS mid_PM25_06_11,
                MEDIAN(CASE WHEN parameter_name='PM2.5' AND EXTRACT(HOUR FROM collected_at_ist) IN (8,9) AND value BETWEEN 0 AND 2500 THEN value END) AS mid_PM25_08_09,
                MEDIAN(CASE WHEN parameter_name='PM2.5' AND EXTRACT(HOUR FROM collected_at_ist) IN (10,11) AND value BETWEEN 0 AND 2500 THEN value END) AS mid_PM25_10_11,
                MEDIAN(CASE WHEN parameter_name='PM2.5' AND EXTRACT(HOUR FROM collected_at_ist) = 11 AND value BETWEEN 0 AND 2500 THEN value END) AS mid_PM25_11h,
                QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' AND EXTRACT(HOUR FROM collected_at_ist) BETWEEN 6 AND 11 AND value BETWEEN 0 AND 2500 THEN value END, 0.90) AS mid_PM25_p90,
                AVG(CASE WHEN parameter_name='PM2.5' AND EXTRACT(HOUR FROM collected_at_ist) BETWEEN 6 AND 11 AND value BETWEEN 0 AND 2500 THEN CASE WHEN value > 120.0 THEN 1.0 ELSE 0.0 END END) AS mid_PM25_frac_gt120,
                MEDIAN(CASE WHEN parameter_name='PM10'  AND EXTRACT(HOUR FROM collected_at_ist) BETWEEN 6 AND 11 AND value BETWEEN 0 AND 3500 THEN value END) AS mid_PM10_06_11,
                MEDIAN(CASE WHEN parameter_name='PM10'  AND EXTRACT(HOUR FROM collected_at_ist) IN (10,11) AND value BETWEEN 0 AND 3500 THEN value END) AS mid_PM10_10_11,
                MEDIAN(CASE WHEN parameter_name='PM10'  AND EXTRACT(HOUR FROM collected_at_ist) = 11 AND value BETWEEN 0 AND 3500 THEN value END) AS mid_PM10_11h,
                MEDIAN(CASE WHEN parameter_name='NO2'   AND EXTRACT(HOUR FROM collected_at_ist) BETWEEN 6 AND 11 AND value BETWEEN 0 AND 1500 THEN value END) AS mid_NO2_06_11,
                MEDIAN(CASE WHEN parameter_name='NO2'   AND EXTRACT(HOUR FROM collected_at_ist) IN (10,11) AND value BETWEEN 0 AND 1500 THEN value END) AS mid_NO2_10_11,
                MEDIAN(CASE WHEN parameter_name='CO'    AND EXTRACT(HOUR FROM collected_at_ist) BETWEEN 6 AND 11 AND value BETWEEN 0 AND 100  THEN value END) AS mid_CO_06_11,
                MEDIAN(CASE WHEN parameter_name='CO'    AND EXTRACT(HOUR FROM collected_at_ist) IN (10,11) AND value BETWEEN 0 AND 100  THEN value END) AS mid_CO_10_11,
                MEDIAN(CASE WHEN parameter_name='Ozone' AND EXTRACT(HOUR FROM collected_at_ist) BETWEEN 6 AND 11 AND value BETWEEN 0 AND 1000 THEN value END) AS mid_O3_06_11,
                MEDIAN(CASE WHEN parameter_name='Ozone' AND EXTRACT(HOUR FROM collected_at_ist) IN (10,11) AND value BETWEEN 0 AND 1000 THEN value END) AS mid_O3_10_11,
                MEDIAN(CASE WHEN parameter_name='WS'    AND EXTRACT(HOUR FROM collected_at_ist) BETWEEN 6 AND 11 AND value BETWEEN 0 AND 50   THEN value END) AS mid_WS_06_11,
                MEDIAN(CASE WHEN parameter_name='WS'    AND EXTRACT(HOUR FROM collected_at_ist) IN (10,11) AND value BETWEEN 0 AND 50   THEN value END) AS mid_WS_10_11,
                MEDIAN(CASE WHEN parameter_name='RH'    AND EXTRACT(HOUR FROM collected_at_ist) BETWEEN 6 AND 11 AND value BETWEEN 0 AND 100  THEN value END) AS mid_RH_06_11,
                MEDIAN(CASE WHEN parameter_name='RH'    AND EXTRACT(HOUR FROM collected_at_ist) IN (10,11) AND value BETWEEN 0 AND 100  THEN value END) AS mid_RH_10_11,
                MEDIAN(CASE WHEN parameter_name='AT'    AND EXTRACT(HOUR FROM collected_at_ist) BETWEEN 6 AND 11 AND value BETWEEN -10 AND 55  THEN value END) AS mid_AT_06_11,
                MEDIAN(CASE WHEN parameter_name='AT'    AND EXTRACT(HOUR FROM collected_at_ist) IN (10,11) AND value BETWEEN -10 AND 55  THEN value END) AS mid_AT_10_11,
                COUNT(DISTINCT CASE WHEN parameter_name='PM2.5' AND EXTRACT(HOUR FROM collected_at_ist) BETWEEN 6 AND 11 AND value BETWEEN 0 AND 2500 THEN station_id END)::DOUBLE AS mid_active_stns_06_11
            FROM read_parquet('{in_glob}')
            WHERE source = 'cpcb_caaqm'
              AND city_name IN ({city_filter})
              AND EXTRACT(HOUR FROM collected_at_ist) BETWEEN 6 AND 11
              AND parameter_name IN ('PM2.5','PM10','NO2','CO','Ozone','WS','RH','AT')
            GROUP BY city_name, Date
            """
        ).fetchdf()
        frames.append(df_y)

    df = pd.concat(frames, ignore_index=True).drop_duplicates(["City", "Date"]).sort_values(["City", "Date"]).reset_index(drop=True)

    def _calc_mid_aqi(p25_c: str, p10_c: str, n2_c: str, co_c: str, o3_c: str) -> np.ndarray:
        vals = np.full(len(df), np.nan, dtype=float)
        p25 = pd.to_numeric(df[p25_c], errors="coerce").to_numpy()
        p10 = pd.to_numeric(df[p10_c], errors="coerce").to_numpy()
        no2 = pd.to_numeric(df[n2_c], errors="coerce").to_numpy()
        co = pd.to_numeric(df[co_c], errors="coerce").to_numpy()
        o3 = pd.to_numeric(df[o3_c], errors="coerce").to_numpy()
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

    df["mid_AQI_06_11"] = _calc_mid_aqi("mid_PM25_06_11", "mid_PM10_06_11", "mid_NO2_06_11", "mid_CO_06_11", "mid_O3_06_11")
    df["mid_AQI_10_11"] = _calc_mid_aqi("mid_PM25_10_11", "mid_PM10_10_11", "mid_NO2_10_11", "mid_CO_10_11", "mid_O3_10_11")
    df["mid_AQI_11h"] = _calc_mid_aqi("mid_PM25_11h", "mid_PM10_11h", "mid_NO2_10_11", "mid_CO_10_11", "mid_O3_10_11")

    df["mid_pm25_11_vs_0611"] = df["mid_PM25_11h"] - df["mid_PM25_06_11"]
    df["mid_pm25_1011_vs_0809"] = df["mid_PM25_10_11"] - df["mid_PM25_08_09"]
    df["mid_aqi_1011_vs_0611"] = df["mid_AQI_10_11"] - df["mid_AQI_06_11"]

    tmp = V35_MID_CACHE.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(V35_MID_CACHE)
    print(f"Extracted V3.5 midday 06-11h IST ({len(df):,} city-mornings, {df.shape[1]} cols) in {time.time()-t0:.1f}s", flush=True)
    return df


def _compute_midday_spatial_spillover(df_sup: pd.DataFrame) -> pd.DataFrame:
    cities = sorted(CITY_COORDS.keys())
    c_to_idx = {c: i for i, c in enumerate(cities)}
    n_c = len(cities)
    dist_km, bearing_deg = _haversine_and_bearing_matrix(cities)
    dates = sorted(df_sup["Target_Date_h1"].dropna().unique())
    d_to_idx = {d: k for k, d in enumerate(dates)}
    n_d = len(dates)

    grid_mid = np.full((n_d, n_c), np.nan, dtype=float)
    grid_wd = np.full((n_d, n_c), np.nan, dtype=float)
    di = df_sup["Target_Date_h1"].map(d_to_idx).to_numpy()
    ci = df_sup["City"].map(c_to_idx).to_numpy()
    grid_mid[di, ci] = pd.to_numeric(df_sup["mid_AQI_10_11"], errors="coerce").to_numpy()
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

    basin_mid = _wavg(grid_mid[:, None, :], same_basin[None, :, :].astype(float))
    upwind_mid = np.full((n_d, n_c), np.nan, dtype=float)
    for i in range(n_c):
        ang_diff_rad = np.deg2rad(grid_wd[:, i : i + 1] - bearing_deg[i][None, :])
        w_up = (np.maximum(0.0, np.cos(ang_diff_rad)) ** 2) * exp_k350[i][None, :]
        upwind_mid[:, i] = _wavg(grid_mid, w_up)

    self_mid = pd.to_numeric(df_sup["mid_AQI_10_11"], errors="coerce")
    out = pd.DataFrame(
        {
            "sp_mid_upwind_aqi_10_11": upwind_mid[di, ci],
            "sp_mid_basin_mean_10_11": basin_mid[di, ci],
            "sp_mid_delhi_10_11": grid_mid[di, delhi_idx],
            "sp_mid_upwind_minus_self": upwind_mid[di, ci] - self_mid,
        },
        index=df_sup.index,
    )
    return out


def build_v35_intraday12_dataset() -> pd.DataFrame:
    df_v34 = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v34_morning06_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)
    df_mid = pd.read_parquet(V35_MID_CACHE) if V35_MID_CACHE.exists() else extract_v35_midday_06_11()

    df_mid_ren = df_mid.rename(columns={"Date": "Target_Date_h1"})
    new_cols = [c for c in df_mid_ren.columns if c not in ("City", "Target_Date_h1") and c not in df_v34.columns]
    df_v35 = df_v34.merge(df_mid_ren[["City", "Target_Date_h1"] + new_cols], on=["City", "Target_Date_h1"], how="left")

    sp_mid = _compute_midday_spatial_spillover(df_v35)
    for col in sp_mid.columns:
        df_v35[col] = sp_mid[col].to_numpy()

    # Intraday trajectory relative to overnight 04-05h IST (measuring real boundary-layer venting vs lock-in!)
    df_v35["mid_aqi_change_vs_05h"] = df_v35["mid_AQI_10_11"] - df_v35["morn_AQI_05h"]
    df_v35["mid_aqi_mean_00_11"] = 0.45 * df_v35["morn_AQI_00_05"] + 0.55 * df_v35["mid_AQI_06_11"]
    df_v35["mid_pm25_vent_ratio"] = pd.to_numeric(df_v35["mid_PM25_10_11"], errors="coerce") / np.maximum(pd.to_numeric(df_v35["morn_PM25_04_05"], errors="coerce"), 5.0)
    df_v35["mid_ws_pickup_vs_05h"] = df_v35["mid_WS_10_11"] - df_v35["morn_WS_05h"]
    df_v35["mid_rh_drop_vs_0405"] = df_v35["morn_RH_04_05"] - df_v35["mid_RH_10_11"]
    df_v35["mid_at_warmup_vs_0405"] = df_v35["mid_AT_10_11"] - df_v35["morn_AT_04_05"]
    nwp_wind = pd.to_numeric(df_v35.get("fc_t1_wind_mean"), errors="coerce")
    df_v35["mid_aqi_over_nwp_wind"] = pd.to_numeric(df_v35["mid_AQI_10_11"], errors="coerce") / np.maximum(nwp_wind, 1.5)

    out_pq = DATA_PROCESSED_DIR / "airseva_v35_intraday12_supervised.parquet"
    tmp = out_pq.with_suffix(".tmp.parquet")
    df_v35.to_parquet(tmp, index=False)
    tmp.replace(out_pq)
    print(f"Saved {out_pq}: {df_v35.shape[0]:,} rows x {df_v35.shape[1]} cols", flush=True)
    return df_v35


if __name__ == "__main__":
    extract_v35_midday_06_11()
    build_v35_intraday12_dataset()
