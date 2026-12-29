"""
AirSeva V3.6 — Strictly Causal 12:00 IST Physical CPCB Integral, Diurnal-Delta & NWP Dispersion Features.

Key scientific fixes over V3.5 Intraday:
  1. Official Indian CPCB 24h AQI integrates the arithmetic MEAN across 24 hourly city-station medians
     (`AVG(val_med_h)` over h=0..23). V3.5 only passed global `MEDIAN` over hours 6..11, systematically
     underestimating skewed overnight/morning haze and missing borderline (300, 315] PM2.5 crossings.
  2. Extracts exact causal `00:00..11:59 IST` hourly-median arithmetic means (`v36_mean_00_11_*`), 3h sub-blocks,
     CPCB 8h peaks up to 11h, and cumulative `v36_aqi_acc_00_11`.
  3. Adds conserved afternoon remaining-dose budgets (`240 - v36_mean_pm25_00_11`) and exact 24h same-hour
     diurnal-free shift (`v36_mean_pm25_00_11(t+1) - v36_mean_pm25_00_11(t)`).
  4. Attaches Open-Meteo `historical-forecast-api` 12:00-17:59 and 18:00-23:59 IST NWP forecast wind/temp/RH
     for `Target_Date_h1` (`2022-2026`, 3 batched HTTP calls, zero leakage) plus exact `Target_PM2.5` &
     `Target_PM10` daily ground targets for piecewise-kink-free concentration -> CPCB sub-index modeling.
"""

from __future__ import annotations

import gzip
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CITY_COORDS  # noqa: E402
from src.preprocessing import calc_cpcb_sub_index, compute_cpcb_indian_aqi  # noqa: E402
from src.v3_data_pipeline import ALL_STD_POLLUTANTS, XKDR_TO_STD_PARAM  # noqa: E402
from src.v3_weather_pipeline import WX_CACHE_DIR  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR, HARD_SENSOR_BOUNDS, MEAS_CACHE_DIR, TARGET_CITIES  # noqa: E402

NWP_EVE_CACHE = WX_CACHE_DIR / "v36_nwp_aft_eve_2022_2026.parquet"
V36_00_11_CACHE = DATA_PROCESSED_DIR / "v36_cpcb_00_11_exact.parquet"

# Deterministic Hindu Lunar Lakshmi Puja / Diwali festival dates (IST, strictly zero-leakage calendar indicator)
DIWALI_DATES_IST: List[str] = [
    "2015-11-11", "2016-10-30", "2017-10-19", "2018-11-07",
    "2019-10-27", "2020-11-14", "2021-11-04", "2022-10-24",
    "2023-11-12", "2024-10-31", "2025-10-20", "2026-11-08",
]
_DIWALI_POST1_SET = {
    (pd.Timestamp(d) + pd.Timedelta(days=1)).strftime("%Y-%m-%d") for d in DIWALI_DATES_IST
}
_DIWALI_SET = set(DIWALI_DATES_IST)


def add_diwali_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach deterministic Diwali festival indicators strictly from Target_Date_h1 (zero leakage)."""
    out = df.copy()
    if "Target_Date_h1" in out.columns:
        td = pd.to_datetime(out["Target_Date_h1"], errors="coerce")
    else:
        td = pd.to_datetime(out["Date"], errors="coerce") + pd.Timedelta(days=1)
    td_str = td.dt.strftime("%Y-%m-%d")
    out["v36_is_diwali_day"] = td_str.isin(_DIWALI_SET).astype(float)
    out["v36_is_diwali_post1"] = td_str.isin(_DIWALI_POST1_SET).astype(float)
    return out


def extract_v36_00_11_from_glob(
    parquet_glob: str,
    cities: Sequence[str],
    con: Optional[duckdb.DuckDBPyConnection] = None,
) -> pd.DataFrame:
    """
    Scan raw XKDR measurement shards via DuckDB and compute station-median-per-hour -> 00..11h arithmetic means
    strictly matching `src.v3_data_pipeline._aggregate_one_city_daily` (`val_med(c, d, h)` for h=0..11 ONLY).
    Never accesses any reading at hour >= 12 on the target day.
    """
    own_con = con is None
    if own_con:
        con = duckdb.connect(":memory:")
        con.execute("PRAGMA threads=4;")

    city_sql = ", ".join(f"'{c.replace(chr(39), chr(39)*2)}'" for c in cities)
    param_case = "CASE " + " ".join(f"WHEN parameter_name = '{k}' THEN '{v}'" for k, v in XKDR_TO_STD_PARAM.items()) + " ELSE NULL END"
    raw_keys = ", ".join(f"'{k}'" for k in XKDR_TO_STD_PARAM.keys())
    bounds_clauses = " AND ".join(
        f"(parameter_name != '{p}' OR (value >= {lo} AND value <= {hi}))"
        for p, (lo, hi) in HARD_SENSOR_BOUNDS.items()
        if p in XKDR_TO_STD_PARAM
    )

    hm_df = con.execute(
        f"""
        SELECT
            city_name AS City,
            CAST(collected_at_ist AS DATE)::VARCHAR AS Date,
            EXTRACT(HOUR FROM collected_at_ist)::INT AS hour,
            {param_case} AS param,
            MEDIAN(value) AS val_med
        FROM read_parquet('{parquet_glob}')
        WHERE source = 'cpcb_caaqm'
          AND city_name IN ({city_sql})
          AND EXTRACT(HOUR FROM collected_at_ist) BETWEEN 0 AND 11
          AND parameter_name IN ({raw_keys})
          AND ({bounds_clauses})
        GROUP BY city_name, Date, hour, param
        ORDER BY city_name, Date, hour, param
        """
    ).fetchdf()

    if own_con:
        con.close()

    if hm_df.empty:
        return pd.DataFrame()

    frames: List[pd.DataFrame] = []
    for city, cdf in hm_df.groupby("City", sort=True):
        dates = sorted(cdf["Date"].unique())
        idx = pd.MultiIndex.from_product([dates, range(12)], names=["Date", "hour"])
        piv = cdf.pivot(index=["Date", "hour"], columns="param", values="val_med").reindex(idx)
        n_d = len(dates)

        def _mat(col: str) -> np.ndarray:
            if col not in piv.columns:
                return np.full((n_d, 12), np.nan, dtype=float)
            return piv[col].to_numpy(dtype=float).reshape(n_d, 12)

        sub = pd.DataFrame({"City": city, "Date": dates})
        pm25 = _mat("PM2.5")
        pm10 = _mat("PM10")
        no2 = _mat("NO2")
        co = _mat("CO")
        o3 = _mat("O3")
        so2 = _mat("SO2")
        nh3 = _mat("NH3")

        with np.errstate(invalid="ignore"):
            sub["v36_mean_pm25_00_11"] = np.nanmean(pm25, axis=1)
            sub["v36_mean_pm25_00_02"] = np.nanmean(pm25[:, 0:3], axis=1)
            sub["v36_mean_pm25_03_05"] = np.nanmean(pm25[:, 3:6], axis=1)
            sub["v36_mean_pm25_06_08"] = np.nanmean(pm25[:, 6:9], axis=1)
            sub["v36_mean_pm25_09_11"] = np.nanmean(pm25[:, 9:12], axis=1)
            sub["v36_pm25_11h_med"] = pm25[:, 11]
            sub["v36_pm25_max_00_11"] = np.nanmax(pm25, axis=1)
            sub["v36_pm25_min_00_11"] = np.nanmin(pm25, axis=1)
            sub["v36_pm25_std_00_11"] = np.nanstd(pm25, axis=1)
            sub["v36_pm25_n_hrs_00_11"] = np.sum(~np.isnan(pm25), axis=1).astype(float)
            sub["v36_pm25_frac_hr_gt120"] = np.nanmean(np.where(np.isnan(pm25), np.nan, (pm25 > 120.0).astype(float)), axis=1)

            sub["v36_mean_pm10_00_11"] = np.nanmean(pm10, axis=1)
            sub["v36_mean_pm10_09_11"] = np.nanmean(pm10[:, 9:12], axis=1)
            sub["v36_pm10_11h_med"] = pm10[:, 11]
            sub["v36_pm10_frac_hr_gt350"] = np.nanmean(np.where(np.isnan(pm10), np.nan, (pm10 > 350.0).astype(float)), axis=1)

            sub["v36_mean_no2_00_11"] = np.nanmean(no2, axis=1)
            sub["v36_mean_so2_00_11"] = np.nanmean(so2, axis=1)
            sub["v36_mean_nh3_00_11"] = np.nanmean(nh3, axis=1)

            for name, m_arr in [("co", co), ("o3", o3)]:
                sub[f"v36_mean_{name}_00_11"] = np.nanmean(m_arr, axis=1)
                roll_8h = []
                for end_h in range(7, 12):
                    w = m_arr[:, end_h - 7 : end_h + 1]
                    cnt = np.sum(~np.isnan(w), axis=1)
                    wm = np.where(cnt >= 6, np.nanmean(w, axis=1), np.nan)
                    roll_8h.append(wm)
                stk = np.column_stack(roll_8h)
                sub[f"v36_max8h_{name}_00_11"] = np.nanmax(stk, axis=1)

        # Cumulative CPCB AQI & sub-indices on exact 00..11h integral
        acc_aqi = np.full(n_d, np.nan, dtype=float)
        sub_p25 = np.full(n_d, np.nan, dtype=float)
        sub_p10 = np.full(n_d, np.nan, dtype=float)
        for i in range(n_d):
            v25 = sub["v36_mean_pm25_00_11"].iat[i]
            v10 = sub["v36_mean_pm10_00_11"].iat[i]
            if np.isfinite(v25):
                sub_p25[i] = calc_cpcb_sub_index("PM2.5", float(v25)) or np.nan
            if np.isfinite(v10):
                sub_p10[i] = calc_cpcb_sub_index("PM10", float(v10)) or np.nan
            conc: Dict[str, float] = {}
            for k, col in [
                ("PM2.5", "v36_mean_pm25_00_11"),
                ("PM10", "v36_mean_pm10_00_11"),
                ("NO2", "v36_mean_no2_00_11"),
                ("SO2", "v36_mean_so2_00_11"),
                ("NH3", "v36_mean_nh3_00_11"),
                ("CO", "v36_max8h_co_00_11"),
                ("O3", "v36_max8h_o3_00_11"),
            ]:
                vv = sub[col].iat[i]
                if np.isfinite(vv):
                    conc[k] = float(vv)
            if conc:
                res = compute_cpcb_indian_aqi(conc, enforce_minimum_rule=False)
                if res["aqi"] is not None:
                    acc_aqi[i] = float(res["aqi"])
        sub["v36_sub_pm25_00_11"] = sub_p25
        sub["v36_sub_pm10_00_11"] = sub_p10
        sub["v36_aqi_acc_00_11"] = acc_aqi
        frames.append(sub)

    out = pd.concat(frames, ignore_index=True).drop_duplicates(["City", "Date"]).sort_values(["City", "Date"]).reset_index(drop=True)
    return out


def fetch_json_gzip(url: str, timeout: int = 90, max_retries: int = 4) -> Any:
    """Fetch JSON with explicit gzip compression and automatic HTTP 429 minutely rate-limit retry."""
    import urllib.error
    req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding", "").lower() == "gzip" or raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                return json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < max_retries - 1:
                wait_s = 65 if attempt == 0 else 75
                print(f"    [429 rate-limit] sleeping {wait_s}s before retry {attempt+2}/{max_retries}...", flush=True)
                time.sleep(wait_s)
                continue
            raise
    raise RuntimeError(f"Unreachable retry exhaustion for {url[:80]}")


def fetch_nwp_afternoon_evening_hourly(
    city_coords: Dict[str, Dict[str, float]],
    start_date: str,
    end_date: str,
    cache_path: Path,
    batch_size: int = 9,
) -> pd.DataFrame:
    """
    Fetch Open-Meteo `historical-forecast-api` archived hourly NWP forecast (`wind_speed_10m`, `temperature_2m`,
    `relative_humidity_2m`) for `12:00-17:59` and `18:00-23:59` IST cleanly with file caching.
    """
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return pd.read_parquet(cache_path)

    cities = sorted(city_coords.keys())
    all_rows: List[pd.DataFrame] = []
    for i in range(0, len(cities), batch_size):
        chunk = cities[i : i + batch_size]
        lats = ",".join(f"{float(city_coords[c]['lat']):.4f}" for c in chunk)
        lons = ",".join(f"{float(city_coords[c]['lon']):.4f}" for c in chunk)
        params = urllib.parse.urlencode({
            "latitude": lats,
            "longitude": lons,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": "wind_speed_10m,temperature_2m,relative_humidity_2m",
            "timezone": "Asia/Kolkata",
        })
        url = f"https://historical-forecast-api.open-meteo.com/v1/forecast?{params}"
        print(f"  Fetching Open-Meteo hourly NWP batch {i//batch_size + 1}/{(len(cities)+batch_size-1)//batch_size}...", flush=True)
        payload = fetch_json_gzip(url, timeout=90)
        items = payload if isinstance(payload, list) else [payload]
        for c_name, item in zip(chunk, items):
            hr = item.get("hourly", {})
            times = pd.to_datetime(hr.get("time", []))
            hdf = pd.DataFrame({
                "Date": times.strftime("%Y-%m-%d"),
                "hour": times.hour,
                "ws": pd.to_numeric(hr.get("wind_speed_10m"), errors="coerce"),
                "temp": pd.to_numeric(hr.get("temperature_2m"), errors="coerce"),
                "rh": pd.to_numeric(hr.get("relative_humidity_2m"), errors="coerce"),
            })
            aft = hdf[hdf["hour"].between(12, 17)].groupby("Date", as_index=False).agg(
                fc_t1_ws_12_17=("ws", "mean"),
                fc_t1_temp_12_17=("temp", "mean"),
                fc_t1_rh_12_17=("rh", "mean"),
            )
            eve = hdf[hdf["hour"].between(18, 23)].groupby("Date", as_index=False).agg(
                fc_t1_ws_18_23=("ws", "mean"),
                fc_t1_temp_18_23=("temp", "mean"),
                fc_t1_rh_18_23=("rh", "mean"),
            )
            merged = aft.merge(eve, on="Date", how="outer")
            merged["City"] = c_name
            all_rows.append(merged)
        time.sleep(0.5)

    out = pd.concat(all_rows, ignore_index=True).drop_duplicates(["City", "Date"]).sort_values(["City", "Date"]).reset_index(drop=True)
    tmp = cache_path.with_suffix(".tmp.parquet")
    out.to_parquet(tmp, index=False)
    tmp.replace(cache_path)
    return out


def enrich_with_v36_features(
    df_sup: pd.DataFrame,
    df_00_11: pd.DataFrame,
    df_nwp_ae: Optional[pd.DataFrame],
    df_daily_targets: Optional[pd.DataFrame],
) -> pd.DataFrame:
    """Attach purely causal V3.6 physical integral, diurnal-delta, remaining-budget & NWP dispersion features."""
    df = df_sup.copy()

    # 1. Exact Target_Date_h1 00..11h integral
    t_ren = {c: c for c in df_00_11.columns if c not in ("City", "Date")}
    df_t1 = df_00_11.rename(columns={"Date": "Target_Date_h1", **t_ren})
    new_t1_cols = [c for c in df_t1.columns if c not in ("City", "Target_Date_h1") and c not in df.columns]
    df = df.merge(df_t1[["City", "Target_Date_h1"] + new_t1_cols], on=["City", "Target_Date_h1"], how="left")

    # 2. Same-hour Day t 00..11h exact baseline -> causal diurnal-free 24h delta!
    df_t0 = df_00_11[["City", "Date", "v36_mean_pm25_00_11", "v36_mean_pm10_00_11", "v36_aqi_acc_00_11"]].rename(
        columns={
            "v36_mean_pm25_00_11": "_prev_mean_pm25_00_11",
            "v36_mean_pm10_00_11": "_prev_mean_pm10_00_11",
            "v36_aqi_acc_00_11": "_prev_aqi_acc_00_11",
        }
    )
    df = df.merge(df_t0, on=["City", "Date"], how="left")

    # Conserved afternoon mass-balance & diurnal-shift features
    m0011_pm25 = pd.to_numeric(df["v36_mean_pm25_00_11"], errors="coerce")
    m0011_pm10 = pd.to_numeric(df["v36_mean_pm10_00_11"], errors="coerce")
    pm25_11h = pd.to_numeric(df["v36_pm25_11h_med"], errors="coerce")
    pm25_0911 = pd.to_numeric(df["v36_mean_pm25_09_11"], errors="coerce")
    pm25_d0 = pd.to_numeric(df["PM2.5"], errors="coerce")
    pm25_eve = pd.to_numeric(df["PM2.5_last2h_22_23"], errors="coerce")
    pm10_d0 = pd.to_numeric(df["PM10"], errors="coerce")

    df["v36_pm25_delta24_00_11"] = m0011_pm25 - pd.to_numeric(df["_prev_mean_pm25_00_11"], errors="coerce")
    df["v36_pm25_diurnal_proj"] = pm25_d0 + df["v36_pm25_delta24_00_11"]
    df["v36_pm10_diurnal_proj"] = pm10_d0 + (m0011_pm10 - pd.to_numeric(df["_prev_mean_pm10_00_11"], errors="coerce"))
    df["v36_aqi_diurnal_proj"] = pd.to_numeric(df["AQI"], errors="coerce") + (
        pd.to_numeric(df["v36_aqi_acc_00_11"], errors="coerce") - pd.to_numeric(df["_prev_aqi_acc_00_11"], errors="coerce")
    )

    df["v36_pm25_req12_for300"] = 240.0 - m0011_pm25
    df["v36_pm25_margin_stay11h"] = m0011_pm25 + pm25_11h - 240.0
    df["v36_pm25_margin_stay0911"] = m0011_pm25 + pm25_0911 - 240.0
    df["v36_pm25_margin_eve_prior"] = m0011_pm25 + pm25_eve - 240.0
    df["v36_pm25_margin_prev24"] = m0011_pm25 + pm25_d0 - 240.0
    df["v36_pm10_margin_stay11h"] = m0011_pm10 + pd.to_numeric(df["v36_pm10_11h_med"], errors="coerce") - 700.0
    df["v36_pm25_skew_vs_mid_med"] = m0011_pm25 - pd.to_numeric(df["mid_PM25_06_11"], errors="coerce")
    df["v36_pm25_drop_11_vs_08"] = pm25_11h - pd.to_numeric(df["v36_mean_pm25_06_08"], errors="coerce")
    df["v36_pm25_ramp_00_to_09"] = pm25_0911 - pd.to_numeric(df["v36_mean_pm25_00_02"], errors="coerce")

    df.drop(columns=["_prev_mean_pm25_00_11", "_prev_mean_pm10_00_11", "_prev_aqi_acc_00_11"], inplace=True)

    # 3. Afternoon & evening NWP forecast for Target_Date_h1 (strictly pre-issued forecast meteorological fields)
    if df_nwp_ae is not None and not df_nwp_ae.empty:
        nwp_ren = df_nwp_ae.rename(columns={"Date": "Target_Date_h1"})
        keep_nwp = [c for c in nwp_ren.columns if c not in ("City", "Target_Date_h1") and c not in df.columns]
        if keep_nwp:
            df = df.merge(nwp_ren[["City", "Target_Date_h1"] + keep_nwp], on=["City", "Target_Date_h1"], how="left")
        ws_12_17 = pd.to_numeric(df.get("fc_t1_ws_12_17"), errors="coerce")
        ws_18_23 = pd.to_numeric(df.get("fc_t1_ws_18_23"), errors="coerce")
        rh_18_23 = pd.to_numeric(df.get("fc_t1_rh_18_23"), errors="coerce")
        t_12_17 = pd.to_numeric(df.get("fc_t1_temp_12_17"), errors="coerce")
        t_18_23 = pd.to_numeric(df.get("fc_t1_temp_18_23"), errors="coerce")
        df["v36_nwp_ws_eve_collapse"] = ws_18_23 - ws_12_17
        df["v36_nwp_temp_eve_drop"] = t_12_17 - t_18_23
        df["v36_nwp_pm25_eve_trap"] = pm25_11h * (rh_18_23 / 100.0) / np.maximum(ws_18_23, 1.5)
        df["v36_nwp_acc_over_aft_ws"] = pd.to_numeric(df["v36_aqi_acc_00_11"], errors="coerce") / np.maximum(ws_12_17, 1.5)

    # 4. Target_PM2.5 and Target_PM10 strictly attached for training/evaluation target modeling ONLY (never features!)
    if df_daily_targets is not None and not df_daily_targets.empty:
        tg = df_daily_targets[["City", "Date", "PM2.5", "PM10"]].rename(
            columns={"Date": "Target_Date_h1", "PM2.5": "Tomorrow_PM25", "PM10": "Tomorrow_PM10"}
        )
        for col in ("Tomorrow_PM25", "Tomorrow_PM10"):
            if col in df.columns:
                df.drop(columns=[col], inplace=True)
        df = df.merge(tg, on=["City", "Target_Date_h1"], how="left")

    df = add_diwali_calendar_features(df)
    return df


def build_v36_27city_dataset() -> pd.DataFrame:
    t0 = time.time()
    con = duckdb.connect(":memory:")
    con.execute("PRAGMA threads=4;")

    if V36_00_11_CACHE.exists() and V36_00_11_CACHE.stat().st_size > 0:
        df_00_11 = pd.read_parquet(V36_00_11_CACHE)
    else:
        frames = []
        for yr in range(2015, 2027):
            yr_files = sorted(MEAS_CACHE_DIR.glob(f"{yr}_*.parquet"))
            if not yr_files:
                continue
            f_y = extract_v36_00_11_from_glob(str(MEAS_CACHE_DIR / f"{yr}_*.parquet"), TARGET_CITIES, con=con)
            if not f_y.empty:
                frames.append(f_y)
        df_00_11 = pd.concat(frames, ignore_index=True).drop_duplicates(["City", "Date"]).sort_values(["City", "Date"]).reset_index(drop=True)
        tmp = V36_00_11_CACHE.with_suffix(".tmp.parquet")
        df_00_11.to_parquet(tmp, index=False)
        tmp.replace(V36_00_11_CACHE)
        print(f"Extracted V3.6 00..11h integral ({len(df_00_11):,} rows) in {time.time()-t0:.1f}s", flush=True)
    con.close()

    df_nwp_ae = fetch_nwp_afternoon_evening_hourly(
        CITY_COORDS, start_date="2022-01-01", end_date="2026-11-08", cache_path=NWP_EVE_CACHE, batch_size=9
    )
    print(f"NWP afternoon/evening hourly ready ({len(df_nwp_ae):,} rows)", flush=True)

    df_v35 = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v35_intraday12_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)
    df_daily = pd.read_parquet(DATA_PROCESSED_DIR / "xkdr_cpcb_daily_v3.parquet", columns=["City", "Date", "PM2.5", "PM10"])

    df_v36 = enrich_with_v36_features(df_v35, df_00_11, df_nwp_ae, df_daily)
    out_pq = DATA_PROCESSED_DIR / "airseva_v36_intraday12_supervised.parquet"
    tmp = out_pq.with_suffix(".tmp.parquet")
    df_v36.to_parquet(tmp, index=False)
    tmp.replace(out_pq)
    print(f"Saved {out_pq}: {df_v36.shape[0]:,} rows x {df_v36.shape[1]} cols in {time.time()-t0:.1f}s", flush=True)
    return df_v36


if __name__ == "__main__":
    build_v36_27city_dataset()
