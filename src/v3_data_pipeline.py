"""
V3 Hourly-to-Daily CPCB NAQI & Diurnal Feature Aggregation Pipeline.

Aggregates validated XKDR CPCB ground-monitoring hourly records (152M+ rows) cleanly:
1. Station-to-City hourly concentration aggregation via spatial MEDIAN across active CPCB stations
   (zero raw station-AQI averaging).
2. Official CPCB National AQI rules:
   - 24-hour means (min >=16h/24h valid hours) for PM2.5, PM10, NO2, SO2, NH3
   - Daily MAX 8-hour rolling averages (>=6h per 8h window and >=16h day) for CO (mg/m3) & O3 (ug/m3)
   - Valid City NAQI requires >=3 pollutants with at least one particulate (PM2.5 or PM10).
3. Strictly Day-t (<=23:00 IST) intraday dynamics & station spatial spread for tomorrow forecasting.
4. Direct overlap audit comparing XKDR CPCB NAQI vs legacy city_day.csv (2015-2020).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CPCB_BREAKPOINTS  # noqa: E402
from src.preprocessing import calc_cpcb_sub_index, compute_cpcb_indian_aqi, get_cpcb_category, map_risk_tier  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR, HARD_SENSOR_BOUNDS, MEAS_CACHE_DIR, TARGET_CITIES  # noqa: E402

XKDR_TO_STD_PARAM = {
    "PM2.5": "PM2.5",
    "PM10": "PM10",
    "NO2": "NO2",
    "SO2": "SO2",
    "CO": "CO",
    "Ozone": "O3",
    "NH3": "NH3",
    "NO": "NO",
    "NOx": "NOx",
    "Benzene": "Benzene",
    "Toluene": "Toluene",
}

CORE_NAQI_POLLUTANTS = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3"]
AUX_POLLUTANTS = ["NO", "NOx", "Benzene", "Toluene"]
ALL_STD_POLLUTANTS = CORE_NAQI_POLLUTANTS + AUX_POLLUTANTS
DIURNAL_PARAMS = ["PM2.5", "PM10", "NO2", "CO", "O3"]


def _build_all_city_hourly_parquets(hourly_dir: Path, con: duckdb.DuckDBPyConnection) -> str:
    """Year-by-year DuckDB scan computing station-to-city hourly median concentrations cleanly within low RAM."""
    param_case = "CASE " + " ".join(
        f"WHEN parameter_name = '{k}' THEN '{v}'" for k, v in XKDR_TO_STD_PARAM.items()
    ) + " ELSE NULL END"
    raw_keys = ", ".join(f"'{k}'" for k in XKDR_TO_STD_PARAM.keys())
    bounds_clauses = " AND ".join(
        f"(parameter_name != '{p}' OR (value >= {lo} AND value <= {hi}))"
        for p, (lo, hi) in HARD_SENSOR_BOUNDS.items()
        if p in XKDR_TO_STD_PARAM
    )
    hourly_dir.mkdir(parents=True, exist_ok=True)
    for yr in range(2015, 2027):
        yr_files = sorted(MEAS_CACHE_DIR.glob(f"{yr}_*.parquet"))
        if not yr_files:
            continue
        in_glob = str(MEAS_CACHE_DIR / f"{yr}_*.parquet")
        out_pq = hourly_dir / f"city_hourly_{yr}.parquet"
        if out_pq.exists() and out_pq.stat().st_size > 0:
            continue
        tmp_pq = hourly_dir / f"_tmp_{yr}.parquet"
        con.execute(
            f"""
            COPY (
                SELECT
                    city_name,
                    CAST(collected_at_ist AS DATE)::VARCHAR AS Date,
                    EXTRACT(HOUR FROM collected_at_ist)::INT AS hour,
                    {param_case} AS param,
                    MEDIAN(value) AS val_med,
                    AVG(value) AS val_mean,
                    COUNT(DISTINCT station_id)::INT AS n_stns,
                    COALESCE(STDDEV_SAMP(value), 0.0) AS stn_std
                FROM read_parquet('{in_glob}')
                WHERE source = 'cpcb_caaqm'
                  AND parameter_name IN ({raw_keys})
                  AND ({bounds_clauses})
                GROUP BY city_name, Date, hour, param
            ) TO '{tmp_pq}' (FORMAT PARQUET, COMPRESSION SNAPPY);
            """
        )
        tmp_pq.replace(out_pq)
    return str(hourly_dir / "city_hourly_*.parquet")


def _city_hourly_aggregation(city: str, city_hourly_glob: str, con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Fetch pre-aggregated hourly city concentrations for one city from sharded hourly Parquet."""
    return con.execute(
        f"""
        SELECT Date, hour, param, val_med, val_mean, n_stns, stn_std
        FROM read_parquet('{city_hourly_glob}')
        WHERE city_name = ?
        ORDER BY Date, hour, param
        """,
        [city],
    ).fetchdf()


def _aggregate_one_city_daily(city: str, hourly_df: pd.DataFrame) -> pd.DataFrame:
    """Compute official CPCB daily values, 8h peaks (CO/O3), NAQI, dominant pollutant, and diurnal stats."""
    if hourly_df.empty:
        return pd.DataFrame()

    # Pivot city hourly median concentrations onto complete [Date, hour=0..23] x [param] grid
    all_dates = sorted(hourly_df["Date"].unique())
    idx = pd.MultiIndex.from_product([all_dates, range(24)], names=["Date", "hour"])

    piv_med = hourly_df.pivot(index=["Date", "hour"], columns="param", values="val_med").reindex(idx)
    piv_stns = hourly_df.pivot(index=["Date", "hour"], columns="param", values="n_stns").reindex(idx)
    piv_sstd = hourly_df.pivot(index=["Date", "hour"], columns="param", values="stn_std").reindex(idx)

    n_days = len(all_dates)
    out = pd.DataFrame({"City": city, "Date": all_dates})

    # Convert hourly columns into [n_days, 24] arrays for fast exact CPCB daily & rolling 8h calculations
    def get_mat(piv: pd.DataFrame, col: str) -> np.ndarray:
        if col not in piv.columns:
            return np.full((n_days, 24), np.nan, dtype=np.float64)
        return piv[col].to_numpy(dtype=np.float64).reshape(n_days, 24)

    for p in ALL_STD_POLLUTANTS:
        mat = get_mat(piv_med, p)  # shape (n_days, 24)
        valid_hrs = np.sum(~np.isnan(mat), axis=1)
        out[f"{p}_hours_valid"] = valid_hrs

        # Daily 24h mean where >=16 valid hours exist
        with np.errstate(invalid="ignore"):
            raw_24h = np.nanmean(mat, axis=1)
        mean_24h = np.where(valid_hrs >= 16, raw_24h, np.nan)

        if p in {"CO", "O3"}:
            # Store both 24h mean and CPCB MAX 8h rolling average (min 6/8 valid hours per window, >=16h/day)
            out[f"{p}_24h"] = np.round(mean_24h, 4)
            rolling_8h_list = []
            for end_h in range(7, 24):
                win = mat[:, end_h - 7 : end_h + 1]  # shape (n_days, 8)
                win_cnt = np.sum(~np.isnan(win), axis=1)
                with np.errstate(invalid="ignore"):
                    win_mean = np.nanmean(win, axis=1)
                win_valid = np.where(win_cnt >= 6, win_mean, np.nan)
                rolling_8h_list.append(win_valid)
            stack_8h = np.column_stack(rolling_8h_list)  # (n_days, 17)
            has_8h = np.sum(~np.isnan(stack_8h), axis=1) >= 1
            with np.errstate(invalid="ignore"):
                max_8h = np.nanmax(stack_8h, axis=1)
            out[p] = np.where((valid_hrs >= 16) & has_8h, np.round(max_8h, 4), np.nan)
        else:
            out[p] = np.round(mean_24h, 4)

        # Station spread & active stations for primary pollutants
        if p in {"PM2.5", "PM10", "NO2"}:
            st_mat = get_mat(piv_stns, p)
            ss_mat = get_mat(piv_sstd, p)
            with np.errstate(invalid="ignore"):
                out[f"{p}_active_stns"] = np.nanmean(st_mat, axis=1)
                out[f"{p}_station_std"] = np.nanmean(ss_mat, axis=1)

        # Strictly Day-t intraday dynamics (available by 23:30 IST before tomorrow prediction)
        if p in DIURNAL_PARAMS:
            morning = mat[:, 6:11]    # 06:00-10:00 IST
            afternoon = mat[:, 12:17] # 12:00-16:00 IST
            evening = mat[:, 20:24]   # 20:00-23:00 IST
            last2h = mat[:, 22:24]    # 22:00-23:00 IST

            def safe_mean(sub: np.ndarray, min_ok: int) -> np.ndarray:
                cnt = np.sum(~np.isnan(sub), axis=1)
                with np.errstate(invalid="ignore"):
                    m = np.nanmean(sub, axis=1)
                return np.where(cnt >= min_ok, m, np.nan)

            m_avg = safe_mean(morning, 2)
            a_avg = safe_mean(afternoon, 2)
            e_avg = safe_mean(evening, 2)
            l2_avg = safe_mean(last2h, 1)

            with np.errstate(all="ignore"):
                p10 = np.nanpercentile(mat, 10, axis=1)
                p90 = np.nanpercentile(mat, 90, axis=1)
                h_std = np.nanstd(mat, axis=1)

            p10 = np.where(valid_hrs >= 12, p10, np.nan)
            p90 = np.where(valid_hrs >= 12, p90, np.nan)
            h_std = np.where(valid_hrs >= 12, h_std, np.nan)

            out[f"{p}_morning_06_10"] = np.round(m_avg, 4)
            out[f"{p}_afternoon_12_16"] = np.round(a_avg, 4)
            out[f"{p}_evening_20_23"] = np.round(e_avg, 4)
            out[f"{p}_last2h_22_23"] = np.round(l2_avg, 4)
            out[f"{p}_hourly_std"] = np.round(h_std, 4)
            out[f"{p}_diurnal_amp"] = np.round(p90 - p10, 4)
            out[f"{p}_evening_minus_mean"] = np.round(e_avg - out[p], 4)
            out[f"{p}_evening_minus_afternoon"] = np.round(e_avg - a_avg, 4)
            out[f"{p}_evening_ratio_afternoon"] = np.round(e_avg / np.clip(a_avg, 1.0, None), 4)

    # Vectorized row-wise official CPCB NAQI + sub-indices + evening pseudo-AQI momentum
    aqi_vals = []
    aqi_raw_vals = []
    dom_polls = []
    sec_polls = []
    valid_poll_cnts = []
    risk_tiers = []
    buckets = []
    eve_aqis = []
    sub_idx_cols: Dict[str, List[float]] = {p: [] for p in CORE_NAQI_POLLUTANTS}

    records = out.to_dict(orient="records")
    for row in records:
        p_dict = {p: row.get(p) for p in CORE_NAQI_POLLUTANTS}
        res = compute_cpcb_indian_aqi(p_dict, enforce_minimum_rule=True)
        aqi = res["aqi"]
        subs = res.get("sub_indices") or {}
        aqi_raw = res.get("aqi_raw")
        if aqi_raw is None and aqi is not None and subs:
            aqi_raw = float(max(subs.values()))
        aqi_vals.append(aqi)
        aqi_raw_vals.append(aqi_raw)
        dom_polls.append(res.get("dominant_pollutant"))
        sorted_subs = sorted(subs.items(), key=lambda kv: kv[1], reverse=True)
        sec_polls.append(sorted_subs[1][0] if len(sorted_subs) >= 2 else None)
        valid_poll_cnts.append(res.get("valid_pollutants", len(subs)))
        risk_tiers.append(map_risk_tier(aqi) if aqi is not None else np.nan)
        buckets.append(get_cpcb_category(aqi)["band"] if aqi is not None else None)
        for p in CORE_NAQI_POLLUTANTS:
            sub_idx_cols[p].append(subs.get(p, np.nan))

        # Evening 20:00-23:00 instantaneous AQI snapshot (uses available core pollutants at evening)
        eve_dict = {p: row.get(f"{p}_evening_20_23") if p in DIURNAL_PARAMS else row.get(p) for p in CORE_NAQI_POLLUTANTS}
        eve_subs = [calc_cpcb_sub_index(k, v) for k, v in eve_dict.items() if v is not None and not pd.isna(v)]
        eve_subs = [s for s in eve_subs if s is not None]
        eve_aqis.append(min(500.0, float(max(eve_subs))) if eve_subs else np.nan)

    out["AQI"] = aqi_vals
    out["AQI_raw"] = aqi_raw_vals
    out["AQI_capped_flag"] = (pd.to_numeric(out["AQI_raw"], errors="coerce") > 500.0).astype(int)
    out["dominant_pollutant"] = dom_polls
    out["secondary_pollutant"] = sec_polls
    out["valid_pollutants_count"] = valid_poll_cnts
    out["Risk_Tier"] = risk_tiers
    out["AQI_Bucket"] = buckets
    out["AQI_evening_20_23"] = np.round(eve_aqis, 2)
    out["AQI_evening_minus_daily"] = np.round(out["AQI_evening_20_23"] - pd.to_numeric(out["AQI"], errors="coerce"), 2)
    for p in CORE_NAQI_POLLUTANTS:
        out[f"sub_idx_{p}"] = np.round(sub_idx_cols[p], 2)

    return out


def build_xkdr_daily_dataset(force_shards: bool = False) -> Dict[str, Any]:
    """Build complete clean city-daily CPCB NAQI + diurnal dataset from XKDR 2015-2026 Parquet cache."""
    import warnings
    t0 = time.time()
    con = duckdb.connect(":memory:")
    con.execute("PRAGMA threads=2;")
    con.execute("PRAGMA memory_limit='6GB';")
    con.execute("PRAGMA preserve_insertion_order=false;")
    city_hourly_dir = DATA_PROCESSED_DIR / "_city_hourly_shards"
    existing_shards = sorted(city_hourly_dir.glob("city_hourly_*.parquet")) if city_hourly_dir.exists() else []
    if force_shards or len(existing_shards) < 12:
        print("Running year-sharded DuckDB station-to-city hourly aggregation across 152M rows...")
        city_hourly_glob = _build_all_city_hourly_parquets(city_hourly_dir, con)
        print(f"City hourly shards built in {time.time() - t0:.2f}s. Computing daily CPCB NAQI & diurnal dynamics...")
    else:
        city_hourly_glob = str(city_hourly_dir / "city_hourly_*.parquet")
        print(f"Reusing {len(existing_shards)} existing city hourly shards. Computing daily CPCB NAQI & diurnal dynamics...")

    city_frames: List[pd.DataFrame] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for idx, city in enumerate(TARGET_CITIES, 1):
            h_df = _city_hourly_aggregation(city, city_hourly_glob, con)
            d_df = _aggregate_one_city_daily(city, h_df)
            if not d_df.empty:
                city_frames.append(d_df)
            valid_aqi_n = int(d_df["AQI"].notna().sum()) if not d_df.empty else 0
            print(f"  [{idx:2d}/{len(TARGET_CITIES)}] {city:19s} | raw_days={len(d_df):4d} | valid_cpcb_aqi={valid_aqi_n:4d}")
    con.close()

    df_all = pd.concat(city_frames, ignore_index=True).sort_values(["City", "Date"]).reset_index(drop=True)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_pq = DATA_PROCESSED_DIR / "xkdr_cpcb_daily_v3.parquet"
    df_all.to_parquet(out_pq, index=False)

    # Compare overlapping 2015-2020 dates with legacy raw/city_day.csv
    legacy_path = PROJECT_ROOT / "data" / "raw" / "city_day.csv"
    overlap_audit: Dict[str, Any] = {"available": False}
    if legacy_path.exists():
        leg = pd.read_csv(legacy_path, usecols=["City", "Date", "PM2.5", "PM10", "CO", "AQI"])
        leg = leg.dropna(subset=["AQI"]).rename(columns={"AQI": "legacy_AQI", "PM2.5": "legacy_PM25"})
        cur = df_all.dropna(subset=["AQI"])[["City", "Date", "AQI", "PM2.5"]].rename(columns={"AQI": "xkdr_AQI", "PM2.5": "xkdr_PM25"})
        merged = cur.merge(leg, on=["City", "Date"], how="inner")
        if not merged.empty:
            corr_aqi = float(merged["xkdr_AQI"].corr(merged["legacy_AQI"]))
            mae_aqi = float(np.mean(np.abs(merged["xkdr_AQI"] - merged["legacy_AQI"])))
            corr_pm25 = float(merged["xkdr_PM25"].corr(merged["legacy_PM25"]))
            overlap_audit = {
                "available": True,
                "overlapping_city_days": int(len(merged)),
                "pearson_corr_aqi": round(corr_aqi, 4),
                "mae_aqi_diff": round(mae_aqi, 2),
                "pearson_corr_pm25": round(corr_pm25, 4),
                "note": "Differences reflect official spatial-median + 8h peak CO/O3 CPCB aggregation vs legacy raw daily means.",
            }

    valid_only = df_all.dropna(subset=["AQI"])
    summary = {
        "output_parquet": str(out_pq),
        "total_city_days": int(len(df_all)),
        "valid_cpcb_aqi_days": int(len(valid_only)),
        "dropped_invalid_cpcb_days": int(len(df_all) - len(valid_only)),
        "raw_aqi_above_500_count": int((pd.to_numeric(valid_only["AQI_raw"], errors="coerce") > 500.0).sum()),
        "date_range_valid": [str(valid_only["Date"].min()), str(valid_only["Date"].max())],
        "cities_with_valid_aqi": int(valid_only["City"].nunique()),
        "legacy_city_day_overlap": overlap_audit,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (DATA_PROCESSED_DIR / "xkdr_daily_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
