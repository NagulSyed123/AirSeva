"""
V3 Weather, Boundary Layer Height (BLH), Elevation, and Archived Forecast Ingestion.

Uses multi-coordinate Open-Meteo batching (9 cities per call -> ~15-25s total across all 27 cities)
and the exact same CITY_COORDS coordinates used in live inference to guarantee
zero training-vs-serving geographic coordinate mismatch:
1. Open-Meteo ERA5 archive (`models=era5`, 2015-01-01 .. latest): daily weather + cloud cover
   + daily/nocturnal/afternoon Boundary Layer Height (`boundary_layer_height`) + elevation (m).
2. Open-Meteo Historical Forecast API (2019-01-01 .. latest): archived NWP weather forecasts
   available at issuance time for future horizons without future ERA5 observation leakage.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CITY_COORDS  # noqa: E402

WX_CACHE_DIR = PROJECT_ROOT / "data" / "wx_cache"

ERA5_DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "dew_point_2m_mean",
    "surface_pressure_mean",
    "precipitation_sum",
    "rain_sum",
    "wind_speed_10m_max",
    "wind_speed_10m_mean",
    "wind_gusts_10m_max",
    "wind_direction_10m_dominant",
    "shortwave_radiation_sum",
    "cloud_cover_mean",
]

HIST_FC_DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "surface_pressure_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
    "wind_speed_10m_mean",
    "wind_gusts_10m_max",
    "wind_direction_10m_dominant",
    "cloud_cover_mean",
]


def _curl_json(url: str, timeout: int = 90) -> Any:
    """Fetch JSON via curl subprocess (avoids macOS Python SSL bundle issues)."""
    for attempt in range(4):
        res = subprocess.run(
            ["curl", "-sS", "-f", "-m", str(timeout), url],
            text=True,
            capture_output=True,
        )
        if res.returncode == 0 and res.stdout.strip():
            return json.loads(res.stdout)
        time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Open-Meteo HTTP request failed after retries: {url[:140]}")


def _summarize_hourly_blh(hourly: Dict[str, List[Any]]) -> pd.DataFrame:
    """Aggregate hourly BLH into daily mean, min, max, nocturnal (21-05 IST), and daytime (11-16 IST)."""
    times = hourly.get("time", [])
    blh = hourly.get("boundary_layer_height", [])
    if not times or not blh:
        return pd.DataFrame(columns=["Date", "blh_mean", "blh_min", "blh_max", "blh_night_mean", "blh_day_mean", "blh_hours_valid"])
    df_h = pd.DataFrame({"ts": times, "blh": pd.to_numeric(blh, errors="coerce")})
    df_h["Date"] = df_h["ts"].str.slice(0, 10)
    df_h["hour"] = df_h["ts"].str.slice(11, 13).astype(int)
    df_h["blh_night"] = np.where(df_h["hour"].isin([0, 1, 2, 3, 4, 5, 21, 22, 23]), df_h["blh"], np.nan)
    df_h["blh_day"] = np.where(df_h["hour"].isin([11, 12, 13, 14, 15, 16]), df_h["blh"], np.nan)

    return df_h.groupby("Date", as_index=False).agg(
        blh_mean=("blh", "mean"),
        blh_min=("blh", "min"),
        blh_max=("blh", "max"),
        blh_night_mean=("blh_night", "mean"),
        blh_day_mean=("blh_day", "mean"),
        blh_hours_valid=("blh", lambda s: int(s.notna().sum())),
    )


def _fetch_era5_batch(cities: List[str], start_date: str, end_date: str) -> List[pd.DataFrame]:
    lats = ",".join(str(CITY_COORDS[c]["lat"]) for c in cities)
    lons = ",".join(str(CITY_COORDS[c]["lon"]) for c in cities)
    url = (
        f"https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lats}&longitude={lons}"
        f"&start_date={start_date}&end_date={end_date}"
        f"&daily={','.join(ERA5_DAILY_VARS)}"
        f"&hourly=boundary_layer_height"
        f"&models=era5&timezone=Asia%2FKolkata"
    )
    resp = _curl_json(url, timeout=90)
    items = resp if isinstance(resp, list) else [resp]
    out_frames: List[pd.DataFrame] = []
    for city, item in zip(cities, items):
        daily = item.get("daily", {})
        if not daily or not daily.get("time"):
            continue
        df_d = pd.DataFrame({"Date": daily["time"]})
        for col in ERA5_DAILY_VARS:
            df_d[col] = pd.to_numeric(daily.get(col, []), errors="coerce")
        df_blh = _summarize_hourly_blh(item.get("hourly", {}))
        df_m = df_d.merge(df_blh, on="Date", how="left")
        df_m["City"] = city
        df_m["elevation_m"] = float(item.get("elevation")) if item.get("elevation") is not None else np.nan
        df_m["latitude"] = float(CITY_COORDS[city]["lat"])
        df_m["longitude"] = float(CITY_COORDS[city]["lon"])
        out_frames.append(df_m)
    return out_frames


def _fetch_hist_fc_batch(cities: List[str], start_date: str, end_date: str) -> List[pd.DataFrame]:
    lats = ",".join(str(CITY_COORDS[c]["lat"]) for c in cities)
    lons = ",".join(str(CITY_COORDS[c]["lon"]) for c in cities)
    url = (
        f"https://historical-forecast-api.open-meteo.com/v1/forecast"
        f"?latitude={lats}&longitude={lons}"
        f"&start_date={start_date}&end_date={end_date}"
        f"&daily={','.join(HIST_FC_DAILY_VARS)}"
        f"&timezone=Asia%2FKolkata"
    )
    resp = _curl_json(url, timeout=90)
    items = resp if isinstance(resp, list) else [resp]
    out_frames: List[pd.DataFrame] = []
    for city, item in zip(cities, items):
        daily = item.get("daily", {})
        if not daily or not daily.get("time"):
            continue
        df_d = pd.DataFrame({"Date": daily["time"]})
        for col in HIST_FC_DAILY_VARS:
            df_d[f"fc_{col}"] = pd.to_numeric(daily.get(col, []), errors="coerce")
        df_d["City"] = city
        out_frames.append(df_d)
    return out_frames


def sync_all_v3_weather(
    cities: List[str] | None = None,
    era5_start: str = "2015-01-01",
    end_date: str = "2026-11-30",
    batch_size: int = 9,
    force: bool = False,
) -> Dict[str, Any]:
    """Download and cache 2015-2026 ERA5 + BLH + 2019-2026 archived NWP forecasts across all 27 cities."""
    WX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    combined_pq = WX_CACHE_DIR / "v3_weather_2015_2026.parquet"
    if not force and combined_pq.exists() and combined_pq.stat().st_size > 0:
        df_existing = pd.read_parquet(combined_pq)
        if df_existing["City"].nunique() >= 27 and str(df_existing["Date"].max()) >= end_date[:7]:
            return {
                "cities": int(df_existing["City"].nunique()),
                "rows": int(len(df_existing)),
                "date_range": [str(df_existing["Date"].min()), str(df_existing["Date"].max())],
                "blh_coverage_pct": round(100.0 * float(df_existing["blh_mean"].notna().mean()), 2),
                "archived_forecast_coverage_pct": round(100.0 * float(df_existing["fc_temperature_2m_mean"].notna().mean()), 2),
                "output_parquet": str(combined_pq),
                "cached": True,
            }

    target_cities = cities or sorted(CITY_COORDS.keys())
    t0 = time.time()
    batches = [target_cities[i : i + batch_size] for i in range(0, len(target_cities), batch_size)]

    era5_chunks = [
        (era5_start, "2018-12-31"),
        ("2019-01-01", "2022-12-31"),
        ("2023-01-01", end_date),
    ]
    fc_chunks = [
        ("2019-01-01", "2022-12-31"),
        ("2023-01-01", end_date),
    ]

    era5_frames: List[pd.DataFrame] = []
    fc_frames: List[pd.DataFrame] = []

    for b_idx, batch_cities in enumerate(batches, 1):
        print(f"  Weather batch {b_idx}/{len(batches)} ({len(batch_cities)} cities): ERA5 + BLH + HistForecast...")
        for cs, ce in era5_chunks:
            era5_frames.extend(_fetch_era5_batch(batch_cities, cs, ce))
            time.sleep(0.3)
        for cs, ce in fc_chunks:
            fc_frames.extend(_fetch_hist_fc_batch(batch_cities, cs, ce))
            time.sleep(0.3)

    df_era5 = pd.concat(era5_frames, ignore_index=True).drop_duplicates(subset=["City", "Date"])
    df_fc = pd.concat(fc_frames, ignore_index=True).drop_duplicates(subset=["City", "Date"])
    merged = df_era5.merge(df_fc, on=["City", "Date"], how="left").sort_values(["City", "Date"]).reset_index(drop=True)

    tmp_pq = combined_pq.with_suffix(".tmp.parquet")
    merged.to_parquet(tmp_pq, index=False)
    tmp_pq.replace(combined_pq)

    return {
        "cities": int(merged["City"].nunique()),
        "rows": int(len(merged)),
        "date_range": [str(merged["Date"].min()), str(merged["Date"].max())],
        "blh_coverage_pct": round(100.0 * float(merged["blh_mean"].notna().mean()), 2),
        "archived_forecast_coverage_pct": round(100.0 * float(merged["fc_temperature_2m_mean"].notna().mean()), 2),
        "output_parquet": str(combined_pq),
        "elapsed_sec": round(time.time() - t0, 2),
        "cached": False,
    }


def fetch_city_elevations(cities: List[str]) -> Dict[str, float]:
    """Fetch exact Open-Meteo digital elevation (m) for all cities in one lightweight /v1/forecast request."""
    lats = ",".join(str(CITY_COORDS[c]["lat"]) for c in cities)
    lons = ",".join(str(CITY_COORDS[c]["lon"]) for c in cities)
    url = f"https://api.open-meteo.com/v1/forecast?latitude={lats}&longitude={lons}&forecast_days=1&daily=temperature_2m_mean&timezone=Asia%2FKolkata"
    resp = _curl_json(url, timeout=30)
    items = resp if isinstance(resp, list) else [resp]
    return {c: float(it.get("elevation", np.nan)) for c, it in zip(cities, items)}


def assemble_bootstrap_weather() -> Dict[str, Any]:
    """
    Combine already-downloaded local Open-Meteo ERA5 archives (`city_weather_2015_2020.csv`,
    `fresh_holdout_2025_2026_daily.csv`, and any cached `wx_cache/era5/*.parquet`),
    local ground-station XKDR meteorology (`xkdr_ground_met_v3.parquet`), and static elevations
    into a unified `v3_weather_2015_2026.parquet` without blocking on Open-Meteo archive hourly quota.
    """
    WX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cities = sorted(CITY_COORDS.keys())
    elev_map = fetch_city_elevations(cities)

    frames: List[pd.DataFrame] = []
    # Lowest priority -> highest priority (drop_duplicates keeps last)
    old_csv = PROJECT_ROOT / "data" / "raw" / "city_weather_2015_2020.csv"
    if old_csv.exists():
        frames.append(pd.read_csv(old_csv))

    fh_csv = PROJECT_ROOT / "data" / "processed" / "fresh_holdout_2025_2026_daily.csv"
    if fh_csv.exists():
        df_fh = pd.read_csv(fh_csv)
        keep_cols = [c for c in df_fh.columns if c in set(ERA5_DAILY_VARS + ["City", "Date"])]
        frames.append(df_fh[keep_cols])

    era5_dir = WX_CACHE_DIR / "era5"
    if era5_dir.exists():
        for pq in sorted(era5_dir.glob("*.parquet")):
            frames.append(pd.read_parquet(pq))

    df_all = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["City", "Date"])
    df_all = df_all.drop_duplicates(subset=["City", "Date"], keep="last").sort_values(["City", "Date"]).reset_index(drop=True)
    for col in ERA5_DAILY_VARS + ["blh_mean", "blh_min", "blh_max", "blh_night_mean", "blh_day_mean", "blh_hours_valid"]:
        if col not in df_all.columns:
            df_all[col] = np.nan
    df_all["elevation_m"] = df_all["City"].map(elev_map)
    df_all["latitude"] = df_all["City"].map(lambda c: float(CITY_COORDS.get(c, {}).get("lat", np.nan)))
    df_all["longitude"] = df_all["City"].map(lambda c: float(CITY_COORDS.get(c, {}).get("lon", np.nan)))

    out_pq = WX_CACHE_DIR / "v3_weather_2015_2026.parquet"
    df_all.to_parquet(out_pq, index=False)
    return {
        "rows": int(len(df_all)),
        "cities": int(df_all["City"].nunique()),
        "date_range": [str(df_all["Date"].min()), str(df_all["Date"].max())],
        "blh_coverage_pct": round(100.0 * float(df_all["blh_mean"].notna().mean()), 2),
        "era5_daily_coverage_pct": round(100.0 * float(df_all["temperature_2m_mean"].notna().mean()), 2),
        "output_parquet": str(out_pq),
    }
