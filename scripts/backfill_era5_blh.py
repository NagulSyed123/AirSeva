"""
Rate-limit-safe Open-Meteo V3 Weather Backfill:
Fetches & incrementally caches:
1. Missing 2020-07-01 .. 2025-10-01 ERA5 daily meteorology (incl. cloud_cover_mean)
2. 2022-01-01 .. 2026-11-30 Archived NWP Next-Day Forecasts (historical-forecast-api)
3. 2022-01-01 .. 2026-11-08 ERA5 Boundary Layer Height (BLH day/night/min/max)
Merges cleanly into data/wx_cache/v3_weather_2015_2026.parquet.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CITY_COORDS  # noqa: E402
from src.v3_weather_pipeline import WX_CACHE_DIR, _summarize_hourly_blh  # noqa: E402

BACKFILL_DIR = WX_CACHE_DIR / "v3_backfill"


def curl_with_backoff(url: str) -> List[Dict[str, Any]]:
    for attempt in range(5):
        r = subprocess.run(["curl", "-sS", "-m", "75", url], text=True, capture_output=True)
        txt = r.stdout.strip()
        if txt:
            d = json.loads(txt)
            if isinstance(d, dict) and d.get("error"):
                reason = str(d.get("reason", ""))
                if "Minutely" in reason:
                    print(f"  [Rate-Limit] Minutely cap hit; sleeping 63s (attempt {attempt+1}/5)...", flush=True)
                    time.sleep(63)
                    continue
                raise RuntimeError(f"Open-Meteo API error: {reason}")
            return d if isinstance(d, list) else [d]
        time.sleep(3)
    raise RuntimeError(f"Failed Open-Meteo call after retries: {url[:120]}")


def fetch_or_load_chunk(tag: str, fetch_fn) -> pd.DataFrame:
    BACKFILL_DIR.mkdir(parents=True, exist_ok=True)
    pq = BACKFILL_DIR / f"{tag}.parquet"
    if pq.exists() and pq.stat().st_size > 0:
        return pd.read_parquet(pq)
    df = fetch_fn()
    tmp = pq.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(pq)
    return df


def run_backfill() -> None:
    cities = sorted(CITY_COORDS.keys())
    batches_9 = [cities[i : i + 9] for i in range(0, len(cities), 9)]

    era5_daily_vars = [
        "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
        "relative_humidity_2m_mean", "dew_point_2m_mean", "surface_pressure_mean",
        "precipitation_sum", "rain_sum", "wind_speed_10m_max", "wind_speed_10m_mean",
        "wind_gusts_10m_max", "wind_direction_10m_dominant", "shortwave_radiation_sum", "cloud_cover_mean",
    ]

    # 1. Missing ERA5 daily (2020-07-01 .. 2025-10-01)
    era5_frames = []
    for bi, b in enumerate(batches_9, 1):
        def _do_e(b_c=b):
            lats = ",".join(str(CITY_COORDS[c]["lat"]) for c in b_c)
            lons = ",".join(str(CITY_COORDS[c]["lon"]) for c in b_c)
            url = (
                f"https://archive-api.open-meteo.com/v1/archive?latitude={lats}&longitude={lons}"
                f"&start_date=2020-07-01&end_date=2025-10-01"
                f"&daily={','.join(era5_daily_vars)}&models=era5&timezone=Asia%2FKolkata"
            )
            items = curl_with_backoff(url)
            out = []
            for c, it in zip(b_c, items):
                dy = it.get("daily", {})
                if dy and dy.get("time"):
                    df_d = pd.DataFrame({"Date": dy["time"], "City": c})
                    for col in era5_daily_vars:
                        df_d[col] = pd.to_numeric(dy.get(col, []), errors="coerce")
                    out.append(df_d)
            time.sleep(20)
            return pd.concat(out, ignore_index=True)

        df_chunk = fetch_or_load_chunk(f"era5_daily_b{bi}", _do_e)
        era5_frames.append(df_chunk)
        print(f"ERA5 daily 2020-2025 batch {bi}/{len(batches_9)} ready ({len(df_chunk)} rows)", flush=True)

    # 2. Archived NWP Daily Forecasts (2022-01-01 .. 2026-11-30)
    fc_vars = ["temperature_2m_mean", "relative_humidity_2m_mean", "surface_pressure_mean", "precipitation_sum", "wind_speed_10m_mean", "wind_direction_10m_dominant", "cloud_cover_mean"]
    fc_frames = []
    for bi, b in enumerate(batches_9, 1):
        def _do_fc(b_c=b):
            lats = ",".join(str(CITY_COORDS[c]["lat"]) for c in b_c)
            lons = ",".join(str(CITY_COORDS[c]["lon"]) for c in b_c)
            url = (
                f"https://historical-forecast-api.open-meteo.com/v1/forecast?latitude={lats}&longitude={lons}"
                f"&start_date=2022-01-01&end_date=2026-11-30&daily={','.join(fc_vars)}&timezone=Asia%2FKolkata"
            )
            items = curl_with_backoff(url)
            out = []
            for c, it in zip(b_c, items):
                dy = it.get("daily", {})
                if dy and dy.get("time"):
                    df_d = pd.DataFrame({"Date": dy["time"], "City": c})
                    for col in fc_vars:
                        df_d[f"fc_{col}"] = pd.to_numeric(dy.get(col, []), errors="coerce")
                    out.append(df_d)
            time.sleep(20)
            return pd.concat(out, ignore_index=True)

        df_chunk = fetch_or_load_chunk(f"hist_fc_b{bi}", _do_fc)
        fc_frames.append(df_chunk)
        print(f"HistForecast 2022-2026 batch {bi}/{len(batches_9)} ready ({len(df_chunk)} rows)", flush=True)

    # 3. ERA5 Boundary Layer Height (BLH) 2022-01-01 .. 2026-11-08 (6 chunks of 4-5 cities)
    blh_frames = []
    batches_5 = [cities[i : i + 5] for i in range(0, len(cities), 5)]
    for bi, b in enumerate(batches_5, 1):
        def _do_blh(b_c=b):
            lats = ",".join(str(CITY_COORDS[c]["lat"]) for c in b_c)
            lons = ",".join(str(CITY_COORDS[c]["lon"]) for c in b_c)
            url = (
                f"https://archive-api.open-meteo.com/v1/archive?latitude={lats}&longitude={lons}"
                f"&start_date=2022-01-01&end_date=2026-11-08&hourly=boundary_layer_height&models=era5&timezone=Asia%2FKolkata"
            )
            items = curl_with_backoff(url)
            out = []
            for c, it in zip(b_c, items):
                dfb = _summarize_hourly_blh(it.get("hourly", {}))
                dfb["City"] = c
                out.append(dfb)
            time.sleep(22)
            return pd.concat(out, ignore_index=True)

        df_chunk = fetch_or_load_chunk(f"blh_b{bi}", _do_blh)
        blh_frames.append(df_chunk)
        print(f"ERA5 BLH 2022-2026 batch {bi}/{len(batches_5)} ready ({len(df_chunk)} rows)", flush=True)

    base_pq = WX_CACHE_DIR / "v3_weather_2015_2026.parquet"
    df_base = pd.read_parquet(base_pq)
    df_e20 = pd.concat(era5_frames, ignore_index=True)
    df_fc = pd.concat(fc_frames, ignore_index=True).drop_duplicates(["City", "Date"])
    df_blh = pd.concat(blh_frames, ignore_index=True).drop_duplicates(["City", "Date"])

    merged = df_base.merge(df_e20, on=["City", "Date"], how="outer", suffixes=("", "_new"))
    for col in era5_daily_vars:
        new_c = f"{col}_new"
        if new_c in merged.columns:
            merged[col] = merged[col].combine_first(merged[new_c])
            merged.drop(columns=[new_c], inplace=True)

    merged = merged.drop(columns=[c for c in ["blh_mean", "blh_min", "blh_max", "blh_night_mean", "blh_day_mean", "blh_hours_valid"] if c in merged.columns], errors="ignore")
    merged = merged.merge(df_blh, on=["City", "Date"], how="left")
    merged = merged.drop(columns=[c for c in merged.columns if c.startswith("fc_")], errors="ignore")
    merged = merged.merge(df_fc, on=["City", "Date"], how="left")

    for sc in ["elevation_m", "latitude", "longitude"]:
        merged[sc] = merged.groupby("City")[sc].ffill().bfill()
    merged["latitude"] = merged["City"].map(lambda c: float(CITY_COORDS[c]["lat"]))
    merged["longitude"] = merged["City"].map(lambda c: float(CITY_COORDS[c]["lon"]))

    merged = merged.drop_duplicates(["City", "Date"]).sort_values(["City", "Date"]).reset_index(drop=True)
    tmp_pq = base_pq.with_suffix(".tmp.parquet")
    merged.to_parquet(tmp_pq, index=False)
    tmp_pq.replace(base_pq)
    print(
        f"COMPLETE v3_weather_2015_2026.parquet: rows={len(merged):,}, "
        f"temp={merged['temperature_2m_mean'].notna().mean()*100:.1f}%, "
        f"blh={merged['blh_mean'].notna().mean()*100:.1f}%, "
        f"hist_fc={merged['fc_temperature_2m_mean'].notna().mean()*100:.1f}%"
    )


if __name__ == "__main__":
    run_backfill()
