"""
AirSeva V3.3 — Complete Open-Meteo Data Backfill:
1. Missing ERA5 daily batch 3/3 (2020-07-01 .. 2025-10-01) -> merges with cached b1/b2.
2. Archived Next-Day NWP Forecasts (historical-forecast-api 2022-01-01 .. 2026-11-30).
3. Complete 2015-2026 ERA5 Boundary Layer Height (BLH) with strict diurnal separation:
   - blh_mean, blh_min, blh_max, blh_night_mean, blh_day_mean
   - blh_eve_20_23 (20..23h IST, 23:00 IST issuance)
   - blh_early_00_05 (00..05h IST of date d; shifted -1 ONLY for 06:00 IST same-day model!)
4. Open-Meteo CAMS Dust & Aerosol Optical Depth (2022-08-04 .. 2026-11-08) across 27 cities.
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
from src.v3_weather_pipeline import WX_CACHE_DIR  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

BACKFILL_DIR = WX_CACHE_DIR / "v3_backfill"
CAMS_DUST_DIR = WX_CACHE_DIR / "v33_cams_dust"


def curl_with_backoff(url: str, min_sleep: float = 20.0) -> List[Dict[str, Any]]:
    for attempt in range(6):
        r = subprocess.run(["curl", "-sS", "-m", "120", url], text=True, capture_output=True)
        txt = (r.stdout or "").strip()
        if txt:
            d = json.loads(txt)
            if isinstance(d, dict) and d.get("error"):
                reason = str(d.get("reason", ""))
                if "Minutely" in reason or "rate limit" in reason.lower():
                    print(f"  [Rate-Limit] {reason}; sleeping 65s (attempt {attempt+1}/6)...", flush=True)
                    time.sleep(65)
                    continue
                raise RuntimeError(f"Open-Meteo API error: {reason}")
            time.sleep(min_sleep)
            return d if isinstance(d, list) else [d]
        time.sleep(5)
    raise RuntimeError(f"Open-Meteo request failed after retries: {url[:120]}")


def fetch_or_load_chunk(directory: Path, tag: str, fetch_fn) -> pd.DataFrame:
    directory.mkdir(parents=True, exist_ok=True)
    pq = directory / f"{tag}.parquet"
    if pq.exists() and pq.stat().st_size > 0:
        return pd.read_parquet(pq)
    df = fetch_fn()
    tmp = pq.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(pq)
    return df


def summarize_hourly_blh_v33(hourly: Dict[str, List[Any]]) -> pd.DataFrame:
    times = hourly.get("time", [])
    blh = hourly.get("boundary_layer_height", [])
    cols = [
        "Date", "blh_mean", "blh_min", "blh_max", "blh_night_mean",
        "blh_day_mean", "blh_eve_20_23", "blh_early_00_05", "blh_hours_valid",
    ]
    if not times or not blh:
        return pd.DataFrame(columns=cols)
    df_h = pd.DataFrame({"ts": times, "blh": pd.to_numeric(blh, errors="coerce")})
    df_h["Date"] = df_h["ts"].str.slice(0, 10)
    df_h["hour"] = df_h["ts"].str.slice(11, 13).astype(int)
    df_h["blh_night"] = np.where(df_h["hour"].isin([0, 1, 2, 3, 4, 5, 21, 22, 23]), df_h["blh"], np.nan)
    df_h["blh_day"] = np.where(df_h["hour"].isin([11, 12, 13, 14, 15, 16]), df_h["blh"], np.nan)
    df_h["blh_eve"] = np.where(df_h["hour"].isin([20, 21, 22, 23]), df_h["blh"], np.nan)
    df_h["blh_early"] = np.where(df_h["hour"].isin([0, 1, 2, 3, 4, 5]), df_h["blh"], np.nan)
    return df_h.groupby("Date", as_index=False).agg(
        blh_mean=("blh", "mean"),
        blh_min=("blh", "min"),
        blh_max=("blh", "max"),
        blh_night_mean=("blh_night", "mean"),
        blh_day_mean=("blh_day", "mean"),
        blh_eve_20_23=("blh_eve", "mean"),
        blh_early_00_05=("blh_early", "mean"),
        blh_hours_valid=("blh", "count"),
    )


def summarize_cams_dust(hourly: Dict[str, List[Any]], city: str) -> pd.DataFrame:
    times = hourly.get("time", [])
    dust = hourly.get("dust", [])
    aod = hourly.get("aerosol_optical_depth", [])
    if not times:
        return pd.DataFrame(columns=["City", "Date", "cams_dust_mean", "cams_dust_max", "cams_dust_eve", "cams_aod_mean", "cams_aod_max", "cams_aod_eve"])
    df_h = pd.DataFrame({
        "ts": times,
        "dust": pd.to_numeric(dust, errors="coerce"),
        "aod": pd.to_numeric(aod, errors="coerce"),
    })
    df_h["Date"] = df_h["ts"].str.slice(0, 10)
    df_h["hour"] = df_h["ts"].str.slice(11, 13).astype(int)
    df_h["dust_eve"] = np.where(df_h["hour"].isin([20, 21, 22, 23]), df_h["dust"], np.nan)
    df_h["aod_eve"] = np.where(df_h["hour"].isin([20, 21, 22, 23]), df_h["aod"], np.nan)
    out = df_h.groupby("Date", as_index=False).agg(
        cams_dust_mean=("dust", "mean"),
        cams_dust_max=("dust", "max"),
        cams_dust_eve=("dust_eve", "mean"),
        cams_aod_mean=("aod", "mean"),
        cams_aod_max=("aod", "max"),
        cams_aod_eve=("aod_eve", "mean"),
    )
    out["City"] = city
    return out


def main() -> None:
    t0 = time.time()
    cities = sorted(CITY_COORDS.keys())
    batches_9 = [cities[i : i + 9] for i in range(0, len(cities), 9)]

    era5_daily_vars = [
        "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
        "relative_humidity_2m_mean", "dew_point_2m_mean", "surface_pressure_mean",
        "precipitation_sum", "rain_sum", "wind_speed_10m_max", "wind_speed_10m_mean",
        "wind_gusts_10m_max", "wind_direction_10m_dominant", "shortwave_radiation_sum", "cloud_cover_mean",
    ]
    # 1. ERA5 Daily 2020-07..2025-10 (reuses cached b1 & b2, downloads only b3!)
    era5_frames = []
    for bi, b in enumerate(batches_9, 1):
        def _do_e(b_c=b):
            lats = ",".join(str(CITY_COORDS[c]["lat"]) for c in b_c)
            lons = ",".join(str(CITY_COORDS[c]["lon"]) for c in b_c)
            url = (
                f"https://archive-api.open-meteo.com/v1/archive?latitude={lats}&longitude={lons}"
                f"&start_date=2020-07-01&end_date=2025-10-01&daily={','.join(era5_daily_vars)}&models=era5&timezone=Asia%2FKolkata"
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
            return pd.concat(out, ignore_index=True)
        dfc = fetch_or_load_chunk(BACKFILL_DIR, f"era5_daily_b{bi}", _do_e)
        era5_frames.append(dfc)
        print(f"[1/4] ERA5 daily batch {bi}/{len(batches_9)} ready ({len(dfc):,} rows)", flush=True)

    # 1b. Complete Vijayawada ERA5 daily 2015-01-01 .. 2026-11-08 (missing in original v3_weather_2015_2026)
    def _do_vja():
        vc = CITY_COORDS["Vijayawada"]
        url = (
            f"https://archive-api.open-meteo.com/v1/archive?latitude={vc['lat']}&longitude={vc['lon']}"
            f"&start_date=2015-01-01&end_date=2026-11-08&daily={','.join(era5_daily_vars)}&models=era5&timezone=Asia%2FKolkata"
        )
        items = curl_with_backoff(url, min_sleep=5.0)
        it = items[0]
        dy = it.get("daily", {})
        df_d = pd.DataFrame({"Date": dy["time"], "City": "Vijayawada"})
        for col in era5_daily_vars:
            df_d[col] = pd.to_numeric(dy.get(col, []), errors="coerce")
        return df_d

    dfc_vja = fetch_or_load_chunk(BACKFILL_DIR, "era5_daily_vijayawada_full", _do_vja)
    era5_frames.append(dfc_vja)
    print(f"[1b/4] ERA5 daily Vijayawada 2015-2026 ready ({len(dfc_vja):,} rows)", flush=True)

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
            return pd.concat(out, ignore_index=True)
        dfc = fetch_or_load_chunk(BACKFILL_DIR, f"hist_fc_b{bi}", _do_fc)
        fc_frames.append(dfc)
        print(f"[2/4] Archived NWP forecast batch {bi}/{len(batches_9)} ready ({len(dfc):,} rows)", flush=True)

    # 3. Complete ERA5 Boundary Layer Height (2015-01-01 .. 2026-11-08 -> 100% coverage!)
    blh_frames = []
    for period_tag, s_d, e_d in [
        ("1518", "2015-01-01", "2018-12-31"),
        ("1922", "2019-01-01", "2022-12-31"),
        ("2326", "2023-01-01", "2026-11-08"),
    ]:
        for bi, b in enumerate(batches_9, 1):
            def _do_blh(b_c=b, sd=s_d, ed=e_d):
                lats = ",".join(str(CITY_COORDS[c]["lat"]) for c in b_c)
                lons = ",".join(str(CITY_COORDS[c]["lon"]) for c in b_c)
                url = (
                    f"https://archive-api.open-meteo.com/v1/archive?latitude={lats}&longitude={lons}"
                    f"&start_date={sd}&end_date={ed}&hourly=boundary_layer_height&models=era5&timezone=Asia%2FKolkata"
                )
                items = curl_with_backoff(url, min_sleep=22.0)
                out = []
                for c, it in zip(b_c, items):
                    dfb = summarize_hourly_blh_v33(it.get("hourly", {}))
                    dfb["City"] = c
                    out.append(dfb)
                return pd.concat(out, ignore_index=True)
            dfc = fetch_or_load_chunk(BACKFILL_DIR, f"blh_v33_{period_tag}_b{bi}", _do_blh)
            blh_frames.append(dfc)
            print(f"[3/4] ERA5 BLH {period_tag} batch {bi}/{len(batches_9)} ready ({len(dfc):,} rows)", flush=True)

    # 4. Open-Meteo CAMS Dust & Aerosol Optical Depth (2022-08-04 .. 2026-11-08)
    dust_frames = []
    for bi, b in enumerate(batches_9, 1):
        def _do_dust(b_c=b):
            lats = ",".join(str(CITY_COORDS[c]["lat"]) for c in b_c)
            lons = ",".join(str(CITY_COORDS[c]["lon"]) for c in b_c)
            url = (
                f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={lats}&longitude={lons}"
                f"&start_date=2022-08-04&end_date=2026-11-08&hourly=dust,aerosol_optical_depth&timezone=Asia%2FKolkata"
            )
            items = curl_with_backoff(url, min_sleep=18.0)
            out = [summarize_cams_dust(it.get("hourly", {}), c) for c, it in zip(b_c, items)]
            return pd.concat(out, ignore_index=True)
        dfc = fetch_or_load_chunk(CAMS_DUST_DIR, f"cams_dust_b{bi}", _do_dust)
        dust_frames.append(dfc)
        print(f"[4/4] CAMS Dust & AOD batch {bi}/{len(batches_9)} ready ({len(dfc):,} rows)", flush=True)

    # Assemble complete v33_weather_blh_2015_2026.parquet
    base_pq = WX_CACHE_DIR / "v3_weather_2015_2026.parquet"
    df_base = pd.read_parquet(base_pq)
    df_e20 = pd.concat(era5_frames, ignore_index=True).drop_duplicates(["City", "Date"])
    df_fc = pd.concat(fc_frames, ignore_index=True).drop_duplicates(["City", "Date"])
    df_blh = pd.concat(blh_frames, ignore_index=True).drop_duplicates(["City", "Date"])

    merged = df_base.merge(df_e20, on=["City", "Date"], how="outer", suffixes=("", "_new"))
    for col in era5_daily_vars:
        new_c = f"{col}_new"
        if new_c in merged.columns:
            merged[col] = merged[col].combine_first(merged[new_c])
            merged.drop(columns=[new_c], inplace=True)

    merged = merged.drop(columns=[c for c in ["blh_mean", "blh_min", "blh_max", "blh_night_mean", "blh_day_mean", "blh_eve_20_23", "blh_early_00_05", "blh_hours_valid"] if c in merged.columns], errors="ignore")
    merged = merged.merge(df_blh, on=["City", "Date"], how="outer")
    merged = merged.drop(columns=[c for c in merged.columns if c.startswith("fc_")], errors="ignore")
    merged = merged.merge(df_fc, on=["City", "Date"], how="outer")

    merged["latitude"] = merged["City"].map(lambda c: float(CITY_COORDS[c]["lat"]))
    merged["longitude"] = merged["City"].map(lambda c: float(CITY_COORDS[c]["lon"]))
    for sc in ["elevation_m"]:
        if sc in merged.columns:
            merged[sc] = merged.groupby("City")[sc].ffill().bfill()
    merged = merged.drop_duplicates(["City", "Date"]).sort_values(["City", "Date"]).reset_index(drop=True)

    out_wx = WX_CACHE_DIR / "v33_weather_blh_2015_2026.parquet"
    tmp_wx = out_wx.with_suffix(".tmp.parquet")
    merged.to_parquet(tmp_wx, index=False)
    tmp_wx.replace(out_wx)

    df_dust = pd.concat(dust_frames, ignore_index=True).drop_duplicates(["City", "Date"]).sort_values(["City", "Date"]).reset_index(drop=True)
    out_dust = DATA_PROCESSED_DIR / "v33_cams_dust_aod_2022_2026.parquet"
    tmp_dust = out_dust.with_suffix(".tmp.parquet")
    df_dust.to_parquet(tmp_dust, index=False)
    tmp_dust.replace(out_dust)

    print(
        f"\nCOMPLETE V3.3 OPEN-METEO PIPELINE in {time.time()-t0:.1f}s!\n"
        f"  v33_weather_blh_2015_2026.parquet -> rows={len(merged):,}, cities={merged['City'].nunique()}, "
        f"temp={merged['temperature_2m_mean'].notna().mean()*100:.1f}%, blh={merged['blh_mean'].notna().mean()*100:.1f}%, "
        f"hist_fc={merged['fc_temperature_2m_mean'].notna().mean()*100:.1f}%\n"
        f"  v33_cams_dust_aod_2022_2026.parquet -> rows={len(df_dust):,}, dust={df_dust['cams_dust_mean'].notna().mean()*100:.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
