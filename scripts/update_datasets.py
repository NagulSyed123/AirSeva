"""
Reusable CLI dataset acquisition, fresh holdout dataset builder & freshness checker for Air Seva.
Downloads recent daily environmental & meteorological records via Open-Meteo CAMS + ERA5 APIs,
saves cleaned incremental outputs and multi-month fresh chronological holdout datasets into data/processed/,
and updates SQLite & provenance manifest.
"""

import argparse
import os
import sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from config import CITY_COORDS, DATA_PROCESSED_DIR
from src.data_loader import build_provenance_manifest
from src.database import AirSevaDatabase
from src.location_service import LocationService
from src.weather_fetcher import (
    _aggregate_open_meteo_hourly_aq,
    fetch_historical_cams_range,
    fetch_historical_weather_range,
    fetch_recent_city_observations,
    query_optional_openaq_latest,
    query_optional_xkdr_status,
)


def download_fresh_chronological_holdout(
    start_date: str = "2025-10-01",
    end_date: str = None,
) -> str:
    """
    Fetch genuine out-of-time multi-season environmental + ERA5 weather observations
    for all 26 CPCB-supported cities across (start_date .. yesterday IST),
    applying identical CPCB 24h/8h averaging and training-aligned pollutant/weather schemas.
    """
    if end_date is None:
        end_date = (datetime.now(ZoneInfo("Asia/Kolkata")).date() - timedelta(days=2)).strftime("%Y-%m-%d")

    cutoff_str = f"{end_date}T23:00"
    supported_cities = [c for c, meta in sorted(CITY_COORDS.items()) if meta.get("in_city_day")]
    all_rows = []

    print(f"Downloading fresh chronological holdout ({start_date} .. {end_date}) across {len(supported_cities)} cities...")
    for idx, city in enumerate(supported_cities, 1):
        try:
            aq_json = fetch_historical_cams_range(city, start_date=start_date, end_date=end_date)
            wx_json = fetch_historical_weather_range(city, start_date=start_date, end_date=end_date)
        except Exception as exc:
            print(f"  [WARN] {city} failed: {exc}")
            continue

        daily_aq, _, _ = _aggregate_open_meteo_hourly_aq(aq_json, cutoff_ts_str=cutoff_str)
        wx_daily = wx_json.get("daily", {})
        wx_dates = wx_daily.get("time", [])
        wx_fields = [k for k in wx_daily.keys() if k != "time"]
        wx_by_date = {
            d_str: {f: wx_daily[f][i] for f in wx_fields}
            for i, d_str in enumerate(wx_dates)
        }

        for rec in daily_aq:
            d_str = rec["date"]
            if rec.get("AQI") is None or d_str not in wx_by_date:
                continue
            wx_rec = wx_by_date[d_str]
            all_rows.append({
                "City": city,
                "Date": d_str,
                "PM2.5": rec["PM2.5"],
                "PM10": rec["PM10"],
                "NO2": rec["NO2"],
                "SO2": rec["SO2"],
                "CO": rec["CO"],
                "O3": rec["O3"],
                "AQI": rec["AQI"],
                "dominant_pollutant": rec["dominant_pollutant"],
                "source": "open_meteo_cams_and_era5",
                **wx_rec,
            })
        if idx % 6 == 0 or idx == len(supported_cities):
            print(f"  Processed {idx}/{len(supported_cities)} cities ({len(all_rows)} rows so far)")

    os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
    out_csv = os.path.join(DATA_PROCESSED_DIR, "fresh_holdout_2025_2026_daily.csv")
    df_out = pd.DataFrame(all_rows).sort_values(["City", "Date"]).reset_index(drop=True)
    df_out.to_csv(out_csv, index=False)
    print(f"Saved {len(df_out)} fresh chronological holdout daily rows to {out_csv}")
    return out_csv


def main():
    parser = argparse.ArgumentParser(description="Air Seva incremental dataset update pipeline")
    parser.add_argument("--cities", nargs="*", default=sorted(CITY_COORDS.keys()))
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--fresh-holdout", action="store_true", help="Fetch multi-season 2025-2026 fresh chronological holdout dataset")
    parser.add_argument("--start-date", default="2025-10-01")
    args = parser.parse_args()

    loc_svc = LocationService()
    db = AirSevaDatabase()
    db.sync_locations(loc_svc.registry)
    manifest = build_provenance_manifest()

    if args.fresh_holdout:
        out_path = download_fresh_chronological_holdout(start_date=args.start_date)
        db.log_acquisition(
            source="open_meteo_cams_and_era5_holdout",
            cities_processed=26,
            records_written=int(len(pd.read_csv(out_path))),
            status="ok",
            details=f"Fresh chronological holdout saved to {out_path}",
        )

    rows = []
    processed = 0
    written = 0

    for city in args.cities:
        if city not in CITY_COORDS:
            continue
        res = fetch_recent_city_observations(city, past_days=args.days, use_cache=False)
        processed += 1
        if not res.get("available"):
            print(f"[WARN] {city}: unavailable ({res.get('error')})")
            continue

        wx_by_date = {w["date"]: w for w in res.get("daily_wx_series", [])}
        blh = (res.get("current_instant") or {}).get("boundary_layer_height_m")
        for aq_rec in res.get("daily_aq_series", []):
            wx_rec = wx_by_date.get(aq_rec["date"], {})
            db.save_observation(
                city=city,
                obs_date=aq_rec["date"],
                source=res["source"],
                observation_type=res["observation_type"],
                aq_rec=aq_rec,
                wx_rec=wx_rec,
                blh=blh if aq_rec["date"] == res["reference_date"] else None,
            )
            written += 1
            rows.append({**aq_rec, "city": city, "source": res["source"], **wx_rec})

    if rows:
        os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
        df = pd.DataFrame(rows)
        out_csv = os.path.join(DATA_PROCESSED_DIR, "recent_daily_observations.csv")
        df.to_csv(out_csv, index=False)
        print(f"Saved {len(df)} cleaned daily rows to {out_csv}")

    db.log_acquisition(
        source="open_meteo_cams_and_forecast",
        cities_processed=processed,
        records_written=written,
        status="ok" if written > 0 else "failed",
        details=f"OpenAQ key status: {query_optional_openaq_latest('Delhi').get('configured')}; XKDR key status: {query_optional_xkdr_status().get('configured')}",
    )
    print(f"Provenance manifest updated (raw rows audited: {manifest['sources']['cpcb_historical_daily']['total_rows']}).")


if __name__ == "__main__":
    main()
