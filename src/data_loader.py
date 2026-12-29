"""
Dataset loader and provenance manifest generator for Air Seva.
"""

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, Tuple

import pandas as pd

from config import DATA_PROCESSED_DIR, DATA_RAW_DIR


def load_raw_datasets(raw_dir: str = DATA_RAW_DIR) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw CPCB daily pollutants, historical Open-Meteo weather, and station metadata."""
    city_day = pd.read_csv(os.path.join(raw_dir, "city_day.csv"))
    weather = pd.read_csv(os.path.join(raw_dir, "city_weather_2015_2020.csv"))
    stations = pd.read_csv(os.path.join(raw_dir, "stations.csv"))
    return city_day, weather, stations


def build_provenance_manifest(raw_dir: str = DATA_RAW_DIR, processed_dir: str = DATA_PROCESSED_DIR) -> Dict[str, Any]:
    """Audit raw environmental datasets and write a machine-readable provenance manifest."""
    city_day, weather, stations = load_raw_datasets(raw_dir)
    city_day["Date"] = pd.to_datetime(city_day["Date"])
    weather["Date"] = pd.to_datetime(weather["Date"])

    gt500 = city_day[city_day["AQI"] > 500]
    gt500_by_city = (
        gt500.groupby("City")["AQI"].agg(["count", "max"]).reset_index().to_dict(orient="records")
        if not gt500.empty
        else []
    )

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "cpcb_historical_daily": {
                "file": "data/raw/city_day.csv",
                "origin": "Central Pollution Control Board (CPCB India) CAAQM compiled archive",
                "license_note": "Public government environmental monitoring benchmark dataset",
                "observation_type": "Official ground monitoring station city aggregates",
                "temporal_resolution": "Daily calendar averages (YYYY-MM-DD)",
                "date_range": [
                    str(city_day["Date"].min().date()),
                    str(city_day["Date"].max().date()),
                ],
                "total_rows": int(len(city_day)),
                "valid_aqi_rows": int(city_day["AQI"].notna().sum()),
                "cities_count": int(city_day["City"].nunique()),
                "units": {
                    "PM2.5": "ug/m3",
                    "PM10": "ug/m3",
                    "NO2": "ug/m3",
                    "SO2": "ug/m3",
                    "CO": "mg/m3",
                    "O3": "ug/m3",
                    "AQI": "Indian CPCB NAQI scale (0-500)",
                },
                "aqi_above_500_audit": {
                    "count": int(len(gt500)),
                    "max_raw_aqi": float(city_day["AQI"].max()),
                    "handling": "Audited explicitly and capped strictly to CPCB NAQI upper bound (500.0) for training and evaluation consistency.",
                    "by_city": gt500_by_city,
                },
            },
            "open_meteo_historical_weather": {
                "file": "data/raw/city_weather_2015_2020.csv",
                "origin": "Open-Meteo Historical Weather API (ERA5 Reanalysis)",
                "license_note": "CC-BY 4.0 non-commercial / open access without API key",
                "observation_type": "Gridded meteorological reanalysis matched to city coordinates",
                "temporal_resolution": "Daily",
                "date_range": [
                    str(weather["Date"].min().date()),
                    str(weather["Date"].max().date()),
                ],
                "total_rows": int(len(weather)),
                "missing_values": int(weather.isna().sum().sum()),
            },
            "cpcb_station_registry": {
                "file": "data/raw/stations.csv",
                "total_stations": int(len(stations)),
                "states_count": int(stations["State"].nunique()),
                "cities_count": int(stations["City"].nunique()),
            },
            "live_telemetry_apis": {
                "open_meteo_air_quality": {
                    "endpoint": "https://air-quality-api.open-meteo.com/v1/air-quality",
                    "observation_type": "Modeled atmospheric composition estimate (Copernicus CAMS)",
                    "key_required": False,
                    "units_note": "CO returned in ug/m3 and explicitly converted (/1000.0) to mg/m3 to match CPCB.",
                },
                "open_meteo_weather": {
                    "endpoint": "https://api.open-meteo.com/v1/forecast",
                    "observation_type": "Numerical weather forecast & boundary_layer_height",
                    "key_required": False,
                },
                "openaq_v3_optional": {
                    "endpoint": "https://api.openaq.org/v3/locations",
                    "observation_type": "Ground monitor feed (requires OPENAQ_API_KEY in .env)",
                    "key_required": True,
                },
                "xkdr_india_optional": {
                    "endpoint": "https://airquality.xkdr.org/",
                    "observation_type": "CPCB station feed (requires XKDR_API_KEY in .env)",
                    "key_required": True,
                },
            },
        },
    }

    os.makedirs(processed_dir, exist_ok=True)
    out_path = os.path.join(raw_dir, "provenance_manifest.json")
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest
