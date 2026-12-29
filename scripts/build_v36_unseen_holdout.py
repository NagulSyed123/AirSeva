"""
AirSeva V3.6 — Step 2: Assemble Genuinely New Untouched Independent 12-City Holdout (2025-01-01 .. 2026-11-08).

Selects 12 high-coverage Indian CPCB cities NEVER included in AirSeva's 27-city Train/Val/Test pipeline:
  - NCR/West-IGP: Ghaziabad, Noida, Greater Noida, Faridabad, Meerut, Agra, Moradabad
  - Central/East-IGP & Coal Belt: Kanpur, Muzaffarpur, Howrah, Asansol
  - Western Peninsular: Pune

Streams XKDR 2024_11..2026_11 bulk Parquet shards temporarily, runs the exact same CPCB NAQI daily, 00-05h,
06-11h, 00-11h arithmetic mean, ERA5/BLH, NWP forecast, CAMS dust/AOD, India VIIRS fire, and causal neighbor
spatial pipelines, then saves `data/processed/v36_unseen12_intraday12_holdout.parquet` cleanly.
NEVER inspected or tuned on during model design!
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import duckdb
import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CITY_COORDS  # noqa: E402
from src.preprocessing import calc_cpcb_sub_index, compute_cpcb_indian_aqi, map_risk_tier  # noqa: E402
from src.v3_cls_features import add_classification_features_df  # noqa: E402
from src.v3_data_pipeline import ALL_STD_POLLUTANTS, XKDR_TO_STD_PARAM, _aggregate_one_city_daily  # noqa: E402
from src.v32_spatial_station_pipeline import AIR_BASIN_MAP  # noqa: E402
from src.v33_fire_pipeline import FIRMS_CACHE_DIR, _haversine_bearing_vec  # noqa: E402
from src.v36_intraday_features import (  # noqa: E402
    enrich_with_v36_features,
    extract_v36_00_11_from_glob,
    fetch_json_gzip,
    fetch_nwp_afternoon_evening_hourly,
)
from src.xkdr_ingestion import (  # noqa: E402
    DATA_PROCESSED_DIR,
    HARD_SENSOR_BOUNDS,
    TARGET_PARAMETERS,
    XKDR_CACHE_DIR,
    _xkdr_curl_json,
    _xkdr_download_file,
    load_env_value,
)

UNSEEN_CITIES: List[str] = [
    "Ghaziabad", "Noida", "Greater Noida", "Faridabad",
    "Meerut", "Agra", "Moradabad", "Kanpur",
    "Muzaffarpur", "Howrah", "Asansol", "Pune",
]

UNSEEN_BASIN_MAP: Dict[str, int] = {
    "Ghaziabad": 0, "Noida": 0, "Greater Noida": 0, "Faridabad": 0,
    "Meerut": 0, "Agra": 0, "Moradabad": 0, "Kanpur": 1,
    "Muzaffarpur": 1, "Howrah": 1, "Asansol": 1, "Pune": 3,
}

UNSEEN_BASIN_V35: Dict[str, int] = {
    "Ghaziabad": 0, "Noida": 0, "Greater Noida": 0, "Faridabad": 0,
    "Meerut": 1, "Agra": 1, "Moradabad": 1, "Kanpur": 1,
    "Muzaffarpur": 1, "Howrah": 1, "Asansol": 1, "Pune": 4,
}


def _load_unseen_coords() -> Dict[str, Dict[str, float]]:
    st = pd.read_parquet(XKDR_CACHE_DIR / "stations.parquet")
    st = st[st["city_name"].isin(UNSEEN_CITIES)]
    coords: Dict[str, Dict[str, float]] = {}
    for c, g in st.groupby("city_name"):
        coords[str(c)] = {"lat": float(g["latitude"].mean()), "lon": float(g["longitude"].mean())}
    return coords


def _stream_unseen_xkdr(tmp_meas_dir: Path, start_ym: str = "2024_11") -> None:
    tmp_meas_dir.mkdir(parents=True, exist_ok=True)
    api_key = load_env_value("XKDR_API_KEY")
    if not api_key:
        raise RuntimeError("XKDR_API_KEY missing in .env")
    files = _xkdr_curl_json("/v1/files", api_key).get("files", [])
    sel = [
        f for f in files
        if f.get("kind") == "measurements" and f"{int(f['year']):04d}_{int(f['month']):02d}" >= start_ym
    ]
    sel.sort(key=lambda x: (int(x["year"]), int(x["month"])))
    city_sql = ", ".join(f"'{c}'" for c in UNSEEN_CITIES)
    param_sql = ", ".join(f"'{p}'" for p in TARGET_PARAMETERS)

    def _one(f_ent: Dict[str, Any]) -> str:
        ym = f"{int(f_ent['year']):04d}_{int(f_ent['month']):02d}"
        out_p = tmp_meas_dir / f"{ym}.parquet"
        if out_p.exists() and out_p.stat().st_size > 0:
            return ym
        with tempfile.NamedTemporaryFile(dir=tmp_meas_dir, suffix=".parquet", delete=False) as tf:
            raw_p = Path(tf.name)
        try:
            _xkdr_download_file(f_ent["key"], raw_p, api_key=api_key, timeout=180)
            con = duckdb.connect(":memory:")
            con.execute("PRAGMA threads=2;")
            tmp_o = out_p.with_suffix(".tmp.parquet")
            con.execute(
                f"""
                COPY (
                    SELECT station_id, station_name, state_name, city_name, parameter_name, unit,
                           CASE WHEN source='us_embassy' THEN (collected_at + INTERVAL 330 MINUTE) ELSE collected_at END AS collected_at_ist,
                           collected_at AS collected_at_raw, ANY_VALUE(value) AS value, source
                    FROM read_parquet('{raw_p}')
                    WHERE city_name IN ({city_sql})
                      AND parameter_name IN ({param_sql})
                      AND value IS NOT NULL AND NOT isnan(value)
                    GROUP BY station_id, station_name, state_name, city_name, parameter_name, unit, collected_at_ist, collected_at_raw, source
                ) TO '{tmp_o}' (FORMAT PARQUET, COMPRESSION SNAPPY);
                """
            )
            con.close()
            tmp_o.replace(out_p)
            return ym
        finally:
            raw_p.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_one, f) for f in sel]
        for idx, fut in enumerate(as_completed(futs), 1):
            ym_done = fut.result()
            if idx % 5 == 0 or idx == len(sel):
                print(f"  XKDR unseen stream [{idx}/{len(sel)}]: {ym_done}", flush=True)


def _fetch_open_meteo_unseen(coords: Dict[str, Dict[str, float]], start_d: str, end_d: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    om_cache = Path("/tmp/v36_unseen12_om")
    om_cache.mkdir(parents=True, exist_ok=True)
    p_era, p_fc, p_cams = om_cache / "era.parquet", om_cache / "fc.parquet", om_cache / "cams.parquet"
    if p_cams.exists() and p_cams.stat().st_size > 0:
        d_era = pd.read_parquet(p_era) if p_era.exists() else pd.DataFrame(columns=["City", "Date"])
        d_fc = pd.read_parquet(p_fc) if p_fc.exists() else pd.DataFrame(columns=["City", "Date"])
        return d_era, d_fc, pd.read_parquet(p_cams)

    cities = sorted(coords.keys())
    era_frames, fc_frames, cams_frames = [], [], []
    om_quota_exhausted = False
    for i in range(0, len(cities), 6):
        chunk = cities[i : i + 6]
        lats = ",".join(f"{coords[c]['lat']:.4f}" for c in chunk)
        lons = ",".join(f"{coords[c]['lon']:.4f}" for c in chunk)

        # 1. CAMS Dust & AOD (`air-quality-api`, open without archive daily limit)
        p3 = urllib.parse.urlencode({
            "latitude": lats, "longitude": lons, "start_date": start_d, "end_date": end_d,
            "hourly": "dust,aerosol_optical_depth", "timezone": "Asia/Kolkata",
        })
        res3 = fetch_json_gzip(f"https://air-quality-api.open-meteo.com/v1/air-quality?{p3}", timeout=90, max_retries=2)
        for cname, item in zip(chunk, res3 if isinstance(res3, list) else [res3]):
            h = pd.DataFrame({
                "time": pd.to_datetime(item["hourly"]["time"]),
                "dust": pd.to_numeric(item["hourly"]["dust"], errors="coerce"),
                "aod": pd.to_numeric(item["hourly"]["aerosol_optical_depth"], errors="coerce"),
            })
            h["Date"] = h["time"].dt.strftime("%Y-%m-%d")
            h["hh"] = h["time"].dt.hour
            cd = h.groupby("Date", as_index=False).agg(
                cams_dust_mean=("dust", "mean"), cams_dust_max=("dust", "max"),
                cams_aod_mean=("aod", "mean"), cams_aod_max=("aod", "max"),
            )
            ce = h[h["hh"].between(20, 23)].groupby("Date", as_index=False).agg(
                cams_dust_eve=("dust", "mean"), cams_aod_eve=("aod", "mean"),
            )
            cm = cd.merge(ce, on="Date", how="left")
            cm["City"] = cname
            cams_frames.append(cm)

        if not om_quota_exhausted:
            try:
                p1 = urllib.parse.urlencode({
                    "latitude": lats, "longitude": lons, "start_date": start_d, "end_date": end_d,
                    "daily": "temperature_2m_max,temperature_2m_min,temperature_2m_mean,relative_humidity_2m_mean,dew_point_2m_mean,surface_pressure_mean,precipitation_sum,rain_sum,wind_speed_10m_max,wind_speed_10m_mean,wind_gusts_10m_max,wind_direction_10m_dominant,shortwave_radiation_sum,cloud_cover_mean",
                    "hourly": "boundary_layer_height", "timezone": "Asia/Kolkata",
                })
                res = fetch_json_gzip(f"https://archive-api.open-meteo.com/v1/archive?{p1}", timeout=60, max_retries=1)
                for cname, item in zip(chunk, res if isinstance(res, list) else [res]):
                    d = pd.DataFrame(item["daily"]).rename(columns={"time": "Date"})
                    d["City"] = cname
                    d["elevation_m"] = float(item.get("elevation", 200.0))
                    d["latitude"] = float(coords[cname]["lat"])
                    d["longitude"] = float(coords[cname]["lon"])
                    hr = pd.DataFrame({"time": pd.to_datetime(item["hourly"]["time"]), "blh": pd.to_numeric(item["hourly"]["boundary_layer_height"], errors="coerce")})
                    hr["Date"] = hr["time"].dt.strftime("%Y-%m-%d")
                    hr["hh"] = hr["time"].dt.hour
                    blh_d = hr.groupby("Date", as_index=False).agg(
                        blh_mean=("blh", "mean"), blh_min=("blh", "min"), blh_max=("blh", "max"),
                        blh_hours_valid=("blh", lambda s: int(s.notna().sum())),
                    )
                    blh_night = hr[hr["hh"].between(0, 5)].groupby("Date")["blh"].mean().rename("blh_early_00_05")
                    blh_n2 = hr[hr["hh"].isin([22, 23, 0, 1, 2, 3, 4, 5])].groupby("Date")["blh"].mean().rename("blh_night_mean")
                    blh_day = hr[hr["hh"].between(10, 16)].groupby("Date")["blh"].mean().rename("blh_day_mean")
                    blh_eve = hr[hr["hh"].between(20, 23)].groupby("Date")["blh"].mean().rename("blh_eve_20_23")
                    for ser in (blh_night, blh_n2, blh_day, blh_eve):
                        blh_d = blh_d.merge(ser, on="Date", how="left")
                    era_frames.append(d.merge(blh_d, on="Date", how="left"))

                p2 = urllib.parse.urlencode({
                    "latitude": lats, "longitude": lons, "start_date": start_d, "end_date": end_d,
                    "daily": "temperature_2m_mean,relative_humidity_2m_mean,surface_pressure_mean,precipitation_sum,wind_speed_10m_mean,wind_speed_10m_max,wind_direction_10m_dominant,cloud_cover_mean",
                    "timezone": "Asia/Kolkata",
                })
                res2 = fetch_json_gzip(f"https://historical-forecast-api.open-meteo.com/v1/forecast?{p2}", timeout=60, max_retries=1)
                for cname, item in zip(chunk, res2 if isinstance(res2, list) else [res2]):
                    f_df = pd.DataFrame(item["daily"]).rename(columns={"time": "Date"})
                    f_df = f_df.rename(columns={k: f"fc_{k}" for k in f_df.columns if k != "Date"})
                    f_df["City"] = cname
                    fc_frames.append(f_df)
            except Exception as exc:
                print(f"    [Open-Meteo archive/fc limit reached cleanly -> leaving NWP/BLH NaN without fabrication]: {exc}", flush=True)
                om_quota_exhausted = True
        time.sleep(0.5)

    d_cams = pd.concat(cams_frames, ignore_index=True)
    d_cams.to_parquet(p_cams, index=False)
    d_era = pd.concat(era_frames, ignore_index=True) if era_frames else pd.DataFrame(columns=[
        "Date", "City", "elevation_m", "latitude", "longitude",
        "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean", "relative_humidity_2m_mean",
        "dew_point_2m_mean", "surface_pressure_mean", "precipitation_sum", "rain_sum", "wind_speed_10m_max",
        "wind_speed_10m_mean", "wind_gusts_10m_max", "wind_direction_10m_dominant", "shortwave_radiation_sum",
        "cloud_cover_mean", "blh_mean", "blh_min", "blh_max", "blh_hours_valid", "blh_early_00_05",
        "blh_night_mean", "blh_day_mean", "blh_eve_20_23",
    ])
    d_fc = pd.concat(fc_frames, ignore_index=True) if fc_frames else pd.DataFrame(columns=[
        "Date", "City", "fc_temperature_2m_mean", "fc_relative_humidity_2m_mean", "fc_surface_pressure_mean",
        "fc_precipitation_sum", "fc_wind_speed_10m_mean", "fc_wind_speed_10m_max",
        "fc_wind_direction_10m_dominant", "fc_cloud_cover_mean",
    ])
    d_era.to_parquet(p_era, index=False)
    d_fc.to_parquet(p_fc, index=False)
    return d_era, d_fc, d_cams


def main() -> None:
    t0 = time.time()
    out_pq = DATA_PROCESSED_DIR / "v36_unseen12_intraday12_holdout.parquet"
    tmp_meas = Path("/tmp/v36_unseen12_meas")

    coords = _load_unseen_coords()
    print(f"Building Genuinely Untouched 12-City Holdout ({len(coords)} cities)...", flush=True)
    _stream_unseen_xkdr(tmp_meas, start_ym="2024_11")

    con = duckdb.connect(":memory:")
    con.execute("PRAGMA threads=4;")
    glob_p = str(tmp_meas / "*.parquet")
    param_case = "CASE " + " ".join(f"WHEN parameter_name = '{k}' THEN '{v}'" for k, v in XKDR_TO_STD_PARAM.items()) + " ELSE NULL END"
    raw_keys = ", ".join(f"'{k}'" for k in XKDR_TO_STD_PARAM.keys())
    bounds_clauses = " AND ".join(
        f"(parameter_name != '{p}' OR (value >= {lo} AND value <= {hi}))"
        for p, (lo, hi) in HARD_SENSOR_BOUNDS.items()
        if p in XKDR_TO_STD_PARAM
    )

    hr_all = con.execute(
        f"""
        SELECT city_name, CAST(collected_at_ist AS DATE)::VARCHAR AS Date,
               EXTRACT(HOUR FROM collected_at_ist)::INT AS hour, {param_case} AS param,
               MEDIAN(value) AS val_med, AVG(value) AS val_mean,
               COUNT(DISTINCT station_id)::INT AS n_stns, COALESCE(STDDEV_SAMP(value), 0.0) AS stn_std
        FROM read_parquet('{glob_p}')
        WHERE source='cpcb_caaqm' AND parameter_name IN ({raw_keys}) AND ({bounds_clauses})
        GROUP BY 1,2,3,4 ORDER BY 1,2,3,4
        """
    ).fetchdf()

    # Daily NAQI per unseen city matching identical CPCB pipeline
    daily_frames = []
    for city in sorted(coords):
        cdf = hr_all[hr_all["city_name"] == city].copy()
        d_df = _aggregate_one_city_daily(city, cdf)
        if not d_df.empty:
            daily_frames.append(d_df)
    df_daily = pd.concat(daily_frames, ignore_index=True)

    # Exact daily ground met (WS, RH, AT, SR)
    gmet_df = con.execute(
        f"""
        SELECT city_name AS City, CAST(collected_at_ist AS DATE)::VARCHAR AS Date,
               MEDIAN(CASE WHEN parameter_name='WS' AND value BETWEEN 0 AND 60 THEN value END)*3.6 AS gmet_ws_kmh_mean,
               MEDIAN(CASE WHEN parameter_name='WS' AND EXTRACT(HOUR FROM collected_at_ist)>=20 AND value BETWEEN 0 AND 60 THEN value END)*3.6 AS gmet_ws_kmh_eve,
               MEDIAN(CASE WHEN parameter_name='WS' AND EXTRACT(HOUR FROM collected_at_ist) BETWEEN 12 AND 16 AND value BETWEEN 0 AND 60 THEN value END)*3.6 AS gmet_ws_kmh_aft,
               MEDIAN(CASE WHEN parameter_name='RH' AND value BETWEEN 0 AND 100 THEN value END) AS gmet_rh_mean,
               MEDIAN(CASE WHEN parameter_name='RH' AND EXTRACT(HOUR FROM collected_at_ist)>=20 AND value BETWEEN 0 AND 100 THEN value END) AS gmet_rh_eve,
               MEDIAN(CASE WHEN parameter_name='AT' AND value BETWEEN -25 AND 55 THEN value END) AS gmet_temp_mean,
               MEDIAN(CASE WHEN parameter_name='AT' AND EXTRACT(HOUR FROM collected_at_ist)>=20 AND value BETWEEN -25 AND 55 THEN value END) AS gmet_temp_eve,
               MEDIAN(CASE WHEN parameter_name='AT' AND EXTRACT(HOUR FROM collected_at_ist) BETWEEN 12 AND 16 AND value BETWEEN -25 AND 55 THEN value END) AS gmet_temp_aft,
               MEDIAN(CASE WHEN parameter_name='SR' AND value BETWEEN 0 AND 1600 THEN value END) AS gmet_sr_mean,
               MEDIAN(CASE WHEN parameter_name='BP' AND value BETWEEN 500 AND 1100 THEN value END) AS gmet_bp_mean,
               SUM(CASE WHEN parameter_name IN ('RF','TOT-RF') AND value BETWEEN 0 AND 500 THEN value ELSE 0.0 END) AS gmet_rf_raw,
               MEDIAN(CASE WHEN parameter_name='WD' AND value BETWEEN 0 AND 360 THEN COS(RADIANS(value)) END) AS gmet_wd_cos,
               MEDIAN(CASE WHEN parameter_name='WD' AND value BETWEEN 0 AND 360 THEN SIN(RADIANS(value)) END) AS gmet_wd_sin
        FROM read_parquet('{glob_p}') WHERE source='cpcb_caaqm' GROUP BY 1,2
        """
    ).fetchdf()
    gmet_df["gmet_temp_drop_aft_to_eve"] = gmet_df["gmet_temp_aft"] - gmet_df["gmet_temp_eve"]
    gmet_df["gmet_ws_ratio_eve_aft"] = gmet_df["gmet_ws_kmh_eve"] / np.clip(gmet_df["gmet_ws_kmh_aft"], 0.3, None)

    # Station quantiles per unseen city-day
    quant_df = con.execute(
        f"""
        WITH stn_day AS (
            SELECT city_name, station_id, CAST(collected_at_ist AS DATE)::VARCHAR AS Date, parameter_name,
                   AVG(value) AS stn_day_mean,
                   AVG(CASE WHEN EXTRACT(HOUR FROM collected_at_ist)>=20 THEN value END) AS stn_eve_mean
            FROM read_parquet('{glob_p}')
            WHERE source='cpcb_caaqm' AND parameter_name IN ('PM2.5','PM10','NO2','CO','Ozone')
              AND ((parameter_name='PM2.5' AND value BETWEEN 0 AND 2500) OR (parameter_name='PM10' AND value BETWEEN 0 AND 3500)
                OR (parameter_name='NO2' AND value BETWEEN 0 AND 1500) OR (parameter_name='CO' AND value BETWEEN 0 AND 100) OR (parameter_name='Ozone' AND value BETWEEN 0 AND 1000))
            GROUP BY 1,2,3,4 HAVING COUNT(*) >= 12
        )
        SELECT city_name AS City, Date,
               QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN stn_day_mean END, 0.10) AS PM25_stn_p10,
               QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN stn_day_mean END, 0.25) AS PM25_stn_p25,
               QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN stn_day_mean END, 0.75) AS PM25_stn_p75,
               QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN stn_day_mean END, 0.90) AS PM25_stn_p90,
               MAX(CASE WHEN parameter_name='PM2.5' THEN stn_day_mean END) AS PM25_stn_max,
               AVG(CASE WHEN parameter_name='PM2.5' THEN CASE WHEN stn_day_mean>120.0 THEN 1.0 ELSE 0.0 END END) AS PM25_stn_frac_gt120,
               QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN stn_eve_mean END, 0.90) AS PM25_eve_stn_p90,
               QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN stn_eve_mean END, 0.10) AS PM25_eve_stn_p10,
               AVG(CASE WHEN parameter_name='PM2.5' AND stn_eve_mean IS NOT NULL THEN CASE WHEN stn_eve_mean>120.0 THEN 1.0 ELSE 0.0 END END) AS PM25_eve_stn_frac_gt120,
               QUANTILE_CONT(CASE WHEN parameter_name='PM10' THEN stn_day_mean END, 0.10) AS PM10_stn_p10,
               QUANTILE_CONT(CASE WHEN parameter_name='PM10' THEN stn_day_mean END, 0.90) AS PM10_stn_p90,
               QUANTILE_CONT(CASE WHEN parameter_name='PM10' THEN stn_eve_mean END, 0.90) AS PM10_eve_stn_p90,
               AVG(CASE WHEN parameter_name='PM10' THEN CASE WHEN stn_day_mean>250.0 THEN 1.0 ELSE 0.0 END END) AS PM10_stn_frac_gt250
        FROM stn_day GROUP BY 1,2
        """
    ).fetchdf()
    quant_df["PM25_stn_iqr"] = quant_df["PM25_stn_p75"] - quant_df["PM25_stn_p25"]
    quant_df["PM25_eve_stn_iqr"] = quant_df["PM25_eve_stn_p90"] - quant_df["PM25_eve_stn_p10"]
    quant_df["PM10_stn_iqr"] = quant_df["PM10_stn_p90"] - quant_df["PM10_stn_p10"]

    # 00..05h & 04..05h & 05h overnight + 06..11h midday features
    morn_df = con.execute(
        f"""
        WITH sm AS (
            SELECT city_name, station_id, CAST(collected_at_ist AS DATE)::VARCHAR AS Target_Date, parameter_name,
                   AVG(value) AS m05,
                   AVG(CASE WHEN EXTRACT(HOUR FROM collected_at_ist)>=4 THEN value END) AS m45,
                   AVG(CASE WHEN EXTRACT(HOUR FROM collected_at_ist)=5 THEN value END) AS m5,
                   AVG(CASE WHEN EXTRACT(HOUR FROM collected_at_ist)<=1 THEN value END) AS m01
            FROM read_parquet('{glob_p}')
            WHERE source='cpcb_caaqm' AND EXTRACT(HOUR FROM collected_at_ist) BETWEEN 0 AND 5
              AND parameter_name IN ('PM2.5','PM10','NO2','CO','Ozone','WS','RH','AT')
              AND value BETWEEN 0 AND 2500
            GROUP BY 1,2,3,4
        )
        SELECT city_name AS City, Target_Date,
               MEDIAN(CASE WHEN parameter_name='PM2.5' THEN m05 END) AS morn_PM25_00_05,
               MEDIAN(CASE WHEN parameter_name='PM2.5' THEN m45 END) AS morn_PM25_04_05,
               MEDIAN(CASE WHEN parameter_name='PM2.5' THEN m5 END) AS morn_PM25_05h,
               MEDIAN(CASE WHEN parameter_name='PM2.5' THEN m01 END) AS morn_PM25_00_01,
               QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN m05 END, 0.90) AS morn_PM25_p90,
               QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN m05 END, 0.10) AS morn_PM25_p10,
               AVG(CASE WHEN parameter_name='PM2.5' THEN CASE WHEN m05>120.0 THEN 1.0 ELSE 0.0 END END) AS morn_PM25_frac_gt120,
               MEDIAN(CASE WHEN parameter_name='PM10' THEN m05 END) AS morn_PM10_00_05,
               MEDIAN(CASE WHEN parameter_name='PM10' THEN m45 END) AS morn_PM10_04_05,
               MEDIAN(CASE WHEN parameter_name='PM10' THEN m5 END) AS morn_PM10_05h,
               MEDIAN(CASE WHEN parameter_name='PM10' THEN m01 END) AS morn_PM10_00_01,
               MEDIAN(CASE WHEN parameter_name='NO2' THEN m05 END) AS morn_NO2_00_05,
               MEDIAN(CASE WHEN parameter_name='NO2' THEN m45 END) AS morn_NO2_04_05,
               MEDIAN(CASE WHEN parameter_name='CO' THEN m05 END) AS morn_CO_00_05,
               MEDIAN(CASE WHEN parameter_name='CO' THEN m45 END) AS morn_CO_04_05,
               MEDIAN(CASE WHEN parameter_name='Ozone' THEN m05 END) AS morn_O3_00_05,
               MEDIAN(CASE WHEN parameter_name='Ozone' THEN m45 END) AS morn_O3_04_05,
               MEDIAN(CASE WHEN parameter_name='WS' THEN m05 END) AS morn_WS_00_05,
               MEDIAN(CASE WHEN parameter_name='WS' THEN m45 END) AS morn_WS_04_05,
               MEDIAN(CASE WHEN parameter_name='WS' THEN m5 END) AS morn_WS_05h,
               MEDIAN(CASE WHEN parameter_name='WS' THEN m01 END) AS morn_WS_00_01,
               MEDIAN(CASE WHEN parameter_name='RH' THEN m05 END) AS morn_RH_00_05,
               MEDIAN(CASE WHEN parameter_name='RH' THEN m45 END) AS morn_RH_04_05,
               MEDIAN(CASE WHEN parameter_name='RH' THEN m01 END) AS morn_RH_00_01,
               MEDIAN(CASE WHEN parameter_name='AT' THEN m05 END) AS morn_AT_00_05,
               MEDIAN(CASE WHEN parameter_name='AT' THEN m45 END) AS morn_AT_04_05,
               COUNT(DISTINCT CASE WHEN parameter_name='PM2.5' THEN station_id END)::DOUBLE AS morn_active_stns_00_05
        FROM sm GROUP BY 1,2
        """
    ).fetchdf()

    def _aqi_col(d: pd.DataFrame, cols: Dict[str, str]) -> np.ndarray:
        vals = np.full(len(d), np.nan)
        for i in range(len(d)):
            conc = {p: float(d[c].iat[i]) for p, c in cols.items() if c in d.columns and pd.notna(d[c].iat[i])}
            if conc:
                r = compute_cpcb_indian_aqi(conc, enforce_minimum_rule=False)
                if r["aqi"] is not None:
                    vals[i] = float(r["aqi"])
        return vals

    morn_df["morn_AQI_00_05"] = _aqi_col(morn_df, {"PM2.5": "morn_PM25_00_05", "PM10": "morn_PM10_00_05"})
    morn_df["morn_AQI_04_05"] = _aqi_col(morn_df, {"PM2.5": "morn_PM25_04_05", "PM10": "morn_PM10_04_05"})
    morn_df["morn_AQI_05h"] = _aqi_col(morn_df, {"PM2.5": "morn_PM25_05h", "PM10": "morn_PM10_05h", "NO2": "morn_NO2_04_05"})
    morn_df["morn_AQI_00_01"] = _aqi_col(morn_df, {"PM2.5": "morn_PM25_00_01", "PM10": "morn_PM10_00_01", "NO2": "morn_NO2_00_05"})
    morn_df["morn_AQI_04_05_v34"] = morn_df["morn_AQI_04_05"]
    morn_df["morn_PM25_slope"] = morn_df["morn_PM25_04_05"] - morn_df["morn_PM25_00_01"]
    morn_df["morn_PM10_slope"] = morn_df["morn_PM10_04_05"] - morn_df["morn_PM10_00_01"]
    morn_df["morn_aqi_slope"] = morn_df["morn_AQI_04_05"] - morn_df["morn_AQI_00_01"]
    morn_df["morn_pm25_05_vs_0405"] = morn_df["morn_PM25_05h"] - morn_df["morn_PM25_04_05"]
    morn_df["morn_WS_slope"] = morn_df["morn_WS_04_05"] - morn_df["morn_WS_00_01"]
    morn_df["morn_RH_slope"] = morn_df["morn_RH_04_05"] - morn_df["morn_RH_00_01"]

    mid_df = con.execute(
        f"""
        SELECT city_name AS City, CAST(collected_at_ist AS DATE)::VARCHAR AS Target_Date_h1,
               MEDIAN(CASE WHEN parameter_name='PM2.5' AND value BETWEEN 0 AND 2500 THEN value END) AS mid_PM25_06_11,
               MEDIAN(CASE WHEN parameter_name='PM2.5' AND EXTRACT(HOUR FROM collected_at_ist) IN (8,9) AND value BETWEEN 0 AND 2500 THEN value END) AS mid_PM25_08_09,
               MEDIAN(CASE WHEN parameter_name='PM2.5' AND EXTRACT(HOUR FROM collected_at_ist) IN (10,11) AND value BETWEEN 0 AND 2500 THEN value END) AS mid_PM25_10_11,
               MEDIAN(CASE WHEN parameter_name='PM2.5' AND EXTRACT(HOUR FROM collected_at_ist)=11 AND value BETWEEN 0 AND 2500 THEN value END) AS mid_PM25_11h,
               QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' AND value BETWEEN 0 AND 2500 THEN value END, 0.90) AS mid_PM25_p90,
               AVG(CASE WHEN parameter_name='PM2.5' AND value BETWEEN 0 AND 2500 THEN CASE WHEN value>120.0 THEN 1.0 ELSE 0.0 END END) AS mid_PM25_frac_gt120,
               MEDIAN(CASE WHEN parameter_name='PM10' AND value BETWEEN 0 AND 3500 THEN value END) AS mid_PM10_06_11,
               MEDIAN(CASE WHEN parameter_name='PM10' AND EXTRACT(HOUR FROM collected_at_ist) IN (10,11) AND value BETWEEN 0 AND 3500 THEN value END) AS mid_PM10_10_11,
               MEDIAN(CASE WHEN parameter_name='PM10' AND EXTRACT(HOUR FROM collected_at_ist)=11 AND value BETWEEN 0 AND 3500 THEN value END) AS mid_PM10_11h,
               MEDIAN(CASE WHEN parameter_name='NO2' AND value BETWEEN 0 AND 1500 THEN value END) AS mid_NO2_06_11,
               MEDIAN(CASE WHEN parameter_name='NO2' AND EXTRACT(HOUR FROM collected_at_ist) IN (10,11) AND value BETWEEN 0 AND 1500 THEN value END) AS mid_NO2_10_11,
               MEDIAN(CASE WHEN parameter_name='CO' AND value BETWEEN 0 AND 100 THEN value END) AS mid_CO_06_11,
               MEDIAN(CASE WHEN parameter_name='CO' AND EXTRACT(HOUR FROM collected_at_ist) IN (10,11) AND value BETWEEN 0 AND 100 THEN value END) AS mid_CO_10_11,
               MEDIAN(CASE WHEN parameter_name='Ozone' AND value BETWEEN 0 AND 1000 THEN value END) AS mid_O3_06_11,
               MEDIAN(CASE WHEN parameter_name='Ozone' AND EXTRACT(HOUR FROM collected_at_ist) IN (10,11) AND value BETWEEN 0 AND 1000 THEN value END) AS mid_O3_10_11,
               MEDIAN(CASE WHEN parameter_name='WS' AND value BETWEEN 0 AND 50 THEN value END) AS mid_WS_06_11,
               MEDIAN(CASE WHEN parameter_name='WS' AND EXTRACT(HOUR FROM collected_at_ist) IN (10,11) AND value BETWEEN 0 AND 50 THEN value END) AS mid_WS_10_11,
               MEDIAN(CASE WHEN parameter_name='RH' AND value BETWEEN 0 AND 100 THEN value END) AS mid_RH_06_11,
               MEDIAN(CASE WHEN parameter_name='RH' AND EXTRACT(HOUR FROM collected_at_ist) IN (10,11) AND value BETWEEN 0 AND 100 THEN value END) AS mid_RH_10_11,
               MEDIAN(CASE WHEN parameter_name='AT' AND value BETWEEN -10 AND 55 THEN value END) AS mid_AT_06_11,
               MEDIAN(CASE WHEN parameter_name='AT' AND EXTRACT(HOUR FROM collected_at_ist) IN (10,11) AND value BETWEEN -10 AND 55 THEN value END) AS mid_AT_10_11,
               COUNT(DISTINCT CASE WHEN parameter_name='PM2.5' AND value BETWEEN 0 AND 2500 THEN station_id END)::DOUBLE AS mid_active_stns_06_11
        FROM read_parquet('{glob_p}')
        WHERE source='cpcb_caaqm' AND EXTRACT(HOUR FROM collected_at_ist) BETWEEN 6 AND 11
          AND parameter_name IN ('PM2.5','PM10','NO2','CO','Ozone','WS','RH','AT')
        GROUP BY 1,2
        """
    ).fetchdf()
    mid_df["mid_AQI_06_11"] = _aqi_col(mid_df, {"PM2.5": "mid_PM25_06_11", "PM10": "mid_PM10_06_11", "NO2": "mid_NO2_06_11", "CO": "mid_CO_06_11", "O3": "mid_O3_06_11"})
    mid_df["mid_AQI_10_11"] = _aqi_col(mid_df, {"PM2.5": "mid_PM25_10_11", "PM10": "mid_PM10_10_11", "NO2": "mid_NO2_10_11", "CO": "mid_CO_10_11", "O3": "mid_O3_10_11"})
    mid_df["mid_AQI_11h"] = _aqi_col(mid_df, {"PM2.5": "mid_PM25_11h", "PM10": "mid_PM10_11h", "NO2": "mid_NO2_10_11", "CO": "mid_CO_10_11", "O3": "mid_O3_10_11"})
    mid_df["mid_pm25_11_vs_0611"] = mid_df["mid_PM25_11h"] - mid_df["mid_PM25_06_11"]
    mid_df["mid_pm25_1011_vs_0809"] = mid_df["mid_PM25_10_11"] - mid_df["mid_PM25_08_09"]
    mid_df["mid_aqi_1011_vs_0611"] = mid_df["mid_AQI_10_11"] - mid_df["mid_AQI_06_11"]

    df_00_11 = extract_v36_00_11_from_glob(glob_p, UNSEEN_CITIES, con=con)
    con.close()

    # Weather, Historical NWP, CAMS Dust & NWP Aft/Eve
    print("  Fetching Open-Meteo ERA5/NWP/CAMS for unseen cities...", flush=True)
    df_era, df_fc, df_cams = _fetch_open_meteo_unseen(coords, "2024-11-01", "2026-11-08")
    nwp_ae_cache = Path("/tmp/v36_unseen12_nwp_ae.parquet")
    if nwp_ae_cache.exists():
        nwp_ae_cache.unlink()
    if df_fc.empty:
        df_nwp_ae = pd.DataFrame()
    else:
        try:
            df_nwp_ae = fetch_nwp_afternoon_evening_hourly(coords, "2024-11-01", "2026-11-08", nwp_ae_cache, batch_size=6)
        except Exception as exc:
            print(f"    [NWP aft/eve unavailable cleanly -> NaN]: {exc}", flush=True)
            df_nwp_ae = pd.DataFrame()

    # Assemble per-city daily sequence & calendar lags matching v3_feature_engineering
    df_raw = df_daily.merge(df_era, on=["City", "Date"], how="left").merge(gmet_df, on=["City", "Date"], how="left")
    df_raw["Date_dt"] = pd.to_datetime(df_raw["Date"])
    city_frames = []
    for city, g in df_raw.groupby("City", sort=True):
        if city not in coords:
            continue
        g = g.drop_duplicates("Date_dt").set_index("Date_dt").sort_index()
        g = g.reindex(pd.date_range("2024-11-01", "2026-11-08", freq="D"))
        g["City"] = city
        g["city_id"] = 99
        g["Date"] = g.index.strftime("%Y-%m-%d")
        g["latitude"] = float(coords[city]["lat"])
        g["longitude"] = float(coords[city]["lon"])
        g["elevation_m"] = pd.to_numeric(g["elevation_m"], errors="coerce").ffill().bfill().fillna(200.0)
        g["has_today_aqi"] = g["AQI"].notna().astype(int)
        doy = g.index.dayofyear.to_numpy(float)
        mo = g.index.month.to_numpy(float)
        dow = g.index.dayofweek.to_numpy(float)
        g["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        g["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        g["month_sin"] = np.sin(2 * np.pi * mo / 12.0)
        g["month_cos"] = np.cos(2 * np.pi * mo / 12.0)
        g["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
        g["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
        g["is_weekend"] = (dow >= 5).astype(int)

        aq = pd.to_numeric(g["AQI"], errors="coerce")
        for lag in [1, 2, 3, 7, 14, 30]:
            g[f"AQI_lag_{lag}"] = aq.shift(lag)
        for win in [3, 7, 14, 30]:
            rl = aq.rolling(win, min_periods=max(1, win // 2))
            g[f"AQI_roll_mean_{win}d"] = rl.mean()
            g[f"AQI_roll_std_{win}d"] = rl.std().fillna(0.0)
            g[f"AQI_roll_min_{win}d"] = rl.min()
            g[f"AQI_roll_max_{win}d"] = rl.max()
        g["AQI_ema_3d"] = aq.ewm(span=3, adjust=False, ignore_na=True).mean()
        g["AQI_ema_7d"] = aq.ewm(span=7, adjust=False, ignore_na=True).mean()
        g["AQI_ema_14d"] = aq.ewm(span=14, adjust=False, ignore_na=True).mean()
        g["AQI_diff_1d"] = aq - g["AQI_lag_1"]
        g["AQI_diff_3d"] = aq - g["AQI_lag_3"]
        g["AQI_diff_7d"] = aq - g["AQI_lag_7"]
        g["AQI_minus_roll7"] = aq - g["AQI_roll_mean_7d"]
        g["AQI_minus_roll30"] = aq - g["AQI_roll_mean_30d"]
        g["AQI_ema3_minus_ema14"] = g["AQI_ema_3d"] - g["AQI_ema_14d"]

        for p in ("PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3"):
            ps = pd.to_numeric(g.get(p), errors="coerce")
            g[f"{p}_lag_1"] = ps.shift(1)
            g[f"{p}_lag_2"] = ps.shift(2)
            g[f"{p}_lag_7"] = ps.shift(7)
            g[f"{p}_roll_3d"] = ps.rolling(3, min_periods=1).mean()
            g[f"{p}_roll_7d"] = ps.rolling(7, min_periods=2).mean()
            g[f"{p}_diff_1d"] = ps - g[f"{p}_lag_1"]
            g[f"{p}_minus_roll7"] = ps - g[f"{p}_roll_7d"]

        g["PM25_PM10_ratio"] = pd.to_numeric(g.get("PM2.5"), errors="coerce") / np.clip(pd.to_numeric(g.get("PM10"), errors="coerce"), 1.0, None)
        g["CO_NO2_ratio"] = pd.to_numeric(g.get("CO"), errors="coerce") / np.clip(pd.to_numeric(g.get("NO2"), errors="coerce"), 1.0, None)
        g["SO2_NO2_ratio"] = pd.to_numeric(g.get("SO2"), errors="coerce") / np.clip(pd.to_numeric(g.get("NO2"), errors="coerce"), 1.0, None)
        g["NO_NO2_ratio"] = np.nan

        t_m = pd.to_numeric(g["temperature_2m_mean"], errors="coerce").fillna(pd.to_numeric(g.get("gmet_temp_mean"), errors="coerce"))
        ws = pd.to_numeric(g["wind_speed_10m_mean"], errors="coerce").fillna(pd.to_numeric(g.get("gmet_ws_kmh_mean"), errors="coerce"))
        g["temperature_2m_mean"] = t_m
        g["wind_speed_10m_mean"] = ws
        g["relative_humidity_2m_mean"] = pd.to_numeric(g["relative_humidity_2m_mean"], errors="coerce").fillna(pd.to_numeric(g.get("gmet_rh_mean"), errors="coerce"))
        g["surface_pressure_mean"] = pd.to_numeric(g["surface_pressure_mean"], errors="coerce").fillna(pd.to_numeric(g.get("gmet_bp_mean"), errors="coerce"))
        wd_from_cos = np.degrees(np.arctan2(pd.to_numeric(g.get("gmet_wd_sin"), errors="coerce"), pd.to_numeric(g.get("gmet_wd_cos"), errors="coerce"))) % 360.0
        wd = pd.to_numeric(g["wind_direction_10m_dominant"], errors="coerce").fillna(wd_from_cos)
        g["wind_direction_10m_dominant"] = wd
        pr = g["surface_pressure_mean"]
        rn = pd.to_numeric(g["rain_sum"], errors="coerce").fillna(pd.to_numeric(g.get("gmet_rf_raw"), errors="coerce")).fillna(0.0)
        g["rain_sum"] = rn
        blh = pd.to_numeric(g["blh_mean"], errors="coerce")
        g["temp_range"] = pd.to_numeric(g["temperature_2m_max"], errors="coerce") - pd.to_numeric(g["temperature_2m_min"], errors="coerce")
        g["dew_point_spread"] = t_m - pd.to_numeric(g["dew_point_2m_mean"], errors="coerce")
        g["wind_u"] = -ws * np.sin(np.deg2rad(wd))
        g["wind_v"] = -ws * np.cos(np.deg2rad(wd))
        g["wind_diff_1d"] = ws - ws.shift(1)
        g["pressure_diff_1d"] = pr - pr.shift(1)
        g["temp_diff_1d"] = t_m - t_m.shift(1)
        g["rain_3d_sum"] = rn.rolling(3, min_periods=1).sum()
        g["rain_7d_sum"] = rn.rolling(7, min_periods=1).sum()
        g["blh_diff_1d"] = blh - blh.shift(1)
        g["blh_eve_diff_1d"] = g["blh_eve_20_23"] - g["blh_eve_20_23"].shift(1)
        g["ventilation_index"] = blh * ws
        g["pm25_stagnation_ratio"] = pd.to_numeric(g.get("PM2.5"), errors="coerce") / np.clip(g["ventilation_index"], 100.0, None)
        g["ventilation_eve_v33"] = g["blh_eve_20_23"] * g["gmet_ws_kmh_eve"].combine_first(ws)
        g["blh_inversion_ratio"] = g["blh_day_mean"] / np.maximum(g["blh_eve_20_23"], 30.0)
        g["blh_eve_drop"] = g["blh_day_mean"] - g["blh_eve_20_23"]
        g["pm25_x_inv_blh"] = pd.to_numeric(g.get("PM2.5_last2h_22_23"), errors="coerce").combine_first(g["PM2.5"]) / np.maximum(g["blh_eve_20_23"], 40.0)
        g["aqi_x_inv_vent_v33"] = aq / np.maximum(g["blh_eve_20_23"] * np.maximum(ws, 1.0), 150.0)

        g["Target_AQI_h1"] = aq.shift(-1)
        g["Target_Date_h1"] = pd.Series(g.index.strftime("%Y-%m-%d"), index=g.index).shift(-1)
        g["Tomorrow_AQI"] = g["Target_AQI_h1"]
        g["Delta_AQI_h1"] = g["Tomorrow_AQI"] - aq
        g["Tomorrow_Risk_Tier"] = g["Tomorrow_AQI"].apply(lambda v: map_risk_tier(v) if pd.notna(v) else np.nan)
        for p in ("PM2.5", "PM10", "NO2", "SO2", "CO", "O3"):
            g[f"Tomorrow_{p}"] = pd.to_numeric(g.get(p), errors="coerce").shift(-1)
        city_frames.append(g.reset_index(drop=True))

    df = pd.concat(city_frames, ignore_index=True).dropna(subset=["AQI", "Tomorrow_AQI"]).reset_index(drop=True)

    # Merge station quantiles, NWP fc_t1_*, CAMS dust, and India VIIRS FIRMS
    df = df.merge(quant_df, on=["City", "Date"], how="left")
    df["PM25_stn_p90_minus_med"] = df["PM25_stn_p90"] - df["PM2.5"]
    df["PM25_stn_med_minus_p10"] = df["PM2.5"] - df["PM25_stn_p10"]
    df["PM25_eve_stn_p90_minus_med"] = df["PM25_eve_stn_p90"] - df["PM2.5_evening_20_23"]
    df["PM25_eve_stn_p90_ratio"] = df["PM25_eve_stn_p90"] / np.clip(df["PM2.5"], 5.0, None)
    df = df.sort_values(["City", "Date"]).reset_index(drop=True)
    for col in ("PM25_stn_p90", "PM25_eve_stn_p90", "PM25_stn_frac_gt120", "PM25_eve_stn_frac_gt120", "gmet_bp_mean"):
        df[f"{col}_diff1" if col != "gmet_bp_mean" else "gmet_bp_diff_1d"] = df[col] - df.groupby("City")[col].shift(1)

    fc_ren = df_fc.rename(columns={
        "Date": "Target_Date_h1",
        "fc_temperature_2m_mean": "fc_t1_temp_mean", "fc_relative_humidity_2m_mean": "fc_t1_rh_mean",
        "fc_surface_pressure_mean": "fc_t1_pressure_mean", "fc_precipitation_sum": "fc_t1_precip_sum",
        "fc_wind_speed_10m_mean": "fc_t1_wind_mean", "fc_wind_direction_10m_dominant": "fc_t1_wind_dir",
        "fc_cloud_cover_mean": "fc_t1_cloud_mean",
    })
    df = df.merge(fc_ren, on=["City", "Target_Date_h1"], how="left")
    for c_f in ("fc_t1_temp_mean", "fc_t1_rh_mean", "fc_t1_pressure_mean", "fc_t1_precip_sum", "fc_t1_wind_mean", "fc_t1_wind_dir", "fc_t1_cloud_mean"):
        df[c_f] = pd.to_numeric(df[c_f], errors="coerce").astype(float)
    df["fc_t1_wind_change"] = df["fc_t1_wind_mean"] - df["wind_speed_10m_mean"]
    df["fc_t1_temp_change"] = df["fc_t1_temp_mean"] - df["temperature_2m_mean"]
    df["fc_t1_press_change"] = df["fc_t1_pressure_mean"] - df["surface_pressure_mean"]
    df["fc_t1_rh_change"] = df["fc_t1_rh_mean"] - df["relative_humidity_2m_mean"]
    df["fc_t1_rain_flag"] = np.where(df["fc_t1_precip_sum"].notna(), (df["fc_t1_precip_sum"] >= 2.0).astype(float), np.nan)
    df["fc_t1_stagnation_risk"] = df["AQI"] / np.maximum(df["fc_t1_wind_mean"], 1.5)
    df["fc_t1_vent_proxy"] = df["blh_eve_20_23"] * df["fc_t1_wind_mean"]
    df["fc_t1_rain_washout"] = df["AQI"] * np.minimum(df["fc_t1_precip_sum"], 20.0) / 20.0
    fc_dir_arr = df["fc_t1_wind_dir"].to_numpy(dtype=float)
    df["fc_t1_wind_u"] = -df["fc_t1_wind_mean"] * np.sin(np.deg2rad(fc_dir_arr))
    df["fc_t1_wind_v"] = -df["fc_t1_wind_mean"] * np.cos(np.deg2rad(fc_dir_arr))

    df = df.merge(df_cams, on=["City", "Date"], how="left").sort_values(["City", "Date"]).reset_index(drop=True)
    df["cams_dust_diff1"] = df["cams_dust_mean"] - df.groupby("City")["cams_dust_mean"].shift(1)
    df["cams_aod_diff1"] = df["cams_aod_mean"] - df.groupby("City")["cams_aod_mean"].shift(1)
    df["cams_dust_pm10_ratio"] = df["cams_dust_mean"] / np.maximum(df["PM10"], 5.0)
    df["cams_aod_x_rh"] = df["cams_aod_mean"] * (df["relative_humidity_2m_mean"] / 100.0)

    # Compute causal spatial neighbors referencing AirSeva 27 reference cities' observed series
    ref_day = pd.read_parquet(DATA_PROCESSED_DIR / "xkdr_cpcb_daily_v3.parquet", columns=["City", "Date", "AQI", "AQI_evening_20_23"])
    ref_day["AQI_diff_1d"] = ref_day.sort_values(["City", "Date"]).groupby("City")["AQI"].diff(1)
    ref_morn = pd.read_parquet(DATA_PROCESSED_DIR / "v34_overnight_trajectory_00_05_ist.parquet", columns=["City", "Date", "morn_AQI_04_05_v34", "morn_aqi_slope"]).rename(columns={"morn_AQI_04_05_v34": "morn_AQI_04_05"})
    ref_mid = pd.read_parquet(DATA_PROCESSED_DIR / "v35_midday_06_11_ist.parquet", columns=["City", "Date", "mid_AQI_10_11"])

    ref_cities = sorted(CITY_COORDS.keys())
    r_lats = np.array([float(CITY_COORDS[c]["lat"]) for c in ref_cities])
    r_lons = np.array([float(CITY_COORDS[c]["lon"]) for c in ref_cities])
    r_to_i = {c: i for i, c in enumerate(ref_cities)}

    ref_d_map = {c: g.set_index("Date")[["AQI", "AQI_evening_20_23", "AQI_diff_1d"]].to_dict("index") for c, g in ref_day.groupby("City")}
    ref_m_map = {c: g.set_index("Date")[["morn_AQI_04_05", "morn_aqi_slope"]].to_dict("index") for c, g in ref_morn.groupby("City")}
    ref_mid_map = {c: g.set_index("Date")["mid_AQI_10_11"].to_dict() for c, g in ref_mid.groupby("City")}

    # First merge morn & mid on unseen cities cleanly
    df = df.merge(morn_df.rename(columns={"Target_Date": "Target_Date_h1"}), on=["City", "Target_Date_h1"], how="left")
    df = df.merge(df_era[["City", "Date", "blh_early_00_05"]].rename(columns={"Date": "Target_Date_h1", "blh_early_00_05": "morn_blh_early_00_05"}), on=["City", "Target_Date_h1"], how="left")
    df["morn_blh_early_00_05"] = pd.to_numeric(df["morn_blh_early_00_05"], errors="coerce").astype(float)
    df = df.merge(mid_df, on=["City", "Target_Date_h1"], how="left")

    # Compute exact upwind/basin spatial features against the 27 AirSeva cities!
    n = len(df)
    sp_cols = {k: np.full(n, np.nan) for k in [
        "sp_nbr_idw_aqi", "sp_nbr_idw_eve", "sp_nbr_idw_diff1", "sp_basin_mean_aqi", "sp_basin_mean_eve",
        "sp_basin_gt250_frac", "sp_near_aqi", "sp_near_eve", "sp_near_diff1", "sp_max_300_aqi",
        "sp_upwind_aqi", "sp_upwind_eve", "sp_delhi_aqi", "sp_delhi_eve", "sp_delhi_diff1",
        "sp_morn_upwind_aqi_04_05", "sp_morn_upwind_slope", "sp_morn_basin_mean_04_05",
        "sp_morn_delhi_04_05", "sp_morn_max_300_aqi", "sp_mid_upwind_aqi_10_11",
        "sp_mid_basin_mean_10_11", "sp_mid_delhi_10_11",
    ]}
    city_geom = {}
    for c in UNSEEN_CITIES:
        dist, brng = _haversine_bearing_vec(coords[c]["lat"], coords[c]["lon"], r_lats, r_lons)
        order = np.argsort(dist)
        city_geom[c] = (dist, brng, order, np.array([AIR_BASIN_MAP.get(rc, 4) == UNSEEN_BASIN_MAP[c] for rc in ref_cities]))

    for idx in range(n):
        c = df["City"].iat[idx]
        d0 = df["Date"].iat[idx]
        d1 = df["Target_Date_h1"].iat[idx]
        dist, brng, order, same_b = city_geom[c]
        wd = df["fc_t1_wind_dir"].iat[idx] if pd.notna(df["fc_t1_wind_dir"].iat[idx]) else df["wind_direction_10m_dominant"].iat[idx]
        wd = 270.0 if pd.isna(wd) else float(wd)
        w_up = (np.maximum(0.0, np.cos(np.deg2rad(wd - brng))) ** 2) * np.where(dist <= 900.0, np.exp(-dist / 350.0), 0.0)
        w_idw = np.where((dist > 1.0) & (dist <= 650.0), 1.0 / np.maximum(dist, 25.0), 0.0)

        aqs = np.array([ref_d_map.get(rc, {}).get(d0, {}).get("AQI", np.nan) for rc in ref_cities], float)
        eves = np.array([ref_d_map.get(rc, {}).get(d0, {}).get("AQI_evening_20_23", np.nan) for rc in ref_cities], float)
        diffs = np.array([ref_d_map.get(rc, {}).get(d0, {}).get("AQI_diff_1d", np.nan) for rc in ref_cities], float)
        maqs = np.array([ref_m_map.get(rc, {}).get(d1, {}).get("morn_AQI_04_05", np.nan) for rc in ref_cities], float)
        mslps = np.array([ref_m_map.get(rc, {}).get(d1, {}).get("morn_aqi_slope", np.nan) for rc in ref_cities], float)
        mids = np.array([ref_mid_map.get(rc, {}).get(d1, np.nan) for rc in ref_cities], float)

        def _wa(v, w):
            m = np.isfinite(v) & (w > 0)
            return float(np.sum(v[m] * w[m]) / np.sum(w[m])) if m.any() else np.nan

        sp_cols["sp_nbr_idw_aqi"][idx] = _wa(aqs, w_idw)
        sp_cols["sp_nbr_idw_eve"][idx] = _wa(eves, w_idw)
        sp_cols["sp_nbr_idw_diff1"][idx] = _wa(diffs, w_idw)
        sp_cols["sp_basin_mean_aqi"][idx] = _wa(aqs, same_b.astype(float))
        sp_cols["sp_basin_mean_eve"][idx] = _wa(eves, same_b.astype(float))
        sp_cols["sp_basin_gt250_frac"][idx] = _wa((aqs > 250.0).astype(float), same_b.astype(float) * np.isfinite(aqs))
        for j in order:
            if np.isfinite(aqs[j]):
                sp_cols["sp_near_aqi"][idx], sp_cols["sp_near_eve"][idx], sp_cols["sp_near_diff1"][idx] = aqs[j], eves[j], diffs[j]
                break
        m3 = (dist <= 300.0) & np.isfinite(aqs)
        if m3.any():
            sp_cols["sp_max_300_aqi"][idx] = float(np.max(aqs[m3]))
        mm3 = (dist <= 300.0) & np.isfinite(maqs)
        if mm3.any():
            sp_cols["sp_morn_max_300_aqi"][idx] = float(np.max(maqs[mm3]))
        sp_cols["sp_upwind_aqi"][idx] = _wa(aqs, w_up)
        sp_cols["sp_upwind_eve"][idx] = _wa(eves, w_up)
        di = r_to_i["Delhi"]
        sp_cols["sp_delhi_aqi"][idx], sp_cols["sp_delhi_eve"][idx], sp_cols["sp_delhi_diff1"][idx] = aqs[di], eves[di], diffs[di]
        sp_cols["sp_morn_upwind_aqi_04_05"][idx] = _wa(maqs, w_up)
        sp_cols["sp_morn_upwind_slope"][idx] = _wa(mslps, w_up)
        sp_cols["sp_morn_basin_mean_04_05"][idx] = _wa(maqs, same_b.astype(float))
        sp_cols["sp_morn_delhi_04_05"][idx] = maqs[di]
        sp_cols["sp_mid_upwind_aqi_10_11"][idx] = _wa(mids, w_up)
        sp_cols["sp_mid_basin_mean_10_11"][idx] = _wa(mids, same_b.astype(float))
        sp_cols["sp_mid_delhi_10_11"][idx] = mids[di]

    df["sp_basin_id"] = df["City"].map(UNSEEN_BASIN_MAP).astype(float)
    for k, arr in sp_cols.items():
        df[k] = arr
    df["sp_upwind_press_grad"] = 0.0
    df["sp_upwind_minus_self_aqi"] = df["sp_upwind_aqi"] - df["AQI"]
    df["sp_upwind_minus_self_eve"] = df["sp_upwind_eve"] - df["AQI_evening_20_23"]
    df["sp_near_minus_self_aqi"] = df["sp_near_aqi"] - df["AQI"]
    df["sp_near_minus_self_eve"] = df["sp_near_eve"] - df["AQI_evening_20_23"]
    df["sp_basin_minus_self_aqi"] = df["sp_basin_mean_aqi"] - df["AQI"]
    df["sp_delhi_minus_self_aqi"] = df["sp_delhi_aqi"] - df["AQI"]
    df["sp_delhi_minus_self_eve"] = df["sp_delhi_eve"] - df["AQI_evening_20_23"]
    for spc in ("sp_upwind_aqi", "sp_near_aqi", "sp_delhi_aqi"):
        df[f"{spc}_lag1"] = df.groupby("City")[spc].shift(1)
        df[f"{spc}_trend1"] = df[spc] - df[f"{spc}_lag1"]

    # FIRMS 2024-2025 active fires for unseen cities
    for col in ("fire_cnt_150km", "fire_frp_150km", "fire_cnt_350km", "fire_frp_350km", "fire_frp_600km", "fire_upwind_frp", "fire_upwind_cnt"):
        df[col] = np.where(df["Date"] <= "2025-12-31", 0.0, np.nan)
    f_list = [pd.read_parquet(FIRMS_CACHE_DIR / f"viirs_india_{y}.parquet") for y in (2024, 2025) if (FIRMS_CACHE_DIR / f"viirs_india_{y}.parquet").exists()]
    if f_list:
        fdf = pd.concat(f_list, ignore_index=True)
        fdf = fdf[fdf["ist_hour"] <= 22]
        by_d = {str(d): g for d, g in fdf.groupby("Date")}
        for idx in range(len(df)):
            dg = by_d.get(str(df["Date"].iat[idx]))
            if dg is None or dg.empty:
                continue
            c = df["City"].iat[idx]
            lat, lon = coords[c]["lat"], coords[c]["lon"]
            fl, fn, ff = dg["latitude"].to_numpy(float), dg["longitude"].to_numpy(float), dg["frp"].to_numpy(float)
            box = (np.abs(fl - lat) <= 6.2) & (np.abs(fn - lon) <= 6.5)
            if not box.any():
                continue
            dist, brng = _haversine_bearing_vec(lat, lon, fl[box], fn[box])
            fb = ff[box]
            m150, m350, m600 = dist <= 150.0, dist <= 350.0, dist <= 600.0
            df["fire_cnt_150km"].iat[idx] = float(m150.sum())
            df["fire_frp_150km"].iat[idx] = float(fb[m150].sum())
            df["fire_cnt_350km"].iat[idx] = float(m350.sum())
            df["fire_frp_350km"].iat[idx] = float(fb[m350].sum())
            df["fire_frp_600km"].iat[idx] = float(fb[m600].sum())
            wd = 270.0 if pd.isna(df["wind_direction_10m_dominant"].iat[idx]) else float(df["wind_direction_10m_dominant"].iat[idx])
            if m600.any():
                cw = np.maximum(0.0, np.cos(np.deg2rad(wd - brng[m600]))) ** 2
                df["fire_upwind_frp"].iat[idx] = float(np.sum(fb[m600] * cw * np.exp(-dist[m600] / 220.0)))
                df["fire_upwind_cnt"].iat[idx] = float(np.sum((cw > 0.25) & (dist[m600] <= 400.0)))
    for col in ("fire_upwind_frp", "fire_frp_350km"):
        df[f"{col}_roll3"] = df.groupby("City")[col].transform(lambda s: s.rolling(3, min_periods=1).mean())
        df[f"{col}_roll7"] = df.groupby("City")[col].transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["fire_log_upwind_frp"] = np.log1p(df["fire_upwind_frp"])
    df["fire_log_frp_350"] = np.log1p(df["fire_frp_350km"])
    df["fire_upwind_diff1"] = df["fire_upwind_frp"] - df.groupby("City")["fire_upwind_frp"].shift(1)
    df["fire_smoke_trap_idx"] = df["fire_log_upwind_frp"] * (500.0 / np.maximum(df["blh_eve_20_23"], 60.0)) / np.maximum(df["wind_speed_10m_mean"], 1.5)
    df["fire_advection_nwp"] = df["fire_log_upwind_frp"] / np.maximum(df["fc_t1_wind_mean"], 1.5)

    # Derived morning & intraday features matching V3.4/V3.5 identically
    df["morn_aqi_minus_prev_day"] = df["morn_AQI_04_05"] - df["AQI"]
    df["morn_aqi_minus_prev_eve"] = df["morn_AQI_04_05"] - df["AQI_evening_20_23"]
    df["morn_pm25_trap"] = df["morn_PM25_04_05"] / np.maximum(df["morn_blh_early_00_05"], 40.0)
    df["morn_ws_drop_vs_prev"] = df["morn_WS_04_05"] - df["wind_speed_10m_mean"]
    df["sp_morn_upwind_minus_self"] = df["sp_morn_upwind_aqi_04_05"] - df["morn_AQI_04_05"]
    df["sp_morn_delhi_minus_self"] = df["sp_morn_delhi_04_05"] - df["morn_AQI_04_05"]
    df["morn_aqi_05_vs_0405"] = df["morn_AQI_05h"] - df["morn_AQI_04_05"]
    df["morn_aqi_0405_vs_prev_mean3"] = df["morn_AQI_04_05"] - df["AQI_roll_mean_3d"]
    df["morn_pm25_x_rh_0405"] = df["morn_PM25_04_05"] * (df["morn_RH_04_05"] / 100.0)
    solar_clr = np.clip(100.0 - df["fc_t1_cloud_mean"], 10.0, 100.0) / 100.0
    df["morn_nwp_disp_score"] = df["fc_t1_wind_mean"] * solar_clr * np.sqrt(np.maximum(df["morn_blh_early_00_05"].fillna(80.0), 20.0))
    df["morn_pm25_over_nwp_disp"] = df["morn_PM25_04_05"] / np.maximum(df["morn_nwp_disp_score"], 5.0)
    df["morn_aqi_over_nwp_wind"] = df["morn_AQI_04_05"] / np.maximum(df["fc_t1_wind_mean"], 1.5)
    df["morn_pm25_persistence_ratio"] = df["morn_PM25_04_05"] / np.maximum(df["PM2.5_roll_3d"], 5.0)
    df["morn_aqi_over_roll7"] = df["morn_AQI_04_05"] / np.maximum(df["AQI_roll_mean_7d"], 10.0)

    df["sp_mid_upwind_minus_self"] = df["sp_mid_upwind_aqi_10_11"] - df["mid_AQI_10_11"]
    df["mid_aqi_change_vs_05h"] = df["mid_AQI_10_11"] - df["morn_AQI_05h"]
    df["mid_aqi_mean_00_11"] = 0.45 * df["morn_AQI_00_05"] + 0.55 * df["mid_AQI_06_11"]
    df["mid_pm25_vent_ratio"] = df["mid_PM25_10_11"] / np.maximum(df["morn_PM25_04_05"], 5.0)
    df["mid_ws_pickup_vs_05h"] = df["mid_WS_10_11"] - df["morn_WS_05h"]
    df["mid_rh_drop_vs_0405"] = df["morn_RH_04_05"] - df["mid_RH_10_11"]
    df["mid_at_warmup_vs_0405"] = df["mid_AT_10_11"] - df["morn_AT_04_05"]
    df["mid_aqi_over_nwp_wind"] = df["mid_AQI_10_11"] / np.maximum(df["fc_t1_wind_mean"], 1.5)

    # V3.6 causal 00..11h integral + NWP aft/eve features (zero contact with training set)
    df = enrich_with_v36_features(df, df_00_11, df_nwp_ae, df_daily_targets=None)
    if "Tomorrow_PM2.5" in df.columns:
        df["Tomorrow_PM25"] = pd.to_numeric(df["Tomorrow_PM2.5"], errors="coerce")

    b34 = joblib.load(PROJECT_ROOT / "reports" / "v34_opt" / "v34_0600_bundle.joblib")
    b35 = joblib.load(PROJECT_ROOT / "reports" / "v35_opt" / "v35_1200_intraday_bundle.joblib")
    df = add_classification_features_df(df, b34["priors"])

    # Assign basin-level priors (unseen cities have 0 prior history)
    df["v35_basin_id"] = df["City"].map(lambda c: float(UNSEEN_BASIN_V35.get(c, 5)))
    df["v35_is_apr_sep"] = pd.to_datetime(df["Target_Date_h1"]).dt.month.isin([4, 5, 6, 7, 8, 9]).astype(float)
    df["v35_city_hr_prior"] = float(b34["priors"].get("global_hr_rate", 0.05))
    df["v35_morn_x_winter"] = pd.to_numeric(df["morn_AQI_04_05"], errors="coerce").fillna(100.0) * (1.0 - 0.5 * df["v35_is_apr_sep"])

    # Filter strictly >= 2025-01-01 after full 30-day warm-up
    df_out = df[df["Date"] >= "2025-01-01"].sort_values(["Date", "City"]).reset_index(drop=True)
    # Guarantee every single V3.5 column exists cleanly
    for col in b35["feats"]:
        if col not in df_out.columns:
            df_out[col] = np.nan

    tmp = out_pq.with_suffix(".tmp.parquet")
    df_out.to_parquet(tmp, index=False)
    tmp.replace(out_pq)

    shutil.rmtree(tmp_meas, ignore_errors=True)
    nwp_ae_cache.unlink(missing_ok=True)
    print(f"Saved UNSEEN 12-city holdout {out_pq}: {len(df_out):,} rows x {df_out.shape[1]} cols ({df_out['Date'].min()} .. {df_out['Date'].max()}) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
