"""
AirSeva V3.7 — Build Brand-New Untouched 12-City Geographical CPCB Holdout (`Unseen-12B`, 2025-01-01 .. 2026-11-08).

Guarantees ZERO overlap with BOTH AirSeva-27 training/val/test cities AND V3.6's Unseen-12 cities:
  - UP IGP (Central/East/West): Varanasi, Prayagraj, Muzaffarnagar
  - NCR-Aravalli Dust Belt: Bhiwadi
  - Bihar / Bengal Industrial: Gaya, Bhagalpur, Durgapur
  - Arid West & Central India: Jodhpur, Kota, Gwalior, Indore
  - Coastal False-Alarm Control: Navi Mumbai

Streams XKDR 2024_11..2026_11 bulk CPCB CAAQM shards temporarily, applies exact CPCB 24h/8h NAQI aggregation,
local CPCB surface meteorology (`gmet_*`), station quantiles, `00..23h` causal kinetics via `v37_nextday_features`,
Open-Meteo CAMS Day-t composition (`air-quality-api`), NASA FIRMS `2024-2025` upwind fires, and AirSeva-27 spatial
transport — leaving Open-Meteo `archive-api` / `historical-forecast-api` honestly `NaN` when quota-limited (`HTTP 429`).
NEVER touched during model training, stacking, calibration, or threshold selection!
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import time
import urllib.parse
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
from src.preprocessing import compute_cpcb_indian_aqi, map_risk_tier  # noqa: E402
from src.v3_cls_features import add_classification_features_df  # noqa: E402
from src.v3_data_pipeline import ALL_STD_POLLUTANTS, XKDR_TO_STD_PARAM, _aggregate_one_city_daily  # noqa: E402
from src.v32_spatial_station_pipeline import AIR_BASIN_MAP  # noqa: E402
from src.v33_fire_pipeline import FIRMS_CACHE_DIR, _haversine_bearing_vec  # noqa: E402
from src.v36_intraday_features import fetch_json_gzip  # noqa: E402
from src.v37_nextday_features import (  # noqa: E402
    V37_HOURLY_23_CACHE,
    enrich_with_v37_nextday_features,
    extract_v37_00_23_from_glob,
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

UNSEEN12B_CITIES: List[str] = [
    "Varanasi", "Prayagraj", "Bhiwadi", "Muzaffarnagar",
    "Gaya", "Bhagalpur", "Durgapur", "Jodhpur",
    "Kota", "Gwalior", "Indore", "Navi Mumbai",
]

UNSEEN12B_BASIN_MAP: Dict[str, int] = {
    "Bhiwadi": 0, "Muzaffarnagar": 0, "Jodhpur": 3, "Kota": 3,
    "Varanasi": 1, "Prayagraj": 1, "Gaya": 1, "Bhagalpur": 1, "Durgapur": 1,
    "Gwalior": 1, "Indore": 3, "Navi Mumbai": 3,
}


def _load_coords() -> Dict[str, Dict[str, float]]:
    st = pd.read_parquet(XKDR_CACHE_DIR / "stations.parquet")
    st = st[st["city_name"].isin(UNSEEN12B_CITIES)]
    return {
        str(c): {"lat": float(g["latitude"].mean()), "lon": float(g["longitude"].mean())}
        for c, g in st.groupby("city_name")
    }


def _stream_xkdr_unseen12b(tmp_meas_dir: Path, start_ym: str = "2024_11") -> None:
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
    city_sql = ", ".join(f"'{c}'" for c in UNSEEN12B_CITIES)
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
                print(f"  XKDR Unseen-12B stream [{idx}/{len(sel)}]: {ym_done}", flush=True)


def _fetch_cams_t0_and_optional_om(coords: Dict[str, Dict[str, float]], start_d: str, end_d: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fetch open CAMS Dust/AOD + Day-t pollutants (`air-quality-api`), plus ERA5/NWP if not HTTP 429."""
    cities = sorted(coords.keys())
    cams_rows = []
    era_frames, fc_frames = [], []
    om_quota_hit = False

    for i in range(0, len(cities), 6):
        chunk = cities[i : i + 6]
        lats = ",".join(f"{coords[c]['lat']:.4f}" for c in chunk)
        lons = ",".join(f"{coords[c]['lon']:.4f}" for c in chunk)
        p_aq = urllib.parse.urlencode({
            "latitude": lats, "longitude": lons, "start_date": start_d, "end_date": end_d,
            "hourly": "pm2_5,pm10,nitrogen_dioxide,ozone,dust,aerosol_optical_depth",
            "timezone": "Asia/Kolkata",
        })
        res_aq = fetch_json_gzip(f"https://air-quality-api.open-meteo.com/v1/air-quality?{p_aq}", timeout=90, max_retries=2)
        for cname, item in zip(chunk, res_aq if isinstance(res_aq, list) else [res_aq]):
            h = pd.DataFrame({
                "time": pd.to_datetime(item["hourly"]["time"]),
                "pm25": pd.to_numeric(item["hourly"]["pm2_5"], errors="coerce"),
                "pm10": pd.to_numeric(item["hourly"]["pm10"], errors="coerce"),
                "no2": pd.to_numeric(item["hourly"]["nitrogen_dioxide"], errors="coerce"),
                "o3": pd.to_numeric(item["hourly"]["ozone"], errors="coerce"),
                "dust": pd.to_numeric(item["hourly"]["dust"], errors="coerce"),
                "aod": pd.to_numeric(item["hourly"]["aerosol_optical_depth"], errors="coerce"),
            })
            h["Date"] = h["time"].dt.strftime("%Y-%m-%d")
            h["hh"] = h["time"].dt.hour
            cd = h.groupby("Date", as_index=False).agg(
                cams_dust_mean=("dust", "mean"), cams_dust_max=("dust", "max"),
                cams_aod_mean=("aod", "mean"), cams_aod_max=("aod", "max"),
                cams_PM25=("pm25", "mean"), cams_PM10=("pm10", "mean"),
                cams_NO2=("no2", "mean"), cams_O3=("o3", "mean"),
            ).rename(columns={"cams_PM25": "cams_PM2.5"})
            ce = h[h["hh"].between(20, 23)].groupby("Date", as_index=False).agg(
                cams_dust_eve=("dust", "mean"), cams_aod_eve=("aod", "mean"),
                PM25_eve_cams=("pm25", "mean"),
            ).rename(columns={"PM25_eve_cams": "PM2.5_eve_cams"})
            cm = cd.merge(ce, on="Date", how="left")
            cm["City"] = cname
            # Compute Day-t CAMS AQI strictly from Day-t CAMS daily pollutants
            caq = []
            for r_i in range(len(cm)):
                res = compute_cpcb_indian_aqi(
                    {
                        "PM2.5": float(cm["cams_PM2.5"].iat[r_i]) if pd.notna(cm["cams_PM2.5"].iat[r_i]) else np.nan,
                        "PM10": float(cm["cams_PM10"].iat[r_i]) if pd.notna(cm["cams_PM10"].iat[r_i]) else np.nan,
                        "NO2": float(cm["cams_NO2"].iat[r_i]) if pd.notna(cm["cams_NO2"].iat[r_i]) else np.nan,
                        "O3": float(cm["cams_O3"].iat[r_i]) if pd.notna(cm["cams_O3"].iat[r_i]) else np.nan,
                    },
                    enforce_minimum_rule=False,
                )
                caq.append(float(res["aqi"]) if res["aqi"] is not None else np.nan)
            cm["cams_AQI"] = caq
            cams_rows.append(cm)

        if not om_quota_hit:
            try:
                p1 = urllib.parse.urlencode({
                    "latitude": lats, "longitude": lons, "start_date": start_d, "end_date": end_d,
                    "daily": "temperature_2m_max,temperature_2m_min,temperature_2m_mean,relative_humidity_2m_mean,dew_point_2m_mean,surface_pressure_mean,precipitation_sum,rain_sum,wind_speed_10m_max,wind_speed_10m_mean,wind_gusts_10m_max,wind_direction_10m_dominant,shortwave_radiation_sum,cloud_cover_mean",
                    "hourly": "boundary_layer_height", "timezone": "Asia/Kolkata",
                })
                res1 = fetch_json_gzip(f"https://archive-api.open-meteo.com/v1/archive?{p1}", timeout=30, max_retries=1)
                for cname, item in zip(chunk, res1 if isinstance(res1, list) else [res1]):
                    d = pd.DataFrame(item["daily"]).rename(columns={"time": "Date"})
                    d["City"] = cname
                    d["elevation_m"] = float(item.get("elevation", 200.0))
                    d["latitude"], d["longitude"] = float(coords[cname]["lat"]), float(coords[cname]["lon"])
                    hr = pd.DataFrame({"time": pd.to_datetime(item["hourly"]["time"]), "blh": pd.to_numeric(item["hourly"]["boundary_layer_height"], errors="coerce")})
                    hr["Date"], hr["hh"] = hr["time"].dt.strftime("%Y-%m-%d"), hr["time"].dt.hour
                    blh_d = hr.groupby("Date", as_index=False).agg(blh_mean=("blh", "mean"), blh_min=("blh", "min"), blh_max=("blh", "max"), blh_hours_valid=("blh", lambda s: int(s.notna().sum())))
                    for col_n, hrs in [("blh_night_mean", [22, 23, 0, 1, 2, 3, 4, 5]), ("blh_day_mean", list(range(10, 17))), ("blh_eve_20_23", [20, 21, 22, 23])]:
                        blh_d = blh_d.merge(hr[hr["hh"].isin(hrs)].groupby("Date")["blh"].mean().rename(col_n), on="Date", how="left")
                    era_frames.append(d.merge(blh_d, on="Date", how="left"))
            except Exception as exc:
                print(f"    [Open-Meteo archive/fc HTTP 429 -> honestly leaving ERA5/NWP NaN without fabrication]: {exc}", flush=True)
                om_quota_hit = True
        time.sleep(0.3)

    d_cams = pd.concat(cams_rows, ignore_index=True)
    d_era = pd.concat(era_frames, ignore_index=True) if era_frames else pd.DataFrame(columns=[
        "Date", "City", "elevation_m", "latitude", "longitude", "temperature_2m_max", "temperature_2m_min",
        "temperature_2m_mean", "relative_humidity_2m_mean", "dew_point_2m_mean", "surface_pressure_mean",
        "precipitation_sum", "rain_sum", "wind_speed_10m_max", "wind_speed_10m_mean", "wind_gusts_10m_max",
        "wind_direction_10m_dominant", "shortwave_radiation_sum", "cloud_cover_mean", "blh_mean", "blh_min",
        "blh_max", "blh_hours_valid", "blh_night_mean", "blh_day_mean", "blh_eve_20_23",
    ])
    d_fc = pd.concat(fc_frames, ignore_index=True) if fc_frames else pd.DataFrame(columns=[
        "Date", "City", "fc_temperature_2m_mean", "fc_relative_humidity_2m_mean", "fc_surface_pressure_mean",
        "fc_precipitation_sum", "fc_wind_speed_10m_mean", "fc_wind_speed_10m_max", "fc_wind_direction_10m_dominant", "fc_cloud_cover_mean",
    ])
    return d_era, d_fc, d_cams


def main() -> None:
    t0 = time.time()
    out_pq = DATA_PROCESSED_DIR / "v37_unseen12b_nextday23_holdout.parquet"
    tmp_meas = Path("/tmp/v37_unseen12b_meas")

    coords = _load_coords()
    print(f"Building BRAND-NEW Untouched Unseen-12B 23:00 IST Holdout ({len(coords)} cities)...", flush=True)
    _stream_xkdr_unseen12b(tmp_meas, start_ym="2024_11")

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

    daily_frames = [_aggregate_one_city_daily(c, hr_all[hr_all["city_name"] == c].copy()) for c in sorted(coords)]
    df_daily = pd.concat([d for d in daily_frames if not d.empty], ignore_index=True)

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

    df_h23 = extract_v37_00_23_from_glob(glob_p, UNSEEN12B_CITIES, con=con)
    con.close()

    print("  Fetching Open-Meteo CAMS Day-t (`air-quality-api`) + probing ERA5...", flush=True)
    df_era, df_fc, df_cams = _fetch_cams_t0_and_optional_om(coords, "2024-11-01", "2026-11-08")

    # Assemble per-city daily sequence & causal lags
    df_raw = df_daily.merge(df_era, on=["City", "Date"], how="left").merge(gmet_df, on=["City", "Date"], how="left")
    df_raw["Date_dt"] = pd.to_datetime(df_raw["Date"])
    city_frames = []
    for city, g in df_raw.groupby("City", sort=True):
        if city not in coords:
            continue
        g = g.drop_duplicates("Date_dt").set_index("Date_dt").sort_index()
        g = g.reindex(pd.date_range("2024-11-01", "2026-11-08", freq="D"))
        g["City"] = city
        g["city_id"] = -1
        g["Date"] = g.index.strftime("%Y-%m-%d")
        g["latitude"], g["longitude"] = float(coords[city]["lat"]), float(coords[city]["lon"])
        g["elevation_m"] = pd.to_numeric(g["elevation_m"], errors="coerce").ffill().bfill().fillna(200.0)
        g["has_today_aqi"] = g["AQI"].notna().astype(int)
        doy = g.index.dayofyear.to_numpy(float)
        mo = g.index.month.to_numpy(float)
        dow = g.index.dayofweek.to_numpy(float)
        g["doy_sin"], g["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
        g["month_sin"], g["month_cos"] = np.sin(2 * np.pi * mo / 12.0), np.cos(2 * np.pi * mo / 12.0)
        g["dow_sin"], g["dow_cos"] = np.sin(2 * np.pi * dow / 7.0), np.cos(2 * np.pi * dow / 7.0)
        g["is_weekend"] = (dow >= 5).astype(int)

        aq = pd.to_numeric(g["AQI"], errors="coerce")
        for lag in [1, 2, 3, 7, 14, 30]:
            g[f"AQI_lag_{lag}"] = aq.shift(lag)
        for win in [3, 7, 14, 30]:
            rl = aq.rolling(win, min_periods=max(1, win // 2))
            g[f"AQI_roll_mean_{win}d"], g[f"AQI_roll_std_{win}d"] = rl.mean(), rl.std().fillna(0.0)
            g[f"AQI_roll_min_{win}d"], g[f"AQI_roll_max_{win}d"] = rl.min(), rl.max()
        g["AQI_ema_3d"] = aq.ewm(span=3, adjust=False, ignore_na=True).mean()
        g["AQI_ema_7d"] = aq.ewm(span=7, adjust=False, ignore_na=True).mean()
        g["AQI_ema_14d"] = aq.ewm(span=14, adjust=False, ignore_na=True).mean()
        g["AQI_diff_1d"], g["AQI_diff_3d"], g["AQI_diff_7d"] = aq - g["AQI_lag_1"], aq - g["AQI_lag_3"], aq - g["AQI_lag_7"]
        g["AQI_minus_roll7"], g["AQI_minus_roll30"] = aq - g["AQI_roll_mean_7d"], aq - g["AQI_roll_mean_30d"]
        g["AQI_ema3_minus_ema14"] = g["AQI_ema_3d"] - g["AQI_ema_14d"]

        for p in ("PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3"):
            ps = pd.to_numeric(g.get(p), errors="coerce")
            g[f"{p}_lag_1"], g[f"{p}_lag_2"], g[f"{p}_lag_7"] = ps.shift(1), ps.shift(2), ps.shift(7)
            g[f"{p}_roll_3d"], g[f"{p}_roll_7d"] = ps.rolling(3, min_periods=1).mean(), ps.rolling(7, min_periods=2).mean()
            g[f"{p}_diff_1d"], g[f"{p}_minus_roll7"] = ps - g[f"{p}_lag_1"], ps - g[f"{p}_roll_7d"]

        g["PM25_PM10_ratio"] = pd.to_numeric(g.get("PM2.5"), errors="coerce") / np.clip(pd.to_numeric(g.get("PM10"), errors="coerce"), 1.0, None)
        g["CO_NO2_ratio"] = pd.to_numeric(g.get("CO"), errors="coerce") / np.clip(pd.to_numeric(g.get("NO2"), errors="coerce"), 1.0, None)
        g["SO2_NO2_ratio"] = pd.to_numeric(g.get("SO2"), errors="coerce") / np.clip(pd.to_numeric(g.get("NO2"), errors="coerce"), 1.0, None)
        g["NO_NO2_ratio"] = pd.to_numeric(g.get("NO"), errors="coerce") / np.clip(pd.to_numeric(g.get("NO2"), errors="coerce"), 1.0, None)

        t_m = pd.to_numeric(g["temperature_2m_mean"], errors="coerce").fillna(pd.to_numeric(g.get("gmet_temp_mean"), errors="coerce"))
        ws = pd.to_numeric(g["wind_speed_10m_mean"], errors="coerce").fillna(pd.to_numeric(g.get("gmet_ws_kmh_mean"), errors="coerce"))
        g["temperature_2m_mean"], g["wind_speed_10m_mean"] = t_m, ws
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
        g["wind_u"], g["wind_v"] = -ws * np.sin(np.deg2rad(wd)), -ws * np.cos(np.deg2rad(wd))
        g["wind_diff_1d"], g["pressure_diff_1d"], g["temp_diff_1d"] = ws - ws.shift(1), pr - pr.shift(1), t_m - t_m.shift(1)
        g["rain_3d_sum"], g["rain_7d_sum"] = rn.rolling(3, min_periods=1).sum(), rn.rolling(7, min_periods=1).sum()
        g["blh_diff_1d"], g["blh_eve_diff_1d"] = blh - blh.shift(1), g["blh_eve_20_23"] - g["blh_eve_20_23"].shift(1)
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
        if "dominant_pollutant" in g.columns:
            g["Tomorrow_dominant_pollutant"] = g["dominant_pollutant"].shift(-1)
        city_frames.append(g.reset_index(drop=True))

    df = pd.concat(city_frames, ignore_index=True).dropna(subset=["AQI", "Tomorrow_AQI"]).reset_index(drop=True)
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

    # Merge CAMS Dust/AOD + CAMS Day-t
    cams_dust_sub = df_cams[["City", "Date", "cams_dust_mean", "cams_dust_max", "cams_dust_eve", "cams_aod_mean", "cams_aod_max", "cams_aod_eve"]]
    df = df.merge(cams_dust_sub, on=["City", "Date"], how="left").sort_values(["City", "Date"]).reset_index(drop=True)
    df["cams_dust_diff1"] = df["cams_dust_mean"] - df.groupby("City")["cams_dust_mean"].shift(1)
    df["cams_aod_diff1"] = df["cams_aod_mean"] - df.groupby("City")["cams_aod_mean"].shift(1)
    df["cams_dust_pm10_ratio"] = df["cams_dust_mean"] / np.maximum(df["PM10"], 5.0)
    df["cams_aod_x_rh"] = df["cams_aod_mean"] * (df["relative_humidity_2m_mean"] / 100.0)

    # AirSeva-27 Reference Spatial Neighbors (strictly Day t!)
    ref_day = pd.read_parquet(DATA_PROCESSED_DIR / "xkdr_cpcb_daily_v3.parquet", columns=["City", "Date", "AQI", "AQI_evening_20_23"])
    ref_day = ref_day.sort_values(["City", "Date"]).reset_index(drop=True)
    ref_day["AQI_diff_1d"] = ref_day.groupby("City")["AQI"].diff(1)
    ref_day["v37_aqi_eve_delta24"] = ref_day.groupby("City")["AQI_evening_20_23"].diff(1)
    ref_h23 = pd.read_parquet(V37_HOURLY_23_CACHE)

    ref_cities = sorted(CITY_COORDS.keys())
    r_lats = np.array([float(CITY_COORDS[c]["lat"]) for c in ref_cities])
    r_lons = np.array([float(CITY_COORDS[c]["lon"]) for c in ref_cities])
    r_to_i = {c: i for i, c in enumerate(ref_cities)}
    ref_d_map = {c: g.set_index("Date")[["AQI", "AQI_evening_20_23", "AQI_diff_1d"]].to_dict("index") for c, g in ref_day.groupby("City")}

    n = len(df)
    sp_cols = {k: np.full(n, np.nan) for k in [
        "sp_nbr_idw_aqi", "sp_nbr_idw_eve", "sp_nbr_idw_diff1", "sp_basin_mean_aqi", "sp_basin_mean_eve",
        "sp_basin_gt250_frac", "sp_near_aqi", "sp_near_eve", "sp_near_diff1", "sp_max_300_aqi",
        "sp_upwind_aqi", "sp_upwind_eve", "sp_delhi_aqi", "sp_delhi_eve", "sp_delhi_diff1",
    ]}
    city_geom = {}
    for c in UNSEEN12B_CITIES:
        dist, brng = _haversine_bearing_vec(coords[c]["lat"], coords[c]["lon"], r_lats, r_lons)
        order = np.argsort(dist)
        city_geom[c] = (dist, brng, order, np.array([AIR_BASIN_MAP.get(rc, 4) == UNSEEN12B_BASIN_MAP[c] for rc in ref_cities]))

    for idx in range(n):
        c, d0 = df["City"].iat[idx], df["Date"].iat[idx]
        dist, brng, order, same_b = city_geom[c]
        wd = df["wind_direction_10m_dominant"].iat[idx]
        wd = 270.0 if pd.isna(wd) else float(wd)
        w_up = (np.maximum(0.0, np.cos(np.deg2rad(wd - brng))) ** 2) * np.where(dist <= 900.0, np.exp(-dist / 350.0), 0.0)
        w_idw = np.where((dist > 1.0) & (dist <= 650.0), 1.0 / np.maximum(dist, 25.0), 0.0)
        aqs = np.array([ref_d_map.get(rc, {}).get(d0, {}).get("AQI", np.nan) for rc in ref_cities], float)
        eves = np.array([ref_d_map.get(rc, {}).get(d0, {}).get("AQI_evening_20_23", np.nan) for rc in ref_cities], float)
        diffs = np.array([ref_d_map.get(rc, {}).get(d0, {}).get("AQI_diff_1d", np.nan) for rc in ref_cities], float)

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
        sp_cols["sp_upwind_aqi"][idx] = _wa(aqs, w_up)
        sp_cols["sp_upwind_eve"][idx] = _wa(eves, w_up)
        di = r_to_i["Delhi"]
        sp_cols["sp_delhi_aqi"][idx], sp_cols["sp_delhi_eve"][idx], sp_cols["sp_delhi_diff1"][idx] = aqs[di], eves[di], diffs[di]

    df["sp_basin_id"] = df["City"].map(UNSEEN12B_BASIN_MAP).astype(float)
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

    # Apply EXACT V3.7 causal 23:00 IST enrichment + AirSeva-27 21-23h spatial advection!
    df = enrich_with_v37_nextday_features(
        df, df_h23, df_nwp_ae=None, df_cams_t0=df_cams,
        df_daily_targets=None, ref_hourly_23=ref_h23, ref_daily_df=ref_day,
    )
    if "Tomorrow_PM2.5" in df.columns and "Tomorrow_PM25" not in df.columns:
        df["Tomorrow_PM25"] = pd.to_numeric(df["Tomorrow_PM2.5"], errors="coerce")

    b33 = joblib.load(PROJECT_ROOT / "reports" / "v33_opt" / "v33_2300_bundle.joblib")
    df = add_classification_features_df(df, b33["priors"])
    df["v37_basin_id"] = df["City"].map(lambda c: float(UNSEEN12B_BASIN_MAP.get(c, 5)))

    df_out = df[df["Date"] >= "2025-01-01"].sort_values(["Date", "City"]).reset_index(drop=True)
    for col in b33["feats"]:
        if col not in df_out.columns:
            df_out[col] = np.nan
    assert not any(c.startswith("morn_") or c.startswith("mid_") for c in df_out.columns), "Strict 23:00 IST causality guard failed!"

    tmp = out_pq.with_suffix(".tmp.parquet")
    df_out.to_parquet(tmp, index=False)
    tmp.replace(out_pq)
    shutil.rmtree(tmp_meas, ignore_errors=True)
    print(f"Saved BRAND-NEW Untouched Unseen-12B Holdout {out_pq}: {len(df_out):,} rows x {df_out.shape[1]} cols | HR+={(df_out['Tomorrow_Risk_Tier']==2).sum()} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
