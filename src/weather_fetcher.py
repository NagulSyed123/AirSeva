"""
Verified environmental data acquisition client for Air Seva.
Supports:
- Open-Meteo Air Quality API (modeled Copernicus CAMS daily aggregation, CO ug/m3 -> mg/m3)
- Open-Meteo Weather Forecast & Historical Archive API (+ boundary_layer_height)
- Optional OpenAQ v3 & XKDR India station ingestion when configured via environment variables

Strictly never substitutes hardcoded pollutant approximations (NH3/NO/NOx) or 2020 snapshots
when live data is unavailable.
"""

import json
import math
import os
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np

from config import CITY_COORDS, DEFAULT_CACHE_TTL_SECONDS
from src.environmental_intelligence import (
    build_provenance_record,
    extract_weather_intelligence,
    validate_aqi_value,
    validate_pollutant_readings,
)
from src.feature_engineering import build_single_day_feature_dict
from src.preprocessing import compute_cpcb_aqi_from_hourly

IST_TZ = ZoneInfo("Asia/Kolkata")
_CACHE_LOCK = threading.Lock()
_CACHE_EPOCH = 0
_LIVE_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_WX_LIGHT_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_CITY_LOCKS: Dict[str, threading.Lock] = {}
_WX_LOCKS: Dict[str, threading.Lock] = {}


def _get_lock(pool: Dict[str, threading.Lock], key: str) -> threading.Lock:
    with _CACHE_LOCK:
        lk = pool.get(key)
        if lk is None:
            lk = threading.Lock()
            pool[key] = lk
        return lk


def get_telemetry_cache_epoch() -> int:
    """Monotonic generation counter bumped whenever telemetry caches are cleared."""
    with _CACHE_LOCK:
        return _CACHE_EPOCH


def clear_telemetry_cache() -> None:
    """Clear in-memory telemetry caches (primarily for isolated tests)."""
    global _CACHE_EPOCH
    with _CACHE_LOCK:
        _CACHE_EPOCH += 1
        _LIVE_CACHE.clear()
        _WX_LIGHT_CACHE.clear()


def _build_wx_url(lat: float, lon: float, past_days: int = 10) -> str:
    return (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}"
        f"&current=temperature_2m,relative_humidity_2m,apparent_temperature,is_day,precipitation,rain,weather_code,cloud_cover,surface_pressure,wind_speed_10m,wind_direction_10m,wind_gusts_10m"
        f"&hourly=temperature_2m,relative_humidity_2m,dew_point_2m,surface_pressure,"
        f"precipitation,rain,wind_speed_10m,wind_gusts_10m,wind_direction_10m,shortwave_radiation,boundary_layer_height,cloud_cover,"
        f"apparent_temperature,weather_code,precipitation_probability,visibility,uv_index,is_day"
        f"&daily=weather_code,temperature_2m_max,temperature_2m_min,apparent_temperature_max,apparent_temperature_min,"
        f"sunrise,sunset,uv_index_max,precipitation_sum,precipitation_probability_max,wind_speed_10m_max,wind_gusts_10m_max,wind_direction_10m_dominant"
        f"&past_days={past_days}&forecast_days=3&timezone=Asia/Kolkata"
    )


def fetch_light_weather_intelligence(city: str, use_cache: bool = True) -> Dict[str, Any]:
    """
    Fast, independent weather-only fetcher decoupled from CAMS AQ, NASA FIRMS, and ML inference.
    Reuses `_LIVE_CACHE[city]` immediately when warm; otherwise fetches ONLY Open-Meteo NWP weather
    under a per-city single-flight lock with SQLite persistent cache + bounded stale fallback.
    """
    if city not in CITY_COORDS:
        raise ValueError(f"Unsupported city: {city}")
    t0 = time.monotonic()

    if use_cache:
        with _CACHE_LOCK:
            lc = _LIVE_CACHE.get(city)
            if lc is not None and (time.monotonic() - lc[0]) < DEFAULT_CACHE_TTL_SECONDS:
                p = lc[1]
                wi = p.get("weather_intelligence")
                if wi:
                    return {
                        "available": bool(wi.get("available")),
                        "weather_intelligence": wi,
                        "aqi_provenance": p.get("aqi_provenance"),
                        "data_validation": p.get("data_validation"),
                        "current_aqi": (p.get("current_instant") or {}).get("aqi"),
                        "forecast_issued_at_ist": p.get("forecast_issued_at_ist"),
                        "observation_cutoff_ist": p.get("observation_cutoff_ist"),
                        "cached": True,
                        "cache_source": "live_bundle_cache",
                        "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    }
            wc = _WX_LIGHT_CACHE.get(city)
            if wc is not None and (time.monotonic() - wc[0]) < DEFAULT_CACHE_TTL_SECONDS:
                out = dict(wc[1])
                out["cached"] = True
                out["cache_source"] = "weather_light_cache"
                out["latency_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
                return out

    # Single-flight lock per city so concurrent browser requests never duplicate upstream calls
    with _get_lock(_WX_LOCKS, city):
        if use_cache:
            with _CACHE_LOCK:
                wc = _WX_LIGHT_CACHE.get(city)
                if wc is not None and (time.monotonic() - wc[0]) < DEFAULT_CACHE_TTL_SECONDS:
                    out = dict(wc[1])
                    out["cached"] = True
                    out["cache_source"] = "weather_light_cache_coalesced"
                    out["latency_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
                    return out

        lat, lon = CITY_COORDS[city]["lat"], CITY_COORDS[city]["lon"]
        issuance_ist = datetime.now(IST_TZ)
        cutoff_dt_ist = issuance_ist.replace(hour=22, minute=0, second=0, microsecond=0) if issuance_ist.hour >= 23 else issuance_ist.replace(minute=0, second=0, microsecond=0)
        issuance_iso = issuance_ist.isoformat(timespec="seconds")
        wx_url = _build_wx_url(lat, lon, past_days=2)
        from src.v38_api_cache import cached_fetch_json

        try:
            if os.environ.get("PYTEST_CURRENT_TEST"):
                wx_json = _http_get_json(wx_url, timeout=10)
                wx_meta = {"cache_hit": False, "cache_stale": False}
            else:
                wx_json, wx_meta = cached_fetch_json(
                    f"om_wx_light::{city}::p2",
                    "api.open-meteo.com",
                    "weather_light_only",
                    lambda: _http_get_json(wx_url, timeout=10),
                    ttl_seconds=1800,
                    stale_fallback_seconds=86400,
                    city=city,
                )
            wi = extract_weather_intelligence(
                wx_json=wx_json,
                city=city,
                lat=lat,
                lon=lon,
                cutoff_dt_ist=cutoff_dt_ist,
                issuance_iso=issuance_iso,
                cache_stale=bool(wx_meta.get("cache_stale")),
            )
            res = {
                "available": bool(wi.get("available")),
                "weather_intelligence": wi,
                "aqi_provenance": None,
                "data_validation": None,
                "current_aqi": None,
                "forecast_issued_at_ist": issuance_iso,
                "observation_cutoff_ist": cutoff_dt_ist.isoformat(timespec="seconds"),
                "cached": bool(wx_meta.get("cache_hit")),
                "cache_source": "sqlite_ops_cache" if wx_meta.get("cache_hit") else "open_meteo_direct",
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }
            with _CACHE_LOCK:
                _WX_LIGHT_CACHE[city] = (time.monotonic(), dict(res))
            return res
        except Exception as exc:
            return {
                "available": False,
                "weather_intelligence": None,
                "aqi_provenance": None,
                "data_validation": None,
                "current_aqi": None,
                "error": str(exc),
                "forecast_issued_at_ist": issuance_iso,
                "observation_cutoff_ist": None,
                "cached": False,
                "cache_source": "unavailable",
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }


def _http_get_json(url: str, timeout: int = 12, headers: Optional[Dict[str, str]] = None) -> Any:
    """Fetch JSON over HTTPS with system-CA curl fallback for macOS Python environments."""
    req_headers = {"User-Agent": "AirSeva/2.0 (Environmental-Health-Platform)"}
    if headers:
        req_headers.update(headers)
    try:
        req = urllib.request.Request(url, headers=req_headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        cmd = ["curl", "-sS", "--max-time", str(timeout)]
        for k, v in req_headers.items():
            cmd.extend(["-H", f"{k}: {v}"])
        cmd.append(url)
        out = subprocess.check_output(cmd)
        return json.loads(out.decode("utf-8"))


def query_optional_openaq_latest(city: str, api_key: Optional[str] = None) -> Dict[str, Any]:
    """Query OpenAQ v3 Indian ground stations if OPENAQ_API_KEY is explicitly configured."""
    key = (api_key or os.environ.get("OPENAQ_API_KEY", "")).strip()
    if not key:
        return {"configured": False, "source": "openaq_v3", "note": "OPENAQ_API_KEY not set in environment."}
    if city not in CITY_COORDS:
        return {"configured": True, "available": False, "error": f"Unknown city {city}"}
    lat, lon = CITY_COORDS[city]["lat"], CITY_COORDS[city]["lon"]
    url = f"https://api.openaq.org/v3/locations?coordinates={lat},{lon}&radius=25000&limit=5"
    try:
        data = _http_get_json(url, timeout=10, headers={"X-API-Key": key})
        return {
            "configured": True,
            "available": True,
            "source": "openaq_v3",
            "station_count": len(data.get("results", [])),
            "sample_stations": [r.get("name") for r in data.get("results", [])[:3]],
        }
    except Exception as exc:
        return {"configured": True, "available": False, "error": str(exc)}


def query_optional_xkdr_status(api_key: Optional[str] = None) -> Dict[str, Any]:
    """Report XKDR India Air Quality API readiness when XKDR_API_KEY is configured."""
    key = (api_key or os.environ.get("XKDR_API_KEY", "")).strip()
    if not key:
        return {"configured": False, "source": "xkdr_india", "note": "XKDR_API_KEY not set in environment."}
    return {"configured": True, "source": "xkdr_india", "note": "XKDR key present; station queries enabled."}


def _vector_mean_wind_dir(deg_list: List[float]) -> Optional[float]:
    """Circular vector-mean wind direction in degrees [0, 360)."""
    if not deg_list:
        return None
    sin_sum = sum(math.sin(math.radians(d)) for d in deg_list)
    cos_sum = sum(math.cos(math.radians(d)) for d in deg_list)
    if abs(sin_sum) < 1e-9 and abs(cos_sum) < 1e-9:
        return round(deg_list[-1] % 360.0, 1)
    angle = math.degrees(math.atan2(sin_sum, cos_sum)) % 360.0
    return round(angle, 1)


def _aggregate_open_meteo_hourly_aq(
    aq_json: Dict[str, Any],
    cutoff_ts_str: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """
    Aggregate strictly completed hourly Open-Meteo CAMS concentrations (`ts <= cutoff_ts_str`):
    - Excludes every future forecast hour cleanly (`future_excluded` audited)
    - Uses CPCB NAQI averaging rules (24h mean >=16h for PM/NO2/SO2; 8h max rolling >=6/8h for CO/O3)
    - Also retains calendar-day pollutant means (CO scaled /1000 ug/m3 -> mg/m3) matching training schema
    """
    hourly = aq_json.get("hourly", {})
    times = hourly.get("time", [])
    cols = {
        "PM2.5": hourly.get("pm2_5", []),
        "PM10": hourly.get("pm10", []),
        "NO2": hourly.get("nitrogen_dioxide", []),
        "SO2": hourly.get("sulphur_dioxide", []),
        "CO": hourly.get("carbon_monoxide", []),
        "O3": hourly.get("ozone", []),
    }

    today_str = cutoff_ts_str[:10]
    future_excluded = 0
    completed_hourly: List[Dict[str, Any]] = []
    by_date: Dict[str, List[Dict[str, Any]]] = {}

    for idx, ts in enumerate(times):
        ts_str = str(ts)[:16]
        if ts_str > cutoff_ts_str:
            future_excluded += 1
            continue
        rec: Dict[str, Any] = {"time": ts_str}
        for pol, arr in cols.items():
            val = arr[idx] if idx < len(arr) else None
            if val is not None:
                fval = float(val)
                rec[pol] = (fval / 1000.0) if pol == "CO" else fval
            else:
                rec[pol] = None
        completed_hourly.append(rec)
        by_date.setdefault(ts_str[:10], []).append(rec)

    completed_hourly.sort(key=lambda r: r["time"])
    trailing_24_naqi = compute_cpcb_aqi_from_hourly(completed_hourly[-24:]) if completed_hourly else {}

    daily_records: List[Dict[str, Any]] = []
    for d_str in sorted(by_date.keys()):
        day_hrs = sorted(by_date[d_str], key=lambda r: r["time"])
        poll_means: Dict[str, Optional[float]] = {}
        for pol in cols:
            vals = [r[pol] for r in day_hrs if r.get(pol) is not None]
            poll_means[pol] = round(float(np.mean(vals)), 3 if pol == "CO" else 2) if vals else None

        n_hrs = len(day_hrs)
        is_partial = d_str == today_str and n_hrs < 24

        if n_hrs >= 16:
            aqi_res = compute_cpcb_aqi_from_hourly(day_hrs)
            cpcb_basis = f"completed_day_{n_hrs}h"
        elif d_str == today_str and trailing_24_naqi.get("aqi") is not None:
            # Earlier in the IST day (<16h elapsed): use trailing 24 completed hours (zero future hours)
            aqi_res = dict(trailing_24_naqi)
            cpcb_basis = f"trailing_24h_completed_to_{cutoff_ts_str[-5:]}_ist"
        else:
            aqi_res = compute_cpcb_aqi_from_hourly(day_hrs)
            cpcb_basis = f"insufficient_hours_{n_hrs}h"

        daily_records.append({
            "date": d_str,
            "completed_hours": n_hrs,
            "is_partial_day": is_partial,
            "observation_status": (
                "partial_day_completed_hours_only" if is_partial else "completed_day_modeled_estimate"
            ),
            "cpcb_window_basis": cpcb_basis,
            "PM2.5": poll_means["PM2.5"],
            "PM10": poll_means["PM10"],
            "NO2": poll_means["NO2"],
            "SO2": poll_means["SO2"],
            "CO": poll_means["CO"],
            "O3": poll_means["O3"],
            "AQI": aqi_res.get("aqi"),
            "cpcb_category": aqi_res.get("category"),
            "dominant_pollutant": aqi_res.get("dominant_pollutant"),
            "cpcb_sub_indices": aqi_res.get("sub_indices", {}),
            "meets_cpcb_minimum": bool(aqi_res.get("meets_cpcb_minimum", False)),
        })

    return daily_records, completed_hourly, future_excluded


def _extract_open_meteo_hourly_wx(
    wx_json: Dict[str, Any],
    cutoff_ts_str: str,
) -> Tuple[List[Dict[str, Any]], Optional[float], int]:
    """
    Aggregate daily meteorology strictly from completed hourly steps (`ts <= cutoff_ts_str`).
    Never leaks future forecast hours into observed daily summaries or Boundary Layer Height.
    """
    hourly = wx_json.get("hourly", {})
    times = hourly.get("time", [])
    by_date: Dict[str, Dict[str, List[float]]] = {}
    blh_by_ts: List[Tuple[str, float]] = []
    future_wx_excluded = 0

    h_keys = [
        "temperature_2m", "relative_humidity_2m", "dew_point_2m", "surface_pressure",
        "precipitation", "rain", "wind_speed_10m", "wind_gusts_10m",
        "wind_direction_10m", "shortwave_radiation", "boundary_layer_height",
    ]

    for idx, ts in enumerate(times):
        ts_str = str(ts)[:16]
        if ts_str > cutoff_ts_str:
            future_wx_excluded += 1
            continue
        d_bucket = by_date.setdefault(ts_str[:10], {k: [] for k in h_keys})
        for k in h_keys:
            arr = hourly.get(k, [])
            val = arr[idx] if idx < len(arr) else None
            if val is not None:
                d_bucket[k].append(float(val))
                if k == "boundary_layer_height":
                    blh_by_ts.append((ts_str, float(val)))

    records: List[Dict[str, Any]] = []
    for d_str in sorted(by_date.keys()):
        b = by_date[d_str]
        temps = b["temperature_2m"]
        wspd = b["wind_speed_10m"]
        rec: Dict[str, Any] = {
            "date": d_str,
            "completed_hours": len(temps),
            "temperature_2m_max": round(max(temps), 2) if temps else None,
            "temperature_2m_min": round(min(temps), 2) if temps else None,
            "temperature_2m_mean": round(float(np.mean(temps)), 2) if temps else None,
            "relative_humidity_2m_mean": round(float(np.mean(b["relative_humidity_2m"])), 2) if b["relative_humidity_2m"] else None,
            "dew_point_2m_mean": round(float(np.mean(b["dew_point_2m"])), 2) if b["dew_point_2m"] else None,
            "surface_pressure_mean": round(float(np.mean(b["surface_pressure"])), 2) if b["surface_pressure"] else None,
            "precipitation_sum": round(float(sum(b["precipitation"])), 2) if b["precipitation"] else None,
            "rain_sum": round(float(sum(b["rain"])), 2) if b["rain"] else None,
            "wind_speed_10m_max": round(max(wspd), 2) if wspd else None,
            "wind_speed_10m_mean": round(float(np.mean(wspd)), 2) if wspd else None,
            "wind_gusts_10m_max": round(max(b["wind_gusts_10m"]), 2) if b["wind_gusts_10m"] else None,
            "wind_direction_10m_dominant": _vector_mean_wind_dir(b["wind_direction_10m"]),
            "shortwave_radiation_sum": (
                round(float(sum(b["shortwave_radiation"])) * 0.0036, 2) if b["shortwave_radiation"] else None
            ),
        }
        records.append(rec)

    blh_by_ts.sort(key=lambda x: x[0])
    latest_blh = round(blh_by_ts[-1][1], 1) if blh_by_ts else None
    return records, latest_blh, future_wx_excluded


def fetch_recent_city_observations(
    city: str,
    past_days: int = 10,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """
    Fetch recent modeled environmental & weather series (`past_days` up to issuance cutoff IST)
    aligned identically to training feature definitions.
    Strict guarantees:
    - Consistent `Asia/Kolkata` forecast issuance & observation cutoff timestamp
    - Zero future forecast hours included as completed observations
    - Current CPCB NAQI computed strictly from trailing 24h (16/24h completeness) + max 8h CO/O3
    """
    if city not in CITY_COORDS:
        raise ValueError(f"Unsupported city: {city}")

    if use_cache:
        with _CACHE_LOCK:
            cached = _LIVE_CACHE.get(city)
            if cached is not None:
                ts, payload = cached
                age = time.monotonic() - ts
                if age < DEFAULT_CACHE_TTL_SECONDS:
                    out = dict(payload)
                    out["cached"] = True
                    out["cache_age_seconds"] = int(age)
                    return out

    # Single-flight lock prevents duplicate concurrent Open-Meteo + FIRMS fetches for the same city
    with _get_lock(_CITY_LOCKS, city):
        if use_cache:
            with _CACHE_LOCK:
                cached = _LIVE_CACHE.get(city)
                if cached is not None:
                    ts, payload = cached
                    age = time.monotonic() - ts
                    if age < DEFAULT_CACHE_TTL_SECONDS:
                        out = dict(payload)
                        out["cached"] = True
                        out["cache_age_seconds"] = int(age)
                        return out
        return _fetch_recent_city_observations_locked(city, past_days=past_days)


def _fetch_recent_city_observations_locked(city: str, past_days: int = 10) -> Dict[str, Any]:
    t0 = time.monotonic()
    lat = CITY_COORDS[city]["lat"]
    lon = CITY_COORDS[city]["lon"]

    issuance_ist = datetime.now(IST_TZ)
    # Strict Task-2 fix: at >=23:00 IST, hour 23 (23:00-23:59) has not yet completed -> clamp observed hours <= 22:00 IST
    cutoff_dt_ist = issuance_ist.replace(hour=22, minute=0, second=0, microsecond=0) if issuance_ist.hour >= 23 else issuance_ist.replace(minute=0, second=0, microsecond=0)
    issuance_iso = issuance_ist.isoformat(timespec="seconds")

    try:
        aq_url = (
            f"https://air-quality-api.open-meteo.com/v1/air-quality?"
            f"latitude={lat}&longitude={lon}"
            f"&hourly=pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone,dust,aerosol_optical_depth"
            f"&current=pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone"
            f"&past_days={past_days}&forecast_days=4&timezone=Asia/Kolkata"
        )
        wx_url = _build_wx_url(lat, lon, past_days=past_days)
        from src.v38_api_cache import cached_fetch_json

        def _get_aq():
            if os.environ.get("PYTEST_CURRENT_TEST"):
                return _http_get_json(aq_url, timeout=12), {"cache_hit": False}
            return cached_fetch_json(
                f"om_aq::{city}::p{past_days}",
                "air-quality-api.open-meteo.com",
                "cams_air_quality",
                lambda: _http_get_json(aq_url, timeout=12),
                ttl_seconds=1800,
                stale_fallback_seconds=86400,
                city=city,
            )

        def _get_wx():
            if os.environ.get("PYTEST_CURRENT_TEST"):
                return _http_get_json(wx_url, timeout=12), {"cache_hit": False}
            return cached_fetch_json(
                f"om_wx::{city}::p{past_days}",
                "api.open-meteo.com",
                "weather_nwp_blh",
                lambda: _http_get_json(wx_url, timeout=12),
                ttl_seconds=1800,
                stale_fallback_seconds=86400,
                city=city,
            )

        # Fetch AQ and Weather concurrently (halves cold-load wall-clock time!)
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_aq = pool.submit(_get_aq)
            f_wx = pool.submit(_get_wx)
            aq_json, aq_meta = f_aq.result()
            wx_json, wx_meta = f_wx.result()
        cache_meta = {"aq": aq_meta, "wx": wx_meta}
        from src.v33_live_helpers import extract_v33_live_extras

        _v33_live = extract_v33_live_extras(
            city=city,
            aq_json=aq_json,
            wx_json=wx_json,
            cutoff_dt_ist=cutoff_dt_ist,
            fetch_firms=True,
        )

        curr_aq = aq_json.get("current", {})
        api_curr_str = str(curr_aq.get("time") or "")[:16]
        cutoff_str = cutoff_dt_ist.strftime("%Y-%m-%dT%H:%M")
        # Clamp strictly <= IST issuance hour; never treat future timestamps as current
        effective_cutoff = min(cutoff_str, api_curr_str) if api_curr_str else cutoff_str
        today_str = effective_cutoff[:10]
        cutoff_iso = f"{effective_cutoff}+05:30"

        daily_aq, completed_hourly_aq, aq_future_excl = _aggregate_open_meteo_hourly_aq(aq_json, effective_cutoff)
        daily_wx, latest_blh, wx_future_excl = _extract_open_meteo_hourly_wx(wx_json, effective_cutoff)

        # Keep future hourly CAMS forecasts STRICTLY separated from completed observations & ML features.
        # Used solely for optional modeled Morning / Afternoon / Evening lower-risk time window guidance.
        aq_h = aq_json.get("hourly", {}) or {}
        aq_times = aq_h.get("time", []) or []
        forecast_hourly_aq: List[Dict[str, Any]] = []
        for idx, ts in enumerate(aq_times):
            ts_str = str(ts)[:16]
            if ts_str <= effective_cutoff:
                continue
            def _opt_pol(key: str, div: float = 1.0):
                arr = aq_h.get(key, []) or []
                v = arr[idx] if idx < len(arr) else None
                return round(float(v) / div, 3 if div > 1 else 2) if v is not None else None
            forecast_hourly_aq.append({
                "time": ts_str,
                "date": ts_str[:10],
                "hour": int(ts_str[11:13]) if len(ts_str) >= 13 and ts_str[11:13].isdigit() else None,
                "PM2.5": _opt_pol("pm2_5"),
                "PM10": _opt_pol("pm10"),
                "NO2": _opt_pol("nitrogen_dioxide"),
                "SO2": _opt_pol("sulphur_dioxide"),
                "CO": _opt_pol("carbon_monoxide", 1000.0),
                "O3": _opt_pol("ozone"),
            })

        features, missing_features = build_single_day_feature_dict(daily_aq, daily_wx, reference_date=today_str)
        today_aq = next((r for r in daily_aq if r["date"] == today_str), None)
        today_wx = next((r for r in daily_wx if r["date"] == today_str), None)

        # True CPCB 24h/8h NAQI computed strictly over trailing completed 24 hours ending at cutoff
        cpcb_24h = compute_cpcb_aqi_from_hourly(completed_hourly_aq[-24:])
        latest_hr = completed_hourly_aq[-1] if completed_hourly_aq else {}
        raw_1h_pollutants = {
            pol: (round(float(latest_hr[pol]), 3 if pol == "CO" else 2) if latest_hr.get(pol) is not None else None)
            for pol in ("PM2.5", "PM10", "NO2", "SO2", "CO", "O3")
        }
        pol_val = validate_pollutant_readings(raw_1h_pollutants)
        aqi_val = validate_aqi_value(cpcb_24h.get("aqi"))
        latest_1h_pollutants = pol_val["cleaned"]

        wx_stale = bool((cache_meta.get("wx") or {}).get("cache_stale"))
        aq_stale = bool((cache_meta.get("aq") or {}).get("cache_stale"))
        weather_intel = extract_weather_intelligence(
            wx_json=wx_json,
            city=city,
            lat=lat,
            lon=lon,
            cutoff_dt_ist=cutoff_dt_ist,
            issuance_iso=issuance_iso,
            cache_stale=wx_stale,
        )
        aqi_provenance = build_provenance_record(
            data_source="Open-Meteo Copernicus CAMS Air Quality (air-quality-api.open-meteo.com)",
            location=city,
            coordinates={"lat": round(float(lat), 4), "lon": round(float(lon), 4)},
            unit="CPCB NAQI (0–500); PM/NO2/SO2/O3 in ug/m3, CO in mg/m3",
            observation_timestamp=cutoff_iso,
            forecast_issuance_timestamp=issuance_iso,
            target_date=today_str,
            retrieval_timestamp=issuance_iso,
            freshness_status="stale" if aq_stale else ("fresh" if aqi_val["valid"] else "unavailable"),
            record_status="stale" if aq_stale else ("modeled" if aqi_val["valid"] else "unavailable"),
            quality_status=pol_val["quality_status"] if aqi_val["valid"] else "degraded_warnings",
            warnings=aqi_val["warnings"] + pol_val["rejected"] + pol_val["warnings"],
            notes="Gridded CAMS proxy (CO converted ug/m3 -> mg/m3). May differ from station-level data.gov.in CPCB map pins.",
        )

        completed_hrs_today = int(today_aq.get("completed_hours", 0)) if today_aq else 0
        is_partial = completed_hrs_today < 24

        result = {
            "available": True,
            "city": city,
            "source": "open_meteo_cams_and_forecast",
            "observation_type": "modeled_atmospheric_estimate",
            "forecast_issued_at_ist": issuance_iso,
            "observation_cutoff_ist": cutoff_iso,
            "future_hours_excluded": {"aq_hours": aq_future_excl, "wx_hours": wx_future_excl},
            "source_label": (
                f"Open-Meteo CAMS & Weather (Cutoff: {effective_cutoff} IST | "
                f"{completed_hrs_today}/24h completed today, {aq_future_excl} future forecast hrs excluded)"
            ),
            "latest_timestamp": cutoff_iso,
            "reference_date": today_str,
            "is_partial_day": is_partial,
            "completed_hours_today": completed_hrs_today,
            "current_instant": {
                "aqi": aqi_val["value"],
                "category": cpcb_24h["category"],
                "dominant_pollutant": cpcb_24h["dominant_pollutant"],
                "aqi_basis": "CPCB trailing 24h (PM/NO2/SO2 >=16h) & max 8h rolling (CO/O3)",
                "averaging_concentrations": cpcb_24h.get("averaging_concentrations", {}),
                "hourly_completeness": cpcb_24h.get("hourly_completeness", {}),
                "pollutants": latest_1h_pollutants,
                "pollutants_window": f"Latest completed 1h CAMS ({latest_hr.get('time', effective_cutoff)} IST)",
                "boundary_layer_height_m": latest_blh,
            },
            "today_daily_summary": today_aq,
            "today_weather": today_wx,
            "weather_intelligence": weather_intel,
            "aqi_provenance": aqi_provenance,
            "data_validation": {
                "aqi": aqi_val,
                "pollutants": pol_val,
            },
            "features": features,
            "missing_features": missing_features,
            "daily_aq_series": daily_aq,
            "daily_wx_series": daily_wx,
            "forecast_hourly_aq": forecast_hourly_aq,
            "forecast_hourly_wx": weather_intel.get("forecast_hourly_wx", []),
            "hourly_aq": _v33_live["hourly_aq"],
            "daily_blh": _v33_live["daily_blh"],
            "daily_cams_dust": _v33_live["daily_cams_dust"],
            "tomorrow_wx_forecast": _v33_live["tomorrow_wx_forecast"],
            "nwp_daily_outlook": _v33_live["nwp_daily_outlook"],
            "cams_daily_outlook": _v33_live.get("cams_daily_outlook", {}),
            "live_firms": _v33_live["live_firms"],
            "api_cache_status": cache_meta,
            "cached": bool(cache_meta.get("aq", {}).get("cache_hit") and cache_meta.get("wx", {}).get("cache_hit")),
            "cache_age_seconds": 0,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }

        with _CACHE_LOCK:
            _LIVE_CACHE[city] = (time.monotonic(), dict(result))

        return result
    except Exception as exc:
        return {
            "available": False,
            "city": city,
            "source": "unavailable",
            "observation_type": "unavailable",
            "forecast_issued_at_ist": issuance_iso,
            "observation_cutoff_ist": None,
            "source_label": "Recent environmental telemetry unavailable",
            "latest_timestamp": None,
            "reference_date": issuance_ist.strftime("%Y-%m-%d"),
            "is_partial_day": False,
            "error": str(exc),
            "features": None,
            "missing_features": ["all_live_telemetry"],
            "daily_aq_series": [],
            "daily_wx_series": [],
            "cached": False,
            "cache_age_seconds": 0,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }


def fetch_historical_weather_range(
    city: str,
    start_date: str,
    end_date: str,
) -> Dict[str, Any]:
    """Reusable Open-Meteo ERA5 Historical Weather downloader for dataset updates."""
    if city not in CITY_COORDS:
        raise ValueError(f"Unsupported city: {city}")
    lat, lon = CITY_COORDS[city]["lat"], CITY_COORDS[city]["lon"]
    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={lat}&longitude={lon}"
        f"&start_date={start_date}&end_date={end_date}"
        f"&daily=temperature_2m_max,temperature_2m_min,temperature_2m_mean,"
        f"relative_humidity_2m_mean,dew_point_2m_mean,surface_pressure_mean,"
        f"precipitation_sum,rain_sum,wind_speed_10m_max,wind_speed_10m_mean,"
        f"wind_gusts_10m_max,wind_direction_10m_dominant,shortwave_radiation_sum"
        f"&timezone=Asia/Kolkata"
    )
    return _http_get_json(url, timeout=20)


def fetch_historical_cams_range(
    city: str,
    start_date: str,
    end_date: str,
) -> Dict[str, Any]:
    """Reusable Open-Meteo CAMS Air Quality historical hourly downloader for fresh chronological evaluation."""
    if city not in CITY_COORDS:
        raise ValueError(f"Unsupported city: {city}")
    lat, lon = CITY_COORDS[city]["lat"], CITY_COORDS[city]["lon"]
    url = (
        f"https://air-quality-api.open-meteo.com/v1/air-quality?"
        f"latitude={lat}&longitude={lon}"
        f"&hourly=pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone"
        f"&start_date={start_date}&end_date={end_date}&timezone=Asia/Kolkata"
    )
    return _http_get_json(url, timeout=25)
