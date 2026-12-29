"""
AirSeva Environmental Data Integrity, Meteorological Intelligence & Unified Provenance Layer.

Strictly separated from:
- Layer 1: Frozen ML AQI forecasting models (never alters ML training/serving features).
- Layer 3: Evidence-based Layer 2 Health Intelligence rules.

Covers:
1. Official WMO-4677 Weather Code classification with genuine day/night awareness.
2. Automated incoming environmental data quality validation (never silently clips genuine extremes;
   preserves valid AQI = 0 distinct from missing None; verifies CO mg/m3 vs ug/m3 unit sanity).
3. Centralized traceable data provenance records for every environmental block.
4. Separate Current Weather vs Tomorrow Forecast extraction from Open-Meteo payloads.
5. Scientific Weather x Pollution Relationship Explorer (clearly distinct from SHAP importance).
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

IST_TZ = ZoneInfo("Asia/Kolkata")

# Official WMO-4677 weather interpretation codes returned by Open-Meteo
WMO_WEATHER_CODES: Dict[int, Dict[str, Any]] = {
    0: {"label_day": "Sunny / Clear", "label_night": "Clear night", "label": "Clear sky", "icon_day": "sun", "icon_night": "moon", "severity": "none", "is_precip": False, "hazard": None},
    1: {"label_day": "Mainly clear", "label_night": "Mainly clear night", "label": "Mainly clear", "icon_day": "sun", "icon_night": "moon", "severity": "none", "is_precip": False, "hazard": None},
    2: {"label_day": "Partly cloudy", "label_night": "Partly cloudy night", "label": "Partly cloudy", "icon_day": "partly_cloudy_day", "icon_night": "partly_cloudy_night", "severity": "none", "is_precip": False, "hazard": None},
    3: {"label_day": "Overcast", "label_night": "Overcast", "label": "Overcast", "icon_day": "overcast", "icon_night": "overcast", "severity": "none", "is_precip": False, "hazard": None},
    45: {"label_day": "Fog", "label_night": "Fog", "label": "Fog", "icon_day": "fog", "icon_night": "fog", "severity": "advisory", "is_precip": False, "hazard": "low_visibility_fog"},
    48: {"label_day": "Depositing rime fog", "label_night": "Depositing rime fog", "label": "Depositing rime fog", "icon_day": "fog", "icon_night": "fog", "severity": "advisory", "is_precip": False, "hazard": "low_visibility_fog"},
    51: {"label_day": "Light drizzle", "label_night": "Light drizzle", "label": "Drizzle", "icon_day": "drizzle", "icon_night": "drizzle", "severity": "low", "is_precip": True, "hazard": None},
    53: {"label_day": "Moderate drizzle", "label_night": "Moderate drizzle", "label": "Drizzle", "icon_day": "drizzle", "icon_night": "drizzle", "severity": "low", "is_precip": True, "hazard": None},
    55: {"label_day": "Dense drizzle", "label_night": "Dense drizzle", "label": "Drizzle", "icon_day": "drizzle", "icon_night": "drizzle", "severity": "low", "is_precip": True, "hazard": None},
    56: {"label_day": "Freezing drizzle", "label_night": "Freezing drizzle", "label": "Freezing drizzle", "icon_day": "drizzle", "icon_night": "drizzle", "severity": "advisory", "is_precip": True, "hazard": "slippery_surface"},
    57: {"label_day": "Dense freezing drizzle", "label_night": "Dense freezing drizzle", "label": "Freezing drizzle", "icon_day": "drizzle", "icon_night": "drizzle", "severity": "advisory", "is_precip": True, "hazard": "slippery_surface"},
    61: {"label_day": "Slight rain", "label_night": "Slight rain", "label": "Rain", "icon_day": "rain", "icon_night": "rain", "severity": "low", "is_precip": True, "hazard": None},
    63: {"label_day": "Moderate rain", "label_night": "Moderate rain", "label": "Rain", "icon_day": "rain", "icon_night": "rain", "severity": "moderate", "is_precip": True, "hazard": "rain"},
    65: {"label_day": "Heavy rain", "label_night": "Heavy rain", "label": "Heavy rain", "icon_day": "heavy_rain", "icon_night": "heavy_rain", "severity": "high", "is_precip": True, "hazard": "heavy_rain"},
    66: {"label_day": "Light freezing rain", "label_night": "Light freezing rain", "label": "Rain", "icon_day": "rain", "icon_night": "rain", "severity": "advisory", "is_precip": True, "hazard": "slippery_surface"},
    67: {"label_day": "Heavy freezing rain", "label_night": "Heavy freezing rain", "label": "Heavy rain", "icon_day": "heavy_rain", "icon_night": "heavy_rain", "severity": "high", "is_precip": True, "hazard": "heavy_rain"},
    71: {"label_day": "Slight snow", "label_night": "Slight snow", "label": "Snow", "icon_day": "snow", "icon_night": "snow", "severity": "low", "is_precip": True, "hazard": None},
    73: {"label_day": "Moderate snow", "label_night": "Moderate snow", "label": "Snow", "icon_day": "snow", "icon_night": "snow", "severity": "moderate", "is_precip": True, "hazard": "snow"},
    75: {"label_day": "Heavy snow", "label_night": "Heavy snow", "label": "Heavy snow", "icon_day": "snow", "icon_night": "snow", "severity": "high", "is_precip": True, "hazard": "heavy_snow"},
    77: {"label_day": "Snow grains", "label_night": "Snow grains", "label": "Snow", "icon_day": "snow", "icon_night": "snow", "severity": "low", "is_precip": True, "hazard": None},
    80: {"label_day": "Slight rain showers", "label_night": "Slight rain showers", "label": "Rain", "icon_day": "rain", "icon_night": "rain", "severity": "low", "is_precip": True, "hazard": None},
    81: {"label_day": "Moderate rain showers", "label_night": "Moderate rain showers", "label": "Rain", "icon_day": "rain", "icon_night": "rain", "severity": "moderate", "is_precip": True, "hazard": "rain"},
    82: {"label_day": "Violent rain showers", "label_night": "Violent rain showers", "label": "Heavy rain", "icon_day": "heavy_rain", "icon_night": "heavy_rain", "severity": "high", "is_precip": True, "hazard": "heavy_rain"},
    85: {"label_day": "Slight snow showers", "label_night": "Slight snow showers", "label": "Snow", "icon_day": "snow", "icon_night": "snow", "severity": "low", "is_precip": True, "hazard": None},
    86: {"label_day": "Heavy snow showers", "label_night": "Heavy snow showers", "label": "Heavy snow", "icon_day": "snow", "icon_night": "snow", "severity": "high", "is_precip": True, "hazard": "heavy_snow"},
    95: {"label_day": "Thunderstorm", "label_night": "Thunderstorm", "label": "Thunderstorm", "icon_day": "thunderstorm", "icon_night": "thunderstorm", "severity": "high", "is_precip": True, "hazard": "thunderstorm"},
    96: {"label_day": "Thunderstorm with slight hail", "label_night": "Thunderstorm with slight hail", "label": "Thunderstorm", "icon_day": "thunderstorm", "icon_night": "thunderstorm", "severity": "high", "is_precip": True, "hazard": "thunderstorm"},
    99: {"label_day": "Thunderstorm with heavy hail", "label_night": "Thunderstorm with heavy hail", "label": "Thunderstorm", "icon_day": "thunderstorm", "icon_night": "thunderstorm", "severity": "high", "is_precip": True, "hazard": "thunderstorm"},
}


def _finite_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def classify_wmo_weather(code: Any, is_day: Optional[int] = None) -> Dict[str, Any]:
    """
    Classify an official WMO-4677 weather code using genuine day/night flag.
    Never shows sunny merely because it is daytime, never shows rain from rain probability,
    and returns a neutral unavailable state for missing/invalid codes.
    """
    if code is None or isinstance(code, bool):
        return {
            "valid": False,
            "code": None,
            "label": "Data unavailable",
            "icon": "unavailable",
            "is_day": None,
            "is_precipitation": False,
            "severity": "unknown",
            "hazard": None,
        }
    try:
        c_int = int(code)
    except (TypeError, ValueError):
        return {
            "valid": False,
            "code": None,
            "label": "Data unavailable",
            "icon": "unavailable",
            "is_day": None,
            "is_precipitation": False,
            "severity": "unknown",
            "hazard": None,
        }
    entry = WMO_WEATHER_CODES.get(c_int)
    if entry is None:
        return {
            "valid": False,
            "code": c_int,
            "label": "Data unavailable",
            "icon": "unavailable",
            "is_day": is_day if is_day in (0, 1) else None,
            "is_precipitation": False,
            "severity": "unknown",
            "hazard": None,
        }
    if is_day == 1:
        lbl, icon = entry["label_day"], entry["icon_day"]
    elif is_day == 0:
        lbl, icon = entry["label_night"], entry["icon_night"]
    else:
        lbl, icon = entry["label"], entry["icon_day"]
    return {
        "valid": True,
        "code": c_int,
        "label": lbl,
        "icon": icon,
        "is_day": is_day if is_day in (0, 1) else None,
        "is_precipitation": bool(entry["is_precip"]),
        "severity": entry["severity"],
        "hazard": entry["hazard"],
    }


def _compass_dir(deg: Optional[float]) -> Optional[str]:
    if deg is None or not math.isfinite(deg):
        return None
    dirs = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
    return dirs[int(round((((deg % 360.0) + 360.0) % 360.0) / 45.0)) % 8]


def _infer_is_day(ts_iso: Optional[str], sunrise_iso: Optional[str], sunset_iso: Optional[str]) -> Optional[int]:
    if not ts_iso or not sunrise_iso or not sunset_iso:
        return None
    try:
        t = str(ts_iso)[:16]
        sr = str(sunrise_iso)[:16]
        ss = str(sunset_iso)[:16]
        if sr <= t < ss:
            return 1
        return 0
    except Exception:
        return None


def validate_coords(lat: Any, lon: Any) -> Tuple[bool, List[str]]:
    errs: List[str] = []
    la = _finite_float(lat)
    lo = _finite_float(lon)
    if la is None or la < -90.0 or la > 90.0:
        errs.append(f"invalid_latitude:{lat}")
    if lo is None or lo < -180.0 or lo > 180.0:
        errs.append(f"invalid_longitude:{lon}")
    return (len(errs) == 0), errs


def validate_aqi_value(aqi: Any) -> Dict[str, Any]:
    """Preserve valid AQI = 0 distinctly from missing None; flag extremes without silent clipping."""
    if aqi is None:
        return {"valid": False, "value": None, "status": "missing", "warnings": []}
    fv = _finite_float(aqi)
    if fv is None:
        return {"valid": False, "value": None, "status": "non_finite", "warnings": ["non_finite_aqi_rejected"]}
    if fv < 0.0:
        return {"valid": False, "value": None, "status": "negative_rejected", "warnings": [f"negative_aqi_rejected:{fv}"]}
    warnings = []
    if fv > 500.0:
        warnings.append(f"extreme_aqi_above_500_preserved:{round(fv, 1)}")
    return {"valid": True, "value": round(fv, 1), "status": "valid", "warnings": warnings}


def validate_pollutant_readings(
    readings: Optional[Dict[str, Any]],
    units: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Validate pollutant concentrations without clipping genuine extremes.
    Checks NaN/Inf, negative values, suspicious spikes, and CO mg/m3 vs ug/m3 unit mistakes.
    """
    cleaned: Dict[str, Optional[float]] = {}
    rejected: List[str] = []
    warnings: List[str] = []
    expected_units = units or {
        "PM2.5": "ug/m3", "PM10": "ug/m3", "NO2": "ug/m3",
        "SO2": "ug/m3", "O3": "ug/m3", "CO": "mg/m3",
    }
    suspicious_hi = {"PM2.5": 1500.0, "PM10": 2500.0, "NO2": 1000.0, "SO2": 1500.0, "O3": 800.0, "CO": 80.0}

    for pol, raw in (readings or {}).items():
        if raw is None:
            cleaned[pol] = None
            continue
        fv = _finite_float(raw)
        if fv is None:
            cleaned[pol] = None
            rejected.append(f"{pol}:non_finite")
            continue
        if fv < 0.0:
            cleaned[pol] = None
            rejected.append(f"{pol}:negative({fv})")
            continue
        if pol == "CO" and expected_units.get("CO", "mg/m3") == "mg/m3" and fv > 100.0:
            warnings.append(f"CO:possible_unit_mismatch_ug_instead_of_mg({fv})")
            cleaned[pol] = None
            rejected.append("CO:suspected_wrong_unit")
            continue
        if pol in suspicious_hi and fv > suspicious_hi[pol]:
            warnings.append(f"{pol}:extreme_outlier_preserved({round(fv, 2)})")
        cleaned[pol] = round(fv, 3 if pol == "CO" else 2)

    return {
        "cleaned": cleaned,
        "rejected": rejected,
        "warnings": warnings,
        "quality_status": "degraded_warnings" if (rejected or warnings) else "valid",
    }


def validate_weather_record(
    rec: Dict[str, Any],
    *,
    is_forecast: bool = False,
    expected_lat: Optional[float] = None,
    expected_lon: Optional[float] = None,
    max_age_hours: float = 3.0,
    now_ist: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Validate a weather record (current or forecast) without silently clipping valid extremes.
    Rejects impossible values (RH <0 or >100, prob <0 or >100, wind_dir <0 or >360, negative wind/precip).
    """
    issues: List[str] = []
    warnings: List[str] = []
    cleaned = dict(rec or {})

    if expected_lat is not None and expected_lon is not None:
        ok_c, c_errs = validate_coords(expected_lat, expected_lon)
        if not ok_c:
            issues.extend(c_errs)

    def _range_check(key: str, lo: Optional[float], hi: Optional[float], warn_lo: Optional[float] = None, warn_hi: Optional[float] = None):
        if key not in cleaned or cleaned[key] is None:
            return
        fv = _finite_float(cleaned[key])
        if fv is None:
            issues.append(f"{key}:non_finite")
            cleaned[key] = None
            return
        if (lo is not None and fv < lo) or (hi is not None and fv > hi):
            issues.append(f"{key}:out_of_range({fv})")
            cleaned[key] = None
            return
        if (warn_lo is not None and fv < warn_lo) or (warn_hi is not None and fv > warn_hi):
            warnings.append(f"{key}:extreme_preserved({fv})")

    _range_check("temperature_c", -90.0, 65.0, -30.0, 52.0)
    _range_check("temp_min_c", -90.0, 65.0, -35.0, 50.0)
    _range_check("temp_max_c", -90.0, 65.0, -30.0, 55.0)
    _range_check("feels_like_c", -100.0, 75.0)
    _range_check("humidity_pct", 0.0, 100.0)
    _range_check("cloud_cover_pct", 0.0, 100.0)
    _range_check("precipitation_probability_pct", 0.0, 100.0)
    _range_check("precipitation_mm", 0.0, 1000.0, None, 250.0)
    _range_check("rain_mm", 0.0, 1000.0, None, 250.0)
    _range_check("wind_speed_kmh", 0.0, 400.0, None, 150.0)
    _range_check("wind_gusts_kmh", 0.0, 500.0, None, 200.0)
    _range_check("wind_dir_deg", 0.0, 360.0)
    _range_check("surface_pressure_hpa", 300.0, 1100.0, 800.0, 1060.0)
    _range_check("visibility_km", 0.0, 200.0)
    _range_check("uv_index", 0.0, 25.0)

    wc = cleaned.get("weather_code")
    if wc is not None:
        wmo = classify_wmo_weather(wc, cleaned.get("is_day"))
        if not wmo["valid"]:
            issues.append(f"weather_code:invalid({wc})")
            cleaned["weather_code"] = None
            cleaned["condition"] = wmo

    # Timestamp & staleness validation (never rewrite stale timestamps to appear live)
    ts_str = cleaned.get("observation_time_ist")
    stale = False
    if ts_str and not is_forecast:
        try:
            ref_now = now_ist or datetime.now(IST_TZ)
            norm = str(ts_str)[:16]
            dt = datetime.fromisoformat(norm).replace(tzinfo=IST_TZ)
            age_h = (ref_now - dt).total_seconds() / 3600.0
            if age_h < -0.75:
                issues.append(f"future_dated_observation:{ts_str}")
            elif age_h > max_age_hours:
                stale = True
                warnings.append(f"stale_weather_observation:{round(age_h, 1)}h_old")
        except Exception:
            issues.append(f"invalid_timestamp:{ts_str}")

    if cleaned.get("temp_min_c") is not None and cleaned.get("temp_max_c") is not None:
        if cleaned["temp_min_c"] > cleaned["temp_max_c"]:
            issues.append("temp_min_exceeds_temp_max")

    status = "invalid_rejected" if issues else ("stale" if stale else ("degraded_warnings" if warnings else "valid"))
    return {
        "cleaned": cleaned,
        "issues": issues,
        "warnings": warnings,
        "is_stale": stale,
        "quality_status": status,
    }


def build_provenance_record(
    *,
    data_source: str,
    location: str,
    coordinates: Optional[Dict[str, float]],
    unit: str,
    observation_timestamp: Optional[str] = None,
    forecast_issuance_timestamp: Optional[str] = None,
    target_date: Optional[str] = None,
    retrieval_timestamp: Optional[str] = None,
    freshness_status: str = "unknown",
    record_status: str = "unavailable",
    quality_status: str = "unknown",
    warnings: Optional[Sequence[str]] = None,
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    """Centralized provenance schema shared across Weather, AQI, Pollutants, and Advisory UI."""
    return {
        "data_source": data_source,
        "location": location,
        "coordinates": coordinates,
        "unit": unit,
        "observation_timestamp": observation_timestamp,
        "forecast_issuance_timestamp": forecast_issuance_timestamp,
        "target_date": target_date,
        "retrieval_timestamp": retrieval_timestamp or datetime.now(IST_TZ).isoformat(timespec="seconds"),
        "freshness_status": freshness_status,
        "record_status": record_status,  # observed | modeled | forecast | replay | stale | unavailable
        "quality_status": quality_status,
        "warnings": list(warnings or []),
        "notes": notes,
    }


def _round_opt(val: Any, digits: int = 1) -> Optional[float]:
    fv = _finite_float(val)
    return round(fv, digits) if fv is not None else None


def extract_weather_intelligence(
    wx_json: Dict[str, Any],
    city: str,
    lat: float,
    lon: float,
    cutoff_dt_ist: datetime,
    issuance_iso: str,
    cache_stale: bool = False,
) -> Dict[str, Any]:
    """
    Extract strictly separated Current Weather, Tomorrow Forecast Weather, and Future Hourly Weather
    from Open-Meteo Forecast API payloads — NEVER modifying ML training/serving features.
    """
    now_iso = datetime.now(IST_TZ).isoformat(timespec="seconds")
    today_str = cutoff_dt_ist.strftime("%Y-%m-%d")
    tomorrow_str = (cutoff_dt_ist + timedelta(days=1)).strftime("%Y-%m-%d")
    coords = {"lat": round(float(lat), 4), "lon": round(float(lon), 4)}

    curr_raw = (wx_json or {}).get("current") or {}
    hourly = (wx_json or {}).get("hourly") or {}
    daily = (wx_json or {}).get("daily") or {}

    def _daily_at(d_str: str, key: str) -> Any:
        d_times = daily.get("time") or []
        if d_str not in d_times:
            return None
        idx = d_times.index(d_str)
        arr = daily.get(key) or []
        return arr[idx] if idx < len(arr) else None

    today_sunrise = _daily_at(today_str, "sunrise")
    today_sunset = _daily_at(today_str, "sunset")

    # Find matching latest completed hourly index for visibility, uv_index, and precipitation_probability
    h_times = hourly.get("time") or []
    curr_time_raw = str(curr_raw.get("time") or "")[:16]
    cutoff_str = cutoff_dt_ist.strftime("%Y-%m-%dT%H:%M")
    target_hr_str = min(curr_time_raw, cutoff_str) if curr_time_raw else cutoff_str
    match_idx = None
    for idx, ts in enumerate(h_times):
        t_s = str(ts)[:16]
        if t_s <= target_hr_str:
            match_idx = idx

    def _h_val(key: str, idx: Optional[int]) -> Any:
        if idx is None:
            return None
        arr = hourly.get(key) or []
        return arr[idx] if idx < len(arr) else None

    # Day/night strictly from provider is_day or sunrise/sunset comparison
    raw_is_day = curr_raw.get("is_day")
    if raw_is_day in (0, 1):
        is_day_val: Optional[int] = int(raw_is_day)
    else:
        is_day_val = _infer_is_day(target_hr_str, today_sunrise, today_sunset)

    raw_vis_m = _finite_float(_h_val("visibility", match_idx))
    curr_vis_km = round(raw_vis_m / 1000.0, 1) if raw_vis_m is not None else None
    curr_blh_m = _round_opt(_h_val("boundary_layer_height", match_idx), 0)

    curr_code = curr_raw.get("weather_code")
    curr_wmo = classify_wmo_weather(curr_code, is_day_val)
    curr_wdir = _round_opt(curr_raw.get("wind_direction_10m"), 0)

    curr_record = {
        "available": bool(curr_raw.get("temperature_2m") is not None or curr_wmo["valid"]),
        "observation_time_ist": f"{target_hr_str}+05:30" if target_hr_str else None,
        "temperature_c": _round_opt(curr_raw.get("temperature_2m"), 1),
        "temp_min_c": _round_opt(_daily_at(today_str, "temperature_2m_min"), 1),
        "temp_max_c": _round_opt(_daily_at(today_str, "temperature_2m_max"), 1),
        "feels_like_c": _round_opt(curr_raw.get("apparent_temperature"), 1),
        "humidity_pct": _round_opt(curr_raw.get("relative_humidity_2m"), 0),
        "wind_speed_kmh": _round_opt(curr_raw.get("wind_speed_10m"), 1),
        "wind_gusts_kmh": _round_opt(curr_raw.get("wind_gusts_10m"), 1),
        "wind_dir_deg": curr_wdir,
        "wind_dir_compass": _compass_dir(curr_wdir),
        "surface_pressure_hpa": _round_opt(curr_raw.get("surface_pressure"), 0),
        "cloud_cover_pct": _round_opt(curr_raw.get("cloud_cover"), 0),
        "precipitation_mm": _round_opt(curr_raw.get("precipitation"), 1),
        "rain_mm": _round_opt(curr_raw.get("rain"), 1),
        "precipitation_probability_pct": _round_opt(_h_val("precipitation_probability", match_idx), 0),
        "visibility_km": curr_vis_km,
        "uv_index": _round_opt(_h_val("uv_index", match_idx), 1),
        "boundary_layer_height_m": curr_blh_m,
        "sunrise_ist": str(today_sunrise)[11:16] if today_sunrise else None,
        "sunset_ist": str(today_sunset)[11:16] if today_sunset else None,
        "is_day": is_day_val,
        "weather_code": curr_wmo["code"] if curr_wmo["valid"] else None,
        "condition": curr_wmo,
    }
    curr_val = validate_weather_record(
        curr_record, is_forecast=False, expected_lat=lat, expected_lon=lon, now_ist=datetime.now(IST_TZ)
    )
    is_curr_stale = bool(cache_stale or curr_val["is_stale"])
    curr_clean = curr_val["cleaned"]
    curr_clean["provenance"] = build_provenance_record(
        data_source="Open-Meteo NWP Current (api.open-meteo.com)",
        location=city,
        coordinates=coords,
        unit="°C, %, km/h, hPa, mm, km, m",
        observation_timestamp=curr_clean.get("observation_time_ist"),
        forecast_issuance_timestamp=issuance_iso,
        target_date=today_str,
        retrieval_timestamp=now_iso,
        freshness_status="stale" if is_curr_stale else ("fresh" if curr_clean["available"] else "unavailable"),
        record_status="stale" if is_curr_stale else ("modeled" if curr_clean["available"] else "unavailable"),
        quality_status=curr_val["quality_status"],
        warnings=curr_val["issues"] + curr_val["warnings"],
        notes="Open-Meteo NWP model analysis/nowcast at city coordinates. Visibility & UV reflect latest completed hour.",
    )

    # Strictly separate Tomorrow Forecast Weather (daily[tomorrow_str])
    tmr_code = _daily_at(tomorrow_str, "weather_code")
    tmr_wmo = classify_wmo_weather(tmr_code, is_day=None)
    tmr_wdir = _round_opt(_daily_at(tomorrow_str, "wind_direction_10m_dominant"), 0)
    tmr_sr = _daily_at(tomorrow_str, "sunrise")
    tmr_ss = _daily_at(tomorrow_str, "sunset")
    tmr_record = {
        "available": bool(_daily_at(tomorrow_str, "temperature_2m_max") is not None or tmr_wmo["valid"]),
        "target_date": tomorrow_str,
        "temp_min_c": _round_opt(_daily_at(tomorrow_str, "temperature_2m_min"), 1),
        "temp_max_c": _round_opt(_daily_at(tomorrow_str, "temperature_2m_max"), 1),
        "feels_like_min_c": _round_opt(_daily_at(tomorrow_str, "apparent_temperature_min"), 1),
        "feels_like_max_c": _round_opt(_daily_at(tomorrow_str, "apparent_temperature_max"), 1),
        "precipitation_mm": _round_opt(_daily_at(tomorrow_str, "precipitation_sum"), 1),
        "precipitation_probability_pct": _round_opt(_daily_at(tomorrow_str, "precipitation_probability_max"), 0),
        "wind_speed_kmh": _round_opt(_daily_at(tomorrow_str, "wind_speed_10m_max"), 1),
        "wind_gusts_kmh": _round_opt(_daily_at(tomorrow_str, "wind_gusts_10m_max"), 1),
        "wind_dir_deg": tmr_wdir,
        "wind_dir_compass": _compass_dir(tmr_wdir),
        "uv_index": _round_opt(_daily_at(tomorrow_str, "uv_index_max"), 1),
        "sunrise_ist": str(tmr_sr)[11:16] if tmr_sr else None,
        "sunset_ist": str(tmr_ss)[11:16] if tmr_ss else None,
        "weather_code": tmr_wmo["code"] if tmr_wmo["valid"] else None,
        "condition": tmr_wmo,
    }
    tmr_val = validate_weather_record(tmr_record, is_forecast=True, expected_lat=lat, expected_lon=lon)
    tmr_clean = tmr_val["cleaned"]
    tmr_clean["provenance"] = build_provenance_record(
        data_source="Open-Meteo NWP Daily Forecast (api.open-meteo.com)",
        location=city,
        coordinates=coords,
        unit="°C, %, km/h, mm",
        observation_timestamp=None,
        forecast_issuance_timestamp=issuance_iso,
        target_date=tomorrow_str,
        retrieval_timestamp=now_iso,
        freshness_status="stale" if cache_stale else ("fresh" if tmr_clean["available"] else "unavailable"),
        record_status="forecast" if tmr_clean["available"] else "unavailable",
        quality_status=tmr_val["quality_status"],
        warnings=tmr_val["issues"] + tmr_val["warnings"],
        notes="Forecast strictly for tomorrow (not today's weather). Rain probability does NOT guarantee rainfall.",
    )

    # Strictly separated future hourly weather forecasts (for Best Time to Go Outdoors hazards)
    forecast_hourly_wx: List[Dict[str, Any]] = []
    for idx, ts in enumerate(h_times):
        t_s = str(ts)[:16]
        if t_s <= target_hr_str:
            continue
        wc_h = _h_val("weather_code", idx)
        id_h = _h_val("is_day", idx)
        id_norm = int(id_h) if id_h in (0, 1) else None
        vis_h = _finite_float(_h_val("visibility", idx))
        forecast_hourly_wx.append({
            "time": t_s,
            "date": t_s[:10],
            "hour": int(t_s[11:13]) if len(t_s) >= 13 and t_s[11:13].isdigit() else None,
            "temperature_c": _round_opt(_h_val("temperature_2m", idx), 1),
            "precipitation_mm": _round_opt(_h_val("precipitation", idx), 1),
            "precipitation_probability_pct": _round_opt(_h_val("precipitation_probability", idx), 0),
            "wind_speed_kmh": _round_opt(_h_val("wind_speed_10m", idx), 1),
            "visibility_km": round(vis_h / 1000.0, 1) if vis_h is not None else None,
            "uv_index": _round_opt(_h_val("uv_index", idx), 1),
            "weather_code": int(wc_h) if wc_h is not None and not isinstance(wc_h, bool) else None,
            "condition": classify_wmo_weather(wc_h, id_norm),
        })

    return {
        "available": bool(curr_clean["available"] or tmr_clean["available"]),
        "current_weather": curr_clean,
        "tomorrow_weather": tmr_clean,
        "forecast_hourly_wx": forecast_hourly_wx,
        "supported_variables": [
            "temperature_c", "temp_min_c", "temp_max_c", "feels_like_c", "humidity_pct",
            "wind_speed_kmh", "wind_gusts_kmh", "wind_dir_deg", "surface_pressure_hpa",
            "cloud_cover_pct", "precipitation_mm", "rain_mm", "precipitation_probability_pct",
            "visibility_km", "uv_index", "boundary_layer_height_m", "sunrise_ist", "sunset_ist", "weather_code",
        ],
    }


def build_weather_pollution_relationships(
    current_wx: Optional[Dict[str, Any]],
    tomorrow_wx: Optional[Dict[str, Any]],
    current_aqi: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Scientific explainer linking verified meteorological factors to dispersion/accumulation
    mechanisms. Explicitly states no single variable guarantees pollution rise/fall and
    keeps general atmospheric physics strictly separate from ML SHAP feature importance.
    """
    cw = current_wx or {}
    ws = _finite_float(cw.get("wind_speed_kmh"))
    blh = _finite_float(cw.get("boundary_layer_height_m"))
    rh = _finite_float(cw.get("humidity_pct"))
    rain = _finite_float(cw.get("rain_mm") if cw.get("rain_mm") is not None else cw.get("precipitation_mm"))
    rprob = _finite_float(cw.get("precipitation_probability_pct"))
    uv = _finite_float(cw.get("uv_index"))
    cc = _finite_float(cw.get("cloud_cover_pct"))

    items = [
        {
            "factor": "Wind Speed & Dispersion",
            "current_value": f"{ws:.1f} km/h {cw.get('wind_dir_compass') or ''}".strip() if ws is not None else "Data unavailable",
            "mechanism": "Stronger winds generally dilute and transport local emissions horizontally; calm winds can allow buildup — but upwind plumes (dust/fire smoke) can also be advected inward.",
            "status": "Available" if ws is not None else "Unavailable",
        },
        {
            "factor": "Boundary Layer Height (BLH)",
            "current_value": f"{int(round(blh))} m" if blh is not None else "Data unavailable",
            "mechanism": "A deeper mixing layer spreads pollutants across a larger air volume; a shallow layer (common on cool calm nights) traps emissions closer to breathing height.",
            "status": "Available" if blh is not None else "Unavailable",
        },
        {
            "factor": "Atmospheric Stability & Temperature Inversions",
            "current_value": "Inferred qualitatively (no radiosonde profile)" if blh is not None else "Data unavailable",
            "mechanism": "When warm air sits above cooler surface air, vertical mixing slows sharply. Direct vertical radiosonde inversion data is not supplied by this API; shallow BLH is only an indirect indicator.",
            "status": "Indirect proxy",
        },
        {
            "factor": "Humidity & Particle Behavior",
            "current_value": f"{int(round(rh))} %" if rh is not None else "Data unavailable",
            "mechanism": "Higher humidity can promote hygroscopic growth of fine particles and secondary aerosol formation, affecting haze and optical visibility without guaranteeing higher dry mass.",
            "status": "Available" if rh is not None else "Unavailable",
        },
        {
            "factor": "Rainfall & Wet Scavenging",
            "current_value": (
                f"Observed {rain:.1f} mm · Rain prob {int(round(rprob))}%"
                if rain is not None and rprob is not None
                else (f"Observed {rain:.1f} mm" if rain is not None else "Data unavailable")
            ),
            "mechanism": "Sustained rainfall washes out coarse PM10 and some PM2.5 particles (wet deposition). Brief drizzle or forecast rain probability alone does NOT guarantee sustained cleaning.",
            "status": "Available" if rain is not None else "Unavailable",
        },
        {
            "factor": "Sunlight & Ground-Level Ozone (O₃)",
            "current_value": (
                f"UV {uv:.1f} · Cloud {int(round(cc))}%"
                if uv is not None and cc is not None
                else (f"UV {uv:.1f}" if uv is not None else "Data unavailable")
            ),
            "mechanism": "Strong sunlight drives photochemical reactions between NOₓ and VOCs that form ground-level O₃ during warm afternoons. Sunny skies do NOT guarantee clean air.",
            "status": "Available" if (uv is not None or cc is not None) else "Unavailable",
        },
    ]
    return {
        "disclaimer": (
            "General atmospheric physics ONLY — distinct from ML TreeSHAP feature importance. "
            "No single weather variable guarantees increasing or decreasing pollution; correlation "
            "and SHAP attribution are not proof of causation."
        ),
        "current_aqi_context": current_aqi,
        "items": items,
    }


def evaluate_weather_hazards(
    weather: Optional[Dict[str, Any]],
    activity_key: str = "walking",
) -> Dict[str, Any]:
    """
    Evaluate weather-related outdoor safety concerns using documented meteorological
    and public-health advisory thresholds (WMO-4677 codes, IMD heat/cold-wave plains
    reference ranges, Beaufort/strong-wind operational caution, fog low visibility).

    Crucial invariants:
    - Missing weather is NEVER treated as favorable (`status = "unavailable"`).
    - Never fabricates official IMD government alerts when none are fetched.
    - Returns separate structured hazard items + recommended minimum tier floor.
    """
    if not weather or not weather.get("available"):
        return {
            "available": False,
            "status": "unavailable",
            "min_tier_code": None,
            "hazards": [],
            "reasons": ["Weather data unavailable — conditions are NOT assumed favorable for outdoor activity."],
            "official_warning_status": "No official IMD warning feed connected; advisory relies on Open-Meteo NWP metrics only.",
            "source_basis": "WMO-4677 weather codes; IMD heat/cold reference thresholds (educational advisory, not official alert).",
        }

    hazards: List[Dict[str, Any]] = []
    reasons: List[str] = []
    is_outdoor = activity_key != "indoor_exercise"
    is_commute_or_ride = activity_key in ("cycling", "office_commuting", "college_commuting", "school_attendance", "construction_work", "outdoor_industrial_work")
    tier_rank = {"reasonable": 0, "precautions": 1, "reduce_postpone": 2, "prefer_indoor": 3}
    floor = "reasonable"

    def _raise(code: str, sev: str, kind: str, msg: str):
        nonlocal floor
        if is_outdoor and tier_rank[code] > tier_rank[floor]:
            floor = code
        hazards.append({"kind": kind, "severity": sev, "message": msg})
        reasons.append(msg)

    cond = weather.get("condition") or {}
    haz_code = cond.get("hazard")
    if haz_code == "thunderstorm":
        _raise("prefer_indoor", "high", "thunderstorm", "Thunderstorm / lightning risk (WMO thunderstorm code) — avoid open outdoor exposure and seek sturdy indoor shelter.")
    elif haz_code == "heavy_rain":
        _raise("prefer_indoor", "high", "heavy_rain", "Heavy rainfall (WMO code) — reduced visibility, waterlogging, and slip/exposure hazards for outdoor activity.")
    elif haz_code == "rain" or (weather.get("precipitation_mm") is not None and float(weather["precipitation_mm"]) >= 5.0):
        _raise("precautions", "moderate", "rain", "Active rainfall — slippery surfaces and reduced road visibility; take rain gear and caution.")
    elif cond.get("icon") == "drizzle":
        _raise("precautions", "low", "drizzle", "Light drizzle — damp surfaces possible; consider weather-appropriate protection.")

    # Temperature / Heat / Cold Stress (IMD plains heat-wave reference >=40°C / severe >=45°C; cold stress <=5°C)
    temp_hi = _finite_float(weather.get("temp_max_c") if weather.get("temp_max_c") is not None else weather.get("temperature_c"))
    feels = _finite_float(weather.get("feels_like_max_c") if weather.get("feels_like_max_c") is not None else weather.get("feels_like_c"))
    temp_lo = _finite_float(weather.get("temp_min_c") if weather.get("temp_min_c") is not None else weather.get("temperature_c"))
    heat_ref = max([x for x in (temp_hi, feels) if x is not None], default=None)
    if heat_ref is not None:
        if heat_ref >= 45.0:
            _raise("prefer_indoor", "high", "extreme_heat", f"Extreme heat stress ({heat_ref:.1f} °C air/feels-like) — IMD severe-heat reference range (>=45 °C); prioritize cooling and hydration.")
        elif heat_ref >= 40.0:
            _raise("reduce_postpone", "high", "heat_stress", f"High heat stress ({heat_ref:.1f} °C air/feels-like) — IMD heat-wave reference range (>=40 °C); reduce midday exertion and hydrate.")
        elif heat_ref >= 36.0 and activity_key in ("jogging", "cycling", "outdoor_sports", "construction_work", "outdoor_industrial_work"):
            _raise("precautions", "moderate", "warm_exertion", f"Elevated heat ({heat_ref:.1f} °C) during strenuous activity — pace exertion and hydrate regularly.")
    if temp_lo is not None and temp_lo <= 5.0:
        _raise("precautions", "moderate", "cold_stress", f"Low temperature ({temp_lo:.1f} °C) — cold-air irritation possible for airways; layer appropriately.")

    # Strong winds / gusts (operational safety threshold)
    gust = _finite_float(weather.get("wind_gusts_kmh"))
    wind = _finite_float(weather.get("wind_speed_kmh"))
    if (gust is not None and gust >= 60.0) or (wind is not None and wind >= 45.0):
        _raise("prefer_indoor", "high", "severe_wind", f"Strong wind/gust hazard (wind {wind or '—'} / gusts {gust or '—'} km/h) — falling-branch and cycling/construction hazards.")
    elif (gust is not None and gust >= 40.0) or (wind is not None and wind >= 30.0):
        _raise("reduce_postpone" if is_commute_or_ride else "precautions", "moderate", "strong_wind", f"Gusty winds (wind {wind or '—'} / gusts {gust or '—'} km/h) — extra caution for cyclists, commuters, and outdoor workers.")

    # Low visibility fog (<= 0.5 km safety advisory for travel/outdoor sports)
    vis_km = _finite_float(weather.get("visibility_km"))
    if vis_km is not None and vis_km <= 0.5:
        _raise("reduce_postpone" if is_commute_or_ride else "precautions", "moderate", "dense_fog", f"Dense fog / low visibility ({vis_km:.1f} km) — road-safety and orientation hazard.")

    if not reasons:
        reasons.append("No active NWP weather safety hazards detected in the available Open-Meteo metrics (official IMD warning feed not connected).")

    return {
        "available": True,
        "status": "hazards_detected" if hazards else "no_hazards_detected",
        "min_tier_code": floor if is_outdoor and hazards else None,
        "hazards": hazards,
        "reasons": reasons,
        "official_warning_status": "No official IMD warning feed connected; advisory evaluates Open-Meteo NWP variables only.",
        "source_basis": "WMO-4677 codes; IMD heat/cold reference thresholds (>=40/45 °C heat, <=5 °C cold); operational wind/visibility safety cutoffs.",
    }


def explain_source_discrepancy(
    dashboard_aqi: Optional[float],
    dashboard_source: str,
    map_aqi: Optional[float] = None,
    map_source: Optional[str] = None,
    map_ts: Optional[str] = None,
) -> str:
    """Plain-English explanation for legitimate differences across map, dashboard, and station readings."""
    if map_aqi is None or dashboard_aqi is None:
        return (
            "Map pins display station-aggregated ground snapshots (data.gov.in CPCB), while dashboard "
            "live estimates may use gridded Open-Meteo CAMS proxies when a fresh hourly station snapshot "
            "is unavailable. Values are never artificially forced to match."
        )
    diff = abs(float(map_aqi) - float(dashboard_aqi))
    return (
        f"Difference of {diff:.1f} AQI reflects legitimate methodological variation: "
        f"dashboard ({dashboard_source}: {dashboard_aqi:.1f}) vs map pin "
        f"({map_source or 'data.gov.in CPCB'}: {map_aqi:.1f}{', ' + map_ts if map_ts else ''}). "
        "Differences arise from spatial resolution (gridded CAMS model vs physical station average), "
        "station coverage, averaging window (trailing 24h vs hourly snapshot), and timestamp lag."
    )

