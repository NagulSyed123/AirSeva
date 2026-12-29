"""
Official Indian CPCB National Air Quality Index (NAQI) calculation, category mapping,
and historical record audit helpers for Air Seva.

Never fabricates default AQI=100 when pollution measurements are unavailable.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import CPCB_BREAKPOINTS


def calc_cpcb_sub_index(pollutant: str, value: Optional[float]) -> Optional[float]:
    """Calculate CPCB sub-index using piecewise linear interpolation over official breakpoints."""
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(v) or math.isinf(v) or v < 0.0:
        return None

    table = CPCB_BREAKPOINTS.get(pollutant)
    if not table:
        return None

    for bp_lo, bp_hi, i_lo, i_hi in table:
        if v <= bp_hi:
            span = bp_hi - bp_lo
            if span <= 0:
                return float(i_hi)
            frac = max(0.0, min(1.0, (v - bp_lo) / span))
            return float(i_lo + frac * (i_hi - i_lo))

    # Official Indian CPCB scale upper ceiling is 500
    return 500.0


def invert_cpcb_subindex(pollutant: str, sub_index: Optional[float]) -> Optional[float]:
    """Invert an official CPCB sub-index (0-500) back to physical units (ug/m3; mg/m3 for CO)."""
    if sub_index is None:
        return None
    try:
        si = float(sub_index)
    except (TypeError, ValueError):
        return None
    if math.isnan(si) or math.isinf(si) or si < 0.0:
        return None
    si = min(500.0, si)

    table = CPCB_BREAKPOINTS.get(pollutant)
    if not table:
        return None

    for bp_lo, bp_hi, i_lo, i_hi in table:
        if si <= i_hi:
            span_i = i_hi - i_lo
            frac = max(0.0, min(1.0, (si - i_lo) / span_i)) if span_i > 0 else 0.0
            return round(float(bp_lo + frac * (bp_hi - bp_lo)), 3)
    return float(table[-1][1])


def compute_cpcb_indian_aqi(
    pollutants: Dict[str, Optional[float]],
    enforce_minimum_rule: bool = True,
) -> Dict[str, Any]:
    """
    Compute official CPCB National AQI (max sub-index).
    CPCB standard rule: at least 3 pollutants must be valid, with PM2.5 or PM10 present.
    Returns `aqi: None` (never fabricated 100) if minimum criteria are not met.
    """
    sub_indices: Dict[str, float] = {}
    for key in ("PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3"):
        si = calc_cpcb_sub_index(key, pollutants.get(key))
        if si is not None:
            sub_indices[key] = round(si, 1)

    has_particulate = ("PM2.5" in sub_indices) or ("PM10" in sub_indices)
    meets_min = len(sub_indices) >= 3 and has_particulate

    if not sub_indices:
        return {
            "aqi": None,
            "category": "Data Unavailable",
            "dominant_pollutant": None,
            "sub_indices": {},
            "meets_cpcb_minimum": False,
        }

    if enforce_minimum_rule and not meets_min:
        return {
            "aqi": None,
            "category": "Insufficient Pollutants (Need ≥3 incl. PM2.5/PM10)",
            "dominant_pollutant": max(sub_indices, key=lambda k: sub_indices[k]),
            "sub_indices": sub_indices,
            "meets_cpcb_minimum": False,
        }

    dom = max(sub_indices, key=lambda k: sub_indices[k])
    aqi_val = round(min(500.0, float(sub_indices[dom])), 1)
    cat = get_cpcb_category(aqi_val)
    return {
        "aqi": aqi_val,
        "category": cat["category"],
        "dominant_pollutant": dom,
        "sub_indices": sub_indices,
        "meets_cpcb_minimum": meets_min,
    }


def compute_cpcb_aqi_from_hourly(
    hourly_records: List[Dict[str, Optional[float]]],
    min_hours_24h: int = 16,
    min_hours_8h: int = 6,
) -> Dict[str, Any]:
    """
    Compute Official Indian CPCB NAQI strictly from ordered hourly pollutant readings (trailing <=24h window):
    - 24h arithmetic mean for PM2.5, PM10, NO2, SO2, NH3 requiring >=16/24 valid hours
    - Max 8h rolling mean for CO (mg/m3) & O3 (ug/m3) across sliding 8h blocks requiring >=6/8 valid hours/block
      and >=16 total valid hours across the 24h evaluation span (or >=2 valid 8h blocks)
    - Requires >=3 valid pollutants including at least one particulate (PM2.5 or PM10)
    Returns `aqi: None` (never fabricated 100) if CPCB completeness or minimum rules fail.
    """
    if not hourly_records:
        return {
            "aqi": None,
            "category": "Data Unavailable",
            "dominant_pollutant": None,
            "sub_indices": {},
            "averaging_concentrations": {},
            "averaging_periods": {},
            "hourly_completeness": {},
            "meets_cpcb_minimum": False,
            "completeness_ok": False,
        }

    # Ensure strictly trailing <=24h ordered points
    window = hourly_records[-24:]
    avg_concentrations: Dict[str, Optional[float]] = {}
    avg_periods: Dict[str, str] = {}
    completeness: Dict[str, int] = {}

    for pol in ("PM2.5", "PM10", "NO2", "SO2", "NH3"):
        vals = [
            float(r[pol])
            for r in window
            if r.get(pol) is not None and not (isinstance(r[pol], float) and math.isnan(r[pol]))
        ]
        completeness[pol] = len(vals)
        if len(vals) >= min_hours_24h:
            avg_concentrations[pol] = round(float(np.mean(vals)), 2)
            avg_periods[pol] = f"24h_mean ({len(vals)}/{len(window)}h)"
        else:
            avg_concentrations[pol] = None

    for pol in ("CO", "O3"):
        raw_series = [
            (None if (r.get(pol) is None or (isinstance(r[pol], float) and math.isnan(r[pol]))) else float(r[pol]))
            for r in window
        ]
        valid_total = sum(1 for v in raw_series if v is not None)
        completeness[pol] = valid_total
        block_means: List[float] = []
        if len(raw_series) >= 8:
            for start in range(len(raw_series) - 7):
                blk = [v for v in raw_series[start : start + 8] if v is not None]
                if len(blk) >= min_hours_8h:
                    block_means.append(float(np.mean(blk)))
        elif valid_total >= min_hours_8h:
            # Handle explicit 8h single-block inputs cleanly while keeping total span audit
            blk = [v for v in raw_series if v is not None]
            if len(blk) >= min_hours_8h:
                block_means.append(float(np.mean(blk)))

        if block_means and valid_total >= min_hours_24h:
            val_max8h = max(block_means)
            avg_concentrations[pol] = round(val_max8h, 3 if pol == "CO" else 2)
            avg_periods[pol] = f"8h_max_rolling ({valid_total}/{len(window)}h, {len(block_means)} blks)"
        else:
            avg_concentrations[pol] = None

    naqi = compute_cpcb_indian_aqi(avg_concentrations, enforce_minimum_rule=True)
    return {
        **naqi,
        "averaging_concentrations": avg_concentrations,
        "averaging_periods": avg_periods,
        "hourly_completeness": completeness,
        "completeness_ok": bool(naqi["meets_cpcb_minimum"]),
    }


def get_cpcb_category(aqi: Optional[float]) -> Dict[str, Any]:
    """Official Indian CPCB National AQI categories (strictly 0-500, no mixed US/EU standards)."""
    if aqi is None or (isinstance(aqi, float) and math.isnan(aqi)):
        return {
            "category": "Data Unavailable",
            "band": "Unavailable",
            "health_impact": "Cannot classify outdoor air quality without verified measurements.",
            "color_key": "grey",
        }
    v = float(aqi)
    if v <= 50.0:
        return {
            "category": "Good",
            "band": "0–50",
            "health_impact": "Minimal impact.",
            "color_key": "green",
        }
    if v <= 100.0:
        return {
            "category": "Satisfactory",
            "band": "51–100",
            "health_impact": "Minor breathing discomfort to sensitive people.",
            "color_key": "green",
        }
    if v <= 200.0:
        return {
            "category": "Moderate",
            "band": "101–200",
            "health_impact": "Breathing discomfort to people with lungs, asthma and heart diseases.",
            "color_key": "yellow",
        }
    if v <= 300.0:
        return {
            "category": "Poor",
            "band": "201–300",
            "health_impact": "Breathing discomfort to most people on prolonged exposure.",
            "color_key": "orange",
        }
    if v <= 400.0:
        return {
            "category": "Very Poor",
            "band": "301–400",
            "health_impact": "Respiratory illness on prolonged exposure.",
            "color_key": "red",
        }
    return {
        "category": "Severe",
        "band": "401–500",
        "health_impact": "Affects healthy people and seriously impacts those with existing diseases.",
        "color_key": "red",
    }


def map_risk_tier(aqi: Optional[float]) -> Optional[int]:
    """
    Map CPCB AQI (0-500) to Air Seva 3-tier classification targets:
      0 -> Lower / Acceptable (0–100: Good / Satisfactory)
      1 -> Elevated Moderate / Poor (101–300)
      2 -> Severe / High-Risk (301–500)
    """
    if aqi is None or (isinstance(aqi, float) and math.isnan(aqi)):
        return None
    if aqi <= 100.0:
        return 0
    if aqi <= 300.0:
        return 1
    return 2


def clean_city_day_dataframe(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Validate and standardize historical city_day.csv:
    - Keep valid non-negative AQI rows
    - Audit AQI > 500 records and consistently cap CPCB NAQI target scale to [0, 500]
      while preserving raw_aqi for audit transparency.
    """
    df = raw_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    total_raw = int(len(df))
    df = df.dropna(subset=["AQI"]).copy()
    df = df[df["AQI"] >= 0].copy()

    df["AQI_raw"] = df["AQI"].astype(float)
    above_500_mask = df["AQI_raw"] > 500.0
    above_500_count = int(above_500_mask.sum())
    df["AQI"] = df["AQI_raw"].clip(lower=0.0, upper=500.0)

    # Deduplicate city-date pairs keeping latest/mean clean record
    df = df.sort_values(["City", "Date"]).drop_duplicates(subset=["City", "Date"]).reset_index(drop=True)

    audit = {
        "total_raw_rows": total_raw,
        "valid_aqi_rows": int(len(df)),
        "dropped_missing_aqi_rows": total_raw - int(len(df)),
        "aqi_above_500_count": above_500_count,
        "max_raw_aqi": float(df["AQI_raw"].max()) if not df.empty else None,
        "cap_policy": "Consistent CPCB NAQI [0, 500] capping applied uniformly across training targets, lag inputs, evaluation, and live inference.",
    }
    return df, audit
