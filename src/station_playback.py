"""
Read-only backend helpers for AirSeva final interactive enhancements:
- Historical pollution playback (genuine xKDR CPCB daily parquet; zero interpolation)
- Station-level monitoring inspector (read-only SQLite v311_cpcb_station_obs)
- Pollutant Impact Explorer (6 pollutants, authoritative citations, genuine 14d archive trend)
- Separated "Explain My Recommendation" payload (ML SHAP vs rule-based advisory)
- Formula-safe CSV report exporter

Strict scientific & privacy invariants:
- Never modifies SQLite databases or frozen ML artifacts.
- Never interpolates missing dates or invents fictional station coordinates.
- Never invents exposure-dose percentages or medical risk probabilities.
"""

from __future__ import annotations

import csv
import io
import math
import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from config import CITY_COORDS, DATA_PROCESSED_DIR
from src.advisory import HEALTH_PROFILES, OUTDOOR_ACTIVITIES
from src.preprocessing import calc_cpcb_sub_index, get_cpcb_category

_PLAYBACK_LOCK = threading.Lock()
_PLAYBACK_DF_CACHE: Dict[str, Any] = {"mtime": None, "df": None, "dates": [], "years": []}

POLLUTANT_EXPLORER_CATALOG: Dict[str, Dict[str, Any]] = {
    "PM2.5": {
        "symbol": "PM2.5",
        "formula": "PM₂.₅",
        "name": "Fine Particulate Matter (≤2.5 µm)",
        "unit": "µg/m³",
        "averaging_rule": "24-hour mean (≥16 valid hourly readings for CPCB NAQI)",
        "sources": [
            "Vehicular tailpipe exhaust & diesel soot",
            "Biomass, crop-residue & residential wood/coal burning",
            "Coal-fired power plants & industrial combustion",
            "Secondary atmospheric aerosols (sulfates, nitrates, organics)",
        ],
        "health_impacts": [
            "Reaches deep alveolar regions of the lungs and can enter the bloodstream.",
            "Linked to airway irritation, coughing, asthma exacerbations, and COPD flares.",
            "Sustained exposure increases cardiovascular and cerebrovascular stress.",
        ],
        "authoritative_refs": [
            {"org": "CPCB India", "detail": "NAQI 24h breakpoints (Good 0–30, Satisfactory 31–60, Moderate 61–90, Poor 91–120, Very Poor 121–250, Severe 250+ µg/m³)."},
            {"org": "WHO (2021)", "detail": "Global Air Quality Guideline: 15 µg/m³ (24h mean, 99th pct) and 5 µg/m³ (annual mean)."},
            {"org": "US EPA", "detail": "Integrated Science Assessment for Particulate Matter — cardiovascular & respiratory causality."},
        ],
    },
    "PM10": {
        "symbol": "PM10",
        "formula": "PM₁₀",
        "name": "Coarse Particulate Matter (≤10 µm)",
        "unit": "µg/m³",
        "averaging_rule": "24-hour mean (≥16 valid hourly readings for CPCB NAQI)",
        "sources": [
            "Re-suspended road dust and unpaved surfaces",
            "Construction, demolition & material handling",
            "Regional windblown desert/soil dust plumes",
            "Mechanical wear from brakes, tyres, and quarrying",
        ],
        "health_impacts": [
            "Deposits mainly in the nose, throat, and upper bronchial airways.",
            "Can provoke sneezing, throat dryness, eye irritation, and bronchitis discomfort.",
            "Increases asthma symptom burden during dry, windy dust episodes.",
        ],
        "authoritative_refs": [
            {"org": "CPCB India", "detail": "NAQI 24h breakpoints (Good 0–50, Satisfactory 51–100, Moderate 101–250, Poor 251–350, Very Poor 351–430, Severe 430+ µg/m³)."},
            {"org": "WHO (2021)", "detail": "Global Air Quality Guideline: 45 µg/m³ (24h mean) and 15 µg/m³ (annual mean)."},
            {"org": "MoHFW / NPCCHH", "detail": "India public-health guidance on particulate dust exposure and respiratory protection."},
        ],
    },
    "NO2": {
        "symbol": "NO2",
        "formula": "NO₂",
        "name": "Nitrogen Dioxide",
        "unit": "µg/m³",
        "averaging_rule": "24-hour mean (≥16 valid hourly readings for CPCB NAQI)",
        "sources": [
            "On-road petrol/diesel traffic congestion",
            "Thermal power generation & industrial boilers",
            "Off-road construction engines & backup generators",
            "Urban rush-hour nitrogen-oxide chemistry",
        ],
        "health_impacts": [
            "Irritates lower-airway lining and increases bronchial hyper-responsiveness.",
            "Associated with aggravated asthma symptoms and reduced resistance to respiratory infections.",
            "Acts as a key chemical precursor to ground-level ozone (O₃) and secondary fine aerosols.",
        ],
        "authoritative_refs": [
            {"org": "CPCB India", "detail": "NAQI 24h breakpoints (Good 0–40, Satisfactory 41–80, Moderate 81–180, Poor 181–280, Very Poor 281–400, Severe 400+ µg/m³)."},
            {"org": "WHO (2021)", "detail": "Global Air Quality Guideline: 25 µg/m³ (24h mean) and 10 µg/m³ (annual mean)."},
            {"org": "US EPA", "detail": "Primary NO₂ NAAQS health review — respiratory effects near traffic corridors."},
        ],
    },
    "SO2": {
        "symbol": "SO2",
        "formula": "SO₂",
        "name": "Sulfur Dioxide",
        "unit": "µg/m³",
        "averaging_rule": "24-hour mean (≥16 valid hourly readings for CPCB NAQI)",
        "sources": [
            "Coal- and oil-fired power stations",
            "Smelting, refining & brick-kiln combustion",
            "High-sulfur industrial fuels and shipping near ports",
        ],
        "health_impacts": [
            "Can irritate nose, throat, and airways within short exposures.",
            "People with asthma are particularly sensitive to bronchoconstriction during exertion.",
            "Reacts in air to form sulfate aerosols contributing to PM2.5 haze.",
        ],
        "authoritative_refs": [
            {"org": "CPCB India", "detail": "NAQI 24h breakpoints (Good 0–40, Satisfactory 41–80, Moderate 81–380, Poor 381–800, Very Poor 801–1600, Severe 1600+ µg/m³)."},
            {"org": "WHO (2021)", "detail": "Global Air Quality Guideline: 40 µg/m³ (24h mean)."},
            {"org": "US EPA", "detail": "SO₂ respiratory health assessment focusing on short-term airway sensitivity."},
        ],
    },
    "CO": {
        "symbol": "CO",
        "formula": "CO",
        "name": "Carbon Monoxide",
        "unit": "mg/m³",
        "averaging_rule": "Maximum 8-hour rolling mean (≥6/8 valid hours for CPCB NAQI)",
        "sources": [
            "Incomplete fuel combustion in vehicles and idling traffic",
            "Two-stroke/older engines and diesel generator sets",
            "Biomass, charcoal & indoor/open waste burning",
        ],
        "health_impacts": [
            "Binds to haemoglobin (carboxyhaemoglobin), lowering blood oxygen-carrying capacity.",
            "May cause headache, dizziness, or early fatigue during heavy exertion near dense traffic.",
            "Higher concern for individuals with ischaemic heart disease or during pregnancy.",
        ],
        "authoritative_refs": [
            {"org": "CPCB India", "detail": "NAQI 8h breakpoints (Good 0–1.0, Satisfactory 1.1–2.0, Moderate 2.1–10.0, Poor 10.1–17.0, Very Poor 17.1–34.0, Severe 34+ mg/m³)."},
            {"org": "WHO (2021)", "detail": "Global Air Quality Guideline: 4 mg/m³ (24h mean)."},
            {"org": "US EPA", "detail": "CO National Ambient Air Quality Standards health effects overview."},
        ],
    },
    "O3": {
        "symbol": "O3",
        "formula": "O₃",
        "name": "Ground-Level Ozone",
        "unit": "µg/m³",
        "averaging_rule": "Maximum 8-hour rolling mean (≥6/8 valid hours for CPCB NAQI)",
        "sources": [
            "Photochemical reaction of NOₓ + VOCs in strong sunlight",
            "Warm stagnant afternoons downwind of urban traffic",
            "Solvent evaporation, industrial plumes & biogenic VOCs",
        ],
        "health_impacts": [
            "Oxidant gas that inflames airway linings during outdoor exercise.",
            "Associated with reduced lung function efficiency, dry cough, and chest tightness.",
            "Peaks typically in midday/afternoon sunlight — unlike winter PM2.5 overnight maxima.",
        ],
        "authoritative_refs": [
            {"org": "CPCB India", "detail": "NAQI 8h breakpoints (Good 0–50, Satisfactory 51–100, Moderate 101–168, Poor 169–208, Very Poor 209–748, Severe 748+ µg/m³)."},
            {"org": "WHO (2021)", "detail": "Global Air Quality Guideline: 100 µg/m³ (8h daily maximum)."},
            {"org": "US EPA", "detail": "Ozone NAAQS — note: AirSeva V3.12 models underestimate sharp summer O₃ spikes (0/19 tail events)."},
        ],
    },
}

STATION_EXPECTED_POLLUTANTS = ("PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3")


def _clean_num(val: Any, digits: int = 1) -> Optional[float]:
    if val is None:
        return None
    try:
        fv = float(val)
        if not math.isfinite(fv):
            return None
        return round(fv, digits)
    except (TypeError, ValueError):
        return None


def _load_playback_df():
    import pandas as pd

    pq_path = os.path.join(DATA_PROCESSED_DIR, "xkdr_cpcb_daily_v3.parquet")
    if not os.path.exists(pq_path):
        return None, [], []
    mtime = os.path.getmtime(pq_path)
    with _PLAYBACK_LOCK:
        if _PLAYBACK_DF_CACHE["mtime"] == mtime and _PLAYBACK_DF_CACHE["df"] is not None:
            return _PLAYBACK_DF_CACHE["df"], _PLAYBACK_DF_CACHE["dates"], _PLAYBACK_DF_CACHE["years"]

        want_cols = [
            "City", "Date", "AQI", "AQI_Bucket", "dominant_pollutant",
            "PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3",
            "PM2.5_active_stns", "PM10_active_stns",
            "sub_idx_PM2.5", "sub_idx_PM10", "sub_idx_NO2", "sub_idx_SO2", "sub_idx_CO", "sub_idx_O3",
        ]
        avail = pd.read_parquet(pq_path, columns=["City", "Date", "AQI"])
        all_cols = list(pd.read_parquet(pq_path, engine="pyarrow").columns) if False else None
        # Read schema safely via pyarrow to avoid missing-column errors
        try:
            import pyarrow.parquet as pq
            schema_names = set(pq.read_schema(pq_path).names)
            cols = [c for c in want_cols if c in schema_names]
        except Exception:
            cols = ["City", "Date", "AQI"]
        del avail, all_cols
        df = pd.read_parquet(pq_path, columns=cols)
        df["Date_str"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
        df["City"] = df["City"].astype(str)
        # Keep only records with genuine valid values; keep NaN AQI untouched (never interpolate!)
        valid_dates = sorted(df.loc[df["AQI"].notna(), "Date_str"].unique().tolist())
        years = sorted({int(d[:4]) for d in valid_dates})
        # Build fast lookup dict by date_str for frame retrieval
        by_date = {}
        for dt_str, grp in df.groupby("Date_str", sort=False):
            by_date[dt_str] = grp.to_dict(orient="records")
        _PLAYBACK_DF_CACHE["mtime"] = mtime
        _PLAYBACK_DF_CACHE["df"] = (df, by_date)
        _PLAYBACK_DF_CACHE["dates"] = valid_dates
        _PLAYBACK_DF_CACHE["years"] = years
        return _PLAYBACK_DF_CACHE["df"], valid_dates, years


def get_playback_dates(
    year: Optional[int] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    limit: int = 365,
) -> Dict[str, Any]:
    """Return genuine observed archive dates from xkdr_cpcb_daily_v3.parquet (zero interpolation)."""
    pair, all_dates, years = _load_playback_df()
    if pair is None or not all_dates:
        return {
            "available": False,
            "dates": [],
            "years_available": [],
            "total_matching": 0,
            "missing_calendar_days": 0,
            "min_date": None,
            "max_date": None,
            "provenance": "historical_observed_archive_xkdr_cpcb",
            "note": "Historical archive parquet is unavailable.",
        }

    filtered = all_dates
    if year is not None:
        ys = f"{int(year):04d}-"
        filtered = [d for d in filtered if d.startswith(ys)]
    if start:
        filtered = [d for d in filtered if d >= start]
    if end:
        filtered = [d for d in filtered if d <= end]

    total = len(filtered)
    lim = max(10, min(1500, int(limit or 365)))
    selected = filtered[-lim:] if (year is None and not start and not end and total > lim) else filtered[:lim]

    missing_days = 0
    if len(selected) >= 2:
        d0 = datetime.strptime(selected[0], "%Y-%m-%d").date()
        d1 = datetime.strptime(selected[-1], "%Y-%m-%d").date()
        span = (d1 - d0).days + 1
        missing_days = max(0, span - len(selected))

    return {
        "available": True,
        "dates": selected,
        "years_available": years,
        "total_matching": total,
        "returned_count": len(selected),
        "missing_calendar_days": missing_days,
        "min_date": all_dates[0],
        "max_date": all_dates[-1],
        "provenance": "historical_observed_archive_xkdr_cpcb",
        "disclaimer": (
            "Historical Observed Archive (xKDR CPCB daily CAAQM aggregations, 2015–2026). "
            "Missing dates are skipped honestly — never interpolated or blended with live forecasts."
        ),
    }


def _row_to_hub(row: Dict[str, Any], city: str, meta: Dict[str, Any]) -> Dict[str, Any]:
    aqi = _clean_num(row.get("AQI"), 1)
    concs: Dict[str, Optional[float]] = {}
    subs: Dict[str, Optional[float]] = {}
    for pol in ("PM2.5", "PM10", "NO2", "SO2", "CO", "O3"):
        dig = 2 if pol == "CO" else 1
        cv = _clean_num(row.get(pol), dig)
        if cv is not None:
            concs[pol] = cv
        sv = _clean_num(row.get(f"sub_idx_{pol}"), 1)
        if sv is not None:
            subs[pol] = sv
    stns = row.get("PM2.5_active_stns")
    if stns is None or (isinstance(stns, float) and math.isnan(stns)):
        stns = row.get("PM10_active_stns")
    stn_cnt = int(stns) if (stns is not None and not (isinstance(stns, float) and math.isnan(stns))) else None
    dom = row.get("dominant_pollutant")
    dom_str = str(dom) if (dom is not None and str(dom) not in ("", "nan", "None")) else None
    return {
        "city": city,
        "state": meta.get("state"),
        "lat": meta.get("lat"),
        "lon": meta.get("lon"),
        "available": aqi is not None,
        "aqi": aqi,
        "category": get_cpcb_category(aqi)["category"] if aqi is not None else None,
        "dominant_pollutant": dom_str,
        "concentrations": concs,
        "sub_indices": subs,
        "active_stations": stn_cnt,
        "observation_type": "historical_observed_archive_xkdr_cpcb" if aqi is not None else "unavailable",
        "source": "xkdr_cpcb_daily_v3.parquet" if aqi is not None else "none",
    }


def get_playback_frame(
    date_str: str,
    compare_date: Optional[str] = None,
    city_coords: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return exact daily observed values across all supported hubs on `date_str` (zero interpolation)."""
    coords = city_coords or CITY_COORDS
    pair, all_dates, _ = _load_playback_df()
    if pair is None:
        return {"available": False, "date": date_str, "hubs": {}, "error": "Archive unavailable."}

    _, by_date = pair
    rows = by_date.get(date_str, [])
    row_by_city = {str(r.get("City")): r for r in rows}

    cmp_by_city: Dict[str, Dict[str, Any]] = {}
    if compare_date:
        for cr in by_date.get(compare_date, []):
            cmp_by_city[str(cr.get("City"))] = cr

    hubs: Dict[str, Dict[str, Any]] = {}
    avail_count = 0
    for city, meta in sorted(coords.items()):
        r = row_by_city.get(city)
        if r:
            h = _row_to_hub(r, city, meta)
        else:
            h = {
                "city": city,
                "state": meta.get("state"),
                "lat": meta.get("lat"),
                "lon": meta.get("lon"),
                "available": False,
                "aqi": None,
                "category": None,
                "dominant_pollutant": None,
                "concentrations": {},
                "sub_indices": {},
                "active_stations": None,
                "observation_type": "unavailable",
                "source": "none",
            }
        if h["available"]:
            avail_count += 1
        if compare_date:
            cr = cmp_by_city.get(city)
            caqi = _clean_num(cr.get("AQI"), 1) if cr else None
            h["compare_date"] = compare_date
            h["compare_aqi"] = caqi
            h["delta_from_compare"] = round(h["aqi"] - caqi, 1) if (h["aqi"] is not None and caqi is not None) else None
        hubs[city] = h

    return {
        "available": avail_count > 0,
        "date": date_str,
        "compare_date": compare_date,
        "total_hubs": len(coords),
        "available_hubs": avail_count,
        "missing_hubs": len(coords) - avail_count,
        "provenance": "historical_observed_archive_xkdr_cpcb",
        "archive_bounds": [all_dates[0], all_dates[-1]] if all_dates else None,
        "disclaimer": (
            "Actual daily CPCB ground observation archive only. "
            "Hubs marked unavailable have no valid daily record on this date (never interpolated)."
        ),
        "hubs": hubs,
    }


def get_city_recent_pollutant_series(city: str, poll: str, days: int = 14) -> List[Dict[str, Any]]:
    """Fetch genuine trailing daily observations for a single pollutant from parquet (never filled)."""
    pair, _, _ = _load_playback_df()
    if pair is None:
        return []
    df, _ = pair
    if poll not in df.columns:
        return []
    sub = df.loc[(df["City"] == city) & (df[poll].notna()), ["Date_str", poll]].sort_values("Date_str").tail(days)
    dig = 2 if poll == "CO" else 1
    out = []
    for _, r in sub.iterrows():
        val = _clean_num(r[poll], dig)
        if val is not None:
            out.append({"date": str(r["Date_str"]), "value": val})
    return out


def get_city_recent_aqi_series(city: str, days: int = 14) -> List[Dict[str, Any]]:
    pair, _, _ = _load_playback_df()
    if pair is None:
        return []
    df, _ = pair
    sub = df.loc[(df["City"] == city) & (df["AQI"].notna()), ["Date_str", "AQI", "AQI_Bucket"]].sort_values("Date_str").tail(days)
    out = []
    for _, r in sub.iterrows():
        val = _clean_num(r["AQI"], 1)
        if val is not None:
            out.append({"date": str(r["Date_str"]), "aqi": val, "category": str(r.get("AQI_Bucket") or get_cpcb_category(val)["category"])})
    return out


def get_city_stations(db_path: str, city: str, registry_count: int = 0) -> Dict[str, Any]:
    """
    Strictly read-only query of real CPCB station readings in `v311_cpcb_station_obs`.
    Never fabricates missing stations or fictional lat/lon coordinates.
    """
    base = {
        "city": city,
        "registry_station_count_ref": int(registry_count or 0),
        "contributing_station_count": 0,
        "stations": [],
        "source": "data_gov_in_cpcb_realtime (v311_cpcb_station_obs)",
        "has_station_coordinates": False,
        "resolution_disclaimer": (
            "AirSeva forecasts are validated strictly at CITY level — NOT street- or neighbourhood-level accuracy. "
            "Station names reflect genuine CPCB/OGD monitoring locations without fabricated street coordinates."
        ),
    }
    if not db_path or not os.path.exists(db_path):
        base["available"] = False
        base["note"] = "Operational SQLite database is unavailable."
        return base

    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        # Check table existence cleanly
        has_tbl = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='v311_cpcb_station_obs'"
        ).fetchone()
        if not has_tbl:
            con.close()
            base["available"] = False
            base["note"] = "No station-level observation table found in this database."
            return base
        rows = con.execute(
            """
            SELECT station, state, pollutant, obs_date_ist, obs_hour_ist, last_update_ist,
                   fetched_at_utc, avg_subindex, min_subindex, max_subindex, conc_estimate, source
            FROM v311_cpcb_station_obs
            WHERE city = ?
            ORDER BY last_update_ist DESC, fetched_at_utc DESC
            """,
            (city,),
        ).fetchall()
        con.close()
    except Exception as exc:
        base["available"] = False
        base["note"] = f"Unable to inspect station observations ({type(exc).__name__})."
        return base

    if not rows:
        base["available"] = False
        base["note"] = f"No individual CPCB station snapshots cached yet for {city}."
        return base

    now_utc = datetime.now(timezone.utc)
    grouped: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        st_name = str(r["station"])
        pol = str(r["pollutant"])
        ent = grouped.setdefault(st_name, {
            "station": st_name,
            "state": r["state"],
            "source": r["source"] or "data_gov_in_cpcb_realtime",
            "latest_obs_ist": r["last_update_ist"],
            "latest_fetched_utc": r["fetched_at_utc"],
            "pollutants": {},
        })
        if pol in ent["pollutants"]:
            continue  # Ordered DESC -> first is freshest per (station, pollutant)
        if r["last_update_ist"] and (not ent["latest_obs_ist"] or r["last_update_ist"] > ent["latest_obs_ist"]):
            ent["latest_obs_ist"] = r["last_update_ist"]
        ent["pollutants"][pol] = {
            "sub_index_avg": _clean_num(r["avg_subindex"], 1),
            "sub_index_min": _clean_num(r["min_subindex"], 1),
            "sub_index_max": _clean_num(r["max_subindex"], 1),
            "conc_estimate": _clean_num(r["conc_estimate"], 2 if pol == "CO" else 1),
            "obs_ist": r["last_update_ist"],
        }

    stations_out: List[Dict[str, Any]] = []
    for st_name in sorted(grouped.keys()):
        ent = grouped[st_name]
        pol_map = ent["pollutants"]
        present = sorted(pol_map.keys())
        missing = [p for p in STATION_EXPECTED_POLLUTANTS if p not in pol_map]
        age_hours = None
        freshness = "unknown"
        ts_ref = ent.get("latest_obs_ist") or ent.get("latest_fetched_utc")
        if ts_ref:
            try:
                parsed = datetime.fromisoformat(str(ts_ref).replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                age_hours = round(max(0.0, (now_utc - parsed.astimezone(timezone.utc)).total_seconds() / 3600.0), 1)
                freshness = "fresh" if age_hours <= 6 else ("aging" if age_hours <= 24 else "stale")
            except Exception:
                pass
        max_si = None
        dom_p = None
        for p, pv in pol_map.items():
            si = pv.get("sub_index_avg")
            if si is not None and (max_si is None or si > max_si):
                max_si = si
                dom_p = p
        stations_out.append({
            "station": ent["station"],
            "state": ent["state"],
            "source": ent["source"],
            "last_update_ist": ent["latest_obs_ist"],
            "age_hours": age_hours,
            "freshness_status": freshness,
            "pollutant_count": len(present),
            "present_pollutants": present,
            "missing_pollutants": missing,
            "snapshot_max_subindex": max_si,
            "dominant_pollutant_snapshot": dom_p,
            "measurements": pol_map,
        })

    # Freshest timestamp across city
    ts_list = [s["last_update_ist"] for s in stations_out if s["last_update_ist"]]
    latest_city_ts = max(ts_list) if ts_list else None
    stale_count = sum(1 for s in stations_out if s["freshness_status"] == "stale")
    return {
        **base,
        "available": True,
        "contributing_station_count": len(stations_out),
        "stale_station_count": stale_count,
        "latest_station_obs_ist": latest_city_ts,
        "stations": stations_out,
        "note": (
            f"{len(stations_out)} real CPCB/OGD station(s) cached for {city}"
            + (f" ({stale_count} stale >24h)." if stale_count else ".")
            + " Values show published rolling snapshot sub-indices & concentration estimates."
        ),
    }


def get_pollutant_explorer_data(
    city: str,
    current_instant: Optional[Dict[str, Any]],
    pollutant_forecasts: Optional[Dict[str, Any]],
    obs_timestamp: Optional[str],
    reliability_status: Optional[str],
    obs_source: Optional[str],
    days: int = 14,
) -> Dict[str, Any]:
    """Assemble detailed 6-pollutant explorer cards with genuine 14d archive trend + citations."""
    obs_map = (current_instant or {}).get("pollutants") or {}
    pred_map = (pollutant_forecasts or {}).get("concentrations") or {}
    sub_map = (pollutant_forecasts or {}).get("sub_indices") or {}
    status_map = (pollutant_forecasts or {}).get("forecast_status_by_pollutant") or {}

    items = []
    for pol in ("PM2.5", "PM10", "NO2", "SO2", "CO", "O3"):
        meta = POLLUTANT_EXPLORER_CATALOG[pol]
        obs_val = _clean_num(obs_map.get(pol), 2 if pol == "CO" else 1)
        pred_val = _clean_num(pred_map.get(pol), 2 if pol == "CO" else 1)
        si_val = _clean_num(sub_map.get(pol), 1)
        if si_val is None and obs_val is not None:
            raw_si = calc_cpcb_sub_index(pol, float(obs_val))
            si_val = round(float(raw_si), 1) if raw_si is not None else None
        fc_status = status_map.get(pol) or ("estimated_scaled_from_aqi" if pred_val is not None else "unavailable")
        trend = get_city_recent_pollutant_series(city, pol, days=days)
        items.append({
            **meta,
            "observed_concentration": obs_val,
            "observation_timestamp": obs_timestamp if obs_val is not None else None,
            "observation_source": obs_source if obs_val is not None else None,
            "sub_index": si_val,
            "sub_index_category": get_cpcb_category(si_val)["category"] if si_val is not None else None,
            "predicted_concentration": pred_val,
            "forecast_status": fc_status,
            "forecast_status_label": (
                "Independently predicted (residual ML)"
                if fc_status == "independently_predicted"
                else (
                    "Estimated (scaled from AQI — not independently validated)"
                    if fc_status == "estimated_scaled_from_aqi"
                    else "Unavailable"
                )
            ),
            "source_reliability": reliability_status or "unknown",
            "historical_trend_14d": trend,
            "historical_trend_source": "xkdr_cpcb_daily_v3.parquet (actual daily ground observations)",
        })

    return {
        "city": city,
        "count": len(items),
        "pollutants": items,
        "disclaimer": (
            "Health impacts summarize authoritative public-health guidance (CPCB, WHO 2021, US EPA, MoHFW/NPCCHH) — "
            "not individualized medical diagnoses. Historical trend strips use actual archive records only."
        ),
    }


def build_recommendation_explanation(unified: Dict[str, Any]) -> Dict[str, Any]:
    """
    Strictly separate:
      (A) ML Forecast Explanation (TreeSHAP / ensemble / conformal interval / parity)
      (B) Rule-Based Advisory Explanation (AQI band, dominant pollutant, activity, profile, thresholds, reliability)
    """
    adv = unified.get("advisory") or {}
    iv = unified.get("prediction_interval") or {}
    sh = unified.get("shap_explanation") or {}
    dq = unified.get("data_quality") or {}
    fa = unified.get("feature_availability") or {}
    pf = unified.get("pollutant_forecasts") or {}
    probs = unified.get("probabilities") or {}

    top_contribs = (sh.get("top_contributions") or [])[:5]
    return {
        "ml_forecast_explanation": {
            "kind": "Machine Learning Forecast",
            "model_version": unified.get("model_version") or "unavailable",
            "provenance": unified.get("provenance") or "unavailable",
            "forecast_horizon": unified.get("forecast_horizon") or "day_plus_1",
            "target_date": unified.get("target_date"),
            "issued_at_ist": unified.get("forecast_issued_at_ist"),
            "predicted_aqi": unified.get("predicted_aqi"),
            "high_risk_prob_pct": probs.get("high"),
            "interval_low": iv.get("low"),
            "interval_high": iv.get("high"),
            "nominal_coverage_pct": iv.get("coverage_pct", 80),
            "interval_note": (
                f"Split-conformal interval ({iv.get('coverage_pct', 80)}% nominal calibration coverage on 2024 data — "
                "NOT a guaranteed probability for any single day). Empirical coverage drops to ~59.5–61.7% in Severe (>300 AQI) episodes."
                if iv.get("low") is not None and iv.get("high") is not None
                else "Prediction interval unavailable."
            ),
            "feature_parity": {
                "present": fa.get("present_count"),
                "expected": fa.get("expected_count"),
                "coverage_pct": fa.get("coverage_pct"),
            },
            "shap_summary": sh.get("natural_language_summary") or "Local TreeSHAP attributions unavailable for this mode.",
            "top_shap_drivers": top_contribs,
        },
        "rule_based_advisory_explanation": {
            "kind": "Deterministic Public-Health Rule Engine",
            "recommendation": adv.get("recommendation"),
            "action_label": adv.get("action_label"),
            "aqi_severity_band": adv.get("aqi_severity_band") or adv.get("cpcb_category"),
            "dominant_pollutant": pf.get("predicted_dominant_pollutant") if adv.get("dominant_pollutant_known") else "Unconfirmed / insufficient breakdown",
            "activity": adv.get("activity"),
            "duration_minutes": adv.get("duration_minutes"),
            "intensity": adv.get("intensity"),
            "health_profile": adv.get("health_profile"),
            "vulnerability_note": adv.get("personalized_vulnerability"),
            "uncertainty_crosses_threshold": bool(adv.get("uncertainty_crosses_threshold")),
            "crossed_thresholds": adv.get("crossed_thresholds") or [],
            "source_reliability": adv.get("source_reliability") or dq.get("reliability_status"),
            "data_freshness": dq.get("freshness_status") or unified.get("data_freshness"),
            "reconciliation_note": adv.get("reconciliation_note"),
            "policy_basis": "CPCB NAQI thresholds + WHO (2021) + US EPA + MoHFW/NPCCHH deterministic policy rules (zero LLM generation).",
        },
    }


def csv_escape_cell(val: Any) -> str:
    """Protect exported CSV cells from spreadsheet formula injection (OWASP guidance)."""
    if val is None:
        return ""
    s = str(val)
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + s
    return s


def build_report_csv(report: Dict[str, Any]) -> str:
    """Generate clean structured CSV report with provenance, trends, advisory, and limitations."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["section", "field", "value", "unit_or_notes"])

    meta_rows = [
        ("summary", "city", report.get("city"), "City-level resolution only"),
        ("summary", "state", report.get("state"), ""),
        ("summary", "mode", report.get("mode"), "live or replay"),
        ("summary", "provenance", report.get("provenance"), ""),
        ("summary", "report_generated_ist", report.get("generated_at_ist"), ""),
        ("summary", "observation_cutoff_ist", report.get("observation_cutoff_ist"), ""),
        ("summary", "target_forecast_date", report.get("target_date"), ""),
        ("summary", "model_version", report.get("model_version"), "Frozen artifact"),
        ("summary", "current_observed_aqi", report.get("current_observed_aqi"), "CPCB NAQI 0-500"),
        ("summary", "current_category", (report.get("current_instant") or {}).get("category"), ""),
        ("summary", "predicted_tomorrow_aqi", report.get("predicted_aqi"), "CPCB NAQI 0-500"),
        ("summary", "predicted_category", (report.get("cpcb_category") or {}).get("category"), ""),
        ("summary", "expected_aqi_change", report.get("expected_aqi_change"), "Predicted minus current"),
        ("summary", "interval_low", (report.get("prediction_interval") or {}).get("low"), "Nominal conformal lower bound"),
        ("summary", "interval_high", (report.get("prediction_interval") or {}).get("high"), "Nominal conformal upper bound"),
        ("summary", "interval_coverage_pct", (report.get("prediction_interval") or {}).get("coverage_pct"), "Nominal calibration coverage, NOT guarantee"),
        ("summary", "data_source", report.get("data_source"), ""),
        ("summary", "data_freshness", report.get("data_freshness"), ""),
        ("summary", "data_reliability", report.get("data_reliability"), ""),
    ]
    for sec, fld, val, note in meta_rows:
        w.writerow([csv_escape_cell(sec), csv_escape_cell(fld), csv_escape_cell(val), csv_escape_cell(note)])

    adv = report.get("advisory") or {}
    for fld, val in [
        ("health_profile", adv.get("health_profile")),
        ("activity", adv.get("activity")),
        ("duration_minutes", adv.get("duration_minutes")),
        ("intensity", adv.get("intensity")),
        ("recommendation", adv.get("recommendation")),
        ("action_label", adv.get("action_label")),
        ("reason", adv.get("reason")),
        ("reconciliation_note", adv.get("reconciliation_note")),
        ("precautions", " | ".join(adv.get("precautions") or [])),
    ]:
        w.writerow(["advisory", csv_escape_cell(fld), csv_escape_cell(val), "Non-clinical guidance"])

    for p in report.get("pollutant_details") or []:
        w.writerow([
            "pollutant",
            csv_escape_cell(p.get("pollutant")),
            csv_escape_cell(p.get("observed_concentration")),
            csv_escape_cell(
                f"unit={p.get('unit')}; sub_index={p.get('sub_index')}; "
                f"tomorrow_est={p.get('predicted_concentration')}; status={p.get('forecast_status')}"
            ),
        ])

    for pt in report.get("historical_14d_aqi") or []:
        w.writerow([
            "historical_observed_14d",
            csv_escape_cell(pt.get("date")),
            csv_escape_cell(pt.get("aqi")),
            csv_escape_cell(f"category={pt.get('category')}; source=xkdr_cpcb_daily_v3.parquet"),
        ])

    for lim in report.get("limitations") or []:
        w.writerow(["scientific_limitation", "note", csv_escape_cell(lim), ""])

    return buf.getvalue()
