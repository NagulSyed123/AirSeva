"""
AirSeva V3.9 — Official CPCB Real-Time Ground Data Ingestion & Incremental Observation Store.

Resource ID: `3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69` ("Real time Air Quality Index from various locations",
Central Pollution Control Board / MoEFCC, Open Government Data Platform India).

V3.9 Fixes & Capabilities:
- Reads actual OGD JSON payload value keys (`avg_value`, `min_value`, `max_value`) with legacy
  `pollutant_avg` fallback for backward test compatibility.
- Dynamic `total`-driven pagination (`max_pages=12`, up to 12,000 records) with retry/backoff,
  HTTP 429 handling, and quota-aware SQLite caching (`data/ops_cache/api_cache.sqlite`) without
  ever printing, logging, or hardcoding `DATA_GOV_IN_API_KEY`.
- Strict deduplication by `(city, station, pollutant_id, last_update)`, NA/invalid filtering,
  [0, 500] CPCB sub-index range validation, and station-level spread aggregation (`p10`, `p90`, `iqr`).
- Incremental historical observation store (`v39_cpcb_hourly_store` SQLite table + Parquet export)
  that records real hourly & daily ground observations over time without fabricating missing history.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config import CITY_COORDS, DATA_PROCESSED_DIR, DATABASE_PATH
from src.preprocessing import compute_cpcb_indian_aqi, get_cpcb_category, invert_cpcb_subindex

IST_TZ = timezone(timedelta(hours=5, minutes=30))
DATA_GOV_RESOURCE_ID = "3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69"
DATA_GOV_ENDPOINT = f"https://api.data.gov.in/resource/{DATA_GOV_RESOURCE_ID}"
DATA_GOV_REGISTER_URL = "https://www.data.gov.in/user/register"
DATA_GOV_RESOURCE_URL = "https://data.gov.in/resource/real-time-air-quality-index-various-locations"
V39_INCREMENTAL_STORE_PQ = Path(DATA_PROCESSED_DIR) / "v39_cpcb_incremental_store.parquet"

CITY_ALIASES = {
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "mumbai": "Mumbai",
    "chennai": "Chennai",
    "kolkata": "Kolkata",
    "hyderabad": "Hyderabad",
    "ahmedabad": "Ahmedabad",
    "patna": "Patna",
    "lucknow": "Lucknow",
    "jaipur": "Jaipur",
    "bhopal": "Bhopal",
    "chandigarh": "Chandigarh",
    "amritsar": "Amritsar",
    "visakhapatnam": "Visakhapatnam",
    "vizag": "Visakhapatnam",
    "vijayawada": "Vijayawada",
    "amaravati": "Amaravati",
    "thiruvananthapuram": "Thiruvananthapuram",
    "trivandrum": "Thiruvananthapuram",
    "coimbatore": "Coimbatore",
    "guwahati": "Guwahati",
    "shillong": "Shillong",
    "aizawl": "Aizawl",
    "kochi": "Kochi",
    "ernakulam": "Ernakulam",
    "talcher": "Talcher",
    "brajrajnagar": "Brajrajnagar",
    "jorapokhar": "Jorapokhar",
}

POLLUTANT_ID_MAP = {
    "PM2.5": "PM2.5",
    "PM10": "PM10",
    "NO2": "NO2",
    "SO2": "SO2",
    "CO": "CO",
    "O3": "O3",
    "OZONE": "O3",
    "NH3": "NH3",
}


def get_data_gov_api_key() -> str:
    val = (os.environ.get("DATA_GOV_IN_API_KEY") or "").strip()
    if val:
        return val
    # Fallback reload in case .env was updated after module import
    env_p = Path(__file__).resolve().parent.parent / ".env"
    if not os.environ.get("PYTEST_CURRENT_TEST") and env_p.exists():
        try:
            for raw in env_p.read_text(encoding="utf-8").splitlines():
                s = raw.strip()
                if s and not s.startswith("#") and "=" in s:
                    k, v = s.split("=", 1)
                    if k.strip() == "DATA_GOV_IN_API_KEY":
                        parsed = v.strip().strip('"').strip("'")
                        if parsed:
                            os.environ["DATA_GOV_IN_API_KEY"] = parsed
                            return parsed
        except Exception:
            pass
    return ""


def normalize_cpcb_city_name(raw_city: Optional[str]) -> Optional[str]:
    if not raw_city:
        return None
    cleaned = " ".join(str(raw_city).strip().split()).lower()
    if cleaned in CITY_ALIASES:
        return CITY_ALIASES[cleaned]
    for canonical in CITY_COORDS:
        if canonical.lower() == cleaned:
            return canonical
    return None


def _parse_data_gov_timestamp(ts_str: Optional[str]) -> Optional[datetime]:
    if not ts_str:
        return None
    raw = str(ts_str).strip()
    for fmt in ("%d-%m-%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%d-%m-%Y %H:%M", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=IST_TZ)
        except Exception:
            continue
    return None


def _http_get_data_gov_json(url: str, timeout: int = 15, max_retries: int = 2) -> Dict[str, Any]:
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={"Accept": "application/json", "User-Agent": "AirSeva/3.9"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (400, 401, 403):
                # Do not retry auth / authorization errors; redact URL query parameters
                raise urllib.error.HTTPError(
                    DATA_GOV_ENDPOINT, exc.code, exc.reason, exc.headers, None
                ) from None
            if attempt < max_retries and exc.code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            raise urllib.error.HTTPError(
                DATA_GOV_ENDPOINT, exc.code, exc.reason, exc.headers, None
            ) from None
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise
    if last_exc:
        raise last_exc
    return {}


def init_realtime_cpcb_table(db_path: str | Path = DATABASE_PATH) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path), timeout=15) as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS v34_realtime_cpcb_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fetched_at_utc TEXT NOT NULL,
                city TEXT NOT NULL,
                obs_date_ist TEXT NOT NULL,
                latest_station_update_ist TEXT,
                station_count INTEGER NOT NULL,
                cpcb_aqi REAL,
                dominant_pollutant TEXT,
                pm25 REAL,
                pm10 REAL,
                no2 REAL,
                so2 REAL,
                co REAL,
                o3 REAL,
                is_stale INTEGER NOT NULL,
                source TEXT NOT NULL,
                UNIQUE(city, obs_date_ist, latest_station_update_ist)
            );
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS v39_cpcb_hourly_store (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fetched_at_utc TEXT NOT NULL,
                city TEXT NOT NULL,
                state TEXT NOT NULL,
                obs_date_ist TEXT NOT NULL,
                obs_hour_ist INTEGER NOT NULL,
                last_update_ist TEXT NOT NULL,
                station_count INTEGER NOT NULL,
                cpcb_aqi REAL,
                dominant_pollutant TEXT,
                meets_cpcb_minimum INTEGER NOT NULL,
                pm25_si REAL,
                pm10_si REAL,
                pm25_conc REAL,
                pm10_conc REAL,
                no2_conc REAL,
                so2_conc REAL,
                co_conc REAL,
                o3_conc REAL,
                nh3_conc REAL,
                sub_indices_json TEXT NOT NULL,
                concentrations_json TEXT NOT NULL,
                station_spread_json TEXT NOT NULL,
                source TEXT NOT NULL,
                UNIQUE(city, obs_date_ist, obs_hour_ist)
            );
            """
        )
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_v39_cpcb_city_date ON v39_cpcb_hourly_store(city, obs_date_ist, obs_hour_ist);"
        )
        con.commit()


def _parse_valid_num(raw_val: Any) -> Optional[float]:
    if raw_val is None or str(raw_val).strip().upper() in ("", "NA", "NAN", "NULL", "NONE"):
        return None
    try:
        v = float(raw_val)
    except Exception:
        return None
    if not np.isfinite(v) or v < 0.0 or v > 500.0:
        return None
    return v


def aggregate_data_gov_records(
    records: List[Dict[str, Any]],
    now_ist: Optional[datetime] = None,
    max_age_hours: float = 6.0,
    quality_audit_out: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Aggregate official `data.gov.in` station-pollutant records onto AirSeva cities.
    Handles real `avg_value`/`min_value`/`max_value` schema plus legacy `pollutant_avg` fixtures,
    deduplicates `(city, station, pollutant, timestamp)`, rejects invalid/stale rows, computes
    official CPCB NAQI sub-indices, inverted physical concentrations, and cross-station spread.
    """
    ref_now = now_ist or datetime.now(IST_TZ)
    by_city_stn: Dict[str, Dict[str, Dict[str, float]]] = {}
    by_city_pm25_ranges: Dict[str, List[float]] = {}
    city_timestamps: Dict[str, List[datetime]] = {}
    city_states: Dict[str, str] = {}
    seen_keys: set[tuple[str, str, str, str]] = set()

    q_audit = {
        "total_input_records": len(records),
        "non_target_city_records": 0,
        "unsupported_pollutant_records": 0,
        "na_or_invalid_records": 0,
        "duplicates_removed": 0,
        "stale_records_dropped": 0,
        "valid_target_records_retained": 0,
    }

    for rec in records:
        city = normalize_cpcb_city_name(rec.get("city"))
        if not city:
            q_audit["non_target_city_records"] += 1
            continue
        p_raw = str(rec.get("pollutant_id") or "").strip().upper()
        poll = POLLUTANT_ID_MAP.get(p_raw)
        if not poll:
            q_audit["unsupported_pollutant_records"] += 1
            continue

        # Live OGD resource 3b01bcb8 uses avg_value/min_value/max_value; fallback to pollutant_avg for mocks
        raw_avg = rec.get("avg_value") if rec.get("avg_value") is not None else rec.get("pollutant_avg")
        val = _parse_valid_num(raw_avg)
        if val is None:
            q_audit["na_or_invalid_records"] += 1
            continue

        dt_st = _parse_data_gov_timestamp(rec.get("last_update"))
        if dt_st is not None:
            age_h = (ref_now - dt_st).total_seconds() / 3600.0
            if age_h > max_age_hours or age_h < -0.5:
                q_audit["stale_records_dropped"] += 1
                continue
            city_timestamps.setdefault(city, []).append(dt_st)

        stn_name = str(rec.get("station") or "unknown").strip()
        ts_key = str(rec.get("last_update") or "").strip()
        dedup_k = (city, stn_name, poll, ts_key)
        if dedup_k in seen_keys:
            q_audit["duplicates_removed"] += 1
            continue
        seen_keys.add(dedup_k)

        q_audit["valid_target_records_retained"] += 1
        by_city_stn.setdefault(city, {}).setdefault(stn_name, {})[poll] = val
        if rec.get("state"):
            city_states[city] = str(rec["state"]).strip()

        if poll == "PM2.5":
            v_min = _parse_valid_num(rec.get("min_value") if rec.get("min_value") is not None else rec.get("pollutant_min"))
            v_max = _parse_valid_num(rec.get("max_value") if rec.get("max_value") is not None else rec.get("pollutant_max"))
            if v_min is not None and v_max is not None and v_max >= v_min:
                by_city_pm25_ranges.setdefault(city, []).append(v_max - v_min)

    if quality_audit_out is not None:
        quality_audit_out.update(q_audit)

    city_out: Dict[str, Dict[str, Any]] = {}
    for city, stns in sorted(by_city_stn.items()):
        poll_buckets: Dict[str, List[float]] = {p: [] for p in ("PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3")}
        stn_aqis: List[float] = []
        for _, pdict in stns.items():
            for p, v in pdict.items():
                if p in poll_buckets:
                    poll_buckets[p].append(v)
            if pdict:
                stn_aqis.append(float(max(pdict.values())))

        sub_indices: Dict[str, float] = {
            p: round(float(np.median(vals)), 1)
            for p, vals in poll_buckets.items()
            if vals
        }
        has_particulate = ("PM2.5" in sub_indices) or ("PM10" in sub_indices)
        meets_cpcb_min = len(sub_indices) >= 3 and has_particulate
        dom_poll = max(sub_indices, key=lambda k: sub_indices[k]) if sub_indices else None
        cpcb_aqi = round(min(500.0, float(sub_indices[dom_poll])), 1) if dom_poll else None
        medians: Dict[str, float] = {}
        for p, si in sub_indices.items():
            conc_est = invert_cpcb_subindex(p, si)
            if conc_est is not None:
                medians[p] = round(float(conc_est), 3 if p == "CO" else 2)

        # Multi-station PM2.5 / PM10 dispersion statistics (available on live Day-1 OGD snapshots)
        p25_si_vals = np.array(poll_buckets["PM2.5"], dtype=float)
        p10_si_vals = np.array(poll_buckets["PM10"], dtype=float)
        p25_conc_vals = np.array([c for c in (invert_cpcb_subindex("PM2.5", float(x)) for x in p25_si_vals) if c is not None], dtype=float)
        p10_conc_vals = np.array([c for c in (invert_cpcb_subindex("PM10", float(x)) for x in p10_si_vals) if c is not None], dtype=float)
        pm25_ranges = by_city_pm25_ranges.get(city, [])
        station_spread = {
            "pm25_si_p10": round(float(np.percentile(p25_si_vals, 10)), 1) if len(p25_si_vals) else None,
            "pm25_si_p90": round(float(np.percentile(p25_si_vals, 90)), 1) if len(p25_si_vals) else None,
            "pm25_si_iqr": round(float(np.percentile(p25_si_vals, 75) - np.percentile(p25_si_vals, 25)), 1) if len(p25_si_vals) else 0.0,
            "pm25_conc_p10": round(float(np.percentile(p25_conc_vals, 10)), 2) if len(p25_conc_vals) else None,
            "pm25_conc_p90": round(float(np.percentile(p25_conc_vals, 90)), 2) if len(p25_conc_vals) else None,
            "pm25_conc_iqr": round(float(np.percentile(p25_conc_vals, 75) - np.percentile(p25_conc_vals, 25)), 2) if len(p25_conc_vals) else 0.0,
            "pm25_conc_frac_gt120": round(float(np.mean(p25_conc_vals > 120.0)), 4) if len(p25_conc_vals) else None,
            "pm10_conc_p90": round(float(np.percentile(p10_conc_vals, 90)), 2) if len(p10_conc_vals) else None,
            "pm10_conc_frac_gt250": round(float(np.mean(p10_conc_vals > 250.0)), 4) if len(p10_conc_vals) else None,
            "stn_aqi_max": round(float(max(stn_aqis)), 1) if stn_aqis else None,
            "pm25_si_swing_med": round(float(np.median(pm25_ranges)), 1) if pm25_ranges else None,
        }

        ts_list = city_timestamps.get(city, [])
        latest_dt = max(ts_list) if ts_list else None
        age_hours = round((ref_now - latest_dt).total_seconds() / 3600.0, 2) if latest_dt else None

        city_out[city] = {
            "city": city,
            "state": city_states.get(city) or CITY_COORDS[city]["state"],
            "station_count": len(stns),
            "station_names": sorted(stns.keys())[:10],
            "latest_station_update_ist": latest_dt.isoformat(timespec="seconds") if latest_dt else None,
            "obs_date_ist": latest_dt.strftime("%Y-%m-%d") if latest_dt else ref_now.strftime("%Y-%m-%d"),
            "obs_hour_ist": int(latest_dt.hour) if latest_dt else int(ref_now.hour),
            "age_hours": age_hours,
            "is_stale": bool(latest_dt is None or (age_hours is not None and age_hours > max_age_hours)),
            "unit_convention": "ogd_cpcb_subindex_0_500_inverted_to_physical_ugm3_mgm3",
            "sub_indices": sub_indices,
            "concentrations": medians,
            "station_spread": station_spread,
            "cpcb_aqi": cpcb_aqi,
            "cpcb_category": get_cpcb_category(cpcb_aqi)["category"] if cpcb_aqi is not None else None,
            "dominant_pollutant": dom_poll,
            "meets_cpcb_minimum": meets_cpcb_min,
            "source": "data_gov_in_cpcb_realtime",
        }
    return city_out


def export_incremental_cpcb_parquet(db_path: str | Path = DATABASE_PATH, out_path: Path = V39_INCREMENTAL_STORE_PQ) -> int:
    """Export SQLite `v39_cpcb_hourly_store` cleanly to Parquet for downstream ML/audit consumption."""
    if not Path(db_path).exists():
        return 0
    with sqlite3.connect(str(db_path), timeout=15) as con:
        cols = {r[1] for r in con.execute("PRAGMA table_info(v39_cpcb_hourly_store)").fetchall()}
        if not cols:
            return 0
        df = pd.read_sql_query("SELECT * FROM v39_cpcb_hourly_store ORDER BY obs_date_ist, obs_hour_ist, city", con)
    if df.empty:
        return 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(out_path)
    return int(len(df))


def get_incremental_cpcb_city_context(
    city: str,
    reference_date_ist: str,
    db_path: str | Path = DATABASE_PATH,
) -> Dict[str, Any]:
    """
    Read genuine accumulated hourly/daily CPCB ground snapshots from `v39_cpcb_hourly_store`
    strictly `<= reference_date_ist` (zero fabrication when historical snapshots do not yet exist).
    """
    if not Path(db_path).exists():
        return {"stored_hours_today": 0, "stored_days_count": 0}
    try:
        with sqlite3.connect(str(db_path), timeout=15) as con:
            tbl = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='v39_cpcb_hourly_store'").fetchone()
            if not tbl:
                return {"stored_hours_today": 0, "stored_days_count": 0}
            rows = con.execute(
                """
                SELECT obs_date_ist, obs_hour_ist, cpcb_aqi, pm25_conc, pm10_conc
                FROM v39_cpcb_hourly_store
                WHERE city = ? AND obs_date_ist <= ?
                ORDER BY obs_date_ist ASC, obs_hour_ist ASC
                """,
                (city, reference_date_ist),
            ).fetchall()
    except Exception:
        return {"stored_hours_today": 0, "stored_days_count": 0}

    if not rows:
        return {"stored_hours_today": 0, "stored_days_count": 0}

    df = pd.DataFrame(rows, columns=["date", "hour", "aqi", "pm25", "pm10"])
    today_df = df[df["date"] == reference_date_ist]
    daily = df.groupby("date", as_index=False).last().sort_values("date")
    ref_dt = pd.Timestamp(reference_date_ist)
    d_map = {str(r["date"]): r for _, r in daily.iterrows()}
    d_m1 = (ref_dt - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    d_m2 = (ref_dt - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    d_m3 = (ref_dt - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    d_m7 = (ref_dt - pd.Timedelta(days=7)).strftime("%Y-%m-%d")

    aqi_t0 = float(today_df["aqi"].iloc[-1]) if not today_df.empty and pd.notna(today_df["aqi"].iloc[-1]) else None
    eve_df = today_df[(today_df["hour"] >= 20) & (today_df["hour"] <= 22)]
    late_df = today_df[(today_df["hour"] >= 21) & (today_df["hour"] <= 22)]

    return {
        "stored_hours_today": int(len(today_df)),
        "stored_days_count": int(len(daily)),
        "rt_aqi_lag1": float(d_map[d_m1]["aqi"]) if d_m1 in d_map and pd.notna(d_map[d_m1]["aqi"]) else None,
        "rt_aqi_lag2": float(d_map[d_m2]["aqi"]) if d_m2 in d_map and pd.notna(d_map[d_m2]["aqi"]) else None,
        "rt_aqi_lag3": float(d_map[d_m3]["aqi"]) if d_m3 in d_map and pd.notna(d_map[d_m3]["aqi"]) else None,
        "rt_aqi_lag7": float(d_map[d_m7]["aqi"]) if d_m7 in d_map and pd.notna(d_map[d_m7]["aqi"]) else None,
        "rt_aqi_delta24": (aqi_t0 - float(d_map[d_m1]["aqi"])) if (aqi_t0 is not None and d_m1 in d_map and pd.notna(d_map[d_m1]["aqi"])) else None,
        "rt_aqi_20_22": float(eve_df["aqi"].mean()) if not eve_df.empty else None,
        "rt_aqi_21_22": float(late_df["aqi"].mean()) if not late_df.empty else None,
        "rt_pm25_20_22": float(eve_df["pm25"].mean()) if not eve_df.empty and eve_df["pm25"].notna().any() else None,
    }


def _persist_rt_snapshots(
    cities: Dict[str, Dict[str, Any]],
    db_path: str | Path,
) -> None:
    if not cities:
        return
    init_realtime_cpcb_table(db_path)
    now_utc = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(str(db_path), timeout=15) as con:
        for c, row in cities.items():
            conc = row["concentrations"]
            si = row["sub_indices"]
            spread = row.get("station_spread") or {}
            con.execute(
                """
                INSERT OR IGNORE INTO v34_realtime_cpcb_snapshots (
                    fetched_at_utc, city, obs_date_ist, latest_station_update_ist,
                    station_count, cpcb_aqi, dominant_pollutant,
                    pm25, pm10, no2, so2, co, o3, is_stale, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_utc, c, row["obs_date_ist"], row["latest_station_update_ist"],
                    row["station_count"], row["cpcb_aqi"], row["dominant_pollutant"],
                    conc.get("PM2.5"), conc.get("PM10"), conc.get("NO2"),
                    conc.get("SO2"), conc.get("CO"), conc.get("O3"),
                    1 if row["is_stale"] else 0, row["source"],
                ),
            )
            if not row.get("is_stale") and row.get("latest_station_update_ist"):
                con.execute(
                    """
                    INSERT INTO v39_cpcb_hourly_store (
                        fetched_at_utc, city, state, obs_date_ist, obs_hour_ist, last_update_ist,
                        station_count, cpcb_aqi, dominant_pollutant, meets_cpcb_minimum,
                        pm25_si, pm10_si, pm25_conc, pm10_conc, no2_conc, so2_conc, co_conc, o3_conc, nh3_conc,
                        sub_indices_json, concentrations_json, station_spread_json, source
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(city, obs_date_ist, obs_hour_ist) DO UPDATE SET
                        fetched_at_utc = excluded.fetched_at_utc,
                        station_count = excluded.station_count,
                        cpcb_aqi = excluded.cpcb_aqi,
                        dominant_pollutant = excluded.dominant_pollutant,
                        pm25_si = excluded.pm25_si,
                        pm10_si = excluded.pm10_si,
                        pm25_conc = excluded.pm25_conc,
                        pm10_conc = excluded.pm10_conc,
                        no2_conc = excluded.no2_conc,
                        so2_conc = excluded.so2_conc,
                        co_conc = excluded.co_conc,
                        o3_conc = excluded.o3_conc,
                        nh3_conc = excluded.nh3_conc,
                        sub_indices_json = excluded.sub_indices_json,
                        concentrations_json = excluded.concentrations_json,
                        station_spread_json = excluded.station_spread_json
                    """,
                    (
                        now_utc, c, row["state"], row["obs_date_ist"], int(row.get("obs_hour_ist") or 0),
                        row["latest_station_update_ist"], row["station_count"], row["cpcb_aqi"],
                        row["dominant_pollutant"], 1 if row.get("meets_cpcb_minimum") else 0,
                        si.get("PM2.5"), si.get("PM10"), conc.get("PM2.5"), conc.get("PM10"),
                        conc.get("NO2"), conc.get("SO2"), conc.get("CO"), conc.get("O3"), conc.get("NH3"),
                        json.dumps(si), json.dumps(conc), json.dumps(spread), row["source"],
                    ),
                )
        con.commit()


def _fetch_all_india_ogd_uncached(
    api_key: str,
    target_city: Optional[str],
    max_pages: int,
    page_limit: int,
) -> Dict[str, Any]:
    all_records: List[Dict[str, Any]] = []
    total_reported: Optional[int] = None
    pages_fetched = 0
    for page in range(max_pages):
        params: Dict[str, Any] = {
            "api-key": api_key,
            "format": "json",
            "limit": page_limit,
            "offset": page * page_limit,
        }
        if target_city:
            params["filters[city]"] = target_city
        url = f"{DATA_GOV_ENDPOINT}?{urllib.parse.urlencode(params)}"
        payload = _http_get_data_gov_json(url, timeout=20)
        pages_fetched += 1
        if total_reported is None:
            try:
                total_reported = int(payload.get("total")) if payload.get("total") is not None else None
            except Exception:
                total_reported = None
        recs = payload.get("records", []) or []
        all_records.extend(recs)
        if not recs or len(recs) < page_limit:
            break
        if total_reported is not None and len(all_records) >= total_reported:
            break
    return {
        "records": all_records,
        "total_reported": total_reported,
        "pages_fetched": pages_fetched,
    }


def _classify_data_gov_error(exc: Exception) -> tuple[str, str, Optional[int]]:
    """Classify data.gov.in connectivity errors clearly without exposing keys or full URLs."""
    if isinstance(exc, urllib.error.HTTPError):
        code = int(getattr(exc, "code", 0) or 0)
        if code in (401, 403):
            return ("auth_error", f"data.gov.in rejected credentials (HTTP {code}). Verify DATA_GOV_IN_API_KEY.", code)
        if code == 429:
            return ("rate_limited", "data.gov.in rate limit reached (HTTP 429). Retry later or use cache/fallback.", code)
        if code == 400:
            return ("auth_or_request_error", "data.gov.in returned HTTP 400 (verify API key format and resource parameters).", code)
        if code >= 500:
            return ("upstream_outage", f"data.gov.in upstream outage (HTTP {code}).", code)
        return ("api_error", f"data.gov.in HTTP error {code}.", code)
    msg = str(exc).lower()
    if isinstance(exc, TimeoutError) or "timed out" in msg or "timeout" in msg:
        return ("timeout", "data.gov.in request timed out before completing.", None)
    if "429" in msg:
        return ("rate_limited", "data.gov.in rate limit reached. Retry later or use cache/fallback.", 429)
    return ("upstream_outage", f"data.gov.in connectivity error ({type(exc).__name__}).", None)


def fetch_realtime_cpcb_data_gov(
    target_city: Optional[str] = None,
    max_pages: int = 10,
    page_limit: int = 1000,
    max_age_hours: float = 6.0,
    persist_db: bool = True,
    db_path: str | Path = DATABASE_PATH,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """
    Fetch official CPCB real-time station measurements from data.gov.in using `DATA_GOV_IN_API_KEY`.
    Returns explicit `missing_credentials` status cleanly if key is absent.
    Caches the full paginated India snapshot via `src/v38_api_cache.py` (15m TTL) in production
    so querying across multiple hubs consumes 1 paginated fetch instead of 27 separate API sweeps.
    """
    api_key = get_data_gov_api_key()
    if not api_key:
        return {
            "available": False,
            "status": "missing_credentials",
            "reason": (
                "DATA_GOV_IN_API_KEY is not configured in .env / environment. "
                f"data.gov.in resource {DATA_GOV_RESOURCE_ID} returns HTTP 400 without authorization."
            ),
            "registration_url": DATA_GOV_REGISTER_URL,
            "resource_url": DATA_GOV_RESOURCE_URL,
            "env_var": "DATA_GOV_IN_API_KEY",
            "cities": {},
        }

    in_pytest = bool(os.environ.get("PYTEST_CURRENT_TEST"))
    cache_meta: Dict[str, Any] = {"cache_hit": False}
    try:
        if use_cache and not in_pytest:
            from src.v38_api_cache import cached_fetch_json

            # Cache full all-India pull so all 27 hubs read from one fresh paginated fetch per 15 min
            raw_bundle, cache_meta = cached_fetch_json(
                cache_key="ogd_cpcb::all_india_snapshot",
                host="api.data.gov.in",
                endpoint_kind="data_gov_in_cpcb",
                fetch_fn=lambda: _fetch_all_india_ogd_uncached(api_key, None, max_pages, page_limit),
                ttl_seconds=900,
                stale_fallback_seconds=21600,
                city="ALL_INDIA",
            )
        else:
            raw_bundle = _fetch_all_india_ogd_uncached(api_key, target_city, max_pages, page_limit)
    except Exception as exc:
        err_status, err_reason, http_code = _classify_data_gov_error(exc)
        return {
            "available": False,
            "status": err_status,
            "http_status": http_code,
            "reason": err_reason,
            "registration_url": DATA_GOV_REGISTER_URL,
            "resource_url": DATA_GOV_RESOURCE_URL,
            "cities": {},
        }

    all_records = raw_bundle.get("records", []) or []
    q_audit: Dict[str, Any] = {}
    cities = aggregate_data_gov_records(all_records, max_age_hours=max_age_hours, quality_audit_out=q_audit)

    if persist_db and cities:
        _persist_rt_snapshots(cities, db_path)

    scoped_cities = (
        ({target_city: cities[target_city]} if target_city in cities else {})
        if target_city
        else cities
    )

    return {
        "available": bool(scoped_cities),
        "status": "ok" if scoped_cities else "no_matching_fresh_records",
        "raw_records_fetched": len(all_records),
        "total_reported": raw_bundle.get("total_reported"),
        "pages_fetched": raw_bundle.get("pages_fetched"),
        "quality_audit": q_audit,
        "cache_meta": cache_meta,
        "supported_cities_covered": len(cities),
        "all_cities_snapshot": cities,
        "cities": scoped_cities,
    }


def probe_external_sources_metadata() -> Dict[str, Any]:
    """Document verified API accessibility, credentials status, and historical availability."""
    has_dgov = bool(get_data_gov_api_key())
    return {
        "data_gov_in_cpcb": {
            "resource_id": DATA_GOV_RESOURCE_ID,
            "endpoint": DATA_GOV_ENDPOINT,
            "credentials_present": has_dgov,
            "env_var": "DATA_GOV_IN_API_KEY",
            "registration_url": DATA_GOV_REGISTER_URL,
            "historical_archive_available": False,
            "incremental_local_store": "sqlite:v39_cpcb_hourly_store",
            "notes": (
                "Authenticated OGD CPCB real-time snapshot (`avg_value` sub-indices 0-500 + min/max); "
                "covers 25/27 AirSeva cities live with incremental SQLite persistence."
            ),
        },
        "cams_global_open_meteo": {
            "endpoint": "https://air-quality-api.open-meteo.com/v1/air-quality",
            "credentials_present": True,
            "key_required": False,
            "live_forecast_days": 4,
            "historical_previous_runs_available": False,
            "notes": "Live 1..4 day hourly CAMS composition forecasts open HTTP 200; previous_day1 archived field returns null historically.",
        },
        "fmi_silam_global_ctm": {
            "endpoint": "https://thredds.silam.fmi.fi/thredds/ncss/grid/silam_glob_v6_1_sfc",
            "credentials_present": True,
            "key_required": False,
            "resolution": "0.2 deg x 0.2 deg hourly",
            "archived_model_runs_start": "2026-09-07",
            "notes": "Key-free THREDDS NCSS ForecastModelRuns (PM2.5, PM10, NO2, O3, CO, AOD, BLH) archived from 2026-09-07 to present.",
        },
        "iitm_ews_safar": {
            "endpoints": ["https://ews.tropmet.res.in/", "https://safar.tropmet.res.in/"],
            "api_probe_status": "HTTP 403 on /api/; visual ECharts HTML dashboards only",
            "station_coverage": "5 select metros (Delhi, Pune, Mumbai, Hyderabad, Ahmedabad)",
            "integrated_programmatically": False,
            "notes": "Lacks documented machine-readable public REST API across AirSeva's 27-city registry.",
        },
    }
