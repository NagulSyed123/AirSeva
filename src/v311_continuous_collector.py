"""
AirSeva V3.11 — Continuous Automated Hourly Real-Time CPCB + CTM Forecast Collector
& Genuine 1-Day / 3-Day / 7-Day Pollution Trend Engine.

Zero Fabrication Guarantees:
- Never invents missing station readings, missing lags, or fake 24h daily actuals from 1 snapshot.
- Persists raw authenticated `data.gov.in` OGD CPCB station observations (`v311_cpcb_station_obs`)
  alongside aggregated city-hour rows (`v39_cpcb_hourly_store`) and exports Parquet snapshots.
- Archives live Open-Meteo `NWP t+1`, `CAMS t+1`, and `FMI SILAM 00Z t+1` forecasts into
  `v311_ctm_forecast_archive` BEFORE rolling windows expire, building AirSeva's own
  zero-leakage multi-year chemical-transport forecast archive starting 2026-12-19.
- Computes genuine `1d`, `3d`, `7d` ground trends strictly from observed rows (`>=16h` daily
  completeness flagged separately from partial-day snapshots).
- Reconciles pending prospective `v3_predictions` (`is_backtest=0`) ONLY when `>=16` unique
  observed IST hours exist for that `(city, obs_date_ist)` in `v39_cpcb_hourly_store`.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CITY_COORDS, DATABASE_PATH  # noqa: E402
from src.v34_cpcb_realtime import (  # noqa: E402
    POLLUTANT_ID_MAP,
    _parse_data_gov_timestamp,
    _parse_valid_num,
    export_incremental_cpcb_parquet,
    fetch_realtime_cpcb_data_gov,
    get_data_gov_api_key,
    init_realtime_cpcb_table,
    invert_cpcb_subindex,
    normalize_cpcb_city_name,
)
from src.v34_ctm_fetcher import extract_live_cams_future_forecasts, fetch_silam_point_forecast  # noqa: E402
from src.v3_monitoring import V3VerificationMonitor  # noqa: E402
from src.weather_fetcher import _http_get_json  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

IST_TZ = ZoneInfo("Asia/Kolkata")
COLLECTOR_RUNTIME_DB = Path.home() / "Library" / "Application Support" / "AirSevaCollector" / "AirSeva" / "database" / "airseva.db"
V311_STATION_PQ = DATA_PROCESSED_DIR / "v311_cpcb_station_obs.parquet"
V311_CTM_ARCHIVE_PQ = DATA_PROCESSED_DIR / "v311_ctm_forecast_archive.parquet"
V311_TRENDS_PQ = DATA_PROCESSED_DIR / "v311_cpcb_genuine_trends.parquet"
V311_COLLECTION_LOG_PQ = DATA_PROCESSED_DIR / "v311_collector_runs.parquet"

DEFAULT_KEY_HUBS: List[str] = [
    "Delhi", "Gurugram", "Patna", "Mumbai", "Bengaluru", "Kolkata",
    "Chennai", "Hyderabad", "Ahmedabad", "Jaipur", "Lucknow", "Chandigarh",
    "Talcher", "Guwahati", "Bhopal", "Amritsar", "Visakhapatnam",
    "Vijayawada", "Thiruvananthapuram",
]


def init_v311_tables(db_path: str | Path = DATABASE_PATH) -> None:
    """Create continuous collection tables cleanly without touching existing tables."""
    init_realtime_cpcb_table(db_path)
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path), timeout=15) as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS v311_cpcb_station_obs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fetched_at_utc TEXT NOT NULL,
                city TEXT NOT NULL,
                state TEXT NOT NULL,
                station TEXT NOT NULL,
                pollutant TEXT NOT NULL,
                obs_date_ist TEXT NOT NULL,
                obs_hour_ist INTEGER NOT NULL,
                last_update_ist TEXT NOT NULL,
                avg_subindex REAL NOT NULL,
                min_subindex REAL,
                max_subindex REAL,
                conc_estimate REAL,
                source TEXT NOT NULL,
                UNIQUE(city, station, pollutant, obs_date_ist, obs_hour_ist)
            );
            """
        )
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_v311_stn_city_date ON v311_cpcb_station_obs(city, obs_date_ist, obs_hour_ist);"
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS v311_ctm_forecast_archive (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                captured_at_utc TEXT NOT NULL,
                issue_date_ist TEXT NOT NULL,
                target_date_ist TEXT NOT NULL,
                city TEXT NOT NULL,
                source TEXT NOT NULL,
                model_run_tag TEXT NOT NULL,
                pred_aqi REAL,
                pm25 REAL,
                pm10 REAL,
                no2 REAL,
                o3 REAL,
                co REAL,
                dust REAL,
                aod REAL,
                blh REAL,
                ws_mean REAL,
                ws_12_17 REAL,
                ws_18_23 REAL,
                temp_mean REAL,
                rh_mean REAL,
                precip_sum REAL,
                payload_json TEXT,
                UNIQUE(issue_date_ist, target_date_ist, city, source)
            );
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS v311_collector_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_at_utc TEXT NOT NULL,
                run_date_ist TEXT NOT NULL,
                run_hour_ist INTEGER NOT NULL,
                ogd_status TEXT NOT NULL,
                ogd_total_reported INTEGER,
                ogd_cities_covered INTEGER NOT NULL,
                station_rows_upserted INTEGER NOT NULL,
                ctm_rows_upserted INTEGER NOT NULL,
                reconciled_predictions INTEGER NOT NULL,
                notes TEXT
            );
            """
        )
        con.commit()


def persist_raw_station_observations(
    raw_records: Sequence[Dict[str, Any]],
    db_path: str | Path = DATABASE_PATH,
    now_ist: Optional[datetime] = None,
    max_age_hours: float = 6.0,
) -> int:
    """Persist individual station-pollutant OGD readings cleanly (deduplicated, unit-tagged)."""
    init_v311_tables(db_path)
    ref_now = now_ist or datetime.now(IST_TZ)
    fetched_utc = datetime.now(timezone.utc).isoformat()
    rows_to_insert: List[tuple] = []
    for rec in raw_records:
        city = normalize_cpcb_city_name(rec.get("city"))
        if not city:
            continue
        poll = POLLUTANT_ID_MAP.get(str(rec.get("pollutant_id") or "").strip().upper())
        if not poll:
            continue
        raw_avg = rec.get("avg_value") if rec.get("avg_value") is not None else rec.get("pollutant_avg")
        avg_si = _parse_valid_num(raw_avg)
        if avg_si is None:
            continue
        dt_st = _parse_data_gov_timestamp(rec.get("last_update"))
        if dt_st is not None:
            age_h = (ref_now - dt_st).total_seconds() / 3600.0
            if age_h > max_age_hours or age_h < -0.5:
                continue
        else:
            dt_st = ref_now
        min_si = _parse_valid_num(rec.get("min_value") if rec.get("min_value") is not None else rec.get("pollutant_min"))
        max_si = _parse_valid_num(rec.get("max_value") if rec.get("max_value") is not None else rec.get("pollutant_max"))
        conc_est = invert_cpcb_subindex(poll, avg_si)
        rows_to_insert.append((
            fetched_utc,
            city,
            str(rec.get("state") or CITY_COORDS[city]["state"]).strip(),
            str(rec.get("station") or "unknown").strip(),
            poll,
            dt_st.strftime("%Y-%m-%d"),
            int(dt_st.hour),
            dt_st.isoformat(timespec="seconds"),
            round(float(avg_si), 2),
            round(float(min_si), 2) if min_si is not None else None,
            round(float(max_si), 2) if max_si is not None else None,
            round(float(conc_est), 3 if poll == "CO" else 2) if conc_est is not None else None,
            "data_gov_in_cpcb_realtime",
        ))
    if not rows_to_insert:
        return 0
    with sqlite3.connect(str(db_path), timeout=15) as con:
        con.executemany(
            """
            INSERT INTO v311_cpcb_station_obs (
                fetched_at_utc, city, state, station, pollutant,
                obs_date_ist, obs_hour_ist, last_update_ist,
                avg_subindex, min_subindex, max_subindex, conc_estimate, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(city, station, pollutant, obs_date_ist, obs_hour_ist) DO UPDATE SET
                fetched_at_utc=excluded.fetched_at_utc,
                avg_subindex=excluded.avg_subindex,
                min_subindex=excluded.min_subindex,
                max_subindex=excluded.max_subindex,
                conc_estimate=excluded.conc_estimate,
                last_update_ist=excluded.last_update_ist
            """,
            rows_to_insert,
        )
        con.commit()
    return len(rows_to_insert)


def archive_live_nwp_cams_silam_forecasts(
    cities: Sequence[str] = DEFAULT_KEY_HUBS,
    db_path: str | Path = DATABASE_PATH,
    include_silam: bool = True,
    now_ist: Optional[datetime] = None,
) -> int:
    """Capture live t+1 Open-Meteo NWP + CAMS (+ optional FMI SILAM 00Z) forecast runs for future zero-leakage training."""
    init_v311_tables(db_path)
    ref_now = now_ist or datetime.now(IST_TZ)
    issue_d = ref_now.strftime("%Y-%m-%d")
    target_d = (ref_now + timedelta(days=1)).strftime("%Y-%m-%d")
    silam_run_d = (ref_now - timedelta(days=1)).strftime("%Y-%m-%d")
    cap_utc = datetime.now(timezone.utc).isoformat()
    inserts: List[tuple] = []

    for city in cities:
        if city not in CITY_COORDS:
            continue
        lat = CITY_COORDS[city]["lat"]
        lon = CITY_COORDS[city]["lon"]

        # 1. Open-Meteo CAMS live t+1 forecast
        try:
            u_aq = (
                f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={lat}&longitude={lon}"
                f"&hourly=pm2_5,pm10,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone,dust,aerosol_optical_depth"
                f"&past_days=0&forecast_days=3&timezone=Asia%2FKolkata"
            )
            aq_j = _http_get_json(u_aq, timeout=10)
            fc_map = extract_live_cams_future_forecasts(aq_j, ref_now)
            c_t1 = fc_map.get(target_d)
            if c_t1:
                inserts.append((
                    cap_utc, issue_d, target_d, city, "open_meteo_cams_fc", f"live_{issue_d}_{ref_now.hour:02d}h_ist",
                    c_t1.get("fc_cams_AQI"), c_t1.get("fc_cams_PM2.5"), c_t1.get("fc_cams_PM10"),
                    c_t1.get("fc_cams_NO2"), c_t1.get("fc_cams_O3"), c_t1.get("fc_cams_CO"),
                    c_t1.get("fc_cams_dust"), c_t1.get("fc_cams_aod"), None,
                    None, None, None, None, None, None,
                    json.dumps(c_t1),
                ))
        except Exception:
            pass

        # 2. Open-Meteo NWP live t+1 forecast (including sub-day 12-17h & 18-23h wind collapse!)
        try:
            u_wx = (
                f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
                f"&hourly=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,boundary_layer_height"
                f"&forecast_days=3&timezone=Asia%2FKolkata"
            )
            wx_j = _http_get_json(u_wx, timeout=10)
            h = wx_j.get("hourly", {}) or {}
            df_h = pd.DataFrame({
                "ts": h.get("time", []),
                "t": pd.to_numeric(h.get("temperature_2m", []), errors="coerce"),
                "rh": pd.to_numeric(h.get("relative_humidity_2m", []), errors="coerce"),
                "pr": pd.to_numeric(h.get("precipitation", []), errors="coerce"),
                "ws": pd.to_numeric(h.get("wind_speed_10m", []), errors="coerce"),
                "blh": pd.to_numeric(h.get("boundary_layer_height", []), errors="coerce"),
            })
            sub = df_h[df_h["ts"].astype(str).str.slice(0, 10) == target_d].copy()
            if not sub.empty:
                hrs = sub["ts"].astype(str).str.slice(11, 13).astype(int)
                ws12 = float(sub.loc[hrs.between(12, 17), "ws"].mean()) if hrs.between(12, 17).any() else None
                ws18 = float(sub.loc[hrs.between(18, 23), "ws"].mean()) if hrs.between(18, 23).any() else None
                blh_m = float(sub["blh"].mean()) if sub["blh"].notna().any() else None
                inserts.append((
                    cap_utc, issue_d, target_d, city, "open_meteo_nwp_fc", f"live_{issue_d}_{ref_now.hour:02d}h_ist",
                    None, None, None, None, None, None, None, None, blh_m,
                    float(sub["ws"].mean()) if sub["ws"].notna().any() else None,
                    ws12, ws18,
                    float(sub["t"].mean()) if sub["t"].notna().any() else None,
                    float(sub["rh"].mean()) if sub["rh"].notna().any() else None,
                    float(sub["pr"].sum()) if sub["pr"].notna().any() else None,
                    json.dumps({"blh_mean": blh_m, "ws_12_17": ws12, "ws_18_23": ws18}),
                ))
        except Exception:
            pass

        # 3. FMI SILAM v6.1 archived/latest 00Z run (if published)
        if include_silam:
            try:
                sil = fetch_silam_point_forecast(city, run_date=silam_run_d, target_date_ist=target_d, timeout=10)
                if sil and pd.notna(sil.get("silam_AQI")):
                    inserts.append((
                        cap_utc, issue_d, target_d, city, "fmi_silam_00z_fc", f"RUN_{silam_run_d}T00Z",
                        float(sil["silam_AQI"]),
                        float(sil["silam_PM2.5"]) if pd.notna(sil.get("silam_PM2.5")) else None,
                        float(sil["silam_PM10"]) if pd.notna(sil.get("silam_PM10")) else None,
                        float(sil["silam_NO2"]) if pd.notna(sil.get("silam_NO2")) else None,
                        float(sil["silam_O3"]) if pd.notna(sil.get("silam_O3")) else None,
                        float(sil["silam_CO"]) if pd.notna(sil.get("silam_CO")) else None,
                        None,
                        float(sil["silam_AOD"]) if pd.notna(sil.get("silam_AOD")) else None,
                        float(sil["silam_BLH"]) if pd.notna(sil.get("silam_BLH")) else None,
                        None, None, None, None, None, None,
                        json.dumps({k: (None if pd.isna(v) else v) for k, v in sil.items()}),
                    ))
            except Exception:
                pass

    if not inserts:
        return 0
    with sqlite3.connect(str(db_path), timeout=15) as con:
        con.executemany(
            """
            INSERT INTO v311_ctm_forecast_archive (
                captured_at_utc, issue_date_ist, target_date_ist, city, source, model_run_tag,
                pred_aqi, pm25, pm10, no2, o3, co, dust, aod, blh,
                ws_mean, ws_12_17, ws_18_23, temp_mean, rh_mean, precip_sum, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(issue_date_ist, target_date_ist, city, source) DO UPDATE SET
                captured_at_utc=excluded.captured_at_utc,
                pred_aqi=excluded.pred_aqi,
                pm25=excluded.pm25, pm10=excluded.pm10, no2=excluded.no2,
                o3=excluded.o3, co=excluded.co, dust=excluded.dust,
                aod=excluded.aod, blh=excluded.blh,
                ws_mean=excluded.ws_mean, ws_12_17=excluded.ws_12_17, ws_18_23=excluded.ws_18_23,
                temp_mean=excluded.temp_mean, rh_mean=excluded.rh_mean, precip_sum=excluded.precip_sum,
                payload_json=excluded.payload_json
            """,
            inserts,
        )
        con.commit()
    return len(inserts)


def compute_genuine_cpcb_trends(
    db_path: str | Path = DATABASE_PATH,
    reference_date_ist: Optional[str] = None,
    min_hours_for_daily_actual: int = 16,
) -> pd.DataFrame:
    """
    Build strictly genuine 1-day, 3-day, and 7-day pollution trends from accumulated
    `v39_cpcb_hourly_store` snapshots (ZERO fabricated lags or backfilled guesses!).
    """
    if not Path(db_path).exists():
        return pd.DataFrame()
    init_v311_tables(db_path)
    ref_d = reference_date_ist or datetime.now(IST_TZ).strftime("%Y-%m-%d")
    with sqlite3.connect(str(db_path), timeout=15) as con:
        df = pd.read_sql_query(
            """
            SELECT city, obs_date_ist, obs_hour_ist, cpcb_aqi, pm25_conc, pm10_conc, station_count
            FROM v39_cpcb_hourly_store
            WHERE obs_date_ist <= ?
            ORDER BY city, obs_date_ist, obs_hour_ist
            """,
            con,
            params=(ref_d,),
        )
    if df.empty:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    ref_dt = pd.Timestamp(ref_d)
    for city, g in df.groupby("city", sort=True):
        # Strictly distinguish complete days (>=16 distinct hours) vs partial snapshot days
        daily = (
            g.groupby("obs_date_ist", as_index=False)
            .agg(
                hours_obs=("obs_hour_ist", "nunique"),
                aqi_mean=("cpcb_aqi", "mean"),
                aqi_latest=("cpcb_aqi", "last"),
                pm25_mean=("pm25_conc", "mean"),
                pm10_mean=("pm10_conc", "mean"),
                stn_max=("station_count", "max"),
            )
            .sort_values("obs_date_ist")
        )
        daily["is_complete_16h"] = daily["hours_obs"] >= min_hours_for_daily_actual
        d_map = {str(r["obs_date_ist"]): r for _, r in daily.iterrows()}

        def _val(days_back: int, col: str = "aqi_mean", require_complete: bool = False) -> Optional[float]:
            ds = (ref_dt - pd.Timedelta(days=days_back)).strftime("%Y-%m-%d")
            rec = d_map.get(ds)
            if rec is None:
                return None
            if require_complete and not bool(rec["is_complete_16h"]):
                return None
            v = rec[col]
            return round(float(v), 2) if pd.notna(v) else None

        aqi_today = _val(0, "aqi_latest")
        lag1 = _val(1, "aqi_mean")
        lag2 = _val(2, "aqi_mean")
        lag3 = _val(3, "aqi_mean")
        lag7 = _val(7, "aqi_mean")

        last3_vals = [_val(k, "aqi_mean") for k in range(1, 4)]
        last3_ok = [x for x in last3_vals if x is not None]
        last7_vals = [_val(k, "aqi_mean") for k in range(1, 8)]
        last7_ok = [x for x in last7_vals if x is not None]
        complete_days = int(daily["is_complete_16h"].sum())
        total_days = int(len(daily))

        # Today's evening slope strictly 17..22h if >= 3 hours exist
        today_eve = g[(g["obs_date_ist"] == ref_d) & (g["obs_hour_ist"].between(17, 22))].dropna(subset=["pm25_conc"])
        eve_slope = None
        if len(today_eve) >= 3 and today_eve["obs_hour_ist"].nunique() >= 3:
            xh = today_eve["obs_hour_ist"].to_numpy(float)
            yp = today_eve["pm25_conc"].to_numpy(float)
            eve_slope = round(float(np.polyfit(xh, yp, 1)[0]), 3)

        rows.append({
            "city": city,
            "reference_date_ist": ref_d,
            "stored_days_total": total_days,
            "stored_days_complete_16h": complete_days,
            "hours_observed_today": int(g[g["obs_date_ist"] == ref_d]["obs_hour_ist"].nunique()),
            "aqi_latest_today": aqi_today,
            "aqi_lag1_obs": lag1,
            "aqi_lag2_obs": lag2,
            "aqi_lag3_obs": lag3,
            "aqi_lag7_obs": lag7,
            "aqi_roll3_obs": round(float(np.mean(last3_ok)), 2) if len(last3_ok) >= 2 else None,
            "aqi_roll7_obs": round(float(np.mean(last7_ok)), 2) if len(last7_ok) >= 5 else None,
            "days_available_in_7d_window": len(last7_ok),
            "trend_1d_diff": round(aqi_today - lag1, 2) if (aqi_today is not None and lag1 is not None) else None,
            "trend_3d_diff": round(aqi_today - lag3, 2) if (aqi_today is not None and lag3 is not None) else None,
            "trend_7d_diff": round(aqi_today - lag7, 2) if (aqi_today is not None and lag7 is not None) else None,
            "pm25_slope_17_22_today": eve_slope,
            "ready_for_lag1_model": lag1 is not None and complete_days >= 1,
            "ready_for_lag3_model": len(last3_ok) >= 3 and complete_days >= 3,
            "ready_for_lag7_model": len(last7_ok) >= 7 and complete_days >= 7,
        })
    return pd.DataFrame(rows)


def reconcile_complete_days_only(
    db_path: str | Path = DATABASE_PATH,
    today_ist: Optional[str] = None,
    min_hours: int = 16,
) -> int:
    """
    Reconcile pending prospective predictions (`is_backtest=0`) ONLY against prior days
    (`obs_date_ist < today_ist`) that accumulated `>= min_hours` (16/24) distinct IST hours!
    """
    if not Path(db_path).exists():
        return 0
    ref_today = today_ist or datetime.now(IST_TZ).strftime("%Y-%m-%d")
    with sqlite3.connect(str(db_path), timeout=15) as con:
        df_comp = pd.read_sql_query(
            """
            SELECT city AS City, obs_date_ist AS Date,
                   AVG(cpcb_aqi) AS AQI,
                   COUNT(DISTINCT obs_hour_ist) AS n_hrs
            FROM v39_cpcb_hourly_store
            WHERE obs_date_ist < ? AND cpcb_aqi IS NOT NULL
            GROUP BY city, obs_date_ist
            HAVING COUNT(DISTINCT obs_hour_ist) >= ?
            """,
            con,
            params=(ref_today, int(min_hours)),
        )
    if df_comp.empty:
        return 0
    mon = V3VerificationMonitor(db_path=db_path)
    res = mon.reconcile_with_actuals(df_comp[["City", "Date", "AQI"]])
    return int(res.get("reconciled", 0)) if isinstance(res, dict) else int(res)


def export_v311_parquets(db_path: str | Path = DATABASE_PATH) -> Dict[str, int]:
    """Export all continuous collection SQLite tables atomically to Parquet."""
    counts: Dict[str, int] = {"hourly_city": export_incremental_cpcb_parquet(db_path)}
    if not Path(db_path).exists():
        return counts
    with sqlite3.connect(str(db_path), timeout=15) as con:
        for tbl, out_p, key in [
            ("v311_cpcb_station_obs", V311_STATION_PQ, "station_obs"),
            ("v311_ctm_forecast_archive", V311_CTM_ARCHIVE_PQ, "ctm_archive"),
            ("v311_collector_runs", V311_COLLECTION_LOG_PQ, "collector_runs"),
        ]:
            exists = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (tbl,)).fetchone()
            if not exists:
                counts[key] = 0
                continue
            df = pd.read_sql_query(f"SELECT * FROM {tbl}", con)
            if df.empty:
                counts[key] = 0
                continue
            out_p.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_p.with_suffix(".tmp.parquet")
            df.to_parquet(tmp, index=False)
            tmp.replace(out_p)
            counts[key] = int(len(df))
    trends = compute_genuine_cpcb_trends(db_path=db_path)
    if not trends.empty:
        tmp_t = V311_TRENDS_PQ.with_suffix(".tmp.parquet")
        trends.to_parquet(tmp_t, index=False)
        tmp_t.replace(V311_TRENDS_PQ)
        counts["trend_cities"] = int(len(trends))
    else:
        counts["trend_cities"] = 0
    return counts


def run_collection_cycle(
    db_path: str | Path = DATABASE_PATH,
    archive_forecasts: bool = True,
    include_silam: bool = False,
    forecast_cities: Sequence[str] = DEFAULT_KEY_HUBS,
    use_cache: bool = False,
    log_prospective: bool = False,
    force_shadow_snapshot: bool = False,
) -> Dict[str, Any]:
    """Execute one idempotent hourly collection, archiving, trend-update, and reconciliation tick."""
    t0 = time.time()
    init_v311_tables(db_path)
    now_ist = datetime.now(IST_TZ)
    run_utc = datetime.now(timezone.utc).isoformat()

    # 1. Fetch fresh paginated OGD CPCB records + persist city & station rows
    ogd_res = fetch_realtime_cpcb_data_gov(
        persist_db=True,
        db_path=db_path,
        use_cache=use_cache,
    )
    station_rows = 0
    # When key is present, pull raw records directly for station-level archival if fresh pull occurred
    if ogd_res.get("available") and get_data_gov_api_key():
        from src.v34_cpcb_realtime import _fetch_all_india_ogd_uncached

        try:
            raw_bundle = _fetch_all_india_ogd_uncached(get_data_gov_api_key(), None, max_pages=10, page_limit=1000)
            station_rows = persist_raw_station_observations(raw_bundle.get("records") or [], db_path=db_path, now_ist=now_ist)
        except Exception:
            station_rows = 0

    # 2. Archive live CAMS / NWP / SILAM t+1 forecasts (builds future multi-year archive!)
    ctm_rows = 0
    if archive_forecasts:
        ctm_rows = archive_live_nwp_cams_silam_forecasts(
            cities=forecast_cities,
            db_path=db_path,
            include_silam=include_silam,
            now_ist=now_ist,
        )

    # 3. Reconcile ONLY complete prior days (>=16 distinct observed hours!)
    reconciled = reconcile_complete_days_only(db_path=db_path, today_ist=now_ist.strftime("%Y-%m-%d"), min_hours=16)

    # 3b. Paired prospective Champion (V3.8.1) vs Challenger (V3.12 Residual) shadow logging & reconciliation
    prospective_res: Optional[Dict[str, Any]] = None
    if log_prospective:
        try:
            from src.v312_prospective_eval import (
                get_prospective_comparison_report,
                log_paired_shadow_forecasts,
                reconcile_shadow_log,
            )

            log_res = None
            if now_ist.hour == 23 or force_shadow_snapshot:
                log_res = log_paired_shadow_forecasts(db_path=db_path, now_ist=now_ist)
            rec_sh = reconcile_shadow_log(db_path=db_path, today_ist=now_ist.strftime("%Y-%m-%d"), min_hours=16)
            get_prospective_comparison_report(db_path=db_path, export_json=True, export_parquet=True)
            prospective_res = {"logged": log_res, "reconciled": rec_sh}
        except Exception as exc:
            prospective_res = {"ok": False, "error": str(exc)}

    # 4. Log cycle audit record & export Parquet mirrors
    notes = (
        f"OGD partial refresh ({ogd_res.get('supported_cities_covered', 0)}/27 hubs)"
        if int(ogd_res.get("supported_cities_covered") or 0) < 20
        else f"OGD healthy ({ogd_res.get('supported_cities_covered', 0)}/27 hubs)"
    )
    with sqlite3.connect(str(db_path), timeout=15) as con:
        con.execute(
            """
            INSERT INTO v311_collector_runs (
                run_at_utc, run_date_ist, run_hour_ist, ogd_status, ogd_total_reported,
                ogd_cities_covered, station_rows_upserted, ctm_rows_upserted, reconciled_predictions, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_utc,
                now_ist.strftime("%Y-%m-%d"),
                int(now_ist.hour),
                str(ogd_res.get("status")),
                int(ogd_res["total_reported"]) if ogd_res.get("total_reported") is not None else None,
                int(ogd_res.get("supported_cities_covered") or 0),
                int(station_rows),
                int(ctm_rows),
                int(reconciled),
                notes,
            ),
        )
        con.commit()

    exports = export_v311_parquets(db_path=db_path)
    return {
        "ok": True,
        "run_at_ist": now_ist.isoformat(timespec="seconds"),
        "elapsed_sec": round(time.time() - t0, 2),
        "ogd_status": ogd_res.get("status"),
        "ogd_total_reported": ogd_res.get("total_reported"),
        "ogd_cities_covered": int(ogd_res.get("supported_cities_covered") or 0),
        "station_rows_upserted": int(station_rows),
        "ctm_rows_upserted": int(ctm_rows),
        "reconciled_predictions": int(reconciled),
        "parquet_exports": exports,
        "prospective_shadow": prospective_res,
        "notes": notes,
    }


_COLLECTOR_STATUS_CACHE: Dict[str, Any] = {"key": None, "data": None}


def get_active_collector_db_path(default_db_path: str | Path = DATABASE_PATH) -> Path:
    """
    Resolve the live hourly collector SQLite store consistently for read-only Flask endpoints:
      1. Explicit `AIRSEVA_COLLECTOR_DB_PATH` env override if set.
      2. Under `pytest`, honor `default_db_path` so tests remain 100% isolated.
      3. Otherwise prefer the dedicated non-Desktop `AirSevaCollector` runtime DB when present.
    """
    import os
    ov = os.environ.get("AIRSEVA_COLLECTOR_DB_PATH", "").strip()
    if ov:
        return Path(ov)
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return Path(default_db_path)
    if COLLECTOR_RUNTIME_DB.exists():
        return COLLECTOR_RUNTIME_DB
    return Path(default_db_path)


def get_collector_status(db_path: str | Path = DATABASE_PATH) -> Dict[str, Any]:
    """Return read-only status of continuous hourly collection, 1/3/7d trend readiness, and CTM archive."""
    p = Path(db_path)
    if not p.exists():
        return {"available": False, "ready_for_lag7_cities": 0, "active_db_path": str(p)}
    wal_p = Path(str(p) + "-wal")
    try:
        st_db = p.stat()
        wal_sig = (wal_p.stat().st_mtime_ns, wal_p.stat().st_size) if wal_p.exists() else None
        cache_key = (str(p.resolve()), st_db.st_mtime_ns, st_db.st_size, wal_sig, bool(get_data_gov_api_key()))
        if _COLLECTOR_STATUS_CACHE["key"] == cache_key and _COLLECTOR_STATUS_CACHE["data"] is not None:
            return _COLLECTOR_STATUS_CACHE["data"]
    except OSError:
        cache_key = None
    with sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=15) as con:
        existing_tbls = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if not {"v311_collector_runs", "v39_cpcb_hourly_store", "v311_cpcb_station_obs", "v311_ctm_forecast_archive"}.issubset(existing_tbls):
            return {
                "available": True,
                "active_db_path": str(p.resolve()),
                "collector_runtime_active": p.resolve() == COLLECTOR_RUNTIME_DB.resolve() if COLLECTOR_RUNTIME_DB.exists() else False,
                "api_key_configured": bool(get_data_gov_api_key()),
                "hourly_city_store": {"total_rows": 0, "distinct_cities": 0, "distinct_dates": 0, "earliest_date": None, "latest_date": None},
                "station_obs_store": {"total_rows": 0, "distinct_stations": 0},
                "ctm_forecast_archive": [],
                "genuine_trend_readiness": {"cities_tracked": 0, "ready_for_lag1_cities": 0, "ready_for_lag3_cities": 0, "ready_for_lag7_cities": 0, "days_needed_for_lag7_retraining": 7},
                "prospective_verification": {"pending_live_predictions": 0, "verified_live_non_backtest": 0, "min_hours_required_for_reconciliation": 16},
                "recent_runs": [],
            }
        runs = con.execute(
            "SELECT run_at_utc, run_date_ist, run_hour_ist, ogd_status, ogd_total_reported, ogd_cities_covered, station_rows_upserted, ctm_rows_upserted, reconciled_predictions, notes FROM v311_collector_runs ORDER BY id DESC LIMIT 5"
        ).fetchall()
        city_store_stats = con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT city), COUNT(DISTINCT obs_date_ist), MIN(obs_date_ist), MAX(obs_date_ist) FROM v39_cpcb_hourly_store"
        ).fetchone()
        stn_count = con.execute("SELECT COUNT(*), COUNT(DISTINCT station) FROM v311_cpcb_station_obs").fetchone()
        ctm_stats = con.execute(
            "SELECT source, COUNT(*), MIN(target_date_ist), MAX(target_date_ist) FROM v311_ctm_forecast_archive GROUP BY source ORDER BY source"
        ).fetchall()
        pending_live = con.execute(
            "SELECT COUNT(*) FROM v3_predictions WHERE is_backtest=0 AND actual_aqi IS NULL"
        ).fetchone()[0]
        verified_live = con.execute(
            "SELECT COUNT(*) FROM v3_predictions WHERE is_backtest=0 AND actual_aqi IS NOT NULL"
        ).fetchone()[0]

    trends_df = compute_genuine_cpcb_trends(db_path=db_path)
    result = {
        "available": True,
        "active_db_path": str(p.resolve()),
        "collector_runtime_active": p.resolve() == COLLECTOR_RUNTIME_DB.resolve() if COLLECTOR_RUNTIME_DB.exists() else False,
        "api_key_configured": bool(get_data_gov_api_key()),
        "hourly_city_store": {
            "total_rows": int(city_store_stats[0] or 0),
            "distinct_cities": int(city_store_stats[1] or 0),
            "distinct_dates": int(city_store_stats[2] or 0),
            "earliest_date": city_store_stats[3],
            "latest_date": city_store_stats[4],
        },
        "station_obs_store": {
            "total_rows": int(stn_count[0] or 0),
            "distinct_stations": int(stn_count[1] or 0),
        },
        "ctm_forecast_archive": [
            {"source": r[0], "rows": int(r[1]), "min_target": r[2], "max_target": r[3]} for r in ctm_stats
        ],
        "genuine_trend_readiness": {
            "cities_tracked": int(len(trends_df)),
            "ready_for_lag1_cities": int(trends_df["ready_for_lag1_model"].sum()) if not trends_df.empty else 0,
            "ready_for_lag3_cities": int(trends_df["ready_for_lag3_model"].sum()) if not trends_df.empty else 0,
            "ready_for_lag7_cities": int(trends_df["ready_for_lag7_model"].sum()) if not trends_df.empty else 0,
            "days_needed_for_lag7_retraining": max(
                0, 7 - (int(trends_df["stored_days_complete_16h"].max()) if not trends_df.empty else 0)
            ),
        },
        "prospective_verification": {
            "pending_live_predictions": int(pending_live),
            "verified_live_non_backtest": int(verified_live),
            "min_hours_required_for_reconciliation": 16,
        },
        "recent_runs": [
            {
                "run_at_utc": r[0], "date_ist": r[1], "hour_ist": r[2], "ogd_status": r[3],
                "ogd_total_reported": r[4], "ogd_cities_covered": r[5],
                "station_rows": r[6], "ctm_rows": r[7], "reconciled": r[8], "notes": r[9],
            }
            for r in runs
        ],
    }
    if cache_key is not None:
        _COLLECTOR_STATUS_CACHE["key"] = cache_key
        _COLLECTOR_STATUS_CACHE["data"] = result
    return result
