"""
SQLite operational persistence for Air Seva (database/airseva.db).
Stores verified locations, environmental observations, issued forecasts prior to outcomes,
actual outcome reconciliation, evaluation summaries, and acquisition logs.
"""

import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from config import DATABASE_PATH


class AirSevaDatabase:
    """Lightweight SQLite persistence engine for operational telemetry & forecast verification."""

    def __init__(self, db_path: str = DATABASE_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS locations (
                    city TEXT PRIMARY KEY,
                    state TEXT NOT NULL,
                    lat REAL NOT NULL,
                    lon REAL NOT NULL,
                    station_count INTEGER DEFAULT 0,
                    coverage_status TEXT NOT NULL,
                    supported_for_prediction INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS environmental_observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    city TEXT NOT NULL,
                    obs_date TEXT NOT NULL,
                    source TEXT NOT NULL,
                    observation_type TEXT NOT NULL,
                    aqi REAL,
                    pm25 REAL,
                    pm10 REAL,
                    no2 REAL,
                    so2 REAL,
                    co REAL,
                    o3 REAL,
                    temp_mean REAL,
                    humidity_mean REAL,
                    wind_mean REAL,
                    precipitation_sum REAL,
                    surface_pressure_mean REAL,
                    boundary_layer_height REAL,
                    created_at TEXT NOT NULL,
                    UNIQUE(city, obs_date, source)
                );

                CREATE TABLE IF NOT EXISTS model_versions (
                    model_version TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    cls_architecture TEXT NOT NULL,
                    reg_architecture TEXT NOT NULL,
                    metrics_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS forecasts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    city TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    issued_at TEXT NOT NULL,
                    reference_date TEXT NOT NULL,
                    target_date TEXT NOT NULL,
                    horizon_days INTEGER NOT NULL,
                    predicted_aqi REAL,
                    interval_low REAL,
                    interval_high REAL,
                    predicted_risk_tier INTEGER,
                    high_risk_probability REAL,
                    dominant_pollutant TEXT,
                    pollutant_forecasts_json TEXT,
                    recommendation_level TEXT,
                    data_source TEXT NOT NULL,
                    reliability_status TEXT NOT NULL,
                    actual_aqi REAL,
                    actual_recorded_at TEXT
                );

                CREATE TABLE IF NOT EXISTS data_acquisition_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    cities_processed INTEGER NOT NULL,
                    records_written INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    details TEXT
                );

                CREATE TABLE IF NOT EXISTS forecast_revisions (
                    revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    city TEXT NOT NULL,
                    target_date TEXT NOT NULL,
                    reference_date TEXT,
                    service_window TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    issued_at_utc TEXT NOT NULL,
                    issued_at_ist TEXT,
                    predicted_aqi REAL,
                    interval_low REAL,
                    interval_high REAL,
                    interval_coverage_pct INTEGER,
                    data_source TEXT NOT NULL,
                    feature_availability_json TEXT,
                    reliability_status TEXT,
                    provenance TEXT,
                    verification_status TEXT NOT NULL DEFAULT 'pending',
                    actual_aqi REAL,
                    actual_recorded_at TEXT,
                    UNIQUE(city, target_date, service_window, model_version, issued_at_utc)
                );

                CREATE INDEX IF NOT EXISTS idx_frev_city_target
                    ON forecast_revisions(city, target_date, issued_at_utc DESC);
                """
            )

    def sync_locations(self, registry: Dict[str, Dict[str, Any]]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            for city, info in registry.items():
                conn.execute(
                    """
                    INSERT INTO locations (city, state, lat, lon, station_count, coverage_status, supported_for_prediction, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(city) DO UPDATE SET
                        state=excluded.state,
                        lat=excluded.lat,
                        lon=excluded.lon,
                        station_count=excluded.station_count,
                        coverage_status=excluded.coverage_status,
                        supported_for_prediction=excluded.supported_for_prediction,
                        updated_at=excluded.updated_at
                    """,
                    (
                        city,
                        info["state"],
                        info["lat"],
                        info["lon"],
                        info["station_count"],
                        info["coverage_status"],
                        1 if info["supported_for_prediction"] else 0,
                        now,
                    ),
                )

    def register_model_version(
        self,
        model_version: str,
        cls_arch: str,
        reg_arch: str,
        metrics: Dict[str, Any],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO model_versions (model_version, created_at, cls_architecture, reg_architecture, metrics_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(model_version) DO UPDATE SET
                    created_at=excluded.created_at,
                    cls_architecture=excluded.cls_architecture,
                    reg_architecture=excluded.reg_architecture,
                    metrics_json=excluded.metrics_json
                """,
                (model_version, now, cls_arch, reg_arch, json.dumps(metrics)),
            )

    def save_observation(
        self,
        city: str,
        obs_date: str,
        source: str,
        observation_type: str,
        aq_rec: Dict[str, Any],
        wx_rec: Optional[Dict[str, Any]] = None,
        blh: Optional[float] = None,
    ) -> None:
        wx = wx_rec or {}
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO environmental_observations (
                    city, obs_date, source, observation_type,
                    aqi, pm25, pm10, no2, so2, co, o3,
                    temp_mean, humidity_mean, wind_mean, precipitation_sum,
                    surface_pressure_mean, boundary_layer_height, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(city, obs_date, source) DO UPDATE SET
                    aqi=excluded.aqi,
                    pm25=excluded.pm25,
                    pm10=excluded.pm10,
                    no2=excluded.no2,
                    so2=excluded.so2,
                    co=excluded.co,
                    o3=excluded.o3,
                    temp_mean=excluded.temp_mean,
                    humidity_mean=excluded.humidity_mean,
                    wind_mean=excluded.wind_mean,
                    precipitation_sum=excluded.precipitation_sum,
                    surface_pressure_mean=excluded.surface_pressure_mean,
                    boundary_layer_height=excluded.boundary_layer_height,
                    created_at=excluded.created_at
                """,
                (
                    city,
                    obs_date,
                    source,
                    observation_type,
                    aq_rec.get("AQI"),
                    aq_rec.get("PM2.5"),
                    aq_rec.get("PM10"),
                    aq_rec.get("NO2"),
                    aq_rec.get("SO2"),
                    aq_rec.get("CO"),
                    aq_rec.get("O3"),
                    wx.get("temperature_2m_mean"),
                    wx.get("relative_humidity_2m_mean"),
                    wx.get("wind_speed_10m_mean"),
                    wx.get("precipitation_sum"),
                    wx.get("surface_pressure_mean"),
                    blh,
                    now,
                ),
            )
            # Reconcile prior forecasts issued for this target date cleanly
            if aq_rec.get("AQI") is not None:
                conn.execute(
                    """
                    UPDATE forecasts
                    SET actual_aqi = ?, actual_recorded_at = ?
                    WHERE city = ? AND target_date = ? AND actual_aqi IS NULL
                    """,
                    (float(aq_rec["AQI"]), now, city, obs_date),
                )

    def log_forecast(self, forecast_record: Dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO forecasts (
                    city, model_version, issued_at, reference_date, target_date,
                    horizon_days, predicted_aqi, interval_low, interval_high,
                    predicted_risk_tier, high_risk_probability, dominant_pollutant,
                    pollutant_forecasts_json, recommendation_level, data_source, reliability_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    forecast_record["city"],
                    forecast_record["model_version"],
                    now,
                    forecast_record["reference_date"],
                    forecast_record["target_date"],
                    forecast_record.get("horizon_days", 1),
                    forecast_record.get("predicted_aqi"),
                    forecast_record.get("interval_low"),
                    forecast_record.get("interval_high"),
                    forecast_record.get("predicted_risk_tier"),
                    forecast_record.get("high_risk_probability"),
                    forecast_record.get("dominant_pollutant"),
                    json.dumps(forecast_record.get("pollutant_forecasts", {})),
                    forecast_record.get("recommendation_level"),
                    forecast_record.get("data_source", "unknown"),
                    forecast_record.get("reliability_status", "unknown"),
                ),
            )

    def log_acquisition(self, source: str, cities_processed: int, records_written: int, status: str, details: str = "") -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO data_acquisition_logs (run_at, source, cities_processed, records_written, status, details)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (now, source, cities_processed, records_written, status, details),
            )

    def log_forecast_revision(self, rev: Dict[str, Any]) -> bool:
        """
        Append an IMMUTABLE forecast issuance record (never overwrites prior predictions).
        Uses INSERT OR IGNORE keyed on (city, target_date, service_window, model_version, issued_at_utc).
        """
        issued_utc = rev.get("issued_at_utc") or datetime.now(timezone.utc).isoformat()
        feat_json = json.dumps(rev.get("feature_availability") or {})
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO forecast_revisions (
                    city, target_date, reference_date, service_window, model_version,
                    issued_at_utc, issued_at_ist, predicted_aqi, interval_low, interval_high,
                    interval_coverage_pct, data_source, feature_availability_json,
                    reliability_status, provenance, verification_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rev["city"],
                    rev["target_date"],
                    rev.get("reference_date"),
                    rev.get("service_window", "23:00_IST_next_day"),
                    rev["model_version"],
                    issued_utc,
                    rev.get("issued_at_ist"),
                    rev.get("predicted_aqi"),
                    rev.get("interval_low"),
                    rev.get("interval_high"),
                    rev.get("interval_coverage_pct", 80),
                    rev.get("data_source", "unknown"),
                    feat_json,
                    rev.get("reliability_status"),
                    rev.get("provenance"),
                    "pending",
                ),
            )
            return cur.rowcount > 0

    def get_forecast_revisions(
        self,
        city: str,
        target_date: Optional[str] = None,
        limit: int = 50,
    ) -> list:
        """Return immutable chronological revision history for a city (and optional target date)."""
        lim = max(1, min(200, int(limit)))
        with self._connect() as conn:
            if target_date:
                rows = conn.execute(
                    """
                    SELECT * FROM forecast_revisions
                    WHERE city = ? AND target_date = ?
                    ORDER BY issued_at_utc ASC, revision_id ASC
                    LIMIT ?
                    """,
                    (city, target_date, lim),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM forecast_revisions
                    WHERE city = ?
                    ORDER BY target_date DESC, issued_at_utc DESC
                    LIMIT ?
                    """,
                    (city, lim),
                ).fetchall()
        out = []
        for r in rows:
            try:
                fa = json.loads(r["feature_availability_json"] or "{}")
            except Exception:
                fa = {}
            d = dict(r)
            d["feature_availability"] = fa
            d.pop("feature_availability_json", None)
            if d.get("actual_aqi") is not None and d.get("predicted_aqi") is not None:
                d["error_pred_minus_actual"] = round(float(d["predicted_aqi"]) - float(d["actual_aqi"]), 1)
                d["abs_error"] = round(abs(float(d["predicted_aqi"]) - float(d["actual_aqi"])), 1)
            else:
                d["error_pred_minus_actual"] = None
                d["abs_error"] = None
            out.append(d)
        return out

    def get_status_summary(self) -> Dict[str, Any]:
        with self._connect() as conn:
            obs_cnt = conn.execute("SELECT COUNT(*) FROM environmental_observations").fetchone()[0]
            fcst_cnt = conn.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0]
            reconciled_cnt = conn.execute(
                "SELECT COUNT(*) FROM forecasts WHERE actual_aqi IS NOT NULL"
            ).fetchone()[0]
            latest_log = conn.execute(
                "SELECT run_at, source, cities_processed, records_written, status FROM data_acquisition_logs ORDER BY id DESC LIMIT 1"
            ).fetchone()
            recent_fcsts = [
                dict(r)
                for r in conn.execute(
                    "SELECT city, issued_at, target_date, predicted_aqi, recommendation_level, actual_aqi FROM forecasts ORDER BY id DESC LIMIT 10"
                ).fetchall()
            ]
        return {
            "observations_stored": int(obs_cnt),
            "forecasts_logged": int(fcst_cnt),
            "forecasts_reconciled_with_actuals": int(reconciled_cnt),
            "latest_acquisition": dict(latest_log) if latest_log else None,
            "recent_forecasts": recent_fcsts,
        }
