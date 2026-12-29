"""
AirSeva V3.4 — Automatic `06:00 IST` Same-Day Morning Forecast Updater & Idempotent Scheduler.

Capabilities:
  - Enforces strict IST issuance time gating (`now_ist.hour >= 6`, unless explicit `force=True` CLI override).
  - Idempotently checks SQLite `v3_predictions` so each `(city, forecast_date = today_ist, service_window = '06:00_IST_same_day')`
    is issued at most once per day without overwriting prior logged operational forecasts.
  - Fetches live morning telemetry (CAMS + optional fresh <=6h real-time CPCB from `data.gov.in` when configured)
    and optionally incorporates V3.4 `06:00 IST` morning challenger features or operational CAMS/CTM inference.
  - Exposes CLI entry (`scripts/run_morning_forecast_update.py`), Flask API hooks (`/api/forecast/morning`,
    `/api/scheduler/morning/run`), and optional opt-in background daemon scheduler.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import numpy as np

from config import CITY_COORDS, DATABASE_PATH, MODEL_VERSION
from src.data_quality import assess_data_quality
from src.v34_cpcb_realtime import fetch_realtime_cpcb_data_gov
from src.v35_operational_router import apply_operational_source_routing, fetch_silam_live_for_city

IST_TZ = timezone(timedelta(hours=5, minutes=30))
MORNING_SERVICE_WINDOW = "06:00_IST_same_day"
INTRADAY_SERVICE_WINDOW = "12:00_IST_intraday"


def get_issued_cities_for_window(
    issued_date_ist: str,
    service_window: str = MORNING_SERVICE_WINDOW,
    db_path: str = DATABASE_PATH,
) -> set[str]:
    """Return set of cities already issued on `issued_date_ist` under `service_window`."""
    if not os.path.exists(db_path):
        return set()
    try:
        with sqlite3.connect(db_path) as conn:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(v3_predictions)").fetchall()}
            if "service_window" not in cols:
                return set()
            rows = conn.execute(
                """
                SELECT DISTINCT city
                FROM v3_predictions
                WHERE service_window = ?
                  AND is_backtest = 0
                  AND (SUBSTR(prediction_timestamp, 1, 10) = ? OR forecast_date = ?)
                """,
                (service_window, issued_date_ist, issued_date_ist),
            ).fetchall()
            return {r[0] for r in rows}
    except Exception:
        return set()


def get_morning_issued_cities(
    issued_date_ist: str,
    db_path: str = DATABASE_PATH,
) -> set[str]:
    return get_issued_cities_for_window(issued_date_ist, service_window=MORNING_SERVICE_WINDOW, db_path=db_path)


def get_service_window_update_status(
    service_window: str = MORNING_SERVICE_WINDOW,
    gate_hour: int = 6,
    now_ist: Optional[datetime] = None,
    db_path: str = DATABASE_PATH,
) -> Dict[str, Any]:
    """Summarize today's idempotent forecast issuance status for a given service window."""
    cur_ist = now_ist or datetime.now(IST_TZ)
    today_str = cur_ist.strftime("%Y-%m-%d")
    issued = sorted(get_issued_cities_for_window(today_str, service_window=service_window, db_path=db_path))
    window_open = cur_ist.hour >= gate_hour
    return {
        "service_window": service_window,
        "gate_hour_ist": gate_hour,
        "target_date_ist": today_str,
        "current_time_ist": cur_ist.isoformat(timespec="seconds"),
        "morning_window_open": window_open,
        "window_open": window_open,
        "issued_cities_count": len(issued),
        "issued_cities": issued,
        "status": "completed_today" if issued else ("pending_update" if window_open else f"before_{gate_hour:02d}00_ist"),
    }


def get_morning_update_status(
    now_ist: Optional[datetime] = None,
    db_path: str = DATABASE_PATH,
) -> Dict[str, Any]:
    return get_service_window_update_status(MORNING_SERVICE_WINDOW, gate_hour=6, now_ist=now_ist, db_path=db_path)


def get_intraday_update_status(
    now_ist: Optional[datetime] = None,
    db_path: str = DATABASE_PATH,
) -> Dict[str, Any]:
    return get_service_window_update_status(INTRADAY_SERVICE_WINDOW, gate_hour=12, now_ist=now_ist, db_path=db_path)


def _run_scheduled_forecast_window(
    predictor: Any,
    location_svc: Any,
    monitor: Any,
    fetcher_fn: Any,
    service_window: str,
    gate_hour: int,
    version_tag: str,
    cities: Optional[List[str]] = None,
    force: bool = False,
    now_ist: Optional[datetime] = None,
    fetch_realtime_cpcb: bool = True,
    fetch_silam: bool = False,
) -> Dict[str, Any]:
    """
    Shared idempotent forecast issuer enforcing `gate_hour` IST window and source-dependent routing.
    Never overwrites existing logged predictions for `(city, today_ist, service_window)` unless `force=True`.
    """
    cur_ist = now_ist or datetime.now(IST_TZ)
    today_str = cur_ist.strftime("%Y-%m-%d")
    yesterday_str = (cur_ist - timedelta(days=1)).strftime("%Y-%m-%d")

    if cur_ist.hour < gate_hour and not force:
        return {
            "status": f"before_{gate_hour:02d}00_ist_window",
            "service_window": service_window,
            "target_date": today_str,
            "current_time_ist": cur_ist.isoformat(timespec="seconds"),
            "issued_count": 0,
            "skipped_count": 0,
            "errors": [],
        }

    target_cities = [c for c in (cities or sorted(CITY_COORDS.keys())) if c in CITY_COORDS]
    db_path = getattr(monitor, "db_path", DATABASE_PATH)
    already_issued = set() if force else get_issued_cities_for_window(today_str, service_window=service_window, db_path=db_path)

    rt_res_full: Dict[str, Any] = {}
    rt_cpcb_by_city: Dict[str, Dict[str, Any]] = {}
    rt_cpcb_meta: Dict[str, Any] = {"status": "skipped"}
    if fetch_realtime_cpcb:
        try:
            rt_res = fetch_realtime_cpcb_data_gov(target_city=None, persist_db=True, db_path=db_path)
            rt_res_full = rt_res
            cities_map = rt_res.get("cities") or {}
            fresh_cnt = sum(1 for r in cities_map.values() if not r.get("is_stale"))
            rt_cpcb_meta = {
                "status": rt_res.get("status"),
                "available": rt_res.get("available"),
                "cities_covered": len(cities_map),
                "fresh_cities_count": fresh_cnt,
            }
            if cities_map:
                rt_cpcb_by_city = cities_map
        except Exception as exc:
            rt_cpcb_meta = {"status": "error", "error": str(exc)}

    issued: List[Dict[str, Any]] = []
    skipped: List[str] = []
    errors: List[Dict[str, str]] = []

    for city in target_cities:
        loc_info = location_svc.get_location(city)
        if not loc_info or not loc_info.get("supported_for_prediction"):
            skipped.append(city)
            continue
        if city in already_issued and not force:
            skipped.append(city)
            continue

        try:
            live = fetcher_fn(city, past_days=10)
            if not live.get("available"):
                errors.append({"city": city, "error": live.get("error", "telemetry_unavailable")})
                continue

            rt_city = rt_cpcb_by_city.get(city)
            is_fresh_rt = bool(rt_city and not rt_city.get("is_stale"))
            if is_fresh_rt:
                live["realtime_cpcb"] = rt_city
            pred_target_hint = today_str if live.get("reference_date") == yesterday_str else ""
            silam_fc = fetch_silam_live_for_city(city, pred_target_hint or None, timeout=8) if (fetch_silam and pred_target_hint) else None
            raw_f = live.get("features")
            if isinstance(raw_f, dict):
                if is_fresh_rt:
                    raw_f["realtime_cpcb"] = rt_res_full
                if silam_fc:
                    raw_f["silam_fc"] = silam_fc

            dq = assess_data_quality(
                live.get("latest_timestamp"),
                live.get("missing_features", []),
                loc_info["coverage_status"],
                observation_type=live.get("observation_type", "modeled_atmospheric_estimate"),
                is_partial_day=live.get("is_partial_day", False),
                reference_now=cur_ist,
            )
            pred = predictor.predict_tomorrow_and_week(
                city=city,
                location_info=loc_info,
                raw_features=raw_f,
                data_quality=dq,
                reference_date=live.get("reference_date", yesterday_str),
                data_source=live.get("source", "open_meteo_cams_and_weather"),
                latest_observation_timestamp=live.get("latest_timestamp"),
                health_profile="healthy_adult",
                activity="general_outdoor",
                duration_minutes=30,
                live_bundle=live,
            )
            if not pred.get("available"):
                errors.append({"city": city, "error": "prediction_unavailable"})
                continue

            pred_target_date = today_str if live.get("reference_date") == yesterday_str else pred.get("target_date", today_str)
            if silam_fc is None and fetch_silam:
                silam_fc = fetch_silam_live_for_city(city, pred_target_date, timeout=8)
            probs_map = pred.get("probabilities") or {}
            p_vec = np.array([probs_map.get("low", 33.0) / 100.0, probs_map.get("moderate", 34.0) / 100.0, probs_map.get("high", 33.0) / 100.0])
            routed = apply_operational_source_routing(
                city=city,
                target_date_ist=pred_target_date,
                cams_pred_aqi=pred["predicted_aqi"],
                cams_probs=p_vec,
                realtime_cpcb_city=rt_city if is_fresh_rt else None,
                silam_fc=silam_fc,
                wx_fc=live.get("tomorrow_wx_forecast"),
                mode="live",
                v39_rt_meta=(pred.get("data_quality") or {}).get("v39_rt_meta"),
            )
            adj_aqi = routed["adjusted_aqi"]
            src_tier = routed["active_source_tier"]
            iv = pred.get("prediction_interval") or {}
            hw = float(iv.get("half_width") or 35.0)
            pred_id = monitor.log_prediction(
                city=city,
                forecast_date=pred_target_date,
                horizon=1,
                model_version=f"{pred.get('model_version', MODEL_VERSION)}|{version_tag}",
                source_tier=src_tier,
                reliability_status=dq.get("reliability_status", "moderate"),
                predicted_aqi=adj_aqi,
                lower_bound=round(max(0.0, adj_aqi - hw), 1),
                upper_bound=round(min(500.0, adj_aqi + hw), 1),
                prediction_timestamp=cur_ist.isoformat(timespec="seconds"),
                is_backtest=0,
                service_window=service_window,
            )
            issued.append(
                {
                    "prediction_id": pred_id,
                    "city": city,
                    "forecast_date": pred_target_date,
                    "predicted_aqi": adj_aqi,
                    "base_cams_aqi": pred["predicted_aqi"],
                    "source_tier": src_tier,
                    "service_window": service_window,
                }
            )
        except Exception as exc:
            errors.append({"city": city, "error": str(exc)})

    return {
        "status": "completed",
        "service_window": service_window,
        "target_date": today_str,
        "issued_at_ist": cur_ist.isoformat(timespec="seconds"),
        "issued_count": len(issued),
        "skipped_count": len(skipped),
        "error_count": len(errors),
        "realtime_cpcb": rt_cpcb_meta,
        "issued": issued,
        "errors": errors,
    }


def run_morning_forecast_update(
    predictor: Any,
    location_svc: Any,
    monitor: Any,
    fetcher_fn: Any,
    cities: Optional[List[str]] = None,
    force: bool = False,
    now_ist: Optional[datetime] = None,
    fetch_realtime_cpcb: bool = True,
    fetch_silam: bool = False,
) -> Dict[str, Any]:
    return _run_scheduled_forecast_window(
        predictor=predictor,
        location_svc=location_svc,
        monitor=monitor,
        fetcher_fn=fetcher_fn,
        service_window=MORNING_SERVICE_WINDOW,
        gate_hour=6,
        version_tag="morning06",
        cities=cities,
        force=force,
        now_ist=now_ist,
        fetch_realtime_cpcb=fetch_realtime_cpcb,
        fetch_silam=fetch_silam,
    )


def run_intraday_forecast_update(
    predictor: Any,
    location_svc: Any,
    monitor: Any,
    fetcher_fn: Any,
    cities: Optional[List[str]] = None,
    force: bool = False,
    now_ist: Optional[datetime] = None,
    fetch_realtime_cpcb: bool = True,
    fetch_silam: bool = True,
) -> Dict[str, Any]:
    return _run_scheduled_forecast_window(
        predictor=predictor,
        location_svc=location_svc,
        monitor=monitor,
        fetcher_fn=fetcher_fn,
        service_window=INTRADAY_SERVICE_WINDOW,
        gate_hour=12,
        version_tag="intraday12",
        cities=cities,
        force=force,
        now_ist=now_ist,
        fetch_realtime_cpcb=fetch_realtime_cpcb,
        fetch_silam=fetch_silam,
    )


def start_background_morning_scheduler(
    predictor: Any,
    location_svc: Any,
    monitor: Any,
    fetcher_fn: Any,
    interval_minutes: int = 30,
) -> Optional[threading.Thread]:
    """
    Start optional opt-in daemon scheduler when `AIRSEVA_AUTO_MORNING_SCHEDULER=true`.
    Automatically stays disabled during pytest runs to avoid background thread leakage.
    """
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    if os.environ.get("AIRSEVA_AUTO_MORNING_SCHEDULER", "false").lower() not in ("1", "true", "yes"):
        return None

    def _loop() -> None:
        while True:
            try:
                now_ist = datetime.now(IST_TZ)
                if now_ist.hour >= 6:
                    status = get_morning_update_status(now_ist=now_ist, db_path=getattr(monitor, "db_path", DATABASE_PATH))
                    if status["issued_cities_count"] == 0:
                        run_morning_forecast_update(
                            predictor=predictor,
                            location_svc=location_svc,
                            monitor=monitor,
                            fetcher_fn=fetcher_fn,
                            force=False,
                            now_ist=now_ist,
                        )
            except Exception:
                pass
            time.sleep(max(60, interval_minutes * 60))

    th = threading.Thread(target=_loop, name="airseva-morning06-scheduler", daemon=True)
    th.start()
    return th
