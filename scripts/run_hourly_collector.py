#!/usr/bin/env python3
"""
CLI entrypoint for AirSeva V3.11 continuous hourly real-time CPCB + CTM forecast collection
and independent prospective verification (`V3.9_RT_Snapshot_Hybrid`, `V3.8.1_2300_Clean`,
`E1_GrandHybrid_Fixed_Causal`, and separate `V3.8.1_Ops_Clean` fallback).

Features:
- Single-instance lock (`fcntl.flock` on `data/ops_cache/collector.lock`) so overlapping ticks never collide.
- Idempotent one-shot tick safe for macOS `launchd` (`StartCalendarInterval`) or Linux cron.
- Strict `<=23:00 IST` cutoff enforcement for `2300_IST_strict` prospective shadow logging.
- Zero silent fallback relabeling: incomplete `V3.8.1`/`E1` feature parity logs `BLOCKED_FEATURE_GAP`.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import resource
import sqlite3
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CITY_COORDS, DATABASE_PATH  # noqa: E402
from src.prospective_e1_v381 import (  # noqa: E402
    CHALLENGER_ID,
    CHAMPION_ID,
    DEPLOYED_OPS_ID,
    FALLBACK_OPS_ID,
    init_prospective_db,
    load_protocol_manifest,
    record_canonical_outcome,
    record_prospective_forecast,
)
from src.preprocessing import compute_cpcb_indian_aqi, get_cpcb_category  # noqa: E402
from src.v311_continuous_collector import DEFAULT_KEY_HUBS, get_collector_status, run_collection_cycle  # noqa: E402
from src.v381_live_feature_extractor import (  # noqa: E402
    build_v381_live_feature_row,
    fetch_era5_lag5_and_gmet_lag1,
    fetch_firms_nrt_dataframe,
)

IST_TZ = ZoneInfo("Asia/Kolkata")
LOCK_PATH = PROJECT_ROOT / "data" / "ops_cache" / "collector.lock"
PROSP_DB_PATH = PROJECT_ROOT / "data" / "prospective_e1_v381.db"


def _rss_mb() -> float:
    val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports kilobytes
    return round(val / (1024.0 * 1024.0) if sys.platform == "darwin" else val / 1024.0, 1)


def _reconcile_prospective_e1_outcomes(now_ist: datetime) -> Dict[str, int]:
    """Reconcile completed prior days (< today_ist) with >=16h & >=3 pollutants incl. PM2.5/PM10."""
    init_prospective_db(PROSP_DB_PATH)
    today_s = now_ist.strftime("%Y-%m-%d")
    counts = {"verified": 0, "invalid": 0, "skipped_exists": 0}
    if not Path(DATABASE_PATH).exists():
        return counts
    with sqlite3.connect(str(DATABASE_PATH), timeout=15) as con:
        rows = con.execute(
            """
            SELECT city, obs_date_ist, COUNT(DISTINCT obs_hour_ist) AS n_hrs,
                   AVG(pm25_conc), AVG(pm10_conc), AVG(no2_conc), AVG(so2_conc), AVG(co_conc), AVG(o3_conc),
                   AVG(cpcb_aqi)
            FROM v39_cpcb_hourly_store
            WHERE obs_date_ist < ?
            GROUP BY city, obs_date_ist
            """,
            (today_s,),
        ).fetchall()
    for city, d_str, n_hrs, pm25, pm10, no2, so2, co, o3, aqi_avg in rows:
        poll_map = {k: float(v) for k, v in [("PM2.5", pm25), ("PM10", pm10), ("NO2", no2), ("SO2", so2), ("CO", co), ("O3", o3)] if v is not None}
        valid_p = len(poll_map)
        has_pm = ("PM2.5" in poll_map) or ("PM10" in poll_map)
        cat = get_cpcb_category(aqi_avg).get("category") if aqi_avg is not None else None
        naqi_info = compute_cpcb_indian_aqi(poll_map) if (valid_p >= 3 and has_pm) else {"aqi": None}
        use_aqi = naqi_info.get("aqi") if naqi_info.get("aqi") is not None else aqi_avg
        r = record_canonical_outcome(
            PROSP_DB_PATH,
            city=city,
            target_date_ist=d_str,
            canonical_source="data_gov_in_cpcb_realtime",
            distinct_hours_obs=int(n_hrs),
            pollutants_valid_count=valid_p,
            has_pm25_or_pm10=has_pm,
            actual_aqi=float(use_aqi) if use_aqi is not None else None,
            actual_category=cat,
        )
        if not r["inserted"]:
            counts["skipped_exists"] += 1
        elif r["validation_status"] == "VERIFIED":
            counts["verified"] += 1
        else:
            counts["invalid"] += 1
    return counts


def run_prospective_e1_v381_cycle(
    cities: List[str] | None = None,
    force_audit_now: bool = False,
) -> Dict[str, Any]:
    """
    Append immutable prospective records into `data/prospective_e1_v381.db`:
      - V3.9_RT_Snapshot_Hybrid (actual live operational tier — issued when live OGD + CAMS/NWP exist)
      - V3.8.1_2300_Clean (strict 252f parity check -> ISSUED only when mandatory features pass, else BLOCKED_FEATURE_GAP)
      - E1_GrandHybrid_Fixed_Causal (immutable BLOCKED_FEATURE_GAP until bg291/168h/PyTorch ready)
      - Reconciles completed prior days (>=16h, >=3 pollutants incl. PM2.5/PM10).
    """
    init_prospective_db(PROSP_DB_PATH)
    now_ist = datetime.now(IST_TZ)
    issue_d = now_ist.strftime("%Y-%m-%d")
    target_d = (now_ist + timedelta(days=1)).strftime("%Y-%m-%d")
    is_strict_window = (now_ist.hour == 22 and now_ist.minute >= 45)
    cutoff_tag = "2300_IST_strict" if is_strict_window else "pre23_ops_snapshot"

    rec_counts = _reconcile_prospective_e1_outcomes(now_ist)
    if not (is_strict_window or force_audit_now):
        return {"ok": True, "mode": "reconcile_only", "cutoff_tag": cutoff_tag, "reconciled": rec_counts}

    manifest = load_protocol_manifest()
    cands = manifest.get("candidates") or {}
    v38_sha = (cands.get(CHAMPION_ID) or {}).get("sha256", "unknown")
    e1_sha = (cands.get(CHALLENGER_ID) or {}).get("composite_sha256", "unknown")
    v39_sha = (cands.get(DEPLOYED_OPS_ID) or {}).get("sha256", "unknown")
    fb_sha = (cands.get(FALLBACK_OPS_ID) or {}).get("sha256", "unknown")

    use_cities = cities or list(DEFAULT_KEY_HUBS)
    firms_df = fetch_firms_nrt_dataframe(timeout=12)

    out_counts = {"v381_issued": 0, "v381_blocked": 0, "e1_blocked": 0, "v39_issued": 0, "v39_failed": 0, "sample_parity": []}
    for city in use_cities:
        if city not in CITY_COORDS:
            continue
        t_c0 = time.time()
        met_c = fetch_era5_lag5_and_gmet_lag1(city, issue_d, timeout=8)
        v38_pack = build_v381_live_feature_row(
            city=city, issue_date_ist=issue_d, cutoff_dt_ist=now_ist,
            db_path=DATABASE_PATH, firms_df=firms_df, met_cache=met_c,
        )
        pr = v38_pack["parity_report"]
        lat_ms = (time.time() - t_c0) * 1000.0
        obs_ts = v38_pack.get("obs_max_ts_ist")
        if len(out_counts["sample_parity"]) < 3:
            out_counts["sample_parity"].append({
                "city": city, "present": pr["features_present"], "total": pr["features_total"],
                "pct": pr["coverage_pct"], "missing_mandatory": pr["missing_mandatory_features"],
            })

        # V3.8.1_2300_Clean — NEVER emits fallback under frozen label!
        r38 = record_prospective_forecast(
            PROSP_DB_PATH,
            model_version=CHAMPION_ID,
            model_checksum_sha256=v38_sha,
            city=city,
            cutoff_tag=cutoff_tag,
            issued_at_ist=now_ist,
            target_date_ist=target_d,
            obs_availability_ts=obs_ts,
            input_sources=["data_gov_in_cpcb_realtime", "open_meteo_nwp", "open_meteo_era5_lag5", "nasa_firms_nrt"],
            features_present=pr["features_present"],
            features_total=pr["features_total"],
            predicted_aqi=None,
            inference_latency_ms=lat_ms,
            memory_mb=_rss_mb(),
            data_quality_status="strict_parity_pass" if pr["meets_strict_policy"] else "incomplete_live_features",
            status="ISSUED" if pr["meets_strict_policy"] else "BLOCKED_FEATURE_GAP",
            missing_mandatory_features=pr["missing_mandatory_features"],
            notes=f"V3.8.1 live extractor coverage {pr['features_present']}/{pr['features_total']} ({pr['coverage_pct']}%)",
        )
        if r38.get("status") == "ISSUED":
            out_counts["v381_issued"] += 1
        else:
            out_counts["v381_blocked"] += 1

        # E1_GrandHybrid_Fixed_Causal — explicitly visible BLOCKED_FEATURE_GAP until bg291/168h/PyTorch ready!
        record_prospective_forecast(
            PROSP_DB_PATH,
            model_version=CHALLENGER_ID,
            model_checksum_sha256=e1_sha,
            city=city,
            cutoff_tag=cutoff_tag,
            issued_at_ist=now_ist,
            target_date_ist=target_d,
            obs_availability_ts=obs_ts,
            input_sources=["data_gov_in_cpcb_realtime", "open_meteo_nwp", "nasa_firms_nrt"],
            features_present=pr["features_present"],
            features_total=384,
            predicted_aqi=None,
            inference_latency_ms=0.0,
            memory_mb=_rss_mb(),
            data_quality_status="blocked_not_live_ready",
            status="BLOCKED_FEATURE_GAP",
            missing_mandatory_features=["t1sp_bg291_401_stations", "tensor_168h_continuous", "pytorch_runtime"],
            notes="E1 awaits approved bg291 station expansion, 168h continuity, and PyTorch worker.",
        )
        out_counts["e1_blocked"] += 1

        # V3.9_RT_Snapshot_Hybrid — actual deployed operational model evaluated SEPARATELY
        # (Uses only genuine live OGD snapshot + Open-Meteo telemetry via real predict_v39_rt_live)
        try:
            with sqlite3.connect(str(DATABASE_PATH), timeout=15) as con:
                c_row = con.execute(
                    """
                    SELECT cpcb_aqi, pm25_conc, pm10_conc, no2_conc, so2_conc, co_conc, o3_conc,
                           station_count, last_update_ist
                    FROM v39_cpcb_hourly_store
                    WHERE city=? AND obs_date_ist=? AND obs_hour_ist<=22
                    ORDER BY obs_hour_ist DESC LIMIT 1
                    """,
                    (city, issue_d),
                ).fetchone()
            if c_row and c_row[0] is not None:
                import joblib
                from src.v39_rt_hybrid_model import predict_v39_rt_live
                from src.weather_fetcher import fetch_recent_city_observations

                v39_b_path = PROJECT_ROOT / "reports" / "v39_opt" / "v39_rt_hybrid_bundle.joblib"
                if v39_b_path.exists():
                    if not hasattr(run_prospective_e1_v381_cycle, "_v39_bundle"):
                        run_prospective_e1_v381_cycle._v39_bundle = joblib.load(v39_b_path)
                    b39 = run_prospective_e1_v381_cycle._v39_bundle
                    ops_obs_ts = c_row[8]
                    live_obs = fetch_recent_city_observations(city, past_days=10)
                    rt_city = {
                        "cpcb_aqi": float(c_row[0]),
                        "concentrations": {
                            "PM2.5": c_row[1], "PM10": c_row[2], "NO2": c_row[3],
                            "SO2": c_row[4], "CO": c_row[5], "O3": c_row[6],
                        },
                        "station_count": int(c_row[7] or 1),
                        "is_stale": False,
                    }
                    t_o0 = time.time()
                    op_out = predict_v39_rt_live(
                        bundle=b39,
                        live_bundle=live_obs,
                        rt_cpcb_city=rt_city,
                        city=city,
                        reference_date=issue_d,
                        use_sensitive=False,
                    )
                    x_rt = op_out["X_rt"]
                    n_pres = int(x_rt.iloc[0].notna().sum())
                    n_tot = int(x_rt.shape[1])
                    pr_arr = op_out["probs"]
                    iv80 = op_out.get("interval_80") or {}
                    record_prospective_forecast(
                        PROSP_DB_PATH,
                        model_version=DEPLOYED_OPS_ID,
                        model_checksum_sha256=v39_sha,
                        city=city,
                        cutoff_tag=cutoff_tag,
                        issued_at_ist=now_ist,
                        target_date_ist=target_d,
                        obs_availability_ts=ops_obs_ts,
                        input_sources=["data_gov_in_cpcb_realtime", "open_meteo_cams_proxy", "open_meteo_nwp"],
                        features_present=n_pres,
                        features_total=n_tot,
                        predicted_aqi=float(op_out["pred_aqi"]),
                        predicted_category=get_cpcb_category(op_out["pred_aqi"]).get("category"),
                        ci_low_80=iv80.get("low"),
                        ci_high_80=iv80.get("high"),
                        probs={"low": round(float(pr_arr[0]), 4), "mod": round(float(pr_arr[1]), 4), "high": round(float(pr_arr[2]), 4)},
                        inference_latency_ms=(time.time() - t_o0) * 1000.0,
                        memory_mb=_rss_mb(),
                        data_quality_status="live_operational_tier",
                        status="ISSUED",
                        min_parity_frac=0.50,
                        notes="Separate deployed operational tier (never relabeled as frozen V3.8.1 or E1).",
                    )
                    out_counts["v39_issued"] += 1
        except Exception as exc:
            out_counts["v39_failed"] += 1
            record_prospective_forecast(
                PROSP_DB_PATH,
                model_version=DEPLOYED_OPS_ID,
                model_checksum_sha256=v39_sha,
                city=city,
                cutoff_tag=cutoff_tag,
                issued_at_ist=now_ist,
                target_date_ist=target_d,
                obs_availability_ts=obs_ts,
                input_sources=["data_gov_in_cpcb_realtime"],
                features_present=0,
                features_total=143,
                predicted_aqi=None,
                inference_latency_ms=0.0,
                memory_mb=_rss_mb(),
                data_quality_status="ops_inference_unavailable",
                status="FAILED_API",
                notes=f"V3.9 RT inference error: {str(exc)[:180]}",
            )

    return {"ok": True, "mode": cutoff_tag, "reconciled": rec_counts, "e1_v381_audit": out_counts, "rss_mb": _rss_mb()}


def main() -> None:
    parser = argparse.ArgumentParser(description="AirSeva continuous hourly CPCB & CTM forecast collector")
    parser.add_argument("--once", action="store_true", help="Run a single collection tick and exit")
    parser.add_argument("--status", action="store_true", help="Print collector status & 1/3/7d trend readiness")
    parser.add_argument("--loop", action="store_true", help="Run continuously every --interval-sec seconds")
    parser.add_argument("--interval-sec", type=int, default=3600, help="Seconds between ticks in --loop mode")
    parser.add_argument("--skip-forecasts", action="store_true", help="Collect OGD CPCB only (skip NWP/CAMS archive)")
    parser.add_argument("--include-silam", action="store_true", help="Also archive FMI SILAM 00Z t+1 point runs")
    parser.add_argument("--log-prospective", action="store_true", help="Reconcile paired V3.8.1 vs V3.12 shadow log every tick and log at 23:00 IST")
    parser.add_argument("--log-e1-prospective", action="store_true", help="Initialize/reconcile/audit independent V3.8.1 vs E1 (+V3.9 separate) DB")
    parser.add_argument("--audit-v381-parity", action="store_true", help="Force an immediate V3.8.1/E1 parity audit snapshot")
    parser.add_argument("--include-bg292-parquet", action="store_true", help="Also archive all-India/bg292 OGD pilot tick into Zstd-compressed daily Parquet")
    parser.add_argument("--snapshot-shadow-now", action="store_true", help="Also capture a tagged pre23_shadow_snapshot when hour != 23")
    args = parser.parse_args()

    if args.status:
        print(json.dumps(get_collector_status(), indent=2))
        return

    # Single-instance advisory lock so overlapping cron/launchd ticks exit cleanly
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock_fh = open(LOCK_PATH, "w", encoding="utf-8")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock_fh.write(f"pid={__import__('os').getpid()} started={datetime.now(IST_TZ).isoformat()}\n")
        lock_fh.flush()
    except BlockingIOError:
        print(json.dumps({"ok": True, "skipped": "another_collector_instance_running"}), flush=True)
        return

    def _run_once() -> Dict[str, Any]:
        res = run_collection_cycle(
            archive_forecasts=not args.skip_forecasts,
            include_silam=args.include_silam,
            log_prospective=args.log_prospective,
            force_shadow_snapshot=args.snapshot_shadow_now,
        )
        if args.log_e1_prospective or args.audit_v381_parity:
            res["e1_prospective"] = run_prospective_e1_v381_cycle(force_audit_now=args.audit_v381_parity)
        if args.include_bg292_parquet:
            from src.bg292_pilot_archiver import archive_bg292_ogd_tick_zstd
            res["bg292_zstd_pilot"] = archive_bg292_ogd_tick_zstd()
        return res

    try:
        if args.loop:
            while True:
                try:
                    print(json.dumps(_run_once()), flush=True)
                except Exception as exc:
                    print(json.dumps({"ok": False, "error": str(exc)}), flush=True)
                time.sleep(max(300, int(args.interval_sec)))
        else:
            print(json.dumps(_run_once(), indent=2), flush=True)
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            lock_fh.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
