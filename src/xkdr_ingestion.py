"""
Incremental XKDR India Air Quality Database ingestion and dataset validation pipeline.

Reads XKDR_API_KEY strictly from environment / .env (never hardcoded, printed, or logged).
Downloads stations, parameters, and monthly Parquet files (2015-01 through latest 2026),
filters cleanly to target AirSeva cities via DuckDB, aligns timestamps to IST, audits units,
duplicates, and sensor anomalies, and produces a verified validation report.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
XKDR_CACHE_DIR = PROJECT_ROOT / "data" / "xkdr_cache"
MEAS_CACHE_DIR = XKDR_CACHE_DIR / "measurements"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TARGET_CITIES: List[str] = [
    "Ahmedabad",
    "Aizawl",
    "Amaravati",
    "Amritsar",
    "Bengaluru",
    "Bhopal",
    "Brajrajnagar",
    "Chandigarh",
    "Chennai",
    "Coimbatore",
    "Delhi",
    "Ernakulam",
    "Gurugram",
    "Guwahati",
    "Hyderabad",
    "Jaipur",
    "Jorapokhar",
    "Kochi",
    "Kolkata",
    "Lucknow",
    "Mumbai",
    "Patna",
    "Shillong",
    "Talcher",
    "Thiruvananthapuram",
    "Vijayawada",
    "Visakhapatnam",
]

TARGET_PARAMETERS: List[str] = [
    "PM2.5",
    "PM10",
    "NO2",
    "SO2",
    "CO",
    "Ozone",
    "NH3",
    "NO",
    "NOx",
    "Benzene",
    "Toluene",
    "WS",
    "WD",
    "RH",
    "AT",
    "SR",
    "RF",
    "TOT-RF",
    "BP",
]

# Hard physical upper sensor plausibility bounds (preserve genuine severe Diwali smog spikes,
# only catching corrupt hardware overflows like 99999 or negative concentrations).
HARD_SENSOR_BOUNDS: Dict[str, tuple[float, float]] = {
    "PM2.5": (0.0, 2500.0),
    "PM10": (0.0, 3500.0),
    "NO2": (0.0, 1500.0),
    "NO": (0.0, 1500.0),
    "NOx": (0.0, 2000.0),
    "SO2": (0.0, 2000.0),
    "CO": (0.0, 100.0),
    "Ozone": (0.0, 1000.0),
    "NH3": (0.0, 1500.0),
    "Benzene": (0.0, 1000.0),
    "Toluene": (0.0, 2000.0),
    "WS": (0.0, 60.0),
    "WD": (0.0, 360.0),
    "RH": (0.0, 100.0),
    "AT": (-25.0, 55.0),
    "SR": (0.0, 1600.0),
    "RF": (0.0, 500.0),
    "TOT-RF": (0.0, 5000.0),
    "BP": (500.0, 1100.0),
}

_MANIFEST_LOCK = threading.Lock()


def load_env_value(var_name: str = "XKDR_API_KEY") -> str:
    """Safely load an env variable from os.environ or PROJECT_ROOT/.env without logging secrets."""
    val = os.environ.get(var_name, "").strip()
    if val:
        return val
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == var_name:
                parsed = v.strip().strip('"').strip("'")
                if parsed:
                    os.environ[var_name] = parsed
                    return parsed
    return ""


def _xkdr_curl_json(endpoint: str, api_key: str, timeout: int = 30) -> Any:
    """Call XKDR JSON endpoint passing Bearer token via stdin curl config."""
    url = endpoint if endpoint.startswith("http") else f"https://airquality.xkdr.org{endpoint}"
    cfg = f'url = "{url}"\nheader = "Authorization: Bearer {api_key}"\n'
    res = subprocess.run(
        ["curl", "-sS", "-f", "-m", str(timeout), "-K", "-"],
        input=cfg,
        text=True,
        capture_output=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"XKDR request failed ({res.returncode}) for {endpoint}: {res.stderr.strip()[:200]}")
    return json.loads(res.stdout)


def _xkdr_download_file(remote_key: str, dest_path: Path, api_key: str, timeout: int = 180) -> None:
    """Download an XKDR bulk Parquet file using stdin curl config (safe from ps/log exposure)."""
    url = f"https://airquality.xkdr.org/v1/files/{remote_key}"
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".tmp")
    cfg = (
        f'url = "{url}"\n'
        f'header = "Authorization: Bearer {api_key}"\n'
        f'output = "{tmp_path}"\n'
        "fail\n"
        "retry = 2\n"
        "retry-delay = 2\n"
    )
    res = subprocess.run(
        ["curl", "-sS", "-m", str(timeout), "-K", "-"],
        input=cfg,
        text=True,
        capture_output=True,
    )
    if res.returncode != 0 or not tmp_path.exists() or tmp_path.stat().st_size == 0:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Download failed for {remote_key}: rc={res.returncode} {res.stderr.strip()[:160]}")
    tmp_path.replace(dest_path)


def _load_manifest() -> Dict[str, Any]:
    manifest_path = XKDR_CACHE_DIR / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    return {"schema_version": "v3", "months": {}}


def _save_manifest(manifest: Dict[str, Any]) -> None:
    manifest_path = XKDR_CACHE_DIR / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(manifest_path)


def _process_one_month(
    file_entry: Dict[str, Any],
    api_key: str,
    cities: List[str],
    params: List[str],
    force: bool = False,
) -> Dict[str, Any]:
    """Download one XKDR monthly Parquet, filter to target cities/params, align IST, dedupe, and cache."""
    year = int(file_entry["year"])
    month = int(file_entry["month"])
    remote_key = file_entry["key"]
    expected_raw_rows = int(file_entry.get("rows", 0))
    ym_tag = f"{year:04d}_{month:02d}"
    out_parquet = MEAS_CACHE_DIR / f"{ym_tag}.parquet"

    with _MANIFEST_LOCK:
        manifest = _load_manifest()
        prev = manifest.get("months", {}).get(ym_tag)
    if (
        not force
        and prev is not None
        and out_parquet.exists()
        and out_parquet.stat().st_size > 0
        and prev.get("expected_raw_rows") == expected_raw_rows
        and prev.get("remote_key") == remote_key
    ):
        return {**prev, "ym": ym_tag, "cached": True}

    t0 = time.time()
    tmp_dir = XKDR_CACHE_DIR / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=tmp_dir, suffix=".parquet", delete=False) as tf:
        raw_tmp = Path(tf.name)

    try:
        _xkdr_download_file(remote_key, raw_tmp, api_key=api_key, timeout=180)
        city_sql = ", ".join(f"'{c.replace(chr(39), chr(39)*2)}'" for c in cities)
        param_sql = ", ".join(f"'{p.replace(chr(39), chr(39)*2)}'" for p in params)

        con = duckdb.connect(":memory:")
        con.execute("PRAGMA threads=2;")

        stats = con.execute(
            f"""
            SELECT
                COUNT(*) AS raw_total,
                SUM(CASE WHEN city_name IN ({city_sql}) THEN 1 ELSE 0 END) AS city_match_rows,
                SUM(CASE WHEN city_name IN ({city_sql}) AND parameter_name IN ({param_sql}) THEN 1 ELSE 0 END) AS target_rows_pre_dedupe
            FROM read_parquet('{raw_tmp}')
            """
        ).fetchone()

        # Align us_embassy UTC hh:30 (+05:30 -> IST hh:00) vs cpcb_caaqm (already naive IST),
        # deduplicate exact (station_id, parameter_name, collected_at_ist), and store clean snappy Parquet.
        tmp_out = out_parquet.with_suffix(".tmp.parquet")
        tmp_out.parent.mkdir(parents=True, exist_ok=True)
        con.execute(
            f"""
            COPY (
                SELECT
                    station_id,
                    station_name,
                    state_name,
                    city_name,
                    parameter_name,
                    unit,
                    CASE
                        WHEN source = 'us_embassy' THEN (collected_at + INTERVAL 330 MINUTE)
                        ELSE collected_at
                    END AS collected_at_ist,
                    collected_at AS collected_at_raw,
                    ANY_VALUE(value) AS value,
                    source
                FROM read_parquet('{raw_tmp}')
                WHERE city_name IN ({city_sql})
                  AND parameter_name IN ({param_sql})
                  AND value IS NOT NULL
                  AND NOT isnan(value)
                GROUP BY
                    station_id,
                    station_name,
                    state_name,
                    city_name,
                    parameter_name,
                    unit,
                    collected_at_ist,
                    collected_at_raw,
                    source
                ORDER BY city_name, source, collected_at_ist, station_id, parameter_name
            ) TO '{tmp_out}' (FORMAT PARQUET, COMPRESSION SNAPPY);
            """
        )
        filtered_rows = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{tmp_out}')").fetchone()[0])
        con.close()
        tmp_out.replace(out_parquet)

        entry = {
            "ym": ym_tag,
            "year": year,
            "month": month,
            "remote_key": remote_key,
            "expected_raw_rows": expected_raw_rows,
            "observed_raw_rows": int(stats[0]),
            "city_match_rows": int(stats[1] or 0),
            "target_rows_pre_dedupe": int(stats[2] or 0),
            "cached_filtered_rows": filtered_rows,
            "duplicates_or_nulls_dropped": int(stats[2] or 0) - filtered_rows,
            "cached_bytes": int(out_parquet.stat().st_size),
            "elapsed_sec": round(time.time() - t0, 2),
            "cached": False,
        }
        with _MANIFEST_LOCK:
            manifest = _load_manifest()
            manifest.setdefault("months", {})[ym_tag] = entry
            _save_manifest(manifest)
        return entry
    finally:
        if raw_tmp.exists():
            raw_tmp.unlink(missing_ok=True)


def sync_xkdr_dataset(
    start_year: int = 2015,
    end_year: int = 2026,
    max_workers: int = 6,
    force: bool = False,
) -> Dict[str, Any]:
    """Download, incrementally cache, and verify XKDR station, parameter, and 2015-2026 monthly Parquet files."""
    api_key = load_env_value("XKDR_API_KEY")
    if not api_key:
        raise RuntimeError("XKDR_API_KEY is not configured in environment or AirSeva/.env.")

    meta = _xkdr_curl_json("/v1/meta", api_key)
    tier = meta.get("your_tier")
    if tier != "full":
        raise RuntimeError(f"Expected XKDR tier 'full' for multi-year archive, got {tier!r}.")

    XKDR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    MEAS_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Always refresh lightweight reference tables (stations.parquet ~33 KB, parameters.parquet ~1.5 KB)
    _xkdr_download_file("v1/stations.parquet", XKDR_CACHE_DIR / "stations.parquet", api_key)
    _xkdr_download_file("v1/parameters.parquet", XKDR_CACHE_DIR / "parameters.parquet", api_key)

    files_resp = _xkdr_curl_json("/v1/files", api_key)
    meas_files = [
        f
        for f in files_resp.get("files", [])
        if f.get("kind") == "measurements" and start_year <= int(f.get("year", 0)) <= end_year
    ]
    meas_files.sort(key=lambda x: (int(x["year"]), int(x["month"])))

    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    t_all = time.time()

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {
            pool.submit(_process_one_month, f, api_key, TARGET_CITIES, TARGET_PARAMETERS, force): f
            for f in meas_files
        }
        done_count = 0
        for fut in as_completed(future_map):
            f_meta = future_map[fut]
            done_count += 1
            try:
                res = fut.result()
                results.append(res)
                status_txt = "cached" if res["cached"] else f"{res['elapsed_sec']}s"
                if done_count % 20 == 0 or done_count == len(meas_files):
                    print(
                        f"  [{done_count}/{len(meas_files)}] {res['ym']} "
                        f"rows={res['cached_filtered_rows']:,} ({status_txt})"
                    )
            except Exception as exc:
                errors.append({"key": f_meta["key"], "error": str(exc)})
                print(f"  [ERROR] {f_meta['key']}: {exc}")

    # Persist metadata & provenance snapshot
    with _MANIFEST_LOCK:
        manifest = _load_manifest()
        manifest["xkdr_meta"] = {
            "schema_version": meta.get("schema_version"),
            "exported_at": meta.get("exported_at"),
            "tier": tier,
            "total_xkdr_rows": meta.get("measurements", {}).get("rows"),
            "first_month": meta.get("measurements", {}).get("first_month"),
            "last_month": meta.get("measurements", {}).get("last_month"),
            "synced_at_utc": datetime.now(timezone.utc).isoformat(),
            "target_cities": TARGET_CITIES,
            "target_parameters": TARGET_PARAMETERS,
        }
        _save_manifest(manifest)

    if errors:
        raise RuntimeError(f"XKDR sync encountered {len(errors)} monthly file errors: {errors[:3]}")

    results.sort(key=lambda r: r["ym"])
    return {
        "months_processed": len(results),
        "months_newly_downloaded": sum(1 for r in results if not r.get("cached")),
        "total_cached_rows": sum(r["cached_filtered_rows"] for r in results),
        "total_cached_mb": round(sum(r["cached_bytes"] for r in results) / (1024 * 1024), 2),
        "elapsed_sec": round(time.time() - t_all, 2),
        "exported_at": meta.get("exported_at"),
    }


def validate_xkdr_cache() -> Dict[str, Any]:
    """
    Run full dataset validation over cached XKDR Parquet files BEFORE any feature engineering/modeling:
    - Exact schema and unit consistency audit
    - Bounds / anomaly counts (without stripping extreme Diwali/winter pollution events)
    - Source breakdown (cpcb_caaqm vs us_embassy)
    - City x Year day/hour coverage matrix across all 27 target cities (2015-2026)
    """
    parquet_glob = str(MEAS_CACHE_DIR / "*.parquet")
    stations_pq = str(XKDR_CACHE_DIR / "stations.parquet")
    manifest = _load_manifest()

    con = duckdb.connect(":memory:")
    con.execute("PRAGMA threads=4;")

    total_summary = con.execute(
        f"""
        SELECT
            COUNT(*) AS total_rows,
            COUNT(DISTINCT station_id) AS distinct_stations,
            COUNT(DISTINCT city_name) AS distinct_cities,
            MIN(collected_at_ist)::VARCHAR AS min_ts_ist,
            MAX(collected_at_ist)::VARCHAR AS max_ts_ist,
            SUM(CASE WHEN source='cpcb_caaqm' THEN 1 ELSE 0 END) AS cpcb_rows,
            SUM(CASE WHEN source='us_embassy' THEN 1 ELSE 0 END) AS embassy_rows
        FROM read_parquet('{parquet_glob}')
        """
    ).fetchone()

    # Check exact (station_id, parameter_name, collected_at_ist) duplicates across monthly boundaries
    dup_count = int(
        con.execute(
            f"""
            SELECT COUNT(*) - COUNT(DISTINCT (station_id || '|' || parameter_name || '|' || CAST(collected_at_ist AS VARCHAR)))
            FROM read_parquet('{parquet_glob}')
            """
        ).fetchone()[0]
    )

    # Unit & anomaly audit by parameter
    param_audit_rows = []
    raw_param_stats = con.execute(
        f"""
        SELECT
            parameter_name,
            LIST(DISTINCT unit) AS units,
            COUNT(*) AS n_rows,
            MIN(value) AS min_val,
            quantile_cont(value, 0.5) AS median_val,
            quantile_cont(value, 0.99) AS p99_val,
            MAX(value) AS max_val,
            SUM(CASE WHEN value < 0 THEN 1 ELSE 0 END) AS negative_count
        FROM read_parquet('{parquet_glob}')
        GROUP BY parameter_name
        ORDER BY n_rows DESC
        """
    ).fetchall()

    for pname, units, n_rows, vmin, med, p99, vmax, neg_cnt in raw_param_stats:
        lo, hi = HARD_SENSOR_BOUNDS.get(pname, (-1e9, 1e9))
        out_of_bounds = int(
            con.execute(
                f"""
                SELECT COUNT(*) FROM read_parquet('{parquet_glob}')
                WHERE parameter_name = ? AND (value < ? OR value > ?)
                """,
                [pname, lo, hi],
            ).fetchone()[0]
        )
        param_audit_rows.append(
            {
                "parameter_name": pname,
                "units": units,
                "unit_consistent": len(units) == 1,
                "n_rows": int(n_rows),
                "min_val": round(float(vmin), 4) if vmin is not None else None,
                "median_val": round(float(med), 4) if med is not None else None,
                "p99_val": round(float(p99), 4) if p99 is not None else None,
                "max_val": round(float(vmax), 4) if vmax is not None else None,
                "negative_count": int(neg_cnt),
                "hard_bounds": [lo, hi],
                "out_of_hard_bounds_count": out_of_bounds,
                "out_of_hard_bounds_pct": round(100.0 * out_of_bounds / max(1, int(n_rows)), 4),
            }
        )

    # CPCB-only city x year station-day coverage (for core pollutants PM2.5/PM10/NO2/SO2/CO/Ozone)
    city_year_df = con.execute(
        f"""
        SELECT
            city_name,
            EXTRACT(YEAR FROM collected_at_ist)::INT AS year,
            COUNT(DISTINCT CAST(collected_at_ist AS DATE)) AS active_days,
            COUNT(DISTINCT CASE WHEN parameter_name = 'PM2.5' THEN CAST(collected_at_ist AS DATE) END) AS pm25_days,
            COUNT(DISTINCT CASE WHEN parameter_name = 'PM10' THEN CAST(collected_at_ist AS DATE) END) AS pm10_days,
            COUNT(DISTINCT station_id) AS active_stations
        FROM read_parquet('{parquet_glob}')
        WHERE source = 'cpcb_caaqm'
        GROUP BY city_name, year
        ORDER BY city_name, year
        """
    ).fetchdf()

    city_summary_df = con.execute(
        f"""
        SELECT
            city_name,
            ANY_VALUE(state_name) AS state_name,
            COUNT(DISTINCT station_id) AS cpcb_stations,
            MIN(CAST(collected_at_ist AS DATE))::VARCHAR AS first_date,
            MAX(CAST(collected_at_ist AS DATE))::VARCHAR AS last_date,
            COUNT(DISTINCT CAST(collected_at_ist AS DATE)) AS total_active_days,
            COUNT(DISTINCT CASE WHEN EXTRACT(YEAR FROM collected_at_ist) BETWEEN 2015 AND 2023 THEN CAST(collected_at_ist AS DATE) END) AS days_2015_2023,
            COUNT(DISTINCT CASE WHEN EXTRACT(YEAR FROM collected_at_ist) = 2024 THEN CAST(collected_at_ist AS DATE) END) AS days_2024,
            COUNT(DISTINCT CASE WHEN EXTRACT(YEAR FROM collected_at_ist) >= 2025 THEN CAST(collected_at_ist AS DATE) END) AS days_2025_2026
        FROM read_parquet('{parquet_glob}')
        WHERE source = 'cpcb_caaqm'
        GROUP BY city_name
        ORDER BY city_name
        """
    ).fetchdf()

    station_meta_df = con.execute(
        f"""
        SELECT city_name, state_name, COUNT(*) AS registered_cpcb_stations,
               AVG(latitude) AS mean_lat, AVG(longitude) AS mean_lon
        FROM read_parquet('{stations_pq}')
        WHERE city_name IN ({", ".join(f"'{c}'" for c in TARGET_CITIES)})
          AND source = 'cpcb_caaqm'
        GROUP BY city_name, state_name
        ORDER BY city_name
        """
    ).fetchdf()
    con.close()

    report = {
        "attribution": {
            "source_name": "xKDR India Air Quality Database",
            "website": "https://airquality.xkdr.org/",
            "api_docs": "https://github.com/xKDR/Air-Quality-Database/blob/main/docs/PUBLIC_API.md",
            "xkdr_exported_at": manifest.get("xkdr_meta", {}).get("exported_at"),
        },
        "cache_summary": {
            "total_rows": int(total_summary[0]),
            "distinct_stations": int(total_summary[1]),
            "distinct_cities": int(total_summary[2]),
            "min_ts_ist": total_summary[3],
            "max_ts_ist": total_summary[4],
            "cpcb_caaqm_rows": int(total_summary[5]),
            "us_embassy_rows": int(total_summary[6]),
            "cross_month_duplicate_keys": dup_count,
            "months_cached": len(manifest.get("months", {})),
        },
        "parameter_audit": param_audit_rows,
        "city_coverage_summary": city_summary_df.to_dict(orient="records"),
        "city_year_matrix": city_year_df.to_dict(orient="records"),
        "station_metadata_summary": station_meta_df.to_dict(orient="records"),
    }

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_report = DATA_PROCESSED_DIR / "xkdr_validation_report.json"
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
