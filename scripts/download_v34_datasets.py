"""
AirSeva V3.4 — Step 1 Data Acquisition Script:
1. Fast Open-Meteo Historical Forecast Daily Extremes (`2022-01-01 .. 2026-11-30`):
   - `temperature_2m_max`, `temperature_2m_min`, `wind_speed_10m_max`,
     `wind_gusts_10m_max`, `shortwave_radiation_sum` across all 27 cities.
2. Live Operational Probe (`today / tomorrow`):
   - FMI SILAM Global CTM latest `00Z` run + Open-Meteo CAMS `forecast_days=4` (`t+1..t+3`).
3. Archived Zero-Leakage FMI SILAM Global CTM `00Z` `t+1` Forecasts (`2026-09-08 .. 2026-11-08`):
   - For each target date `d`, strictly fetches `RUN_{d-1}T00:00:00Z` (`27 cities x 62 days`).
   - Saves per-day resumable cache under `data/silam_cache/` and master Parquet:
     `data/processed/v34_silam_ctm_sep_nov_2026.parquet`.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CITY_COORDS  # noqa: E402
from scripts.complete_v33_datasets import fetch_or_load_chunk  # noqa: E402
from src.v3_weather_pipeline import WX_CACHE_DIR  # noqa: E402
from src.v34_ctm_fetcher import (  # noqa: E402
    SILAM_CACHE_DIR,
    extract_live_cams_future_forecasts,
    fetch_silam_point_forecast,
)
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

BACKFILL_DIR = WX_CACHE_DIR / "v3_backfill"


def _curl_om_json_safe(url: str, min_sleep: float = 2.0) -> List[Dict[str, Any]]:
    for attempt in range(6):
        r = subprocess.run(["curl", "-sS", "-m", "60", url], text=True, capture_output=True)
        txt = (r.stdout or "").strip()
        if txt:
            try:
                d = json.loads(txt)
            except json.JSONDecodeError:
                print(f"  [OM Retry] Truncated JSON (len={len(txt)}), retry {attempt+1}/6...", flush=True)
                time.sleep(5 + attempt * 3)
                continue
            if isinstance(d, dict) and d.get("error"):
                reason = str(d.get("reason", ""))
                if "Minutely" in reason or "rate limit" in reason.lower():
                    print(f"  [OM Rate-Limit] {reason}; sleeping 65s...", flush=True)
                    time.sleep(65)
                    continue
                raise RuntimeError(f"Open-Meteo API error: {reason}")
            time.sleep(min_sleep)
            return d if isinstance(d, list) else [d]
        time.sleep(4)
    raise RuntimeError(f"Open-Meteo request failed cleanly after retries: {url[:120]}")


def download_nwp_daily_extremes() -> pd.DataFrame:
    cities = sorted(CITY_COORDS.keys())
    batches = [cities[i : i + 9] for i in range(0, len(cities), 9)]
    year_spans = [
        ("2022", "2022-01-01", "2022-12-31"),
        ("2023", "2023-01-01", "2023-12-31"),
        ("2024", "2024-01-01", "2024-12-31"),
        ("2025", "2025-01-01", "2025-12-31"),
        ("2026", "2026-01-01", "2026-11-30"),
    ]
    fc_vars = [
        "temperature_2m_max",
        "temperature_2m_min",
        "wind_speed_10m_max",
        "wind_gusts_10m_max",
        "shortwave_radiation_sum",
    ]
    frames: List[pd.DataFrame] = []
    for ytag, sd, ed in year_spans:
        for bi, b_cities in enumerate(batches, 1):
            def _do_batch(b_c=b_cities, s_d=sd, e_d=ed):
                lats = ",".join(str(CITY_COORDS[c]["lat"]) for c in b_c)
                lons = ",".join(str(CITY_COORDS[c]["lon"]) for c in b_c)
                url = (
                    f"https://historical-forecast-api.open-meteo.com/v1/forecast?"
                    f"latitude={lats}&longitude={lons}"
                    f"&start_date={s_d}&end_date={e_d}"
                    f"&daily={','.join(fc_vars)}&timezone=Asia%2FKolkata"
                )
                items = _curl_om_json_safe(url, min_sleep=2.0)
                out = []
                for c, it in zip(b_c, items):
                    dy = it.get("daily", {}) or {}
                    dates = dy.get("time", [])
                    if not dates:
                        continue
                    dfd = pd.DataFrame({"City": c, "Date": dates})
                    for col in fc_vars:
                        dfd[f"fc_{col}"] = pd.to_numeric(dy.get(col, []), errors="coerce")
                    out.append(dfd)
                return pd.concat(out, ignore_index=True)

            dfc = fetch_or_load_chunk(BACKFILL_DIR, f"nwp_daily_ext_{ytag}_b{bi}", _do_batch)
            frames.append(dfc)
        print(f"[NWP Extremes] Year {ytag} ready (3 batches)", flush=True)

    df_all = pd.concat(frames, ignore_index=True).drop_duplicates(["City", "Date"]).sort_values(["City", "Date"]).reset_index(drop=True)
    out_pq = WX_CACHE_DIR / "v34_nwp_daily_extremes_2022_2026.parquet"
    tmp = out_pq.with_suffix(".tmp.parquet")
    df_all.to_parquet(tmp, index=False)
    tmp.replace(out_pq)
    print(f"Saved {out_pq}: {len(df_all):,} rows | cities={df_all['City'].nunique()} | non-null wind_max={df_all['fc_wind_speed_10m_max'].notna().mean()*100:.1f}%", flush=True)
    return df_all


def probe_live_ctm_and_cams() -> Dict[str, Any]:
    r = subprocess.run(
        ["curl", "-sS", "-m", "20", "https://thredds.silam.fmi.fi/thredds/catalog/silam_glob_v6_1_sfc/runs/catalog.xml"],
        text=True,
        capture_output=True,
    )
    runs = sorted(set(re.findall(r"RUN_(\d{4}-\d{2}-\d{2})T00:00:00Z", r.stdout or "")))
    latest_run = runs[-1] if runs else None
    ist_tz = timezone(timedelta(hours=5, minutes=30))
    now_ist = datetime.now(ist_tz)
    tomorrow_str = (now_ist + timedelta(days=1)).strftime("%Y-%m-%d")

    sample_cities = ["Delhi", "Visakhapatnam", "Mumbai", "Bengaluru", "Patna"]
    silam_live: Dict[str, Any] = {}
    cams_live: Dict[str, Any] = {}

    for c in sample_cities:
        if latest_run:
            rec = fetch_silam_point_forecast(c, latest_run, tomorrow_str, timeout=20)
            if rec:
                silam_live[c] = rec
        lat = CITY_COORDS[c]["lat"]
        lon = CITY_COORDS[c]["lon"]
        url = (
            f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={lat}&longitude={lon}"
            f"&hourly=pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone,dust,aerosol_optical_depth"
            f"&past_days=2&forecast_days=4&timezone=Asia/Kolkata"
        )
        rc = subprocess.run(["curl", "-sS", "-m", "20", url], text=True, capture_output=True)
        try:
            aq_json = json.loads(rc.stdout or "{}")
            cams_live[c] = extract_live_cams_future_forecasts(aq_json, now_ist)
        except Exception:
            cams_live[c] = {}

    summary = {
        "probed_at_ist": now_ist.isoformat(),
        "silam_available_runs_count": len(runs),
        "silam_first_run": runs[0] if runs else None,
        "silam_latest_run": latest_run,
        "target_date_probed": tomorrow_str,
        "silam_live_sample": silam_live,
        "cams_forecast_days4_sample": cams_live,
    }
    out_dir = PROJECT_ROOT / "reports" / "v34_opt"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "v34_live_ctm_probe.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Live Probe] SILAM runs={len(runs)} (latest={latest_run}), CAMS t+1..t+3 extracted for {len(cams_live)}/5 cities -> {out_json}", flush=True)
    return summary


def download_silam_archive_fast(
    start_target_date: str = "2026-09-08",
    end_target_date: str = "2026-11-08",
    max_workers: int = 14,
) -> pd.DataFrame:
    SILAM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_pq = DATA_PROCESSED_DIR / "v34_silam_ctm_sep_nov_2026.parquet"
    cities = sorted(CITY_COORDS.keys())
    dates = pd.date_range(start_target_date, end_target_date, freq="D")

    rows: List[pd.DataFrame] = []
    # Check existing cache first
    missing_tasks = []
    cached_by_date: Dict[str, pd.DataFrame] = {}
    for td in dates:
        td_str = td.strftime("%Y-%m-%d")
        day_pq = SILAM_CACHE_DIR / f"silam_t1_{td_str}.parquet"
        if day_pq.exists() and day_pq.stat().st_size > 0:
            dfc = pd.read_parquet(day_pq)
            if len(dfc) >= 25:
                cached_by_date[td_str] = dfc
                continue
        run_str = (td - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        for c in cities:
            missing_tasks.append((c, run_str, td_str))

    print(f"[SILAM Archive] Cached dates={len(cached_by_date)}/{len(dates)}, remaining HTTP point fetches={len(missing_tasks)}", flush=True)

    if missing_tasks:
        def _fetch_retry(task):
            c, run_str, td_str = task
            for attempt in range(2):
                rec = fetch_silam_point_forecast(c, run_str, td_str, timeout=22)
                if rec:
                    return td_str, rec
                time.sleep(0.5)
            return td_str, None

        by_date: Dict[str, List[Dict[str, Any]]] = {}
        done_cnt = 0
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_fetch_retry, t) for t in missing_tasks]
            for f in as_completed(futs):
                td_str, rec = f.result()
                done_cnt += 1
                if rec:
                    by_date.setdefault(td_str, []).append(rec)
                if done_cnt % 135 == 0 or done_cnt == len(missing_tasks):
                    print(f"  SILAM progress: {done_cnt}/{len(missing_tasks)} point requests complete", flush=True)

        for td_str, recs in sorted(by_date.items()):
            if recs:
                df_d = pd.DataFrame(recs)
                day_pq = SILAM_CACHE_DIR / f"silam_t1_{td_str}.parquet"
                tmp = day_pq.with_suffix(".tmp.parquet")
                df_d.to_parquet(tmp, index=False)
                tmp.replace(day_pq)
                cached_by_date[td_str] = df_d

    for td_str in sorted(cached_by_date.keys()):
        rows.append(cached_by_date[td_str])

    if not rows:
        return pd.DataFrame()
    df_all = pd.concat(rows, ignore_index=True).drop_duplicates(["City", "Date"]).sort_values(["Date", "City"]).reset_index(drop=True)
    tmp_out = out_pq.with_suffix(".tmp.parquet")
    df_all.to_parquet(tmp_out, index=False)
    tmp_out.replace(out_pq)
    print(f"Saved {out_pq}: {len(df_all):,} rows | dates={df_all['Date'].nunique()} | cities={df_all['City'].nunique()}", flush=True)
    return df_all


def main() -> None:
    t0 = time.time()
    # Non-blocking probe for optional Open-Meteo historical-forecast daily extremes endpoint
    probe_u = (
        "https://historical-forecast-api.open-meteo.com/v1/forecast?"
        "latitude=28.61&longitude=77.20&start_date=2024-11-01&end_date=2024-11-02"
        "&daily=temperature_2m_max&timezone=Asia%2FKolkata"
    )
    rp = subprocess.run(["curl", "-sS", "-m", "8", probe_u], text=True, capture_output=True)
    if rp.returncode == 0 and '"daily"' in (rp.stdout or ""):
        try:
            download_nwp_daily_extremes()
        except Exception as exc:
            print(f"[NWP Extremes] Skipped due to upstream timeout/error: {exc}", flush=True)
    else:
        print("[NWP Extremes] Open-Meteo historical-forecast-api timed out on probe; keeping existing cached NWP fc_t1_* features.", flush=True)

    probe_live_ctm_and_cams()
    download_silam_archive_fast("2026-09-08", "2026-11-08", max_workers=14)
    print(f"All V3.4 dataset acquisitions finished in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
