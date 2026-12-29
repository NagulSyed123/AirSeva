"""
V3 CPCB <-> Open-Meteo CAMS Overlapping Domain Shift Validator & Calibration Pipeline.

Fetches Open-Meteo CAMS reanalysis/recent archive (`2022-08-01 .. 2026-11-08`) across all 27 target cities,
aggregates hourly CAMS pollutants using IDENTICAL CPCB 24h & max-8h NAQI formulas, joins directly by
exact (City, Date) against ground-truth XKDR CPCB daily records, quantifies exact sensor-vs-model shift,
and fits/evaluates a leak-free CAMS-to-CPCB atmospheric domain calibrator on 2022-2024 train vs
untouched 2025-2026 CPCB ground truth.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CITY_COORDS  # noqa: E402
from src.weather_fetcher import _aggregate_open_meteo_hourly_aq  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

CAMS_CACHE_DIR = PROJECT_ROOT / "data" / "wx_cache" / "cams_overlap"


def _curl_json(url: str, timeout: int = 60) -> Dict[str, Any]:
    for attempt in range(3):
        res = subprocess.run(["curl", "-sS", "-f", "-m", str(timeout), url], text=True, capture_output=True)
        if res.returncode == 0 and res.stdout.strip():
            return json.loads(res.stdout)
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"CAMS fetch failed after retries: {url[:140]}")


def fetch_cams_batch(
    cities: List[str],
    start_date: str = "2022-08-01",
    end_date: str = "2026-11-08",
) -> List[pd.DataFrame]:
    """Fetch Open-Meteo CAMS hourly series in multi-city batches and aggregate using identical CPCB NAQI rules."""
    lats = ",".join(str(CITY_COORDS[c]["lat"]) for c in cities)
    lons = ",".join(str(CITY_COORDS[c]["lon"]) for c in cities)
    chunks = [
        (start_date, "2024-06-30"),
        ("2024-07-01", end_date),
    ]
    rows_by_city: Dict[str, List[Dict[str, Any]]] = {c: [] for c in cities}
    for c_start, c_end in chunks:
        url = (
            f"https://air-quality-api.open-meteo.com/v1/air-quality"
            f"?latitude={lats}&longitude={lons}"
            f"&start_date={c_start}&end_date={c_end}"
            f"&hourly=pm2_5,pm10,nitrogen_dioxide,sulphur_dioxide,carbon_monoxide,ozone"
            f"&timezone=Asia%2FKolkata"
        )
        resp = _curl_json(url, timeout=90)
        items = resp if isinstance(resp, list) else [resp]
        cutoff = f"{c_end}T23:00"
        for city, aq_json in zip(cities, items):
            daily_aq, _, _ = _aggregate_open_meteo_hourly_aq(aq_json, cutoff_ts_str=cutoff)
            hourly = aq_json.get("hourly", {})
            ts_list = hourly.get("time", [])
            df_h = pd.DataFrame({
                "ts": ts_list,
                "PM2.5": pd.to_numeric(hourly.get("pm2_5", []), errors="coerce"),
                "PM10": pd.to_numeric(hourly.get("pm10", []), errors="coerce"),
                "NO2": pd.to_numeric(hourly.get("nitrogen_dioxide", []), errors="coerce"),
                "CO": pd.to_numeric(hourly.get("carbon_monoxide", []), errors="coerce") / 1000.0,
                "O3": pd.to_numeric(hourly.get("ozone", []), errors="coerce"),
            })
            df_h["Date"] = df_h["ts"].str.slice(0, 10)
            df_h["hour"] = df_h["ts"].str.slice(11, 13).astype(int)
            eve_map = (
                df_h[df_h["hour"].isin([20, 21, 22, 23])]
                .groupby("Date", as_index=False)[["PM2.5", "PM10", "NO2", "CO", "O3"]]
                .mean()
                .rename(columns={c: f"{c}_eve_cams" for c in ["PM2.5", "PM10", "NO2", "CO", "O3"]})
                .set_index("Date")
                .to_dict(orient="index")
            )
            aft_map = (
                df_h[df_h["hour"].isin([12, 13, 14, 15, 16])]
                .groupby("Date", as_index=False)[["PM2.5", "PM10", "NO2", "CO", "O3"]]
                .mean()
                .rename(columns={c: f"{c}_aft_cams" for c in ["PM2.5", "PM10", "NO2", "CO", "O3"]})
                .set_index("Date")
                .to_dict(orient="index")
            )
            for rec in daily_aq:
                d = rec["date"]
                if rec.get("AQI") is None:
                    continue
                rows_by_city[city].append({
                    "City": city,
                    "Date": d,
                    "cams_PM2.5": rec["PM2.5"],
                    "cams_PM10": rec["PM10"],
                    "cams_NO2": rec["NO2"],
                    "cams_SO2": rec["SO2"],
                    "cams_CO": rec["CO"],
                    "cams_O3": rec["O3"],
                    "cams_AQI": rec["AQI"],
                    "cams_dominant_pollutant": rec["dominant_pollutant"],
                    **eve_map.get(d, {}),
                    **aft_map.get(d, {}),
                })
        time.sleep(0.3)

    out_frames: List[pd.DataFrame] = []
    for city in cities:
        out_pq = CAMS_CACHE_DIR / f"{city.lower().replace(' ', '_')}.parquet"
        df_out = pd.DataFrame(rows_by_city[city]).drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)
        tmp = out_pq.with_suffix(".tmp.parquet")
        df_out.to_parquet(tmp, index=False)
        tmp.replace(out_pq)
        out_frames.append(df_out)
    return out_frames


def sync_and_validate_cpcb_cams_shift(
    cities: List[str] | None = None,
    batch_size: int = 9,
    force: bool = False,
) -> Dict[str, Any]:
    """Build matched (City, Date) CPCB vs CAMS dataset (2022-08..2026-11) and calibrate domain shift."""
    CAMS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target_cities = cities or sorted(CITY_COORDS.keys())
    frames: List[pd.DataFrame] = []
    missing_cities: List[str] = []
    for c in target_cities:
        pq = CAMS_CACHE_DIR / f"{c.lower().replace(' ', '_')}.parquet"
        if not force and pq.exists() and pq.stat().st_size > 0:
            df_c = pd.read_parquet(pq)
            if not df_c.empty and str(df_c["Date"].max()) >= "2026-11":
                frames.append(df_c)
                continue
        missing_cities.append(c)

    for i in range(0, len(missing_cities), batch_size):
        batch = missing_cities[i : i + batch_size]
        print(f"  CAMS overlap batch {i//batch_size + 1} ({len(batch)} cities)...")
        frames.extend(fetch_cams_batch(batch))

    df_cams = pd.concat(frames, ignore_index=True).sort_values(["City", "Date"]).reset_index(drop=True)
    cams_pq = DATA_PROCESSED_DIR / "open_meteo_cams_2022_2026.parquet"
    df_cams.to_parquet(cams_pq, index=False)

    cpcb_pq = DATA_PROCESSED_DIR / "xkdr_cpcb_daily_v3.parquet"
    wx_pq = PROJECT_ROOT / "data" / "wx_cache" / "v3_weather_2015_2026.parquet"
    gmet_pq = DATA_PROCESSED_DIR / "xkdr_ground_met_v3.parquet"
    df_cpcb = pd.read_parquet(cpcb_pq).dropna(subset=["AQI"])

    matched = df_cpcb.merge(df_cams, on=["City", "Date"], how="inner")
    if wx_pq.exists():
        matched = matched.merge(pd.read_parquet(wx_pq), on=["City", "Date"], how="left")
    if gmet_pq.exists():
        matched = matched.merge(pd.read_parquet(gmet_pq), on=["City", "Date"], how="left")
    matched["latitude"] = matched["City"].map(lambda c: float(CITY_COORDS.get(c, {}).get("lat", np.nan)))
    matched["longitude"] = matched["City"].map(lambda c: float(CITY_COORDS.get(c, {}).get("lon", np.nan)))
    matched = matched.sort_values(["City", "Date"]).reset_index(drop=True)
    matched.to_parquet(DATA_PROCESSED_DIR / "cpcb_cams_matched_2022_2026.parquet", index=False)

    # Exact paired distributional shift statistics on same (City, Date)
    paired_stats = []
    for p, ccol in [("AQI", "cams_AQI"), ("PM2.5", "cams_PM2.5"), ("PM10", "cams_PM10"), ("NO2", "cams_NO2"), ("SO2", "cams_SO2"), ("CO", "cams_CO"), ("O3", "cams_O3")]:
        sub = matched[[p, ccol]].dropna()
        if sub.empty:
            continue
        g = sub[p].to_numpy(dtype=float)
        c = sub[ccol].to_numpy(dtype=float)
        ks_res = ks_2samp(g, c)
        wdist = float(wasserstein_distance(g, c))
        corr = float(np.corrcoef(g, c)[0, 1])
        paired_stats.append({
            "metric": p,
            "matched_pairs": int(len(sub)),
            "cpcb_mean": round(float(g.mean()), 2),
            "cams_mean": round(float(c.mean()), 2),
            "mean_bias_cams_minus_cpcb": round(float((c - g).mean()), 2),
            "raw_mae": round(float(np.mean(np.abs(c - g))), 2),
            "raw_rmse": round(float(root_mean_squared_error(g, c)), 2),
            "pearson_r": round(corr, 4),
            "ks_statistic": round(float(ks_res.statistic), 4),
            "wasserstein_distance": round(wdist, 2),
        })

    # Fit leak-free CAMS->CPCB calibrators on <=2024-12-31, evaluate on untouched 2025-2026!
    matched["City_cat"] = matched["City"].astype("category").cat.codes
    dt = pd.to_datetime(matched["Date"])
    matched["month_sin"] = np.sin(2 * np.pi * dt.dt.month / 12.0)
    matched["month_cos"] = np.cos(2 * np.pi * dt.dt.month / 12.0)

    cal_feats = [
        "cams_AQI", "cams_PM2.5", "cams_PM10", "cams_NO2", "cams_SO2", "cams_CO", "cams_O3",
        "PM2.5_eve_cams", "PM10_eve_cams", "PM2.5_aft_cams",
        "gmet_ws_kmh_mean", "gmet_ws_kmh_eve", "gmet_rh_mean", "gmet_rh_eve", "gmet_temp_mean", "gmet_sr_mean",
        "temperature_2m_mean", "relative_humidity_2m_mean", "surface_pressure_mean",
        "wind_speed_10m_mean", "precipitation_sum", "cloud_cover_mean", "blh_mean", "blh_night_mean",
        "elevation_m", "latitude", "longitude", "City_cat", "month_sin", "month_cos",
    ]
    cal_feats = [f for f in cal_feats if f in matched.columns]

    tr = matched[matched["Date"] <= "2024-12-31"].copy()
    te = matched[matched["Date"] >= "2025-01-01"].copy()

    calib_eval = {}
    city_map = dict(zip(matched["City"], matched["City_cat"]))
    calibrators = {}

    for target_col in ["AQI", "PM2.5", "PM10", "NO2", "CO", "O3"]:
        tr_sub = tr.dropna(subset=[target_col])
        te_sub = te.dropna(subset=[target_col])
        if len(tr_sub) < 200 or len(te_sub) < 100:
            continue
        mod = HistGradientBoostingRegressor(max_iter=350, max_depth=6, learning_rate=0.05, l2_regularization=1.0, random_state=42)
        mod.fit(tr_sub[cal_feats], tr_sub[target_col])
        preds = np.clip(mod.predict(te_sub[cal_feats]), 0.0, 500.0 if target_col == "AQI" else 2000.0)

        raw_col = f"cams_{target_col}"
        y_te = te_sub[target_col].to_numpy(dtype=float)
        r_te = te_sub[raw_col].to_numpy(dtype=float)
        calibrators[target_col] = mod
        calib_eval[target_col] = {
            "train_pairs_2022_2024": int(len(tr_sub)),
            "test_pairs_2025_2026": int(len(te_sub)),
            "raw_cams_rmse": round(float(root_mean_squared_error(y_te, r_te)), 2),
            "raw_cams_mae": round(float(mean_absolute_error(y_te, r_te)), 2),
            "raw_cams_r2": round(float(r2_score(y_te, r_te)), 4),
            "calibrated_rmse": round(float(root_mean_squared_error(y_te, preds)), 2),
            "calibrated_mae": round(float(mean_absolute_error(y_te, preds)), 2),
            "calibrated_r2": round(float(r2_score(y_te, preds)), 4),
        }

    report = {
        "matched_pairs_total": int(len(matched)),
        "date_range": [str(matched["Date"].min()), str(matched["Date"].max())],
        "paired_distributional_shift": paired_stats,
        "cams_to_cpcb_calibration_test_2025_2026": calib_eval,
        "calibrator_features": cal_feats,
    }
    (DATA_PROCESSED_DIR / "v3_cpcb_cams_domain_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Save calibrators cleanly in artifacts/v3_challenger/
    import joblib
    cal_dir = PROJECT_ROOT / "artifacts" / "v3_challenger"
    cal_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": calibrators, "features": cal_feats, "city_map": city_map}, cal_dir / "cams_to_cpcb_calibrator.joblib")
    return report
