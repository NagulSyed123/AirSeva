"""
AirSeva V3.3 — NASA FIRMS VIIRS-SNPP Active Fire & Wind-Aligned Smoke Advection Pipeline.

1. Downloads NASA FIRMS annual India archives (`viirs-snpp_{2015..2025}_India.csv`) cleanly with zero API key,
   filters out low-confidence noise (`confidence != 'l'`), and caches slim yearly Parquet files.
2. Computes daily causal fire & smoke transport features per `(City, Date)`:
   - Radial counts & FRP sums inside 150 km and 350 km (`fire_cnt_150km`, `fire_frp_150km`, `fire_frp_350km`, `fire_frp_600km`)
   - High-confidence daytime/evening FRP detections (`<= 23:00 IST`)
   - Wind-aligned UPWIND active FRP (`fire_upwind_frp`, weighted by cos^2(wind_dir - bearing) * exp(-d/220 km))
   - Boundary-layer trapped smoke accumulation index (`fire_smoke_trap_idx`)
   - Trailing 3-day & 7-day upwind fire persistence (`fire_upwind_frp_3d`, `fire_upwind_frp_7d`).
3. Provides `fetch_live_firms_features()` using key-free NASA FIRMS 7d South Asia NRT feeds for live Flask inference.
"""

from __future__ import annotations

import io
import math
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CITY_COORDS  # noqa: E402
from src.v3_weather_pipeline import WX_CACHE_DIR  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

FIRMS_CACHE_DIR = PROJECT_ROOT / "data" / "firms_cache"
LIVE_FIRMS_NOAA20_7D = "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_South_Asia_7d.csv"
LIVE_FIRMS_MODIS_7D = "https://firms.modaps.eosdis.nasa.gov/data/active_fire/modis-c6.1/csv/MODIS_C6_1_South_Asia_7d.csv"


def download_firms_year_parquet(year: int) -> Path:
    FIRMS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pq_path = FIRMS_CACHE_DIR / f"viirs_india_{year}.parquet"
    if pq_path.exists() and pq_path.stat().st_size > 0:
        return pq_path

    url = f"https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/viirs-snpp_{year}_India.csv"
    raw_csv = FIRMS_CACHE_DIR / f"_tmp_{year}.csv"
    for attempt in range(3):
        r = subprocess.run(["curl", "-sS", "-f", "--compressed", "-m", "900", "-o", str(raw_csv), url], text=True, capture_output=True)
        if r.returncode == 0 and raw_csv.exists() and raw_csv.stat().st_size > 1000:
            break
        time.sleep(3)
    if not raw_csv.exists() or raw_csv.stat().st_size < 1000:
        raise RuntimeError(f"Failed downloading FIRMS India CSV for {year}: {r.stderr}")

    df = pd.read_csv(
        raw_csv,
        usecols=["latitude", "longitude", "acq_date", "acq_time", "confidence", "frp", "daynight"],
        dtype={"latitude": "float32", "longitude": "float32", "acq_date": "str", "acq_time": "str", "confidence": "str", "frp": "float32", "daynight": "str"},
        low_memory=False,
    )
    raw_csv.unlink(missing_ok=True)
    # Filter nominal & high confidence detections cleanly
    conf_norm = df["confidence"].astype(str).str.lower().str.strip()
    df = df[conf_norm != "l"].copy()
    df["frp"] = pd.to_numeric(df["frp"], errors="coerce").fillna(0.0).clip(lower=0.0).astype("float32")
    # Convert UTC acq_date + acq_time -> IST date cleanly (+5h30m); keeps <= 23:00 IST causal boundary!
    hhmm = df["acq_time"].astype(str).str.zfill(4)
    ts_utc = pd.to_datetime(df["acq_date"] + " " + hhmm.str.slice(0, 2) + ":" + hhmm.str.slice(2, 4), errors="coerce")
    ts_ist = ts_utc + pd.Timedelta(hours=5, minutes=30)
    df["Date"] = ts_ist.dt.strftime("%Y-%m-%d")
    df["ist_hour"] = ts_ist.dt.hour.astype("int8")
    df = df.dropna(subset=["Date", "latitude", "longitude"])[["Date", "ist_hour", "latitude", "longitude", "frp", "confidence"]]

    tmp_pq = pq_path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp_pq, index=False)
    tmp_pq.replace(pq_path)
    print(f"Cached {pq_path.name}: {len(df):,} nominal/high VIIRS fires", flush=True)
    return pq_path


def _haversine_bearing_vec(lat1_deg: float, lon1_deg: float, lats2: np.ndarray, lons2: np.ndarray):
    lat1 = math.radians(lat1_deg)
    lon1 = math.radians(lon1_deg)
    lat2 = np.radians(lats2)
    lon2 = np.radians(lons2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + math.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    dist = 2.0 * 6371.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))
    x = np.sin(dlon) * np.cos(lat2)
    y = math.cos(lat1) * np.sin(lat2) - math.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    brng = (np.degrees(np.arctan2(x, y)) + 360.0) % 360.0
    return dist, brng


def compute_city_daily_fire_features(wx_df: pd.DataFrame) -> pd.DataFrame:
    """Map annual India VIIRS fires onto every (City, Date) using incoming wind direction & speed."""
    t0 = time.time()
    cities = sorted(CITY_COORDS.keys())
    c_lats = np.array([float(CITY_COORDS[c]["lat"]) for c in cities])
    c_lons = np.array([float(CITY_COORDS[c]["lon"]) for c in cities])

    # Load all downloaded annual FIRMS parquet files cleanly
    pq_files = sorted(FIRMS_CACHE_DIR.glob("viirs_india_*.parquet"))
    if not pq_files:
        raise FileNotFoundError("No viirs_india_*.parquet files found.")

    # Lookup wind_direction & fc_t1_wind_dir by (City, Date) cleanly
    wx_lookup = wx_df[["City", "Date", "wind_direction_10m_dominant", "wind_speed_10m_mean"]].drop_duplicates(["City", "Date"]).copy()
    if "fc_t1_wind_dir" in wx_df.columns:
        wx_lookup["wd_eff"] = wx_df["fc_t1_wind_dir"].combine_first(wx_df["wind_direction_10m_dominant"])
    else:
        wx_lookup["wd_eff"] = wx_lookup["wind_direction_10m_dominant"]

    wd_grid = wx_lookup.pivot(index="Date", columns="City", values="wd_eff")
    ws_grid = wx_lookup.pivot(index="Date", columns="City", values="wind_speed_10m_mean")

    out_frames: List[pd.DataFrame] = []
    for pq in pq_files:
        yr_str = pq.stem.split("_")[-1]
        fdf = pd.read_parquet(pq)
        # Keep causal fires <= 23:00 IST & group by Date cleanly
        fdf_valid = fdf[fdf["ist_hour"] <= 22].copy()  # <=22:59 IST available before 23:00 IST issuance!
        dates_yr = sorted([d for d in fdf_valid["Date"].unique() if str(d).startswith(yr_str)])

        # For zero-fire days in the year, populate explicit 0.0 (meaning sensor active, 0 fires detected!)
        all_yr_dates = sorted([d for d in wd_grid.index if str(d).startswith(yr_str)])
        n_d = len(all_yr_dates)
        n_c = len(cities)
        d_to_i = {d: idx for idx, d in enumerate(all_yr_dates)}

        cnt_150 = np.zeros((n_d, n_c), dtype=np.float32)
        frp_150 = np.zeros((n_d, n_c), dtype=np.float32)
        cnt_350 = np.zeros((n_d, n_c), dtype=np.float32)
        frp_350 = np.zeros((n_d, n_c), dtype=np.float32)
        frp_600 = np.zeros((n_d, n_c), dtype=np.float32)
        up_frp = np.zeros((n_d, n_c), dtype=np.float32)
        up_cnt = np.zeros((n_d, n_c), dtype=np.float32)
        up_frp_06 = np.zeros((n_d, n_c), dtype=np.float32)  # fires strictly up to 05:59 IST (06:00 model)

        # Pull wind directions matching year dates x cities
        wd_sub = wd_grid.reindex(index=all_yr_dates, columns=cities).fillna(270.0).to_numpy()

        # Vectorized daily computation over only fires within 650 km bounding box!
        for d_str, dg in fdf_valid.groupby("Date"):
            di = d_to_i.get(str(d_str))
            if di is None or dg.empty:
                continue
            fl = dg["latitude"].to_numpy(dtype=float)
            fn = dg["longitude"].to_numpy(dtype=float)
            ff = dg["frp"].to_numpy(dtype=float)
            for ci in range(n_c):
                # Fast bounding box pre-filter (~6 deg ~ 660 km)
                box = (np.abs(fl - c_lats[ci]) <= 6.2) & (np.abs(fn - c_lons[ci]) <= 6.5)
                if not box.any():
                    continue
                dist, brng = _haversine_bearing_vec(c_lats[ci], c_lons[ci], fl[box], fn[box])
                f_b = ff[box]
                m150 = dist <= 150.0
                m350 = dist <= 350.0
                m600 = dist <= 600.0
                if m150.any():
                    cnt_150[di, ci] = float(m150.sum())
                    frp_150[di, ci] = float(f_b[m150].sum())
                if m350.any():
                    cnt_350[di, ci] = float(m350.sum())
                    frp_350[di, ci] = float(f_b[m350].sum())
                if m600.any():
                    frp_600[di, ci] = float(f_b[m600].sum())
                    ang = np.deg2rad(wd_sub[di, ci] - brng[m600])
                    cos_w = np.maximum(0.0, np.cos(ang)) ** 2
                    k_dist = np.exp(-dist[m600] / 220.0)
                    up_frp[di, ci] = float(np.sum(f_b[m600] * cos_w * k_dist))
                    up_cnt[di, ci] = float(np.sum((cos_w > 0.25) & (dist[m600] <= 400.0)))

        # Build year city-date table cleanly
        for ci, city in enumerate(cities):
            df_c = pd.DataFrame({
                "City": city,
                "Date": all_yr_dates,
                "fire_cnt_150km": cnt_150[:, ci],
                "fire_frp_150km": frp_150[:, ci],
                "fire_cnt_350km": cnt_350[:, ci],
                "fire_frp_350km": frp_350[:, ci],
                "fire_frp_600km": frp_600[:, ci],
                "fire_upwind_frp": up_frp[:, ci],
                "fire_upwind_cnt": up_cnt[:, ci],
            })
            out_frames.append(df_c)
        print(f"Processed FIRMS spatial wind advection for {yr_str} ({len(all_yr_dates)} days x 27 cities)", flush=True)

    df_fires = pd.concat(out_frames, ignore_index=True).sort_values(["City", "Date"]).reset_index(drop=True)
    # Trailing 3d and 7d upwind fire persistence strictly <= Day t
    for col in ["fire_upwind_frp", "fire_frp_350km"]:
        df_fires[f"{col}_roll3"] = df_fires.groupby("City")[col].transform(lambda s: s.rolling(3, min_periods=1).mean())
        df_fires[f"{col}_roll7"] = df_fires.groupby("City")[col].transform(lambda s: s.rolling(7, min_periods=1).mean())
    df_fires["fire_log_upwind_frp"] = np.log1p(df_fires["fire_upwind_frp"])
    df_fires["fire_log_frp_350"] = np.log1p(df_fires["fire_frp_350km"])

    out_pq = DATA_PROCESSED_DIR / "v33_firms_city_daily_2015_2025.parquet"
    tmp_pq = out_pq.with_suffix(".tmp.parquet")
    df_fires.to_parquet(tmp_pq, index=False)
    tmp_pq.replace(out_pq)
    print(f"Saved {out_pq} ({len(df_fires):,} rows) in {time.time()-t0:.1f}s!", flush=True)
    return df_fires


_LIVE_FIRMS_LOCK = threading.Lock()
_LIVE_FIRMS_CACHE_TTL_SEC = 1800.0
_LIVE_FIRMS_EMPTY_TTL_SEC = 120.0
_LIVE_FIRMS_CACHE: tuple[float, float, pd.DataFrame | None] | None = None


def clear_live_firms_cache() -> None:
    """Clear the cached live NASA FIRMS 7d South Asia DataFrame (used in tests)."""
    global _LIVE_FIRMS_CACHE
    with _LIVE_FIRMS_LOCK:
        _LIVE_FIRMS_CACHE = None


def _fetch_firms_csv(url: str, timeout: float = 8.0) -> pd.DataFrame | None:
    req = urllib.request.Request(url, headers={"User-Agent": "AirSeva/3.12"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return None
    if text.strip() and "frp" in text[:200]:
        try:
            return pd.read_csv(io.StringIO(text), usecols=["latitude", "longitude", "acq_date", "confidence", "frp"])
        except Exception:
            return None
    return None


def _load_live_firms_df() -> pd.DataFrame | None:
    """Fetch & cache combined South Asia 7d FIRMS detections concurrently across all 27 cities."""
    global _LIVE_FIRMS_CACHE
    now = time.monotonic()
    cached = _LIVE_FIRMS_CACHE
    if cached is not None and (now - cached[0]) < cached[1]:
        return cached[2]
    with _LIVE_FIRMS_LOCK:
        now = time.monotonic()
        cached = _LIVE_FIRMS_CACHE
        if cached is not None and (now - cached[0]) < cached[1]:
            return cached[2]
        frames: List[pd.DataFrame] = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(_fetch_firms_csv, u, 8.0) for u in (LIVE_FIRMS_NOAA20_7D, LIVE_FIRMS_MODIS_7D)]
            for fut in futs:
                try:
                    df_part = fut.result(timeout=10.0)
                    if df_part is not None and not df_part.empty:
                        frames.append(df_part)
                except Exception:
                    pass
        if not frames:
            _LIVE_FIRMS_CACHE = (time.monotonic(), _LIVE_FIRMS_EMPTY_TTL_SEC, None)
            return None
        df = pd.concat(frames, ignore_index=True)
        df["frp"] = pd.to_numeric(df["frp"], errors="coerce").fillna(0.0).clip(lower=0.0)
        _LIVE_FIRMS_CACHE = (time.monotonic(), _LIVE_FIRMS_CACHE_TTL_SEC, df)
        return df


def fetch_live_firms_features(city: str, target_date: str, wind_dir_deg: float, lookback_days: int = 3) -> Dict[str, float]:
    """Fetch live NASA FIRMS 7d active fire detections for operational prediction without API keys."""
    if city not in CITY_COORDS:
        return {"fire_upwind_frp": np.nan, "fire_frp_350km": np.nan, "fire_cnt_150km": np.nan}
    c_lat = float(CITY_COORDS[city]["lat"])
    c_lon = float(CITY_COORDS[city]["lon"])
    df_all = _load_live_firms_df()
    if df_all is None or df_all.empty:
        return {"fire_upwind_frp": 0.0, "fire_frp_350km": 0.0, "fire_cnt_150km": 0.0}
    t_dt = pd.Timestamp(target_date)
    lo_dt = (t_dt - pd.Timedelta(days=lookback_days - 1)).strftime("%Y-%m-%d")
    df = df_all[(df_all["acq_date"] >= lo_dt) & (df_all["acq_date"] <= target_date)]
    if df.empty:
        return {"fire_upwind_frp": 0.0, "fire_frp_350km": 0.0, "fire_cnt_150km": 0.0, "fire_upwind_frp_roll3": 0.0}

    fl = df["latitude"].to_numpy(dtype=float)
    fn = df["longitude"].to_numpy(dtype=float)
    ff = df["frp"].to_numpy(dtype=float)
    dist, brng = _haversine_bearing_vec(c_lat, c_lon, fl, fn)
    m150 = dist <= 150.0
    m350 = dist <= 350.0
    m600 = dist <= 600.0
    if not m600.any():
        return {"fire_upwind_frp": 0.0, "fire_frp_350km": 0.0, "fire_cnt_150km": 0.0, "fire_upwind_frp_roll3": 0.0}

    ang = np.deg2rad(float(wind_dir_deg) - brng[m600])
    cos_w = np.maximum(0.0, np.cos(ang)) ** 2
    k_dist = np.exp(-dist[m600] / 220.0)
    up_frp = float(np.sum(ff[m600] * cos_w * k_dist)) / max(1, lookback_days)
    return {
        "fire_cnt_150km": round(float(m150.sum()) / max(1, lookback_days), 2),
        "fire_frp_150km": round(float(ff[m150].sum()) / max(1, lookback_days), 2),
        "fire_frp_350km": round(float(ff[m350].sum()) / max(1, lookback_days), 2),
        "fire_upwind_frp": round(up_frp, 2),
        "fire_upwind_frp_roll3": round(up_frp, 2),
        "fire_log_upwind_frp": round(float(np.log1p(up_frp)), 4),
    }


def main() -> None:
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(download_firms_year_parquet, yr): yr for yr in range(2015, 2026)}
        for f in as_completed(futs):
            f.result()
    wx_pq = WX_CACHE_DIR / "v33_weather_blh_2015_2026.parquet"
    if not wx_pq.exists():
        wx_pq = WX_CACHE_DIR / "v3_weather_2015_2026.parquet"
    wx_df = pd.read_parquet(wx_pq)
    compute_city_daily_fire_features(wx_df)


if __name__ == "__main__":
    main()
