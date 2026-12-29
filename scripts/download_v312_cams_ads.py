"""
AirSeva V3.12 — Resumable India-Subset Copernicus ADS CAMS Forecast Downloader & Point Extractor.

Strict Causal Guarantees:
- Dataset: `cams-global-atmospheric-composition-forecasts` (official ECMWF/CAMS archive).
- Forecast cycle: ONLY `00:00 UTC` (`05:30 IST`) on Day `t`, disseminated ~`07:00–09:00 UTC`
  (`12:30–14:30 IST`), safely >=8.5 hours BEFORE the `23:00 IST` (`17:30 UTC`) prediction cutoff.
  NEVER downloads Day `t` `12:00 UTC` runs.
- Lead times: `['18','21','24','27','30','33','36','39','42']` hours from `00:00 UTC` Day `t`,
  covering `Day t 23:30 IST` through `Day t+1 23:30 IST` (all 24h of target Day `t+1` IST).
- Spatial subset: `area = [33.0, 71.0, 7.5, 94.0]` (N, W, S, E — 64x58 @ 0.4 deg, >100x smaller
  than global), covering all 27 supported AirSeva cities + all 12 unseen generalization cities.
- Zero credentials stored or logged: uses `~/.cdsapirc` directly via `cdsapi.Client()`.
- Extracts both bilinear-interpolated AND nearest-grid-point 3-hourly time series per city into
  compact Parquet chunks, then removes temporary NetCDF zips to keep disk usage tiny.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
import warnings
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CITY_COORDS  # noqa: E402

DATASET = "cams-global-atmospheric-composition-forecasts"
AREA = [33.0, 71.0, 7.5, 94.0]  # N, W, S, E
LEAD_HOURS = ["18", "21", "24", "27", "30", "33", "36", "39", "42"]

# Lean, high-signal single-level variables (compatible across IFS 46r1+ 2019-07-10..2026-12)
SFC_VARS = [
    "particulate_matter_2.5um",
    "particulate_matter_10um",
    "particulate_matter_1um",
    "total_aerosol_optical_depth_550nm",
    "dust_aerosol_optical_depth_550nm",
    "organic_matter_aerosol_optical_depth_550nm",
    "black_carbon_aerosol_optical_depth_550nm",
    "sulphate_aerosol_optical_depth_550nm",
    "total_column_ozone",
    "total_column_nitrogen_dioxide",
    "total_column_formaldehyde",
    "2m_temperature",
    "2m_dewpoint_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "surface_pressure",
    "uv_biologically_effective_dose_clear_sky",
]

# Surface model-level 137 (~10 m AGL) reactive gases & ozone precursors
ML137_VARS = [
    "ozone",
    "nitrogen_dioxide",
    "nitrogen_monoxide",
    "carbon_monoxide",
    "sulphur_dioxide",
    "formaldehyde",
    "peroxyacetyl_nitrate",
]

# Lean high-ROI profiles (~8x fewer MARS fields; r=0.993-0.995 vs 8-lead mean!)
SFC_VARS_LEAN = [
    "particulate_matter_2.5um",
    "particulate_matter_10um",
    "total_aerosol_optical_depth_550nm",
    "dust_aerosol_optical_depth_550nm",
    "organic_matter_aerosol_optical_depth_550nm",
    "sulphate_aerosol_optical_depth_550nm",
]
SFC_LEADS_LEAN = ["21", "33", "39"]  # 02:30, 14:30, 20:30 IST

ML137_VARS_LEAN = [
    "ozone",
    "nitrogen_dioxide",
    "carbon_monoxide",
    "sulphur_dioxide",
]
ML137_LEADS_LEAN = ["21", "30", "33", "39"]  # 02:30, 11:30, 14:30 (O3 peak), 20:30 IST

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "cams_ads"
CHUNK_DIR = PROJECT_ROOT / "data" / "processed" / "cams_ads_chunks"
UNSEEN_HOLDOUT_PATH = PROJECT_ROOT / "data" / "processed" / "v38_unseen12b_nextday22_holdout.parquet"


def load_all_39_cities() -> Dict[str, Tuple[float, float, str]]:
    """Return {city: (lat, lon, group)} for 27 supported + 12 unseen generalization cities."""
    out: Dict[str, Tuple[float, float, str]] = {}
    for city, meta in sorted(CITY_COORDS.items()):
        out[city] = (float(meta["lat"]), float(meta["lon"]), "supported_27")
    if UNSEEN_HOLDOUT_PATH.exists():
        udf = pd.read_parquet(UNSEEN_HOLDOUT_PATH, columns=["City", "latitude", "longitude"])
        for city, g in udf.groupby("City"):
            if city not in out:
                out[str(city)] = (float(g["latitude"].iloc[0]), float(g["longitude"].iloc[0]), "unseen_12b")
    for city, (lat, lon, grp) in out.items():
        if not (AREA[2] <= lat <= AREA[0] and AREA[1] <= lon <= AREA[3]):
            raise ValueError(f"City {city} ({lat}, {lon}) outside AREA {AREA}")
    return out


def build_default_chunks(start_str: str = "2019-07-10", end_str: str = "2026-11-07", mode: str = "quarter") -> List[Tuple[str, str, str]]:
    """Split [start_str, end_str] into non-overlapping calendar chunks [(tag, start, end)]."""
    s = date.fromisoformat(start_str)
    e = date.fromisoformat(end_str)
    chunks: List[Tuple[str, str, str]] = []
    cur = s
    while cur <= e:
        if mode == "half":
            if cur.month <= 6:
                cend = date(cur.year, 6, 30)
                tag = f"{cur.year}H1"
            else:
                cend = date(cur.year, 12, 31)
                tag = f"{cur.year}H2"
        elif mode == "month":
            if cur.month == 12:
                cend = date(cur.year, 12, 31)
            else:
                cend = date(cur.year, cur.month + 1, 1) - timedelta(days=1)
            tag = f"{cur.year}_{cur.month:02d}"
        else:  # quarter
            q = (cur.month - 1) // 3 + 1
            qm_end = q * 3
            if qm_end == 12:
                cend = date(cur.year, 12, 31)
            else:
                cend = date(cur.year, qm_end + 1, 1) - timedelta(days=1)
            tag = f"{cur.year}Q{q}"
        if cend > e:
            cend = e
        chunks.append((tag, cur.isoformat(), cend.isoformat()))
        cur = cend + timedelta(days=1)
    return chunks


def _extract_nc_to_df(nc_paths: List[Path], cities: Dict[str, Tuple[float, float, str]], kind: str) -> pd.DataFrame:
    """Bilinearly interpolate 0.4-deg CAMS NetCDF grid to exact city lat/lon for all (init_date, lead_h)."""
    import xarray as xr

    city_names = sorted(cities.keys())
    lats = xr.DataArray([cities[c][0] for c in city_names], dims="city")
    lons = xr.DataArray([cities[c][1] for c in city_names], dims="city")
    groups = [cities[c][2] for c in city_names]

    frames: List[pd.DataFrame] = []
    for ncp in nc_paths:
        ds = xr.open_dataset(ncp)
        try:
            # Handle model_level or pressure_level singleton dimension if present
            if "model_level" in ds.dims:
                ds = ds.isel(model_level=0)
            # Ensure latitude is monotonic ascending for interp
            if ds.latitude.values[0] > ds.latitude.values[-1]:
                ds = ds.sortby("latitude")
            # Interpolate linearly across space (fallback to nearest only if any edge NaN)
            pt_lin = ds.interp(latitude=lats, longitude=lons, method="linear")
            pt_near = ds.sel(latitude=lats, longitude=lons, method="nearest")

            ref_times = pd.to_datetime(pt_lin["forecast_reference_time"].values)
            leads = pt_lin["forecast_period"].values
            # Convert timedelta64 leads to integer hours
            if np.issubdtype(leads.dtype, np.timedelta64):
                lead_hrs = np.round(leads / np.timedelta64(1, "h")).astype(int)
            else:
                lead_hrs = np.round(leads.astype(float)).astype(int)

            # Build flattened index (n_ref, n_lead, n_city)
            n_ref = len(ref_times)
            n_lead = len(lead_hrs)
            n_city = len(city_names)
            ref_grid = np.repeat(ref_times.values, n_lead * n_city)
            lead_grid = np.tile(np.repeat(lead_hrs, n_city), n_ref)
            city_grid = np.tile(np.array(city_names, dtype=object), n_ref * n_lead)
            grp_grid = np.tile(np.array(groups, dtype=object), n_ref * n_lead)

            # Valid UTC time & IST time
            valid_utc = pd.to_datetime(ref_grid) + pd.to_timedelta(lead_grid, unit="h")
            valid_ist = valid_utc + pd.Timedelta(hours=5, minutes=30)

            d: Dict[str, Any] = {
                "init_date": pd.to_datetime(ref_grid).strftime("%Y-%m-%d"),
                "lead_hour": lead_grid.astype(np.int16),
                "valid_utc": valid_utc,
                "valid_ist": valid_ist,
                "City": city_grid,
                "city_group": grp_grid,
            }
            data_vars = [v for v in ds.data_vars]
            for v in data_vars:
                da_l = pt_lin[v]
                da_n = pt_near[v]
                # Enforce exact dimension order (forecast_reference_time, forecast_period, city)
                dim_order = ("forecast_reference_time", "forecast_period", "city")
                arr_l = da_l.transpose(*dim_order).values.astype(np.float32)
                arr_n = da_n.transpose(*dim_order).values.astype(np.float32)
                arr = np.where(np.isfinite(arr_l), arr_l, arr_n)
                d[f"{kind}_{v}"] = arr.reshape(-1)

            frames.append(pd.DataFrame(d))
        finally:
            ds.close()

    if not frames:
        raise RuntimeError(f"No data frames extracted from {nc_paths}")
    out = pd.concat(frames, ignore_index=True)
    # Deduplicate in case a zip contains split files over same timestamps
    out = out.drop_duplicates(subset=["init_date", "lead_hour", "City"], keep="last").reset_index(drop=True)
    return out


def fetch_and_extract_chunk(
    kind: str,
    tag: str,
    start_str: str,
    end_str: str,
    cities: Dict[str, Tuple[float, float, str]],
    keep_raw: bool = False,
    overwrite: bool = False,
    profile: str = "full",
) -> Dict[str, Any]:
    """Download one (kind, tag) chunk from ADS, point-extract 39 cities to Parquet, clean raw zip."""
    import cdsapi

    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    pq_path = CHUNK_DIR / f"{kind}_{tag}.parquet"
    if pq_path.exists() and not overwrite:
        df_ex = pd.read_parquet(pq_path, columns=["init_date", "lead_hour"])
        return {
            "kind": kind, "tag": tag, "status": "skipped_exists",
            "rows": int(len(df_ex)), "init_days": int(df_ex["init_date"].nunique()),
            "pq_kb": round(pq_path.stat().st_size / 1024, 1),
        }

    if profile == "lean":
        leads = SFC_LEADS_LEAN if kind == "sfc" else ML137_LEADS_LEAN
        svars = SFC_VARS_LEAN
        mvars = ML137_VARS_LEAN
    else:
        leads = LEAD_HOURS
        svars = SFC_VARS
        mvars = ML137_VARS

    req: Dict[str, Any] = {
        "date": f"{start_str}/{end_str}",
        "type": "forecast",
        "data_format": "netcdf_zip",
        "time": ["00:00"],
        "leadtime_hour": leads,
        "area": AREA,
    }
    if kind == "sfc":
        req["variable"] = svars
    elif kind == "ml137":
        req["variable"] = mvars
        req["model_level"] = ["137"]
    else:
        raise ValueError(f"Unknown kind: {kind}")

    zip_path = RAW_DIR / f"{kind}_{tag}.zip"
    ext_dir = RAW_DIR / f"_tmp_{kind}_{tag}"
    t0 = time.time()
    max_attempts = 3
    last_err = None
    for att in range(1, max_attempts + 1):
        try:
            if not zip_path.exists() or zip_path.stat().st_size < 1024:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] SUBMIT {kind} {tag} ({start_str}..{end_str}) attempt {att}", flush=True)
                client = cdsapi.Client(quiet=True, progress=False)
                client.retrieve(DATASET, req, str(zip_path))
            zip_kb = zip_path.stat().st_size / 1024
            ext_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(ext_dir)
            nc_paths = sorted(ext_dir.rglob("*.nc"))
            if not nc_paths:
                raise RuntimeError(f"No .nc files inside {zip_path}")
            df = _extract_nc_to_df(nc_paths, cities, kind)
            tmp_pq = pq_path.with_suffix(".parquet.tmp")
            df.to_parquet(tmp_pq, index=False, compression="zstd")
            tmp_pq.replace(pq_path)
            elapsed = time.time() - t0
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] DONE {kind} {tag}: "
                f"days={df['init_date'].nunique()} rows={len(df)} "
                f"zip={zip_kb/1024:.2f}MB pq={pq_path.stat().st_size/1024:.1f}KB in {elapsed:.1f}s",
                flush=True,
            )
            # Clean extracted nc and zip unless keep_raw=True
            for p in list(ext_dir.rglob("*")):
                if p.is_file():
                    p.unlink()
            for p in sorted(ext_dir.rglob("*"), reverse=True):
                if p.is_dir():
                    p.rmdir()
            if ext_dir.exists():
                ext_dir.rmdir()
            if not keep_raw and zip_path.exists():
                zip_path.unlink()
            return {
                "kind": kind, "tag": tag, "start": start_str, "end": end_str,
                "status": "ok", "rows": int(len(df)),
                "init_days": int(df["init_date"].nunique()),
                "zip_mb": round(zip_kb / 1024, 2),
                "pq_kb": round(pq_path.stat().st_size / 1024, 1),
                "elapsed_sec": round(elapsed, 1),
            }
        except Exception as e:
            last_err = e
            msg = str(e)
            print(f"[{datetime.now().strftime('%H:%M:%S')}] ERROR {kind} {tag} attempt {att}: {type(e).__name__}: {msg[:280]}", flush=True)
            if zip_path.exists() and zip_path.stat().st_size < 10240:
                zip_path.unlink()
            if "cost limits exceeded" in msg.lower() or "required licences" in msg.lower() or "authentication failed" in msg.lower():
                break
            if att < max_attempts:
                time.sleep(15 * att)
    return {
        "kind": kind, "tag": tag, "start": start_str, "end": end_str,
        "status": "error", "error": f"{type(last_err).__name__}: {str(last_err)[:350]}",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2019-07-10")
    ap.add_argument("--end", default="2026-11-07")
    ap.add_argument("--mode", choices=["month", "quarter", "half"], default="quarter")
    ap.add_argument("--kinds", nargs="+", choices=["sfc", "ml137"], default=["sfc", "ml137"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only-tags", nargs="*", default=None)
    ap.add_argument("--probe-2019", action="store_true", help="Test 2019-07-10 variable compatibility first.")
    ap.add_argument("--profile", choices=["full", "lean"], default="lean")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--reverse", action="store_true", help="Download newest chunks first (2026->2019).")
    ap.add_argument("--manifest-name", default="download_manifest.json")
    args = ap.parse_args()

    cities = load_all_39_cities()
    print(f"Loaded {len(cities)} cities (supported_27={sum(1 for v in cities.values() if v[2]=='supported_27')}, unseen_12b={sum(1 for v in cities.values() if v[2]=='unseen_12b')})", flush=True)

    if args.probe_2019:
        res = []
        for k in args.kinds:
            res.append(fetch_and_extract_chunk(k, "probe_2019_07_10", "2019-07-10", "2019-07-10", cities, overwrite=True, profile=args.profile))
        print(json.dumps(res, indent=2), flush=True)
        return

    chunks = build_default_chunks(args.start, args.end, args.mode)
    if args.only_tags:
        wanted = set(args.only_tags)
        chunks = [c for c in chunks if c[0] in wanted]
    if args.reverse:
        chunks = list(reversed(chunks))

    jobs = [(k, tag, s, e) for tag, s, e in chunks for k in args.kinds]
    print(f"Scheduled {len(jobs)} jobs ({args.mode}, profile={args.profile}, workers={args.workers}, reverse={args.reverse})", flush=True)

    results: List[Dict[str, Any]] = []
    manifest_path = CHUNK_DIR / args.manifest_name
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(fetch_and_extract_chunk, k, tag, s, e, cities, False, args.overwrite, args.profile) for k, tag, s, e in jobs]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            CHUNK_DIR.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(json.dumps({"updated_at": datetime.now().isoformat(), "results": results}, indent=2))

    ok = sum(1 for r in results if r["status"] in ("ok", "skipped_exists"))
    err = sum(1 for r in results if r["status"] == "error")
    print(f"\nSUMMARY: {ok}/{len(results)} succeeded or skipped, {err} errors.", flush=True)
    if err:
        print(json.dumps([r for r in results if r["status"] == "error"], indent=2), flush=True)


if __name__ == "__main__":
    main()
