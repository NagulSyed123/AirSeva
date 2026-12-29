"""
AirSeva V3.12 — Causal Point-Extracted Copernicus ADS CAMS (`00Z t+1`) Feature Builder.

Converts 3-hourly `sfc` + `ml137` city-level Parquet chunks (from `cams-global-atmospheric-
composition-forecasts`, ONLY `00:00 UTC` run on Day `t`, disseminated ~`12:30–14:30 IST`,
strictly BEFORE `23:00 IST` cutoff!) into daily target-day `t+1` IST atmospheric composition,
Indian CPCB sub-index, ozone photochemistry, dust/smoke/industrial aerosol, and causal delta
features.

Zero Temporal Leakage Guarantees:
- Every feature for `(City, Date=t)` uses ONLY `init_date == t` (`00:00 UTC` run) forecasting
  `Target_Date_h1 == t+1` IST (lead hours `18..42`), or strictly completed prior history `<= t-1`.
- NO `12:00 UTC` Day-`t` runs, NO `t+1` ground observations, NO future bias statistics.
- Zero synthetic data, zero SMOTE, zero fabricated values (genuine NaNs preserved).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import calc_cpcb_sub_index  # noqa: E402

CHUNK_DIR = PROJECT_ROOT / "data" / "processed" / "cams_ads_chunks"
CAMS_ADS_DAILY_CACHE = PROJECT_ROOT / "data" / "processed" / "v312_cams_ads_00z_daily_t1.parquet"

R_D = 287.05  # Dry air specific gas constant, J/(kg*K)


def _vec_sub_index(pollutant: str, vals: np.ndarray) -> np.ndarray:
    out = np.full(len(vals), np.nan, dtype=np.float32)
    mask = np.isfinite(vals)
    if mask.any():
        v_ok = np.clip(vals[mask], 0.0, None)
        out[mask] = np.array([calc_cpcb_sub_index(pollutant, float(x)) for x in v_ok], dtype=np.float32)
    return out


def _rh_from_t_td(t_k: np.ndarray, td_k: np.ndarray) -> np.ndarray:
    """Magnus formula relative humidity (%) from 2m temperature and dewpoint (K)."""
    tc = t_k - 273.15
    tdc = td_k - 273.15
    with np.errstate(over="ignore", invalid="ignore"):
        rh = 100.0 * np.exp((17.625 * tdc) / (243.04 + tdc) - (17.625 * tc) / (243.04 + tc))
    return np.clip(rh, 0.0, 100.0).astype(np.float32)


def load_merged_3h_chunks(chunk_dir: Path = CHUNK_DIR) -> pd.DataFrame:
    """Load and merge lean quarterly `sfc_YYYYQ#.parquet` and `ml137_YYYYQ#.parquet` chunks consistently."""
    import re
    pat_s = re.compile(r"^sfc_\d{4}Q[1-4]\.parquet$")
    pat_m = re.compile(r"^ml137_\d{4}Q[1-4]\.parquet$")
    sfc_files = sorted(p for p in chunk_dir.glob("sfc_*.parquet") if pat_s.match(p.name))
    ml_files = sorted(p for p in chunk_dir.glob("ml137_*.parquet") if pat_m.match(p.name))
    if not sfc_files:
        # Fallback to any non-probe sfc chunk if quarterly files not yet present
        sfc_files = sorted(p for p in chunk_dir.glob("sfc_*.parquet") if "probe_" not in p.name)
    if not ml_files:
        ml_files = sorted(p for p in chunk_dir.glob("ml137_*.parquet") if "probe_" not in p.name)
    if not sfc_files:
        raise FileNotFoundError(f"No sfc_*.parquet chunks in {chunk_dir}")

    df_sfc = pd.concat([pd.read_parquet(p) for p in sfc_files], ignore_index=True)
    df_sfc = df_sfc.drop_duplicates(subset=["init_date", "lead_hour", "City"], keep="last")

    if ml_files:
        df_ml = pd.concat([pd.read_parquet(p) for p in ml_files], ignore_index=True)
        df_ml = df_ml.drop_duplicates(subset=["init_date", "lead_hour", "City"], keep="last")
        ml_vars = [c for c in df_ml.columns if c.startswith("ml137_")]
        df = df_sfc.merge(df_ml[["init_date", "lead_hour", "City"] + ml_vars], on=["init_date", "lead_hour", "City"], how="left")
    else:
        df = df_sfc

    df["init_date"] = pd.to_datetime(df["init_date"]).dt.strftime("%Y-%m-%d")
    df["valid_ist"] = pd.to_datetime(df["valid_ist"])
    df["ist_date"] = df["valid_ist"].dt.strftime("%Y-%m-%d")
    df["ist_hour"] = df["valid_ist"].dt.hour.astype(int)
    df["target_date_h1"] = (pd.to_datetime(df["init_date"]) + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    return df.sort_values(["City", "init_date", "lead_hour"]).reset_index(drop=True)


def build_daily_t1_cams_features(chunk_dir: Path = CHUNK_DIR, out_path: Path = CAMS_ADS_DAILY_CACHE) -> pd.DataFrame:
    """
    Aggregate strictly `00Z` Day-`t` forecasts onto `(City, Date=t)` predicting `Target_Date_h1=t+1` IST.

    Also computes derived CPCB Indian National AQI sub-indices (including 8h-rolling max O3!),
    photochemical ozone indicators (`hcho/no2`, `PAN`, `UV x Tmax`, afternoon O3), dust/smoke/coal
    speciated aerosol markers, and meteorological dispersion proxies.
    """
    raw = load_merged_3h_chunks(chunk_dir)

    # Physical unit conversions -> ug/m^3 (CO -> mg/m^3), air density rho = P / (R_d * T)
    n_rows = len(raw)
    def _col(name: str) -> np.ndarray:
        return raw[name].to_numpy(dtype=np.float32) if name in raw.columns else np.full(n_rows, np.nan, dtype=np.float32)

    t2m = _col("sfc_t2m")
    d2m = _col("sfc_d2m")
    sp = _col("sfc_sp")
    # If lean sfc chunk omitted t2m/sp, approximate rho from Open-Meteo/ground NWP or standard barometric lookup
    rho = np.where((np.isfinite(sp)) & (np.isfinite(t2m)) & (t2m > 180.0), sp / (R_D * t2m), 1.15).astype(np.float32)

    raw["pm25_ug"] = np.clip(_col("sfc_pm2p5") * 1e9, 0.0, None)
    raw["pm10_ug"] = np.clip(_col("sfc_pm10") * 1e9, 0.0, None)
    raw["pm1_ug"] = np.clip(_col("sfc_pm1") * 1e9, 0.0, None)
    raw["coarse_pm_ug"] = np.clip(raw["pm10_ug"] - raw["pm25_ug"], 0.0, None)
    u10, v10 = _col("sfc_u10"), _col("sfc_v10")
    raw["ws10_ms"] = np.hypot(u10, v10)
    raw["rh2m_pct"] = _rh_from_t_td(t2m, d2m)
    raw["t2m_c"] = t2m - 273.15
    raw["aod550"] = _col("sfc_aod550")
    raw["duaod550"] = _col("sfc_duaod550")
    raw["omaod550"] = _col("sfc_omaod550")
    raw["bcaod550"] = _col("sfc_bcaod550")
    raw["suaod550"] = _col("sfc_suaod550")
    raw["gtco3"] = _col("sfc_gtco3")
    raw["tcno2"] = _col("sfc_tcno2")
    raw["tchcho"] = _col("sfc_tchcho")
    raw["uvbedcs"] = np.clip(_col("sfc_uvbedcs"), 0.0, None)

    has_ml = "ml137_go3" in raw.columns
    if has_ml:
        raw["o3_ug"] = np.clip(_col("ml137_go3") * rho * 1e9, 0.0, None)
        raw["no2_ug"] = np.clip(_col("ml137_no2") * rho * 1e9, 0.0, None)
        raw["no_ug"] = np.clip(_col("ml137_no") * rho * 1e9, 0.0, None)
        raw["co_mg"] = np.clip(_col("ml137_co") * rho * 1e6, 0.0, None)
        raw["so2_ug"] = np.clip(_col("ml137_so2") * rho * 1e9, 0.0, None)
        raw["hcho_ug"] = np.clip(_col("ml137_hcho") * rho * 1e9, 0.0, None)
        raw["pan_ug"] = np.clip(_col("ml137_pan") * rho * 1e9, 0.0, None)
    else:
        for col in ("o3_ug", "no2_ug", "no_ug", "co_mg", "so2_ug", "hcho_ug", "pan_ug"):
            raw[col] = np.nan

    # Time-aware handling for irregular lean forecast leads!
    # Lean ML137 leads = [21, 30, 33, 39] -> [02:30, 11:30, 14:30, 20:30 IST], gaps = [9, 3, 6]h.
    # Lean SFC leads   = [21, 33, 39]     -> [02:30, 14:30, 20:30 IST],        gaps = [12, 6]h.
    # Never mislabel unweighted rolling(2) across unequal gaps as an observed 8h average!
    raw = raw.sort_values(["City", "init_date", "lead_hour"]).reset_index(drop=True)
    t1 = raw[raw["ist_date"] == raw["target_date_h1"]].copy()
    t1["is_day_11_18"] = t1["ist_hour"].between(11, 18)
    t1["is_eve_17_23"] = t1["ist_hour"].between(17, 23)
    t1["is_night_00_06"] = t1["ist_hour"].between(0, 6)

    # Vectorized exact time-weighted trapezoidal average & uniform-hourly-interpolated 8h max estimate
    def _time_aware_daily(df_sub: pd.DataFrame) -> pd.DataFrame:
        # Compute continuous IST hour-of-day (e.g. 2.5, 11.5, 14.5, 20.5)
        h_ist = (pd.to_datetime(df_sub["valid_ist"]).dt.hour + pd.to_datetime(df_sub["valid_ist"]).dt.minute / 60.0).to_numpy(dtype=np.float32)
        d_tw = df_sub[["City", "init_date", "o3_ug", "co_mg", "pm25_ug", "pm10_ug"]].copy()
        d_tw["_h"] = h_ist

        # Fast vectorized pivot over exact IST hour for O3/CO (3-4 cols -> ~0.2s for 260k rows!)
        piv_o3 = d_tw.pivot_table(index=["City", "init_date"], columns="_h", values="o3_ug", aggfunc="mean")
        piv_co = d_tw.pivot_table(index=["City", "init_date"], columns="_h", values="co_mg", aggfunc="mean")
        piv_p25 = d_tw.pivot_table(index=["City", "init_date"], columns="_h", values="pm25_ug", aggfunc="mean")
        piv_p10 = d_tw.pivot_table(index=["City", "init_date"], columns="_h", values="pm10_ug", aggfunc="mean")

        def _interp_8h_max(piv: pd.DataFrame) -> np.ndarray:
            hrs = np.asarray(piv.columns, dtype=float)
            vals = piv.to_numpy(dtype=float)
            out_max = np.full(vals.shape[0], np.nan, dtype=np.float32)
            # Only interpolate across rows with >=2 finite anchors spanning >=6h
            grid = np.arange(max(0.0, np.ceil(hrs.min())), min(23.0, np.floor(hrs.max())) + 0.1, 1.0)
            if len(grid) < 8:
                return out_max
            # Precompute exact piecewise-linear weights for rows having full anchor columns (99.9%!)
            full_mask = np.isfinite(vals).all(axis=1)
            if full_mask.any():
                # Build linear interpolation matrix W: (len(grid), len(hrs))
                W = np.zeros((len(grid), len(hrs)), dtype=float)
                for gi, gx in enumerate(grid):
                    if gx <= hrs[0]:
                        W[gi, 0] = 1.0
                    elif gx >= hrs[-1]:
                        W[gi, -1] = 1.0
                    else:
                        j = int(np.searchsorted(hrs, gx) - 1)
                        t = (gx - hrs[j]) / max(hrs[j + 1] - hrs[j], 1e-6)
                        W[gi, j] = 1.0 - t
                        W[gi, j + 1] = t
                # Exact 8h boxcar average over interpolated hourly grid (float64 avoids BLAS fp32 matmul warnings)
                vf = np.asarray(vals[full_mask], dtype=np.float64)
                hourly_vals = np.sum(vf[:, None, :] * W[None, :, :], axis=2)
                csum = np.concatenate([np.zeros((hourly_vals.shape[0], 1)), np.cumsum(hourly_vals, axis=1)], axis=1)
                roll8 = (csum[:, 8:] - csum[:, :-8]) / 8.0
                out_max[full_mask] = np.max(roll8, axis=1).astype(np.float32)
            # Partial rows fallback
            for i in np.where(~full_mask)[0]:
                m = np.isfinite(vals[i])
                if m.sum() >= 2 and (hrs[m].max() - hrs[m].min()) >= 6.0:
                    hi = np.interp(grid, hrs[m], vals[i, m])
                    out_max[i] = float(np.convolve(hi, np.ones(8) / 8.0, mode="valid").max())
            return out_max

        def _trapz_mean(piv: pd.DataFrame) -> np.ndarray:
            hrs = np.asarray(piv.columns, dtype=float)
            vals = piv.to_numpy(dtype=float)
            out_m = np.full(vals.shape[0], np.nan, dtype=np.float32)
            if len(hrs) < 2:
                return out_m
            span = float(hrs[-1] - hrs[0])
            dh = np.diff(hrs)
            full_mask = np.isfinite(vals).all(axis=1)
            if full_mask.any() and span > 0:
                vf = vals[full_mask]
                out_m[full_mask] = (np.sum(0.5 * (vf[:, :-1] + vf[:, 1:]) * dh[None, :], axis=1) / span).astype(np.float32)
            for i in np.where(~full_mask)[0]:
                m = np.isfinite(vals[i])
                if m.sum() >= 2:
                    sp_i = float(hrs[m][-1] - hrs[m][0])
                    if sp_i > 0:
                        out_m[i] = float(np.trapz(vals[i, m], hrs[m]) / sp_i)
                elif m.sum() == 1:
                    out_m[i] = float(vals[i, m][0])
            return out_m

        res_o3 = piv_o3.index.to_frame(index=False)
        res_o3["cads_o3_interp8h_est"] = _interp_8h_max(piv_o3)
        res_o3["cads_o3_tw_mean"] = _trapz_mean(piv_o3)
        res_co = piv_co.index.to_frame(index=False)
        res_co["cads_co_interp8h_est"] = _interp_8h_max(piv_co)
        res_p25 = piv_p25.index.to_frame(index=False)
        res_p25["cads_pm25_tw_mean"] = _trapz_mean(piv_p25)
        res_p10 = piv_p10.index.to_frame(index=False)
        res_p10["cads_pm10_tw_mean"] = _trapz_mean(piv_p10)
        return (
            res_o3.merge(res_co, on=["City", "init_date"], how="outer")
            .merge(res_p25, on=["City", "init_date"], how="outer")
            .merge(res_p10, on=["City", "init_date"], how="outer")
        )

    tw_df = _time_aware_daily(t1)
    # Assign honest aliases so legacy callers stay readable while new features explicitly flag interpolated estimates
    raw["o3_8h_roll"] = np.nan
    raw["co_8h_roll"] = np.nan

    # Also store lead 18 (23:30 IST on Day t) as initial state anchor (strictly from Day t 00Z run!)
    l18 = raw[raw["lead_hour"] == 18][["City", "init_date", "pm25_ug", "pm10_ug", "o3_ug", "no2_ug", "ws10_ms"]].copy()
    l18 = l18.rename(columns={
        "pm25_ug": "cads_pm25_t0_23z",
        "pm10_ug": "cads_pm10_t0_23z",
        "o3_ug": "cads_o3_t0_23z",
        "no2_ug": "cads_no2_t0_23z",
        "ws10_ms": "cads_ws_t0_23z",
    })

    # Fast vectorized aggregation on (City, init_date)
    base_agg = t1.groupby(["City", "init_date"], as_index=False).agg(
        city_group=("city_group", "first"),
        cads_pm25_mean=("pm25_ug", "mean"),
        cads_pm25_max=("pm25_ug", "max"),
        cads_pm25_min=("pm25_ug", "min"),
        cads_pm25_std=("pm25_ug", "std"),
        cads_pm10_mean=("pm10_ug", "mean"),
        cads_pm10_max=("pm10_ug", "max"),
        cads_pm10_std=("pm10_ug", "std"),
        cads_pm1_mean=("pm1_ug", "mean"),
        cads_coarse_mean=("coarse_pm_ug", "mean"),
        cads_coarse_max=("coarse_pm_ug", "max"),
        cads_o3_mean=("o3_ug", "mean"),
        cads_o3_max=("o3_ug", "max"),
        cads_no2_mean=("no2_ug", "mean"),
        cads_no2_max=("no2_ug", "max"),
        cads_no_mean=("no_ug", "mean"),
        cads_co_mean=("co_mg", "mean"),
        cads_so2_mean=("so2_ug", "mean"),
        cads_so2_max=("so2_ug", "max"),
        cads_hcho_mean=("hcho_ug", "mean"),
        cads_hcho_max=("hcho_ug", "max"),
        cads_pan_mean=("pan_ug", "mean"),
        cads_pan_max=("pan_ug", "max"),
        cads_aod_mean=("aod550", "mean"),
        cads_aod_max=("aod550", "max"),
        cads_duaod_mean=("duaod550", "mean"),
        cads_duaod_max=("duaod550", "max"),
        cads_omaod_mean=("omaod550", "mean"),
        cads_bcaod_mean=("bcaod550", "mean"),
        cads_suaod_mean=("suaod550", "mean"),
        cads_gtco3_mean=("gtco3", "mean"),
        cads_tcno2_mean=("tcno2", "mean"),
        cads_tchcho_mean=("tchcho", "mean"),
        cads_t2m_mean=("t2m_c", "mean"),
        cads_t2m_max=("t2m_c", "max"),
        cads_t2m_min=("t2m_c", "min"),
        cads_rh_mean=("rh2m_pct", "mean"),
        cads_rh_min=("rh2m_pct", "min"),
        cads_ws10_mean=("ws10_ms", "mean"),
        cads_ws10_min=("ws10_ms", "min"),
        cads_uv_max=("uvbedcs", "max"),
        cads_uv_sum=("uvbedcs", "sum"),
        cads_n_steps=("lead_hour", "size"),
    )

    # Sub-day diurnal regimes (night accumulation, afternoon O3 peak, evening buildup)
    # Explicit 11:30–14:30 IST photochemical peak window (never diluted by 02:30 IST!)
    pk_o3 = t1[t1["ist_hour"].isin([11, 14, 15])].groupby(["City", "init_date"], as_index=False).agg(
        cads_o3_peak_11_14=("o3_ug", "mean"),
    )
    aft = t1[t1["is_day_11_18"]].groupby(["City", "init_date"], as_index=False).agg(
        cads_o3_aft=("o3_ug", "mean"),
        cads_o3_aft_max=("o3_ug", "max"),
        cads_no2_aft=("no2_ug", "mean"),
        cads_hcho_aft=("hcho_ug", "mean"),
        cads_pan_aft=("pan_ug", "mean"),
        cads_pm25_aft=("pm25_ug", "mean"),
        cads_pm10_aft=("pm10_ug", "mean"),
    )
    eve = t1[t1["is_eve_17_23"]].groupby(["City", "init_date"], as_index=False).agg(
        cads_pm25_eve=("pm25_ug", "mean"),
        cads_pm10_eve=("pm10_ug", "mean"),
        cads_no2_eve=("no2_ug", "mean"),
        cads_o3_eve=("o3_ug", "mean"),
        cads_ws10_eve=("ws10_ms", "mean"),
    )
    ngt = t1[t1["is_night_00_06"]].groupby(["City", "init_date"], as_index=False).agg(
        cads_pm25_ngt=("pm25_ug", "mean"),
        cads_pm10_ngt=("pm10_ug", "mean"),
        cads_ws10_ngt=("ws10_ms", "mean"),
        cads_no2_ngt=("no2_ug", "mean"),
    )

    df = base_agg.merge(tw_df, on=["City", "init_date"], how="left")
    df = df.merge(pk_o3, on=["City", "init_date"], how="left")
    df = df.merge(aft, on=["City", "init_date"], how="left")
    df = df.merge(eve, on=["City", "init_date"], how="left")
    df = df.merge(ngt, on=["City", "init_date"], how="left")
    df = df.merge(l18, on=["City", "init_date"], how="left")
    # Replace unweighted irregular-gap placeholders with honest hourly-interpolated 8h estimates
    df["cads_o3_8h_max"] = df["cads_o3_interp8h_est"]
    df["cads_co_8h_max"] = df["cads_co_interp8h_est"]

    # Rename init_date -> Date (forecast issued on Date=t predicting Target_Date_h1=t+1)
    df = df.rename(columns={"init_date": "Date"})

    # Official Indian CPCB NAQI sub-indices computed from CAMS t+1 forecasts
    df["cads_has_ml137"] = df["cads_o3_8h_max"].notna().astype(np.float32)
    df["cads_sub_pm25"] = _vec_sub_index("PM2.5", df["cads_pm25_mean"].to_numpy(dtype=np.float32))
    df["cads_sub_pm10"] = _vec_sub_index("PM10", df["cads_pm10_mean"].to_numpy(dtype=np.float32))
    df["cads_sub_pm25_max"] = _vec_sub_index("PM2.5", df["cads_pm25_max"].to_numpy(dtype=np.float32))
    df["cads_sub_pm10_max"] = _vec_sub_index("PM10", df["cads_pm10_max"].to_numpy(dtype=np.float32))
    df["cads_sub_o3_8h"] = _vec_sub_index("O3", df["cads_o3_8h_max"].to_numpy(dtype=np.float32))
    df["cads_sub_o3_max"] = _vec_sub_index("O3", df["cads_o3_max"].to_numpy(dtype=np.float32))
    df["cads_sub_no2"] = _vec_sub_index("NO2", df["cads_no2_mean"].to_numpy(dtype=np.float32))
    df["cads_sub_so2"] = _vec_sub_index("SO2", df["cads_so2_mean"].to_numpy(dtype=np.float32))
    df["cads_sub_co"] = _vec_sub_index("CO", df["cads_co_8h_max"].to_numpy(dtype=np.float32))

    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("ignore", RuntimeWarning)
        sub_mat = df[["cads_sub_pm25", "cads_sub_pm10", "cads_sub_o3_8h", "cads_sub_no2", "cads_sub_so2", "cads_sub_co"]].to_numpy(dtype=np.float32)
        df["cads_aqi_t1"] = np.where(np.isfinite(sub_mat).any(axis=1), np.nanmax(sub_mat, axis=1), np.nan).astype(np.float32)
        pm_mat = df[["cads_sub_pm25", "cads_sub_pm10"]].to_numpy(dtype=np.float32)
        df["cads_aqi_pm_only"] = np.where(np.isfinite(pm_mat).any(axis=1), np.nanmax(pm_mat, axis=1), np.nan).astype(np.float32)
        pmax_mat = df[["cads_sub_pm25_max", "cads_sub_pm10_max", "cads_sub_o3_max"]].to_numpy(dtype=np.float32)
        df["cads_aqi_t1_pmax"] = np.where(np.isfinite(pmax_mat).any(axis=1), np.nanmax(pmax_mat, axis=1), np.nan).astype(np.float32)
    # Preserve genuine NaN when ml137 ozone or PM is missing (never coerce NaN > x to 0.0!)
    s_o3 = df["cads_sub_o3_8h"].to_numpy(dtype=np.float32)
    s_pm = df["cads_aqi_pm_only"].to_numpy(dtype=np.float32)
    df["cads_o3_is_dominant"] = np.where(np.isfinite(s_o3) & np.isfinite(s_pm), (s_o3 > s_pm).astype(np.float32), np.nan).astype(np.float32)
    df["cads_o3_minus_pm_sub"] = np.where(np.isfinite(s_o3) & np.isfinite(s_pm), s_o3 - s_pm, np.nan).astype(np.float32)
    df["cads_rho_used_default"] = (df["cads_t2m_mean"].isna()).astype(np.float32)

    # Physical chemistry & aerosol ratios (safe denominators)
    df["cads_pm25_over_pm10"] = (df["cads_pm25_mean"] / (df["cads_pm10_mean"] + 1.0)).astype(np.float32)
    df["cads_pm1_over_pm25"] = (df["cads_pm1_mean"] / (df["cads_pm25_mean"] + 1.0)).astype(np.float32)
    df["cads_dust_frac_aod"] = (df["cads_duaod_mean"] / (df["cads_aod_mean"] + 0.01)).astype(np.float32)
    df["cads_smoke_aod"] = (df["cads_omaod_mean"] + df["cads_bcaod_mean"]).astype(np.float32)
    df["cads_smoke_frac_aod"] = (df["cads_smoke_aod"] / (df["cads_aod_mean"] + 0.01)).astype(np.float32)
    df["cads_hcho_over_no2"] = (df["cads_hcho_aft"] / (df["cads_no2_aft"] + 1.0)).astype(np.float32)
    df["cads_tchcho_over_tcno2"] = (df["cads_tchcho_mean"] / (df["cads_tcno2_mean"] + 1e-7)).astype(np.float32)
    df["cads_no_over_no2"] = (df["cads_no_mean"] / (df["cads_no2_mean"] + 0.5)).astype(np.float32)
    df["cads_ox_ug"] = (df["cads_o3_aft"] + df["cads_no2_aft"]).astype(np.float32)
    df["cads_o3_photo_proxy"] = (df["cads_uv_max"] * np.maximum(df["cads_t2m_max"], 0.0)).astype(np.float32)
    df["cads_pm25_diurnal_ramp"] = (df["cads_pm25_eve"] - df["cads_pm25_aft"]).astype(np.float32)
    df["cads_pm25_t1_vs_t0_23z"] = (df["cads_pm25_mean"] - df["cads_pm25_t0_23z"]).astype(np.float32)
    df["cads_pm10_t1_vs_t0_23z"] = (df["cads_pm10_mean"] - df["cads_pm10_t0_23z"]).astype(np.float32)
    df["cads_o3_t1_vs_t0_23z"] = (df["cads_o3_8h_max"] - df["cads_o3_t0_23z"]).astype(np.float32)
    df["cads_ws_t1_vs_t0_23z"] = (df["cads_ws10_mean"] - df["cads_ws_t0_23z"]).astype(np.float32)
    df["cads_pm25_over_ws"] = (df["cads_pm25_mean"] / (df["cads_ws10_mean"] + 0.5)).astype(np.float32)
    df["cads_o3_x_dry"] = (df["cads_o3_8h_max"] * (100.0 - df["cads_rh_min"]) / 100.0).astype(np.float32)
    df["cads_dust_x_wind"] = (df["cads_duaod_max"] * df["cads_ws10_mean"]).astype(np.float32)

    # Causal day-over-day forecast jumps (comparing today's 00Z forecast for t+1 vs yesterday's 00Z forecast for t!)
    df = df.sort_values(["City", "Date"]).reset_index(drop=True)
    for col in ("cads_aqi_t1", "cads_pm25_mean", "cads_pm10_mean", "cads_o3_8h_max", "cads_duaod_max", "cads_aod_mean", "cads_smoke_aod", "cads_no2_mean", "cads_so2_mean"):
        prev = df.groupby("City")[col].shift(1)
        prev_d = pd.to_datetime(df.groupby("City")["Date"].shift(1))
        cur_d = pd.to_datetime(df["Date"])
        is_consec = (cur_d - prev_d).dt.days == 1
        df[f"{col}_diff1"] = np.where(is_consec, df[col] - prev, np.nan).astype(np.float32)

    # Strictly calendar-day 3D rolling mean of CAMS forecasts (handles missing 2022Q2 ML137 gap cleanly!)
    df["_dt"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["City", "_dt"]).reset_index(drop=True)
    for src_c, dst_c in [("cads_aqi_t1", "cads_aqi_roll3"), ("cads_o3_8h_max", "cads_o3_roll3"), ("cads_pm25_mean", "cads_pm25_roll3")]:
        vals_out = np.full(len(df), np.nan, dtype=np.float32)
        for _, g in df.groupby("City", sort=False):
            s = pd.Series(g[src_c].to_numpy(dtype=float), index=g["_dt"])
            vals_out[g.index.to_numpy()] = s.rolling("3D", min_periods=1).mean().to_numpy(dtype=np.float32)
        df[dst_c] = vals_out
    df = df.drop(columns=["_dt"])

    df["cads_pm25_log"] = np.log1p(np.maximum(df["cads_pm25_mean"], 0.0)).astype(np.float32)
    df["cads_pm10_log"] = np.log1p(np.maximum(df["cads_pm10_mean"], 0.0)).astype(np.float32)
    df["cads_duaod_log"] = np.log1p(np.maximum(df["cads_duaod_max"], 0.0) * 10.0).astype(np.float32)
    df["cads_aod_log"] = np.log1p(np.maximum(df["cads_aod_mean"], 0.0) * 10.0).astype(np.float32)
    # PM2.5 nocturnal buildup / diurnal jump proxies strictly from Day-t 00Z forecast
    df["cads_pm25_ngt_minus_aft"] = (df["cads_pm25_ngt"] - df["cads_pm25_aft"]).astype(np.float32)
    df["cads_pm25_eve_minus_ngt"] = (df["cads_pm25_eve"] - df["cads_pm25_ngt"]).astype(np.float32)
    df["cads_pm25_max_over_mean"] = (df["cads_pm25_max"] / (df["cads_pm25_mean"] + 5.0)).astype(np.float32)

    # Regional / basin-wide CAMS 00Z t+1 background (leave-one-city-out, strictly pre-issued 00Z!)
    from src.v32_spatial_station_pipeline import AIR_BASIN_MAP
    df["_basin"] = df["City"].map(lambda c: AIR_BASIN_MAP.get(str(c), 5))
    for col in ("cads_pm25_mean", "cads_pm10_mean", "cads_o3_8h_max", "cads_duaod_max"):
        grp_sum = df.groupby(["Date", "_basin"])[col].transform("sum")
        grp_cnt = df.groupby(["Date", "_basin"])[col].transform("count")
        v_self = df[col].fillna(0.0)
        has_self = df[col].notna().astype(float)
        denom = np.maximum(grp_cnt - has_self, 0.0)
        df[f"{col}_basin_bg"] = np.where(denom >= 1.0, (grp_sum - v_self) / np.maximum(denom, 1.0), np.nan).astype(np.float32)
    df = df.drop(columns=["_basin"])

    # Strictly causal 1-day delta vs yesterday's Day-t ground is computed after merging with ground df_fe
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False, compression="zstd")
    return df


def attach_cams_ads_features(
    df_fe: pd.DataFrame,
    cams_daily: pd.DataFrame,
    ground_aqi_col: str = "v38_aqi_00_22",
    ground_pm25_col: str = "v38_pm25_00_22",
    ground_pm10_col: str = "v38_pm10_00_22",
    ground_o3_col: str = "v38_o3_max8h_00_22",
    include_causal_bias: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Merge causal `00Z t+1` CAMS ADS features onto supervised AirSeva frame (`City`, `Date`),
    and compute strictly causal ground-vs-forecast anchor deltas & calendar-verified 30D bias correction.
    """
    import warnings as _w

    c_cols = [c for c in cams_daily.columns if c.startswith("cads_")]
    out = df_fe.merge(cams_daily[["City", "Date"] + c_cols], on=["City", "Date"], how="left")
    new_cols = list(c_cols)

    # Exact air-density rescaling when lean `sfc` chunk omitted `sfc_t2m`/`sfc_sp` (default rho=1.15)
    if (
        "cads_rho_used_default" in out.columns
        and "fc_t1_pressure_mean" in out.columns
        and "fc_t1_temp_mean" in out.columns
    ):
        p_raw = pd.to_numeric(out["fc_t1_pressure_mean"], errors="coerce").to_numpy(dtype=float)
        p_ok = p_raw[np.isfinite(p_raw)]
        if len(p_ok) > 0 and (np.median(p_ok) < 700.0 or np.median(p_ok) > 1100.0):
            raise ValueError(f"fc_t1_pressure_mean expected in hPa (700..1100), got median={np.median(p_ok):.1f}")
        need_rho = out["cads_rho_used_default"].fillna(0.0).to_numpy(dtype=float) > 0.5
        p_pa = p_raw * 100.0
        t_k = pd.to_numeric(out["fc_t1_temp_mean"], errors="coerce").to_numpy(dtype=float) + 273.15
        valid_rho = need_rho & np.isfinite(p_pa) & np.isfinite(t_k) & (t_k > 180.0) & (p_pa > 50000.0)
        if valid_rho.any():
            scale = np.ones(len(out), dtype=np.float32)
            scale[valid_rho] = ((p_pa[valid_rho] / (R_D * t_k[valid_rho])) / 1.15).astype(np.float32)
            for gc in (
                "cads_o3_mean", "cads_o3_max", "cads_o3_8h_max", "cads_o3_interp8h_est", "cads_o3_tw_mean",
                "cads_o3_peak_11_14", "cads_o3_aft", "cads_o3_aft_max", "cads_o3_eve", "cads_o3_t0_23z",
                "cads_no2_mean", "cads_no2_max", "cads_no2_aft", "cads_no2_eve", "cads_no2_ngt",
                "cads_co_mean", "cads_co_8h_max", "cads_co_interp8h_est", "cads_so2_mean",
                "cads_so2_max", "cads_ox_ug", "cads_o3_roll3",
            ):
                if gc in out.columns:
                    out[gc] = (out[gc].to_numpy(dtype=np.float32) * scale).astype(np.float32)
            out["cads_sub_o3_8h"] = _vec_sub_index("O3", out["cads_o3_8h_max"].to_numpy(dtype=np.float32))
            out["cads_sub_o3_max"] = _vec_sub_index("O3", out["cads_o3_max"].to_numpy(dtype=np.float32))
            out["cads_sub_no2"] = _vec_sub_index("NO2", out["cads_no2_mean"].to_numpy(dtype=np.float32))
            out["cads_sub_so2"] = _vec_sub_index("SO2", out["cads_so2_mean"].to_numpy(dtype=np.float32))
            out["cads_sub_co"] = _vec_sub_index("CO", out["cads_co_8h_max"].to_numpy(dtype=np.float32))
            with _w.catch_warnings():
                _w.simplefilter("ignore", RuntimeWarning)
                sub_mat = out[["cads_sub_pm25", "cads_sub_pm10", "cads_sub_o3_8h", "cads_sub_no2", "cads_sub_so2", "cads_sub_co"]].to_numpy(dtype=np.float32)
                out["cads_aqi_t1"] = np.where(np.isfinite(sub_mat).any(axis=1), np.nanmax(sub_mat, axis=1), np.nan).astype(np.float32)
                pm_mat = out[["cads_sub_pm25", "cads_sub_pm10"]].to_numpy(dtype=np.float32)
                out["cads_aqi_pm_only"] = np.where(np.isfinite(pm_mat).any(axis=1), np.nanmax(pm_mat, axis=1), np.nan).astype(np.float32)
            s_o3 = out["cads_sub_o3_8h"].to_numpy(dtype=np.float32)
            s_pm = out["cads_aqi_pm_only"].to_numpy(dtype=np.float32)
            out["cads_o3_is_dominant"] = np.where(np.isfinite(s_o3) & np.isfinite(s_pm), (s_o3 > s_pm).astype(np.float32), np.nan).astype(np.float32)
            out["cads_o3_minus_pm_sub"] = np.where(np.isfinite(s_o3) & np.isfinite(s_pm), s_o3 - s_pm, np.nan).astype(np.float32)

    # Ground-vs-forecast jumps (strictly using Day-t <=22:59 IST ground + Day-t 00Z t+1 forecast!)
    if ground_aqi_col in out.columns:
        g_aqi = pd.to_numeric(out[ground_aqi_col], errors="coerce").to_numpy(dtype=np.float32)
        out["cads_aqi_jump_vs_t0"] = (out["cads_aqi_t1"].to_numpy(dtype=np.float32) - g_aqi).astype(np.float32)
        out["cads_aqi_pm_jump_vs_t0"] = (out["cads_aqi_pm_only"].to_numpy(dtype=np.float32) - g_aqi).astype(np.float32)
        out["cads_aqi_ratio_vs_t0"] = (out["cads_aqi_t1"].to_numpy(dtype=np.float32) / (np.maximum(g_aqi, 0.0) + 15.0)).astype(np.float32)
        out["cads_dist_300"] = (out["cads_aqi_t1"].to_numpy(dtype=np.float32) - 300.0).astype(np.float32)
        out["cads_o3_exceed_gap"] = (out["cads_sub_o3_8h"].to_numpy(dtype=np.float32) - 200.0).astype(np.float32)
        new_cols += ["cads_aqi_jump_vs_t0", "cads_aqi_pm_jump_vs_t0", "cads_aqi_ratio_vs_t0", "cads_dist_300", "cads_o3_exceed_gap"]

    if ground_pm25_col in out.columns:
        gp25 = pd.to_numeric(out[ground_pm25_col], errors="coerce").to_numpy(dtype=np.float32)
        out["cads_pm25_jump_vs_t0"] = (out["cads_pm25_mean"].to_numpy(dtype=np.float32) - gp25).astype(np.float32)
        out["cads_pm25_ratio_vs_t0"] = (out["cads_pm25_mean"].to_numpy(dtype=np.float32) / (np.maximum(gp25, 0.0) + 10.0)).astype(np.float32)
        out["cads_pm25_dist_120"] = (out["cads_pm25_mean"].to_numpy(dtype=np.float32) - 120.0).astype(np.float32)
        out["cads_pm25_sub_jump_vs_t0"] = (out["cads_sub_pm25"].to_numpy(dtype=np.float32) - _vec_sub_index("PM2.5", gp25)).astype(np.float32)
        new_cols += ["cads_pm25_jump_vs_t0", "cads_pm25_ratio_vs_t0", "cads_pm25_dist_120", "cads_pm25_sub_jump_vs_t0"]
    if ground_pm10_col in out.columns:
        gp10 = pd.to_numeric(out[ground_pm10_col], errors="coerce").to_numpy(dtype=np.float32)
        out["cads_pm10_jump_vs_t0"] = (out["cads_pm10_mean"].to_numpy(dtype=np.float32) - gp10).astype(np.float32)
        new_cols.append("cads_pm10_jump_vs_t0")
    if ground_o3_col in out.columns:
        go3 = pd.to_numeric(out[ground_o3_col], errors="coerce").to_numpy(dtype=np.float32)
        out["cads_o3_jump_vs_t0"] = (out["cads_o3_8h_max"].to_numpy(dtype=np.float32) - go3).astype(np.float32)
        new_cols.append("cads_o3_jump_vs_t0")

    # Calendar-verified causal 30D trailing city CAMS bias/ratio (strictly Target_Date_h1 <= Date - 1 day!)
    # Computed via time-indexed rolling on completed Target_Date_h1, NEVER row-shifted across gaps!
    if include_causal_bias and "Target_AQI_h1" in out.columns:
        out["_issue_dt"] = pd.to_datetime(out["Date"])
        out["_tgt_dt"] = pd.to_datetime(out["Target_Date_h1"]) if "Target_Date_h1" in out.columns else (out["_issue_dt"] + pd.Timedelta(days=1))
        out = out.sort_values(["City", "_issue_dt"]).reset_index(drop=True)

        # Build completed-history series keyed by (City, Target_Date_h1) and look up at (Date - 1 day)
        t_aqi = pd.to_numeric(out["Target_AQI_h1"], errors="coerce")
        bias_specs = [
            ("aqi", t_aqi, out["cads_aqi_t1"], 10.0, "cads_city_bias_30d_s2", "cads_aqi_t1_bias_corr", "cads_city_ratio_30d_s2", "cads_aqi_t1_ratio_corr"),
        ]
        pm25_gt_col = "Tomorrow_PM2.5" if "Tomorrow_PM2.5" in out.columns else ("Tomorrow_PM25" if "Tomorrow_PM25" in out.columns else None)
        if pm25_gt_col is not None:
            bias_specs.append(
                ("pm25", pd.to_numeric(out[pm25_gt_col], errors="coerce"), out["cads_pm25_mean"], 8.0, "cads_pm25_bias_30d_s2", "cads_pm25_bias_corr", "cads_pm25_ratio_30d_s2", "cads_pm25_ratio_corr")
            )

        for _, gt_s, fc_s, eps, b_col, bcorr_col, r_col, rcorr_col in bias_specs:
            b_out = np.full(len(out), np.nan, dtype=np.float32)
            r_out = np.full(len(out), np.nan, dtype=np.float32)
            err_all = (gt_s - fc_s).to_numpy(dtype=float)
            rat_all = np.clip((gt_s.to_numpy(dtype=float) + eps) / (fc_s.to_numpy(dtype=float) + eps), 0.2, 5.0)
            for _, g in out.groupby("City", sort=False):
                idx_g = g.index.to_numpy()
                tgt_dt = g["_tgt_dt"].to_numpy()
                iss_dt = g["_issue_dt"].to_numpy()
                # Completed observation rows indexed by Target_Date_h1 (sorted ascending)
                df_h = pd.DataFrame({
                    "tgt_dt": pd.to_datetime(tgt_dt),
                    "err": err_all[idx_g],
                    "rat": rat_all[idx_g],
                }).dropna(subset=["err"]).sort_values("tgt_dt")
                if len(df_h) < 5:
                    continue
                df_h = df_h.drop_duplicates(subset=["tgt_dt"], keep="last").set_index("tgt_dt")
                df_h["err_med30"] = df_h["err"].rolling("30D", min_periods=5).median()
                df_h["rat_med30"] = df_h["rat"].rolling("30D", min_periods=5).median()
                # Strictly look back to Target_Date_h1 <= (issue_dt - 1 day) -> ZERO leakage!
                q_dt = pd.DataFrame({"q": pd.to_datetime(iss_dt) - pd.Timedelta(days=1)}).reset_index()
                m_asof = pd.merge_asof(
                    q_dt.sort_values("q"),
                    df_h[["err_med30", "rat_med30"]].reset_index().rename(columns={"tgt_dt": "h_dt"}).sort_values("h_dt"),
                    left_on="q", right_on="h_dt", direction="backward", tolerance=pd.Timedelta("30D"),
                ).sort_values("index")
                # Programmatic zero-leakage assertion
                ok_dt = m_asof["h_dt"].notna()
                if ok_dt.any():
                    assert (m_asof.loc[ok_dt, "h_dt"] <= m_asof.loc[ok_dt, "q"]).all(), "Causal bias leakage detected!"
                b_out[idx_g] = m_asof["err_med30"].to_numpy(dtype=np.float32)
                r_out[idx_g] = m_asof["rat_med30"].to_numpy(dtype=np.float32)

            out[b_col] = b_out
            out[r_col] = r_out
            out[bcorr_col] = np.clip(fc_s.to_numpy(dtype=np.float32) + np.nan_to_num(b_out, nan=0.0), 0.0, 999.0).astype(np.float32)
            out[rcorr_col] = np.clip(fc_s.to_numpy(dtype=np.float32) * np.nan_to_num(r_out, nan=1.0), 0.0, 999.0).astype(np.float32)
            new_cols += [b_col, bcorr_col, r_col, rcorr_col]

        out = out.drop(columns=["_issue_dt", "_tgt_dt"])

    return out, new_cols


if __name__ == "__main__":
    df_d = build_daily_t1_cams_features()
    print(f"Built {CAMS_ADS_DAILY_CACHE}: shape={df_d.shape}, cities={df_d['City'].nunique()}, dates={df_d['Date'].min()}..{df_d['Date'].max()}")
