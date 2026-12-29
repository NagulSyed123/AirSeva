"""
AirSeva V3.9 — Live Operational Ground-Anchored Hybrid (`V3.9_RT_Snapshot_Hybrid`) Engine.

Solves Task 2 & Task 3 operational feature parity:
- Uses ONLY features 100% available in live production TODAY when `DATA_GOV_IN_API_KEY` is configured:
    1. Live `data.gov.in` OGD CPCB Ground Snapshot (`avg_value` sub-indices inverted to physical concentrations,
       cross-station `p10/p90/iqr/frac_gt120` dispersion, & 25-hub upwind spatial neighbor carryover).
    2. Open-Meteo CAMS (`past_days <= 7`, `0` ERA5, `0` lag14/lag30 skew).
    3. Open-Meteo NWP (`nwp_t0_*` surface state + pre-issued `fc_t1_*` tomorrow dispersion & collapse).
    4. NASA FIRMS (`<=22h` upwind FRP), deterministic `Target_Date_h1` Diwali calendar, geo & <=2024 priors.
- Also trains a pure CPCB+NWP ablation (`V3.9_RT_CPCB_Only`, 0 CAMS) and a `Sep 8–Oct 14, 2026`-calibrated
  FMI SILAM CTM fusion tier (`V3.9_RT_CPCB+CAMS+SILAM_Hybrid`) evaluated untouched on `Oct 15–Nov 8, 2026`.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.special import logit
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CITY_COORDS  # noqa: E402
from scripts.analyze_v3_classification_baseline import compute_detailed_metrics  # noqa: E402
from src.preprocessing import calc_cpcb_sub_index  # noqa: E402
from src.uncertainty import SplitConformalIntervalCalibrator  # noqa: E402
from src.v32_spatial_station_pipeline import AIR_BASIN_MAP, _haversine_and_bearing_matrix  # noqa: E402
from src.v34_cpcb_realtime import fetch_realtime_cpcb_data_gov, get_data_gov_api_key  # noqa: E402
from src.v35_operational_router import fetch_silam_live_for_city  # noqa: E402
from src.v37_nextday_features import add_v37_festival_features  # noqa: E402
from src.v38_api_cache import cached_fetch_json  # noqa: E402
from src.v38_operational_model import _build_ops_frame, _predict_ops_bundle, build_v38_ops_live_row  # noqa: E402
from src.weather_fetcher import clear_telemetry_cache, fetch_recent_city_observations  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "reports" / "v39_opt"
BUNDLE_PATH = OUT_DIR / "v39_rt_hybrid_bundle.joblib"


def _vec_si(pollutant: str, arr: np.ndarray) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=float)
    for i, v in enumerate(arr):
        if np.isfinite(v) and v >= 0.0:
            s = calc_cpcb_sub_index(pollutant, float(v))
            if s is not None:
                out[i] = float(s)
    return out


def _add_rt_spatial_carryover(df: pd.DataFrame, wd_col: str = "nwp_t0_wind_dir") -> pd.DataFrame:
    """Compute upwind & nearby neighbor PM2.5/AQI strictly from contemporaneous CPCB ground snapshots."""
    out = df.copy()
    cities = sorted(CITY_COORDS.keys())
    c_to_i = {c: i for i, c in enumerate(cities)}
    n_c = len(cities)
    dist_mat, brng_mat = _haversine_and_bearing_matrix(cities)

    dates = sorted(out["Date"].dropna().unique())
    d_to_i = {d: i for i, d in enumerate(dates)}
    g_pm25 = np.full((len(dates), n_c), np.nan, dtype=float)
    g_aqi = np.full((len(dates), n_c), np.nan, dtype=float)
    for r in out[["Date", "City", "rt_pm25", "rt_aqi"]].itertuples(index=False):
        ci = c_to_i.get(str(r.City))
        di = d_to_i.get(str(r.Date))
        if ci is not None and di is not None:
            g_pm25[di, ci] = r.rt_pm25
            g_aqi[di, ci] = r.rt_aqi

    sp_up_pm = np.full(len(out), np.nan, dtype=float)
    sp_nr_pm = np.full(len(out), np.nan, dtype=float)
    sp_up_aq = np.full(len(out), np.nan, dtype=float)
    delhi_i = c_to_i.get("Delhi")
    sp_dl_pm = np.full(len(out), np.nan, dtype=float)

    for c_name, grp in out.groupby("City", sort=False):
        ci = c_to_i.get(str(c_name))
        ix = grp.index.to_numpy()
        d_rows = np.array([d_to_i[d] for d in grp["Date"]], dtype=int)
        if ci is None:
            continue
        dc = dist_mat[ci]
        bc = brng_mat[ci]
        is_self = np.arange(n_c) == ci
        valid_r = (~is_self) & (dc <= 600.0)
        if not valid_r.any():
            continue
        wd_c = pd.to_numeric(out.loc[ix, wd_col], errors="coerce").fillna(270.0).to_numpy()
        pm_mat = g_pm25[d_rows]
        aq_mat = g_aqi[d_rows]
        k_d = np.where(valid_r, np.exp(-dc / 220.0), 0.0)[None, :]
        k_n = np.where((~is_self) & (dc <= 350.0), np.exp(-dc / 150.0), 0.0)[None, :]
        ang = np.deg2rad(wd_c[:, None] - bc[None, :])
        k_u = k_d * (np.maximum(0.0, np.cos(ang)) ** 2)

        def _wavg(mat: np.ndarray, wts: np.ndarray) -> np.ndarray:
            ok = np.isfinite(mat) & (wts > 1e-6)
            ws = np.where(ok, wts, 0.0)
            den = ws.sum(axis=1)
            num = np.where(ok, mat * ws, 0.0).sum(axis=1)
            return np.where(den > 1e-6, num / np.maximum(den, 1e-8), np.nan)

        sp_up_pm[ix] = _wavg(pm_mat, k_u)
        sp_nr_pm[ix] = _wavg(pm_mat, k_n)
        sp_up_aq[ix] = _wavg(aq_mat, k_u)
        if delhi_i is not None:
            sp_dl_pm[ix] = pm_mat[:, delhi_i]

    out["rt_sp_upwind_pm25"] = sp_up_pm
    out["rt_sp_near_pm25"] = sp_nr_pm
    out["rt_sp_upwind_aqi"] = sp_up_aq
    out["rt_sp_upwind_minus_self"] = sp_up_aq - pd.to_numeric(out["rt_aqi"], errors="coerce")
    out["rt_sp_delhi_pm25"] = sp_dl_pm
    return out


def build_rt_snapshot_feature_frame(
    df_v38_sup: pd.DataFrame,
    df_ops_cams: Optional[pd.DataFrame] = None,
    city_hr_rate: Optional[Dict[str, float]] = None,
    elevations: Optional[Dict[str, float]] = None,
    city_to_id: Optional[Dict[str, int]] = None,
    climate_priors: Optional[Dict[Tuple[str, int], Tuple[float, float]]] = None,
) -> pd.DataFrame:
    """
    Assemble Day-1 OGD-equivalent ground snapshot + CAMS + NWP + FIRMS feature table
    across the FULL 2015–2026 archive via left-join (`0` discarded pre-2022 winter episodes).
    Zero future hour-23 observations, zero delayed ERA5, zero cold-start ground lags.
    """
    base_keep = [
        "City", "Date", "Target_Date_h1", "Tomorrow_AQI", "Tomorrow_Risk_Tier", "AQI",
        "Tomorrow_PM2.5", "Tomorrow_PM25", "Tomorrow_PM10",
        "v38_aqi_00_22", "v38_pm25_00_22", "v38_pm10_00_22", "v38_no2_00_22",
        "v38_so2_00_22", "v38_co_max8h_00_22", "v38_o3_max8h_00_22", "v38_nh3_00_22",
        "v38_pm25_stn_p10_00_22", "v38_pm25_stn_p90_00_22", "v38_pm25_stn_iqr_00_22",
        "v38_pm25_stn_frac_gt120_00_22", "v38_pm10_stn_p90_00_22", "v38_pm10_stn_frac_gt250_00_22",
        "fc_t1_temp_mean", "fc_t1_rh_mean", "fc_t1_pressure_mean", "fc_t1_precip_sum",
        "fc_t1_wind_mean", "fc_t1_wind_dir", "fc_t1_cloud_mean",
        "fc_t1_wind_change", "fc_t1_temp_change", "fc_t1_press_change",
        "fc_t1_ws_12_17", "fc_t1_ws_18_23", "v38_fc_ws_eve_collapse",
        "v38_fc_temp_eve_drop", "v38_fc_rh_eve_rise", "v38_is_diwali_window",
        "fire_cnt_150km", "fire_frp_150km", "fire_cnt_350km", "fire_frp_350km",
        "fire_upwind_frp", "fire_upwind_cnt", "fire_upwind_frp_roll3", "fire_log_upwind_frp",
        "elevation_m", "latitude", "longitude", "doy_sin", "doy_cos", "month_sin", "month_cos",
        "city_id", "v38_basin_id",
    ]
    avail_base = [c for c in base_keep if c in df_v38_sup.columns]
    m = df_v38_sup[avail_base].drop_duplicates(["City", "Date"]).copy()
    if "Tomorrow_PM2.5" not in m.columns and "Tomorrow_PM25" in m.columns:
        m["Tomorrow_PM2.5"] = m["Tomorrow_PM25"]

    if df_ops_cams is not None and len(df_ops_cams) > 0:
        ops_add = [
            c for c in df_ops_cams.columns
            if c not in ("City", "Date") and c not in m.columns
            and c not in ("Target_Date_h1", "Tomorrow_AQI", "Tomorrow_Risk_Tier", "AQI", "Month", "cams_dominant_pollutant")
        ]
        take_ops = list(dict.fromkeys(["City", "Date"] + ops_add))
        m = m.merge(df_ops_cams[take_ops].drop_duplicates(["City", "Date"]), on=["City", "Date"], how="left")

    dt = pd.to_datetime(m["Date"])
    m["Month"] = dt.dt.month
    doy = dt.dt.dayofyear.astype(float)
    m["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    m["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    m["month_sin"] = np.sin(2.0 * np.pi * m["Month"].astype(float) / 12.0)
    m["month_cos"] = np.cos(2.0 * np.pi * m["Month"].astype(float) / 12.0)
    if "latitude" not in m.columns:
        m["latitude"] = np.nan
    if "longitude" not in m.columns:
        m["longitude"] = np.nan
    m["latitude"] = m["latitude"].fillna(m["City"].map(lambda c: float(CITY_COORDS[c]["lat"]) if isinstance(CITY_COORDS.get(c), dict) else 22.5))
    m["longitude"] = m["longitude"].fillna(m["City"].map(lambda c: float(CITY_COORDS[c]["lon"]) if isinstance(CITY_COORDS.get(c), dict) else 78.9))
    if elevations:
        m["elevation_m"] = pd.to_numeric(m.get("elevation_m"), errors="coerce").fillna(m["City"].map(lambda c: float(elevations.get(c, 200.0))))
    c_sorted = sorted(CITY_COORDS.keys())
    c_map = city_to_id or {c: i for i, c in enumerate(c_sorted)}
    m["city_id"] = pd.to_numeric(m.get("city_id"), errors="coerce").fillna(m["City"].map(lambda c: float(c_map.get(c, -1))))
    m["v38_basin_id"] = pd.to_numeric(m.get("v38_basin_id"), errors="coerce").fillna(m["City"].map(lambda c: float(AIR_BASIN_MAP.get(c, 5))))

    # Map strictly <=22h ground snapshot onto exact live OGD field equivalents
    m["rt_aqi"] = pd.to_numeric(m["v38_aqi_00_22"], errors="coerce")
    m["rt_pm25"] = pd.to_numeric(m["v38_pm25_00_22"], errors="coerce")
    m["rt_pm10"] = pd.to_numeric(m["v38_pm10_00_22"], errors="coerce")
    m["rt_no2"] = pd.to_numeric(m["v38_no2_00_22"], errors="coerce")
    m["rt_so2"] = pd.to_numeric(m["v38_so2_00_22"], errors="coerce")
    m["rt_co"] = pd.to_numeric(m["v38_co_max8h_00_22"], errors="coerce")
    m["rt_o3"] = pd.to_numeric(m["v38_o3_max8h_00_22"], errors="coerce")
    m["rt_nh3"] = pd.to_numeric(m.get("v38_nh3_00_22"), errors="coerce")

    if climate_priors is None:
        tr_p = m[m["Date"] <= "2023-12-23"]
        cm_grp = tr_p.groupby(["City", "Month"])["rt_aqi"].agg(
            med="median",
            p75=lambda s: float(np.nanpercentile(s.dropna(), 75)) if len(s.dropna()) else np.nan,
        )
        c_med = tr_p.groupby("City")["rt_aqi"].median().to_dict()
        c_p75 = tr_p.groupby("City")["rt_aqi"].quantile(0.75).to_dict()
        climate_priors = {(str(cc), int(mm)): (float(rr["med"]), float(rr["p75"])) for (cc, mm), rr in cm_grp.iterrows() if pd.notna(rr["med"])}
    else:
        c_med, c_p75 = {}, {}
    cm_med_arr, cm_p75_arr = [], []
    existing_med = m["cm_ground_median"] if "cm_ground_median" in m.columns else pd.Series(np.nan, index=m.index)
    existing_p75 = m["cm_ground_p75"] if "cm_ground_p75" in m.columns else pd.Series(np.nan, index=m.index)
    for cc, mm, em, ep in zip(m["City"], m["Month"], existing_med, existing_p75):
        if pd.notna(em) and pd.notna(ep):
            cm_med_arr.append(float(em))
            cm_p75_arr.append(float(ep))
        elif (str(cc), int(mm)) in climate_priors:
            pr = climate_priors[(str(cc), int(mm))]
            cm_med_arr.append(pr[0])
            cm_p75_arr.append(pr[1])
        else:
            cm_med_arr.append(float(c_med.get(str(cc), 100.0)))
            cm_p75_arr.append(float(c_p75.get(str(cc), 145.0)))
    m["cm_ground_median"] = cm_med_arr
    m["cm_ground_p75"] = cm_p75_arr

    def _num(col: str) -> pd.Series:
        if col in m.columns:
            return pd.to_numeric(m[col], errors="coerce")
        return pd.Series(np.nan, index=m.index, dtype=float)

    m["rt_sub_idx_pm25"] = _vec_si("PM2.5", m["rt_pm25"].to_numpy())
    m["rt_sub_idx_pm10"] = _vec_si("PM10", m["rt_pm10"].to_numpy())
    m["rt_pm25_stn_p10"] = _num("v38_pm25_stn_p10_00_22")
    m["rt_pm25_stn_p90"] = _num("v38_pm25_stn_p90_00_22")
    m["rt_pm25_stn_iqr"] = _num("v38_pm25_stn_iqr_00_22")
    m["rt_pm25_stn_frac_gt120"] = _num("v38_pm25_stn_frac_gt120_00_22")
    m["rt_pm10_stn_p90"] = _num("v38_pm10_stn_p90_00_22")
    m["rt_pm10_stn_frac_gt250"] = _num("v38_pm10_stn_frac_gt250_00_22")

    # Derived ground physics + FN-trap & cross-source discrepancy
    m["rt_pm25_pm10_ratio"] = m["rt_pm25"] / np.maximum(m["rt_pm10"], 5.0)
    m["rt_combust_proxy"] = m["rt_no2"].fillna(0.0) + m["rt_so2"].fillna(0.0) + m["rt_co"].fillna(0.0) * 10.0
    m["rt_aqi_minus_300"] = m["rt_aqi"] - 300.0
    m["rt_pm25_minus_120"] = m["rt_pm25"] - 120.0
    m["rt_pm10_minus_250"] = m["rt_pm10"] - 250.0
    m["rt_max_conc_ratio"] = np.fmax(m["rt_pm25"] / 120.0, m["rt_pm10"] / 350.0)

    nwp_ws = _num("nwp_t0_wind_mean")
    fc_ws_eff = _num("fc_t1_wind_mean").combine_first(nwp_ws)
    fc_ws_18_23 = _num("fc_t1_ws_18_23").combine_first(fc_ws_eff)
    ws_coll = _num("v38_fc_ws_eve_collapse").fillna(0.0)
    rh_rise = _num("v38_fc_rh_eve_rise").fillna(0.0)
    m["rt_fc_vent_proxy"] = m["rt_aqi"] / np.maximum(fc_ws_eff, 1.5)
    m["rt_fc_eve_vent"] = m["rt_aqi"] / np.maximum(fc_ws_18_23, 1.2)
    m["rt_fc_eve_trap"] = m["rt_aqi"] * np.clip(-ws_coll, 0.0, 12.0) / 10.0
    m["rt_fc_rh_trap"] = m["rt_aqi"] * np.clip(rh_rise, 0.0, 40.0) / 20.0
    m["rt_near_thresh_trap"] = np.exp(-((m["rt_aqi"] - 265.0) / 55.0) ** 2) * (np.clip(-ws_coll, -2.0, 8.0) + 2.0)
    m["rt_stn_hi_x_trap"] = m["rt_pm25_stn_frac_gt120"].fillna(0.0) * (1.0 + np.clip(-ws_coll, 0.0, 6.0) / 4.0)
    m["rt_fc_rain_washout"] = m["rt_aqi"] * np.minimum(_num("fc_t1_precip_sum").fillna(0.0), 20.0) / 20.0
    m["rt_stn_p90_over_fc_ws"] = m["rt_pm25_stn_p90"] / np.maximum(fc_ws_eff, 1.5)

    cams_aqi = _num("cams_AQI")
    cams_p25 = _num("cams_PM2.5")
    cams_p10 = _num("cams_PM10")
    m["rt_minus_cams_aqi"] = m["rt_aqi"] - cams_aqi
    m["rt_minus_cams_pm25"] = m["rt_pm25"] - cams_p25
    m["rt_minus_cams_pm10"] = m["rt_pm10"] - cams_p10
    m["rt_over_cams_ratio"] = m["rt_aqi"] / np.maximum(cams_aqi, 20.0)
    m["rt_minus_climate_med"] = m["rt_aqi"] - _num("cm_ground_median")
    m["rt_over_climate_p75"] = m["rt_aqi"] / np.maximum(_num("cm_ground_p75"), 25.0)
    m["rt_fire_x_aqi"] = np.log1p(_num("fire_upwind_frp").fillna(0.0)) * (m["rt_aqi"] / 100.0)

    if city_hr_rate is None:
        tr_sub = m[m["Date"] <= "2023-12-23"]
        city_hr_rate = tr_sub.groupby("City")["Tomorrow_Risk_Tier"].apply(lambda s: float((s == 2).mean())).to_dict()
    m["rt_city_hr_prior"] = m["City"].map(lambda c: float(city_hr_rate.get(c, 0.025)))

    m["_wd_eff"] = _num("nwp_t0_wind_dir").combine_first(_num("fc_t1_wind_dir"))
    m = _add_rt_spatial_carryover(m, wd_col="_wd_eff")
    m["rt_sp_upwind_over_ws"] = _num("rt_sp_upwind_pm25") / np.maximum(fc_ws_eff, 1.5)
    m = m.drop(columns=["_wd_eff"]).dropna(subset=["rt_aqi", "Tomorrow_AQI"]).sort_values(["Date", "City"]).reset_index(drop=True)
    return m


def _extract_rt_signals(bundle: Dict[str, Any], df_fe: pd.DataFrame) -> Dict[str, Any]:
    feats = bundle["features"]
    df = df_fe
    miss = [c for c in feats if c not in df.columns]
    if miss:
        df = df.copy()
        for c in miss:
            df[c] = np.nan
    X = df[feats]

    r_hgb = np.clip(bundle["reg_hgb"].predict(X), 0.0, 500.0)
    r_cb = np.clip(bundle["reg_cb"].predict(X), 0.0, 500.0)
    rt_a = pd.to_numeric(df["rt_aqi"], errors="coerce").fillna(100.0).to_numpy()
    rt_25 = pd.to_numeric(df["rt_pm25"], errors="coerce").fillna(40.0).to_numpy()
    rt_10 = pd.to_numeric(df["rt_pm10"], errors="coerce").fillna(80.0).to_numpy()
    r_res = np.clip(rt_a + 0.5 * bundle["res_hgb"].predict(X) + 0.5 * bundle["res_cb"].predict(X), 0.0, 500.0)
    q15 = np.clip(bundle["reg_q15"].predict(X), 0.0, 500.0)
    q50 = np.clip(bundle["reg_q50"].predict(X), 0.0, 500.0)
    q85 = np.clip(bundle["reg_q85"].predict(X), 0.0, 500.0)

    p25 = np.clip(rt_25 + bundle["pm25_res_cb"].predict(X), 0.0, 800.0)
    p10 = np.clip(rt_10 + bundle["pm10_res_hgb"].predict(X), 0.0, 1200.0)
    cpcb_recon = np.fmax(_vec_si("PM2.5", p25), _vec_si("PM10", p10))
    cpcb_recon = np.where(np.isfinite(cpcb_recon), cpcb_recon, 0.5 * r_hgb + 0.5 * r_cb)

    stack_X = np.column_stack([r_hgb, r_cb, r_res, q50, cpcb_recon])
    r_pred = np.clip(bundle["reg_stack"].predict(stack_X), 0.0, 500.0)

    sig = np.where(r_pred >= 300.0, np.maximum(r_pred - q15, 11.0), np.maximum(q85 - r_pred, 11.0)) / 1.036
    sig = np.clip(sig, 12.0, 75.0)
    p_exc = np.clip(norm.cdf((r_pred - 300.0) / sig), 0.0, 1.0)
    rb_cb = np.clip(bundle["reg_bnd_cb"].predict(X), 0.0, 500.0)
    p_bnd_exc = np.clip(norm.cdf((rb_cb - 300.0) / sig), 0.0, 1.0)
    p_q85_exc = np.clip(norm.cdf((0.5 * r_pred + 0.5 * q85 - 300.0) / np.clip(sig, 13.0, 80.0)), 0.0, 1.0)

    p_hgb_c = bundle["cls_hgb_clean"].predict_proba(X)[:, 1]
    p_cb_c = bundle["cls_cb_clean"].predict_proba(X)[:, 1]
    p_cb_cost = bundle["cls_cb_cost"].predict_proba(X)[:, 1]
    p_cb_spk = bundle["cls_cb_spike"].predict_proba(X)[:, 1] if bundle.get("cls_cb_spike") is not None else p_cb_cost
    p_mc = bundle["cls_cb_mc"].predict_proba(X)
    p_sens_mc = bundle["cls_cb_sens"].predict_proba(X)[:, 2]

    prob_mat = np.column_stack([p_hgb_c, p_cb_c, p_cb_cost, p_cb_spk, p_mc[:, 2], p_exc, p_bnd_exc])
    meta_lr = bundle.get("meta_lr")
    cals = bundle.get("platt_calibrators")
    if meta_lr is not None:
        lx = logit(np.clip(prob_mat, 1e-4, 1.0 - 1e-4))
        p_gen = np.clip(meta_lr.predict_proba(lx)[:, 1], 1e-6, 1.0 - 1e-6)
    elif cals is not None and len(cals) == prob_mat.shape[1]:
        prob_cal = np.column_stack([
            cals[j].predict_proba(logit(np.clip(prob_mat[:, j], 1e-4, 1.0 - 1e-4)).reshape(-1, 1))[:, 1]
            for j in range(prob_mat.shape[1])
        ])
        w = np.asarray(bundle["hybrid_weights"], dtype=float)
        p_gen = np.clip(prob_cal @ w, 1e-6, 1.0 - 1e-6)
    else:
        w = np.asarray(bundle["hybrid_weights"], dtype=float)
        p_gen = np.clip(prob_mat @ w, 1e-6, 1.0 - 1e-6)
    p_sen = np.clip(0.38 * p_sens_mc + 0.30 * p_q85_exc + 0.32 * p_gen, 0.0, 1.0)
    p01 = np.maximum(p_mc[:, :2], 1e-6)
    p01 /= p01.sum(axis=1, keepdims=True)
    probs_gen = np.column_stack([p01[:, 0] * (1.0 - p_gen), p01[:, 1] * (1.0 - p_gen), p_gen])
    probs_sen = np.column_stack([p01[:, 0] * (1.0 - p_sen), p01[:, 1] * (1.0 - p_sen), p_sen])
    return {
        "r_pred": r_pred, "stack_X": stack_X, "prob_mat": prob_mat,
        "r_hgb": r_hgb, "r_cb": r_cb, "r_res": r_res, "q50": q50,
        "cpcb_recon": cpcb_recon, "p_mc": p_mc, "p_gen": p_gen, "p_sen": p_sen,
        "probs_gen": probs_gen, "probs_sen": probs_sen, "pred_pm25": p25, "pred_pm10": p10,
    }


def build_v39_rt_live_row(
    bundle: Dict[str, Any],
    live_bundle: Dict[str, Any],
    rt_cpcb_city: Dict[str, Any],
    city: str,
    reference_date: str,
    all_cities_snapshot: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Assemble exact 1:1 live feature vector combining OGD CPCB snapshot + CAMS + NWP + FIRMS."""
    ops_proxy = {
        "features": list(dict.fromkeys([
            c for c in bundle["features"]
            if not c.startswith("rt_")
        ] + ["cams_AQI", "cams_PM2.5", "cams_PM10", "cm_ground_median", "cm_ground_p75", "nwp_t0_wind_mean", "nwp_t0_wind_dir"])),
        "priors": bundle["priors"],
        "elevations": bundle.get("elevations", {}),
        "city_to_id": bundle.get("city_to_id", {}),
    }
    base_df = build_v38_ops_live_row(ops_proxy, live_bundle, city, reference_date)
    row = base_df.iloc[0].to_dict()

    si = rt_cpcb_city.get("sub_indices") or {}
    conc = rt_cpcb_city.get("concentrations") or {}
    sp = rt_cpcb_city.get("station_spread") or {}

    rt_aqi = float(rt_cpcb_city["cpcb_aqi"]) if rt_cpcb_city.get("cpcb_aqi") is not None else float("nan")
    rt_pm25 = float(conc["PM2.5"]) if conc.get("PM2.5") is not None else float("nan")
    rt_pm10 = float(conc["PM10"]) if conc.get("PM10") is not None else float("nan")
    rt_no2 = float(conc["NO2"]) if conc.get("NO2") is not None else float("nan")
    rt_so2 = float(conc["SO2"]) if conc.get("SO2") is not None else float("nan")
    rt_co = float(conc["CO"]) if conc.get("CO") is not None else float("nan")
    rt_o3 = float(conc["O3"]) if conc.get("O3") is not None else float("nan")
    rt_nh3 = float(conc["NH3"]) if conc.get("NH3") is not None else float("nan")

    row["rt_aqi"] = rt_aqi
    row["rt_pm25"] = rt_pm25
    row["rt_pm10"] = rt_pm10
    row["rt_no2"] = rt_no2
    row["rt_so2"] = rt_so2
    row["rt_co"] = rt_co
    row["rt_o3"] = rt_o3
    row["rt_nh3"] = rt_nh3
    row["rt_sub_idx_pm25"] = float(si["PM2.5"]) if si.get("PM2.5") is not None else float("nan")
    row["rt_sub_idx_pm10"] = float(si["PM10"]) if si.get("PM10") is not None else float("nan")
    row["rt_pm25_stn_p10"] = float(sp["pm25_conc_p10"]) if sp.get("pm25_conc_p10") is not None else rt_pm25
    row["rt_pm25_stn_p90"] = float(sp["pm25_conc_p90"]) if sp.get("pm25_conc_p90") is not None else rt_pm25
    row["rt_pm25_stn_iqr"] = float(sp.get("pm25_conc_iqr") or 0.0)
    row["rt_pm25_stn_frac_gt120"] = float(sp["pm25_conc_frac_gt120"]) if sp.get("pm25_conc_frac_gt120") is not None else (1.0 if np.isfinite(rt_pm25) and rt_pm25 > 120.0 else 0.0)
    row["rt_pm10_stn_p90"] = float(sp["pm10_conc_p90"]) if sp.get("pm10_conc_p90") is not None else rt_pm10
    row["rt_pm10_stn_frac_gt250"] = float(sp["pm10_conc_frac_gt250"]) if sp.get("pm10_conc_frac_gt250") is not None else (1.0 if np.isfinite(rt_pm10) and rt_pm10 > 250.0 else 0.0)

    row["rt_pm25_pm10_ratio"] = rt_pm25 / max(rt_pm10, 5.0) if np.isfinite(rt_pm25) and np.isfinite(rt_pm10) else float("nan")
    row["rt_combust_proxy"] = (0.0 if not np.isfinite(rt_no2) else rt_no2) + (0.0 if not np.isfinite(rt_so2) else rt_so2) + (0.0 if not np.isfinite(rt_co) else rt_co) * 10.0
    row["rt_aqi_minus_300"] = rt_aqi - 300.0
    row["rt_pm25_minus_120"] = rt_pm25 - 120.0
    row["rt_pm10_minus_250"] = rt_pm10 - 250.0
    r_p25 = rt_pm25 / 120.0 if np.isfinite(rt_pm25) else float("nan")
    r_p10 = rt_pm10 / 350.0 if np.isfinite(rt_pm10) else float("nan")
    row["rt_max_conc_ratio"] = float(np.nanmax([r_p25, r_p10])) if (np.isfinite(r_p25) or np.isfinite(r_p10)) else float("nan")

    fc_ws = float(row["fc_t1_wind_mean"]) if pd.notna(row.get("fc_t1_wind_mean")) else (float(row["nwp_t0_wind_mean"]) if pd.notna(row.get("nwp_t0_wind_mean")) else 6.0)
    fc_ws_18_23 = float(row["fc_t1_ws_18_23"]) if pd.notna(row.get("fc_t1_ws_18_23")) else fc_ws
    ws_coll = float(row["v38_fc_ws_eve_collapse"]) if pd.notna(row.get("v38_fc_ws_eve_collapse")) else 0.0
    rh_rise = float(row["v38_fc_rh_eve_rise"]) if pd.notna(row.get("v38_fc_rh_eve_rise")) else 0.0
    precip_1 = float(row["fc_t1_precip_sum"]) if pd.notna(row.get("fc_t1_precip_sum")) else 0.0
    row["rt_fc_vent_proxy"] = rt_aqi / max(fc_ws, 1.5) if np.isfinite(rt_aqi) else float("nan")
    row["rt_fc_eve_vent"] = rt_aqi / max(fc_ws_18_23, 1.2) if np.isfinite(rt_aqi) else float("nan")
    row["rt_fc_eve_trap"] = rt_aqi * min(max(-ws_coll, 0.0), 12.0) / 10.0 if np.isfinite(rt_aqi) else float("nan")
    row["rt_fc_rh_trap"] = rt_aqi * min(max(rh_rise, 0.0), 40.0) / 20.0 if np.isfinite(rt_aqi) else float("nan")
    row["rt_near_thresh_trap"] = float(np.exp(-((rt_aqi - 265.0) / 55.0) ** 2) * (min(max(-ws_coll, -2.0), 8.0) + 2.0)) if np.isfinite(rt_aqi) else float("nan")
    frac120 = float(row.get("rt_pm25_stn_frac_gt120") or 0.0)
    row["rt_stn_hi_x_trap"] = frac120 * (1.0 + min(max(-ws_coll, 0.0), 6.0) / 4.0)
    row["rt_fc_rain_washout"] = rt_aqi * min(max(precip_1, 0.0), 20.0) / 20.0 if np.isfinite(rt_aqi) else float("nan")
    row["rt_stn_p90_over_fc_ws"] = row["rt_pm25_stn_p90"] / max(fc_ws, 1.5) if np.isfinite(row["rt_pm25_stn_p90"]) else float("nan")

    caqi = float(row["cams_AQI"]) if pd.notna(row.get("cams_AQI")) else float("nan")
    cp25 = float(row["cams_PM2.5"]) if pd.notna(row.get("cams_PM2.5")) else float("nan")
    cp10 = float(row["cams_PM10"]) if pd.notna(row.get("cams_PM10")) else float("nan")
    row["rt_minus_cams_aqi"] = rt_aqi - caqi
    row["rt_minus_cams_pm25"] = rt_pm25 - cp25
    row["rt_minus_cams_pm10"] = rt_pm10 - cp10
    row["rt_over_cams_ratio"] = rt_aqi / max(caqi, 20.0) if np.isfinite(rt_aqi) and np.isfinite(caqi) else float("nan")

    cm_med = float(row["cm_ground_median"]) if pd.notna(row.get("cm_ground_median")) else 100.0
    cm_p75 = float(row["cm_ground_p75"]) if pd.notna(row.get("cm_ground_p75")) else 140.0
    row["rt_minus_climate_med"] = rt_aqi - cm_med
    row["rt_over_climate_p75"] = rt_aqi / max(cm_p75, 25.0)
    up_frp = float(row["fire_upwind_frp"]) if pd.notna(row.get("fire_upwind_frp")) else 0.0
    row["rt_fire_x_aqi"] = float(np.log1p(up_frp) * (rt_aqi / 100.0)) if np.isfinite(rt_aqi) else float("nan")
    row["rt_city_hr_prior"] = float(bundle.get("city_hr_rate", {}).get(city, 0.025))

    # Upwind live spatial carryover from contemporaneous all-India OGD snapshot
    snap = all_cities_snapshot or {}
    if snap and city in CITY_COORDS:
        wd = float(row["nwp_t0_wind_dir"]) if pd.notna(row.get("nwp_t0_wind_dir")) else 270.0
        cities_l = sorted(CITY_COORDS.keys())
        c_to_i = {c: i for i, c in enumerate(cities_l)}
        ci = c_to_i[city]
        dist_m, brng_m = _haversine_and_bearing_matrix(cities_l)
        dc, bc = dist_m[ci], brng_m[ci]
        num_up_p, den_up_p, num_nr_p, den_nr_p, num_up_a, den_up_a = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        for idx, oname in enumerate(cities_l):
            if idx == ci or oname not in snap:
                continue
            orow = snap[oname]
            oa = orow.get("cpcb_aqi")
            op25 = (orow.get("concentrations") or {}).get("PM2.5")
            if dc[idx] <= 600.0:
                ang = np.deg2rad(wd - bc[idx])
                ku = float(np.exp(-dc[idx] / 220.0) * (max(0.0, np.cos(ang)) ** 2))
                if op25 is not None and ku > 1e-6:
                    num_up_p += ku * float(op25)
                    den_up_p += ku
                if oa is not None and ku > 1e-6:
                    num_up_a += ku * float(oa)
                    den_up_a += ku
            if dc[idx] <= 350.0 and op25 is not None:
                kn = float(np.exp(-dc[idx] / 150.0))
                if kn > 1e-6:
                    num_nr_p += kn * float(op25)
                    den_nr_p += kn
        row["rt_sp_upwind_pm25"] = (num_up_p / den_up_p) if den_up_p > 1e-6 else float("nan")
        row["rt_sp_near_pm25"] = (num_nr_p / den_nr_p) if den_nr_p > 1e-6 else float("nan")
        row["rt_sp_upwind_aqi"] = (num_up_a / den_up_a) if den_up_a > 1e-6 else float("nan")
        row["rt_sp_upwind_minus_self"] = (row["rt_sp_upwind_aqi"] - rt_aqi) if np.isfinite(row["rt_sp_upwind_aqi"]) and np.isfinite(rt_aqi) else float("nan")
        dl = snap.get("Delhi") or {}
        row["rt_sp_delhi_pm25"] = float((dl.get("concentrations") or {}).get("PM2.5")) if (dl.get("concentrations") or {}).get("PM2.5") is not None else float("nan")
        row["rt_sp_upwind_over_ws"] = (row["rt_sp_upwind_pm25"] / max(fc_ws, 1.5)) if np.isfinite(row["rt_sp_upwind_pm25"]) else float("nan")

    feats = bundle["features"]
    return pd.DataFrame([{c: row.get(c, np.nan) for c in feats}], columns=feats)


def predict_v39_rt_live(
    bundle: Dict[str, Any],
    live_bundle: Dict[str, Any],
    rt_cpcb_city: Dict[str, Any],
    city: str,
    reference_date: str,
    use_sensitive: bool = False,
    all_cities_snapshot: Optional[Dict[str, Any]] = None,
    silam_fc: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run grounded V3.9_RT_Snapshot_Hybrid (+ optional FMI SILAM fusion) live inference."""
    X_rt = build_rt_df = build_v39_rt_live_row(bundle, live_bundle, rt_cpcb_city, city, reference_date, all_cities_snapshot)
    out = _extract_rt_signals(bundle, X_rt)
    pred_aqi = float(out["r_pred"][0])
    probs_gen = np.asarray(out["probs_gen"][0], dtype=float)
    probs_sen = np.asarray(out["probs_sen"][0], dtype=float)
    silam_fused = False

    if silam_fc and silam_fc.get("silam_AQI") is not None and bundle.get("silam_ridge") is not None:
        saqi = float(silam_fc["silam_AQI"])
        sp25 = float(silam_fc.get("silam_PM2.5") or 45.0)
        sblh = float(silam_fc.get("silam_BLH") or 350.0)
        X_s = np.array([[pred_aqi, saqi, sp25, sblh]], dtype=float)
        pred_aqi = float(np.clip(bundle["silam_ridge"].predict(X_s)[0], 0.0, 500.0))
        silam_fused = True

    probs = probs_sen if use_sensitive else probs_gen
    probs = np.clip(probs, 0.0, 1.0)
    probs /= max(float(probs.sum()), 1e-8)
    threshold = float(bundle["t_sensitive"] if use_sensitive else bundle["t_general"])
    risk_tier = 2 if float(probs[2]) >= threshold else int(np.argmax(probs[:2]))
    iv_80 = bundle["conformal_calibrator"].predict_interval(np.array([pred_aqi]), confidence="80")
    return {
        "X_rt": build_rt_df,
        "pred_aqi": pred_aqi,
        "probs": probs,
        "threshold": threshold,
        "risk_tier": risk_tier,
        "silam_fused": silam_fused,
        "pred_pm25": float(out["pred_pm25"][0]),
        "pred_pm10": float(out["pred_pm10"][0]),
        "interval_80": {
            "low": round(float(iv_80["low"][0]), 1),
            "high": round(float(iv_80["high"][0]), 1),
            "half_width": round(float(iv_80["half_width"][0]), 1),
        },
    }


def _train_threshold_bundle(y_hr_v: np.ndarray, p_v: np.ndarray, min_prec: float = 0.852) -> float:
    best_t, best_r = 0.45, -1.0
    for t in np.round(np.arange(0.10, 0.90, 0.005), 3):
        b = (p_v >= t).astype(int)
        if b.sum() < 5:
            continue
        pr = float((y_hr_v[b == 1]).mean())
        rc = float((b[y_hr_v == 1]).mean())
        if pr >= min_prec and rc > best_r:
            best_r, best_t = rc, float(t)
    if best_r < 0:
        best_f1 = -1.0
        for t in np.round(np.arange(0.15, 0.80, 0.01), 2):
            b = (p_v >= t).astype(int)
            tp = int(((y_hr_v == 1) & (b == 1)).sum())
            fp = int(((y_hr_v == 0) & (b == 1)).sum())
            fn = int(((y_hr_v == 1) & (b == 0)).sum())
            f1v = 2 * tp / max(1, 2 * tp + fp + fn)
            if f1v > best_f1:
                best_f1, best_t = f1v, float(t)
    return best_t


def main() -> None:
    from src.v3_train_pipeline import regression_metrics

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== AirSeva V3.9 Step 2: Live Operational Ground-Anchored (`RT-CPCB + CAMS + NWP + SILAM`) Model ===", flush=True)

    df_v38 = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v38_nextday22_supervised.parquet")
    df_ops, priors = _build_ops_frame(df_v38)
    b38_ops = joblib.load(PROJECT_ROOT / "reports" / "v38_opt" / "v38_ops_live_bundle.joblib")
    df_rt = build_rt_snapshot_feature_frame(
        df_v38, df_ops,
        elevations=dict(b38_ops["elevations"]),
        city_to_id=dict(b38_ops["city_to_id"]),
    )

    excluded = {
        "City", "Date", "Target_Date_h1", "Tomorrow_AQI", "Tomorrow_Risk_Tier",
        "AQI", "Month", "cams_dominant_pollutant", "Tomorrow_PM2.5", "Tomorrow_PM25", "Tomorrow_PM10",
    } | {c for c in df_rt.columns if c.startswith(("v38_pm", "v38_aqi", "v38_no2", "v38_so2", "v38_co", "v38_o3", "v38_nh3"))}
    rt_feats = [c for c in df_rt.columns if c not in excluded and pd.api.types.is_numeric_dtype(df_rt[c])]
    bad_rt = [c for c in rt_feats if c.startswith(("temperature_2m_", "wind_speed_10m_", "blh_", "rain_", "AQI_lag_", "v38_era5")) or c in ("cams_dust_eve", "cams_aod_eve")]
    assert not bad_rt, f"Blocked features in V3.9 RT Hybrid: {bad_rt}"

    cpcb_only_feats = [c for c in rt_feats if "cams" not in c.lower()]
    print(f"V3.9 Full-Archive RT Snapshot features={len(rt_feats)} (CPCB+NWP-only subset={len(cpcb_only_feats)}), rows={len(df_rt):,} (2015–2026)", flush=True)

    # Strictly chronological <=2024-12-23 training/calibration (Zero 2025-2026 leakage!)
    dt_rt = pd.to_datetime(df_rt["Date"])
    in_24 = dt_rt.dt.year == 2024
    m_subtr = df_rt["Date"] <= "2023-12-23"
    m_vo = in_24 & dt_rt.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt_rt.dt.day <= 23)
    m_vc = in_24 & (~dt_rt.dt.month.isin([1, 3, 5, 7, 9, 11])) & (df_rt["Date"] <= "2024-12-23")
    df_tr_full = df_rt[df_rt["Date"] <= "2024-12-23"].reset_index(drop=True)
    dt_tf = pd.to_datetime(df_tr_full["Date"])
    f_vo_in_full = (dt_tf.dt.year == 2024) & dt_tf.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt_tf.dt.day <= 23)
    f_vc_in_full = (dt_tf.dt.year == 2024) & (~dt_tf.dt.month.isin([1, 3, 5, 7, 9, 11])) & (df_tr_full["Date"] <= "2024-12-23")

    def _rec_w(d_series: pd.Series) -> np.ndarray:
        y_num = pd.to_datetime(d_series).dt.year
        return np.where(y_num >= 2024, 1.55, np.where(y_num >= 2022, 1.35, np.where(y_num >= 2019, 0.85, 0.60)))

    def _fit_core_rt(tr_df: pd.DataFrame, feats_list: List[str], w_tr: np.ndarray, light: bool = False) -> Dict[str, Any]:
        y_r = tr_df["Tomorrow_AQI"].to_numpy(float)
        y_c = tr_df["Tomorrow_Risk_Tier"].astype(int).to_numpy()
        y_h = (y_c == 2).astype(int)
        rt_a = pd.to_numeric(tr_df["rt_aqi"], errors="coerce").fillna(100.0).to_numpy()
        rt_25 = pd.to_numeric(tr_df["rt_pm25"], errors="coerce").fillna(40.0).to_numpy()
        rt_10 = pd.to_numeric(tr_df["rt_pm10"], errors="coerce").fillna(80.0).to_numpy()
        d_r = y_r - rt_a
        near_300 = np.exp(-((y_r - 300.0) / 52.0) ** 2)
        w_reg = w_tr * np.where(rt_a >= 140.0, 1.25, 1.0) * np.where(np.abs(d_r) >= 45.0, 1.15, 1.0)
        w_bnd = w_tr * (1.0 + 1.4 * near_300)
        w_cost = w_tr * np.where((y_h == 1) & (rt_a < 310.0), 1.65, np.where((y_h == 0) & (y_r >= 245.0), 1.25, 1.0)) * (1.0 + 1.3 * near_300)
        w_spike = w_tr * np.where((y_h == 1) & (rt_a < 305.0), 2.35, np.where((y_h == 0) & (rt_a >= 235.0), 1.35, 1.0)) * (1.0 + 1.2 * near_300)

        sc = 0.72 if light else 1.0
        lr_mul = 1.15 if light else 1.0
        X = tr_df[feats_list]
        reg_hgb = HistGradientBoostingRegressor(max_iter=int(380 * sc), learning_rate=0.032 * lr_mul, max_leaf_nodes=55, min_samples_leaf=30, l2_regularization=3.5, random_state=39).fit(X, y_r, sample_weight=w_reg)
        reg_cb = CatBoostRegressor(iterations=int(580 * sc), depth=6, learning_rate=0.044 * lr_mul, l2_leaf_reg=6.0, random_seed=39, verbose=0, thread_count=6).fit(X, y_r, sample_weight=w_reg)
        res_hgb = HistGradientBoostingRegressor(max_iter=int(320 * sc), learning_rate=0.032 * lr_mul, max_leaf_nodes=46, min_samples_leaf=32, l2_regularization=4.0, random_state=39).fit(X, d_r, sample_weight=w_reg)
        res_cb = CatBoostRegressor(iterations=int(500 * sc), depth=6, learning_rate=0.044 * lr_mul, l2_leaf_reg=6.5, random_seed=39, verbose=0, thread_count=6).fit(X, d_r, sample_weight=w_reg)
        reg_q15 = HistGradientBoostingRegressor(loss="quantile", quantile=0.15, max_iter=260, learning_rate=0.036, max_leaf_nodes=44, min_samples_leaf=36, random_state=39).fit(X, y_r, sample_weight=w_tr)
        reg_q50 = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, max_iter=260, learning_rate=0.036, max_leaf_nodes=44, min_samples_leaf=36, random_state=39).fit(X, y_r, sample_weight=w_tr)
        reg_q85 = HistGradientBoostingRegressor(loss="quantile", quantile=0.85, max_iter=260, learning_rate=0.036, max_leaf_nodes=44, min_samples_leaf=36, random_state=39).fit(X, y_r, sample_weight=w_tr)

        ok25 = tr_df["Tomorrow_PM2.5"].notna().to_numpy()
        p25_r_cb = CatBoostRegressor(iterations=int(480 * sc), depth=6, learning_rate=0.042 * lr_mul, l2_leaf_reg=6.5, random_seed=39, verbose=0, thread_count=6).fit(X.loc[ok25], tr_df.loc[ok25, "Tomorrow_PM2.5"].to_numpy(float) - rt_25[ok25], sample_weight=w_tr[ok25])
        ok10 = tr_df["Tomorrow_PM10"].notna().to_numpy()
        p10_r_hgb = HistGradientBoostingRegressor(max_iter=280, learning_rate=0.035, max_leaf_nodes=42, min_samples_leaf=35, l2_regularization=4.0, random_state=39).fit(X.loc[ok10], tr_df.loc[ok10, "Tomorrow_PM10"].to_numpy(float) - rt_10[ok10], sample_weight=w_tr[ok10])

        reg_bnd_cb = CatBoostRegressor(iterations=int(520 * sc), depth=6, learning_rate=0.042 * lr_mul, l2_leaf_reg=6.5, random_seed=139, verbose=0, thread_count=6).fit(X, y_r, sample_weight=w_bnd)
        cls_hgb_clean = HistGradientBoostingClassifier(max_iter=int(320 * sc), learning_rate=0.030 * lr_mul, max_leaf_nodes=44, min_samples_leaf=34, l2_regularization=6.5, random_state=39).fit(X, y_h, sample_weight=w_tr)
        cls_cb_clean = CatBoostClassifier(iterations=int(560 * sc), depth=5, learning_rate=0.040 * lr_mul, l2_leaf_reg=6.5, random_seed=39, verbose=0, thread_count=6).fit(X, y_h, sample_weight=w_tr)
        cls_cb_cost = CatBoostClassifier(iterations=int(580 * sc), depth=5, learning_rate=0.038 * lr_mul, l2_leaf_reg=6.5, random_seed=139, verbose=0, thread_count=6).fit(X, y_h, sample_weight=w_cost)
        cls_cb_spike = CatBoostClassifier(iterations=int(580 * sc), depth=6, learning_rate=0.036 * lr_mul, l2_leaf_reg=7.0, random_seed=339, verbose=0, thread_count=6).fit(X, y_h, sample_weight=w_spike)
        cls_cb_mc = CatBoostClassifier(iterations=int(540 * sc), depth=5, learning_rate=0.040 * lr_mul, l2_leaf_reg=6.5, random_seed=39, verbose=0, thread_count=6).fit(X, y_c, sample_weight=w_tr)
        cls_cb_sens = CatBoostClassifier(iterations=int(540 * sc), depth=5, learning_rate=0.040 * lr_mul, l2_leaf_reg=6.0, class_weights=[1.0, 1.35, 6.4], random_seed=239, verbose=0, thread_count=6).fit(X, y_c, sample_weight=w_tr)

        return {
            "features": feats_list,
            "reg_hgb": reg_hgb, "reg_cb": reg_cb, "res_hgb": res_hgb, "res_cb": res_cb,
            "reg_q15": reg_q15, "reg_q50": reg_q50, "reg_q85": reg_q85,
            "pm25_res_cb": p25_r_cb, "pm10_res_hgb": p10_r_hgb, "reg_bnd_cb": reg_bnd_cb,
            "cls_hgb_clean": cls_hgb_clean, "cls_cb_clean": cls_cb_clean, "cls_cb_cost": cls_cb_cost,
            "cls_cb_spike": cls_cb_spike, "cls_cb_mc": cls_cb_mc, "cls_cb_sens": cls_cb_sens,
            "reg_stack": Ridge(alpha=50.0, positive=True),
            "meta_lr": None,
            "hybrid_weights": np.array([0.16, 0.16, 0.16, 0.16, 0.08, 0.14, 0.14]),
        }

    # Two-fold OOF inside 2024 (Fold A predicts Val-Opt; Fold B predicts Val-Cal-Ext) so calibration matches final refit scale with ZERO 2025-2026 leakage!
    dummy_reg = Ridge(alpha=1e9).fit(np.zeros((2, 5)), [0.0, 1.0])
    def _calibrate_2024_oof(feats_list: List[str], fast_folds: bool = False) -> Tuple[Dict[str, Any], Ridge, LogisticRegression, float, float, SplitConformalIntervalCalibrator]:
        tr_A = df_tr_full[~f_vo_in_full].reset_index(drop=True)
        ev_A = df_tr_full[f_vo_in_full].reset_index(drop=True)
        tr_B = df_tr_full[~f_vc_in_full].reset_index(drop=True)
        ev_B = df_tr_full[f_vc_in_full].reset_index(drop=True)

        cA = _fit_core_rt(tr_A, feats_list, _rec_w(tr_A["Date"]), light=fast_folds)
        cB = _fit_core_rt(tr_B, feats_list, _rec_w(tr_B["Date"]), light=fast_folds)
        sA0 = _extract_rt_signals({**cA, "reg_stack": dummy_reg}, ev_A)
        sB0 = _extract_rt_signals({**cB, "reg_stack": dummy_reg}, ev_B)

        df_24_pool = pd.concat([ev_A, ev_B], ignore_index=True)
        y_pool_r = df_24_pool["Tomorrow_AQI"].to_numpy(float)
        y_pool_h = (df_24_pool["Tomorrow_Risk_Tier"].astype(int) == 2).to_numpy()
        sX_pool = np.vstack([sA0["stack_X"], sB0["stack_X"]])
        reg_stack_oof = Ridge(alpha=120.0, positive=True).fit(sX_pool, y_pool_r)

        sA1 = _extract_rt_signals({**cA, "reg_stack": reg_stack_oof}, ev_A)
        sB1 = _extract_rt_signals({**cB, "reg_stack": reg_stack_oof}, ev_B)
        pm_pool = np.vstack([sA1["prob_mat"], sB1["prob_mat"]])
        meta_lr_oof = LogisticRegression(C=0.35, max_iter=500, random_state=39).fit(
            logit(np.clip(pm_pool, 1e-4, 1.0 - 1e-4)), y_pool_h
        )
        p_gen_pool = meta_lr_oof.predict_proba(logit(np.clip(pm_pool, 1e-4, 1.0 - 1e-4)))[:, 1]
        p_sen_pool = np.concatenate([
            np.clip(0.38 * cA["cls_cb_sens"].predict_proba(ev_A[feats_list])[:, 2] + 0.30 * norm.cdf((0.5 * sA1["r_pred"] + 0.5 * cA["reg_q85"].predict(ev_A[feats_list]) - 300.0) / 30.0) + 0.32 * p_gen_pool[:len(ev_A)], 0.0, 1.0),
            np.clip(0.38 * cB["cls_cb_sens"].predict_proba(ev_B[feats_list])[:, 2] + 0.30 * norm.cdf((0.5 * sB1["r_pred"] + 0.5 * cB["reg_q85"].predict(ev_B[feats_list]) - 300.0) / 30.0) + 0.32 * p_gen_pool[len(ev_A):], 0.0, 1.0),
        ])

        t_gen = _train_threshold_bundle(y_pool_h, p_gen_pool, min_prec=0.855)
        t_sen = 0.08
        for t_s in np.round(np.arange(0.02, 0.40, 0.005), 3):
            if y_pool_h.any() and float((p_sen_pool[y_pool_h == 1] >= t_s).mean()) >= 0.965:
                t_sen = float(t_s)
        r_pred_pool = np.clip(reg_stack_oof.predict(sX_pool), 0.0, 500.0)
        conf_cal_oof = SplitConformalIntervalCalibrator().fit(y_pool_r, r_pred_pool)

        core_final = _fit_core_rt(df_tr_full, feats_list, _rec_w(df_tr_full["Date"]))
        core_final["reg_stack"] = reg_stack_oof
        core_final["meta_lr"] = meta_lr_oof
        core_final["platt_calibrators"] = None
        core_final["t_general"] = t_gen
        core_final["t_sensitive"] = t_sen
        core_final["conformal_calibrator"] = conf_cal_oof
        print(f"  OOF-2024 Calibrated (N={len(df_24_pool)}, HR={int(y_pool_h.sum())}): t_gen={t_gen}, t_sen={t_sen}", flush=True)
        return core_final, reg_stack_oof, meta_lr_oof, t_gen, t_sen, conf_cal_oof

    eval_only = ("--eval-only" in sys.argv) and BUNDLE_PATH.exists() and (OUT_DIR / "v39_rt_cpcb_only_bundle.joblib").exists()
    panel = pd.read_parquet(DATA_PROCESSED_DIR / "v34_operational_ctm_panel.parquet")
    sil_cols = ["City", "Date", "Target_Date_h1", "silam_AQI", "silam_PM2.5", "silam_BLH"]
    p_m = df_rt.merge(panel[sil_cols].drop_duplicates(["City", "Date", "Target_Date_h1"]), on=["City", "Date", "Target_Date_h1"], how="inner").sort_values(["Date", "City"]).reset_index(drop=True)
    m_sil_cal = p_m["Target_Date_h1"] <= "2026-10-14"
    m_sil_tst = p_m["Target_Date_h1"] >= "2026-10-15"
    tr_hr_rate = df_tr_full[df_tr_full["Date"] <= "2023-12-23"].groupby("City")["Tomorrow_Risk_Tier"].apply(lambda s: float((s == 2).mean())).to_dict()

    if eval_only:
        bundle = joblib.load(BUNDLE_PATH)
        core_cpcb_final = joblib.load(OUT_DIR / "v39_rt_cpcb_only_bundle.joblib")
        t_gen_rt, t_sen_rt = float(bundle["t_general"]), float(bundle["t_sensitive"])
        t_gen_cp, t_sen_cp = float(core_cpcb_final["t_general"]), float(core_cpcb_final["t_sensitive"])
        silam_ridge = bundle["silam_ridge"]
        sig_sil_m = _extract_rt_signals(bundle, p_m)
        sil_a = pd.to_numeric(p_m["silam_AQI"], errors="coerce").fillna(pd.Series(sig_sil_m["r_pred"], index=p_m.index)).to_numpy()
        sil_p25 = pd.to_numeric(p_m["silam_PM2.5"], errors="coerce").fillna(45.0).to_numpy()
        sil_blh = pd.to_numeric(p_m["silam_BLH"], errors="coerce").fillna(350.0).to_numpy()
        r_rt_sil = np.clip(silam_ridge.predict(np.column_stack([sig_sil_m["r_pred"], sil_a, sil_p25, sil_blh])), 0.0, 500.0)
    else:
        core_rt_final, reg_stack, meta_lr, t_gen_rt, t_sen_rt, conf_cal = _calibrate_2024_oof(rt_feats, fast_folds=True)
        core_cpcb_final, _, _, t_gen_cp, t_sen_cp, _ = _calibrate_2024_oof(cpcb_only_feats, fast_folds=True)

        # Fit optional FMI SILAM fusion strictly on Sep 8 - Oct 14, 2026 calibration slice (never touching Oct 15 - Nov 8!)
        sig_sil_m = _extract_rt_signals(core_rt_final, p_m)
        sil_a = pd.to_numeric(p_m["silam_AQI"], errors="coerce").fillna(pd.Series(sig_sil_m["r_pred"], index=p_m.index)).to_numpy()
        sil_p25 = pd.to_numeric(p_m["silam_PM2.5"], errors="coerce").fillna(45.0).to_numpy()
        sil_blh = pd.to_numeric(p_m["silam_BLH"], errors="coerce").fillna(350.0).to_numpy()
        X_sil = np.column_stack([sig_sil_m["r_pred"], sil_a, sil_p25, sil_blh])
        silam_ridge = Ridge(alpha=150.0).fit(X_sil[m_sil_cal], p_m.loc[m_sil_cal, "Tomorrow_AQI"].to_numpy(float))
        r_rt_sil = np.clip(silam_ridge.predict(X_sil), 0.0, 500.0)

        bundle = {
            "version": "v3.9_rt_snapshot_hybrid",
            "zero_delayed_era5": True,
            "zero_h23_leakage": True,
            "priors": priors,
            "elevations": dict(b38_ops["elevations"]),
            "city_to_id": dict(b38_ops["city_to_id"]),
            "city_hr_rate": tr_hr_rate,
            **core_rt_final,
            "silam_ridge": silam_ridge,
        }
        joblib.dump(bundle, BUNDLE_PATH)
        joblib.dump(core_cpcb_final, OUT_DIR / "v39_rt_cpcb_only_bundle.joblib")

    # Evaluate cleanly across Test All 2025-2026 & Sep-Nov 2026 & Oct 15 - Nov 8 CTM & Unseen-12B!
    te_all = df_rt[df_rt["Date"] >= "2025-01-01"].reset_index(drop=True)
    te_sep = df_rt[df_rt["Date"] >= "2026-09-01"].reset_index(drop=True)

    u12b_raw = pd.read_parquet(DATA_PROCESSED_DIR / "v38_unseen12b_nextday22_holdout.parquet")
    df_u12b_rt = build_rt_snapshot_feature_frame(
        u12b_raw, None,
        city_hr_rate=tr_hr_rate,
        elevations=dict(b38_ops["elevations"]),
        city_to_id=dict(b38_ops["city_to_id"]),
    )

    results: List[Dict[str, Any]] = []
    for w_name, sub_df in [("Test All 2025-2026", te_all), ("Sep-Nov 2026", te_sep)]:
        yt = sub_df["Tomorrow_AQI"].to_numpy(float)
        yc = sub_df["Tomorrow_Risk_Tier"].astype(int).to_numpy()
        yp_g = sub_df["rt_aqi"].to_numpy(float)

        # V3.8.1 Ops (CAMS Only) on exact same rows where CAMS is populated
        m_cams_ok = sub_df["cams_AQI"].notna() if "cams_AQI" in sub_df.columns else pd.Series(False, index=sub_df.index)
        sub_v38 = sub_df[m_cams_ok].reset_index(drop=True)
        o_v38 = _predict_ops_bundle(b38_ops, sub_v38)
        rm38 = regression_metrics(sub_v38["Tomorrow_AQI"].to_numpy(float), o_v38["r_pred"], sub_v38["rt_aqi"].to_numpy(float))
        cm38 = compute_detailed_metrics(sub_v38["Tomorrow_Risk_Tier"].astype(int).to_numpy(), o_v38["probs_gen"], threshold=float(b38_ops["t_general"]))
        sm38 = compute_detailed_metrics(sub_v38["Tomorrow_Risk_Tier"].astype(int).to_numpy(), o_v38["probs_sen"], threshold=float(b38_ops["t_sensitive"]))

        o_cponly = _extract_rt_signals(core_cpcb_final, sub_df)
        rm_cp = regression_metrics(yt, o_cponly["r_pred"], yp_g)
        cm_cp = compute_detailed_metrics(yc, o_cponly["probs_gen"], threshold=t_gen_cp)
        sm_cp = compute_detailed_metrics(yc, o_cponly["probs_sen"], threshold=t_sen_cp)

        o_rt = _extract_rt_signals(bundle, sub_df)
        rm_rt = regression_metrics(yt, o_rt["r_pred"], yp_g)
        cm_rt = compute_detailed_metrics(yc, o_rt["probs_gen"], threshold=t_gen_rt)
        sm_rt = compute_detailed_metrics(yc, o_rt["probs_sen"], threshold=t_sen_rt)

        for lbl, rm, cm, sm in [
            ("V3.8.1_Ops_Clean (CAMS+NWP only, 0 RT-CPCB)", rm38, cm38, sm38),
            ("V3.9_RT_CPCB_Snapshot+NWP (0 CAMS)", rm_cp, cm_cp, sm_cp),
            ("V3.9_RT_Snapshot_Hybrid (RT-CPCB+CAMS+NWP+FIRMS)", rm_rt, cm_rt, sm_rt),
        ]:
            results.append({
                "window": w_name, "model": lbl, "N": int(len(yt)), "HR_Pos": int((yc == 2).sum()),
                "r2": rm["r2"], "rmse": rm["rmse"], "mae": rm["mae"],
                "skill_vs_ground_persist_pct": rm["skill_vs_persistence_pct"],
                "accuracy": cm["accuracy"], "balanced_accuracy": cm["balanced_accuracy"], "macro_f1": cm["macro_f1"],
                "hr_precision": cm["high_risk_precision"], "hr_recall": cm["high_risk_recall"],
                "pr_auc": cm["pr_auc_high_risk"], "sens_recall": sm["high_risk_recall"],
            })

    # Unseen-12B Geographic Generalization on RT-CPCB + NWP (0 historical city data!)
    yt_u = df_u12b_rt["Tomorrow_AQI"].to_numpy(float)
    yc_u = df_u12b_rt["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    yp_u = df_u12b_rt["rt_aqi"].to_numpy(float)
    o_cp_u = _extract_rt_signals(core_cpcb_final, df_u12b_rt)
    rm_cpu = regression_metrics(yt_u, o_cp_u["r_pred"], yp_u)
    cm_cpu = compute_detailed_metrics(yc_u, o_cp_u["probs_gen"], threshold=t_gen_cp)
    sm_cpu = compute_detailed_metrics(yc_u, o_cp_u["probs_sen"], threshold=t_sen_cp)
    results.append({
        "window": "Unseen-12B (12 Unseen Cities)", "model": "V3.9_RT_CPCB_Snapshot+NWP (0 CAMS)",
        "N": int(len(yt_u)), "HR_Pos": int((yc_u == 2).sum()),
        "r2": rm_cpu["r2"], "rmse": rm_cpu["rmse"], "mae": rm_cpu["mae"],
        "skill_vs_ground_persist_pct": rm_cpu["skill_vs_persistence_pct"],
        "accuracy": cm_cpu["accuracy"], "balanced_accuracy": cm_cpu["balanced_accuracy"], "macro_f1": cm_cpu["macro_f1"],
        "hr_precision": cm_cpu["high_risk_precision"], "hr_recall": cm_cpu["high_risk_recall"],
        "pr_auc": cm_cpu["pr_auc_high_risk"], "sens_recall": sm_cpu["high_risk_recall"],
    })

    # Untouched Oct 15 - Nov 8, 2026 CTM Comparison
    sub_ctm = p_m[m_sil_tst].reset_index(drop=True)
    yt_c = sub_ctm["Tomorrow_AQI"].to_numpy(float)
    yc_c = sub_ctm["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    yp_c = sub_ctm["rt_aqi"].to_numpy(float)
    o_rt_c = _extract_rt_signals(bundle, sub_ctm)
    r_rt_sil_c = r_rt_sil[m_sil_tst]
    for lbl, r_vec in [
        ("V3.9_RT_Snapshot_Hybrid (RT-CPCB+CAMS+NWP)", o_rt_c["r_pred"]),
        ("V3.9_RT_Snapshot+SILAM_CTM_Hybrid", r_rt_sil_c),
    ]:
        rm = regression_metrics(yt_c, r_vec, yp_c)
        cm = compute_detailed_metrics(yc_c, o_rt_c["probs_gen"], threshold=t_gen_rt)
        sm = compute_detailed_metrics(yc_c, o_rt_c["probs_sen"], threshold=t_sen_rt)
        results.append({
            "window": "Oct 15 - Nov 8, 2026 (Untouched CTM)", "model": lbl, "N": int(len(yt_c)), "HR_Pos": int((yc_c == 2).sum()),
            "r2": rm["r2"], "rmse": rm["rmse"], "mae": rm["mae"],
            "skill_vs_ground_persist_pct": rm["skill_vs_persistence_pct"],
            "accuracy": cm["accuracy"], "balanced_accuracy": cm["balanced_accuracy"], "macro_f1": cm["macro_f1"],
            "hr_precision": cm["high_risk_precision"], "hr_recall": cm["high_risk_recall"],
            "pr_auc": cm["pr_auc_high_risk"], "sens_recall": sm["high_risk_recall"],
        })

    # Live 27-City Real Authenticated OGD CPCB + Live CAMS + NWP + SILAM Check
    rt_live = fetch_realtime_cpcb_data_gov(persist_db=True, use_cache=True)
    snap_all = rt_live.get("all_cities_snapshot") or rt_live.get("cities") or {}
    clear_telemetry_cache()
    live_parity: List[Dict[str, Any]] = []
    for city in sorted(CITY_COORDS.keys())[:6] + ["Patna", "Chandigarh", "Visakhapatnam", "Vijayawada", "Ernakulam"]:
        if any(x["city"] == city for x in live_parity):
            continue
        ctx = fetch_recent_city_observations(city, past_days=10, use_cache=True)
        rd = str(ctx.get("reference_date") or "2026-12-18")
        c_rt = snap_all.get(city)
        if c_rt and ctx.get("available"):
            sil = cached_fetch_json(
                f"silam::{city}::{rd}", "silam.fmi.fi", "fmi_silam_ctm",
                lambda c=city, r_d=rd: fetch_silam_live_for_city(c, (pd.Timestamp(r_d) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"), timeout=6) or {},
                ttl_seconds=10800, city=city,
            )[0]
            out_live = predict_v39_rt_live(bundle, ctx, c_rt, city, rd, use_sensitive=False, all_cities_snapshot=snap_all, silam_fc=sil)
            n_pop = int(out_live["X_rt"].notna().sum(axis=1).iloc[0])
            live_parity.append({
                "city": city, "rt_cpcb_present": True, "stations": c_rt["station_count"], "rt_aqi_now": c_rt["cpcb_aqi"],
                "features_populated": f"{n_pop}/{len(rt_feats)}", "parity_pct": round(100.0 * n_pop / len(rt_feats), 1),
                "v39_rt_pred_aqi": round(out_live["pred_aqi"], 1), "risk_tier": out_live["risk_tier"], "silam_fused": out_live["silam_fused"],
            })
        else:
            live_parity.append({
                "city": city, "rt_cpcb_present": False, "stations": 0, "rt_aqi_now": None,
                "features_populated": "fallback_cams_silam", "parity_pct": None,
                "v39_rt_pred_aqi": None, "risk_tier": None, "silam_fused": False,
            })

    pd.DataFrame(results).to_csv(OUT_DIR / "v39_rt_operational_comparison.csv", index=False)
    (OUT_DIR / "v39_rt_operational_summary.json").write_text(
        json.dumps({"elapsed_sec": round(time.time() - t0, 2), "n_features": len(rt_feats), "results": results, "live_parity_sample": live_parity}, indent=2),
        encoding="utf-8",
    )
    print(f"\nCompleted V3.9 RT Hybrid in {time.time()-t0:.1f}s:", flush=True)
    for r in results:
        print(f"  [{r['window'][:24]}] {r['model']:<49s} | R2={r['r2']:>6.4f} RMSE={r['rmse']:>5.2f} Skill={r['skill_vs_ground_persist_pct']:>+6.2f}% Acc={r['accuracy']:>5.2f}% Prec={r['hr_precision']:>5.2f}% Rec={r['hr_recall']:>5.2f}% Sens={r['sens_recall']:>5.2f}% PRAUC={r['pr_auc']:>6.4f}", flush=True)
    for lp in live_parity:
        print("  LIVE:", lp, flush=True)


if __name__ == "__main__":
    main()
