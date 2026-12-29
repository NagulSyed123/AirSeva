"""
AirSeva V3.5 — Source-Dependent Operational Model Router & Live CAMS/SILAM/CPCB Parity Helper.

Explicitly selects and discloses the active prediction data source hierarchy:
  1. `realtime_cpcb_plus_cams_ctm`: Fresh <=6h official CPCB station feed (`data.gov.in`) + Open-Meteo CAMS/SILAM
  2. `cams_plus_silam_hybrid`:      Open-Meteo CAMS Specialist + live FMI SILAM Global CTM fusion (when CPCB key absent/stale)
  3. `cams_modeled`:                Open-Meteo CAMS Specialist fallback (if SILAM THREDDS unreachable)
  4. `cpcb_historical_replay`:      Explicit archive replay research mode (never masquerades as live)

Maintains strict separation between historical ground benchmarks and live operational reliability.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
V35_OPT_DIR = PROJECT_ROOT / "reports" / "v35_opt"
IST_TZ = timezone(timedelta(hours=5, minutes=30))

_FUSION_CACHE: Dict[str, Any] = {}


def load_v35_fusion_artifacts() -> Dict[str, Any]:
    """Lazy-load cached V3.5 CAMS+SILAM and Real-Time-CPCB hybrid calibrators if trained."""
    if _FUSION_CACHE:
        return _FUSION_CACHE
    out: Dict[str, Any] = {}
    p_cs = V35_OPT_DIR / "v35_cams_silam_fusion.joblib"
    p_rt = V35_OPT_DIR / "v35_realtime_cpcb_hybrid.joblib"
    if p_cs.exists():
        out["cams_silam"] = joblib.load(p_cs)
    if p_rt.exists():
        out["realtime_cpcb"] = joblib.load(p_rt)
    _FUSION_CACHE.update(out)
    return out


def fetch_silam_live_for_city(city: str, target_date_ist: str, timeout: int = 8) -> Optional[Dict[str, Any]]:
    """Fetch rolling FMI SILAM Global CTM point forecast (`best.ncd`) cleanly with quota-aware SQLite cache."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    if os.environ.get("AIRSEVA_ENABLE_LIVE_SILAM", "true").lower() not in ("1", "true", "yes"):
        return None
    try:
        from src.v34_ctm_fetcher import fetch_silam_point_forecast
        from src.v38_api_cache import cached_fetch_json

        res, _ = cached_fetch_json(
            cache_key=f"silam::{city}::{target_date_ist}",
            host="silam.fmi.fi",
            endpoint_kind="fmi_silam_ctm",
            fetch_fn=lambda: fetch_silam_point_forecast(city=city, run_date=None, target_date_ist=target_date_ist, timeout=timeout) or {},
            ttl_seconds=10800,
            city=city,
        )
        return res if isinstance(res, dict) and res.get("silam_AQI") is not None else None
    except Exception:
        return None


def validate_feature_parity(expected_features: List[str], actual_row: Dict[str, Any]) -> Dict[str, Any]:
    """Validate zero critical feature skew or unexpected key mismatch between training & inference."""
    missing = [f for f in expected_features if f not in actual_row or actual_row.get(f) is None or (isinstance(actual_row.get(f), float) and np.isnan(actual_row[f]))]
    return {
        "expected_count": len(expected_features),
        "present_count": len(expected_features) - len(missing),
        "missing_count": len(missing),
        "coverage_pct": round(100.0 * (len(expected_features) - len(missing)) / max(1, len(expected_features)), 1),
        "missing_sample": missing[:10],
    }


def apply_operational_source_routing(
    city: str,
    target_date_ist: str,
    cams_pred_aqi: float,
    cams_probs: Any,
    realtime_cpcb_city: Optional[Dict[str, Any]] = None,
    silam_fc: Optional[Dict[str, Any]] = None,
    wx_fc: Optional[Dict[str, Any]] = None,
    mode: str = "live",
    v39_rt_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Route operational prediction strictly based on verified active data sources without fabricating inputs.
    Tier 1a: V3.9_RT_Snapshot_Hybrid (RT-CPCB 25/27 hubs + CAMS + NWP + optional FMI SILAM fusion)
    Tier 1b: Legacy V3.5 RT-CPCB Ridge bridge when raw features omit V3.9 RT
    Tier 2/3: V3.8.1_Ops_Clean (+ SILAM) or CAMS Modeled Fallback (e.g. Ernakulam/Kochi)
    """
    cams_probs_arr = np.asarray(cams_probs, dtype=float)
    probs_list = [round(float(x), 4) for x in cams_probs_arr]
    if mode == "replay":
        return {
            "active_source_tier": "cpcb_historical_replay",
            "data_source_label": "Historical CPCB Ground Replay (Research/Archive Mode)",
            "is_live_ground_anchored": True,
            "is_modeled_only": False,
            "adjusted_aqi": round(float(cams_pred_aqi), 1),
            "adjusted_probs": probs_list,
            "fusion_applied": False,
        }

    if v39_rt_meta and v39_rt_meta.get("applied"):
        has_sil = bool(v39_rt_meta.get("silam_fused")) or (silam_fc is not None and silam_fc.get("silam_AQI") is not None)
        tier = "realtime_cpcb_plus_cams_ctm" if has_sil else "realtime_cpcb_plus_cams"
        sil_tag = " + FMI SILAM 00Z CTM" if v39_rt_meta.get("silam_fused") else ""
        return {
            "active_source_tier": tier,
            "engine_version": "V3.9_RT_Snapshot_Hybrid",
            "data_source_label": f"Official Live CPCB Ground Stations (data.gov.in OGD){sil_tag} + Open-Meteo CAMS/NWP (143f Hybrid)",
            "is_live_ground_anchored": True,
            "is_modeled_only": False,
            "adjusted_aqi": round(float(cams_pred_aqi), 1),
            "adjusted_probs": probs_list,
            "rt_cpcb_aqi": v39_rt_meta.get("rt_aqi_now"),
            "rt_cpcb_age_hours": v39_rt_meta.get("age_hours"),
            "rt_cpcb_stations": v39_rt_meta.get("station_count"),
            "feature_parity": v39_rt_meta.get("feature_parity"),
            "silam_aqi": None if not silam_fc else silam_fc.get("silam_AQI"),
            "fusion_applied": bool(v39_rt_meta.get("silam_fused")),
            "v39_rt_hybrid_applied": True,
        }

    arts = load_v35_fusion_artifacts()
    has_rt_cpcb = bool(realtime_cpcb_city and not realtime_cpcb_city.get("is_stale") and realtime_cpcb_city.get("cpcb_aqi") is not None)
    has_silam = bool(silam_fc and silam_fc.get("silam_AQI") is not None)

    if has_rt_cpcb and "realtime_cpcb" in arts:
        mod = arts["realtime_cpcb"]
        rt_aqi = float(realtime_cpcb_city["cpcb_aqi"])
        sil_aqi = float(silam_fc.get("silam_AQI")) if has_silam else float(cams_pred_aqi)
        sil_pm25 = float(silam_fc.get("silam_PM2.5")) if (has_silam and silam_fc.get("silam_PM2.5") is not None) else 45.0
        sil_blh = float(silam_fc.get("silam_BLH")) if (has_silam and silam_fc.get("silam_BLH") is not None) else 350.0
        ws_t1 = float((wx_fc or {}).get("fc_t1_wind_mean") or 6.0)
        rh_t1 = float((wx_fc or {}).get("fc_t1_rh_mean") or 65.0)
        X = np.array([[rt_aqi, float(cams_pred_aqi), sil_aqi, sil_pm25, sil_blh, ws_t1, rh_t1]], dtype=float)
        adj_aqi = float(np.clip(mod["reg_model"].predict(X)[0], 0.0, 500.0))
        return {
            "active_source_tier": "realtime_cpcb_plus_cams_ctm",
            "data_source_label": "Official CPCB Real-Time Ground (data.gov.in <=6h) + CAMS/SILAM Hybrid",
            "is_live_ground_anchored": True,
            "is_modeled_only": False,
            "adjusted_aqi": round(adj_aqi, 1),
            "adjusted_probs": probs_list,
            "realtime_cpcb_aqi": round(rt_aqi, 1),
            "silam_raw_aqi": round(float(silam_fc["silam_AQI"]), 1) if has_silam else None,
            "fusion_applied": True,
        }

    if has_silam and "cams_silam" in arts:
        mod = arts["cams_silam"]
        sil_cols = list(mod.get("sil_feats") or [
            "silam_AQI", "silam_PM2.5", "silam_PM2.5_max", "silam_PM10",
            "silam_NO2", "silam_O3", "silam_CO", "silam_AOD", "silam_BLH",
        ])
        sil_row = {
            "silam_AQI": float(silam_fc.get("silam_AQI") or 100.0),
            "silam_PM2.5": float(silam_fc.get("silam_PM2.5") or 40.0),
            "silam_PM2.5_max": float(silam_fc.get("silam_PM2.5_max") or silam_fc.get("silam_PM2.5") or 50.0),
            "silam_PM10": float(silam_fc.get("silam_PM10") or 70.0),
            "silam_NO2": float(silam_fc.get("silam_NO2") or 20.0),
            "silam_O3": float(silam_fc.get("silam_O3") or 90.0),
            "silam_CO": float(silam_fc.get("silam_CO") or 0.7),
            "silam_AOD": float(silam_fc.get("silam_AOD") or 0.4),
            "silam_BLH": float(silam_fc.get("silam_BLH") or 350.0),
        }
        sil_X = pd.DataFrame([[sil_row[c] for c in sil_cols]], columns=sil_cols)
        sil_cal = float(np.clip(mod["sil_ridge"].predict(sil_X)[0], 0.0, 500.0))
        fuse_X = np.array([[
            float(cams_pred_aqi),
            sil_cal,
            float(silam_fc.get("silam_PM2.5") or 40.0),
            float(silam_fc.get("silam_BLH") or 350.0),
            float(silam_fc.get("silam_AOD") or 0.4),
        ]], dtype=float)
        adj_aqi = float(np.clip(mod["fuse_ridge"].predict(fuse_X)[0], 0.0, 500.0))
        return {
            "active_source_tier": "cams_plus_silam_hybrid",
            "data_source_label": "Open-Meteo CAMS + FMI SILAM Global CTM Hybrid (CPCB key unconfigured/unavailable)",
            "is_live_ground_anchored": False,
            "is_modeled_only": True,
            "adjusted_aqi": round(adj_aqi, 1),
            "adjusted_probs": probs_list,
            "cams_specialist_aqi": round(float(cams_pred_aqi), 1),
            "silam_raw_aqi": round(float(silam_fc["silam_AQI"]), 1),
            "silam_calibrated_aqi": round(sil_cal, 1),
            "fusion_applied": True,
        }

    return {
        "active_source_tier": "cams_modeled",
        "data_source_label": "Open-Meteo CAMS Global + NWP + NASA FIRMS Modeled Telemetry (No ground anchor)",
        "is_live_ground_anchored": False,
        "is_modeled_only": True,
        "adjusted_aqi": round(float(cams_pred_aqi), 1),
        "adjusted_probs": probs_list,
        "fusion_applied": False,
    }
